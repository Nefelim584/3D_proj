"""Unit tests for the Blender assembly profile and worker confinement (no Blender)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from shapeforge.assembly_limits import MAX_ASSEMBLY_TRIANGLES, MAX_RENDER_SIDE
from shapeforge.blender import client as client_module
from shapeforge.blender.client import (
    ASSEMBLY_ENV_STRICT,
    ASSEMBLY_ENV_WORKSPACE,
    REQUIRE_ISOLATION_ENV,
    BlenderDaemonClient,
    BlenderIsolationError,
)
from shapeforge.blender.confinement import (
    ENV_CPU_SECONDS,
    LaunchPlan,
    ResourceLimits,
    UnsafeProfilePath,
    clean_environment,
    macos_profile,
    plan_launch,
)
from shapeforge.blender.profile import (
    MAX_FRAME_BYTES,
    AssemblyProfile,
    ProfileError,
    validate_request,
)

CUBE_VERTICES = [
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
]
CUBE_FACES = [
    [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
    [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
]


def _profile(tmp_path: Path) -> AssemblyProfile:
    root = tmp_path.resolve()
    if not root.exists():
        root.mkdir()
    return AssemblyProfile(root=root)


def _mesh(*, name: str = "part", faces: list[list[int]] | None = None) -> dict:
    return {
        "name": name,
        "vertices": CUBE_VERTICES,
        "faces": CUBE_FACES if faces is None else faces,
    }


# ─── profile: allowed surface ───────────────────────────────────────────────


def test_assembly_profile_allows_only_the_documented_methods(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    mesh = _mesh()
    assert validate_request("add_custom_mesh", mesh, assembly=profile) == 12
    validate_request("add_primitive", {"type": "PLANE", "name": "Ground"}, assembly=profile)
    validate_request(
        "set_camera",
        {"type": "PERSP", "params": {"location": [1, 2, 3], "rotation": [0, 0, 45]}},
        assembly=profile,
    )
    validate_request("set_lighting", {"rig": "THREE_POINT", "params": {"key_energy": 4}}, assembly=profile)
    validate_request(
        "render",
        {
            "output_path": str(tmp_path / "preview.png"),
            "settings": {
                "engine": "CYCLES", "resolution_x": 640, "resolution_y": 480,
                "samples": 64, "denoise": True,
            },
        },
        assembly=profile,
    )
    validate_request("export", {"path": str(tmp_path / "scene.blend"), "format": "BLEND"}, assembly=profile)
    validate_request(
        "export_part_materials_glb",
        {"path": str(tmp_path / "scene.glb"), "objects": ["part"]},
        assembly=profile,
    )
    validate_request("clear_scene", {}, assembly=profile)
    validate_request("health_check", {}, assembly=profile)


@pytest.mark.parametrize(
    "method, params",
    [
        ("get_mesh", {"name": "part"}),
        ("import_asset", {"path": "/tmp/x.glb"}),
        ("add_family", {"family": "table"}),
        ("add_sdf_mesh", {"sdf_code": "def sdf(x, y, z):\n    return 0.0\n"}),
        ("add_code_mesh", {"python_code": "mesh = None\n"}),
        ("boolean", {"target": "a", "tool": "b"}),
        ("bevel", {"name": "a"}),
        ("transform", {"name": "a", "transform": {"location": [0, 0, 0]}}),
        ("add_geometry_nodes", {"name": "a", "node_tree": {}}),
        ("set_material", {"name": "a", "material": "#ffffff"}),
        ("execute_shell", {"command": "rm -rf /"}),
    ],
)
def test_assembly_profile_rejects_methods_outside_the_allowlist(
    tmp_path: Path, method: str, params: dict
) -> None:
    with pytest.raises(ProfileError, match="not available in the assembly profile"):
        validate_request(method, params, assembly=_profile(tmp_path))


def test_assembly_profile_narrows_argument_vocabularies(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    with pytest.raises(ProfileError, match="primitive type"):
        validate_request("add_primitive", {"type": "CUBE"}, assembly=profile)
    with pytest.raises(ProfileError, match="camera type"):
        validate_request("set_camera", {"type": "ORTHO"}, assembly=profile)
    with pytest.raises(ProfileError, match="lighting requires THREE_POINT"):
        validate_request("set_lighting", {"rig": "HDRI", "params": {}}, assembly=profile)
    with pytest.raises(ProfileError, match="export format"):
        validate_request("export", {"path": str(tmp_path / "a.obj"), "format": "OBJ"}, assembly=profile)
    with pytest.raises(ProfileError, match="unsupported field"):
        validate_request(
            "add_primitive",
            {"type": "PLANE", "name": "Ground", "python_code": "print(1)"},
            assembly=profile,
        )


def test_assembly_profile_confines_every_output_path(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    outside = tmp_path.parent / "escape.glb"
    with pytest.raises(ProfileError, match="inside the assembly workspace"):
        validate_request("export", {"path": str(outside), "format": "GLB"}, assembly=profile)
    with pytest.raises(ProfileError, match="absolute path"):
        validate_request("export", {"path": "relative.glb", "format": "GLB"}, assembly=profile)
    with pytest.raises(ProfileError, match="inside the assembly workspace"):
        validate_request(
            "render", {"output_path": str(outside)}, assembly=profile
        )
    # Traversal through the workspace still resolves inside it.
    nested = tmp_path / "nested"
    nested.mkdir()
    validate_request("export", {"path": str(nested / "ok.glb"), "format": "GLB"}, assembly=profile)


def test_assembly_profile_rejects_symlinked_output_parent(tmp_path: Path) -> None:
    root = tmp_path / "attempt"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    profile = AssemblyProfile(root=root.resolve())
    with pytest.raises(ProfileError, match="inside the assembly workspace"):
        validate_request("export", {"path": str(root / "link" / "a.glb"), "format": "GLB"}, assembly=profile)


def test_assembly_profile_enforces_render_budget(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    output = str(tmp_path / "a.png")
    with pytest.raises(ProfileError, match="render resolution"):
        validate_request(
            "render",
            {
                "output_path": output,
                "settings": {"resolution_x": MAX_RENDER_SIDE + 1, "resolution_y": 10, "samples": 1},
            },
            assembly=profile,
        )
    with pytest.raises(ProfileError, match="samples"):
        validate_request(
            "render", {"output_path": output, "settings": {"samples": 100_000}}, assembly=profile
        )
    with pytest.raises(ProfileError, match="render engine"):
        validate_request(
            "render", {"output_path": output, "settings": {"engine": "OCTANE"}}, assembly=profile
        )
    with pytest.raises(ProfileError, match="true or false"):
        validate_request(
            "render", {"output_path": output, "settings": {"denoise": "yes"}}, assembly=profile
        )


def test_assembly_profile_bounds_meshes_and_non_finite_values(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    with pytest.raises(ProfileError, match="non-empty list"):
        validate_request("add_custom_mesh", {"vertices": [], "faces": []}, assembly=profile)
    with pytest.raises(ProfileError, match="finite"):
        validate_request(
            "add_custom_mesh",
            {
                "vertices": [[0, 0, 0], [1, 0, 0], [float("nan"), 1, 0]],
                "faces": [[0, 1, 2]],
            },
            assembly=profile,
        )
    with pytest.raises(ProfileError, match="must index a declared vertex"):
        validate_request(
            "add_custom_mesh",
            {"vertices": CUBE_VERTICES, "faces": [[0, 1, 99]]},
            assembly=profile,
        )
    with pytest.raises(ProfileError, match="must index a declared vertex"):
        validate_request(
            "add_custom_mesh",
            {"vertices": CUBE_VERTICES, "faces": [[0, 3.0, 2, 1]]},
            assembly=profile,
        )
    # A quad face counts as two triangles, so this stays under the face cap
    # but exceeds the triangle budget.
    quads = [[index % 8, (index + 1) % 8, (index + 2) % 8, (index + 3) % 8]
             for index in range(MAX_ASSEMBLY_TRIANGLES // 2 + 1)]
    with pytest.raises(ProfileError, match="triangles"):
        validate_request(
            "add_custom_mesh",
            {"vertices": CUBE_VERTICES, "faces": quads},
            assembly=profile,
        )


def test_assembly_profile_counts_every_instance_against_the_budget(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    per_mesh = MAX_ASSEMBLY_TRIANGLES // 2 + 1  # slightly over half per instance
    half_faces = [[index % 8, (index + 1) % 8, (index + 2) % 8] for index in range(per_mesh)]
    assert validate_request(
        "add_custom_mesh", {"vertices": CUBE_VERTICES, "faces": half_faces}, assembly=profile
    ) == per_mesh
    profile.record("add_custom_mesh", per_mesh)
    with pytest.raises(ProfileError, match="including every instance"):
        validate_request(
            "add_custom_mesh", {"vertices": CUBE_VERTICES, "faces": half_faces}, assembly=profile
        )
    # clear_scene resets the per-attempt accounting.
    validate_request("clear_scene", {}, assembly=profile)
    profile.record("clear_scene", 0)
    assert profile.state.triangles == 0


def test_default_contract_accepts_the_wider_pipeline_surface(tmp_path: Path) -> None:
    # No assembly profile: the same validator accepts formats and engines the
    # pipeline already uses, and does not reject unknown forwarding fields.
    validate_request("export", {"path": "relative.glb", "format": "GLB"})
    validate_request("render", {"output_path": str(tmp_path / "x.png"), "settings": {"engine": "EEVEE"}})
    validate_request("add_primitive", {"type": "CUBE", "name": "x", "extensible_extra": 1})
    with pytest.raises(ProfileError, match="finite"):
        validate_request("add_custom_mesh", {"vertices": [[float("inf"), 0, 0]], "faces": [[0]]})


# ─── confinement ────────────────────────────────────────────────────────────


def test_clean_environment_drops_inherited_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "do-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-leak")
    env = clean_environment(home=Path("/attempt/home"), temp=Path("/attempt/tmp"), project_src=Path("/src"))
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert env["HOME"] == "/attempt/home"
    assert env["TMPDIR"] == "/attempt/tmp"
    assert env["PYTHONPATH"] == "/src"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_plan_without_workspace_never_claims_isolation() -> None:
    plan = plan_launch(["blender", "--background"], root=None)
    assert plan.confined is False
    assert plan.confinement == "disabled"
    assert plan.command == ["blender", "--background"]
    assert plan.status()["enforced"] is False


def test_macos_profile_confines_writes_and_denies_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shapeforge.blender import confinement

    monkeypatch.setattr(confinement, "MACOS", True)
    monkeypatch.setattr(confinement, "LINUX", False)
    monkeypatch.setattr(
        confinement.shutil, "which", lambda name: "/usr/bin/sandbox-exec" if name == "sandbox-exec" else None
    )
    plan = plan_launch(["blender", "--background"], root=tmp_path)
    profile = (tmp_path / "sandbox.sb").read_text(encoding="utf-8")
    assert "(deny network*)" in profile
    assert "(deny file-write*)" in profile
    assert str(tmp_path) in profile
    assert plan.confinement == "macos-sandbox-exec"
    assert plan.command[:3] == ["sandbox-exec", "-f", str(tmp_path / "sandbox.sb")]
    assert plan.confined is True
    assert plan.status()["enforced"] is True


def test_profile_escapes_quotes_and_backslashes(tmp_path: Path) -> None:
    weird = tmp_path / 'a"b\\c'
    weird.mkdir()
    profile = macos_profile(weird, ())
    # The literal must stay one string: the quote is escaped, the backslash
    # doubled, and no rule can be injected by closing the string early.
    assert '(subpath "' in profile
    assert f'(subpath "{str(weird).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}")' in profile
    assert profile.count("(deny network*)") == 1
    assert profile.count("(deny file-write*)") == 1


def test_profile_rejects_control_characters_in_paths() -> None:
    with pytest.raises(UnsafeProfilePath, match="control character"):
        macos_profile(Path('/tmp/evil")\n(allow network*)'), ())


def test_unsafe_profile_path_reports_unconfined_or_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shapeforge.blender import confinement

    monkeypatch.setattr(confinement, "MACOS", True)
    monkeypatch.setattr(confinement, "LINUX", True)
    monkeypatch.setattr(confinement.shutil, "which", lambda name: "/usr/bin/sandbox-exec")
    evil = tmp_path / "bad\npath"
    evil.mkdir()
    plan = plan_launch(["blender"], root=evil, require_isolation=False)
    assert plan.confined is False
    assert plan.confinement == "unconfined"
    assert "could not be written safely" in plan.detail
    assert not (evil / "sandbox.sb").exists()
    with pytest.raises(confinement.IsolationUnavailable, match="written safely"):
        plan_launch(["blender"], root=evil, require_isolation=True)


def test_linux_bwrap_binds_portable_executable_dir_and_forwards_libgl_software(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shapeforge.blender import confinement

    monkeypatch.setattr(confinement, "MACOS", False)
    monkeypatch.setattr(confinement, "LINUX", True)
    monkeypatch.setattr(confinement.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "do-not-leak")

    portable_dir = tmp_path / "portable-blender"
    portable_dir.mkdir()
    portable_bin = portable_dir / "blender"
    portable_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    link_dir = tmp_path / "bin-links"
    link_dir.mkdir()
    linked_bin = link_dir / "blender"
    linked_bin.symlink_to(portable_bin)

    attempt = tmp_path / "attempt"
    attempt.mkdir()

    plan = plan_launch([str(linked_bin), "--background"], root=attempt)
    assert plan.confinement == "bwrap"
    assert plan.confined is True
    assert plan.env["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert "AWS_SECRET_ACCESS_KEY" not in plan.env

    ro_binds = [
        (plan.command[i + 1], plan.command[i + 2])
        for i in range(len(plan.command) - 2)
        if plan.command[i] == "--ro-bind"
    ]
    assert (str(portable_dir.resolve()), str(portable_dir.resolve())) in ro_binds
    assert (str(link_dir), str(link_dir)) in ro_binds
    assert plan.command[-2:] == [str(linked_bin), "--background"]
    assert "--bind" in plan.command

    # A system executable under /usr/bin must not emit a duplicate /usr/bin bind when /usr is mounted.
    sys_plan = plan_launch(["/usr/bin/env", "true"], root=attempt)
    sys_ro_binds = [
        sys_plan.command[i + 1]
        for i in range(len(sys_plan.command) - 1)
        if sys_plan.command[i] == "--ro-bind"
    ]
    assert "/usr" in sys_ro_binds
    assert "/usr/bin" not in sys_ro_binds


def test_strict_isolation_fails_closed_when_no_mechanism_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shapeforge.blender import confinement

    monkeypatch.setattr(confinement, "MACOS", False)
    monkeypatch.setattr(confinement, "LINUX", False)
    with pytest.raises(confinement.IsolationUnavailable):
        plan_launch(["blender"], root=tmp_path, require_isolation=True)
    # Without the strict requirement the same environment is reported honestly.
    plan = plan_launch(["blender"], root=tmp_path, require_isolation=False)
    assert plan.confined is False
    assert plan.confinement == "unconfined"
    assert "not" in plan.detail or "no supported" in plan.detail


def test_resource_limits_are_shipped_as_worker_env() -> None:
    limits = ResourceLimits(cpu_seconds=5, file_bytes=1024, core_bytes=0)
    env = limits.to_env()
    assert env[ENV_CPU_SECONDS] == "5"
    assert env["SHAPEFORGE_WORKER_FILE_BYTES"] == "1024"
    assert env["SHAPEFORGE_WORKER_CORE_BYTES"] == "0"


def test_launch_plan_status_shape(tmp_path: Path) -> None:
    plan = LaunchPlan(
        command=["blender"], env={}, limits=ResourceLimits(), mode="assembly",
        confinement="unconfined", confined=False, partial=False, detail="test", root=tmp_path,
    )
    status = plan.status(strict=True)
    assert status["mode"] == "assembly"
    assert status["strict"] is True
    assert status["enforced"] is False
    assert status["root"] == str(tmp_path)
    assert status["limits"]["cpu_seconds"] > 0


# ─── client profile wiring (no Blender) ─────────────────────────────────────


def test_enter_assembly_profile_prepares_private_root(tmp_path: Path) -> None:
    root = tmp_path / "attempt"
    client = BlenderDaemonClient()
    status = client.enter_assembly_profile(root)
    assert client.is_assembly and client.assembly_root == root.resolve()
    assert status["mode"] == "assembly"
    assert status["strict"] is False
    assert root.is_dir() and (root / "home").is_dir() and (root / "tmp").is_dir()
    assert client._auto_restart is False


def test_enter_assembly_profile_rejects_symlink_root(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(ProfileError, match="must not be a symlink"):
        BlenderDaemonClient().enter_assembly_profile(link)


def test_require_isolation_env_selects_strict_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(REQUIRE_ISOLATION_ENV, "1")
    client = BlenderDaemonClient()
    status = client.enter_assembly_profile(tmp_path / "attempt")
    assert status["strict"] is True
    monkeypatch.setenv(REQUIRE_ISOLATION_ENV, "0")
    assert BlenderDaemonClient().enter_assembly_profile(tmp_path / "other")["strict"] is False


def test_cannot_change_profile_while_running() -> None:
    class FakeProcess:
        returncode = None

    async def scenario() -> None:
        client = BlenderDaemonClient()
        client.process = FakeProcess()  # type: ignore[assignment]
        with pytest.raises(Exception, match="while the daemon is running"):
            client.enter_assembly_profile("/tmp/whatever")

    asyncio.run(scenario())


def test_assembly_calls_are_rejected_before_any_process_exists(tmp_path: Path) -> None:
    async def scenario() -> None:
        client = BlenderDaemonClient()
        client.enter_assembly_profile(tmp_path / "attempt")
        with pytest.raises(ProfileError, match="not available"):
            await client.call("get_mesh", {"name": "part"})
        with pytest.raises(ProfileError, match="inside the assembly workspace"):
            await client.call("export", {"path": "/tmp/escape.glb", "format": "GLB"})

    asyncio.run(scenario())


def test_assembly_profile_refuses_auto_restart(tmp_path: Path) -> None:
    async def scenario() -> None:
        client = BlenderDaemonClient()
        client.enter_assembly_profile(tmp_path / "attempt")
        with pytest.raises(Exception, match="auto_restart=False"):
            await client.start_daemon(
                command=["/bin/true"], assembly_workspace=tmp_path / "attempt2", auto_restart=True
            )

    asyncio.run(scenario())


def test_strict_isolation_failure_surfaces_as_isolation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shapeforge.blender import confinement

    monkeypatch.setattr(confinement, "MACOS", False)
    monkeypatch.setattr(confinement, "LINUX", False)
    monkeypatch.setattr(client_module, "plan_launch", confinement.plan_launch)

    async def scenario() -> None:
        client = BlenderDaemonClient()
        client.enter_assembly_profile(tmp_path / "attempt", require_isolation=True)
        with pytest.raises(BlenderIsolationError, match="strict Blender isolation"):
            await client.start_daemon(command=["/bin/true"])
        assert client.isolation_status["enforced"] is False
        assert client.isolation_status["confinement"] == "unavailable"

    asyncio.run(scenario())


def test_assembly_worker_env_and_command_are_hardened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakeProcess:
        returncode = None
        stdin: object = None
        stdout: object = None
        stderr: object = None

    async def fake_exec(*args: object, **kwargs: object) -> FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    async def scenario() -> None:
        client = BlenderDaemonClient()
        client.enter_assembly_profile(tmp_path / "attempt")
        with pytest.raises(Exception):
            # The fake process never sends a ready frame; we only assert on the spawn.
            await client.start_daemon(
                command=["blender", "--background", "--python", "daemon.py"], startup_timeout=0.1
            )

    monkeypatch.setenv("SECRET_TOKEN", "leak-me")
    asyncio.run(scenario())
    args = captured["args"]
    kwargs = captured["kwargs"]
    assert kwargs["env"]["SHAPEFORGE_ASSEMBLY_WORKSPACE"] == str((tmp_path / "attempt").resolve())
    assert "SECRET_TOKEN" not in kwargs["env"]
    assert ASSEMBLY_ENV_STRICT not in kwargs["env"]
    assert kwargs["limit"] == 64 * 1024 * 1024
    assert kwargs["env"][ENV_CPU_SECONDS] == str(client_module.ResourceLimits().cpu_seconds)
    assert "preexec_fn" not in kwargs
    assert "--disable-autoexec" in args
    assert "--factory-startup" in args


def test_assembly_worker_marks_strict_and_confinement_in_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakeProcess:
        returncode = None
        stdin = stdout = stderr = None

    async def fake_exec(*args: object, **kwargs: object) -> FakeProcess:
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(client_module, "plan_launch", lambda *a, **k: LaunchPlan(
        command=["blender"], env={"PATH": "/usr/bin"}, limits=ResourceLimits(),
        mode="assembly", confinement="unconfined", confined=False, partial=False,
        detail="test unconfined", root=tmp_path,
    ))

    async def scenario() -> None:
        client = BlenderDaemonClient()
        client.enter_assembly_profile(tmp_path / "attempt", require_isolation=False)
        with pytest.raises(Exception):
            await client.start_daemon(command=["blender"], startup_timeout=0.05)

    asyncio.run(scenario())
    env = captured["kwargs"]["env"]
    assert env[ASSEMBLY_ENV_WORKSPACE] == str((tmp_path / "attempt").resolve())
    assert env["SHAPEFORGE_ASSEMBLY_CONFINEMENT"] == "unconfined"
    assert env[ENV_CPU_SECONDS] == str(ResourceLimits().cpu_seconds)


def test_isolation_status_survives_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        client = BlenderDaemonClient()
        client.enter_assembly_profile(tmp_path / "attempt")
        plan = client._build_launch_plan(["blender"])
        assert client.isolation_status["mode"] == "assembly"
        client._isolation_status = plan.status(strict=False)
        before = client.isolation_status
        await client.stop_daemon()
        after = client.isolation_status
        assert after["confinement"] == before["confinement"]
        assert after["root"] == str((tmp_path / "attempt").resolve())

    asyncio.run(scenario())


# ─── frame bounds ───────────────────────────────────────────────────────────


def test_oversized_request_frame_is_refused_by_the_client(tmp_path: Path) -> None:
    async def scenario() -> None:
        client = BlenderDaemonClient(auto_restart=False)
        client.process = type("P", (), {"returncode": None})()  # type: ignore[assignment]
        client._ready.set()
        client._command = ["x"]
        with pytest.raises(ProfileError, match="serializes to"):
            await client.call("echo", {"blob": "a" * (MAX_FRAME_BYTES + 10)}, timeout=0.2)

    asyncio.run(scenario())

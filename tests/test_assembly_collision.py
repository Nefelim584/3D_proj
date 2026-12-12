"""Volumetric collision checks between placed assembly meshes."""

from __future__ import annotations

import io
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import shapeforge.assembly_collision as assembly_collision
import shapeforge.assembly_collision_ipc as assembly_collision_ipc
from shapeforge.assembly_collision import (
    Mat3,
    MeshCollisionError,
    MeshPose,
    Vec3,
    mesh_bounds_and_overlaps,
)
from shapeforge.part_operations import build_part_operations

_BOX_OUTLINE = [[0, 0], [1, 0], [1, 1], [0, 1]]
# Open on +Z: a U-shaped prong pair over a base slab, with a notch between.
_U_OUTLINE = [[0, 0], [1, 0], [1, 1], [0.75, 1], [0.75, 0.25], [0.25, 0.25], [0.25, 1], [0, 1]]
_IDENTITY: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _solid(outline: list[list[float]], size: Vec3) -> dict[str, Any]:
    """A closed prism from a real ShapeForge extrusion, scaled into its part box."""
    vertices, faces = build_part_operations([{"op": "extrude", "axis": "z", "outline": outline}])
    return {
        "vertices_m": [[x * size[0], y * size[1], z * size[2]] for x, y, z in vertices],
        "faces": faces,
    }


def _box(size: Vec3) -> dict[str, Any]:
    return _solid(_BOX_OUTLINE, size)


def _rotation_x(degrees: float) -> Mat3:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return ((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine))


def _rotation_z(degrees: float) -> Mat3:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0))


def _apply(matrix: Mat3, point: Vec3) -> Vec3:
    return tuple(
        matrix[row][0] * point[0] + matrix[row][1] * point[1] + matrix[row][2] * point[2]
        for row in range(3)
    )


def _world_bounds(
    size: Vec3, geometry: dict[str, Any], center: Vec3, matrix: Mat3,
) -> tuple[Vec3, Vec3]:
    points = []
    for vertex in geometry["vertices_m"]:
        local: Vec3 = (
            vertex[0] - size[0] / 2,
            vertex[1] - size[1] / 2,
            vertex[2] - size[2] / 2,
        )
        points.append(tuple(_apply(matrix, local)[axis] + center[axis] for axis in range(3)))
    return (
        tuple(min(point[axis] for point in points) for axis in range(3)),
        tuple(max(point[axis] for point in points) for axis in range(3)),
    )


def test_bounds_come_from_the_rotated_world_mesh_not_the_planned_box() -> None:
    size = (0.6, 0.2, 0.1)
    center = (1.0, -2.0, 0.5)
    pose = MeshPose("panel", center, _rotation_z(45.0))

    low, high = mesh_bounds_and_overlaps({"panel": size}, {"panel": _box(size)}, {"panel": pose})

    cosine, sine = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
    half_x = (size[0] / 2) * cosine + (size[1] / 2) * sine
    half_y = (size[0] / 2) * sine + (size[1] / 2) * cosine
    assert low == pytest.approx((center[0] - half_x, center[1] - half_y, center[2] - size[2] / 2))
    assert high == pytest.approx((center[0] + half_x, center[1] + half_y, center[2] + size[2] / 2))
    assert low[0] > center[0] - size[0] / 2  # not the unrotated box extent


def test_bounds_union_every_instance_transform() -> None:
    size = (0.4, 0.2, 0.1)
    geometry = _box(size)
    poses = {
        "left": MeshPose("plank", (-1.0, 0.0, 0.3), _rotation_x(30.0)),
        "right": MeshPose("plank", (1.0, 0.25, -0.2), _rotation_z(25.0)),
    }

    low, high = mesh_bounds_and_overlaps({"plank": size}, {"plank": geometry}, poses)

    expected = [_world_bounds(size, geometry, pose.center, pose.matrix) for pose in poses.values()]
    assert low == pytest.approx(tuple(min(box[0][axis] for box in expected) for axis in range(3)))
    assert high == pytest.approx(tuple(max(box[1][axis] for box in expected) for axis in range(3)))


def test_concave_design_bounds_follow_all_vertices_under_rotation() -> None:
    size = (1.0, 1.0, 0.2)
    geometry = _solid(_U_OUTLINE, size)
    center = (0.5, 0.5, 0.1)
    pose = MeshPose("cradle", center, _rotation_z(15.0))

    low, high = mesh_bounds_and_overlaps({"cradle": size}, {"cradle": geometry}, {"cradle": pose})

    expected_low, expected_high = _world_bounds(size, geometry, center, pose.matrix)
    assert low == pytest.approx(expected_low)
    assert high == pytest.approx(expected_high)


def test_stacked_parts_that_share_a_face_are_not_a_collision() -> None:
    sizes = {"base": (0.4, 0.2, 0.1), "pad": (0.2, 0.2, 0.1)}
    geometries = {"base": _box(sizes["base"]), "pad": _box(sizes["pad"])}
    poses = {
        "base": MeshPose("base", (0.0, 0.0, 0.05), _IDENTITY),
        "pad": MeshPose("pad", (0.0, 0.0, 0.15), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.2, -0.1, 0.0))
    assert high == pytest.approx((0.2, 0.1, 0.2))


def test_meshes_separated_while_their_boxes_overlap_are_allowed() -> None:
    # The block floats inside the U's notch: every bounding box overlaps, yet
    # the solids never meet.
    sizes = {"u": (1.0, 1.0, 1.0), "block": (0.4, 0.4, 0.4)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "block": _box(sizes["block"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "block": MeshPose("block", (0.0, 0.1, 0.5), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.5, -0.5, 0.0))
    assert high == pytest.approx((0.5, 0.5, 1.0))


def test_wall_contact_inside_overlapping_boxes_is_allowed() -> None:
    # The block exactly spans the notch width, so it touches both prong walls
    # along faces while its bounding box overlaps the U's box on every axis.
    sizes = {"u": (1.0, 1.0, 1.0), "block": (0.5, 0.4, 0.4)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "block": _box(sizes["block"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "block": MeshPose("block", (0.0, 0.15, 0.5), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.5, -0.5, 0.0))
    assert high == pytest.approx((0.5, 0.5, 1.0))


def test_a_shallow_overlap_within_contact_noise_is_still_a_collision() -> None:
    sizes = {"base": (0.4, 0.2, 0.1), "pad": (0.2, 0.2, 0.1)}
    geometries = {"base": _box(sizes["base"]), "pad": _box(sizes["pad"])}
    poses = {
        "base": MeshPose("base", (0.0, 0.0, 0.05), _IDENTITY),
        "pad": MeshPose("pad", (0.0, 0.0, 0.15 - 1e-6), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError) as caught:
        mesh_bounds_and_overlaps(sizes, geometries, poses)

    message = str(caught.value)
    assert "interpenetrate" in message
    assert "'base'" in message and "'pad'" in message


def test_rotated_crossings_are_rejected() -> None:
    sizes = {"bar": (0.6, 0.06, 0.06)}
    geometries = {"bar": _box(sizes["bar"])}
    poses = {
        "one": MeshPose("bar", (0.0, 0.0, 0.5), _IDENTITY),
        "two": MeshPose("bar", (0.0, 0.0, 0.5), _rotation_z(45.0)),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps(sizes, geometries, poses)


def test_contained_solid_is_rejected_and_names_both_instances() -> None:
    sizes = {"shell": (0.6, 0.6, 0.6), "core": (0.2, 0.2, 0.2)}
    geometries = {"shell": _box(sizes["shell"]), "core": _box(sizes["core"])}
    poses = {
        "shell": MeshPose("shell", (0.0, 0.0, 0.0), _IDENTITY),
        "core": MeshPose("core", (0.0, 0.0, 0.0), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError) as caught:
        mesh_bounds_and_overlaps(sizes, geometries, poses)

    message = str(caught.value)
    assert "interpenetrate" in message
    assert "'shell'" in message and "'core'" in message


def test_coincident_copies_of_one_design_are_rejected() -> None:
    size = (0.2, 0.2, 0.2)
    poses = {
        "first": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
        "second": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps({"cube": size}, {"cube": _box(size)}, poses)


def test_tiny_coincident_solids_are_still_rejected() -> None:
    # A relative threshold must not swallow a real overlap just because the
    # design is small: an absolute volume floor would pass this pair.
    size = (1e-4, 1e-4, 1e-4)
    poses = {
        "first": MeshPose("bead", (0.0, 0.0, 0.0), _IDENTITY),
        "second": MeshPose("bead", (0.0, 0.0, 0.0), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps({"bead": size}, {"bead": _box(size)}, poses)


def test_concave_disconnected_intersection_is_rejected() -> None:
    # A bar across both prongs meets the U in two disconnected regions; volume
    # alone must still reject it.
    sizes = {"u": (1.0, 1.0, 1.0), "bar": (1.2, 0.1, 0.1)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "bar": _box(sizes["bar"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "bar": MeshPose("bar", (0.0, 0.1, 0.5), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps(sizes, geometries, poses)


def test_a_bar_crossing_the_notch_only_is_allowed() -> None:
    sizes = {"u": (1.0, 1.0, 1.0), "bar": (0.4, 0.1, 0.1)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "bar": _box(sizes["bar"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "bar": MeshPose("bar", (0.0, -0.1, 0.5), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.5, -0.5, 0.0))
    assert high == pytest.approx((0.5, 0.5, 1.0))


def test_missing_geometry_names_the_design() -> None:
    size = (0.2, 0.2, 0.2)

    with pytest.raises(MeshCollisionError, match="'ghost'"):
        mesh_bounds_and_overlaps({"ghost": size}, {}, {"ghost": MeshPose("ghost", (0, 0, 0), _IDENTITY)})


def test_an_open_surface_is_reported_without_a_box_fallback() -> None:
    # A2 validates meshes before composition, so a broken mesh can only reach
    # here by bypassing that path; the kernel error must surface as a collision
    # error instead of a silent approximation.
    size = (0.2, 0.2, 0.2)
    open_geometry = _box(size)
    open_geometry["faces"] = open_geometry["faces"][:-1]
    poses = {
        "first": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
        "second": MeshPose("cube", (0.1, 0.0, 0.1), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="closed"):
        mesh_bounds_and_overlaps({"cube": size}, {"cube": open_geometry}, poses)


# --- native worker boundary -------------------------------------------------


def test_no_candidate_pair_never_starts_a_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Broad phase must stay local: a fully separated scene spawns no process."""
    size = (0.2, 0.2, 0.2)
    geometry = _box(size)
    poses = {
        "left": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
        "right": MeshPose("cube", (1.0, 0.0, 0.1), _IDENTITY),
    }

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a worker was started without candidate pairs")

    monkeypatch.setattr(subprocess, "Popen", fail)

    low, high = mesh_bounds_and_overlaps({"cube": size}, {"cube": geometry}, poses)

    assert low == pytest.approx((-0.1, -0.1, 0.0))
    assert high == pytest.approx((1.1, 0.1, 0.2))


def test_one_worker_covers_every_candidate_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three mutually overlapping instances are one call, not three."""
    size = (0.2, 0.2, 0.2)
    geometry = _box(size)
    poses = {
        name: MeshPose("cube", (offset, 0.0, 0.1), _IDENTITY)
        for name, offset in (("a", 0.0), ("b", 0.05), ("c", 0.1))
    }
    started: list[Any] = []
    original = subprocess.Popen

    def counting(*args: Any, **kwargs: Any) -> Any:
        started.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", counting)

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps({"cube": size}, {"cube": geometry}, poses)

    assert len(started) == 1


def _patch_worker(monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    """Replace the worker script with a short script that emits ``body``."""
    worker = Path(assembly_collision.__file__).with_name("assembly_collision_worker.py")
    monkeypatch.setattr(assembly_collision, "worker_command", lambda profile, workspace: [
        sys.executable, "-I", "-c", body,
    ])
    assert worker.is_file()


def test_a_worker_crash_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_worker(monkeypatch, "import sys; sys.exit(3)")

    with pytest.raises(MeshCollisionError, match="no result"):
        _overlapping_pair()


def test_a_worker_deadline_fails_closed_and_kills_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_worker(monkeypatch, "import time; time.sleep(60)")
    monkeypatch.setattr(assembly_collision, "_WORKER_DEADLINE_SECONDS", 0.5)

    with pytest.raises(MeshCollisionError, match="did not finish"):
        _overlapping_pair()


def test_a_malformed_worker_result_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_worker(monkeypatch, "print('{\"status\": \"maybe\"}')")

    with pytest.raises(MeshCollisionError, match="invalid result"):
        _overlapping_pair()


def test_a_non_json_worker_result_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_worker(monkeypatch, "print('not json')")

    with pytest.raises(MeshCollisionError, match="invalid result"):
        _overlapping_pair()


def test_an_oversized_worker_result_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_worker(monkeypatch, "import sys; sys.stdout.write('x' * 10_000_000)")

    with pytest.raises(MeshCollisionError, match="oversized"):
        _overlapping_pair()


def test_a_worker_exit_after_a_verdict_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    # A verdict followed by a non-zero exit is ambiguous: never trust it.
    _patch_worker(
        monkeypatch,
        "import sys; print('{\"status\": \"ok\", \"violation\": null}'); sys.exit(4)",
    )

    with pytest.raises(MeshCollisionError, match="exited with code 4"):
        _overlapping_pair()


def test_worker_kernel_errors_keep_the_public_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A closed-surface kernel rejection must read like the previous in-process
    # message, naming the design that failed.
    _patch_worker(
        monkeypatch,
        "print('{\"status\": \"error\", \"code\": \"design\", \"first\": \"cube\", "
        "\"second\": null, \"detail\": \"ManifoldError: Not manifold\"}')",
    )

    with pytest.raises(MeshCollisionError, match="'cube' is not a closed"):
        _overlapping_pair()


def test_worker_reported_overlap_below_threshold_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The worker cannot widen the contract by inventing a smaller threshold.
    _patch_worker(
        monkeypatch,
        "print('{\"status\": \"ok\", \"violation\": {\"first\": \"one\", \"second\": \"two\", "
        "\"volume\": 1e-18, \"first_volume\": 1.0, \"second_volume\": 1.0}}')",
    )

    with pytest.raises(MeshCollisionError, match="below the contact threshold"):
        _overlapping_pair()


def test_the_worker_receives_no_ambient_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "SF_TEST_SECRET"
    monkeypatch.setenv(secret, "leaked-value")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    captured: dict[str, Any] = {}
    original = subprocess.Popen

    def capture(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", capture)

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        _overlapping_pair()

    env = captured["env"]
    assert secret not in env
    assert "OPENAI_API_KEY" not in env
    workspace = Path(captured["stdout"].name).parent
    assert Path(env["HOME"]) == workspace
    assert Path(env["TMPDIR"]) == workspace
    assert captured["cwd"] == workspace


def test_the_request_is_strict_json_and_bounded() -> None:
    sizes = {"cube": (0.2, 0.2, 0.2)}
    poses = {"one": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY)}

    with pytest.raises(assembly_collision_ipc.CollisionProtocolError, match="bounded JSON"):
        assembly_collision_ipc.dumps_bounded({"vertices": [[float("nan"), 0.0, 0.0]]})
    assert assembly_collision_ipc.loads_bounded(b'{"a": 1}') == {"a": 1}
    with pytest.raises(assembly_collision_ipc.CollisionProtocolError):
        assembly_collision_ipc.loads_bounded(b'{"a": NaN}')
    with pytest.raises(assembly_collision_ipc.CollisionProtocolError, match="exceeds"):
        assembly_collision_ipc.loads_bounded(b"{}", limit=1)
    assert sizes and poses


def test_the_request_contract_rejects_out_of_bounds_documents() -> None:
    base = {
        "version": assembly_collision_ipc.PROTOCOL_VERSION,
        "contact_fraction": 1e-9,
        "designs": [{
            "part": "cube",
            "vertices": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
            "faces": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        }],
        "instances": [{"instance": "one", "part": "cube", "affine": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}],
        "pairs": [["one", "one"]],
    }
    assert assembly_collision_ipc.parse_request({**base, "pairs": []}).pairs == ()

    with pytest.raises(assembly_collision_ipc.CollisionProtocolError, match="itself"):
        assembly_collision_ipc.parse_request(base)
    with pytest.raises(assembly_collision_ipc.CollisionProtocolError, match="version"):
        assembly_collision_ipc.parse_request({**base, "version": 2})
    with pytest.raises(assembly_collision_ipc.CollisionProtocolError, match="unexpected field"):
        assembly_collision_ipc.parse_request({**base, "shell": "rm -rf /"})
    with pytest.raises(assembly_collision_ipc.CollisionProtocolError, match="finite"):
        assembly_collision_ipc.parse_request({
            **base,
            "instances": [{"instance": "one", "part": "cube",
                           "affine": [[float("inf"), 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}],
        })
    with pytest.raises(assembly_collision_ipc.CollisionProtocolError, match="index outside"):
        assembly_collision_ipc.parse_request({
            **base,
            "designs": [{**base["designs"][0], "faces": [[0, 1, 99]]}],
        })


def test_isolation_reports_the_os_mode_it_actually_applied() -> None:
    import shapeforge.assembly_collision_sandbox as sandbox

    confined = sandbox.IsolationProfile(sandbox.MACOS_SANDBOX, "denies network and writes")
    assert confined.os_sandboxed
    assert "OS-confined" in confined.describe()

    unconfined = sandbox.IsolationProfile(sandbox.PROCESS_ONLY, "bwrap is not installed")
    assert not unconfined.os_sandboxed
    assert "NOT OS-confined" in unconfined.describe()


def test_an_unimplemented_platform_reports_process_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import shapeforge.assembly_collision_sandbox as sandbox

    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    monkeypatch.setattr(sandbox, "_probed", None)
    monkeypatch.setattr(sandbox, "_logged", set())

    profile = sandbox.isolation_profile(tmp_path)

    assert profile.mode == sandbox.PROCESS_ONLY
    assert not profile.os_sandboxed
    assert "NOT OS-confined" in profile.describe()


def test_a_failed_confinement_probe_falls_back_explicitly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import shapeforge.assembly_collision_sandbox as sandbox

    monkeypatch.setattr(sandbox, "_probed", None)
    monkeypatch.setattr(sandbox, "_probe_macos", lambda: None)
    monkeypatch.setattr(sandbox.sys, "platform", "darwin")
    profile = sandbox.isolation_profile(tmp_path)

    assert profile.mode == sandbox.PROCESS_ONLY
    assert "probe failed" in profile.detail


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS Seatbelt")
def test_native_workspace_denies_external_data_and_network(tmp_path: Path) -> None:
    import shapeforge.assembly_collision_sandbox as sandbox

    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    outside = tmp_path / "private.txt"
    outside.write_text("private", encoding="utf-8")
    profile = sandbox.isolation_profile(workspace)
    if not profile.os_sandboxed:
        pytest.skip(profile.detail)
    command = sandbox.worker_command(profile, workspace)[:-1]
    script = """
import pathlib, socket, sys
import manifold3d

outside, workspace = map(pathlib.Path, sys.argv[1:])
(workspace / "allowed.txt").write_text("ok")
operations = {
    "read": outside.read_bytes,
    "write": lambda: outside.write_bytes(b"bad"),
    "network": lambda: socket.create_connection(("127.0.0.1", 1), timeout=1),
}
for name, operation in operations.items():
    try:
        operation()
    except PermissionError:
        continue
    raise SystemExit(f"sandbox allowed {name}")
"""
    result = subprocess.run(
        [*command, "-c", script, str(outside), str(workspace)],
        cwd=workspace, capture_output=True, timeout=5, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (workspace / "allowed.txt").read_text() == "ok"


def test_worker_reports_each_limit_only_when_the_os_accepted_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shapeforge import assembly_collision_worker as worker

    # Never apply real rlimits inside pytest: fake the resource module instead.
    accepted: list[int] = []

    class FakeResource:
        RLIMIT_CPU, RLIMIT_FSIZE, RLIMIT_CORE, RLIMIT_AS = 0, 1, 2, 3
        RLIM_INFINITY = -1

        @staticmethod
        def getrlimit(which: int) -> tuple[int, int]:
            return -1, -1

        @staticmethod
        def setrlimit(which: int, values: tuple[int, int]) -> None:
            if which == FakeResource.RLIMIT_AS:  # macOS-style refusal
                raise ValueError("current limit exceeds maximum limit")
            accepted.append(which)

    monkeypatch.setattr(worker, "resource", FakeResource)

    limits = worker.apply_limits()

    assert limits == {"cpu": True, "memory": False, "file": True, "core": True}
    assert FakeResource.RLIMIT_AS not in accepted


def test_worker_detail_is_truncated_to_the_parent_contract() -> None:
    from shapeforge import assembly_collision_worker as worker

    payload = worker._error("design", "part", None, "x" * 5000)

    assert len(payload["detail"]) == assembly_collision_ipc.MAX_DETAIL_LENGTH
    assert payload["first"] == "part"


def test_worker_refuses_an_oversized_request_without_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shapeforge import assembly_collision_worker as worker

    class Stdin:
        buffer = io.BytesIO(b"{" + b"x" * 100)

    monkeypatch.setattr(worker.sys, "stdin", Stdin)

    assert worker._read_request(50) is None


def test_worker_refuses_a_non_object_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shapeforge import assembly_collision_worker as worker

    class Stdin:
        buffer = io.BytesIO(b"[1, 2, 3]")

    monkeypatch.setattr(worker.sys, "stdin", Stdin)

    assert worker._read_request(1000) is None


def _overlapping_pair() -> None:
    size = (0.2, 0.2, 0.2)
    poses = {
        "one": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
        "two": MeshPose("cube", (0.05, 0.0, 0.1), _IDENTITY),
    }
    mesh_bounds_and_overlaps({"cube": size}, {"cube": _box(size)}, poses)


def _request(designs: dict[str, Any], instances: list[dict[str, Any]], pairs: list[list[str]]) -> Any:
    return assembly_collision_ipc.parse_request({
        "version": assembly_collision_ipc.PROTOCOL_VERSION,
        "contact_fraction": 1e-9,
        "designs": list(designs.values()),
        "instances": instances,
        "pairs": pairs,
    })


_CUBE_VERTICES = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
_CUBE_FACES = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
               [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]
_IDENTITY_AFFINE = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def test_worker_evaluate_separates_touching_from_overlapping_cubes() -> None:
    from shapeforge import assembly_collision_worker as worker

    design = {"part": "cube", "vertices": _CUBE_VERTICES, "faces": _CUBE_FACES}

    touching = worker.evaluate(_request(
        {"cube": design},
        [{"instance": "a", "part": "cube", "affine": _IDENTITY_AFFINE},
         {"instance": "b", "part": "cube", "affine": [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]]}],
        [["a", "b"]],
    ))
    assert touching == {"status": "ok", "violation": None}

    overlapping = worker.evaluate(_request(
        {"cube": design},
        [{"instance": "a", "part": "cube", "affine": _IDENTITY_AFFINE},
         {"instance": "b", "part": "cube", "affine": [[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0]]}],
        [["a", "b"]],
    ))
    assert overlapping["status"] == "ok"
    assert overlapping["violation"]["volume"] == pytest.approx(0.5)  # type: ignore[index]


def test_worker_evaluate_reports_an_open_design_as_a_kernel_failure() -> None:
    from shapeforge import assembly_collision_worker as worker

    # The worker is the trust boundary, so it must classify a broken solid
    # itself even though the parent validates geometry elsewhere.
    open_design = {"part": "cube", "vertices": _CUBE_VERTICES, "faces": _CUBE_FACES[:-1]}
    outcome = worker.evaluate(_request(
        {"cube": open_design},
        [{"instance": "a", "part": "cube", "affine": _IDENTITY_AFFINE},
         {"instance": "b", "part": "cube", "affine": _IDENTITY_AFFINE}],
        [["a", "b"]],
    ))

    assert outcome["status"] == "error"
    assert outcome["code"] == "design"
    assert outcome["first"] == "cube"


def test_worker_evaluate_rejects_a_flat_design_with_zero_volume() -> None:
    from shapeforge import assembly_collision_worker as worker

    # A degenerate but topologically closed solid has no positive volume. It is
    # only built when a pair needs it, which is the lazy-solid contract.
    flat = {"part": "flat", "vertices": [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            "faces": [[0, 2, 1], [1, 2, 3], [0, 1, 2], [1, 3, 2]]}
    cube = {"part": "cube", "vertices": _CUBE_VERTICES, "faces": _CUBE_FACES}
    outcome = worker.evaluate(_request(
        {"flat": flat, "cube": cube},
        [{"instance": "a", "part": "flat", "affine": _IDENTITY_AFFINE},
         {"instance": "b", "part": "cube", "affine": _IDENTITY_AFFINE}],
        [["a", "b"]],
    ))

    assert outcome["status"] == "error"
    assert outcome["code"] == "volume"
    assert outcome["first"] == "flat"


def test_confinement_probe_treats_a_refusal_as_unconfined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused sandbox must yield ``process``, never a silent half-mode."""
    import shapeforge.assembly_collision_sandbox as sandbox

    monkeypatch.setattr(sandbox, "subprocess", subprocess)
    monkeypatch.setattr(sandbox, "_PROBE_DEADLINE_SECONDS", 30.0)
    monkeypatch.setattr(sandbox.sys, "platform", "darwin")
    refused = sandbox.IsolationProfile(sandbox.PROCESS_ONLY, "refused")

    real_run = subprocess.run

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("sandbox refused")

    monkeypatch.setattr(sandbox.subprocess, "run", refuse)
    monkeypatch.setattr(sandbox, "_probe_macos", lambda: None)
    monkeypatch.setattr(sandbox, "_probed", None)

    try:
        assert sandbox._probe_runs([], Path(".")) is False
    finally:
        monkeypatch.setattr(sandbox.subprocess, "run", real_run)

    assert refused.os_sandboxed is False
    assert "NOT OS-confined" in refused.describe()


def test_an_unsafe_workspace_path_downgrades_the_macos_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A path that could break the S-expression profile must not be embedded."""
    import shapeforge.assembly_collision_sandbox as sandbox

    monkeypatch.setattr(
        sandbox, "_probed", sandbox.IsolationProfile(sandbox.MACOS_SANDBOX, "probed")
    )
    unsafe = tmp_path / 'quote"in"name'

    profile = sandbox.isolation_profile(unsafe)

    assert profile.mode == sandbox.PROCESS_ONLY
    assert "cannot be embedded" in profile.detail
    assert not sandbox._profile_path_safe(unsafe)


def test_a_request_that_exceeds_its_byte_budget_fails_before_any_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parent must refuse an oversized request instead of spawning."""
    started: list[Any] = []
    monkeypatch.setattr(
        assembly_collision, "dumps_bounded",
        lambda payload, **kwargs: (_ for _ in ()).throw(
            assembly_collision_ipc.CollisionProtocolError("request exceeds 8 bytes")
        ),
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(a))

    with pytest.raises(MeshCollisionError, match="not bounded"):
        _overlapping_pair()

    assert started == []


def test_a_worker_failure_result_is_reported_not_treated_as_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_worker(
        monkeypatch,
        "print('{\"status\": \"error\", \"code\": \"intersect\", \"first\": \"a\", "
        "\"second\": \"b\", \"detail\": \"ManifoldError: kernel abort\"}')",
    )

    with pytest.raises(MeshCollisionError, match="cannot test instances 'a' and 'b'"):
        _overlapping_pair()


def test_an_unknown_worker_failure_code_still_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_worker(
        monkeypatch,
        "print('{\"status\": \"error\", \"code\": \"unmapped\", \"first\": null, "
        "\"second\": null, \"detail\": null}')",
    )

    with pytest.raises(MeshCollisionError, match="unmapped"):
        _overlapping_pair()

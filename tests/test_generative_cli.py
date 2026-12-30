"""Tests for the ``shapeforge generative`` CLI using a fake Blender daemon."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.assets import AssetDatabase
from shapeforge.core import Part
from shapeforge.llm_clients import LLMClient, LLMError
from shapeforge.mesh_spec import MeshSpec
from shapeforge.orchestrator import Orchestrator
from shapeforge.profile_spec import ProfileSpec
from shapeforge.structures.furniture import Bed


class FakeDaemon:
    """Minimal daemon surface used by the generative renderer."""

    def __init__(
        self, fail_render: bool = False, fail_export: str | None = None,
        export_content: bytes = b"x" * 200,
    ) -> None:
        self.is_running = False
        self.fail_render = fail_render
        self.fail_export = fail_export
        self.export_content = export_content
        self.calls: list[str] = []

    async def start_daemon(self, blender_executable: str = "blender", **kwargs: Any) -> None:
        self.is_running = True

    async def stop_daemon(self, timeout: float = 5.0) -> None:
        self.is_running = False

    async def call(self, method: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        params = dict(params or {})
        self.calls.append(method)
        if method == "add_family":
            return {"object_id": params.get("name"), "mesh_count": 2}
        if method == "render":
            if self.fail_render:
                raise RuntimeError("render exploded")
            Path(params["output_path"]).write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 200)
            return {"success": True}
        if method == "export":
            Path(params["path"]).write_bytes(self.export_content)
            if params.get("format") == self.fail_export:
                raise RuntimeError(f"{self.fail_export} export failed after partial output")
            return {"path": params["path"], "format": params.get("format")}
        return {"success": True}


def install_orchestrator(monkeypatch: pytest.MonkeyPatch, daemon: FakeDaemon) -> None:
    from photo_to_3d.config import BlenderConfig

    monkeypatch.setattr(BlenderConfig, "resolve_executable", lambda self: Path("/fake/blender"))
    monkeypatch.setattr(
        cli,
        "Orchestrator",
        lambda llm_client=None: Orchestrator(
            llm_client=llm_client, daemon_client=daemon, asset_database=AssetDatabase()
        ),
    )


def test_generative_cli_plans_and_renders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    daemon = FakeDaemon()
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, daemon)

    output = tmp_path / "scene_out"
    code = cli.main([
        "generative", "wooden table with four chairs",
        "--deterministic", "--deterministic-reason", "comparison",
        "--area", "5x5m",
        "--seed", "3",
        "-o", str(output),
        "--resolution", "320x240",
        "--samples", "4",
        "--engine", "WORKBENCH",
        "--no-ground",
        "--blender", "/fake/blender",
    ])

    assert code == 0
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["planning"]["mode"] == "deterministic"
    assert report["planning"]["reason"] == "comparison"
    assert report["planning"]["attempts"] == 0
    assert report["plan"]["nodes"]
    assert report["modeler"]["object_count"] == 5
    assert report["layout"]["object_count"] == 5
    assert report["layout"]["validated"] is True
    spec = json.loads(Path(report["outputs"]["spec"]).read_text(encoding="utf-8"))
    assert report["outputs"]["spec"] == str(output / "scene_spec.json")
    table = next(node for node in spec["plan"]["nodes"] if node["family"] == "table")
    assert table["params"]["depth"] == pytest.approx(0.9)
    assert spec["layout_rules"]["seed"] == 3
    for key in ("render", "glb", "blend"):
        path = Path(report["outputs"][key])
        assert path.is_file()
        assert path.stat().st_size > 0
    assert daemon.is_running is False
    assert "render" in daemon.calls
    assert "Planned" in capsys.readouterr().out


def test_failed_repeat_does_not_replace_previous_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "reused"
    arguments = [
        "generative", "one table", "--deterministic", "--area", "4x4m",
        "--samples", "1", "--resolution", "64x64", "--blender", "/fake/blender",
        "-o", str(output),
    ]
    install_orchestrator(monkeypatch, FakeDaemon(export_content=b"original"))
    assert cli.main(arguments) == 0
    first = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    previous = {key: Path(first["outputs"][key]) for key in ("render", "glb", "blend")}
    previous_spec = Path(first["outputs"]["spec"]).read_bytes()

    install_orchestrator(monkeypatch, FakeDaemon(
        fail_export="BLEND", export_content=b"partial",
    ))
    assert cli.main(arguments) == 1

    failed = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["failed_step"] == "Render & Export"
    assert all(failed["outputs"][key] is None for key in ("render", "glb", "blend", "spec"))
    for key, path in previous.items():
        assert path.is_file()
        if key != "render":
            assert path.read_bytes() == b"original"
    assert Path(first["outputs"]["spec"]).read_bytes() == previous_spec
    attempts = list((output / "attempts").glob("attempt-*"))
    assert len(attempts) == 2
    failed_attempt = next(path for path in attempts if path != previous["glb"].parent)
    assert str(failed_attempt) in failed["error"]
    assert (failed_attempt / "scene.blend").read_bytes() == b"partial"


def test_rebuild_replays_the_saved_layout_without_an_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, FakeDaemon())

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A saved specification must not open an LLM client")

    monkeypatch.setattr(cli, "create_llm_client", forbidden)
    assert cli.main(["generative", "a table and four chairs in a 5x4 room", "--deterministic",
                     "--seed", "13", "-o", "original"]) == 0
    assert cli.main(["rebuild", "original/scene_spec.json", "-o", "replayed"]) == 0
    first = json.loads(Path("original/generative_report.json").read_text(encoding="utf-8"))
    replayed = json.loads(Path("replayed/generative_report.json").read_text(encoding="utf-8"))
    assert replayed["layout"]["scene_spec"] == first["layout"]["scene_spec"]
    assert replayed["render"]["settings"] == first["render"]["settings"]
    assert replayed["planning"]["attempts"] == 0


def test_generative_cli_writes_failed_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    daemon = FakeDaemon(fail_render=True)
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, daemon)

    output = tmp_path / "failed_out"
    code = cli.main([
        "generative", "wooden table",
        "--deterministic",
        "--area", "4x4m",
        "-o", str(output),
        "--resolution", "64x64",
        "--samples", "1",
        "--blender", "/fake/blender",
    ])

    assert code == 1
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert "render exploded" in report["error"]
    assert report["failed_step"] == "Render & Export"
    assert report["outputs"]["spec"] is None
    assert "Generative pipeline failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--resolution", "bad"],
        ["--area", "oops"],
        ["--samples", "0"],
    ],
)
def test_generative_cli_rejects_invalid_values(tmp_path: Path, extra: list[str]) -> None:
    assert cli.main(["generative", "x", "-o", str(tmp_path / "out"), *extra]) == 2


def test_generative_cli_rejects_bad_constraints(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{bad", encoding="utf-8")
    assert cli.main(["generative", "x", "--constraints", str(invalid), "-o", str(tmp_path / "out")]) == 2

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    assert cli.main(["generative", "x", "--constraints", str(array), "-o", str(tmp_path / "out")]) == 2


def test_generative_cli_requires_api_key_for_cloud_provider(tmp_path: Path) -> None:
    code = cli.main(["generative", "x", "--provider", "openai", "-o", str(tmp_path / "out")])
    assert code == 2


class ScriptedLLM(LLMClient):
    def __init__(self, *responses: str | LLMError) -> None:
        self.responses = iter(responses)

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        value = next(self.responses)
        if isinstance(value, LLMError):
            raise value
        return {"model": "reported-model", "choices": [{"message": {"content": value}}]}


def _headboard_payload() -> dict[str, Any]:
    outline = ((0, 0), (1, 0), (1, 0.35), (0.25, 1), (0, 0.62))
    vertices = [[x, y, z] for y in (0, 1) for x, z in outline]
    faces = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [5, 7, 6], [5, 8, 7], [5, 9, 8]]
    for i in range(5):
        j = (i + 1) % 5
        faces.extend(([j, i, i + 5], [j, i + 5, j + 5]))
    return {"part": "headboard", "vertices": vertices, "faces": faces}


@pytest.mark.parametrize(("fault", "error"), [
    ("nan", "finite"), ("bounds", "outside normalized bounds"), ("index", "references vertex"),
    ("degenerate", "degenerate"), ("open", "not closed"), ("winding", "orientation"),
    ("intersecting", "self-intersection"), ("budget", "maximum"),
])
def test_headboard_mesh_rejects_bad_geometry(fault: str, error: str) -> None:
    mesh = _headboard_payload()
    vertices, faces = mesh["vertices"], mesh["faces"]
    if fault == "nan":
        vertices[0][0] = float("nan")
    elif fault == "bounds":
        vertices[0][0] = -0.02
    elif fault == "index":
        faces[0][0] = 100
    elif fault == "degenerate":
        faces[0][0] = faces[0][1]
    elif fault == "open":
        faces.pop()
    elif fault == "winding":
        faces[0].reverse()
    elif fault == "intersecting":
        for offset in (0, 5):
            vertices[3 + offset][0] = 0
            vertices[4 + offset][0] = 0.9
    elif fault == "budget":
        vertices.extend([[0, 0, 0]] * 65)
    with pytest.raises(ValueError, match=error):
        MeshSpec.from_dict(mesh)


def test_headboard_repair_and_offline_resize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, FakeDaemon())
    mesh = _headboard_payload()
    open_mesh = {**mesh, "faces": mesh["faces"][:-1]}
    provider = ScriptedLLM(
        '{"nodes":[{"id":"bed","family":"bed","params":{"width":1.6}}]}',
        json.dumps(open_mesh), json.dumps(mesh), '{"assignments":[]}',
    )
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)
    assert cli.main(["generative", "an asymmetric bed headboard", "--headboard", "mesh", "-o", "made"]) == 0
    report = json.loads(Path("made/generative_report.json").read_text())
    geometry = report["geometry"]
    assert geometry["attempts"] == 2
    assert "not closed" in geometry["validation_errors"][0]
    assert geometry["parts"] == [{
        "node": "bed", "part": "headboard", "source": "llm", "vertex_count": 10, "face_count": 16,
    }]
    spec = json.loads(Path("made/scene_spec.json").read_text())
    params = spec["plan"]["nodes"][0]["params"]
    assert params["headboard_mesh"] == mesh
    params["width"] = 1.8
    edited = Path("edited.json")
    edited.write_text(json.dumps(spec))
    # The scripted model has no responses left; rebuild must not call it.
    assert cli.main(["rebuild", str(edited), "-o", "replayed"]) == 0
    replayed = json.loads(Path("replayed/generative_report.json").read_text())
    part = replayed["layout"]["scene_spec"]["objects"][0]
    assert part["params"]["headboard_mesh"] == mesh
    assert part["local_bounds"]["max"][0] - part["local_bounds"]["min"][0] == pytest.approx(1.8)
    assert replayed["planning"]["attempts"] == replayed["materials"]["attempts"] == 0


@pytest.mark.parametrize("reply", ['{"part":"frame","vertices":[],"faces":[]}', "x" * 16_385, '{"use_default":true}'])
def test_headboard_failure_does_not_export_stock_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, FakeDaemon())
    provider = ScriptedLLM('{"nodes":[{"id":"bed","family":"bed"}]}', "invalid mesh", reply, reply)
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)
    assert cli.main(["generative", "one bed with a sloping headboard", "--headboard", "mesh", "-o", "failed"]) == 1
    report = json.loads(Path("failed/generative_report.json").read_text())
    assert report["failed_step"] == "Geometry Detail"
    assert report["geometry"]["attempts"] == 3
    assert all(report["outputs"][key] is None for key in ("blend", "glb", "render", "spec"))


def test_floor_position_is_repaired_before_detailing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    bad = '{"nodes":[{"id":"bed","family":"bed","placement":{"mode":"floor","position":[0,0,0]}}]}'
    good = '{"nodes":[{"id":"bed","family":"bed","placement":{"mode":"floor","position":[0,0]}}]}'
    provider = ScriptedLLM(bad, good, json.dumps(_headboard_payload()), '{"assignments":[]}')
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)
    assert cli.main(["generative", "one bed", "--headboard", "mesh", "--plan-only", "-o", "made"]) == 0
    report = json.loads(Path("made/generative_report.json").read_text())
    assert report["planning"]["attempts"] == 2
    assert "floor position must have 2 components" in report["planning"]["validation_errors"][0]
    assert report["geometry"]["attempts"] == 1


def _profile_payload(**overrides: object) -> dict[str, object]:
    return {
        "part": "headboard", "outline": [[0, 0], [1, 0], [1, 0.6], [0.2, 1], [0, 0.75]],
        "thickness": 0.045, "bevel": 0.002, **overrides,
    }


@pytest.mark.parametrize(("invalid", "error"), [
    ({"outline": [[0, 0], [1, 0], [0, 1], [1, 1]]}, "self-intersects"),
    ({"bevel": 0.023}, "half the thickness"),
    ({"thickness": 0.08}, "mounting pocket"),
    ({"outline": [[0, 0], [1, 0], [1, 0.7], [0.998, 0.702], [0.5, 1], [0, 0.7]]}, "adjacent outline edges"),
    ({"outline": [[0, 0], [1, 0], [1, 0.7], [0.5, 0.9], [0, 0.7]]}, "reach Z=1"),
])
def test_invalid_profile_is_not_exported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: dict[str, object], error: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, FakeDaemon())
    reply = json.dumps(_profile_payload(**invalid))
    llm = ScriptedLLM('{"nodes":[{"id":"bed","family":"bed"}]}', reply, reply, reply)
    monkeypatch.setattr(cli, "create_llm_client", lambda *_args, **_kwargs: llm)
    assert cli.main(["generative", "an oak bed", "--headboard", "profile", "-o", "failed"]) == 1
    report = json.loads(Path("failed/generative_report.json").read_text())
    assert report["geometry"]["attempts"] == 3
    assert error in report["geometry"]["validation_errors"][0]
    assert all(report["outputs"][key] is None for key in ("blend", "glb", "render", "spec"))


def test_profile_repair_and_offline_resize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, FakeDaemon())
    profile = _profile_payload()
    llm = ScriptedLLM(
        '{"nodes":[{"id":"bed","family":"bed"}]}',
        json.dumps({**profile, "thickness": 0.07}), json.dumps(profile), '{"assignments":[]}',
    )
    monkeypatch.setattr(cli, "create_llm_client", lambda *_args, **_kwargs: llm)
    assert cli.main(["generative", "a sloped headboard", "--headboard", "profile", "-o", "made"]) == 0
    spec = json.loads(Path("made/scene_spec.json").read_text())
    report = json.loads(Path("made/generative_report.json").read_text())
    assert report["geometry"]["mode"] == "profile"
    assert report["geometry"]["attempts"] == 2
    assert "mounting pocket" in report["geometry"]["validation_errors"][0]
    params = spec["plan"]["nodes"][0]["params"]
    assert params["headboard_profile"] == profile
    resized = {**profile, "thickness": 0.032}
    params.update(width=1.8, headboard_profile=resized)
    edited = Path("edited.json")
    edited.write_text(json.dumps(spec))
    assert cli.main(["rebuild", str(edited), "-o", "replayed"]) == 0
    replayed = json.loads(Path("replayed/generative_report.json").read_text())
    assert replayed["planning"]["attempts"] == replayed["materials"]["attempts"] == 0
    obj = replayed["layout"]["scene_spec"]["objects"][0]
    assert obj["params"]["headboard_profile"] == resized
    profile_bed = Bed(width=1.8, headboard_profile=ProfileSpec.from_dict(resized))
    baseline = Bed(width=1.8)
    panel, stock = profile_bed.compose()[1], baseline.compose()[1]
    assert isinstance(panel, Part) and isinstance(stock, Part)
    coords = list(zip(*panel.mesh.vertices, strict=True))
    assert [v for axis in coords for v in (min(axis), max(axis))] == pytest.approx([-0.9, 0.9, -0.016, 0.016, 0, 0.7])
    assert panel.grain_axis == stock.grain_axis
    assert profile_bed.compose()[2:] == baseline.compose()[2:]


@pytest.mark.parametrize("bevel", [0.0, 0.002])
def test_concave_profile_keeps_a_closed_mesh_and_full_attachment(bevel: float) -> None:
    data = _profile_payload(outline=[[0, 0], [1, 0], [1, 1], [0.5, 0.6], [0, 1], [0, 0]], bevel=bevel)
    spec = ProfileSpec.from_dict(data)
    mesh = spec.build(1.6, 0.8)
    edges = [(i, f[(k + 1) % len(f)]) for f in mesh.faces for k, i in enumerate(f)]
    assert len(edges) == len(set(edges))
    assert set(edges) == {(b, a) for a, b in edges}
    bottom = [f for f in mesh.faces if all(mesh.vertices[i][2] == 0 for i in f)]
    assert {mesh.vertices[i] for f in bottom for i in f} >= {
        (x, y, 0.0) for x in (-0.8, 0.8) for y in (-0.0225, 0.0225)
    }
    assert max(z for x, _, z in mesh.vertices if x == 0) < 0.8


def test_model_planning_repairs_and_instantiates_without_blender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    constraints = {"area": {"width": 5, "depth": 4}, "params": {"table": {"width": "120cm"}}}
    constraints_file = tmp_path / "constraints.json"
    constraints_file.write_text(json.dumps(constraints), encoding="utf-8")
    response = {"nodes": [{"id": "dining", "family": "table", "role": "furniture"}]}
    provider = ScriptedLLM("not JSON", json.dumps(response), '{"assignments":[]}')
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)

    code = cli.main([
        "generative", "one dining table", "--provider", "llamacpp", "--model", "local-fixture",
        "--constraints", str(constraints_file), "--plan-only", "--blender", "/missing", "-o", "scene",
    ])

    assert code == 0
    report = json.loads(Path("scene/generative_report.json").read_text(encoding="utf-8"))
    planning = report["planning"]
    assert report["status"] == "ok"
    assert planning["mode"] == "llm"
    assert planning["provider"] == "llamacpp"
    assert planning["requested_model"] == "local-fixture"
    assert planning["response_model"] == "reported-model"
    assert planning["attempts"] == 2
    assert "JSON" in planning["validation_errors"][0]
    assert report["constraints"] == constraints
    assert report["modeler"]["scene_spec"]["objects"][0]["params"]["width"] == pytest.approx(1.2)
    assert report["modeler"]["object_count"] == 1
    assert report["outputs"]["glb"] is None
    assert report["materials"]["attempts"] == 1


def test_model_assigns_only_unlocked_materials_and_rebuild_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    daemon = FakeDaemon()
    install_orchestrator(monkeypatch, daemon)
    constraints = Path("constraints.json")
    constraints.write_text(json.dumps({"params": {"table": {"width": 1.2, "leg_material": "steel"}}}))
    plan = {"nodes": [{"id": "table", "family": "table", "params": {"material": "#ff0000"}, "count": 2}]}
    selections = {"assignments": [
        {"node": "table", "role": "top", "preset": "oak_oiled_v1"},
        {"node": "table", "role": "legs", "preset": "black_powder_coat_v1"},
    ]}
    provider = ScriptedLLM(json.dumps(plan), '{"assignments":[{"node":"table","role":"bad","preset":"oak"}]}',
                          json.dumps(selections))
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)
    assert cli.main(["generative", "Two oak tables with steel legs", "--provider", "llamacpp",
                     "--constraints", str(constraints), "-o", "made"]) == 0
    report = json.loads(Path("made/generative_report.json").read_text())
    materials = report["materials"]
    assert materials["attempts"] == 2
    assert "unknown material target" in materials["validation_errors"][0]
    assert {item["role"]: (item["preset"], item["source"]) for item in materials["assignments"]} == {
        "top": ("oak_oiled_v1", "model"), "legs": ("steel", "explicit"),
    }
    made = report["layout"]["scene_spec"]["objects"]
    assert len(made) == 2
    assert all(
        obj["params"]["top_material"] == "oak_oiled_v1" and obj["params"]["leg_material"] == "steel"
        and obj["params"]["material"] == "oak" and obj["params"]["width"] == pytest.approx(1.2)
        for obj in made
    )
    assert cli.main(["rebuild", "made/scene_spec.json", "-o", "replayed"]) == 0
    replayed = json.loads(Path("replayed/generative_report.json").read_text())
    assert replayed["materials"]["attempts"] == 0
    assert replayed["layout"]["scene_spec"]["objects"] == made


def test_fully_constrained_materials_need_no_second_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    constraints = Path("constraints.json")
    constraints.write_text(json.dumps({"params": {"table": {"material": "walnut", "leg_material": "steel"}}}))
    provider = ScriptedLLM('{"nodes":[{"id":"table","family":"table"}]}')
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)
    assert cli.main(["generative", "an oak table", "--constraints", str(constraints),
                     "--plan-only", "-o", "made"]) == 0
    report = json.loads(Path("made/generative_report.json").read_text())
    assert report["materials"]["attempts"] == 0
    assert {item["role"]: item["preset"] for item in report["materials"]["assignments"]} == {
        "top": "walnut", "legs": "steel",
    }


@pytest.mark.parametrize("mode", ["mesh", "profile"])
@pytest.mark.parametrize("custom_shape", [False, True])
def test_bed_headboard_and_duvet_get_independent_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, custom_shape: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, FakeDaemon())
    constraints = Path("constraints.json")
    constraints.write_text(json.dumps({"params": {"bed": {"material": "walnut"}}}))
    detail = _headboard_payload() if mode == "mesh" else _profile_payload()
    if not custom_shape:
        detail = {"use_default": True}
    choices = {"assignments": [
        {"node": "bed", "role": "headboard", "preset": "oak_oiled_v1", "color": None if custom_shape else ""},
        {"node": "bed", "role": "duvet", "preset": "fabric", "color": "#b02a37"},
    ]}
    llm = ScriptedLLM('{"nodes":[{"id":"bed","family":"bed","params":{"width":0.9}}]}',
                      json.dumps(detail), json.dumps(choices))
    monkeypatch.setattr(cli, "create_llm_client", lambda *_args, **_kwargs: llm)
    prompt = "Односпальная кровать с дубовым изголовьем и красным одеялом"
    if custom_shape:
        prompt += ". Верхняя кромка изголовья опускается слева направо."
    assert cli.main(["generative", prompt,
                     "--headboard", mode, "--constraints", str(constraints), "-o", "made"]) == 0
    report = json.loads(Path("made/generative_report.json").read_text())
    assert report["geometry"]["parts"][0]["source"] == ("llm" if custom_shape else "standard")
    assert cli.main(["rebuild", "made/scene_spec.json", "-o", "replayed"]) == 0
    for output in ("made", "replayed"):
        spec = json.loads(Path(output, "scene_spec.json").read_text())
        params = spec["plan"]["nodes"][0]["params"]
        assert (params[f"headboard_{mode}"] is not None) is custom_shape
        bed = Bed(**params)
        parts = {p.name: p.material for p in bed.compose() if isinstance(p, Part)}
        assert parts["frame"] is not None and parts["frame"].name == "walnut"
        assert parts["headboard"] is not None and parts["headboard"].texture_set == "oak_veneer_01"
        assert parts["mattress"] is not None and parts["mattress"].name == "white"
        duvet = parts["duvet"]
        assert duvet is not None and duvet.name == "fabric" and duvet.roughness == 1
        assert duvet.color == pytest.approx((0.434154, 0.023153, 0.038204, 1))


@pytest.mark.parametrize(
    ("material_answer", "reason"),
    [
        ('{"refusal":"mother-of-pearl is unavailable"}', "mother-of-pearl is unavailable"),
        ('{"assignments":[{"node":"table","role":"top","preset":"fake_oak"}]}', "unknown material preset"),
        ('{"assignments":[{"node":"table","role":"top","preset":"wood","color":"red"}]}', "must be #RRGGBB"),
        (
            '{"assignments":[{"node":"table","role":"top","preset":"oak_oiled_v1","color":"#b02a37"}]}',
            "cannot override color of textured preset",
        ),
        (
            '{"assignments":[{"node":"table","role":"top","preset":"oak"},'
            '{"node":"table","role":"top","preset":"wood"}]}',
            "duplicate material assignment",
        ),
    ],
)
def test_material_stage_rejects_unsupported_or_invalid_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, material_answer: str, reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    provider = ScriptedLLM('{"nodes":[{"id":"table","family":"table"}]}', material_answer, material_answer)
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)
    assert cli.main(["generative", "table with a mother-of-pearl finish", "--plan-only", "-o", "failed"]) == 1
    report = json.loads(Path("failed/generative_report.json").read_text())
    assert report["failed_step"] == "Material Selection"
    assert reason in report["error"]
    assert report["outputs"]["glb"] is None


def test_default_model_unavailable_has_no_deterministic_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    unavailable = ScriptedLLM(LLMError("local model unavailable"))
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: unavailable)

    code = cli.main(["generative", "one wooden table", "--blender", "/missing", "-o", "failed"])

    assert code == 1
    report = json.loads(Path("failed/generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["failed_step"] == "Execution Planning"
    assert report["planning"]["mode"] == "llm"
    assert report["planning"]["provider"] == "local"
    assert report["planning"]["attempts"] == 1
    assert "local model unavailable" in report["error"]
    assert report["modeler"]["object_count"] is None
    assert "local model unavailable" in capsys.readouterr().err


def test_conflicting_area_sources_are_not_silently_overridden(tmp_path: Path) -> None:
    constraints = {"area": {"width": "6m", "depth": "4m"}}
    constraints_file = tmp_path / "constraints.json"
    constraints_file.write_text(json.dumps(constraints), encoding="utf-8")

    assert cli.main([
        "generative", "one table", "--constraints", str(constraints_file),
        "--area", "5x4m", "--plan-only", "-o", str(tmp_path),
    ]) == 2
    report = json.loads((tmp_path / "generative_report.json").read_text(encoding="utf-8"))
    assert report["constraints"] == constraints
    assert report["requested_area"] == {"width": 5.0, "depth": 4.0}
    assert report["planning"]["attempts"] == 0
    assert "conflicts with constraints.area.width" in report["error"]


def test_generative_does_not_export_with_blocked_circulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    daemon = FakeDaemon()
    install_orchestrator(monkeypatch, daemon)
    rules = tmp_path / "layout.json"
    rules.write_text(json.dumps({"circulation": [{"min": [-2.5, -2.5], "max": [2.5, 2.5]}]}), encoding="utf-8")
    output = tmp_path / "blocked"

    assert cli.main([
        "generative", "one table", "--deterministic", "--area", "5x5m",
        "--layout-rules", str(rules), "-o", str(output),
    ]) == 1
    assert daemon.calls == []
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["failed_step"] == "Layout Arrangement"
    assert report["layout"]["validated"] is False
    assert all(report["outputs"][key] is None for key in ("spec", "render", "glb", "blend"))
    assert not (output / "scene_spec.json").exists()
    assert not (output / "scene.glb").exists()


def test_rebuild_refuses_an_unsupported_spec_version(tmp_path: Path) -> None:
    spec = tmp_path / "scene_spec.json"
    spec.write_text('{"schema_version": 2}', encoding="utf-8")
    output = tmp_path / "rebuilt"

    assert cli.main(["rebuild", str(spec), "-o", str(output)]) == 2
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert "unsupported scene specification version: 2" in report["error"]
    assert report["outputs"]["spec"] is None

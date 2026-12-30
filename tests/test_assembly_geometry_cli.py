"""Tests for the ``shapeforge assembly-geometry`` CLI and its optional Blender preview."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.llm_clients import LLMError
from shapeforge.types import ExecutionContext, PipelineBranch

PLAN = {
    "name": "writing desk",
    "size_m": [1.2, 0.6, 0.75],
    "root": "top",
    "parts": [
        {"id": "top", "purpose": "work surface", "size_m": [1.2, 0.6, 0.04], "up": "+z", "front": "-y"},
        {"id": "leg", "purpose": "support", "size_m": [0.05, 0.05, 0.7], "up": "+z", "front": "-y"},
    ],
    "instances": [{"id": "top", "part": "top"}, {"id": "leg", "part": "leg"}],
    "joints": [{
        "parent": {"instance": "top", "anchor": "bottom"},
        "child": {"instance": "leg", "anchor": "top"},
    }],
}

TOP: dict[str, Any] = {
    "part_id": "top",
    "geometry": {
        "method": "mesh",
        "vertices_m": [[0, 0, 0], [0.2, 0, 0], [0, 0.1, 0], [0, 0, 0.04]],
        "faces": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    },
}
LEG: dict[str, Any] = {
    "part_id": "leg",
    "geometry": {
        "method": "procedural",
        "vertices_m": [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.4]],
        "faces": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        "operations": [{"op": "extrude", "distance": 0.4}],
    },
}


class FakeDaemon:
    """Minimal daemon surface used by the parts preview export."""

    def __init__(self, *, fail_export: bool = False, fail_bake: bool = False) -> None:
        self.is_running = False
        self.fail_export = fail_export
        self.fail_bake = fail_bake
        self.started: list[str] = []
        self.stopped = False
        self.calls: list[str] = []
        self.meshes: list[dict[str, Any]] = []
        self.isolation_status = {"mode": "assembly", "enforced": True}

    async def start_daemon(self, blender_executable: str = "blender", **kwargs: Any) -> None:
        self.started.append(blender_executable)
        self.is_running = True

    async def stop_daemon(self, timeout: float = 5.0) -> None:
        self.stopped = True
        self.is_running = False

    async def call(self, method: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        params = dict(params or {})
        self.calls.append(method)
        if method == "add_custom_mesh":
            self.meshes.append(params)
            return {"object_id": params["name"]}
        if method == "export":
            if self.fail_export:
                raise RuntimeError("BLEND export failed")
            Path(params["path"]).write_bytes(b"blend" * 20)
            return {"path": params["path"], "format": params.get("format")}
        if method == "export_part_materials_glb":
            if self.fail_bake:
                raise RuntimeError("normal bake failed")
            Path(params["path"]).write_bytes(b"glTF" * 20)
            return {"path": params["path"]}
        return {"success": True}


class FakeOrchestrator:
    def __init__(
        self,
        execution: ExecutionContext | None = None,
        *,
        daemon: FakeDaemon | None = None,
        error: Exception | None = None,
    ) -> None:
        self.execution = execution
        self.daemon_client = daemon or FakeDaemon()
        self.error = error
        self.calls: list[tuple[str, PipelineBranch | None, dict[str, Any] | None]] = []
        self.closed = False

    async def run(
        self, prompt: str, branch: PipelineBranch | None = None, context: dict[str, Any] | None = None,
    ) -> ExecutionContext:
        self.calls.append((prompt, branch, context))
        if self.error is not None:
            raise self.error
        assert self.execution is not None
        return self.execution

    async def aclose(self) -> None:
        self.closed = True


def install(monkeypatch: pytest.MonkeyPatch, orchestrator: FakeOrchestrator) -> None:
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: orchestrator)


def execution_with(
    *artifacts: dict[str, Any],
    geometry: dict[str, Any] | None = None,
    error: str | None = None,
) -> ExecutionContext:
    execution = ExecutionContext(
        session_id="s1", user_prompt="writing desk", branch=PipelineBranch.ASSEMBLY,
    )
    execution.artifacts["s1_planner"] = {"assembly_plan": PLAN}
    for index, artifact in enumerate(artifacts):
        execution.artifacts[f"s1_part_{index}"] = artifact
    execution.metadata["geometry"] = geometry or {
        artifact["part_id"]: {"attempts": 1, "validation_errors": []} for artifact in artifacts
    }
    execution.metadata["steps"] = [
        {"id": "s1_planner", "name": "Assembly Planning", "depends_on": [], "status": "completed"},
        *[
            {"id": f"s1_part_{index}", "name": f"Part Geometry: {artifact['part_id']}",
             "depends_on": ["s1_planner"], "status": "completed"}
            for index, artifact in enumerate(artifacts)
        ],
    ]
    if error:
        execution.metadata["error"] = error
        execution.metadata["failed_step"] = "Part Geometry: leg"
    return execution


def test_geometry_cli_runs_planner_and_parts_without_blender(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    execution = execution_with(TOP, LEG)
    orchestrator = FakeOrchestrator(execution)
    install(monkeypatch, orchestrator)
    monkeypatch.setattr(cli, "find_blender", lambda: pytest.fail("--no-blender must not autodetect Blender"))

    output = tmp_path / "geometry_out"
    code = cli.main(["assembly-geometry", "writing desk", "-o", str(output), "--no-blender"])

    assert code == 0
    assert orchestrator.calls == [
        ("writing desk", PipelineBranch.ASSEMBLY, {"assembly_stage": "geometry", "quality_profile": "preview"}),
    ]
    assert orchestrator.closed is True
    assert json.loads((output / "assembly_plan.json").read_text(encoding="utf-8")) == PLAN
    document = json.loads((output / "assembly_geometry.json").read_text(encoding="utf-8"))
    assert document["status"] == "ok"
    assert document["plan"] == PLAN
    assert document["parts"] == [TOP, LEG]
    assert document["geometry"] == execution.metadata["geometry"]
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["branch"] == "assembly"
    assert report["part_geometries"] == [TOP, LEG]
    assert report["geometry"] == execution.metadata["geometry"]
    assert report["outputs"] == {
        "plan": str(output / "assembly_plan.json"),
        "geometry": str(output / "assembly_geometry.json"),
        "blend": None,
        "report": str(output / "assembly_report.json"),
    }
    assert report["export"] == {"status": "skipped", "reason": "--no-blender"}
    assert not (output / "parts.blend").exists()
    assert "Designed geometry for 2 part(s)" in capsys.readouterr().out


def test_geometry_cli_persists_successful_parts_when_one_part_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    geometry = {
        "top": {"attempts": 1, "validation_errors": []},
        "leg": {"attempts": 2, "validation_errors": ["leg exceeds its size envelope"]},
    }
    execution = execution_with(TOP, geometry=geometry, error="leg geometry was rejected")
    orchestrator = FakeOrchestrator(execution)
    install(monkeypatch, orchestrator)

    output = tmp_path / "partial"
    code = cli.main(["assembly-geometry", "writing desk", "-o", str(output), "--no-blender"])

    assert code == 1
    document = json.loads((output / "assembly_geometry.json").read_text(encoding="utf-8"))
    assert document["status"] == "failed"
    assert document["parts"] == [TOP]
    assert document["geometry"] == geometry
    assert document["error"] == "leg geometry was rejected"
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["failed_step"] == "Part Geometry: leg"
    assert report["outputs"]["geometry"] == str(output / "assembly_geometry.json")
    assert report["outputs"]["blend"] is None
    assert "leg geometry was rejected" in capsys.readouterr().err


def test_geometry_cli_exports_isolated_meshes_in_a_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = execution_with(TOP, LEG)
    daemon = FakeDaemon()
    orchestrator = FakeOrchestrator(execution, daemon=daemon)
    install(monkeypatch, orchestrator)

    output = tmp_path / "blend_out"
    code = cli.main([
        "assembly-geometry", "writing desk", "-o", str(output), "--blender", "/fake/blender",
    ])

    assert code == 0
    assert daemon.started == ["/fake/blender"]
    assert daemon.stopped is True
    assert daemon.is_running is False
    assert daemon.calls == ["clear_scene", "add_custom_mesh", "add_custom_mesh", "export"]
    assert [mesh["name"] for mesh in daemon.meshes] == ["part_top", "part_leg"]
    assert [mesh["vertices"] for mesh in daemon.meshes] == [
        TOP["geometry"]["vertices_m"], LEG["geometry"]["vertices_m"],
    ]
    first_x = daemon.meshes[0]["transform"]["location"][0]
    second_x = daemon.meshes[1]["transform"]["location"][0]
    assert first_x == 0
    assert second_x >= 0.2
    blend = output / "parts.blend"
    assert blend.is_file()
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["outputs"]["blend"] == str(blend)
    assert report["export"] == {"status": "ok", "path": str(blend), "isolation": daemon.isolation_status}
    document = json.loads((output / "assembly_geometry.json").read_text(encoding="utf-8"))
    assert document["parts"][0]["geometry"]["vertices_m"] == TOP["geometry"]["vertices_m"]


def test_geometry_cli_does_not_claim_a_blend_when_export_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    execution = execution_with(TOP, LEG)
    daemon = FakeDaemon(fail_export=True)
    orchestrator = FakeOrchestrator(execution, daemon=daemon)
    install(monkeypatch, orchestrator)

    output = tmp_path / "failed_export"
    code = cli.main([
        "assembly-geometry", "writing desk", "-o", str(output), "--blender", "/fake/blender",
    ])

    assert code == 1
    assert daemon.stopped is True
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["failed_step"] == "Assembly geometry export"
    assert report["outputs"]["blend"] is None
    assert report["export"]["status"] == "failed"
    assert "BLEND export failed" in report["export"]["error"]
    assert not (output / "parts.blend").exists()
    assert "Blend export failed" in capsys.readouterr().err


def test_geometry_cli_skips_autodetect_when_blender_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = execution_with(TOP, LEG)
    orchestrator = FakeOrchestrator(execution)
    install(monkeypatch, orchestrator)
    monkeypatch.setattr(cli, "find_blender", lambda: (_ for _ in ()).throw(SystemExit("Blender not found")))

    output = tmp_path / "no_blender"
    code = cli.main(["assembly-geometry", "writing desk", "-o", str(output)])

    assert code == 0
    assert orchestrator.daemon_client.calls == []
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["export"] == {"status": "skipped", "reason": "Blender not found"}
    assert report["outputs"]["blend"] is None


def test_geometry_cli_writes_report_for_client_setup_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_build(args: Any) -> Any:
        raise LLMError("server rejected the API key")

    monkeypatch.setattr(cli, "_build_assembly_orchestrator", fail_build)

    output = tmp_path / "setup_error"
    code = cli.main(["assembly-geometry", "writing desk", "-o", str(output)])

    assert code == 2
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["error"] == "server rejected the API key"
    assert report["outputs"]["geometry"] is None
    assert not (output / "assembly_geometry.json").exists()


def test_geometry_cli_does_not_mutate_mesh_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = copy.deepcopy([TOP, LEG])
    execution = execution_with(TOP, LEG)
    install(monkeypatch, FakeOrchestrator(execution))

    output = tmp_path / "unchanged"
    assert cli.main(["assembly-geometry", "writing desk", "-o", str(output), "--no-blender"]) == 0

    document = json.loads((output / "assembly_geometry.json").read_text(encoding="utf-8"))
    assert document["parts"] == original


@pytest.mark.parametrize("fail_bake", [False, True])
def test_material_cli_publishes_the_preview_pair_only_when_baking_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_bake: bool,
) -> None:
    execution = execution_with(TOP, LEG)
    surfaces = [
        {"part_id": "leg", "material": {"base_color": "#9d1727", "roughness": 0.7, "metallic": 0.0, "texture": None}},
        {"part_id": "top", "material": {"base_color": "#713921", "roughness": 0.4, "metallic": 0.0, "texture": None}},
    ]
    for surface in surfaces:
        execution.artifacts[f"material_{surface['part_id']}"] = surface
    daemon = FakeDaemon(fail_bake=fail_bake)
    install(monkeypatch, FakeOrchestrator(execution, daemon=daemon))
    result = cli.main(["assembly-materials", "red leg and brown top", "-o", str(tmp_path), "--blender", "fake"])
    assert result == int(fail_bake)
    document = json.loads((tmp_path / "assembly_materials.json").read_text())
    assert document["parts"] == surfaces
    assert [mesh["part_material"] for mesh in daemon.meshes] == [s["material"] for s in reversed(surfaces)]
    report = json.loads((tmp_path / "assembly_report.json").read_text())
    assert (tmp_path / "parts.glb").is_file() is not fail_bake
    assert (tmp_path / "parts.blend").is_file() is not fail_bake
    if fail_bake:
        assert report["outputs"]["glb"] is None and report["outputs"]["blend"] is None
        assert "normal bake failed" in report["error"]
    else:
        assert report["outputs"]["glb"] == str(tmp_path / "parts.glb")
        assert report["outputs"]["blend"] == str(tmp_path / "parts.blend")


def test_material_cli_saves_partial_spec_without_a_preview_on_material_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = execution_with(TOP, LEG, error="leg metallic exceeds the valid range")
    execution.metadata["failed_step"] = "Part Material: leg"
    surface = {"part_id": "top", "material": {"base_color": "#789abc", "roughness": 0.5, "metallic": 0.2}}
    execution.artifacts["material_top"] = surface
    orchestrator = FakeOrchestrator(execution)
    install(monkeypatch, orchestrator)
    result = cli.main(["assembly-materials", "desk", "-o", str(tmp_path)])
    assert result == 1
    report = json.loads((tmp_path / "assembly_report.json").read_text())
    assert report["failed_step"] == "Part Material: leg"
    material_spec = json.loads((tmp_path / "assembly_materials.json").read_text())
    assert material_spec["status"] == "failed"
    assert material_spec["parts"] == [surface]
    assert not orchestrator.daemon_client.started


def test_material_cli_supports_json_only_when_blender_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = execution_with(TOP, LEG)
    execution.artifacts["material_top"] = {
        "part_id": "top", "material": {"base_color": "#735121", "roughness": 0.6, "metallic": 0.0},
    }
    execution.artifacts["material_leg"] = {
        "part_id": "leg", "material": {"base_color": "#bb1929", "roughness": 0.3, "metallic": 0.0},
    }
    orchestrator = FakeOrchestrator(execution)
    install(monkeypatch, orchestrator)
    result = cli.main(["assembly-materials", "desk", "-o", str(tmp_path), "--no-blender"])
    assert result == 0
    report = json.loads((tmp_path / "assembly_report.json").read_text())
    assert report["outputs"]["materials"] == str(tmp_path / "assembly_materials.json")
    assert report["export"] == {"status": "skipped", "reason": "--no-blender"}
    assert report["outputs"]["blend"] is None and report["outputs"]["glb"] is None
    assert not orchestrator.daemon_client.started

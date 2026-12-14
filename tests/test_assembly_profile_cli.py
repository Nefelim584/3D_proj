"""F03 end-to-end: profile reaches CLI, report, scene, rebuild and Blender calls."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.assembly_export import export_scene, parse_scene_document
from shapeforge.quality_profile import BudgetCaps, resolve_profile

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("t3d_launcher_profile", ROOT / "scripts" / "t3d.py")
assert _SPEC is not None and _SPEC.loader is not None
launcher = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = launcher
_SPEC.loader.exec_module(launcher)

from shapeforge.types import ExecutionContext, PipelineBranch  # noqa: E402
from tests.test_assembly_compose import (  # noqa: E402
    GEOMETRIES,
    MATERIALS,
    PLAN,
    FakeDaemon,
    FakeOrchestrator,
    _composition,
    _published_report,
    install,
)


def _execution() -> ExecutionContext:
    execution = ExecutionContext(session_id="s1", user_prompt="plaque", branch=PipelineBranch.ASSEMBLY)
    execution.artifacts["s1_planner"] = {"assembly_plan": PLAN}
    for part_id in ("base", "panel"):
        execution.artifacts[f"s1_part_{part_id}"] = GEOMETRIES[part_id]
        execution.artifacts[f"s1_material_{part_id}"] = {"part_id": part_id, "material": MATERIALS[part_id]}
    execution.artifacts["s1_compose"] = {"settings": {"joints": [{"child": "panel", "roll_deg": 0}]},
                                         "composition": _composition()}
    execution.metadata["geometry"] = {key: {"attempts": 1, "validation_errors": []} for key in GEOMETRIES}
    execution.metadata["materials"] = {key: {"attempts": 1, "validation_errors": []} for key in MATERIALS}
    execution.metadata["composition"] = {"attempts": 1, "validation_errors": []}
    return execution


@pytest.mark.parametrize("name", ["preview", "standard", "high"])
def test_profile_reaches_report_scene_and_rebuild(tmp_path, monkeypatch, name):
    daemon = FakeDaemon()
    install(monkeypatch, FakeOrchestrator(_execution(), daemon))
    output = tmp_path / "out"
    assert cli.main(["assembly-compose", "plaque", "-o", str(output), "--no-blender",
                     "--quality", name]) == 0
    report = _published_report(output, "diagnostics")
    resolution = resolve_profile(name)
    assert report["quality"]["requested"] == name
    assert report["quality"]["profile"] == resolution.enforced_name()
    assert report["quality"]["deferred"] == list(resolution.deferred)
    assert report["budget"]["caps"]["model_calls"] == resolution.effective.budget.model_calls
    document = json.loads(Path(report["outputs"]["scene"]).read_text())
    assert document["quality"] == report["quality"]
    # A saved scene reproduces the same enforced caps without a provider.
    parsed = parse_scene_document(document)
    assert parsed.quality == report["quality"]


def test_deferred_target_does_not_change_geometry_but_is_recorded(tmp_path, monkeypatch):
    outputs = []
    for name in ("preview", "standard"):
        daemon = FakeDaemon()
        install(monkeypatch, FakeOrchestrator(_execution(), daemon))
        out = tmp_path / name
        assert cli.main(["assembly-compose", "plaque", "-o", str(out), "--no-blender", "--quality", name]) == 0
        report = _published_report(out, "diagnostics")
        scene = json.loads(Path(report["outputs"]["scene"]).read_text())
        outputs.append((report["quality"], [(part["part_id"], part["geometry"]["faces"]) for part in scene["parts"]]))
    assert outputs[0][1] == outputs[1][1]
    assert outputs[1][0]["requested"] == "standard" and outputs[1][0]["deferred"]


def test_budget_exhaustion_stops_before_export_and_is_reported(tmp_path, monkeypatch):
    install(monkeypatch, FakeOrchestrator(_execution(), FakeDaemon()))
    monkeypatch.setattr(cli, "RunBudget", lambda caps: _TinyBudget())
    out = tmp_path / "out"
    code = cli.main(["assembly-compose", "plaque", "-o", str(out), "--no-blender"])
    assert code == 1
    report = _published_report(out, "diagnostics")
    assert report["failed_step"] == "Assembly export"
    assert report["budget_exceeded"]["code"] == "budget_exceeded"
    assert report["export"]["reason"] == "budget exceeded"
    assert report["outputs"]["scene"] is None


class _TinyBudget:
    def __init__(self) -> None:
        self._real = __import__("shapeforge.quality_profile", fromlist=["RunBudget"]).RunBudget(
            BudgetCaps(triangles=1)
        )
        self.snapshot = self._real.snapshot
        self.remaining = self._real.remaining

    def check_time(self) -> None:
        self._real.check_time()

    def charge(self, kind: str, amount: float) -> None:
        self._real.charge(kind, amount)

    def reserve(self, **kwargs: float) -> Any:
        return self._real.reserve(**kwargs)


def test_launcher_forwards_quality_and_make_env(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kwargs: captured.update(command=command))
    launcher.run_command("a4", "plaque", tmp_path, "http://127.0.0.1:9/v1", "m", quality="high")
    assert captured["command"][captured["command"].index("--quality") + 1] == "high"
    monkeypatch.setenv("T3D_QUALITY", "standard")
    _, options = launcher.parse_launcher_args(["a4"])
    assert options.quality == "standard"
    assert launcher.parse_launcher_args(["a1"])[1].quality == "preview"


def test_blender_bake_uses_the_recorded_scene_resolution(tmp_path, monkeypatch):
    from shapeforge.assembly import AssemblyDraft
    from shapeforge.composition import JointPlacement, compose
    from tests.test_assembly_compose import DRAFT, _box

    plan = AssemblyDraft.model_validate(DRAFT).to_plan()
    meshes = {part.id: _box(part.size_m) for part in plan.parts}
    composition = compose(plan, (JointPlacement("panel", 0),), meshes).to_dict()
    quality = resolve_profile("preview")
    from shapeforge.quality_profile import scene_quality_report
    document = {
        "schema_version": 1, "prompt": "plaque", "plan": plan.model_dump(mode="json"),
        "parts": [{"part_id": key, "geometry": meshes[key], "material": MATERIALS[key]} for key in meshes],
        "instances": composition["instances"], "bounds": composition["bounds"], "size_m": composition["size_m"],
        "warnings": [], "quality": scene_quality_report(quality),
    }
    from tests.test_assembly_compose import FakeDaemon

    daemon = FakeDaemon()
    asyncio.run(export_scene(parse_scene_document(document), tmp_path, "/fake/blender", daemon))
    call = next(params for method, params in daemon.calls if method == "export_part_materials_glb")
    assert call["resolution"] == 512
    tampered = {**document, "quality": {**document["quality"], "bake": {
        **document["quality"]["bake"], "side": 4096}}}
    with pytest.raises(ValueError, match="bake side does not match"):
        parse_scene_document(tampered)

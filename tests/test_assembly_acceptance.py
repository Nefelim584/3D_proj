"""Contract tests for the A5 acceptance verdict."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly_acceptance import acceptance_summary, verify_assembly_acceptance

_REPORT = Path(__file__).resolve().parents[1] / "out" / "t3d" / "run-x8pldlji" / "assembly_report.json"


def _report() -> dict[str, Any]:
    return {
        "status": "ok",
        "prompt": "plaque",
        "plan": {
            "name": "plaque",
            "size_m": [0.2, 0.1, 0.05],
            "root": "base",
            "parts": [
                {"id": "base", "purpose": "plank", "size_m": [0.2, 0.1, 0.03],
                 "up": "+z", "front": "-y",
                 "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
                {"id": "pad", "purpose": "pad", "size_m": [0.14, 0.06, 0.02],
                 "up": "+z", "front": "-y",
                 "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            ],
            "instances": [{"id": "base", "part": "base"}, {"id": "pad", "part": "pad"}],
            "joints": [{
                "parent": {"instance": "base", "anchor": "a0"},
                "child": {"instance": "pad", "anchor": "a0"},
            }],
        },
        "steps": [
            {"id": "s1_planner", "name": "Assembly Planning", "depends_on": [], "status": "completed"},
            {"id": "s1_part_base", "name": "Part Geometry: base", "depends_on": [], "status": "completed"},
            {"id": "s1_part_pad", "name": "Part Geometry: pad", "depends_on": [], "status": "completed"},
            {"id": "s1_material_base", "name": "Part Material: base", "depends_on": [], "status": "completed"},
            {"id": "s1_material_pad", "name": "Part Material: pad", "depends_on": [], "status": "completed"},
            {"id": "s1_compose", "name": "Assembly Composition", "depends_on": [], "status": "completed"},
        ],
        "part_geometries": [
            {"part_id": "base", "geometry": {"method": "procedural", "vertices_m": [[0, 0, 0]],
                                             "faces": [[0, 0, 0]]}},
            {"part_id": "pad", "geometry": {"method": "mesh", "vertices_m": [[0, 0, 0]],
                                            "faces": [[0, 0, 0]]}},
        ],
        "part_materials": [
            {"part_id": "base", "material": {"base_color": "#8b4513", "roughness": 0.6, "metallic": 0.0}},
            {"part_id": "pad", "material": {"base_color": "#cc0000", "roughness": 0.2, "metallic": 0.0}},
        ],
        "geometry": {
            "base": {"attempts": 1, "validation_errors": [], "method": "procedural"},
            "pad": {"attempts": 2, "validation_errors": ["mesh extents"], "method": "mesh"},
        },
        "materials": {
            "base": {"attempts": 1, "validation_errors": [], "pattern": "bands"},
            "pad": {"attempts": 1, "validation_errors": [], "pattern": None},
        },
        "composition_trace": {"attempts": 1, "validation_errors": [], "instances": 2},
        "composition": {
            "settings": {"joints": [{"child": "pad", "roll_deg": 0}]},
            "composition": {
                "instances": [
                    {"id": "base", "part": "base", "location": [0, 0, 0.015], "rotation": [0, 0, 0]},
                    {"id": "pad", "part": "pad", "location": [0, 0, 0.04], "rotation": [0, 0, 0]},
                ],
                "bounds": {"min": [-0.1, -0.05, 0.0], "max": [0.1, 0.05, 0.05]},
                "size_m": [0.2, 0.1, 0.05],
                "warnings": [],
            },
        },
    }


def _ids(verdict: dict[str, Any]) -> set[str]:
    return {check["id"] for check in verdict["checks"]}


def test_a_complete_report_passes_every_check() -> None:
    verdict = verify_assembly_acceptance(_report())

    assert verdict["status"] == "ok"
    assert verdict["failed"] == []
    assert _ids(verdict) == {
        "planner_decomposition", "geometry_per_part", "material_per_part",
        "model_chosen_construction", "composition_from_model", "composition_bounds",
        "validation_recorded",
    }
    assert acceptance_summary(_report()) == "Acceptance: ok (7 checks)"


def test_a_missing_material_call_fails_only_that_check() -> None:
    report = _report()
    report["part_materials"] = report["part_materials"][:1]
    report["steps"][4]["status"] = "failed"

    verdict = verify_assembly_acceptance(report)

    assert verdict["failed"] == ["material_per_part"]
    assert "pad" in next(check["detail"] for check in verdict["checks"] if check["id"] == "material_per_part")


def test_a_family_fallback_is_rejected() -> None:
    report = _report()
    report["part_geometries"][1]["geometry"]["family"] = "table"

    verdict = verify_assembly_acceptance(report)

    assert verdict["failed"] == ["model_chosen_construction"]


def test_an_unknown_construction_method_is_rejected() -> None:
    report = _report()
    report["part_geometries"][0]["geometry"]["method"] = "preset"

    assert verify_assembly_acceptance(report)["failed"] == ["model_chosen_construction"]


def test_a_planner_refusal_is_rejected() -> None:
    report = _report()
    report["plan"] = {}
    report["steps"][0]["status"] = "failed"

    verdict = verify_assembly_acceptance(report)

    assert "planner_decomposition" in verdict["failed"]


def test_a_missing_composition_decision_is_rejected() -> None:
    report = _report()
    report["composition"]["settings"]["joints"] = []
    report["steps"][5]["status"] = "failed"

    assert "composition_from_model" in verify_assembly_acceptance(report)["failed"]


def test_bounds_that_disagree_with_the_size_are_rejected() -> None:
    report = _report()
    report["composition"]["composition"]["size_m"] = [0.2, 0.1, 0.06]

    verdict = verify_assembly_acceptance(report)

    assert "composition_bounds" in verdict["failed"]


def test_a_part_without_a_trace_is_rejected() -> None:
    report = _report()
    report["geometry"].pop("pad")

    assert "validation_recorded" in verify_assembly_acceptance(report)["failed"]


def test_a_trace_without_attempts_is_rejected() -> None:
    report = _report()
    report["composition_trace"] = {"validation_errors": []}

    assert "validation_recorded" in verify_assembly_acceptance(report)["failed"]


@pytest.mark.skipif(not _REPORT.is_file(), reason="no recorded A5 run in this checkout")
def test_the_recorded_local_qwen_run_passes() -> None:
    report = json.loads(_REPORT.read_text(encoding="utf-8"))

    verdict = verify_assembly_acceptance(report)

    assert verdict["status"] == "ok", verdict["checks"]

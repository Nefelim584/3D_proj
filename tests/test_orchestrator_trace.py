"""Span evidence for assembly steps: the result plus its validation trace."""

from __future__ import annotations

from typing import Any

from shapeforge.orchestrator import _step_evidence
from shapeforge.types import ExecutionContext, PipelineBranch, PipelineStep


def _step(function: str, **params: Any) -> PipelineStep:
    return PipelineStep(id="s1_step", name="Step", agent="generative", function=function, params=params)


def _context() -> ExecutionContext:
    return ExecutionContext(session_id="s1", user_prompt="plaque", branch=PipelineBranch.ASSEMBLY)


def test_geometry_span_includes_the_part_trace_and_method() -> None:
    context = _context()
    context.metadata["geometry"] = {
        "base": {"attempts": 2, "validation_errors": ["not closed"], "method": "procedural"},
    }
    result = {"part_id": "base", "geometry": {"method": "procedural"}}

    evidence = _step_evidence(
        _step("assembly_part_geometry", part="base"), {"part": "base"}, context, result, include_content=True,
    )

    assert evidence["result"] is result
    assert evidence["trace"]["attempts"] == 2
    assert evidence["trace"]["validation_errors"] == ["not closed"]
    assert evidence["trace"]["method"] == "procedural"


def test_material_span_uses_the_result_part_id() -> None:
    context = _context()
    context.metadata["materials"] = {"cover": {"attempts": 1, "validation_errors": [], "pattern": "weave"}}
    result = {"part_id": "cover", "material": {"base_color": "#cc0000"}}

    evidence = _step_evidence(_step("assembly_part_material"), {}, context, result, include_content=True)

    assert evidence["trace"]["pattern"] == "weave"


def test_composition_span_includes_the_placement_trace() -> None:
    context = _context()
    context.metadata["composition"] = {
        "attempts": 2, "validation_errors": ["missing placement"], "instances": 2,
    }

    evidence = _step_evidence(
        _step("assembly_compose"), {}, context, {"settings": {}, "composition": {}}, include_content=True,
    )

    assert evidence["trace"]["attempts"] == 2
    assert evidence["trace"]["instances"] == 2


def test_unrelated_steps_keep_the_plain_result() -> None:
    context = _context()
    result = {"plan": {"nodes": []}}

    evidence = _step_evidence(_step("planner_plan"), {}, context, result, include_content=True)

    assert evidence == {"result": result}


def test_missing_trace_does_not_invent_one() -> None:
    context = _context()

    evidence = _step_evidence(
        _step("assembly_part_geometry", part="base"), {}, context, {"part_id": "base"}, include_content=True,
    )

    assert evidence == {"result": {"part_id": "base"}}


def test_span_evidence_is_json_serializable() -> None:
    import json

    context = _context()
    context.metadata["geometry"] = {"base": {"attempts": 1, "validation_errors": []}}
    evidence = _step_evidence(
        _step("assembly_part_geometry", part="base"), {"part": "base"}, context,
        {"part_id": "base", "geometry": {"vertices_m": [[0, 0, 0]]}}, include_content=True,
    )

    assert json.loads(json.dumps(evidence))["trace"]["attempts"] == 1


def test_metadata_mode_does_not_attach_layout_preview_or_result() -> None:
    context = _context()
    context.metadata["visual_review"] = {"attempts": 2, "verdict": "revise", "preview_png": "private"}
    evidence = _step_evidence(
        _step("assembly_visual_review"), {}, context, {"layout": "private"}, include_content=False,
    )
    assert evidence == {"trace": {"attempts": 2, "verdict": "revise"}}

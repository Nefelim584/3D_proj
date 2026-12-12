"""A6 regressions from local Qwen runs; no local out/ directory required."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from shapeforge.assembly import AssemblyPlan
from shapeforge.assembly_agent import generate_assembly_part
from shapeforge.assembly_export import parse_scene_document
from shapeforge.assembly_quality import AssemblyRequirements, evaluate_requirements
from shapeforge.composition import JointPlacement, compose
from shapeforge.generative import GenerativeError
from shapeforge.llm_clients import LLMClient

_FIXTURES = Path(__file__).with_name("fixtures")


def _load(name: str, kind: str) -> Any:
    return json.loads((_FIXTURES / f"assembly_a6_{name}_{kind}.json").read_text(encoding="utf-8"))


def _verdict(document: dict[str, Any], requirements: dict[str, Any]) -> dict[str, Any]:
    return evaluate_requirements(parse_scene_document(document), AssemblyRequirements.model_validate(requirements))


def _statuses(verdict: dict[str, Any]) -> dict[str, str]:
    return {item["id"]: item["status"] for item in verdict["checks"]}


def test_exported_bed_fails_on_flat_headboard_not_on_red_cover_or_pillow_count() -> None:
    bed = _load("bed", "scene")
    assert bed["prompt"] == (
        "Сделай 2 спальную кровать, красное покрывало и 2 подушки, изголовье не симметричное, с перекосом влево"
    )
    verdict = _verdict(bed, _load("bed", "requirements"))
    assert verdict["status"] == "failed"
    assert _statuses(verdict) == {
        "two-pillows": "ok", "red-cover": "ok", "upright-headboard": "failed", "asymmetry-and-left-lean": "unverified",
    }
    assert verdict["planned_size_m"] == [1.6, 2.0, 0.65]
    assert verdict["measured_size_m"] == [1.6, 2.34, 0.67]


def test_world_orientation_is_measured_but_unchecked_silhouette_does_not_pass() -> None:
    bed = _load("bed", "scene")
    headboard = next(instance for instance in bed["instances"] if instance["part"] == "headboard")
    headboard["rotation"] = [90, 0, 0]
    verdict = _verdict(bed, _load("bed", "requirements"))
    assert _statuses(verdict)["upright-headboard"] == "ok"
    assert verdict["status"] == "unverified"


def test_required_dimensions_are_measured_from_positioned_meshes_not_plan_or_stored_bounds() -> None:
    stool = _load("stool", "scene")
    next(item for item in stool["instances"] if item["id"] == "leg1")["location"][2] += 0.05
    verdict = _verdict(stool, _load("stool", "requirements"))
    assert stool["size_m"][2] == verdict["planned_size_m"][2] == 0.45
    assert verdict["measured_size_m"][2] == 0.5
    assert _statuses(verdict)["stool-height"] == "failed"


def test_inverted_stool_fails_despite_correct_dimensions_and_four_legs() -> None:
    stool = _load("stool", "scene")
    requirements = _load("stool", "requirements")
    verdict = _verdict(stool, requirements)
    assert verdict["status"] == "failed"
    assert _statuses(verdict) == {
        "seat-width": "ok", "seat-depth": "ok", "seat-thickness": "ok", "stool-height": "ok", "four-legs": "ok",
        "legs-under-seat": "failed", "legs-on-ground": "failed", "wood-surface": "unverified",
    }

    for part in stool["plan"]["parts"]:
        bottom = part["id"] == "seat"
        for anchor in part["anchors"]:
            anchor["position"][2] = 0 if bottom else 1
            anchor["normal"] = "-z" if bottom else "+z"
    plan = AssemblyPlan.model_validate(stool["plan"])
    placements = tuple(JointPlacement(instance.id, 0) for instance in plan.instances if instance.id != plan.root)
    geometries = {item["part_id"]: item["geometry"] for item in stool["parts"]}
    stool.update(compose(plan, placements, geometries).to_dict())
    corrected = _verdict(stool, requirements)
    assert _statuses(corrected)["legs-under-seat"] == _statuses(corrected)["legs-on-ground"] == "ok"
    assert corrected["status"] == "unverified"


def test_surface_check_does_not_credit_a_different_part_with_the_requested_color() -> None:
    bed = _load("bed", "scene")
    cover = next(part for part in bed["parts"] if part["part_id"] == "cover")
    cover["material"]["base_color"] = "#0000ff"
    verdict = _verdict(bed, _load("bed", "requirements"))
    assert _statuses(verdict)["red-cover"] == "failed"  # Pillows are still red.


@pytest.mark.parametrize("checks", [[], [{"id": "color", "kind": "surface", "part": "cover"}]])
def test_empty_requirements_cannot_produce_a_passing_verdict(checks: list[dict[str, Any]]) -> None:
    with pytest.raises(ValidationError):
        AssemblyRequirements.model_validate({"schema_version": 1, "checks": checks})


class _RepeatedPart(LLMClient):
    def __init__(self, part: str, outline: list[list[float]]) -> None:
        self.content = json.dumps({
            "part": part, "method": "procedural", "base": {"op": "extrude", "axis": "z", "outline": outline},
        })
        self.corrections = []

    async def chat_with_functions(self, messages, functions, function_call="auto"):
        if len(messages) > 2:
            self.corrections.append(messages[-1]["content"])
        return {"choices": [{"message": {"content": self.content}}]}


@pytest.mark.parametrize(("part", "outline", "reason"), [
    # The original frame has an inner edge lying on the closing perimeter.
    ("frame", [[-.9, -.3], [-.9, .3], [-.6, .3], [-.6, -.3], [.6, -.3], [.6, .3], [.9, .3], [.9, -.3]],
     "outline self-intersects"),
    ("headboard", [[0, 0], [.8, 0], [.8, .12], [.6, .24], [.6, .36], [.4, .48], [.4, .6], [.2, .72],
                   [.2, .84], [0, .96], [0, 1.2]], "outline doubles back"),
])
def test_archived_degenerate_outlines_do_not_produce_geometry(part, outline, reason) -> None:
    plan = {
        "name": "bed", "size_m": [1.0, 1.0, 1.0],
        "parts": [{"id": part, "size_m": [1.0, 1.0, 1.0], "anchors": []}],
        "instances": [{"id": part, "part": part}], "joints": [],
    }
    trace: dict[str, Any] = {}
    with pytest.raises(GenerativeError, match=reason):
        model = _RepeatedPart(part, outline)
        asyncio.run(generate_assembly_part(model, plan, part, trace, prompt="An asymmetric panel"))
    assert trace["attempts"] == 2
    assert reason in model.corrections[0]
    if part == "frame":
        assert "outline[2]->outline[3]" in model.corrections[0]
        assert "outline[7]->outline[0]" in model.corrections[0]
    else:
        assert "outline[9]->outline[10]" in model.corrections[0]
        assert "outline[10]->outline[0]" in model.corrections[0]

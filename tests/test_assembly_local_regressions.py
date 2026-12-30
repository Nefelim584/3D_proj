"""Minimized local Qwen replies; each regression reaches the consumer that rejected it."""

import asyncio
import json
from pathlib import Path

import pytest

from shapeforge.assembly import AssemblyDraft, AssemblyPlan
from shapeforge.assembly_agent import generate_assembly_part
from shapeforge.assembly_export import build_scene_document, parse_scene_document
from shapeforge.assembly_inputs import read_requirements
from shapeforge.assembly_quality import evaluate_requirements
from shapeforge.composition import compose
from shapeforge.llm_clients import LLMClient
from tests.planning_replies import planning_reply, run_planning


class Replies(LLMClient):
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.requests = []

    async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
        self.requests.append(messages)
        return {"choices": [{"message": {"content": json.dumps(next(self.answers))}}]}


def _part(name, size):
    return {"id": name, "purpose": "wooden component", "size_m": size, "up": "+z", "front": "-y"}


def _revolve(part, axis, **profile):
    return {"part": part, "method": "procedural", "base": {"op": "revolve", "axis": axis, "segments": 24, **profile}}


@pytest.mark.parametrize("problem", ["cap", "zero-height", "missed-joint"])
def test_profile_repair_preserves_valid_shape_and_corrects_only_the_error(problem):
    side = problem == "missed-joint"
    axis, size = ("x", [.18, .12, .12]) if side else ("z", [.06, .06, .5])
    part = _part("body", size)
    part["anchors"] = [{"id": "a0", "position": [.5, .5, 0], "normal": "-z"}]
    plan = {"name": "fixture", "size_m": size, "parts": [part], "instances": [{"id": "a", "part": "body"}],
            "joints": []}
    profile = [[.04, .01], [.035, .025], [.015, .095]]
    defect = {
        "cap": {"profile": [*profile, [.01, .095], [.005, .095], [.005, .095]]},
        "zero-height": {"profile": [[.02, .0125], [.02, .0125]]},
        "missed-joint": {"radii": [.06, .055, .04, .015]},
    }[problem]
    original = _revolve("body", axis, **defect)
    client = Replies(original, _revolve("body", axis, radii=[1, 1]))
    trace = {}
    result = asyncio.run(generate_assembly_part(client, plan, "body", trace, prompt="Turned body"))
    if problem == "cap":
        assert len(client.requests) == 1
        assert result["operations"][0]["profile"] == profile
    else:
        assert trace["rejected_payloads"] == [original]
        assert result["operations"][0]["profile"] == [[1, 0], [1, 1]]
        correction = client.requests[1]
        if side:
            assert "x=[0.5]" in correction[-1]["content"]
            assert not any(m["role"] == "assistant" for m in correction)  # Do not echo the failed taper.
        else:
            assert "zero height" in correction[-1]["content"]
    assert [max(xyz) for xyz in zip(*result["vertices_m"])] == pytest.approx(size)


def test_correct_section_does_not_remap_wrong_design_id():
    size = [.06, .06, .5]
    draft = {"name": "handle", "size_m": size, "root": "handle_1", "parts": [_part("cylinder", size)],
             "instances": [{"id": "handle_1", "part": "cylinder"}], "joints": []}
    plan = AssemblyDraft.model_validate(draft).to_plan()
    document = plan.model_dump(mode="json")
    client = Replies(_revolve("cylinder", "z", radii=[1, 1]))
    mesh = asyncio.run(generate_assembly_part(client, document, "cylinder", {}, prompt="Round wooden handle"))
    scene = parse_scene_document(build_scene_document(
        "Round wooden handle", document, [{"part_id": "cylinder", "geometry": mesh}],
        [{"part_id": "cylinder", "material": {"base_color": "#885522", "roughness": .6, "metallic": 0.}}],
        compose(plan, (), {"cylinder": mesh}).to_dict(),
    ))
    path = Path(__file__).resolve().parents[1] / "benchmarks/assembly_v1/requirements/round-handle.json"
    verdict = evaluate_requirements(scene, read_requirements(path, strict=True))
    failures = [item for item in verdict["checks"] if item["status"] != "ok"]
    assert [item["id"] for item in failures] == ["round-section"]
    assert "'handle' has no placed instances" in failures[0]["detail"]


class PlanningReplies(LLMClient):
    def __init__(self, draft, corrected=None):
        self.draft = draft
        self.corrected = corrected

    async def chat_with_functions(self, messages, functions, function_call="auto"):
        if "repair" in json.loads(messages[1]["content"]):
            self.draft = self.corrected
        return {"choices": [{"message": {"content": json.dumps(planning_reply(self.draft, messages))}}]}


def test_planner_recognizes_both_vertical_leg_ends_without_turning_the_legs_sideways():
    draft = {
        "name": "frame", "size_m": [1.56, .05, .49], "root": "frame_top_bar",
        "parts": [_part("top_bar", [1.56, .04, .04]), _part("leg", [.05, .05, .45])],
        "instances": [{"id": "frame_top_bar", "part": "top_bar"},
                      {"id": "frame_left_leg", "part": "leg"}, {"id": "frame_right_leg", "part": "leg"}],
        "joints": [
            {"a": {"instance": "frame_top_bar", "normal": "-z", "uv": [x, .5]},
             "b": {"instance": leg, "normal": "+z", "uv": [.5, .5]}}
            for leg, x in (("frame_left_leg", .1), ("frame_right_leg", .9))
        ],
        "axis_relations": [
            {"first": first, "second": second, "relation": "perpendicular",
             "first_contact": "side", "second_contact": "side"}
            for first, second in (("frame_top_bar", "frame_left_leg"), ("frame_right_leg", "frame_top_bar"))
        ],
    }
    result = run_planning(PlanningReplies(draft), "Две вертикальные ножки под перекладиной")
    trace = result.metadata["assembly_planning"]
    plan = result.get_artifact(f"{result.session_id}_planner")["assembly_plan"]
    assert plan["parts"][1]["size_m"] == [.05, .05, .45]
    assert trace["axis_constraints"] == [
        {**draft["axis_relations"][0], "second_contact": "end"},
        {**draft["axis_relations"][1], "first_contact": "end"},
    ]


def test_contradictory_contact_intent_can_be_corrected_without_locking_wrong_axis():
    pair = {"first": "stem", "second": "bar", "relation": "parallel", "first_contact": "end", "second_contact": "side"}
    draft = {
        "name": "tee", "size_m": [.25, .08, .35], "root": "bar", "axis_relations": [pair],
        "instances": [{"id": key, "part": key} for key in ("bar", "stem")],
        "parts": [_part("bar", [.12, .08, .15]), _part("stem", [.03, .04, .30])],
        "joints": [{"a": {"instance": "bar", "uv": [.5, .5], "normal": "+z"},
                    "b": {"instance": "stem", "uv": [.5, .5], "normal": "-z"}}],
    }
    fixed = {**draft, "axis_relations": [{**pair, "relation": "perpendicular"}],
             "parts": [_part("bar", [.15, .08, .12]), draft["parts"][1]]}
    result = run_planning(PlanningReplies(draft, fixed), "A T-shaped joint")
    trace = result.metadata["assembly_planning"]
    plan = AssemblyPlan.model_validate(result.get_artifact(f"{result.session_id}_planner")["assembly_plan"])
    assert "requires relation=perpendicular" in trace["validation_errors"][0]
    assert trace["axis_constraints"] == fixed["axis_relations"]
    assert plan.parts[0].size_m[0] > plan.parts[0].size_m[2]

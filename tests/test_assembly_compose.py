"""Composition pipeline, scene document and offline rebuild tests."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from threading import Barrier, Event
from typing import Any

import pytest
from PIL import Image

import shapeforge.assembly_export as assembly_export
import shapeforge.cli as cli
from shapeforge.assembly import AssemblyDraft, AssemblyPlan
from shapeforge.assembly_acceptance import verify_assembly_acceptance
from shapeforge.assembly_agent import _validate_geometry, compose_assembly
from shapeforge.assembly_blockout import posed_size_m
from shapeforge.assembly_export import (
    AssemblySceneError,
    build_scene_document,
    parse_scene_document,
)
from shapeforge.composition import CompositionError, JointPlacement, compose
from shapeforge.core import Transform
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.part_operations import build_part_operations
from shapeforge.types import ExecutionContext, PipelineBranch
from tests.planning_replies import planning_reply, run_planning

# Model-facing draft: joints declare their own anchors inline.
DRAFT: dict[str, Any] = {
    "name": "plaque",
    "size_m": [0.6, 0.4, 0.15],
    "root": "base",
    "parts": [
        {"id": "base", "purpose": "supporting plank", "size_m": [0.6, 0.4, 0.05],
         "up": "+z", "front": "-y"},
        {"id": "panel", "purpose": "panel on top", "size_m": [0.5, 0.1, 0.1],
         "up": "+z", "front": "-y"},
    ],
    "instances": [{"id": "base", "part": "base"}, {"id": "panel", "part": "panel"}],
    "joints": [{
        "a": {"instance": "base", "uv": [0.5, 0.5], "normal": "+z"},
        "b": {"instance": "panel", "uv": [0.5, 0.5], "normal": "-z"},
    }],
}
PLAN: dict[str, Any] = AssemblyDraft.model_validate(DRAFT).to_plan().model_dump(mode="json")
MATERIALS = {
    "base": {"base_color": "#8a6a44", "roughness": 0.6, "metallic": 0.0},
    "panel": {"base_color": "#b02030", "roughness": 0.7, "metallic": 0.0},
}


_BOX_FACES = [
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
]
_UNIT_BOX = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
             [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]


def _unit_box() -> dict[str, Any]:
    """Model-facing geometry payload: normalized vertices and matching faces."""
    return {"method": "mesh", "vertices": _UNIT_BOX, "faces": _BOX_FACES}


def _box(size: list[float]) -> dict[str, Any]:
    sx, sy, sz = size
    return {
        "method": "mesh",
        "vertices_m": [
            [0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0],
            [0, 0, sz], [sx, 0, sz], [sx, sy, sz], [0, sy, sz],
        ],
        "faces": _BOX_FACES,
    }


GEOMETRIES = {
    "base": {"part_id": "base", "geometry": _box([0.6, 0.4, 0.05])},
    "panel": {"part_id": "panel", "geometry": _box([0.5, 0.1, 0.1])},
}


def _composition() -> dict[str, Any]:
    plan = AssemblyPlan.model_validate(PLAN)
    return compose(plan, (JointPlacement("panel", 0),), {
        part: artifact["geometry"] for part, artifact in GEOMETRIES.items()
    }).to_dict()


def _document() -> dict[str, Any]:
    return build_scene_document(
        "plaque",
        PLAN,
        [GEOMETRIES["base"], GEOMETRIES["panel"]],
        [
            {"part_id": "base", "material": MATERIALS["base"]},
            {"part_id": "panel", "material": MATERIALS["panel"]},
        ],
        _composition(),
    )


class ComposeModel(LLMClient):
    """Return a whole pipeline: draft plan, boxes, materials and joint rolls."""

    def __init__(
        self, *, invalid_first: bool = False, always_invalid: bool = False,
        draft: dict[str, Any] | None = None, rolls: dict[str, float] | None = None,
    ) -> None:
        self.invalid_first = invalid_first
        self.always_invalid = always_invalid
        self.draft = DRAFT if draft is None else draft
        self.rolls = {"panel": 0.0} if rolls is None else rolls
        self.composition_attempts = 0
        self.calls: list[str] = []

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        system = messages[0]["content"]
        user = messages[1]["content"]
        if system.startswith(("Describe only what you can see", "You are given what the image")):
            # An image request carries a content list, not a JSON string; these two
            # independent passes answer from the scene this fixture builds.
            if system.startswith("Describe only what you can see"):
                self.calls.append("scene_reading")
                payload = {"subject": self.draft["name"], "components": [p["purpose"] for p in self.draft["parts"]],
                           "arrangement": "the parts meet along their joints"}
            else:
                self.calls.append("scene_verdict")
                payload = {"matches": True, "discrepancies": [], "unobservable": []}
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}
        request = json.loads(user)
        if system.startswith("Place the already designed parts"):
            self.calls.append("composition")
            self.composition_attempts += 1
            if self.always_invalid or (self.invalid_first and self.composition_attempts == 1):
                payload: dict[str, Any] = {"joints": [{"child": "ghost", "roll_deg": 0}]}
            else:
                payload = {"joints": [{"child": child, "roll_deg": roll} for child, roll in self.rolls.items()]}
        elif system.startswith("A1 Part "):
            # A part brief is not a planning decision: the stand-in has no frame for
            # it, so answer it here with the design's own stated shape.
            part = request["part"]
            payload = {"part": part["id"], "construction": part["purpose"],
                       "features": ["keep the stated extents"],
                       "anchors": {a["id"]: "expose this seat" for a in part["anchors"]}}
        elif system.startswith("A1 "):
            self.calls.append(system.split(":")[0])
            # The planning decisions are answered by the shared stand-in; its own
            # node dispatch covers every node the graph now schedules.
            payload = planning_reply(self.draft, messages)
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}
        elif system.startswith("Describe the expected spatial arrangement"):
            payload = {"expected_layout": "two pieces meeting along their long axes", "axis_relations": []}
        elif system.startswith("Generate geometry"):
            part_id = request["part"]["id"]
            self.calls.append(f"geometry:{part_id}")
            payload = {"part": part_id, **_unit_box()}
        else:
            part_id = request["part"]["id"]
            self.calls.append(f"material:{part_id}")
            payload = {"part": part_id, "material": MATERIALS[part_id]}
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}


def _sync_envelope(draft: dict[str, Any]) -> None:
    """Declare the envelope the draft's own parts actually span.

    Because fixtures change part extents to set up a review or a repair, the
    plan's `size_m` must follow them; otherwise these scenarios would measure the
    envelope gate instead of what they are about.
    """
    plan = AssemblyDraft.model_validate(draft).to_plan()
    draft["size_m"] = list(posed_size_m(plan))


def _run(model: ComposeModel) -> ExecutionContext:
    return asyncio.run(Orchestrator(llm_client=model).run(
        "plaque", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"},
    ))


def test_a_shared_finish_reuses_one_material_and_a_neighbour_keeps_its_own() -> None:
    """FIX-11: two copies of one finish share a material; a different one does not."""
    from shapeforge.assembly_agent import shared_material

    red = {"description": "red wool", "visible_pattern": False}
    pillows = [
        {"id": "pillow_left", "surface": red},
        {"id": "pillow_right", "surface": red},
        {"id": "duvet", "surface": red},
    ]
    # Identical finish conditions share the assignment, whichever copy asks.
    assert shared_material(pillows[0], pillows) == "pillow_right"
    assert shared_material(pillows[2], pillows) == "pillow_left"
    # A design without a stated finish never inherits a neighbour's colour.
    plain = {"id": "frame", "surface": None}
    assert shared_material(plain, pillows) is None
    # A different finish is a different material even on the same object.
    green = {"description": "green linen", "visible_pattern": False}
    assert shared_material({"id": "cushion", "surface": green}, pillows) is None
    # A pattern is part of the finish, not decoration of it.
    patterned = {"description": "red wool", "visible_pattern": True}
    assert shared_material({"id": "rug", "surface": patterned}, pillows) is None


def test_a_shared_finish_costs_one_material_call(tmp_path: Path, monkeypatch) -> None:
    """FIX-11 end to end: two designs with one finish cost one material call."""
    monkeypatch.chdir(tmp_path)
    red = {"description": "red wool", "visible_pattern": False}
    # The trim is a second design that reuses the panel's material because its
    # finish conditions are identical. It sits beside the panel, so no overlap.
    draft = deepcopy(DRAFT)
    draft["parts"][0]["size_m"] = [0.6, 0.4, 0.05]
    draft["parts"][1].update(purpose="red panel", size_m=[0.2, 0.1, 0.1], surface=red)
    draft["parts"].append({"id": "trim", "purpose": "red trim", "size_m": [0.2, 0.1, 0.1],
                           "up": "+z", "front": "-y", "surface": dict(red)})
    draft["instances"] = [{"id": "base", "part": "base"},
                          {"id": "panel", "part": "panel"}, {"id": "trim", "part": "trim"}]
    draft["joints"] = [
        {"a": {"instance": "base", "uv": [0.25, 0.5], "normal": "+z"},
         "b": {"instance": "panel", "uv": [0.5, 0.5], "normal": "-z"}},
        {"a": {"instance": "base", "uv": [0.75, 0.5], "normal": "+z"},
         "b": {"instance": "trim", "uv": [0.5, 0.5], "normal": "-z"}},
    ]
    _sync_envelope(draft)
    monkeypatch.setitem(MATERIALS, "trim", MATERIALS["panel"])
    model = ComposeModel(draft=draft, rolls={"panel": 0.0, "trim": 0.0})
    result = _run(model)
    assert "error" not in result.metadata, result.metadata.get("error")
    # The panel decided the finish once; the trim reused it without a call.
    assert model.calls.count("material:panel") == 1
    assert "material:trim" not in model.calls
    assignments = result.metadata["material_assignments"]
    assert assignments["trim"] == assignments["panel"]
    assert result.metadata["materials"]["trim"]["shared_with"] == "panel"


def test_pipeline_adds_a_composition_step_after_every_material() -> None:
    model = ComposeModel()
    execution = _run(model)

    assert "error" not in execution.metadata, execution.metadata
    assert model.calls[:3] == ["A1 intent", "A1 check_intent", "A1 construction"]
    # Each recorded decision is checked once by an independent critic, in order,
    # before the sizing work that depends on it starts.
    assert [call for call in model.calls if call.startswith("A1 check_")] == [
        "A1 check_intent", "A1 check_construction", "A1 check_children",
    ]
    assert [call for call in model.calls if not call.startswith("A1 ")] == [
        "geometry:base", "geometry:panel",
        "material:base", "material:panel", "composition",
    ]
    steps = {step["name"]: step for step in execution.metadata["steps"]}
    composition_step = steps["Assembly Composition"]
    # Composition waits for both materials and both placement checks (F05).
    assert len(composition_step["depends_on"]) == 4
    assert all(dep.endswith(("_material_base", "_material_panel", "_placement_base", "_placement_panel"))
               for dep in composition_step["depends_on"])
    assert all(dep.startswith(execution.session_id) for dep in composition_step["depends_on"])
    artifact = next(value for value in execution.artifacts.values() if "composition" in value)
    assert artifact["settings"] == {"joints": [{"child": "panel", "roll_deg": 0}]}
    assert [item["id"] for item in artifact["composition"]["instances"]] == ["base", "panel"]
    assert execution.metadata["composition"]["attempts"] == 1


def test_invalid_placement_is_retried_without_regenerating_parts() -> None:
    model = ComposeModel(invalid_first=True)
    execution = _run(model)

    assert "error" not in execution.metadata, execution.metadata
    assert model.calls.count("composition") == 2
    assert model.calls.count("geometry:base") == 1
    assert model.calls.count("material:base") == 1
    trace = execution.metadata["composition"]
    assert trace["attempts"] == 2
    assert "unknown child instance" in trace["validation_errors"][0]


def test_exhausted_placements_fail_the_composition_step() -> None:
    model = ComposeModel(always_invalid=True)
    execution = _run(model)

    assert execution.metadata["failed_step"] == "Assembly Composition"
    assert "repeated the same rejected placement without changing its structure" in (
        execution.metadata["error"])
    assert not any("composition" in value for value in execution.artifacts.values())
    assert execution.metadata["assembly_repair"]["replans"] == 0


def test_pipeline_allows_a_plan_that_only_fits_after_rolling() -> None:
    draft = deepcopy(DRAFT)
    draft["size_m"][0] = 1.0
    draft["instances"].append({"id": "second", "part": "panel"})
    draft["joints"][0]["b"]["uv"] = [0, 0]
    second_joint = deepcopy(draft["joints"][0])
    second_joint["b"]["instance"] = "second"
    draft["joints"].append(second_joint)

    good = _run(ComposeModel(draft=draft, rolls={"panel": 0, "second": 180}))
    assert "error" not in good.metadata
    solved = next(item["composition"] for item in good.artifacts.values() if "composition" in item)
    positions = {item["id"]: item["location"] for item in solved["instances"]}
    assert positions["second"][0] < positions["base"][0] < positions["panel"][0]


class RepairModel(ComposeModel):
    def __init__(self, mode: str) -> None:
        draft = deepcopy(DRAFT)
        draft["parts"][1]["size_m"][0] = 0.19
        draft["instances"].append({"id": "second", "part": "panel"})
        draft["joints"][0]["a"]["uv"][0] = 0.35
        second = deepcopy(draft["joints"][0])
        second["a"]["uv"][0] = 0.65
        second["b"]["instance"] = "second"
        draft["joints"].append(second)
        super().__init__(draft=draft, rolls={"panel": 0, "second": 0})
        self.mode = mode
        self.repairs: list[dict[str, Any]] = []

    async def chat_with_functions(self, messages, functions, function_call="auto"):
        if messages[0]["content"].startswith("A1 "):
            request = json.loads(messages[1]["content"])
            if repair := request.get("repair"):
                self.repairs.append(repair)
                assert "previous_plan" not in repair
                if self.mode == "mixed" and repair["conflict"].get("source") == "visual_review":
                    self.draft["parts"][1]["size_m"][2] = .04
                elif self.mode == "move":
                    self.draft["joints"][0]["a"]["uv"][0] = .25
                    self.draft["joints"][1]["a"]["uv"][0] = .75
                elif self.mode == "resize":
                    self.draft["parts"][1]["size_m"][0] = .12
                else:
                    if self.mode == "mixed" and "design" in request:
                        self.draft["parts"][1]["size_m"][2] += .001  # New size, unchanged collision.
        return await super().chat_with_functions(messages, functions, function_call)


@pytest.mark.parametrize(("mode", "panel_calls"), [("move", 1), ("resize", 2)])
def test_persistent_collision_replans_and_only_regenerates_affected_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, panel_calls: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    model = RepairModel(mode)
    result = _run(model)
    assert "error" not in result.metadata
    assert model.calls.count("A1 intent") == model.calls.count("A1 children") == 1
    repair = model.repairs[0]
    assert set(repair["conflict"]["instances"]) == {"panel", "second"}
    assert "interpenetrate" in repair["conflict"]["diagnostic"]
    assert repair["previous"] == {"size_m": [.19, .1, .1]}
    assert model.repairs[1]["previous"]["a"]["uv"] == [.35, .5]
    assert model.calls.count("geometry:base") == model.calls.count("material:base") == 1
    assert model.calls.count("geometry:panel") == model.calls.count("material:panel") == panel_calls
    assert result.metadata["geometry"]["base"]["reused_from_round"] == 1
    assert result.metadata["materials"]["base"]["attempts"] == 0
    report = cli._build_assembly_report("plaque", result, tmp_path, stage="compose")
    assert report["repair"]["replans"] == 1
    assert report["repair"]["model_calls"] == len(model.calls)
    assert len(report["repair"]["rounds"][0]["plan"]["instances"]) == 3
    # Retries are the in-round retries plus every call after the first round; the
    # first round is longer now that each decision is checked by a critic.
    rounds = report["repair"]["rounds"]
    assert report["repair"]["retry_calls"] == (
        len(model.calls) - rounds[0]["model_calls"] + rounds[0]["retries_within_round"]
    )
    assert verify_assembly_acceptance(report)["status"] == "ok"


@pytest.mark.parametrize("reference", ["instances", "pillows"])
def test_failed_union_of_copies_returns_to_planner_and_builds_separate_items(tmp_path, monkeypatch, reference):
    class SetModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            request = json.loads(messages[1]["content"])
            # Only the component decision owns this split; the sizing and shape
            # decisions also receive a repair, and must keep their own frames.
            if repair := request.get("repair") if messages[0]["content"].startswith("A1 children:") else None:
                assert repair["conflict"]["instances"] == ["bedding_set"]
                if "violation" not in repair:
                    # Moving the whole group does not split it.
                    self.draft["parts"][1]["size_m"][0] = .45
                else:
                    self.draft = deepcopy(DRAFT)
                    self.draft["parts"][1].update(purpose="cover", size_m=[.5, .4, .05])
                    self.draft["parts"].append({**DRAFT["parts"][1], "id": "pillow", "purpose": "pillow",
                                                "size_m": [.19, .1, .05]})
                    for name, x in (("left", .25), ("right", .75)):
                        self.draft["instances"].append({"id": name, "part": "pillow"})
                        self.draft["joints"].append({
                            "a": {"instance": "panel", "uv": [x, .5], "normal": "+z"},
                            "b": {"instance": name, "uv": [.5, .5], "normal": "-z"},
                        })
            # Only the first geometry request plans the feature graph; the follow-up
            # per-feature requests carry the same part id and must not be intercepted.
            if messages[0]["content"].startswith("Generate geometry") and \
                    request.get("part", {}).get("id") == "bedding_set":
                self.calls.append("geometry:bedding_set")
                payload = {"part": "bedding_set", "method": "features", "operations": [
                    {"id": "base", "op": "extrude", "inputs": {"profile": "oval_1m"}, "result": "body"},
                    {"id": "pillows", "op": "array", "inputs": {"body": "base", "surface": "bedding_set"},
                     "result": "instances"},
                    {"id": "duvet", "op": "union", "inputs": {"body": reference, "tool": "base"}, "result": "body"},
                ], "output": "duvet"}
                return {"choices": [{"message": {"content": json.dumps(payload)}}]}
            return await super().chat_with_functions(messages, functions, function_call)

    monkeypatch.chdir(tmp_path)
    draft = deepcopy(DRAFT)
    draft["parts"][1].update(id="bedding_set", purpose="Красное одеяло и две подушки")
    monkeypatch.setitem(MATERIALS, "pillow", MATERIALS["base"])
    # The split renames the group into a cover, so its own material is needed too.
    monkeypatch.setitem(MATERIALS, "bedding_set", MATERIALS["panel"])
    draft["instances"][1] = {"id": "bedding_set", "part": "bedding_set"}
    draft["joints"][0]["b"]["instance"] = "bedding_set"
    model = SetModel(draft=draft, rolls={"panel": 0, "left": 0, "right": 0})
    result = asyncio.run(Orchestrator(llm_client=model).run(
        "Красное одеяло и две подушки", branch=PipelineBranch.ASSEMBLY,
        # The split adds a design, so one more planning round plus three more part
        # nodes must fit; this scenario is about the return to the planner, not the
        # cheapest profile's call ceiling.
        context={"assembly_stage": "compose", "quality_profile": "high"},
    ))
    assert "error" not in result.metadata, result.metadata
    repair = result.metadata["assembly_repair"]
    assert repair["replans"] == 1 and repair["model_calls"] == len(model.calls)
    assert repair["rounds"][0]["route"]["source"] == "geometry"
    assert model.calls.count("geometry:base") == 1
    assert model.calls.count("geometry:panel") == model.calls.count("geometry:pillow") == 1
    assert result.metadata["assembly_planning"]["retries"] == 2
    report = cli._build_assembly_report("Красное одеяло и две подушки", result, tmp_path, stage="compose")
    assert [i["part"] for i in report["plan"]["instances"]] == ["base", "panel", "pillow", "pillow"]
    assert verify_assembly_acceptance(report)["status"] == "ok"


def test_replan_retains_brief_without_receiving_the_private_grading_rules(tmp_path, monkeypatch):
    prompts = []

    class Capture(RepairModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            assert "private-check" not in str(messages) and "0.00321" not in str(messages)
            if messages[0]["content"].startswith("A1 intent:"):
                prompts.append(json.loads(messages[1]["content"])["prompt"])
            return await super().chat_with_functions(messages, functions, function_call)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: Orchestrator(llm_client=Capture("move")))
    project = {"schema_version": 1, "style": "walnut", "constraints": [
        {"id": "pair", "kind": "count", "part": "panel", "count": 2},
    ]}
    Path("project.json").write_text(json.dumps(project))
    Path("reference.json").write_text(json.dumps({"schema_version": 1, "checks": [
        {"id": "private-check", "kind": "size", "axis": "x", "meters": .6, "tolerance_m": .00321},
    ]}))
    assert cli.main(["assembly-compose", "plaque", "--brief", "project.json", "--requirements", "reference.json",
                     "--no-blender", "-o", "result"]) == 0
    [original] = prompts
    assert "walnut" in original and "pair" in original
    report = _published_report(tmp_path / "result", "diagnostics")
    assert report["brief_validation"]["status"] == report["conformance"]["status"] == "ok"
    assert report["verdicts"]["visual"] == "unverified"


def test_a_plan_outside_its_own_envelope_stops_before_any_material(tmp_path: Path, monkeypatch) -> None:
    """P0 acceptance: a metre-class overflow is caught before finish work."""
    monkeypatch.chdir(tmp_path)
    # The stand declares 0.15 m but its post reaches 0.9 m: the poses cannot fit.
    draft = {
        "name": "stand", "size_m": [0.3, 0.3, 0.15], "root": "deck",
        "parts": [
            {"id": "deck", "purpose": "flat deck", "size_m": [0.3, 0.3, 0.05], "up": "+z", "front": "-y"},
            {"id": "post", "purpose": "support post", "size_m": [0.05, 0.05, 0.9], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "deck", "part": "deck"}, {"id": "post", "part": "post"}],
        "joints": [{"a": {"instance": "deck", "uv": [0.5, 0.5], "normal": "+z"},
                    "b": {"instance": "post", "uv": [0.5, 0.5], "normal": "-z"}}],
    }
    model = ComposeModel(draft=draft)
    result = _run(model)
    assert result.metadata["failed_step"] == "Assembly Blockout"
    assert "beyond the planned" in result.metadata["error"]
    # No finish or composition work was ever requested: the refusal came first.
    assert not [call for call in model.calls if call.startswith(("material:", "composition"))]
    assert not [key for key in result.artifacts if "material" in key or "geometry" in key]


def test_a_scene_verdict_gates_publication_not_just_the_report() -> None:
    """FIX-12: correct files plus a wrong shape is not an accepted publication."""
    from shapeforge.assembly_publication import _publication_status

    clean = {"status": "ok", "acceptance": {"status": "ok"}, "conformance": {"status": "ok"},
             "export": {"status": "ok"}, "brief_validation": {"status": "ok"}}
    # A rejected scene blocks acceptance even though every technical gate passed.
    assert _publication_status({**clean, "scene": {"status": "rejected", "requested": True}}) == "rejected"
    # A scene check that was asked for but never produced a verdict is unverified,
    # which is not accepted; an unrun check is never evidence of correctness.
    assert _publication_status({**clean, "scene": {"status": "unverified", "requested": True}}) == "unverified"
    # A run that never asked for a scene verdict keeps its technical outcome.
    assert _publication_status({**clean, "scene": {"status": "unverified", "requested": False}}) == "accepted"
    assert _publication_status({**clean, "scene": {"status": "approved", "requested": True}}) == "accepted"


def test_a_technical_pass_with_a_wrong_scene_is_not_approved(tmp_path, monkeypatch) -> None:
    """FIX-12 acceptance: correct files with the wrong shape stay unapproved."""
    class WrongScene(ComposeModel):
        """Every layout and technical check passes; only the reading disagrees."""

        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            if system.startswith("Describe the expected spatial arrangement"):
                return {"choices": [{"message": {"content": json.dumps(
                    {"expected_layout": "a plaque standing upright"})}}]}
            if system.startswith("Review a proposed part layout"):
                return {"choices": [{"message": {"content": json.dumps({
                    "verdict": "approve", "instances": [], "observed_layout": "everything fits",
                    "diagnostic": None, "axis_pairs": []})}}]}
            if system.startswith("Describe only what you can see"):
                # The image shows something the intent never asked for.
                return {"choices": [{"message": {"content": json.dumps({
                    "subject": "a bowl", "components": ["rim"], "arrangement": "one bowl"})}}]}
            if system.startswith("You are given what the image was recognised as"):
                return {"choices": [{"message": {"content": json.dumps({
                    "matches": False, "discrepancies": ["the image shows a bowl, not a plaque"],
                    "unobservable": []})}}]}
            return await super().chat_with_functions(messages, functions, function_call)

    monkeypatch.chdir(tmp_path)
    result = asyncio.run(Orchestrator(llm_client=WrongScene()).run(
        "Low plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True, "quality_profile": "high"},
    ))
    # The technical work was fine, but the independent scene pass rejected it.
    assert result.metadata["visual_review"]["scene_status"] == "rejected"
    assert "bowl" in result.metadata["error"]


def test_an_unobservable_property_stays_unverified_not_approved(tmp_path, monkeypatch) -> None:
    """FIX-12: an unobservable check is unverified; unverified is never a pass."""
    class Unobservable(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            if system.startswith("Describe the expected spatial arrangement"):
                return {"choices": [{"message": {"content": json.dumps(
                    {"expected_layout": "a plaque"})}}]}
            if system.startswith("Review a proposed part layout"):
                return {"choices": [{"message": {"content": json.dumps({
                    "verdict": "approve", "instances": [], "observed_layout": "fits",
                    "diagnostic": None, "axis_pairs": []})}}]}
            if system.startswith("Describe only what you can see"):
                return {"choices": [{"message": {"content": json.dumps({
                    "subject": "an object", "components": ["face"], "arrangement": "flat"})}}]}
            if system.startswith("You are given what the image was recognised as"):
                return {"choices": [{"message": {"content": json.dumps({
                    "matches": False, "discrepancies": [],
                    "unobservable": ["the back face cannot be seen"]})}}]}
            return await super().chat_with_functions(messages, functions, function_call)

    monkeypatch.chdir(tmp_path)
    result = asyncio.run(Orchestrator(llm_client=Unobservable()).run(
        "Low plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True, "quality_profile": "high"},
    ))
    assert result.metadata["visual_review"]["scene_status"] == "unverified"
    # Unverified never blocks the run, and never reports success either.
    assert "error" not in result.metadata
    assert result.metadata["gates"].get("primary") in {"ok", "unverified"}


def test_persistent_collisions_stop_when_local_decisions_do_not_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    model = RepairModel("unresolved")
    result = _run(model)
    assert result.metadata["failed_step"] == "Assembly Planning"
    assert "unchanged" in result.metadata["error"]
    assert result.metadata["assembly_repair"]["replans"] == 1
    assert model.calls.count("geometry:panel") == model.calls.count("material:panel") == 1
    assert not any("composition" in artifact for artifact in result.artifacts.values())


def test_visual_review_and_composition_share_the_five_replan_budget(tmp_path, monkeypatch) -> None:
    class MixedModel(RepairModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            user = messages[1]["content"]
            if system.startswith("Describe the expected spatial arrangement"):
                payload = {"expected_layout": "Total height below 0.12m"}
            elif system.startswith("Review a proposed part layout"):
                too_tall = json.loads(user[0]["text"])["zero_roll_size_m"][2] > .12
                payload = {
                    "verdict": "revise" if too_tall else "approve",
                    "instances": ["panel"] if too_tall else [],
                    "observed_layout": "Panel is tall" if too_tall else "Height fits",
                    "diagnostic": "Reduce the panel height" if too_tall else "No change needed",
                }
            else:
                return await super().chat_with_functions(messages, functions, function_call)
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    monkeypatch.chdir(tmp_path)
    model = MixedModel("mixed")
    result = asyncio.run(Orchestrator(llm_client=model).run(
        "Low plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True, "quality_profile": "high"},
    ))
    repair = result.metadata["assembly_repair"]
    # The replan budget, not the model-call ceiling, must exhaust here: each round
    # re-asks only what changed, and the high profile leaves headroom for six.
    assert repair["replans"] == repair["max_replans"] == 5
    assert [(item["route"]["source"], item["route"]["action"]) for item in repair["rounds"]] == [
        ("visual_review", "replan"),
        *[("composition", "replan")] * 4,
        ("composition", "budget_exhausted"),
    ]
    assert model.calls.count("A1 intent") == 1
    assert model.calls.count("geometry:panel") == 6
    assert result.metadata["failed_step"] == "Assembly Composition"


@pytest.mark.parametrize("converges", [True, False])
def test_visual_review_gates_composition_after_preparing_parts(tmp_path, monkeypatch, capsys, converges) -> None:
    class ReviewModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            user = messages[1]["content"]
            if system.startswith("Describe only what you can see"):
                self.calls.append("scene_reading")
                return {"choices": [{"message": {"content": json.dumps({
                    "subject": "a low plaque", "components": ["panel", "base"],
                    "arrangement": "the panel rests on the base"})}}]}
            if system.startswith("You are given what the image was recognised as"):
                self.calls.append("scene_verdict")
                return {"choices": [{"message": {"content": json.dumps(
                    {"matches": True, "discrepancies": [], "unobservable": []})}}]}
            if system.startswith("Describe the expected spatial arrangement"):
                self.calls.append("intent")
                assert json.loads(user) == {"prompt": "Low plaque"}
                return {"choices": [{"message": {"content": '{"expected_layout":"Low plaque within target height"}'}}]}
            if system.startswith("Review a proposed part layout"):
                self.calls.append("review")
                request = json.loads(user[0]["text"])
                too_tall = request["zero_roll_size_m"][2] > .16
                verdict = {
                    "observed_layout": "Panel makes the layout too tall" if too_tall else "Panel is within height",
                    "verdict": "revise" if too_tall else "approve",
                    "instances": ["panel"] if too_tall else [],
                }
                if too_tall:
                    verdict["diagnostic"] = "Lower the panel to fit the target height. " * 11
                return {"choices": [{"message": {"content": json.dumps(verdict)}}]}
            if system.startswith("A1 dimensions:"):
                request = json.loads(user)
                if repair := request.get("repair"):
                    assert repair["conflict"]["source"] == "visual_review"
                    assert "previous_plan" not in repair
                    height = self.draft["parts"][1]["size_m"]
                    height[2] = .1 if converges else height[2] - .02
                    _sync_envelope(self.draft)
            return await super().chat_with_functions(messages, functions, function_call)

    draft = deepcopy(DRAFT)
    draft["parts"][1]["size_m"][2] = .22
    # The taller panel raises the assembled envelope; declare what the poses span
    # so the blockout measures a consistent plan instead of a stale one.
    _sync_envelope(draft)
    model = ReviewModel(draft=draft)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: Orchestrator(llm_client=model))
    out = tmp_path / "out"
    # Five replans of a two-part scene exceed preview's 40-call ledger once each
    # round re-checks the plan; this scenario is about the review gate, so give
    # it the standard ledger rather than measuring the budget here.
    code = cli.main(["assembly-compose", "Low plaque", "-o", str(out), "--no-blender", "--visual-review",
                     "--quality", "standard"])
    report = _published_report(out, "diagnostics")
    rounds = report["repair"]["rounds"]
    assert rounds[0]["visual_review"]["verdict"] == "revise"
    assert report["repair"]["model_calls"] == len(model.calls)
    assert model.calls.count("intent") == 1
    # The scene reading and its verdict are the two independent passes FIX-12 adds;
    # they sit beside the layout review rather than replacing it.
    downstream = [call for call in model.calls
                  if not call.startswith("A1 ") and call not in ("scene_reading", "scene_verdict")]
    assert downstream[:6] == [
        "geometry:base", "geometry:panel", "material:base", "material:panel", "intent", "review",
    ]
    # The two passes run only after the layout review passes: a rejected layout
    # never reaches the final scene verdict, so it cannot approve itself.
    assert model.calls.count("scene_reading") == model.calls.count("scene_verdict")
    if converges:
        assert model.calls.count("scene_reading") >= 1
    with Image.open(rounds[0]["visual_review"]["preview"]) as preview:
        assert preview.format == "PNG"
        assert len(preview.getcolors(maxcolors=65536)) > 2
    if converges:
        assert code == 0
        assert "Visual layout review: approve" in capsys.readouterr().out.splitlines()
        assert downstream[6:] == ["geometry:panel", "material:panel", "review", "composition"]
        assert report["composition"]["composition"]["size_m"][2] == .15
    else:
        assert code == 1
        assert report["failed_step"] == "Assembly Visual Layout Review"
        assert len(rounds) == 6 and "composition" not in model.calls
        assert report["outputs"]["scene"] is None


@pytest.mark.parametrize(("review", "error"), [
    ({"verdict": "revise"}, "diagnostic: layout revision must explain the discrepancy"),
    ({"verdict": "revise", "diagnostic": None}, "diagnostic: layout revision must explain the discrepancy"),
    ({"verdict": "uncertain"}, "verdict: Input should be 'approve' or 'revise'"),
], ids=["omitted-diagnostic", "null-diagnostic", "non-binary-verdict"])
def test_invalid_visual_review_cannot_replan_or_compose(tmp_path, monkeypatch, review, error) -> None:
    class IncompleteReviewModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            if system.startswith("Describe the expected spatial arrangement"):
                payload = {"expected_layout": "Low plaque within target height"}
            elif system.startswith("Review a proposed part layout"):
                payload = {
                    "observed_layout": "Panel is tall", "instances": ["panel"], **review,
                }
            else:
                return await super().chat_with_functions(messages, functions, function_call)
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    monkeypatch.chdir(tmp_path)
    model = IncompleteReviewModel()
    result = asyncio.run(Orchestrator(llm_client=model).run(
        "Low plaque", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose", "visual_review": True},
    ))
    assert result.metadata["failed_step"] == "Assembly Visual Layout Review"
    assert error in result.metadata["error"]
    assert result.metadata["assembly_repair"]["replans"] == 0
    assert "composition" not in model.calls


def test_visual_review_uses_mesh_silhouettes_and_repairs_only_rejected_geometry(tmp_path, monkeypatch) -> None:
    reason = "The panel's top silhouette has square corners instead of clipped corners"
    outline = [[0, .25], [.25, 0], [.75, 0], [1, .25], [1, .75], [.75, 1], [.25, 1], [0, .75]]

    class SilhouetteModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            user = messages[1]["content"]
            if system.startswith("Describe the expected spatial arrangement"):
                payload = {"expected_layout": "A panel with clipped corners sits on a square base"}
            elif system.startswith("Describe only what you can see"):
                payload = {"subject": "panel on a base", "components": ["panel", "base"],
                           "arrangement": "the panel sits on the base"}
            elif system.startswith("You are given what the image was recognised as"):
                payload = {"matches": True, "discrepancies": [], "unobservable": []}
            elif system.startswith("Review a proposed part layout"):
                self.calls.append("review")
                request = json.loads(user[0]["text"])
                assert request["prompt"] == "Panel with clipped corners on a square base"
                png = base64.b64decode(user[1]["image_url"]["url"].split(",", 1)[1])
                with Image.open(BytesIO(png)) as image:
                    # Near the top-view corner, the square panel (blue) hides the base.
                    # After the cut, the same ray reaches the base (orange).
                    red, _, blue = image.getpixel((32, 332))
                payload = (
                    {"verdict": "revise", "observed_layout": "The top outline is square", "instances": ["panel"],
                     "geometry_only": True, "diagnostic": reason}
                    if blue > red else
                    {"verdict": "approve", "observed_layout": "The exposed base confirms the panel corners are cut",
                     "instances": []}
                )
            elif system.startswith("Generate geometry") and (request := json.loads(user)).get("review_feedback"):
                assert request["part"]["id"] == "panel" and request["review_feedback"] == reason
                self.calls.append("geometry:panel")
                payload = {"part": "panel", "method": "procedural",
                           "base": {"op": "extrude", "axis": "z", "outline": outline}}
            else:
                # The planner returns the exact same draft, even when asked to repair the mesh.
                return await super().chat_with_functions(messages, functions, function_call)
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    draft = deepcopy(DRAFT)
    for part in draft["parts"]:
        part["size_m"][:2] = [.5, .5]
    draft["size_m"] = [.5, .5, .15]
    draft["parts"][1]["purpose"] = "Panel with clipped corners"
    draft["instances"].reverse()  # Depth, not plan order, decides which surface is visible.
    model = SilhouetteModel(draft=draft)
    monkeypatch.chdir(tmp_path)
    context = asyncio.run(Orchestrator(llm_client=model).run(
        "Panel with clipped corners on a square base", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True},
    ))
    first, second = context.metadata["assembly_repair"]["rounds"]
    assert first["route"] == {
        "source": "visual_review", "action": "replan", "target": "geometry", "next_round": 2,
        "geometry_only": True, "instances": ["panel"], "reason": reason,
        "failure_kind": "unplaceable",
    }
    assert first["plan"] == second["plan"]
    assert first["visual_review"]["zero_roll_size_m"] == second["visual_review"]["zero_roll_size_m"]
    assert second["visual_review"]["verdict"] == "approve"
    assert second["route"]["action"] == "complete"
    assert model.calls.count("geometry:base") == 1
    assert model.calls.count("geometry:panel") == 2
    assert model.calls.count("composition") == 1


@pytest.mark.parametrize(("relation", "initial", "repaired"), [
    ("perpendicular", [.06, .04, .22], [.22, .04, .06]),
    ("parallel", [.22, .04, .06], [.06, .04, .22]),
])
@pytest.mark.parametrize("invalid_relation", [False, True])
def test_visual_approval_cannot_override_a_locked_joint_axis(
    tmp_path, monkeypatch, relation, initial, repaired, invalid_relation,
):
    class ApprovingModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            user = messages[1]["content"]
            if system.startswith("Describe only what you can see"):
                return {"choices": [{"message": {"content": json.dumps({
                    "subject": "two pieces", "components": ["panel", "base"],
                    "arrangement": "the pieces meet at a joint"})}}]}
            if system.startswith("You are given what the image was recognised as"):
                return {"choices": [{"message": {"content": json.dumps(
                    {"matches": True, "discrepancies": [], "unobservable": []})}}]}
            if system.startswith("Describe the expected spatial arrangement"):
                return {"choices": [{"message": {"content": json.dumps({
                    "expected_layout": f"Long axes should be {relation}",
                    "axis_relations": [{"first": "panel", "second": "base", "relation": relation}],
                })}}]}
            if system.startswith("Review a proposed part layout"):
                mapped_relation = relation
                if invalid_relation and self.draft["parts"][1]["size_m"] == initial:
                    if len(messages) == 2:
                        self.preview = user[1]["image_url"]["url"]
                        mapped_relation = "parallel" if relation == "perpendicular" else "perpendicular"
                    else:
                        assert "axis_pairs[0].relation must copy" in messages[-1]["content"]
                        assert user[1]["image_url"]["url"] == self.preview
                return {"choices": [{"message": {"content": json.dumps({
                    "verdict": "approve", "instances": [], "observed_layout": "Two pieces touching",
                    "diagnostic": None,
                    "axis_pairs": [{"first": "panel", "second": "base", "relation": mapped_relation}],
                })}}]}
            if system.startswith("A1 dimensions:"):
                request = json.loads(user)
                if repair := request.get("repair"):
                    assert "previous_plan" not in repair
                    self.draft["parts"][1]["size_m"] = repaired
                    _sync_envelope(self.draft)
            return await super().chat_with_functions(messages, functions, function_call)

    draft = deepcopy(DRAFT)
    draft["parts"][0]["size_m"] = [.12, .08, .35]
    draft["parts"][1]["size_m"] = initial
    _sync_envelope(draft)
    model = ApprovingModel(draft=draft)
    monkeypatch.chdir(tmp_path)
    execution = asyncio.run(Orchestrator(llm_client=model).run(
        f"Two pieces with {relation} long axes", branch=PipelineBranch.ASSEMBLY,
        # A review, a sizing repair and an envelope repair each re-run the planning
        # graph, so the preview budget would run out before the third round; this
        # scenario is about the routing, not the cheapest profile.
        context={"assembly_stage": "compose", "visual_review": True, "quality_profile": "high"},
    ))
    assert "error" not in execution.metadata
    rounds = execution.metadata["assembly_repair"]["rounds"]
    first, accepted = rounds[0], rounds[-1]
    # A sizing repair can make the accepted plan inconsistent with its own envelope,
    # so a follow-up round revises the envelope before the layout is accepted again.
    assert rounds[-1]["route"]["action"] == "complete"
    assert all(item["route"]["action"] == "replan" for item in rounds[:-1])
    assert first["visual_review"]["model_verdict"] == "approve"
    # The model approved, but the long axes could not reach the requested relation,
    # so geometry overrode it. The exact wording may be a size move or "cannot be X
    # at any roll"; either way the reviewer must be told what to change.
    diagnostic = first["visual_review"]["diagnostic"]
    assert diagnostic, "a rejected approval must explain the discrepancy"
    assert "size_m" in diagnostic or f"cannot be {relation} at any roll" in diagnostic
    assert first["visual_review"]["attempts"] == (2 if invalid_relation else 1)
    assert first["visual_review"]["model_calls"] == (3 if invalid_relation else 2)
    assert first["retries_within_round"] == int(invalid_relation)
    assert first["composition"] == {}
    assert accepted["visual_review"]["verdict"] == "approve"
    assert model.calls.count("geometry:panel") == 2
    assert model.calls.count("geometry:base") == 1
    assert model.calls.count("composition") == 1


def test_repair_cannot_trade_a_required_end_for_a_side_to_obtain_the_right_angle(tmp_path, monkeypatch):
    class EndJointModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            pair = {"first": "panel", "second": "base", "relation": "perpendicular"}
            if system.startswith("Describe the expected spatial arrangement"):
                payload = {"expected_layout": "Stem ends at crossbar",
                           "axis_relations": [{**pair, "first_contact": "end", "second_contact": "side"}]}
            elif system.startswith("Review a proposed part layout"):
                payload = {"verdict": "approve", "instances": [], "observed_layout": "Looks good",
                           "axis_pairs": [pair]}
            else:
                if system.startswith("A1 ") and (repair := json.loads(messages[1]["content"]).get("repair")):
                    if "at its end" not in repair["conflict"]["diagnostic"]:
                        # Old false approval: the stem now meets the crossbar halfway along its length.
                        self.draft["joints"][0]["b"]["normal"] = "+y"
                        # A new planner guess must not override the independent review's end requirement.
                        self.draft["axis_relations"] = [{**pair, "first_contact": "side", "second_contact": "side"}]
                    else:
                        self.draft["joints"][0]["b"]["normal"] = "-z"
                        self.draft["parts"][0]["size_m"] = [.12, .08, .08]
                return await super().chat_with_functions(messages, functions, function_call)
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    draft = deepcopy(DRAFT)
    draft["parts"][0]["size_m"] = [.08, .08, .12]
    draft["parts"][1]["size_m"] = [.04, .04, .23]
    draft["size_m"] = [.12, .08, .35]
    model = EndJointModel(draft=draft)
    monkeypatch.chdir(tmp_path)
    result = asyncio.run(Orchestrator(llm_client=model).run(
        "Stem ends at crossbar", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True},
    ))
    assert "error" not in result.metadata
    first, repaired, accepted = result.metadata["assembly_repair"]["rounds"]
    assert accepted["route"]["action"] == "complete"
    assert "at its side" in first["visual_review"]["diagnostic"]
    assert "at its end" in repaired["planning"]["validation_errors"][0]
    # The accepted revision changes only the base's size; the rejected +y face never
    # enters state, so the panel's own design and contacts are unchanged and its
    # geometry is reused. The base must be rebuilt, and composition runs once.
    assert model.calls.count("A1 intent") == model.calls.count("A1 construction") == 1
    assert model.calls.count("geometry:base") == 2
    assert model.calls.count("geometry:panel") == 1
    assert model.calls.count("composition") == 1
    scene = next(item["composition"] for item in result.artifacts.values() if "composition" in item)
    assert scene["size_m"] == pytest.approx([.12, .08, .31])


@pytest.mark.parametrize("contradiction", [False, True])
def test_text_only_plan_repairs_long_axis_before_spending_geometry_calls(monkeypatch, tmp_path, contradiction):
    class PlanningModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            if messages[0]["content"].startswith("A1 connections:"):
                if "repair" not in json.loads(messages[1]["content"]):
                    self.draft["axis_relations"] = [{
                        "first": "base", "second": "panel",
                        "relation": "parallel" if contradiction else "perpendicular",
                        "first_contact": "side", "second_contact": "end",
                    }]
                elif contradiction and self.draft["axis_relations"][0]["relation"] == "parallel":
                    self.draft["axis_relations"][0]["relation"] = "perpendicular"
                else:
                    self.draft["parts"][0]["size_m"] = [.12, .08, .08]
            return await super().chat_with_functions(messages, functions, function_call)

    draft = deepcopy(DRAFT)
    draft["parts"][0]["size_m"] = [.08, .08, .12]
    draft["parts"][1]["size_m"] = [.04, .04, .23]
    draft["size_m"] = [.12, .08, .35]
    model = PlanningModel(draft=draft)
    monkeypatch.chdir(tmp_path)
    result = _run(model)
    assert "error" not in result.metadata
    assert model.calls.count("A1 connections") == 2 + int(contradiction)
    assert model.calls.count("geometry:base") == 1
    scene = next(item["composition"] for item in result.artifacts.values() if "composition" in item)
    assert scene["size_m"] == pytest.approx([.12, .08, .31])


def test_placement_proposal_rotates_two_overlapping_members_in_opposite_directions():
    draft = deepcopy(DRAFT)
    draft["parts"][1]["size_m"] = [.4, .1, .1]
    draft["instances"].append({"id": "second", "part": "panel"})
    draft["joints"] = [
        {"a": {"instance": "base", "uv": [.5, y], "normal": "+z"},
         "b": {"instance": name, "uv": [0, .5], "normal": "-z"}}
        for name, y in (("panel", .25), ("second", .75))
    ]
    plan = AssemblyDraft.model_validate(draft).to_plan()
    meshes = {p.id: _box(list(p.size_m)) for p in plan.parts}
    constraints = [
        {"first": first, "second": second, "relation": "perpendicular"}
        for first, second in (("base", "panel"), ("second", "base"))
    ]

    class AcceptProposal(LLMClient):
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            request = json.loads(messages[1]["content"])
            schema = response_format["json_schema"]["schema"]["anyOf"][0]["properties"]["joints"]
            assert schema["minItems"] == schema["maxItems"] == 2
            rows = [item["properties"] for item in schema["prefixItems"]]
            assert [row["child"]["const"] for row in rows] == ["panel", "second"]
            assert all(set(row["roll_deg"]["enum"]) == {-90, 90} for row in rows)
            return {"choices": [{"message": {"content": json.dumps({"joints": request["suggested_joints"]})}}]}

    result = asyncio.run(compose_assembly(AcceptProposal(), plan.model_dump(mode="json"), meshes, {},
                                          prompt="Two crosspieces", axis_constraints=constraints))
    assert {row["roll_deg"] for row in result["settings"]["joints"]} == {-90, 90}
    assert result["composition"]["size_m"] == pytest.approx([.6, 1, .15])


def test_fix32_compose_assembly_is_fast_first_and_escalates_on_conflict() -> None:
    """FIX-32: compose_assembly runs attempt 1 with thinking=False and escalates to True on validation retry."""
    from shapeforge.llm_clients import _THINKING

    plan = AssemblyDraft.model_validate(DRAFT).to_plan()
    meshes = {part.id: _box(list(part.size_m)) for part in plan.parts}
    thinking_flags: list[bool | None] = []

    class ThinkingSpy(LLMClient):
        supports_json_schema = True

        async def chat_with_functions(
            self, messages, functions, function_call="auto", *, response_format=None,
        ):
            thinking_flags.append(_THINKING.get())
            if len(thinking_flags) == 1:
                payload = {"joints": [{"child": "ghost", "roll_deg": 0}]}
            else:
                payload = {"joints": [{"child": "panel", "roll_deg": 0}]}
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    trace: dict[str, Any] = {}
    result = asyncio.run(compose_assembly(
        ThinkingSpy(), plan.model_dump(mode="json"), meshes, trace, prompt="plaque",
    ))
    assert trace["attempts"] == 2
    assert thinking_flags == [False, True]
    assert result["settings"] == {"joints": [{"child": "panel", "roll_deg": 0.0}]}


def test_fix32_default_camera_direction_is_three_quarter_not_steep_top_down() -> None:
    """FIX-32: default export camera frames a readable 3/4 elevation instead of ~57° top-down."""
    import math

    from shapeforge.assembly_export import DEFAULT_RENDER_SETTINGS

    dx, dy, dz = DEFAULT_RENDER_SETTINGS["camera"]["direction"]
    assert dx > 0 and dy < 0 and dz > 0, "camera must stand front-right-above (-Y front, +X right, +Z up)"
    horizontal = math.hypot(dx, dy)
    elevation_deg = math.degrees(math.atan2(dz, horizontal))
    azimuth_deg = math.degrees(math.atan2(dx, -dy))
    assert 15.0 <= elevation_deg <= 35.0, f"expected 3/4 elevation in [15°, 35°], got {elevation_deg:.1f}°"
    assert 25.0 <= azimuth_deg <= 50.0, f"expected 3/4 azimuth in [25°, 50°], got {azimuth_deg:.1f}°"


def test_reviewed_relation_must_hold_after_final_roll(tmp_path, monkeypatch):
    class RollingModel(ComposeModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            pair = {"first": "base", "second": "panel", "relation": "parallel"}
            if system.startswith("Describe the expected spatial arrangement"):
                payload = {"expected_layout": "Parallel beams", "axis_relations": [pair]}
            elif system.startswith("Review a proposed part layout"):
                payload = {"verdict": "approve", "instances": [], "observed_layout": "Parallel at zero roll",
                           "axis_pairs": [pair]}
            else:
                if system.startswith("Place the already designed parts"):
                    self.rolls["panel"] = 90 if len(messages) == 2 else 180
                return await super().chat_with_functions(messages, functions, function_call)
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    monkeypatch.chdir(tmp_path)
    model = RollingModel()
    result = asyncio.run(Orchestrator(llm_client=model).run(
        "Parallel beams", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True},
    ))
    assert "error" not in result.metadata
    assert "measured 90" in result.metadata["composition"]["validation_errors"][0]
    scene = next(item["composition"] for item in result.artifacts.values() if "composition" in item)
    assert scene["size_m"] == pytest.approx([.6, .4, .15])
    assert model.calls.count("A1 intent") == model.calls.count("geometry:panel") == 1


def test_scene_document_round_trip_keeps_materials_and_transforms() -> None:
    document = _document()
    scene = parse_scene_document(document)

    assert [part.id for part in scene.plan.parts] == ["base", "panel"]
    assert scene.parts["panel"].material["base_color"] == "#b02030"
    assert [instance.id for instance in scene.instances] == ["base", "panel"]
    assert scene.to_document() == document


def test_geometry_names_the_key_mismatch_instead_of_a_generic_shape_error() -> None:
    part = PLAN["parts"][1]
    misplaced = {
        "part": "panel", "method": "procedural",
        "base": {"op": "revolve", "axis": "z", "profile": [[1, 0], [1, 1]]},
        "segments": 64,
    }
    with pytest.raises(ValueError, match="unexpected top-level key\\(s\\) 'segments'"):
        _validate_geometry(misplaced, part)

    without_base = {"part": "panel", "method": "procedural"}
    with pytest.raises(ValueError, match="base is missing"):
        _validate_geometry(without_base, part)

    unknown_method = {"part": "panel", "method": "solid"}
    with pytest.raises(ValueError, match="method must be 'mesh' or 'procedural'"):
        _validate_geometry(unknown_method, part)


def test_radii_expand_along_the_full_length_without_inventing_a_missing_profile_height():
    part = {**PLAN["parts"][1], "size_m": [.04, .04, .25]}
    base = {"op": "revolve", "axis": "z", "segments": 24}
    payload = {"part": "panel", "method": "procedural"}
    solid = _validate_geometry({**payload, "base": {**base, "radii": [1, .9, .8]}}, part)
    assert solid["operations"] == [{**base, "profile": [[1, 0], [.9, .5], [.8, 1]]}]
    assert {v[2] for v in solid["vertices_m"]} == {0, .125, .25}
    with pytest.raises(ValueError, match="zero height"):
        _validate_geometry({**payload, "base": {**base, "profile": [[.02, .0125], [.02, .0125]]}}, part)


def test_taper_must_reach_the_side_contact_not_only_the_profile_bounds():
    part = {**PLAN["parts"][0], "size_m": [.18, .12, .12]}
    base = {"op": "revolve", "axis": "x", "segments": 24}
    payload = {"part": "base", "method": "procedural"}
    with pytest.raises(ValueError, match=r"side contacts at x=\[0\.5\]"):
        _validate_geometry({**payload, "base": {**base, "radii": [1, .25]}}, part)
    solid = _validate_geometry({**payload, "base": {**base, "radii": [.8, 1, .8]}}, part)
    assert any(vertex == pytest.approx([.09, .06, .12]) for vertex in solid["vertices_m"])


def test_redundant_radial_cap_points_preserve_the_solid_and_its_rebuild_recipe():
    part = {**PLAN["parts"][1], "size_m": [.1, .1, .1]}

    def solid(profile):
        return _validate_geometry({
            "part": "panel", "method": "procedural",
            "base": {"op": "revolve", "axis": "z", "segments": 16, "profile": profile},
        }, part)

    clean = [[.04, .01], [.025, .065], [.015, .095]]
    assert solid([[0, .01], *clean, [.01, .095], [.005, .095], [.005, .095], [0, .095]]) == solid(clean)
    with pytest.raises(ValueError, match="strictly increase"):
        solid([*clean, [.02, .095]])  # A lip extending beyond the solid cannot be silently removed.
    with pytest.raises(ValueError, match="strictly increase"):
        solid([*clean, [.01, .095], [.005, .10]])  # Not an end cap.


def test_dense_revolve_survives_geometry_validation_and_offline_rebuild() -> None:
    document = _document()
    dense = _validate_geometry({
        "part": "panel", "method": "procedural",
        "base": {"op": "revolve", "axis": "x", "segments": 8, "profile": [[1, i / 127] for i in range(128)]},
    }, PLAN["parts"][1])
    document["parts"][1]["geometry"] = dense
    scene = parse_scene_document(document)
    assert len(scene.parts["panel"].geometry["faces"]) == 2048
    assert len({vertex[0] for vertex in scene.parts["panel"].geometry["vertices_m"]}) == 128


def test_model_authored_mesh_can_exceed_legacy_limit_but_not_use_procedural_budget() -> None:
    for segments in (24, 48):
        vertices, faces = build_part_operations([{
            "op": "revolve", "axis": "z", "segments": segments, "profile": [[1, 0], [1, .5], [1, 1]],
        }])
        payload = {"part": "base", "method": "mesh", "vertices": vertices, "faces": faces}
        if segments == 24:
            assert len(_validate_geometry(payload, PLAN["parts"][0])["faces"]) == 144
        else:
            with pytest.raises(ValueError, match="128"):
                _validate_geometry(payload, PLAN["parts"][0])


def test_triangle_limit_counts_repeated_instances_in_compose_and_rebuild() -> None:
    document = _document()
    draft = deepcopy(DRAFT)
    repeat = deepcopy(draft["joints"][0])
    for index in range(8):
        instance = f"extra{index}"
        draft["instances"].append({"id": instance, "part": "panel"})
        draft["joints"].append({**repeat, "b": {**repeat["b"], "instance": instance}})
    plan = AssemblyDraft.model_validate(draft).to_plan()
    panel = _validate_geometry({
        "part": "panel", "method": "procedural",
        "base": {"op": "revolve", "axis": "x", "segments": 32, "profile": [[1, i / 14] for i in range(15)]},
    }, plan.parts[1].model_dump(mode="json"))
    meshes = {"base": GEOMETRIES["base"]["geometry"], "panel": panel}
    with pytest.raises(CompositionError, match="8652 triangles; limit is 8192"):
        compose(plan, (), meshes)
    document["plan"] = plan.model_dump(mode="json")
    document["parts"][1]["geometry"] = panel
    with pytest.raises(AssemblySceneError, match="8652 triangles; limit is 8192"):
        parse_scene_document(document)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda doc: doc.update(extra=True), "unexpected field"),
        (lambda doc: doc["instances"].pop(), "one entry per planned instance"),
        (lambda doc: doc["instances"][1].update(rotation=[float("nan"), 0.0, 0.0]), "must contain finite values"),
        (lambda doc: doc["render_settings"]["camera"].update(tilt=5.0), "unexpected field"),
        (lambda doc: doc["instances"][1].update(id="ghost"), "not declared by the plan"),
        (lambda doc: doc["parts"][0]["geometry"].update(
            vertices_m=[[x * 0.5, y, z] for x, y, z in doc["parts"][0]["geometry"]["vertices_m"]],
        ), "spans"),
        (lambda doc: doc["parts"][1].update(part_id="base"), "two entries"),
    ],
)
def test_scene_document_rejects_tampered_input(mutate: Any, message: str) -> None:
    document = _document()
    mutate(document)

    with pytest.raises(AssemblySceneError, match=message):
        parse_scene_document(document)


class FakeDaemon:
    def __init__(self) -> None:
        self.is_running = False
        self.started: list[str] = []
        self.stopped = False
        self.calls: list[tuple[str, dict[str, Any]]] = []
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
        self.calls.append((method, params))
        if method == "health_check":
            return {"blender_version": "test-version"}
        if method == "add_custom_mesh":
            self.meshes.append(params)
            return {"object_id": params["name"]}
        if method == "render":
            Image.new("RGB", (2, 2), "white").save(params["output_path"])
        if method == "export":
            Path(params["path"]).write_bytes(b"BLENDER" + b"0" * 16)
        if method == "export_part_materials_glb":
            Path(params["path"]).write_bytes(_fake_glb(self.meshes))
        return {"success": True}


def _fake_glb(meshes: list[dict[str, Any]]) -> bytes:
    """A faithful GLB: world-space positions per exported object, glTF Y-up.

    The publication path measures the real file, so a placeholder that carries
    no geometry would model the exporter incorrectly.
    """
    positions: list[list[float]] = []
    nodes: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []
    binary = bytearray()
    for index, mesh in enumerate(meshes):
        transform = mesh["transform"]
        pose = Transform(tuple(transform["location"]), tuple(transform["rotation"]))
        for vertex in mesh["vertices"]:
            x, y, z = pose.apply(tuple(vertex))
            positions.append([x, z, -y])
        start = len(binary)
        for point in positions:
            binary += struct.pack("<3f", *point)
        views.append({"buffer": 0, "byteOffset": start, "byteLength": 12 * len(positions)})
        accessors.append({
            "bufferView": index, "componentType": 5126, "count": len(positions),
            "type": "VEC3", "min": [min(p[axis] for p in positions) for axis in range(3)],
            "max": [max(p[axis] for p in positions) for axis in range(3)],
        })
        nodes.append({"name": mesh["name"], "mesh": index})
        positions = []
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views, "accessors": accessors,
        "meshes": [{"primitives": [{"attributes": {"POSITION": index}, "mode": 4}]}
                   for index in range(len(nodes))],
    }
    payload = json.dumps(document).encode()
    payload += b" " * (-len(payload) % 4)
    binary.extend(b"\x00" * (-len(binary) % 4))
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(payload) + 8 + len(binary))
        + struct.pack("<I4s", len(payload), b"JSON") + payload
        + struct.pack("<I4s", len(binary), b"BIN\x00") + bytes(binary)
    )


class FakeOrchestrator:
    def __init__(self, execution: ExecutionContext, daemon: FakeDaemon) -> None:
        self.execution = execution
        self.daemon_client = daemon
        self.calls: list[tuple[str, PipelineBranch | None, dict[str, Any] | None]] = []
        self.closed = False

    async def run(
        self, prompt: str, branch: PipelineBranch | None = None, context: dict[str, Any] | None = None,
    ) -> ExecutionContext:
        self.calls.append((prompt, branch, context))
        return self.execution

    async def aclose(self) -> None:
        self.closed = True


def _execution() -> ExecutionContext:
    composition = _composition()
    execution = ExecutionContext(
        session_id="s1", user_prompt="plaque", branch=PipelineBranch.ASSEMBLY,
    )
    execution.artifacts["s1_planner"] = {"assembly_plan": PLAN}
    for part_id in ("base", "panel"):
        execution.artifacts[f"s1_part_{part_id}"] = GEOMETRIES[part_id]
        execution.artifacts[f"s1_material_{part_id}"] = {
            "part_id": part_id, "material": MATERIALS[part_id],
        }
    execution.artifacts["s1_compose"] = {
        "settings": {"joints": [{"child": "panel", "roll_deg": 0}]},
        "composition": composition,
    }
    execution.metadata["geometry"] = {
        part_id: {"attempts": 1, "validation_errors": []} for part_id in GEOMETRIES
    }
    execution.metadata["materials"] = {
        part_id: {"attempts": 1, "validation_errors": []} for part_id in MATERIALS
    }
    execution.metadata["composition"] = {"attempts": 1, "validation_errors": []}
    execution.metadata["steps"] = [
        {"id": "s1_planner", "name": "Assembly Planning", "depends_on": [], "status": "completed"},
        *(
            {"id": f"s1_{kind}_{part}", "name": f"Part {kind.title()}: {part}", "status": "completed"}
            for kind in ("geometry", "material") for part in ("base", "panel")
        ),
        {"id": "s1_compose", "name": "Assembly Composition",
         "depends_on": ["s1_material_base", "s1_material_panel"], "status": "completed"},
    ]
    return execution


def install(monkeypatch: pytest.MonkeyPatch, orchestrator: Any) -> None:
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: orchestrator)


def _published_report(root: Path, bucket: str) -> dict[str, Any]:
    [report] = (root / bucket).glob("*/assembly_report.json")
    data = json.loads(report.read_text(encoding="utf-8"))
    assert Path(data["outputs"]["report"]) == report
    return data


def _size_requirements(path: Path, width: float = 0.6) -> Path:
    path.write_text(json.dumps({
        "schema_version": 1,
        "checks": [{"id": "overall-width", "kind": "size", "axis": "x", "meters": width}],
    }), encoding="utf-8")
    return path


def test_compose_cli_writes_the_offline_scene_without_blender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = _execution()
    daemon = FakeDaemon()
    orchestrator = FakeOrchestrator(execution, daemon)
    install(monkeypatch, orchestrator)
    monkeypatch.setattr(cli, "find_blender", lambda: pytest.fail("--no-blender must not autodetect Blender"))

    output = tmp_path / "compose"
    code = cli.main(["assembly-compose", "plaque", "-o", str(output), "--no-blender"])

    assert code == 0
    assert orchestrator.calls == [
        ("plaque", PipelineBranch.ASSEMBLY, {"assembly_stage": "compose", "quality_profile": "preview"}),
    ]
    assert not daemon.started
    report = _published_report(output, "diagnostics")
    scene_path = Path(report["outputs"]["scene"])
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    assert scene["size_m"] == [0.6, 0.4, 0.15]
    assert [part["part_id"] for part in scene["parts"]] == ["base", "panel"]
    assert report["publication"]["status"] == "unverified"
    assert report["status"] == "ok"
    assert not (output / "accepted").exists()
    assert report["export"] == {"status": "skipped", "reason": "--no-blender"}
    assert report["assembly"]["status"] == "ok"
    assert report["acceptance"]["status"] == "ok"
    assert report["conformance"]["status"] == "unverified"


@pytest.mark.parametrize(("width", "export", "strict", "status", "publication", "code"), [
    (0.6, True, True, "ok", "accepted", 0),
    (0.7, True, True, "failed", "rejected", 3),
    (0.7, True, False, "failed", "rejected", 0),
    (None, True, False, "unverified", "unverified", 0),
    (0.6, False, True, "ok", "unverified", 3),
])
def test_compose_cli_distinguishes_export_from_strict_conformance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    width: float | None, export: bool, strict: bool, status: str, publication: str, code: int,
) -> None:
    daemon = FakeDaemon()
    install(monkeypatch, FakeOrchestrator(_execution(), daemon))
    args = ["assembly-compose", "plaque", "-o", str(tmp_path / "out")]
    args += ["--blender", "/fake/blender"] if export else ["--no-blender"]
    if strict:
        args.append("--strict-acceptance")
    if width is not None:
        args += ["--requirements", str(_size_requirements(tmp_path / "requirements.json", width))]

    assert cli.main(args) == code
    output = tmp_path / "out"
    bucket = "accepted" if publication == "accepted" else "diagnostics"
    report = _published_report(output, bucket)
    assert report["publication"]["status"] == publication
    assert (output / "accepted").exists() is (publication == "accepted")
    assert report["assembly"]["status"] == report["acceptance"]["status"] == "ok"
    assert report["export"]["status"] == ("ok" if export else "skipped")
    assert report["conformance"]["status"] == status
    assert report["status"] == ("ok" if code == 0 else "failed")
    manifest_path = Path(report["publication"]["manifest"])
    manifest = json.loads(manifest_path.read_text())
    paths = {item["path"]: item for item in manifest["files"]}
    assert ("assembly.glb" in paths) is export
    if publication == "accepted":
        assert set(paths) == {Path(value).name for value in report["outputs"].values()}
        for name, item in paths.items():
            contents = (manifest_path.parent / name).read_bytes()
            assert item["sha256"] == hashlib.sha256(contents).hexdigest()
            assert item["bytes"] == len(contents)
    assert not list(output.glob(".attempt-*"))
    assert f"Requirements: {status}" in capsys.readouterr().out


@pytest.mark.parametrize(("design", "width", "success"), [
    ("panel", "60 cm", True), ("panel", "70 cm", False), ("missing", "60 cm", False), ("base", "60 cm", True),
])
def test_user_brief_and_independent_file_gate_publication_separately(
    tmp_path, monkeypatch, design, width, success,
):
    orchestrator = FakeOrchestrator(_execution(), FakeDaemon())
    install(monkeypatch, orchestrator)
    project = tmp_path / "brief.json"
    project.write_text(json.dumps({
        "schema_version": 1, "style": "Art Deco", "role_map": {"sign": design},
        "constraints": [{"id": "user-width", "kind": "exact", "axis": "x", "meters": width}],
    }))
    reference = tmp_path / "requirements.json"
    reference.write_text(json.dumps({"schema_version": 1, "checks": [
        {"id": "private-answer", "kind": "count", "part": "sign", "count": 1},
        {"id": "secret", "kind": "size", "axis": "x", "meters": .6, "tolerance_m": .00321},
    ]}))
    output = tmp_path / "attempts"
    code = cli.main(["assembly-compose", "plaque", "-o", str(output), "--blender", "/fake/blender",
                     "--brief", str(project), "--strict-acceptance", "--requirements", str(reference)])
    assert code == (0 if success else 3)
    sent = orchestrator.calls[0][0]
    assert "Art Deco" in sent and "private-answer" not in sent and "0.00321" not in sent
    report = _published_report(output, "accepted" if success else "diagnostics")
    assert report["prompt"] == report["design_brief"]["prompt"] == "plaque"
    assert report["verdicts"] == {"technical": "ok", "visual": "unverified",
                                  "independent": "failed" if design == "missing" else "ok"}
    assert report["brief_validation"]["status"] == ("ok" if success else "failed")
    if design == "missing":
        assert "missing" in report["conformance"]["checks"][0]["detail"]
    assert report["publication"]["status"] == ("accepted" if success else "rejected")


def test_contradiction_between_prompt_and_project_never_starts_provider(tmp_path, monkeypatch):
    project = tmp_path / "brief.json"
    project.write_text(json.dumps({"schema_version": 1, "constraints": [
        {"id": "user-width", "kind": "exact", "axis": "x", "meters": "30 cm"},
    ]}))
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: pytest.fail("planner was invoked"))
    assert cli.main(["assembly-compose", "Общая ширина 1 м", "-o", str(tmp_path),
                     "--brief", str(project)]) == 2
    report = _published_report(tmp_path, "diagnostics")
    assert report["failed_step"] == "Setup" and "user-width" in report["error"]
    assert "assembly.x" in report["error"] and "correct" in report["error"]


def test_compose_cli_reports_export_failure_without_losing_scene_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenExportDaemon(FakeDaemon):
        async def call(self, method, params=None, **kwargs):
            if method == "export_part_materials_glb":
                raise RuntimeError("GLB export failed")
            return await super().call(method, params, **kwargs)

    install(monkeypatch, FakeOrchestrator(_execution(), BrokenExportDaemon()))
    path = tmp_path / "requirements.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "checks": [{"id": "one-panel", "kind": "count", "part": "panel", "count": 1}],
    }), encoding="utf-8")

    output = tmp_path / "out"
    assert cli.main([
        "assembly-compose", "plaque", "-o", str(output), "--blender", "/fake/blender", "--requirements", str(path),
    ]) == 1
    report = _published_report(output, "diagnostics")
    assert report["publication"]["status"] == "failed"
    assert report["assembly"]["status"] == report["conformance"]["status"] == "ok"
    assert report["export"]["status"] == "failed"
    assert Path(report["outputs"]["scene"]).is_file()
    assert report["outputs"]["glb"] is None


@pytest.mark.parametrize("with_file", [True, False])
def test_compose_cli_rejects_bad_requirements_before_model_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_file: bool,
) -> None:
    args = ["assembly-compose", "plaque", "-o", str(tmp_path / "out"), "--strict-acceptance"]
    if with_file:
        path = tmp_path / "requirements.json"
        path.write_text('{"schema_version": 1, "checks": []}', encoding="utf-8")
        args += ["--requirements", str(path)]
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: pytest.fail("invalid inputs reached model"))
    code = cli.main(args)
    assert code == 2
    report = _published_report(tmp_path / "out", "diagnostics")
    assert report["failed_step"] == "Setup"
    assert report["assembly"]["status"] == "failed"
    assert report["export"]["status"] == "skipped"
    assert report["conformance"]["status"] == "unverified"


def test_corrupt_or_interrupted_attempt_never_reuses_previous_exports(tmp_path, monkeypatch):
    class BrokenDaemon(FakeDaemon):
        async def call(self, method, params=None, **kwargs):
            if method == "export_part_materials_glb":
                Path(params["path"]).write_bytes(b"glTF truncated")
                return {"success": True}
            return await super().call(method, params, **kwargs)

    class InterruptedDaemon(FakeDaemon):
        async def call(self, method, params=None, **kwargs):
            if method == "export_part_materials_glb":
                raise KeyboardInterrupt
            return await super().call(method, params, **kwargs)

    output = tmp_path / "out"
    args = ["assembly-compose", "plaque", "-o", str(output), "--blender", "/fake/blender",
            "--strict-acceptance", "--requirements", str(_size_requirements(tmp_path / "requirements.json"))]
    install(monkeypatch, FakeOrchestrator(_execution(), FakeDaemon()))
    assert cli.main(args) == 0
    first = _published_report(output, "accepted")
    install(monkeypatch, FakeOrchestrator(_execution(), BrokenDaemon()))
    assert cli.main(args) == 1
    rejected = _published_report(output, "diagnostics")
    # The exporter now measures the file it just wrote, so a corrupt GLB fails
    # at export instead of reaching publication validation.
    assert rejected["failed_step"] == "Assembly export"
    assert rejected["outputs"]["glb"] != first["outputs"]["glb"]
    install(monkeypatch, FakeOrchestrator(_execution(), InterruptedDaemon()))
    with pytest.raises(KeyboardInterrupt):
        cli.main(args)
    assert _published_report(output, "accepted") == first
    assert _published_report(output, "diagnostics") == rejected
    assert not list(output.glob(".attempt-*"))


def test_concurrent_compose_commits_each_complete_attempt(tmp_path, monkeypatch):
    barrier = Barrier(3)
    release = Event()

    class BlockingDaemon(FakeDaemon):
        async def call(self, method, params=None, **kwargs):
            if method == "export_part_materials_glb":
                barrier.wait(timeout=5)
                assert release.wait(timeout=5)
            return await super().call(method, params, **kwargs)

    monkeypatch.setattr(cli, "_build_assembly_orchestrator",
                        lambda args: FakeOrchestrator(_execution(), BlockingDaemon()))
    output = tmp_path / "out"
    args = ["assembly-compose", "plaque", "-o", str(output), "--blender", "/fake/blender",
            "--strict-acceptance", "--requirements", str(_size_requirements(tmp_path / "requirements.json"))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = (pool.submit(cli.main, args) for _ in range(2))
        try:
            barrier.wait(timeout=5)
            assert not (output / "accepted").exists()
        finally:
            release.set()
        assert first.result(timeout=5) == second.result(timeout=5) == 0
    reports = sorted((output / "accepted").glob("*/assembly_report.json"))
    assert len(reports) == 2
    for path in reports:
        report = json.loads(path.read_text())
        assert all(Path(file).is_file() and Path(file).parent == path.parent for file in report["outputs"].values())
        assert (path.parent / "assembly_manifest.json").is_file()

def test_rebuild_places_parts_and_exports_without_an_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _document()
    source = tmp_path / "assembly_scene.json"
    source.write_text(json.dumps(document), encoding="utf-8")
    daemon = FakeDaemon()
    monkeypatch.setattr(assembly_export, "BlenderDaemonClient", lambda: daemon)
    output = tmp_path / "rebuilt"

    code = cli.main([
        "assembly-rebuild", str(source), "-o", str(output), "--blender", "/fake/blender",
    ])

    assert code == 0
    assert daemon.started == ["/fake/blender"]
    assert daemon.stopped is True
    calls = [method for method, _ in daemon.calls]
    assert calls == [
        "health_check", "clear_scene", "add_custom_mesh", "add_custom_mesh", "add_primitive",
        "set_camera", "set_lighting", "render", "export", "export_part_materials_glb",
    ]
    base, panel = daemon.meshes
    assert base["transform"] == {"location": [0.0, 0.0, 0.025], "rotation": [0.0, 0.0, 0.0]}
    assert base["vertices"][0] == [-0.3, -0.2, -0.025]
    assert panel["transform"]["location"] == [0.0, 0.0, 0.1]
    assert base["part_material"]["base_color"] == "#8a6a44"
    assert panel["part_material"]["base_color"] == "#b02030"
    ground = next(params for method, params in daemon.calls if method == "add_primitive")
    assert ground["type"] == "PLANE"
    assert ground["transform"]["location"][2] == pytest.approx(-0.001)
    glb = next(params for method, params in daemon.calls if method == "export_part_materials_glb")
    assert glb["objects"] == ["inst_base", "inst_panel"]
    assert (output / "assembly_render.png").is_file()
    assert (output / "assembly.blend").is_file()
    assert (output / "assembly.glb").is_file()
    report = json.loads((output / "assembly_rebuild_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"


def test_rebuild_accepts_the_camera_persisted_by_the_first_export(tmp_path: Path) -> None:
    """The saved scene carries the fitted camera; rebuild must accept it as-is."""
    document = _document()
    document["render_settings"]["camera"].update({
        "location": [0.8072, -1.1531, 2.216], "rotation": [32.7187, 0.0, 34.992],
    })

    scene = parse_scene_document(document)

    assert scene.settings["camera"]["location"] == [0.8072, -1.1531, 2.216]
    assert scene.settings["camera"]["rotation"] == [32.7187, 0.0, 34.992]
    assert scene.to_document() == document


def test_rebuild_rejects_a_partial_camera_override(tmp_path: Path) -> None:
    document = _document()
    document["render_settings"]["camera"]["location"] = [1.0, 2.0, 3.0]

    with pytest.raises(AssemblySceneError, match="both location and rotation"):
        parse_scene_document(document)


@pytest.mark.parametrize(("settings", "error"), [
    ({"render": {"resolution_x": 4096, "resolution_y": 4096}}, "pixels"),
    ({"render": {"samples": 513}}, "samples"),
    ({"lighting": {"rig": "HDRI", "params": {"hdri_path": "/not-an-assembly-input"}}}, "external assets"),
])
def test_rebuild_rejects_unbounded_or_external_render_settings(settings, error):
    document = _document()
    document["render_settings"].update(settings)
    with pytest.raises(AssemblySceneError, match=error):
        parse_scene_document(document)


def test_rebuild_rejects_unknown_saved_recipe():
    document = _document()
    geometry = document["parts"][0]["geometry"]
    geometry.update(method="procedural", operations=[{"op": "not-a-supported-operation"}])
    with pytest.raises(AssemblySceneError, match="operations.*invalid"):
        parse_scene_document(document)


def test_rebuild_rejects_oversize_file_before_blender(tmp_path, monkeypatch, capsys):
    from shapeforge.assembly_limits import MAX_SCENE_BYTES

    source = tmp_path / "oversize.json"
    with source.open("wb") as stream:
        stream.truncate(MAX_SCENE_BYTES + 1)
    monkeypatch.setattr(cli, "find_blender", lambda: pytest.fail("unvalidated scene reached Blender"))
    assert cli.main(["assembly-rebuild", str(source), "-o", str(tmp_path / "out")]) == 2
    assert "JSON exceeds" in capsys.readouterr().err


def test_rebuild_rejects_a_malformed_scene(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "scene.json"
    source.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")

    code = cli.main(["assembly-rebuild", str(source), "-o", str(tmp_path / "out")])

    assert code == 2
    assert "scene.prompt" in capsys.readouterr().err


def _repair_draft(plan: dict[str, Any]) -> dict[str, Any]:
    """The saved plan in the planner's draft format, with inline joint anchors."""
    anchors = {part["id"]: {a["id"]: a for a in part["anchors"]} for part in plan["parts"]}
    instance_parts = {i["id"]: i["part"] for i in plan["instances"]}

    def endpoint(end: dict[str, Any]) -> dict[str, Any]:
        anchor = anchors[instance_parts[end["instance"]]][end["anchor"]]
        axis = "xyz".index(anchor["normal"][1])
        position = anchor["position"]
        return {"instance": end["instance"], "uv": position[:axis] + position[axis + 1:],
                "normal": anchor["normal"]}

    return {
        **plan,
        "parts": [{k: v for k, v in part.items() if k != "anchors"} for part in plan["parts"]],
        "joints": [{"a": endpoint(j["parent"]), "b": endpoint(j["child"])} for j in plan["joints"]],
    }


def test_a_repair_that_only_reworks_prose_is_rejected_before_another_round(tmp_path, monkeypatch) -> None:
    class Reword(RepairModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            if "repair" in json.loads(messages[1]["content"]):
                self.draft["name"] = "reworded plaque"
                self.draft["parts"][0]["purpose"] = "unrelated new prose"
            return await super().chat_with_functions(messages, functions, function_call)

    monkeypatch.chdir(tmp_path)
    result = _run(Reword("unresolved"))
    assert "left the conflicting geometry unchanged" in result.metadata["error"]
    assert result.metadata["assembly_repair"]["replans"] == 1


def test_a_repair_that_moves_an_axis_is_accepted(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = _run(RepairModel("resize"))
    plan = result.metadata["assembly_repair"]["rounds"][-1]["plan"]
    assert plan["parts"][1]["size_m"] == [.12, .1, .1]
    assert "error" not in result.metadata


def _bed_plan(headboard_size: list[float]) -> dict[str, Any]:
    """A bed whose headboard must meet two neighbors with opposite face roles."""
    return {
        "name": "bed",
        "size_m": [1.4, 2.0, 1.0],
        "root": "frame_top",
        "instances": [
            {"id": "frame_top", "part": "frame_top"},
            {"id": "headboard", "part": "headboard"},
            {"id": "left_leg", "part": "left_leg"},
        ],
        "parts": [
            {"id": "frame_top", "purpose": "top", "size_m": [1.4, 2.0, 0.1], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                         {"id": "a1", "position": [0.0, 0.5, 1.0], "normal": "+z"}]},
            {"id": "headboard", "purpose": "headboard", "size_m": headboard_size, "up": "+y", "front": "-z",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"},
                         {"id": "a1", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "left_leg", "purpose": "leg", "size_m": [0.1, 0.1, 1.0], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "joints": [
            {"parent": {"instance": "frame_top", "anchor": "a0"},
             "child": {"instance": "headboard", "anchor": "a0"}},
            {"parent": {"instance": "headboard", "anchor": "a1"},
             "child": {"instance": "left_leg", "anchor": "a0"}},
        ],
    }


def test_contradictory_contacts_report_one_diagnosis_instead_of_cycling_the_size() -> None:
    """A part asked for both an end and a side contact must not get alternating advice.

    The previous check judged each pair alone: it told the model to move the long
    axis to z, then to x, then back to z, so the third attempt resubmitted a size
    the first attempt had already been rejected with. Retrying cannot converge
    when one advice breaks another pair, so the set is named once as unsatisfiable.
    """
    from shapeforge.assembly_agent import _AxisIntent, _locked_axis_conflict
    from shapeforge.composition import joint_roll_frames

    pairs = [
        _AxisIntent.model_validate({
            "first": "headboard", "second": "frame_top", "relation": "perpendicular",
            "first_contact": "end", "second_contact": "side",
        }),
        _AxisIntent.model_validate({
            "first": "left_leg", "second": "headboard", "relation": "perpendicular",
            "first_contact": "end", "second_contact": "side",
        }),
    ]
    diagnostics = []
    for size in ([1.2, 0.2, 0.8], [0.8, 0.2, 1.2], [1.2, 0.2, 0.8]):
        plan = AssemblyPlan.model_validate(_bed_plan(size))
        result = _locked_axis_conflict(plan, joint_roll_frames(plan), pairs)
        assert result is not None, f"{size} was accepted, so the conflict is not proven"
        diagnostics.append(result[1])

    assert len(set(diagnostics)) == 1, "advice changed between retries, which makes the loop possible"
    assert "single longest extent" in diagnostics[0]
    assert "size_m=" not in diagnostics[0], "no size satisfies both contacts, so none may be suggested"


def _bed_draft_with_conflict() -> dict[str, Any]:
    """A satisfiable bed whose relations need a replacement to pass.

    Both joints share a z normal, so the headboard must answer both the same way.
    Sizing it across z satisfies "side" for both pairs.
    """
    plan = AssemblyPlan.model_validate(_bed_plan([0.8, 0.2, 1.2])).model_dump(mode="json")
    draft = _repair_draft(plan)
    # Both joints share a z normal, so headboard must answer both the same way.
    # "side" on both is satisfied only by an axis across z, and frame_top's own
    # "side" is satisfied by that same choice, so the set is satisfiable once the
    # sizes move; a replacement set is what the planning test exercises.
    draft["axis_relations"] = [
        {"first": "headboard", "second": "frame_top", "relation": "perpendicular",
         "first_contact": "side", "second_contact": "side"},
        {"first": "left_leg", "second": "headboard", "relation": "perpendicular",
         "first_contact": "side", "second_contact": "side"},
    ]
    return draft


def test_planning_can_replace_an_unsatisfiable_relation_set() -> None:
    """A contradictory contact set must be fixable inside the same planning call.

    The first attempt used to freeze its axis relations for all three attempts,
    so a part required to meet two neighbors with opposite face roles could never
    be corrected: the model was told to change a contact face while every
    replacement relation was ignored. Each attempt then failed identically.
    """
    draft = _bed_draft_with_conflict()

    class ReplacingModel(LLMClient):
        """First answers with the contradictory set, then drops the impossible pair."""

        def __init__(self) -> None:
            self.calls = 0

        async def chat_with_functions(
            self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
            function_call: str | dict[str, Any] | None = "auto",
        ) -> dict[str, Any]:
            if messages[0]["content"].startswith("A1 connections:"):
                self.calls += 1
            payload = deepcopy(draft)
            if self.calls == 2:
                # One relation is satisfiable on its own; the pair removed is the one
                # that made the combined set impossible.
                # One satisfiable relation: the headboard's length lies along z, so
                # "end" against frame_top's "side" holds with no size change.
                payload["axis_relations"] = [
                    {"first": "headboard", "second": "frame_top", "relation": "perpendicular",
                     "first_contact": "end", "second_contact": "side"},
                ]
            return {"choices": [{"message": {"content": json.dumps(planning_reply(payload, messages))}}]}

    model = ReplacingModel()
    result = run_planning(model, "bed")
    trace = result.metadata["assembly_planning"]
    planned = result.get_artifact(f"{result.session_id}_planner")["assembly_plan"]

    assert model.calls == 2, "the replacement relation set must be evaluated on attempt 2"
    assert planned["name"] == "bed"
    assert [pair["first"] for pair in trace["axis_constraints"]] == ["headboard"]


def test_axis_advice_reaches_a_plan_that_passes_the_same_check() -> None:
    """Following the suggested size_m must satisfy the check that produced it.

    The rewrite changed how the target axis is chosen for every single end/side
    contact, not only how contradictions are detected. A diagnosis that cannot
    be verified by applying it would send the model through the same retries as
    before, so each branch is re-run with its own advice.
    """
    from shapeforge.assembly_agent import _AxisIntent, _locked_axis_conflict
    from shapeforge.composition import joint_roll_frames

    entry = re.compile(
        r"(?P<id>[a-z][a-z0-9_-]*) must meet its neighbors at .+?\. Its longest extent is "
        r"(?P<axis>[xyz]), and with this face use size_m=\[(?P<size>[-\d., ]+)\]"
    )

    def plan_for(sizes: dict[str, list[float]]) -> AssemblyPlan:
        return AssemblyPlan.model_validate({
            "name": "bed", "size_m": [1.4, 2.0, 1.0], "root": "frame_top",
            "instances": [{"id": "frame_top", "part": "frame_top"},
                          {"id": "headboard", "part": "headboard"}],
            "parts": [
                {"id": "frame_top", "purpose": "top", "size_m": sizes["frame_top"], "up": "+z", "front": "-y",
                 "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
                {"id": "headboard", "purpose": "headboard", "size_m": sizes["headboard"], "up": "+y", "front": "-z",
                 "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            ],
            "joints": [{"parent": {"instance": "frame_top", "anchor": "a0"},
                        "child": {"instance": "headboard", "anchor": "a0"}}],
        })

    def advice(sizes: dict[str, list[float]], pair: dict[str, str]) -> dict[str, list[float]]:
        intent = _AxisIntent.model_validate(pair)
        plan = plan_for(sizes)
        result = _locked_axis_conflict(plan, joint_roll_frames(plan), [intent])
        assert result is not None, "this size was expected to be rejected"
        updated = dict(sizes)
        for match in entry.finditer(result[1]):
            updated[match["id"]] = [float(value) for value in match["size"].split(",")]
        assert updated != sizes, f"the diagnosis suggested no change: {result[1]}"
        return updated

    sizes = {"frame_top": [1.4, 2.0, 0.1], "headboard": [1.2, 0.2, 0.8]}
    branches = {
        "end": {"first": "headboard", "second": "frame_top", "relation": "perpendicular",
                "first_contact": "end", "second_contact": "side"},
        "side": {"first": "headboard", "second": "frame_top", "relation": "perpendicular",
                 "first_contact": "side", "second_contact": "end"},
    }
    for name, pair in branches.items():
        proposed = advice(sizes, pair)
        intent = _AxisIntent.model_validate(pair)
        plan = plan_for(proposed)
        assert _locked_axis_conflict(plan, joint_roll_frames(plan), [intent]) is None, (
            f"the {name} advice {proposed} still fails its own check"
        )


def test_emptying_axis_relations_cannot_bypass_a_proved_conflict() -> None:
    """An empty replacement list must not skip the check that just failed.

    The first attempt used to raise before the relation set was saved, so an
    attempt answering with ``axis_relations: []`` found no constraints and skipped
    the axis check entirely, accepting a plan the conflict had already rejected.
    """
    draft = _bed_draft_with_conflict()

    class DroppingModel(LLMClient):
        def __init__(self) -> None:
            self.calls = 0

        async def chat_with_functions(
            self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
            function_call: str | dict[str, Any] | None = "auto",
        ) -> dict[str, Any]:
            if messages[0]["content"].startswith("A1 connections:"):
                self.calls += 1
            payload = deepcopy(draft)
            if self.calls > 1:
                payload["axis_relations"] = []
            return {"choices": [{"message": {"content": json.dumps(planning_reply(payload, messages))}}]}

    model = DroppingModel()
    result = run_planning(model, "bed")
    assert result.metadata["failed_step"] == "A1 connections: root"
    assert model.calls == 3
    assert "cannot erase" in result.metadata["error"]
    assert not any("assembly_plan" in value for value in result.artifacts.values())
    assert "meet its neighbors" in result.metadata["assembly_repair"]["rounds"][0]["route"]["reason"]


def test_replacing_a_proved_conflict_with_a_consistent_set_is_accepted() -> None:
    """The fix must still work: a non-empty replacement that resolves it passes."""
    draft = _bed_draft_with_conflict()

    class FixingModel(LLMClient):
        def __init__(self) -> None:
            self.calls = 0

        async def chat_with_functions(
            self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
            function_call: str | dict[str, Any] | None = "auto",
        ) -> dict[str, Any]:
            if messages[0]["content"].startswith("A1 connections:"):
                self.calls += 1
            payload = deepcopy(draft)
            if self.calls > 1:
                # One satisfiable relation: the headboard's length lies along z, so
                # "end" with frame_top's "side" holds without any size change.
                payload["axis_relations"] = [
                    {"first": "headboard", "second": "frame_top", "relation": "perpendicular",
                     "first_contact": "end", "second_contact": "side"},
                ]
            return {"choices": [{"message": {"content": json.dumps(planning_reply(payload, messages))}}]}

    model = FixingModel()
    result = run_planning(model, "bed")
    trace = result.metadata["assembly_planning"]
    planned = result.get_artifact(f"{result.session_id}_planner")["assembly_plan"]

    assert model.calls == 2
    assert planned["name"] == "bed"
    assert [pair["first"] for pair in trace["axis_constraints"]] == ["headboard"]


def test_size_advice_also_moves_a_part_whose_only_contact_is_any() -> None:
    """A design with only "any" contacts can still be bound by a relation.

    Excluding it from the axis solver made ``_relations_hold`` skip the pair, so
    advice could satisfy its own contact while leaving the other part's axis where
    it broke the perpendicularity, and the next attempt failed on the relation.
    The advice must move every design the solver changed, then pass the same check.
    """
    from shapeforge.assembly_agent import _AxisIntent, _locked_axis_conflict
    from shapeforge.composition import joint_roll_frames

    suggestion = re.compile(
        r"(?P<id>[a-z][a-z0-9_-]*) (?:must meet its neighbors at .+?\. Its longest extent is [xyz], "
        r"and with this face )?use size_m=\[(?P<size>[-\d., ]+)\]"
    )

    def plan_for(sizes: dict[str, list[float]]) -> AssemblyPlan:
        return AssemblyPlan.model_validate({
            "name": "shelf", "size_m": [1.4, 2.0, 1.5], "root": "frame_top",
            "instances": [{"id": "frame_top", "part": "frame_top"},
                          {"id": "headboard", "part": "headboard"},
                          {"id": "panel", "part": "panel"}],
            "parts": [
                {"id": "frame_top", "purpose": "top", "size_m": sizes["frame_top"], "up": "+z", "front": "-y",
                 "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
                {"id": "headboard", "purpose": "headboard", "size_m": sizes["headboard"],
                 "up": "+y", "front": "-z",
                 "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"},
                             {"id": "a1", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
                {"id": "panel", "purpose": "panel", "size_m": sizes["panel"], "up": "+z", "front": "-y",
                 "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            ],
            "joints": [
                {"parent": {"instance": "frame_top", "anchor": "a0"},
                 "child": {"instance": "headboard", "anchor": "a0"}},
                {"parent": {"instance": "headboard", "anchor": "a1"},
                 "child": {"instance": "panel", "anchor": "a0"}},
            ],
        })

    intents = [
        _AxisIntent.model_validate({
            "first": "headboard", "second": "frame_top", "relation": "perpendicular",
            "first_contact": "end", "second_contact": "side",
        }),
        _AxisIntent.model_validate({
            "first": "headboard", "second": "panel", "relation": "perpendicular",
            "first_contact": "any", "second_contact": "any",
        }),
    ]
    sizes = {"frame_top": [1.4, 2.0, 0.1], "headboard": [1.2, 0.2, 0.8], "panel": [0.4, 0.4, 1.0]}

    plan = plan_for(sizes)
    result = _locked_axis_conflict(plan, joint_roll_frames(plan), intents)
    assert result is not None, "the headboard long axis is x but the contact needs it along z"

    updated = dict(sizes)
    for match in suggestion.finditer(result[1]):
        updated[match["id"]] = [float(value) for value in match["size"].split(",")]
    assert updated["panel"] != sizes["panel"], (
        "the panel has only an 'any' contact but its axis still constrains the relation"
    )

    repaired = plan_for(updated)
    assert _locked_axis_conflict(repaired, joint_roll_frames(repaired), intents) is None, (
        f"the advice {updated} still fails its own check"
    )


def _five_pair_bed_plan() -> AssemblyPlan:
    """The live five-relation bed: both frame_top and headboard are unsatisfiable."""
    return AssemblyPlan.model_validate({
        "name": "bed", "size_m": [1.6, 2.2, 1.4], "root": "frame_top",
        "instances": [{"id": name, "part": name} for name in
                      ("frame_top", "headboard", "left_leg", "right_leg", "left_post", "right_post")],
        "parts": [
            {"id": "frame_top", "purpose": "top", "size_m": [1.5, 2.0, 0.1], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                         {"id": "a1", "position": [0.0, 0.5, 1.0], "normal": "+z"},
                         {"id": "a2", "position": [1.0, 0.5, 1.0], "normal": "+z"}]},
            {"id": "headboard", "purpose": "headboard", "size_m": [1.5, 0.1, 1.0], "up": "+y", "front": "-z",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"},
                         {"id": "a1", "position": [0.5, 0.0, 1.0], "normal": "+z"},
                         {"id": "a2", "position": [0.5, 1.0, 1.0], "normal": "+z"}]},
            {"id": "left_leg", "purpose": "leg", "size_m": [0.1, 0.1, 0.4], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "right_leg", "purpose": "leg", "size_m": [0.1, 0.1, 0.4], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "left_post", "purpose": "post", "size_m": [0.1, 0.1, 0.6], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "right_post", "purpose": "post", "size_m": [0.1, 0.1, 0.6], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "joints": [
            {"parent": {"instance": "frame_top", "anchor": "a0"}, "child": {"instance": "headboard", "anchor": "a0"}},
            {"parent": {"instance": "frame_top", "anchor": "a1"}, "child": {"instance": "left_leg", "anchor": "a0"}},
            {"parent": {"instance": "frame_top", "anchor": "a2"}, "child": {"instance": "right_leg", "anchor": "a0"}},
            {"parent": {"instance": "headboard", "anchor": "a1"}, "child": {"instance": "left_post", "anchor": "a0"}},
            {"parent": {"instance": "headboard", "anchor": "a2"}, "child": {"instance": "right_post", "anchor": "a0"}},
        ],
    })


_PAIRS = [
    ("headboard", "frame_top"), ("left_leg", "frame_top"), ("right_leg", "frame_top"),
    ("left_post", "headboard"), ("right_post", "headboard"),
]


def _five_pair_intents(contacts: dict[tuple[str, str], tuple[str, str]]) -> list:
    from shapeforge.assembly_agent import _AxisIntent
    return [
        _AxisIntent.model_validate({
            "first": first, "second": second, "relation": "perpendicular",
            "first_contact": contacts[(first, second)][0], "second_contact": contacts[(first, second)][1],
        })
        for first, second in _PAIRS
    ]


_BROKEN = {
    ("headboard", "frame_top"): ("side", "end"),
    ("left_leg", "frame_top"): ("end", "side"),
    ("right_leg", "frame_top"): ("end", "side"),
    ("left_post", "headboard"): ("side", "end"),
    ("right_post", "headboard"): ("side", "end"),
}


def test_one_diagnostic_lists_every_unsatisfiable_design() -> None:
    """Both frame_top and headboard are impossible; one reply must say so.

    Returning at the first infeasible design made the model repair serially:
    attempt 2 fixed headboard, attempt 3 reported frame_top, and the run died
    before any size_m advice was reached.
    """
    from shapeforge.assembly_agent import _locked_axis_conflict
    from shapeforge.composition import joint_roll_frames

    plan = _five_pair_bed_plan()
    result = _locked_axis_conflict(plan, joint_roll_frames(plan), _five_pair_intents(_BROKEN))
    assert result is not None
    diagnostic = result[1]
    assert "frame_top cannot meet its neighbors" in diagnostic
    assert "headboard cannot meet its neighbors" in diagnostic


def test_perpendicular_pairs_cannot_both_end_on_one_normal() -> None:
    """A set the solver cannot assign must be rejected, not accepted by fall-through.

    Two "end" contacts on a perpendicular joint force both long axes onto the same
    normal, where perpendicularity cannot hold. The solver returns None for that
    set while every design still has a feasible axis of its own, so `infeasible`
    stays empty. The check then fell through to the plan's current axes, which were
    valid, and returned None: an impossible set was accepted. This test pins the
    rejection for exactly that shape.
    """
    from shapeforge.assembly_agent import _locked_axis_conflict
    from shapeforge.composition import joint_roll_frames

    plan = _five_pair_bed_plan()
    conflicts = _locked_axis_conflict(
        plan, joint_roll_frames(plan),
        _five_pair_intents({pair: ("end", "end") for pair in _PAIRS}),
    )
    assert conflicts is not None, "two ends on one perpendicular normal must be impossible"
    assert "No size_m assignment satisfies every contact and relation" in conflicts[1]


def test_repairing_every_reported_design_clears_the_full_five_pair_set() -> None:
    """Follow the diagnostic until it stops: polarity first, then the sizes it names.

    Nothing is hardcoded. An earlier version applied a fixed all-end set and
    asserted acceptance, which locked in a false accept: two "end" contacts on a
    perpendicular joint force both long axes onto the same normal, so no assignment
    exists, yet the check fell through to the plan's current axes and returned None.
    The polarity is now chosen by the solver, and this loop proves it converges.
    """
    from shapeforge.assembly_agent import _locked_axis_conflict
    from shapeforge.composition import joint_roll_frames

    base = _five_pair_bed_plan().model_dump(mode="json")
    sizes = {part["id"]: list(part["size_m"]) for part in base["parts"]}
    contacts = dict(_BROKEN)

    def plan_now() -> AssemblyPlan:
        payload = deepcopy(base)
        for part in payload["parts"]:
            if part["id"] in sizes:
                part["size_m"] = sizes[part["id"]]
        return AssemblyPlan.model_validate(payload)

    polarity = re.compile(r"contacts (end|side)")
    suggestion = re.compile(
        r"(?P<id>[a-z][a-z0-9_-]*) (?:must meet its neighbors at .+?\. Its longest extent is "
        r"[xyz], and with this face )?use size_m=\[(?P<size>[-\d., ]+)\]"
    )

    for _ in range(8):
        plan = plan_now()
        result = _locked_axis_conflict(plan, joint_roll_frames(plan), _five_pair_intents(contacts))
        if result is None:
            return
        diagnostic = result[1]
        applied = False
        if match := polarity.search(diagnostic):
            contacts = {pair: (match[1], match[1]) for pair in _PAIRS}
            applied = True
        for match in suggestion.finditer(diagnostic):
            new = [float(value) for value in match["size"].split(",")]
            if sizes.get(match["id"]) != new:
                sizes[match["id"]] = new
                applied = True
        assert applied, f"the diagnostic named no change that was not already applied: {diagnostic}"

    raise AssertionError("the repair loop did not converge within 8 steps")


def _five_pair_bed_plan() -> AssemblyPlan:
    """The live five-relation bed: both frame_top and headboard are unsatisfiable."""
    return AssemblyPlan.model_validate({
        "name": "bed", "size_m": [1.6, 2.2, 1.4], "root": "frame_top",
        "instances": [{"id": name, "part": name} for name in
                      ("frame_top", "headboard", "left_leg", "right_leg", "left_post", "right_post")],
        "parts": [
            {"id": "frame_top", "purpose": "top", "size_m": [1.5, 2.0, 0.1], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                         {"id": "a1", "position": [0.0, 0.5, 1.0], "normal": "+z"},
                         {"id": "a2", "position": [1.0, 0.5, 1.0], "normal": "+z"}]},
            {"id": "headboard", "purpose": "headboard", "size_m": [1.5, 0.1, 1.0], "up": "+y", "front": "-z",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"},
                         {"id": "a1", "position": [0.5, 0.0, 1.0], "normal": "+z"},
                         {"id": "a2", "position": [0.5, 1.0, 1.0], "normal": "+z"}]},
            {"id": "left_leg", "purpose": "leg", "size_m": [0.1, 0.1, 0.4], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "right_leg", "purpose": "leg", "size_m": [0.1, 0.1, 0.4], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "left_post", "purpose": "post", "size_m": [0.1, 0.1, 0.6], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "right_post", "purpose": "post", "size_m": [0.1, 0.1, 0.6], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "joints": [
            {"parent": {"instance": "frame_top", "anchor": "a0"}, "child": {"instance": "headboard", "anchor": "a0"}},
            {"parent": {"instance": "frame_top", "anchor": "a1"}, "child": {"instance": "left_leg", "anchor": "a0"}},
            {"parent": {"instance": "frame_top", "anchor": "a2"}, "child": {"instance": "right_leg", "anchor": "a0"}},
            {"parent": {"instance": "headboard", "anchor": "a1"}, "child": {"instance": "left_post", "anchor": "a0"}},
            {"parent": {"instance": "headboard", "anchor": "a2"}, "child": {"instance": "right_post", "anchor": "a0"}},
        ],
    })


_PAIRS = [
    ("headboard", "frame_top"), ("left_leg", "frame_top"), ("right_leg", "frame_top"),
    ("left_post", "headboard"), ("right_post", "headboard"),
]


def _five_pair_intents(contacts: dict[tuple[str, str], tuple[str, str]]) -> list:
    from shapeforge.assembly_agent import _AxisIntent
    return [
        _AxisIntent.model_validate({
            "first": first, "second": second, "relation": "perpendicular",
            "first_contact": contacts[(first, second)][0], "second_contact": contacts[(first, second)][1],
        })
        for first, second in _PAIRS
    ]


_BROKEN = {
    ("headboard", "frame_top"): ("side", "end"),
    ("left_leg", "frame_top"): ("end", "side"),
    ("right_leg", "frame_top"): ("end", "side"),
    ("left_post", "headboard"): ("side", "end"),
    ("right_post", "headboard"): ("side", "end"),
}



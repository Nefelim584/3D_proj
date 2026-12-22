"""A1 executes a plan-derived modeling workflow without a family or Blender."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.types import PipelineBranch
from tests.planning_replies import planning_reply


def _plan() -> dict[str, Any]:
    def part(part_id: str) -> dict[str, Any]:
        return {
            "id": part_id, "purpose": f"Model the {part_id} in a hand coffee grinder.", "size_m": [0.1, 0.1, 0.08],
            "up": "+z", "front": "-y",
        }

    # Crank and knob stack on the body's top; the two pads sit on its sides,
    # so no two pieces share a contact point or overlap. The declared envelope is
    # the three stacked thicknesses (0.08 x 3), matching the poses it builds.
    return {
        "name": "hand coffee grinder", "size_m": [0.3, 0.17, 0.24], "root": "body",
        "parts": [part(p) for p in ("body", "crank", "knob", "pad")],
        "instances": [{"id": x, "part": p} for x, p in (
            ("body", "body"), ("crank", "crank"), ("knob", "knob"), ("left-pad", "pad"), ("right-pad", "pad"),
        )],
        "joints": [
            {"a": {"instance": "crank", "uv": [0.5, 0.5], "normal": "-z"},
             "b": {"instance": "body", "uv": [0.5, 0.5], "normal": "+z"}},
            {"a": {"instance": "knob", "uv": [0.5, 0.5], "normal": "-z"},
             "b": {"instance": "crank", "uv": [0.5, 0.5], "normal": "+z"}},
            {"a": {"instance": "left-pad", "uv": [0.5, 0.5], "normal": "+x"},
             "b": {"instance": "body", "uv": [0.5, 0.5], "normal": "-x"}},
            {"a": {"instance": "right-pad", "uv": [0.5, 0.5], "normal": "-x"},
             "b": {"instance": "body", "uv": [0.5, 0.5], "normal": "+x"}},
        ],
    }


class DesignModel(LLMClient):
    def __init__(self, plan: dict[str, Any], *, wrong: str | None = None) -> None:
        self.plan = plan
        self.requests: list[dict[str, Any]] = []
        self.wrong = wrong

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        request = json.loads(messages[1]["content"])
        self.requests.append(request)
        if "part" not in request:
            if self.wrong == "length":
                return {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
            reply = planning_reply(self.plan, messages)
        else:
            part = request["part"]
            reply = {
                "part": "wrong" if self.wrong == "part" else part["id"],
                "construction": "Start from the specified envelope and make a short bevel along the rim.",
                "features": ["Keep the front face flat"],
                "anchors": {a["id"]: "Expose a flat seat at the supplied position" for a in part["anchors"]},
            }
            if self.wrong == "anchor":
                reply["anchors"] = {"invented": "This was not specified by the planner"}
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}


def test_assembly_fans_out_once_per_design_with_only_neighbor_interfaces(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = DesignModel(_plan())
    orch = Orchestrator(llm_client=model)
    result = asyncio.run(orch.run("Design a hand coffee grinder", branch=PipelineBranch.ASSEMBLY))
    assert "error" not in result.metadata
    stages = result.metadata["steps"]
    assert stages[0]["depends_on"] == []
    index = next(i for i, stage in enumerate(stages) if stage["name"] == "Assembly Planning")
    planner, blockout, *steps = stages[index:]
    assert planner["depends_on"]
    # The blockout fixes proportions before any design work (F05).
    assert blockout["name"] == "Assembly Blockout" and blockout["status"] == "completed"
    assert blockout["depends_on"] == [planner["id"]]
    assert {s["name"] for s in steps} == {
        "Part Design: body", "Part Design: crank", "Part Design: knob", "Part Design: pad",
    }
    assert all(s["status"] == "completed" and s["depends_on"] == [blockout["id"]] for s in steps)
    assert model.requests[0] == {"prompt": "Design a hand coffee grinder"}
    briefs = [ask for ask in model.requests if "part" in ask]
    assert len(briefs) == 4
    requests = {ask["part"]["id"]: ask for ask in briefs}
    assert requests["pad"]["instances"] == ["left-pad", "right-pad"]
    assert {mate["neighbor"]["anchor"]["position"][0] for mate in requests["pad"]["interfaces"]} == {0.0, 1.0}
    assert len(requests["pad"]["part"]["anchors"]) == 2
    assert {mate["neighbor"]["part"] for mate in requests["knob"]["interfaces"]} == {"crank"}
    assert "pad" not in json.dumps(requests["knob"])
    persisted = orch.session_store.load_plan(result.session_id)
    assert persisted is not None
    design_steps = [s for s in persisted.steps if s.function == "assembly_part_design"]
    assert {s.result["brief"]["part"] for s in design_steps} == set(requests)


def test_invalid_assembly_plan_cannot_dispatch_part_calls(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    draft = _plan()
    draft["joints"][0]["a"]["instance"] = "does-not-exist"
    model = DesignModel(draft)
    orch = Orchestrator(llm_client=model)
    result = asyncio.run(orch.run("Design a hand coffee grinder", branch=PipelineBranch.ASSEMBLY))
    assert result.metadata["failed_step"] == "A1 connections: root"
    assert "does-not-exist" in result.metadata["error"]
    assert "repair" in model.requests[-1] and not any("part" in r for r in model.requests)
    assert not any("assembly_plan" in artifact for artifact in result.artifacts.values())


@pytest.mark.parametrize("wrong", ["part", "anchor"])
def test_part_brief_cannot_relabel_a_design_or_invent_its_interface(monkeypatch, tmp_path, wrong: str) -> None:
    monkeypatch.chdir(tmp_path)
    model = DesignModel(_plan(), wrong=wrong)
    orch = Orchestrator(llm_client=model)
    result = asyncio.run(orch.run("Design a hand coffee grinder", branch=PipelineBranch.ASSEMBLY))
    assert result.metadata["failed_step"] == "Part Design: body"
    assert not any("brief" in artifact for artifact in result.artifacts.values())
    assert [r["part"]["id"] for r in model.requests if "part" in r] == ["body"]


def test_truncated_assembly_is_not_used_to_dispatch_parts(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = DesignModel(_plan(), wrong="length")
    orch = Orchestrator(llm_client=model)
    result = asyncio.run(orch.run("Design a hand coffee grinder", branch=PipelineBranch.ASSEMBLY))
    assert result.metadata["failed_step"] == "A1 intent: root"
    assert "output token limit" in result.metadata["error"]
    assert len(model.requests) == 1 and not result.artifacts
    repair = result.metadata["assembly_repair"]
    assert repair["rounds"][0]["nodes"][0]["outcome"] == "blocked"
    assert repair["stop_reason"] == "budget"
    assert repair["failure_kind"] == "budget_exhausted"

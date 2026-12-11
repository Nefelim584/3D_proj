"""A1 executes a plan-derived modeling workflow without a family or Blender."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.types import PipelineBranch


def _plan() -> dict[str, Any]:
    def part(part_id: str) -> dict[str, Any]:
        return {
            "id": part_id, "purpose": f"Model the {part_id} in a hand coffee grinder.", "size_m": [0.1, 0.1, 0.08],
            "up": "+z", "front": "-y",
        }

    return {
        "name": "hand coffee grinder", "size_m": [0.2, 0.17, 0.21], "root": "body",
        "parts": [part(p) for p in ("body", "crank", "knob", "pad")],
        "instances": [{"id": x, "part": p} for x, p in (
            ("body", "body"), ("crank", "crank"), ("knob", "knob"), ("left-pad", "pad"), ("right-pad", "pad"),
        )],
        "joints": [
            {"a": {"instance": child, "position": [0.5, 0.5, 0], "normal": "-z"},
             "b": {"instance": parent, "position": [x, 0.5, 1], "normal": "+z"}}
            for parent, child, x in (("body", "crank", 0.5), ("crank", "knob", 0.5),
                                     ("body", "left-pad", 0.25), ("body", "right-pad", 0.75))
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
        request = json.loads(messages[-1]["content"])
        self.requests.append(request)
        if "part" not in request:
            if self.wrong == "length":
                return {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
            reply = self.plan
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
    planner, *steps = result.metadata["steps"]
    assert planner["depends_on"] == []
    assert {s["name"] for s in steps} == {
        "Part Design: body", "Part Design: crank", "Part Design: knob", "Part Design: pad",
    }
    assert all(s["status"] == "completed" and s["depends_on"] == [planner["id"]] for s in steps)
    assert model.requests[0] == {"prompt": "Design a hand coffee grinder"}
    assert len(model.requests) == 5
    requests = {ask["part"]["id"]: ask for ask in model.requests[1:]}
    assert requests["pad"]["instances"] == ["left-pad", "right-pad"]
    assert {mate["neighbor"]["anchor"]["position"][0] for mate in requests["pad"]["interfaces"]} == {0.25, 0.75}
    assert len(requests["pad"]["part"]["anchors"]) == 1
    assert {mate["neighbor"]["part"] for mate in requests["knob"]["interfaces"]} == {"crank"}
    assert "pad" not in json.dumps(requests["knob"])
    persisted = orch.session_store.load_plan(result.session_id)
    assert persisted is not None
    assert {s.result["brief"]["part"] for s in persisted.steps[1:]} == set(requests)


def test_invalid_assembly_plan_cannot_dispatch_part_calls(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    draft = _plan()
    draft["joints"][0]["a"]["instance"] = "does-not-exist"
    model = DesignModel(draft)
    orch = Orchestrator(llm_client=model)
    result = asyncio.run(orch.run("Design a hand coffee grinder", branch=PipelineBranch.ASSEMBLY))
    assert result.metadata["failed_step"] == "Assembly Planning"
    assert "does-not-exist" in result.metadata["error"]
    assert len(model.requests) == 1 and not result.artifacts


@pytest.mark.parametrize("wrong", ["part", "anchor"])
def test_part_brief_cannot_relabel_a_design_or_invent_its_interface(monkeypatch, tmp_path, wrong: str) -> None:
    monkeypatch.chdir(tmp_path)
    model = DesignModel(_plan(), wrong=wrong)
    orch = Orchestrator(llm_client=model)
    result = asyncio.run(orch.run("Design a hand coffee grinder", branch=PipelineBranch.ASSEMBLY))
    assert result.metadata["failed_step"] == "Part Design: body"
    assert not any("brief" in artifact for artifact in result.artifacts.values())
    assert len(model.requests) == 2


def test_truncated_assembly_is_not_used_to_dispatch_parts(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = DesignModel(_plan(), wrong="length")
    orch = Orchestrator(llm_client=model)
    result = asyncio.run(orch.run("Design a hand coffee grinder", branch=PipelineBranch.ASSEMBLY))
    assert result.metadata["failed_step"] == "Assembly Planning"
    assert "output token limit" in result.metadata["error"]
    assert len(model.requests) == 1 and not result.artifacts

"""FIX-00: real DAG boundaries, allocation and evidence without a provider."""

import asyncio
import json
from dataclasses import replace

import pytest

from shapeforge.assembly_measurements import MeasuredAssemblyClient, ReplayAssemblyClient
from shapeforge.cli import _build_assembly_report
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.quality_profile import BudgetCaps, RunBudget, resolve_profile, use_profile
from shapeforge.session import SessionStore
from shapeforge.types import PipelineBranch

_SENTINEL = "source-only-4d7f"
_INTENT = {"object": "stand", "requirements": [{"id": "r1", "target": "plate", "color": _SENTINEL}]}
_DESCRIPTION = {"construction": "plate resting on a frame"}
_ROOT = {"children": [{"name": "frame", "role": "pair of uprights", "kind": "group", "count": 1},
                      {"name": "plate", "role": "plate", "kind": "part", "count": 1}]}
_GROUP = {"children": [{"name": "post", "role": "upright", "kind": "part", "count": 2}]}
_SIZE = {"size_m": [1, .2, 1]}
_LINKS = {"root": "plate", "links": [{"a": "plate", "b": f"frame_post_{i}"} for i in [1, 2]]}


def _contact(u):
    return {"a": {"uv": [u, .5], "normal": "-z"}, "b": {"uv": [.5, .5], "normal": "+z"}}


class Decisions(LLMClient):
    model = "decisions"
    supports_json_schema = True

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []

    async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
        self.calls.append((messages, response_format))
        return {"choices": [{"message": {"content": json.dumps(next(self.answers))}}]}


def _run(tmp_path, model):
    orch = Orchestrator(llm_client=model, session_store=SessionStore(tmp_path / "sessions"))
    return asyncio.run(orch.run(f"stand with {_SENTINEL}", branch=PipelineBranch.ASSEMBLY,
                                context={"assembly_stage": "compose", "stop_after": "plan"}))


def test_scoped_children_replay_and_repeated_design(tmp_path):
    provider = Decisions(_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                         {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    meter = MeasuredAssemblyClient(provider, capture=True)
    result = _run(tmp_path, meter)
    assert "error" not in result.metadata, result.metadata.get("error")
    requests = [json.loads(messages[1]["content"]) for messages, schema in provider.calls]
    assert requests[1:4] == [_INTENT, _DESCRIPTION, {"construction": "pair of uprights"}]
    assert _SENTINEL not in json.dumps(provider.calls[2:])
    assert all([m["role"] for m in messages] == ["system", "user"] for messages, _ in provider.calls)
    assert [r["design"]["id"] for r in requests if "design" in r] == ["frame_post", "plate"]
    plan = result.get_artifact(f"{result.session_id}_planner")["assembly_plan"]
    assert [item["part"] for item in plan["instances"]] == ["frame_post", "frame_post", "plate"]
    assert "surface" not in plan["parts"][0] and plan["parts"][1]["surface"]["description"] == _SENTINEL
    report = _build_assembly_report("stand", result, tmp_path, stage="compose")
    assert _SENTINEL not in json.dumps(report["nodes"])
    children = [node for node in report["nodes"] if node["node"] == "children"]
    assert [node["scope_id"] for node in children] == ["root", "frame"]
    assert list(children[1]["input_revisions"].values()) == [children[0]["revision"]]
    assert report["repair"]["retry_calls"] == 0
    planning = [stage for stage in result.metadata["steps"] if stage["name"].startswith("A1 ")]
    planner = next(stage for stage in result.metadata["steps"] if stage["name"] == "Assembly Planning")
    # A resume that invalidates any upstream decision must also invalidate the plan.
    assert {stage["id"] for stage in planning} <= set(planner["depends_on"])
    path = tmp_path / "capture.json"
    meter.save_replay(path)
    replay = ReplayAssemblyClient(path)
    repeated = _run(tmp_path, replay)
    replay.require_complete()
    assert repeated.get_artifact(f"{repeated.session_id}_planner")["assembly_plan"] == plan


def test_extra_response_field_never_reaches_state_or_next_prompt(tmp_path):
    bad = {**_DESCRIPTION, "private_notes": "untrusted content"}
    provider = Decisions(_INTENT, bad, bad)
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 construction: root"
    assert list(result.artifacts.values()) == [_INTENT]
    failed = result.metadata["nodes"][-1]
    assert "revision" not in failed and failed["decisions"] == failed["retries"] == 1
    assert "untrusted content" not in json.dumps(provider.calls[-1])
    assert "private_notes" in result.metadata["error"]
    assert not list(tmp_path.rglob("assembly_replay.json"))


def test_a_refusal_is_retried_once_with_the_reason(tmp_path):
    provider = Decisions(_INTENT, {"refusal": "no uprights requested"}, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                         {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    retried = json.loads(provider.calls[2][0][1]["content"])["repair"]
    assert retried["violation"] == "A1 construction refused: no uprights requested"
    assert retried["scope_id"] == "root"
    assert result.metadata["assembly_planning"]["retries"] == 1


def test_a_persistent_refusal_fails_without_a_third_request(tmp_path):
    provider = Decisions(_INTENT, {"refusal": "cannot"}, {"refusal": "still cannot"})
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 construction: root"
    assert "refused: still cannot" in result.metadata["error"]
    assert sum("A1 construction" in messages[0]["content"] for messages, _ in provider.calls) == 2


@pytest.mark.parametrize(("caps", "resource", "calls"), [
    (BudgetCaps(model_calls=2), "model_calls", 2), (BudgetCaps(tokens=1), "tokens", 0),
    (BudgetCaps(seconds=1), "seconds", 0),
])
def test_unfinished_decision_is_named_and_usage_is_bounded(tmp_path, caps, resource, calls):
    provider = Decisions(_INTENT, _DESCRIPTION)
    budget = RunBudget(caps)
    if resource == "seconds":
        budget.started -= 2
    result = _run(tmp_path, MeasuredAssemblyClient(provider, budget=budget))
    assert result.metadata["budget_exceeded"]["resource"] == resource
    assert result.metadata["unfinished"] == ("plan/root/children" if calls else "plan/root/intent")
    assert len(provider.calls) == calls
    assert not any(budget.reserved.values())
    assert len(result.artifacts) == calls


@pytest.mark.parametrize(("limits", "reason"), [({"planning_nodes": 3}, "node"), ({"planning_depth": 0}, "depth")])
def test_expansion_stops_before_an_unbounded_group(tmp_path, limits, reason):
    resolution = resolve_profile()
    provider = Decisions(_INTENT, _DESCRIPTION, _ROOT)
    with use_profile(replace(resolution, effective=replace(resolution.effective, **limits))):
        result = _run(tmp_path, provider)
    assert f"{reason} limit" in result.metadata["error"] and "frame" in result.metadata["unfinished"]
    assert len(provider.calls) == 3
    assert not any("assembly_plan" in r for r in result.artifacts.values())

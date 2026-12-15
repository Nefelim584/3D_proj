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
#: The request as the model returns it; defaults are filled in when it is accepted.
_REPLY_INTENT = {"object": "stand", "requirements": [{"id": "r1", "target": "plate", "color": _SENTINEL}]}
#: The accepted intent, with the source tag and the empty lists the schema defaults.
_INTENT = {
    "object": "stand", "forbidden": [],
    "requirements": [{**_REPLY_INTENT["requirements"][0], "source": "explicit"}], "conflicts": [],
}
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
        # A critic asks one yes/no question; the scripted scene is complete, so it
        # passes unless the test queues an explicit verdict for it.
        if ": " in messages[0]["content"] and "check_" in messages[0]["content"].split(":")[0]:
            return {"choices": [{"message": {"content": json.dumps({"passed": True, "violated": []})}}]}
        if messages[0]["content"].startswith("A1 relations:"):
            request = json.loads(messages[1]["content"])
            first, second = request["joint"]
            # Only an alignment claim: support is proven on poses, not asserted here.
            return {"choices": [{"message": {"content": json.dumps({"relations": [
                {"kind": "aligned_with", "a": first["instance"], "b": second["instance"]},
            ]})}}]}
        if messages[0]["content"].startswith("A1 contact:"):
            # The two pieces meet on the plane between them, each facing the other.
            return {"choices": [{"message": {"content": json.dumps({
                "a": {"normal": "-z", "uv": [.5, .5]}, "b": {"normal": "+z", "uv": [.5, .5]},
            })}}]}
        return {"choices": [{"message": {"content": json.dumps(next(self.answers))}}]}


def _run(tmp_path, model):
    orch = Orchestrator(llm_client=model, session_store=SessionStore(tmp_path / "sessions"))
    return asyncio.run(orch.run(f"stand with {_SENTINEL}", branch=PipelineBranch.ASSEMBLY,
                                context={"assembly_stage": "compose", "stop_after": "plan"}))


def test_scoped_children_replay_and_repeated_design(tmp_path):
    # Two designs, two joints: each contact needs a relation, and each design one
    # size. The critic verdicts are answered by the provider itself.
    provider = Decisions(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                         {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    meter = MeasuredAssemblyClient(provider, capture=True)
    result = _run(tmp_path, meter)
    assert "error" not in result.metadata, result.metadata.get("error")
    requests = [json.loads(messages[1]["content"]) for messages, schema in provider.calls]
    # Only understanding and its independent critic see the raw text; the build
    # decisions receive accepted results, so a colour never travels as a prompt.
    assert requests[0] == {"prompt": f"stand with {_SENTINEL}"}
    assert requests[1]["prompt"] == f"stand with {_SENTINEL}" and requests[1]["intent"] == _INTENT
    assert requests[2] == _INTENT, "construction reads the accepted intent, not the transcript"
    assert requests[4] == _DESCRIPTION, "the component tree reads only the construction"
    scoped = [json.dumps(messages) for messages, _ in provider.calls
              if messages[0]["content"].startswith(("A1 dimensions", "A1 contact", "A1 details", "A1 soft"))]
    assert scoped and all(_SENTINEL not in text for text in scoped)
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
    provider = Decisions(_REPLY_INTENT, bad, bad)
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 construction: root"
    # Only the accepted intent and its passing verdict exist; the rejected reply
    # never became an artifact.
    assert list(result.artifacts.values()) == [_INTENT, {"passed": True, "violated": []}]
    failed = next(node for node in result.metadata["nodes"] if node["node"] == "construction")
    assert "revision" not in failed and failed["decisions"] == failed["retries"] == 1
    assert "untrusted content" not in json.dumps(provider.calls[-1])
    assert "private_notes" in result.metadata["error"]
    assert not list(tmp_path.rglob("assembly_replay.json"))


def test_a_refusal_is_retried_once_with_the_reason(tmp_path):
    provider = Decisions(_REPLY_INTENT, {"refusal": "no uprights requested"}, _DESCRIPTION, _ROOT, _GROUP,
                         _SIZE, _LINKS, {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]},
                         _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    construction = next(messages for messages, _ in provider.calls
                        if messages[0]["content"].startswith("A1 construction")
                        and "repair" in json.loads(messages[1]["content"]))
    retried = json.loads(construction[1]["content"])["repair"]
    assert retried["violation"] == "A1 construction refused: no uprights requested"
    assert retried["scope_id"] == "root"
    assert result.metadata["assembly_planning"]["retries"] == 1


def test_a_persistent_refusal_fails_without_a_third_request(tmp_path):
    provider = Decisions(_REPLY_INTENT, {"refusal": "cannot"}, {"refusal": "still cannot"})
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 construction: root"
    assert "refused: still cannot" in result.metadata["error"]
    assert sum("A1 construction" in messages[0]["content"] for messages, _ in provider.calls) == 2
    # The first refusal never reaches a third request or another node.
    assert sum("A1 check_construction" in messages[0]["content"] for messages, _ in provider.calls) == 0


@pytest.mark.parametrize(("caps", "resource", "calls"), [
    (BudgetCaps(model_calls=2), "model_calls", 2), (BudgetCaps(tokens=1), "tokens", 0),
    (BudgetCaps(seconds=1), "seconds", 0),
])
def test_unfinished_decision_is_named_and_usage_is_bounded(tmp_path, caps, resource, calls):
    provider = Decisions(_REPLY_INTENT, _DESCRIPTION)
    budget = RunBudget(caps)
    if resource == "seconds":
        budget.started -= 2
    result = _run(tmp_path, MeasuredAssemblyClient(provider, budget=budget))
    assert result.metadata["budget_exceeded"]["resource"] == resource
    # Two calls cover the intent and its critic; the ledger stops before construction.
    assert result.metadata["unfinished"] == ("plan/root/construction" if calls else "plan/root/intent")
    assert len(provider.calls) == calls
    assert not any(budget.reserved.values())
    assert len(result.artifacts) == calls


@pytest.mark.parametrize(("limits", "reason"), [({"planning_nodes": 3}, "node"), ({"planning_depth": 0}, "depth")])
def test_expansion_stops_before_an_unbounded_group(tmp_path, limits, reason):
    resolution = resolve_profile()
    provider = Decisions(_REPLY_INTENT, _DESCRIPTION, _ROOT)
    with use_profile(replace(resolution, effective=replace(resolution.effective, **limits))):
        result = _run(tmp_path, provider)
    # The expansion refuses the node that would exceed the limit, and names it with
    # the limit; the plan is never published from a rejected graph.
    assert f"{reason} limit" in result.metadata["error"]
    assert result.metadata["unfinished"] == result.metadata["error"]
    assert not any("assembly_plan" in r for r in result.artifacts.values())
    assert result.metadata["steps"][-1]["name"].startswith("A1 ")


def test_a_conflict_is_asked_back_instead_of_being_designed_over(tmp_path):
    """Two explicit facts that cannot both hold stop before any design work."""
    conflicted = {
        "object": "stand",
        "requirements": [
            {"id": "r1", "target": "plate", "count": 1}, {"id": "r2", "target": "plate", "count": 2},
        ],
        "conflicts": [{"requirement_ids": ["r1", "r2"], "question": "One plate or two?"}],
    }
    provider = Decisions(conflicted)
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 construction: root"
    assert "One plate or two?" in result.metadata["error"]
    # The question is answered by the user, never by a design decision or a guess.
    assert not [m for m, _ in provider.calls if m[0]["content"].startswith("A1 construction")]


def test_a_negation_stays_absent_from_the_construction(tmp_path):
    class Negating(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 construction:"):
                sent = json.loads(messages[1]["content"])
                # The construction is authorized by the recorded negation.
                assert any(item["excludes"] == "mattress" for item in sent["forbidden"])
            return await super().chat_with_functions(messages, functions, function_call,
                                                     response_format=response_format)

    reply = dict(_REPLY_INTENT)
    reply["forbidden"] = [{"target": "frame", "excludes": "mattress"}]
    provider = Negating(reply, {"construction": "wooden frame, no mattress"}, _ROOT, _GROUP, _SIZE, _LINKS,
                        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    intent = result.get_artifact(f"{result.session_id}_a1_intent_root")
    assert intent["forbidden"] == [{"target": "frame", "excludes": "mattress"}]


def test_a_critic_cannot_invent_a_requirement(tmp_path):
    class Inventing(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 check_intent:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "passed": False, "violated": ["r99"], "discrepancy": "the headboard should be taller",
                })}}]}
            return await super().chat_with_functions(messages, functions, function_call,
                                                     response_format=response_format)

    provider = Inventing(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                         {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    # An unknown id is a schema error, not a new mandatory fact, so it is refused.
    assert result.metadata["failed_step"] == "A1 check_intent: root"
    assert "unknown ids" in result.metadata["error"]
    assert not any("assembly_plan" in value for value in result.artifacts.values())


def test_a_rejecting_critic_names_what_is_missing_and_stops_sizing(tmp_path):
    class Missing(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 check_children:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "passed": False, "violated": ["r1"], "discrepancy": "the second upright is missing",
                })}}]}
            return await super().chat_with_functions(messages, functions, function_call,
                                                     response_format=response_format)

    provider = Missing(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                       {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 check_children: root"
    assert "the second upright is missing" in result.metadata["error"]
    # The rejection happens before any sizing decision runs.
    assert not [m for m, _ in provider.calls if m[0]["content"].startswith(("A1 envelope", "A1 dimensions"))]

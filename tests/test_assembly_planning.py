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
            # Only a direction claim: multi-copy posts sit off-center on distinct UVs.
            return {"choices": [{"message": {"content": json.dumps({"relations": [
                {"kind": "parallel", "a": first["instance"], "b": second["instance"]},
            ]})}}]}
        if messages[0]["content"].startswith("A1 shape_class:"):
            return {"choices": [{"message": {"content": json.dumps(
                {"kind": "rigid", "reason": "a machined solid with flat faces"})}}]}
        if messages[0]["content"].startswith("A1 shape_method:"):
            return {"choices": [{"message": {"content": json.dumps(
                {"method": "extrude", "reason": "a constant cross-section"})}}]}
        if messages[0]["content"].startswith("A1 interface:"):
            # A free touch on the face that looks toward the other piece, sized as
            # a dimensionless fraction of that face.
            request = json.loads(messages[1]["content"])
            # The root plate meets the uprights from below; every other design sits
            # on top, so its lower face is the one that touches.
            normal = "-z" if request["design"]["id"] == "plate" else "+z"
            return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                {"node": other["id"], "kind": "free_contact", "normal": normal,
                 "area_fraction": 0.5}
                for other in request["neighbours"]
            ]})}}]}
        if messages[0]["content"].startswith("A1 proportions:"):
            # A group's extent is divided among its direct children; a root leaf that
            # is not the whole object gets a share of the envelope.
            request = json.loads(messages[1]["content"])
            # One child fills the parent; several children divide each parent axis
            # evenly. The test then checks derived metres, not scripted numbers.
            names = [child["name"] for child in request["children"] if child["name"] not in request["fixed"]]
            share = [1 / len(request["children"])] * 3 if len(request["children"]) > 1 else [1.0] * 3
            return {"choices": [{"message": {"content": json.dumps({"proportions": [
                {"name": name, "share": share} for name in names
            ]})}}]}
        if messages[0]["content"].startswith("A1 contact:"):
            # The two pieces meet on the plane between them, each facing the other.
            return {"choices": [{"message": {"content": json.dumps({
                "a": {"normal": "-z", "uv": [.5, .5]}, "b": {"normal": "+z", "uv": [.5, .5]},
            })}}]}
        return {"choices": [{"message": {"content": json.dumps(next(self.answers))}}]}


def _plan(result):
    return result.get_artifact(f"{result.session_id}_planner")["assembly_plan"]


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
    # A leaf sized by its group's shares is not asked at all: its size comes from
    # the parent's extent, so no sizing question carries the envelope for it. Every
    # design here is derived, which is the point of FIX-05.
    sized = [r["design"]["id"] for r in requests if "envelope_m" in r]
    assert sized == [], f"an independently sized leaf would be {sized}"
    sizes = {part["id"]: part["size_m"] for part in _plan(result)["parts"]}
    # Metres, not shares: every leaf has a size, and no share exceeds its parent.
    assert set(sizes) == {"frame_post", "plate"}
    assert all(all(0 < value <= limit + 1e-9 for value, limit in zip(size, _SIZE["size_m"]))
               for size in sizes.values())
    # Parent before its leaves: the root is divided first, then the nested group,
    # and a leaf is only asked once its group's extent exists.
    assert [request["group"]["id"] for request in requests if "group" in request] == ["root", "frame"]
    plan = result.get_artifact(f"{result.session_id}_planner")["assembly_plan"]
    assert [item["part"] for item in plan["instances"]] == ["frame_post", "frame_post", "plate"]
    # The post is the frame's only child, so it takes the group's whole extent, and
    # the plate takes its own share of the envelope. Both are derived, not asked.
    assert {part["id"]: part["size_m"] for part in plan["parts"]} == {
        "frame_post": [.5, .1, .5], "plate": [.5, .1, .5],
    }
    assert "frame_post" not in {
        part["id"] for part in plan["parts"] if part["id"] in result.metadata["decision_traces"]
    }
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


@pytest.mark.parametrize("width", [.2, .4])
def test_the_parent_extent_scales_a_shared_child(tmp_path, width):
    """FIX-05: a child's share of its parent is restated in metres by the engine."""
    provider = Decisions(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, {"size_m": [width, .2, .9]}, _LINKS,
                         {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    sizes = {part["id"]: part["size_m"] for part in _plan(result)["parts"]}
    # The plate is half the parent's width on the root share, and its depth is its own.
    assert sizes["plate"][0] == round(width * .5, 6)
    assert sizes["plate"][1] == .1


def test_the_body_class_and_build_method_are_separate_decisions(tmp_path):
    """FIX-09: class, then method, then parameters — and the class reaches geometry."""
    provider = Decisions(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                         {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    plan = _plan(result)
    kinds = {part["id"]: part.get("shape_kind") for part in plan["parts"]}
    methods = {part["id"]: part.get("shape_method") for part in plan["parts"]}
    assert kinds == {"frame_post": "rigid", "plate": "rigid"}
    assert methods == {"frame_post": "extrude", "plate": "extrude"}
    # Graph contract: a contact follows both faces, and a relation follows the
    # contact it interprets. Names alone are not enough, so scope the check to the
    # deterministic node keys the planner derived from the inventory.
    session = result.session_id
    steps = {step["id"]: step for step in result.metadata["steps"]}
    contact = steps[f"{session}_a1_contact_link_0"]
    relation = steps[f"{session}_a1_relations_link_0"]
    assert f"{session}_a1_interface_frame_post" in contact["depends_on"]
    assert f"{session}_a1_interface_plate" in contact["depends_on"]
    assert contact["id"] in relation["depends_on"]
    # The method question is asked after the class and receives only the class, so
    # no numeric parameter can be chosen beside the method.
    method_calls = [r for r in (json.loads(m[1]["content"]) for m, _ in provider.calls)
                    if "shape_class" in json.dumps(r)]
    assert method_calls and all(set(call) == {"design", "shape_class", "available"} for call in method_calls)
    # The method request carries no extent or other number, only the class, which
    # is why a share or a thickness cannot influence the chosen approach.
    assert all("size_m" not in json.dumps(call) and "extent" not in json.dumps(call)
               for call in method_calls)
    assert all(call["available"] for call in method_calls)
    # A class answer cannot carry a size: the schema forbids extra fields.
    from shapeforge.assembly_planning import _ShapeClass

    with pytest.raises(Exception, match="Extra inputs are not permitted"):
        _ShapeClass.model_validate({"kind": "rigid", "reason": "x", "size_m": [1, 1, 1]})


def test_a_geometry_that_ignores_the_chosen_method_is_refused():
    """FIX-09 acceptance: an unavailable approach is a local method task, not a box."""
    from shapeforge.assembly_agent import _method_mismatch, _validate_geometry

    part = {"id": "post", "anchors": [], "size_m": [0.05, 0.05, 0.3], "shape_method": "revolve"}
    box = {"part": "post", "method": "procedural",
           "base": {"op": "extrude", "profile": {"kind": "rect", "width_m": .05, "depth_m": .05}}}
    # A plain extrude box cannot stand in for a turned body: the check names both
    # the decided approach and what arrived, so the next answer is a local change.
    message = _method_mismatch("revolve", box)
    assert message and "decided as 'revolve'" in message and "'extrude'" in message
    with pytest.raises(ValueError, match="decided as 'revolve'"):
        _validate_geometry(box, part, decided_method="revolve")
    # The same payload is accepted when the design was decided as an extrusion.
    assert _method_mismatch("extrude", box) is None
    # A mesh answer is refused for a procedural decision and vice versa.
    mesh = {"part": "post", "method": "mesh", "vertices": [], "faces": []}
    assert "needs ['procedural']" in (_method_mismatch("revolve", mesh) or "")
    assert "needs ['mesh']" in (_method_mismatch("mesh", box) or "")
    # No decision means no constraint: an older plan without a class still builds.
    assert _method_mismatch(None, box) is None


def test_a_feature_graph_cannot_substitute_for_the_chosen_method():
    """FIX-09 end to end: the executor path must still honour the decision."""
    import asyncio

    from shapeforge.assembly_agent import generate_assembly_part
    from shapeforge.generative import GenerativeError

    plan = {
        "name": "post", "size_m": [0.05, 0.05, 0.3], "root": "post",
        "parts": [{"id": "post", "purpose": "turned post", "size_m": [0.05, 0.05, 0.3],
                   "up": "+z", "front": "-y", "anchors": [],
                   "shape_kind": "revolved", "shape_method": "revolve"}],
        "instances": [{"id": "post", "part": "post"}],
        "joints": [],
    }

    class FlatGraph(LLMClient):
        """Answers every geometry question with an extruded box graph."""

        model = "flat-graph"
        supports_json_schema = True

        def __init__(self):
            self.prompts: list[str] = []

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            self.prompts.append(messages[0]["content"][:60])
            payload = {"part": "post", "method": "features", "output": "body", "operations": [
                {"id": "profile", "op": "profile", "inputs": {}, "result": "profile"},
                {"id": "body", "op": "extrude", "inputs": {"profile": "profile"}, "result": "body"},
            ]}
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    trace: dict = {}
    with pytest.raises(GenerativeError) as caught:
        asyncio.run(generate_assembly_part(FlatGraph(), plan, "post", trace, prompt="a turned post"))
    # The refusal names the decision and what arrived, so the next answer is a local
    # change of approach rather than another attempt at the same box.
    assert "decided as 'revolve'" in str(caught.value)
    # It was a validation failure, not a silent acceptance: the rejected graph was
    # recorded so the trace shows exactly what was refused, and no mesh was stored.
    assert trace.get("validation_errors") and "decided as 'revolve'" in trace["validation_errors"][0]
    assert trace["rejected_payloads"][0]["method"] == "features"
    assert "method" not in trace and "vertices_m" not in trace


def test_a_box_mesh_cannot_satisfy_an_asymmetric_brief():
    """FIX-10 end to end: the geometry node refuses the form, not just the helper."""
    import asyncio

    from shapeforge.assembly_agent import generate_assembly_part
    from shapeforge.generative import GenerativeError

    plan = {
        "name": "panel", "size_m": [0.1, 0.1, 0.05], "root": "panel",
        "parts": [{"id": "panel", "purpose": "irregular carved panel", "size_m": [0.1, 0.1, 0.05],
                   "up": "+z", "front": "-y", "anchors": [],
                   "shape_kind": "rigid", "shape_method": "mesh"}],
        "instances": [{"id": "panel", "part": "panel"}],
        "joints": [],
    }
    # The request format is normalized vertices plus faces; the engine scales them to
    # the declared extents, so this is a box of the planned size.
    flat = {"method": "mesh",
            "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
            "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]}

    class BoxModel(LLMClient):
        model = "box"
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            return {"choices": [{"message": {"content": json.dumps({"part": "panel", **flat})}}]}

    trace: dict = {}
    with pytest.raises(GenerativeError) as caught:
        asyncio.run(generate_assembly_part(BoxModel(), plan, "panel", trace, prompt="irregular carved panel"))
    # The engine, not the model, judged the shape, and the reason names the property.
    assert "asymmetry failed" in str(caught.value)
    assert trace["form_failure"]["name"] == "asymmetry"
    assert any(item["name"] == "asymmetry" and not item["passed"] for item in trace["form"])


def test_the_relation_prompt_uses_the_direction_the_engine_checks():
    """The model's contract is the engine's contract: a subject-first relation.

    The prompt once called ``a`` the carrier while ``relation_checks`` read it as
    the subject, so a correct answer would have been rejected. Pin the wording.
    """
    from shapeforge.assembly_planning import _DECISIONS

    question = _DECISIONS["relations"].question
    assert "a is the subject" in question
    assert "supported_by(a, b) means a rests on b" in question
    assert "inside(a, b) means a lies inside b" in question
    assert "carrier instance" not in question


def test_a_stated_thickness_survives_a_wider_parent_while_a_share_follows(tmp_path):
    """FIX-05: an explicit size is fixed; only the axes with no stated value follow."""
    from shapeforge.assembly_planning import _derived, _id
    from shapeforge.types import ExecutionContext, PipelineBranch

    context = ExecutionContext(session_id="stated", user_prompt="slab", branch=PipelineBranch.ASSEMBLY)
    context.artifacts[_id("stated", "intent")] = {
        "object": "slab",
        "requirements": [{"id": "r1", "target": "slab", "dimensions": [0.6, 0.4, 0.05]}],
    }
    context.artifacts[_id("stated", "inventory")] = {
        "designs": [{"id": "slab", "role": "slab", "count": 1, "group": ""}],
        "instances": [{"id": "slab", "part": "slab"}],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    context.artifacts[_id("stated", "children", "root")] = {
        "children": [{"name": "slab", "role": "slab", "kind": "part", "count": 1}]
    }
    context.artifacts[_id("stated", "envelope")] = {"size_m": [0.6, 0.4, 0.2]}
    # The model may answer a share, but a stated size is not its to choose.
    context.artifacts[_id("stated", "proportions", "root")] = {
        "proportions": [{"name": "slab", "share": [0.5, 0.5, 0.5]}]
    }
    assert _derived(context)["slab"] == [0.6, 0.4, 0.05]
    # Widening the object must not rescale the stated slab.
    context.artifacts[_id("stated", "envelope")] = {"size_m": [1.2, 0.8, 0.4]}
    assert _derived(context)["slab"] == [0.6, 0.4, 0.05]
    # With no stated size the share governs, so the same widening does move it.
    context.artifacts[_id("stated", "intent")] = {"object": "slab", "requirements": [{"id": "r1", "target": "slab"}]}
    assert _derived(context)["slab"] == [0.6, 0.4, 0.2]


def test_a_nested_group_re_derives_from_artifacts_alone(tmp_path):
    """FIX-05: resume/replan derives metres from accepted artifacts, not live state.

    A repaired round starts from a context whose only content is accepted results,
    so the derivation must be a function of those artifacts: the envelope, each
    group's shares and the component tree. Nothing here is a fresh second run.
    """
    from shapeforge.assembly_planning import _derived, _id
    from shapeforge.types import ExecutionContext, PipelineBranch

    context = ExecutionContext(session_id="resume", user_prompt="stand", branch=PipelineBranch.ASSEMBLY)
    context.artifacts[_id("resume", "inventory")] = {
        "designs": [{"id": "frame_post", "role": "post", "count": 2, "group": "frame"}],
        "instances": [{"id": "frame_post", "part": "frame_post"}],
        "groups": [{"id": "", "parent": "", "role": ""}, {"id": "frame", "parent": "", "role": "frame"}],
    }
    context.artifacts[_id("resume", "envelope")] = {"size_m": [2.0, .2, 2.0]}
    context.artifacts[_id("resume", "children", "root")] = {
        "children": [{"name": "frame", "role": "frame", "kind": "group", "count": 1}]
    }
    context.artifacts[_id("resume", "children", "frame")] = {
        "children": [{"name": "post", "role": "post", "kind": "part", "count": 2}]
    }
    context.artifacts[_id("resume", "proportions", "root")] = {
        "proportions": [{"name": "frame", "share": [.5, .5, .5]}]
    }
    context.artifacts[_id("resume", "proportions", "frame")] = {
        "proportions": [{"name": "post", "share": [1.0, .5, 1.0]}]
    }
    derived = _derived(context)
    # The group takes half the envelope; its post takes the whole of the group, and
    # half of its depth. A doubled envelope moves the leaf only through this chain.
    assert derived["frame"] == [1.0, .1, 1.0]
    assert derived["frame_post"] == [1.0, .05, 1.0]
    # Widening the accepted envelope re-derives both levels with no live state.
    context.artifacts[_id("resume", "envelope")] = {"size_m": [4.0, .2, 4.0]}
    widened = _derived(context)
    assert widened["frame"] == [2.0, .1, 2.0]
    assert widened["frame_post"] == [2.0, .05, 2.0]
    # A group with no accepted shares contributes nothing rather than guessing.
    context.artifacts.pop(_id("resume", "proportions", "frame"))
    partial = _derived(context)
    assert "frame_post" not in partial and partial["frame"] == [2.0, .1, 2.0]


def test_a_share_that_cannot_fit_is_rejected_before_any_mesh(tmp_path):
    """FIX-05: an impossible proportion is a sizing failure, not a broken mesh."""
    class Greedy(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 proportions:"):
                request = json.loads(messages[1]["content"])
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": child["name"], "share": [2.0, 2.0, 2.0]} for child in request["children"]
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format)

    result = _run(tmp_path, Greedy(dict(_REPLY_INTENT, conflicts=[]), _DESCRIPTION, _ROOT, _GROUP,
                                   _SIZE, _LINKS))
    assert result.metadata["failed_step"].startswith("A1 proportions:")
    assert not any("geometry" in key for key in result.artifacts)


def test_an_interface_keeps_the_design_size_and_its_kind(tmp_path):
    """FIX-06: a face is chosen locally, and bearing is not a fastening."""
    provider = Decisions(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                         {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    # The accepted faces are the decision artifact itself, so a resume reads them.
    interfaces = {key.removeprefix(f"{result.session_id}_a1_interface_"):
                  value["interfaces"]
                  for key, value in result.artifacts.items()
                  if key.startswith(f"{result.session_id}_a1_interface_")}
    # A design's interfaces are a list: one neighbour may be met on more than one face.
    plate = {item["node"]: item["normal"] for item in interfaces["plate"]}
    post = {item["node"]: item["normal"] for item in interfaces["frame_post"]}
    assert plate["frame_post"] == "-z" and post["plate"] == "+z"
    sizes = {part["id"]: part["size_m"] for part in _plan(result)["parts"]}
    assert sizes["plate"] == [.5, .1, .5]
    # The face choice never touches a dimension.
    assert all(item["kind"] == "free_contact" for faces in interfaces.values() for item in faces)


def test_a_face_is_allowed_only_for_the_neighbour_it_was_decided_with(tmp_path):
    """FIX-06: the union of a design's faces is not its permission set."""
    class OneSided(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 interface:"):
                request = json.loads(messages[1]["content"])
                # Only the first neighbour gets a face: the second joint then has
                # nothing lawful, and borrowing the first face must not pass.
                first = request["neighbours"][0]["id"]
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": first, "kind": "free_contact", "normal": "+z",
                     "area_fraction": 1.0}
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format)

    result = _run(tmp_path, OneSided(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                                     {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]},
                                     _contact(.1), _contact(.9)))
    # Either the second neighbour has no decided face, or the face offered for it is
    # not the one its own interface names: both are refusals, not a silent pass.
    assert "no interface with" in result.metadata["error"] or "interface with" in result.metadata["error"]
    assert not any("assembly_plan" in value for value in result.artifacts.values())


def test_a_contact_outside_the_allowed_face_is_refused(tmp_path):
    """FIX-06: the exact point comes after the face, so an off-face contact is refused."""
    class OffFace(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 contact:"):
                return {"choices": [{"message": {"content": json.dumps(
                    {"a": {"normal": "+y", "uv": [.5, .5]}, "b": {"normal": "+y", "uv": [.5, .5]}})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format)

    result = _run(tmp_path, OffFace(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                                    {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}))
    assert "is not one of the faces its interface with frame_post allows" in result.metadata["error"]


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
    assert result.metadata["assembly_repair"]["failure_kind"] == "budget_exhausted"
    assert result.metadata["assembly_repair"]["stop_reason"] == "budget"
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
            if messages[0]["content"].startswith("A1 children:") and "repair" in json.loads(messages[1]["content"]):
                # Owner repeats the same incomplete tree -> no_progress stops before sizing.
                return {"choices": [{"message": {"content": json.dumps(_ROOT)}}]}
            return await super().chat_with_functions(messages, functions, function_call,
                                                     response_format=response_format)

    provider = Missing(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
                       {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9))
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 check_children: root"
    assert "the second upright is missing" in result.metadata["error"]
    assert result.metadata["assembly_repair"]["stop_reason"] == "repeated"
    assert result.metadata["assembly_repair"]["failure_kind"] == "requirement_conflict"
    # The rejection happens before any sizing decision runs.
    assert not [m for m, _ in provider.calls if m[0]["content"].startswith(("A1 envelope", "A1 dimensions"))]


# ─── FIX-13: the need and the way of building it are separate decisions ─────


def test_a_detail_need_is_decided_before_any_build_method(tmp_path):
    """Asking what a region needs and how to build it are two different answers.

    A single answer mixed requirement with implementation, so a method the mesh
    could not execute silently reworded the feature. The method node reads only the
    accepted needs, and the plan refuses a need nobody chose how to build.
    """
    from shapeforge.assembly_planning import _DetailMethods, _Details, _join_details

    needs = _Details.model_validate({"detail": [
        {"id": "grain", "purpose": "fine wood grain", "face": "+z", "priority": "requested",
         "effect": "texture rather than profile"},
    ]})
    # The need carries no kind: the way of building it is not part of the request.
    assert "kind" not in needs.detail[0].model_dump()
    method = _DetailMethods.model_validate({"method": [
        {"id": "grain", "kind": "micro", "reason": "map relief keeps the profile"},
    ]})
    joined = _join_details([needs.detail[0].model_dump(mode="json")], method.model_dump(mode="json"))
    # ``effect`` guided the method choice and does not enter the plan: the executor
    # works from the kind it was given, so an unused second answer cannot disagree.
    assert joined == [{"id": "grain", "purpose": "fine wood grain", "face": "+z",
                       "priority": "requested", "depends_on": [], "kind": "micro"}]


def test_a_need_without_a_chosen_method_is_not_defaulted(tmp_path):
    from shapeforge.assembly_planning import _join_details
    from shapeforge.generative import GenerativeError

    with pytest.raises(GenerativeError, match="no build method"):
        _join_details([{"id": "slot", "purpose": "recessed channel", "face": "+z",
                        "priority": "requested", "effect": "depth", "depends_on": []}], None)


def test_the_method_node_answers_exactly_the_accepted_needs():
    from shapeforge.assembly_planning import _validate

    request = {"features": [{"id": "slot", "purpose": "channel", "face": "+z", "effect": "depth",
                             "depends_on": []},
                            {"id": "boss", "purpose": "raised island", "face": "+z", "effect": "height",
                             "depends_on": ["slot"]}]}
    _validate("detail_method", {"method": [
        {"id": "slot", "kind": "groove", "reason": "cut"}, {"id": "boss", "kind": "pad", "reason": "raised"},
    ]}, request)
    with pytest.raises(ValueError, match="exactly the requested ids"):
        _validate("detail_method", {"method": [{"id": "slot", "kind": "groove", "reason": "cut"}]}, request)
    # A pad is seated inside a recess, so it has to name its parent.
    with pytest.raises(ValueError, match="recessed parent"):
        _validate("detail_method", {"method": [
            {"id": "slot", "kind": "groove", "reason": "cut"},
            {"id": "boss", "kind": "pad", "reason": "raised"},
        ]}, {"features": [request["features"][0], {**request["features"][1], "depends_on": []}]})


# ─── FIX-16: no copyable placeholder text in prompts or accepted state ──────


def test_decision_prompts_avoid_copyable_placeholder_strings():
    from shapeforge.assembly_planning import _DECISIONS

    banned = ('"short name"', '"singular role"', '"shape and function"', '"brief functional description"')
    for name, spec in _DECISIONS.items():
        for snippet in banned:
            assert snippet not in spec.question, f"A1 {name} still embeds copyable placeholder {snippet}"


def test_placeholder_object_and_role_are_rejected_before_reaching_state(tmp_path):
    """FIX-16 acceptance: 'short name' and 'shape and function' are rejected before state."""
    bad_intent = {
        "object": "short name",
        "requirements": [{"id": "r1", "target": "dresser", "source": "explicit", "material": "wood"}],
    }
    provider = Decisions(bad_intent, bad_intent)
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 intent: root"
    assert "placeholder" in result.metadata["error"]
    assert result.artifacts == {}

    bad_children = {"children": [{"name": "drawer", "role": "shape and function", "kind": "part", "count": 3}]}
    provider2 = Decisions(_REPLY_INTENT, _DESCRIPTION, bad_children, bad_children)
    result2 = _run(tmp_path, provider2)
    assert result2.metadata["failed_step"] == "A1 children: root"
    assert "placeholder" in result2.metadata["error"]
    assert f"{result2.session_id}_a1_children_root" not in result2.artifacts


def test_placeholder_retry_and_missing_housing_critic_recover_on_dresser_prompt(tmp_path):
    """FIX-16 acceptance: placeholder intent retries cleanly and missing housing routes back to children."""
    good_intent = {
        "object": "wooden dresser",
        "requirements": [
            {"id": "r1", "target": "dresser", "source": "explicit", "material": "wood"},
            {"id": "r2", "target": "drawer", "source": "explicit", "count": 3},
        ],
    }
    construction = {"construction": "Wooden cabinet housing supporting three stacked pull-out drawers."}
    drawers_only = {"children": [{"name": "drawer", "role": "pull-out wooden drawer box", "kind": "part", "count": 3}]}
    complete_tree = {"children": [
        {"name": "cabinet", "role": "wooden dresser outer housing", "kind": "part", "count": 1},
        {"name": "drawer", "role": "pull-out wooden drawer box", "kind": "part", "count": 3},
    ]}
    bad_intent = {**good_intent, "object": "short name"}

    class DresserModel(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 check_children:"):
                names = {c.get("name") for c in payload.get("children", ())}
                if "cabinet" not in names:
                    return {"choices": [{"message": {"content": json.dumps({
                        "passed": False,
                        "violated": ["construction"],
                        "discrepancy": "primary cabinet housing from construction is missing",
                    })}}]}
                return {"choices": [{"message": {"content": json.dumps({"passed": True, "violated": []})}}]}
            if system.startswith("A1 children:") and "repair" in payload:
                return {"choices": [{"message": {"content": json.dumps(complete_tree)}}]}
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps({"designs": ["cabinet", "drawer"]})}}]}
            if system.startswith("A1 interface:"):
                normal = "-z" if payload["design"]["id"] == "cabinet" else "+z"
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "free_contact", "normal": normal, "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            if system.startswith("A1 connections:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "root": "cabinet",
                    "links": [{"a": "cabinet", "b": f"drawer_{i}"} for i in (1, 2, 3)],
                    "axis_relations": [],
                })}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = DresserModel(
        bad_intent, good_intent, construction, drawers_only,
        {"size_m": [0.9, 0.45, 0.85]},
    )
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run(
        "комод из дерева 3 ящика", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "stop_after": "plan"},
    ))
    assert "error" not in result.metadata, result.metadata.get("error")
    intent = result.get_artifact(f"{result.session_id}_a1_intent_root")
    children = result.get_artifact(f"{result.session_id}_a1_children_root")["children"]
    assert intent["object"] == "wooden dresser"
    assert {c["name"] for c in children} == {"cabinet", "drawer"}
    assert all(c["role"] != "shape and function" for c in children)
    assert result.metadata["assembly_repair"]["rounds"][0]["route"]["source"] == "check_children"
    assert result.metadata["assembly_repair"]["rounds"][0]["route"]["target"] == "children"


def test_check_intent_can_flag_object_field_while_still_rejecting_unknown_ids():
    from shapeforge.assembly_planning import _validate

    request = {"prompt": "wooden dresser", "intent": {"object": "furniture", "requirements": []}}
    _validate("check_intent", {"passed": False, "violated": ["object"], "discrepancy": "too vague"}, request)
    with pytest.raises(ValueError, match="unknown ids"):
        _validate("check_intent", {"passed": False, "violated": ["r99"], "discrepancy": "invented"}, request)


# ─── FIX-17: A1 envelope receives construction, omits empty dimensions, stops on refusal ──


def test_envelope_receives_construction_omits_empty_dimensions_and_depends_on_accepted_upstream(tmp_path):
    """FIX-17 acceptance (run-eiesb6a3): no empty dimensions=[], construction included, upstream deps set."""
    provider = Decisions(
        _REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9),
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")

    envelope_calls = [
        (messages[0]["content"], json.loads(messages[1]["content"]))
        for messages, _ in provider.calls
        if messages[0]["content"].startswith("A1 envelope:")
    ]
    assert len(envelope_calls) == 1
    system, request = envelope_calls[0]
    assert "estimate realistic typical real-world dimensions" in system
    assert request == {"object": "stand", "construction": _DESCRIPTION["construction"]}
    assert "dimensions" not in request

    steps = {step["id"]: step for step in result.metadata["steps"]}
    session = result.session_id
    envelope_deps = set(steps[f"{session}_a1_envelope_root"]["depends_on"])
    assert {
        f"{session}_a1_intent_root",
        f"{session}_a1_check_intent_root",
        f"{session}_a1_construction_root",
    } <= envelope_deps


def test_envelope_includes_explicit_dimensions_when_stated(tmp_path):
    intent_with_dims = {
        "object": "stand",
        "requirements": [
            {"id": "r1", "target": "plate", "source": "explicit", "dimensions": "1.0 x 0.2 x 0.1 m"},
        ],
    }
    provider = Decisions(
        intent_with_dims, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9),
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    envelope_req = next(
        json.loads(messages[1]["content"])
        for messages, _ in provider.calls
        if messages[0]["content"].startswith("A1 envelope:")
    )
    assert envelope_req["object"] == "stand"
    assert envelope_req["construction"] == _DESCRIPTION["construction"]
    assert envelope_req["dimensions"] == [{"target": "plate", "dimensions": "1.0 x 0.2 x 0.1 m"}]


def test_envelope_refusal_does_not_repeat_identical_request(tmp_path):
    """FIX-17 regression (run-eiesb6a3): refusal on A1 envelope stops immediately without retrying."""
    refusal = {
        "refusal": (
            "The input JSON does not contain a 'dimensions' array with numerical values "
            "required to calculate the size in metres."
        ),
    }
    provider = Decisions(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, refusal)
    result = _run(tmp_path, provider)
    assert result.metadata["failed_step"] == "A1 envelope: root"
    assert "A1 envelope refused" in result.metadata["error"]
    # Must NOT send a second identical request to A1 envelope after refusal.
    envelope_calls = [m for m, _ in provider.calls if m[0]["content"].startswith("A1 envelope:")]
    assert len(envelope_calls) == 1
    assert result.metadata["assembly_planning"]["retries"] == 0
    assert result.metadata["assembly_repair"]["failure_kind"] == "insufficient_evidence"


# ─── FIX-18: absent sentinels and counted sub-parts in A1 intent ────────────


def test_requirement_strips_absent_sentinels_and_rejects_factless_requirement():
    """FIX-18 (run-88h5p5he): 'none'/'n/a'/'-' in optional fields normalize away; empty facts fail."""
    from pydantic import ValidationError

    from shapeforge.assembly_planning import _Intent

    parsed = _Intent.model_validate({
        "object": "commode",
        "requirements": [
            {
                "id": "r1",
                "target": "commode",
                "source": "explicit",
                "count": 1,
                "material": "wood",
                "color": "-",
                "pattern": "N/A",
                "shape": "no",
                "dimensions": "absent",
                "relief": "null",
                "fabric": "none",
                "constraint": "none",
            },
            {
                "id": "r2",
                "target": "drawer",
                "source": "explicit",
                "relief": "non-slip recessed pull",
            },
        ],
    }).model_dump(mode="json", exclude_none=True)

    assert parsed["requirements"][0] == {
        "id": "r1",
        "target": "commode",
        "source": "explicit",
        "count": 1,
        "material": "wood",
    }
    assert parsed["requirements"][1]["relief"] == "non-slip recessed pull"

    with pytest.raises(ValidationError, match="explicit fact"):
        _Intent.model_validate({
            "object": "commode",
            "requirements": [
                {"id": "r1", "target": "commode", "source": "explicit", "fabric": "none", "constraint": "n/a"},
            ],
        })


def test_intent_absent_fabric_and_counted_parts_skip_soft_and_details(tmp_path):
    """FIX-18 regression (run-88h5p5he): fabric='none' and counted drawers do not spawn soft/details."""
    intent = {
        "object": "commode",
        "requirements": [
            {
                "id": "r1",
                "target": "commode",
                "source": "explicit",
                "count": 1,
                "material": "wood",
                "fabric": "none",
                "constraint": "none",
            },
            {"id": "r2", "target": "drawer", "source": "explicit", "count": 3},
        ],
    }
    construction = {"construction": "Wooden commode with a cabinet body and three drawers."}
    children = {
        "children": [
            {"name": "cabinet", "role": "wooden housing frame", "kind": "part", "count": 1},
            {"name": "drawer", "role": "sliding wooden drawer", "kind": "part", "count": 3},
        ],
    }

    class CommodeProvider(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps({"designs": ["cabinet", "drawer"]})}}]}
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "cabinet", "share": [1.0, 1.0, 1.0]},
                    {"name": "drawer", "share": [0.9, 0.9, 0.25]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                normal = "-y" if payload["design"]["id"] == "cabinet" else "+y"
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "free_contact", "normal": normal, "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            if system.startswith("A1 connections:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "root": "cabinet",
                    "links": [{"a": "cabinet", "b": f"drawer_{i}"} for i in (1, 2, 3)],
                    "axis_relations": [],
                })}}]}
            if system.startswith("A1 contact:"):
                z = 0.2 + 0.25 * (payload["b"]["copy"] - 1)
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "-y", "uv": [0.5, z]},
                    "b": {"normal": "+y", "uv": [0.5, 0.5]},
                })}}]}
            if system.startswith("A1 relations:"):
                a_id, b_id = payload["joint"][0]["instance"], payload["joint"][1]["instance"]
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "parallel", "a": a_id, "b": b_id},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = CommodeProvider(intent, construction, children, {"size_m": [0.9, 0.5, 0.85]})
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run("Деревянный комод с 3 щиками", branch=PipelineBranch.ASSEMBLY,
                                  context={"assembly_stage": "compose", "stop_after": "plan"}))
    assert "error" not in result.metadata, result.metadata.get("error")

    saved_intent = result.artifacts[f"{result.session_id}_a1_intent_root"]
    assert "fabric" not in saved_intent["requirements"][0]
    assert "constraint" not in saved_intent["requirements"][0]

    step_nodes = [step["key"] for step in result.metadata["steps"]]
    assert not any(key.endswith("/soft") for key in step_nodes)
    assert not any(key.endswith("/details") for key in step_nodes)
    assert not any(key.endswith("/detail_method") for key in step_nodes)
    assert "plan/r2/binding" not in step_nodes


def test_expand_planning_and_input_ignore_raw_sentinel_fields():
    """FIX-18 defense-in-depth: raw sentinel strings in cached/replayed intent never spawn soft/details."""
    from shapeforge.assembly_planning import _id, _input, expand_planning, planning_step
    from shapeforge.types import ExecutionContext, ExecutionPlan, StepStatus

    session = "rawsent"
    plan = ExecutionPlan(
        session_id=session,
        user_prompt="wooden commode",
        branch=PipelineBranch.ASSEMBLY,
        steps=[
            planning_step(session, "intent"),
            planning_step(session, "check_intent"),
            planning_step(session, "construction"),
            planning_step(session, "check_construction"),
            planning_step(session, "children", depth=0),
            planning_step(session, "check_children"),
            planning_step(session, "inventory"),
        ],
    )
    for step in plan.steps:
        step.status = StepStatus.COMPLETED
    context = ExecutionContext(session_id=session, user_prompt="wooden commode", branch=PipelineBranch.ASSEMBLY)
    context.artifacts[_id(session, "intent")] = {
        "object": "commode",
        "requirements": [
            {
                "id": "r1",
                "target": "cabinet",
                "source": "explicit",
                "material": "wood",
                "fabric": "none",
                "relief": "N/A",
                "dimensions": "-",
                "constraint": "none",
            },
            {"id": "r2", "target": "drawer", "source": "explicit", "relief": "recessed pull groove"},
        ],
    }
    context.artifacts[_id(session, "construction")] = {"construction": "Wooden commode with cabinet and drawers."}
    context.artifacts[_id(session, "inventory")] = {
        "designs": [
            {"id": "cabinet", "role": "wooden housing", "count": 1, "group": ""},
            {"id": "drawer", "role": "sliding drawer", "count": 3, "group": ""},
        ],
        "instances": [
            {"id": "cabinet", "part": "cabinet"},
            {"id": "drawer_1", "part": "drawer"},
            {"id": "drawer_2", "part": "drawer"},
            {"id": "drawer_3", "part": "drawer"},
        ],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    context.artifacts[_id(session, "dimensions", "cabinet")] = {"size_m": [0.9, 0.5, 0.85]}

    expand_planning(plan, plan.steps[-1], context)
    keys = {step.key for step in plan.steps}
    # Only drawer (real feature) gets details + detail_method; cabinet gets neither; nobody gets soft.
    assert "plan/drawer/details" in keys
    assert "plan/drawer/detail_method" in keys
    assert "plan/cabinet/details" not in keys
    assert "plan/cabinet/detail_method" not in keys
    assert not any(key and key.endswith("/soft") for key in keys)

    env_req = _input({"node": "envelope", "scope_id": "root"}, context)
    assert "dimensions" not in env_req
    shape_req = _input({"node": "shape_class", "scope_id": "cabinet"}, context)
    assert shape_req["features"] == []


# ─── FIX-19: children over-decomposition and profile graph-limit routing ────


def _oversized_commode_children():
    """Exact 10-design / 34-instance hardware explosion observed in run-88h5p5he."""
    return {
        "children": [
            {"name": "main_frame", "role": "main frame", "kind": "part", "count": 1},
            {"name": "drawer_front", "role": "drawer front", "kind": "part", "count": 3},
            {"name": "drawer_box", "role": "drawer box", "kind": "part", "count": 3},
            {"name": "drawer_runner", "role": "drawer runner", "kind": "part", "count": 6},
            {"name": "drawer_stop", "role": "drawer stop", "kind": "part", "count": 6},
            {"name": "drawer_pull", "role": "drawer pull", "kind": "part", "count": 3},
            {"name": "leg", "role": "leg", "kind": "part", "count": 4},
            {"name": "foot", "role": "foot", "kind": "part", "count": 4},
            {"name": "hinge", "role": "hinge", "kind": "part", "count": 2},
            {"name": "drawer_stopper", "role": "drawer stopper", "kind": "part", "count": 2},
        ],
    }


def test_overdecomposed_children_routes_graph_limit_to_children_and_recovers(tmp_path):
    """FIX-19 (run-88h5p5he): projected node overflow routes to children and recovers without crashing on binding."""
    intent = {
        "object": "commode",
        "requirements": [
            {"id": "r1", "target": "commode", "source": "explicit", "material": "wood", "relief": "carved front"},
            {"id": "r2", "target": "drawer", "source": "explicit", "count": 3},
        ],
    }
    construction = {"construction": "Wooden commode with a cabinet body and three drawers."}
    simplified = {
        "children": [
            {"name": "cabinet", "role": "wooden housing frame", "kind": "part", "count": 1},
            {"name": "drawer", "role": "sliding wooden drawer", "kind": "part", "count": 3},
        ],
    }
    children_calls = []

    class RecoveringCommode(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 children:"):
                children_calls.append(payload)
                reply = simplified if "repair" in payload else _oversized_commode_children()
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if system.startswith("A1 binding:"):
                designs = [d["id"] for d in payload["designs"]]
                return {"choices": [{"message": {"content": json.dumps({"designs": designs})}}]}
            if system.startswith("A1 envelope:"):
                return {"choices": [{"message": {"content": json.dumps({"size_m": [0.9, 0.5, 0.85]})}}]}
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "cabinet", "share": [1.0, 1.0, 1.0]},
                    {"name": "drawer", "share": [0.9, 0.9, 0.25]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                normal = "-y" if payload["design"]["id"] == "cabinet" else "+y"
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "free_contact", "normal": normal, "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            if system.startswith("A1 details:"):
                return {"choices": [{"message": {"content": json.dumps({"detail": [
                    {"id": "carving", "purpose": "front relief", "face": "-y",
                     "priority": "requested", "effect": "micro", "depends_on": []},
                ]})}}]}
            if system.startswith("A1 detail_method:"):
                return {"choices": [{"message": {"content": json.dumps({"method": [
                    {"id": "carving", "kind": "micro", "reason": "fine surface relief"},
                ]})}}]}
            if system.startswith("A1 connections:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "root": "cabinet",
                    "links": [{"a": "cabinet", "b": f"drawer_{i}"} for i in (1, 2, 3)],
                    "axis_relations": [],
                })}}]}
            if system.startswith("A1 contact:"):
                z = 0.2 + 0.25 * (payload["b"]["copy"] - 1)
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "-y", "uv": [0.5, z]},
                    "b": {"normal": "+y", "uv": [0.5, 0.5]},
                })}}]}
            if system.startswith("A1 relations:"):
                a_id, b_id = payload["joint"][0]["instance"], payload["joint"][1]["instance"]
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "parallel", "a": a_id, "b": b_id},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = RecoveringCommode(intent, construction)
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run("Деревянный комод с 3 щиками", branch=PipelineBranch.ASSEMBLY,
                                  context={"assembly_stage": "compose", "stop_after": "plan"}))
    assert "error" not in result.metadata, result.metadata.get("error")
    assert len(children_calls) == 2
    assert "repair" in children_calls[1]
    assert children_calls[1]["repair"]["measured"]["designs"] == 10
    assert children_calls[1]["repair"]["measured"]["instances"] == 34
    assert result.metadata["assembly_repair"]["replans"] == 1
    assert result.metadata["assembly_repair"]["rounds"][0]["route"]["target"] == "children"
    assert result.metadata["assembly_repair"]["rounds"][0]["route"]["failure_kind"] == "budget_exhausted"


def test_repeated_overdecomposed_children_stops_as_budget_exhausted_not_format_error(tmp_path):
    """FIX-19: repeating an oversized tree stops cleanly on no_progress with failure_kind=budget_exhausted."""
    intent = {
        "object": "commode",
        "requirements": [
            {"id": "r1", "target": "commode", "source": "explicit", "material": "wood", "relief": "carved front"},
        ],
    }
    construction = {"construction": "Wooden commode with a cabinet body and three drawers."}

    class StubbornCommode(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 children:"):
                return {"choices": [{"message": {"content": json.dumps(_oversized_commode_children())}}]}
            if system.startswith("A1 binding:"):
                designs = [d["id"] for d in payload["designs"]]
                return {"choices": [{"message": {"content": json.dumps({"designs": designs})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = StubbornCommode(intent, construction)
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run("Деревянный комод с 3 щиками", branch=PipelineBranch.ASSEMBLY,
                                  context={"assembly_stage": "compose", "stop_after": "plan"}))
    assert "node limit" in result.metadata["error"]
    assert result.metadata["unfinished"] == result.metadata["error"]
    repair = result.metadata["assembly_repair"]
    assert repair["failure_kind"] == "budget_exhausted"
    assert repair["stop_reason"] == "repeated"
    assert repair["replans"] == 1


# ─── FIX-20: empty A1 details skips A1 detail_method without refusal ────────


def test_empty_details_skips_detail_method_call_and_omits_empty_part_detail(tmp_path):
    """FIX-20 (session 00e7fe95): A1 details returning [] skips detail_method LLM call and compiles cleanly."""
    from shapeforge.assembly_planning import _Details

    assert _Details.model_validate({"detail": []}).detail == []

    intent = {
        "object": "commode",
        "requirements": [
            {"id": "r1", "target": "commode", "source": "explicit", "material": "wood", "relief": "carved molding"},
        ],
    }
    construction = {"construction": "Wooden commode with a housing frame and three drawers."}
    children = {
        "children": [
            {"name": "wooden_frame", "role": "housing", "kind": "part", "count": 1},
            {"name": "drawers", "role": "storage_container", "kind": "part", "count": 3,
             "copies": ["top_drawer", "middle_drawer", "bottom_drawer"]},
        ],
    }
    detail_method_scopes: list[str] = []

    class SmoothHousingCommode(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps({"designs": ["wooden_frame", "drawers"]})}}]}
            if system.startswith("A1 envelope:"):
                return {"choices": [{"message": {"content": json.dumps({"size_m": [0.9, 0.5, 0.85]})}}]}
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "wooden_frame", "share": [1.0, 1.0, 1.0]},
                    {"name": "drawers", "share": [0.9, 0.9, 0.25]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                normal = "-y" if payload["design"]["id"] == "wooden_frame" else "+y"
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "free_contact", "normal": normal, "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            if system.startswith("A1 details:"):
                if payload["design"]["id"] == "wooden_frame":
                    return {"choices": [{"message": {"content": json.dumps({"detail": []})}}]}
                return {"choices": [{"message": {"content": json.dumps({"detail": [
                    {"id": "pull_groove", "purpose": "finger pull recess", "face": "-y",
                     "priority": "requested", "effect": "recessed slot", "depends_on": []},
                ]})}}]}
            if system.startswith("A1 detail_method:"):
                detail_method_scopes.append(payload["design"]["id"])
                return {"choices": [{"message": {"content": json.dumps({"method": [
                    {"id": "pull_groove", "kind": "groove", "reason": "recessed finger pull"},
                ]})}}]}
            if system.startswith("A1 connections:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "root": "wooden_frame",
                    "links": [
                        {"a": "wooden_frame", "b": name}
                        for name in ("top_drawer", "middle_drawer", "bottom_drawer")
                    ],
                    "axis_relations": [],
                })}}]}
            if system.startswith("A1 contact:"):
                z = 0.2 + 0.25 * (payload["b"]["copy"] - 1)
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "-y", "uv": [0.5, z]},
                    "b": {"normal": "+y", "uv": [0.5, 0.5]},
                })}}]}
            if system.startswith("A1 relations:"):
                a_id, b_id = payload["joint"][0]["instance"], payload["joint"][1]["instance"]
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "parallel", "a": a_id, "b": b_id},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = SmoothHousingCommode(intent, construction, children)
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run("Деревянный комод с 3 щиками", branch=PipelineBranch.ASSEMBLY,
                                  context={"assembly_stage": "compose", "stop_after": "plan"}))
    assert "error" not in result.metadata, result.metadata.get("error")

    # detail_method was called ONLY for drawers, NOT for wooden_frame (derived locally with 0 LLM calls).
    assert detail_method_scopes == ["drawers"]
    dm_trace = result.metadata["decision_traces"][f"{result.session_id}_a1_detail_method_wooden_frame"]
    assert dm_trace["derived"] == "no secondary relief features requested"
    assert dm_trace["attempts"] == 0

    parts = {part["id"]: part for part in _plan(result)["parts"]}
    assert "detail" not in parts["wooden_frame"]
    assert [d["id"] for d in parts["drawers"]["detail"]] == ["pull_groove"]


# ─── FIX-21: unambiguous relief field & check_intent count-vs-relief guard ──


def test_intent_uses_relief_not_legacy_feature_alias():
    """FIX-21: _Intent accepts relief (surface relief) and rejects removed legacy feature key."""
    from pydantic import ValidationError

    from shapeforge.assembly_planning import _DECISIONS, _Intent

    parsed = _Intent.model_validate({
        "object": "commode",
        "requirements": [
            {"id": "r1", "target": "commode", "source": "explicit", "material": "wood"},
            {"id": "r2", "target": "drawer", "source": "explicit", "count": 3, "relief": "recessed pull groove"},
        ],
    }).model_dump(mode="json", exclude_none=True)
    assert parsed["requirements"][1]["relief"] == "recessed pull groove"

    with pytest.raises(ValidationError):
        _Intent.model_validate({
            "object": "commode",
            "requirements": [
                {"id": "r1", "target": "commode", "source": "explicit", "feature": "3 drawers"},
            ],
        })

    assert "relief" in _DECISIONS["intent"].question
    assert "relief or constraint" in _DECISIONS["check_intent"].question


def test_check_intent_rejecting_counted_parts_in_relief_repairs_and_skips_details(tmp_path):
    """FIX-21: misfiled '3 drawers' in relief is rejected by check_intent, repaired to count=3, and skips details."""
    bad_intent = {
        "object": "commode",
        "requirements": [
            {"id": "r1", "target": "commode", "source": "explicit", "material": "wood", "relief": "3 drawers"},
        ],
    }
    good_intent = {
        "object": "commode",
        "requirements": [
            {"id": "r1", "target": "commode", "source": "explicit", "material": "wood"},
            {"id": "r2", "target": "drawer", "source": "explicit", "count": 3},
        ],
    }
    construction = {"construction": "Wooden commode with a housing frame and three drawers."}
    children = {
        "children": [
            {"name": "wooden_frame", "role": "housing", "kind": "part", "count": 1},
            {"name": "drawer", "role": "sliding wooden drawer", "kind": "part", "count": 3,
             "copies": ["top_drawer", "middle_drawer", "bottom_drawer"]},
        ],
    }
    intent_calls = 0

    class SelfCorrectingCommode(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal intent_calls
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 intent:"):
                intent_calls += 1
                reply = bad_intent if intent_calls == 1 else good_intent
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if system.startswith("A1 check_intent:"):
                reqs = payload["intent"]["requirements"]
                if any("relief" in r and "drawer" in r["relief"] for r in reqs):
                    return {"choices": [{"message": {"content": json.dumps({
                        "passed": False,
                        "violated": ["r1"],
                        "discrepancy": "counted component '3 drawers' placed in relief instead of target+count",
                    })}}]}
                return {"choices": [{"message": {"content": json.dumps({"passed": True, "violated": []})}}]}
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps({"designs": ["wooden_frame", "drawer"]})}}]}
            if system.startswith("A1 envelope:"):
                return {"choices": [{"message": {"content": json.dumps({"size_m": [0.9, 0.5, 0.85]})}}]}
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "wooden_frame", "share": [1.0, 1.0, 1.0]},
                    {"name": "drawer", "share": [0.9, 0.9, 0.25]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                normal = "-y" if payload["design"]["id"] == "wooden_frame" else "+y"
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "free_contact", "normal": normal, "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            if system.startswith("A1 connections:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "root": "wooden_frame",
                    "links": [
                        {"a": "wooden_frame", "b": name}
                        for name in ("top_drawer", "middle_drawer", "bottom_drawer")
                    ],
                    "axis_relations": [],
                })}}]}
            if system.startswith("A1 contact:"):
                z = 0.2 + 0.25 * (payload["b"]["copy"] - 1)
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "-y", "uv": [0.5, z]},
                    "b": {"normal": "+y", "uv": [0.5, 0.5]},
                })}}]}
            if system.startswith("A1 relations:"):
                a_id, b_id = payload["joint"][0]["instance"], payload["joint"][1]["instance"]
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "parallel", "a": a_id, "b": b_id},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = SelfCorrectingCommode(good_intent, construction, children)
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run("Деревянный комод с 3 ящиками", branch=PipelineBranch.ASSEMBLY,
                                  context={"assembly_stage": "compose", "stop_after": "plan"}))
    assert "error" not in result.metadata, result.metadata.get("error")
    assert intent_calls == 2
    assert not any(m[0]["content"].startswith(("A1 details:", "A1 detail_method:")) for m, _ in provider.calls)
    saved_intent = result.artifacts[f"{result.session_id}_a1_intent_root"]
    assert saved_intent["requirements"][1] == {"id": "r2", "target": "drawer", "source": "explicit", "count": 3}
    assert all("relief" not in r for r in saved_intent["requirements"])


# ─── FIX-22: A1 contact receives allowed_normals slice & narrowed schema ────


def test_contact_receives_allowed_normals_and_narrows_response_schema_enum(tmp_path):
    """FIX-22 (c2e39001): A1 contact gets allowed_normals from A1 interface and narrows schema enum."""
    contact_requests: list[tuple[dict, dict | None]] = []

    class CapturingContact(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 contact:"):
                payload = json.loads(messages[1]["content"])
                contact_requests.append((payload, response_format))
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": payload["a"]["allowed_normals"][0], "uv": [0.5, 0.5]},
                    "b": {"normal": payload["b"]["allowed_normals"][0], "uv": [0.5, 0.5]},
                })}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = CapturingContact(
        _REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]},
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    assert contact_requests

    payload, response_format = contact_requests[0]
    assert payload["a"]["allowed_normals"] == ["-z"]
    assert payload["b"]["allowed_normals"] == ["+z"]
    assert response_format is not None
    contact_schema = response_format["json_schema"]["schema"]
    assert "anyOf" not in contact_schema
    assert "refusal" not in json.dumps(contact_schema)
    assert contact_schema["properties"]["a"]["properties"]["normal"]["enum"] == ["-z"]
    assert contact_schema["properties"]["b"]["properties"]["normal"]["enum"] == ["+z"]
    assert contact_schema["properties"]["layout"]["enum"] == ["corners", "row_u", "row_v", "grid"]


def test_contact_rejects_disallowed_normal_on_node_retry_without_replanning(tmp_path):
    """FIX-22 (c2e39001): invalid contact normal fails inside A1 contact and recovers via node retry."""
    contact_calls = 0

    class RecoveringContact(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal contact_calls
            if messages[0]["content"].startswith("A1 contact:"):
                contact_calls += 1
                payload = json.loads(messages[1]["content"])
                if contact_calls == 1:
                    # First attempt ignores allowed_normals (+z) and outputs disallowed +y.
                    return {"choices": [{"message": {"content": json.dumps({
                        "a": {"normal": "-z", "uv": [0.5, 0.5]},
                        "b": {"normal": "+y", "uv": [0.5, 0.5]},
                    })}}]}
                if contact_calls == 2:
                    # Second attempt on link_0 obeys allowed_normals after _validate("contact") feedback.
                    assert "repair" in payload
                    assert "is not one of the faces its interface" in payload["repair"]["violation"]
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": payload["a"]["allowed_normals"][0], "uv": [0.5, 0.5]},
                    "b": {"normal": payload["b"]["allowed_normals"][0], "uv": [0.5, 0.5]},
                })}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = RecoveringContact(
        _REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]},
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    # Recovered inside the A1 contact node retry with 0 pipeline replans.
    assert result.metadata["assembly_repair"]["replans"] == 0
    assert result.metadata["assembly_planning"]["retries"] >= 1


def test_contact_missing_neighbour_interface_routes_to_interface_without_calling_contact(tmp_path):
    """Omitting a linked neighbour in A1 interface retries in-node, and contact still guards pre-populated gaps."""
    from shapeforge.assembly_planning import _id, decide, prepare_decision_input
    from shapeforge.generative import GenerativeError
    from shapeforge.types import ExecutionContext

    interface_repaired = False
    plate_attempts = 0

    class MissingThenFixedInterface(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal interface_repaired, plate_attempts
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 interface:") and payload["design"]["id"] == "plate":
                plate_attempts += 1
                if "repair" not in payload:
                    # Omit right_post on attempt 0; _validate("interface") must catch it in-node.
                    return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                        {"node": payload["neighbours"][0]["id"],
                         "kind": "free_contact", "normal": "-z", "area_fraction": 0.5},
                    ]})}}]}
                interface_repaired = True
                assert "right_post" in payload["repair"]["violation"]
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "free_contact", "normal": "-z", "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    intent = {
        "object": "stand",
        "requirements": [{"id": "r1", "target": "stand", "source": "explicit", "material": "wood"}],
    }
    construction = {"construction": "A plate resting on a left post and a right post."}
    children = {
        "children": [
            {"name": "plate", "role": "top plate", "kind": "part", "count": 1},
            {"name": "left_post", "role": "left post", "kind": "part", "count": 1},
            {"name": "right_post", "role": "right post", "kind": "part", "count": 1},
        ],
    }
    links = {
        "root": "plate",
        "links": [
            {"a": "plate", "b": "left_post"},
            {"a": "plate", "b": "right_post"},
        ],
        "axis_relations": [],
    }
    provider = MissingThenFixedInterface(
        intent, construction, children, {"designs": ["plate", "left_post", "right_post"]}, _SIZE, links,
        {"size_m": [1.0, 0.2, 0.1]}, {"size_m": [0.1, 0.2, 0.9]}, {"size_m": [0.1, 0.2, 0.9]},
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    assert interface_repaired and plate_attempts == 2
    assert result.metadata["assembly_repair"]["replans"] == 0

    # Defense-in-depth FIX-22 guard: if a resumed/pre-populated interface artifact lacks a neighbour,
    # decide("contact") still spends 0 LLM calls and routes source="interface".
    session = "guard22"
    ctx = ExecutionContext(session_id=session, user_prompt="stand", branch=PipelineBranch.ASSEMBLY)
    ctx.artifacts[_id(session, "inventory")] = {
        "designs": [
            {"id": "plate", "role": "top plate", "count": 1, "group": ""},
            {"id": "right_post", "role": "right post", "count": 1, "group": ""},
        ],
        "instances": [{"id": "plate", "part": "plate"}, {"id": "right_post", "part": "right_post"}],
        "groups": [{"id": "", "role": "stand"}],
    }
    ctx.artifacts[_id(session, "connections")] = {
        "root": "plate",
        "links": [{"a": "plate", "b": "right_post"}],
        "axis_relations": [],
    }
    ctx.artifacts[_id(session, "dimensions", "plate")] = {"size_m": [1.0, 0.2, 0.1]}
    ctx.artifacts[_id(session, "dimensions", "right_post")] = {"size_m": [0.1, 0.2, 0.9]}
    ctx.artifacts[_id(session, "interface", "plate")] = {
        "interfaces": [{"node": "left_post", "kind": "free_contact", "normal": "-z", "area_fraction": 0.5}],
    }
    ctx.artifacts[_id(session, "interface", "right_post")] = {
        "interfaces": [{"node": "plate", "kind": "free_contact", "normal": "+z", "area_fraction": 0.5}],
    }
    ctx.metadata["assembly_planning"] = {"attempts": 0, "retries": 0, "validation_errors": []}
    ctx.metadata["decision_traces"] = {_id(session, "contact", "link_0"): {"attempts": 0, "validation_errors": []}}
    contact_params = {"node": "contact", "scope_id": "link_0", "index": 0}
    contact_req, _ = prepare_decision_input(contact_params, ctx)
    meter = MeasuredAssemblyClient(Decisions())
    with pytest.raises(GenerativeError, match="no interface with right_post was decided"):
        asyncio.run(decide(meter, {**contact_params, "input": contact_req}, ctx))
    assert meter.model_calls == 0
    assert ctx.variables["_axis_failure"][1]["source"] == "interface"


# ─── FIX-23: critic finding-first schema & finish-free check_construction ─────


def test_critic_schema_orders_finding_before_passed_narrows_ids_and_widens_limits(tmp_path):
    """FIX-23 (run-ia2r9vu5): critics place finding first in both branches, narrow violated enum, limit > 600."""
    from shapeforge.assembly_planning import _DECISIONS, _Verdict

    hammer_intent = {
        "object": "hammer",
        "requirements": [
            {"id": "r1", "target": "handle", "source": "explicit", "material": "wood", "color": "red"},
            {"id": "r2", "target": "striking head", "source": "explicit", "color": "blue", "shape": "rectangular"},
        ],
        "forbidden": [{"target": "head", "excludes": "claw"}],
    }
    construction = {"construction": "Solid handle fixed into a rectangular striking head without a claw."}
    children = {
        "children": [
            {"name": "handle", "role": "elongated wooden grip shaft", "kind": "part", "count": 1},
            {"name": "head", "role": "rectangular striking head without claw", "kind": "part", "count": 1},
        ],
    }
    critic_calls: dict[str, tuple[dict, dict]] = {}

    class HammerProvider(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            for node in ("check_intent", "check_construction", "check_children"):
                if system.startswith(f"A1 {node}:"):
                    assert response_format is not None
                    critic_calls[node] = (payload, response_format)
                    return {"choices": [{"message": {"content": json.dumps({
                        "finding": f"{node}: all structural roles match without omissions.",
                        "passed": True,
                        "violated": [],
                    })}}]}
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps({"designs": ["handle", "head"]})}}]}
            if system.startswith("A1 envelope:"):
                return {"choices": [{"message": {"content": json.dumps({"size_m": [0.12, 0.04, 0.35]})}}]}
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "handle", "share": [0.3, 0.8, 0.85]},
                    {"name": "head", "share": [1.0, 1.0, 0.2]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                normal = "+z" if payload["design"]["id"] == "handle" else "-z"
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "fastening", "normal": normal, "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            if system.startswith("A1 connections:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "root": "handle",
                    "links": [{"a": "handle", "b": "head"}],
                    "axis_relations": [],
                })}}]}
            if system.startswith("A1 contact:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "+z", "uv": [0.5, 0.5]},
                    "b": {"normal": "-z", "uv": [0.5, 0.5]},
                })}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = HammerProvider(hammer_intent, construction, children)
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run(
        "Молоток с красной деревянной ручкой и синим бойком",
        branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "stop_after": "plan"},
    ))
    assert "error" not in result.metadata, result.metadata.get("error")
    assert set(critic_calls) == {"check_intent", "check_construction", "check_children"}

    expected_enums = {
        "check_intent": ["object", "r1", "r2"],
        "check_construction": ["construction", "r1", "r2"],
        # Space-containing target "striking head" is not an Identifier and must not enter GBNF enum.
        "check_children": ["construction", "handle", "head", "r1", "r2", "structure"],
    }
    for node, expected_enum in expected_enums.items():
        _, response_format = critic_calls[node]
        variants = response_format["json_schema"]["schema"]["anyOf"]
        assert len(variants) == 3
        passing, failing, refusal = variants
        assert list(passing["properties"]) == ["finding", "passed", "violated"]
        assert passing["required"] == ["finding", "passed", "violated"]
        assert passing["properties"]["passed"] == {"const": True}
        assert passing["properties"]["violated"] == {"const": []}
        assert "discrepancy" not in passing["properties"]
        assert passing["properties"]["finding"]["maxLength"] > 600

        assert list(failing["properties"]) == ["finding", "passed", "violated", "discrepancy"]
        assert failing["required"] == ["finding", "passed", "violated", "discrepancy"]
        assert failing["properties"]["passed"] == {"const": False}
        assert failing["properties"]["violated"]["minItems"] == 1
        assert failing["properties"]["violated"]["items"] == {"type": "string", "enum": expected_enum}
        assert failing["properties"]["finding"]["maxLength"] > 600
        assert failing["properties"]["discrepancy"]["maxLength"] > 600
        assert "refusal" in refusal["properties"]

        # finding is excluded from persisted critic checks / artifacts.
        saved = result.metadata["assembly_planning"]["checks"][f"{node}:root"]
        assert saved == {"passed": True, "violated": []}
        assert "finding" not in saved

    # Long discrepancy (> 600 chars) validates without truncation error.
    long_reason = "x" * 900
    dumped = _Verdict.model_validate({
        "finding": "y" * 700,
        "passed": False,
        "violated": ["r2"],
        "discrepancy": long_reason,
    }).model_dump(mode="json", exclude_none=True)
    assert dumped == {"passed": False, "violated": ["r2"], "discrepancy": long_reason}

    # Construction prompt no longer forces container terminology onto non-enclosure tools.
    assert "primary structure/housing" not in _DECISIONS["construction"].question
    assert "colors, materials" in _DECISIONS["check_construction"].question


def test_check_construction_strips_finishes_keeps_structure_and_allows_construction_id():
    """FIX-23 (run-ia2r9vu5): check_construction sees structural intent slice only and accepts 'construction' id."""
    from shapeforge.assembly_planning import _id, _input, _validate
    from shapeforge.types import ExecutionContext

    session = "hammer23"
    context = ExecutionContext(
        session_id=session,
        user_prompt="Молоток с красной деревянной ручкой и синим бойком",
        branch=PipelineBranch.ASSEMBLY,
    )
    full_intent = {
        "object": "hammer",
        "requirements": [
            {
                "id": "r1",
                "target": "handle",
                "source": "explicit",
                "material": "wood",
                "color": "red",
                "pattern": "grain",
                "relief": "grooved grip",
                "fabric": "none",
                "dimensions": "30 cm",
                "constraint": "ergonomic grip",
            },
            {
                "id": "r2",
                "target": "head",
                "source": "explicit",
                "color": "blue",
                "count": 1,
                "shape": "rectangular striking block",
                "constraint": "N/A",
            },
        ],
        "forbidden": [{"target": "head", "excludes": "claw"}],
        "conflicts": [],
    }
    context.artifacts[_id(session, "intent")] = full_intent
    context.artifacts[_id(session, "construction")] = {
        "construction": "Ergonomic handle joined to a rectangular striking head without a claw.",
    }

    # Construction keeps full accepted intent; check_construction gets structural slice only.
    assert _input({"node": "construction", "scope_id": "root"}, context) == full_intent
    check_req = _input({"node": "check_construction", "scope_id": "root"}, context)
    assert check_req == {
        "intent": {
            "object": "hammer",
            "requirements": [
                {"id": "r1", "target": "handle", "source": "explicit", "constraint": "ergonomic grip"},
                {"id": "r2", "target": "head", "source": "explicit", "count": 1, "shape": "rectangular striking block"},
            ],
            "forbidden": [{"target": "head", "excludes": "claw"}],
        },
        "construction": "Ergonomic handle joined to a rectangular striking head without a claw.",
    }

    # Even with empty requirements, check_construction can fail citing "construction" while still blocking unknown ids.
    empty_req = {"intent": {"object": "hammer", "requirements": [], "forbidden": []}, "construction": "a sphere"}
    _validate(
        "check_construction",
        {"passed": False, "violated": ["construction"], "discrepancy": "a sphere cannot function as a hammer"},
        empty_req,
    )
    with pytest.raises(ValueError, match="unknown ids"):
        _validate(
            "check_construction",
            {"passed": False, "violated": ["r99"], "discrepancy": "invented"},
            empty_req,
        )


# ─── FIX-24: discriminated A1 relations schema & overlap/plane validation ───


def test_relations_schema_discriminates_by_kind_and_narrows_joint_instances(tmp_path):
    """FIX-24 (run-we7cil9v): A1 relations enforces overlap/plane per kind and narrows a/b to joint instances."""
    relations_calls: list[tuple[dict, dict | None]] = []

    class CapturingRelations(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 relations:"):
                payload = json.loads(messages[1]["content"])
                relations_calls.append((payload, response_format))
                first, second = payload["joint"]
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "supported_by", "a": first["instance"], "b": second["instance"], "overlap": 0.5},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = CapturingRelations(
        _REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9),
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    assert relations_calls

    payload, response_format = relations_calls[0]
    assert response_format is not None
    expected_ids = sorted(piece["instance"] for piece in payload["joint"])
    rel_variant = response_format["json_schema"]["schema"]
    assert "anyOf" not in rel_variant
    assert "refusal" not in json.dumps(rel_variant)
    assert rel_variant["properties"]["relations"]["minItems"] == 0

    item_branches = rel_variant["properties"]["relations"]["items"]["anyOf"]
    assert len(item_branches) == 4
    supported_by, mirrored_about, ordered, pure = item_branches

    assert supported_by["properties"]["kind"] == {"const": "supported_by"}
    assert supported_by["required"] == ["kind", "a", "b", "overlap"]
    assert supported_by["properties"]["overlap"] == {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0}
    assert "gap_m" in supported_by["properties"]
    assert "plane" not in supported_by["properties"]
    assert "required" not in supported_by["properties"]

    assert mirrored_about["properties"]["kind"] == {"const": "mirrored_about"}
    assert mirrored_about["required"] == ["kind", "a", "b", "plane"]
    assert mirrored_about["properties"]["plane"] == {
        "type": "string",
        "enum": ["+x", "-x", "+y", "-y", "+z", "-z"],
    }
    assert "overlap" not in mirrored_about["properties"]
    assert "gap_m" not in mirrored_about["properties"]

    assert ordered["properties"]["kind"] == {"type": "string", "enum": ["above", "behind"]}
    assert ordered["required"] == ["kind", "a", "b"]
    assert "gap_m" in ordered["properties"]
    assert "overlap" not in ordered["properties"]
    assert "plane" not in ordered["properties"]

    assert pure["properties"]["kind"] == {
        "type": "string",
        "enum": ["inside", "aligned_with", "parallel", "perpendicular"],
    }
    assert pure["required"] == ["kind", "a", "b"]
    assert set(pure["properties"]) == {"kind", "a", "b"}

    for branch in item_branches:
        assert branch["properties"]["a"] == {"type": "string", "enum": expected_ids}
        assert branch["properties"]["b"] == {"type": "string", "enum": expected_ids}
        assert branch["additionalProperties"] is False


def test_relation_validation_enforces_overlap_and_plane_and_prompt_documents_overlap():
    """FIX-24: _Relation names overlap/plane explicitly on failure and prompt states supported_by overlap."""
    from pydantic import ValidationError

    from shapeforge.assembly_planning import _DECISIONS, _Relation

    with pytest.raises(ValidationError, match=r'needs the minimum supported overlap.*"overlap" in \(0, 1\]'):
        _Relation(kind="supported_by", a="head", b="handle")
    assert _Relation(kind="supported_by", a="head", b="handle", overlap=0.5).overlap == 0.5

    with pytest.raises(ValidationError, match=r'mirrored_about needs a reflection plane as "plane"'):
        _Relation(kind="mirrored_about", a="left", b="right")
    assert _Relation(kind="mirrored_about", a="left", b="right", plane="+x").plane == "+x"

    question = _DECISIONS["relations"].question
    assert 'requires "overlap" in (0, 1]' in question


# ─── FIX-27: A1 proportions GBNF bounds & validation vs refusal separation ──


def test_proportions_schema_bounds_shares_and_narrows_non_fixed_children(tmp_path):
    """FIX-27 (run-u8gz77p7): A1 proportions bounds share to (0, 1] and narrows name to non-fixed children."""
    from pydantic import ValidationError

    from shapeforge.assembly import _ID_PATTERN, MAX_INSTANCES
    from shapeforge.assembly_planning import _decision_schema, _Proportion

    request = {
        "group": {"id": "root", "role": "chair", "size_m": (0.5, 0.5, 0.9)},
        "children": [
            {"name": "seat", "role": "seat panel", "kind": "part"},
            {"name": "leg", "role": "support legs", "kind": "part"},
            {"name": "backrest", "role": "slatted backrest", "kind": "group"},
        ],
        "fixed": {"seat": [0.45, 0.45, 0.04]},
    }
    schema = _decision_schema("proportions", request)
    variants = schema["anyOf"]
    assert len(variants) == 2
    prop_variant, refusal = variants
    assert "refusal" in refusal["properties"]
    assert prop_variant["additionalProperties"] is False
    assert prop_variant["required"] == ["proportions"]

    proportions_array = prop_variant["properties"]["proportions"]
    assert proportions_array["type"] == "array"
    assert proportions_array["minItems"] == 2
    assert proportions_array["maxItems"] == 2

    item_spec = proportions_array["items"]
    assert item_spec["additionalProperties"] is False
    assert item_spec["required"] == ["name", "share"]
    assert item_spec["properties"]["name"] == {"type": "string", "enum": ["backrest", "leg"]}
    assert item_spec["properties"]["share"] == {
        "type": "array",
        "minItems": 3,
        "maxItems": 3,
        "items": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
    }

    # Empty / all-fixed fallback keeps the identifier pattern and full array bounds.
    fallback = _decision_schema("proportions", {"children": [{"name": "seat"}], "fixed": {"seat": [0.4, 0.4, 0.04]}})
    fallback_array = fallback["anyOf"][0]["properties"]["proportions"]
    assert fallback_array["minItems"] == 1
    assert fallback_array["maxItems"] == MAX_INSTANCES
    assert fallback_array["items"]["properties"]["name"] == {"type": "string", "pattern": _ID_PATTERN}

    # _Proportion itself enforces (0, 1] strictly and emits the bounds in its own JSON schema.
    assert _Proportion.model_validate({"name": "leg", "share": [1, 0.25, 0.5]}).share == (1.0, 0.25, 0.5)
    for bad_share in ([0.0, 0.5, 0.5], [-0.1, 0.5, 0.5], [1.2, 0.5, 0.5], [True, 0.5, 0.5]):
        with pytest.raises(ValidationError):
            _Proportion.model_validate({"name": "leg", "share": bad_share})
    model_share_items = _Proportion.model_json_schema()["properties"]["share"]["prefixItems"]
    assert all(item["exclusiveMinimum"] == 0.0 and item["maximum"] == 1.0 for item in model_share_items)

    # Live A1 proportions calls send the specialized response_format to the model.
    proportion_formats: list[tuple[dict, dict | None]] = []

    class CapturingProportions(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 proportions:"):
                proportion_formats.append((json.loads(messages[1]["content"]), response_format))
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = CapturingProportions(
        _REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9),
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    assert proportion_formats
    root_req, root_rf = proportion_formats[0]
    assert root_rf is not None
    expected_names = sorted(c["name"] for c in root_req["children"] if c["name"] not in root_req["fixed"])
    root_item = root_rf["json_schema"]["schema"]["anyOf"][0]["properties"]["proportions"]["items"]
    assert root_item["properties"]["name"] == {"type": "string", "enum": expected_names}
    assert root_item["properties"]["share"]["items"] == {
        "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0,
    }


def test_proportions_validation_failure_is_format_error_distinct_from_refusal(tmp_path):
    """FIX-27 (run-u8gz77p7): invalid proportions retry exhaustion reports format_error, not refused/conflict."""
    class OutOfRangeShare(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 proportions:"):
                request = json.loads(messages[1]["content"])
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": child["name"], "share": [1.5, 0.5, 0.5]} for child in request["children"]
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    bad_result = _run(
        tmp_path / "invalid_share",
        OutOfRangeShare(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS),
    )
    assert bad_result.metadata["failed_step"] == "A1 proportions: root"
    assert bad_result.metadata["error"].startswith("invalid proportions:root:")
    bad_repair = bad_result.metadata["assembly_repair"]
    assert bad_repair["failure_kind"] == "format_error"
    assert bad_repair["stop_reason"] == "invalid"
    failed_node = next(
        node for node in bad_repair["rounds"][0]["nodes"] if node["name"] == "A1 proportions: root"
    )
    assert failed_node.get("outcome") is None

    # Unknown child name is also rejected locally and classified as format_error.
    class UnknownChildShare(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 proportions:"):
                request = json.loads(messages[1]["content"])
                entries = [{"name": child["name"], "share": [0.5, 0.5, 0.5]} for child in request["children"]]
                entries.append({"name": "invented_part", "share": [0.2, 0.2, 0.2]})
                return {"choices": [{"message": {"content": json.dumps({"proportions": entries})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    unknown_result = _run(
        tmp_path / "unknown_child",
        UnknownChildShare(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS),
    )
    assert unknown_result.metadata["failed_step"] == "A1 proportions: root"
    assert "unknown children" in unknown_result.metadata["error"]
    assert unknown_result.metadata["assembly_repair"]["failure_kind"] == "format_error"
    assert unknown_result.metadata["assembly_repair"]["stop_reason"] == "invalid"

    # A genuine model refusal (_AssemblyRefusal) still reports refused / requirement_conflict.
    refusal_result = _run(
        tmp_path / "true_refusal",
        Decisions(_REPLY_INTENT, {"refusal": "cannot"}, {"refusal": "still cannot"}),
    )
    assert refusal_result.metadata["failed_step"] == "A1 construction: root"
    refusal_repair = refusal_result.metadata["assembly_repair"]
    assert refusal_repair["failure_kind"] == "requirement_conflict"
    assert refusal_repair["stop_reason"] == "refused"
    refused_node = next(
        node for node in refusal_repair["rounds"][0]["nodes"] if node["name"] == "A1 construction: root"
    )
    assert refused_node["outcome"] == "refused"


# ─── FIX-28: requirement.id placeholder guard, composite roles & completeness ─


def test_requirement_id_placeholder_rejected_before_intent_revision(tmp_path):
    """FIX-28 (run-u8gz77p7): template requirement.id like 'id' is rejected before writing intent."""
    from pydantic import ValidationError

    from shapeforge.assembly_planning import _DECISIONS, _Intent, _Requirement

    # Exact failing record from run-u8gz77p7 and related meta-placeholder ids.
    for bad_id in ("id", "requirement_id", "req_id", "requirement", "placeholder", "name"):
        with pytest.raises(ValidationError, match=r"id .* is a placeholder; use sequential ids like 'r1', 'r2'"):
            _Requirement.model_validate({"id": bad_id, "target": "chair", "material": "wood"})

    # Valid sequential ids continue to validate cleanly.
    valid = _Intent.model_validate({
        "object": "chair",
        "requirements": [
            {"id": "r1", "target": "chair", "source": "explicit", "material": "wood"},
            {"id": "r2", "target": "backrest", "source": "explicit", "shape": "formed from 6 thin vertical sticks"},
            {
                "id": "r3",
                "target": "backrest_stick",
                "source": "explicit",
                "count": 6,
                "shape": "thin",
                "constraint": "form the backrest",
            },
        ],
    })
    assert [req.id for req in valid.requirements] == ["r1", "r2", "r3"]

    # Persistent placeholder id fails A1 intent without persisting an artifact and stays format_error.
    bad_intent = {
        "object": "chair",
        "requirements": [{"id": "id", "target": "chair", "source": "explicit", "material": "wood"}],
    }
    failed = _run(tmp_path / "persistent_bad_id", Decisions(bad_intent, bad_intent))
    assert failed.metadata["failed_step"] == "A1 intent: root"
    assert "placeholder" in failed.metadata["error"]
    assert failed.artifacts == {}
    assert failed.metadata["assembly_repair"]["failure_kind"] == "format_error"
    assert failed.metadata["assembly_repair"]["stop_reason"] == "invalid"

    # Retry with corrected sequential id succeeds on the second attempt.
    fixed_intent = {
        "object": "stand",
        "requirements": [{"id": "r1", "target": "plate", "source": "explicit", "color": _SENTINEL}],
    }
    bad_stand_intent = {
        "object": "stand",
        "requirements": [{"id": "id", "target": "plate", "source": "explicit", "color": _SENTINEL}],
    }
    recovered = _run(
        tmp_path / "recovered_bad_id",
        Decisions(
            bad_stand_intent, fixed_intent, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
            {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9),
        ),
    )
    assert "error" not in recovered.metadata, recovered.metadata.get("error")
    saved_intent = recovered.get_artifact(f"{recovered.session_id}_a1_intent_root")
    assert saved_intent["requirements"][0]["id"] == "r1"

    assert '"r1", "r2"' in _DECISIONS["intent"].question


def test_chair_backrest_composite_role_and_incomplete_construction_repair_flow(tmp_path):
    """FIX-28 (run-u8gz77p7): lost backrest in intent and seatless chair construction are caught and repaired."""
    from shapeforge.assembly_planning import _DECISIONS

    prompt = "Деревянный стул со спинкой из 6 тонких палок"
    lost_backrest_intent = {
        "object": "chair",
        "requirements": [
            {"id": "r1", "target": "chair", "source": "explicit", "material": "wood"},
            {"id": "r2", "target": "stick", "source": "explicit", "count": 6, "shape": "thin"},
        ],
    }
    complete_intent = {
        "object": "chair",
        "requirements": [
            {"id": "r1", "target": "chair", "source": "explicit", "material": "wood"},
            {"id": "r2", "target": "backrest", "source": "explicit", "shape": "made of 6 thin vertical sticks"},
            {
                "id": "r3",
                "target": "backrest_stick",
                "source": "explicit",
                "count": 6,
                "shape": "thin",
                "constraint": "form the backrest",
            },
        ],
    }
    incomplete_construction = {
        "construction": "Four wooden legs joined by six thin horizontal cross struts.",
    }
    complete_construction = {
        "construction": (
            "A chair with a flat seat panel supported by four legs and an upright backrest "
            "rising from the rear of the seat, formed by six thin vertical backrest sticks."
        ),
    }
    chair_root = {
        "children": [
            {"name": "seat", "role": "horizontal seating panel", "kind": "part", "count": 1},
            {"name": "leg", "role": "vertical support leg under the seat", "kind": "part", "count": 4},
            {"name": "backrest", "role": "upright slatted backrest assembly", "kind": "group", "count": 1},
        ],
    }
    backrest_group = {
        "children": [
            {"name": "stick", "role": "thin vertical backrest stick", "kind": "part", "count": 6},
        ],
    }
    chair_size = {"size_m": [0.45, 0.45, 0.90]}
    chair_links = {
        "root": "seat",
        "links": [
            *[{"a": "seat", "b": f"leg_{i}"} for i in range(1, 5)],
            *[{"a": f"backrest_stick_{i}", "b": "seat"} for i in range(1, 7)],
        ],
    }

    check_construction_inputs: list[dict] = []
    intent_repaired = False
    construction_repaired = False

    class ChairRepairModel(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal intent_repaired, construction_repaired
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            self.calls.append((messages, response_format))
            if system.startswith("A1 intent:"):
                if "repair" in payload:
                    intent_repaired = True
                reply = complete_intent if intent_repaired else lost_backrest_intent
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if system.startswith("A1 check_intent:"):
                targets = {item["target"] for item in payload["intent"]["requirements"]}
                if "backrest" not in targets:
                    return {"choices": [{"message": {"content": json.dumps({
                        "finding": "Prompt asks for a backrest of 6 thin sticks, but intent dropped the backrest.",
                        "passed": False,
                        "violated": ["object", "r2"],
                        "discrepancy": "Named composite part 'backrest' and belonging of the 6 sticks to it are lost.",
                    })}}]}
                return {"choices": [{"message": {"content": json.dumps({
                    "finding": "Chair, backrest, and 6 thin backrest sticks are all preserved.",
                    "passed": True,
                    "violated": [],
                })}}]}
            if system.startswith("A1 construction:"):
                if "repair" in payload:
                    construction_repaired = True
                reply = complete_construction if construction_repaired else incomplete_construction
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if system.startswith("A1 check_construction:"):
                check_construction_inputs.append(payload)
                text = payload["construction"].casefold()
                if "seat" not in text or "backrest" not in text:
                    return {"choices": [{"message": {"content": json.dumps({
                        "finding": "Chair construction has only legs and struts, missing both seat and backrest.",
                        "passed": False,
                        "violated": ["construction", "r2", "r3"],
                        "discrepancy": "A functional chair requires a seat and the requested 6-stick backrest.",
                    })}}]}
                return {"choices": [{"message": {"content": json.dumps({
                    "finding": "Chair has a seat, four legs, and a 6-stick backrest.",
                    "passed": True,
                    "violated": [],
                })}}]}
            if system.startswith("A1 children:"):
                reply = (
                    backrest_group
                    if payload["construction"] == "upright slatted backrest assembly"
                    else chair_root
                )
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if system.startswith("A1 envelope:"):
                return {"choices": [{"message": {"content": json.dumps(chair_size)}}]}
            if system.startswith("A1 connections:"):
                return {"choices": [{"message": {"content": json.dumps(chair_links)}}]}
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps(
                    {"designs": ["seat", "leg", "backrest_stick"]},
                )}}]}
            if system.startswith("A1 details:"):
                return {"choices": [{"message": {"content": json.dumps({"detail": []})}}]}
            if system.startswith("A1 interface:"):
                design = payload["design"]
                interfaces = []
                for other in payload["neighbours"]:
                    if design["id"] == "seat":
                        normal = "-z" if other["id"] == "leg" else "+z"
                    elif design["id"] == "leg":
                        normal = "+z"
                    else:
                        normal = "-z"
                    interfaces.append({
                        "node": other["id"], "kind": "free_contact", "normal": normal, "area_fraction": 0.5,
                    })
                return {"choices": [{"message": {"content": json.dumps({"interfaces": interfaces})}}]}
            if system.startswith("A1 contact:"):
                if payload["b"]["design"] == "leg":
                    reply = {"a": {"normal": "-z", "uv": [0.5, 0.5]}, "b": {"normal": "+z", "uv": [0.5, 0.5]}}
                else:
                    reply = {"a": {"normal": "-z", "uv": [0.5, 0.5]}, "b": {"normal": "+z", "uv": [0.5, 0.5]}}
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    orch = Orchestrator(llm_client=ChairRepairModel(), session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run(
        prompt, branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose", "stop_after": "plan"},
    ))
    assert "error" not in result.metadata, result.metadata.get("error")

    repair = result.metadata["assembly_repair"]
    assert repair["replans"] == 2
    assert [r["route"]["source"] for r in repair["rounds"][:2]] == ["check_intent", "check_construction"]
    assert repair["rounds"][0]["route"]["target"] == "intent"
    assert repair["rounds"][1]["route"]["target"] == "construction"
    assert intent_repaired and construction_repaired

    # check_construction received the structural slice with backrest + 6-stick ownership and no wood finish.
    assert check_construction_inputs
    req_by_id = {item["id"]: item for item in check_construction_inputs[0]["intent"]["requirements"]}
    assert req_by_id["r2"]["target"] == "backrest"
    assert req_by_id["r3"] == {
        "id": "r3",
        "target": "backrest_stick",
        "source": "explicit",
        "count": 6,
        "shape": "thin",
        "constraint": "form the backrest",
    }
    assert "material" not in req_by_id["r1"]

    # Accepted plan keeps seat, 4 legs, and 6 backrest sticks.
    plan = _plan(result)
    part_counts = {}
    for inst in plan["instances"]:
        part_counts[inst["part"]] = part_counts.get(inst["part"], 0) + 1
    assert part_counts == {"seat": 1, "leg": 4, "backrest_stick": 6}

    # Prompts explicitly cover composite-part preservation and functional completeness.
    assert "composite part" in _DECISIONS["intent"].question
    assert "composite part" in _DECISIONS["check_intent"].question
    assert "functional completeness" in _DECISIONS["check_construction"].question


def test_interface_uses_bounded_area_fraction_schema_and_derives_exact_tiny_area_m2():
    """A1 interface collects area_fraction in (0, 1] and derives area_m2 without scientific notation."""
    from pydantic import ValidationError

    from shapeforge.assembly_measurements import MeasuredAssemblyClient
    from shapeforge.assembly_planning import (
        _DECISIONS,
        _decision_schema,
        _derive_interface_areas,
        _id,
        _input,
        _Interface,
        _repair,
        _validate,
        decide,
    )
    from shapeforge.types import ExecutionContext

    context = ExecutionContext(session_id="pencilcore", user_prompt="pencil", branch=PipelineBranch.ASSEMBLY)
    context.artifacts[_id("pencilcore", "intent")] = {"object": "pencil", "requirements": []}
    context.artifacts[_id("pencilcore", "inventory")] = {
        "designs": [
            {"id": "part_1", "role": "main vertical structure", "count": 1, "group": ""},
            {"id": "part_2", "role": "single eraser attached to terminal edge", "count": 1, "group": ""},
            {"id": "part_3", "role": "internal longitudinal writing core", "count": 1, "group": ""},
        ],
        "instances": [
            {"id": "part_1", "part": "part_1"},
            {"id": "part_2", "part": "part_2"},
            {"id": "part_3", "part": "part_3"},
        ],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    context.artifacts[_id("pencilcore", "dimensions", "part_3")] = {"size_m": [0.007, 0.001, 0.18]}
    context.metadata["assembly_planning"] = {"attempts": 0, "retries": 0, "validation_errors": []}
    step_id = _id("pencilcore", "interface", "part_3")
    context.metadata["decision_traces"] = {step_id: {"attempts": 0, "retries": 0, "validation_errors": []}}

    request = _input({"node": "interface", "scope_id": "part_3"}, context)
    assert "face_areas_m2" not in request
    assert "area_fraction" in _DECISIONS["interface"].question
    assert "face_areas_m2" not in _DECISIONS["interface"].question

    # Narrowed JSON schema bounds node to known neighbours and area_fraction to (0, 1].
    schema = _decision_schema("interface", request)
    iface_branch = schema["anyOf"][0]
    ifaces_prop = iface_branch["properties"]["interfaces"]
    assert ifaces_prop["maxItems"] == 2
    item_props = ifaces_prop["items"]["properties"]
    assert item_props["node"] == {"type": "string", "enum": ["part_1", "part_2"]}
    assert item_props["area_fraction"] == {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0}
    assert "area_m2" not in item_props

    # Empty-neighbour schema clamps maxItems to 0.
    empty_schema = _decision_schema(
        "interface", {"design": {"id": "solo", "size_m": [0.1, 0.1, 0.1]}, "neighbours": []},
    )
    assert empty_schema["anyOf"][0]["properties"]["interfaces"]["maxItems"] == 0

    # Strict Pydantic validation accepts integer 1 and plain decimals, rejects <= 0, > 1, bool, and old area_m2.
    assert _Interface.model_validate(
        {"node": "part_1", "kind": "fastening", "normal": "+z", "area_fraction": 1}
    ).area_fraction == 1.0
    for bad in (
        {"node": "part_1", "kind": "fastening", "normal": "+z", "area_fraction": 0},
        {"node": "part_1", "kind": "fastening", "normal": "+z", "area_fraction": -0.2},
        {"node": "part_1", "kind": "fastening", "normal": "+z", "area_fraction": 1.05},
        {"node": "part_1", "kind": "fastening", "normal": "+z", "area_fraction": True},
        {"node": "part_1", "kind": "fastening", "normal": "+z", "area_m2": 0.0001},
    ):
        with pytest.raises(ValidationError):
            _Interface.model_validate(bad)

    # Full decide() on tiny pencil-core faces (7e-06 m² and 0.00018 m²) derives bounded area_m2 deterministically.
    class TinyCoreModel(LLMClient):
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            assert response_format is not None
            assert response_format["json_schema"]["schema"] == schema
            return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                {"node": "part_1", "kind": "fastening", "normal": "+z", "freedom": [], "area_fraction": 0.5},
                {"node": "part_2", "kind": "bearing", "normal": "-x", "freedom": [], "area_fraction": 0.5},
            ]})}}]}

    result = asyncio.run(decide(
        MeasuredAssemblyClient(TinyCoreModel()),
        {"node": "interface", "scope_id": "part_3", "input": request},
        context,
    ))
    by_node = {item["node"]: item for item in result["interfaces"]}
    assert by_node["part_1"]["area_fraction"] == 0.5
    assert by_node["part_1"]["area_m2"] == pytest.approx(3.5e-06)
    assert 0.0 < by_node["part_1"]["area_m2"] <= 0.007 * 0.001
    assert by_node["part_2"]["area_fraction"] == 0.5
    assert by_node["part_2"]["area_m2"] == pytest.approx(9e-05)
    assert 0.0 < by_node["part_2"]["area_m2"] <= 0.001 * 0.18

    # Full-face fraction 1.0 never exceeds exact IEEE 754 face product even when product has float noise (0.001 * 0.18).
    full_face = _derive_interface_areas(
        {"interfaces": [{"node": "part_2", "kind": "bearing", "normal": "-x", "area_fraction": 1.0}]},
        [0.007, 0.001, 0.18],
    )
    assert 0.0 < full_face["interfaces"][0]["area_m2"] <= 0.001 * 0.18

    # Derived area_m2 is stripped when projecting back into shape_class or interface repair packets.
    context.artifacts[step_id] = result
    shape_req = _input({"node": "shape_class", "scope_id": "part_3"}, context)
    assert all("area_m2" not in item and "area_fraction" in item for item in shape_req["contacts"])

    context.variables["_assembly_cache"] = {
        "round": 1,
        "decisions": {step_id: result},
        "conflict": {
            "source": "interface",
            "scope_id": "part_3",
            "instances": ["part_3", "part_1"],
            "diagnostic": "part_3: no interface with part_1 was decided",
            "expected": {"neighbour": "part_1"},
        },
    }
    repair_pkt = _repair({"node": "interface", "scope_id": "part_3"}, request, context)
    assert repair_pkt is not None
    assert all("area_m2" not in item and "area_fraction" in item for item in repair_pkt["previous"]["interfaces"])

    # Interface repair for a missing neighbour still enforces that neighbour locally before replanning.
    repair_req = {**request, "repair": {"expected": {"neighbour": "part_2"}}}
    with pytest.raises(ValueError, match="part_2"):
        _validate("interface", {
            "interfaces": [
                {"node": "part_1", "kind": "fastening", "normal": "+z", "freedom": [], "area_fraction": 0.5},
            ],
        }, repair_req)


def test_validation_retry_shifts_seed_and_avoids_full_rejected_parroting(tmp_path):
    """Validation retries shift the LLM seed deterministically and avoid echoing full rejected payloads."""
    from shapeforge.llm_clients import _SEED_OFFSET

    interface_attempts: list[tuple[int, dict]] = []
    proportions_attempts: list[tuple[int, dict]] = []

    class RetrySpy(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            seed_offset = _SEED_OFFSET.get()
            if system.startswith("A1 proportions:") and payload["group"]["id"] == "root":
                proportions_attempts.append((seed_offset, payload))
                if len(proportions_attempts) == 1:
                    # First attempt: frame valid, plate has invalid share <= 0.
                    return {"choices": [{"message": {"content": json.dumps({"proportions": [
                        {"name": "frame", "share": [0.5, 0.5, 0.8]},
                        {"name": "plate", "share": [0.5, 0.5, -0.05]},
                    ]})}}]}
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "frame", "share": [0.5, 0.5, 0.8]},
                    {"name": "plate", "share": [0.5, 0.5, 0.2]},
                ]})}}]}
            if system.startswith("A1 interface:") and payload["design"]["id"] == "plate":
                interface_attempts.append((seed_offset, payload))
                assert "face_areas_m2" not in payload
                if len(interface_attempts) == 1:
                    # Name a non-neighbour design to trigger custom _validate retry.
                    return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                        {"node": "ghost_part", "kind": "free_contact", "normal": "-z", "area_fraction": 0.5},
                    ]})}}]}
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": "frame_post", "kind": "free_contact", "normal": "-z", "area_fraction": 0.5},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = RetrySpy(
        _REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
        {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9),
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")

    # Proportions Pydantic retry shifted seed (0 -> 1) and included ONLY the failing element, not frame.
    assert [offset for offset, _ in proportions_attempts] == [0, 1]
    prop_repair = proportions_attempts[1][1]["repair"]
    assert prop_repair["rejected"] == {"proportions": [{"name": "plate", "share": [0.5, 0.5, -0.05]}]}

    # Interface custom _validate retry shifted seed (0 -> 1) and omitted the full verbatim rejected payload.
    assert [offset for offset, _ in interface_attempts] == [0, 1]
    iface_repair = interface_attempts[1][1]["repair"]
    assert "ghost_part" in iface_repair["violation"]
    assert "rejected" not in iface_repair


def test_relations_input_includes_accepted_contact_and_rejects_vertical_contradiction():
    """Step 1: relations receives accepted contact normals and rejects self-contradictory vertical claims."""
    from shapeforge.assembly_planning import _id, _input, _validate
    from shapeforge.types import ExecutionContext

    context = ExecutionContext(session_id="relcnt", user_prompt="chair", branch=PipelineBranch.ASSEMBLY)
    context.artifacts[_id("relcnt", "construction")] = {"construction": "Seat with backrest on top."}
    context.artifacts[_id("relcnt", "inventory")] = {
        "designs": [
            {"id": "seat", "role": "horizontal seat", "count": 1, "group": ""},
            {"id": "backrest", "role": "upright backrest", "count": 1, "group": ""},
        ],
        "instances": [
            {"id": "seat", "part": "seat"},
            {"id": "backrest", "part": "backrest"},
        ],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    context.artifacts[_id("relcnt", "connections")] = {
        "root": "seat",
        "links": [{"a": "seat", "b": "backrest"}],
        "axis_relations": [],
    }
    context.artifacts[_id("relcnt", "dimensions", "seat")] = {"size_m": [0.45, 0.45, 0.06]}
    context.artifacts[_id("relcnt", "dimensions", "backrest")] = {"size_m": [0.45, 0.05, 0.45]}
    context.artifacts[_id("relcnt", "contact", "link_0")] = {
        "a": {"normal": "+z", "uv": [0.5, 0.9]},
        "b": {"normal": "-z", "uv": [0.5, 0.5]},
    }

    req = _input({"node": "relations", "scope_id": "link_0", "index": 0}, context)
    assert req["contact"] == {
        "a": {"instance": "seat", "normal": "+z", "uv": [0.5, 0.9]},
        "b": {"instance": "backrest", "normal": "-z", "uv": [0.5, 0.5]},
    }

    # Contradictory vertical claims in the same reply are rejected locally.
    with pytest.raises(ValueError, match="contradictory vertical relations"):
        _validate("relations", {
            "relations": [
                {"kind": "supported_by", "a": "seat", "b": "backrest", "overlap": 0.02},
                {"kind": "above", "a": "backrest", "b": "seat"},
            ],
        }, req)

    # A single non-contradictory supported_by still passes _validate so compile_plan can catch inverted contacts.
    _validate("relations", {
        "relations": [{"kind": "supported_by", "a": "seat", "b": "backrest", "overlap": 0.02}],
    }, req)


def test_per_node_thinking_disables_on_fast_nodes_and_escalates_on_retry(tmp_path):
    """Step 2: mechanical A1 nodes run with thinking=False and auto-escalate to thinking=True on retry."""
    from shapeforge.llm_clients import _THINKING

    observed: list[tuple[str, bool | None]] = []
    retried_contact = False

    class ThinkingSpy(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal retried_contact
            system = messages[0]["content"]
            node = system.split(":", 1)[0].removeprefix("A1 ").strip()
            observed.append((node, _THINKING.get()))
            if node == "contact" and not retried_contact:
                retried_contact = True
                # Out-of-range uv forces a retry, which must escalate thinking from False to True.
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "-z", "uv": [0.5, 5.0]},
                    "b": {"normal": "+z", "uv": [0.5, 0.5]},
                })}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    two_group_intent = {
        "object": "stand",
        "requirements": [{"id": "r1", "target": "stand", "source": "explicit", "material": "wood"}],
    }
    two_group_construction = {"construction": "A plate resting on a left post and a right post."}
    two_group_children = {
        "children": [
            {"name": "plate", "role": "top plate", "kind": "part", "count": 1},
            {"name": "left_post", "role": "left post", "kind": "part", "count": 1},
            {"name": "right_post", "role": "right post", "kind": "part", "count": 1},
        ],
    }
    two_group_links = {
        "root": "plate",
        "links": [
            {"a": "plate", "b": "left_post"},
            {"a": "plate", "b": "right_post"},
        ],
        "axis_relations": [],
    }
    provider = ThinkingSpy(
        two_group_intent, two_group_construction, two_group_children,
        {"designs": ["plate", "left_post", "right_post"]}, _SIZE, two_group_links,
    )
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")

    first_by_node: dict[str, bool | None] = {}
    for node, flag in observed:
        first_by_node.setdefault(node, flag)

    for slow_node in ("intent", "check_intent", "construction", "check_construction",
                      "children", "check_children", "connections", "envelope"):
        assert first_by_node[slow_node] is True, f"{slow_node} should keep thinking=True"
    for fast_node in ("proportions", "interface", "shape_class", "shape_method", "contact", "relations"):
        assert first_by_node[fast_node] is False, f"{fast_node} should start with thinking=False"

    contact_flags = [flag for node, flag in observed if node == "contact"]
    # First contact call ran with thinking=False, its retry escalated to True, second link returned to False.
    assert contact_flags[:3] == [False, True, False]


def test_grouped_copy_links_reduce_calls_distribute_uvs_and_preserve_named_copies(tmp_path):
    """Step 3: repeated anonymous copies collapse to 1 contact + 1 relations per pair with distinct UVs."""
    from shapeforge.assembly_planning import _distribute_copy_uvs, _link_groups

    # Named copies (e.g. opposite side pads) stay ungrouped; anonymous copies group by (host, copy_design).
    named_inventory = {
        "instances": [
            {"id": "body", "part": "body"},
            {"id": "left-pad", "part": "pad"},
            {"id": "right-pad", "part": "pad"},
        ],
    }
    named_groups = _link_groups(
        [{"a": "left-pad", "b": "body"}, {"a": "right-pad", "b": "body"}],
        named_inventory,
    )
    assert len(named_groups) == 2 and all(len(g.indices) == 1 for g in named_groups)

    # Auto layout picks corners for 4 legs, row_u for rear-edge sticks, and row_v for stacked drawers.
    leg_uvs = _distribute_copy_uvs((0.5, 0.5), 4, [0.45, 0.68, 0.12], "-z", [0.15, 0.24, 0.48], "+z")
    assert len(set(leg_uvs)) == 4
    assert all(0.08 <= u <= 0.92 and 0.08 <= v <= 0.92 for u, v in leg_uvs)

    stick_uvs = _distribute_copy_uvs((0.5, 0.88), 6, [0.45, 0.45, 0.06], "+z", [0.03, 0.03, 0.45], "-z")
    assert len(stick_uvs) == 6
    assert all(v == 0.88 for _, v in stick_uvs)
    assert [u for u, _ in stick_uvs] == sorted(u for u, _ in stick_uvs)
    assert len({u for u, _ in stick_uvs}) == 6

    drawer_uvs = _distribute_copy_uvs((0.5, 0.5), 3, [0.90, 0.50, 0.85], "-y", [0.81, 0.45, 0.21], "+y")
    assert all(u == 0.5 for u, _ in drawer_uvs)
    assert [v for _, v in drawer_uvs] == sorted(v for _, v in drawer_uvs)
    assert len({v for _, v in drawer_uvs}) == 3

    # Full chair with 11 links (4 legs + 1 backrest + 6 sticks) collapses to 3 contact + 3 relations calls.
    chair_intent = {
        "object": "chair",
        "requirements": [{"id": "r1", "target": "chair", "source": "explicit", "material": "wood"}],
    }
    chair_construction = {"construction": "Seat on 4 legs with a backrest holding 6 thin vertical sticks."}
    chair_children = {
        "children": [
            {"name": "seat", "role": "horizontal seat", "kind": "part", "count": 1},
            {"name": "leg", "role": "vertical support leg", "kind": "part", "count": 4},
            {"name": "backrest", "role": "upright backrest rail", "kind": "part", "count": 1},
            {"name": "stick", "role": "thin backrest stick", "kind": "part", "count": 6},
        ],
    }
    chair_links = {
        "root": "seat",
        "links": [
            *[{"a": "seat", "b": f"leg_{i}"} for i in range(1, 5)],
            {"a": "seat", "b": "backrest"},
            *[{"a": "backrest", "b": f"stick_{i}"} for i in range(1, 7)],
        ],
        "axis_relations": [],
    }
    contact_calls: list[tuple[dict, dict | None]] = []
    relations_calls: list[dict] = []

    class ChairGroupedModel(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps(
                    {"designs": ["seat", "leg", "backrest", "stick"]},
                )}}]}
            if system.startswith("A1 envelope:"):
                return {"choices": [{"message": {"content": json.dumps({"size_m": [0.5, 0.5, 0.9]})}}]}
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "seat", "share": [0.9, 0.9, 0.08]},
                    {"name": "leg", "share": [0.12, 0.12, 0.45]},
                    {"name": "backrest", "share": [0.9, 0.12, 0.45]},
                    {"name": "stick", "share": [0.06, 0.06, 0.4]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                did = payload["design"]["id"]
                interfaces = []
                for nbr in payload["neighbours"]:
                    nid = nbr["id"]
                    if did == "seat":
                        normal = "-z" if nid == "leg" else "+y"
                    elif did == "leg":
                        normal = "+z"
                    elif did == "backrest":
                        normal = "-y" if nid == "seat" else "+y"
                    else:
                        normal = "-y"
                    interfaces.append({"node": nid, "kind": "fastening", "normal": normal, "area_fraction": 0.5})
                return {"choices": [{"message": {"content": json.dumps({"interfaces": interfaces})}}]}
            if system.startswith("A1 contact:"):
                contact_calls.append((payload, response_format))
                a_norm = payload["a"]["allowed_normals"][0]
                b_norm = payload["b"]["allowed_normals"][0]
                reply: dict = {"a": {"normal": a_norm, "uv": [0.5, 0.5]}, "b": {"normal": b_norm, "uv": [0.5, 0.5]}}
                if payload.get("copies"):
                    reply["layout"] = "corners" if len(payload["copies"]) == 4 else "row_u"
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if system.startswith("A1 relations:"):
                relations_calls.append(payload)
                a_inst = payload["joint"][0]["instance"]
                b_inst = payload["joint"][1]["instance"]
                if payload["contact"]["a"]["normal"] == "-z":
                    return {"choices": [{"message": {"content": json.dumps({"relations": [
                        {"kind": "supported_by", "a": a_inst, "b": b_inst, "overlap": 0.01},
                    ]})}}]}
                # Lateral +y attachments truthfully return empty relations.
                return {"choices": [{"message": {"content": json.dumps({"relations": []})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = ChairGroupedModel(chair_intent, chair_construction, chair_children, chair_links)
    result = _run(tmp_path, provider)
    assert "error" not in result.metadata, result.metadata.get("error")
    assert len(contact_calls) == 3
    assert len(relations_calls) == 3

    # Grouped contacts include copies + required layout; single link omits both.
    single_call = next((req, rf) for req, rf in contact_calls if req["b"]["design"] == "backrest")
    assert "copies" not in single_call[0]
    assert single_call[1] is not None and "layout" not in single_call[1]["json_schema"]["schema"]["properties"]

    # Compiled plan expands all 11 joints with 4 distinct leg positions and 6 distinct stick positions.
    plan = _plan(result)
    assert len(plan["joints"]) == 11
    anchors_by_part = {p["id"]: {a["id"]: a for a in p["anchors"]} for p in plan["parts"]}
    leg_positions = {
        tuple(anchors_by_part["seat"][j["parent"]["anchor"]]["position"])
        for j in plan["joints"] if j["child"]["instance"].startswith("leg_")
    }
    stick_positions = {
        tuple(anchors_by_part["backrest"][j["parent"]["anchor"]]["position"])
        for j in plan["joints"] if j["child"]["instance"].startswith("stick_")
    }
    assert len(leg_positions) == 4
    assert len(stick_positions) == 6


def test_lateral_supported_by_rejected_narrow_relations_repair_and_no_mechanical_refusal(tmp_path):
    """Items 2 & 3: lateral supported_by rejection, empty relations, narrowed repair, no mechanical refusal."""
    from shapeforge.assembly_planning import _DECISIONS, _decision_schema, _Relations, _validate

    # Item 3: mechanical nodes have allow_refusal=False and no refusal branch in JSON schema.
    for mech in ("contact", "relations", "shape_class", "shape_method"):
        assert _DECISIONS[mech].allow_refusal is False
        req: dict = (
            {"joint": [{"instance": "a"}, {"instance": "b"}]} if mech == "relations"
            else {"a": {"instance": "a"}, "b": {"instance": "b"}} if mech == "contact"
            else {}
        )
        schema = _decision_schema(mech, req)
        assert "anyOf" not in schema
        assert "refusal" not in json.dumps(schema)

    # Empty relations list is valid both in Pydantic and in JSON schema.
    assert _Relations.model_validate({"relations": []}).relations == []
    assert _decision_schema("relations", {"joint": [{"instance": "seat"}, {"instance": "backrest"}]})[
        "properties"
    ]["relations"]["minItems"] == 0

    # Lateral contact (+y) rejects supported_by locally, while accepting empty relations.
    lateral_req = {
        "joint": [{"instance": "seat"}, {"instance": "backrest"}],
        "contact": {
            "a": {"instance": "seat", "normal": "+y", "uv": [0.5, 0.5]},
            "b": {"instance": "backrest", "normal": "-z", "uv": [0.5, 0.5]},
        },
    }
    with pytest.raises(ValueError, match="cannot hold on lateral contact face \\+y"):
        _validate("relations", {
            "relations": [{"kind": "supported_by", "a": "seat", "b": "backrest", "overlap": 0.02}],
        }, lateral_req)
    _validate("relations", {"relations": []}, lateral_req)

    # Item 2: preserve_normals in interface repair rejects flipping an unaffected neighbour.
    iface_req = {
        "design": {"id": "seat", "size_m": [0.45, 0.45, 0.06]},
        "neighbours": [{"id": "leg", "role": "leg"}, {"id": "backrest", "role": "backrest"}],
        "repair": {"preserve_normals": {"leg": ["-z"]}},
    }
    with pytest.raises(ValueError, match="keep unaffected neighbour 'leg' on normal\\(s\\) -z unchanged"):
        _validate("interface", {
            "interfaces": [
                {"node": "leg", "kind": "fastening", "normal": "+z", "area_fraction": 0.5},
                {"node": "backrest", "kind": "fastening", "normal": "+z", "area_fraction": 0.5},
            ],
        }, iface_req)

    # End-to-end narrowed repair: seat<->leg_1..4 passes R1, seat<->backrest has inverted +z/-z -> R2 keeps legs cached.
    intent = {
        "object": "chair",
        "requirements": [{"id": "r1", "target": "chair", "source": "explicit", "material": "wood"}],
    }
    construction = {"construction": "Seat supported by 4 legs with a backrest rising on top of the seat."}
    children = {
        "children": [
            {"name": "seat", "role": "horizontal seat", "kind": "part", "count": 1},
            {"name": "leg", "role": "vertical leg", "kind": "part", "count": 4},
            {"name": "backrest", "role": "upright backrest", "kind": "part", "count": 1},
        ],
    }
    links = {
        "root": "seat",
        "links": [
            *[{"a": "seat", "b": f"leg_{i}"} for i in range(1, 5)],
            {"a": "seat", "b": "backrest"},
        ],
        "axis_relations": [],
    }
    contact_targets: list[tuple[str, bool]] = []
    seat_interface_repairs: list[dict] = []
    mechanical_prompts: list[str] = []

    class NarrowRepairChair(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith(("A1 contact:", "A1 relations:", "A1 shape_class:", "A1 shape_method:")):
                mechanical_prompts.append(system)
            if system.startswith("A1 binding:"):
                return {"choices": [{"message": {"content": json.dumps({"designs": ["seat", "leg", "backrest"]})}}]}
            if system.startswith("A1 envelope:"):
                return {"choices": [{"message": {"content": json.dumps({"size_m": [0.5, 0.5, 0.9]})}}]}
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "seat", "share": [0.9, 0.9, 0.08]},
                    {"name": "leg", "share": [0.12, 0.12, 0.45]},
                    {"name": "backrest", "share": [0.9, 0.12, 0.45]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                did = payload["design"]["id"]
                in_repair = "repair" in payload
                if did == "seat" and in_repair:
                    seat_interface_repairs.append(payload["repair"])
                interfaces = []
                for nbr in payload["neighbours"]:
                    nid = nbr["id"]
                    if did == "seat":
                        # R1 puts backrest on -z (inverted), R2 flips only backrest to +z while keeping leg on -z.
                        normal = "-z" if nid == "leg" else ("+z" if in_repair else "-z")
                    elif did == "leg":
                        normal = "+z"
                    else:
                        normal = "-z" if in_repair else "+z"
                    interfaces.append({"node": nid, "kind": "fastening", "normal": normal, "area_fraction": 0.5})
                return {"choices": [{"message": {"content": json.dumps({"interfaces": interfaces})}}]}
            if system.startswith("A1 contact:"):
                contact_targets.append((payload["b"]["design"], "repair" in payload))
                a_norm = payload["a"]["allowed_normals"][0]
                b_norm = payload["b"]["allowed_normals"][0]
                reply: dict = {"a": {"normal": a_norm, "uv": [0.5, 0.5]}, "b": {"normal": b_norm, "uv": [0.5, 0.5]}}
                if payload.get("copies"):
                    reply["layout"] = "corners"
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if system.startswith("A1 relations:"):
                a_inst = payload["joint"][0]["instance"]
                b_inst = payload["joint"][1]["instance"]
                if b_inst.startswith("leg_"):
                    rel = {"kind": "supported_by", "a": a_inst, "b": b_inst, "overlap": 0.01}
                else:
                    rel = {"kind": "supported_by", "a": b_inst, "b": a_inst, "overlap": 0.5}
                return {"choices": [{"message": {"content": json.dumps({"relations": [rel]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    result = _run(tmp_path / "narrow", NarrowRepairChair(intent, construction, children, links))
    assert "error" not in result.metadata, result.metadata.get("error")
    assert result.metadata["assembly_repair"]["replans"] == 1
    # Legs were decided once in R1 and NEVER reopened in R2; only backrest was repaired.
    assert contact_targets == [("leg", False), ("backrest", False), ("backrest", True)]
    assert seat_interface_repairs and seat_interface_repairs[0]["preserve_normals"] == {"leg": ["-z"]}
    # Mechanical prompts never invite {"refusal":"reason"}.
    assert mechanical_prompts and all('"refusal"' not in prompt for prompt in mechanical_prompts)

    # Overlap-only failure skips interface reopening and accepts fixing relations without moving geometry.
    iface_calls_in_repair = 0

    class OverlapOnlyModel(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal iface_calls_in_repair
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 interface:") and "repair" in payload:
                iface_calls_in_repair += 1
            if system.startswith("A1 relations:"):
                a_inst = payload["joint"][0]["instance"]
                b_inst = payload["joint"][1]["instance"]
                # R1 claims impossible overlap 0.99 for thin legs under seat; R2 lowers to 0.02.
                overlap = 0.02 if "repair" in payload else 0.99
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "supported_by", "a": a_inst, "b": b_inst, "overlap": overlap},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    overlap_res = _run(
        tmp_path / "overlap",
        OverlapOnlyModel(
            _REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS,
            {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]},
        ),
    )
    assert "error" not in overlap_res.metadata, overlap_res.metadata.get("error")
    assert overlap_res.metadata["assembly_repair"]["replans"] == 1
    assert iface_calls_in_repair == 0


def test_fast_nodes_stay_non_thinking_on_repair_round_first_attempt_and_escalate_on_retry(tmp_path):
    """FIX-29: repair-round attempt 0 keeps thinking=False on contact/relations while changing seed_offset."""
    from shapeforge.llm_clients import _SEED_OFFSET, _THINKING

    observed: list[tuple[str, bool, bool | None, int]] = []
    failed_r2_contact = False

    class RepairThinkingSpy(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal failed_r2_contact
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            node = system.split(":", 1)[0].removeprefix("A1 ").strip()
            in_repair = "repair" in payload
            observed.append((node, in_repair, _THINKING.get(), _SEED_OFFSET.get()))

            if node == "interface":
                did = payload["design"]["id"]
                nbr = payload["neighbours"][0]["id"]
                # R1: both point "-z" -> inverted contact triggers R2 repair on interface + contact + relations.
                if did == "plate":
                    normal = "-z" if in_repair else "+z"
                else:
                    normal = "+z" if in_repair else "-z"
                return {"choices": [{"message": {"content": json.dumps({
                    "interfaces": [{"node": nbr, "kind": "fastening", "normal": normal, "area_fraction": 0.5}],
                })}}]}
            if node == "contact":
                if in_repair and not failed_r2_contact:
                    failed_r2_contact = True
                    # Force an in-node retry inside round 2: attempt 0 must be fast, attempt 1 must escalate.
                    return {"choices": [{"message": {"content": json.dumps({
                        "a": {"normal": "-z", "uv": [0.5, 2.5]},
                        "b": {"normal": "+z", "uv": [0.5, 0.5]},
                    })}}]}
                a_norm = payload["a"]["allowed_normals"][0]
                b_norm = payload["b"]["allowed_normals"][0]
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": a_norm, "uv": [0.5, 0.5]},
                    "b": {"normal": b_norm, "uv": [0.5, 0.5]},
                })}}]}
            if node == "relations":
                a_inst = payload["joint"][0]["instance"]
                b_inst = payload["joint"][1]["instance"]
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "supported_by", "a": a_inst, "b": b_inst, "overlap": 0.02},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    intent = {
        "object": "hammer",
        "requirements": [{"id": "r1", "target": "hammer", "source": "explicit", "material": "wood"}],
    }
    construction = {"construction": "A heavy head mounted centered on top of a vertical handle."}
    children = {
        "children": [
            {"name": "plate", "role": "heavy head", "kind": "part", "count": 1},
            {"name": "post", "role": "vertical handle", "kind": "part", "count": 1},
        ],
    }
    links = {"root": "plate", "links": [{"a": "plate", "b": "post"}], "axis_relations": []}
    result = _run(
        tmp_path / "repair_thinking",
        RepairThinkingSpy(
            intent, construction, children, {"designs": ["plate", "post"]},
            {"size_m": [0.04, 0.12, 0.35]}, links,
            {"size_m": [0.025, 0.025, 0.29]}, {"size_m": [0.04, 0.12, 0.06]},
        ),
    )
    assert "error" not in result.metadata, result.metadata.get("error")
    assert result.metadata["assembly_repair"]["replans"] == 1

    contact_calls = [(in_rep, think, seed) for node, in_rep, think, seed in observed if node == "contact"]
    # R1 attempt 0: fast (False, seed=0)
    # R2 repair attempt 0: stays fast (False, seed=1) — NOT escalated on repair-round entry!
    # R2 repair attempt 1 (after out-of-range uv): escalates to thinking (True, seed=2).
    assert contact_calls == [(False, False, 0), (True, False, 1), (True, True, 2)]

    relation_calls = [(in_rep, think, seed) for node, in_rep, think, seed in observed if node == "relations"]
    # Both R1 and R2 attempt 0 stay non-thinking (False).
    assert relation_calls == [(False, False, 0), (True, False, 1)]


def test_fix29_contact_and_scale_prompts_avoid_offset_leak_and_guide_proportions():
    """FIX-29: contact removes [0.5, 0.88] literal; envelope/proportions/shape_class cover real scale & round shafts."""
    from shapeforge.assembly_planning import _DECISIONS

    contact_q = _DECISIONS["contact"].question
    assert "0.88" not in contact_q
    assert "[0.5, 0.5]" in contact_q
    assert "single link" in contact_q

    envelope_q = _DECISIONS["envelope"].question
    assert "hand-held" in envelope_q and "TIGHT" in envelope_q

    proportions_q = _DECISIONS["proportions"].question
    assert "sx * X == sy * Y" in proportions_q

    shape_class_q = _DECISIONS["shape_class"].question
    assert '"revolved"' in shape_class_q and "handles" in shape_class_q


def test_fix32_compile_plan_reconciles_unstated_envelope_and_preserves_explicit_or_overflow() -> None:
    """FIX-32: unstated loose envelope tightens to posed bounds; explicit dimensions and overflows stay untouched."""
    from shapeforge.assembly import AssemblyPlan
    from shapeforge.assembly_planning import _id, compile_plan
    from shapeforge.composition import JointPlacement, compose
    from shapeforge.types import ExecutionContext

    def _context(
        session_id: str,
        *,
        envelope: list[float],
        explicit_dims: list[dict[str, object]] | None = None,
        axis_relations: list[dict[str, object]] | None = None,
        head_size: list[float] | None = None,
        handle_size: list[float] | None = None,
    ) -> ExecutionContext:
        ctx = ExecutionContext(session_id=session_id, user_prompt="hammer", branch=PipelineBranch.ASSEMBLY)
        ctx.metadata["assembly_planning"] = {"validation_errors": []}
        ctx.artifacts[_id(session_id, "intent")] = {
            "object": "hammer",
            "requirements": explicit_dims or [],
            "forbidden": [],
            "conflicts": [],
        }
        ctx.artifacts[_id(session_id, "inventory")] = {
            "designs": [
                {"id": "head_body", "role": "solid upper body", "count": 1, "group": ""},
                {"id": "vertical_handle", "role": "long vertical grip", "count": 1, "group": ""},
            ],
            "instances": [
                {"id": "head_body", "part": "head_body"},
                {"id": "vertical_handle", "part": "vertical_handle"},
            ],
            "groups": [{"id": "", "parent": "", "role": ""}],
        }
        ctx.artifacts[_id(session_id, "envelope")] = {"size_m": envelope}
        ctx.artifacts[_id(session_id, "dimensions", "head_body")] = {"size_m": head_size or [0.06, 0.24, 0.16]}
        ctx.artifacts[_id(session_id, "dimensions", "vertical_handle")] = {
            "size_m": handle_size or [0.0225, 0.09, 0.48],
        }
        ctx.artifacts[_id(session_id, "connections")] = {
            "root": "head_body",
            "links": [{"a": "head_body", "b": "vertical_handle"}],
            "axis_relations": axis_relations or [],
        }
        ctx.artifacts[_id(session_id, "contact", "link_0")] = {
            "a": {"normal": "-z", "uv": [0.5, 0.5]},
            "b": {"normal": "+z", "uv": [0.5, 0.5]},
        }
        ctx.artifacts[_id(session_id, "relations", "link_0")] = {"relations": []}
        return ctx

    # 1) Unstated envelope (run-gek4txha case): [0.15, 0.30, 0.80] tightens to actual [0.06, 0.24, 0.64] -> 0 warnings.
    unstated = _context("s_unstated", envelope=[0.15, 0.30, 0.80])
    compiled = compile_plan(unstated)["assembly_plan"]
    assert compiled["size_m"] == pytest.approx([0.06, 0.24, 0.64])
    assert unstated.metadata["assembly_planning"]["reconciled_envelope"] == {
        "initial_m": [0.15, 0.3, 0.8],
        "reconciled_m": [0.06, 0.24, 0.64],
    }
    plan_obj = AssemblyPlan.model_validate(compiled)
    box_faces = [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    geoms = {
        p.id: {
            "vertices_m": [
                [0, 0, 0], [p.size_m[0], 0, 0], [p.size_m[0], p.size_m[1], 0], [0, p.size_m[1], 0],
                [0, 0, p.size_m[2]], [p.size_m[0], 0, p.size_m[2]],
                [p.size_m[0], p.size_m[1], p.size_m[2]], [0, p.size_m[1], p.size_m[2]],
            ],
            "faces": box_faces,
        }
        for p in plan_obj.parts
    }
    comp = compose(plan_obj, (JointPlacement("vertical_handle", 0.0),), geoms)
    assert comp.warnings == ()

    # 2) Explicit overall object dimensions: must NOT shrink plan.size_m away from user target.
    explicit = _context(
        "s_explicit",
        envelope=[0.15, 0.30, 0.80],
        explicit_dims=[{"id": "r1", "target": "hammer", "source": "explicit", "dimensions": "0.15x0.30x0.80m"}],
    )
    compiled_explicit = compile_plan(explicit)["assembly_plan"]
    assert compiled_explicit["size_m"] == pytest.approx([0.15, 0.30, 0.80])
    assert "reconciled_envelope" not in explicit.metadata["assembly_planning"]

    # 3) Overflow on Z (0.64 > 0.40): must NEVER expand Z upward, so Blockout still detects overflow.
    overflow = _context("s_overflow", envelope=[0.15, 0.30, 0.40])
    compiled_overflow = compile_plan(overflow)["assembly_plan"]
    assert compiled_overflow["size_m"] == pytest.approx([0.06, 0.24, 0.40])

    # 4) Perpendicular axis_relation requiring 90° roll: uses suggested roll bounds instead of shrinking to zero-roll.
    rotated = _context(
        "s_rotated",
        envelope=[0.30, 0.30, 0.20],
        head_size=[0.24, 0.06, 0.08],
        handle_size=[0.20, 0.04, 0.08],
        axis_relations=[{
            "first": "head_body", "second": "vertical_handle",
            "relation": "perpendicular", "first_contact": "side", "second_contact": "side",
        }],
    )
    compiled_rot = compile_plan(rotated)["assembly_plan"]
    # At ±90° roll, handle's 0.20m X axis turns onto Y -> assembled bounds [0.24, 0.20, 0.16], not [0.24, 0.06, 0.16].
    assert compiled_rot["size_m"] == pytest.approx([0.24, 0.20, 0.16])


def test_replan_cache_preserves_accepted_repair_across_later_downstream_replan(tmp_path):
    """Repaired upstream decision stays cached when a later round replans a downstream node.

    Reproduces the round-3 cycle where round 1 failed check_construction, round 2
    repaired construction and passed check_construction before failing check_children,
    and round 3 must preserve round 2's repaired construction instead of missing cache
    and reverting to round 1's broken output.
    """
    intent = {
        "object": "yellow pencil with pink eraser",
        "requirements": [
            {"id": "r1", "target": "pencil", "source": "explicit", "color": "yellow"},
            {"id": "r2", "target": "eraser", "source": "explicit", "color": "pink"},
        ],
    }
    bad_construction = {"construction": "Yellow wooden shaft with a pink eraser on the back end."}
    good_construction = {
        "construction": (
            "Yellow wooden shaft with an internal graphite lead core protruding at the tip "
            "and a pink eraser attached at the back end."
        ),
    }
    bad_children = {
        "children": [
            {"name": "shaft", "role": "yellow hexagonal wooden shaft with graphite core", "kind": "part", "count": 1},
            {"name": "ferrule", "role": "metal attachment collar at back end", "kind": "part", "count": 1},
        ],
    }
    good_children = {
        "children": [
            {"name": "shaft", "role": "yellow hexagonal wooden shaft with graphite core", "kind": "part", "count": 1},
            {"name": "eraser", "role": "pink rubber eraser mounted at back end of shaft", "kind": "part", "count": 1},
        ],
    }

    call_counts: dict[str, int] = {}

    class PencilProvider(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            node = system.split(":", 1)[0].removeprefix("A1 ").strip()
            call_counts[node] = call_counts.get(node, 0) + 1

            if node == "construction":
                # Without repair feedback, deterministically return the flawed round-1 construction.
                reply = good_construction if "repair" in payload else bad_construction
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if node == "check_construction":
                has_core = "graphite" in payload.get("construction", "").lower()
                verdict = (
                    {"finding": "Includes shaft, graphite core, and eraser.", "passed": True, "violated": []}
                    if has_core
                    else {
                        "finding": "Graphite core missing from construction.",
                        "passed": False,
                        "violated": ["construction", "r1"],
                        "discrepancy": "Missing graphite lead core required for pencil function.",
                    }
                )
                return {"choices": [{"message": {"content": json.dumps(verdict)}}]}
            if node == "children":
                reply = good_children if "repair" in payload else bad_children
                return {"choices": [{"message": {"content": json.dumps(reply)}}]}
            if node == "check_children":
                names = {item["name"] for item in payload.get("children", ())}
                verdict = (
                    {"finding": "Shaft and eraser are both modeled.", "passed": True, "violated": []}
                    if "eraser" in names
                    else {
                        "finding": "Eraser part is missing from children.",
                        "passed": False,
                        "violated": ["construction", "r2"],
                        "discrepancy": "Children omit the pink eraser part.",
                    }
                )
                return {"choices": [{"message": {"content": json.dumps(verdict)}}]}
            if node == "check_intent":
                return {"choices": [{"message": {"content": json.dumps({
                    "finding": "Intent matches prompt.", "passed": True, "violated": [],
                })}}]}
            if node == "binding":
                target = payload["requirement"]["target"]
                designs = ["eraser"] if target == "eraser" else ["shaft"]
                return {"choices": [{"message": {"content": json.dumps({"designs": designs})}}]}
            if node == "envelope":
                return {"choices": [{"message": {"content": json.dumps({"size_m": [0.01, 0.01, 0.19]})}}]}
            if node == "proportions":
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "shaft", "share": [1.0, 1.0, 0.88]},
                    {"name": "eraser", "share": [1.0, 1.0, 0.12]},
                ]})}}]}
            if node == "interface":
                normal = "+z" if payload["design"]["id"] == "shaft" else "-z"
                return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                    {"node": other["id"], "kind": "fastening", "normal": normal, "area_fraction": 0.5}
                    for other in payload["neighbours"]
                ]})}}]}
            if node == "connections":
                return {"choices": [{"message": {"content": json.dumps({
                    "root": "shaft",
                    "links": [{"a": "shaft", "b": "eraser"}],
                    "axis_relations": [],
                })}}]}
            if node == "contact":
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "+z", "uv": [0.5, 0.5]},
                    "b": {"normal": "-z", "uv": [0.5, 0.5]},
                })}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    provider = PencilProvider(intent, bad_construction, bad_children)
    orch = Orchestrator(llm_client=provider, session_store=SessionStore(tmp_path / "sessions"))
    result = asyncio.run(orch.run(
        "A yellow pencil with a pink eraser.",
        branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "stop_after": "plan"},
    ))

    assert "error" not in result.metadata, result.metadata.get("error")
    repair = result.metadata["assembly_repair"]
    assert repair["stop_reason"] == "fixed"
    assert len(repair["rounds"]) == 3
    # Round 1 (bad) + Round 2 (repaired) = 2 calls; Round 3 MUST reuse Round 2's repaired construction.
    assert call_counts["construction"] == 2
    assert call_counts["check_construction"] == 2
    assert call_counts["children"] == 2
    assert call_counts["check_children"] == 2

    round3_nodes = {entry["key"]: entry for entry in repair["rounds"][2]["nodes"]}
    assert round3_nodes["plan/root/construction"]["cached"] is True
    assert round3_nodes["plan/root/construction"]["cache_source"] == 2
    assert round3_nodes["plan/root/check_construction"]["cached"] is True
    assert round3_nodes["plan/root/check_construction"]["cache_source"] == 2
    assert round3_nodes["plan/root/children"]["cached"] is False
    plan_data = result.artifacts[f"{result.session_id}_planner"]["assembly_plan"]
    part_ids = {part["id"] for part in plan_data["parts"]}
    assert part_ids == {"shaft", "eraser"}


def test_replan_cache_invalidates_repaired_decision_when_upstream_changes(tmp_path):
    """If an upstream artifact changes, a previously repaired downstream decision must re-run."""
    from shapeforge.assembly_passes import digest_inputs
    from shapeforge.assembly_planning import _id, decide, prepare_decision_input
    from shapeforge.orchestrator import ExecutionContext

    session = "upchg"
    ctx_r2 = ExecutionContext(session_id=session, user_prompt="wooden stool", branch=PipelineBranch.ASSEMBLY)
    intent_v1 = {"object": "wooden stool", "requirements": [{"id": "r1", "target": "stool", "source": "explicit"}]}
    ctx_r2.artifacts[_id(session, "intent")] = intent_v1
    ctx_r2.variables["_assembly_cache"] = {
        "round": 1,
        "conflict": {"source": "check_construction", "diagnostic": "missing legs"},
        "decisions": {_id(session, "construction"): {"construction": "flat top"}},
        "traces": {"decision_traces": {}},
    }
    req_r2, base_r2 = prepare_decision_input({"node": "construction", "scope_id": "root"}, ctx_r2)
    assert "repair" in req_r2
    assert "repair" not in base_r2

    # Round 3: intent changed to intent_v2, construction is NOT directly targeted.
    ctx_r3 = ExecutionContext(session_id=session, user_prompt="wooden stool", branch=PipelineBranch.ASSEMBLY)
    intent_v2 = {
        "object": "wooden stool with footrest",
        "requirements": [{"id": "r1", "target": "stool", "source": "explicit", "shape": "round"}],
    }
    ctx_r3.artifacts[_id(session, "intent")] = intent_v2
    ctx_r3.variables["_assembly_cache"] = {
        "round": 2,
        "conflict": {"source": "check_children", "diagnostic": "missing footrest"},
        "decisions": {_id(session, "construction"): {"construction": "top with four legs"}},
        "traces": {
            "decision_traces": {
                _id(session, "construction"): {
                    "input_digest": digest_inputs(req_r2),
                    "base_input_digest": digest_inputs(base_r2),
                },
            },
        },
    }
    req_r3, base_r3 = prepare_decision_input({"node": "construction", "scope_id": "root"}, ctx_r3)
    assert req_r3 is base_r3
    ctx_r3.metadata["assembly_planning"] = {"attempts": 0, "retries": 0, "validation_errors": []}
    ctx_r3.metadata["decision_traces"] = {
        _id(session, "construction"): {
            "attempts": 0,
            "validation_errors": [],
            "input_digest": digest_inputs(req_r3),
            "base_input_digest": digest_inputs(base_r3),
        },
    }
    recomputed = {"construction": "Round wooden seat supported by four legs and a ring footrest."}

    class FakeClient:
        model_calls = 0

        async def chat_with_functions(self, *_args, **_kwargs):
            self.model_calls += 1
            return {"choices": [{"message": {"content": json.dumps(recomputed)}}]}

    client = FakeClient()
    out = asyncio.run(decide(client, {"node": "construction", "scope_id": "root", "input": req_r3}, ctx_r3))
    assert out == recomputed
    assert client.model_calls == 1
    assert "reused_from_round" not in ctx_r3.metadata["decision_traces"][_id(session, "construction")]


def test_prepare_decision_input_excludes_repair_overlays_from_base_request():
    """Repair-only envelope overlays (design_extents_m, repair) must not alter base_request."""
    from shapeforge.assembly_passes import digest_inputs
    from shapeforge.assembly_planning import _id, prepare_decision_input
    from shapeforge.orchestrator import ExecutionContext

    session = "envov"
    ctx = ExecutionContext(session_id=session, user_prompt="table", branch=PipelineBranch.ASSEMBLY)
    ctx.artifacts[_id(session, "intent")] = {"object": "table", "requirements": []}
    ctx.artifacts[_id(session, "construction")] = {"construction": "Rectangular tabletop on four legs."}
    ctx.artifacts[_id(session, "inventory")] = {
        "designs": [{"id": "top", "role": "tabletop", "count": 1, "group": ""}],
        "instances": [{"id": "top", "part": "top"}],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    ctx.artifacts[_id(session, "dimensions", "top")] = {"size_m": [1.2, 0.7, 0.04]}
    ctx.variables["_assembly_cache"] = {
        "round": 1,
        "conflict": {"source": "envelope", "diagnostic": "envelope too small for top"},
        "decisions": {_id(session, "envelope"): {"size_m": [1.0, 0.6, 0.75]}},
        "traces": {"decision_traces": {}},
    }

    req_repaired, base_repaired = prepare_decision_input({"node": "envelope", "scope_id": "root"}, ctx)
    assert "repair" in req_repaired
    assert req_repaired["design_extents_m"] == {"top": [1.2, 0.7, 0.04]}
    assert "repair" not in base_repaired
    assert "design_extents_m" not in base_repaired

    # On a later round targeting another node, base_request digest stays identical.
    ctx.variables["_assembly_cache"]["conflict"] = {"source": "relations", "diagnostic": "gap mismatch"}
    req_later, base_later = prepare_decision_input({"node": "envelope", "scope_id": "root"}, ctx)
    assert req_later is base_later
    assert digest_inputs(base_later) == digest_inputs(base_repaired)


def test_harmonize_revolved_size_runs_with_derived_dimensions_and_respects_end_cap_axis():
    """Revolved parts derived from proportions must still circularize around their true axis."""
    from shapeforge.assembly_planning import _harmonize_revolved_size, _id
    from shapeforge.types import ExecutionContext

    ctx = ExecutionContext(session_id="pencil", user_prompt="yellow pencil", branch=PipelineBranch.ASSEMBLY)
    ctx.artifacts[_id("pencil", "intent")] = {"object": "pencil", "requirements": []}
    ctx.artifacts[_id("pencil", "inventory")] = {
        "designs": [
            {"id": "shaft", "role": "cylindrical body", "count": 1, "group": ""},
            {"id": "tip", "role": "conical tip", "count": 1, "group": ""},
            {"id": "mug", "role": "round mug", "count": 1, "group": ""},
        ],
        "instances": [
            {"id": "shaft", "part": "shaft"},
            {"id": "tip", "part": "tip"},
            {"id": "mug", "part": "mug"},
        ],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    ctx.artifacts[_id("pencil", "envelope")] = {"size_m": [0.07, 0.01, 0.18]}
    # Simulate real compile_plan state: dimensions artifact is already populated from proportions.
    ctx.artifacts[_id("pencil", "dimensions", "shaft")] = {"size_m": [0.042, 0.006, 0.18]}
    ctx.artifacts[_id("pencil", "interface", "shaft")] = {
        "interfaces": [
            {"node": "eraser", "kind": "fastening", "normal": "-z", "area_fraction": 0.5, "area_m2": 0.000126},
            {"node": "tip", "kind": "bearing", "normal": "+z", "area_fraction": 1.0, "area_m2": 0.000252},
        ],
    }
    # 7:1 flat shaft with +-z end contacts circularizes X/Y (clamped to min envelope 0.01m), keeping Z=0.18m.
    assert _harmonize_revolved_size(ctx, "shaft", [0.042, 0.006, 0.18]) == [0.01, 0.01, 0.18]

    # Narrow core within envelope cap takes exact geometric mean sqrt(0.007 * 0.001).
    ctx.artifacts[_id("pencil", "dimensions", "tip")] = {"size_m": [0.007, 0.001, 0.18]}
    ctx.artifacts[_id("pencil", "interface", "tip")] = {
        "interfaces": [{"node": "shaft", "kind": "fastening", "normal": "-z", "area_fraction": 0.5, "area_m2": 3.5e-6}],
    }
    assert _harmonize_revolved_size(ctx, "tip", [0.007, 0.001, 0.18]) == [0.002646, 0.002646, 0.18]

    # Near-circular mug with a side handle on +x keeps Z as revolution axis rather than collapsing onto X.
    ctx.artifacts[_id("pencil", "envelope")] = {"size_m": [0.15, 0.12, 0.12]}
    ctx.artifacts[_id("pencil", "dimensions", "mug")] = {"size_m": [0.08, 0.09, 0.11]}
    ctx.artifacts[_id("pencil", "interface", "mug")] = {
        "interfaces": [{"node": "handle", "kind": "fastening", "normal": "+x", "area_fraction": 0.2, "area_m2": 0.002}],
    }
    assert _harmonize_revolved_size(ctx, "mug", [0.08, 0.09, 0.11]) == [0.084853, 0.084853, 0.11]

    # Horizontal elongated shaft with +-z contacts must NOT collapse into a flat 2.7mm disc.
    ctx.artifacts[_id("pencil", "envelope")] = {"size_m": [0.018, 0.75, 0.006]}
    ctx.artifacts[_id("pencil", "dimensions", "shaft")] = {"size_m": [0.0171, 0.45, 0.0027]}
    ctx.artifacts[_id("pencil", "interface", "shaft")] = {
        "interfaces": [
            {"node": "tip", "kind": "free_contact", "normal": "+z", "area_fraction": 0.1, "area_m2": 0.0007},
            {"node": "eraser", "kind": "bearing", "normal": "-z", "area_fraction": 0.5, "area_m2": 0.0038},
        ],
    }
    assert _harmonize_revolved_size(ctx, "shaft", [0.0171, 0.45, 0.0027]) == [0.006, 0.45, 0.006]

    # Ultra-thin rod where mid/max > min/mid must still keep its dominant long axis (Y=0.15m).
    ctx.artifacts[_id("pencil", "dimensions", "tip")] = {"size_m": [0.00018, 0.15, 0.006]}
    ctx.artifacts[_id("pencil", "interface", "tip")] = {
        "interfaces": [{"node": "shaft", "kind": "fastening", "normal": "-z", "area_fraction": 0.5, "area_m2": 1e-6}],
    }
    assert _harmonize_revolved_size(ctx, "tip", [0.00018, 0.15, 0.006]) == [0.001039, 0.15, 0.001039]

    # Genuine oval disc (mid/max >= 0.5) with +-z end contacts keeps Z as the revolution axis.
    ctx.artifacts[_id("pencil", "envelope")] = {"size_m": [0.40, 0.40, 0.06]}
    ctx.artifacts[_id("pencil", "dimensions", "mug")] = {"size_m": [0.40, 0.25, 0.04]}
    ctx.artifacts[_id("pencil", "interface", "mug")] = {
        "interfaces": [{"node": "leg", "kind": "bearing", "normal": "-z", "area_fraction": 0.2, "area_m2": 0.02}],
    }
    assert _harmonize_revolved_size(ctx, "mug", [0.40, 0.25, 0.04]) == [0.316228, 0.316228, 0.04]

    # Explicit user-stated 3D dimensions on the part must NOT be altered.
    ctx.artifacts[_id("pencil", "intent")] = {
        "object": "pencil",
        "requirements": [{"id": "r1", "target": "shaft", "dimensions": [0.042, 0.006, 0.18]}],
    }
    assert _harmonize_revolved_size(ctx, "shaft", [0.042, 0.006, 0.18]) == [0.042, 0.006, 0.18]


def test_children_schema_requires_name_and_rejects_omitted_name():
    """A1 children must require descriptive snake_case names rather than falling back to anonymous part_1."""
    from pydantic import ValidationError

    from shapeforge.assembly_planning import _Children, _decision_schema

    schema = _decision_schema("children", {"construction": "A yellow wooden pencil with a pink eraser."})
    child_def = schema["$defs"]["_Child"]
    assert "name" in child_def["required"]

    with pytest.raises(ValidationError):
        _Children.model_validate({
            "children": [{"role": "main vertical structure", "kind": "part", "count": 1, "copies": []}],
        })


def test_interface_receives_only_connected_neighbours_from_connections(tmp_path):
    """A1 interface depends on connections and sees only physically linked designs, never distant parts."""
    seen_neighbours: dict[str, list[str]] = {}

    class ChainModel(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 interface:"):
                req = json.loads(messages[1]["content"])
                design_id = req["design"]["id"]
                seen_neighbours[design_id] = [item["id"] for item in req["neighbours"]]
                interfaces = []
                for nbr in req["neighbours"]:
                    normal = "+z" if (design_id == "body" and nbr["id"] == "tip") or design_id == "eraser" else "-z"
                    interfaces.append({
                        "node": nbr["id"], "kind": "fastening", "normal": normal, "area_fraction": 1.0,
                    })
                return {"choices": [{"message": {"content": json.dumps({"interfaces": interfaces})}}]}
            if messages[0]["content"].startswith("A1 contact:"):
                req = json.loads(messages[1]["content"])
                a_norm = req["a"]["allowed_normals"][0]
                b_norm = req["b"]["allowed_normals"][0]
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": a_norm, "uv": [0.5, 0.5]},
                    "b": {"normal": b_norm, "uv": [0.5, 0.5]},
                })}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    intent = {"object": "pencil", "requirements": []}
    construction = {"construction": "Vertical cylindrical body with tip on top and eraser at bottom."}
    children = {
        "children": [
            {"name": "body", "role": "cylindrical body", "kind": "part", "count": 1},
            {"name": "tip", "role": "writing tip", "kind": "part", "count": 1},
            {"name": "eraser", "role": "end eraser", "kind": "part", "count": 1},
        ],
    }
    size = {"size_m": [0.01, 0.01, 0.18]}
    links = {
        "root": "body",
        "links": [{"a": "body", "b": "tip"}, {"a": "body", "b": "eraser"}],
        "axis_relations": [],
    }
    result = _run(tmp_path, ChainModel(intent, construction, children, size, links))
    assert "error" not in result.metadata, result.metadata.get("error")
    assert seen_neighbours == {
        "body": ["eraser", "tip"],
        "tip": ["body"],
        "eraser": ["body"],
    }
    steps = {step["id"]: step for step in result.metadata["steps"]}
    conn_step = f"{result.session_id}_a1_connections_root"
    for part in ("body", "tip", "eraser"):
        assert conn_step in steps[f"{result.session_id}_a1_interface_{part}"]["depends_on"]


def test_envelope_repair_keeps_derived_dimensions_and_drops_stale_proportions_overlay():
    """On envelope repair, changed envelope runs proportions cleanly and dimensions keeps derived shares."""
    from shapeforge.assembly_planning import _id, prepare_decision_input
    from shapeforge.types import ExecutionContext

    session = "envrep"
    ctx = ExecutionContext(session_id=session, user_prompt="pencil", branch=PipelineBranch.ASSEMBLY)
    ctx.artifacts[_id(session, "intent")] = {"object": "pencil", "requirements": []}
    ctx.artifacts[_id(session, "construction")] = {"construction": "Body with tip on top."}
    ctx.artifacts[_id(session, "children")] = {
        "children": [
            {"name": "body", "role": "main shaft", "kind": "part", "count": 1},
            {"name": "tip", "role": "conical tip", "kind": "part", "count": 1},
        ],
    }
    ctx.artifacts[_id(session, "inventory")] = {
        "designs": [
            {"id": "body", "role": "main shaft", "count": 1, "group": ""},
            {"id": "tip", "role": "conical tip", "count": 1, "group": ""},
        ],
        "instances": [{"id": "body", "part": "body"}, {"id": "tip", "part": "tip"}],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    ctx.variables["_assembly_cache"] = {
        "round": 1,
        "plan": {
            "instances": [{"id": "body", "part": "body"}, {"id": "tip", "part": "tip"}],
        },
        "conflict": {
            "source": "envelope",
            "instances": ["body"],
            "diagnostic": "draft layout on z spans 0.12 m, beyond the planned 0.06 m",
            "expected": {"size_m": [0.01, 0.01, 0.06]},
            "measured": {"size_m": [0.01, 0.01, 0.12]},
        },
        "decisions": {
            _id(session, "envelope"): {"size_m": [0.01, 0.01, 0.06]},
            _id(session, "proportions"): {"proportions": [
                {"name": "body", "share": [1.0, 1.0, 0.9]},
                {"name": "tip", "share": [1.0, 1.0, 0.8]},
            ]},
            _id(session, "dimensions", "body"): {"size_m": [0.01, 0.01, 0.054]},
        },
        "traces": {"decision_traces": {}},
    }

    # Case 1: envelope grew -> proportions must NOT get stale expected=0.06 overlay.
    ctx.artifacts[_id(session, "envelope")] = {"size_m": [0.01, 0.01, 0.18]}
    prop_req, _ = prepare_decision_input({"node": "proportions", "scope_id": "root"}, ctx)
    assert "repair" not in prop_req

    # Once proportions writes shares, dimensions:body must NOT get repair (would overwrite derived size).
    ctx.artifacts[_id(session, "proportions")] = {"proportions": [
        {"name": "body", "share": [1.0, 1.0, 0.85]},
        {"name": "tip", "share": [0.5, 0.5, 0.15]},
    ]}
    dim_req, _ = prepare_decision_input({"node": "dimensions", "scope_id": "body"}, ctx)
    assert "repair" not in dim_req

    # Case 2: envelope stayed unchanged -> proportions MUST get repair so it shrinks shares.
    ctx.artifacts[_id(session, "envelope")] = {"size_m": [0.01, 0.01, 0.06]}
    prop_same_req, _ = prepare_decision_input({"node": "proportions", "scope_id": "root"}, ctx)
    assert "repair" in prop_same_req


def test_proportions_escalates_thinking_on_retry_after_invalid_share(tmp_path):
    """A1 proportions runs fast (thinking=False) on attempt 0 and escalates to thinking=True on retry."""
    from shapeforge.llm_clients import _THINKING

    prop_thinking: list[bool | None] = []

    class BadFirstShare(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 proportions:"):
                req = json.loads(messages[1]["content"])
                if req["group"]["id"] == "root":
                    prop_thinking.append(_THINKING.get())
                    if len(prop_thinking) == 1:
                        return {"choices": [{"message": {"content": json.dumps({"proportions": [
                            {"name": child["name"], "share": [0.5, 0.5, -0.2]} for child in req["children"]
                        ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    result = _run(
        tmp_path,
        BadFirstShare(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS),
    )
    assert "error" not in result.metadata, result.metadata.get("error")
    assert prop_thinking == [False, True]


def test_relations_rejects_inside_on_outer_face_contact_joint():
    """Outer-face contact joints place pieces flush outside each other, so inside(a, b) is immediately rejected."""
    from shapeforge.assembly_planning import _validate

    contact_req = {
        "construction": "Barrel with lead core attached.",
        "joint": [
            {"instance": "main_barrel", "role": "barrel", "side": "parent", "size_m": [0.008, 0.008, 0.15]},
            {"instance": "lead_core", "role": "core", "side": "child", "size_m": [0.002, 0.002, 0.15]},
        ],
        "contact": {
            "a": {"instance": "main_barrel", "normal": "+y", "uv": [0.5, 0.5]},
            "b": {"instance": "lead_core", "normal": "-z", "uv": [0.5, 0.5]},
        },
    }
    with pytest.raises(ValueError, match="outer-face contact joint"):
        _validate("relations", {"relations": [{"kind": "inside", "a": "lead_core", "b": "main_barrel"}]}, contact_req)
    # Without a face-contact dict (isolated/unit usage), schema validation still permits inside.
    no_contact_req = {k: v for k, v in contact_req.items() if k != "contact"}
    _validate("relations", {"relations": [{"kind": "inside", "a": "lead_core", "b": "main_barrel"}]}, no_contact_req)


def test_interface_schema_locks_preserve_normals_per_neighbour():
    """When repair carries preserve_normals, _interface_schema locks those neighbours' normals via anyOf."""
    from shapeforge.assembly_planning import _interface_schema

    req = {
        "design": {"id": "main_barrel", "size_m": [0.008, 0.008, 0.15]},
        "neighbours": [
            {"id": "conical_tip", "role": "tip"},
            {"id": "lead_core", "role": "core"},
            {"id": "rear_end_cap", "role": "cap"},
        ],
        "repair": {"preserve_normals": {"conical_tip": ["-z"], "lead_core": ["+y"]}},
    }
    schema = _interface_schema(req)
    items = schema["properties"]["interfaces"]["items"]
    assert "anyOf" in items
    branches = items["anyOf"]
    assert len(branches) == 3
    by_node = {
        (b["properties"]["node"].get("const") or tuple(b["properties"]["node"].get("enum", ()))):
            b["properties"]["normal"]
        for b in branches
    }
    assert by_node["conical_tip"] == {"const": "-z"}
    assert by_node["lead_core"] == {"const": "+y"}
    assert by_node[("rear_end_cap",)] == {"type": "string", "enum": ["+x", "-x", "+y", "-y", "+z", "-z"]}

    # All-preserved case emits no empty mutable enum.
    all_preserved = _interface_schema({
        **req,
        "neighbours": [{"id": "conical_tip", "role": "tip"}],
        "repair": {"preserve_normals": {"conical_tip": ["-z"]}},
    })
    single = all_preserved["properties"]["interfaces"]["items"]
    assert single["properties"]["node"] == {"const": "conical_tip"}
    assert single["properties"]["normal"] == {"const": "-z"}


def test_composition_same_face_collision_reopens_shared_parent_interface_and_keeps_coanchored_dims():
    """Co-anchored children on one parent face reopen parent+child interfaces without scrambling derived dims."""
    from shapeforge.assembly_planning import _id, prepare_decision_input
    from shapeforge.types import ExecutionContext, PipelineBranch

    session = "compface"
    ctx = ExecutionContext(session_id=session, user_prompt="pencil", branch=PipelineBranch.ASSEMBLY)
    ctx.artifacts[_id(session, "intent")] = {"object": "pencil", "requirements": []}
    ctx.artifacts[_id(session, "children")] = {"children": [
        {"name": "barrel", "role": "barrel", "kind": "part", "count": 1, "copies": []},
        {"name": "tip", "role": "tip", "kind": "part", "count": 1, "copies": []},
        {"name": "cap", "role": "cap", "kind": "part", "count": 1, "copies": []},
        {"name": "clip", "role": "clip", "kind": "part", "count": 1, "copies": []},
    ]}
    ctx.artifacts[_id(session, "inventory")] = {
        "designs": [
            {"id": "barrel", "role": "barrel", "count": 1, "group": ""},
            {"id": "tip", "role": "tip", "count": 1, "group": ""},
            {"id": "cap", "role": "cap", "count": 1, "group": ""},
            {"id": "clip", "role": "clip", "count": 1, "group": ""},
        ],
        "instances": [
            {"id": "barrel", "part": "barrel"},
            {"id": "tip", "part": "tip"},
            {"id": "cap", "part": "cap"},
            {"id": "clip", "part": "clip"},
        ],
        "groups": [{"id": "", "role": "pencil"}],
    }
    ctx.artifacts[_id(session, "connections")] = {
        "root": "barrel",
        "links": [
            {"a": "barrel", "b": "tip"},
            {"a": "barrel", "b": "cap"},
            {"a": "barrel", "b": "clip"},
        ],
        "axis_relations": [],
    }
    ctx.artifacts[_id(session, "envelope")] = {"size_m": [0.008, 0.008, 0.19]}
    ctx.artifacts[_id(session, "proportions")] = {"proportions": [
        {"name": "barrel", "share": [1.0, 1.0, 0.72]},
        {"name": "tip", "share": [1.0, 1.0, 0.14]},
        {"name": "cap", "share": [1.0, 1.0, 0.14]},
        {"name": "clip", "share": [0.25, 0.25, 0.25]},
    ]}
    for part, size in (
        ("barrel", [0.008, 0.008, 0.1368]),
        ("tip", [0.008, 0.008, 0.0266]),
        ("cap", [0.008, 0.008, 0.0266]),
        ("clip", [0.002, 0.002, 0.0475]),
    ):
        ctx.artifacts[_id(session, "dimensions", part)] = {"size_m": size}

    ctx.variables["_assembly_cache"] = {
        "conflict": {
            "source": "composition",
            "instances": ["tip", "cap"],
            "diagnostic": "instances 'tip' and 'cap' interpenetrate",
        },
        "plan": {
            "instances": ctx.artifacts[_id(session, "inventory")]["instances"],
            "joints": [
                {"parent": {"instance": "barrel", "anchor": "a0"}, "child": {"instance": "tip", "anchor": "a0"}},
                {"parent": {"instance": "barrel", "anchor": "a0"}, "child": {"instance": "cap", "anchor": "a0"}},
                {"parent": {"instance": "barrel", "anchor": "a1"}, "child": {"instance": "clip", "anchor": "a0"}},
            ],
        },
        "decisions": {
            _id(session, "interface", "barrel"): {"interfaces": [
                {"node": "tip", "kind": "fastening", "normal": "-z", "area_fraction": 0.9},
                {"node": "cap", "kind": "fastening", "normal": "-z", "area_fraction": 0.9},
                {"node": "clip", "kind": "fastening", "normal": "+y", "area_fraction": 0.5},
            ]},
            _id(session, "interface", "tip"): {"interfaces": [
                {"node": "barrel", "kind": "fastening", "normal": "-z", "area_fraction": 0.9},
            ]},
            _id(session, "interface", "cap"): {"interfaces": [
                {"node": "barrel", "kind": "fastening", "normal": "-z", "area_fraction": 0.9},
            ]},
            _id(session, "dimensions", "tip"): {"size_m": [0.008, 0.008, 0.0266]},
            _id(session, "dimensions", "cap"): {"size_m": [0.008, 0.008, 0.0266]},
        },
    }

    barrel_req, _ = prepare_decision_input({"node": "interface", "scope_id": "barrel"}, ctx)
    assert "repair" in barrel_req
    assert barrel_req["repair"]["preserve_normals"] == {"clip": ["+y"]}
    assert "different outward faces" in barrel_req["repair"]["expected"]

    tip_iface_req, _ = prepare_decision_input({"node": "interface", "scope_id": "tip"}, ctx)
    cap_iface_req, _ = prepare_decision_input({"node": "interface", "scope_id": "cap"}, ctx)
    assert "repair" in tip_iface_req and "repair" in cap_iface_req

    # Co-anchored derived children keep their proportional dimensions intact instead of scrambling via dimensions LLM.
    tip_dim_req, _ = prepare_decision_input({"node": "dimensions", "scope_id": "tip"}, ctx)
    cap_dim_req, _ = prepare_decision_input({"node": "dimensions", "scope_id": "cap"}, ctx)
    assert "repair" not in tip_dim_req and "repair" not in cap_dim_req


def test_interface_escalates_thinking_on_retry_after_invalid_neighbour(tmp_path):
    """A1 interface starts fast (thinking=False) on attempt 0 and escalates to thinking=True on validation retry."""
    from shapeforge.llm_clients import _THINKING

    iface_thinking: list[bool | None] = []

    class BadFirstInterface(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            if messages[0]["content"].startswith("A1 interface:"):
                req = json.loads(messages[1]["content"])
                if req["design"]["id"] == "plate":
                    iface_thinking.append(_THINKING.get())
                    if len(iface_thinking) == 1:
                        return {"choices": [{"message": {"content": json.dumps({"interfaces": [
                            {"node": "ghost_part", "kind": "fastening", "normal": "-z", "area_fraction": 0.5},
                        ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    result = _run(
        tmp_path,
        BadFirstInterface(_REPLY_INTENT, _DESCRIPTION, _ROOT, _GROUP, _SIZE, _LINKS),
    )
    assert "error" not in result.metadata, result.metadata.get("error")
    assert iface_thinking == [False, True]


def test_interface_schema_and_validate_require_every_linked_neighbour():
    """_interface_schema sets minItems=len(neighbours) and _validate rejects omitted linked neighbours."""
    from shapeforge.assembly_planning import _interface_schema, _validate

    req = {
        "design": {"id": "rear_end_cap", "count": 1, "size_m": [0.035, 0.025, 0.018]},
        "neighbours": [
            {"id": "eraser", "role": "eraser"},
            {"id": "main_barrel", "role": "barrel"},
        ],
    }
    schema = _interface_schema(req)
    iface_prop = schema["properties"]["interfaces"]
    assert iface_prop["minItems"] == 2
    assert iface_prop["maxItems"] == 2

    with pytest.raises(ValueError, match="no interface with main_barrel was decided"):
        _validate("interface", {
            "interfaces": [
                {"node": "eraser", "kind": "fastening", "normal": "-z", "area_fraction": 1.0},
            ],
        }, req)

    # >8 linked neighbours still keep minItems == len(neighbours) <= maxItems.
    many_req = {
        "design": {"id": "hub", "count": 1, "size_m": [0.2, 0.2, 0.2]},
        "neighbours": [{"id": f"spoke_{i}", "role": "spoke"} for i in range(10)],
    }
    many_prop = _interface_schema(many_req)["properties"]["interfaces"]
    assert many_prop["minItems"] == 10
    assert many_prop["maxItems"] >= 10


def test_harmonize_revolved_size_respects_opposing_end_caps_and_contacted_long_axis():
    """Moderately anisotropic cylinders with +-z caps or contacted Z must not collapse into sideways discs."""
    from shapeforge.assembly_planning import _harmonize_revolved_size, _id
    from shapeforge.types import ExecutionContext

    ctx = ExecutionContext(session_id="revfix", user_prompt="pencil", branch=PipelineBranch.ASSEMBLY)
    ctx.artifacts[_id("revfix", "intent")] = {"object": "pencil", "requirements": []}
    ctx.artifacts[_id("revfix", "inventory")] = {
        "designs": [
            {"id": "main_barrel", "role": "cylindrical barrel", "count": 1, "group": ""},
            {"id": "mallet_head", "role": "round mallet head", "count": 1, "group": ""},
        ],
        "instances": [
            {"id": "main_barrel", "part": "main_barrel"},
            {"id": "mallet_head", "part": "mallet_head"},
        ],
        "groups": [{"id": "", "parent": "", "role": ""}],
    }
    ctx.artifacts[_id("revfix", "envelope")] = {"size_m": [0.07, 0.025, 0.18]}
    ctx.artifacts[_id("revfix", "dimensions", "main_barrel")] = {"size_m": [0.0686, 0.025, 0.1296]}
    # Opposing +-z end caps plus a -x side contact: must revolve around Z, not thin uncontacted Y.
    ctx.artifacts[_id("revfix", "interface", "main_barrel")] = {
        "interfaces": [
            {"node": "conical_tip", "kind": "free_contact", "normal": "-z", "area_fraction": 0.5},
            {"node": "lead_core", "kind": "bearing", "normal": "+z", "area_fraction": 1.0},
            {"node": "rear_end_cap", "kind": "fastening", "normal": "-x", "area_fraction": 1.0},
        ],
    }
    assert _harmonize_revolved_size(ctx, "main_barrel", [0.0686, 0.025, 0.1296]) == [0.025, 0.025, 0.1296]

    # Single -z end contact plus -x side contact (no opposing pair, Y uncontacted): still keeps Z.
    ctx.artifacts[_id("revfix", "interface", "main_barrel")] = {
        "interfaces": [
            {"node": "conical_tip", "kind": "free_contact", "normal": "-z", "area_fraction": 0.5},
            {"node": "rear_end_cap", "kind": "fastening", "normal": "-x", "area_fraction": 1.0},
        ],
    }
    assert _harmonize_revolved_size(ctx, "main_barrel", [0.0686, 0.025, 0.1296]) == [0.025, 0.025, 0.1296]

    # Horizontal round mallet head [0.15, 0.05, 0.05] with -z handle contact stays horizontal along X.
    ctx.artifacts[_id("revfix", "envelope")] = {"size_m": [0.15, 0.05, 0.35]}
    ctx.artifacts[_id("revfix", "dimensions", "mallet_head")] = {"size_m": [0.15, 0.05, 0.05]}
    ctx.artifacts[_id("revfix", "interface", "mallet_head")] = {
        "interfaces": [{"node": "handle", "kind": "fastening", "normal": "-z", "area_fraction": 0.2}],
    }
    assert _harmonize_revolved_size(ctx, "mallet_head", [0.15, 0.05, 0.05]) == [0.15, 0.05, 0.05]


def test_envelope_proportions_repair_propagates_and_validates_axis_share_limits():
    """Envelope-repair proportions receives stacked axis_share_limits and rejects shares still summing > 1.0."""
    from shapeforge.assembly_planning import _id, decide, prepare_decision_input
    from shapeforge.llm_clients import _THINKING
    from shapeforge.types import ExecutionContext

    session = "envprop"
    ctx = ExecutionContext(session_id=session, user_prompt="pencil", branch=PipelineBranch.ASSEMBLY)
    ctx.artifacts[_id(session, "intent")] = {"object": "pencil", "requirements": []}
    ctx.artifacts[_id(session, "children")] = {"children": [
        {"name": "main_barrel", "role": "barrel", "kind": "part", "count": 1, "copies": []},
        {"name": "conical_tip", "role": "tip", "kind": "part", "count": 1, "copies": []},
        {"name": "lead_core", "role": "core", "kind": "part", "count": 1, "copies": []},
        {"name": "rear_end_cap", "role": "cap", "kind": "part", "count": 1, "copies": []},
    ]}
    ctx.artifacts[_id(session, "inventory")] = {
        "designs": [
            {"id": "main_barrel", "role": "barrel", "count": 1, "group": ""},
            {"id": "conical_tip", "role": "tip", "count": 1, "group": ""},
            {"id": "lead_core", "role": "core", "count": 1, "group": ""},
            {"id": "rear_end_cap", "role": "cap", "count": 1, "group": ""},
        ],
        "instances": [
            {"id": "main_barrel", "part": "main_barrel"},
            {"id": "conical_tip", "part": "conical_tip"},
            {"id": "lead_core", "part": "lead_core"},
            {"id": "rear_end_cap", "part": "rear_end_cap"},
        ],
        "groups": [{"id": "", "role": "pencil"}],
    }
    ctx.artifacts[_id(session, "envelope")] = {"size_m": [0.07, 0.025, 0.18]}
    prev_plan = {
        "name": "pencil",
        "size_m": [0.07, 0.025, 0.18],
        "root": "main_barrel",
        "parts": [
            {"id": "main_barrel", "purpose": "barrel", "size_m": [0.07, 0.025, 0.07], "up": "+z", "front": "-y",
             "anchors": [
                 {"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                 {"id": "a1", "position": [0.0, 0.5, 0.5], "normal": "-x"},
                 {"id": "a2", "position": [0.5, 0.5, 1.0], "normal": "+z"},
             ]},
            {"id": "conical_tip", "purpose": "tip", "size_m": [0.025, 0.025, 0.0236], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            {"id": "lead_core", "purpose": "core", "size_m": [0.025, 0.025, 0.18], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "rear_end_cap", "purpose": "cap", "size_m": [0.035, 0.025, 0.0126], "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [1.0, 0.5, 0.5], "normal": "+x"}]},
        ],
        "instances": [
            {"id": "main_barrel", "part": "main_barrel"},
            {"id": "conical_tip", "part": "conical_tip"},
            {"id": "lead_core", "part": "lead_core"},
            {"id": "rear_end_cap", "part": "rear_end_cap"},
        ],
        "joints": [
            {
                "parent": {"instance": "main_barrel", "anchor": "a0"},
                "child": {"instance": "conical_tip", "anchor": "a0"},
            },
            {
                "parent": {"instance": "main_barrel", "anchor": "a1"},
                "child": {"instance": "rear_end_cap", "anchor": "a0"},
            },
            {"parent": {"instance": "main_barrel", "anchor": "a2"}, "child": {"instance": "lead_core", "anchor": "a0"}},
        ],
    }
    ctx.variables["_assembly_cache"] = {
        "round": 3,
        "plan": prev_plan,
        "conflict": {
            "source": "envelope",
            "instances": ["main_barrel"],
            "diagnostic": "draft layout on x spans 0.1050 m; draft layout on z spans 0.2736 m",
            "expected": {"size_m": [0.07, 0.025, 0.18]},
            "measured": {"size_m": [0.105, 0.025, 0.2736]},
            "tolerance": 0.001,
        },
        "decisions": {
            _id(session, "envelope"): {"size_m": [0.07, 0.025, 0.18]},
            _id(session, "proportions"): {"proportions": [
                {"name": "main_barrel", "share": [0.98, 1.0, 0.72]},
                {"name": "conical_tip", "share": [0.98, 0.95, 0.13]},
                {"name": "lead_core", "share": [0.6, 1.0, 1.0]},
                {"name": "rear_end_cap", "share": [0.5, 1.0, 0.07]},
            ]},
        },
        "traces": {"decision_traces": {}},
    }
    ctx.metadata["assembly_planning"] = {"attempts": 0, "retries": 0, "validation_errors": []}
    ctx.metadata["decision_traces"] = {_id(session, "proportions"): {"attempts": 0, "validation_errors": []}}

    prop_params = {"node": "proportions", "scope_id": "root"}
    prop_req, _ = prepare_decision_input(prop_params, ctx)
    limits = prop_req["repair"]["axis_share_limits"]
    assert set(limits) == {"x", "z"}
    assert set(limits["x"]) == {"rear_end_cap", "main_barrel"}
    assert set(limits["z"]) == {"conical_tip", "main_barrel", "lead_core"}

    seen_thinking: list[bool | None] = []

    class OverflowThenFitProportions(Decisions):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            seen_thinking.append(_THINKING.get())
            if len(seen_thinking) == 1:
                # Z chain still sums to 0.72 + 0.20 + 0.15 = 1.07 > 1.0 -> must be rejected in-node.
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "main_barrel", "share": [0.5, 1.0, 0.72]},
                    {"name": "conical_tip", "share": [0.5, 0.9, 0.20]},
                    {"name": "lead_core", "share": [0.3, 1.0, 0.15]},
                    {"name": "rear_end_cap", "share": [0.45, 1.0, 0.10]},
                ]})}}]}
            req = json.loads(messages[1]["content"])
            assert "1.07" in req["repair"]["violation"]
            return {"choices": [{"message": {"content": json.dumps({"proportions": [
                {"name": "main_barrel", "share": [0.5, 1.0, 0.70]},
                {"name": "conical_tip", "share": [0.5, 0.9, 0.15]},
                {"name": "lead_core", "share": [0.3, 1.0, 0.15]},
                {"name": "rear_end_cap", "share": [0.45, 1.0, 0.10]},
            ]})}}]}

    meter = MeasuredAssemblyClient(OverflowThenFitProportions())
    res = asyncio.run(decide(meter, {**prop_params, "input": prop_req}, ctx))
    assert seen_thinking == [False, True]
    by_name = {item["name"]: item["share"] for item in res["proportions"]}
    assert by_name["conical_tip"][2] + by_name["main_barrel"][2] + by_name["lead_core"][2] <= 1.0 + 1e-9
    assert by_name["main_barrel"][0] + by_name["rear_end_cap"][0] <= 1.0 + 1e-9

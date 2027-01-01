"""F09: violations name an owner, unreachable repairs are refused, and repeats stop."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest

from shapeforge.assembly_repair import (
    BlockoutLock,
    FailureKind,
    LockedRevision,
    Owner,
    RepairError,
    RepairLoop,
    Severity,
    Stop,
    Violation,
    ViolationError,
    adjacent,
    best_placement,
    blocking,
    changed_pose,
    classify_failure,
    discrete_rolls,
    partition,
    patched_parts,
    reachable,
    repair_packet,
    review_lock,
    route_owner,
    scoped_plan_signature,
    structure_digest,
    unrelated_plan_signature,
)


def violation(**overrides):
    fields = {
        "code": "joint_slide",
        "stage": "compose",
        "elements": ("leg_1",),
        "frame": "world",
        "measured": {"along": "+z"},
        "expected": "the end face meets the seat",
        "tolerance": 0.001,
        "severity": Severity.MANDATORY,
        "owned_by": Owner.COMPOSITION,
        "fields": frozenset({"roll"}),
    }
    fields.update(overrides)
    item = Violation(**fields)
    item.check()
    return item


# --- violation contract ----------------------------------------------------


def test_a_violation_states_every_repair_fact() -> None:
    item = violation()
    text = item.summary()
    assert "measured" in text and "expected" in text and "tolerance" in text
    assert "roll" in text


def test_a_violation_must_name_its_elements() -> None:
    with pytest.raises(ViolationError, match="must name the elements"):
        violation(elements=())


def test_a_violation_must_declare_its_frame() -> None:
    with pytest.raises(ViolationError, match="coordinate frame"):
        violation(frame="")


def test_a_violation_may_not_let_geometry_change_a_joint() -> None:
    """The owner decides which fields a repair can touch."""
    with pytest.raises(ViolationError, match="cannot own"):
        violation(owned_by=Owner.GEOMETRY, fields=frozenset({"roll"}))


def test_a_violation_needs_a_non_negative_tolerance() -> None:
    with pytest.raises(ViolationError, match="non-negative tolerance"):
        violation(tolerance=-1.0)


# --- ownership -------------------------------------------------------------


def test_violations_are_grouped_by_the_pass_that_can_fix_them() -> None:
    items = [
        violation(owned_by=Owner.COMPOSITION, fields=frozenset({"roll"})),
        violation(code="size_mismatch", stage="plan", owned_by=Owner.PLANNING,
                  fields=frozenset({"size_m"}), elements=("seat",)),
        violation(code="profile_closed", stage="geometry", owned_by=Owner.GEOMETRY,
                  fields=frozenset({"base"}), elements=("leg_1",)),
        violation(code="finish_missing", stage="material", owned_by=Owner.MATERIAL,
                  fields=frozenset({"roughness"}), elements=("seat",)),
    ]
    grouped = partition(items)
    assert set(grouped) == {Owner.COMPOSITION, Owner.PLANNING, Owner.GEOMETRY, Owner.MATERIAL}
    assert len(blocking(items)) == 4


def test_only_mandatory_violations_block_a_pass() -> None:
    items = [violation(), violation(code="cosmetic", severity=Severity.RECOMMENDED)]
    assert [item.code for item in blocking(items)] == ["joint_slide"]


# --- reachability ----------------------------------------------------------


def test_a_roll_cannot_move_a_joint_along_its_own_axis() -> None:
    """This is the difference between asking composition and wasting a call."""
    item = violation(measured={"along": "+z", "axis": "+z"})
    assert reachable(item) is False


def test_a_roll_can_move_a_joint_across_the_axis() -> None:
    item = violation(measured={"along": "+x", "axis": "+z"})
    assert reachable(item) is True


def test_planning_work_is_always_reachable() -> None:
    item = violation(owned_by=Owner.PLANNING, fields=frozenset({"size_m"}))
    assert reachable(item) is True


def test_nothing_is_reachable_when_no_pass_owns_it() -> None:
    item = violation(owned_by=Owner.NONE, fields=frozenset())
    assert reachable(item) is False


def test_no_discrete_roll_means_no_repair_by_rotation() -> None:
    item = violation(measured={"along": "+x", "axis": "+z"})
    assert reachable(item, discrete=[]) is False


# --- discrete variants -----------------------------------------------------


def test_only_declared_rolls_are_tried() -> None:
    assert discrete_rolls({"allowed_rolls": [0.0, 1.5]}) == [0.0, 1.5]


def test_a_radial_profile_offers_quarter_turns() -> None:
    rolls = discrete_rolls({"symmetry": "radial"})
    assert rolls == pytest.approx([0.0, 1.5708, 3.1416, 4.7124], abs=1e-3)


def test_a_symmetric_part_offers_no_spin() -> None:
    assert discrete_rolls({}) == [0.0]


def test_variants_are_compared_by_violations_not_by_world_orientation() -> None:
    candidates = [
        {"roll": 0.0, "violations": 3},
        {"roll": 1.5708, "violations": 1},
        {"roll": 3.1416, "violations": 1},
    ]
    chosen = best_placement(candidates, lambda item: int(item["violations"]))
    assert chosen == {"roll": 1.5708, "violations": 1}, "ties keep the first declared variant"


# --- patching --------------------------------------------------------------


def test_a_patch_may_only_touch_the_owners_fields() -> None:
    reply = {"base": {"op": "revolve"}, "mirror": None}
    merged = patched_parts(reply, {"base": {"op": "extrude"}}, {"base"})
    assert merged["base"] == {"op": "extrude"}


def test_a_renamed_field_is_not_a_repair() -> None:
    reply = {"base": {"op": "revolve"}}
    with pytest.raises(RepairError, match="cannot touch"):
        patched_parts(reply, {"method": "mesh"}, {"base"})
    # Swapping the field name for another key is a rename, not a repair.
    with pytest.raises(RepairError, match="cannot touch"):
        patched_parts(reply, {"outline": [[0, 0]]}, {"base"})


def test_identity_and_count_are_not_repair_targets() -> None:
    """Renaming a part or dropping an instance is not a fix."""
    reply = {"part": "leg", "base": {"op": "revolve"}, "instances": ["a", "b"]}
    # Even when the owner nominally owns the field, identity stays protected.
    with pytest.raises(RepairError, match="identity fields"):
        patched_parts(reply, {"part": "leg_2"}, {"part", "base"})
    with pytest.raises(RepairError, match="identity fields"):
        patched_parts(reply, {"instances": ["a"]}, {"instances"})
    # Changing only geometry is a legitimate repair.
    merged = patched_parts(reply, {"base": {"op": "extrude"}}, {"base"})
    assert merged["part"] == "leg" and merged["instances"] == ["a", "b"]


def test_only_touched_neighbours_are_rechecked() -> None:
    graph = {"leg_1": ["seat"], "seat": ["leg_1", "leg_2"]}
    assert adjacent({"x": 1}, ["leg_1"], graph) == ["seat"]


# --- repair loop -----------------------------------------------------------


def test_a_repeated_reply_costs_one_extra_call_not_a_new_round() -> None:
    loop = RepairLoop(budget=3)
    faults = [violation()]
    reply = {"base": {"op": "revolve", "profile": [[0.04, 0.0], [0.04, 1.0]]}}
    first = loop.begin(reply, faults)
    loop.note(first)
    assert loop.stop_for(first) is Stop.REPEATED


def test_a_cosmetically_edited_reply_is_treated_as_the_same_structure() -> None:
    faults = [violation()]
    original = {"purpose": "a metal leg", "base": {"op": "revolve", "profile": [[0.04, 0.0], [0.04, 1.0]]}}
    edited = {"purpose": "a leg made of metal", "base": {"op": "revolve", "profile": [[0.04, 0.0], [0.0400, 1.0]]}}
    assert structure_digest(original, faults) == structure_digest(edited, faults)


def test_alternating_replies_are_reported_as_a_cycle() -> None:
    loop = RepairLoop(budget=5)
    faults = [violation()]
    a = loop.begin({"base": {"op": "revolve", "profile": [[0.04, 0.0]]}}, faults)
    loop.note(a)
    b = loop.begin({"base": {"op": "extrude", "outline": [[0, 0]]}}, faults)
    loop.note(b)
    assert loop.stop_for(a) is Stop.CYCLE


def test_the_budget_stops_the_loop() -> None:
    loop = RepairLoop(budget=1)
    faults = [violation()]
    first = loop.begin({"base": {"op": "revolve", "profile": [[0.04, 0.0]]}}, faults)
    loop.note(first)
    assert loop.stop_for(structure_digest({"base": {"op": "extrude"}}, faults)) is Stop.BUDGET


def test_a_repair_is_accepted_only_when_the_original_fault_is_gone() -> None:
    loop = RepairLoop(budget=3)
    bad = [violation()]
    good: list[Violation] = []
    still_bad = [violation()]
    with pytest.raises(RepairError, match="original violation remains"):
        loop.accept({"base": {}}, still_bad, bad)
    assert loop.accept({"base": {}}, good, bad) == {"base": {}}
    assert loop.last_good == {"base": {}}


def test_a_repair_that_introduces_a_new_mandatory_fault_is_rejected() -> None:
    loop = RepairLoop(budget=3)
    bad = [violation()]
    worse = [violation(code="new_fault", owned_by=Owner.PLANNING,
                      fields=frozenset({"size_m"}), elements=("seat",))]
    with pytest.raises(RepairError, match="introduced new mandatory"):
        loop.accept({"base": {}}, worse, bad)


def test_a_failed_repair_keeps_the_last_good_revision() -> None:
    loop = RepairLoop(budget=3)
    loop.last_good = {"base": {"op": "revolve"}}
    with pytest.raises(RepairError, match="keeping the last accepted"):
        loop.failed(Stop.CYCLE)
    assert loop.last_good == {"base": {"op": "revolve"}}


def test_transport_timeout_and_invalid_reply_are_distinguished() -> None:
    assert {item.value for item in Stop} >= {
        "budget", "refused", "timeout", "invalid", "repeated", "cycle", "fixed",
    }


# --- first-pass lock -------------------------------------------------------


def test_a_later_pass_may_not_move_a_protected_joint_silently() -> None:
    lock = BlockoutLock(joints=("seat->leg_1",), tolerance_m=0.001)
    assert lock.requires_revision({"joints": (("seat->leg_1",), ("seat->leg_2",))}) == ["joints"]
    assert lock.requires_revision({"sizes_m": ({}, {"seat": (1.0, 1.0, 1.0)})}) == []


def test_a_locked_change_needs_an_explicit_revision() -> None:
    lock = BlockoutLock(protected_voids=("under_seat",))
    changes = {"protected_voids": (("under_seat",), ())}
    assert review_lock(lock, changes, approved=False) is LockedRevision.REFUSED
    assert review_lock(lock, changes, approved=True) is LockedRevision.REVISED
    assert review_lock(lock, {}, approved=False) is LockedRevision.KEPT


def test_a_manual_pose_edit_keeps_the_other_instances() -> None:
    poses = {"seat": {"center": (0.0, 0.0, 0.45)}, "leg_1": {"center": (0.2, 0.2, 0.2)}}
    edited = changed_pose(poses, "leg_1", center=(0.25, 0.2, 0.2))
    assert edited["seat"] == poses["seat"]
    assert edited["leg_1"]["center"] == (0.25, 0.2, 0.2)
    with pytest.raises(ViolationError, match="unknown instance"):
        changed_pose(poses, "nope")


# --- FIX-14: failure classification, bounded packets, owner routing, resume -


def test_failure_kinds_stay_distinct() -> None:
    assert classify_failure(error="A1 envelope returned invalid JSON: EOF") is FailureKind.FORMAT_ERROR
    assert classify_failure(source="check_children", error="missing second upright") is FailureKind.REQUIREMENT_CONFLICT
    assert classify_failure(source="composition", error="panel and second interpenetrate") is FailureKind.UNPLACEABLE
    assert classify_failure(error="property is unobservable from this view") is FailureKind.INSUFFICIENT_EVIDENCE
    assert classify_failure(source="budget", outcome="blocked") is FailureKind.BUDGET_EXHAUSTED
    assert classify_failure(error="unfinished A1 detail_method: part_10: node limit 80") is FailureKind.BUDGET_EXHAUSTED
    assert classify_failure(error="unfinished children:legs: depth limit 4") is FailureKind.BUDGET_EXHAUSTED
    assert classify_failure(error="unfinished children:part_13: design limit 12") is FailureKind.BUDGET_EXHAUSTED
    assert classify_failure(error="unfinished children:part_49: instance limit 48") is FailureKind.BUDGET_EXHAUSTED
    assert classify_failure(source="graph_limit", error="too many nodes") is FailureKind.BUDGET_EXHAUSTED
    assert (
        classify_failure(
            source="check_intent",
            error="A1 check_intent reached the model's output token limit",
            outcome="refused",
        )
        is FailureKind.BUDGET_EXHAUSTED
    )
    # FIX-27 (run-u8gz77p7): local validation retry exhaustion is a format error,
    # never a model refusal / requirement conflict or an unplaceable layout.
    assert (
        classify_failure(
            source="A1 proportions: root",
            error=(
                "invalid proportions:root: proportions.1: "
                "Value error, a share is a fraction of the parent's extent, above 0 and at most 1"
            ),
        )
        is FailureKind.FORMAT_ERROR
    )
    assert (
        classify_failure(
            source="A1 proportions: root",
            error=(
                "invalid proportions:root: proportions.1: "
                "Value error, a share is a fraction of the parent's extent, above 0 and at most 1"
            ),
            outcome="refused",
        )
        is FailureKind.FORMAT_ERROR
    )
    assert (
        classify_failure(
            source="A1 proportions: root",
            error="invalid proportions:root: proportions.1.share.0: Input should be less than or equal to 1",
            outcome="refused",
        )
        is FailureKind.FORMAT_ERROR
    )
    assert (
        classify_failure(
            source="relations",
            error="invalid relations:link_0: supported_by needs the minimum supported overlap fraction",
            outcome="refused",
        )
        is FailureKind.FORMAT_ERROR
    )
    assert (
        classify_failure(
            source="A1 construction: root",
            error="A1 construction refused: contradictory dimensions",
            outcome="refused",
        )
        is FailureKind.REQUIREMENT_CONFLICT
    )
    assert route_owner("graph_limit") == "children"
    assert route_owner("check_intent") == "intent"
    assert route_owner("check_construction") == "construction"
    assert route_owner("check_children") == "children"
    assert route_owner("interface") == "interface"
    assert route_owner("relations") == "relations/contact"
    assert route_owner("visual_review", geometry_only=True) == "geometry"


def test_repair_packet_and_scoped_signatures_reject_cosmetic_or_unrelated_edits() -> None:
    packet = repair_packet(
        scope_id="link_0",
        condition="contact normal +x is outside allowed faces",
        expected={"allowed_normals": ["+z"]},
        measured={"normal": "+x"},
        tolerance=0.001,
        allowed_fields=["a", "b"],
        previous={"a": {"normal": "+x", "uv": [0.5, 0.5]}, "b": {"normal": "-z", "uv": [0.5, 0.5]}},
    )
    assert set(packet) >= {"scope_id", "condition", "expected", "measured", "tolerance", "allowed_fields", "previous"}
    assert "previous_plan" not in packet

    base_plan = {
        "name": "bed",
        "size_m": [2.0, 2.0, 1.0],
        "root": "frame",
        "parts": [
            {"id": "frame", "purpose": "oak frame", "size_m": [2.0, 2.0, 0.4]},
            {"id": "pillow", "purpose": "soft pillow", "size_m": [0.6, 0.4, 0.15]},
        ],
        "instances": [{"id": "frame", "part": "frame"}, {"id": "pillow", "part": "pillow"}],
        "joints": [{"a": {"instance": "frame", "normal": "+z", "uv": [0.5, 0.5]},
                    "b": {"instance": "pillow", "normal": "-z", "uv": [0.5, 0.5]}}],
    }
    # Rewording purpose or editing the unrelated frame does not change pillow's scoped signature.
    cosmetic = deepcopy(base_plan)
    cosmetic["parts"][1]["purpose"] = "reworded fluffy pillow"
    assert scoped_plan_signature(base_plan, ["pillow"]) == scoped_plan_signature(cosmetic, ["pillow"])

    unrelated_edit = deepcopy(base_plan)
    unrelated_edit["parts"][0]["size_m"] = [2.2, 2.0, 0.4]
    assert scoped_plan_signature(base_plan, ["pillow"]) == scoped_plan_signature(unrelated_edit, ["pillow"])
    assert unrelated_plan_signature(base_plan, ["pillow"]) != unrelated_plan_signature(unrelated_edit, ["pillow"])


def test_critic_rejection_routes_to_owner_and_rechecks_same_criterion(tmp_path: Path) -> None:
    """FIX-14: check_children routes back to children with bounded repair and re-verifies."""
    from shapeforge.orchestrator import Orchestrator
    from shapeforge.session import SessionStore
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_planning import (
        _DESCRIPTION,
        _GROUP,
        _LINKS,
        _REPLY_INTENT,
        _ROOT,
        _SIZE,
        Decisions,
        _contact,
    )

    incomplete = {"children": [{"name": "plate", "role": "plate", "kind": "part", "count": 1}]}

    class CriticRepairModel(Decisions):
        def __init__(self) -> None:
            super().__init__(
                _REPLY_INTENT, _DESCRIPTION, incomplete,
                _GROUP, _SIZE, _LINKS, {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]},
                _contact(.1), _contact(.9),
            )
            self.repairs: list[dict] = []

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 check_children:"):
                names = {c.get("name") for c in payload.get("children", [])}
                if "frame" not in names:
                    return {"choices": [{"message": {"content": json.dumps({
                        "passed": False, "violated": ["r1"], "discrepancy": "frame group is missing",
                    })}}]}
                return {"choices": [{"message": {"content": json.dumps({"passed": True, "violated": []})}}]}
            if system.startswith("A1 children:") and "repair" in payload:
                self.repairs.append(payload["repair"])
                return {"choices": [{"message": {"content": json.dumps(_ROOT)}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    model = CriticRepairModel()
    result = asyncio.run(Orchestrator(llm_client=model, session_store=SessionStore(tmp_path)).run(
        "Stand", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose", "stop_after": "plan"},
    ))
    assert "error" not in result.metadata, result.metadata.get("error")
    assert len(model.repairs) == 1
    repair = model.repairs[0]
    assert repair["scope_id"] == "root"
    assert "frame group is missing" in repair["condition"]
    assert repair["expected"] and repair["measured"] is not None
    assert "children" in repair["allowed_fields"]
    assert "previous_plan" not in repair
    assert result.metadata["assembly_repair"]["replans"] == 1
    assert result.metadata["assembly_repair"]["rounds"][0]["route"]["target"] == "children"
    assert result.metadata["assembly_repair"]["rounds"][1]["route"]["verified_previous_source"] == "check_children"
    # Upstream intent and construction were reused from round 1, not re-asked.
    assert sum(m[0]["content"].startswith("A1 intent:") for m, _ in model.calls) == 1
    assert sum(m[0]["content"].startswith("A1 construction:") for m, _ in model.calls) == 1


def test_repair_payload_exposes_bounded_fields_and_preserves_last_accepted_on_budget_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FIX-14 acceptance: budget exhaustion preserves last accepted revision and stop reason."""
    from shapeforge.orchestrator import Orchestrator
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import RepairModel

    class ExhaustModel(RepairModel):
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
    model = ExhaustModel("mixed")
    result = asyncio.run(Orchestrator(llm_client=model).run(
        "Low plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True, "quality_profile": "high"},
    ))
    repair_meta = result.metadata["assembly_repair"]
    assert repair_meta["stop_reason"] == Stop.BUDGET.value
    assert repair_meta["failure_kind"] == FailureKind.UNPLACEABLE.value
    saved = repair_meta["last_accepted_revision"]
    assert saved is not None
    assert saved["revision"] and saved["plan"]["parts"]
    assert saved["stage"] in {"blockout", "geometry", "compose", "plan"}
    # Every owner repair packet carried bounded fields without the full plan.
    assert model.repairs
    for packet in model.repairs:
        assert set(packet) >= {"scope_id", "condition", "expected", "measured", "tolerance", "allowed_fields"}
        assert "previous_plan" not in packet


def test_repair_of_one_part_keeps_unrelated_frame_and_support_change_recomputes_dependent_poses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FIX-14 acceptance + item 4: incremental user condition change resumes from first affected node."""
    from shapeforge.orchestrator import Orchestrator
    from shapeforge.session import SessionStore
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import DRAFT, ComposeModel

    monkeypatch.chdir(tmp_path)
    store = SessionStore(tmp_path / "sessions")
    cache = tmp_path / "cache"

    initial_draft = deepcopy(DRAFT)
    initial_draft["size_m"] = [0.6, 0.4, 0.25]
    first_model = ComposeModel(draft=initial_draft)
    first = asyncio.run(Orchestrator(llm_client=first_model, session_store=store).run(
        "plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "assembly_cache_dir": str(cache), "seed": 1},
    ))
    assert "error" not in first.metadata, first.metadata.get("error")
    initial_poses = first.metadata["blockout"]["poses"]

    # 1) Change ONLY a finish condition on panel -> only panel material + compose re-run;
    #    base geometry, base material, panel geometry, and all A1 planning stay cached.
    finish_model = ComposeModel(draft=deepcopy(initial_draft))
    finish_resumed = asyncio.run(Orchestrator(llm_client=finish_model, session_store=store).resume(
        first.session_id, changed={"target": "panel", "color": "crimson"},
    ))
    assert "error" not in finish_resumed.metadata, finish_resumed.metadata.get("error")
    assert "geometry:base" not in finish_model.calls
    assert "geometry:panel" not in finish_model.calls
    assert "material:base" not in finish_model.calls
    assert "material:panel" in finish_model.calls
    assert not any(call.startswith("A1 ") for call in finish_model.calls)
    summary = finish_resumed.metadata["resume_summary"]
    assert summary["first_affected"] == ["surface/panel/material"]
    assert any(item["key"] == "surface/panel/material" and "color" in item["reason"] for item in summary["called"])
    assert any(item["key"] == "build_primary/base/geometry" and item["source"] == "checkpoint"
               and item["reason"] for item in summary["cached"])

    # 2) Change support (`base`) height -> resumes from plan/base/dimensions,
    #    recomputes dependent panel pose, and reuses unaffected panel geometry/material.
    resized_draft = deepcopy(initial_draft)
    resized_draft["parts"][0]["size_m"] = [0.6, 0.4, 0.14]
    resized_model = ComposeModel(draft=resized_draft)
    resized = asyncio.run(Orchestrator(llm_client=resized_model, session_store=store).resume(
        first.session_id, changed={"target": "base", "size_m": [0.6, 0.4, 0.14]},
    ))
    assert "error" not in resized.metadata, resized.metadata.get("error")
    updated_poses = resized.metadata["blockout"]["poses"]
    # Root base is centred at z=0 and grew by +0.09m, so its +z face and panel lifted by +0.045m.
    assert updated_poses["panel"]["center"][2] == pytest.approx(initial_poses["panel"]["center"][2] + 0.045)
    # Unaffected panel geometry & material were reused from checkpoint (0 LLM calls).
    assert "geometry:panel" not in resized_model.calls
    assert "material:panel" not in resized_model.calls
    assert "geometry:base" in resized_model.calls
    resize_summary = resized.metadata["resume_summary"]
    assert resize_summary["first_affected"] == ["plan/base/dimensions"]
    assert any(item["key"] == "build_primary/panel/geometry" and item["source"] in ("disk", "checkpoint")
               and item["reason"] for item in resize_summary["cached"])


def test_unrelated_plan_signature_ignores_anchor_id_renumbering_on_shared_parent() -> None:
    """Splitting a shared affected parent anchor renumbers unaffected anchors a1->a2 without altering geometry."""
    before = {
        "name": "pencil",
        "size_m": [0.008, 0.008, 0.19],
        "root": "barrel",
        "parts": [
            {
                "id": "barrel", "purpose": "main body", "size_m": [0.008, 0.008, 0.14],
                "anchors": [
                    {"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                    {"id": "a1", "position": [0.5, 1.0, 0.5], "normal": "+y"},
                ],
            },
            {"id": "tip", "purpose": "tip", "size_m": [0.008, 0.008, 0.03],
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            {"id": "cap", "purpose": "cap", "size_m": [0.008, 0.008, 0.02],
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "clip", "purpose": "side clip", "size_m": [0.002, 0.002, 0.04],
             "anchors": [{"id": "a0", "position": [0.5, 0.0, 0.5], "normal": "-y"}]},
        ],
        "instances": [
            {"id": "barrel", "part": "barrel"},
            {"id": "tip", "part": "tip"},
            {"id": "cap", "part": "cap"},
            {"id": "clip", "part": "clip"},
        ],
        "joints": [
            {"parent": {"instance": "barrel", "anchor": "a0"}, "child": {"instance": "tip", "anchor": "a0"}},
            {"parent": {"instance": "barrel", "anchor": "a0"}, "child": {"instance": "cap", "anchor": "a0"}},
            {"parent": {"instance": "barrel", "anchor": "a1"}, "child": {"instance": "clip", "anchor": "a0"}},
        ],
    }
    # Repair moves cap onto barrel's +z face -> clip's anchor on barrel renumbers a1 -> a2 with identical geometry.
    after = deepcopy(before)
    after["parts"][0]["anchors"] = [
        {"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
        {"id": "a1", "position": [0.5, 0.5, 1.0], "normal": "+z"},
        {"id": "a2", "position": [0.5, 1.0, 0.5], "normal": "+y"},
    ]
    after["joints"] = [
        {"parent": {"instance": "barrel", "anchor": "a0"}, "child": {"instance": "tip", "anchor": "a0"}},
        {"parent": {"instance": "barrel", "anchor": "a1"}, "child": {"instance": "cap", "anchor": "a0"}},
        {"parent": {"instance": "barrel", "anchor": "a2"}, "child": {"instance": "clip", "anchor": "a0"}},
    ]
    assert unrelated_plan_signature(before, ["tip", "cap"]) == unrelated_plan_signature(after, ["tip", "cap"])

    # Moving the unaffected clip anchor actually changes geometry and MUST change the signature.
    altered_clip = deepcopy(after)
    altered_clip["parts"][0]["anchors"][2] = {"id": "a2", "position": [0.5, 0.0, 0.5], "normal": "-y"}
    assert unrelated_plan_signature(before, ["tip", "cap"]) != unrelated_plan_signature(altered_clip, ["tip", "cap"])

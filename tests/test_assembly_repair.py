"""F09: violations name an owner, unreachable repairs are refused, and repeats stop."""

from __future__ import annotations

import pytest

from shapeforge.assembly_repair import (
    BlockoutLock,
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
    discrete_rolls,
    partition,
    patched_parts,
    reachable,
    review_lock,
    structure_digest,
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

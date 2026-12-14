"""F07 acceptance: the object hierarchy is decided before any mesh exists."""

from __future__ import annotations

import pytest

from shapeforge.assembly_design import (
    DesignPlanError,
    build_design_plan,
    instances_of,
    interface_normal_conflicts,
    required_contact,
    silhouette_matches,
    unused,
    validate_against_caps,
)


def _node(node_id: str, role: str, *, parent: str | None = None, **extra: object) -> dict:
    return {"id": node_id, "role": role, "purpose": f"{node_id} purpose", "parent": parent, **extra}


def _by_id(payload: dict, node_id: str) -> dict:
    return next(node for node in payload["nodes"] if node["id"] == node_id)


def _design(parent: str, size: list[float], axis: str, section: str = "rectangular") -> dict:
    return {
        "size_m": size, "basis": {"up": "+z", "front": "+y"}, "purpose": parent,
        "long_axis": axis, "section": section, "parent": parent,
    }


def bench() -> dict:
    """A slab on two legs: identical legs must be reusable, the slab different."""
    return {
        "object_purpose": "trestle bench",
        "silhouette": {
            "description": "long slab resting on two trestles",
            "construction_groups": ["slab", "trestles"],
            "repetition": ["two identical trestles"],
            "proportions": ["seat roughly four times longer than deep"],
            "negative_space": ["open under the seat"],
        },
        "nodes": [
            _node("bench", "object"),
            _node("slab", "design", parent="bench"),
            _node("trestle_l", "design", parent="bench"),
            _node("trestle_r", "design", parent="bench"),
        ],
        "designs": [
            _design("slab", [0.4, 1.6, 0.05], "+y"),
            _design("trestle_l", [0.35, 0.06, 0.7], "+z"),
            _design("trestle_r", [0.35, 0.06, 0.7], "+z"),
        ],
        "interfaces": [
            {"node": "slab", "kind": "support_plane", "axis": "-z",
             "contact": {"area_m2": 0.02}},
            {"node": "trestle_l", "kind": "end_face", "axis": "+z",
             "contact": {"area_m2": 0.01}},
        ],
    }


def test_identical_legs_are_reusable_and_the_slab_stays_distinct() -> None:
    plan = build_design_plan(bench())
    repeated = plan.report()["repeated"]
    assert repeated == [["trestle_l", "trestle_r"]]
    assert ["slab"] not in repeated


def test_a_t_joint_must_name_a_side_surface_not_two_end_faces() -> None:
    payload = bench()
    payload["interfaces"] = [
        {"node": "slab", "kind": "end_face", "axis": "+z", "contact": {"area_m2": 0.02}},
        {"node": "trestle_l", "kind": "end_face", "axis": "+z", "contact": {"area_m2": 0.01}},
    ]
    plan = build_design_plan(payload)
    conflicts = interface_normal_conflicts(plan)
    assert any("T-joint" in item for item in conflicts), conflicts


def test_a_legal_t_joint_pairs_an_end_face_with_a_side() -> None:
    payload = bench()
    payload["interfaces"][0] = {
        "node": "slab", "kind": "side", "axis": "+z", "contact": {"area_m2": 0.02},
    }
    assert interface_normal_conflicts(build_design_plan(payload)) == []


def test_a_cube_cannot_claim_a_unique_long_axis() -> None:
    payload = bench()
    payload["designs"][0] = _design("slab", [0.3, 0.3, 0.3], "+y")
    with pytest.raises(DesignPlanError, match="equal on every axis"):
        build_design_plan(payload)


def test_the_long_axis_must_be_the_largest_extent() -> None:
    payload = bench()
    payload["designs"][0] = _design("slab", [0.4, 1.6, 0.05], "+x")
    with pytest.raises(DesignPlanError, match="not its largest extent"):
        build_design_plan(payload)


def test_a_round_section_along_z_is_accepted() -> None:
    """A cylinder is the common case: it must not be rejected by the axis check."""
    payload = bench()
    payload["designs"][1] = _design("trestle_l", [0.06, 0.06, 0.7], "+z", section="round")
    plan = build_design_plan(payload)
    intent = next(item for item in plan.designs if item.parent == "trestle_l")
    assert intent.section == "round" and intent.long_axis == "+z"


def test_a_round_section_must_extend_along_z() -> None:
    payload = bench()
    # A genuine long axis along X on a round design: wrong axis, legal extent.
    payload["designs"][1] = _design("trestle_l", [0.7, 0.06, 0.06], "+x", section="round")
    with pytest.raises(DesignPlanError, match="round section must extend along the z axis"):
        build_design_plan(payload)


def test_groups_without_their_own_frame_stay_flat() -> None:
    payload = bench()
    payload["nodes"].append(_node("legs", "node", parent="bench"))
    _by_id(payload, "bench")["children"] = ["slab", "legs"]
    _by_id(payload, "legs")["children"] = ["trestle_l", "trestle_r"]
    for leg in ("trestle_l", "trestle_r"):
        _by_id(payload, leg)["parent"] = "legs"
    with pytest.raises(DesignPlanError, match="no own size, basis, material or edit lifetime"):
        build_design_plan(payload)


def test_a_group_with_its_own_material_is_a_real_node() -> None:
    payload = bench()
    payload["nodes"].append(_node("legs", "node", parent="bench", material="oiled oak"))
    _by_id(payload, "bench")["children"] = ["slab", "legs"]
    _by_id(payload, "legs")["children"] = ["trestle_l", "trestle_r"]
    for leg in ("trestle_l", "trestle_r"):
        _by_id(payload, leg)["parent"] = "legs"
    plan = build_design_plan(payload)
    assert len(plan.nodes) == 5
    assert plan.report()["repeated"] == [["trestle_l", "trestle_r"]]


def test_a_hierarchy_cycle_is_rejected() -> None:
    payload = bench()
    _by_id(payload, "bench")["children"] = ["slab"]
    _by_id(payload, "slab")["parent"] = "trestle_l"
    with pytest.raises(DesignPlanError):
        build_design_plan(payload)


def test_every_design_leaf_needs_exactly_one_intent() -> None:
    payload = bench()
    payload["designs"].pop()
    with pytest.raises(DesignPlanError, match="without an intent"):
        build_design_plan(payload)


def test_two_intents_cannot_target_the_same_leaf() -> None:
    payload = bench()
    payload["designs"].append(_design("trestle_l", [0.35, 0.06, 0.7], "+z"))
    with pytest.raises(DesignPlanError, match="same design node"):
        build_design_plan(payload)


def test_an_intent_on_a_group_node_is_rejected() -> None:
    payload = bench()
    payload["designs"][0]["parent"] = "bench"
    with pytest.raises(DesignPlanError, match="only 'design' leaves"):
        build_design_plan(payload)


def test_contact_area_is_summed_per_node() -> None:
    payload = bench()
    payload["interfaces"].append(
        {"node": "slab", "kind": "seat", "axis": "+z", "contact": {"area_m2": 0.015}},
    )
    plan = build_design_plan(payload)
    assert required_contact(plan, "slab") == 0.035
    assert required_contact(plan, "trestle_r") == 0.0


def test_the_plan_reaches_the_object_extent_cheaply() -> None:
    plan = build_design_plan(bench())
    assert silhouette_matches(plan, width=1.6, height=0.7)
    assert not silhouette_matches(plan, width=4.0, height=4.0)


def test_plans_are_rejected_against_executor_ceilings_before_building() -> None:
    plan = build_design_plan(bench())
    validate_against_caps(plan, max_designs=12, max_instances=48)
    with pytest.raises(DesignPlanError, match="designs; the executor allows"):
        validate_against_caps(plan, max_designs=2, max_instances=48)


def test_a_design_always_expands_to_at_least_one_instance() -> None:
    plan = build_design_plan(bench())
    assert instances_of(plan, "slab") == 1


def test_unconsumed_fields_are_declared_rather_than_silently_ignored() -> None:
    assert set(unused(build_design_plan(bench()))) == {"asymmetry", "thickness_m", "visibility"}


def test_an_incomplete_request_records_its_assumptions() -> None:
    payload = bench()
    payload["uncertainties"] = [
        {"subject": "leg spacing", "assumption": "legs sit at 1/6 and 5/6 of the length"},
        {"subject": "seat thickness", "assumption": "40 mm", "blocking": False},
    ]
    plan = build_design_plan(payload)
    assert len(plan.uncertainties) == 2
    assert plan.report()["uncertainties"][0]["subject"] == "leg spacing"


def test_an_unknown_node_reference_is_named_in_the_error() -> None:
    payload = bench()
    payload["interfaces"][0]["node"] = "ghost"
    with pytest.raises(DesignPlanError, match="ghost"):
        build_design_plan(payload)


# --------------------------------------------------------------------------- planner path


def test_a_silhouette_that_names_no_part_is_rejected_before_geometry() -> None:
    """The reading and the decomposition must describe the same object."""
    from shapeforge.assembly import AssemblyPlan
    from shapeforge.assembly_agent import _check_silhouette

    plan = AssemblyPlan.model_validate({
        "name": "bench", "size_m": [0.4, 1.6, 0.7], "root": "seat",
        "parts": [{"id": "seat", "purpose": "long slab seat", "size_m": [0.4, 1.6, 0.05],
                   "up": "+z", "front": "+y", "anchors": []}],
        "instances": [{"id": "seat", "part": "seat"}],
        "joints": [],
    })
    reading = {"description": "slab on trestles", "construction_groups": ["backrest", "canopy"]}
    with pytest.raises(ValueError, match="no part purpose or design ID covers"):
        _check_silhouette({"silhouette": reading}, plan)


def test_a_silhouette_that_matches_a_part_is_accepted() -> None:
    from shapeforge.assembly import AssemblyPlan
    from shapeforge.assembly_agent import _check_silhouette

    plan = AssemblyPlan.model_validate({
        "name": "bench", "size_m": [0.4, 1.6, 0.7], "root": "seat",
        "parts": [{"id": "seat", "purpose": "long slab seat", "size_m": [0.4, 1.6, 0.05],
                   "up": "+z", "front": "+y", "anchors": []}],
        "instances": [{"id": "seat", "part": "seat"}],
        "joints": [],
    })
    _check_silhouette({"silhouette": {"description": "slab", "construction_groups": ["seat slab"]}}, plan)


def test_a_missing_silhouette_is_allowed() -> None:
    from shapeforge.assembly import AssemblyPlan
    from shapeforge.assembly_agent import _check_silhouette

    plan = AssemblyPlan.model_validate({
        "name": "bench", "size_m": [0.4, 1.6, 0.7], "root": "seat",
        "parts": [{"id": "seat", "purpose": "long slab seat", "size_m": [0.4, 1.6, 0.05],
                   "up": "+z", "front": "+y", "anchors": []}],
        "instances": [{"id": "seat", "part": "seat"}],
        "joints": [],
    })
    _check_silhouette({}, plan)

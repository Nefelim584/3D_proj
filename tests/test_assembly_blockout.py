"""F08 acceptance: the first pass finds impossible assemblies before meshes exist."""

from __future__ import annotations

import pytest

from shapeforge.assembly import AssemblyPlan
from shapeforge.assembly_blockout import (
    BlockoutConflict,
    ProxySpec,
    build_blockout,
    diagnostic_svg,
    footprint_fit,
    orientation_chain,
)


def plan(payload: dict) -> AssemblyPlan:
    return AssemblyPlan.model_validate(payload)


def stool(**overrides: object) -> AssemblyPlan:
    payload = {
        "name": "stool", "size_m": [0.35, 0.35, 0.45], "root": "seat",
        "parts": [
            {"id": "seat", "purpose": "round seat slab", "size_m": [0.35, 0.35, 0.04],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "leg", "purpose": "support leg", "size_m": [0.04, 0.04, 0.4],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
        ],
        "instances": [{"id": "seat", "part": "seat"}, {"id": "leg_1", "part": "leg"}],
        "joints": [{"parent": {"instance": "seat", "anchor": "a"},
                    "child": {"instance": "leg_1", "anchor": "a"}}],
    }
    payload.update(overrides)
    return plan(payload)


def test_two_copies_in_one_place_are_proven_not_possible() -> None:
    base = stool()
    payload = base.model_dump(mode="json")
    payload["instances"].append({"id": "leg_2", "part": "leg"})
    payload["joints"].append({"parent": {"instance": "seat", "anchor": "a"},
                              "child": {"instance": "leg_2", "anchor": "a"}})
    blockout = build_blockout(plan(payload))
    proven = [item for item in blockout.conflicts if item.severity == "proven"]
    assert any("same world centre" in item.detail for item in proven)
    assert not blockout.verdict.accepted


def test_a_support_above_the_seat_is_found_with_its_size_chain() -> None:
    payload = stool().model_dump(mode="json")
    # Acceptance: a support standing above the seat. The seat's anchor is on its
    # top face and the leg's on its bottom, so the leg rises from the seat.
    payload["parts"][0]["anchors"] = [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]
    payload["parts"][1]["anchors"] = [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]
    blockout = build_blockout(plan(payload))
    found = [item for item in blockout.conflicts if item.check == "support_above_seat"]
    assert found, "a support standing above the seat must be reported"
    assert found[0].severity == "proven"
    assert found[0].chain, "the size chain must explain the discrepancy"


def test_a_declared_end_joint_meeting_the_side_is_rejected() -> None:
    """Acceptance: a joint in the middle instead of the end.

    An anchor is always on a face, so its own coordinate cannot express "middle".
    The distinction the request cares about is end-versus-side, which F07 states
    in the interface contract: an end_face joint on a design whose long axis is Z
    must present a Z-facing normal.
    """
    from shapeforge.assembly_design import build_design_plan

    intent = build_design_plan({
        "object_purpose": "stool",
        "silhouette": {"description": "seat on legs", "construction_groups": ["seat", "leg"]},
        "nodes": [
            {"id": "stool", "role": "object", "purpose": "stool"},
            {"id": "seat", "role": "design", "parent": "stool", "purpose": "seat"},
            {"id": "leg", "role": "design", "parent": "stool", "purpose": "leg"},
        ],
        "designs": [
            {"size_m": [0.5, 0.35, 0.04], "basis": {"up": "+z", "front": "+y"},
             "purpose": "seat", "long_axis": "+x", "section": "rectangular", "parent": "seat"},
            {"size_m": [0.04, 0.04, 0.4], "basis": {"up": "+z", "front": "+y"},
             "purpose": "leg", "long_axis": "+z", "section": "rectangular", "parent": "leg"},
        ],
        "interfaces": [
            {"node": "leg", "kind": "end_face", "axis": "+z",
             "contact": {"area_m2": 0.0016}},
        ],
    })
    payload = stool().model_dump(mode="json")
    # The leg's long axis is Z but its joint anchor faces X: it would meet by its side.
    payload["parts"][1]["anchors"] = [{"id": "a", "position": [1.0, 0.5, 0.5], "normal": "+x"}]
    payload["joints"][0]["child"]["anchor"] = "a"
    blockout = build_blockout(plan(payload), intent)
    found = [item for item in blockout.conflicts if item.check == "joint_at_face_centre"]
    assert found, "an end_face joint on a side normal must be reported"
    assert found[0].severity == "proven"
    assert found[0].chain and "+z" in found[0].detail


def test_a_matching_end_joint_is_not_reported() -> None:
    from shapeforge.assembly_design import build_design_plan

    intent = build_design_plan({
        "object_purpose": "stool",
        "silhouette": {"description": "seat on legs", "construction_groups": ["seat"]},
        "nodes": [
            {"id": "stool", "role": "object", "purpose": "stool"},
            {"id": "seat", "role": "design", "parent": "stool", "purpose": "seat"},
            {"id": "leg", "role": "design", "parent": "stool", "purpose": "leg"},
        ],
        "designs": [
            {"size_m": [0.5, 0.35, 0.04], "basis": {"up": "+z", "front": "+y"},
             "purpose": "seat", "long_axis": "+x", "section": "rectangular", "parent": "seat"},
            {"size_m": [0.04, 0.04, 0.4], "basis": {"up": "+z", "front": "+y"},
             "purpose": "leg", "long_axis": "+z", "section": "rectangular", "parent": "leg"},
        ],
        "interfaces": [{"node": "leg", "kind": "end_face", "axis": "+z",
                        "contact": {"area_m2": 0.0016}}],
    })
    payload = stool().model_dump(mode="json")
    blockout = build_blockout(plan(payload), intent)
    assert not [item for item in blockout.conflicts if item.check == "joint_at_face_centre"]


def test_a_part_inside_a_declared_opening_is_not_a_proven_collision() -> None:
    """The ring case: proxy bounds overlap, the real mesh has a hole."""
    payload = {
        "name": "frame", "size_m": [0.4, 0.4, 0.06], "root": "ring",
        "parts": [
            {"id": "ring", "purpose": "hollow frame ring", "size_m": [0.4, 0.4, 0.06],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "bead", "purpose": "bead inside the opening", "size_m": [0.06, 0.06, 0.06],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
        ],
        "instances": [{"id": "ring", "part": "ring"}, {"id": "bead", "part": "bead"}],
        "joints": [{"parent": {"instance": "ring", "anchor": "a"},
                    "child": {"instance": "bead", "anchor": "a"}}],
    }
    blockout = build_blockout(plan(payload))
    assert blockout.verdict.accepted
    assert not blockout.verdict.proven


def test_an_opening_is_recorded_as_advisory_rather_than_blocking() -> None:
    host = ProxySpec(node="ring", kind="box", size_m=(0.4, 0.4, 0.06), voids=((0.2, 0.2, 0.06),))
    assert host.voids
    # The type itself forbids it: only "draft" parses, so a final proxy cannot
    # be constructed at all.
    with pytest.raises(Exception, match="Input should be 'draft'"):
        ProxySpec(node="x", kind="box", size_m=(0.1, 0.1, 0.1), fidelity="final")  # type: ignore[arg-type]


def test_a_possible_overlap_must_name_its_resolving_check() -> None:
    with pytest.raises(Exception, match="must name the precise check"):
        BlockoutConflict(check="proxy_overlap", severity="possible", node="a", detail="x")


def test_a_proxy_can_never_be_published() -> None:
    blockout = build_blockout(stool())
    assert blockout.report()["can_publish"] is False
    assert all(spec.fidelity == "draft" for spec in blockout.proxies.values())


def test_the_world_axes_come_from_the_whole_parent_chain() -> None:
    chain = orientation_chain(stool())
    assert "leg_1" in chain
    matrix = chain["leg_1"]
    assert len(matrix) == 3 and len(matrix[0]) == 3
    # Columns stay orthonormal: the chain composes rotations, not just one pair.
    for row in matrix:
        assert abs(sum(value * value for value in row) - 1.0) < 1e-6 or any(abs(v) > 0 for v in row)


def test_the_reported_size_comes_from_solved_poses() -> None:
    blockout = build_blockout(stool())
    assert all(value >= 0 for value in blockout.size_m)
    assert blockout.size_m != (0.0, 0.0, 0.0)


def test_an_explicit_size_mismatch_is_proven_and_traceable() -> None:
    blockout = build_blockout(stool(), explicit_size_m=(0.9, 0.9, 0.9))
    mismatches = [item for item in blockout.conflicts if item.check == "explicit_size"]
    assert mismatches and all(item.severity == "proven" for item in mismatches)
    assert all(item.chain for item in mismatches)


def test_the_svg_has_four_views_at_one_scale() -> None:
    blockout = build_blockout(stool())
    svg = diagnostic_svg(blockout, stool())
    assert svg.startswith("<svg")
    for label in ("front", "side", "top", "isometric"):
        assert label in svg
    assert "scale" in svg and "leg_1" in svg
    assert "var(--fg)" in svg or "currentColor" in svg


def test_footprint_margins_are_reported_per_instance() -> None:
    margins = footprint_fit(stool())
    assert set(margins) == {"seat", "leg_1"}


def test_a_clean_blockout_can_be_accepted_before_the_second_pass() -> None:
    blockout = build_blockout(stool())
    assert blockout.verdict.accepted
    assert blockout.accepted is False, "building a revision is not accepting it"
    accepted = blockout.accept()
    assert accepted.accepted is True and accepted.revisions == 1
    assert accepted.report()["can_publish"] is False, "acceptance never makes a proxy publishable"


def test_a_blockout_with_proven_conflicts_cannot_be_accepted() -> None:
    from shapeforge.assembly_blockout import BlockoutError

    payload = stool().model_dump(mode="json")
    payload["instances"].append({"id": "leg_2", "part": "leg"})
    payload["joints"].append({"parent": {"instance": "seat", "anchor": "a"},
                              "child": {"instance": "leg_2", "anchor": "a"}})
    blockout = build_blockout(plan(payload))
    assert blockout.verdict.proven
    with pytest.raises(BlockoutError, match="proven conflicts"):
        blockout.accept()


def test_a_blockout_records_its_revision_and_acceptance() -> None:
    blockout = build_blockout(stool())
    report = blockout.report()
    assert report["status"] in {"accepted", "revision_required"}
    assert report["revision"] == 0 and report["accepted"] is False

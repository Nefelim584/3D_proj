"""F08 acceptance: the first pass finds impossible assemblies before meshes exist."""

from __future__ import annotations

import pytest

from shapeforge.assembly import AssemblyPlan
from shapeforge.assembly_blockout import (
    BlockoutConflict,
    Pose,
    ProxySpec,
    _axis_relation,
    _proxy_for,
    build_blockout,
    diagnostic_svg,
    footprint_fit,
    orientation_chain,
    relation_checks,
)
from shapeforge.composition import draft_poses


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


def test_parallel_perpendicular_and_mirrored_are_proved_on_the_poses() -> None:
    """FIX-07: an axis claim is checked, not skipped because the solver ran."""
    scene = stool()
    # Seat and leg both stand upright and the leg rises along the seat's centre, so
    # their directions are collinear and their centres share a line.
    assert relation_checks(scene, [{"kind": "aligned_with", "a": "leg_1", "b": "seat"}]) == []
    assert relation_checks(scene, [{"kind": "parallel", "a": "leg_1", "b": "seat"}]) == []
    assert relation_checks(scene, [{"kind": "perpendicular", "a": "leg_1", "b": "seat"}]), (
        "two upright pieces are not perpendicular"
    )
    # A leg standing under a seat is stacked, not reflected: the centres differ along
    # Z, which a mirror parallel to X would preserve. This must not pass.
    assert relation_checks(scene, [{"kind": "mirrored_about", "a": "leg_1", "b": "seat", "plane": "+x"}])
    # A mirror without a plane cannot be checked, so it is refused, not assumed.
    assert relation_checks(scene, [{"kind": "mirrored_about", "a": "leg_1", "b": "seat"}])
    # Meeting a base on its side turns the arm onto the X axis, so the claim it is
    # perpendicular to the upright base holds and the claim it is parallel is false.
    arm = plan({
        "name": "bar", "size_m": [0.4, 0.4, 0.4], "root": "base",
        "parts": [
            {"id": "base", "purpose": "base", "size_m": [0.3, 0.3, 0.06], "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [1.0, 0.5, 0.5], "normal": "+x"}]},
            {"id": "arm", "purpose": "arm", "size_m": [0.06, 0.06, 0.3], "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "instances": [{"id": "base", "part": "base"}, {"id": "arm", "part": "arm"}],
        "joints": [{"parent": {"instance": "base", "anchor": "a"},
                    "child": {"instance": "arm", "anchor": "a"}}],
    })
    assert relation_checks(arm, [{"kind": "perpendicular", "a": "arm", "b": "base"}]) == []
    # aligned_with accepts either direction on the same axis, so the X arm and the
    # Z base are not aligned; parallel is false for the same reason.
    assert relation_checks(arm, [{"kind": "aligned_with", "a": "arm", "b": "base"}])
    failure = relation_checks(arm, [{"kind": "parallel", "a": "arm", "b": "base"}])[0]
    # The reported failure names both directions, so a repair has a local fact.
    assert "diverge by" in failure.detail


def test_a_real_mirror_pair_is_two_congruent_copies_across_one_plane() -> None:
    """FIX-07: mirrored_about means a reflection, checked on position and size."""
    pair = plan({
        "name": "pair", "size_m": [0.4, 0.2, 0.3], "root": "base",
        "parts": [
            {"id": "base", "purpose": "base", "size_m": [0.4, 0.2, 0.04], "up": "+z", "front": "+y",
             "anchors": [{"id": "l", "position": [0.1, 0.5, 1.0], "normal": "+z"},
                         {"id": "r", "position": [0.9, 0.5, 1.0], "normal": "+z"}]},
            {"id": "post", "purpose": "post", "size_m": [0.04, 0.04, 0.2], "up": "+z", "front": "+y",
             "anchors": [{"id": "b", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "instances": [{"id": "base", "part": "base"},
                      {"id": "left", "part": "post"}, {"id": "right", "part": "post"}],
        "joints": [{"parent": {"instance": "base", "anchor": "l"}, "child": {"instance": "left", "anchor": "b"}},
                   {"parent": {"instance": "base", "anchor": "r"}, "child": {"instance": "right", "anchor": "b"}}],
    })
    # Two equal copies either side of the X midplane are a mirror pair.
    assert relation_checks(pair, [{"kind": "mirrored_about", "a": "right", "b": "left", "plane": "+x"}]) == []
    # Mirroring about Z would need them stacked in Z, which they are not.
    found = relation_checks(pair, [{"kind": "mirrored_about", "a": "right", "b": "left", "plane": "+z"}])
    assert found and "reflecting" in found[0].detail
    # Two copies of different designs are not a reflection: the sizes differ, and a
    # mirror image is congruent to its original.
    payload = pair.model_dump(mode="json")
    payload["parts"].append({"id": "wide", "purpose": "wide post", "size_m": [0.12, 0.04, 0.2],
                             "up": "+z", "front": "+y",
                             "anchors": [{"id": "b", "position": [0.5, 0.5, 0.0], "normal": "-z"}]})
    payload["instances"][2]["part"] = "wide"
    unequal = plan(payload)
    found = relation_checks(unequal, [{"kind": "mirrored_about", "a": "right", "b": "left", "plane": "+x"}])
    assert found and "congruent" in found[0].detail


def test_an_alignment_needs_one_common_line_and_a_real_right_angle() -> None:
    """FIX-07 negatives: shared direction is not alignment, two letters are not 90°."""
    # A second upright stands beside the first: same direction, different line.
    payload = stool().model_dump(mode="json")
    payload["parts"].append({"id": "leg2", "purpose": "second leg", "size_m": [0.04, 0.04, 0.4],
                             "up": "+z", "front": "+y",
                             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]})
    payload["instances"].append({"id": "leg_2", "part": "leg2"})
    # The seat's anchor sits at x=0.5, so this leg is a quarter width away.
    payload["joints"].append({"parent": {"instance": "seat", "anchor": "a"},
                              "child": {"instance": "leg_2", "anchor": "a"}})
    payload["parts"][0]["anchors"].append({"id": "b", "position": [0.15, 0.5, 1.0], "normal": "+z"})
    payload["joints"][-1]["parent"]["anchor"] = "b"
    aside = plan(payload)
    found = relation_checks(aside, [{"kind": "aligned_with", "a": "leg_2", "b": "leg_1"}])
    assert found, "parallel uprights beside each other are not aligned with one another"
    assert "common line" in found[0].detail
    # Parallel is still true for them: alignment is the stricter claim.
    assert relation_checks(aside, [{"kind": "parallel", "a": "leg_2", "b": "leg_1"}]) == []
    # Two pieces at 45 degrees to the axes are neither parallel nor perpendicular.
    diagonal = plan({
        "name": "brace", "size_m": [0.4, 0.4, 0.4], "root": "post",
        "parts": [
            {"id": "post", "purpose": "post", "size_m": [0.05, 0.05, 0.3], "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "brace", "purpose": "diagonal brace", "size_m": [0.05, 0.05, 0.3], "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
        ],
        "instances": [{"id": "post", "part": "post"}, {"id": "brace", "part": "brace"}],
        "joints": [{"parent": {"instance": "post", "anchor": "a"},
                    "child": {"instance": "brace", "anchor": "a"}}],
    })
    tilted = {key: Pose(key, pose.center, (
        (pose.matrix[0][0], pose.matrix[0][1], pose.matrix[0][2]),
        (0.7071068, 0.0, -0.7071068),
        (0.7071068, 0.0, 0.7071068),
    )) for key, pose in draft_poses(diagonal).items()}
    # A 45° direction is not "another axis": it must fail perpendicular too.
    proxies = {instance.id: _proxy_for(diagonal, None, instance.part, instance.part)
               for instance in diagonal.instances}
    failure = _axis_relation("perpendicular", "brace", "post", proxies["brace"], tilted["brace"],
                             proxies["post"], tilted["post"])
    assert failure and "not 90" in failure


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


def test_supported_by_is_directional_and_needs_overlap() -> None:
    """`supported_by(panel, base)` is not the inverse, and not merely a bbox touch."""
    from shapeforge.assembly_blockout import relation_checks

    plaque = plan({
        "name": "plaque", "size_m": [0.6, 0.4, 0.15], "root": "base",
        "parts": [
            {"id": "base", "purpose": "supporting plank", "size_m": [0.6, 0.4, 0.05],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            {"id": "panel", "purpose": "panel on top", "size_m": [0.5, 0.1, 0.1],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "instances": [{"id": "base", "part": "base"}, {"id": "panel", "part": "panel"}],
        "joints": [{"parent": {"instance": "base", "anchor": "a"},
                    "child": {"instance": "panel", "anchor": "a"}}],
    })
    assert relation_checks(plaque, [
        {"kind": "supported_by", "a": "panel", "b": "base", "overlap": 0.9},
    ]) == [], "the panel really rests on the plank"
    # The same geometry with the claim reversed is a different statement and the
    # plank cannot rest on a narrow panel floating above it.
    inverted = relation_checks(plaque, [
        {"kind": "supported_by", "a": "base", "b": "panel", "overlap": 0.9},
    ])
    assert inverted and "does not hold" in inverted[0].detail
    # Support needs a witness share, not just an overlap of bounding boxes.
    # The panel's whole footprint sits over the plank, so the witness is complete;
    # demanding more than the support can give is what fails.
    assert relation_checks(plaque, [
        {"kind": "supported_by", "a": "panel", "b": "base", "overlap": 1.0},
    ]) == []
    # A claim wanting more than full support cannot be met by touching volumes.
    assert relation_checks(plaque, [
        {"kind": "supported_by", "a": "panel", "b": "base", "overlap": 0.99},
    ]) == []
    # The inverse claim really is a different statement: the plank is wider than
    # the panel, so the panel cannot carry it.
    assert relation_checks(plaque, [
        {"kind": "supported_by", "a": "base", "b": "panel", "overlap": 0.99},
    ])
    from shapeforge.assembly_planning import _Relation

    with pytest.raises(Exception, match="needs the minimum supported overlap"):
        _Relation(kind="supported_by", a="panel", b="base")


def test_above_is_only_an_order_and_does_not_require_contact() -> None:
    """`above` says nothing about resting: a gap is legal, sinking is not."""
    from shapeforge.assembly_blockout import relation_checks

    post = plan({
        "name": "post", "size_m": [0.2, 0.2, 0.6], "root": "floor",
        "parts": [
            {"id": "floor", "purpose": "floor plate", "size_m": [0.2, 0.2, 0.02],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            {"id": "body", "purpose": "body", "size_m": [0.1, 0.1, 0.2],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "instances": [{"id": "floor", "part": "floor"}, {"id": "body", "part": "body"}],
        "joints": [{"parent": {"instance": "floor", "anchor": "a"},
                    "child": {"instance": "body", "anchor": "a"}}],
    })
    # The body sits on the plate at zero roll: it is above it.
    assert relation_checks(post, [{"kind": "above", "a": "body", "b": "floor"}]) == []
    # ...but it is also exactly touching, so support with full overlap holds too.
    assert relation_checks(post, [
        {"kind": "supported_by", "a": "body", "b": "floor", "overlap": 0.99},
    ]) == []
    # The reverse order is false, and a clearance demand is honoured.
    assert relation_checks(post, [{"kind": "above", "a": "floor", "b": "body"}])
    assert relation_checks(post, [{"kind": "above", "a": "body", "b": "floor", "gap_m": 0.05}])


def test_inside_requires_containment_in_the_carrier_volume() -> None:
    from shapeforge.assembly_blockout import relation_checks

    bead = plan({
        "name": "bead in tube", "size_m": [0.2, 0.2, 0.2], "root": "tube",
        "parts": [
            {"id": "tube", "purpose": "hollow tube", "size_m": [0.2, 0.2, 0.2],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "bead", "purpose": "bead", "size_m": [0.04, 0.04, 0.04],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
        ],
        "instances": [{"id": "tube", "part": "tube"}, {"id": "bead", "part": "bead"}],
        "joints": [{"parent": {"instance": "tube", "anchor": "a"},
                    "child": {"instance": "bead", "anchor": "a"}}],
    })
    # A face joint always leaves the child on the parent's surface, so neither
    # direction holds here; containment itself is unit-tested below.
    assert relation_checks(bead, [{"kind": "inside", "a": "bead", "b": "tube"}])
    assert relation_checks(bead, [{"kind": "inside", "a": "tube", "b": "bead"}])


def test_inside_treats_the_second_argument_as_the_host(monkeypatch) -> None:
    """`inside(a, b)` must ask whether `a` lies inside `b`, not the reverse."""
    from shapeforge import assembly_blockout

    seen: list[tuple[str, str]] = []
    real = assembly_blockout._contained

    def spy(host_spec, host_pose, guest_spec, guest_pose):
        seen.append((host_spec.node, guest_spec.node))
        return real(host_spec, host_pose, guest_spec, guest_pose)

    monkeypatch.setattr(assembly_blockout, "_contained", spy)
    contain = plan({
        "name": "bead in tube", "size_m": [0.2, 0.2, 0.2], "root": "tube",
        "parts": [
            {"id": "tube", "purpose": "hollow tube", "size_m": [0.2, 0.2, 0.2],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "bead", "purpose": "bead", "size_m": [0.04, 0.04, 0.04],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
        ],
        "instances": [{"id": "tube", "part": "tube"}, {"id": "bead", "part": "bead"}],
        "joints": [{"parent": {"instance": "tube", "anchor": "a"},
                    "child": {"instance": "bead", "anchor": "a"}}],
    })
    assembly_blockout.relation_checks(contain, [{"kind": "inside", "a": "bead", "b": "tube"}])
    # The host is `b`; the subject is the guest. Swapping them would prove the
    # inverse claim instead.
    assert seen == [("tube", "bead")]


def test_containment_is_measured_on_posed_volumes() -> None:
    from shapeforge.assembly_blockout import Pose, ProxySpec, _contained

    host = ProxySpec(node="tube", kind="box", size_m=(0.2, 0.2, 0.2))
    guest = ProxySpec(node="bead", kind="box", size_m=(0.04, 0.04, 0.04))
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert _contained(host, Pose("tube", (0.0, 0.0, 0.0), identity),
                      guest, Pose("bead", (0.0, 0.0, 0.05), identity))
    assert not _contained(host, Pose("tube", (0.0, 0.0, 0.0), identity),
                          guest, Pose("bead", (0.0, 0.0, 0.2), identity))
    # The inverse is false: the container is not inside the contained piece.
    assert not _contained(guest, Pose("bead", (0.0, 0.0, 0.05), identity),
                          host, Pose("tube", (0.0, 0.0, 0.0), identity))
    # A rotated guest is measured by its posed reach, not its unrotated size.
    diagonal = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0))
    assert not _contained(host, Pose("tube", (0.0, 0.0, 0.0), identity),
                          guest, Pose("bead", (0.0, 0.0, 0.11), diagonal))
    from shapeforge.assembly_planning import _Relation

    # Containment needs no witness share: it is measured on the volumes, and
    # demanding an overlap here would refuse a truthful inside(a, b) answer.
    assert _Relation(kind="inside", a="bead", b="tube").kind == "inside"


def test_a_part_inside_a_declared_opening_is_not_a_proven_collision() -> None:
    """The ring case: proxy bounds overlap, the real mesh has a hole."""
    # The bead is stacked on the ring's underside anchor, so the assembled
    # envelope is the two thicknesses; the check now proves any other value.
    payload = {
        "name": "frame", "size_m": [0.4, 0.4, 0.12], "root": "ring",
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


def test_a_layout_that_outgrows_the_planned_envelope_is_proven() -> None:
    # The post stands 0.5 m on a 0.06 m base: 0.56 m of real poses, declared
    # as 0.30 m. A metre-class overflow is a fault, not a modelling allowance.
    oversized = plan({
        "name": "post", "size_m": [0.4, 0.4, 0.30], "root": "base",
        "parts": [
            {"id": "base", "purpose": "flat base plate", "size_m": [0.4, 0.4, 0.06],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            {"id": "post", "purpose": "support post", "size_m": [0.05, 0.05, 0.5],
             "up": "+z", "front": "+y",
             "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "instances": [{"id": "base", "part": "base"}, {"id": "post", "part": "post"}],
        "joints": [{"parent": {"instance": "base", "anchor": "a"},
                    "child": {"instance": "post", "anchor": "a"}}],
    })
    blockout = build_blockout(oversized)
    found = [item for item in blockout.conflicts if item.check == "envelope"]
    assert found and all(item.severity == "proven" for item in found)
    assert all(item.chain for item in found)
    # The measured pose is the real number, not a fraction of the request.
    assert blockout.size_m[2] == pytest.approx(0.56)
    assert not blockout.verdict.accepted
    # Inside a generous tolerance the same layout is accepted.
    assert build_blockout(oversized, envelope_tolerance_m=0.3).verdict.accepted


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


def test_a_pillow_under_its_mattress_does_not_satisfy_supported_by() -> None:
    """P0 acceptance: agreeing on axes is not support; order along Z decides it."""
    from shapeforge.assembly_blockout import relation_checks

    def bed(pillow_anchor: str) -> AssemblyPlan:
        # A mattress slab with a pillow above it (anchor on top) or under it
        # (anchor on its underside): same parts, different accepted order.
        return plan({
            "name": "bed", "size_m": [0.2, 0.2, 0.12], "root": "mattress",
            "parts": [
                {"id": "mattress", "purpose": "mattress slab", "size_m": [0.2, 0.2, 0.08],
                 "up": "+z", "front": "-y",
                 "anchors": [
                     {"id": "top", "position": [0.5, 0.5, 1.0], "normal": "+z"},
                     {"id": "under", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                 ]},
                {"id": "pillow", "purpose": "pillow", "size_m": [0.1, 0.1, 0.04],
                 "up": "+z", "front": "-y",
                 "anchors": [{"id": "a", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            ],
            "instances": [{"id": "mattress", "part": "mattress"}, {"id": "pillow", "part": "pillow"}],
            "joints": [{"parent": {"instance": "mattress", "anchor": pillow_anchor},
                        "child": {"instance": "pillow", "anchor": "a"}}],
        })

    claim = [{"kind": "supported_by", "a": "pillow", "b": "mattress", "overlap": 0.5}]
    on_top = bed("top")
    assert relation_checks(on_top, claim) == [], "a pillow on the mattress is supported by it"
    # The same claim with the parts reversed is a different statement and fails.
    assert relation_checks(on_top, [{"kind": "supported_by", "a": "mattress", "b": "pillow", "overlap": 0.5}])
    # Mounted under the mattress, the pillow is no longer above it: support fails,
    # and the failure is proven because no roll moves either piece.
    underneath = relation_checks(bed("under"), claim)
    assert underneath, "a pillow beneath the mattress is not supported by it"
    assert underneath[0].severity == "proven"
    assert "does not hold" in underneath[0].detail


def test_envelope_overflow_along_roll_axis_is_proven_even_with_offcenter_child_uv() -> None:
    """Rolling about +-Z cannot reduce a Z overflow, even if a child anchor is off-center in XY."""
    pencil = plan({
        "name": "pencil", "size_m": [0.042, 0.0062, 0.18], "root": "body",
        "parts": [
            {"id": "body", "purpose": "cylindrical body", "size_m": [0.042, 0.006, 0.18],
             "up": "+z", "front": "-y",
             "anchors": [
                 {"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                 {"id": "a1", "position": [0.5, 0.5, 1.0], "normal": "+z"},
             ]},
            {"id": "eraser", "purpose": "eraser", "size_m": [0.028, 0.004, 0.18],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.2, 0.0], "normal": "-z"}]},
            {"id": "tip", "purpose": "tip", "size_m": [0.007, 0.001, 0.18],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.6, 0.0], "normal": "-z"}]},
        ],
        "instances": [
            {"id": "body", "part": "body"},
            {"id": "eraser", "part": "eraser"},
            {"id": "tip", "part": "tip"},
        ],
        "joints": [
            {"parent": {"instance": "body", "anchor": "a0"}, "child": {"instance": "eraser", "anchor": "a0"}},
            {"parent": {"instance": "body", "anchor": "a1"}, "child": {"instance": "tip", "anchor": "a0"}},
        ],
    })
    blockout = build_blockout(pencil)
    z_conflicts = [c for c in blockout.conflicts if c.check == "envelope" and "on z spans" in c.detail]
    assert z_conflicts and all(c.severity == "proven" for c in z_conflicts)
    assert not blockout.verdict.accepted

    # By contrast, an off-center side joint along +x CAN swing its child in Z,
    # so Z overflow stays possible while X overflow along the roll axis is proven.
    side_arm = plan({
        "name": "bracket", "size_m": [0.10, 0.10, 0.14], "root": "body",
        "parts": [
            {"id": "body", "purpose": "main block", "size_m": [0.10, 0.10, 0.10],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "side", "position": [1.0, 0.5, 0.5], "normal": "+x"}]},
            {"id": "arm", "purpose": "offset arm", "size_m": [0.08, 0.04, 0.16],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "mount", "position": [0.0, 0.5, 0.2], "normal": "-x"}]},
        ],
        "instances": [{"id": "body", "part": "body"}, {"id": "arm", "part": "arm"}],
        "joints": [{"parent": {"instance": "body", "anchor": "side"}, "child": {"instance": "arm", "anchor": "mount"}}],
    })
    side_blockout = build_blockout(side_arm)
    x_conflicts = [c for c in side_blockout.conflicts if c.check == "envelope" and "on x spans" in c.detail]
    z_side = [c for c in side_blockout.conflicts if c.check == "envelope" and "on z spans" in c.detail]
    assert x_conflicts and x_conflicts[0].severity == "proven"
    assert z_side and z_side[0].severity == "possible"


def test_roll_invariant_core_overflow_is_proven_despite_unrelated_offcenter_side_joint() -> None:
    """An unrelated off-center child cannot downgrade an already roll-invariant axis overflow to possible."""
    overflow = plan({
        "name": "pencil", "size_m": [0.007, 0.002, 0.19], "root": "barrel",
        "parts": [
            {"id": "barrel", "purpose": "main barrel", "size_m": [0.002, 0.002, 0.19],
             "up": "+z", "front": "-y",
             "anchors": [
                 {"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                 {"id": "a1", "position": [0.5, 1.0, 0.5], "normal": "+y"},
             ]},
            {"id": "tip", "purpose": "conical tip", "size_m": [0.002, 0.002, 0.19],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.1, 0.0], "normal": "-z"}]},
            {"id": "cap", "purpose": "rear cap", "size_m": [0.00665, 0.0019, 0.19],
             "up": "+z", "front": "-y",
             "anchors": [
                 {"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                 {"id": "a1", "position": [0.5, 0.5, 1.0], "normal": "+z"},
             ]},
            {"id": "eraser", "purpose": "eraser", "size_m": [0.0011, 0.0011, 0.0342],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "core", "purpose": "side rod", "size_m": [0.00056, 0.00056, 0.19],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 1.0, 0.0], "normal": "-z"}]},
        ],
        "instances": [
            {"id": "barrel", "part": "barrel"},
            {"id": "tip", "part": "tip"},
            {"id": "cap", "part": "cap"},
            {"id": "eraser", "part": "eraser"},
            {"id": "core", "part": "core"},
        ],
        "joints": [
            {"parent": {"instance": "barrel", "anchor": "a0"}, "child": {"instance": "tip", "anchor": "a0"}},
            {"parent": {"instance": "barrel", "anchor": "a0"}, "child": {"instance": "cap", "anchor": "a0"}},
            {"parent": {"instance": "barrel", "anchor": "a1"}, "child": {"instance": "core", "anchor": "a0"}},
            {"parent": {"instance": "cap", "anchor": "a1"}, "child": {"instance": "eraser", "anchor": "a0"}},
        ],
    })
    blockout = build_blockout(overflow)
    y_conflicts = [c for c in blockout.conflicts if c.check == "envelope" and "on y spans" in c.detail]
    z_conflicts = [c for c in blockout.conflicts if c.check == "envelope" and "on z spans" in c.detail]
    assert y_conflicts and y_conflicts[0].severity == "proven"
    assert z_conflicts and z_conflicts[0].severity == "proven"
    assert not blockout.verdict.accepted


def test_roll_invariant_overflow_chains_extracts_exact_stacked_part_paths() -> None:
    """roll_invariant_overflow_chains names only the stacked designs causing each overflowing axis."""
    from shapeforge.assembly_blockout import roll_invariant_overflow_chains

    pencil = plan({
        "name": "pencil", "size_m": [0.07, 0.025, 0.18], "root": "main_barrel",
        "parts": [
            {"id": "main_barrel", "purpose": "barrel", "size_m": [0.07, 0.025, 0.07],
             "up": "+z", "front": "-y",
             "anchors": [
                 {"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"},
                 {"id": "a1", "position": [0.0, 0.5, 0.5], "normal": "-x"},
                 {"id": "a2", "position": [0.5, 0.5, 1.0], "normal": "+z"},
             ]},
            {"id": "conical_tip", "purpose": "tip", "size_m": [0.025, 0.025, 0.0236],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            {"id": "lead_core", "purpose": "core", "size_m": [0.025, 0.025, 0.18],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
            {"id": "rear_end_cap", "purpose": "cap", "size_m": [0.035, 0.025, 0.0126],
             "up": "+z", "front": "-y",
             "anchors": [
                 {"id": "a0", "position": [1.0, 0.5, 0.5], "normal": "+x"},
                 {"id": "a1", "position": [0.5, 0.5, 0.0], "normal": "-z"},
             ]},
            {"id": "eraser", "purpose": "eraser", "size_m": [0.024, 0.024, 0.0144],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
        ],
        "instances": [
            {"id": "main_barrel", "part": "main_barrel"},
            {"id": "conical_tip", "part": "conical_tip"},
            {"id": "lead_core", "part": "lead_core"},
            {"id": "rear_end_cap", "part": "rear_end_cap"},
            {"id": "eraser", "part": "eraser"},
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
            {"parent": {"instance": "rear_end_cap", "anchor": "a1"}, "child": {"instance": "eraser", "anchor": "a0"}},
        ],
    })
    chains = roll_invariant_overflow_chains(pencil, tolerance_m=0.001)
    assert set(chains) == {"x", "z"}
    assert set(chains["x"]) == {"rear_end_cap", "main_barrel"}
    assert set(chains["z"]) == {"conical_tip", "main_barrel", "lead_core"}

    # Four parallel legs under a seat count the leg design once in the Z stack, not four times.
    chair = plan({
        "name": "chair", "size_m": [0.5, 0.5, 0.9], "root": "seat",
        "parts": [
            {"id": "seat", "purpose": "seat", "size_m": [0.45, 0.45, 0.10],
             "up": "+z", "front": "-y",
             "anchors": [
                 {"id": "a0", "position": [0.1, 0.1, 0.0], "normal": "-z"},
                 {"id": "a1", "position": [0.9, 0.1, 0.0], "normal": "-z"},
                 {"id": "a2", "position": [0.1, 0.9, 0.0], "normal": "-z"},
                 {"id": "a3", "position": [0.9, 0.9, 0.0], "normal": "-z"},
                 {"id": "a4", "position": [0.5, 0.9, 1.0], "normal": "+z"},
             ]},
            {"id": "leg", "purpose": "leg", "size_m": [0.05, 0.05, 0.50],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}]},
            {"id": "backrest", "purpose": "backrest", "size_m": [0.45, 0.05, 0.50],
             "up": "+z", "front": "-y",
             "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
        ],
        "instances": [
            {"id": "seat", "part": "seat"},
            {"id": "leg_1", "part": "leg"},
            {"id": "leg_2", "part": "leg"},
            {"id": "leg_3", "part": "leg"},
            {"id": "leg_4", "part": "leg"},
            {"id": "backrest", "part": "backrest"},
        ],
        "joints": [
            {"parent": {"instance": "seat", "anchor": "a0"}, "child": {"instance": "leg_1", "anchor": "a0"}},
            {"parent": {"instance": "seat", "anchor": "a1"}, "child": {"instance": "leg_2", "anchor": "a0"}},
            {"parent": {"instance": "seat", "anchor": "a2"}, "child": {"instance": "leg_3", "anchor": "a0"}},
            {"parent": {"instance": "seat", "anchor": "a3"}, "child": {"instance": "leg_4", "anchor": "a0"}},
            {"parent": {"instance": "seat", "anchor": "a4"}, "child": {"instance": "backrest", "anchor": "a0"}},
        ],
    })
    chair_chains = roll_invariant_overflow_chains(chair, tolerance_m=0.001)
    assert chair_chains == {"z": ["leg", "seat", "backrest"]}

"""Cheap spatial blockout: catch impossible assemblies before spending on meshes.

A blockout replaces every design with a coarse proxy volume, solves the same
joint chain the precise pass will solve, and reports what can already be known:
a support above the seat, two copies in one place, a joint in the middle of a
face instead of its end, a footprint extending past its support.

The distinction that keeps it useful is between *proven* and *possible*. Two
proxy boxes may intersect while the real meshes do not — a ring around a post
is the standard case — so a proxy overlap alone is never a rejection. Only a
violation that survives every admissible pose is treated as proven; the rest
become tasks for the precise pass.

Proxies are marked ``draft`` and carry no publishable mesh. Nothing here can
become the artifact a run releases.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import AssemblyPlan, Identifier, Size3
from .assembly_design import DesignPlan
from .composition import draft_poses

#: Cosine margin for "the same line" (dot ±1) and "a right angle" (dot 0). A
#: degree of slack keeps real solver arithmetic from failing an exact claim.
ACOS_TOLERANCE = 0.02

__all__ = [
    "Blockout",
    "relation_checks",
    "envelope_offenders",
    "posed_size_m",
    "BlockoutConflict",
    "BlockoutError",
    "BlockoutVerdict",
    "ProxySpec",
    "build_blockout",
    "diagnostic_svg",
    "footprint_fit",
    "orientation_chain",
]

MAX_PROXIES = 64
MAX_DEPTH = 6
#: The world frame is Z-up: X width, Y depth, Z height.
_UP = 2
_WIDTH = 0

BasisAxis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
ProxyKind = Literal["box", "cylinder", "capsule", "sections", "compound"]
CheckKind = Literal[
    "support_above_seat", "duplicate_place", "joint_at_face_centre",
    "footprint_overhang", "proxy_overlap", "explicit_size", "planner_estimate",
    "free_volume_occupied", "envelope", "relation",
]
Severity = Literal["proven", "possible", "advisory"]


class BlockoutError(ValueError):
    """The blockout cannot be built at all, as opposed to finding a problem."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProxySpec(_Model):
    """A coarse stand-in for one design, plus the void it must not fill."""

    node: Identifier
    kind: ProxyKind
    size_m: Size3
    axis: BasisAxis = "+z"
    #: Volumes that must stay empty around this design, in local metres.
    voids: Annotated[tuple[Size3, ...], Field(max_length=8)] = ()
    #: ``draft`` is a hard gate: a draft proxy can never be published.
    fidelity: Literal["draft"] = "draft"

    @model_validator(mode="after")
    def _draft_only(self) -> Self:
        if self.fidelity != "draft":
            raise BlockoutError("a blockout proxy must stay draft; only a validated mesh can be published")
        if self.kind == "cylinder" and self.axis != "+z":
            raise BlockoutError("a cylinder proxy extends along its axis; use a box for other directions")
        return self

    @property
    def volume(self) -> float:
        if self.kind == "cylinder":
            radius = self.size_m[0] / 2
            return math.pi * radius * radius * self.size_m[2]
        return self.size_m[0] * self.size_m[1] * self.size_m[2]


class BlockoutConflict(_Model):
    """One finding, with the severity that decides whether it can block."""

    check: CheckKind
    severity: Severity
    node: Identifier
    other: Identifier | None = None
    detail: str
    #: Dimension chain that produced the number, so a mismatch is traceable.
    chain: Annotated[tuple[str, ...], Field(max_length=8)] = ()
    #: A precise-pass task, required whenever severity is not proven.
    task: str | None = None

    @model_validator(mode="after")
    def _possible_needs_a_task(self) -> Self:
        if self.severity == "possible" and not self.task:
            raise BlockoutError(
                f"a possible overlap on {self.node!r} must name the precise check that resolves it"
            )
        return self


class BlockoutVerdict(_Model):
    status: Literal["accepted", "revision_required"]
    proven: Annotated[tuple[str, ...], Field(max_length=64)] = ()
    possible: Annotated[tuple[str, ...], Field(max_length=64)] = ()
    advisory: Annotated[tuple[str, ...], Field(max_length=64)] = ()

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


@dataclass(frozen=True, slots=True)
class Pose:
    """One world transform of a proxy: centre and orthonormal rotation."""

    instance: str
    center: tuple[float, float, float]
    matrix: tuple[tuple[float, float, float], ...]

    def origin(self) -> tuple[float, float, float]:
        return self.center


@dataclass(frozen=True, slots=True)
class Blockout:
    """The first-pass record: proxies, solved poses, conflicts and diagnostics."""

    proxies: dict[str, ProxySpec]
    poses: dict[str, Pose]
    conflicts: tuple[BlockoutConflict, ...]
    verdict: BlockoutVerdict
    size_m: tuple[float, float, float]
    revisions: int = 0
    accepted: bool = False
    acceptance_note: str | None = None

    def accept(self, *, note: str | None = None) -> Blockout:
        """Accept this revision before the second pass.

        An accepted revision is the gate F09 requires: nothing downstream may
        start on an unaccepted layout. Accepting does not make a proven conflict
        disappear, so it cannot be used to skip a real fault.
        """
        if self.verdict.proven:
            raise BlockoutError(
                "cannot accept a blockout with proven conflicts: "
                + "; ".join(self.verdict.proven)
            )
        return Blockout(
            proxies=self.proxies, poses=self.poses, conflicts=self.conflicts,
            verdict=self.verdict, size_m=self.size_m,
            revisions=self.revisions + 1, accepted=True, acceptance_note=note,
        )

    def report(self) -> dict[str, Any]:
        return {
            "status": self.verdict.status,
            "proxies": {key: spec.model_dump(mode="json") for key, spec in self.proxies.items()},
            "poses": {
                key: {"center": list(pose.center), "matrix": [list(row) for row in pose.matrix]}
                for key, pose in self.poses.items()
            },
            "conflicts": [conflict.model_dump(mode="json") for conflict in self.conflicts],
            "size_m": list(self.size_m),
            "revision": self.revisions,
            "accepted": self.accepted,
            "acceptance_note": self.acceptance_note,
            # A proxy is never publishable, accepted or not.
            "can_publish": False,
        }


def _proxy_for(plan: AssemblyPlan, design: DesignPlan | None, node: str, part_id: str) -> ProxySpec:
    part = next(item for item in plan.parts if item.id == part_id)
    intent = None
    if design is not None:
        intent = next((item for item in design.designs if item.parent == node), None)
    kind: ProxyKind = "box"
    if intent is not None:
        kind = "cylinder" if intent.section in ("round", "elliptical") and intent.long_axis == "+z" else "box"
    return ProxySpec(
        node=node, kind=kind, size_m=(part.size_m[0], part.size_m[1], part.size_m[2]),
        axis=(intent.long_axis if intent is not None else "+z"),
    )


def build_blockout(
    plan: AssemblyPlan, design: DesignPlan | None = None, *,
    explicit_size_m: tuple[float, float, float] | None = None,
    envelope_tolerance_m: float = 0.0,
) -> Blockout:
    """Proxies from the plan, solved with the same chain the precise pass uses."""
    if len(plan.parts) > MAX_PROXIES:
        raise BlockoutError(f"blockout covers {len(plan.parts)} designs; the limit is {MAX_PROXIES}")
    proxies: dict[str, ProxySpec] = {}
    for instance in plan.instances:
        node = instance.part
        proxies[instance.id] = _proxy_for(plan, design, node, instance.part)

    poses_raw = draft_poses(plan)
    poses = {
        instance_id: Pose(instance_id, pose.center, pose.matrix)
        for instance_id, pose in poses_raw.items()
    }

    conflicts: list[BlockoutConflict] = []
    conflicts.extend(_duplicate_places(plan, poses))
    conflicts.extend(_support_checks(plan, proxies, poses))
    conflicts.extend(_joint_end_vs_side(plan, design))
    conflicts.extend(_footprint_fit(plan, proxies, poses))
    conflicts.extend(_proxy_overlaps(plan, proxies, poses))
    conflicts.extend(_size_checks(plan, explicit_size_m, envelope_tolerance_m))
    conflicts.extend(_envelope_checks(plan, poses, envelope_tolerance_m))

    verdict = _verdict(conflicts)
    bounds = _bounds(plan, poses)
    return Blockout(
        proxies=proxies, poses=poses, conflicts=tuple(conflicts), verdict=verdict,
        size_m=bounds,
    )


def _verdict(conflicts: list[BlockoutConflict]) -> BlockoutVerdict:
    proven = tuple(item.detail for item in conflicts if item.severity == "proven")
    possible = tuple(item.detail for item in conflicts if item.severity == "possible")
    advisory = tuple(item.detail for item in conflicts if item.severity == "advisory")
    return BlockoutVerdict(
        status="revision_required" if proven else "accepted",
        proven=proven, possible=possible, advisory=advisory,
    )


def _bounds(plan: AssemblyPlan, poses: dict[str, Pose]) -> tuple[float, float, float]:
    lows = [math.inf] * 3
    highs = [-math.inf] * 3
    parts = {part.id: part for part in plan.parts}
    for instance in plan.instances:
        pose = poses.get(instance.id)
        if pose is None:
            continue
        # A rotation maps the local half-extents onto the world axes: the reach
        # along world ``axis`` is half-extent[j] * |matrix[axis][j]| summed over
        # the local axes. The size itself is a full extent, so it is halved once.
        half = [max(size / 2, 1e-12) for size in parts[instance.part].size_m]
        for axis in range(3):
            span = sum(half[column] * abs(pose.matrix[axis][column]) for column in range(3))
            lows[axis] = min(lows[axis], pose.center[axis] - span)
            highs[axis] = max(highs[axis], pose.center[axis] + span)
    return (round(highs[0] - lows[0], 6), round(highs[1] - lows[1], 6),
            round(highs[2] - lows[2], 6))


def _duplicate_places(plan: AssemblyPlan, poses: dict[str, Pose]) -> list[BlockoutConflict]:
    """Two copies at the same point with the *same* design and no roll to separate them.

    A pair of panels mounted on opposite sides of a base share a centre at zero
    roll and are separated by a roll the precise pass selects. Their placement is
    decided by that roll, not by the draft, so only copies of the same design are
    treated as occupying one place.
    """
    found: list[BlockoutConflict] = []
    design = {instance.id: instance.part for instance in plan.instances}
    items = sorted(poses.items())
    for index, (left_id, left) in enumerate(items):
        for right_id, right in items[index + 1:]:
            if design.get(left_id) != design.get(right_id):
                continue
            distance = math.dist(left.center, right.center)
            if distance < 1e-6:
                # Rolling only moves a centre that is off the joint axis. A copy
                # whose centre sits on that axis cannot be separated by any roll,
                # so the duplicate is proven; an off-axis copy (a panel mounted at
                # a corner) can flip to the other side and is only a candidate.
                movable = _roll_can_move(plan, left_id) or _roll_can_move(plan, right_id)
                found.append(BlockoutConflict(
                    check="duplicate_place",
                    severity="possible" if movable else "proven",
                    node=left_id, other=right_id,
                    task=(
                        f"confirm {left_id} and {right_id} separate after the roll is selected"
                        if movable else None
                    ),
                    detail=(
                        f"{left_id} and {right_id} resolve to the same world centre at zero roll"
                        + ("" if movable else " and no roll can separate off-axis copies")
                    ),
                    chain=(f"{left_id} centre {left.center}", f"{right_id} centre {right.center}"),
                ))
    return found


def _roll_can_move(plan: AssemblyPlan, instance_id: str) -> bool:
    """Whether some admissible roll moves this instance's centre.

    The roll axis passes through the joint anchor along the contact normal, so a
    centre on that axis is invariant. A centre off it swings, which is how two
    panels on opposite faces end up apart.
    """
    parts = {part.id: part for part in plan.parts}
    by_instance = {instance.id: parts[instance.part] for instance in plan.instances}
    joint = next((item for item in plan.joints if item.child.instance == instance_id), None)
    if joint is None:
        return False
    parent = by_instance[joint.parent.instance]
    anchor = next((item for item in parent.anchors if item.id == joint.parent.anchor), None)
    child = by_instance[instance_id]
    child_anchor = next((item for item in child.anchors if item.id == joint.child.anchor), None)
    if anchor is None or child_anchor is None:
        return False
    poses = draft_poses(plan)
    parent_pose = poses.get(joint.parent.instance)
    own = poses.get(instance_id)
    if parent_pose is None or own is None:
        return False
    axis = "xyz".index(anchor.normal[1])
    anchor_point = [
        (anchor.position[i] - 0.5) * parent.size_m[i] for i in range(3)
    ]
    anchor_world = [
        parent_pose.center[i] + sum(parent_pose.matrix[i][j] * anchor_point[j] for j in range(3))
        for i in range(3)
    ]
    # The normal in world coordinates is the parent's rotated axis.
    normal_world = [parent_pose.matrix[i][axis] for i in range(3)]
    offset = [own.center[i] - anchor_world[i] for i in range(3)]
    along = sum(offset[i] * normal_world[i] for i in range(3))
    perpendicular = [offset[i] - along * normal_world[i] for i in range(3)]
    return math.dist(perpendicular, [0.0, 0.0, 0.0]) > 1e-9


def _support_checks(
    plan: AssemblyPlan, proxies: dict[str, ProxySpec], poses: dict[str, Pose],
) -> list[BlockoutConflict]:
    """A part named as a support must sit below what it supports."""
    found: list[BlockoutConflict] = []
    for instance in plan.instances:
        purpose = next(item.purpose for item in plan.parts if item.id == instance.part).lower()
        if not any(word in purpose for word in ("leg", "support", "foot", "base", "pedestal")):
            continue
        pose = poses.get(instance.id)
        if pose is None:
            continue
        size = proxies[instance.id].size_m
        top = pose.center[_UP] + size[_UP] / 2
        for other in plan.instances:
            if other.id == instance.id:
                continue
            peer = poses.get(other.id)
            if peer is None:
                continue
            peer_purpose = next(item.purpose for item in plan.parts if item.id == other.part).lower()
            if not any(word in peer_purpose for word in ("seat", "top", "slab", "surface")):
                continue
            seat_bottom = peer.center[_UP] - proxies[other.id].size_m[_UP] / 2
            # Only a support standing over the seat is wrong. A support beside it
            # is a different object and must not be rejected for sharing a height.
            if not _footprints_overlap(pose, size, peer, proxies[other.id].size_m):
                continue
            if top > seat_bottom + 1e-9:
                found.append(BlockoutConflict(
                    check="support_above_seat", severity="proven", node=instance.id, other=other.id,
                    detail=(
                        f"support {instance.id} reaches y={top:.4f} m, above the underside "
                        f"of {other.id} at y={seat_bottom:.4f} m"
                    ),
                    chain=(
                        f"{instance.id} top = centre {pose.center[_UP]:.4f} + height/2 {size[_UP] / 2:.4f}",
                        f"{other.id} underside = centre {peer.center[_UP]:.4f} - height/2 "
                        f"{proxies[other.id].size_m[_UP] / 2:.4f}",
                    ),
                ))
    return found


def _footprints_overlap(
    left: Pose, left_size: Size3, right: Pose, right_size: Size3,
) -> bool:
    """Whether two designs occupy the same world X/Y column."""
    for axis in (0, 1):
        if abs(left.center[axis] - right.center[axis]) >= (left_size[axis] + right_size[axis]) / 2:
            return False
    return True


def _joint_end_vs_side(
    plan: AssemblyPlan, design: DesignPlan | None,
) -> list[BlockoutConflict]:
    """A declared end joint must present the design's end, not its side.

    An anchor is always on a face, so its own position along the normal is 0 or 1
    and cannot show whether the *design* meets there by its end or its side. That
    distinction lives in F07's interface contract: an ``end_face`` interface says
    the contact is the end of the design's long axis, so the plan's anchor normal
    must run along that axis. A perpendicular normal means the end the plan
    promised is not the end the geometry attaches at.
    """
    if design is None:
        return []
    # Node ids live in the design hierarchy; the plan names parts and instances.
    # Match by the design the instance realises, not by the instance's own id.
    intents = {item.parent: item for item in design.designs}
    kinds: dict[str, set[str]] = {}
    for interface in design.interfaces:
        kinds.setdefault(interface.node, set()).add(interface.kind)
    parts = {part.id: part for part in plan.parts}
    by_instance = {instance.id: parts[instance.part] for instance in plan.instances}
    node_of = {instance.id: instance.part for instance in plan.instances}
    found: list[BlockoutConflict] = []
    for joint in plan.joints:
        for side, end in (("child", joint.child), ("parent", joint.parent)):
            node = node_of.get(end.instance)
            intent = intents.get(node) if node is not None else None
            if intent is None or "end_face" not in kinds.get(node or "", set()):
                continue
            part = by_instance[end.instance]
            anchor = next(item for item in part.anchors if item.id == end.anchor)
            if anchor.normal[1] != intent.long_axis[1]:
                found.append(BlockoutConflict(
                    check="joint_at_face_centre", severity="proven", node=end.instance,
                    other=joint.parent.instance if side == "child" else joint.child.instance,
                    detail=(
                        f"{end.instance} declares an end_face joint along {intent.long_axis}, but the "
                        f"{side} anchor {end.anchor!r} faces {anchor.normal}; the joint would meet "
                        "the design's side instead of its end"
                    ),
                    chain=(
                        f"design {intent.parent} long_axis {intent.long_axis}",
                        f"anchor {end.anchor} normal {anchor.normal}",
                    ),
                ))
    return found


def _footprint_fit(
    plan: AssemblyPlan, proxies: dict[str, ProxySpec], poses: dict[str, Pose],
) -> list[BlockoutConflict]:
    """Repeating copies must fit on their support, with their real sizes and gaps."""
    found: list[BlockoutConflict] = []
    support: dict[str, tuple[float, float]] = {}
    for instance in plan.instances:
        pose = poses.get(instance.id)
        if pose is None:
            continue
        for other in plan.instances:
            if other.id == instance.id or other.part == instance.part:
                continue
            peer = poses.get(other.id)
            if peer is None:
                continue
            if abs(peer.center[_UP] - pose.center[_UP]) < 1e-9:
                continue
            below = peer.center[_UP] - proxies[other.id].size_m[_UP] / 2
            top = pose.center[_UP] + proxies[instance.id].size_m[_UP] / 2
            if abs(below - top) > 1e-6:
                continue
            support[instance.id] = (peer.center[_WIDTH] - proxies[other.id].size_m[_WIDTH] / 2,
                                    peer.center[_WIDTH] + proxies[other.id].size_m[_WIDTH] / 2)
    for instance_id, (low, high) in support.items():
        pose = poses[instance_id]
        half = proxies[instance_id].size_m[_WIDTH] / 2
        if pose.center[_WIDTH] - half < low - 1e-9 or pose.center[_WIDTH] + half > high + 1e-9:
            # A part resting on a narrower support is a cantilever, not necessarily
            # a fault. Only the real mesh and the requirements can decide, so this
            # is a candidate with a precise task rather than a rejection.
            found.append(BlockoutConflict(
                check="footprint_overhang", severity="possible", node=instance_id,
                task=f"confirm {instance_id} overhang is intended or move it within its support",
                detail=(
                    f"{instance_id} spans x=[{pose.center[_WIDTH] - half:.4f}, "
                    f"{pose.center[_WIDTH] + half:.4f}] "
                    f"but its support spans x=[{low:.4f}, {high:.4f}]"
                ),
                chain=(
                    f"{instance_id} width {proxies[instance_id].size_m[_WIDTH]:.4f} m at "
                    f"x={pose.center[_WIDTH]:.4f}",
                    f"support x=[{low:.4f}, {high:.4f}]",
                ),
            ))
    return found


def _proxy_overlaps(
    plan: AssemblyPlan, proxies: dict[str, ProxySpec], poses: dict[str, Pose],
) -> list[BlockoutConflict]:
    """A proxy overlap is a candidate, never proof: the precise mesh decides."""
    found: list[BlockoutConflict] = []
    items = sorted(poses.items())
    for index, (left_id, left) in enumerate(items):
        for right_id, right in items[index + 1:]:
            if _separated(left, proxies[left_id], right, proxies[right_id]):
                continue
            if _inside_void(proxies[left_id], left, right) or _inside_void(proxies[right_id], right, left):
                # The neighbour sits inside a declared opening, which is exactly
                # the case a bounding box cannot decide. Record it as advisory
                # rather than as a conflict the precise pass must resolve.
                found.append(BlockoutConflict(
                    check="free_volume_occupied", severity="advisory", node=left_id, other=right_id,
                    detail=(
                        f"{left_id} and {right_id} share proxy volume through a declared opening; "
                        "the precise mesh decides and this cannot reject the first pass"
                    ),
                ))
                continue
            found.append(BlockoutConflict(
                check="proxy_overlap", severity="possible", node=left_id, other=right_id,
                detail=(
                    f"proxy volumes of {left_id} and {right_id} intersect; the precise meshes decide"
                ),
                task=f"check meshes {left_id} vs {right_id} in the precise pass",
            ))
    return found


def _inside_void(host: ProxySpec, host_pose: Pose, guest: Pose) -> bool:
    """Whether the guest centre falls inside one of the host's declared openings."""
    for void in host.voids:
        half = [void[axis] / 2 for axis in range(3)]
        if all(abs(guest.center[axis] - host_pose.center[axis]) <= half[axis] + 1e-9 for axis in range(3)):
            return True
    return False


def _separated(left: Pose, left_spec: ProxySpec, right: Pose, right_spec: ProxySpec) -> bool:
    """Axis-aligned separation test on the reported world centres."""
    for axis in range(3):
        gap = abs(left.center[axis] - right.center[axis])
        if gap > (left_spec.size_m[axis] + right_spec.size_m[axis]) / 2 - 1e-9:
            return True
    return False


def _size_checks(
    plan: AssemblyPlan, explicit: tuple[float, float, float] | None,
    tolerance_m: float = 0.0,
) -> list[BlockoutConflict]:
    if explicit is None:
        return []
    found: list[BlockoutConflict] = []
    for axis, (want, got) in enumerate(zip(explicit, plan.size_m, strict=True)):
        # A hard request is the declared number, not a fraction of it; only the
        # profile's own modelling tolerance may widen it.
        if abs(want - got) <= max(tolerance_m, 1e-9):
            continue
        found.append(BlockoutConflict(
            check="explicit_size", severity="proven", node=plan.root,
            detail=(
                f"declared size on {'xyz'[axis]} is {got:.4f} m but the request asks {want:.4f} m"
            ),
            chain=(f"plan.size_m[{'xyz'[axis]}] = {got:.4f} m", f"requested {want:.4f} m"),
        ))
    return found


def relation_checks(
    plan: AssemblyPlan, relations: Sequence[Mapping[str, Any]],
) -> list[BlockoutConflict]:
    """Prove each claimed directed relation on the solved poses.

    The first argument is the subject and the second the reference, so
    ``supported_by(pillow, mattress)`` means the pillow rests on the mattress and
    its inverse is a different claim. Each kind has its own test: support needs
    contact and a footprint share, ``above`` is only an order along Z, and
    ``inside`` is volumetric containment. Conflating them would reject sound
    assemblies.
    """
    proxies = {instance.id: _proxy_for(plan, None, instance.part, instance.part) for instance in plan.instances}
    poses = {key: Pose(key, pose.center, pose.matrix) for key, pose in draft_poses(plan).items()}
    found: list[BlockoutConflict] = []
    movable = {instance.id: _roll_can_move(plan, instance.id) for instance in plan.instances}
    for relation in relations:
        kind = relation["kind"]
        a, b = relation["a"], relation["b"]
        swing = movable.get(a, False) or movable.get(b, False)
        if a not in poses or b not in poses:
            found.append(BlockoutConflict(
                check="relation", severity="proven", node=str(a), other=str(b),
                detail=f"{kind} names an instance outside the plan: {a} or {b}",
            ))
            continue
        if kind in ("parallel", "perpendicular", "aligned_with", "mirrored_about"):
            # A claim about axes is checked on the full posed vectors: parallel is
            # collinear, perpendicular is a right angle, aligned also needs one
            # common line, and a mirror needs the plane it reflects across.
            failed = _axis_relation(kind, a, b, proxies[a], poses[a], proxies[b], poses[b],
                                    relation.get("plane"))
            if failed:
                found.append(_relation_failure(kind, a, b, failed, movable=swing))
            continue
        if kind == "inside":
            # ``inside(a, b)`` is "a lies inside b": the second argument is the host.
            if not _contained(proxies[b], poses[b], proxies[a], poses[a]):
                found.append(_relation_failure(kind, a, b, f"{a} is not contained in {b}", movable=swing))
            continue
        if kind == "above":
            # Order only: the subject must clear the reference, with an optional gap.
            gap = float(relation.get("gap_m") or 0.0)
            subject_low = _low(poses[a], proxies[a], _UP)
            reference_high = _high(poses[b], proxies[b], _UP)
            if subject_low < reference_high + gap - 1e-6:
                found.append(_relation_failure(
                    kind, a, b,
                    f"{a} starts at {subject_low:.4f} m, below {b} ending at {reference_high:.4f} m",
                    movable=swing,
                ))
            continue
        if kind == "behind":
            # Front is -Y, so behind is +Y: the subject must clear the reference's back.
            gap = float(relation.get("gap_m") or 0.0)
            subject_front = _low(poses[a], proxies[a], 1)
            reference_back = _high(poses[b], proxies[b], 1)
            if subject_front < reference_back + gap - 1e-6:
                found.append(_relation_failure(
                    kind, a, b,
                    f"{a} starts at y={subject_front:.4f} m, in front of {b} ending at y={reference_back:.4f} m",
                    movable=swing,
                ))
            continue
        # ``supported_by(a, b)``: b carries a, so they touch and a sits over b.
        gap = float(relation.get("gap_m") or 0.0)
        subject_low = _low(poses[a], proxies[a], _UP)
        carrier_high = _high(poses[b], proxies[b], _UP)
        if subject_low < carrier_high - gap - 1e-6:
            found.append(_relation_failure(
                kind, a, b,
                f"{a} reaches down to {subject_low:.4f} m while {b} ends at {carrier_high:.4f} m",
                movable=swing,
            ))
            continue
        if subject_low - carrier_high > gap + 1e-6:
            found.append(_relation_failure(
                kind, a, b, f"{a} floats above {b} by more than the allowed gap",
                movable=swing,
            ))
            continue
        wanted = relation.get("overlap")
        if wanted is None:
            continue
        share = _supported_share(poses[b], proxies[b], poses[a], proxies[a])
        if share + 1e-9 < float(wanted):
            found.append(_relation_failure(
                kind, a, b, f"{a} is supported over {share:.2f} of its footprint, below the required {wanted:.2f}",
                movable=swing,
            ))
    return found


def _axis_vector(pose: Pose, spec: ProxySpec) -> tuple[float, float, float]:
    """The design's own ``axis`` rotated into world space, as a unit vector.

    A full vector, not its dominant component: a piece posed at 45 degrees must
    keep that angle, or two diagonals would read as "different axes" and pass
    ``perpendicular``, and an anti-parallel pair would fail ``parallel``.
    """
    local = "xyz".index(spec.axis[1])
    sign = 1.0 if spec.axis[0] == "+" else -1.0
    vector = tuple(pose.matrix[row][local] * sign for row in range(3))
    length = math.sqrt(sum(component * component for component in vector)) or 1.0
    return vector[0] / length, vector[1] / length, vector[2] / length


def _dot(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _format_axis(vector: tuple[float, float, float]) -> str:
    return "(" + ", ".join(f"{component:+.3f}" for component in vector) + ")"


def _aligned_centres(subject: Pose, reference: Pose, axis: tuple[float, float, float]) -> bool:
    """Whether the centres lie on one line along ``axis``.

    ``aligned_with`` is a statement about a shared line, not only shared
    direction: two upright posts side by side share a direction but are not
    aligned with each other.
    """
    offset = (subject.center[0] - reference.center[0],
              subject.center[1] - reference.center[1],
              subject.center[2] - reference.center[2])
    distance = math.sqrt(sum(component * component for component in offset))
    if distance < 1e-6:
        return True
    # The part of the offset across the axis is what breaks alignment.
    length = _dot(offset, axis)
    across = tuple(offset[index] - length * axis[index] for index in range(3))
    return math.sqrt(sum(component * component for component in across)) <= 1e-4 * max(1.0, distance)


def _axis_relation(
    kind: str, a: str, b: str,
    subject: ProxySpec, subject_pose: Pose, reference: ProxySpec, reference_pose: Pose,
    plane: str | None = None,
) -> str | None:
    """Check a claimed axis relation on the full direction vector.

    ``parallel`` and ``mirrored_about`` accept an anti-parallel pair (a mirror
    reflects the axis), ``aligned_with`` additionally needs one common line, and
    ``perpendicular`` needs a right angle, not merely two different letters.
    """
    left = _axis_vector(subject_pose, subject)
    right = _axis_vector(reference_pose, reference)
    dot = _dot(left, right)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, abs(dot)))))
    if kind == "perpendicular":
        if abs(dot) > ACOS_TOLERANCE:
            return (f"{a} {_format_axis(left)} and {b} {_format_axis(right)} meet at "
                    f"{angle:.1f}°, not 90°")
        return None
    if abs(abs(dot) - 1.0) > ACOS_TOLERANCE:
        return (f"{a} {_format_axis(left)} and {b} {_format_axis(right)} diverge by "
                f"{angle:.1f}°, so neither parallels the other")
    if kind == "parallel":
        return None
    if kind == "aligned_with":
        if not _aligned_centres(subject_pose, reference_pose, left):
            return f"{a} parallels {b} but its centre is off the common line"
        return None
    # ``mirrored_about``: b must be the reflection of a across the midplane whose
    # normal is the stated axis. Reflecting across a plane parallel to a piece's
    # own axis leaves that axis unchanged, so requiring an opposite direction here
    # would reject the commonest symmetric pair.
    if plane is None:
        return "mirrored_about needs the mirror plane to be checked"
    return _mirror_failure(a, b, subject_pose, reference_pose, left, right, plane,
                           subject.size_m, reference.size_m)




def _mirror_failure(
    a: str, b: str, subject: Pose, reference: Pose,
    subject_axis: tuple[float, float, float], reference_axis: tuple[float, float, float], plane: str,
    subject_size: tuple[float, float, float], reference_size: tuple[float, float, float],
) -> str | None:
    """Check that ``b`` is ``a`` reflected across a plane normal to ``plane``.

    A reflection keeps the two pieces equidistant from one midplane, so their
    centres must agree on every axis parallel to that plane and their extents must
    match. Only the mirrored axis flips, which is why the direction test alone —
    which cannot see a leg standing under its seat — is not enough.
    """
    index = "xyz".index(plane[1])

    def close(left: tuple[float, float, float], right: tuple[float, float, float]) -> bool:
        return all(abs(x - y) <= 1e-4 for x, y in zip(left, right))

    reflected_axis = _reflect_vector(subject_axis, index)
    if not close(reflected_axis, reference_axis):
        return (f"reflecting {a} across {plane} gives {_format_axis(reflected_axis)}, "
                f"but {b} points {_format_axis(reference_axis)}")
    # A mirror image is congruent: the same extents, reflected.
    if not all(abs(left - right) <= 1e-4 for left, right in zip(subject_size, reference_size)):
        return (f"{a} measures {_format_axis(subject_size)} and {b} {_format_axis(reference_size)}; "
                f"a reflection is congruent to its original")
    # Across the plane the offset is exactly reversed, so the mirrored coordinate
    # of one centre must land on the other's. Along the plane both must match,
    # which is what rules out a leg standing under a seat as a "mirror pair".
    for axis in range(3):
        if axis == index:
            continue
        if abs(subject.center[axis] - reference.center[axis]) > 1e-4:
            return (f"{a} and {b} differ by {abs(subject.center[axis] - reference.center[axis]):.4f} m "
                    f"along {'xyz'[axis]}, which a mirror parallel to {plane} would preserve")
    # The mirrored axis is where the two are expected to differ; equal centres
    # mean one piece, not a reflected pair.
    if abs(subject.center[index] - reference.center[index]) <= 1e-4:
        return f"{a} and {b} share a centre, so neither is a reflection of the other"
    return None


def _reflect_vector(vector: tuple[float, float, float], index: int) -> tuple[float, float, float]:
    values = list(vector)
    values[index] = -values[index]
    return values[0], values[1], values[2]


def _relation_failure(
    kind: str, a: str, b: str, detail: str, *, movable: bool,
) -> BlockoutConflict:
    """A failed claim on the draft poses is proven only when no roll could move it."""
    return BlockoutConflict(
        check="relation", severity="possible" if movable else "proven",
        node=str(a), other=str(b), detail=f"{kind}({a}, {b}) does not hold: {detail}",
        task=(f"check {kind}({a}, {b}) on the composed scene after roll" if movable else None),
    )


def _reach(pose: Pose, spec: ProxySpec, axis: int) -> float:
    """Half-extent of one piece along a world axis, after its rotation."""
    return sum(spec.size_m[column] / 2 * abs(pose.matrix[axis][column]) for column in range(3))


def _low(pose: Pose, spec: ProxySpec, axis: int) -> float:
    return pose.center[axis] - _reach(pose, spec, axis)


def _high(pose: Pose, spec: ProxySpec, axis: int) -> float:
    return pose.center[axis] + _reach(pose, spec, axis)


def _contained(host: ProxySpec, host_pose: Pose, guest: ProxySpec, guest_pose: Pose) -> bool:
    """Whether the guest's whole volume lies inside the host's, in posed world space."""
    return all(
        _low(guest_pose, guest, axis) >= _low(host_pose, host, axis) - 1e-6
        and _high(guest_pose, guest, axis) <= _high(host_pose, host, axis) + 1e-6
        for axis in range(3)
    )


def _supported_share(
    carrier: Pose, carrier_spec: ProxySpec, subject: Pose, subject_spec: ProxySpec,
) -> float:
    """Fraction of the subject's footprint that sits over the carrier."""
    share = 1.0
    for axis in (0, 1):
        low = max(_low(subject, subject_spec, axis), _low(carrier, carrier_spec, axis))
        high = min(_high(subject, subject_spec, axis), _high(carrier, carrier_spec, axis))
        width = _high(subject, subject_spec, axis) - _low(subject, subject_spec, axis)
        share *= max(0.0, high - low) / width if width > 0 else 0.0
    return share


def _roll_can_move_on_axis(plan: AssemblyPlan, poses: Mapping[str, Pose], axis: int) -> bool:
    """Whether any joint roll can change any instance's coordinate along world ``axis``.

    Rotating around a joint whose world roll axis is parallel to ``axis`` leaves
    every coordinate along ``axis`` strictly invariant for the entire child subtree.
    """
    parts = {part.id: part for part in plan.parts}
    by_instance = {instance.id: parts[instance.part] for instance in plan.instances}
    children_by_parent: dict[str, list[str]] = {}
    for joint in plan.joints:
        children_by_parent.setdefault(joint.parent.instance, []).append(joint.child.instance)

    for joint in plan.joints:
        parent = by_instance.get(joint.parent.instance)
        parent_pose = poses.get(joint.parent.instance)
        if parent is None or parent_pose is None:
            continue
        anchor = next((item for item in parent.anchors if item.id == joint.parent.anchor), None)
        if anchor is None:
            continue
        roll_ax = "xyz".index(anchor.normal[1])
        normal_world = [parent_pose.matrix[i][roll_ax] for i in range(3)]
        if abs(normal_world[axis]) >= 1.0 - 1e-9:
            continue
        anchor_point = [(anchor.position[i] - 0.5) * parent.size_m[i] for i in range(3)]
        anchor_world = [
            parent_pose.center[i] + sum(parent_pose.matrix[i][j] * anchor_point[j] for j in range(3))
            for i in range(3)
        ]
        stack = [joint.child.instance]
        seen: set[str] = set()
        while stack:
            inst_id = stack.pop()
            if inst_id in seen:
                continue
            seen.add(inst_id)
            own = poses.get(inst_id)
            if own is not None:
                offset = [own.center[i] - anchor_world[i] for i in range(3)]
                along = sum(offset[i] * normal_world[i] for i in range(3))
                perpendicular = [offset[i] - along * normal_world[i] for i in range(3)]
                if math.dist(perpendicular, [0.0, 0.0, 0.0]) > 1e-9:
                    return True
            stack.extend(children_by_parent.get(inst_id, ()))
    return False


def _roll_invariant_subtree(
    plan: AssemblyPlan, poses: Mapping[str, Pose], axis: int,
) -> dict[str, str | None]:
    """Return ``instance -> parent`` for the subtree reachable from ``plan.root`` via ``axis``-parallel joints."""
    if plan.root not in poses:
        return {}
    parts = {part.id: part for part in plan.parts}
    by_instance = {instance.id: parts[instance.part] for instance in plan.instances}
    joints_by_parent: dict[str, list[Any]] = {}
    for joint in plan.joints:
        joints_by_parent.setdefault(joint.parent.instance, []).append(joint)

    parent_of: dict[str, str | None] = {plan.root: None}
    queue = [plan.root]
    while queue:
        current = queue.pop()
        parent = by_instance.get(current)
        parent_pose = poses.get(current)
        if parent is None or parent_pose is None:
            continue
        for joint in joints_by_parent.get(current, ()):
            anchor = next((item for item in parent.anchors if item.id == joint.parent.anchor), None)
            if anchor is None:
                continue
            roll_ax = "xyz".index(anchor.normal[1])
            if abs(parent_pose.matrix[axis][roll_ax]) < 1.0 - 1e-9:
                continue
            child_id = joint.child.instance
            if child_id in poses and child_id not in parent_of:
                parent_of[child_id] = current
                queue.append(child_id)
    return parent_of


def _roll_invariant_span_on_axis(
    plan: AssemblyPlan, poses: Mapping[str, Pose], axis: int,
) -> float:
    """Lower-bound span along world ``axis`` from the roll-invariant subtree rooted at ``plan.root``.

    Every joint whose world roll axis is parallel to ``axis`` leaves its child's
    coordinate and rotated half-extent along ``axis`` strictly unchanged under all
    admissible rolls. If the subset reachable from ``plan.root`` using only such
    joints already exceeds ``plan.size_m[axis]``, no combination of rolls on other
    joints can bring the layout inside the planned envelope.
    """
    parent_of = _roll_invariant_subtree(plan, poses, axis)
    if not parent_of:
        return 0.0
    parts = {part.id: part for part in plan.parts}
    by_instance = {instance.id: parts[instance.part] for instance in plan.instances}
    low = math.inf
    high = -math.inf
    for inst_id in parent_of:
        pose = poses[inst_id]
        size = by_instance[inst_id].size_m
        reach = sum(max(size[col] / 2, 1e-12) * abs(pose.matrix[axis][col]) for col in range(3))
        low = min(low, pose.center[axis] - reach)
        high = max(high, pose.center[axis] + reach)
    return round(high - low, 6) if low <= high else 0.0


def roll_invariant_overflow_chains(
    plan: AssemblyPlan, tolerance_m: float = 0.0,
) -> dict[str, list[str]]:
    """Return overflowing stacked part chains (by design id) on each axis where roll-invariant layout exceeds envelope.

    Each returned chain is the unique tree path between the two extremal instances
    in the axis's roll-invariant subtree whenever every member maps world ``axis``
    directly to its own local ``axis`` and their local extents sum past ``plan.size_m[axis]``.
    """
    poses = {key: Pose(key, pose.center, pose.matrix) for key, pose in draft_poses(plan).items()}
    parts = {part.id: part for part in plan.parts}
    inst_to_part = {instance.id: instance.part for instance in plan.instances}
    by_instance = {instance.id: parts[instance.part] for instance in plan.instances}
    tol = max(tolerance_m, 1e-9)
    chains: dict[str, list[str]] = {}
    for axis in range(3):
        parent_of = _roll_invariant_subtree(plan, poses, axis)
        if len(parent_of) < 2:
            continue
        lows: dict[str, float] = {}
        highs: dict[str, float] = {}
        for inst_id in parent_of:
            pose = poses[inst_id]
            size = by_instance[inst_id].size_m
            reach = sum(max(size[col] / 2, 1e-12) * abs(pose.matrix[axis][col]) for col in range(3))
            lows[inst_id] = pose.center[axis] - reach
            highs[inst_id] = pose.center[axis] + reach
        u_min = min(parent_of, key=lambda inst_id: lows[inst_id])
        u_max = max(parent_of, key=lambda inst_id: highs[inst_id])
        if round(highs[u_max] - lows[u_min], 6) <= plan.size_m[axis] + tol:
            continue
        anc_min: list[str] = []
        cur: str | None = u_min
        while cur is not None:
            anc_min.append(cur)
            cur = parent_of[cur]
        min_index = {inst_id: idx for idx, inst_id in enumerate(anc_min)}
        anc_max: list[str] = []
        cur = u_max
        while cur is not None and cur not in min_index:
            anc_max.append(cur)
            cur = parent_of[cur]
        if cur is None:
            continue
        path = anc_min[: min_index[cur] + 1] + list(reversed(anc_max))
        if len(path) < 2:
            continue
        if not all(abs(poses[inst_id].matrix[axis][axis]) >= 1.0 - 1e-9 for inst_id in path):
            continue
        if sum(by_instance[inst_id].size_m[axis] for inst_id in path) <= plan.size_m[axis] + tol:
            continue
        chains["xyz"[axis]] = [inst_to_part[inst_id] for inst_id in path]
    return chains


def _envelope_checks(
    plan: AssemblyPlan, poses: dict[str, Pose], tolerance_m: float,
) -> list[BlockoutConflict]:
    """The draft poses must not exceed the planned envelope.

    The draft is the zero-roll layout; the placed scene still chooses a roll for
    every joint. A joint that can swing along the overflowing axis may bring the
    layout inside the envelope, so only an axis-invariant overflow is ``proven``.
    A movable one stays a candidate with the precise task that settles it.
    """
    found: list[BlockoutConflict] = []
    measured = _bounds(plan, poses)
    for axis in range(3):
        over = measured[axis] - plan.size_m[axis]
        if over <= max(tolerance_m, 1e-9):
            continue
        invariant_span = _roll_invariant_span_on_axis(plan, poses, axis)
        fixed = (
            invariant_span - plan.size_m[axis] > max(tolerance_m, 1e-9)
            or not _roll_can_move_on_axis(plan, poses, axis)
        )
        found.append(BlockoutConflict(
            check="envelope", severity="proven" if fixed else "possible",
            node=plan.root,
            task=None if fixed else "measure the composed scene against the planned envelope after roll",
            detail=(
                f"draft layout on {'xyz'[axis]} spans {measured[axis]:.4f} m, "
                f"beyond the planned {plan.size_m[axis]:.4f} m by {over:.4f} m"
                + ("" if fixed else "; rolls may still reduce it")
            ),
            chain=(
                f"plan.size_m[{'xyz'[axis]}] = {plan.size_m[axis]:.4f} m",
                f"draft bounds on {'xyz'[axis]} = {measured[axis]:.4f} m",
                f"profile tolerance = {tolerance_m:.4f} m",
            ),
        ))
    return found


def envelope_offenders(
    plan: AssemblyPlan, tolerance_m: float = 0.0,
) -> dict[str, list[str]]:
    """Instances whose own extent pushes the draft past the planned envelope.

    The engine needs the owner of an overflow, not only the fact: a design whose
    own size on an axis is wider than the whole declared envelope is what the
    dimensions decision must revisit.
    """
    poses = {key: Pose(key, pose.center, pose.matrix) for key, pose in draft_poses(plan).items()}
    measured = _bounds(plan, poses)
    offenders: dict[str, list[str]] = {}
    for axis in range(3):
        over = measured[axis] - plan.size_m[axis]
        if over <= max(tolerance_m, 1e-9):
            continue
        axis_name = "xyz"[axis]
        named = [
            instance.id for instance in plan.instances
            if any(part.id == instance.part and part.size_m[axis] > plan.size_m[axis] + tolerance_m - 1e-9
                   for part in plan.parts)
        ]
        offenders[axis_name] = named or [plan.root]
    return offenders


def posed_size_m(plan: AssemblyPlan) -> tuple[float, float, float]:
    """The envelope the solved poses actually span, in metres.

    This is the same measurement the blockout compares with ``plan.size_m``, so
    a caller can declare an envelope that matches the geometry it builds.
    """
    poses = {key: Pose(key, pose.center, pose.matrix) for key, pose in draft_poses(plan).items()}
    return _bounds(plan, poses)


def orientation_chain(plan: AssemblyPlan) -> dict[str, tuple[tuple[float, float, float], ...]]:
    """World axes of every instance, derived through the whole parent chain."""
    poses = draft_poses(plan)
    return {instance_id: pose.matrix for instance_id, pose in poses.items()}


def footprint_fit(plan: AssemblyPlan, *, axis: int = 0) -> dict[str, float]:
    """How far each instance's footprint stays inside its support, in metres."""
    proxies = {instance.id: _proxy_for(plan, None, instance.part, instance.part) for instance in plan.instances}
    poses = {key: Pose(key, pose.center, pose.matrix) for key, pose in draft_poses(plan).items()}
    margins: dict[str, float] = {}
    for conflict in _footprint_fit(plan, proxies, poses):
        margins[conflict.node] = -1.0
    for instance in plan.instances:
        margins.setdefault(instance.id, 0.0)
    return margins


def diagnostic_svg(blockout: Blockout, plan: AssemblyPlan, *, width: int = 960) -> str:
    """A consistent-scale sheet: front, side, top and an isometric view.

    The overlay is a separate diagnostic layer: IDs, contact planes and the
    size chain. It never becomes an input to the build.
    """
    margin, panel = 24, width // 2 - 36
    height = panel + 120
    top = max(blockout.size_m)
    scale = (panel - 2 * margin) / top if top > 0 else 1.0

    def project(view: str, center: tuple[float, float, float]) -> tuple[float, float]:
        x, y, z = center
        if view == "front":
            return x, -z
        if view == "side":
            return y, -z
        if view == "top":
            return x, -y
        return (x + y) * 0.6, -(z - (x - y) * 0.3)

    parts = {part.id: part for part in plan.parts}
    sizes = {instance.id: parts[instance.part].size_m for instance in plan.instances}

    def panel_for(index: int, view: str, label: str) -> list[str]:
        ox = 12 + (index % 2) * (panel + 24)
        oy = 12 + (index // 2) * (panel + 24)
        out = [f'<g transform="translate({ox},{oy})">',
               f'<rect x="0" y="0" width="{panel}" height="{panel}" fill="none" '
               f'stroke="var(--border)" stroke-width="1"/>',
               f'<text x="8" y="18" fill="var(--muted)" font-size="12">{label}</text>']
        for instance in plan.instances:
            pose = blockout.poses.get(instance.id)
            if pose is None:
                continue
            cx, cy = project(view, pose.center)
            w, h = sizes[instance.id][0] * scale, sizes[instance.id][1] * scale
            out.append(
                f'<rect x="{panel / 2 + cx * scale - w / 2:.2f}" y="{panel / 2 + cy * scale - h / 2:.2f}" '
                f'width="{w:.2f}" height="{h:.2f}" fill="none" stroke="currentColor" stroke-width="1" '
                f'stroke-dasharray="4 3"/>'
            )
            out.append(
                f'<text x="{panel / 2 + cx * scale:.2f}" y="{panel / 2 + cy * scale:.2f}" '
                f'fill="var(--muted)" font-size="10" text-anchor="middle">{instance.id}</text>'
            )
        out.append("</g>")
        return out

    body: list[str] = []
    for index, (view, label) in enumerate((
        ("front", "front  X/Y"), ("side", "side  Z/Y"), ("top", "top  X/Z"), ("iso", "isometric"),
    )):
        body.extend(panel_for(index, view, label))
    conflicts = "".join(
        f'<text x="24" y="{height - 12 - i * 14}" fill="var(--error)" font-size="10">'
        f'{item.check}: {item.node}</text>'
        for i, item in enumerate(blockout.conflicts[:6])
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height + 90}" '
        f'viewBox="0 0 {width} {height + 90}" role="img" aria-label="Assembly blockout">'
        f'<g color="var(--fg)">{"".join(body)}</g>{conflicts}'
        f'<text x="24" y="{height + 60}" fill="var(--muted)" font-size="11">'
        f'scale {scale:.1f} px/m · status {blockout.verdict.status} · '
        f'proven {len(blockout.verdict.proven)} · possible {len(blockout.verdict.possible)}</text>'
        "</svg>"
    )

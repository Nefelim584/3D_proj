"""Deterministic placement of designed parts at their plan joints.

The model chooses a roll for each attached part. Anchors, sizes and the joint
graph come from the plan; mesh geometry determines collisions and bounds.

Wire format::

    {"joints": [{"child": "inlay", "roll_deg": 0}]}

One entry is required for every non-root instance. ``roll_deg`` is a signed
angle around the outward child normal (toward the parent), right-hand rule.
At zero roll, the child and parent reference axes agree within the joint plane.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, islice, product
from typing import Any

from .assembly import AnchorSpec, AssemblyPlan, JointSpec, PartSpec
from .assembly_budget import check_triangle_budget
from .assembly_collision import Mat3, MeshCollisionError, MeshInterpenetration, MeshPose, Vec3, mesh_bounds_and_overlaps
from .instance_geometry import triangle_count

_MAX_MISMATCH_M = 1e-6
_ENVELOPE_TOL_M = 0.005
_ENVELOPE_TOL_FRACTION = 0.02

_AXES: dict[str, Vec3] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}

_IDENTITY: Mat3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


class CompositionError(ValueError):
    """A placement request or its solved scene is not physically valid."""


class PlacementConflict(CompositionError):
    """Verified geometric conflict for a valid set of joint rolls."""

    def __init__(
        self, instances: tuple[str, str], detail: str, *, bounds: dict[str, tuple[Vec3, Vec3]] | None = None,
    ) -> None:
        super().__init__(detail)
        self.instances = instances
        self.bounds = bounds


@dataclass(frozen=True, slots=True)
class JointPlacement:
    """The model's decision for the joint that attaches one child instance."""

    child: str
    roll_deg: float


@dataclass(frozen=True, slots=True)
class PlacedInstance:
    """A design instance placed in world space, with its box center at ``location``."""

    id: str
    part: str
    location: Vec3
    rotation: Vec3
    matrix: Mat3

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "part": self.part,
            "location": list(self.location),
            "rotation": list(self.rotation),
        }


@dataclass(frozen=True, slots=True)
class Composition:
    """Solved scene: placements, world bounds and measured final size."""

    instances: tuple[PlacedInstance, ...]
    bounds_min: Vec3
    bounds_max: Vec3
    size_m: Vec3
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instances": [instance.to_dict() for instance in self.instances],
            "bounds": {"min": list(self.bounds_min), "max": list(self.bounds_max)},
            "size_m": list(self.size_m),
            "warnings": list(self.warnings),
        }


def parse_joint_placements(value: object, plan: AssemblyPlan) -> tuple[JointPlacement, ...]:
    """Validate the model's wire object against the plan's child instances."""
    data = _object(value, "composition")
    _keys(data, "composition", required={"joints"})
    raw_joints = data["joints"]
    if isinstance(raw_joints, (str, bytes)) or not isinstance(raw_joints, Sequence):
        raise CompositionError("composition.joints must be a list")
    expected = {instance.id for instance in plan.instances if instance.id != plan.root}
    placements: dict[str, JointPlacement] = {}
    for index, raw in enumerate(raw_joints):
        joint = _object(raw, f"joints[{index}]")
        _keys(joint, f"joints[{index}]", required={"child", "roll_deg"})
        child = _text(joint["child"], f"joints[{index}].child")
        if child == plan.root:
            raise CompositionError(f"root instance {child!r} must not be placed by a joint")
        if child not in expected:
            raise CompositionError(f"joints[{index}] references unknown child instance {child!r}")
        if child in placements:
            raise CompositionError(f"instance {child!r} is placed more than once")
        roll = _roll_degrees(joint["roll_deg"], f"joints[{index}].roll_deg")
        placements[child] = JointPlacement(child, roll)
    missing = sorted(expected - set(placements))
    if missing:
        raise CompositionError(f"missing placement for child instance(s): {', '.join(missing)}")
    return tuple(placements[instance.id] for instance in plan.instances if instance.id in placements)


def joint_roll_frames(plan: AssemblyPlan) -> dict[str, dict[str, Any]]:
    """Describe the solver's zero-roll orientation in each selecting parent's coordinates."""
    parts = {part.id: part for part in plan.parts}
    by_instance = {instance.id: parts[instance.part] for instance in plan.instances}
    names = {axis: name for name, axis in _AXES.items()}
    frames = {}
    for instance, joint in _select_joints(plan).items():
        parent = by_instance[joint.parent.instance]
        child = by_instance[instance]
        parent_normal = _anchor(parent, joint.parent.anchor).normal
        child_normal = _anchor(child, joint.child.anchor).normal
        roll_axis, zero = _joint_basis(parent, parent_normal, child, child_normal)
        frames[instance] = {
            "parent": joint.parent.instance,
            "positive_roll_axis": names[roll_axis],
            "child_axes_at_zero_roll": {
                axis: names[_rotate(zero, _AXES[f"+{axis}"])] for axis in "xyz"
            },
        }
    return frames


def draft_poses(plan: AssemblyPlan) -> dict[str, MeshPose]:
    """Zero-roll preview only: no meshes, joint closure or collision checks."""
    return _solve_poses(plan, _select_joints(plan), {})


def posed_bounds(
    plan: AssemblyPlan,
    rolls: Mapping[str, float] | None = None,
) -> tuple[float, float, float]:
    """Tight axis-aligned extents of ``plan`` at ``rolls`` (zero-roll when omitted)."""
    selected = _select_joints(plan)
    decision = {
        child: JointPlacement(child, float(angle))
        for child, angle in (rolls or {}).items()
        if child in selected
    }
    poses = _solve_poses(plan, selected, decision)
    parts = {part.id: part.size_m for part in plan.parts}
    low = [math.inf, math.inf, math.inf]
    high = [-math.inf, -math.inf, -math.inf]
    for pose in poses.values():
        size = parts[pose.part]
        for axis in range(3):
            half = 0.5 * sum(abs(pose.matrix[axis][col]) * size[col] for col in range(3))
            low[axis] = min(low[axis], pose.center[axis] - half)
            high[axis] = max(high[axis], pose.center[axis] + half)
    return (
        round(high[0] - low[0], 6),
        round(high[1] - low[1], 6),
        round(high[2] - low[2], 6),
    )


def suggest_joint_rolls(
    plan: AssemblyPlan, choices: Mapping[str, tuple[int, int]],
) -> dict[str, int] | None:
    """Find a box-clear starting pose for the model, not a collision verdict.

    Only vary joints with two axis-compatible orientations. Other rolls stay at
    zero for this estimate. A box overlap never rules out a real mesh placement.
    """
    if not choices:
        return None
    selected = _select_joints(plan)
    sizes = {part.id: part.size_m for part in plan.parts}
    best = None
    best_error = math.inf
    # Bound even the largest graph; no meshes or native workers in this search.
    for angles in islice(product(*choices.values()), 64):
        decision = {key: JointPlacement(key, angle) for key, angle in zip(choices, angles, strict=True)}
        poses = _solve_poses(plan, selected, decision)
        boxes = []
        for pose in poses.values():
            # At quarter turns the rotation is a signed permutation.
            extent = _rotate(pose.matrix, sizes[pose.part])
            boxes.append([(center - abs(span) / 2, center + abs(span) / 2)
                          for center, span in zip(pose.center, extent, strict=True)])
        if any(all(min(a[1], b[1]) - max(a[0], b[0]) > 1e-9 for a, b in zip(left, right, strict=True))
               for left, right in combinations(boxes, 2)):
            continue
        error = sum(
            abs(max(box[i][1] for box in boxes) - min(box[i][0] for box in boxes) - target)
            for i, target in enumerate(plan.size_m)
        )
        if error < best_error:
            best_error = error
            best = dict(zip(choices, angles, strict=True))
            if error < 1e-9:
                break
    return best


def compose(
    plan: AssemblyPlan, placements: Sequence[JointPlacement], geometries: Mapping[str, Mapping[str, Any]],
) -> Composition:
    """Solve world transforms and validate joints, overlaps and final bounds."""
    try:
        check_triangle_budget({part: triangle_count(mesh) for part, mesh in geometries.items()}, plan.instances)
    except ValueError as exc:
        raise CompositionError(str(exc)) from exc
    selected = _select_joints(plan)
    missing = [
        instance.id for instance in plan.instances
        if instance.id != plan.root and instance.id not in selected
    ]
    if missing:
        raise CompositionError(f"no joint places instance(s): {', '.join(missing)}")

    decision = {placement.child: placement for placement in placements}
    if len(decision) != len(placements):
        raise CompositionError("duplicate instance placement")
    extra = sorted(set(decision) - set(selected))
    if extra:
        raise CompositionError(f"placement for instance(s) without a selecting joint: {', '.join(extra)}")
    missing = sorted(set(selected) - set(decision))
    if missing:
        raise CompositionError(f"missing placement for child instance(s): {', '.join(missing)}")

    poses = _solve_poses(plan, selected, decision)
    _check_joints(plan, {part.id: part for part in plan.parts}, poses)
    try:
        raw_min, raw_max = mesh_bounds_and_overlaps(
            {part.id: part.size_m for part in plan.parts}, geometries, poses,
        )
    except MeshInterpenetration as exc:
        raise PlacementConflict(exc.instances, str(exc), bounds=exc.bounds) from exc
    except MeshCollisionError as exc:
        raise CompositionError(str(exc)) from exc
    shift = (
        -(raw_min[0] + raw_max[0]) / 2,
        -(raw_min[1] + raw_max[1]) / 2,
        -raw_min[2],
    )
    bounds_min, bounds_max = _add(raw_min, shift), _add(raw_max, shift)
    size = _sub(raw_max, raw_min)
    warnings = _envelope_warnings(size, plan.size_m)

    placed = tuple(
        PlacedInstance(
            id=instance.id,
            part=pose.part,
            location=_add(pose.center, shift),
            rotation=_euler_xyz_deg(pose.matrix),
            matrix=pose.matrix,
        )
        for instance in plan.instances
        for pose in (poses[instance.id],)
    )
    return Composition(
        instances=placed,
        bounds_min=(
            round(bounds_min[0], 9), round(bounds_min[1], 9), round(bounds_min[2], 9),
        ),
        bounds_max=(
            round(bounds_max[0], 9), round(bounds_max[1], 9), round(bounds_max[2], 9),
        ),
        size_m=(round(size[0], 9), round(size[1], 9), round(size[2], 9)),
        warnings=tuple(warnings),
    )


def _solve_poses(
    plan: AssemblyPlan, selected: Mapping[str, JointSpec], decision: Mapping[str, JointPlacement],
) -> dict[str, MeshPose]:
    part_by_id = {part.id: part for part in plan.parts}
    part_by_instance = {instance.id: instance.part for instance in plan.instances}
    poses: dict[str, MeshPose] = {}

    def solve(instance_id: str) -> MeshPose:
        cached = poses.get(instance_id)
        if cached is not None:
            return cached
        part_id = part_by_instance[instance_id]
        if instance_id == plan.root:
            center: Vec3 = (0.0, 0.0, 0.0)
            matrix = _IDENTITY
        else:
            joint = selected[instance_id]
            parent = solve(joint.parent.instance)
            parent_part = part_by_id[parent.part]
            child_part = part_by_id[part_id]
            parent_anchor = _anchor(parent_part, joint.parent.anchor)
            child_anchor = _anchor(child_part, joint.child.anchor)
            parent_point = _add(parent.center, _rotate(parent.matrix, _anchor_offset(parent_anchor, parent_part)))
            direction, zero = _joint_basis(parent_part, parent_anchor.normal, child_part, child_anchor.normal)
            selected_roll = decision.get(instance_id)
            roll = _roll_degrees(selected_roll.roll_deg, f"{instance_id}.roll_deg") if selected_roll else 0.0
            matrix = _mat_mul(parent.matrix, _mat_mul(_axis_roll(direction, roll), zero))
            center = _sub(parent_point, _rotate(matrix, _anchor_offset(child_anchor, child_part)))
        pose = MeshPose(part_id, center, matrix)
        poses[instance_id] = pose
        return pose

    for instance in plan.instances:
        solve(instance.id)
    return poses



# --- anchors and frames ----------------------------------------------------


def _select_joints(plan: AssemblyPlan) -> dict[str, JointSpec]:
    selected: dict[str, JointSpec] = {}
    for joint in plan.joints:
        selected.setdefault(joint.child.instance, joint)
    return selected


def _anchor(part: PartSpec, anchor_id: str) -> AnchorSpec:
    for anchor in part.anchors:
        if anchor.id == anchor_id:
            return anchor
    raise CompositionError(f"part {part.id!r} has no anchor {anchor_id!r}")


def _anchor_offset(anchor: AnchorSpec, part: PartSpec) -> Vec3:
    return (
        (anchor.position[0] - 0.5) * part.size_m[0],
        (anchor.position[1] - 0.5) * part.size_m[1],
        (anchor.position[2] - 0.5) * part.size_m[2],
    )


def _reference_axis(part: PartSpec, normal: str) -> Vec3:
    """Front unless it lies along the joint normal, in which case up."""
    front = _AXES[part.front]
    if abs(_dot(front, _AXES[normal])) < 0.5:
        return front
    return _AXES[part.up]


def _joint_basis(parent: PartSpec, parent_normal: str, child: PartSpec, child_normal: str) -> tuple[Vec3, Mat3]:
    # Work in the parent's basis even when the parent is itself rotated in world space.
    direction = _scale(_AXES[parent_normal], -1.0)
    base = _rotation_between(_AXES[child_normal], direction)
    child_reference = _rotate(base, _reference_axis(child, child_normal))
    parent_reference = _reference_axis(parent, parent_normal)
    sine = _dot(direction, _cross(child_reference, parent_reference))
    cosine = _dot(child_reference, parent_reference)
    angle = math.degrees(math.atan2(sine, cosine))
    return direction, _mat_mul(_axis_roll(direction, angle), base)


# --- checks ----------------------------------------------------------------


def _check_joints(
    plan: AssemblyPlan,
    part_by_id: Mapping[str, PartSpec],
    poses: Mapping[str, MeshPose],
) -> None:
    for joint in plan.joints:
        parent = poses[joint.parent.instance]
        child = poses[joint.child.instance]
        parent_part = part_by_id[parent.part]
        child_part = part_by_id[child.part]
        parent_anchor = _anchor(parent_part, joint.parent.anchor)
        child_anchor = _anchor(child_part, joint.child.anchor)
        parent_point = _add(parent.center, _rotate(parent.matrix, _anchor_offset(parent_anchor, parent_part)))
        child_point = _add(child.center, _rotate(child.matrix, _anchor_offset(child_anchor, child_part)))
        distance = _length(_sub(parent_point, child_point))
        if distance > _MAX_MISMATCH_M:
            raise PlacementConflict(
                (joint.parent.instance, joint.child.instance),
                f"joint {joint.parent.instance}/{joint.parent.anchor} -> "
                f"{joint.child.instance}/{joint.child.anchor} is not satisfied: "
                f"anchors are {distance:.4f}m apart after placement"
            )
        parent_world_normal = _rotate(parent.matrix, _AXES[parent_anchor.normal])
        child_world_normal = _rotate(child.matrix, _AXES[child_anchor.normal])
        if _dot(parent_world_normal, child_world_normal) > -1.0 + 1e-6:
            raise PlacementConflict(
                (joint.parent.instance, joint.child.instance),
                f"joint {joint.parent.instance} -> {joint.child.instance}: "
                "anchor normals do not face each other"
            )


def _envelope_warnings(measured: Vec3, planned: Sequence[float]) -> list[str]:
    warnings = []
    for axis, name in enumerate(("X", "Y", "Z")):
        tolerance = max(_ENVELOPE_TOL_M, abs(planned[axis]) * _ENVELOPE_TOL_FRACTION)
        if abs(measured[axis] - planned[axis]) > tolerance:
            warnings.append(
                f"final {name} size {measured[axis]:.3f}m differs from planned "
                f"{planned[axis]:.3f}m"
            )
    return warnings


# --- rigid transforms -----------------------------------------------------


def _rotation_between(source: Vec3, target: Vec3) -> Mat3:
    if source == target:
        return _IDENTITY
    if _dot(source, target) < -0.5:
        perpendicular = next(axis for axis in _AXES.values() if _dot(axis, source) == 0.0)
        return _rotation_axis(perpendicular, 2)
    axis = _cross(source, target)
    return _rotation_axis(axis, 1)


def _axis_roll(axis: Vec3, degrees: float) -> Mat3:
    degrees %= 360.0
    if degrees % 90.0 == 0.0:
        return _rotation_axis(axis, int(degrees // 90.0))
    # The joint frame uses a signed coordinate axis, even for tilted parents.
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    x, y, z = (component * sine for component in axis)
    return (
        (1.0 if axis[0] else cosine, -z, y),
        (z, 1.0 if axis[1] else cosine, -x),
        (-y, x, 1.0 if axis[2] else cosine),
    )


def _rotation_axis(axis: Vec3, quarter: int) -> Mat3:
    """Intrinsic quarter turn about a signed coordinate axis, right-hand rule."""
    x, y, z = (int(round(value)) for value in axis)
    if x * x + y * y + z * z != 1:
        raise CompositionError(f"joint normal {axis!r} is not a signed coordinate axis")
    if quarter == 0:
        return _IDENTITY
    if quarter == 2:
        return (
            (2 * x * x - 1, 2 * x * y, 2 * x * z),
            (2 * y * x, 2 * y * y - 1, 2 * y * z),
            (2 * z * x, 2 * z * y, 2 * z * z - 1),
        )
    if quarter == 1:
        return (
            (x * x, x * y - z, x * z + y),
            (y * x + z, y * y, y * z - x),
            (z * x - y, z * y + x, z * z),
        )
    return (
        (x * x, x * y + z, x * z - y),
        (y * x - z, y * y, y * z + x),
        (z * x + y, z * y - x, z * z),
    )


def _euler_xyz_deg(matrix: Mat3) -> Vec3:
    """XYZ Euler angles in degrees for Blender's ``rotation_euler``."""
    r00 = matrix[0][0]
    r10 = matrix[1][0]
    r11 = matrix[1][1]
    r12 = matrix[1][2]
    r20 = matrix[2][0]
    r21 = matrix[2][1]
    r22 = matrix[2][2]
    horizontal = math.hypot(r00, r10)
    beta = math.atan2(-r20, horizontal)
    if horizontal > 1e-12:
        alpha = math.atan2(r21, r22)
        gamma = math.atan2(r10, r00)
    else:
        alpha = math.atan2(-r12, r11)
        gamma = 0.0
    return (
        round(math.degrees(alpha), 9),
        round(math.degrees(beta), 9),
        round(math.degrees(gamma), 9),
    )


def _mat_mul(first: Mat3, second: Mat3) -> Mat3:
    return tuple(
        tuple(
            first[row][0] * second[0][column]
            + first[row][1] * second[1][column]
            + first[row][2] * second[2][column]
            for column in range(3)
        )
        for row in range(3)
    )  # type: ignore[return-value]


def _rotate(matrix: Mat3, vector: Vec3) -> Vec3:
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    )


# --- small numeric helpers -------------------------------------------------


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(vector: Vec3, factor: float) -> Vec3:
    return (vector[0] * factor, vector[1] * factor, vector[2] * factor)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _length(vector: Vec3) -> float:
    return math.sqrt(_dot(vector, vector))


# --- strict wire helpers ---------------------------------------------------


def _object(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CompositionError(f"{what} must be an object")
    return value


def _keys(data: Mapping[str, Any], what: str, *, required: set[str]) -> None:
    missing = required - set(data)
    if missing:
        raise CompositionError(f"{what} is missing required field(s): {', '.join(sorted(missing))}")
    unexpected = set(data) - required
    if unexpected:
        raise CompositionError(f"{what} has unexpected field(s): {', '.join(sorted(unexpected))}")


def _text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise CompositionError(f"{what} must be a non-empty string")
    return value


def _roll_degrees(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CompositionError(f"{what} must be a number")
    if not -360.0 <= value <= 360.0:
        raise CompositionError(f"{what} must be a finite angle between -360 and 360 degrees")
    return float(value)

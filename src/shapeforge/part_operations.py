"""Procedural mesh operations for assembly parts.

The planner may not emit vertices or code, only a short, strict list of mesh
operations.  This module turns that list into a closed, outward-oriented
triangle mesh whose coordinates stay inside the unit part envelope
``[0, 1]^3``.  Each part is one base plus optional modifiers::

    [{"op": "extrude", "axis": "x" | "y" | "z",
      "outline": [[u, v], ...]}]                       # unit depth
    [{"op": "revolve", "axis": "x" | "y" | "z",
      "profile": [[radius, height], ...],
      "segments": 8 | 12 | 16}]                        # real end caps
    ... optionally followed by ...
    {"op": "bevel", "amount": 0.02}                    # extrude only
    {"op": "mirror", "axis": "x" | "y" | "z"}          # reflect + rewind

Axes are cyclic permutations: ``z`` extrudes in ``(x, y)``, ``x`` in
``(y, z)`` and ``y`` in ``(z, x)``. Revolve profiles describe ratios; the
maximum radius becomes 0.5 and the final height becomes 1 before construction.
Every operation object has exactly the
keys shown above; unknown keys, unknown operations and out-of-range payloads
are rejected.  The caller owns topology, anchor and final-bound validation;
this module enforces complexity before generating geometry so an operation
list can never exceed :data:`MAX_VERTICES` or :data:`MAX_TRIANGLES`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .geometry import Mesh, Vec2, Vec3, extrude, lathe, polygon_area

__all__ = [
    "MAX_OPERATIONS",
    "MAX_OUTLINE_POINTS",
    "MAX_TRIANGLES",
    "MAX_VERTICES",
    "PartOperationsError",
    "build_part_operations",
]

# The shared part validator accepts meshes up to these sizes.
MAX_VERTICES = 128
MAX_TRIANGLES = 252

MAX_OPERATIONS = 3
MAX_OUTLINE_POINTS = 64
# Every profile point costs segments * 2 triangles, so this is far above the
# real budget; the early cap keeps malformed payloads cheap to reject.
MAX_PROFILE_POINTS = MAX_VERTICES

# Linear tolerance for duplicate points and degenerate edges.
_EPS = 1e-9
# Cross products are areas, so they need a smaller tolerance.
_CROSS_EPS = 1e-12
_AREA_EPS = 1e-12

Face = tuple[int, int, int]

_AXES = {"x", "y", "z"}
_SEGMENTS = {8, 12, 16}


class PartOperationsError(ValueError):
    """An operation list does not satisfy the procedural part contract."""


@dataclass(frozen=True, slots=True)
class _Plan:
    """Normalized operation list, ready to build."""

    kind: str  # "extrude" or "revolve"
    axis: str
    points: tuple[Vec2, ...]  # outline for extrude, profile for revolve
    bevel: float | None = None
    segments: int | None = None
    mirror: str | None = None


# --------------------------------------------------------------------------- scalar helpers


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PartOperationsError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise PartOperationsError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise PartOperationsError(f"{label} must be a finite number")
    return number


def _pair(value: object, label: str) -> Vec2:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise PartOperationsError(f"{label} must be a two-number array")
    return _number(value[0], f"{label}[0]"), _number(value[1], f"{label}[1]")


def _axis(value: object, label: str) -> str:
    if not isinstance(value, str) or value not in _AXES:
        raise PartOperationsError(f"{label} must be one of x, y, z")
    return value


def _segments(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in _SEGMENTS:
        allowed = ", ".join(str(item) for item in sorted(_SEGMENTS))
        raise PartOperationsError(f"{label} must be one of {allowed}")
    return value


# --------------------------------------------------------------------------- 2D geometry


def _cross(a: Vec2, b: Vec2, c: Vec2) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _orientation(a: Vec2, b: Vec2, c: Vec2) -> int:
    value = _cross(a, b, c)
    if value > _CROSS_EPS:
        return 1
    if value < -_CROSS_EPS:
        return -1
    return 0


def _on_segment(a: Vec2, b: Vec2, point: Vec2) -> bool:
    return (
        min(a[0], b[0]) - _EPS <= point[0] <= max(a[0], b[0]) + _EPS
        and min(a[1], b[1]) - _EPS <= point[1] <= max(a[1], b[1]) + _EPS
    )


def _segments_touch(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool:
    first = _orientation(a, b, c)
    second = _orientation(a, b, d)
    third = _orientation(c, d, a)
    fourth = _orientation(c, d, b)
    if first != second and third != fourth:
        return True
    return (
        (first == 0 and _on_segment(a, b, c))
        or (second == 0 and _on_segment(a, b, d))
        or (third == 0 and _on_segment(c, d, a))
        or (fourth == 0 and _on_segment(c, d, b))
    )


def _outline(value: object) -> tuple[Vec2, ...]:
    """Validate and normalize a simple planar polygon to counter-clockwise order."""
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not 3 <= len(value) <= MAX_OUTLINE_POINTS
    ):
        raise PartOperationsError(f"outline must contain 3 to {MAX_OUTLINE_POINTS} points")

    points = [_pair(raw, f"outline[{i}]") for i, raw in enumerate(value)]
    for i, (u, v) in enumerate(points):
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise PartOperationsError(f"outline[{i}] is outside the unit square")

    # An explicitly closed ring repeats its first point; drop that one copy.
    if len(points) > 1 and math.dist(points[0], points[-1]) <= _EPS:
        points.pop()
    if len(points) < 3:
        raise PartOperationsError("outline needs at least three distinct points")
    for i in range(len(points)):
        for j in range(i):
            if math.dist(points[i], points[j]) <= _EPS:
                raise PartOperationsError("outline has duplicate points")

    # Collinear samples do not change the shape.  A U-turn instead overlaps
    # the previous edge and is not a simple polygon.
    changed = True
    while changed and len(points) >= 3:
        changed = False
        kept: list[Vec2] = []
        for i, b in enumerate(points):
            a, c = points[i - 1], points[(i + 1) % len(points)]
            if abs(_cross(a, b, c)) > _CROSS_EPS:
                kept.append(b)
                continue
            if math.dist(a, c) + _EPS < max(math.dist(a, b), math.dist(b, c)):
                raise PartOperationsError("outline doubles back along an edge")
            changed = True
        points = kept
    if len(points) < 3:
        raise PartOperationsError("outline collapses to a line")

    count = len(points)
    for i in range(count):
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue
            if _segments_touch(points[i], points[(i + 1) % count], points[j], points[(j + 1) % count]):
                raise PartOperationsError("outline self-intersects")

    area = polygon_area(points)
    if abs(area) <= _AREA_EPS:
        raise PartOperationsError("outline has zero area")
    if area < 0:
        points.reverse()
    return tuple(points)


def _profile(value: object) -> tuple[Vec2, ...]:
    """Fit the supplied profile ratios to radius 0.5 and height 1."""
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not 2 <= len(value) <= MAX_PROFILE_POINTS
    ):
        raise PartOperationsError(f"profile must contain 2 to {MAX_PROFILE_POINTS} points")

    points: list[Vec2] = []
    for i, raw in enumerate(value):
        radius, height = _pair(raw, f"profile[{i}]")
        if radius <= 0.0:
            raise PartOperationsError(f"profile[{i}] radius must be positive")
        points.append((radius, height))
    for i in range(len(points) - 1):
        if not points[i][1] < points[i + 1][1]:
            raise PartOperationsError("profile heights must be strictly increasing")
    if points[0][1] != 0.0:
        raise PartOperationsError("profile must start at height 0")
    max_radius = max(radius for radius, _ in points)
    final_height = points[-1][1]
    return tuple((0.5 * (radius / max_radius), height / final_height) for radius, height in points)


def _is_convex(points: Sequence[Vec2]) -> bool:
    count = len(points)
    return all(
        _cross(points[i - 1], points[i], points[(i + 1) % count]) > _CROSS_EPS
        for i in range(count)
    )


def _left_normal(a: Vec2, b: Vec2) -> Vec2:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length <= _EPS:
        raise PartOperationsError("outline has a degenerate edge")
    return -dy / length, dx / length


def _inset_convex(points: Sequence[Vec2], amount: float) -> list[Vec2]:
    """Miter-offset a convex counter-clockwise polygon inward by ``amount``."""
    if not _is_convex(points):
        raise PartOperationsError("bevel requires a convex extrude outline")
    count = len(points)
    inset: list[Vec2] = []
    for i, vertex in enumerate(points):
        a, c = points[i - 1], points[(i + 1) % count]
        first, second = _left_normal(a, vertex), _left_normal(vertex, c)
        scale = 1.0 + first[0] * second[0] + first[1] * second[1]
        if scale <= _CROSS_EPS:
            raise PartOperationsError("bevel is infeasible at a sharp corner")
        inset.append(
            (
                vertex[0] + amount * (first[0] + second[0]) / scale,
                vertex[1] + amount * (first[1] + second[1]) / scale,
            )
        )

    if polygon_area(inset) <= _AREA_EPS:
        raise PartOperationsError("bevel collapses the cap outline")
    # Pairwise line intersections can exist even when the inward offset region
    # is empty (a triangle bevel larger than its inradius).  Every inset
    # vertex must sit at least ``amount`` inside every original edge.
    for i in range(count):
        normal = _left_normal(points[i], points[(i + 1) % count])
        for point in inset:
            distance = (point[0] - points[i][0]) * normal[0] + (point[1] - points[i][1]) * normal[1]
            if distance < amount - _EPS:
                raise PartOperationsError("bevel is too large for the cap outline")
    for i, point in enumerate(inset):
        if math.dist(point, inset[(i + 1) % count]) <= _EPS:
            raise PartOperationsError("bevel collapses an outline edge")
        if _cross(inset[i - 1], point, inset[(i + 1) % count]) <= _CROSS_EPS:
            raise PartOperationsError("bevel collapses the cap outline")
    return inset


def _triangulate_polygon(points: Sequence[Vec2]) -> list[Face]:
    """Ear-clip a simple counter-clockwise polygon without collinear corners."""
    count = len(points)
    if count == 3:
        return [(0, 1, 2)]

    indices = list(range(count))
    triangles: list[Face] = []
    guard = 0
    while len(indices) > 3:
        guard += 1
        if guard > count * count:
            raise PartOperationsError("outline could not be triangulated")
        ear = -1
        size = len(indices)
        for position in range(size):
            previous = indices[position - 1]
            current = indices[position]
            following = indices[(position + 1) % size]
            if _cross(points[previous], points[current], points[following]) <= _CROSS_EPS:
                continue
            triangle = (points[previous], points[current], points[following])
            if any(
                _point_inside_triangle(points[other], triangle)
                for other in indices
                if other not in (previous, current, following)
            ):
                continue
            ear = position
            break
        if ear < 0:
            raise PartOperationsError("outline could not be triangulated")
        previous = indices[ear - 1]
        current = indices[ear]
        following = indices[(ear + 1) % len(indices)]
        triangles.append((previous, current, following))
        del indices[ear]
    triangles.append((indices[0], indices[1], indices[2]))
    return triangles


def _point_inside_triangle(point: Vec2, triangle: tuple[Vec2, Vec2, Vec2]) -> bool:
    a, b, c = triangle
    return (
        _cross(a, b, point) >= -_CROSS_EPS
        and _cross(b, c, point) >= -_CROSS_EPS
        and _cross(c, a, point) >= -_CROSS_EPS
    )


def _triangulate_face(vertices: Sequence[Vec3], face: Sequence[int]) -> list[Face]:
    """Split a quad or ear-clip a polygon face while keeping its winding."""
    if len(face) == 3:
        return [(face[0], face[1], face[2])]
    if len(face) == 4:
        a, b, c, d = face
        return [(a, b, c), (a, c, d)]

    points: list[Vec2] = [(vertices[index][0], vertices[index][1]) for index in face]
    reverse = polygon_area(points) < 0
    ordered = list(reversed(face)) if reverse else list(face)
    ordered_points: list[Vec2] = [(vertices[index][0], vertices[index][1]) for index in ordered]
    triangles = [
        (ordered[a], ordered[b], ordered[c])
        for a, b, c in _triangulate_polygon(ordered_points)
    ]
    if reverse:
        triangles = [(a, c, b) for a, b, c in triangles]
    return triangles


# --------------------------------------------------------------------------- parsing


def _require_keys(operation: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(operation)
    if actual == expected:
        return
    missing = expected - actual
    unknown = actual - expected
    details = []
    if missing:
        details.append("missing " + ", ".join(sorted(missing)))
    if unknown:
        details.append("unexpected " + ", ".join(sorted(repr(key) for key in unknown)))
    raise PartOperationsError(f"{label} has " + " and ".join(details))


def _operation_name(operation: object, index: int) -> str:
    if not isinstance(operation, Mapping):
        raise PartOperationsError(f"operations[{index}] must be an object")
    name = operation.get("op")
    if not isinstance(name, str):
        raise PartOperationsError(f"operations[{index}].op must be a string")
    return name


def _parse_extrude(operation: Mapping[str, Any]) -> _Plan:
    _require_keys(operation, {"op", "axis", "outline"}, "extrude")
    return _Plan(
        kind="extrude",
        axis=_axis(operation["axis"], "extrude.axis"),
        points=_outline(operation["outline"]),
    )


def _parse_revolve(operation: Mapping[str, Any]) -> _Plan:
    _require_keys(operation, {"op", "axis", "profile", "segments"}, "revolve")
    return _Plan(
        kind="revolve",
        axis=_axis(operation["axis"], "revolve.axis"),
        points=_profile(operation["profile"]),
        segments=_segments(operation["segments"], "revolve.segments"),
    )


def _parse_bevel(operation: Mapping[str, Any]) -> float:
    _require_keys(operation, {"op", "amount"}, "bevel")
    amount = _number(operation["amount"], "bevel.amount")
    if not 0.0 < amount < 0.5:
        raise PartOperationsError("bevel.amount must be in (0, 0.5)")
    return amount


def _parse_mirror(operation: Mapping[str, Any]) -> str:
    _require_keys(operation, {"op", "axis"}, "mirror")
    return _axis(operation["axis"], "mirror.axis")


def _parse_operations(operations: object) -> _Plan:
    if (
        not isinstance(operations, Sequence)
        or isinstance(operations, (str, bytes))
        or not 1 <= len(operations) <= MAX_OPERATIONS
    ):
        raise PartOperationsError(
            f"operations must be a non-empty list of at most {MAX_OPERATIONS} operations"
        )

    name = _operation_name(operations[0], 0)
    if name == "extrude":
        plan = _parse_extrude(operations[0])
    elif name == "revolve":
        plan = _parse_revolve(operations[0])
    else:
        raise PartOperationsError("the first operation must be extrude or revolve")

    index = 1
    bevel: float | None = None
    if index < len(operations) and _operation_name(operations[index], index) == "bevel":
        if plan.kind != "extrude":
            raise PartOperationsError("bevel is only supported after extrude")
        bevel = _parse_bevel(operations[index])
        index += 1

    mirror: str | None = None
    if index < len(operations) and _operation_name(operations[index], index) == "mirror":
        mirror = _parse_mirror(operations[index])
        index += 1

    if index != len(operations):
        raise PartOperationsError("operations must be one base, an optional bevel, then an optional mirror")

    if plan.kind == "extrude":
        count = len(plan.points)
        if bevel is None:
            vertices, triangles = 2 * count, 4 * count - 4
        else:
            vertices, triangles = 4 * count, 8 * count - 4
        _check_budget(vertices, triangles, "extrude" if bevel is None else "beveled extrude")
    else:
        segments = plan.segments
        assert segments is not None
        count = len(plan.points)
        _check_budget(segments * count + 2, 2 * segments * count, "revolve")

    return _Plan(
        kind=plan.kind,
        axis=plan.axis,
        points=plan.points,
        bevel=bevel,
        segments=plan.segments,
        mirror=mirror,
    )


def _check_budget(vertices: int, triangles: int, label: str) -> None:
    if vertices > MAX_VERTICES or triangles > MAX_TRIANGLES:
        raise PartOperationsError(
            f"{label} needs {vertices} vertices and {triangles} triangles; "
            f"the part limit is {MAX_VERTICES} vertices / {MAX_TRIANGLES} triangles"
        )


# --------------------------------------------------------------------------- construction


def _cycle(point: Vec3, axis: str) -> Vec3:
    """Map planar ``(u, v, w)`` coordinates onto a right-handed world frame."""
    u, v, w = point
    if axis == "z":
        return u, v, w
    if axis == "x":
        return w, u, v
    return v, w, u


def _build_extrude(points: tuple[Vec2, ...], axis: str, bevel: float | None) -> tuple[list[Vec3], list[Face]]:
    if bevel is None:
        local: Mesh = extrude(list(points), 1.0)
        faces: list[Face] = []
        for face in local.faces:
            faces.extend(_triangulate_face(local.vertices, face))
        return [_cycle(vertex, axis) for vertex in local.vertices], faces

    inner = _inset_convex(points, bevel)
    count = len(points)
    rings: list[list[Vec3]] = [
        [(u, v, 0.0) for u, v in inner],
        [(u, v, bevel) for u, v in points],
        [(u, v, 1.0 - bevel) for u, v in points],
        [(u, v, 1.0) for u, v in inner],
    ]
    vertices = [vertex for ring in rings for vertex in ring]

    faces = []
    bottom = _triangulate_polygon(inner)
    faces.extend((a, c, b) for a, b, c in bottom)
    top_offset = 3 * count
    faces.extend((top_offset + a, top_offset + b, top_offset + c) for a, b, c in bottom)
    for ring in range(3):
        lower = ring * count
        upper = (ring + 1) * count
        for i in range(count):
            j = (i + 1) % count
            faces.append((lower + i, lower + j, upper + j))
            faces.append((lower + i, upper + j, upper + i))

    return [_cycle(vertex, axis) for vertex in vertices], faces


def _build_revolve(points: tuple[Vec2, ...], axis: str, segments: int) -> tuple[list[Vec3], list[Face]]:
    local = lathe([(radius, height) for radius, height in points], segments)
    vertices = [_cycle((u + 0.5, v + 0.5, w), axis) for u, v, w in local.vertices]

    faces: list[Face] = []
    for face in local.faces:
        if len(face) == 3:
            faces.append((face[0], face[1], face[2]))
        elif len(face) == 4:
            a, b, c, d = face
            faces.append((a, b, c))
            faces.append((a, c, d))
        else:  # lathe only emits triangles and quads.
            raise PartOperationsError("revolve produced an unexpected face")
    return vertices, faces


def _mirror(vertices: list[Vec3], faces: list[Face], axis: str) -> tuple[list[Vec3], list[Face]]:
    if axis == "x":
        mirrored = [(1.0 - x, y, z) for x, y, z in vertices]
    elif axis == "y":
        mirrored = [(x, 1.0 - y, z) for x, y, z in vertices]
    else:
        mirrored = [(x, y, 1.0 - z) for x, y, z in vertices]
    # Reflection reverses orientation, so rewind every triangle.
    return mirrored, [(a, c, b) for a, b, c in faces]


def build_part_operations(operations: object) -> tuple[tuple[Vec3, ...], tuple[Face, ...]]:
    """Build a closed, outward-oriented triangle mesh from a strict operation list.

    Returns ``(vertices, triangles)`` with coordinates inside ``[0, 1]^3``.
    Raises :class:`PartOperationsError` for any invalid operation, infeasible
    bevel, or mesh that would exceed the shared vertex/triangle budget.
    """
    plan = _parse_operations(operations)
    if plan.kind == "extrude":
        vertices, faces = _build_extrude(plan.points, plan.axis, plan.bevel)
    else:
        assert plan.segments is not None
        vertices, faces = _build_revolve(plan.points, plan.axis, plan.segments)

    if plan.mirror is not None:
        vertices, faces = _mirror(vertices, faces, plan.mirror)

    # Construction is bounded by the validated inputs; this guards the
    # output contract if the builders ever diverge from it.
    if not all(0.0 <= coordinate <= 1.0 for vertex in vertices for coordinate in vertex):
        raise PartOperationsError("operations produced geometry outside the unit cube")
    return tuple(vertices), tuple(faces)

"""Procedural mesh operations for assembly parts.

The planner may not emit vertices or code, only a short, strict list of mesh
operations.  This module turns that list into a closed, outward-oriented
triangle mesh whose coordinates stay inside the unit part envelope
``[0, 1]^3``. Each part uses one base with optional modifiers. ``extrude``
uses a polygon; ``curve_extrude`` samples a closed cubic Bézier path.
``revolve`` uses radius/height pairs and ``loft`` joins scaled superellipse
sections with planar caps and optional radial waves. A convex extrusion can
have a single chamfer (``bevel``) or a multi-segment ``round`` on its caps.
``mirror`` can end any list.

Axes are cyclic permutations: ``z`` extrudes in ``(x, y)``, ``x`` in
``(y, z)`` and ``y`` in ``(z, x)``. Revolve profiles use relative coordinates:
the maximum radius becomes 0.5 and the heights are mapped to [0, 1].
Unknown keys, unknown operations and out-of-range values are rejected.
The caller owns topology, anchor and final-bound validation;
this module enforces complexity before generating geometry so an operation
list can never exceed :data:`MAX_VERTICES` or :data:`MAX_TRIANGLES`.

The F10 compiler calls the trusted metric kernels :func:`metric_outline`,
:func:`metric_extrude`, :func:`metric_revolve` and :func:`metric_loft`.
They work in local metres and never fit the result to the part envelope; the
compiler owns that mapping. Only a round section is centered in its own
perpendicular plane, at the widest half-size, so its authored radii and widths
stay unchanged.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .assembly_budget import PROCEDURAL_LIMIT, RING_SEGMENTS, procedural_limit, revolve_profile_limit
from .geometry import Mesh, Vec2, Vec3, extrude, lathe, polygon_area
from .quality_profile import chord_error

__all__ = [
    "MAX_OPERATIONS",
    "MAX_OUTLINE_POINTS",
    "MAX_TRIANGLES",
    "MAX_VERTICES",
    "PartOperationsError",
    "build_part_operations",
    "densify_operations",
    "metric_extrude",
    "metric_extrude_rings",
    "metric_loft",
    "metric_outline",
    "metric_revolve",
    "tessellation_provenance",
]

MAX_VERTICES, MAX_TRIANGLES = PROCEDURAL_LIMIT

MAX_OPERATIONS = 3
MAX_OUTLINE_POINTS = 64
_MAX_LOFT_SECTIONS = 32
_MAX_CURVE_POINTS = 128

# Linear tolerance for duplicate points and degenerate edges.
_EPS = 1e-9
# A radius whose fitted ring lands inside the duplicate tolerance is a tip.
# Measured against the widest ring, the triangles collapse below 1e-5.
_APEX_RATIO = 1e-5
# Cross products are areas, so they need a smaller tolerance.
_CROSS_EPS = 1e-12
_AREA_EPS = 1e-12

Face = tuple[int, int, int]

_AXES = {"x", "y", "z"}


class PartOperationsError(ValueError):
    """An operation list does not satisfy the procedural part contract."""


@dataclass(frozen=True, slots=True)
class _Plan:
    """Normalized operation list, ready to build."""

    kind: str
    axis: str
    points: tuple[Vec2, ...] = ()
    sections: tuple[Vec3, ...] = ()
    power: float = 2.0
    wave: tuple[int, float] | None = None
    bevel: float | None = None
    edge_steps: int = 1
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
    if isinstance(value, bool) or not isinstance(value, int) or value not in RING_SEGMENTS:
        allowed = ", ".join(map(str, RING_SEGMENTS))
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


def _outline(
    value: object, max_points: int = MAX_OUTLINE_POINTS, *, unit_square: bool = True,
) -> tuple[Vec2, ...]:
    """Validate and normalize a simple planar polygon to counter-clockwise order.

    ``unit_square`` enforces the v1 normalized envelope; a metric outline keeps
    its own local coordinates and is only checked for being a simple polygon.
    """
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not 3 <= len(value) <= max_points
    ):
        raise PartOperationsError(f"outline must contain 3 to {max_points} points")

    points = [_pair(raw, f"outline[{i}]") for i, raw in enumerate(value)]
    if unit_square:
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
                raise PartOperationsError(f"outline has duplicate points: outline[{j}] and outline[{i}]")

    # Collinear samples do not change the shape.  A U-turn instead overlaps
    # the previous edge and is not a simple polygon.
    changed = True
    source_indices = list(range(len(points)))
    while changed and len(points) >= 3:
        changed = False
        kept: list[Vec2] = []
        kept_indices: list[int] = []
        for i, b in enumerate(points):
            a, c = points[i - 1], points[(i + 1) % len(points)]
            if abs(_cross(a, b, c)) > _CROSS_EPS:
                kept.append(b)
                kept_indices.append(source_indices[i])
                continue
            if math.dist(a, c) + _EPS < max(math.dist(a, b), math.dist(b, c)):
                raise PartOperationsError(
                    f"outline doubles back at outline[{source_indices[i]}]: "
                    f"edges outline[{source_indices[i - 1]}]->outline[{source_indices[i]}] and "
                    f"outline[{source_indices[i]}]->outline[{source_indices[(i + 1) % len(points)]}] "
                    "retrace each other; walk the perimeter once"
                )
            changed = True
        points = kept
        source_indices = kept_indices
    if len(points) < 3:
        raise PartOperationsError("outline collapses to a line")

    count = len(points)
    for i in range(count):
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue
            if _segments_touch(points[i], points[(i + 1) % count], points[j], points[(j + 1) % count]):
                raise PartOperationsError(
                    f"outline self-intersects: edge outline[{source_indices[i]}]->"
                    f"outline[{source_indices[(i + 1) % count]}] intersects edge "
                    f"outline[{source_indices[j]}]->outline[{source_indices[(j + 1) % count]}]"
                )

    area = polygon_area(points)
    if abs(area) <= _AREA_EPS:
        raise PartOperationsError("outline has zero area")
    if area < 0:
        points.reverse()
    return tuple(points)


def _profile_points(value: object, segments: int, hint: str) -> list[Vec2]:
    """Validate an open meridian of radius/height pairs, without fitting it."""
    limit = revolve_profile_limit(segments)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not 2 <= len(value) <= limit
    ):
        raise PartOperationsError(
            f"profile must contain 2 to {limit} points at {segments} segments; "
            "list only corners, a straight side needs two points"
        )

    points: list[Vec2] = []
    for i, raw in enumerate(value):
        if isinstance(raw, str):
            raise PartOperationsError(
                f"profile[{i}] is a string; write every point as a two-number array {hint}"
            )
        radius, height = _pair(raw, f"profile[{i}]")
        if radius < 0.0:
            raise PartOperationsError(f"profile[{i}] radius must not be negative")
        if radius == 0.0 and 0 < i < len(value) - 1:
            raise PartOperationsError(
                f"profile[{i}] radius is zero inside the profile; a zero radius is allowed only "
                "at the first or last point, where it closes the end in a point"
            )
        points.append((radius, height))
    for i in range(len(points) - 1):
        if points[i][1] >= points[i + 1][1]:
            raise PartOperationsError(
                f"profile heights must strictly increase; points {i} and {i + 1} have heights "
                f"{points[i][1]:g} and {points[i + 1][1]:g}. Use one {hint} per level, bottom to top"
            )
    return points


def _metric_profile(value: object, segments: int) -> tuple[Vec2, ...]:
    """Validate a physical ``[radius_m, height_m]`` profile without fitting it."""
    points = _profile_points(value, segments, "[radius_m,height_m]")
    max_radius = max(radius for radius, _ in points)
    if max_radius <= 0.0:
        raise PartOperationsError("profile needs at least one positive radius to enclose a volume")
    if not math.isfinite(points[-1][1] - points[0][1]):
        raise PartOperationsError("profile height span must be finite")
    # Ring vertices reach ``2 * max_radius`` from the axis after centering, so a
    # radius near the float limit would overflow a coordinate to infinity.
    if not math.isfinite(2.0 * max_radius):
        raise PartOperationsError(f"profile radius {max_radius:g} m is outside the supported range")
    # An end thinner than the widest ring by this fraction lands within the
    # duplicate/zero-area tolerance once the compiler normalizes its validation
    # copy, whatever the part's real size. Closing it in one shared apex is the
    # only manifold repair; an interior ring is rejected because it has none.
    threshold = max_radius * _APEX_RATIO
    for i, (radius, height) in enumerate(points):
        if radius <= 0.0 or radius > threshold:
            continue
        if 0 < i < len(points) - 1:
            raise PartOperationsError(
                f"profile[{i}] radius {radius:g} m is too thin against the {max_radius:g} m widest "
                f"ring to tessellate at {segments} segments"
            )
        points[i] = (0.0, height)
    return tuple(points)


def _profile(value: object, segments: int) -> tuple[Vec2, ...]:
    """Fit the supplied profile ratios to radius 0.5 and height 1."""
    points = _profile_points(value, segments, "[radius,height]")
    minimum = points[0][1]
    span = points[-1][1] - minimum
    if not math.isfinite(span):
        raise PartOperationsError("profile height span must be finite")
    max_radius = max(radius for radius, _ in points)
    if max_radius <= 0.0:
        raise PartOperationsError("profile needs at least one positive radius to enclose a volume")
    # After fitting, an end thinner than this fraction of the widest ring lands
    # within the duplicate/degenerate tolerance and its triangles collapse.
    # Snap such an end to a true apex instead of failing a reply that means a
    # tip. The ratio is unit-free, so meters and millimetres behave alike.
    threshold = max_radius * _APEX_RATIO
    if points[0][0] <= threshold:
        points[0] = (0.0, points[0][1])
    if points[-1][0] <= threshold:
        points[-1] = (0.0, points[-1][1])
    return tuple((0.5 * (radius / max_radius), (height - minimum) / span) for radius, height in points)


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


def _samples(count: int) -> Iterator[tuple[float, float, float, float]]:
    for i in range(count):
        t = i / count
        s = 1.0 - t
        yield s**3, 3 * s * s * t, 3 * s * t * t, t**3


def _cubic_controls(curves: object, start: Vec2, label: str) -> list[Vec2]:
    """Validate closed cubic Bézier segments and return start plus control points."""
    if not isinstance(curves, (list, tuple)) or not 2 <= len(curves) <= 16:
        raise PartOperationsError(f"{label}.curves must contain 2 to 16 cubic segments")
    controls = [start]
    for index, curve in enumerate(curves):
        if not isinstance(curve, (list, tuple)) or len(curve) != 3:
            raise PartOperationsError(f"curves[{index}] needs two control points and an endpoint")
        controls.extend(_pair(point, f"curves[{index}][{i}]") for i, point in enumerate(curve))
    if controls[-1] != start:
        raise PartOperationsError(f"{label} must end at start to close the contour")
    return controls


def _sample_cubic(controls: Sequence[Vec2], steps: int, *, clamp: bool = False) -> list[Vec2]:
    """Sample each cubic segment into its own local coordinates."""
    weights = tuple(_samples(steps))
    outline: list[Vec2] = []
    for i in range(0, len(controls) - 1, 3):
        (ax, ay), (bx, by), (cx, cy), (dx, dy) = controls[i:i + 4]
        for a, b, c, d in weights:
            u = a * ax + b * bx + c * cx + d * dx
            v = a * ay + b * by + c * cy + d * dy
            outline.append((min(1.0, u), min(1.0, v)) if clamp else (u, v))
    return outline


def _integer(value: object, label: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise PartOperationsError(f"{label} must be an integer in [{minimum}, {maximum}]")
    return value


def _parse_curve_extrude(operation: Mapping[str, Any]) -> _Plan:
    _require_keys(operation, {"op", "axis", "start", "curves", "steps"}, "curve_extrude")
    axis = _axis(operation["axis"], "curve_extrude.axis")
    steps = _integer(operation["steps"], "curve_extrude.steps", 2, 12)
    start = _pair(operation["start"], "curve_extrude.start")
    controls = _cubic_controls(operation["curves"], start, "curve_extrude")
    if (len(controls) - 1) // 3 * steps > _MAX_CURVE_POINTS:
        raise PartOperationsError(f"curve_extrude exceeds {_MAX_CURVE_POINTS} outline samples")
    # Normalize once before sampling so arbitrary input units don't affect the curve check.
    low_u, low_v = min(u for u, _ in controls), min(v for _, v in controls)
    span = max(max(u for u, _ in controls) - low_u, max(v for _, v in controls) - low_v)
    if not 0.0 < span < math.inf:
        raise PartOperationsError("curve_extrude needs a finite, nonzero control envelope")
    controls = [((u - low_u) / span, (v - low_v) / span) for u, v in controls]
    return _Plan(
        kind="extrude",
        axis=axis,
        points=_outline(_sample_cubic(controls, steps, clamp=True), _MAX_CURVE_POINTS),
    )


def _parse_revolve(operation: Mapping[str, Any]) -> _Plan:
    _require_keys(operation, {"op", "axis", "profile", "segments"}, "revolve")
    segments = _segments(operation["segments"], "revolve.segments")
    return _Plan(
        kind="revolve",
        axis=_axis(operation["axis"], "revolve.axis"),
        points=_profile(operation["profile"], segments),
        segments=segments,
    )


def _parse_loft(operation: Mapping[str, Any]) -> _Plan:
    keys = {"op", "axis", "sections", "power", "segments"}
    _require_keys(operation, keys | {"wave"} if "wave" in operation else keys, "loft")
    segments = _segments(operation["segments"], "loft.segments")
    axis = _axis(operation["axis"], "loft.axis")
    power = _number(operation["power"], "loft.power")
    if not 2.0 <= power <= 8.0:
        raise PartOperationsError("loft.power must be in [2, 8]")
    raw_sections = operation["sections"]
    if not isinstance(raw_sections, (list, tuple)) or not 2 <= len(raw_sections) <= _MAX_LOFT_SECTIONS:
        raise PartOperationsError(f"loft.sections must contain 2 to {_MAX_LOFT_SECTIONS} sections")
    _check_budget(segments * len(raw_sections) + 2, 2 * segments * len(raw_sections), "loft")
    sections: list[Vec3] = []
    for i, raw in enumerate(raw_sections):
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise PartOperationsError(f"sections[{i}] must be [height, width, depth]")
        z, width, depth = (_number(x, f"sections[{i}]") for x in raw)
        if not (0 <= z <= 1 and 0 < width <= 1 and 0 < depth <= 1):
            raise PartOperationsError(f"sections[{i}] needs height in [0, 1] and widths in (0, 1]")
        if sections and z <= sections[-1][0]:
            raise PartOperationsError("loft section heights must strictly increase")
        sections.append((z, width, depth))
    if sections[0][0] != 0.0 or sections[-1][0] != 1.0:
        raise PartOperationsError("loft must have its first and final sections at heights 0 and 1")
    wave = _wave(operation["wave"], segments) if "wave" in operation else None
    return _Plan(kind="loft", axis=axis, sections=tuple(sections), segments=segments, power=power, wave=wave)


def _wave(value: object, segments: int) -> tuple[int, float]:
    if not isinstance(value, Mapping):
        raise PartOperationsError("loft.wave must have count and amount")
    _require_keys(value, {"count", "amount"}, "loft.wave")
    count = _integer(value["count"], "loft.wave.count", 2, segments // 4)
    amount = _number(value["amount"], "loft.wave.amount")
    if not 0 < amount <= 0.2:
        raise PartOperationsError("loft.wave.amount must be in (0, 0.2]")
    return count, amount


def _parse_round(operation: Mapping[str, Any], op: str) -> tuple[float, int]:
    keys = {"op", "amount", "steps"} if op == "round" else {"op", "amount"}
    _require_keys(operation, keys, op)
    amount = _number(operation["amount"], f"{op}.amount")
    if not 0.0 < amount < 0.5:
        raise PartOperationsError(f"{op}.amount must be in (0, 0.5)")
    steps = _integer(operation["steps"], "round.steps", 2, 8) if op == "round" else 1
    return amount, steps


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
    elif name == "curve_extrude":
        plan = _parse_curve_extrude(operations[0])
    elif name == "revolve":
        plan = _parse_revolve(operations[0])
    elif name == "loft":
        plan = _parse_loft(operations[0])
    else:
        raise PartOperationsError("the first operation must be extrude, curve_extrude, revolve or loft")
    bases = ("extrude", "curve_extrude", "revolve", "loft")
    for index in range(1, len(operations)):
        if (extra := _operation_name(operations[index], index)) in bases:
            raise PartOperationsError(f"operations[{index}] is a second base ({extra!r}); use exactly one base")

    index = 1
    if index < len(operations) and (modifier := _operation_name(operations[index], index)) in ("bevel", "round"):
        if plan.kind != "extrude":
            raise PartOperationsError(f"{modifier} is only supported after extrude or curve_extrude")
        bevel, steps = _parse_round(operations[index], modifier)
        plan = replace(plan, bevel=bevel, edge_steps=steps)
        index += 1

    mirror: str | None = None
    if index < len(operations) and _operation_name(operations[index], index) == "mirror":
        mirror = _parse_mirror(operations[index])
        index += 1

    if index != len(operations):
        unsupported = _operation_name(operations[index], index)
        raise PartOperationsError(
            f"operations[{index}].op {unsupported!r} is not supported here; use one base, optional edge treatment, "
            "then an optional mirror"
        )

    if plan.kind == "extrude":
        count = len(plan.points)
        rings = 2 if plan.bevel is None else 2 * (plan.edge_steps + 1)
        _check_budget(rings * count, 2 * rings * count - 4, name)
    elif plan.kind == "revolve":
        segments = plan.segments
        assert segments is not None
        count = len(plan.points)
        _check_budget(segments * count + 2, 2 * segments * count, "revolve")

    return replace(plan, mirror=mirror)


def _check_budget(vertices: int, triangles: int, label: str) -> None:
    max_vertices, max_triangles = procedural_limit(label)
    if vertices > max_vertices or triangles > max_triangles:
        raise PartOperationsError(
            f"{label} needs {vertices} vertices and {triangles} triangles; "
            f"the part limit is {max_vertices} vertices / {max_triangles} triangles"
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


def _build_extrude(
    points: tuple[Vec2, ...], axis: str, bevel: float | None, steps: int,
) -> tuple[list[Vec3], list[Face]]:
    if bevel is None:
        local: Mesh = extrude(list(points), 1.0)
        faces: list[Face] = []
        for face in local.faces:
            faces.extend(_triangulate_face(local.vertices, face))
        return [_cycle(vertex, axis) for vertex in local.vertices], faces

    inner = _inset_convex(points, bevel)
    count = len(points)
    lower: list[tuple[list[Vec2], float]] = [(inner, 0.0)]
    for i in range(1, steps):
        angle = math.pi / 2 * i / steps
        t = math.sin(angle)
        section = [(u + (x - u) * t, v + (y - v) * t) for (u, v), (x, y) in zip(inner, points, strict=True)]
        lower.append((section, bevel * (1.0 - math.cos(angle))))
    lower.append((list(points), bevel))
    rings = lower + [(section, 1.0 - height) for section, height in reversed(lower)]
    vertices = [_cycle((u, v, height), axis) for section, height in rings for u, v in section]

    faces = []
    bottom = _triangulate_polygon(inner)
    faces.extend((a, c, b) for a, b, c in bottom)
    top_offset = (len(rings) - 1) * count
    faces.extend((top_offset + a, top_offset + b, top_offset + c) for a, b, c in bottom)
    faces.extend(_ring_sides(count, len(rings)))
    return vertices, faces


def _ring_sides(count: int, rings: int) -> Iterator[Face]:
    for ring in range(rings - 1):
        lower = ring * count
        upper = lower + count
        for i in range(count):
            j = (i + 1) % count
            yield lower + i, lower + j, upper + j
            yield lower + i, upper + j, upper + i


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


def _loft_rim(power: float, wave: tuple[int, float] | None, segments: int) -> list[Vec2]:
    """Unit-section superellipse offsets, optionally modulated by the radial wave."""
    rim = []
    exponent = 2.0 / power
    for i in range(segments):
        angle = math.tau * i / segments
        c, s = math.cos(angle), math.sin(angle)
        # Snap the cardinal axes before taking a fractional power.
        u = 0.0 if abs(c) < _EPS else math.copysign(abs(c)**exponent, c)
        v = 0.0 if abs(s) < _EPS else math.copysign(abs(s)**exponent, s)
        if wave is not None:
            count, amount = wave
            modulation = (1.0 + amount * math.cos(angle * count)) / (1.0 + amount)
            u, v = u * modulation, v * modulation
        rim.append((u / 2, v / 2))
    return rim


def _build_loft(plan: _Plan, segments: int) -> tuple[list[Vec3], list[Face]]:
    rim = _loft_rim(plan.power, plan.wave, segments)
    vertices = [
        _cycle((0.5 + u * width, 0.5 + v * depth, z), plan.axis)
        for z, width, depth in plan.sections for u, v in rim
    ]
    bottom, top = len(vertices), len(vertices) + 1
    vertices.extend((_cycle((0.5, 0.5, 0.0), plan.axis), _cycle((0.5, 0.5, 1.0), plan.axis)))
    faces = list(_ring_sides(segments, len(plan.sections)))
    upper = bottom - segments
    for i in range(segments):
        j = (i + 1) % segments
        faces.extend(((bottom, j, i), (top, upper + i, upper + j)))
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


def _prepare_revolve(base: dict[str, Any]) -> dict[str, Any]:
    """Expand equally spaced radii or remove radial walks already filled by the end caps."""
    segments = _segments(base.get("segments"), "revolve.segments")
    limit = revolve_profile_limit(segments)
    if "radii" in base:
        _require_keys(base, {"op", "axis", "segments", "radii"}, "revolve")
        radii = base["radii"]
        if not isinstance(radii, list) or not 2 <= len(radii) <= limit:
            raise PartOperationsError(f"revolve.radii must contain 2 to {limit} radii")
        return {
            "op": "revolve", "axis": base["axis"], "segments": segments,
            "profile": [[radius, i / (len(radii) - 1)] for i, radius in enumerate(radii)],
        }
    profile = base.get("profile")
    if not isinstance(profile, list) or not 2 <= len(profile) <= limit:
        return base  # Leave malformed or over-budget inputs to the regular validator.
    points = [_pair(point, f"profile[{i}]") for i, point in enumerate(profile)]
    start, end = 0, len(points) - 1
    while start < end and points[start][1] == points[start + 1][1] and 0 <= points[start][0] <= points[start + 1][0]:
        start += 1
    while end > start and points[end][1] == points[end - 1][1] and 0 <= points[end][0] <= points[end - 1][0]:
        end -= 1
    if start == end:
        raise PartOperationsError(
            "profile has zero height. Use radii instead of profile for equally spaced rings, e.g. radii:[1,1]"
        )
    if start == 0 and end == len(points) - 1:
        return base
    return {**base, "profile": profile[start:end + 1]}


def prepare_assembly_operations(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize model-authored operations without changing the solid."""
    if not 1 <= len(operations) <= MAX_OPERATIONS:
        raise PartOperationsError(f"operations must contain 1 to {MAX_OPERATIONS} entries")
    base = operations[0]
    name = _operation_name(base, 0)
    if name == "revolve" and "segments" in base:
        prepared = _prepare_revolve(base)
        return operations if prepared is base else [prepared, *operations[1:]]
    if name != "extrude":
        return operations
    points = base.get("outline")
    if not isinstance(points, list) or not 3 <= len(points) <= MAX_OUTLINE_POINTS:
        raise PartOperationsError(f"extrude.outline must be a list of 3 to {MAX_OUTLINE_POINTS} points")
    parsed: list[Vec2] = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2 or any(
            isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) for c in point
        ):
            raise PartOperationsError(f"outline[{index}] must be a finite two-number array")
        parsed.append((float(point[0]), float(point[1])))
    u, v = zip(*parsed, strict=True)
    low_u, low_v = min(u), min(v)
    span_u, span_v = max(u) - low_u, max(v) - low_v
    span = max(span_u, span_v)
    if not 0.0 < span < math.inf:
        raise PartOperationsError(
            "extrude.outline must have finite nonzero size; give distinct perimeter corners, "
            "not repeated dimensions. For a rectangle use [[0,0],[1,0],[1,1],[0,1]]"
        )
    if span_u <= _EPS or span_v <= _EPS:
        raise PartOperationsError(
            "extrude.outline is degenerate (zero span along u or v): every point lies on one line. "
            "Give >=3 non-collinear 2D corners spanning both u and v (e.g. [[0,0],[1,0],[1,1],[0,1]])"
        )
    outline = [[(x - low_u) / span, (y - low_v) / span] for x, y in parsed]
    return [{**base, "outline": outline}, *operations[1:]]


def densify_operations(
    operations: list[dict[str, Any]], size_m: Sequence[float], tessellation: Any,
) -> list[dict[str, Any]]:
    """Let the profile's chord tolerance raise the ring count of a round recipe.

    The radius is the real section radius in metres, not the normalized one, so
    the tolerance means the same thing on a 6 cm handle and a 2 m column. A
    recipe's own ``segments`` stays a floor: the policy may add rings, never
    remove the density the author asked for. A count that would leave the
    allowed set or exceed the part budget is reported rather than clamped, so a
    silently coarser part cannot pass as the requested density.
    """
    if not tessellation.derive_from_chord or not operations:
        return operations
    base = operations[0]
    if not isinstance(base, Mapping) or base.get("op") not in ("revolve", "loft"):
        return operations
    segments = base.get("segments")
    if isinstance(segments, bool) or not isinstance(segments, int):
        return operations
    axis = _axis(base.get("axis"), f"{base['op']}.axis")
    section = tuple(index for index, name in enumerate("xyz") if name != axis)
    if len(section) != 2:
        return operations
    # A round section's largest real half-extent is the radius the tolerance applies to.
    radius_m = 0.5 * max(size_m[index] for index in section)
    chosen = max(segments, _rings_for(radius_m, tessellation))
    if chosen not in RING_SEGMENTS:
        raise PartOperationsError(
            f"{base['op']} at {radius_m:.4f}m needs {chosen} rings for the "
            f"{tessellation.chord_error_m}m tolerance, which the enforced profile does not allow"
        )
    return [{**base, "segments": chosen}, *operations[1:]]


def _rings_for(radius_m: float, tessellation: Any) -> int:
    """Densest allowed ring count meeting the tolerance; the densest allowed if none does.

    A part too large for the tolerance cannot be drawn finer than the profile
    allows, so the shortfall is returned as data by
    :func:`tessellation_provenance` instead of silently passing as the target.
    """
    for candidate in tessellation.segments:
        if chord_error(radius_m, candidate) <= tessellation.chord_error_m:
            return candidate
    return tessellation.segments[-1]


def tessellation_provenance(
    operations: list[dict[str, Any]], size_m: Sequence[float], tessellation: Any,
) -> dict[str, Any] | None:
    """Record what the policy achieved, so a missed tolerance is never invisible."""
    if not tessellation.derive_from_chord or not operations:
        return None
    base = operations[0]
    if not isinstance(base, Mapping) or base.get("op") not in ("revolve", "loft"):
        return None
    segments = base.get("segments")
    if isinstance(segments, bool) or not isinstance(segments, int) or segments not in RING_SEGMENTS:
        return None
    axis = _axis(base.get("axis"), f"{base['op']}.axis")
    section = tuple(index for index, name in enumerate("xyz") if name != axis)
    if len(section) != 2:
        return None
    radius_m = 0.5 * max(size_m[index] for index in section)
    achieved = chord_error(radius_m, segments)
    result: dict[str, Any] = {
        "segments": segments, "radius_m": radius_m,
        "chord_error_m": achieved, "target_chord_error_m": tessellation.chord_error_m,
    }
    if achieved > tessellation.chord_error_m:
        result["shortfall"] = True
    return result


def validate_assembly_operations(operations: list[dict[str, Any]]) -> str:
    """Validate the saved recipe and return its base operation without building a mesh."""
    prepared = prepare_assembly_operations(operations)
    _parse_operations(prepared)
    return _operation_name(prepared[0], 0)


def build_part_operations(operations: object) -> tuple[tuple[Vec3, ...], tuple[Face, ...]]:
    """Build a closed, outward-oriented triangle mesh from a strict operation list.

    Returns ``(vertices, triangles)`` with coordinates inside ``[0, 1]^3``.
    Raises :class:`PartOperationsError` for any invalid operation, infeasible
    bevel, or mesh that would exceed the shared vertex/triangle budget.
    """
    plan = _parse_operations(operations)
    if plan.kind == "extrude":
        vertices, faces = _build_extrude(plan.points, plan.axis, plan.bevel, plan.edge_steps)
    else:
        assert plan.segments is not None
        if plan.kind == "loft":
            vertices, faces = _build_loft(plan, plan.segments)
        else:
            vertices, faces = _build_revolve(plan.points, plan.axis, plan.segments)

    if plan.mirror is not None:
        vertices, faces = _mirror(vertices, faces, plan.mirror)

    # Construction is bounded by the validated inputs; this guards the
    # output contract if the builders ever diverge from it.
    if not all(0.0 <= coordinate <= 1.0 for vertex in vertices for coordinate in vertex):
        raise PartOperationsError("operations produced geometry outside the unit cube")
    return tuple(vertices), tuple(faces)


# --------------------------------------------------------------------------- metric kernels


def metric_outline(params: dict[str, Any]) -> tuple[Vec2, ...]:
    """Validate a planar outline in local metres.

    Accepts either ``{"outline": [[u, v], ...]}`` or the closed cubic Bézier
    form ``{"start": [u, v], "curves": [...], "steps": n}``. Coordinates are
    kept exactly as authored: no fit to a unit box and no translation. An open
    Bézier path is rejected because it cannot bound a face.
    """
    if not isinstance(params, Mapping):
        raise PartOperationsError("metric outline parameters must be an object")
    if "outline" in params:
        _require_keys(params, {"outline"}, "metric outline")
        return _outline(params["outline"], unit_square=False)
    _require_keys(params, {"start", "curves", "steps"}, "metric outline")
    start = _pair(params["start"], "outline.start")
    steps = _integer(params["steps"], "outline.steps", 2, 12)
    controls = _cubic_controls(params["curves"], start, "metric outline")
    if (len(controls) - 1) // 3 * steps > _MAX_CURVE_POINTS:
        raise PartOperationsError(f"metric outline exceeds {_MAX_CURVE_POINTS} contour samples")
    return _outline(_sample_cubic(controls, steps), _MAX_CURVE_POINTS, unit_square=False)


def _check_metric_vertices(vertices: Sequence[Vec3], label: str) -> None:
    """Every kernel promises finite local metres; a float overflow is a range error."""
    if not all(math.isfinite(coordinate) for vertex in vertices for coordinate in vertex):
        raise PartOperationsError(f"{label} produced non-finite coordinates; request a smaller part")


def _metric_edge(value: object, label: str, depth: float) -> tuple[float, int] | None:
    """Validate one cap treatment: ``None`` or ``[amount_m, steps]``."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PartOperationsError(f"{label} must be [amount_m, steps] or null")
    steps = value[1]
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 8:
        raise PartOperationsError(f"{label} steps must be an integer in [1, 8]")
    amount = _number(value[0], f"{label} amount_m")
    if not _EPS < amount < depth - _EPS:
        raise PartOperationsError(
            f"{label} amount_m must be a positive length shorter than depth; "
            f"got {amount:g} for depth {depth:g}"
        )
    return amount, steps


def _cap_sections(
    points: list[Vec2], amount: float, steps: int, *, top: bool, depth: float,
) -> list[tuple[list[Vec2], float]]:
    """Rings of one treated cap, from its flat face toward the straight wall."""
    inner = _inset_convex(points, amount)
    sections: list[tuple[list[Vec2], float]] = [(inner, 0.0)]
    for i in range(1, steps):
        angle = math.pi / 2 * i / steps
        t = math.sin(angle)
        sections.append((
            [(u + (x - u) * t, v + (y - v) * t) for (u, v), (x, y) in zip(inner, points, strict=True)],
            amount * (1.0 - math.cos(angle)),
        ))
    sections.append((list(points), amount))
    if top:
        return [(section, depth - height) for section, height in reversed(sections)]
    return sections


def metric_extrude(
    points: tuple[Vec2, ...],
    axis: str,
    depth: float,
    start: tuple[float, int] | None,
    end: tuple[float, int] | None,
) -> tuple[list[Vec3], list[Face]]:
    """Extrude metric points over ``[0, depth]`` along ``axis``.

    ``start`` and ``end`` independently chamfer (``steps=1``) or round
    (``steps>1``) a cap with a physical ``amount_m`` inset. The vertex count is
    ``len(points) * (2 + start_steps + end_steps)`` and the face count is
    ``2 * vertices - 4``, so the compiler can bound cost before calling.
    """
    outline = list(_outline(points, _MAX_CURVE_POINTS, unit_square=False))
    axis = _axis(axis, "extrude.axis")
    depth = _number(depth, "extrude.depth")
    if depth <= _EPS:
        raise PartOperationsError("extrude.depth must be a positive length in meters")

    start_edge = _metric_edge(start, "extrude.start", depth)
    end_edge = _metric_edge(end, "extrude.end", depth)
    if start_edge is not None and end_edge is not None and start_edge[0] + end_edge[0] >= depth - _EPS:
        raise PartOperationsError(
            "extrude.start and extrude.end bevels leave no straight side; "
            "reduce amount_m or increase depth"
        )

    sections: list[tuple[list[Vec2], float]] = []
    if start_edge is None:
        sections.append((outline, 0.0))
    else:
        sections.extend(_cap_sections(outline, *start_edge, top=False, depth=depth))
    if end_edge is None:
        sections.append((outline, depth))
    else:
        sections.extend(_cap_sections(outline, *end_edge, top=True, depth=depth))

    count = len(outline)
    vertices = [_cycle((u, v, height), axis) for section, height in sections for u, v in section]
    faces: list[Face] = []
    faces.extend((a, c, b) for a, b, c in _triangulate_polygon(sections[0][0]))
    top_offset = (len(sections) - 1) * count
    faces.extend((top_offset + a, top_offset + b, top_offset + c)
                 for a, b, c in _triangulate_polygon(sections[-1][0]))
    faces.extend(_ring_sides(count, len(sections)))
    _check_metric_vertices(vertices, "metric extrude")
    return vertices, faces


def _cap_triangles(rings: tuple[tuple[Vec2, ...], ...], points: list[Vec2]) -> list[Face]:
    """Triangulate verified rings without welding, adding points, or losing a contact."""
    import manifold3d

    # Disabling the convex fan also preserves authored collinear vertices at contacts.
    raw = manifold3d.triangulate(rings, allow_convex=False)
    if len(raw) != len(points) + 2 * (len(rings) - 1) - 2:
        raise PartOperationsError("cap triangulation changed the boundary vertex count")
    triangles: list[Face] = []
    areas = []
    edges: Counter[tuple[int, int]] = Counter()
    for row in raw:
        a, b, c = map(int, row)
        if min(a, b, c) < 0 or max(a, b, c) >= len(points):
            raise PartOperationsError("cap triangulation returned an unknown vertex")
        area = _cross(points[a], points[b], points[c])
        if area <= 0:
            raise PartOperationsError("cap triangulation produced a degenerate or reversed triangle")
        areas.append(area)
        triangles.append((a, b, c))
        edges.update(((a, b), (b, c), (c, a)))

    # Twice the signed area, relative to each ring's first point for small
    # profiles far from the origin. Holes have negative area by construction.
    expected = math.fsum(_cross(ring[0], ring[i - 1], ring[i]) for ring in rings for i in range(2, len(ring)))
    if not math.isclose(math.fsum(areas), expected, rel_tol=1e-9):
        raise PartOperationsError("cap triangle area differs from profile minus holes")
    offset = 0
    for ring in rings:
        for i in range(len(ring)):
            a, b = offset + i, offset + (i + 1) % len(ring)
            if edges.pop((a, b), 0) != 1 or (b, a) in edges:
                raise PartOperationsError("cap triangulation lost a profile boundary")
        offset += len(ring)
    if any(n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()):
        raise PartOperationsError("cap triangulation has an unpaired internal edge")
    return triangles


def metric_extrude_rings(
    rings: tuple[tuple[Vec2, ...], ...], axis: str, low: float, high: float,
) -> tuple[list[Vec3], list[Face], list[str], dict[str, list[int]]]:
    """Build the two ends from the same constrained cap; holes wind opposite the exterior.

    Only called after Profile2D validation, sampling and the full graph's cost check.
    """
    points = [point for ring in rings for point in ring]
    count = len(points)
    cap = _cap_triangles(rings, points)
    vertices = [_cycle((u, v, h), axis) for h in (low, high) for u, v in points]
    faces = [(a, c, b) for a, b, c in cap]
    faces.extend((a + count, b + count, c + count) for a, b, c in cap)
    labels = ["cap:start"] * len(cap) + ["cap:end"] * len(cap)
    curves = {}
    offset = 0
    for index, ring in enumerate(rings):
        wall = "wall:outer" if not index else f"hole:{index - 1}"
        for side, base in (("start", offset), ("end", offset + count)):
            curves[f"{wall}:{side}"] = [*range(base, base + len(ring)), base]
        for i in range(len(ring)):
            a, b = offset + i, offset + (i + 1) % len(ring)
            faces.extend(((a, b, b + count), (a, b + count, a + count)))
            labels.extend((wall, wall))
        offset += len(ring)
    return vertices, faces, labels, curves


def metric_revolve(profile: list[list[float]], axis: str, segments: int) -> tuple[list[Vec3], list[Face]]:
    """Revolve a physical ``[radius_m, height_m]`` profile around ``axis``.

    Heights stay absolute and radii keep their authored metres. The profile's
    widest ring sets the perpendicular centering at ``(max_radius, max_radius)``,
    so the solid's perpendicular extent starts at zero instead of being fit.
    """
    axis = _axis(axis, "revolve.axis")
    segments = _segments(segments, "revolve.segments")
    points = _metric_profile(profile, segments)
    max_radius = max(radius for radius, _ in points)
    base = points[0][1]
    # ``lathe`` requires its profile to start at z=0; the shared base is added
    # back below so the authored absolute heights survive unchanged.
    local = lathe([(radius, height - base) for radius, height in points], segments)
    vertices = [
        _cycle((u + max_radius, v + max_radius, w + base), axis) for u, v, w in local.vertices
    ]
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
    _check_metric_vertices(vertices, "metric revolve")
    return vertices, faces


def metric_loft(params: dict[str, Any]) -> tuple[list[Vec3], list[Face]]:
    """Loft physical sections ``[height_m, full_width_m, full_depth_m]``.

    Heights are absolute and only need to strictly increase. The perpendicular
    plane is centered at half the widest section's full width and depth, so a
    section keeps its authored size instead of being fit to a unit box.
    """
    if not isinstance(params, Mapping):
        raise PartOperationsError("loft parameters must be an object")
    keys = {"axis", "sections", "power", "segments"}
    _require_keys(params, keys | {"wave"} if "wave" in params else keys, "loft")
    axis = _axis(params["axis"], "loft.axis")
    segments = _segments(params["segments"], "loft.segments")
    power = _number(params["power"], "loft.power")
    if not 2.0 <= power <= 8.0:
        raise PartOperationsError("loft.power must be in [2, 8]")
    raw_sections = params["sections"]
    if not isinstance(raw_sections, (list, tuple)) or not 2 <= len(raw_sections) <= _MAX_LOFT_SECTIONS:
        raise PartOperationsError(f"loft.sections must contain 2 to {_MAX_LOFT_SECTIONS} sections")
    sections: list[Vec3] = []
    for i, raw in enumerate(raw_sections):
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise PartOperationsError(f"sections[{i}] must be [height_m, width_m, depth_m]")
        height, width, depth = (_number(x, f"sections[{i}]") for x in raw)
        if width <= _EPS or depth <= _EPS:
            raise PartOperationsError(f"sections[{i}] needs positive width and depth in meters")
        if sections and height <= sections[-1][0]:
            raise PartOperationsError("loft section heights must strictly increase")
        sections.append((height, width, depth))
    if not math.isfinite(sections[-1][0] - sections[0][0]):
        raise PartOperationsError("loft height span must be finite")

    wave = _wave(params["wave"], segments) if "wave" in params else None
    rim = _loft_rim(power, wave, segments)
    center_u = max(width for _, width, _ in sections) / 2
    center_v = max(depth for _, _, depth in sections) / 2
    vertices = [
        _cycle((center_u + u * width, center_v + v * depth, z), axis)
        for z, width, depth in sections for u, v in rim
    ]
    bottom, top = len(vertices), len(vertices) + 1
    vertices.extend((
        _cycle((center_u, center_v, sections[0][0]), axis),
        _cycle((center_u, center_v, sections[-1][0]), axis),
    ))
    faces = list(_ring_sides(segments, len(sections)))
    upper = bottom - segments
    for i in range(segments):
        j = (i + 1) % segments
        faces.extend(((bottom, j, i), (top, upper + i, upper + j)))
    _check_metric_vertices(vertices, "metric loft")
    return vertices, faces

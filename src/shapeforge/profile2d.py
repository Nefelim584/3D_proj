"""Explicit metric 2D profiles and one shared adaptive sampler.

A :class:`Profile2D` is authored in a named coordinate plane in local metres.
Every ring closes explicitly, holes are validated against the outer contour and
each other, and :func:`sample_profile` returns flat rings only after the whole
profile has been validated. Ring winding is normalised: the outer ring is
counter-clockwise in the plane's ``(u, v)`` frame and every hole clockwise, so
``axis`` is the plane normal and ``offset_m`` its component of ``origin_m``.

The sampler enforces a chord error, a tangent-turn error, a recursion depth and
a total point budget. Authored segment endpoints, contact parameters and
cardinal extrema are always present in the result; straight lines are never
subdivided.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly_limits import MAX_PART_LENGTH_M
from .geometry import Vec2

__all__ = [
    "MAX_PROFILE_HOLES",
    "MAX_PROFILE_POINTS",
    "MAX_RING_SEGMENTS",
    "ArcSegment",
    "CubicSegment",
    "LineSegment",
    "Profile2D",
    "QuadraticSegment",
    "Ring",
    "SampledProfile",
    "sample_profile",
]

MAX_RING_SEGMENTS = 64
MAX_PROFILE_HOLES = 8
MAX_PROFILE_POINTS = 4096
MAX_CONTACTS = 16

_EPS = 1e-9
_JOIN_EPS = 1e-6
_VALIDATION_DEPTH = 16
_VALIDATION_POINTS = 128

Finite = Annotated[float, Field(allow_inf_nan=False)]
Pair = Annotated[list[Finite], Field(min_length=2, max_length=2)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class _Segment(_Model):
    """Fields shared by every segment type; ``join`` applies at its start."""

    join: Literal["corner", "tangent", "curvature"] = "corner"
    contacts: Annotated[list[Finite], Field(max_length=MAX_CONTACTS)] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ordered_contacts(self) -> Self:
        previous = 0.0
        for index, contact in enumerate(self.contacts):
            if not 0.0 < contact < 1.0:
                raise ValueError(f"contacts[{index}] must be strictly between 0 and 1")
            if contact <= previous:
                raise ValueError("contacts must be strictly increasing")
            previous = contact
        return self


class LineSegment(_Segment):
    kind: Literal["line"]
    end: Pair


class ArcSegment(_Segment):
    kind: Literal["arc"]
    via: Pair
    end: Pair


class QuadraticSegment(_Segment):
    kind: Literal["quadratic"]
    control: Pair
    end: Pair


class CubicSegment(_Segment):
    kind: Literal["cubic"]
    control1: Pair
    control2: Pair
    end: Pair


Segment = Annotated[
    LineSegment | ArcSegment | QuadraticSegment | CubicSegment,
    Field(discriminator="kind"),
]


class Ring(_Model):
    """A closed contour. The last segment must end exactly at ``start``."""

    start: Pair
    segments: Annotated[list[Segment], Field(min_length=1, max_length=MAX_RING_SEGMENTS)]

    @model_validator(mode="after")
    def _explicitly_closed(self) -> Self:
        if self.segments[-1].end != self.start:
            raise ValueError("ring is open: the last segment must end exactly at start")
        return self


class Profile2D(_Model):
    """A planar outline with optional holes, in the named plane's local metres.

    ``bounds`` is ``[u_min, v_min, u_max, v_max]`` and every authored point must
    lie inside it. ``origin_m`` is an XYZ point in the surrounding part frame:
    its two in-plane components translate the sampled rings and its component
    along the plane normal becomes ``SampledProfile.offset_m``.
    """

    plane: Literal["xy", "yz", "zx"]
    units: Literal["m"]
    origin_m: Annotated[list[Finite], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )
    outer: Ring
    holes: Annotated[list[Ring], Field(max_length=MAX_PROFILE_HOLES)] = Field(default_factory=list)
    chord_m: Finite = Field(default=0.001, gt=0, le=float(MAX_PART_LENGTH_M))
    turn_deg: Finite = Field(default=12.0, gt=0, le=180)
    max_depth: int = Field(default=12, ge=0, le=20)
    bounds: Annotated[list[Finite], Field(min_length=4, max_length=4)] = Field(
        default_factory=lambda: [-float(MAX_PART_LENGTH_M), -float(MAX_PART_LENGTH_M),
                                 float(MAX_PART_LENGTH_M), float(MAX_PART_LENGTH_M)]
    )

    @model_validator(mode="after")
    def _bounded(self) -> Self:
        u_min, v_min, u_max, v_max = self.bounds
        if not (u_min < u_max and v_min < v_max):
            raise ValueError("bounds must be [u_min, v_min, u_max, v_max] with both spans positive")
        if any(abs(coordinate) > MAX_PART_LENGTH_M for coordinate in self.bounds):
            raise ValueError(f"bounds must lie within +/-{MAX_PART_LENGTH_M} m")
        if any(abs(coordinate) > MAX_PART_LENGTH_M for coordinate in self.origin_m):
            raise ValueError(f"origin_m must lie within +/-{MAX_PART_LENGTH_M} m")
        rings = [("outer", self.outer)]
        rings.extend((f"holes[{index}]", hole) for index, hole in enumerate(self.holes))
        for label, ring in rings:
            for u, v in _ring_points(ring):
                if not (u_min <= u <= u_max and v_min <= v <= v_max):
                    raise ValueError(f"{label}: point ({u:g}, {v:g}) is outside bounds")
        return self


@dataclass(frozen=True)
class SampledProfile:
    """Flat rings in plane coordinates, metres, origin offset already applied."""

    rings: tuple[tuple[Vec2, ...], ...]
    axis: str
    offset_m: float
    changes: tuple[str, ...]


# --------------------------------------------------------------------------- primitives


@dataclass(frozen=True)
class _Prim:
    kind: str
    start: Vec2
    end: Vec2
    controls: tuple[Vec2, ...] = ()
    center: Vec2 | None = None
    radius: float = 0.0
    theta0: float = 0.0
    sweep: float = 0.0
    join: str = "corner"

    def point(self, t: float) -> Vec2:
        if t == 0:
            return self.start
        if t == 1:
            return self.end
        if self.kind == "line":
            return _lerp(self.start, self.end, t)
        if self.kind == "arc":
            assert self.center is not None
            theta = self.theta0 + self.sweep * t
            return self.center[0] + self.radius * math.cos(theta), self.center[1] + self.radius * math.sin(theta)
        if self.kind == "quadratic":
            (p0, c, p1), s = self.controls, 1.0 - t
            return (s * s * p0[0] + 2 * s * t * c[0] + t * t * p1[0],
                    s * s * p0[1] + 2 * s * t * c[1] + t * t * p1[1])
        (p0, c1, c2, p3), s = self.controls, 1.0 - t
        return (s**3 * p0[0] + 3 * s * s * t * c1[0] + 3 * s * t * t * c2[0] + t**3 * p3[0],
                s**3 * p0[1] + 3 * s * s * t * c1[1] + 3 * s * t * t * c2[1] + t**3 * p3[1])

    def derivative(self, t: float) -> Vec2:
        if self.kind == "line":
            return self.end[0] - self.start[0], self.end[1] - self.start[1]
        if self.kind == "arc":
            theta = self.theta0 + self.sweep * t
            scale = self.radius * self.sweep
            return -scale * math.sin(theta), scale * math.cos(theta)
        if self.kind == "quadratic":
            p0, c, p1 = self.controls
            return (2 * ((1 - t) * (c[0] - p0[0]) + t * (p1[0] - c[0])),
                    2 * ((1 - t) * (c[1] - p0[1]) + t * (p1[1] - c[1])))
        p0, c1, c2, p3 = self.controls
        s = 1.0 - t
        return (3 * (s * s * (c1[0] - p0[0]) + 2 * s * t * (c2[0] - c1[0]) + t * t * (p3[0] - c2[0])),
                3 * (s * s * (c1[1] - p0[1]) + 2 * s * t * (c2[1] - c1[1]) + t * t * (p3[1] - c2[1])))

    def _second(self, t: float) -> Vec2:
        if self.kind == "quadratic":
            p0, c, p1 = self.controls
            return 2 * (p1[0] - 2 * c[0] + p0[0]), 2 * (p1[1] - 2 * c[1] + p0[1])
        p0, c1, c2, p3 = self.controls
        s = 1.0 - t
        return (6 * (s * (c2[0] - 2 * c1[0] + p0[0]) + t * (p3[0] - 2 * c2[0] + c1[0])),
                6 * (s * (c2[1] - 2 * c1[1] + p0[1]) + t * (p3[1] - 2 * c2[1] + c1[1])))

    def curvature(self, t: float) -> float:
        if self.kind == "line":
            return 0.0
        if self.kind == "arc":
            return math.copysign(1.0 / self.radius, self.sweep)
        first, second = self.derivative(t), self._second(t)
        speed = _norm(first)
        if speed <= _EPS:
            return 0.0
        return _cross(first, second) / speed**3

    def direction(self, t: float) -> Vec2:
        value = self.derivative(t)
        if _norm(value) > _EPS:
            return _unit(value)
        # A coincident control point still has a limiting tangent; use a local secant.
        delta = 1e-6
        value = _sub(self.point(min(1.0, t + delta)), self.point(max(0.0, t - delta)))
        if _norm(value) <= _EPS:
            raise ValueError("segment has no defined tangent direction")
        return _unit(value)

    def sub_controls(self, ta: float, tb: float) -> tuple[Vec2, ...]:
        span = tb - ta
        if self.kind == "quadratic":
            start = self.point(ta)
            return start, _add(start, _scale(self.derivative(ta), span / 2)), self.point(tb)
        start, end = self.point(ta), self.point(tb)
        return (start, _add(start, _scale(self.derivative(ta), span / 3)),
                _sub(end, _scale(self.derivative(tb), span / 3)), end)

    def flat(self, ta: float, tb: float, chord: float, turn: float) -> bool:
        if self.kind == "line":
            return True
        if self.kind == "arc":
            delta = abs(self.sweep) * (tb - ta)
            return self.radius * (1.0 - math.cos(delta / 2)) <= chord and delta <= turn
        controls = self.sub_controls(ta, tb)
        if any(_point_segment_distance(p, controls[0], controls[-1]) > chord for p in controls[1:-1]):
            return False
        # The derivative is a convex combination of these vectors. End
        # tangents alone can agree even when a cubic turns sharply in between.
        vectors = [_sub(b, a) for a, b in zip(controls, controls[1:]) if a != b]
        return all(_angle_between(a, b) <= turn for i, a in enumerate(vectors) for b in vectors[:i])

    def extrema(self) -> tuple[float, ...]:
        """Parameters where an in-plane coordinate reaches a local extremum."""
        if self.kind == "line":
            return ()
        if self.kind == "arc":
            low, high = sorted((self.theta0, self.theta0 + self.sweep))
            params = []
            for index in range(math.floor(low / (math.pi / 2)) - 1, math.ceil(high / (math.pi / 2)) + 2):
                t = (index * math.pi / 2 - self.theta0) / self.sweep
                if 0.0 < t < 1.0:
                    params.append(t)
            return tuple(sorted(set(params)))
        if self.kind == "quadratic":
            p0, c, p1 = self.controls
            result: list[float] = []
            for axis in (0, 1):
                delta = p1[axis] - 2 * c[axis] + p0[axis]
                if abs(delta) > 1e-15:
                    t = (p0[axis] - c[axis]) / delta
                    if 0.0 < t < 1.0:
                        result.append(t)
            return tuple(sorted(set(result)))
        p0, c1, c2, p3 = self.controls
        result = []
        for axis in (0, 1):
            quadratic = -p0[axis] + 3 * c1[axis] - 3 * c2[axis] + p3[axis]
            linear = 2 * (p0[axis] - 2 * c1[axis] + c2[axis])
            constant = c1[axis] - p0[axis]
            result.extend(root for root in _quadratic_roots(quadratic, linear, constant) if 0.0 < root < 1.0)
        return tuple(sorted(set(result)))


def _lerp(a: Vec2, b: Vec2, t: float) -> Vec2:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _add(a: Vec2, b: Vec2) -> Vec2:
    return a[0] + b[0], a[1] + b[1]


def _sub(a: Vec2, b: Vec2) -> Vec2:
    return a[0] - b[0], a[1] - b[1]


def _scale(a: Vec2, factor: float) -> Vec2:
    return a[0] * factor, a[1] * factor


def _dot(a: Vec2, b: Vec2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _cross(a: Vec2, b: Vec2) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _norm(a: Vec2) -> float:
    return math.hypot(a[0], a[1])


def _unit(a: Vec2) -> Vec2:
    length = _norm(a)
    return a[0] / length, a[1] / length


def _distance(a: Vec2, b: Vec2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_between(a: Vec2, b: Vec2) -> float:
    if _norm(a) <= _EPS or _norm(b) <= _EPS:
        return 0.0
    return abs(math.atan2(_cross(a, b), _dot(a, b)))


def _quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    if abs(a) <= 1e-15:
        return () if abs(b) <= 1e-15 else (-c / b,)
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return ()
    root = math.sqrt(discriminant)
    return (-b - root) / (2 * a), (-b + root) / (2 * a)


def _point_segment_distance(point: Vec2, a: Vec2, b: Vec2) -> float:
    span = _sub(b, a)
    length_squared = _dot(span, span)
    if length_squared <= 1e-24:
        return _distance(point, a)
    t = max(0.0, min(1.0, _dot(_sub(point, a), span) / length_squared))
    return _distance(point, _add(a, _scale(span, t)))


# --------------------------------------------------------------------------- building


def _pair(value: Pair) -> Vec2:
    return float(value[0]), float(value[1])


def _segment_points(segment: Segment) -> tuple[Vec2, ...]:
    end = _pair(segment.end)
    if isinstance(segment, LineSegment):
        return (end,)
    if isinstance(segment, ArcSegment):
        return (_pair(segment.via), end)
    if isinstance(segment, QuadraticSegment):
        return (_pair(segment.control), end)
    return _pair(segment.control1), _pair(segment.control2), end


def _ring_points(ring: Ring) -> list[Vec2]:
    points = [_pair(ring.start)]
    for segment in ring.segments:
        points.extend(_segment_points(segment))
    return points


def _circle(start: Vec2, via: Vec2, end: Vec2, label: str) -> tuple[Vec2, float, float, float]:
    ax, ay = start
    bx, by = via
    cx, cy = end
    b, c = _sub(via, start), _sub(end, start)
    determinant = 2 * _cross(b, c)
    b2, c2 = _dot(b, b), _dot(c, c)
    if abs(determinant) <= 1e-12 * max(b2, c2):
        raise ValueError(f"{label}: arc start, via and end are collinear")
    center = (ax + (b2 * c[1] - c2 * b[1]) / determinant,
              ay + (c2 * b[0] - b2 * c[0]) / determinant)
    radius = _distance(center, start)
    if radius <= _EPS:
        raise ValueError(f"{label}: arc has zero radius")
    theta0 = math.atan2(ay - center[1], ax - center[0])
    theta_via = math.atan2(by - center[1], bx - center[0])
    theta_end = math.atan2(cy - center[1], cx - center[0])
    to_via = (theta_via - theta0) % (2 * math.pi)
    to_end = (theta_end - theta0) % (2 * math.pi)
    if abs(to_end) <= 1e-12 or abs(to_via) <= 1e-12 or abs(to_via - to_end) <= 1e-12:
        raise ValueError(f"{label}: arc via must be strictly between its endpoints")
    # ``via`` selects which of the two arcs connects the endpoints.
    sweep = to_end if to_via < to_end else to_end - 2 * math.pi
    if abs(sweep) >= 2 * math.pi - _EPS:
        raise ValueError(f"{label}: arc sweep is degenerate")
    return center, radius, theta0, sweep


def _prim(segment: Segment, start: Vec2, label: str) -> _Prim:
    end = _pair(segment.end)
    if _distance(start, end) <= _EPS:
        raise ValueError(f"{label}: zero-length segment")
    join = segment.join
    if isinstance(segment, LineSegment):
        return _Prim("line", start, end, join=join)
    if isinstance(segment, ArcSegment):
        center, radius, theta0, sweep = _circle(start, _pair(segment.via), end, label)
        return _Prim("arc", start, end, center=center, radius=radius, theta0=theta0, sweep=sweep, join=join)
    controls: tuple[Vec2, ...]
    if isinstance(segment, QuadraticSegment):
        controls = (start, _pair(segment.control), end)
        kind = "quadratic"
    else:
        controls = (start, _pair(segment.control1), _pair(segment.control2), end)
        kind = "cubic"
    return _Prim(kind, start, end, controls=controls, join=join)


@dataclass(frozen=True)
class _RingData:
    label: str
    prims: tuple[_Prim, ...]
    breaks: tuple[tuple[float, ...], ...]

    @property
    def minimum(self) -> int:
        return sum(len(breaks) + 1 for breaks in self.breaks)


def _ring_data(ring: Ring, label: str) -> _RingData:
    prims: list[_Prim] = []
    breaks: list[tuple[float, ...]] = []
    start = _pair(ring.start)
    for index, segment in enumerate(ring.segments):
        prim = _prim(segment, start, f"{label}.segments[{index}]")
        prims.append(prim)
        # Keep authored contacts, not nearby numerical roots of the derivative.
        extrema = [t for t in prim.extrema() if 1e-12 < t < 1 - 1e-12
                   and all(abs(t - contact) > 1e-12 for contact in segment.contacts)]
        breaks.append(tuple(sorted((*segment.contacts, *_merge_params(extrema)))))
        start = prim.end
    return _RingData(label, tuple(prims), tuple(breaks))


def _merge_params(values: Sequence[float]) -> tuple[float, ...]:
    """Sorted parameters with values closer than ``1e-12`` collapsed."""
    result: list[float] = []
    for value in sorted(values):
        if not result or value - result[-1] > 1e-12:
            result.append(value)
    return tuple(result)


def _validate_joins(data: _RingData) -> None:
    for index, prim in enumerate(data.prims):
        if prim.join == "corner":
            continue
        previous = data.prims[index - 1]
        before, after = previous.direction(1.0), prim.direction(0.0)
        if _dot(before, after) <= 0.0 or _angle_between(before, after) > _JOIN_EPS:
            raise ValueError(f"{data.label}.segments[{index}]: join '{prim.join}' does not continue the tangent")
        if prim.join == "curvature" and abs(previous.curvature(1.0) - prim.curvature(0.0)) > _JOIN_EPS:
            raise ValueError(f"{data.label}.segments[{index}]: join 'curvature' is not curvature continuous")


# --------------------------------------------------------------------------- flattening


def _flatten(prim: _Prim, tolerance: float) -> list[Vec2]:
    """Bounded auxiliary approximation for curve intersection screening."""
    if prim.kind == "line":
        return [prim.start, prim.end]
    if prim.kind == "arc":
        ratio = max(-1.0, min(1.0, 1.0 - tolerance / prim.radius))
        delta = 2 * math.acos(ratio)
        steps = min(_VALIDATION_POINTS, max(2, math.ceil(abs(prim.sweep) / max(delta, 1e-12))))
        return [prim.point(index / steps) for index in range(steps + 1)]
    params = [0.0]
    _flatten_recursive(prim, 0.0, 1.0, 0, tolerance, _VALIDATION_POINTS - 1, params)
    params.append(1.0)
    return [prim.point(t) for t in params]


def _flatten_recursive(prim: _Prim, ta: float, tb: float, depth: int, tolerance: float,
                       budget: int, out: list[float]) -> None:
    """Split each half with half the remaining budget so resolution stays even."""
    if budget <= 0 or prim.flat(ta, tb, tolerance, math.pi):
        return
    if depth >= _VALIDATION_DEPTH:
        return
    middle = (ta + tb) / 2
    left = (budget - 1) // 2
    _flatten_recursive(prim, ta, middle, depth + 1, tolerance, left, out)
    out.append(middle)
    _flatten_recursive(prim, middle, tb, depth + 1, tolerance, budget - 1 - left, out)


def _segments_touch(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool:
    def side(origin: Vec2, one: Vec2, other: Vec2, threshold: float) -> int:
        value = _cross(_sub(one, origin), _sub(other, origin))
        return 1 if value > threshold else -1 if value < -threshold else 0

    threshold = 1e-12 * max(1.0, _distance(a, b)) * max(1.0, _distance(c, d))
    first, second = side(a, b, c, threshold), side(a, b, d, threshold)
    third, fourth = side(c, d, a, threshold), side(c, d, b, threshold)
    if first != second and third != fourth:
        return True
    return ((first == 0 and _point_segment_distance(c, a, b) <= _EPS)
            or (second == 0 and _point_segment_distance(d, a, b) <= _EPS)
            or (third == 0 and _point_segment_distance(a, c, d) <= _EPS)
            or (fourth == 0 and _point_segment_distance(b, c, d) <= _EPS))


def _boxes_apart(a: Vec2, b: Vec2, c: Vec2, d: Vec2, gap: float) -> bool:
    return (max(a[0], b[0]) + gap < min(c[0], d[0]) or max(c[0], d[0]) + gap < min(a[0], b[0])
            or max(a[1], b[1]) + gap < min(c[1], d[1]) or max(c[1], d[1]) + gap < min(a[1], b[1]))


def _polyline_touch(first: Sequence[Vec2], second: Sequence[Vec2], fixed: float) -> bool:
    """True when two open polylines come within ``fixed`` of each other."""
    for a, b in zip(first, first[1:]):
        for c, d in zip(second, second[1:]):
            if _boxes_apart(a, b, c, d, fixed):
                continue
            if _segments_touch(a, b, c, d):
                return True
            if min(_point_segment_distance(a, c, d), _point_segment_distance(b, c, d),
                   _point_segment_distance(c, a, b), _point_segment_distance(d, a, b)) <= fixed:
                return True
    return False


def _self_touch(points: Sequence[Vec2], *, closed: bool, fixed: float) -> bool:
    count = len(points)
    for first in range(count):
        second_limit = count if closed else count - 1
        for second in range(first + 2, second_limit):
            a, b = points[first], points[(first + 1) % count]
            c, d = points[second], points[(second + 1) % count]
            if closed and first == 0 and second == count - 1:
                continue
            if _boxes_apart(a, b, c, d, fixed):
                continue
            if _segments_touch(a, b, c, d):
                return True
            if min(_point_segment_distance(a, c, d), _point_segment_distance(b, c, d),
                   _point_segment_distance(c, a, b), _point_segment_distance(d, a, b)) <= fixed:
                return True
    return False


def _angle_on_arc(theta: float, theta0: float, sweep: float) -> bool:
    if sweep >= 0:
        delta = (theta - theta0) % (2 * math.pi)
    else:
        delta = (theta0 - theta) % (2 * math.pi)
    return delta <= abs(sweep) + _EPS or delta >= 2 * math.pi - _EPS


def _line_arc(line: _Prim, arc: _Prim) -> bool:
    assert arc.center is not None
    span = _sub(line.end, line.start)
    length_squared = _dot(span, span)
    if length_squared <= 1e-24:
        return False
    t = _dot(_sub(arc.center, line.start), span) / length_squared
    closest = _add(line.start, _scale(span, t))
    distance = _distance(closest, arc.center)
    tolerance = _EPS * max(1.0, arc.radius)
    if abs(distance - arc.radius) <= tolerance:
        if not 0.0 <= t <= 1.0:
            return False
        theta = math.atan2(closest[1] - arc.center[1], closest[0] - arc.center[0])
        return _angle_on_arc(theta, arc.theta0, arc.sweep)
    if distance > arc.radius + tolerance:
        return False
    offset = math.sqrt(max(0.0, arc.radius**2 - distance**2)) / math.sqrt(length_squared)
    for parameter in (t - offset, t + offset):
        if 0.0 <= parameter <= 1.0:
            point = _add(line.start, _scale(span, parameter))
            theta = math.atan2(point[1] - arc.center[1], point[0] - arc.center[0])
            if _angle_on_arc(theta, arc.theta0, arc.sweep):
                return True
    return False


def _strictly_on_arc(arc: _Prim, theta: float) -> bool:
    """True when ``theta`` lies inside the arc, away from both endpoints."""
    margin = 1e-9
    if arc.sweep >= 0:
        delta = (theta - arc.theta0) % (2 * math.pi)
        span = arc.sweep
    else:
        delta = (arc.theta0 - theta) % (2 * math.pi)
        span = -arc.sweep
    return margin < delta < span - margin


def _arc_arc(first: _Prim, second: _Prim) -> bool:
    assert first.center is not None and second.center is not None
    separation = _distance(first.center, second.center)
    tolerance = _EPS * max(1.0, first.radius, second.radius)
    if separation <= tolerance:
        if abs(first.radius - second.radius) > tolerance:
            return False
        angles = [first.theta0, first.theta0 + first.sweep / 2, first.theta0 + first.sweep]
        angles += [second.theta0, second.theta0 + second.sweep / 2, second.theta0 + second.sweep]
        return any(_strictly_on_arc(first, theta) and _strictly_on_arc(second, theta) for theta in angles)
    if separation > first.radius + second.radius + tolerance:
        return False
    if separation < abs(first.radius - second.radius) - tolerance:
        return False
    along = (separation**2 + first.radius**2 - second.radius**2) / (2 * separation)
    height = math.sqrt(max(0.0, first.radius**2 - along**2))
    base = _lerp(first.center, second.center, along / separation)
    normal = (-(second.center[1] - first.center[1]) / separation,
              (second.center[0] - first.center[0]) / separation)
    candidates = (_add(base, _scale(normal, height)), _sub(base, _scale(normal, height)))
    for point in candidates:
        theta_first = math.atan2(point[1] - first.center[1], point[0] - first.center[0])
        theta_second = math.atan2(point[1] - second.center[1], point[0] - second.center[0])
        if _angle_on_arc(theta_first, first.theta0, first.sweep) and _angle_on_arc(
                theta_second, second.theta0, second.sweep):
            return True
    return False


def _hull(prim: _Prim) -> tuple[Vec2, Vec2]:
    """A box that contains the segment: control hull, or the whole arc circle."""
    if prim.kind == "arc":
        assert prim.center is not None
        reach = prim.radius
        return ((prim.center[0] - reach, prim.center[1] - reach),
                (prim.center[0] + reach, prim.center[1] + reach))
    points = (prim.start, prim.end, *prim.controls)
    us, vs = zip(*points)
    return (min(us), min(vs)), (max(us), max(vs))


def _hulls_apart(first: _Prim, second: _Prim, gap: float) -> bool:
    (a_min, a_max), (b_min, b_max) = _hull(first), _hull(second)
    return (a_max[0] + gap < b_min[0] or b_max[0] + gap < a_min[0]
            or a_max[1] + gap < b_min[1] or b_max[1] + gap < a_min[1])


def _intersects(first: _Prim, second: _Prim, tolerance: float) -> bool:
    if _hulls_apart(first, second, tolerance):
        return False
    kinds = {first.kind, second.kind}
    if kinds <= {"line", "arc"}:
        if first.kind == "line" and second.kind == "line":
            return _segments_touch(first.start, first.end, second.start, second.end)
        if first.kind == "arc" and second.kind == "arc":
            return _arc_arc(first, second)
        return _line_arc(first, second) if first.kind == "line" else _line_arc(second, first)
    return _polyline_touch(_flatten(first, tolerance), _flatten(second, tolerance), tolerance)


def _signed_area(points: Sequence[Vec2]) -> float:
    origin = points[0]
    return math.fsum(_cross(_sub(points[i - 1], origin), _sub(points[i], origin))
                     for i in range(2, len(points))) / 2


def _contains(polygon: Sequence[Vec2], point: Vec2) -> bool | None:
    """True inside, False outside, None exactly on the boundary."""
    inside = False
    for index, a in enumerate(polygon):
        b = polygon[(index + 1) % len(polygon)]
        if _point_segment_distance(point, a, b) <= _EPS:
            return None
        if (a[1] > point[1]) != (b[1] > point[1]):
            crossing = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if point[0] < crossing:
                inside = not inside
    return inside


def _ring_tolerance(data: Sequence[_RingData]) -> float:
    points: list[Vec2] = []
    for ring in data:
        for prim in ring.prims:
            points.extend((prim.start, prim.end, *prim.controls))
    us, vs = zip(*points)
    size = max(1.0, max(us) - min(us), max(vs) - min(vs))
    return max(1e-9, size * 1e-7)


def _validate_profile(data: Sequence[_RingData], rings: list[tuple[Vec2, ...]]) -> None:
    """Check both the authored segments and the exact boundary sent to the triangulator."""
    tolerance = _ring_tolerance(data)
    for i, ring in enumerate(data):
        polygon = rings[i]
        if _self_touch(polygon, closed=True, fixed=_EPS):
            raise ValueError(f"{ring.label}: sampled edges intersect or touch")
        for k, point in enumerate(polygon):
            if _distance(point, polygon[k - 1]) <= _EPS:
                raise ValueError(f"{ring.label}: sampled edge has zero length")
            if _dot(_sub(point, polygon[k - 1]), _sub(polygon[k - 2], polygon[k - 1])) > 0 and (
                _point_segment_distance(point, polygon[k - 2], polygon[k - 1]) <= _EPS
                or _point_segment_distance(polygon[k - 2], polygon[k - 1], point) <= _EPS
            ):
                raise ValueError(f"{ring.label}: sampled boundary reverses along an edge")
        for index, prim in enumerate(ring.prims):
            previous = ring.prims[index - 1]
            if _dot(previous.direction(1.0), prim.direction(0.0)) <= -1.0 + 1e-9:
                raise ValueError(f"{ring.label}.segments[{index}]: segment reverses along the previous edge")
            if prim.kind == "cubic" and _self_touch(_flatten(prim, tolerance), closed=False, fixed=tolerance):
                raise ValueError(f"{ring.label}.segments[{index}]: segment self-intersects")
            for other in range(index + 2, len(ring.prims)):
                if index == 0 and other == len(ring.prims) - 1:
                    continue
                if _intersects(prim, ring.prims[other], tolerance):
                    raise ValueError(f"{ring.label}: segments {index} and {other} intersect or touch")
        for j in range(i):
            sibling = rings[j]
            if (_polyline_touch((*polygon, polygon[0]), (*sibling, sibling[0]), _EPS)
                    or any(_intersects(a, b, tolerance) for a in ring.prims for b in data[j].prims)):
                raise ValueError(f"{ring.label}: touches or crosses {data[j].label}")
            # Once disjoint, one witness suffices to classify the entire ring.
            inside = _contains(sibling, polygon[0])
            if j == 0 and inside is not True:
                raise ValueError(f"{ring.label}: is not strictly inside the outer contour")
            if j and (inside or _contains(polygon, sibling[0])):
                raise ValueError(f"{ring.label}: holes must not be nested")


# --------------------------------------------------------------------------- sampling


def _subdivide(prim: _Prim, ta: float, tb: float, depth: int, chord: float, turn: float,
               max_depth: int, limit: int, out: list[float]) -> None:
    """Append interior split parameters; ``out`` is sorted by construction."""
    if prim.flat(ta, tb, chord, turn):
        return
    if depth >= max_depth:
        raise ValueError(f"segment needs more than max_depth={max_depth} subdivisions for its tolerances")
    if len(out) >= limit:
        raise ValueError("profile exceeds the sample point budget")
    middle = (ta + tb) / 2
    _subdivide(prim, ta, middle, depth + 1, chord, turn, max_depth, limit, out)
    out.append(middle)
    _subdivide(prim, middle, tb, depth + 1, chord, turn, max_depth, limit, out)


def _sample_ring(ring: _RingData, profile: Profile2D, limit: int) -> tuple[list[Vec2], list[bool]]:
    """Sample one ring; the parallel flags mark authored endpoints and contacts."""
    turn = math.radians(profile.turn_deg)
    points: list[Vec2] = [ring.prims[0].start]
    protected: list[bool] = [True]
    for index, prim in enumerate(ring.prims):
        params: list[float] = []
        previous = 0.0
        for endpoint in (*ring.breaks[index], 1.0):
            if endpoint > previous:
                budget = max(1, limit - len(points))
                _subdivide(prim, previous, endpoint, 0, profile.chord_m, turn,
                           profile.max_depth, budget, params)
                params.append(endpoint)
            previous = endpoint
        breaks = set(ring.breaks[index])
        last = len(params) - 1
        for position, t in enumerate(params):
            if index == len(ring.prims) - 1 and position == last:
                break  # the closing endpoint duplicates ring.start
            if len(points) >= limit:
                raise ValueError("profile exceeds the sample point budget")
            points.append(prim.point(t))
            protected.append(position == last or t in breaks)
    return points, protected


def _clean(points: list[Vec2], protected: list[bool]) -> tuple[list[Vec2], bool]:
    """Drop only points that are exactly redundant for the polyline."""
    changed = False
    index = 1
    while index < len(points) - 1:
        if protected[index]:
            index += 1
            continue
        previous, current, followed = points[index - 1], points[index], points[index + 1]
        if _distance(previous, current) <= 1e-15 or _point_segment_distance(current, previous, followed) <= 1e-15:
            del points[index]
            del protected[index]
            changed = True
            continue
        index += 1
    return points, changed


def _reverse(points: list[Vec2]) -> list[Vec2]:
    return [points[0], *reversed(points[1:])]


def _frame(plane: str) -> tuple[tuple[int, int], int, str]:
    if plane == "xy":
        return (0, 1), 2, "z"
    if plane == "yz":
        return (1, 2), 0, "x"
    return (2, 0), 1, "y"


def sample_profile(profile: Profile2D, *, max_points: int = 128) -> SampledProfile:
    """Validate the profile and return flat, offset, correctly wound rings.

    The outer ring is counter-clockwise in the plane and every hole clockwise.
    Ring endpoints are not duplicated and the total number of returned points
    never exceeds ``max_points``. Raises :class:`ValueError` for invalid
    geometry or a point budget that cannot hold the authored contacts.
    """
    if not isinstance(profile, Profile2D):
        raise ValueError("profile must be a Profile2D")
    if type(max_points) is not int or not 1 <= max_points <= MAX_PROFILE_POINTS:
        raise ValueError(f"max_points must be an integer in [1, {MAX_PROFILE_POINTS}]")

    rings = [("outer", profile.outer)]
    rings.extend((f"holes[{index}]", hole) for index, hole in enumerate(profile.holes))
    data = [_ring_data(ring, label) for label, ring in rings]
    for built in data:
        _validate_joins(built)

    minimum = sum(ring.minimum for ring in data)
    if minimum > max_points:
        raise ValueError(f"profile needs at least {minimum} points; max_points is {max_points}")

    in_plane, axial, axis = _frame(profile.plane)
    offset = float(profile.origin_m[axial])
    origin_u, origin_v = float(profile.origin_m[in_plane[0]]), float(profile.origin_m[in_plane[1]])
    used = 0
    remaining = minimum
    changes: list[str] = []
    result: list[tuple[Vec2, ...]] = []
    for name, ring in zip(("outer", *(f"hole[{i}]" for i in range(len(profile.holes)))), data):
        remaining -= ring.minimum
        points, flags = _sample_ring(ring, profile, max_points - used - remaining)
        points, cleaned = _clean(points, flags)
        if cleaned:
            changes.append(f"{name}:redundant-points-removed")
        area = _signed_area(points)
        if abs(area) <= _EPS:
            raise ValueError(f"{name}: ring encloses no area")
        if (area < 0.0) != (name != "outer"):
            points = _reverse(points)
            changes.append(f"{name}:reversed")
        result.append(tuple((u + origin_u, v + origin_v) for u, v in points))
        used += len(points)
    _validate_profile(data, result)
    return SampledProfile(tuple(result), axis, offset, tuple(changes))

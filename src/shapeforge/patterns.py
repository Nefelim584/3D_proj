"""F18: bounded linear, radial, grid, path and scatter arrays.

Every layout is a declarative rule, never pre-expanded geometry. A pose maps the
element's *authored local zero* into recipe metres: ``out_m = R @ in_m + t``.
``R`` is a proper right-handed orthonormal rotation, stored row-major, and the
element is never auto-centred.

``Pattern.count()`` is exact before any pose is built: it is the number of
transforms that ``Pattern.poses()`` will return. A scatter layout cannot silently
emit fewer sites, so it raises instead of returning a short array.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .assembly_limits import MAX_ASSEMBLY_COORDINATE_M, MAX_PART_LENGTH_M
from .boolean_checks import Box as Bounds
from .boolean_checks import bounds
from .face_mesh import Solid
from .geometry import Vec3
from .path3d import add as _add
from .path3d import cross as _cross
from .path3d import dot as _dot
from .path3d import mul as _mul
from .path3d import sub as _sub
from .quality_profile import HARD_CURVE_POINTS, MAX_ARRAY_ELEMENTS
from .recipe_types import RecipeModel

__all__ = [
    "GridLayout",
    "LinearLayout",
    "PathLayout",
    "Pattern",
    "Pose",
    "RadialLayout",
    "ScatterLayout",
]

#: Row-major proper rotation.
Mat3 = tuple[Vec3, Vec3, Vec3]
#: ``(R, t)`` with ``out_m = R @ in_m + t``, in recipe metres.
Pose = tuple[Mat3, Vec3]

# Coordinates are recipe metres; lengths stay within the shared part limit.
Coordinate = Annotated[float, Field(ge=-MAX_ASSEMBLY_COORDINATE_M, le=MAX_ASSEMBLY_COORDINATE_M,
                                    allow_inf_nan=False)]
Metre = Annotated[float, Field(ge=-MAX_PART_LENGTH_M, le=MAX_PART_LENGTH_M, allow_inf_nan=False)]
Length = Annotated[float, Field(gt=0, le=MAX_PART_LENGTH_M, allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, le=MAX_PART_LENGTH_M, allow_inf_nan=False)]
Angle = Annotated[float, Field(ge=-360, le=360, allow_inf_nan=False)]
PitchAngle = Annotated[float, Field(gt=0, le=360, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=1, le=MAX_ARRAY_ELEMENTS)]
Span = Annotated[list[Metre], Field(min_length=2, max_length=2)]
Box = Annotated[list[Span], Field(min_length=3, max_length=3)]
Vector = Annotated[list[Coordinate], Field(min_length=3, max_length=3)]
Basis = Annotated[list[Vector], Field(min_length=3, max_length=3)]
Label = Annotated[str, Field(min_length=1, max_length=511)]
Exclusions = Annotated[list[int], Field(max_length=MAX_ARRAY_ELEMENTS)]

_EPS = 1e-10
_ORTHONORMAL_TOL = 1e-6
_CLOSURE_TOL = 1e-9
_AXES = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------- algebra


def _vector(value: list[float] | tuple[float, ...]) -> Vec3:
    return float(value[0]), float(value[1]), float(value[2])


def _norm(value: Vec3) -> float:
    return math.hypot(*value)


def _unit(value: Vec3, label: str) -> Vec3:
    length = _norm(value)
    if length <= _EPS:
        raise ValueError(f"{label}: zero-length vector")
    return _mul(value, 1.0 / length)


def _matvec(matrix: Mat3, value: Vec3) -> Vec3:
    return tuple(math.fsum(matrix[i][j] * value[j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _matmul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(tuple(math.fsum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))  # type: ignore[return-value]


def _rotation(axes: list[list[float]]) -> Mat3:
    """Columns are the local axes: ``R @ e_j == axes[j]``."""
    return tuple(tuple(float(axes[column][row]) for column in range(3)) for row in range(3))  # type: ignore[return-value]


def _columns(x: Vec3, y: Vec3, z: Vec3) -> Mat3:
    return tuple(tuple(column[row] for column in (x, y, z)) for row in range(3))  # type: ignore[return-value]


def _check_basis(axes: list[list[float]]) -> None:
    vectors = [_vector(axis) for axis in axes]
    for index, vector in enumerate(vectors):
        if abs(_norm(vector) - 1.0) > _ORTHONORMAL_TOL:
            raise ValueError(f"basis[{index}] must be a unit vector")
    for first, second in ((0, 1), (0, 2), (1, 2)):
        if abs(_dot(vectors[first], vectors[second])) > _ORTHONORMAL_TOL:
            raise ValueError("basis axes must be mutually perpendicular")
    if _dot(_cross(vectors[0], vectors[1]), vectors[2]) < 1.0 - _ORTHONORMAL_TOL:
        raise ValueError("basis must be right-handed with basis[2] = basis[0] x basis[1]")


def _axis_rotation(axis: Vec3, angle: float) -> Mat3:
    """Rodrigues rotation about a unit ``axis``; positive is right-handed."""
    x, y, z = axis
    cosine, sine = math.cos(angle), math.sin(angle)
    one = 1.0 - cosine
    return (
        (cosine + x * x * one, x * y * one - z * sine, x * z * one + y * sine),
        (y * x * one + z * sine, cosine + y * y * one, y * z * one - x * sine),
        (z * x * one - y * sine, z * y * one + x * sine, cosine + z * z * one),
    )


def _span_ok(span: Span | None, name: str) -> None:
    if span is not None and not span[0] < span[1]:
        raise ValueError(f"{name} must be [start, end] with start < end")


def _remaining(total: int, exclude: list[int], label: str) -> int:
    _checked(total, label)
    if len(set(exclude)) != len(exclude):
        raise ValueError(f"{label}: exclude repeats an index")
    outside = [index for index in exclude if not 0 <= index < total]
    if outside:
        raise ValueError(f"{label}: exclude index {outside[0]} is outside 0..{total - 1}")
    if len(exclude) == total:
        raise ValueError(f"{label}: exclusions remove every element")
    return total - len(exclude)


def _selected(total: int, exclude: list[int]) -> Iterator[int]:
    skipped = set(exclude)
    return (index for index in range(total) if index not in skipped)


def _checked(total: int, label: str) -> int:
    if total < 1:
        raise ValueError(f"{label}: no element fits; reduce pitch or exclusions")
    if total > MAX_ARRAY_ELEMENTS:
        raise ValueError(f"{label}: {total} elements exceed the {MAX_ARRAY_ELEMENTS} array cap")
    return total


# --------------------------------------------------------------------------- stations


@dataclass(frozen=True, slots=True)
class _Stations:
    start: float
    step: float
    count: int

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> float:
        if not 0 <= index < self.count:
            raise IndexError(index)
        return self.start + index * self.step


def _spacing(count: int | None, pitch: float | None, low: float, high: float | None,
             *, label: str, pitch_name: str, range_name: str, pitch_unit: str = "m") -> _Stations:
    """One count/pitch policy for an open 1D array.

    ``high is None`` means there is no range to check or fill: a count then needs
    a pitch, and a pitch alone cannot derive a count. Count wins over pitch; with
    both, pitch spaces the count and the last station must stay inside the range.
    """
    if count is not None:
        if pitch is not None:
            if high is not None and low + (count-1)*pitch > high + _CLOSURE_TOL:
                raise ValueError(f"{label}: count {count} at {pitch_name} {pitch:g} {pitch_unit} "
                                 f"exceeds {range_name}")
            return _Stations(low, pitch, count)
        if high is None:
            raise ValueError(f"{label}: count needs {pitch_name} or {range_name}")
        if count == 1:
            return _Stations(low, 0., 1)
        if high - low <= _CLOSURE_TOL:
            raise ValueError(f"{label}: {range_name} has no room for {count} elements")
        step = (high - low) / (count - 1)
        return _Stations(low, step, count)
    if pitch is None:
        raise ValueError(f"{label}: needs count or {pitch_name}")
    if high is None:
        raise ValueError(f"{label}: {pitch_name} needs {range_name} to derive the count")
    ratio = (high - low) / pitch
    if not math.isfinite(ratio):
        raise ValueError(f"{label}: pitch is too small")
    derived = math.floor(ratio + _CLOSURE_TOL) + 1
    return _Stations(low, pitch, _checked(derived, label))


def _cycle_spacing(count: int | None, pitch: float | None, cycle: float, *, label: str,
                   pitch_name: str, end_text: str) -> _Stations:
    """A closed loop whose seam at ``cycle`` is never emitted as a duplicate."""
    if count is not None:
        if pitch is not None:
            if not math.isclose(count * pitch, cycle, rel_tol=_CLOSURE_TOL, abs_tol=_CLOSURE_TOL):
                raise ValueError(f"{label}: a closed array needs count * {pitch_name} == {end_text}")
        return _Stations(0., cycle / count, count)
    if pitch is None:
        raise ValueError(f"{label}: needs count or {pitch_name}")
    ratio = cycle / pitch
    if not math.isfinite(ratio) or not math.isclose(ratio, round(ratio), rel_tol=_CLOSURE_TOL, abs_tol=_CLOSURE_TOL):
        raise ValueError(f"{label}: {pitch_name} must divide {end_text} exactly or supply count")
    return _Stations(0., pitch, _checked(round(ratio), label))


def _open_low(span: Span | None, margin: float) -> float:
    return (span[0] if span is not None else 0.0) + margin


def _open_high(span: Span | None, margin: float) -> float | None:
    return None if span is None else span[1] - margin


# --------------------------------------------------------------------------- path geometry


Segment = tuple[float, float, Vec3, Vec3, float]


def _polyline(points: list[Vec3], closed: bool) -> list[Segment]:
    pairs = list(zip(points, points[1:], strict=False))
    if closed:
        pairs.append((points[-1], points[0]))
    result: list[Segment] = []
    start = 0.0
    for first, second in pairs:
        length = math.dist(first, second)
        result.append((start, start + length, first, second, length))
        start += length
    return result


def _polyline_length(segments: list[Segment]) -> float:
    return segments[-1][1]


def _polyline_at(starts: list[float], segments: list[Segment], station: float) -> tuple[Vec3, Vec3]:
    """Point and outgoing tangent at an arc-length station; a corner uses its next segment."""
    position = min(max(station, 0.0), _polyline_length(segments))
    index = min(max(bisect_right(starts, position) - 1, 0), len(segments) - 1)
    begin, end, first, second, length = segments[index]
    # A station exactly on an interior node belongs to the following segment.
    if position >= end - _CLOSURE_TOL and index + 1 < len(segments):
        begin, end, first, second, length = segments[index + 1]
    fraction = 0.0 if length <= _EPS else min(max((position - begin) / length, 0.0), 1.0)
    tangent = _unit(_sub(second, first), "path segment")
    return _add(first, _mul(_sub(second, first), fraction)), tangent


# --------------------------------------------------------------------------- schemas


class _Layout(RecipeModel):
    basis: Basis = Field(default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    @model_validator(mode="after")
    def _proper_basis(self) -> Self:
        _check_basis(self.basis)
        return self


class LinearLayout(_Layout):
    """Elements along one local axis from the array frame at ``origin_m``.

    A pose's translation is ``origin_m + basis[axis] * station``, so with no
    ``range_m`` the first element sits exactly at ``origin_m``.
    """

    kind: Literal["linear"]
    origin_m: Vector = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    axis: Literal["x", "y", "z"] = "x"
    range_m: Span | None = None
    pitch_m: Length | None = None
    count: Count | None = None
    margin_m: NonNegative = 0.0
    exclude: Exclusions = Field(default_factory=list)

    @model_validator(mode="after")
    def _rule(self) -> Self:
        _span_ok(self.range_m, "range_m")
        if self.count is None and self.pitch_m is None:
            raise ValueError("linear array needs count or pitch_m")
        if self.count is not None and self.pitch_m is None and self.range_m is None:
            raise ValueError("linear array: count needs pitch_m or range_m to space the elements")
        if self.pitch_m is not None and self.count is None and self.range_m is None:
            raise ValueError("linear array: pitch_m needs range_m to derive the count")
        if self.range_m is None and self.margin_m:
            raise ValueError("linear array: margin_m needs range_m")
        if self.range_m is not None and 2.0 * self.margin_m > self.range_m[1] - self.range_m[0]:
            raise ValueError("linear array: margin_m leaves no range_m")
        self._count()
        return self

    def _positions(self) -> _Stations:
        return _spacing(self.count, self.pitch_m, _open_low(self.range_m, self.margin_m),
                        _open_high(self.range_m, self.margin_m),
                        label="linear", pitch_name="pitch_m", range_name="range_m")

    def _count(self) -> int:
        return _remaining(len(self._positions()), self.exclude, "linear")

    def _poses(self) -> list[Pose]:
        positions = self._positions()
        rotation = _rotation(self.basis)
        direction = _vector(self.basis[_AXES[self.axis]])
        origin = _vector(self.origin_m)
        return [(rotation, _add(origin, _mul(direction, positions[index])))
                for index in _selected(len(positions), self.exclude)]


class GridLayout(_Layout):
    """A rectangular array in the local XY plane; ``origin_m`` is cell (0, 0)."""

    kind: Literal["grid"]
    origin_m: Vector = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    range_u_m: Span | None = None
    range_v_m: Span | None = None
    pitch_u_m: Length | None = None
    pitch_v_m: Length | None = None
    count_u: Count | None = None
    count_v: Count | None = None
    margin_m: NonNegative = 0.0
    exclude: Exclusions = Field(default_factory=list)

    @model_validator(mode="after")
    def _rule(self) -> Self:
        _span_ok(self.range_u_m, "range_u_m")
        _span_ok(self.range_v_m, "range_v_m")
        for axis, count, pitch, span in (
            ("u", self.count_u, self.pitch_u_m, self.range_u_m),
            ("v", self.count_v, self.pitch_v_m, self.range_v_m),
        ):
            if count is None and pitch is None:
                raise ValueError(f"grid axis {axis} needs count or pitch")
            if count is not None and pitch is None and span is None:
                raise ValueError(f"grid axis {axis}: count needs pitch or range")
            if pitch is not None and count is None and span is None:
                raise ValueError(f"grid axis {axis}: pitch needs range to derive the count")
        if self.margin_m:
            if self.range_u_m is None or self.range_v_m is None:
                raise ValueError("grid: margin_m needs both range_u_m and range_v_m")
            for name, span in (("range_u_m", self.range_u_m), ("range_v_m", self.range_v_m)):
                if 2.0 * self.margin_m > span[1] - span[0]:
                    raise ValueError(f"grid: margin_m leaves no {name}")
        self._count()
        return self

    def _positions(self) -> tuple[_Stations, _Stations]:
        def axis(count, pitch, span, name):
            return _spacing(count, pitch, _open_low(span, self.margin_m), _open_high(span, self.margin_m),
                            label=f"grid.{name}", pitch_name="pitch", range_name=f"range_{name}_m")

        return (axis(self.count_u, self.pitch_u_m, self.range_u_m, "u"),
                axis(self.count_v, self.pitch_v_m, self.range_v_m, "v"))

    def _count(self) -> int:
        u_values, v_values = self._positions()
        return _remaining(len(u_values) * len(v_values), self.exclude, "grid")

    def _poses(self) -> list[Pose]:
        u_values, v_values = self._positions()
        total = _checked(len(u_values) * len(v_values), "grid")
        rotation = _rotation(self.basis)
        u_axis, v_axis = _vector(self.basis[0]), _vector(self.basis[1])
        origin = _vector(self.origin_m)
        return [(rotation, _add(origin, _add(_mul(u_axis, u_values[index // len(v_values)]),
                                            _mul(v_axis, v_values[index % len(v_values)]))))
                for index in _selected(total, self.exclude)]


class RadialLayout(_Layout):
    """Elements rotated about ``basis[2]`` through ``center_m``.

    A full 360 degree sweep is closed: no element is emitted at the seam.
    """

    kind: Literal["radial"]
    origin_m: Vector = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    center_m: Vector = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    start_deg: Angle = 0.0
    sweep_deg: Angle = 360.0
    pitch_deg: PitchAngle | None = None
    count: Count | None = None
    margin_deg: Annotated[float, Field(ge=0, le=360, allow_inf_nan=False)] = 0.0
    exclude: Exclusions = Field(default_factory=list)

    @model_validator(mode="after")
    def _rule(self) -> Self:
        if self.sweep_deg == 0:
            raise ValueError("radial: sweep_deg must be nonzero")
        if self.count is None and self.pitch_deg is None:
            raise ValueError("radial array needs count or pitch_deg")
        closed = abs(abs(self.sweep_deg) - 360.0) <= _CLOSURE_TOL
        if closed and self.margin_deg:
            raise ValueError("radial: margin_deg cannot be used on a closed 360 degree array")
        if not closed and 2.0 * self.margin_deg >= abs(self.sweep_deg):
            raise ValueError("radial: margin_deg leaves no sweep")
        self._count()
        return self

    def _angles(self) -> _Stations:
        span = abs(self.sweep_deg)
        sign = 1.0 if self.sweep_deg > 0 else -1.0
        closed = abs(span - 360.0) <= _CLOSURE_TOL
        if closed:
            values = _cycle_spacing(self.count, self.pitch_deg, span, label="radial",
                                    pitch_name="pitch_deg", end_text="360 degrees")
        else:
            values = _spacing(self.count, self.pitch_deg, self.margin_deg, span - self.margin_deg,
                              label="radial", pitch_name="pitch_deg", range_name="sweep_deg",
                              pitch_unit="deg")
        return _Stations(self.start_deg + sign * values.start, sign * values.step, len(values))

    def _count(self) -> int:
        return _remaining(len(self._angles()), self.exclude, "radial")

    def _poses(self) -> list[Pose]:
        angles = self._angles()
        rotation = _rotation(self.basis)
        axis = _vector(self.basis[2])
        origin, center = _vector(self.origin_m), _vector(self.center_m)
        offset = _sub(origin, center)
        poses = []
        for i in _selected(len(angles), self.exclude):
            turn = _axis_rotation(axis, math.radians(angles[i]))
            poses.append((_matmul(turn, rotation), _add(center, _matvec(turn, offset))))
        return poses


class PathLayout(_Layout):
    """Elements along a polyline by arc length; local X is the tangent."""

    kind: Literal["path"]
    points_m: Annotated[list[Vector], Field(min_length=2, max_length=HARD_CURVE_POINTS)]
    closed: bool = False
    pitch_m: Length | None = None
    count: Count | None = None
    margin_m: NonNegative = 0.0
    exclude: Exclusions = Field(default_factory=list)

    @model_validator(mode="after")
    def _rule(self) -> Self:
        segments = self._segments()
        for index, segment in enumerate(segments):
            if segment[4] <= _EPS:
                raise ValueError(f"path: points_m[{index+1}] repeats the previous point")
        if 2 * self.margin_m >= _polyline_length(segments):
            raise ValueError("path: margin_m leaves no path")
        if self.closed and self.margin_m:
            raise ValueError("path: margin_m cannot be used on a closed path")
        if self.count is None and self.pitch_m is None:
            raise ValueError("path array needs count or pitch_m")
        self._count()
        return self

    def _segments(self) -> list[Segment]:
        points = [_vector(point) for point in self.points_m]
        segments = _polyline(points, self.closed)
        if self.closed and segments[-1][4] <= _EPS:
            raise ValueError("path: a closed path needs distinct first and last points")
        return segments

    def _stations(self, segments: list[Segment]) -> _Stations:
        total = _polyline_length(segments)
        if self.closed:
            return _cycle_spacing(self.count, self.pitch_m, total, label="path",
                                  pitch_name="pitch_m", end_text="the closed path length")
        return _spacing(self.count, self.pitch_m, self.margin_m, total - self.margin_m,
                        label="path", pitch_name="pitch_m", range_name="path length")

    def _count(self) -> int:
        return _remaining(len(self._stations(self._segments())), self.exclude, "path")

    def _poses(self) -> list[Pose]:
        segments = self._segments()
        stations = self._stations(segments)
        starts = [segment[0] for segment in segments]
        up_reference = _vector(self.basis[2])
        fallback = _vector(self.basis[1])
        poses: list[Pose] = []
        for i in _selected(len(stations), self.exclude):
            point, tangent = _polyline_at(starts, segments, stations[i])
            up = _sub(up_reference, _mul(tangent, _dot(up_reference, tangent)))
            if _norm(up) <= _EPS:
                up = _sub(fallback, _mul(tangent, _dot(fallback, tangent)))
            if _norm(up) <= _EPS:
                raise ValueError("path: basis does not provide a direction across the tangent")
            z_axis = _unit(up, "path frame")
            y_axis = _cross(z_axis, tangent)
            poses.append((_columns(tangent, y_axis, z_axis), point))
        return poses


class ScatterLayout(_Layout):
    """Deterministic, area-weighted sites on named surface labels.

    The pose's local Z is the outward face normal. Sites closer than
    ``min_distance_m`` to a kept site, outside ``within_m``, or inside any
    contact clearance are rejected. The requested count is never reduced.
    """

    kind: Literal["scatter"]
    labels: Annotated[list[Label], Field(min_length=1, max_length=64)]
    exclude_labels: Annotated[list[Label], Field(max_length=64)] = Field(default_factory=list)
    count: Count
    min_distance_m: NonNegative = 0.0
    jitter_m: NonNegative = 0.0
    contact_clearance_m: NonNegative = 0.0
    seed: Annotated[int, Field(ge=0, le=2**63 - 1)] = 0
    area_weighted: bool = True
    #: Region mask: three ``[low, high]`` spans in local metres, or ``None`` for all.
    within_m: Box | None = None
    forbidden_m: list[Box] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def _rule(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("scatter: labels repeat a name")
        if len(set(self.exclude_labels)) != len(self.exclude_labels):
            raise ValueError("scatter: exclude_labels repeat a name")
        if not set(self.labels) - set(self.exclude_labels):
            raise ValueError("scatter: exclusions remove every label")
        if self.within_m is not None:
            for span in self.within_m:
                _span_ok(span, "scatter.within_m")
        for box in self.forbidden_m:
            for span in box:
                _span_ok(span, "scatter.forbidden_m")
        return self

    def _masked(self, point: Vec3) -> bool:
        if self.within_m is not None and not _in_box(point, self.within_m):
            return False
        return not any(_in_box(point, box) for box in self.forbidden_m)

    def _count(self) -> int:
        return self.count

    def _scatter(self, surface: Solid, contacts: list[Vec3], prototype: list[Vec3] | None) -> list[Pose]:
        envelope = bounds(prototype) if prototype and (contacts or self.forbidden_m) else None
        regions = surface.by_label()
        for name in [*self.labels, *self.exclude_labels]:
            if name not in regions:
                raise ValueError(f"scatter: region {name!r} has no faces")
        allowed = set(self.labels) - set(self.exclude_labels)
        triangles: list[tuple[Vec3, Vec3, Vec3, Vec3, float]] = []
        for index, label in enumerate(surface.labels):
            if label not in allowed:
                continue
            first, second, third = (surface.vertices[corner] for corner in surface.faces[index])
            normal = _cross(_sub(second, first), _sub(third, first))
            area = _norm(normal) / 2.0
            if area <= _EPS:
                continue
            triangles.append((first, second, third, _unit(normal, "scatter face"), area))
        if not triangles:
            raise ValueError("scatter: the selected labels have no nonzero-area faces")
        cumulative = [0.0]
        for triangle in triangles:
            cumulative.append(cumulative[-1] + (triangle[4] if self.area_weighted else 1.0))
        total = cumulative[-1]
        if self.area_weighted and total <= _EPS:
            raise ValueError("scatter: the selected faces have no area")

        random = _Random(self.seed)
        kept: list[Pose] = []
        kept_points: list[Vec3] = []
        grid: dict[tuple[int, int, int], list[int]] = {}
        attempts = max(2_000, 64 * self.count)
        for _ in range(attempts):
            if len(kept) == self.count:
                break
            ticket = random.random() * total
            pick = min(max(bisect_right(cumulative, ticket) - 1, 0), len(triangles) - 1)
            first, second, third, normal, _area = triangles[pick]
            root = math.sqrt(random.random())
            alpha, beta = 1.0 - root, root * (1.0 - random.random())
            gamma = 1.0 - alpha - beta
            point = _add(_add(_mul(first, alpha), _mul(second, beta)), _mul(third, gamma))
            if self.jitter_m:
                x_axis, y_axis = _tangent_axes(normal, self.basis)
                radius = self.jitter_m * math.sqrt(random.random())
                angle = 2.0 * math.pi * random.random()
                jittered = _add(point, _add(_mul(x_axis, radius * math.cos(angle)),
                                            _mul(y_axis, radius * math.sin(angle))))
                # Jitter may not leave the sampled triangle; a site off the surface is not usable.
                if not _inside_triangle(jittered, first, second, third, normal):
                    continue
                point = jittered
            if not self._masked(point):
                continue
            if any(math.dist(point, contact) <= self.contact_clearance_m + _EPS for contact in contacts):
                continue
            if self.min_distance_m > _EPS and _too_close(grid, kept_points, point, self.min_distance_m):
                continue
            x_axis, y_axis = _tangent_axes(normal, self.basis)
            pose = _columns(x_axis, y_axis, normal), point
            if envelope is not None and not self._clear(pose, envelope, contacts):
                continue
            kept.append(pose)
            kept_points.append(point)
            if self.min_distance_m > _EPS:
                grid.setdefault(_cell(point, self.min_distance_m), []).append(len(kept_points) - 1)
        if len(kept) != self.count:
            raise ValueError(
                f"scatter: placed {len(kept)} of {self.count} sites at {self.min_distance_m:g} m "
                f"after {attempts} attempts; reduce count, min_distance_m or the contact clearance"
            )
        return kept

    def _clear(self, pose: Pose, envelope: Bounds, contacts: list[Vec3]) -> bool:
        """Conservatively keep the oriented prototype's entire extent out of protected regions."""
        matrix, offset = pose
        lo, hi = envelope
        spans = []
        for row, origin in zip(matrix, offset, strict=True):
            left = right = origin
            for coefficient, a, b in zip(row, lo, hi, strict=True):
                if coefficient < 0:
                    a, b = b, a
                left += coefficient * a
                right += coefficient * b
            spans.append((left, right))
        for box in self.forbidden_m:
            if all(low <= end + _EPS and high >= start - _EPS
                   for (low, high), (start, end) in zip(spans, box, strict=True)):
                return False
        for anchor in contacts:
            distance_sq = sum(max(low - x, x - high, 0.)**2
                              for x, (low, high) in zip(anchor, spans, strict=True))
            if distance_sq <= (self.contact_clearance_m + _EPS)**2:
                return False
        return True


Layout = Annotated[
    LinearLayout | RadialLayout | GridLayout | PathLayout | ScatterLayout,
    Field(discriminator="kind"),
]


class Pattern(RecipeModel):
    """One bounded array rule. ``count`` is exact before ``poses`` is built."""

    layout: Layout

    def count(self) -> int:
        return _checked(self.layout._count(), "pattern")

    def poses(self, *, surface: Solid | None = None, contacts: list[Vec3] | None = None,
              prototype: list[Vec3] | None = None) -> list[Pose]:
        expected = self.count()
        layout = self.layout
        if isinstance(layout, ScatterLayout):
            if not isinstance(surface, Solid):
                raise ValueError("scatter layout needs a surface Solid")
            points = [_contact(point) for point in (contacts or [])]
            result = layout._scatter(surface, points, prototype)
        else:
            if surface is not None:
                raise ValueError("surface applies to scatter layouts only")
            if contacts is not None:
                raise ValueError("contacts apply to scatter layouts only")
            result = layout._poses()
        if len(result) != expected:
            raise RuntimeError(f"pattern emitted {len(result)} poses but count() reported {expected}")
        return result


# --------------------------------------------------------------------------- scatter helpers


class _Random:
    """SplitMix64: stable across Python versions, unlike a platform sampler."""

    __slots__ = ("_state",)
    _MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self._state = seed & self._MASK

    def _next(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & self._MASK
        value = self._state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & self._MASK
        return value ^ (value >> 31)

    def random(self) -> float:
        return (self._next() >> 11) * (2.0 ** -53)


def _tangent_axes(normal: Vec3, basis: list[list[float]]) -> tuple[Vec3, Vec3]:
    """Local X projected into the face plane, local Y = normal x X."""
    for raw in basis:
        candidate = _vector(raw)
        tangent = _sub(candidate, _mul(normal, _dot(candidate, normal)))
        if _norm(tangent) > 1e-7:
            x_axis = _unit(tangent, "scatter tangent")
            return x_axis, _cross(normal, x_axis)
    helper = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
    x_axis = _unit(_sub(helper, _mul(normal, _dot(helper, normal))), "scatter tangent")
    return x_axis, _cross(normal, x_axis)


def _in_box(point: Vec3, box: Box) -> bool:
    return all(low - _EPS <= p <= high + _EPS for p, (low, high) in zip(point, box, strict=True))


def _inside_triangle(point: Vec3, first: Vec3, second: Vec3, third: Vec3, normal: Vec3) -> bool:
    tolerance = 1e-12
    for start, end in ((first, second), (second, third), (third, first)):
        if _dot(_cross(_sub(end, start), _sub(point, start)), normal) < -tolerance:
            return False
    return True


def _contact(value: Vec3) -> Vec3:
    if len(value) != 3:
        raise ValueError("a contact must be a 3D point in local metres")
    point = float(value[0]), float(value[1]), float(value[2])
    if not all(math.isfinite(component) for component in point):
        raise ValueError("a contact must have finite coordinates")
    return point


def _cell(point: Vec3, size: float) -> tuple[int, int, int]:
    return math.floor(point[0] / size), math.floor(point[1] / size), math.floor(point[2] / size)


def _too_close(grid: dict[tuple[int, int, int], list[int]], points: list[Vec3], point: Vec3,
               size: float) -> bool:
    cell = _cell(point, size)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for index in grid.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()):
                    if math.dist(point, points[index]) < size - 1e-12:
                        return True
    return False

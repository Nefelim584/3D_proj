"""Bounded metric paths and rotation-minimizing frames for the primary pass."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from .assembly_limits import MAX_PART_LENGTH_M
from .geometry import Vec3
from .recipe_types import RecipeModel

Scalar = Annotated[float, Field(ge=-MAX_PART_LENGTH_M, le=MAX_PART_LENGTH_M)]
Vector = Annotated[list[Scalar], Field(min_length=3, max_length=3)]
Span = Annotated[list[Scalar], Field(min_length=2, max_length=2)]
_EPS = 1e-10


class PathNode(RecipeModel):
    point_m: Vector
    tangent_m: Vector | None = None  # cubic Hermite derivative, not an absolute control point
    join: Literal["smooth", "corner"] = "smooth"


class Path3D(RecipeModel):
    nodes: list[PathNode] = Field(min_length=2, max_length=64)
    normal: Vector
    closed: bool = False
    direction: Literal["forward", "reverse"] = "forward"
    range_m: Span | None = None  # measured from the selected start
    chord_m: float = Field(default=.001, ge=1e-10, le=1)
    max_turn_deg: float = Field(default=15, ge=1e-5, le=90)
    max_step_m: float | None = Field(default=None, gt=0, le=MAX_PART_LENGTH_M)
    max_twist_deg_per_m: float | None = Field(default=None, gt=0, le=360000)


def add(a: Vec3, b: Vec3) -> Vec3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def sub(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def mul(a: Vec3, k: float) -> Vec3:
    return a[0] * k, a[1] * k, a[2] * k


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]


def unit(a: Vec3, label: str) -> Vec3:
    length = math.hypot(*a)
    if length <= _EPS:
        raise ValueError(f"{label}: zero vector or tangent reversal")
    return mul(a, 1 / length)


def mix(a: Vec3, b: Vec3, t: float) -> Vec3:
    return add(a, mul(sub(b, a), t))


def rotate(u: Vec3, axis: Vec3, angle: float) -> Vec3:
    # u is already perpendicular to axis.
    return add(mul(u, math.cos(angle)), mul(cross(axis, u), math.sin(angle)))


def transport(u: Vec3, before: Vec3, after: Vec3, station: float) -> Vec3:
    """Shortest rotation. At 180 degrees there is no unique bend plane."""
    denominator = 1 + dot(before, after)
    if denominator <= 1e-8:
        raise ValueError(f"path s={station:g} m: tangent reversal; insert an intermediate bend")
    shifted = sub(u, mul(add(before, after), dot(u, after) / denominator))
    return unit(sub(shifted, mul(after, dot(after, shifted))), "transported normal")


@dataclass(frozen=True, slots=True)
class Frame:
    s: float
    point: Vec3
    tangent: Vec3
    u: Vec3
    corner: bool = False

    def place(self, x: float, y: float) -> Vec3:
        return add(self.point, add(mul(self.u, x), mul(cross(self.tangent, self.u), y)))


@dataclass(frozen=True, slots=True)
class PathFrames:
    frames: tuple[Frame, ...]  # closed paths include an exact seam witness at s=length
    closed: bool

    @property
    def length(self) -> float:
        return self.frames[-1].s

    def at(self, s: float) -> Frame:
        i = bisect_right(self.frames, s, key=lambda f: f.s) - 1
        if i < 0 or s > self.length + _EPS:
            raise ValueError(f"path s={s:g} m outside [0, {self.length:g}]")
        a = self.frames[i]
        if a.s == s or i == len(self.frames) - 1:
            return a
        b = self.frames[i + 1]
        t = (s - a.s) / (b.s - a.s)
        tangent = unit(mix(a.tangent, b.tangent, t), f"path s={s:g} m")
        u = mix(a.u, b.u, t)
        return Frame(s, mix(a.point, b.point, t), tangent, unit(sub(u, mul(tangent, dot(u, tangent))), "normal"))


def frame_path(points: Sequence[Vec3], tangents: Sequence[Vec3], normal: Vec3, closed: bool,
               corners: set[int] | None = None, twist_limit: float | None = None) -> PathFrames:
    """Parallel transport over a polyline. Spread residual loop holonomy over arclength."""
    t0 = tangents[0]
    u = unit(sub(normal, mul(t0, dot(normal, t0))), "path.normal parallel to initial tangent")
    frames = [Frame(0.0, points[0], t0, u, bool(corners and 0 in corners))]
    for i in range(1, len(points)):
        length = math.dist(points[i - 1], points[i])
        if length <= _EPS:
            raise ValueError(f"path s={frames[-1].s:g} m: coincident samples")
        s = frames[-1].s + length
        u = transport(u, tangents[i - 1], tangents[i], s)
        frames.append(Frame(s, points[i], tangents[i], u, bool(corners and i in corners)))
    if closed:
        angle = math.atan2(dot(t0, cross(u, frames[0].u)), dot(u, frames[0].u))
        rate = angle / frames[-1].s
        if twist_limit is not None and abs(math.degrees(rate)) > twist_limit:
            raise ValueError("path closure exceeds max_twist_deg_per_m")
        frames = [Frame(f.s, f.point, f.tangent, rotate(f.u, f.tangent, rate * f.s), f.corner) for f in frames]
        frames[-1] = Frame(frames[-1].s, points[0], t0, frames[0].u, frames[0].corner)
    return PathFrames(tuple(frames), closed)


def sample_path(path: Path3D, *, limit: int = 256) -> PathFrames:
    """Adaptive cubic subdivision using the derivative hull and chord deviation."""
    nodes = path.nodes
    closed = path.closed
    if closed and len(nodes) < 3:
        raise ValueError("path.closed needs at least three distinct nodes")
    if path.direction == "reverse":
        nodes = [nodes[0], *nodes[:0:-1]] if closed else nodes[::-1]
    pts: list[Vec3] = [(n.point_m[0], n.point_m[1], n.point_m[2]) for n in nodes]
    count = len(pts)
    segments = count if closed else count - 1
    chords = [sub(pts[(i + 1) % count], pts[i]) for i in range(segments)]
    lengths = [math.hypot(*c) for c in chords]
    directions = [unit(c, f"path.nodes[{i}] at {pts[i]} m") for i, c in enumerate(chords)]
    tangents: list[Vec3] = []
    for i, node in enumerate(nodes):
        if node.tangent_m is not None:
            if node.join == "corner":
                raise ValueError(f"path.nodes[{i}]: corner cannot also specify a tangent")
            x, y, z = node.tangent_m
            tangents.append(mul((x, y, z), -1 if path.direction == "reverse" else 1))
        elif not closed and i in (0, count - 1):
            tangents.append(chords[0 if i == 0 else -1])
        else:
            bisector = unit(add(directions[i - 1], directions[i]), f"path.nodes[{i}] at {pts[i]} m")
            tangents.append(mul(bisector, min(lengths[i - 1], lengths[i])))
    axes = [unit(t, f"path.nodes[{i}] tangent at {pts[i]} m") for i, t in enumerate(tangents)]
    points = [pts[0]]
    normals = [axes[0]]
    corners = {0} if nodes[0].join == "corner" else set()
    turn_cos = math.cos(math.radians(path.max_turn_deg))

    def visit(a: Vec3, b: Vec3, c: Vec3, d: Vec3, depth: int) -> None:
        if len(points) >= limit:
            raise ValueError(f"path at {a} m exceeds ring budget ({limit})")
        chord = sub(d, a)
        chord_len = math.hypot(*chord)
        label = f"path at {a} m"
        start, end = unit(sub(b, a), label), unit(sub(d, c), label)
        middle = sub(c, b)
        aligned = dot(start, end) >= turn_cos
        if math.hypot(*middle) > _EPS:
            mid_axis = unit(middle, label)
            aligned = aligned and min(dot(start, mid_axis), dot(end, mid_axis)) >= turn_cos
        flat = max(math.hypot(*cross(sub(p, a), chord)) for p in (b, c)) <= path.chord_m * chord_len
        if aligned and flat and (path.max_step_m is None or chord_len <= path.max_step_m):
            points.append(d)
            normals.append(end)
            return
        if depth >= 16:
            raise ValueError(f"{label}: tangent reversal or subdivision depth exhausted")
        ab, bc, cd = mix(a, b, .5), mix(b, c, .5), mix(c, d, .5)
        left, right = mix(ab, bc, .5), mix(bc, cd, .5)
        center = mix(left, right, .5)
        visit(a, ab, left, center, depth + 1)
        visit(center, right, cd, d, depth + 1)

    for i in range(segments):
        j = (i + 1) % count
        ta = chords[i] if nodes[i].join == "corner" else tangents[i]
        tb = chords[i] if nodes[j].join == "corner" else tangents[j]
        visit(pts[i], add(pts[i], mul(ta, 1/3)), sub(pts[j], mul(tb, 1/3)), pts[j], 0)
        normals[-1] = axes[j]
        if nodes[j].join == "corner":
            corners.add(len(points) - 1)
    nx, ny, nz = path.normal
    result = frame_path(points, normals, (nx, ny, nz), closed, corners, path.max_twist_deg_per_m)
    if path.range_m is None:
        return result
    start_s, end_s = path.range_m
    if not 0 <= start_s < end_s <= result.length + _EPS:
        raise ValueError(f"path.range_m must increase within [0, {result.length:g}] m")
    if start_s == 0 and abs(end_s - result.length) <= _EPS:
        return result
    subset = [result.at(start_s), *(f for f in result.frames if start_s < f.s < end_s), result.at(end_s)]
    return PathFrames(tuple(Frame(f.s - start_s, f.point, f.tangent, f.u, f.corner) for f in subset), False)

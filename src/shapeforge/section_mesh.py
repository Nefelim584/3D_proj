"""Corresponding profile loops for sweeps and arbitrary section lofts (metres)."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from .assembly_budget import procedural_limit, recipe_caps
from .geometry import Vec2, Vec3
from .part_operations import Face, _cap_triangles, _cycle
from .path3d import Frame, Path3D, PathFrames, Scalar, cross, dot, rotate, sample_path, sub
from .profile2d import Profile2D, sample_profile
from .recipe_types import RecipeModel

Loop = tuple[Vec2, ...]
Loops = tuple[Loop, ...]
Scale = Annotated[float, Field(gt=0, le=100)]
Pair = Annotated[list[Scalar], Field(min_length=2, max_length=2)]


class SectionKey(RecipeModel):
    at: float = Field(ge=0, le=1)  # fraction of the active arclength
    scale: list[Scale] = Field(default_factory=lambda: [1., 1.], min_length=2, max_length=2)
    roll_deg: float = Field(default=0, ge=-1440, le=1440)
    transition: Literal["linear", "smooth"] = "linear"


class Sweep(RecipeModel):
    path: Path3D
    profile2d: Profile2D | None = None
    sections: list[SectionKey] = Field(default_factory=list, max_length=32)
    twist_deg: float = Field(default=0, ge=-1440, le=1440)


class LoftSection(RecipeModel):
    height_m: Scalar
    profile2d: Profile2D
    # One ordered list of corresponding corners per ring, in profile coordinates.
    landmarks: list[Annotated[list[Pair], Field(max_length=32)]] = Field(default_factory=list, max_length=9)


class AdvancedLoft(RecipeModel):
    axis: Literal["x", "y", "z"]
    sections: list[LoftSection] = Field(min_length=2, max_length=32)


@dataclass(frozen=True, slots=True)
class Grid:
    widths: tuple[int, ...]
    distances: tuple[float, ...]  # includes the closing station for loops
    closed: bool = False

    @property
    def stride(self) -> int:
        return sum(self.widths)

    @property
    def count(self) -> int:
        return len(self.distances) - int(self.closed)

    @property
    def vertices(self) -> int:
        return self.count * self.stride

    @property
    def triangles(self) -> int:
        return 2 * self.vertices + (0 if self.closed else 4 * (len(self.widths) - 2))

    @property
    def walls(self) -> tuple[str, ...]:
        return ("wall:outer", *(f"hole:{i}" for i in range(len(self.widths) - 1)))


@dataclass(frozen=True, slots=True)
class SectionPlan:
    grid: Grid
    frames: tuple[Frame, ...]
    profiles: tuple[Loops, ...]


def _controls(params: Sweep, path: PathFrames, reach: float, limit: int) -> list[tuple[Frame, float, float, float]]:
    keys = list(params.sections)
    if not keys:
        keys = [SectionKey(at=0), SectionKey(at=1)]
    if keys[0].at != 0:
        keys.insert(0, keys[0].model_copy(update={"at": 0.0}))
    if keys[-1].at != 1:
        keys.append(keys[-1].model_copy(update={"at": 1.0}))
    if any(a.at >= b.at for a, b in zip(keys, keys[1:])):
        raise ValueError("sections.at must increase strictly in arclength order")
    if path.closed:
        roll = keys[-1].roll_deg - keys[0].roll_deg + params.twist_deg
        if keys[0].scale != keys[-1].scale or abs(math.remainder(roll, 360)) > 1e-8:
            raise ValueError("closed path: scale and orientation must agree at the seam")
    stations = {frame.s for frame in path.frames}
    for a, b in zip(keys, keys[1:]):
        span = b.at - a.at
        roll = b.roll_deg - a.roll_deg
        smooth = a.transition == "smooth"
        rate = params.twist_deg + roll / span * (1.5 if smooth else 1.0)
        bound = params.path.max_twist_deg_per_m
        if bound is not None and max(abs(rate), abs(params.twist_deg) if smooth else 0) > bound * path.length:
            raise ValueError(f"path s={a.at * path.length:g} m: twist exceeds max_twist_deg_per_m")
        # Bound both angular change and sag of the furthest rotating corner.
        radius = reach * max(*a.scale, *b.scale)
        step = min(math.radians(params.path.max_turn_deg), math.sqrt(8 * params.path.chord_m / radius))
        change = max(abs(x - y) for x, y in zip(a.scale, b.scale))
        angle_span = max(abs(rate), abs(params.twist_deg) if smooth else 0) * span
        if step <= 0 or math.radians(angle_span) > limit * step:
            raise ValueError(f"path s={a.at * path.length:g} m: twist exceeds ring budget")
        count = max(1, math.ceil(math.radians(angle_span) / step),
                    math.ceil(4 * change / max(*a.scale, *b.scale)))
        if smooth:
            count = max(count, math.ceil(math.sqrt((reach*change + radius*abs(math.radians(roll)))
                                                   / params.path.chord_m)))
        if count > limit:
            raise ValueError(f"path s={a.at * path.length:g} m: section change exceeds ring budget")
        stations.update(path.length * (a.at + span * j / count) for j in range(count))
    positions = [key.at for key in keys]
    result: list[tuple[Frame, float, float, float]] = []
    for s in sorted(stations):
        if result and s - result[-1][0].s <= 1e-10:
            continue
        at = s / path.length
        i = min(len(keys) - 2, bisect_right(positions, at) - 1)
        a, b = keys[i], keys[i + 1]
        f = (at - a.at) / (b.at - a.at)
        if a.transition == "smooth":
            f = f * f * (3 - 2 * f)
        x, y = (v + (w - v) * f for v, w in zip(a.scale, b.scale))
        angle = math.radians(a.roll_deg + (b.roll_deg - a.roll_deg) * f + params.twist_deg * at)
        result.append((path.at(s), x, y, angle))
        if len(result) > limit:
            raise ValueError(f"path s={s:g} m: ring budget exceeded")
    return result


def check_bend(frames: tuple[Frame, ...], radii: list[float]) -> None:
    for i, (a, b) in enumerate(zip(frames, frames[1:])):
        turn = math.dist(a.tangent, b.tangent)
        if turn <= 1e-9:
            continue
        radius = math.dist(a.point, b.point) / turn
        reach = max(radii[i], radii[i + 1])
        if radius <= reach + 1e-10:
            raise ValueError(f"path s=[{a.s:.7g}, {b.s:.7g}] m at {a.point}: bend radius {radius:.7g} m "
                             f"does not clear section radius {reach:.7g} m")


def plan_sweep(params: Sweep, loops: Loops) -> SectionPlan:
    widths = tuple(map(len, loops))
    reach = max(math.hypot(*p) for p in loops[0])
    limit = procedural_limit("sweep")[0] // sum(widths) + int(params.path.closed)
    path = sample_path(params.path, limit=256 if params.path.range_m else limit)
    if path.closed and len(loops) > 1:
        raise ValueError("closed sweep with holes would create disconnected shells; split the designs")
    keys = _controls(params, path, reach, limit)
    frames = tuple(Frame(f.s, f.point, f.tangent, rotate(f.u, f.tangent, angle), f.corner)
                   for f, _, _, angle in keys)
    check_bend(frames, [reach * max(x, y) for _, x, y, _ in keys])
    grid = Grid(widths, tuple(f.s for f in frames), path.closed)
    profiles = tuple(loops if x == y == 1 else tuple(tuple((u*x, v*y) for u, v in loop) for loop in loops)
                     for _, x, y, _ in keys[:grid.count])
    return SectionPlan(grid, frames[:grid.count], profiles)


def _perimeter(loop: Loop) -> list[float]:
    lengths = [0.0]
    for i, p in enumerate(loop):
        lengths.append(lengths[-1] + math.dist(p, loop[(i + 1) % len(loop)]))
    return [s / lengths[-1] for s in lengths]


def _point(loop: Loop, knots: list[float], t: float) -> Vec2:
    i = bisect_right(knots, t) - 1
    if knots[i] == t:
        return loop[i]
    f = (t - knots[i]) / (knots[i + 1] - knots[i])
    a, b = loop[i], loop[(i + 1) % len(loop)]
    return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])


def _unit_box(loop: Loop) -> Loop:
    # Used only to match landmarks, never to change the authored cross-section.
    xs, ys = zip(*loop)
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    return tuple(((a - x) / w, (b - y) / h) for a, b in loop)


def _align(loops: list[Loop], marks: list[list[list[float]]], limit: int) -> list[Loop]:
    """Piecewise arclength between paired corners. The union retains every sampled vertex."""
    if len({len(group) for group in marks}) != 1:
        raise ValueError("landmarks: every section must supply the same number of matched corners")
    aligned: list[Loop] = []
    parameters = []
    previous: Loop = ()
    for loop, group in zip(loops, marks, strict=True):
        if group:
            ids = [min(range(len(loop)), key=lambda j: math.dist(loop[j], p)) for p in group]
            if any(math.dist(loop[j], p) > 1e-8 for j, p in zip(ids, group)):
                raise ValueError("landmarks must coincide with sampled corners or authored contacts")
            start = ids[0]
            corners = [(j - start) % len(loop) for j in ids]
            if corners != sorted(set(corners)):
                raise ValueError("landmarks must follow normalized winding without repeats")
        else:
            # Match the entire boundary, not just a nearest vertex at a possibly symmetric corner.
            normalized = _unit_box(loop)
            lengths = _perimeter(normalized)
            start = 0
            if previous:
                def score(index: int) -> float:
                    return sum(math.dist(p, _point(normalized, lengths, (lengths[index] + k/16) % 1))**2
                               for k, p in enumerate(previous))
                start = min(range(len(loop)), key=score)
            previous = tuple(_point(normalized, lengths, (lengths[start] + j/16) % 1) for j in range(16))
            # Keep the same matching metric after choosing the seam. Physical
            # perimeter would pair the long edge of a rectangle with the next
            # edge of a square even though all four corners correspond.
            aligned.append(loop[start:] + loop[:start])
            parameters.append(_perimeter(normalized[start:] + normalized[:start]))
            continue
        shifted = loop[start:] + loop[:start]
        distances = _perimeter(shifted)
        knots: list[float] = []
        for k, (i, j) in enumerate(zip(corners, [*corners[1:], len(loop)])):
            span = distances[j] - distances[i]
            knots.extend((k + (distances[q] - distances[i]) / span) / len(corners) for q in range(i, j))
        aligned.append(shifted)
        parameters.append([*knots, 1.0])
    union: list[float] = []
    for t in sorted({v for knots in parameters for v in knots[:-1]}):
        if not union or t - union[-1] > 1e-10:
            union.append(t)
    if len(union) > limit:
        raise ValueError("advanced_loft: preserving all corners exceeds the ring vertex budget")
    return [tuple(_point(loop, knots, t) for t in union) for loop, knots in zip(aligned, parameters)]


def plan_loft(params: AdvancedLoft) -> SectionPlan:
    sections = params.sections
    if len(sections) > recipe_caps().max_loft_sections:
        raise ValueError("sections exceed loft budget")
    heights = [s.height_m for s in sections]
    if any(a >= b for a, b in zip(heights, heights[1:])):
        raise ValueError("sections.height_m must strictly increase")
    samples = [sample_profile(s.profile2d, max_points=recipe_caps().max_curve_points) for s in sections]
    count = len(samples[0].rings)
    for i, (sample, section) in enumerate(zip(samples, sections)):
        if sample.axis != params.axis or sample.offset_m != 0:
            raise ValueError(f"sections[{i}]: profile must be normal to {params.axis}; use height_m for its level")
        if len(sample.rings) != count:
            raise ValueError(f"sections[{i}] at {heights[i]} m: incompatible topology; hole count changed")
        if section.landmarks and len(section.landmarks) != count:
            raise ValueError(f"sections[{i}].landmarks: expected one group per ring")
    remaining = procedural_limit("loft")[0] // len(sections)
    matched = []
    for k in range(count):
        groups = [s.landmarks[k] if s.landmarks else [] for s in sections]
        rings = _align([sample.rings[k] for sample in samples], groups, remaining)
        remaining -= len(rings[0])
        matched.append(rings)
    profiles: tuple[Loops, ...] = tuple(zip(*matched, strict=True))
    distances = tuple(h - heights[0] for h in heights)
    frames = tuple(Frame(s, _cycle((0, 0, h), params.axis), _cycle((0, 0, 1), params.axis),
                         _cycle((1, 0, 0), params.axis)) for s, h in zip(distances, heights))
    return SectionPlan(Grid(tuple(map(len, profiles[0])), distances), frames, profiles)


def check_strip(grid: Grid, vertices: list[Vec3]) -> None:
    """Compare oriented triangle areas, not edge directions across a sharp miter."""
    base = 0
    stride = grid.stride
    for wall, width in zip(grid.walls, grid.widths):
        for k in range(len(grid.distances) - 1):
            lower, upper = k * stride + base, (k + 1) % grid.count * stride + base
            for i in range(width):
                j = (i + 1) % width
                p, q = vertices[lower + i], vertices[lower + j]
                r, s = vertices[upper + j], vertices[upper + i]
                diagonal = sub(r, p)
                if dot(cross(sub(q, p), diagonal), cross(diagonal, sub(s, p))) <= 0:
                    raise ValueError(f"path s=[{grid.distances[k]:.7g}, {grid.distances[k+1]:.7g}] m: "
                                     f"inverted or degenerate ring at {wall} edge {i}")
        base += width


def build_sections(plan: SectionPlan) -> tuple[list[Vec3], list[Face], list[str], dict[str, list[int]]]:
    grid = plan.grid
    stride, count = grid.stride, grid.count
    vertices = [f.place(x, y) for f, rings in zip(plan.frames, plan.profiles, strict=True)
                for loop in rings for x, y in loop]
    check_strip(grid, vertices)
    faces: list[Face] = []
    labels: list[str] = []
    curves: dict[str, list[int]] = {}
    if not grid.closed:
        for side, index in (("start", 0), ("end", count - 1)):
            rings = plan.profiles[index]
            cap = _cap_triangles(rings, [point for ring in rings for point in ring])
            offset = index * stride
            for a, b, c in cap:
                faces.append((a, c, b) if not index else (a + offset, b + offset, c + offset))
            labels.extend([f"cap:{side}"] * len(cap))
    base = 0
    for wall, width in zip(grid.walls, grid.widths):
        if not grid.closed:
            for side, offset in (("start", base), ("end", base + (count - 1) * stride)):
                curves[f"{wall}:{side}"] = [*range(offset, offset + width), offset]
        for k in range(len(grid.distances) - 1):
            lower, upper = k * stride + base, (k + 1) % count * stride + base
            for i in range(width):
                j = (i + 1) % width
                a, b, c, d = lower + i, lower + j, upper + j, upper + i
                faces.extend(((a, b, c), (a, c, d)))
                labels.extend((wall, wall))
        base += width
    return vertices, faces, labels, curves

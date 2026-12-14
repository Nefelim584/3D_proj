"""Metric, bounded local deformations. A field maps material points and free anchors identically."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from .geometry import Vec3
from .part_operations import Face, _cycle
from .path3d import Path3D, PathFrames, Span, mix, sample_path
from .recipe_types import RecipeModel
from .section_mesh import Grid, Scale, check_bend


class Influence(RecipeModel):
    axis: Literal["x", "y", "z"]
    range_m: Span | None = None
    fixed: Literal["start", "end", "both", "none"] = "both"
    center_m: Span | None = None
    steps: int = Field(default=8, ge=2, le=64)


class Bend(Influence):
    angle_deg: float = Field(ge=-270, le=270)


class Twist(Influence):
    angle_deg: float = Field(ge=-720, le=720)


class Taper(Influence):
    scale: Annotated[list[Scale], Field(min_length=2, max_length=2)]


class CurveDeform(Influence):
    path: Path3D


@dataclass(frozen=True, slots=True)
class Warp:
    params: Influence
    low: float
    high: float
    center: tuple[float, float]
    path: PathFrames | None
    pin_start: bool
    pin_end: bool

    def apply(self, point: Vec3) -> Vec3:
        params = self.params
        axis = "xyz".index(params.axis)
        z = point[axis]
        if z < self.low or z > self.high:
            return point
        length = self.high - self.low
        t = (z - self.low) / length
        if (self.pin_start and t == 0) or (self.pin_end and t == 1):
            return point
        cx, cy = self.center
        x = point[(axis + 1) % 3] - cx
        y = point[(axis + 2) % 3] - cy
        if self.pin_start and self.pin_end:
            weight = math.sin(math.pi*t)**2
        elif self.pin_end:
            weight = 1 - t
        else:
            weight = t
        if isinstance(params, Twist):
            angle = math.radians(params.angle_deg) * weight
            c, s = math.cos(angle), math.sin(angle)
            x, y = x*c - y*s, x*s + y*c
        elif isinstance(params, Taper):
            x *= 1 + (params.scale[0] - 1) * weight
            y *= 1 + (params.scale[1] - 1) * weight
        elif isinstance(params, Bend):
            angle = math.radians(params.angle_deg)
            if self.pin_start and self.pin_end:
                # A circular arc cannot keep both end frames fixed. A smooth
                # arch with the same sagitta keeps the two attachment planes.
                sag = length * math.tan(angle/4) / 2
                tilt = math.atan(sag * math.pi * math.sin(2*math.pi*t) / length)
                x, z = sag*weight + x*math.cos(tilt), z - x*math.sin(tilt)
            else:
                direction = -1 if self.pin_end else 1
                base = self.high if self.pin_end else self.low
                theta = angle * weight
                radius = length / angle
                x, z = radius - (radius-x)*math.cos(theta), base + direction*(radius-x)*math.sin(theta)
        else:
            assert self.path is not None
            target = self.path.at(t * self.path.length).place(x, y)
            return mix(point, target, weight) if self.pin_start or self.pin_end else target
        return _cycle((x + cx, y + cy, z), params.axis)


def prepare_warp(params: Influence, vertices: list[Vec3], path: PathFrames | None) -> Warp:
    axis = "xyz".index(params.axis)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    low, high = min(p[axis] for p in vertices), max(p[axis] for p in vertices)
    start, end = params.range_m or (low, high)
    if not low - 1e-10 <= start < end <= high + 1e-10:
        raise ValueError(f"range_m must increase within [{low:g}, {high:g}] m")
    cx, cy = params.center_m or [(min(p[i] for p in vertices) + max(p[i] for p in vertices))/2 for i in (u, v)]
    pin_start = params.fixed in ("start", "both") or start > low + 1e-10
    pin_end = params.fixed in ("end", "both") or end < high - 1e-10
    if isinstance(params, Bend):
        angle = abs(math.radians(params.angle_deg))
        radius = (end - start) / (math.pi**2 * math.tan(angle/4) if pin_start and pin_end else angle)
        if max(abs(p[u] - cx) for p in vertices) >= radius:
            raise ValueError(f"bend radius {radius:g} m too tight at {params.axis}=[{start:g}, {end:g}] m")
    if path:
        reach = max(math.hypot(p[u] - cx, p[v] - cy) for p in vertices)
        check_bend(path.frames, [reach] * len(path.frames))
    return Warp(params, start, end, (cx, cy), path, pin_start, pin_end)


def deformation_path(params: Influence) -> PathFrames | None:
    if isinstance(params, (Twist, Bend)) and params.angle_deg == 0:
        raise ValueError("angle_deg must be nonzero")
    if isinstance(params, Taper) and params.scale == [1, 1]:
        raise ValueError("scale must change at least one direction")
    if params.range_m and params.range_m[0] >= params.range_m[1]:
        raise ValueError("range_m must strictly increase")
    if not isinstance(params, CurveDeform):
        return None
    path = sample_path(params.path)
    if path.closed:
        raise ValueError("curve_deform requires an open path; use sweep for a closed loop")
    return path


def extrusion_levels(params: Influence, low: float, high: float, path: PathFrames | None) -> tuple[float, ...]:
    start, end = params.range_m or (low, high)
    if not low <= start < end <= high:
        raise ValueError(f"range_m must be inside [{low:g}, {high:g}] m")
    levels = {low, start, end, high}
    levels.update(start + (end - start) * i / params.steps for i in range(1, params.steps))
    if path:
        levels.update(start + (end - start) * frame.s / path.length for frame in path.frames[1:-1])
    ordered: list[float] = []
    for z in sorted(levels):
        if not ordered or z - ordered[-1] > 1e-10:
            ordered.append(z)
    return tuple(ordered)


def refine_extrusion(vertices: list[Vec3], faces: list[Face], grid: Grid, axis: int,
                     levels: tuple[float, ...]) -> tuple[list[Vec3], list[Face], list[str], dict[str, list[int]]]:
    """Split straight walls at influence stations, preserving the two constrained cap triangulations."""
    n = len(vertices) // 2
    points = []
    for level in levels:
        for i in range(n):
            p = list(vertices[i])
            p[axis] = level
            points.append((p[0], p[1], p[2]))
    cap = (len(faces) - 2*n) // 2
    triangles = faces[:cap]
    shift = n * (len(levels) - 2)
    triangles.extend((a + shift, b + shift, c + shift) for a, b, c in faces[cap:2*cap])
    labels = ["cap:start"] * cap + ["cap:end"] * cap
    curves = {}
    start = 0
    for wall, width in zip(grid.walls, grid.widths):
        for side, base in (("start", start), ("end", start + shift + n)):
            curves[f"{wall}:{side}"] = [*range(base, base + width), base]
        for layer in range(len(levels)-1):
            offset = layer*n + start
            for i in range(width):
                a, b = offset + i, offset + (i+1) % width
                triangles.extend(((a, b, b+n), (a, b+n, a+n)))
                labels.extend((wall, wall))
        start += width
    return points, triangles, labels, curves

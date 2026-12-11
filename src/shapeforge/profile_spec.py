"""A closed X/Z outline extruded into a bed's headboard pocket."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Any

from .geometry import Mesh, Vec2, extrude, polygon_area

_MAX_POINTS = 32
_EPS = 1e-8
_FEET = {(0.0, 0.0), (1.0, 0.0)}


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _cross(a: Vec2, b: Vec2, c: Vec2) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _edges(points: list[Vec2]) -> list[tuple[Vec2, Vec2]]:
    return [(p, points[(i + 1) % len(points)]) for i, p in enumerate(points)]

def _nonadjacent_edges(points: list[Vec2]) -> Iterator[tuple[tuple[Vec2, Vec2], tuple[Vec2, Vec2]]]:
    return ((a, b) for a, b in combinations(_edges(points), 2) if a[1] != b[0] and a[0] != b[1])


def _segments_touch(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool:
    def side(p: Vec2, q: Vec2, r: Vec2) -> int:
        cross = _cross(p, q, r)
        return 0 if abs(cross) <= _EPS else 1 if cross > 0 else -1

    return (
        all(max(a[k], b[k]) + _EPS >= min(c[k], d[k]) and max(c[k], d[k]) + _EPS >= min(a[k], b[k])
            for k in (0, 1))
        and side(a, b, c) * side(a, b, d) <= 0
        and side(c, d, a) * side(c, d, b) <= 0
    )


def _validate_outline(value: object) -> tuple[Vec2, ...]:
    if not isinstance(value, (list, tuple)) or not 3 <= len(value) <= _MAX_POINTS:
        raise ValueError(f"outline must contain 3 to {_MAX_POINTS} [x,z] points")
    points: list[Vec2] = []
    for i, raw in enumerate(value):
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            raise ValueError(f"outline[{i}] must be an [x,z] point")
        x, z = (_number(raw[k], f"outline[{i}][{k}]") for k in (0, 1))
        if not (0 <= x <= 1 and 0 <= z <= 1):
            raise ValueError(f"outline[{i}] is outside normalized bounds [0,1]")
        points.append((x, z))
    if points[0] == points[-1]:
        points.pop()
    if len(points) < 3 or len(set(points)) != len(points):
        raise ValueError("outline has duplicate points or fewer than three distinct vertices")
    if any(_segments_touch(*a, *b) for a, b in _nonadjacent_edges(points)):
        raise ValueError("outline self-intersects")
    if any(math.dist(a, b) <= _EPS for a, b in _edges(points)):
        raise ValueError("outline has a degenerate edge")

    # Collinear samples do not affect the shape. A U-turn instead overlaps
    # the previous edge and is not a simple polygon.
    reduced = []
    for i, b in enumerate(points):
        a, c = points[i - 1], points[(i + 1) % len(points)]
        if abs(_cross(a, b, c)) > _EPS:
            reduced.append(b)
        elif math.dist(a, c) + _EPS < max(math.dist(a, b), math.dist(b, c)):
            raise ValueError("outline doubles back along an edge")
    if len(reduced) < 3 or abs(polygon_area(reduced)) <= _EPS:
        raise ValueError("outline has zero area")
    if {p for p in reduced if p[1] == 0} != _FEET or not any({a, b} == _FEET for a, b in _edges(reduced)):
        raise ValueError("outline must have the complete mounting edge from [0,0] to [1,0]")
    if max(z for _, z in reduced) != 1:
        raise ValueError("outline must reach Z=1 to preserve the bed height")
    if polygon_area(reduced) < 0:
        reduced.reverse()
    start = reduced.index((0.0, 0.0))
    return tuple(reduced[start:] + reduced[:start])


def _distance_to_segment(p: Vec2, a: Vec2, b: Vec2) -> float:
    dx, dz = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (dx * dx + dz * dz)
    t = max(0.0, min(1.0, t))
    return math.dist(p, (a[0] + t * dx, a[1] + t * dz))


def _inset(points: list[Vec2], bevel: float) -> tuple[Vec2, ...]:
    def inward(a: Vec2, b: Vec2) -> Vec2:
        length = math.dist(a, b)
        return ((a[1] - b[1]) / length, (b[0] - a[0]) / length)

    inset = []
    max_move = 0.0
    for i, b in enumerate(points):
        if b[1] == 0:
            inset.append(b)  # Keep the entire mounting surface on the frame.
            continue
        a, c = points[i - 1], points[(i + 1) % len(points)]
        u, v = inward(a, b), inward(b, c)
        scale = 1 + u[0] * v[0] + u[1] * v[1]
        if scale <= _EPS:
            raise ValueError("bevel is infeasible at a sharp corner")
        dx, dz = bevel * (u[0] + v[0]) / scale, bevel * (u[1] + v[1]) / scale
        move = math.hypot(dx, dz)
        if 2 * move >= min(math.dist(a, b), math.dist(b, c)) or b[1] + dz <= 0:
            raise ValueError("bevel is too large for adjacent outline edges")
        inset.append((b[0] + dx, b[1] + dz))
        max_move = max(max_move, move)
    # Unrelated edges stay disjoint throughout the bevel when their
    # original gap exceeds twice the maximum displacement.
    for (a, b), (c, d) in _nonadjacent_edges(points):
        gap = min(_distance_to_segment(a, c, d), _distance_to_segment(b, c, d),
                  _distance_to_segment(c, a, b), _distance_to_segment(d, a, b))
        if 2 * max_move >= gap:
            raise ValueError("bevel is too large for the clearance between outline edges")
    return tuple(inset)


@dataclass(frozen=True, slots=True)
class ProfileSpec:
    outline: tuple[Vec2, ...]
    thickness: float
    bevel: float
    part: str = "headboard"

    def __post_init__(self) -> None:
        if self.part != "headboard":
            raise ValueError("part must be 'headboard'")
        thickness = _number(self.thickness, "thickness")
        bevel = _number(self.bevel, "bevel")
        if thickness <= 0:
            raise ValueError("thickness must be positive in meters")
        if bevel < 0 or 2 * bevel >= thickness:
            raise ValueError("bevel must be non-negative and smaller than half the thickness")
        object.__setattr__(self, "outline", _validate_outline(self.outline))
        object.__setattr__(self, "thickness", thickness)
        object.__setattr__(self, "bevel", bevel)

    @classmethod
    def from_dict(cls, value: object) -> ProfileSpec:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict) or set(value) != {"part", "outline", "thickness", "bevel"}:
            raise ValueError("profile must contain exactly part, outline, thickness and bevel")
        return cls(value["outline"], value["thickness"], value["bevel"], value["part"])

    def to_dict(self) -> dict[str, Any]:
        return {"part": self.part, "outline": [list(p) for p in self.outline],
                "thickness": self.thickness, "bevel": self.bevel}

    def validate_panel(self, width: float, height: float, pocket: float) -> None:
        if self.thickness > pocket:
            raise ValueError(f"headboard thickness {self.thickness:g}m exceeds the {pocket:g}m mounting pocket")
        if self.bevel:
            self._rings(width, height)

    @lru_cache(maxsize=64)
    def _rings(self, width: float, height: float) -> tuple[tuple[Vec2, ...], tuple[Vec2, ...]]:
        outer = [((x - 0.5) * width, z * height) for x, z in self.outline]
        return tuple(outer), _inset(outer, self.bevel)

    def build(self, width: float, height: float) -> Mesh:
        """Return a panel centered on local Y, with its bottom at Z=0."""
        half = self.thickness / 2
        if not self.bevel:
            solid = extrude([((x - 0.5) * width, z * height) for x, z in self.outline], self.thickness)
            solid.vertices = [(x, half - y, z) for x, z, y in solid.vertices]
            return solid
        outer, inner = self._rings(width, height)
        n = len(outer)
        rings = ((inner, -half), (outer, self.bevel - half), (outer, half - self.bevel), (inner, half))
        vertices = [(x, y, z) for ring, y in rings for x, z in ring]
        faces = [tuple(range(n)), tuple(reversed(range(3 * n, 4 * n)))]
        for ring_index in range(3):
            offset = ring_index * n
            for i in range(n):
                j = offset + (i + 1) % n
                a = offset + i
                # Bands next to a fixed base corner can be non-planar.
                faces.extend(((j, a, a + n), (j, a + n, j + n)))
        return Mesh(vertices, faces)

"""Turn an oriented radius/height boundary, sharing the axis and sealing angular cuts."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import Vec2, Vec3
from .part_operations import Face, _cycle, _segments_touch, _triangulate_polygon


@dataclass(frozen=True, slots=True)
class TurnPlan:
    axis: str
    center: Vec2
    angles: tuple[float, ...]
    closed: bool
    boundary: tuple[Vec2, ...]
    patches: tuple[str, ...]  # patch swept by the edge FROM each boundary point
    outer_count: int
    inner_count: int
    low: float
    high: float
    vertices: int
    triangles: int
    centers: dict[str, float]

    @property
    def surfaces(self) -> tuple[str, ...]:
        return tuple(self.centers)


def _meridian(rows: list[list[float]], label: str) -> list[Vec2]:
    points = [(r, h) for r, h in rows]
    if points[-1][1] <= points[0][1]:
        raise ValueError(f"{label}: expected a positive height span")
    for i, (radius, h) in enumerate(points):
        if radius < 0 or (radius == 0 and (label == "inner_profile" or 0 < i < len(rows) - 1)):
            raise ValueError(f"{label}[{i}]: radius must be positive except at a pole")
        if i == 0:
            continue
        last_r, last_h = points[i - 1]
        if last_h > h:
            raise ValueError(f"{label}[{i}]: heights must be nondecreasing")
        if last_h == h:
            if i == 1 or i == len(points) - 1:
                raise ValueError(f"{label}[{i}]: radial segment duplicates an end cap")
            if last_r == radius or (points[i - 2][1] == h and (last_r - points[i - 2][0]) * (radius - last_r) < 0):
                raise ValueError(f"{label}[{i}]: step repeats or doubles back")
    return points


def plan_turn(profile: list[list[float]], *, axis: str, segments: int, center_m: list[float] | None = None,
              angle_deg: float = 360, inner_profile: list[list[float]] | None = None) -> TurnPlan:
    """Plan already schema-checked meridians, before any triangle or vertex allocation."""
    outer = _meridian(profile, "profile")
    inner = _meridian(inner_profile, "inner_profile") if inner_profile else []
    low, high = outer[0][1], outer[-1][1]
    maximum = max(r for r, _ in outer)
    if not maximum:
        raise ValueError("profile must have a positive radius")
    center = (center_m[0], center_m[1]) if center_m is not None else (maximum, maximum)
    # CCW boundary in (radius, height). A tube closes directly across each
    # annulus. A vessel with a raised floor instead returns along the axis.
    boundary = outer + inner[::-1]
    if inner:
        if inner[-1][1] != high or inner[0][1] < low or inner[-1][0] >= outer[-1][0]:
            raise ValueError("inner_profile must start within the body and end inside the lip at its height")
        if inner[0][1] > low:
            boundary.append((0.0, inner[0][1]))
            if outer[0][0]:
                boundary.append((0.0, low))
    else:
        if outer[-1][0]:
            boundary.append((0.0, high))
        if outer[0][0]:
            boundary.append((0.0, low))
    edges = list(zip(boundary, [*boundary[1:], boundary[0]], strict=True))
    if inner:
        # Includes the floor, step corners, and lip. Endpoint checks alone
        # cannot establish clearance for two independently spaced profiles.
        for i, (a, b) in enumerate(edges):
            for j in range(i + 2, len(edges)):
                if i == 0 and j == len(edges) - 1:
                    continue
                if _segments_touch(a, b, *edges[j]):
                    raise ValueError("inner_profile intersects or touches the outside or a cap")

    closed = angle_deg == 360
    # Keep cardinal samples exactly where they occur on a full turn. Only
    # the last angular interval may be shorter than the requested spacing.
    angles = tuple(math.tau * i / segments for i in range(segments) if 360 * i < angle_deg * segments)
    if not closed:
        angles += (math.radians(angle_deg),)
    patches = []
    centers: dict[str, float] = {"wall:outer": (low + high) / 2}
    if inner:
        centers["wall:inner"] = (inner[0][1] + high) / 2
    step = 0
    triangles = 0
    intervals = len(angles) if closed else len(angles) - 1
    for i, ((r, h), (s, k)) in enumerate(edges):
        triangles += intervals * (int(r != 0) + int(s != 0))
        if r == s == 0:
            patches.append("")  # The axis sweeps no area.
        elif h != k:
            patches.append("wall:outer" if i < len(outer) - 1 else "wall:inner")
        else:
            if h == low:
                name = "cap:start"
            elif h == high:
                name = "cap:end"
            elif r == 0 or s == 0:
                name = "floor"
            else:
                name = f"step:{step}"
                step += 1
            centers[name] = h
            patches.append(name)
    if not closed:
        triangles += 2 * (len(boundary) - 2)
        centers["cut:start"] = centers["cut:end"] = (low + high) / 2
    vertices = sum(len(angles) if r else 1 for r, _ in boundary)
    return TurnPlan(axis, center, angles, closed, tuple(boundary), tuple(patches), len(outer), len(inner),
                    low, high, vertices, triangles, centers)


def execute_turn(plan: TurnPlan) -> tuple[list[Vec3], list[Face], list[str], dict[str, list[int]]]:
    """Build patches in meridian order. A pole is one vertex, never a zero-size ring."""
    vertices: list[Vec3] = []
    faces: list[Face] = []
    labels: list[str] = []
    curves: dict[str, list[int]] = {}
    u, v = plan.center
    directions = [(math.cos(t), math.sin(t)) for t in plan.angles]
    rings = []
    for radius, h in plan.boundary:
        start = len(vertices)
        if radius:
            vertices.extend(_cycle((u + radius * c, v + radius * s, h), plan.axis) for c, s in directions)
            row = list(range(start, len(vertices)))
        else:
            vertices.append(_cycle((u, v, h), plan.axis))
            row = [start] * len(directions)
        if plan.closed:
            row.append(start)
        rings.append(row)
    curves["profile:outer"] = [row[0] for row in rings[:plan.outer_count]]
    if plan.inner_count:
        inner = rings[plan.outer_count:plan.outer_count + plan.inner_count]
        curves["profile:inner"] = [row[0] for row in reversed(inner)]
    for index, name in enumerate(plan.patches):
        if not name:
            continue
        a, b = rings[index], rings[(index + 1) % len(rings)]
        if name.startswith(("cap:", "step:")) or name == "floor":
            for row, i in ((a, index), (b, (index + 1) % len(rings))):
                if row[0] != row[1]:
                    side = "outer" if i < plan.outer_count else "inner"
                    if name.startswith("cap:"):
                        key = f"rim:{side}:{name[4:]}"
                    elif name == "floor":
                        key = "rim:inner:floor"
                    else:
                        key = f"rim:{side}:{name}:{'from' if row is a else 'to'}"
                    curves[key] = row
        for j in range(len(a) - 1):
            if a[j] != a[j + 1]:
                faces.append((a[j], a[j + 1], b[j + 1]))
                labels.append(name)
            if b[j] != b[j + 1]:
                faces.append((a[j], b[j + 1], b[j]))
                labels.append(name)
    if not plan.closed:
        cut = _triangulate_polygon(plan.boundary)
        for side, j in (("start", 0), ("end", -1)):
            ids = [row[j] for row in rings]
            curves[f"cut:{side}"] = [*ids, ids[0]]
            for first, second, third in cut:
                if j == 0:
                    faces.append((ids[first], ids[second], ids[third]))
                else:
                    faces.append((ids[first], ids[third], ids[second]))
                labels.append(f"cut:{side}")
    return vertices, faces, labels, curves

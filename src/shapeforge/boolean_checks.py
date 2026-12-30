"""Independent checks on the returned triangles, in the unscaled recipe frame."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence

from .geometry import Vec3
from .mesh_spec import Face, _closest_point_on_triangle
from .path3d import cross, dot, mix, sub

type Box = tuple[Vec3, Vec3]
type Triangle = tuple[Vec3, Vec3, Vec3]


def bounds(points: Sequence[Vec3]) -> Box:
    x, y, z = zip(*points)
    return (min(x), min(y), min(z)), (max(x), max(y), max(z))


def candidates(boxes: list[Box], gap: float = 0.) -> Iterator[tuple[int, int]]:
    """Sweep the X interval index; closed bounds retain flush and edge contacts."""
    active: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda j: boxes[j][0][0]):
        low, high = boxes[i]
        active = [j for j in active if boxes[j][1][0] + gap >= low[0]]
        for j in active:
            a, b = boxes[j]
            if a[1] <= high[1]+gap and b[1]+gap >= low[1] and a[2] <= high[2]+gap and b[2]+gap >= low[2]:
                yield min(i, j), max(i, j)
        active.append(i)


def axial_hits(vertices: list[Vec3], faces: list[Face], axis: int, center: list[float], sign: int) -> list[float]:
    """Distinct material crossings, measured from the selected side. Include hits on diagonals once."""
    u, v = (axis+1) % 3, (axis+2) % 3
    hits = []
    for i, j, k in faces:
        a, b, c = vertices[i], vertices[j], vertices[k]
        x, y = center[0] - a[u], center[1] - a[v]
        p, q = b[u] - a[u], b[v] - a[v]
        r, s = c[u] - a[u], c[v] - a[v]
        det = p*s - q*r
        if not det:
            continue
        f, g = (x*s - y*r)/det, (p*y - q*x)/det
        if min(f, g, 1-f-g) >= -1e-10:
            hits.append(a[axis] + f*(b[axis] - a[axis]) + g*(c[axis] - a[axis]))
    result: list[float] = []
    for h in sorted(hits, reverse=sign > 0):
        if not result or abs(result[-1] - h) > 1e-9:
            result.append(h)
    return result


def _groups(edges: Sequence[tuple[int, int]]) -> int:
    neighbors: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    count = 0
    while neighbors:
        count += 1
        stack = [next(iter(neighbors))]
        while stack:
            stack.extend(neighbors.pop(stack.pop(), ()))
    return count


def patch_counts(faces: list[Face], labels: list[str]) -> dict[str, int]:
    """Only edge-connected islands belong to the same selectable patch."""
    adjacent: dict[tuple[int, int], int] = {}
    links: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, (a, b, c) in enumerate(faces):
        label = labels[i]
        links[label].append((i, i))
        for p, q in ((a, b), (b, c), (c, a)):
            other = adjacent.pop((q, p), None)
            if other is None:
                adjacent[p, q] = i
            elif label == labels[other]:
                links[label].append((i, other))
    return {name: _groups(pairs) for name, pairs in links.items()}


def openings(faces: list[Face], owners: list[int], tool: int) -> list[tuple[int, int]]:
    rim: set[tuple[int, int]] = set()
    for (a, b, c), source in zip(faces, owners, strict=True):
        if source != tool:
            continue
        for i, j in ((a, b), (b, c), (c, a)):
            if (j, i) in rim:
                rim.remove((j, i))
            else:
                rim.add((i, j))
    return sorted(rim)


def check_openings(vertices: list[Vec3], faces: list[Face], owners: list[int], tool: int,
                   through: bool, axis: int, entry: float) -> None:
    rim = openings(faces, owners, tool)
    if len({a for a, _ in rim}) != len(rim) or _groups(rim) != (2 if through else 1):
        raise ValueError(f"tool[{tool-1}]: incomplete opening, blocked cavity or side breakout")
    if not through and any(abs(vertices[a][axis] - entry) > 1e-9 for a, _ in rim):
        raise ValueError(f"tool[{tool-1}]: blind opening needs a planar entry surface")


def _near(a: Triangle, b: Triangle, gap: float) -> bool:
    # The closest pair of disjoint triangles is vertex/face or interior edge/edge.
    for left, right in ((a, b), (b, a)):
        if any(math.dist(p, _closest_point_on_triangle(p, *right)) < gap for p in left):
            return True
    for i, p in enumerate(a):
        u = sub(a[i-1], p)
        for j, q in enumerate(b):
            v, w = sub(b[j-1], q), sub(q, p)
            n = cross(u, v)
            denom = dot(n, n)
            if not denom:
                continue
            s, t = dot(cross(w, v), n)/denom, dot(cross(w, u), n)/denom
            if 0 < s < 1 and 0 < t < 1 and math.dist(mix(p, a[i-1], s), mix(q, b[j-1], t)) < gap:
                return True
    return False


def check_walls(vertices: list[Vec3], faces: list[Face], minimum: float) -> None:
    """Distance across material, not across the air between two facing openings."""
    triangles = [(vertices[a], vertices[b], vertices[c]) for a, b, c in faces]
    normals = [cross(sub(b, a), sub(c, a)) for a, b, c in triangles]
    lengths = [math.hypot(*n) for n in normals]
    gap = minimum * (1 - 1e-8)
    for i, j in candidates([bounds(t) for t in triangles], gap):
        left, right = normals[i], normals[j]
        # Clipping creates slivers on a bore rim. A right-angle cap/wall
        # joint is not an opposing wall, even if its cosine rounds below zero.
        if dot(left, right) >= -1e-9 * lengths[i] * lengths[j] or any(v in faces[j] for v in faces[i]):
            continue
        a, b = triangles[i], triangles[j]
        if (min(dot(left, sub(p, a[0])) for p in b) >= 0 or min(dot(right, sub(p, b[0])) for p in a) >= 0):
            continue
        if _near(a, b, gap):
            raise ValueError(f"wall thinner than min_wall_m={minimum:g} m between faces {i} and {j}")

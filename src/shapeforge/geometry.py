"""Backend-independent mesh generation.

All generators return a :class:`Mesh` whose faces are wound counter-clockwise
when viewed from outside, so normals point outwards. Z is up, units are meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


@dataclass
class Mesh:
    vertices: list[Vec3] = field(default_factory=list)
    faces: list[tuple[int, ...]] = field(default_factory=list)

    def bounds(self) -> tuple[Vec3, Vec3]:
        xs, ys, zs = zip(*self.vertices)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def volume(self) -> float:
        """Signed volume; positive when the mesh is closed and faces point outwards."""
        total = 0.0
        for face in self.faces:
            a = self.vertices[face[0]]
            for i in range(1, len(face) - 1):
                b, c = self.vertices[face[i]], self.vertices[face[i + 1]]
                total += (
                    a[0] * (b[1] * c[2] - b[2] * c[1])
                    - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
                )
        return total / 6.0


def box(width: float, depth: float, height: float) -> Mesh:
    """Box centered on X/Y with its bottom at z=0."""
    x, y = width / 2, depth / 2
    vertices = [
        (-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0),
        (-x, -y, height), (x, -y, height), (x, y, height), (-x, y, height),
    ]
    faces: list[tuple[int, ...]] = [
        (0, 3, 2, 1),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),  # front (-Y)
        (1, 2, 6, 5),  # right (+X)
        (2, 3, 7, 6),  # back (+Y)
        (3, 0, 4, 7),  # left (-X)
    ]
    return Mesh(vertices, faces)


def frustum(radius_bottom: float, radius_top: float, height: float, segments: int = 32) -> Mesh:
    """Cylinder / cone / truncated cone standing on z=0. A zero radius collapses to an apex."""
    if segments < 3:
        raise ValueError("segments must be >= 3")
    mesh = Mesh()

    def ring(radius: float, z: float) -> list[int]:
        if radius == 0:
            mesh.vertices.append((0.0, 0.0, z))
            return [len(mesh.vertices) - 1] * segments
        start = len(mesh.vertices)
        for i in range(segments):
            a = 2 * math.pi * i / segments
            mesh.vertices.append((radius * math.cos(a), radius * math.sin(a), z))
        return list(range(start, start + segments))

    bottom, top = ring(radius_bottom, 0.0), ring(radius_top, height)
    for i in range(segments):
        j = (i + 1) % segments
        quad = (bottom[i], bottom[j], top[j], top[i])
        mesh.faces.append(tuple(dict.fromkeys(quad)))  # drop duplicate apex indices
    if radius_bottom > 0:
        mesh.faces.append(tuple(reversed(bottom)))
    if radius_top > 0:
        mesh.faces.append(tuple(top))
    return mesh


def cylinder(radius: float, height: float, segments: int = 32) -> Mesh:
    return frustum(radius, radius, height, segments)


def uv_sphere(radius: float, segments: int = 32, rings: int = 16) -> Mesh:
    """Sphere resting on z=0 (center at z=radius)."""
    if segments < 3 or rings < 2:
        raise ValueError("sphere needs segments >= 3 and rings >= 2")
    mesh = Mesh()
    mesh.vertices.append((0.0, 0.0, 0.0))  # south pole
    for r in range(1, rings):
        phi = math.pi * r / rings - math.pi / 2
        z = radius + radius * math.sin(phi)
        rr = radius * math.cos(phi)
        for s in range(segments):
            a = 2 * math.pi * s / segments
            mesh.vertices.append((rr * math.cos(a), rr * math.sin(a), z))
    mesh.vertices.append((0.0, 0.0, 2 * radius))  # north pole
    north = len(mesh.vertices) - 1

    def idx(r: int, s: int) -> int:
        return 1 + (r - 1) * segments + s % segments

    for s in range(segments):
        mesh.faces.append((0, idx(1, s + 1), idx(1, s)))
        mesh.faces.append((idx(rings - 1, s), idx(rings - 1, s + 1), north))
    for r in range(1, rings - 1):
        for s in range(segments):
            mesh.faces.append((idx(r, s), idx(r, s + 1), idx(r + 1, s + 1), idx(r + 1, s)))
    return mesh


def polygon_area(outline: list[Vec2]) -> float:
    """Signed area (shoelace); positive for counter-clockwise outlines."""
    return 0.5 * sum(
        outline[i][0] * outline[(i + 1) % len(outline)][1]
        - outline[(i + 1) % len(outline)][0] * outline[i][1]
        for i in range(len(outline))
    )


def extrude(outline: list[Vec2], height: float) -> Mesh:
    """Extrude a simple 2D polygon (any winding, may be concave) upwards from z=0."""
    if len(outline) < 3:
        raise ValueError("outline needs at least 3 points")
    if polygon_area(outline) < 0:
        outline = list(reversed(outline))
    n = len(outline)
    vertices = [(x, y, 0.0) for x, y in outline] + [(x, y, height) for x, y in outline]
    faces: list[tuple[int, ...]] = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))
    return Mesh(vertices, faces)

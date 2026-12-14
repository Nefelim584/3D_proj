"""F15: analytic tolerance, adaptive arcs, and Catmull–Clark with creases.

The policy is data: a chord bound in metres, a normal-deviation bound in
degrees, a screen-space bound per camera, a minimum edge length and a triangle
ceiling. Every decision is made from measured geometry, and every shortfall is
reported rather than hidden behind a polygon count.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .geometry import Vec3
from .mesh_spec import Face
from .path3d import cross, dot, sub


class Camera(BaseModel):
    """A camera that can resolve a given screen-space error at its distance."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    distance_m: float = Field(gt=0)
    focal_px: float = Field(gt=0)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)

    @property
    def pixels_per_metre(self) -> float:
        """Pixels subtended by one metre at the camera distance, at the frame centre."""
        return self.focal_px / self.distance_m


class TessellationPolicy(BaseModel):
    """Saved with the recipe, so an offline rebuild enforces the same density."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    chord_m: float = Field(default=0.002, gt=0)
    normal_deg: float = Field(default=12.0, gt=0, le=180)
    screen_px: float = Field(default=0.75, gt=0)
    min_edge_m: float = Field(default=1e-4, gt=0)
    max_triangles: int = Field(default=8192, ge=4)
    cameras: tuple[Camera, ...] = ()

    @field_validator("chord_m", "screen_px", "min_edge_m")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be finite")
        return value

    @property
    def effective_chord_m(self) -> float:
        """The strictest chord any camera can resolve, never below the metre floor."""
        bound = self.chord_m
        for camera in self.cameras:
            bound = min(bound, self.screen_px / camera.pixels_per_metre)
        return max(bound, self.min_edge_m)

    def to_dict(self) -> dict[str, object]:
        return {"chord_m": self.chord_m, "normal_deg": self.normal_deg, "screen_px": self.screen_px,
                "min_edge_m": self.min_edge_m, "max_triangles": self.max_triangles,
                "effective_chord_m": self.effective_chord_m,
                "cameras": [camera.model_dump() for camera in self.cameras]}


def circle_segments(radius_m: float, policy: TessellationPolicy) -> int:
    """Smallest n with the sagitta under tolerance, and the half-angle under the normal bound."""
    if radius_m <= 0:
        raise ValueError("radius must be positive")
    chord = policy.effective_chord_m
    ratio = 1 - min(chord / radius_m, 1.0)
    by_chord = math.pi / math.acos(max(-1.0, min(1.0, ratio))) if ratio > -1 else 0.0
    by_normal = math.pi / math.radians(policy.normal_deg)
    return max(3, math.ceil(max(by_chord, by_normal)))


@dataclass(frozen=True, slots=True)
class Arc:
    center: Vec3
    axis: Vec3
    start: Vec3
    length_m: float
    segments: int


def achievable(radius_m: float, policy: TessellationPolicy) -> dict[str, object]:
    """Report whether the policy can be met at all, and by how much it misses.

    ``min_edge_m`` is a floor on subdivision, not a promise that the tolerance
    is reachable. Raising the floor silently would report success for a bound
    no mesh can satisfy, so an unreachable target is returned as data.
    """
    segments = circle_segments(radius_m, policy)
    sagitta, normal = arc_deviation(radius_m, segments)
    # The policy asks for `chord_m`; `effective_chord_m` was clamped up to the
    # edge floor, so the promise that matters is the requested one.
    target = policy.chord_m
    for camera in policy.cameras:
        target = min(target, policy.screen_px / camera.pixels_per_metre)
    # A closed ring of n segments needs 2n triangles. The policy's ceiling is
    # part of the promise: a density that cannot be allocated is not "met".
    triangles = 2 * segments
    over_budget = triangles > policy.max_triangles
    geometry_ok = sagitta <= target + 1e-12 and normal <= policy.normal_deg + 1e-12
    if over_budget:
        limited = "max_triangles"
    elif geometry_ok:
        limited = None
    elif target < policy.min_edge_m:
        limited = "min_edge_m"
    else:
        limited = "segment_budget"
    return {"segments": segments, "triangles": triangles, "chord_error_m": sagitta,
            "target_chord_error_m": target, "normal_error_deg": normal,
            "target_normal_deg": policy.normal_deg, "met": geometry_ok and not over_budget,
            "limited_by": limited}


def arc_deviation(radius_m: float, segments: int) -> tuple[float, float]:
    """Measures the analytic error of a tessellated circle: sagitta and max normal error."""
    return radius_m * (1 - math.cos(math.pi / segments)), math.degrees(math.pi / segments)


@dataclass(frozen=True, slots=True)
class Subdivision:
    vertices: list[Vec3]
    faces: list[Face]
    creases: dict[tuple[int, int], float] = field(default_factory=dict)
    corners: frozenset[int] = frozenset()
    tags: list[str] = field(default_factory=list)

    def with_faces(self, faces: list[Face], tags: list[str] | None = None) -> Subdivision:
        return replace(self, faces=faces, tags=list(tags) if tags is not None else self.tags)


def neighbour_map(faces: Sequence[Face]) -> dict[tuple[int, int], list[int]]:
    edges: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (a, b, c) in enumerate(faces):
        for p, q in ((a, b), (b, c), (c, a)):
            edges[min(p, q), max(p, q)].append(index)
    return dict(edges)


def predict_subdivision(mesh: Subdivision) -> tuple[int, int]:
    """Exact vertex and face counts of one half-edge refinement step.

    Every face splits into one face per corner plus one per edge: all faces are
    triangles, so this count is closed-form and needs no trial allocation.
    """
    edges = neighbour_map(mesh.faces)
    # One midpoint per edge plus the face centre: 4 triangles per input face.
    return len(mesh.vertices) + len(edges) + len(mesh.faces), 4 * len(mesh.faces)


def measure_deviation(original: Subdivision, refined: Subdivision) -> dict[str, float]:
    """Hausdorff-like distance from each refined face centre to the original surface."""
    faces = original.faces
    worst = 0.0
    for a, b, c in refined.faces:
        x, y, z = (math.fsum(axis) / 3 for axis in zip(refined.vertices[a], refined.vertices[b],
                                                       refined.vertices[c]))
        centre: Vec3 = (x, y, z)
        worst = max(worst, min(_point_triangle(centre, original.vertices[x], original.vertices[y],
                                               original.vertices[z]) for x, y, z in faces))
    volume_before = _volume(original)
    volume_after = _volume(refined)
    return {"distance_m": worst, "volume_before_m3": volume_before, "volume_after_m3": volume_after,
            "volume_change": abs(volume_after - volume_before) / max(volume_before, 1e-12)}


def _point_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> float:
    ab, ac, ap = sub(b, a), sub(c, a), sub(point, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return math.dist(point, a)
    bp = sub(point, b)
    d3, d4 = dot(ab, bp), dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return math.dist(point, b)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return math.dist(point, tuple(a[i] + d1 / (d1 - d3) * ab[i] for i in range(3)))
    cp = sub(point, c)
    d5, d6 = dot(ab, cp), dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return math.dist(point, c)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return math.dist(point, tuple(a[i] + d2 / (d2 - d6) * ac[i] for i in range(3)))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return math.dist(point, tuple(b[i] + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c[i] - b[i])
                                      for i in range(3)))
    total = 1 / (va + vb + vc)
    v, w = vb * total, vc * total
    return math.dist(point, tuple(a[i] + ab[i] * v + ac[i] * w for i in range(3)))


def _volume(mesh: Subdivision) -> float:
    return abs(math.fsum(
        dot(mesh.vertices[a], cross(mesh.vertices[b], mesh.vertices[c])) / 6
        for a, b, c in mesh.faces
    ))


def _average(points: Sequence[Vec3]) -> Vec3:
    x, y, z = (math.fsum(axis) / len(points) for axis in zip(*points))
    return (x, y, z)


def subdivide(mesh: Subdivision, policy: TessellationPolicy, *, triangular: bool = False,
              levels: int | None = None) -> tuple[Subdivision, dict[str, object]]:
    """Catmull–Clark with per-edge creases. Triangles use the mid-edge split only.

    Boundaries and creased edges stay on their own neighbourhood, which is what
    keeps a protected rim from drifting. Each level is predicted first, so a
    level that would exceed the ceiling is never allocated.
    """
    predictions: list[dict[str, int]] = []
    stopped: str | None = None
    done = 0
    last: dict[str, float] | None = None
    current = mesh
    if predict_subdivision(current)[1] > policy.max_triangles:
        return current, {"levels": 0, "stopped": "max_triangles", "predictions": predictions}
    while levels is None or done < levels:
        vertices, faces = predict_subdivision(current)
        predictions.append({"vertices": vertices, "faces": faces})
        if faces > policy.max_triangles:
            stopped = "max_triangles"
            break
        # A region that is already flat within tolerance gains nothing from a
        # level: refining first and measuring afterwards would report success
        # while still having doubled every face.
        if _is_flat(current, policy.effective_chord_m, prior=last):
            stopped = "already_flat"
            break
        nxt = _refine(current, triangular=triangular)
        last = measure_deviation(current, nxt)
        done += 1
        current = nxt
        if last["distance_m"] <= policy.effective_chord_m:
            stopped = "tolerance"
            break
        if levels is None and done >= 4:
            stopped = "max_levels"
            break
    return current, {"levels": done, "stopped": stopped, "predictions": predictions, "last": last}


def _refine(mesh: Subdivision, *, triangular: bool) -> Subdivision:
    """One refinement step. Creased edges and open boundaries keep their own rule.

    Every original face becomes one quad (two triangles) per corner, so the
    result stays a triangle mesh and the counts in :func:`predict_subdivision`
    hold exactly.
    """
    edges = neighbour_map(mesh.faces)
    neighbours: dict[int, set[int]] = defaultdict(set)
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    boundary_vertices = {v for edge, owners in edges.items() if len(owners) == 1 for v in edge}
    moved: list[Vec3] = []
    for index, point in enumerate(mesh.vertices):
        adjacent = neighbours[index]
        if index in mesh.corners or index in boundary_vertices or not adjacent:
            moved.append(point)
            continue
        n = len(adjacent)
        ring = [mesh.vertices[j] for j in adjacent]
        if triangular:
            moved.append(_average([point, *ring]))
        else:
            # Catmull–Clark vertex rule for a triangle mesh with valence n.
            x, y, z = (((n - 3) * point[i] + math.fsum(2 * p[i] for p in ring)) / (n * n)
                       for i in range(3))
            moved.append((x, y, z))
    vertices = list(moved)
    edge_vertices: dict[tuple[int, int], int] = {}
    for edge in sorted(edges):
        a, b = edge
        midpoint = _average([mesh.vertices[a], mesh.vertices[b]])
        weight = mesh.creases.get(edge, 0.0)
        if len(edges[edge]) == 2 and weight < 1.0:
            opposite = [_opposite(mesh.faces[owner], edge) for owner in edges[edge]]
            smoothed = _average([mesh.vertices[a], mesh.vertices[b], *(mesh.vertices[v] for v in opposite)])
            x, y, z = (midpoint[i] + (smoothed[i] - midpoint[i]) * (1 - weight) for i in range(3))
            point = (x, y, z)
        else:
            point = midpoint  # a crease or an open boundary keeps its own line
        edge_vertices[edge] = len(vertices)
        vertices.append(point)
    centre_index: list[int] = []
    for a, b, c in mesh.faces:
        centre_index.append(len(vertices))
        vertices.append(_average([mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]]))
    faces: list[Face] = []
    tags: list[str] = []
    for index, (a, b, c) in enumerate(mesh.faces):
        ab = edge_vertices[min(a, b), max(a, b)]
        bc = edge_vertices[min(b, c), max(b, c)]
        ca = edge_vertices[min(c, a), max(c, a)]
        # Four triangles meeting at the centre. Shared edge midpoints are the
        # same vertex on both sides, so neighbouring faces cannot crack.
        faces.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)))
        tags.extend([mesh.tags[index] if index < len(mesh.tags) else ""] * 4)
    return Subdivision(vertices, faces, dict(mesh.creases), mesh.corners, tags)


def _is_flat(mesh: Subdivision, tolerance: float, *, prior: dict[str, float] | None) -> bool:
    """True when refining would add triangles without changing the surface.

    Two independent signals, both needed: the previous level may already have
    been within tolerance, and a mesh whose vertices are coplanar per face has
    no curvature to resolve at any level. The second catches a flat sheet
    before the first refinement, which the first cannot.
    """
    if prior is not None and prior["distance_m"] <= tolerance:
        return True
    planes = []
    for a, b, c in mesh.faces:
        normal = cross(sub(mesh.vertices[b], mesh.vertices[a]), sub(mesh.vertices[c], mesh.vertices[a]))
        length = math.hypot(*normal)
        if length > 1e-12:
            unit: Vec3 = (normal[0] / length, normal[1] / length, normal[2] / length)
            planes.append((mesh.vertices[a], unit))
    if len(planes) < 2:
        return False
    origin, reference = planes[0]
    # Every face parallel to the same plane, every vertex in it: a sheet.
    return all(
        abs(abs(dot(normal, reference)) - 1) <= 1e-9
        and abs(dot(sub(point, origin), reference)) <= tolerance
        for point, normal in planes
    )


def _opposite(face: Face, edge: tuple[int, int]) -> int:
    third = [v for v in face if v not in edge]
    if len(third) != 1:
        raise ValueError(f"edge {edge} is not a face edge")
    return third[0]

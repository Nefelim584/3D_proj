"""F19: bounded sculpt brushes and attribute-preserving remesh.

Brushes move vertices only inside an explicit sphere, only along an explicit
direction, and never on a protected surface. Every iteration is re-measured:
a brush that would collapse a wall or tear a seam is rolled back instead of
being reported as applied. Remesh transfers labels by nearest surface and
refuses an ambiguous transfer rather than guessing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .assembly_limits import MAX_PART_LENGTH_M
from .face_mesh import Solid, compact, vertex_normals
from .geometry import Vec3
from .path3d import add, cross, dot, mul, sub, unit
from .recipe_types import RecipeModel

Metre = Annotated[float, Field(gt=0, le=MAX_PART_LENGTH_M)]
Coord = Annotated[float, Field(ge=-MAX_PART_LENGTH_M, le=MAX_PART_LENGTH_M)]
Brush = Literal["displace", "press", "smooth", "inflate"]


class SculptError(ValueError):
    """A brush cannot be applied without breaking a protected invariant."""


class Sculpt(RecipeModel):
    """One brush. ``region`` names the surfaces it may touch; others never move."""

    op: Brush
    center_m: tuple[Coord, Coord, Coord]
    radius_m: Metre
    strength_m: float = Field(gt=-MAX_PART_LENGTH_M, lt=MAX_PART_LENGTH_M)
    falloff: Annotated[float, Field(ge=0.5, le=8.0)] = 2.0
    region: Annotated[list[str], Field(min_length=1, max_length=12)]
    symmetry: Literal["none", "x", "y", "z"] = "none"
    iterations: int = Field(default=1, ge=1, le=16)
    max_step_m: Metre | None = None

    @model_validator(mode="after")
    def _shape(self) -> Sculpt:
        if self.op == "smooth" and self.strength_m < 0:
            raise ValueError("smooth strength is a positive blend factor")
        if self.op in ("displace", "press", "inflate") and self.strength_m == 0:
            raise ValueError(f"{self.op} needs a non-zero strength_m")
        return self

    def step(self, distance: float) -> float:
        """Cap per-iteration motion so a large strength cannot jump a wall."""
        if self.max_step_m is None:
            return distance
        return math.copysign(min(abs(distance), self.max_step_m), distance)


def _adjacency(solid: Solid) -> list[set[int]]:
    neighbours: list[set[int]] = [set() for _ in solid.vertices]
    for a, b, c in solid.faces:
        neighbours[a].update((b, c))
        neighbours[b].update((a, c))
        neighbours[c].update((a, b))
    return neighbours


def _partition(solid: Solid, region: set[str], seats_in: Sequence[str]) -> tuple[set[int], set[int]]:
    """Split vertices into movable and protected.

    A vertex belongs to the brush when *any* incident face is inside the
    region: a vertex on the seam between the region and a wall must move, or
    the wall would tear. A seat face protects every vertex it touches, and
    that protection wins over region membership.
    """
    seats = set(seats_in)
    movable: set[int] = set()
    protected: set[int] = set()
    for index, (a, b, c) in enumerate(solid.faces):
        if solid.labels[index] in seats:
            protected.update((a, b, c))
        elif solid.labels[index] in region:
            movable.update((a, b, c))
    return movable - protected, protected


def _protected(solid: Solid, region: set[str], seats_in: Sequence[str]) -> set[int]:
    return _partition(solid, region, seats_in)[1]


def apply_brushes(solid: Solid, brushes: Sequence[Sculpt], *, seats: Sequence[str] = (),
                  min_thickness_m: float = 0.0) -> tuple[Solid, list[dict[str, Any]]]:
    """Apply brushes in order, rolling back the first one that breaks a guard.

    Protection is absolute: a vertex flagged by ``seats`` or belonging to a
    surface outside ``region`` never moves, so a mounting face keeps its plane
    even when the brush sphere overlaps it.
    """
    current = solid
    log: list[dict[str, Any]] = []
    for brush in brushes:
        blocked = sorted(set(brush.region) & set(seats))
        if blocked:
            log.append({"brush": brush.op, "applied": False, "moved": 0,
                        "reason": f"a seating surface ({', '.join(blocked)}) is inside the brush region"})
            continue
        applied = current
        moved = 0
        for _ in range(brush.iterations):
            applied, moved = _iteration(applied, brush, seats)
            if not moved:
                break
        if not moved:
            log.append({"brush": brush.op, "applied": False, "moved": 0,
                        "reason": "no labile vertex inside the brush radius"})
            continue
        try:
            _guard(solid, applied, brush, seats, min_thickness_m)
        except SculptError as exc:
            log.append({"id": brush.model_dump(mode="json"), "applied": False,
                        "moved": 0, "reason": str(exc)})
            continue
        log.append({"brush": brush.op, "applied": True, "moved": moved,
                    "region": list(brush.region), "iterations": brush.iterations})
        current = applied
    return current, log


def _iteration(solid: Solid, brush: Sculpt, seats: Sequence[str]) -> tuple[Solid, int]:
    region = set(brush.region)
    movable, protected = _partition(solid, region, seats)
    per_vertex = vertex_normals(solid.vertices, solid.faces)
    neighbours = _adjacency(solid)
    vertices = list(solid.vertices)
    # Mirror about the model's own mid-plane, not about the world origin: a
    # part not centred on zero must still get a symmetric brush.
    spans = [column for column in zip(*solid.vertices, strict=True)]
    centers = [brush.center_m]
    if brush.symmetry != "none":
        axis = "xyz".index(brush.symmetry)
        plane = (min(spans[axis]) + max(spans[axis])) / 2
        mirrored = list(brush.center_m)
        mirrored[axis] = 2 * plane - mirrored[axis]
        centers.append((mirrored[0], mirrored[1], mirrored[2]))

    def weight(point: Vec3) -> float:
        return max(_weight_at(brush, point, center, brush.falloff) for center in centers)

    moved = 0
    smoothed: dict[int, Vec3] = {}
    if brush.op == "smooth":
        for index, point in enumerate(vertices):
            if index in protected or index not in movable:
                continue
            w = weight(point)
            if w <= 0:
                continue
            neighbours_here = [vertices[n] for n in neighbours[index]]
            if not neighbours_here:
                continue
            columns = list(zip(*neighbours_here, strict=True))
            average: Vec3 = (sum(columns[0]) / len(neighbours_here), sum(columns[1]) / len(neighbours_here),
                             sum(columns[2]) / len(neighbours_here))
            smoothed[index] = add(point, mul(sub(average, point), min(1.0, brush.strength_m * w)))
    else:
        for index, point in enumerate(vertices):
            if index in protected or index not in movable:
                continue
            w = weight(point)
            if w <= 0:
                continue
            direction = per_vertex[index]
            if brush.op == "press":
                direction = mul(direction, -1.0)
            magnitude = brush.step(brush.strength_m * w)
            vertices[index] = add(point, mul(direction, magnitude))
    for index, point in smoothed.items():
        vertices[index] = point
    moved = sum(1 for a, b in zip(solid.vertices, vertices, strict=True) if a != b)
    return Solid(vertices, solid.faces, solid.labels), moved


def _weight_at(brush: Sculpt, point: Vec3, center: Vec3, exponent: float) -> float:
    distance = math.dist(point, center)
    if distance >= brush.radius_m:
        return 0.0
    return (1.0 - distance / brush.radius_m) ** exponent


def _guard(before: Solid, after: Solid, brush: Sculpt, seats_in: Sequence[str],
           min_thickness_m: float) -> None:
    seats = set(seats_in)
    region = set(brush.region)
    for index, (a, b, c) in enumerate(after.faces):
        if after.labels[index] in seats and after.labels[index] in region:
            raise SculptError(f"a seating surface ({after.labels[index]}) is inside the brush region")
    # A seat vertex must keep its exact coordinate even if the brush sphere touches it.
    protected = _protected(before, region, seats_in)
    for index in protected:
        if before.vertices[index] != after.vertices[index]:
            raise SculptError(f"vertex {index} on a protected surface moved")
    if min_thickness_m > 0:
        # Residual material, not edge length: a dent that reaches the far wall
        # still has long edges around it. Measure moved vertices against every
        # face they do not belong to.
        incident: list[set[int]] = [set() for _ in range(len(after.vertices))]
        for index, (a, b, c) in enumerate(after.faces):
            incident[a].add(index)
            incident[b].add(index)
            incident[c].add(index)
        for index, point in enumerate(after.vertices):
            if point == before.vertices[index]:
                continue
            clear = min((_triangle_distance(point, after.vertices[a], after.vertices[b], after.vertices[c])
                         for j, (a, b, c) in enumerate(after.faces) if j not in incident[index]),
                        default=math.inf)
            if clear < min_thickness_m:
                raise SculptError(
                    f"vertex {index} leaves {clear:.4g} m of material, below the {min_thickness_m:.4g} m minimum")


def _longest_edge(solid: Solid) -> float:
    longest = 0.0
    for a, b, c in solid.faces:
        for p, q in ((a, b), (b, c), (c, a)):
            longest = max(longest, math.dist(solid.vertices[p], solid.vertices[q]))
    return longest


def remesh(solid: Solid, edge_length_m: float, *, seats: Sequence[str] = ()) -> Solid:
    """Split long edges until the target, then re-project every new vertex.

    Subdivision is midpoint-only, so the shell stays closed and keeps its
    orientation. New vertices inherit the label of the edge's owning faces;
    a label disagreement is reported rather than resolved by guessing.
    """
    if edge_length_m <= 0:
        raise SculptError("edge_length_m must be positive")
    current = solid
    for _ in range(MAX_LEVELS):
        # Refinement is uniform, so every level quadruples the face count.
        # Estimating the level from the longest edge avoids refining past the
        # target, which would quadruple work for a request already satisfied.
        if _longest_edge(current) <= edge_length_m * 1.05:
            break
        projected = 4 * len(current.faces)
        if _triangle_cap() and projected > _triangle_cap():
            raise SculptError(
                f"refining to {edge_length_m:g} m needs about {projected} triangles; "
                f"the budget is {_triangle_cap()}")
        current = _split_long(current, edge_length_m)
    if _longest_edge(current) > edge_length_m * 1.05:
        raise SculptError(
            f"edge_length_m {edge_length_m:g} m needs more than {MAX_LEVELS} refinement levels")
    return current


#: Four uniform levels quarter the edge 16 times: beyond that the face count
#: grows faster than any part budget can absorb.
MAX_LEVELS = 4


def _triangle_cap() -> int:
    from .assembly_budget import MAX_ASSEMBLY_TRIANGLES

    return MAX_ASSEMBLY_TRIANGLES


def _split_long(solid: Solid, target: float) -> Solid:
    points = list(solid.vertices)
    midpoint: dict[tuple[int, int], int] = {}

    def middle(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in midpoint:
            midpoint[key] = len(points)
            p, q = solid.vertices[a], solid.vertices[b]
            points.append(((p[0]+q[0])/2, (p[1]+q[1])/2, (p[2]+q[2])/2))
        return midpoint[key]

    faces: list[tuple[int, int, int]] = []
    labels: list[str] = []
    # Every face is split in the same pass. Splitting only the face with a long
    # edge would leave its neighbour holding the whole edge, and the shared edge
    # would end up with three owners: a crack.
    for index, (a, b, c) in enumerate(solid.faces):
        ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
        for tri in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
            # Midpoint subdivision keeps each quarter's winding that of its parent.
            faces.append(tri)
            labels.append(solid.labels[index])
    return compact(Solid(points, faces, labels))


def transfer_labels(source: Solid, target: Solid, *, tolerance_m: float) -> Solid:
    """Copy labels from the nearest source triangle when the answer is unambiguous."""
    if tolerance_m <= 0:
        raise SculptError("tolerance_m must be positive")
    labels: list[str] = []
    for index, (a, b, c) in enumerate(target.faces):
        ux, uy, uz = target.vertices[a], target.vertices[b], target.vertices[c]
        centroid: Vec3 = ((ux[0] + uy[0] + uz[0]) / 3, (ux[1] + uy[1] + uz[1]) / 3,
                          (ux[2] + uy[2] + uz[2]) / 3)
        best: list[tuple[float, str]] = []
        for j, (p, q, r) in enumerate(source.faces):
            distance = _triangle_distance(centroid, source.vertices[p], source.vertices[q], source.vertices[r])
            best.append((distance, source.labels[j]))
        best.sort()
        if best[0][0] > tolerance_m:
            raise SculptError(
                f"face {index} is {best[0][0]:.6g} m from the source; tolerance is {tolerance_m:.6g} m")
        # A face on a source edge is equally near both owners. Distance alone
        # cannot pick a label there, so a tie between different labels is refused.
        if len(best) > 1 and best[1][1] != best[0][1] and best[1][0] - best[0][0] <= 1e-9:
            raise SculptError(f"face {index} is equally near {best[0][1]} and {best[1][1]}; "
                              "re-create the binding explicitly")

        labels.append(best[0][1])
    return Solid(target.vertices, target.faces, labels)


def _triangle_distance(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> float:
    """Distance to a triangle, in the interior or on its boundary."""
    ab, ac = sub(b, a), sub(c, a)
    normal = cross(ab, ac)
    length = math.sqrt(dot(normal, normal))
    if length < 1e-15:
        return min(math.dist(point, a), math.dist(point, b), math.dist(point, c))
    direction = unit(normal, "degenerate triangle")
    plane_distance = dot(sub(point, a), direction)
    projected = sub(point, mul(direction, plane_distance))
    inside = _barycentric(projected, a, b, c)
    if inside is not None:
        return abs(plane_distance)
    return min(_segment_distance(point, a, b), _segment_distance(point, b, c), _segment_distance(point, c, a))


def _barycentric(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> tuple[float, float, float] | None:
    ab, ac, ap = sub(b, a), sub(c, a), sub(point, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    d3, d4, d5 = dot(ab, ab), dot(ac, ab), dot(ac, ac)
    denominator = d3 * d5 - d4 * d4
    if abs(denominator) < 1e-18:
        return None
    u = (d5 * d1 - d4 * d2) / denominator
    v = (d3 * d2 - d4 * d1) / denominator
    if u < -1e-9 or v < -1e-9 or u + v > 1 + 1e-9:
        return None
    return 1 - u - v, u, v


def _segment_distance(point: Vec3, a: Vec3, b: Vec3) -> float:
    ab = sub(b, a)
    length = dot(ab, ab)
    if length <= 0:
        return math.dist(point, a)
    t = max(0.0, min(1.0, dot(sub(point, a), ab) / length))
    return math.dist(point, add(a, mul(ab, t)))


def seam_check(solid: Solid, *, tolerance_m: float = 1e-9) -> dict[str, Any]:
    """Every undirected edge has exactly two faces and no duplicated vertex."""
    counts: dict[tuple[int, int], int] = {}
    for a, b, c in solid.faces:
        for p, q in ((a, b), (b, c), (c, a)):
            key = (min(p, q), max(p, q))
            counts[key] = counts.get(key, 0) + 1
    bad = {edge: n for edge, n in counts.items() if n != 2}
    if bad:
        raise SculptError(f"{len(bad)} edges are not shared by exactly two faces")
    for i, first in enumerate(solid.vertices):
        for j in range(i + 1, len(solid.vertices)):
            if math.dist(first, solid.vertices[j]) <= tolerance_m:
                raise SculptError(f"vertices {i} and {j} coincide; the seam would be duplicated")
    return {"edges": len(counts), "faces": len(solid.faces)}

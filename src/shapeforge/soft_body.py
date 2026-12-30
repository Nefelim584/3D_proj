"""F20: cloth drape and soft cushions, measured rather than assumed.

Simulation runs in Blender and is never trusted on its own. This module owns
the part that can be decided without a viewport: the parameter contract, the
seam/participation grid, collider preparation from accepted meshes, and the
acceptance rules that decide whether a simulated frame may be published.

Nothing here fabricates motion. Every verdict is computed from measured vertex
positions, and a run that cannot be shown to have converged is reported as such
instead of being promoted to success.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .assembly_limits import MAX_PART_LENGTH_M
from .face_mesh import Solid
from .geometry import Vec3
from .path3d import add, cross, dot, mul, sub
from .recipe_types import RecipeModel

#: Solver identity is stored with the snapshot: a different solver invalidates it.
SOLVER_VERSION = "blender-cloth/1"
#: A simulation may not run longer than this, regardless of the request.
MAX_FRAMES = 240
MAX_SUBSTEPS = 20
#: Hard ceiling on simulated vertices; a render mesh is separate and denser.
MAX_SIM_VERTICES = 40_000
#: A render sheet is denser but still bounded: it is exported, not just viewed.
MAX_RENDER_VERTICES = 250_000


class SoftError(ValueError):
    """A soft-body request or its result cannot be trusted as written."""


Metre = Annotated[float, Field(gt=0, le=MAX_PART_LENGTH_M)]
Finite = Annotated[float, Field(ge=0, le=1e6)]


class Physics(RecipeModel):
    """Solver inputs in SI units, with the ranges the solver was tested on."""

    mass_kg_m2: Annotated[float, Field(gt=0, le=100)] = 0.2
    tension: Annotated[float, Field(gt=0, le=1e5)] = 15.0
    bending: Annotated[float, Field(ge=0, le=1e4)] = 0.5
    friction: Annotated[float, Field(ge=0, le=100)] = 5.0
    damping: Annotated[float, Field(ge=0, le=100)] = 0.5
    pressure: Annotated[float, Field(ge=-1e4, le=1e4)] = 0.0
    substeps: Annotated[int, Field(ge=1, le=MAX_SUBSTEPS)] = 5
    frames: Annotated[int, Field(ge=1, le=MAX_FRAMES)] = 60
    gravity_m_s2: Annotated[float, Field(ge=0, le=30)] = 9.81

    @model_validator(mode="after")
    def _shape(self) -> Physics:
        # Each factor is already bounded by its field, so the product is bounded
        # too. A joint ceiling would be the only place a long run could hide.
        if self.frames > MAX_FRAMES or self.substeps > MAX_SUBSTEPS:
            raise ValueError("simulation exceeds the frame or substep budget")
        return self


class Attachment(RecipeModel):
    """Pinned vertices. ``region`` names the surface the pins belong to."""

    region: Annotated[list[str], Field(min_length=1, max_length=8)]
    vertex_range: Annotated[list[int], Field(min_length=2, max_length=2)]
    pin: bool = True

    @model_validator(mode="after")
    def _order(self) -> Attachment:
        low, high = self.vertex_range
        if not 0 <= low < high:
            raise ValueError("vertex_range must be [low, high) with low < high")
        return self


class SoftSpec(RecipeModel):
    """One soft part. ``kind`` selects the topology, never both at once."""

    kind: Literal["drape", "cushion"]
    bounds_m: Annotated[list[Metre], Field(min_length=3, max_length=3)]
    thickness_m: Metre = 0.002
    sim_edge_m: Metre
    fold_frequency_m: Metre | None = None
    weave_deg: Annotated[float, Field(ge=-90, le=90)] = 0.0
    seam_margin_m: Finite = 0.0
    physics: Physics = Field(default_factory=Physics)
    attachments: Annotated[list[Attachment], Field(max_length=8)] = Field(default_factory=list)
    colliders: Annotated[list[str], Field(max_length=8)] = Field(default_factory=list)
    shrink_m: Finite = 0.0

    @model_validator(mode="after")
    def _shape(self) -> SoftSpec:
        if self.kind == "cushion" and self.physics.pressure == 0:
            raise ValueError("a cushion needs internal pressure to hold its volume")
        if self.kind == "drape" and self.physics.pressure != 0:
            raise ValueError("an open cloth cannot be sealed by internal pressure")
        if self.fold_frequency_m is not None and self.sim_edge_m > self.fold_frequency_m / 3:
            raise ValueError("sim_edge_m is too coarse for the requested fold frequency")
        if self.seam_margin_m >= min(self.bounds_m) / 2:
            raise ValueError("seam_margin_m leaves no panel")
        return self

    def sim_mesh_size(self) -> tuple[int, int, int]:
        """Cells per axis, derived from the physical size and the fold scale."""
        return tuple(max(1, math.ceil(length / self.sim_edge_m)) for length in self.bounds_m)  # type: ignore[return-value]

    def sim_vertices(self) -> int:
        x, y, z = self.sim_mesh_size()
        if self.kind == "drape":
            # A single open sheet: no top and bottom shell.
            return (x + 1) * (y + 1)
        return 2 * (x + 1) * (y + 1) + 2 * (x + 1) * (z + 1) + 2 * (y + 1) * (z + 1)

    def check_budget(self) -> dict[str, Any]:
        vertices = self.sim_vertices()
        if vertices > MAX_SIM_VERTICES:
            raise SoftError(
                f"simulation needs {vertices} vertices at {self.sim_edge_m:g} m; limit is {MAX_SIM_VERTICES}")
        return {"vertices": vertices, "cells": self.sim_mesh_size(), "sim_edge_m": self.sim_edge_m,
                "substeps": self.physics.substeps, "frames": self.physics.frames,
                "estimated_solver_steps": self.physics.substeps * self.physics.frames}


class Collider(RecipeModel):
    """An accepted solid used as an obstacle, with the exact mesh, not its box."""

    part: str
    vertices_m: Annotated[list[tuple[float, float, float]], Field(min_length=4)]
    faces: Annotated[list[tuple[int, int, int]], Field(min_length=4)]
    thickness_m: Metre
    clearance_m: Finite = 0.0


def prepare_colliders(parts: Mapping[str, dict[str, Any]], names: Iterable[str], *,
                      thickness_m: float) -> list[Collider]:
    """Turn accepted part meshes into obstacles.

    A temporary bounding box is never substituted for a real mesh: a soft body
    draped over a box would look plausible and be wrong. Missing geometry is an
    error, not a fallback.
    """
    colliders: list[Collider] = []
    for name in names:
        mesh = parts.get(name)
        if mesh is None:
            raise SoftError(f"collider {name!r} has no accepted geometry")
        faces = mesh.get("faces")
        vertices = mesh.get("vertices_m")
        if not faces or not vertices:
            raise SoftError(f"collider {name!r} has no mesh")
        colliders.append(Collider(part=name, vertices_m=list(vertices), faces=list(faces),
                                  thickness_m=thickness_m))
    if not colliders:
        return []
    # Initial interpenetration is a request error: cloth inside a solid cannot
    # escape it and would simulate as an explosion or a jam.
    for i, first in enumerate(colliders):
        for second in colliders[i + 1:]:
            if _boxes_overlap(_bounds(first.vertices_m), _bounds(second.vertices_m)):
                raise SoftError(f"colliders {first.part!r} and {second.part!r} overlap before simulation")
    return colliders


def _bounds(points: Sequence[Vec3]) -> tuple[Vec3, Vec3]:
    return ((min(p[0] for p in points), min(p[1] for p in points), min(p[2] for p in points)),
            (max(p[0] for p in points), max(p[1] for p in points), max(p[2] for p in points)))


def _boxes_overlap(first: tuple[Vec3, Vec3], second: tuple[Vec3, Vec3]) -> bool:
    return all(first[0][k] < second[1][k] and second[0][k] < first[1][k] for k in range(3))


def normals(solid: Solid) -> list[Vec3]:
    """Outward vertex normals, so a collider with inverted winding is refused."""
    if not solid.faces:
        raise SoftError("collider has no faces")
    volume = sum(dot(solid.vertices[a], cross(solid.vertices[b], solid.vertices[c]))
                 for a, b, c in solid.faces)
    if volume <= 0:
        raise SoftError("collider normals point inward: flip the winding before simulating")
    total: list[list[float]] = [[0.0, 0.0, 0.0] for _ in solid.vertices]
    for a, b, c in solid.faces:
        normal = cross(sub(solid.vertices[b], solid.vertices[a]), sub(solid.vertices[c], solid.vertices[a]))
        for index in (a, b, c):
            total[index][0] += normal[0]
            total[index][1] += normal[1]
            total[index][2] += normal[2]
    result: list[Vec3] = []
    for x, y, z in total:
        length = math.sqrt(x*x + y*y + z*z)
        result.append((x/length, y/length, z/length) if length > 1e-12 else (0.0, 0.0, 1.0))
    return result


@dataclass(frozen=True, slots=True)
class Frame:
    """One simulated frame, in metres, after the solver ran."""

    index: int
    vertices: tuple[Vec3, ...]


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The accepted deformation plus the settings that produced it.

    A snapshot is what an offline build replays. Re-running the solver only
    happens when the cloth, a collider or a pinned region actually changed.
    """

    kind: Literal["drape", "cushion"]
    solver: str
    settings: dict[str, Any]
    vertices: tuple[Vec3, ...]
    frame: int
    converged: bool
    collider_hashes: dict[str, str]

    def covers(self, collider_hashes: Mapping[str, str], settings: Mapping[str, Any]) -> bool:
        """True when replay is valid: same solver, same colliders, same solver inputs.

        Appearance keys (colour, roughness, relief) are deliberately ignored: a
        material edit must not re-run the solver, while moving a collider must.
        """
        if self.solver != SOLVER_VERSION or dict(self.collider_hashes) != dict(collider_hashes):
            return False
        return _canonical(_solver_inputs(self.settings)) == _canonical(_solver_inputs(dict(settings)))


#: Keys that change what the solver computes. Everything else is presentation.
_SOLVER_KEYS = frozenset({
    "kind", "bounds_m", "thickness_m", "sim_edge_m", "fold_frequency_m", "weave_deg",
    "seam_margin_m", "shrink_m", "attachments", "physics", "mass_kg_m2", "tension",
    "bending", "friction", "damping", "pressure", "substeps", "frames", "gravity_m_s2",
    "seed",
})


def _solver_inputs(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Only the values that determine the simulated result."""
    return {key: settings[key] for key in sorted(_SOLVER_KEYS) if key in settings}


def _canonical(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def displacement_tolerance(spec: SoftSpec) -> float:
    """How still a frame must be to count as settled: a fraction of the mesh cell."""
    return max(spec.sim_edge_m * 0.01, 1e-5)


def convergence(frames: Sequence[Frame], spec: SoftSpec, *, window: int = 5) -> dict[str, Any]:
    """Settled means the last ``window`` frames barely move.

    Reaching the last frame proves nothing: an exploding mesh also finishes.
    """
    if len(frames) < 2:
        raise SoftError("at least two frames are needed to judge convergence")
    if not 2 <= window <= len(frames):
        raise SoftError(f"window must be in [2, {len(frames)}]")
    tolerance = displacement_tolerance(spec)
    tail = frames[-window:]
    moves = [max(math.dist(a, b) for a, b in zip(tail[i].vertices, tail[i+1].vertices, strict=True))
             for i in range(len(tail) - 1)]
    settled = bool(moves) and all(move <= tolerance for move in moves)
    return {"settled": settled, "tolerance_m": tolerance, "last_moves_m": moves,
            "window": window, "frames": len(frames)}


def grid_edges(spec: SoftSpec) -> list[tuple[int, int]]:
    """Edges of the simulation lattice, in the order the solver's vertices use.

    A drape is one (x, y) sheet with row-major vertices. A cushion is a closed
    shell over that sheet plus a mirrored copy, so the two layers share the
    same lattice and are joined around the rim.
    """
    x, y, _ = spec.sim_mesh_size()
    sheet = x + 1

    def index(i: int, j: int) -> int:
        return j * sheet + i

    edges: list[tuple[int, int]] = []
    for j in range(y + 1):
        for i in range(x + 1):
            if i < x:
                edges.append((index(i, j), index(i + 1, j)))
            if j < y:
                edges.append((index(i, j), index(i, j + 1)))
    return edges


def stretch(frames: Sequence[Frame], spec: SoftSpec) -> float:
    """Largest edge extension relative to the rest length of the first frame."""
    if not frames:
        raise SoftError("no frames")
    rest = frames[0].vertices
    if len(rest) < 2:
        return 1.0
    edges = grid_edges(spec)
    if edges and edges[-1][1] >= len(rest):
        raise SoftError(
            f"frames have {len(rest)} vertices but the {spec.sim_edge_m:g} m lattice needs "
            f"{edges[-1][1] + 1}")
    if not edges:
        return 1.0
    worst = 0.0
    for frame in frames[1:]:
        for a, b in edges:
            before = math.dist(rest[a], rest[b])
            if before <= 0:
                continue
            worst = max(worst, math.dist(frame.vertices[a], frame.vertices[b]) / before)
    return worst


def soft_triangles(spec: SoftSpec) -> list[tuple[int, int, int]]:
    """The simulation lattice split into triangles, matching ``grid_edges`` order.

    Vertices inside a collider can all be outside while a thin support passes
    straight through a face between them, so contact is decided on triangles
    and edges, not on vertex containment alone.
    """
    x, y, _ = spec.sim_mesh_size()
    sheet = x + 1

    def index(i: int, j: int) -> int:
        return j * sheet + i

    faces: list[tuple[int, int, int]] = []
    for j in range(y):
        for i in range(x):
            faces.append((index(i, j), index(i + 1, j), index(i + 1, j + 1)))
            faces.append((index(i, j), index(i + 1, j + 1), index(i, j + 1)))
    return faces


#: A single cell may not hold more triangles than this; beyond it the grid is
#: degenerate and an explicit cap is reported instead of a silent hang.
MAX_CELL_MEMBERS = 256
#: Total candidate pairs one frame may examine.
MAX_CANDIDATE_PAIRS = 4_000_000


class _Grid:
    """Uniform spatial hash over 3D triangle bounds.

    Candidate pairs come from cells a triangle actually covers, so the work
    scales with the surface, not with the square of the face count. A dense or
    pathological layout is refused explicitly rather than looping for minutes.
    """

    def __init__(self, cell: float) -> None:
        self.cell = max(cell, 1e-6)
        self.cells: dict[tuple[int, int, int], list[int]] = {}
        self.bounds: list[tuple[Vec3, Vec3]] = []
        self.bounds_low: Vec3 = (math.inf, math.inf, math.inf)
        self.bounds_high: Vec3 = (-math.inf, -math.inf, -math.inf)

    def _keys(self, low: Vec3, high: Vec3) -> Iterable[tuple[int, int, int]]:
        lo = tuple(math.floor(low[i] / self.cell) for i in range(3))
        hi = tuple(math.floor(high[i] / self.cell) for i in range(3))
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    yield (i, j, k)

    def add(self, index: int, low: Vec3, high: Vec3) -> None:
        self.bounds.append((low, high))
        self.bounds_low = (min(self.bounds_low[0], low[0]), min(self.bounds_low[1], low[1]),
                           min(self.bounds_low[2], low[2]))
        self.bounds_high = (max(self.bounds_high[0], high[0]), max(self.bounds_high[1], high[1]),
                            max(self.bounds_high[2], high[2]))
        for key in self._keys(low, high):
            bucket = self.cells.setdefault(key, [])
            bucket.append(index)
            if len(bucket) > MAX_CELL_MEMBERS:
                raise SoftError(
                    f"contact search is degenerate: one {self.cell:g} m cell holds more than "
                    f"{MAX_CELL_MEMBERS} triangles")

    #: Pairs actually examined by the last ``pairs()`` walk.
    examined = 0

    def pairs(self) -> Iterable[tuple[int, int]]:
        seen: set[tuple[int, int]] = set()
        budget = MAX_CANDIDATE_PAIRS
        self.examined = 0
        for bucket in self.cells.values():
            for a_pos in range(len(bucket)):
                a = bucket[a_pos]
                for b in bucket[a_pos + 1:]:
                    key = (a, b) if a < b else (b, a)
                    if key in seen:
                        continue
                    seen.add(key)
                    self.examined += 1
                    budget -= 1
                    if budget < 0:
                        raise SoftError(
                            f"contact search exceeds {MAX_CANDIDATE_PAIRS} candidate pairs; "
                            "refine sim_edge_m or split the part")
                    yield key


def _overlap(a: tuple[Vec3, Vec3], b: tuple[Vec3, Vec3], *, guard: float = 0.0) -> bool:
    return all(a[0][i] - guard <= b[1][i] and b[0][i] - guard <= a[1][i] for i in range(3))


def self_intersections(frames: Sequence[Frame], spec: SoftSpec, *,
                       clearance_m: float) -> dict[str, Any] | None:
    """Two non-adjacent cloth triangles must not cross in any frame.

    Neighbours share an edge by construction, so they are skipped: only a fold
    that passes through the sheet is a defect. Candidates come from a spatial
    hash, so the cost follows the surface area rather than the face count
    squared; a pathological layout is reported instead of looping.
    """
    faces = soft_triangles(spec)
    tolerance = max(clearance_m, 1e-9)
    required = max((index for face in faces for index in face), default=0) + 1
    for frame in frames:
        vertices = frame.vertices
        if len(vertices) < required:
            raise SoftError(f"frames have {len(vertices)} vertices; the lattice needs {required}")
        index = _Grid(spec.sim_edge_m)
        bounds = [_tri_bounds(*(vertices[k] for k in face)) for face in faces]
        for position, (low, high) in enumerate(bounds):
            index.add(position, low, high)
        for first, second in index.pairs():
            a_face, b_face = faces[first], faces[second]
            if set(a_face) & set(b_face):
                continue
            if not _overlap(bounds[first], bounds[second], guard=tolerance):
                continue
            a, b, c = (vertices[k] for k in a_face)
            p, q, r = (vertices[k] for k in b_face)
            for u, v in ((a, b), (b, c), (c, a)):
                if _segment_hits_triangle(u, v, p, q, r, tolerance=tolerance):
                    return {"frame": frame.index, "first": first, "second": second}
            for u, v in ((p, q), (q, r), (r, p)):
                if _segment_hits_triangle(u, v, a, b, c, tolerance=tolerance):
                    return {"frame": frame.index, "first": first, "second": second}
    return None


def candidate_pairs(frames: Sequence[Frame], spec: SoftSpec) -> int:
    """How many triangle pairs the index proposes for a flat frame.

    Exposed so the scaling property is asserted by counting work rather than by
    timing it: a wall-clock threshold fails whenever the machine is busy.
    """
    faces = soft_triangles(spec)
    if not frames:
        return 0
    vertices = frames[0].vertices
    index = _Grid(spec.sim_edge_m)
    for position, face in enumerate(faces):
        index.add(position, *_tri_bounds(*(vertices[k] for k in face)))
    return sum(1 for _ in index.pairs())


def penetration(frames: Sequence[Frame], colliders: Sequence[Collider], *,
                clearance_m: float, spec: SoftSpec | None = None) -> dict[str, Any] | None:
    """Find the first frame where the cloth crosses a collider.

    Two independent tests run per frame. A vertex inside the solid is the
    obvious case. A triangle that a collider edge passes through is the subtle
    one: every vertex can be outside while the support pokes through the cloth,
    and that frame must not be accepted as resting contact.
    """
    if not colliders:
        return None
    faces = soft_triangles(spec) if spec is not None else []
    indexes = {}
    for collider in colliders:
        # Cells sized to the collider's own triangles: a clearance-scaled cell
        # makes every face cover hundreds of cells and dominates the cost.
        index = _Grid(max(_median_span(collider.vertices_m, collider.faces), clearance_m * 4, 1e-4))
        for position, face in enumerate(collider.faces):
            low, high = _tri_bounds(*(collider.vertices_m[i] for i in face))
            index.add(position, low, high)
        indexes[collider.part] = index
    for frame in frames:
        for collider in colliders:
            inside = [i for i, point in enumerate(frame.vertices)
                      if _inside(point, collider.vertices_m, collider.faces, clearance_m,
                                 index=indexes[collider.part])]
            if inside:
                return {"frame": frame.index, "collider": collider.part,
                        "kind": "vertex_inside", "vertices": len(inside), "first": inside[0]}
            if faces:
                pierced = _pierced_triangle(frame.vertices, faces, collider, clearance_m)
                if pierced is not None:
                    return {"frame": frame.index, "collider": collider.part,
                            "kind": "triangle_crossed", "triangle": pierced, "vertices": 0,
                            "first": faces[pierced][0]}
    return None


def _tri_bounds(first: Vec3, second: Vec3, third: Vec3) -> tuple[Vec3, Vec3]:
    return ((min(first[0], second[0], third[0]), min(first[1], second[1], third[1]),
             min(first[2], second[2], third[2])),
            (max(first[0], second[0], third[0]), max(first[1], second[1], third[1]),
             max(first[2], second[2], third[2])))


def _segment_hits_triangle(a: Vec3, b: Vec3, p: Vec3, q: Vec3, r: Vec3, *, tolerance: float) -> bool:
    """Moller-Trumbore on a segment, with a small tolerance so contact is not a hit."""
    direction = sub(b, a)
    edge1, edge2 = sub(q, p), sub(r, p)
    h = cross(direction, edge2)
    det = dot(edge1, h)
    if abs(det) < 1e-14:
        return False
    inverse = 1.0 / det
    s = sub(a, p)
    u = inverse * dot(s, h)
    if not -tolerance <= u <= 1 + tolerance:
        return False
    qv = cross(s, edge1)
    v = inverse * dot(direction, qv)
    if v < -tolerance or u + v > 1 + tolerance:
        return False
    t = inverse * dot(edge2, qv)
    # Reject endpoint contact: touching is allowed, passing through is not.
    return tolerance < t < 1 - tolerance


def _pierced_triangle(vertices: Sequence[Vec3], faces: Sequence[Sequence[int]],
                      collider: Collider, clearance: float) -> int | None:
    """The first cloth triangle that a collider edge passes through.

    Both sides are indexed: each cloth triangle is compared only with collider
    faces whose bounds share a cell, so a small support cannot force a scan of
    every collider face for every cloth face.
    """
    tolerance = max(clearance, 1e-9)
    points = collider.vertices_m
    # The cloth sets the cell: a coarse collider would otherwise put every cloth
    # triangle into one cell. A collider triangle still spans several cells, and
    # the bounds check before exact maths keeps that cheap.
    cloth_span = _median_span(vertices, faces) or 0.0
    cell = max(min(_median_span(points, collider.faces) or cloth_span, cloth_span) if cloth_span else 0.0,
               tolerance * 4, 1e-4)
    collider_faces = collider.faces
    index = _Grid(cell)
    c_bounds = [_tri_bounds(*(points[i] for i in tri)) for tri in collider_faces]
    for position, (low, high) in enumerate(c_bounds):
        index.add(position, low, high)

    cloth = _Grid(cell)
    mesh_bounds = [_tri_bounds(*(vertices[i] for i in face)) for face in faces]
    for position, (low, high) in enumerate(mesh_bounds):
        cloth.add(position, low, high)

    # Each cloth triangle is compared only with collider faces sharing a cell.
    # Walking every cell of both grids was quadratic in the cell count.
    victims: set[tuple[int, int]] = set()
    for position, (low, high) in enumerate(mesh_bounds):
        for key in cloth._keys(low, high):
            for collider_index in index.cells.get(key, ()):
                victims.add((position, collider_index))
    if len(victims) > MAX_CANDIDATE_PAIRS:
        raise SoftError(f"contact search exceeds {MAX_CANDIDATE_PAIRS} candidate pairs")
    for face_index, collider_index in sorted(victims):
        a, b, c = (vertices[i] for i in faces[face_index])
        p, q, r = (points[i] for i in collider_faces[collider_index])
        if not _overlap(mesh_bounds[face_index], c_bounds[collider_index], guard=tolerance):
            continue
        for first, second in ((p, q), (q, r), (r, p)):
            if _segment_hits_triangle(first, second, a, b, c, tolerance=tolerance):
                return face_index
        for first, second in ((a, b), (b, c), (c, a)):
            if _segment_hits_triangle(first, second, p, q, r, tolerance=tolerance):
                return face_index
    return None


def _median_span(vertices: Sequence[Vec3], faces: Sequence[Sequence[int]]) -> float:
    """Typical triangle size: the natural cell size for a spatial hash."""
    if not faces:
        return 0.0
    spans = sorted(max(math.dist(vertices[i], vertices[j]) for i in face for j in face if i < j)
                   for face in faces)
    return spans[len(spans) // 2]


def _cell_of(bounds: tuple[Vec3, Vec3], cell: float) -> tuple[int, int, int]:
    low = bounds[0]
    return (math.floor(low[0] / cell), math.floor(low[1] / cell), math.floor(low[2] / cell))


def _inside(point: Vec3, vertices: Sequence[Vec3], faces: Sequence[Sequence[int]],
            clearance: float, *, index: _Grid | None = None) -> bool:
    """Ray parity along three directions; two must agree to call it inside.

    Ray casting needs every face along the ray, so the index cannot shorten the
    ray itself. It does prune the cheap case: a point far outside the collider's
    bounds is rejected before any intersection maths.
    """
    if index is not None and not _overlap((point, point),
                                          (index.bounds_low, index.bounds_high), guard=clearance):
        return False
    directions: tuple[Vec3, ...] = ((0.41, 0.33, 0.85), (0.13, 0.91, 0.39), (0.73, 0.21, 0.65))
    votes = 0
    for direction in directions:
        crossings = 0
        for face in faces:
            if _hits(point, vertices, face, direction, clearance):
                crossings += 1
        votes += crossings % 2
    return votes >= 2


def _hits(origin: Vec3, vertices: Sequence[Vec3], face: Sequence[int], direction: Vec3,
          clearance: float) -> bool:
    a, b, c = (vertices[i] for i in face)
    edge1, edge2 = sub(b, a), sub(c, a)
    h = cross(direction, edge2)
    det = dot(edge1, h)
    if abs(det) < 1e-14:
        return False
    inverse = 1.0 / det
    s = sub(origin, a)
    u = inverse * dot(s, h)
    if not 0.0 <= u <= 1.0:
        return False
    q = cross(s, edge1)
    v = inverse * dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return False
    distance = inverse * dot(edge2, q)
    return distance > max(clearance, 1e-12)


def volume(frames: Sequence[Frame], faces: Sequence[Sequence[int]]) -> dict[str, float]:
    """Enclosed volume of the first and last frame; a cushion must keep it."""
    if not frames:
        raise SoftError("no frames")

    def measure(frame: Frame) -> float:
        return abs(sum(dot(frame.vertices[a], cross(frame.vertices[b], frame.vertices[c])) / 6
                       for a, b, c in faces))

    first, last = measure(frames[0]), measure(frames[-1])
    return {"first_m3": first, "last_m3": last,
            "retained": last / first if first > 0 else 0.0}


def largest_sag(frames: Sequence[Frame], spec: SoftSpec, *, supported: Vec3) -> float:
    """How far the lowest point hangs below the support plane."""
    if not frames:
        raise SoftError("no frames")
    floor = min(point[2] for point in frames[-1].vertices)
    drop = supported[2] - floor
    limit = spec.bounds_m[2] * 0.5
    if drop > limit:
        raise SoftError(f"drape sags {drop:.4g} m below the support; the limit is {limit:.4g} m")
    return drop


def evaluate(frames: Sequence[Frame], spec: SoftSpec, colliders: Sequence[Collider], *,
             faces: Sequence[Sequence[int]] = (), supported: Vec3 = (0.0, 0.0, 0.0)) -> dict[str, Any]:
    """Accept or reject one simulation run, naming the first violated rule."""
    report = convergence(frames, spec)
    if hit := penetration(frames, colliders, clearance_m=spec.thickness_m / 2, spec=spec):
        if hit["kind"] == "triangle_crossed":
            raise SoftError(
                f"frame {hit['frame']}: {hit['collider']!r} passes through cloth triangle "
                f"{hit['triangle']}; all its vertices are outside, so vertex tests alone would accept it")
        raise SoftError(
            f"frame {hit['frame']}: {hit['vertices']} vertices pass through {hit['collider']!r}")

    crossed = self_intersections(frames, spec, clearance_m=spec.thickness_m / 2)
    if crossed is not None:
        raise SoftError(
            f"frame {crossed['frame']}: cloth intersects itself near triangles "
            f"{crossed['first']} and {crossed['second']}")
    worst = stretch(frames, spec)
    if worst > 1.5:
        raise SoftError(f"mesh is stretched to {worst:.3g}x its rest length; the limit is 1.5x")
    if not report["settled"]:
        raise SoftError(
            f"simulation has not settled: the last frames still move up to "
            f"{max(report['last_moves_m']):.4g} m, above {report['tolerance_m']:.4g} m")
    if spec.kind == "cushion":
        if not faces:
            raise SoftError("a cushion needs its shell faces to measure retained volume")
        measured = volume(frames, faces)
        report["volume_retained"] = measured["retained"]
        if measured["retained"] < 0.9:
            raise SoftError(f"cushion keeps {measured['retained']:.0%} of its volume; the minimum is 90%")
    else:
        report["sag_m"] = largest_sag(frames, spec, supported=supported)
    report.update({"stretch": worst, "solver": SOLVER_VERSION})
    return report


def collider_hashes(colliders: Sequence[Collider]) -> dict[str, str]:
    """A stable digest per collider: moving one is what invalidates a snapshot."""
    import hashlib

    hashes: dict[str, str] = {}
    for collider in colliders:
        digest = hashlib.sha256()
        for point in collider.vertices_m:
            digest.update(f"{point[0]:.9g},{point[1]:.9g},{point[2]:.9g};".encode())
        for face in collider.faces:
            digest.update(f"{face[0]},{face[1]},{face[2]};".encode())
        hashes[collider.part] = digest.hexdigest()
    return hashes


def snapshot(frames: Sequence[Frame], spec: SoftSpec, colliders: Sequence[Collider],
             settings: Mapping[str, Any], *, report: Mapping[str, Any] | None = None) -> Snapshot:
    """Freeze a frame only after it has been accepted.

    ``converged`` is a claim about the run, so it is never assumed. The
    acceptance report must be supplied and must agree with these frames: a
    snapshot cannot be produced from an unsettled or unmeasured simulation.
    """
    if not frames:
        raise SoftError("no frames to snapshot")
    measured = dict(report) if report is not None else evaluate(
        frames, spec, colliders, faces=_shell_faces(spec) if spec.kind == "cushion" else [])
    if measured.get("settled") is not True:
        raise SoftError("cannot snapshot a simulation that has not settled")
    if measured.get("solver") not in (None, SOLVER_VERSION):
        raise SoftError(f"report names solver {measured.get('solver')!r}, not {SOLVER_VERSION}")
    if measured.get("vertices") not in (None, len(frames[-1].vertices)):
        raise SoftError("report was produced for a different frame size")
    if measured.get("frames") not in (None, len(frames)):
        raise SoftError("report was produced for a different frame count")
    hashes = collider_hashes(colliders)
    return Snapshot(kind=spec.kind, solver=SOLVER_VERSION,
                    settings={**spec.model_dump(mode="json"), **dict(settings)},
                    vertices=tuple(frames[-1].vertices), frame=frames[-1].index,
                    converged=True, collider_hashes=hashes)


def needs_resimulation(previous: Snapshot | None, spec: SoftSpec,
                       colliders: Sequence[Collider], settings: Mapping[str, Any]) -> bool:
    """Appearance changes never re-simulate; geometry, cloth or pins always do."""
    if previous is None:
        return True
    current = {**spec.model_dump(mode="json"), **dict(settings)}
    return not previous.covers(collider_hashes(colliders), current)


def request_payload(spec: SoftSpec, colliders: Sequence[Collider]) -> dict[str, Any]:
    """The exact wire object the daemon validates: spec plus collider meshes."""
    return {"spec": {**spec.model_dump(mode="json"), "cells": list(spec.sim_mesh_size())},
            "colliders": [{"part": c.part, "vertices_m": [list(p) for p in c.vertices_m],
                           "faces": [list(f) for f in c.faces],
                           "thickness_m": c.thickness_m} for c in colliders],
            "friction": spec.physics.friction}


def frames_from_reply(reply: Mapping[str, Any], spec: SoftSpec) -> list[Frame]:
    """Rebuild typed frames from the daemon's measured positions."""
    raw = reply.get("frames")
    if not isinstance(raw, list) or len(raw) != spec.physics.frames:
        raise SoftError(f"daemon returned {len(raw or [])} frames, expected {spec.physics.frames}")
    frames: list[Frame] = []
    for index, positions in enumerate(raw):
        if not isinstance(positions, list) or len(positions) != spec.sim_vertices():
            raise SoftError(f"frame {index} has {len(positions or [])} vertices, "
                            f"expected {spec.sim_vertices()}")
        frames.append(Frame(index, tuple((float(p[0]), float(p[1]), float(p[2])) for p in positions)))
    return frames


async def run(spec: SoftSpec, colliders: Sequence[Collider], blender: str, *,
              settings: Mapping[str, Any] | None = None,
              previous: Snapshot | None = None,
              deadline: float | None = None) -> tuple[Snapshot | None, dict[str, Any]]:
    """Simulate only when the inputs changed, then accept or reject the result.

    A snapshot that already covers this collider set and these solver inputs is
    replayed as is: changing a colour must never re-run cloth. When the solver
    does run, its frames go through the same acceptance rules as the offline
    path, so a failed run never produces a snapshot.
    """
    settings = dict(settings or {})
    spec.check_budget()
    if previous is not None and not needs_resimulation(previous, spec, colliders, settings):
        return previous, {"reused": True, "frames": 0, "solver": previous.solver}
    from .export_contract import assert_snapshot_allows

    assert_snapshot_allows("soft_body_simulator")
    # A private Blender process: the shared daemon must stay free for health
    # checks, and a runaway bake must be killable.
    from .soft_worker import simulate_isolated

    reply = await asyncio.to_thread(simulate_isolated, blender, request_payload(spec, colliders),
                                    deadline=deadline)
    if not isinstance(reply, dict):
        raise SoftError("Blender returned no simulation result")
    frames = frames_from_reply(reply, spec)
    faces = _shell_faces(spec) if spec.kind == "cushion" else []
    report = evaluate(frames, spec, colliders, faces=faces)
    frozen = snapshot(frames, spec, colliders, settings, report=report)
    report.update({"reused": False, "frames": len(frames), "solver": frozen.solver,
                   "vertices": len(frames[-1].vertices)})
    return frozen, report


def _shell_faces(spec: SoftSpec) -> list[tuple[int, int, int]]:
    """The cushion shell is two sheets joined round the rim; volume needs it closed."""
    faces = soft_triangles(spec)
    x, y, _ = spec.sim_mesh_size()
    sheet = (x + 1) * (y + 1)
    top = [(a + sheet, b + sheet, c + sheet) for a, b, c in faces]
    # Walls along the rim close the shell so its volume can be measured.
    outer = (x + 1) * (y + 1)
    walls: list[tuple[int, int, int]] = []
    for i in range(x):
        for j in (0, y):
            lower = j * (x + 1) + i
            upper = lower + 1
            walls.append((lower, upper, upper + outer))
            walls.append((lower, upper + outer, lower + outer))
    for j in range(y):
        for i in (0, x):
            lower = j * (x + 1) + i
            upper = lower + (x + 1)
            walls.append((lower, upper, upper + outer))
            walls.append((lower, upper + outer, lower + outer))
    return [*faces, *[(a, c, b) for a, b, c in top], *walls]


# ─── Render mesh: denser surface, transferred deformation, real thickness ───


def render_cells(spec: SoftSpec, render_edge_m: float) -> tuple[int, int]:
    """Render lattice resolution. It must be a multiple of the simulation cells.

    A multiple keeps every simulation vertex on a render vertex, so the
    displacement interpolates between samples of the same function instead of
    between arbitrary points. That is what makes the transfer defensible.
    """
    if render_edge_m <= 0:
        raise SoftError("render_edge_m must be positive")
    if render_edge_m >= spec.sim_edge_m:
        raise SoftError(
            f"render_edge_m {render_edge_m:g} m is not finer than sim_edge_m {spec.sim_edge_m:g} m")
    sx, sy, _ = spec.sim_mesh_size()
    ratio = math.ceil(spec.sim_edge_m / render_edge_m)
    x, y = sx * ratio, sy * ratio
    vertices = (x + 1) * (y + 1)
    if vertices > MAX_RENDER_VERTICES:
        raise SoftError(f"render lattice needs {vertices} vertices; limit is {MAX_RENDER_VERTICES}")
    return x, y


def _bilinear(points: Sequence[Vec3], spec: SoftSpec, u: float, v: float) -> Vec3:
    """Interpolate one point of the sheet at ``(u, v)`` in [0, 1] from the sim grid."""
    sx, sy, _ = spec.sim_mesh_size()
    gx, gy = u * sx, v * sy
    i = min(int(gx), sx - 1)
    j = min(int(gy), sy - 1)
    fx, fy = gx - i, gy - j
    row = sx + 1
    p00 = points[j * row + i]
    p10 = points[j * row + i + 1]
    p01 = points[(j + 1) * row + i]
    p11 = points[(j + 1) * row + i + 1]
    def blend(a: float, b: float, c: float, d: float) -> float:
        return ((1 - fx) * (1 - fy) * a + fx * (1 - fy) * b
                + (1 - fx) * fy * c + fx * fy * d)
    return (blend(p00[0], p10[0], p01[0], p11[0]),
            blend(p00[1], p10[1], p01[1], p11[1]),
            blend(p00[2], p10[2], p01[2], p11[2]))


def transfer(frame: Frame, spec: SoftSpec, *, render_edge_m: float) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    """Resample the accepted frame on a denser lattice, without inventing motion."""
    if len(frame.vertices) != spec.sim_vertices():
        raise SoftError(
            f"frame has {len(frame.vertices)} vertices; the simulation needs {spec.sim_vertices()}")
    x, y = render_cells(spec, render_edge_m)
    vertices = [_bilinear(frame.vertices, spec, i / x, j / y) for j in range(y + 1) for i in range(x + 1)]
    faces: list[tuple[int, int, int]] = []
    for j in range(y):
        for i in range(x):
            a = j * (x + 1) + i
            faces.append((a, a + 1, a + x + 2))
            faces.append((a, a + x + 2, a + x + 1))
    return vertices, faces


def surface_normals(vertices: Sequence[Vec3], faces: Sequence[Sequence[int]]) -> list[Vec3]:
    total: list[list[float]] = [[0.0, 0.0, 0.0] for _ in vertices]
    for a, b, c in faces:
        normal = cross(sub(vertices[b], vertices[a]), sub(vertices[c], vertices[a]))
        for index in (a, b, c):
            total[index][0] += normal[0]
            total[index][1] += normal[1]
            total[index][2] += normal[2]
    out: list[Vec3] = []
    for x, y, z in total:
        length = math.sqrt(x * x + y * y + z * z)
        out.append((x / length, y / length, z / length) if length > 1e-12 else (0.0, 0.0, 1.0))
    return out


def shell(vertices: Sequence[Vec3], faces: Sequence[Sequence[int]], *,
          thickness_m: float, hem_m: float = 0.0) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    """Give the sheet real thickness and stitch the rim so it stays closed.

    A zero-thickness sheet has no edge to catch light and cannot be exported as
    a solid. The rim band is what makes the outline read as fabric rather than
    paper, so it is part of the geometry, not a shader trick.
    """
    if thickness_m <= 0:
        raise SoftError("thickness_m must be positive")
    if hem_m < 0 or hem_m >= 0.5 * min(math.dist(vertices[a], vertices[b])
                                       for a, b, c in faces for a, b in ((a, b), (b, c), (c, a))):
        raise SoftError("hem_m must be smaller than half the shortest edge")
    normals = surface_normals(vertices, faces)
    half = thickness_m / 2
    outer = [add(p, mul(normal, half)) for p, normal in zip(vertices, normals, strict=True)]
    inner = [add(p, mul(normal, -half)) for p, normal in zip(vertices, normals, strict=True)]
    count = len(vertices)
    result_vertices = [*outer, *inner]
    # Front sheet keeps the source winding, the back sheet is reversed, and the
    # rim band closes them. The result must have positive signed volume, or the
    # solid loader rejects it as inside-out.
    result_faces: list[tuple[int, int, int]] = [*[(a, b, c) for a, b, c in faces],
                                                *[(a + count, c + count, b + count) for a, b, c in faces]]
    # Rim: every edge with one owner becomes a closed band. Direction matters:
    # canonicalising the pair would lose which way the outer sheet runs, and the
    # band would wrap half its triangles inwards.
    counts: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for p, q in ((a, b), (b, c), (c, a)):
            key = (min(p, q), max(p, q))
            counts[key] = counts.get(key, 0) + 1
    for a, b, c in faces:
        for p, q in ((a, b), (b, c), (c, a)):
            if counts[(min(p, q), max(p, q))] != 1:
                continue
            # ``p->q`` is the outer sheet's own direction, so the quad
            # (p, q, q+count, p+count) faces outward; split it consistently.
            # Verified against Manifold: the mirrored order leaves half the band
            # inverted and the shell is rejected as non-manifold.
            result_faces.append((p, q + count, q))
            result_faces.append((p, p + count, q + count))
    if hem_m > 0:
        result_vertices = _roll_hem(result_vertices, count, faces, hem_m)
    return result_vertices, result_faces


def _roll_hem(vertices: list[Vec3], count: int, faces: Sequence[Sequence[int]], hem_m: float) -> list[Vec3]:
    """Fold the rim outward by ``hem_m``: the rolled edge of a stitched hem."""
    owners: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for p, q in ((a, b), (b, c), (c, a)):
            key = (min(p, q), max(p, q))
            owners[key] = owners.get(key, 0) + 1
    rim = {index for (a, b), n in owners.items() if n == 1 for index in (a, b)}
    if not rim:
        return vertices
    cx = sum(p[0] for p in vertices[:count]) / count
    cy = sum(p[1] for p in vertices[:count]) / count
    cz = sum(p[2] for p in vertices[:count]) / count
    centre: Vec3 = (cx, cy, cz)
    for index in rim:
        outward = sub(vertices[index], centre)
        length = math.sqrt(dot(outward, outward))
        if length <= 1e-12:
            continue
        step = mul(outward, hem_m / length)
        vertices[index] = add(vertices[index], step)
        vertices[index + count] = add(vertices[index + count], step)
    return vertices


def check_contacts(vertices: Sequence[Vec3], faces: Sequence[Sequence[int]],
                   colliders: Sequence[Collider], *, clearance_m: float,
                   self_check: bool = True) -> dict[str, Any]:
    """Re-run contact tests on the finished surface, after every modifier.

    Thickness and a rolled hem move vertices outward, so a shell that was clear
    as a sheet can touch or pierce a support. The same indexed search decides it.
    """
    if not colliders and not self_check:
        return {"colliders": 0, "vertices": len(vertices), "faces": len(faces)}
    spans = sorted(max(math.dist(vertices[i], vertices[j]) for i in face for j in face if i < j)
                   for face in faces)
    cell = max(spans[len(spans) // 2] if spans else 1e-3, clearance_m * 4, 1e-4)
    for collider in colliders:
        index = _Grid(max(cell, 1e-4))
        for position, face in enumerate(collider.faces):
            low, high = _tri_bounds(*(collider.vertices_m[i] for i in face))
            index.add(position, low, high)
        for point in vertices:
            if _inside(point, collider.vertices_m, collider.faces, clearance_m, index=index):
                raise SoftError(f"finished surface enters collider {collider.part!r}")
        pierced = _pierced_triangle(vertices, faces, collider, clearance_m)
        if pierced is not None:
            raise SoftError(
                f"collider {collider.part!r} passes through finished triangle {pierced}")
    if self_check and len(faces) > 1:
        grid = _Grid(cell)
        bounds = [_tri_bounds(*(vertices[k] for k in face)) for face in faces]
        for position, (low, high) in enumerate(bounds):
            grid.add(position, low, high)
        for first, second in grid.pairs():
            a_face, b_face = faces[first], faces[second]
            if set(a_face) & set(b_face) or not _overlap(bounds[first], bounds[second], guard=clearance_m):
                continue
            a, b, c = (vertices[k] for k in a_face)
            p, q, r = (vertices[k] for k in b_face)
            if any(_segment_hits_triangle(u, v, p, q, r, tolerance=max(clearance_m, 1e-9))
                   for u, v in ((a, b), (b, c), (c, a))):
                raise SoftError(f"finished surface folds through itself near triangles {first} and {second}")
    return {"colliders": len(colliders), "vertices": len(vertices), "faces": len(faces)}


def render_mesh(snapshot_frame: Frame, spec: SoftSpec, *, render_edge_m: float,
                hem_m: float = 0.0, colliders: Sequence[Collider] = ()) -> dict[str, Any]:
    """The complete pipeline: resample, thicken, hem, then re-validate contacts."""
    vertices, faces = transfer(snapshot_frame, spec, render_edge_m=render_edge_m)
    vertices, faces = shell(vertices, faces, thickness_m=spec.thickness_m, hem_m=hem_m)
    report = check_contacts(vertices, faces, colliders, clearance_m=spec.thickness_m / 4)
    return {"vertices_m": [list(p) for p in vertices], "faces": [list(f) for f in faces],
            "thickness_m": spec.thickness_m, "render_edge_m": render_edge_m,
            "hem_m": hem_m, "solver": SOLVER_VERSION, "report": report}

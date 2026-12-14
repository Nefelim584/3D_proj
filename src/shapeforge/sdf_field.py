"""F19: declarative distance fields compiled to trusted closures.

No executable text reaches the field: the model writes a strict tree of
primitives, bounded deformations and smooth booleans. Every node is validated
before a sample is taken, and the memory of the grid is reserved in advance so
an unaffordable resolution is refused instead of silently dropping crisp detail.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dc_field
from itertools import product
from typing import Annotated, Any, Literal

from pydantic import Field

from .assembly_limits import MAX_PART_LENGTH_M
from .geometry import Vec3
from .marching_cubes import _TETRAHEDRA, MeshData
from .path3d import cross, dot, sub
from .recipe_types import RecipeModel

Field1 = Annotated[float, Field(ge=0, le=MAX_PART_LENGTH_M)]
#: JSON has no tuples, so the wire form is a three-element list on read.
Triple = Annotated[tuple[float, float, float], Field(strict=False)]
Signed = Annotated[float, Field(gt=-MAX_PART_LENGTH_M, lt=MAX_PART_LENGTH_M)]
Angle = Annotated[float, Field(gt=-360, lt=360)]
Coord = Annotated[float, Field(ge=-MAX_PART_LENGTH_M, le=MAX_PART_LENGTH_M)]

#: A field may not recurse deeper than this; deeper trees hide accidental complexity.
MAX_DEPTH = 12
MAX_NODES = 96
#: One cell is at most this many bytes once values, creases and temporaries are held.
CELL_BYTES = 96
#: Samples above this are refused before any array is allocated.
MAX_SAMPLES = 6_000_000


class FieldError(ValueError):
    """The tree or its domain cannot be evaluated as written."""


class Node(RecipeModel):
    """One node. ``op`` selects which parameters are legal, nothing is inferred."""

    op: Literal[
        "sphere", "box", "cylinder", "cone", "torus", "capsule",
        "translate", "rotate", "scale", "twist", "bend",
        "union", "difference", "intersection", "smooth_union", "smooth_difference", "shell",
    ]
    radius_m: Field1 | None = None
    size_m: tuple[Field1, Field1, Field1] | None = None
    height_m: Field1 | None = None
    major_m: Field1 | None = None
    minor_m: Field1 | None = None
    center_m: Triple = (0.0, 0.0, 0.0)
    rotation_deg: Triple = (0.0, 0.0, 0.0)
    factor: Annotated[float, Field(gt=1e-4, le=1e4)] | None = None
    # ``twist`` and ``bend`` are rate per metre, so they stay bounded by length.
    rate: Annotated[float, Field(gt=-100, lt=100)] | None = None
    k_m: Field1 | None = None
    thickness_m: Field1 | None = None
    children: list[Node] = Field(default_factory=list, max_length=8)

    def compile(self) -> Callable[[float, float, float], float]:
        return _compile(self, 0)


Node.model_rebuild()


@dataclass(frozen=True, slots=True)
class Domain:
    """Finite evaluation box. An infinite field is never accepted in an assembly."""

    low: Vec3
    high: Vec3
    cell_m: float
    iso: float = 0.0
    band_m: float = 0.0
    margin_m: float = 0.002

    def __post_init__(self) -> None:
        spans = [high - low for low, high in zip(self.low, self.high, strict=True)]
        if min(spans) <= 0 or max(spans) > MAX_PART_LENGTH_M:
            raise FieldError("domain must have a positive extent within the metric range")
        if not 1e-5 <= self.cell_m <= min(spans):
            raise FieldError("cell_m must be positive and smaller than the domain")
        if not -min(spans) < self.iso < min(spans):
            raise FieldError("iso level is outside the domain")
        if not 0 <= self.band_m < min(spans):
            raise FieldError("band_m must be smaller than the domain")
        if not 0 <= self.margin_m < min(spans):
            raise FieldError("margin_m must be smaller than the domain")

    @property
    def steps(self) -> tuple[int, int, int]:
        return (max(1, math.ceil((self.high[0] - self.low[0]) / self.cell_m)),
                max(1, math.ceil((self.high[1] - self.low[1]) / self.cell_m)),
                max(1, math.ceil((self.high[2] - self.low[2]) / self.cell_m)))

    def samples(self) -> int:
        x, y, z = self.steps
        return (x + 1) * (y + 1) * (z + 1)

    def memory(self) -> dict[str, Any]:
        samples = self.samples()
        return {"samples": samples, "cell_m": self.cell_m,
                "grid_bytes": samples * 8, "peak_bytes": samples * CELL_BYTES}

    def point(self, i: int, j: int, k: int) -> Vec3:
        x, y, z = self.steps
        return (self.low[0] + i * (self.high[0] - self.low[0]) / x,
                self.low[1] + j * (self.high[1] - self.low[1]) / y,
                self.low[2] + k * (self.high[2] - self.low[2]) / z)


def check_domain(domain: Domain, *, max_bytes: int) -> dict[str, Any]:
    """Refuse an unaffordable grid before a single float is allocated."""
    report = domain.memory()
    if report["samples"] > MAX_SAMPLES:
        raise FieldError(f"domain needs {report['samples']} samples; limit is {MAX_SAMPLES}")
    if report["peak_bytes"] > max_bytes:
        raise FieldError(f"domain needs {report['peak_bytes']} bytes; limit is {max_bytes}")
    return report


def choose_cell(field: Callable[[float, float, float], float], domain: Domain, *,
                error_m: float, thin_m: float) -> float:
    """Largest cell that still resolves the thinnest wall and the allowed error."""
    if error_m <= 0 or thin_m <= 0:
        raise FieldError("error_m and thin_m must be positive")
    # A linear interpolation of a distance field errs by at most h²/(8·R) at a
    # curvature radius R; for a wall of thickness t a cell finer than t/2 keeps
    # two opposite surfaces from sharing a lattice corner.
    by_thin = thin_m / 2.0
    # Linear interpolation of a distance field errs by about h²/(8R); solving
    # for h keeps the requested bound instead of merely using it as a cell size.
    by_error = math.sqrt(8.0 * thin_m * error_m) if error_m < thin_m else thin_m
    cell = min(by_thin, by_error)
    if cell > min(domain.high[i] - domain.low[i] for i in range(3)):
        raise FieldError("requested accuracy needs a cell larger than the domain")
    if cell < 1e-5:
        raise FieldError(f"requested accuracy needs {cell:.3g} m cells; the minimum is 1e-5 m")
    return cell


def _finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def _rotate(point: Vec3, degrees: Vec3) -> Vec3:
    x, y, z = point
    rx, ry, rz = (math.radians(a) for a in degrees)
    y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
    x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
    x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
    return x, y, z


def _size(node: Node) -> tuple[float, float, float]:
    value = node.size_m
    if value is None:
        raise FieldError("box: size_m is required")
    return value


def _require(node: Node, name: str, op: str | None = None) -> float:
    if getattr(node, name) is None:
        raise FieldError(f"{op or node.op}: {name} is required")
    return getattr(node, name)


def _check(node: Node, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise FieldError(f"field tree is deeper than {MAX_DEPTH} levels")
    arity = {"translate": 1, "rotate": 1, "scale": 1, "twist": 1, "bend": 1, "shell": 1,
             "union": 2, "difference": 2, "intersection": 2, "smooth_union": 2,
             "smooth_difference": 2}.get(node.op, 0)
    if len(node.children) != arity:
        raise FieldError(f"{node.op} takes {arity} child(ren), got {len(node.children)}")
    for child in node.children:
        _check(child, depth + 1)


def _compile(node: Node, depth: int) -> Callable[[float, float, float], float]:
    _check(node, depth)
    op = node.op
    cx, cy, cz = node.center_m
    if op == "sphere":
        radius = _require(node, "radius_m")
        return lambda x, y, z: math.sqrt((x-cx)**2 + (y-cy)**2 + (z-cz)**2) - radius
    if op == "box":
        sx, sy, sz = _size(node)
        hx, hy, hz = sx / 2, sy / 2, sz / 2
        def boxed(x: float, y: float, z: float) -> float:
            qx, qy, qz = abs(x-cx) - hx, abs(y-cy) - hy, abs(z-cz) - hz
            return math.sqrt(max(qx, 0)**2 + max(qy, 0)**2 + max(qz, 0)**2) + min(max(qx, qy, qz), 0)
        return boxed
    if op in ("cylinder", "cone", "capsule"):
        radius = _require(node, "radius_m")
        height = _require(node, "height_m")
        if op == "cylinder":
            def cylinder(x: float, y: float, z: float) -> float:
                return max(math.hypot(x-cx, y-cy) - radius, abs(z-cz) - height / 2)
            return cylinder
        if op == "capsule":
            def capsule(x: float, y: float, z: float) -> float:
                dz = abs(z-cz) - height / 2
                dz = max(dz, 0.0)
                return math.hypot(math.hypot(x-cx, y-cy), dz) - radius
            return capsule
        def cone(x: float, y: float, z: float) -> float:
            # Base at -height/2, apex at +height/2, matching the SDF library.
            t = (z - cz) / height + 0.5
            return max(math.hypot(x-cx, y-cy) - radius * (1 - t), abs(t - 0.5) - 0.5) * min(1.0, height)
        return cone
    if op == "torus":
        major, minor = _require(node, "major_m"), _require(node, "minor_m")
        return lambda x, y, z: math.hypot(math.hypot(x-cx, y-cy) - major, z-cz) - minor
    if op in ("translate", "rotate", "scale"):
        child = _compile(node.children[0], depth + 1)
        if op == "translate":
            return lambda x, y, z: child(x-cx, y-cy, z-cz)
        if op == "rotate":
            degrees = node.rotation_deg
            def rotated(x: float, y: float, z: float) -> float:
                degrees_inverse: tuple[float, float, float] = (
                    -degrees[0], -degrees[1], -degrees[2])
                return child(*_rotate((x-cx, y-cy, z-cz), degrees_inverse))
            return rotated
        factor = _require(node, "factor")
        # Uniform only: a non-uniform inverse would stop being a distance bound.
        return lambda x, y, z: child((x-cx)/factor, (y-cy)/factor, (z-cz)/factor) * factor
    if op in ("twist", "bend"):
        child = _compile(node.children[0], depth + 1)
        rate = _require(node, "rate")
        if op == "twist":
            def twisted(x: float, y: float, z: float) -> float:
                angle = rate * (z - cz)
                c, s = math.cos(angle), math.sin(angle)
                return child(c*(x-cx) + s*(y-cy) + cx, -s*(x-cx) + c*(y-cy) + cy, z)
            return twisted
        # A bend rotates slabs around Y. The Jacobian stays bounded by |1 + rate·x|,
        # so the value is scaled back into a conservative distance estimate.
        def bent(x: float, y: float, z: float) -> float:
            angle = rate * (x - cx)
            c, s = math.cos(angle), math.sin(angle)
            stretch = max(abs(1.0 - rate * (x - cx)), 1e-3)
            return child(c*(x-cx) + s*(z-cz) + cx, y, -s*(x-cx) + c*(z-cz) + cz) / stretch
        return bent
    if op in ("union", "difference", "intersection"):
        a, b = (_compile(child, depth + 1) for child in node.children)
        if op == "union":
            return lambda x, y, z: min(a(x, y, z), b(x, y, z))
        if op == "intersection":
            return lambda x, y, z: max(a(x, y, z), b(x, y, z))
        return lambda x, y, z: max(a(x, y, z), -b(x, y, z))
    if op in ("smooth_union", "smooth_difference"):
        a, b = (_compile(child, depth + 1) for child in node.children)
        k = _require(node, "k_m")
        if k <= 0:
            raise FieldError(f"{op}: k_m must be positive")
        def smin(da: float, db: float) -> float:
            h = max(k - abs(da - db), 0.0) / k
            return min(da, db) - h*h*h*k/6.0
        if op == "smooth_union":
            return lambda x, y, z: smin(a(x, y, z), b(x, y, z))
        def sdifference(x: float, y: float, z: float) -> float:
            da, db = a(x, y, z), -b(x, y, z)
            h = max(k - abs(da - db), 0.0) / k
            return max(da, db) + h*h*h*k/6.0
        return sdifference
    child = _compile(node.children[0], depth + 1)
    thickness = _require(node, "thickness_m")
    if thickness <= 0:
        raise FieldError("shell: thickness_m must be positive")
    return lambda x, y, z: abs(child(x, y, z)) - thickness / 2


def node_count(node: Node) -> int:
    total = 1 + sum(node_count(child) for child in node.children)
    if total > MAX_NODES:
        raise FieldError(f"field tree exceeds {MAX_NODES} nodes")
    return total


#: Each cube corner and each tetrahedron edge, encoded once so neighbouring
#: cells and neighbouring blocks cannot disagree about which edge they share.
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))


@dataclass(slots=True)
class _Cache:
    vertices: list[Vec3] = dc_field(default_factory=list)
    faces: list[tuple[int, int, int]] = dc_field(default_factory=list)
    normals: list[Vec3] = dc_field(default_factory=list)
    # A lattice edge is two integer endpoints in one flat 6-tuple.
    index: dict[tuple[int, ...], int] = dc_field(default_factory=dict)
    blocks: list[dict[str, Any]] = dc_field(default_factory=list)


def _gradient(field: Callable[[float, float, float], float], point: Vec3, eps: float) -> Vec3:
    x, y, z = point
    values = (field(x+eps, y, z) - field(x-eps, y, z),
              field(x, y+eps, z) - field(x, y-eps, z),
              field(x, y, z+eps) - field(x, y, z-eps))
    length = math.sqrt(sum(v*v for v in values))
    if length <= 0:
        return (0.0, 0.0, 1.0)
    return (values[0] / length, values[1] / length, values[2] / length)


def _band_cells(domain: Domain, field: Callable[[float, float, float], float], *,
                coarse: int) -> set[tuple[int, int, int]]:
    """Cells worth visiting, found from a coarse pass over the whole box.

    A coarse lattice is sampled first. Any coarse cell whose corners straddle
    the surface, or whose interpolated value is inside the requested band, is
    marked. Only marked coarse cells are expanded to full resolution. A flat
    region is sampled once at the coarse rate and then dropped, which is where
    the saving comes from; the surface itself is always sampled at ``cell_m``.
    """
    steps = domain.steps
    if coarse >= 2 and domain.band_m == 0.0:
        # Purely surface-driven refinement: mark coarse cells the surface crosses.
        per = tuple(max(1, math.ceil(n / coarse)) for n in steps)
        marked: set[tuple[int, int, int]] = set()
        for ci in range(per[0]):
            for cj in range(per[1]):
                for ck in range(per[2]):
                    top = tuple(min(steps[a], (c + 1) * steps[a] // per[a])
                                for a, c in enumerate((ci, cj, ck)))
                    base = tuple(steps[a] * c // per[a] for a, c in enumerate((ci, cj, ck)))
                    p0 = domain.point(base[0], base[1], base[2])
                    p1 = domain.point(top[0], top[1], top[2])
                    value = field(*(((p0[0] + p1[0]) / 2), (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2))
                    radius = math.dist(p0, p1) / 2
                    if abs(value) <= radius + domain.cell_m:
                        for i in range(base[0], top[0]):
                            for j in range(base[1], top[1]):
                                for k in range(base[2], top[2]):
                                    marked.add((i, j, k))
        return marked
    if coarse >= 2:
        per = tuple(max(1, math.ceil(n / coarse)) for n in steps)
        marked = set()
        for ci in range(per[0]):
            for cj in range(per[1]):
                for ck in range(per[2]):
                    idx = [steps[a] * c // per[a] for a, c in enumerate((ci, cj, ck))]
                    point = domain.point(*idx)
                    width = max(math.dist(domain.point(0, 0, 0),
                                          domain.point(min(steps[0], steps[0] // per[0]),
                                                       min(steps[1], steps[1] // per[1]),
                                                       min(steps[2], steps[2] // per[2]))), domain.cell_m)
                    if abs(field(*point)) <= domain.band_m + width:
                        hi = [min(steps[a], (c + 1) * steps[a] // per[a]) for a, c in enumerate((ci, cj, ck))]
                        lo = [steps[a] * c // per[a] for a, c in enumerate((ci, cj, ck))]
                        for i in range(lo[0], hi[0]):
                            for j in range(lo[1], hi[1]):
                                for k in range(lo[2], hi[2]):
                                    marked.add((i, j, k))
        return marked
    return {(i, j, k) for i in range(steps[0]) for j in range(steps[1]) for k in range(steps[2])}


def extract(domain: Domain, field: Callable[[float, float, float], float], *,
            block: int = 16, max_bytes: int = 512 * 1024 * 1024,
            coarse: int = 4) -> MeshData:
    """Blocked marching tetrahedra sharing one edge cache, so seams cannot crack.

    Values are sampled lazily per block: a block needs only its own halo, and the
    shared ``index`` maps a lattice edge to one vertex for every block that
    touches it. Two neighbouring blocks therefore reference the same index
    instead of duplicating a coincident vertex.

    ``coarse`` selects the refinement pass. At 4 a coarse lattice is evaluated
    first and only cells near the surface (or inside ``band_m``) are refined to
    ``cell_m``; at 1 every cell is visited. The extracted surface is identical
    either way because refinement never changes the target cell size.
    """
    report = check_domain(domain, max_bytes=max_bytes)
    steps = domain.steps
    cache = _Cache()
    eps = domain.cell_m / 8
    visited = _band_cells(domain, field, coarse=coarse)
    report["visited_cells"] = len(visited)
    report["total_cells"] = steps[0] * steps[1] * steps[2]
    samples = [0] * 3

    def value(i: int, j: int, k: int) -> float:
        if samples[0] < report["samples"]:
            samples[0] += 1
        return field(*domain.point(i, j, k))

    def corner(i: int, j: int, k: int, vertex: int) -> tuple[Vec3, float]:
        dx, dy, dz = _CORNERS[vertex]
        i2, j2, k2 = i+dx, j+dy, k+dz
        return domain.point(i2, j2, k2), value(i2, j2, k2)

    def edge_vertex(i: int, j: int, k: int, first: int, second: int,
                    points: list[Vec3], values: list[float]) -> int:
        a, va = points[first], values[first]
        b, vb = points[second], values[second]
        if abs(va - vb) < 1e-12:
            point = ((a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2)
        else:
            t = (domain.iso - va) / (vb - va)
            point = (a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1]), a[2] + t*(b[2]-a[2]))
        # Canonical lattice-edge key: order the two endpoints, so the same edge is
        # found whichever of the six tetrahedra reaches it first.
        base = (i, j, k)
        ax, ay, az = (base[m] + _CORNERS[first][m] for m in range(3))
        bx, by, bz = (base[m] + _CORNERS[second][m] for m in range(3))
        ordered = sorted(((ax, ay, az), (bx, by, bz)))
        key: tuple[int, ...] = (*ordered[0], *ordered[1])
        if key in cache.index:
            return cache.index[key]
        index = len(cache.vertices)
        cache.index[key] = index
        cache.vertices.append(point)
        cache.normals.append(_gradient(field, point, eps))
        return index

    for bi, bj, bk in product(range(0, steps[0], block), range(0, steps[1], block), range(0, steps[2], block)):
        made = 0
        for i in range(bi, min(bi+block, steps[0])):
            for j in range(bj, min(bj+block, steps[1])):
                for k in range(bk, min(bk+block, steps[2])):
                    if (i, j, k) not in visited:
                        continue
                    points = [corner(i, j, k, v)[0] for v in range(8)]
                    values = [corner(i, j, k, v)[1] for v in range(8)]
                    if not _finite(*values):
                        raise FieldError(f"field is not finite at cell {(i, j, k)}")
                    if all(v > domain.iso for v in values) or all(v < domain.iso for v in values):
                        continue
                    for tetra in _TETRAHEDRA:
                        inside = [c for c in tetra if values[c] < domain.iso]
                        outside = [c for c in tetra if values[c] >= domain.iso]
                        if not inside or not outside:
                            continue
                        if len(inside) == 1:
                            ids = [edge_vertex(i, j, k, inside[0], c, points, values) for c in outside]
                            _tri(cache, field, eps, ids)
                            made += 1
                        elif len(inside) == 3:
                            ids = [edge_vertex(i, j, k, c, outside[0], points, values) for c in inside]
                            _tri(cache, field, eps, ids)
                            made += 1
                        else:
                            a, b = inside
                            c, d = outside
                            e0 = edge_vertex(i, j, k, a, c, points, values)
                            e1 = edge_vertex(i, j, k, a, d, points, values)
                            e2 = edge_vertex(i, j, k, b, d, points, values)
                            e3 = edge_vertex(i, j, k, b, c, points, values)
                            _tri(cache, field, eps, [e0, e1, e2])
                            _tri(cache, field, eps, [e0, e2, e3])
                            made += 2
        cache.blocks.append({"start": [bi, bj, bk], "triangles": made})

    faces = _orient(cache)
    return MeshData(vertices=cache.vertices, faces=faces, normals=cache.normals).with_report(report)


def _tri(cache: _Cache, field: Callable[[float, float, float], float], eps: float,
         ids: list[int]) -> None:
    if len(set(ids)) < 3:
        return
    a, b, c = ids
    p0, p1, p2 = (cache.vertices[i] for i in (a, b, c))
    cache.faces.append((a, b, c))


def _orient(cache: _Cache) -> list[tuple[int, int, int]]:
    """Make every shared edge run in opposite directions, then fix nesting parity.

    A per-face gradient test is not sufficient: two neighbours can both agree
    with a noisy gradient and still traverse their shared edge the same way.
    A cavity must keep inward-facing normals, so the global sign is decided per
    connected component by how many other components enclose it.
    """
    faces = list(cache.faces)
    owners: dict[tuple[int, int], list[int]] = {}
    for index, (a, b, c) in enumerate(faces):
        for p, q in ((a, b), (b, c), (c, a)):
            owners.setdefault((min(p, q), max(p, q)), []).append(index)
    if any(len(seen) != 2 for seen in owners.values()):
        raise FieldError("isosurface has an edge that is not shared by exactly two faces")

    def directed(face: tuple[int, int, int]) -> set[tuple[int, int]]:
        a, b, c = face
        return {(a, b), (b, c), (c, a)}

    adjacency: dict[int, list[tuple[int, tuple[int, int]]]] = {}
    for edge, (first, second) in owners.items():
        adjacency.setdefault(first, []).append((second, edge))
        adjacency.setdefault(second, []).append((first, edge))

    components: list[list[int]] = []
    done = [False] * len(faces)
    for seed in range(len(faces)):
        if done[seed]:
            continue
        done[seed] = True
        order = [seed]
        stack = [seed]
        while stack:
            current = stack.pop()
            for neighbour, edge in adjacency[current]:
                if done[neighbour]:
                    continue
                forward = edge in directed(faces[current])
                # Parenthesized: ``a in b == c`` is a chained comparison in
                # Python and would silently evaluate to False.
                flipped = (edge in directed(faces[neighbour])) == forward
                if flipped:
                    a, b, c = faces[neighbour]
                    faces[neighbour] = (a, c, b)
                done[neighbour] = True
                order.append(neighbour)
                stack.append(neighbour)
        components.append(order)

    def volume(order: list[int]) -> float:
        return sum(dot(cache.vertices[a], cross(cache.vertices[b], cache.vertices[c]))
                   for index in order for a, b, c in (faces[index],))

    if len(components) == 1:
        if volume(components[0]) < 0:
            faces = [(a, c, b) for a, b, c in faces]
        return faces

    directions: tuple[Vec3, ...] = ((0.42, 0.31, 0.87), (0.11, 0.93, 0.53), (0.71, 0.19, 0.64))
    for order in components:
        point = cache.vertices[faces[order[0]][0]]
        inside = 0
        for other in components:
            if other is order:
                continue
            hits = [0, 0, 0]
            for index in other:
                a, b, c = faces[index]
                for slot, count in enumerate(
                        _crossings(cache.vertices[a], cache.vertices[b], cache.vertices[c], point, directions)):
                    hits[slot] += count
            if sum(count % 2 for count in hits) >= 2:
                inside += 1
        positive = volume(order) > 0
        if positive == (inside % 2 == 1):
            for index in order:
                a, b, c = faces[index]
                faces[index] = (a, c, b)
    return faces


def _crossings(a: Vec3, b: Vec3, c: Vec3, origin: Vec3, directions: tuple[Vec3, ...]) -> list[int]:
    """Ray-parity counts along several directions, so one grazing hit cannot decide."""
    counts = []
    for direction in directions:
        edge1, edge2 = sub(b, a), sub(c, a)
        h = cross(direction, edge2)
        det = dot(edge1, h)
        if abs(det) < 1e-14:
            counts.append(0)
            continue
        inverse = 1.0 / det
        s = sub(origin, a)
        u = inverse * dot(s, h)
        if not 0.0 <= u <= 1.0:
            counts.append(0)
            continue
        q = cross(s, edge1)
        v = inverse * dot(direction, q)
        if v < 0.0 or u + v > 1.0:
            counts.append(0)
            continue
        counts.append(1 if inverse * dot(edge2, q) > 1e-12 else 0)
    return counts


def _shells(faces: list[tuple[int, int, int]]) -> tuple[int, list[list[int]]]:
    parent = list(range(len(faces)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners: dict[tuple[int, int], list[int]] = {}
    for index, (a, b, c) in enumerate(faces):
        for p, q in ((a, b), (b, c), (c, a)):
            owners.setdefault((min(p, q), max(p, q)), []).append(index)
    for seen in owners.values():
        for other in seen[1:]:
            ra, rb = root(seen[0]), root(other)
            if ra != rb:
                parent[rb] = ra
    groups: dict[int, list[int]] = {}
    for index in range(len(faces)):
        groups.setdefault(root(index), []).append(index)
    return len(groups), list(groups.values())


def touches_domain(domain: Domain, field: Callable[[float, float, float], float]) -> str | None:
    """Name the axis where solid material reaches the sampling boundary.

    Checking produced vertices is not enough: marching tetrahedra places every
    vertex inside a cell, so a clipped surface has no vertex exactly on the
    boundary and would look intact. Sampling the boundary itself is exact.
    """
    steps = domain.steps
    tolerance = domain.margin_m + domain.cell_m / 4

    def inside(point: Vec3) -> bool:
        return field(*point) < domain.iso

    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for side in (0, 1):
            value = domain.low[axis] if side == 0 else domain.high[axis]
            for i in range(steps[other[0]] + 1):
                for j in range(steps[other[1]] + 1):
                    point = list(domain.point(0, 0, 0))
                    point[axis] = value
                    point[other[0]] = domain.low[other[0]] + i * (
                        (domain.high[other[0]] - domain.low[other[0]]) / steps[other[0]])
                    point[other[1]] = domain.low[other[1]] + j * (
                        (domain.high[other[1]] - domain.low[other[1]]) / steps[other[1]])
                    sample: Vec3 = (point[0], point[1], point[2])
                    if inside(sample):
                        return (f"material reaches the {('xyz'[axis])} boundary at "
                                f"{'low' if side == 0 else 'high'} = {value:g} m; widen the domain "
                                f"by more than {tolerance:g} m")
    return None


def validate_surface(mesh: MeshData, *, expect_components: int | None = None) -> dict[str, Any]:
    """Closure, orientation, component count and volume of the extracted shell."""
    if not mesh.faces:
        raise FieldError("field produced no surface")
    edges: dict[tuple[int, int], int] = {}
    directed: dict[tuple[int, int], int] = {}
    for face in mesh.faces:
        if len(set(face)) < 3:
            raise FieldError("degenerate triangle")
        for a, b in zip(face, face[1:] + face[:1], strict=True):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
            directed[(a, b)] = directed.get((a, b), 0) + 1
    if any(count != 2 for count in edges.values()):
        raise FieldError("isosurface is not closed")
    if any(count != 1 for count in directed.values()):
        raise FieldError("isosurface has inconsistent orientation")
    parent = list(range(len(mesh.vertices)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in mesh.faces:
        ra = root(a)
        for other in (b, c):
            rb = root(other)
            if ra != rb:
                parent[rb] = ra
    components = len({root(a) for face in mesh.faces for a in face})
    if expect_components is not None and components != expect_components:
        raise FieldError(f"isosurface has {components} components, expected {expect_components}")
    volume = abs(sum(dot(mesh.vertices[a], cross(mesh.vertices[b], mesh.vertices[c])) / 6
                     for a, b, c in mesh.faces))
    if not math.isfinite(volume) or volume <= 0:
        raise FieldError("isosurface has no enclosed volume")
    return {"vertices": len(mesh.vertices), "triangles": len(mesh.faces),
            "components": components, "volume_m3": volume}


def deviation(mesh: MeshData, field: Callable[[float, float, float], float]) -> dict[str, float]:
    """Largest and mean |f(v)| on the produced vertices: the analytic error."""
    if not mesh.vertices:
        raise FieldError("no vertices to measure")
    errors = [abs(field(*point)) for point in mesh.vertices]
    return {"max_m": max(errors), "mean_m": sum(errors)/len(errors), "samples": len(errors)}
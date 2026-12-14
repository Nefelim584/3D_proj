"""Face-region editing on metric triangle solids.

Adjacency, ordered boundary loops and control polygons are separate from the
export triangles. Every operation returns a re-triangulated closed shell or an
explicitly open one, never a mesh with leftover internal faces.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .geometry import Vec2, Vec3
from .mesh_spec import Face, fit_solid_to_unit_box, validate_solid_mesh
from .part_operations import _cap_triangles
from .path3d import add, cross, dot, mul, sub, unit

EPS = 1e-10


@dataclass(frozen=True, slots=True)
class Solid:
    vertices: list[Vec3]
    faces: list[Face]
    labels: list[str]

    def by_label(self) -> dict[str, set[int]]:
        regions: dict[str, set[int]] = defaultdict(set)
        for i, name in enumerate(self.labels):
            regions[name].add(i)
        return dict(regions)

    def region(self, selection: Iterable[str]) -> set[int]:
        by_label = self.by_label()
        unknown = [name for name in selection if name not in by_label]
        if unknown:
            raise ValueError(f"region {unknown[0]!r} has no surviving faces")
        result: set[int] = set()
        for name in selection:
            result |= by_label[name]
        return result


def edge_faces(faces: Sequence[Face]) -> dict[tuple[int, int], list[int]]:
    result: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (a, b, c) in enumerate(faces):
        for p, q in ((a, b), (b, c), (c, a)):
            result[min(p, q), max(p, q)].append(i)
    return dict(result)


def face_normals(vertices: Sequence[Vec3], faces: Sequence[Face]) -> list[Vec3]:
    return [unit(cross(sub(vertices[b], vertices[a]), sub(vertices[c], vertices[a])), "degenerate face")
            for a, b, c in faces]


def vertex_normals(vertices: Sequence[Vec3], faces: Sequence[Face]) -> list[Vec3]:
    """Area-weighted. A sharp fold keeps separate corners; it is never averaged silently."""
    sums: list[list[float]] = [[0.0, 0.0, 0.0] for _ in vertices]
    for a, b, c in faces:
        n = cross(sub(vertices[b], vertices[a]), sub(vertices[c], vertices[a]))
        for i in (a, b, c):
            for axis in range(3):
                sums[i][axis] += n[axis]
    return [unit((x, y, z), "vertex without adjacent area") for x, y, z in sums]


def boundary(faces: Sequence[Face], region: set[int]) -> list[tuple[int, int]]:
    """Oriented edges of the region with the region on their left and one outside owner."""
    neighbours = edge_faces(faces)
    oriented: dict[tuple[int, int], int] = {}
    for index in region:
        a, b, c = faces[index]
        for p, q in ((a, b), (b, c), (c, a)):
            if (p, q) in oriented:
                raise ValueError(f"selected region uses edge {p}-{q} twice in one direction")
            oriented[p, q] = index
    result = []
    for p, q in oriented:
        # An internal edge appears with both orientations and is not a boundary.
        if (q, p) in oriented:
            continue
        outside = [f for f in neighbours[min(p, q), max(p, q)] if f not in region]
        if len(outside) != 1:
            raise ValueError(f"edge {p}-{q} needs exactly one face outside the region")
        result.append((p, q))
    return result


def loops(edges: Iterable[tuple[int, int]], *, oriented: bool = True) -> list[list[int]]:
    """Order boundary edges into simple closed loops. Works for open surfaces too."""
    if not oriented:
        return unordered_loops(edges)
    following: dict[int, int] = {}
    for p, q in edges:
        if p in following:
            raise ValueError(f"vertex {p} starts two boundary edges (pinched region)")
        following[p] = q
    result: list[list[int]] = []
    seen: set[int] = set()
    for start in following:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        current = following[start]
        while current != start:
            if current in seen:
                raise ValueError("boundary edges do not form disjoint simple loops")
            seen.add(current)
            loop.append(current)
            current = following[current]
        if len(loop) < 3:
            raise ValueError("degenerate boundary loop")
        result.append(loop)
    return result


def unordered_loops(edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Walk open-boundary edges as a graph: each vertex must join exactly two of them."""
    remaining: dict[int, set[int]] = defaultdict(set)
    for p, q in edges:
        remaining[p].add(q)
        remaining[q].add(p)
    for vertex, neighbours in remaining.items():
        if len(neighbours) != 2:
            raise ValueError(f"open boundary vertex {vertex} joins {len(neighbours)} edges, not 2")
    result: list[list[int]] = []
    while remaining:
        start = next(iter(remaining))
        loop = [start]
        previous, current = None, start
        while True:
            forward = remaining[current]
            following = next(v for v in forward if v != previous) if previous is not None else next(iter(forward))
            if following == start:
                remaining.pop(current)
                break
            remaining.pop(current)
            loop.append(following)
            previous, current = current, following
        if len(loop) < 3:
            raise ValueError("degenerate open boundary loop")
        result.append(loop)
    return result


def signed_area(polygon: Sequence[Vec2]) -> float:
    return math.fsum(polygon[i - 1][0] * y - x * polygon[i - 1][1]
                     for i, (x, y) in enumerate(polygon)) / 2


def planar_frame(solid: Solid, region: set[int], normal: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    origin = solid.vertices[solid.faces[min(region)][0]]
    helper = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = unit(cross(normal, helper), "degenerate region normal")
    v = cross(normal, u)
    for index in region:
        for point in (solid.vertices[i] for i in solid.faces[index]):
            if abs(dot(sub(point, origin), normal)) > 1e-6:
                raise ValueError("operation needs a planar region; split the selection first")
    return origin, u, v


def project(point: Vec3, origin: Vec3, u: Vec3, v: Vec3) -> Vec2:
    offset = sub(point, origin)
    return dot(offset, u), dot(offset, v)


def unproject(point: Vec2, origin: Vec3, u: Vec3, v: Vec3) -> Vec3:
    return add(origin, add(mul(u, point[0]), mul(v, point[1])))


def _left(edge: Vec2) -> Vec2:
    length = math.hypot(*edge)
    return -edge[1] / length, edge[0] / length


def offset_loop(loop: Sequence[Vec2], amount: float) -> list[Vec2]:
    """Mitered offset into the region. A fold or an over-long miter is an error, not a clamp."""
    n = len(loop)
    result = []
    for i in range(n):
        p, q, r = loop[i - 1], loop[i], loop[(i + 1) % n]
        e1, e2 = (q[0] - p[0], q[1] - p[1]), (r[0] - q[0], r[1] - q[1])
        if math.hypot(*e1) <= EPS or math.hypot(*e2) <= EPS:
            raise ValueError("boundary has a zero-length edge")
        n1, n2 = _left(e1), _left(e2)
        bx, by = n1[0] + n2[0], n1[1] + n2[1]
        length = math.hypot(bx, by)
        if length <= 1e-7:
            raise ValueError("boundary reverses at a spike; offset undefined")
        direction = (bx / length, by / length)
        cosine = direction[0] * n1[0] + direction[1] * n1[1]
        if cosine <= 1e-6:
            raise ValueError("offset would fold a reflex corner onto itself")
        scale = amount / cosine
        if scale > amount * 6:
            raise ValueError("miter would create a spike; reduce amount_m")
        result.append((q[0] + direction[0] * scale, q[1] + direction[1] * scale))
    return result


def _cross2(a: Vec2, b: Vec2, c: Vec2) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _crosses(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool:
    o1, o2 = _cross2(a, b, c), _cross2(a, b, d)
    o3, o4 = _cross2(c, d, a), _cross2(c, d, b)
    return o1 * o2 <= 0 and o3 * o4 <= 0


def _inside(point: Vec2, polygon: Sequence[Vec2]) -> bool:
    x, y = point
    inside = False
    for i, (px, py) in enumerate(polygon):
        qx, qy = polygon[i - 1]
        if (py > y) != (qy > y) and x < (qx - px) * (y - py) / (qy - py) + px:
            inside = not inside
    return inside


def simple(rings: Sequence[Sequence[Vec2]]) -> bool:
    for loop in rings:
        n = len(loop)
        if any(math.dist(loop[i], loop[i - 1]) <= EPS for i in range(n)):
            return False
        for i in range(n):
            for j in range(i + 2, n if i else n - 1):
                if _crosses(loop[i - 1], loop[i], loop[j - 1], loop[j]):
                    return False
    for index, outer in enumerate(rings):
        for hole in rings[index + 1:]:
            if any(not _inside(point, outer) for point in hole):
                return False
            if any(_crosses(a, b, c, d) for a, b in zip(outer, list(outer[1:]) + [outer[0]], strict=True)
                   for c, d in zip(hole, list(hole[1:]) + [hole[0]], strict=True)):
                return False
    return True


def inset_limit(rings: Sequence[Sequence[Vec2]]) -> float:
    """Upper bound for a contraction: half the narrowest extent of the region."""
    xs = [point[0] for ring in rings for point in ring]
    ys = [point[1] for ring in rings for point in ring]
    return min(max(xs) - min(xs), max(ys) - min(ys)) / 2


def _inset_maximum(rings: Sequence[Sequence[Vec2]], amount: float) -> float:
    """Largest admissible offset. A failed cap triangulation means the offset self-intersected."""
    allowed = max_inset(rings, inset_limit(rings))
    try:
        cap([offset_loop(ring, allowed) for ring in rings])
    except ValueError:
        allowed = max_inset(rings, allowed / 2)
    return allowed


def max_inset(rings: Sequence[Sequence[Vec2]], limit: float) -> float:
    """Largest amount that keeps every offset ring simple; never silently clamped."""
    low, high = 0.0, limit
    for _ in range(36):
        middle = (low + high) / 2
        try:
            candidate = [offset_loop(ring, middle) for ring in rings]
        except ValueError:
            high = middle
            continue
        if simple(candidate):
            low = middle
        else:
            high = middle
    return low


def cap(rings: Sequence[Sequence[Vec2]], offset: int = 0) -> list[Face]:
    flat = [point for ring in rings for point in ring]
    return [(a + offset, b + offset, c + offset)
            for a, b, c in _cap_triangles(tuple(tuple(r) for r in rings), list(flat))]


def _replaced(solid: Solid, region: set[int]) -> tuple[list[Face], list[str]]:
    return ([face for i, face in enumerate(solid.faces) if i not in region],
            [name for i, name in enumerate(solid.labels) if i not in region])


def compact(solid: Solid) -> Solid:
    used = sorted({v for face in solid.faces for v in face})
    remap = {old: new for new, old in enumerate(used)}
    return Solid([solid.vertices[i] for i in used],
                 [(remap[a], remap[b], remap[c]) for a, b, c in solid.faces], list(solid.labels))


def region_rings(solid: Solid, region: set[int], normal: Vec3) -> tuple[Vec3, Vec3, Vec3, list[list[Vec2]]]:
    """Project the region boundary; the outer loop is CCW and holes are CW."""
    origin, u, v = planar_frame(solid, region, normal)
    rings = [[project(solid.vertices[i], origin, u, v) for i in loop]
             for loop in loops(boundary(solid.faces, region))]
    positive = [ring for ring in rings if signed_area(ring) > 0]
    if len(positive) != 1:
        raise ValueError("a region needs exactly one counterclockwise exterior loop")
    return origin, u, v, rings


def inset(solid: Solid, region: set[int], amount: float, label: str) -> tuple[Solid, float]:
    """Shrink the region by ``amount`` and bridge each boundary loop exactly once."""
    normal = region_normal(solid, region)
    origin, u, v, rings = region_rings(solid, region, normal)
    allowed = _inset_maximum(rings, amount)
    if amount >= allowed - EPS:
        raise ValueError(f"amount_m: inset is limited to less than {allowed:.7g} m "
                         "before the inner boundary self-intersects")
    inner = [offset_loop(ring, amount) for ring in rings]
    try:
        cap(inner)
    except ValueError:
        raise ValueError(f"amount_m: inset of {amount:.7g} m collapses the inner boundary") from None
    vertices = list(solid.vertices)
    faces, labels = _replaced(solid, region)
    outer_ids = [list(loop) for loop in loops(boundary(solid.faces, region))]
    inner_ids: list[list[int]] = []
    for ring in inner:
        start = len(vertices)
        vertices.extend(unproject(point, origin, u, v) for point in ring)
        inner_ids.append(list(range(start, start + len(ring))))
    # The band keeps the original name; the shrunk face is the new inset
    # surface, so a following extrude_faces raising or sinking it stays clear.
    original = solid.labels[min(region)]
    for before, after in zip(outer_ids, inner_ids, strict=True):
        for i in range(len(before)):
            a, b = before[i], before[(i + 1) % len(before)]
            c, d = after[(i + 1) % len(after)], after[i]
            faces.extend(((a, b, c), (a, c, d)))
            labels.extend((original, original))
    # The cap must reuse the inner ring created above; a second copy would
    # leave the band's inner edge with a single owner.
    for a, b, c in cap(inner, inner_ids[0][0]):
        faces.append((a, b, c))
        labels.append(label)
    return compact(Solid(vertices, faces, labels)), allowed


def region_normal(solid: Solid, region: set[int]) -> Vec3:
    normals = face_normals(solid.vertices, solid.faces)
    total: Vec3 = (0.0, 0.0, 0.0)
    for index in region:
        a, b, c = (solid.vertices[i] for i in solid.faces[index])
        total = add(total, mul(normals[index], math.hypot(*cross(sub(b, a), sub(c, a))) / 2))
    return unit(total, "selected region has no common orientation")


def extrude_faces(solid: Solid, region: set[int], direction: Vec3, label: str) -> Solid:
    """Move the region once, delete its base and bridge every boundary edge once."""
    if math.hypot(*direction) <= EPS:
        raise ValueError("distance_m must be nonzero")
    original = boundary(solid.faces, region)
    created: dict[int, int] = {}
    vertices = list(solid.vertices)

    def moved(index: int) -> int:
        if index not in created:
            created[index] = len(vertices)
            vertices.append(add(solid.vertices[index], direction))
        return created[index]

    faces, labels = _replaced(solid, region)
    for index in region:
        a, b, c = solid.faces[index]
        faces.append((moved(a), moved(b), moved(c)))
        labels.append(solid.labels[index])
    for p, q in original:
        a, b, a2, b2 = p, q, moved(p), moved(q)
        faces.extend(((a, b, b2), (a, b2, a2)))
        labels.extend((label, label))
    return compact(Solid(vertices, faces, labels))


def boundary_directions(solid: Solid, region: set[int]) -> dict[int, Vec3]:
    """In-plane inward direction at each boundary vertex, from its outside neighbours."""
    neighbours = edge_faces(solid.faces)
    normals = face_normals(solid.vertices, solid.faces)
    sums: dict[int, list[float]] = {}
    for p, q in boundary(solid.faces, region):
        outside = [f for f in neighbours[min(p, q), max(p, q)] if f not in region]
        assert len(outside) == 1
        inward = unit(cross(normals[outside[0]], sub(solid.vertices[q], solid.vertices[p])),
                      "degenerate boundary edge")
        for vertex in (p, q):
            total = sums.setdefault(vertex, [0.0, 0.0, 0.0])
            for axis in range(3):
                total[axis] += inward[axis]
    return {vertex: unit((total[0], total[1], total[2]), "opposing neighbours cancel at a boundary vertex")
            for vertex, total in sums.items()}


def bevel_region(solid: Solid, region: set[int], amount: float, steps: int,
                 label: str) -> tuple[Solid, float]:
    """Chamfer or round a region boundary. ``steps`` 1 is a flat chamfer, more is a circular arc."""
    normal = region_normal(solid, region)
    origin, u, v, rings = region_rings(solid, region, normal)
    allowed = _inset_maximum(rings, amount)
    if amount >= allowed - EPS:
        raise ValueError(f"amount_m: edge treatment is limited to less than {allowed:.7g} m "
                         "before self-intersection")
    edges = boundary(solid.faces, region)
    inward = boundary_directions(solid, region)
    outer_ids = [list(loop) for loop in loops(edges)]
    vertices = list(solid.vertices)
    faces, labels = _replaced(solid, region)
    # The finishing rail is the region shrunk inside its own plane. Each
    # intermediate rail interpolates from the untouched rim to that rail.
    inner = [offset_loop(loop, amount) for loop in rings]
    inner_ids: list[list[int]] = []
    for loop in inner:
        start = len(vertices)
        vertices.extend(unproject(point, origin, u, v) for point in loop)
        inner_ids.append(list(range(start, start + len(loop))))
    rails: list[list[list[int]]] = []
    for k in range(1, steps):
        t = k / steps
        shape = 1 - math.cos(t * math.pi / 2)  # circular profile
        current: list[list[int]] = []
        for source, target in zip(outer_ids, inner_ids, strict=True):
            ring: list[int] = []
            for from_id, to_id in zip(source, target, strict=True):
                base = solid.vertices[from_id]
                recede = mul(inward[from_id], amount * (1 - shape))
                point = add(add(base, recede), mul(sub(vertices[to_id], base), shape))
                ring.append(len(vertices))
                vertices.append(point)
            current.append(ring)
        rails.append(current)
    for before, after in zip([outer_ids, *rails], [*rails, inner_ids], strict=True):
        for first, second in zip(before, after, strict=True):
            if first == second:
                continue
            for i in range(len(first)):
                a, b = first[i], first[(i + 1) % len(first)]
                c, d = second[(i + 1) % len(second)], second[i]
                faces.extend(((a, b, c), (a, c, d)))
                labels.extend((label, label))
    original = solid.labels[min(region)]
    for a, b, c in cap(inner, inner_ids[0][0]):
        faces.append((a, b, c))
        labels.append(original)
    return compact(Solid(vertices, faces, labels)), allowed


def inside_solid(solid: Solid, point: Vec3) -> bool:
    """Parity of a slanted ray. Axis-aligned edges make an axis ray degenerate."""
    direction = unit((1.0, 0.3714, 0.5292), "ray direction")
    crossings = 0
    for a, b, c in solid.faces:
        e1 = sub(solid.vertices[b], solid.vertices[a])
        e2 = sub(solid.vertices[c], solid.vertices[a])
        pvec = cross(direction, e2)
        det = dot(e1, pvec)
        if abs(det) <= 1e-12:
            continue
        tvec = sub(point, solid.vertices[a])
        u = dot(tvec, pvec) / det
        if u < 0 or u > 1:
            continue
        qvec = cross(tvec, e1)
        v = dot(direction, qvec) / det
        if v < 0 or u + v > 1:
            continue
        if dot(e2, qvec) / det > 1e-12:
            crossings += 1
    return crossings % 2 == 1


def _oriented_volume(points: Sequence[Vec3], faces: Sequence[Face]) -> float:
    """Signed volume with a local origin: a scale-free inversion test."""
    origin = points[0]
    return math.fsum(
        (points[a][0]-origin[0]) * ((points[b][1]-origin[1]) * (points[c][2]-origin[2])
                                     - (points[b][2]-origin[2]) * (points[c][1]-origin[1]))
        - (points[a][1]-origin[1]) * ((points[b][0]-origin[0]) * (points[c][2]-origin[2])
                                       - (points[b][2]-origin[2]) * (points[c][0]-origin[0]))
        + (points[a][2]-origin[2]) * ((points[b][0]-origin[0]) * (points[c][1]-origin[1])
                                       - (points[b][1]-origin[1]) * (points[c][0]-origin[0]))
        for a, b, c in faces
    ) / 6


def _thickness_along(solid: Solid, point: Vec3, normal: Vec3) -> float:
    """Distance through material from ``point`` along ``-normal``.

    Intersections closer than the probe's own tolerance are ignored so a shared
    vertex or an adjacent wall does not report zero.
    """
    direction = mul(normal, -1.0)
    best = math.inf
    for a, b, c in solid.faces:
        pa, pb, pc = solid.vertices[a], solid.vertices[b], solid.vertices[c]
        e1, e2 = sub(pb, pa), sub(pc, pa)
        pvec = cross(direction, e2)
        det = dot(e1, pvec)
        if abs(det) <= 1e-15:
            continue
        tvec = sub(point, pa)
        u = dot(tvec, pvec) / det
        if u < 1e-9 or u > 1 - 1e-9:
            continue
        qvec = cross(tvec, e1)
        v = dot(direction, qvec) / det
        if v < 1e-9 or u + v > 1 - 1e-9:
            continue
        hit = dot(e2, qvec) / det
        if 1e-7 < hit < best:
            best = hit
    return best


def solidify(solid: Solid, thickness: float, direction: str, label: str,
             opened: Iterable[str] = ()) -> tuple[Solid, float]:
    """Shell a surface. Open edges and removed regions are stitched exactly once.

    Returns the measured minimum wall thickness at the sharpest joined vertex, so
    a thickness that collapses at a fold is reported instead of published.
    """
    if thickness <= 0:
        raise ValueError("thickness_m must be positive")
    normals = vertex_normals(solid.vertices, solid.faces)
    per_face = face_normals(solid.vertices, solid.faces)
    corners: dict[int, list[int]] = defaultdict(list)
    for index, (a, b, c) in enumerate(solid.faces):
        for vertex in (a, b, c):
            corners[vertex].append(index)
    factors = [1.0] * len(solid.vertices)
    for vertex, faces_here in corners.items():
        cosine = max(dot(normals[vertex], per_face[index]) for index in faces_here)
        if cosine <= 0.2:
            raise ValueError(f"vertex {vertex}: fold too sharp to shell at a uniform thickness")
        factors[vertex] = 1 / cosine
    outer_shift, inner_shift = {"inward": (0.0, 1.0), "outward": (1.0, 0.0),
                                "symmetric": (0.5, 0.5)}[direction]
    vertices = [add(p, mul(normals[i], thickness * factors[i] * outer_shift))
                for i, p in enumerate(solid.vertices)]
    inner_start = len(vertices)
    vertices.extend(sub(p, mul(normals[i], thickness * factors[i] * inner_shift))
                    for i, p in enumerate(solid.vertices))
    removed = solid.region(opened)
    keep = [face for i, face in enumerate(solid.faces) if i not in removed]
    keep_labels = [name for i, name in enumerate(solid.labels) if i not in removed]
    faces = list(keep)
    labels = list(keep_labels)
    faces.extend((a + inner_start, c + inner_start, b + inner_start) for a, b, c in keep)
    labels.extend(f"{name}:inner" for name in keep_labels)
    open_edges = [edge for edge, owners in edge_faces(keep).items() if len(owners) == 1]
    for loop in loops(open_edges, oriented=False):
        for i in range(len(loop)):
            a, b = loop[i], loop[(i + 1) % len(loop)]
            faces.extend(((a, b, b + inner_start), (a, b + inner_start, a + inner_start)))
            labels.extend((label, label))
    # Validate the finished shell, not the inner bowl alone: an open vessel's
    # inner surface is legitimately open, while the shell must be closed.
    result = compact(Solid(vertices, faces, labels))
    if not open_edges:
        # A closed input becomes two nested shells. Each half is checked with a
        # single uniform scale: a per-axis fit would flatten an inverted shell
        # back into a plausible box and hide a thickness that cannot exist.
        halves = ((vertices, list(keep)), (vertices[inner_start:], [(c, b, a) for a, b, c in keep]))
        for points_in, faces_in in halves:
            used = {v for face in faces_in for v in face}
            subset = [points_in[i] for i in sorted(used)]
            remap = {old: new for new, old in enumerate(sorted(used))}
            remapped = [(remap[a], remap[b], remap[c]) for a, b, c in faces_in]
            try:
                points, shell = fit_solid_to_unit_box(subset, remapped, max_vertices=len(vertices),
                                                      max_triangles=len(faces))
                validate_solid_mesh(points, shell, max_vertices=len(vertices), max_triangles=len(faces))
                if points_in is not vertices and inner_shift > 0:
                    # Only an inward-shifted layer can leave the material. An
                    # outward shell keeps the original surface unchanged.
                    for point in subset:
                        if not inside_solid(solid, point):
                            raise ValueError("inner layer leaves the solid: negative residual thickness")
            except ValueError as exc:
                raise ValueError(f"thickness_m {thickness:g} m exceeds the available wall "
                                 f"clearance: {exc}") from None
    else:
        try:
            points, shell = fit_solid_to_unit_box(result.vertices, result.faces,
                                                  max_vertices=len(result.vertices),
                                                  max_triangles=len(result.faces))
            validate_solid_mesh(points, shell, max_vertices=len(result.vertices), max_triangles=len(result.faces))
        except ValueError as exc:
            raise ValueError(f"thickness_m {thickness:g} m exceeds the available wall clearance: {exc}") from None
    # A wall may not be thicker than the part itself. The reliable signal is
    # the signed volume of the offset layer, which flips the moment it passes
    # the opposite surface; a point-in-solid probe stays "inside" for a while
    # after that and cannot distinguish a hollow from a turned-out one.
    # Symmetric shells move each side by half, so their limit is the same one.
    if inner_shift > 0:
        layer = [result.vertices[inner_start + i] for i in range(len(solid.vertices))]
        if _oriented_volume(layer, [(c, b, a) for a, b, c in solid.faces]) >= 0:
            raise ValueError(f"thickness_m {thickness:g} m exceeds the available wall "
                             "clearance: the inner layer passed through the far side")
    measured = min(math.dist(p, add(p, mul(normals[i], thickness * factors[i])))
                   for i, p in enumerate(solid.vertices))
    return result, measured

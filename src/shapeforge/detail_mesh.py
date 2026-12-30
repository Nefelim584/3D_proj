"""Bounded secondary edits. Cut only the selected planar patch, in local metres."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field

from .assembly import DetailIntent, Length, PartSpec, SignedAxis
from .assembly_budget import procedural_limit
from .boolean_checks import check_walls, patch_counts
from .detail_plan import DetailLedger, DetailPlan, FeatureRegion, Impact, Method, Tolerance, apply_plan
from .face_mesh import (
    Solid,
    _inside,
    boundary,
    cap,
    compact,
    edge_faces,
    face_normals,
    loops,
    offset_loop,
    project,
    signed_area,
    unproject,
)
from .geometry import Vec2, Vec3
from .instance_geometry import cost, realized
from .mesh_spec import fit_solid_to_unit_box, validate_part_anchors, validate_solid_mesh
from .path3d import add, cross, dot, mul, sub
from .pattern_mesh import check_copies
from .patterns import Pose
from .primary_acceptance import face_labels
from .recipe_types import RecipeModel


class Dimensions(RecipeModel):
    """The model can size one tool, not supply faces, change the target or bypass checks."""

    size_m: Tolerance
    width_m: Length
    length_m: Length
    center_uv_m: list[float] = Field(min_length=2, max_length=2)
    count: int = Field(ge=1, le=64)
    pitch_m: float = Field(ge=0, le=100)
    keepout_m: float = Field(ge=0.00001, le=.1)


class Patch(DetailPlan):
    face: SignedAxis
    kind: Literal['groove', 'ribs', 'bevel', 'pad', 'micro', 'color']
    dimensions: Dimensions


@dataclass(slots=True)
class Plane:
    surface: str
    indices: set[int]
    origin: Vec3
    normal: Vec3
    u: Vec3
    v: Vec3
    ids: list[list[int]]
    rings: list[list[Vec2]]
    neighbours: list[str]
    adjacent_normals: dict[str, list[Vec3]]


def _plane(solid: Solid, intent: DetailIntent) -> Plane:
    axis = 'xyz'.index(intent.face[1])
    sign = 1 if intent.face[0] == '+' else -1
    axes: tuple[Vec3, ...] = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    normal = mul(axes[axis], sign)
    u = axes[(axis + 1) % 3]
    v = cross(normal, u)
    normals = face_normals(solid.vertices, solid.faces)
    # A raised pad must be seated in a recess, never enlarge the locked envelope.
    parent = f'detail:{intent.depends_on[0]}' if intent.kind == 'pad' and intent.depends_on else None
    eligible = {i for i, n in enumerate(normals) if dot(n, normal) > 1 - 1e-10
                and (solid.labels[i] == parent if parent else not solid.labels[i].startswith('detail:'))}
    if not eligible:
        raise ValueError(f'{intent.face}: no planar surface for {intent.id}')
    level = max(dot(solid.vertices[solid.faces[i][0]], normal) for i in eligible)
    indices = {i for i in eligible if all(abs(dot(solid.vertices[j], normal) - level) < 1e-9
                                         for j in solid.faces[i])}
    labels = {solid.labels[i] for i in indices}
    if len(labels) != 1:
        raise ValueError(f'{intent.face}: ambiguous surface; select one named region')
    edges = boundary(solid.faces, indices)
    ids = loops(edges)
    origin = mul(normal, level)
    rings = [[project(solid.vertices[j], origin, u, v) for j in loop] for loop in ids]
    exterior = [i for i, ring in enumerate(rings) if signed_area(ring) > 0]
    if len(exterior) != 1:
        raise ValueError('ambiguous disconnected surface')
    k = exterior[0]
    ids[0], ids[k] = ids[k], ids[0]
    rings[0], rings[k] = rings[k], rings[0]
    owners = edge_faces(solid.faces)
    adjacent: dict[str, list[Vec3]] = {}
    for a, b in edges:
        for i in owners[min(a, b), max(a, b)]:
            if i not in indices:
                directions = adjacent.setdefault(solid.labels[i], [])
                if len(directions) < 4 and normals[i] not in directions:
                    directions.append(normals[i])
    return Plane(labels.pop(), indices, origin, normal, u, v, ids, rings, sorted(adjacent), adjacent)


def _limits(ring: list[Vec2]) -> tuple[Vec2, Vec2]:
    xs, ys = zip(*ring, strict=True)
    return (min(xs), min(ys)), (max(xs), max(ys))


def local_view(solid: Solid, intent: DetailIntent, part: PartSpec) -> dict[str, Any]:
    plane = _plane(solid, intent)
    return {'surface': plane.surface, 'origin_m': plane.origin, 'normal': plane.normal, 'u': plane.u, 'v': plane.v,
            'bounds_uv_m': _limits(plane.rings[0]), 'outline_uv_m': plane.rings[0][:64],
            'holes_uv_m': [_limits(ring) for ring in plane.rings[1:33]],
            'neighbours': {name: plane.adjacent_normals[name] for name in plane.neighbours[:16]},
            'contacts_uv_m': [
                project(_anchor(part, anchor.position), plane.origin, plane.u, plane.v)
                for anchor in part.anchors if anchor.normal == intent.face]}


def _anchor(part: PartSpec, position: Vec3) -> Vec3:
    x, y, z = (a*b for a, b in zip(part.size_m, position, strict=True))
    return x, y, z


def plan_patch(intent: DetailIntent, view: dict[str, Any], d: Dimensions) -> Patch:
    kind = intent.kind
    if kind == 'pad' and not intent.depends_on:
        raise ValueError('a pad needs a recessed parent to preserve the primary envelope')
    if kind in ('pad', 'bevel') and d.count != 1:
        raise ValueError(f'{kind} needs one target')
    if (d.count > 1 or kind == 'ribs') and d.pitch_m < d.width_m + d.keepout_m:
        raise ValueError('pitch must leave clearance between elements')
    centre = unproject((d.center_uv_m[0], d.center_uv_m[1]), view['origin_m'], view['u'], view['v'])
    width = d.width_m + (d.count - 1) * d.pitch_m
    margin = 2 * (d.pitch_m - d.width_m) if kind == 'ribs' else 0.
    width += margin
    length = d.length_m + margin
    half = [abs(view['u'][i])*width/2 + abs(view['v'][i])*length/2
            + abs(view['normal'][i])*d.size_m for i in range(3)]
    bounds = [[centre[i] + sign*half[i] for i in range(3)] for sign in (-1, 1)]
    method: Method
    impact: Impact
    if kind in ('color', 'micro'):
        method, impact, effect = 'tag', kind, 'map'
    elif kind == 'bevel':
        method, impact, effect = 'edge_bevel', 'mesh_edit' if intent.depends_on else 'silhouette', 'profile'
    elif kind == 'pad':
        method, impact, effect = 'extrude_faces', 'body', 'area'
    elif kind == 'ribs' or d.count > 1:
        method, impact, effect = 'extrude_faces', 'pattern', 'count'
    else:
        method, impact, effect = 'extrude_faces', 'mesh_edit', 'depth'
    return Patch(id=intent.id, purpose=intent.purpose, priority=intent.priority, depends_on=list(intent.depends_on),
                 kind=kind, face=intent.face, dimensions=d, size_m=d.size_m, count=d.count,
                 symmetry='mirror_x' if d.count > 1 else 'none',
                 method=method, impact=impact, effect=f'detail_{effect}:{intent.id}',
                 region=FeatureRegion(surface=view['surface'], bounds_m=bounds, origin_m=list(centre),
                                      normal=list(view['normal']),
                                      tool_radius_m=math.hypot(width, length)/2, keepout_m=d.keepout_m))


def _rect(x: float, y: float, width: float, length: float) -> list[Vec2]:
    a, b = width / 2, length / 2
    return [(x-a, y-b), (x+a, y-b), (x+a, y+b), (x-a, y+b)]


def _intersects(a: Vec2, b: Vec2, low: Vec2, high: Vec2) -> bool:
    """Clip a boundary segment to the entire expanded rectangular footprint."""
    start, end = 0., 1.
    for i in (0, 1):
        delta = b[i] - a[i]
        if abs(delta) < 1e-12:
            if not low[i] <= a[i] <= high[i]:
                return False
        else:
            t, s = (low[i] - a[i]) / delta, (high[i] - a[i]) / delta
            start, end = max(start, min(t, s)), min(end, max(t, s))
    return start <= end


def _fit(plane: Plane, rect: list[Vec2], clearance: float) -> None:
    (x, y), (a, b) = _limits(rect)
    lo, hi = (x-clearance, y-clearance), (a+clearance, b+clearance)
    for index, ring in enumerate(plane.rings):
        if _inside(rect[0], ring) != (index == 0) or any(
            _intersects(p, ring[j-1], lo, hi) for j, p in enumerate(ring)
        ):
            raise ValueError('tool footprint conflicts with a seam, opening or earlier patch')


def _replace(solid: Solid, plane: Plane, patch: Patch) -> Solid:
    d = patch.dimensions
    vertices = solid.vertices
    clearance = d.keepout_m
    faces = [f for i, f in enumerate(solid.faces) if i not in plane.indices]
    labels = [s for i, s in enumerate(solid.labels) if i not in plane.indices]
    label = f'detail:{patch.id}'
    wall = f'{label}:wall'

    def rail(ring: list[Vec2], depth: float) -> list[int]:
        start = len(vertices)
        vertices.extend(add(unproject(p, plane.origin, plane.u, plane.v), mul(plane.normal, depth)) for p in ring)
        return list(range(start, len(vertices)))

    def band(first: list[int], second: list[int], name: str) -> None:
        for i, q in enumerate(first):
            p, a, b = first[i-1], second[i-1], second[i]
            faces.extend(((p, q, b), (p, b, a)))
            labels.extend((name, name))

    def fill(rings: list[list[Vec2]], indices: list[list[int]], name: str) -> None:
        mapping = [i for row in indices for i in row]
        for a, b, c in cap(rings):
            faces.append((mapping[a], mapping[b], mapping[c]))
            labels.append(name)

    if patch.kind == 'bevel':
        # Move the wall rail down, then join it to an inset rail on the original plane.
        targets = [0]
        owners = edge_faces(solid.faces)
        if patch.depends_on:
            names = {f'detail:{parent}:wall' for parent in patch.depends_on}
            targets = [k for k, loop in enumerate(plane.ids) if all(
                any(solid.labels[j] in names for j in owners[min(p, loop[i-1]), max(p, loop[i-1])])
                for i, p in enumerate(loop))]
            if not targets:
                raise ValueError('no surviving rim for bevel')
        for k in targets:
            old = plane.ids[k]
            for j, a in enumerate(old):
                b = old[j-1]
                side = next(i for i in owners[min(a, b), max(a, b)] if i not in plane.indices)
                other = next(i for i in solid.faces[side] if i != a and i != b)
                edge = sub(vertices[b], vertices[a])
                down = sub(vertices[a], vertices[other])
                if abs(dot(cross(edge, down), plane.normal)) > 1e-9 * math.hypot(*edge):
                    raise ValueError('bevel requires a perpendicular wall')
                if dot(down, plane.normal) < patch.size_m + clearance:
                    raise ValueError('bevel consumes the entire wall')
            ring = offset_loop(plane.rings[k], patch.size_m)
            if signed_area(ring) * signed_area(plane.rings[k]) <= 0:
                raise ValueError('bevel collapses rim')
            for i in old:
                vertices[i] = sub(vertices[i], mul(plane.normal, patch.size_m))
            plane.ids[k], plane.rings[k] = rail(ring, 0), ring
            band(old, plane.ids[k], label)
    else:
        x, y = d.center_uv_m
        elements = [_rect(x + (i-(d.count-1)/2)*d.pitch_m, y, d.width_m, d.length_m) for i in range(d.count)]
        ribs = patch.kind == 'ribs'
        gap = d.pitch_m - d.width_m
        tools = [_rect(x, y, d.count*d.pitch_m + gap, d.length_m + 2*gap)] if ribs else elements
        depth = patch.size_m if patch.kind == 'pad' else -patch.size_m
        for rect in tools:
            _fit(plane, rect, d.keepout_m)
            top, bottom = rail(rect, 0), rail(rect, depth)
            plane.rings.append(rect[::-1])
            plane.ids.append(top[::-1])
            band(top, bottom, wall)
            floor, floor_ids = [rect], [bottom]
            if ribs:
                for rib in elements:
                    foot, head = rail(rib, depth), rail(rib, 0)
                    floor.append(rib[::-1])
                    floor_ids.append(foot[::-1])
                    band(foot, head, wall)
                    fill([rib], [head], label)
            fill(floor, floor_ids, f'{label}:floor' if ribs else label)
    fill(plane.rings, plane.ids, plane.surface)
    return compact(Solid(vertices, faces, labels))


@dataclass(slots=True)
class Branch:
    solid: Solid
    metrics: dict[str, float] = field(default_factory=dict)
    plans: list[Patch] = field(default_factory=list)
    placements: list[Pose] | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> Branch:
        # Only the vertex list is edited in place. Faces and labels are replaced.
        return Branch(Solid(self.solid.vertices.copy(), self.solid.faces, self.solid.labels),
                      self.metrics.copy(), self.plans.copy(), self.placements)

    @classmethod
    def primary(cls, geometry: dict[str, Any]) -> Branch:
        return cls(Solid([(x, y, z) for x, y, z in geometry['vertices_m']],
                         [(a, b, c) for a, b, c in geometry['faces']], face_labels(geometry)),
                   placements=geometry.get('instances'))

    def geometry(self, base: dict[str, Any]) -> dict[str, Any]:
        if not self.plans:
            return base
        surfaces: dict[str, Any] = {}
        for i, name in enumerate(self.solid.labels):
            if name not in surfaces:
                source = base.get('surfaces', {}).get(name, {})
                surfaces[name] = {'created_by': source.get('created_by', name), 'tags': source.get('tags', []),
                                  'face_ranges': []}
            runs = surfaces[name]['face_ranges']
            if runs and runs[-1][1] == i:
                runs[-1][1] += 1
            else:
                runs.append([i, i+1])
        details: dict[str, Any] = {'plans': [p.model_dump(mode='json') for p in self.plans]}
        costs: dict[str, Any] = self.metrics
        if 'recipe' not in base:
            details['primary'] = base
        elif any(op['op'] == 'complete_half' for op in base['recipe']['operations']):
            costs = {**self.metrics, 'primary': base['costs']}
        return {'method': base['method'], **{k: base[k] for k in ('recipe', 'operations', 'instances') if k in base},
                'details': details, 'surfaces': surfaces, 'costs': costs,
                'vertices_m': [list(p) for p in self.solid.vertices], 'faces': [list(f) for f in self.solid.faces]}


def _observe(solid: Solid, plane: Plane, patch: Patch) -> dict[str, float]:
    """What this feature measures right now, without judging it.

    Separated from :func:`_measure` because a declared parent is expected to lose
    floor area to the feature built inside it: its numbers must still be reported
    truthfully, but a change there is not a loss.
    """
    label = f'detail:{patch.id}'
    count = patch_counts(solid.faces, solid.labels).get(label, 0)
    area = depth = 0.
    for (a, b, c), name in zip(solid.faces, solid.labels, strict=True):
        if name == label or name == f'{label}:wall':
            p, q, r = solid.vertices[a], solid.vertices[b], solid.vertices[c]
            if name == label:
                area += math.hypot(*cross(sub(q, p), sub(r, p))) / 2
            depth = max(depth, *(abs(dot(sub(v, plane.origin), plane.normal)) for v in (p, q, r)))
    return {f'detail_depth:{patch.id}': depth, f'detail_profile:{patch.id}': depth,
            f'detail_count:{patch.id}': count, f'detail_area:{patch.id}': area}


def _measure(solid: Solid, plane: Plane, patch: Patch) -> dict[str, float]:
    """Measure one feature and require it to be the one that was planned."""
    values = _observe(solid, plane, patch)
    count = values[f'detail_count:{patch.id}']
    depth = values[f'detail_profile:{patch.id}']
    area = values[f'detail_area:{patch.id}']
    if not count or (patch.kind != 'bevel' and count != patch.count):
        raise ValueError(f'{count} surviving elements instead of {patch.count}')
    if not math.isclose(depth, patch.size_m, abs_tol=1e-9):
        raise ValueError(f'measured profile {depth:g} m differs from planned {patch.size_m:g} m')
    if patch.kind != 'bevel' and not math.isclose(area, patch.dimensions.width_m * patch.dimensions.length_m * count):
        raise ValueError('measured footprint differs from planned area')
    return values


def edit(branch: Branch, patch: Patch, part: PartSpec) -> Branch:
    intent = next(item for item in part.detail if item.id == patch.id)
    if any(anchor.normal == intent.face for anchor in part.anchors):
        raise ValueError('primary lock: seating plane is protected')
    plane = _plane(branch.solid, intent)
    if plane.surface != patch.region.surface:
        raise ValueError('target has changed')
    nv, nf = procedural_limit('detail')
    growth = (sum(map(len, plane.ids)) if patch.kind == 'bevel' else
              8 * (patch.count + int(patch.kind == 'ribs')))
    if len(branch.solid.vertices) + growth > nv or len(branch.solid.faces) + 2*growth > nf:
        raise ValueError('detail exceeds triangle or vertex budget')
    if branch.placements:
        cost(len(branch.placements), len(branch.solid.faces) + 2*growth)
    prior = set(branch.solid.labels)
    if patch.kind == 'bevel' and not patch.depends_on:
        axis = 'xyz'.index(intent.face[1])
        if any(abs(_anchor(part, a.position)[axis] - plane.origin[axis]) <= patch.size_m + patch.region.keepout_m
               for a in part.anchors):
            raise ValueError('bevel crosses a contact')
    if patch.kind not in ('bevel', 'pad'):
        # An earlier tool's minimum clearance cannot be relaxed by the next one.
        clearance = max((p.region.keepout_m for p in branch.plans if p.face == patch.face), default=0.)
        if clearance > patch.region.keepout_m:
            d = patch.dimensions
            gap = d.pitch_m - d.width_m if patch.kind == 'ribs' else 0.
            x, y = d.center_uv_m
            _fit(plane, _rect(x, y, d.width_m+(d.count-1)*d.pitch_m+2*gap, d.length_m+2*gap), clearance)
    result = _replace(branch.solid, plane, patch)
    if prior - set(result.labels):
        raise ValueError('a named surface disappeared')
    if branch.placements:
        fitted, raw = fit_solid_to_unit_box(result.vertices, result.faces, max_vertices=nv, max_triangles=nf)
        _, faces = validate_solid_mesh(fitted, raw, max_vertices=nv, max_triangles=nf)
        check_copies(result, branch.placements)
        group = realized({'vertices_m': result.vertices, 'faces': faces, 'instances': branch.placements})
        size = part.size_m
        points = tuple((x/size[0], y/size[1], z/size[2]) for x, y, z in group['vertices_m'])
        if any(abs(min(row)) > 1e-6 or abs(max(row)-1) > 1e-6 for row in zip(*points, strict=True)):
            raise ValueError('primary lock: array envelope changed')
        contact_faces = tuple(group['faces'])
    else:
        unit = [[p[i]/part.size_m[i] for i in range(3)] for p in result.vertices]
        points, faces = validate_solid_mesh(unit, result.faces, max_vertices=nv, max_triangles=nf)
        contact_faces = faces
    validate_part_anchors(points, contact_faces, [a.model_dump() for a in part.anchors])
    result = Solid(result.vertices, list(faces), result.labels)
    check_walls(result.vertices, result.faces, patch.region.keepout_m)
    # FIX-13: an accepted feature is not frozen, but it may only change where this
    # patch was allowed to build. Everything else is re-measured on the candidate
    # and refused on drift, so "the new relief did not move the seat" is a measured
    # claim about this exact mesh rather than a promise.
    branch.metrics.update(_remeasure(result, [*branch.plans, patch], patch, part))
    branch.solid = result
    branch.plans.append(patch)
    return branch


def _ancestors(plan: Patch, intents: dict[str, DetailIntent]) -> set[str]:
    """Every feature this one is permitted to rebuild, following ``depends_on``."""
    allowed: set[str] = set()
    stack = [plan.id]
    while stack:
        current = stack.pop()
        for parent in intents[current].depends_on if current in intents else ():
            if parent not in allowed:
                allowed.add(parent)
                stack.append(parent)
    return allowed


def _remeasure(solid: Solid, accepted: list[Patch], patch: Patch, part: PartSpec) -> dict[str, float]:
    """Re-measure every accepted feature; only an unrelated one may refuse the patch.

    A feature is built inside its declared parents, so those may lose floor area to
    it by design — their numbers are refreshed, not rejected. An independent
    feature has no such licence: if its label vanished, or its own profile or count
    no longer matches what was planned, the candidate is refused instead of
    publishing a quietly different part.
    """
    intents = {item.id: item for item in part.detail}
    parents = _ancestors(patch, intents)
    measured: dict[str, float] = {}
    for plan in accepted:
        label = f'detail:{plan.id}'
        if not any(name == label or name.startswith(label + ':') for name in solid.labels):
            raise ValueError(f'{patch.id} removed the accepted feature {plan.id}')
        plane = _plane(solid, intents[plan.id])
        # The patch itself must be exactly what was planned; a declared parent may
        # only have its numbers refreshed, because the child is built inside it.
        measured.update(_observe(solid, plane, plan) if plan.id in parents else _measure(solid, plane, plan))
    return measured



def rebuild(base: dict[str, Any], part: PartSpec, saved: object, *, remove: str | None = None) -> dict[str, Any]:
    """Replay a saved branch. Removing an operation also prunes its transitive dependents."""
    if not isinstance(saved, list) or not 1 <= len(saved) <= len(part.detail):
        raise ValueError('invalid detail plan count')
    branch = Branch.primary(base)
    intents = {item.id: item for item in part.detail}
    ledger = DetailLedger(planned=list(intents))
    removed: set[str] = set()
    for raw in saved:
        patch = Patch.model_validate(raw)
        if patch.id not in intents or patch.impact in ('micro', 'color'):
            raise ValueError('undeclared geometric feature')
        intent = intents[patch.id]
        if intent.id == remove or removed.intersection(intent.depends_on):
            removed.add(intent.id)
            continue
        view = local_view(branch.solid, intent, part)
        if patch != plan_patch(intent, view, patch.dimensions):
            raise ValueError('patch does not match its planned region')
        branch, ledger = apply_plan(branch, [patch], lambda item, p: edit(item, p, part), ledger=ledger)
        if ledger.skipped:
            raise ValueError(f'invalid detail patches: {ledger.skipped}')
    if remove is not None and remove not in removed:
        raise ValueError(f'no detail {remove!r} on this branch')
    return branch.geometry(base)

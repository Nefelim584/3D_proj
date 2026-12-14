"""Recipe CSG: plan metric tools, reject impossible pairs and verify isolated results."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field, model_validator

from .assembly import Identifier, Length, SignedAxis
from .assembly_budget import procedural_limit, recipe_caps
from .assembly_collision import run_native_worker
from .assembly_collision_ipc import dumps_bounded, loads_bounded
from .boolean_checks import axial_hits, bounds, candidates, check_openings, check_walls, openings
from .boolean_ipc import MAX_TOOLS, RESULT_BYTES, Components, Failure, Operator, Reply, checked_volume
from .geometry import Vec3
from .mesh_spec import Face, _closest_point_on_triangle
from .part_operations import metric_extrude
from .path3d import Span, Vector, add, cross, dot, sub
from .recipe_types import RecipeModel


class Bore(RecipeModel):
    mode: Literal["through", "blind"]
    surface: SignedAxis
    centers_m: list[Span] = Field(min_length=1, max_length=MAX_TOOLS)
    diameter_m: Length
    margin_m: Length
    depth_m: Length | None = None
    segments: Literal[8, 12, 16, 24, 32, 48, 64] = 16

    @model_validator(mode="after")
    def _mode(self) -> Bore:
        if (self.mode == "blind") != (self.depth_m is not None):
            raise ValueError("depth_m is required only for a blind bore")
        if min(self.diameter_m, self.margin_m) < 1e-8:
            raise ValueError("diameter_m and margin_m must clear the metric tolerance")
        return self


class Boolean(RecipeModel):
    feature: Identifier
    components: Components = "single"
    material_from: Literal["body", "tool"] = "body"
    offset_m: Vector | None = None
    min_wall_m: Length = 1e-6


class Difference(Boolean):
    bore: Bore | None = None


class Intersection(Boolean):
    allow_empty: bool = False


def plan_boolean(params: Boolean, linked: bool) -> int:
    """Return the number of source tools; reserve the full bounded result slot separately."""
    bore = params.bore if isinstance(params, Difference) else None
    if linked == (bore is not None):
        raise ValueError("provide exactly one tool input or bore")
    if not bore:
        return 1
    if params.offset_m is not None or params.material_from == "tool":
        raise ValueError("an inline bore uses centers_m and inherits the body material")
    n = len(bore.centers_m)
    vertices, triangles = procedural_limit("difference")
    if (bore.segments not in recipe_caps().segments or 2*n*bore.segments > vertices
            or n*(4*bore.segments-4) > triangles):
        raise ValueError("bore series exceeds tool budget")
    for i, center in enumerate(bore.centers_m):
        if any(math.dist(center, other) < bore.diameter_m + params.min_wall_m for other in bore.centers_m[:i]):
            raise ValueError(f"bore[{i}]: insufficient wall between holes")
    return n


@dataclass(frozen=True, slots=True)
class Operand:
    vertices: list[Vec3]
    faces: list[Face]


@dataclass(frozen=True, slots=True)
class Outcome(Operand):
    owners: list[int]  # 0: retained body, 1..n: tool
    source_faces: list[int]
    report: dict[str, Any]


def _bores(body: Operand, bore: Bore, wall: float) -> tuple[list[Operand], list[dict[str, Any]]]:
    axis = "xyz".index(bore.surface[1])
    sign = 1 if bore.surface[0] == "+" else -1
    low, high = bounds(body.vertices)
    ring = [(math.cos(i*math.tau/bore.segments)*bore.diameter_m/2,
             math.sin(i*math.tau/bore.segments)*bore.diameter_m/2) for i in range(bore.segments)]
    tools = []
    records = []
    for i, center in enumerate(bore.centers_m):
        hits = axial_hits(body.vertices, body.faces, axis, center, sign)
        if len(hits) < 2:
            raise ValueError(f"bore[{i}]: no material at selected surface {bore.surface}")
        entry = hits[0]
        start, end = low[axis] - bore.margin_m, high[axis] + bore.margin_m
        if bore.depth_m is not None:
            if abs(hits[1] - entry) - bore.depth_m < wall - 1e-10:
                raise ValueError(f"bore[{i}]: blind depth leaves less than min_wall_m={wall:g} m")
            start, end = sorted((entry + sign*bore.margin_m, entry - sign*bore.depth_m))
        vertices, faces = metric_extrude(tuple((x + center[0], y + center[1]) for x, y in ring),
                                         bore.surface[1], end - start, None, None)
        shift = [0., 0., 0.]
        shift[axis] = start
        delta = (shift[0], shift[1], shift[2])
        tools.append(Operand([add(p, delta) for p in vertices], faces))
        records.append({"entry_m": entry, "tool_span_m": [start, end]})
    return tools, records


def _measure_bores(out: Outcome, bore: Bore, records: list[dict[str, Any]], wall: float) -> None:
    axis = "xyz".index(bore.surface[1])
    sign = 1 if bore.surface[0] == "+" else -1
    for i, (center, record) in enumerate(zip(bore.centers_m, records, strict=True)):
        hits = axial_hits(out.vertices, out.faces, axis, center, sign)
        entry = record["entry_m"]
        check_openings(out.vertices, out.faces, out.owners, i+1, bore.mode == "through", axis, entry)
        if bore.depth_m is None:
            if hits:
                raise ValueError(f"bore[{i}]: through path still blocked")
            record["through"] = True
        else:
            if len(hits) < 2 or abs(sign*(entry-hits[0]) - bore.depth_m) > 1e-9:
                raise ValueError(f"bore[{i}]: measured blind depth differs from requested depth")
            record.update(depth_m=sign*(entry-hits[0]), residual_m=abs(hits[1]-hits[0]))
            if record["residual_m"] < wall - 1e-10:
                raise ValueError(f"bore[{i}]: residual wall below min_wall_m")


def _verify_origins(inputs: list[Operand], output: Operand, ids: list[int],
                    op: Operator) -> tuple[list[int], list[int]]:
    ends = []
    count = 0
    for operand in inputs:
        count += len(operand.faces)
        ends.append(count)
    if len(ids) != len(output.faces) or max(ids) >= count:
        raise ValueError("invalid boolean face provenance")
    owners, indices = [], []
    for face, token in zip(output.faces, ids, strict=True):
        owner = bisect_right(ends, token)
        index = token - (ends[owner-1] if owner else 0)
        source = inputs[owner]
        a, b, c = (source.vertices[j] for j in source.faces[index])
        p, q, r = (output.vertices[j] for j in face)
        alignment = dot(cross(sub(b, a), sub(c, a)), cross(sub(q, p), sub(r, p)))
        if ((alignment < 0) != (op == "difference" and owner > 0)
                or any(math.dist(v, _closest_point_on_triangle(v, a, b, c)) > 1e-8 for v in (p, q, r))):
            raise ValueError(f"inconsistent boolean face provenance: operand {owner}, face {index}")
        owners.append(owner)
        indices.append(index)
    return owners, indices


def _empty(params: Boolean, report: dict[str, Any]) -> Outcome:
    if not isinstance(params, Intersection) or not params.allow_empty:
        raise ValueError(f"{report['contact']}: empty intersection requires allow_empty=true")
    return Outcome([], [], [], [], {**report, "volume_m3": 0., "components": 0})


def evaluate_boolean(op: Operator, params: Boolean, body: Operand, tool: Operand | None) -> Outcome:
    """The worker never sees an active scene or mutable caller state."""
    plan_boolean(params, tool is not None)
    before = checked_volume(body.vertices, body.faces)
    bore = params.bore if isinstance(params, Difference) else None
    records: list[dict[str, Any]] = []
    if bore:
        tools, records = _bores(body, bore, params.min_wall_m)
    else:
        if tool is None:
            raise ValueError("missing tool")
        if params.offset_m:
            x, y, z = params.offset_m
            tool = Operand([add(p, (x, y, z)) for p in tool.vertices], tool.faces)
        tools = [tool]
    tool_volumes = [checked_volume(t.vertices, t.faces) for t in tools]
    inputs = [body, *tools]
    pairs = set(candidates([bounds(item.vertices) for item in inputs]))
    report: dict[str, Any] = {"feature": params.feature, "before_m3": before, "contact": "separate"}
    for i in range(len(tools)):
        if (0, i+1) not in pairs:
            if op == "intersection":
                return _empty(params, report)
            if op == "difference":
                raise ValueError(f"tool[{i}]: separate, no volume removed")
            raise ValueError("separate bodies: union would create disconnected components")
    nv, nf = procedural_limit(op)
    serialized = [{"vertices": item.vertices, "faces": item.faces} for item in inputs]
    payload = dumps_bounded({"version": 1, "kind": "boolean", "op": op, "components": params.components,
                             "body": serialized[0], "tools": serialized[1:], "max_vertices": nv, "max_triangles": nf})
    raw = loads_bounded(run_native_worker(payload, result_limit=RESULT_BYTES), limit=RESULT_BYTES)
    if "error" in raw:
        raise ValueError(Failure.model_validate(raw).error)
    reply = Reply.model_validate(raw)
    if len(reply.overlap_m3) != len(tools) or any(v > min(before, t)*(1+1e-8)
                                                 for v, t in zip(reply.overlap_m3, tool_volumes)):
        raise ValueError("invalid intersection volumes")
    overlap = math.fsum(reply.overlap_m3)
    report.update(contact=reply.contact, overlap_m3=reply.overlap_m3)
    if reply.mesh is None:
        if op != "intersection" or reply.volumes or reply.origins or overlap > min(before, tool_volumes[0])*1e-9:
            raise ValueError("unexpected empty boolean result")
        return _empty(params, report)
    if not reply.volumes or (params.components == "single" and len(reply.volumes) != 1):
        raise ValueError("unexpected boolean components")
    if len(reply.mesh.vertices) > nv or len(reply.mesh.faces) > nf:
        raise ValueError("boolean output exceeds mesh budget")
    result = Operand(*reply.mesh.unpack())
    try:
        volume = checked_volume(result.vertices, result.faces)
    except ValueError as exc:
        if op == "difference" and "disconnected" in str(exc):
            raise ValueError("inaccessible enclosed cavity or disconnected fragment") from None
        raise
    expected = {"difference": before-overlap, "intersection": overlap,
                "union": before+tool_volumes[0]-overlap}[op]
    if (not math.isclose(math.fsum(reply.volumes), expected, rel_tol=1e-7)
            or not math.isclose(volume, max(reply.volumes), rel_tol=1e-7)):
        raise ValueError("boolean volume balance failed")
    if op == "union" and volume <= before:
        raise ValueError("union added no volume")
    if op == "difference" and (volume >= before or not all(reply.overlap_m3)):
        raise ValueError("difference removed no volume")
    owners, ids = _verify_origins(inputs, result, reply.origins, op)
    if op == "difference" and not bore and not openings(result.faces, owners, 1):
        raise ValueError("inaccessible cavity: no opening to the exterior")
    report.update(volume_m3=volume, components=len(reply.volumes), discarded_m3=reply.volumes[1:])
    out = Outcome(result.vertices, result.faces, owners, ids, report)
    if bore:
        _measure_bores(out, bore, records, params.min_wall_m)
        report["bores"] = records
    check_walls(result.vertices, result.faces, params.min_wall_m)
    return out

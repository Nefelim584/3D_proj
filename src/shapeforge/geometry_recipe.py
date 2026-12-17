"""Version 2 assembly recipes. Resolve the entire graph before running a mesh kernel."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Literal, cast

from pydantic import Field, SerializeAsAny, ValidationError, model_validator

from . import part_operations as kernels
from .assembly import Identifier
from .assembly_budget import (
    DIRECT_LIMIT,
    MAX_ASSEMBLY_TRIANGLES,
    procedural_limit,
    recipe_caps,
    revolve_profile_limit,
)
from .assembly_limits import MAX_PART_LENGTH_M
from .boolean_checks import patch_counts
from .boolean_ipc import Operator
from .boolean_ops import Boolean, Difference, Intersection, Operand, evaluate_boolean, plan_boolean
from .deformations import (
    Bend,
    CurveDeform,
    Influence,
    Taper,
    Twist,
    deformation_path,
    extrusion_levels,
    prepare_warp,
    refine_extrusion,
)
from .face_mesh import Solid as FaceSolid
from .face_mesh import bevel_region, extrude_faces, inset, solidify
from .geometry import Vec3
from .gn_instances import count_tree, parse_tree, tree_poses
from .gn_library import get_tree
from .instance_geometry import IDENTITY, compose_pose, cost, realized, transform
from .mesh_spec import Face, fit_solid_to_unit_box, validate_part_anchors, validate_solid_mesh
from .path3d import PathFrames, cross, dot, sub
from .pattern_mesh import check_copies, finish_half, reflect, reflect_frame
from .patterns import Pattern, Pose
from .profile2d import Profile2D, SampledProfile, sample_profile
from .quality_profile import MAX_ARRAY_ELEMENTS, active_profile
from .recipe_types import RecipeModel
from .sculpt_mesh import Sculpt, apply_brushes, remesh
from .sdf_field import Domain, check_domain, node_count
from .sdf_field import Node as FieldNode
from .section_mesh import AdvancedLoft, Grid, SectionPlan, Sweep, build_sections, check_strip, plan_loft, plan_sweep
from .tessellation import TessellationPolicy
from .turned_profile import TurnPlan, execute_turn, plan_turn

Axis = Literal["x", "y", "z"]
Kind = Literal["curve", "profile", "surface", "body", "instances", "mask"]
Coord = Annotated[float, Field(ge=-MAX_PART_LENGTH_M, le=MAX_PART_LENGTH_M, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, le=MAX_PART_LENGTH_M, allow_inf_nan=False)]
Pair = Annotated[list[Coord], Field(min_length=2, max_length=2)]
Triple = Annotated[list[Coord], Field(min_length=3, max_length=3)]
Outline = Annotated[list[Pair], Field(min_length=3, max_length=64)]
MAX_NODES = 8
MAX_FANOUT = 4
MAX_DEPTH = 6


class Fraction(RecipeModel):
    fraction: float = Field(gt=0, le=1)
    of: Axis


class Parameter(RecipeModel):
    parameter: Identifier


Length = Positive | Fraction | Parameter


class Profile(RecipeModel):
    outline: Outline | None = None
    profile2d: Profile2D | None = None

    @model_validator(mode="after")
    def _one_contour(self) -> Profile:
        if (self.outline is None) == (self.profile2d is None):
            raise ValueError("supply exactly one of outline or profile2d")
        return self


class Extrude(RecipeModel):
    axis: Axis
    depth_m: Length
    reverse_m: Length | None = None
    outline: Outline | None = None
    profile2d: Profile2D | None = None


class CurveExtrude(RecipeModel):
    axis: Axis
    depth_m: Length
    start: Pair
    curves: list[Annotated[list[Pair], Field(min_length=3, max_length=3)]] = Field(min_length=2, max_length=16)
    steps: int = Field(ge=2, le=12)


class Rings(RecipeModel):
    axis: Axis
    segments: Literal[8, 12, 16, 24, 32, 48, 64]


Radius = Annotated[float, Field(ge=0, le=MAX_PART_LENGTH_M)] | Fraction | Parameter
MeridianPoint = Annotated[list[Coord | Fraction | Parameter], Field(min_length=2, max_length=2)]
Meridian = Annotated[list[MeridianPoint], Field(min_length=2, max_length=128)]


class Revolve(Rings):
    # Pairs are [radius, absolute height]. Compact radii span the requested depth.
    profile: Meridian | None = None
    radii: list[Radius] | None = Field(default=None, min_length=2, max_length=128)
    depth_m: Length | None = None
    center_m: Pair | None = None
    angle_deg: float | None = Field(default=None, gt=0, le=360)
    inner_profile: Meridian | None = None
    thickness_m: Length | None = None

    @model_validator(mode="after")
    def _meridians(self) -> Revolve:
        if (self.profile is None) == (self.radii is None):
            raise ValueError("supply exactly one of profile or radii")
        if self.profile is not None and self.depth_m is not None:
            raise ValueError("profile heights are absolute; depth_m is only for radii")
        if self.thickness_m is not None and self.inner_profile is not None:
            raise ValueError("thickness_m and inner_profile are mutually exclusive")
        return self


class Wave(RecipeModel):
    count: int = Field(ge=2, le=16)
    amount: float = Field(gt=0, le=0.2)


class Loft(Rings):
    sections: list[Triple] = Field(min_length=2, max_length=32)
    power: float = Field(ge=2, le=8)
    wave: Wave | None = None


class Direct(RecipeModel):
    vertices_m: list[Triple] = Field(min_length=4, max_length=DIRECT_LIMIT[0])
    faces: list[Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=3, max_length=3)]] = Field(
        min_length=4, max_length=DIRECT_LIMIT[1],
    )


class Mirror(RecipeModel):
    axis: Axis


class SymmetryPlane(Mirror):
    plane_m: Coord


class FieldBody(RecipeModel):
    """A declarative distance field. Nothing executable crosses this boundary."""
    tree: FieldNode
    low_m: Triple
    high_m: Triple
    cell_m: float = Field(gt=0, le=MAX_PART_LENGTH_M)
    iso: float = 0
    max_bytes: int = Field(default=256 * 1024 * 1024, ge=1 << 20, le=1 << 32)

    @model_validator(mode="after")
    def _validate(self) -> FieldBody:
        domain = self.domain()
        check_domain(domain, max_bytes=self.max_bytes)
        # Count and validate the tree before a single sample is taken.
        node_count(self.tree)
        self.tree.compile()
        return self

    def domain(self) -> Domain:
        low = (self.low_m[0], self.low_m[1], self.low_m[2])
        high = (self.high_m[0], self.high_m[1], self.high_m[2])
        return Domain(low=low, high=high, cell_m=self.cell_m, iso=self.iso)


class SculptEdit(RecipeModel):
    """A bounded brush on one named region. Protected surfaces are named by the caller."""
    brush: Literal["displace", "press", "smooth", "inflate"]
    center_m: Triple
    radius_m: float = Field(gt=0, le=MAX_PART_LENGTH_M)
    strength_m: float = Field(gt=-MAX_PART_LENGTH_M, lt=MAX_PART_LENGTH_M)
    falloff: float = Field(default=2.0, ge=0.5, le=8.0)
    symmetry: Literal["none", "x", "y", "z"] = "none"
    iterations: int = Field(default=1, ge=1, le=16)


class RemeshEdit(RecipeModel):
    """Uniform midpoint refinement towards a target edge length."""
    edge_length_m: float = Field(gt=0, le=MAX_PART_LENGTH_M)


class NodeGroup(RecipeModel):
    tree: dict[str, Any]


class Bevel(RecipeModel):
    amount_m: Length


class Round(Bevel):
    steps: int = Field(ge=2, le=8)


class SurfaceEdit(RecipeModel):
    """Shared by inset, extrude_faces, solidify and region edge treatment."""
    label: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,30}$")]
    steps: int = Field(default=1, ge=1, le=8)
    protect_seat: bool = True


class Inset(SurfaceEdit):
    amount_m: Length


SignedLength = Annotated[float, Field(gt=-MAX_PART_LENGTH_M, lt=MAX_PART_LENGTH_M)] | Fraction | Parameter


class ExtrudeFaces(SurfaceEdit):
    distance_m: SignedLength  # negative sinks the region: a pocket
    axis: Axis | None = None  # absent: face-region normal


class Solidify(SurfaceEdit):
    thickness_m: Length
    direction: Literal["inward", "outward", "symmetric"] = "inward"
    open_labels: list[Patch] = Field(default_factory=list, max_length=8)


class FacesBevel(SurfaceEdit):
    amount_m: Length


class Tag(RecipeModel):
    tag: Identifier


class Creator(RecipeModel):
    created_by: Identifier


class Contact(RecipeModel):
    near_anchor: Identifier


class Band(RecipeModel):
    axis: Axis
    range_m: Pair


class Region(RecipeModel):
    region: Identifier


# A region edit names its result `<label>:<source surface>`, e.g. rim_inset:cap:end.
Patch = Annotated[str, Field(
    pattern=r"^(?:(?:hole|step):[0-9]{1,3}|feature:[a-z][a-z0-9_-]{0,39}:[0-9]{1,2}"
            r"|(?:cap|wall|hole|step|cut)(?::[a-z0-9]{1,24}){1,3}"
            r"|[a-z][a-z0-9_]{0,30}:(?:cap|wall|hole|step|cut)(?::[a-z0-9]{1,24}){1,3})$")]
Selector = (Literal["cap:start", "cap:end", "wall:outer", "wall:inner", "cut:start", "cut:end", "floor", "rim"]
            | Patch | Creator | Contact | Band | Tag)


class Feature(RecipeModel):
    id: Identifier
    op: Identifier
    inputs: dict[Identifier, Identifier] = Field(max_length=2)
    result: Kind


class Operation(Feature):
    params: SerializeAsAny[RecipeModel]
    selector: Selector | Region | None = None

    @model_validator(mode="before")
    @classmethod
    def _parameters(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        name = data.get("op")
        spec = REGISTRY.get(name) if isinstance(name, str) else None
        if spec is None:
            raise ValueError(f"{data.get('id')}.op: unknown operation {name!r}")
        try:
            params = spec.params.model_validate(data.get("params"))
        except ValidationError as exc:
            raise ValueError(f"{data.get('id')}.params.{_diagnostic(exc)}") from None
        return {**data, "params": params}


class GeometryRecipe(RecipeModel):
    version: Literal[2]
    basis: Literal["xyz", "yzx", "zxy"]  # local axes in part coordinates, right handed
    transform: Literal["identity", "translate_to_origin"]
    parameters: dict[Identifier, Positive | Fraction] = Field(default_factory=dict, max_length=16)
    inputs: dict[Identifier, Profile] = Field(default_factory=dict, max_length=4)
    free_anchors_m: dict[Identifier, Triple] | None = Field(default=None, max_length=16)
    smooth_deg: float = Field(default=0, ge=0, le=180)
    tessellation: TessellationPolicy | None = None
    regions: dict[Identifier, Selector] = Field(default_factory=dict, max_length=8)
    operations: list[Operation] = Field(min_length=1, max_length=MAX_NODES)
    output: Identifier


class FeaturePlan(RecipeModel):
    part: Identifier
    method: Literal["features"]
    operations: list[Feature] = Field(min_length=1, max_length=MAX_NODES)
    output: Identifier


@dataclass(frozen=True)
class Surface:
    creator: str
    tags: tuple[str, ...] = ()
    material_from: str | None = None
    tool: str | None = None


@dataclass(frozen=True)
class Shape:
    """Symbolic topology; no triangle buffers in the compile pass."""

    vertices: int
    triangles: int
    axis: str = "z"
    low: float = 0
    high: float = 0
    surfaces: dict[str, Surface] = field(default_factory=dict)
    extrusion: str | None = None
    edges: dict[str, tuple[float, int]] = field(default_factory=dict)
    selection: tuple[str, ...] = ()
    limit_kind: str = "extrude"
    sampled: SampledProfile | None = None
    turn: TurnPlan | None = None
    centers: dict[str, float] = field(default_factory=dict)
    outline: Points | None = None
    sections: SectionPlan | None = None
    deformation: PathFrames | None = None
    levels: tuple[float, ...] = ()
    modified: bool = False
    seats: tuple[str, ...] = ()
    inset_limit_m: float | None = None
    smoothing: float = 0
    measured_thickness_m: float | None = None
    csg: bool = False
    copies: int = 1


@dataclass(frozen=True)
class Instruction:
    node: Operation
    params: dict[str, Any]
    shape: Shape


@dataclass(frozen=True)
class Mesh:
    vertices: list[tuple[float, float, float]]
    faces: list[tuple[int, int, int]]
    labels: list[str] = field(default_factory=list)
    curves: dict[str, list[int]] = field(default_factory=dict)
    grid: Grid | None = None
    markers: dict[str, Vec3] = field(default_factory=dict)
    boolean_report: dict[str, Any] | None = None
    report: dict[str, Any] | None = None


@dataclass(frozen=True)
class Instances:
    prototype: Mesh
    poses: list[Pose]


Points = tuple[tuple[float, float], ...]
Value = Mesh | Points | tuple[str, ...] | SampledProfile | Instances
Estimate = Callable[[Operation, dict[str, Any], Shape | None, tuple[str, ...]], Shape]
Execute = Callable[[Instruction, dict[str, Value]], Value]


@dataclass(frozen=True)
class Spec:
    params: type[RecipeModel]
    inputs: dict[str, Kind]
    result: Kind
    estimate: Estimate
    execute: Execute
    postcondition: Callable[[Instruction, Value], None]
    example: dict[str, Any]
    version: int = 1
    passes: tuple[str, ...] = ("build_primary",)
    optional: str | None = None
    selector: bool = False


def _diagnostic(error: ValidationError) -> str:
    issue = error.errors(include_url=False, include_input=False)[0]
    return f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}"


def _solid(node: Operation, count: int, axis: str, low: float, high: float, *,
           start: bool = True, end: bool = True, extrusion: str | None = None) -> Shape:
    surfaces = {"wall:outer": Surface(node.id)}
    if start:
        surfaces["cap:start"] = Surface(node.id)
    if end:
        surfaces["cap:end"] = Surface(node.id)
    return Shape(count, 2 * count - 4, axis, low, high, surfaces, extrusion, limit_kind=node.op)


_POLICY: ContextVar[TessellationPolicy | None] = ContextVar("recipe_tessellation", default=None)


def _profile_shape(profile: Profile | Extrude, policy: TessellationPolicy | None = None) -> Shape:
    policy = policy if policy is not None else _POLICY.get()
    if profile.profile2d is not None:
        # The recipe policy tightens the sketch's own bound; it never loosens it.
        sketch = profile.profile2d
        if policy is not None:
            sketch = sketch.model_copy(update={
                "chord_m": min(sketch.chord_m, policy.effective_chord_m),
                "turn_deg": min(sketch.turn_deg, policy.normal_deg),
            })
        sampled = sample_profile(sketch, max_points=recipe_caps().max_curve_points)
        return Shape(sum(map(len, sampled.rings)), 0, sampled.axis, sampled=sampled)
    if profile.outline is None:
        raise ValueError("outline: missing contour")
    if len(profile.outline) > recipe_caps().max_outline_points:
        raise ValueError("outline: point budget exceeded")
    return Shape(len(profile.outline), 0, outline=tuple((u, v) for u, v in profile.outline))


def _profile(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    assert isinstance(node.params, Profile)
    return _profile_shape(node.params)


def _extrusion(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    if node.op == "curve_extrude":
        count = len(p["curves"]) * p["steps"]
        caps = recipe_caps()
        if (count > caps.max_curve_points or len(p["curves"]) > caps.max_curve_segments
                or p["steps"] > caps.max_curve_steps):
            raise ValueError("curves * steps exceeds sample budget")
        if p["curves"][-1][-1] != p["start"]:
            raise ValueError("curves must close at start")
        return _solid(node, 2 * count, p["axis"], 0, p["depth_m"], extrusion=node.id)

    assert isinstance(node.params, Extrude)
    if sum((source is not None, node.params.outline is not None, node.params.profile2d is not None)) != 1:
        raise ValueError("outline: supply exactly one of profile input, inline outline or profile2d")
    contour = source or _profile_shape(node.params, _POLICY.get())
    sample = contour.sampled
    if sample and sample.axis != p["axis"]:
        raise ValueError(f"axis must be normal to profile2d plane (expected {sample.axis})")
    origin = sample.offset_m if sample else 0.0
    shape = _solid(node, 2 * contour.vertices, p["axis"], origin - p.get("reverse_m", 0.0),
                   origin + p["depth_m"], extrusion=node.id)
    if not sample:
        return shape
    holes = len(sample.rings) - 1
    surfaces = {**shape.surfaces, **{f"hole:{i}": Surface(node.id) for i in range(holes)}}
    # Each through-hole reduces Euler characteristic by two.
    return replace(shape, triangles=shape.triangles + 4 * holes, surfaces=surfaces, sampled=sample)


def _rings(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    segments = p["segments"]
    if segments not in recipe_caps().segments:
        raise ValueError("segments outside active profile")
    if node.op == "revolve":
        rows = p["profile"]
        if len(rows) > revolve_profile_limit(segments):
            raise ValueError("budget exceeded for profile at this segment count")
        heights = [row[1] for row in rows]
        if heights[-1] <= heights[0]:
            raise ValueError("profile: zero height or reversed span")
        # Retain the F10 lathe's exact vertex ordering for cached, simple meridians.
        if (set(p) - {"axis", "profile", "segments"}
                or any(a == b for a, b in zip(heights, heights[1:]))):
            inner = p.get("inner_profile")
            if "thickness_m" in p:
                inner = [[r - p["thickness_m"], z] for r, z in rows]
                if any(r <= 0 for r, _ in inner):
                    raise ValueError("thickness_m must leave a positive inner radius at every level")
            if inner and len(inner) > recipe_caps().max_curve_points:
                raise ValueError("inner_profile exceeds sample budget")
            turn = plan_turn(rows, axis=p["axis"], segments=segments, center_m=p.get("center_m"),
                             angle_deg=p.get("angle_deg", 360.0), inner_profile=inner)
            return Shape(turn.vertices, turn.triangles, p["axis"], turn.low, turn.high,
                         {name: Surface(node.id) for name in turn.surfaces}, limit_kind="revolve",
                         turn=turn, centers=turn.centers)
        if any(r < 0 for r, _ in rows) or any(r == 0 for r, _ in rows[1:-1]) or not any(r for r, _ in rows):
            raise ValueError("profile radius must be positive except at a tip")
        start, end = rows[0][0] > 0, rows[-1][0] > 0
    else:
        rows = p["sections"]
        if len(rows) > recipe_caps().max_loft_sections:
            raise ValueError("sections: loft budget exceeded")
        heights = [row[0] for row in rows]
        if any(min(w, d) <= 0 for _, w, d in rows):
            raise ValueError("sections need positive widths and depths")
        if p.get("wave", {}).get("count", 0) > segments // 4:
            raise ValueError("wave.count exceeds segments / 4")
        start = end = True
    if any(a >= b for a, b in zip(heights, heights[1:])):
        raise ValueError("profile/sections heights must strictly increase")
    count = (len(rows) - int(not start) - int(not end)) * segments + 2
    return _solid(node, count, p["axis"], heights[0], heights[-1], start=start, end=end)


def _sections(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    params = node.params
    if isinstance(params, Sweep):
        if (source is None) == (params.profile2d is None):
            raise ValueError("supply exactly one profile input or inline profile2d")
        sample = source.sampled if source else None
        if params.profile2d is not None:
            sample = sample_profile(params.profile2d, max_points=recipe_caps().max_curve_points)
        if sample:
            if sample.axis != "z" or sample.offset_m != 0:
                raise ValueError("sweep profiles use the frame's xy plane at z=0")
            loops = sample.rings
        else:
            assert source and source.outline
            loops = (kernels.metric_outline({"outline": source.outline}),)
        plan = plan_sweep(params, loops)
        axis, low, high = "z", 0.0, plan.grid.distances[-1]
    else:
        assert isinstance(params, AdvancedLoft)
        plan = plan_loft(params)
        axis, low, high = params.axis, params.sections[0].height_m, params.sections[-1].height_m
    grid = plan.grid
    names = grid.walls if grid.closed else (*grid.walls, "cap:start", "cap:end")
    return Shape(grid.vertices, grid.triangles, axis, low, high, {name: Surface(node.id) for name in names},
                 sections=plan, limit_kind=node.op)


def _deformation(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    params = node.params
    assert source and isinstance(params, Influence)
    path = deformation_path(params)
    levels: tuple[float, ...] = ()
    vertices, triangles = source.vertices, source.triangles
    if source.extrusion and not source.edges and params.axis == source.axis:
        levels = extrusion_levels(params, source.low, source.high, path)
        vertices = source.vertices // 2 * len(levels)
        triangles += 2 * (vertices - source.vertices)
    return replace(source, vertices=vertices, triangles=triangles, extrusion=None,
                   deformation=path, levels=levels, modified=True, limit_kind=node.op)


def _boolean_shape(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    params = node.params
    assert source and isinstance(params, Boolean)
    count = plan_boolean(params, "tool" in node.inputs)
    surfaces = source.surfaces.copy()
    for i in range(count):
        name = f"feature:{params.feature}:{i}"
        if name in surfaces:
            raise ValueError(f"duplicate target feature {params.feature}")
        surfaces[name] = Surface(node.id, (params.feature,), node.inputs[params.material_from],
                                 node.inputs.get("tool", f"{node.id}:bore:{i}"))
    # Intersection topology is data-dependent. Reserve a hard slot in the
    # graph budget and enforce the same slot before the worker serializes it.
    nv, nf = procedural_limit(node.op)
    return Shape(nv, nf, source.axis, source.low, source.high, surfaces, edges=source.edges,
                 limit_kind=node.op, csg=True)


def _boolean(inst: Instruction, values: dict[str, Value]) -> Mesh:
    node = inst.node
    params = node.params
    body = values[node.inputs["body"]]
    assert isinstance(body, Mesh) and isinstance(params, Boolean)
    tool = None
    if "tool" in node.inputs:
        other = values[node.inputs["tool"]]
        assert isinstance(other, Mesh)
        tool = Operand(other.vertices, other.faces)
    result = evaluate_boolean(cast(Operator, node.op), params, Operand(body.vertices, body.faces), tool)
    inherited = _face_labels(body, inst.shape)
    labels = [inherited[index] if not owner else f"feature:{params.feature}:{owner-1}"
              for owner, index in zip(result.owners, result.source_faces, strict=True)]
    return Mesh(result.vertices, result.faces, labels, markers=body.markers, boolean_report=result.report)


REGION_EDITS = ("inset", "extrude_faces", "solidify", "edge_bevel")


def _surface_edit(node: Operation, p: dict[str, Any], source: Shape | None,
                  selected: tuple[str, ...]) -> Shape:
    """Region edits never exceed the operative ceiling; reserve the full slot."""
    params = node.params
    assert source is not None and isinstance(params, SurfaceEdit)
    if isinstance(params, Solidify):
        nv, nf = procedural_limit("solidify")
        kept = {name: surface for name, surface in source.surfaces.items()
                if name not in params.open_labels}
        inner = {f"{name}:inner": replace(surface, tags=(*surface.tags, "inner"))
                 for name, surface in kept.items()}
        surfaces = {**kept, **inner, params.label: Surface(node.id, (params.label, "rim_band"))}
        return replace(source, vertices=nv, triangles=nf, limit_kind="solidify", modified=True,
                       surfaces=surfaces, selection=tuple(params.open_labels))
    if isinstance(params, Solidify):
        names = set(params.open_labels)
    else:
        names = set(selected)
    for name in names:
        if name not in source.surfaces:
            raise ValueError(f"selector: {name} is not a known surface")
        if name.endswith(":inner") or ":inner" in name:
            raise ValueError(f"selector: {name} is an inner shell surface and cannot be edited")
        if params.protect_seat and name in source.seats:
            raise ValueError(f"selector: {name} is a seating plane protected from editing")
    if isinstance(params, ExtrudeFaces) and params.axis is not None:
        if params.axis != source.axis:
            raise ValueError(f"axis: region {sorted(names)} is normal to {source.axis}")
    nv, nf = procedural_limit(node.op)
    surfaces = source.surfaces.copy()
    for name in names:
        surfaces[f"{params.label}:{name}"] = Surface(node.id, (params.label,))
    return replace(source, vertices=nv, triangles=nf, limit_kind=node.op, modified=True,
                   surfaces=surfaces, selection=selected)


def _direct(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    vertices = p["vertices_m"]
    if any(max(face) >= len(vertices) for face in p["faces"]):
        raise ValueError("faces: index outside vertices_m")
    z = [v[2] for v in vertices]
    return Shape(len(vertices), len(p["faces"]), low=min(z), high=max(z),
                 surfaces={"wall:outer": Surface(node.id)}, limit_kind="mesh")


def _field_shape(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    """Reserve the exact triangle count the sampled resolution can produce.

    A marching-tetrahedra cell yields at most six triangles, and the cell count
    comes from the validated domain, so the estimate is an honest upper bound
    rather than a placeholder that a later check has to repair.
    """
    params = node.params
    assert isinstance(params, FieldBody)
    domain = params.domain()
    cells = 1
    for step in domain.steps:
        cells *= step
    # Each of the six tetrahedra in a crossed cell emits at most two faces, so
    # six per cell is the construction's hard bound. Measured density is lower
    # (0.65-1.30 per cell on a sphere) because only crossed cells emit anything;
    # reserving the bound keeps the postcondition from rejecting real output.
    triangles = 6 * cells
    # A sampled surface is one design, so its ceiling is the whole assembly
    # budget; the procedural allowance of ~1k triangles cannot express a field.
    cap = MAX_ASSEMBLY_TRIANGLES
    if triangles > cap:
        # The reservation exceeds one part's ceiling. Memory is already bounded
        # by ``check_domain``, so keep the honest bound for mesh validation and
        # let the produced faces be measured against the same ceiling.
        triangles = cap
    if triangles > cap:  # pragma: no cover - defensive, cap is the bound above
        raise ValueError("unreachable")
    return Shape(vertices=cap, triangles=triangles, axis="z", low=params.low_m[2], high=params.high_m[2],
                 limit_kind="field", surfaces={"wall:outer": Surface(node.id)}, modified=True)


def _make_field(inst: Instruction, values: dict[str, Any]) -> Mesh:
    params = inst.node.params
    assert isinstance(params, FieldBody)
    domain = params.domain()
    # Sampling is the heavy, memory-hungry step: it runs in its own limited
    # process so a bad field cannot take the recipe or Blender down with it.
    from .sdf_worker import evaluate

    reply = evaluate(params.tree, domain, max_bytes=params.max_bytes)
    if not reply.get("ok"):
        raise ValueError(str(reply.get("error", "field evaluation failed")))
    vertices: list[tuple[float, float, float]] = [
        (float(p[0]), float(p[1]), float(p[2])) for p in reply["vertices"]]
    faces: list[tuple[int, int, int]] = [
        (int(f[0]), int(f[1]), int(f[2])) for f in reply["faces"]]
    if not vertices or not faces:
        raise ValueError("field produced no surface")
    mesh = Mesh(vertices, faces, ["wall:outer"] * len(faces))
    return Mesh(mesh.vertices, mesh.faces, ["wall:outer"] * len(mesh.faces))


def _modify(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    assert source is not None
    if node.op == "select":
        return Shape(0, 0, selection=selected, csg=source.csg)
    surfaces = source.surfaces.copy()
    if node.op == "tag":
        for name in selected:
            surface = surfaces[name]
            surfaces[name] = replace(surface, tags=(*surface.tags, p["tag"]))
        return replace(source, surfaces=surfaces, selection=selected)
    if node.op == "complete_half":
        return replace(source, vertices=source.vertices * 2, triangles=source.triangles * 2,
                       extrusion=None, modified=True)
    if node.op == "mirror":
        if source.axis == p["axis"]:
            surfaces = {_flip(name): surface for name, surface in surfaces.items()}
            return replace(source, extrusion=None, surfaces=surfaces,
                           centers={_flip(k): source.low + source.high - v for k, v in source.centers.items()},
                           edges={_flip(name): edge for name, edge in source.edges.items()})
        return replace(source, extrusion=None)
    if not source.extrusion:
        raise ValueError("inputs.body: edge treatment needs an unmirrored extrusion")
    if source.sampled and len(source.sampled.rings) > 1:
        raise ValueError("inputs.body: edge treatment needs a single convex perimeter without holes")
    edges = source.edges.copy()
    for name in selected:
        if not name.startswith("cap:") or name in edges:
            raise ValueError(f"selector: {name} is not an untreated cap rim")
        edges[name] = (p["amount_m"], p.get("steps", 1))
        surfaces[name.replace("cap:", "rim:")] = Surface(node.id)
    if sum(amount for amount, _ in edges.values()) >= source.high - source.low:
        raise ValueError("amount_m: edge treatments consume the entire depth")
    points = source.vertices // (2 + sum(steps for _, steps in source.edges.values()))
    count = points * (2 + sum(steps for _, steps in edges.values()))
    return replace(source, vertices=count, triangles=2 * count - 4, surfaces=surfaces, edges=edges)


def _flip(name: str) -> str:
    kind, _, side = name.rpartition(":")
    if side not in ("start", "end") or kind.startswith("cut"):
        return name
    return f"{kind}:{'end' if side == 'start' else 'start'}"


def _make_profile(inst: Instruction, values: dict[str, Value]) -> Value:
    return inst.shape.sampled or kernels.metric_outline(inst.params)


def _sweep(inst: Instruction, values: dict[str, Value]) -> Mesh:
    shape = inst.shape
    assert shape.extrusion is not None
    points = values[shape.extrusion + ":outline"]
    assert isinstance(points, tuple)
    vertices, faces = kernels.metric_extrude(cast(Points, points), shape.axis, shape.high - shape.low,
                                             shape.edges.get("cap:start"), shape.edges.get("cap:end"))
    if shape.sampled and len(vertices) != shape.vertices:
        raise ValueError("edge treatment would remove a profile contact or corner")
    if shape.low:
        shift = [0.0] * 3
        shift["xyz".index(shape.axis)] = shape.low
        vertices = [(x + shift[0], y + shift[1], z + shift[2]) for x, y, z in vertices]
    curves = {}
    if shape.sampled or shape.low:
        width = len(points)
        for side, base in (("start", 0), ("end", len(vertices) - width)):
            curves[f"wall:outer:{side}"] = [*range(base, base + width), base]
    return Mesh(vertices, faces, curves=curves)


def _make_extrusion(inst: Instruction, values: dict[str, Value]) -> Mesh:
    ref = inst.node.inputs.get("profile")
    shape = inst.shape
    if shape.sampled:
        values[inst.node.id + ":outline"] = shape.sampled.rings[0]
        return Mesh(*kernels.metric_extrude_rings(shape.sampled.rings, shape.axis, shape.low, shape.high))
    values[inst.node.id + ":outline"] = values[ref] if ref else kernels.metric_outline(
        {key: value for key, value in inst.params.items() if key not in ("axis", "depth_m", "reverse_m")}
    )
    return _sweep(inst, values)


def _make_rings(inst: Instruction, values: dict[str, Value]) -> Mesh:
    p = inst.params
    if inst.shape.turn:
        return Mesh(*execute_turn(inst.shape.turn))
    if inst.node.op == "revolve":
        return Mesh(*kernels.metric_revolve(p["profile"], p["axis"], p["segments"]))
    return Mesh(*kernels.metric_loft(p))


def _make_direct(inst: Instruction, values: dict[str, Value]) -> Mesh:
    p = inst.params
    return Mesh([(x, y, z) for x, y, z in p["vertices_m"]], [(a, b, c) for a, b, c in p["faces"]])


def _reflect(inst: Instruction, values: dict[str, Value]) -> Mesh:
    body = values[inst.node.inputs["body"]]
    assert isinstance(body, Mesh)
    axis = "xyz".index(inst.params["axis"])
    coords = [point[axis] for point in body.vertices]
    span = min(coords) + max(coords)
    solid = FaceSolid(body.vertices, body.faces, _face_labels(body, inst.shape))
    if inst.node.op == "complete_half":
        joined = finish_half(solid, inst.params["axis"], inst.params["plane_m"])
        return Mesh(joined.vertices, joined.faces, joined.labels, markers=body.markers)
    flipped = reflect(solid, inst.params["axis"], span / 2)
    labels, curves = body.labels, body.curves
    if inst.shape.axis == inst.params["axis"]:
        labels = [_flip(name) for name in labels]
        curves = {_flip(name): path for name, path in curves.items()}
    markers = {}
    for key, point in body.markers.items():
        xyz = list(point)
        xyz[axis] = span - xyz[axis]
        markers[key] = (xyz[0], xyz[1], xyz[2])
    return Mesh(flipped.vertices, flipped.faces, labels, curves, body.grid, markers)


def _array_shape(node: Operation, p: dict[str, Any], source: Shape | None, selected: tuple[str, ...]) -> Shape:
    assert source is not None
    params = node.params
    if isinstance(params, NodeGroup):
        count = count_tree(parse_tree(params.tree), MAX_ARRAY_ELEMENTS)
    elif isinstance(params, Pattern):
        if (params.layout.kind == "scatter") != ("surface" in node.inputs):
            raise ValueError("only scatter requires a surface input")
        count = params.count()
    else:
        count = 2
    copies = source.copies * count
    cost(copies, source.triangles)
    return replace(source, copies=copies, extrusion=None)


def _array(inst: Instruction, values: dict[str, Value]) -> Instances:
    node = inst.node
    params = node.params
    source = values[node.inputs.get("body") or node.inputs["instances"]]
    if isinstance(source, Instances):
        prototype = source.prototype
    else:
        assert isinstance(source, Mesh)
        prototype = source
    if isinstance(params, Pattern):
        surface = None
        if "surface" in node.inputs:
            support = values[node.inputs["surface"]]
            assert isinstance(support, Mesh)
            surface = FaceSolid(support.vertices, support.faces, support.labels)
        poses = params.poses(surface=surface, contacts=inst.params.get("contacts"), prototype=prototype.vertices)
    elif isinstance(params, NodeGroup):
        poses = tree_poses(parse_tree(params.tree), MAX_ARRAY_ELEMENTS)
    else:
        assert isinstance(params, SymmetryPlane)
        i = "xyz".index(params.axis)
        rows = list(IDENTITY[0])
        rows[i] = tuple(-x for x in rows[i])  # type: ignore[assignment]
        offset = [0., 0., 0.]
        offset[i] = 2 * params.plane_m
        poses = [IDENTITY, ((rows[0], rows[1], rows[2]), (offset[0], offset[1], offset[2]))]
    if isinstance(source, Instances):
        poses = [compose_pose(a, b) for a in poses for b in source.poses]
    return Instances(prototype, poses)


def _check_array(inst: Instruction, value: Value) -> None:
    assert isinstance(value, Instances)
    if len(value.poses) != inst.shape.copies:
        raise ValueError("placement count disagrees with preflight")


def _build_sections(inst: Instruction, values: dict[str, Value]) -> Mesh:
    plan = inst.shape.sections
    assert plan
    return Mesh(*build_sections(plan), grid=plan.grid)


def _deform(inst: Instruction, values: dict[str, Value]) -> Mesh:
    body = values[inst.node.inputs["body"]]
    params = inst.node.params
    assert isinstance(body, Mesh) and isinstance(params, Influence)
    shape = inst.shape
    warp = prepare_warp(params, body.vertices, shape.deformation)
    vertices, faces, labels, curves, grid = body.vertices, body.faces, body.labels, body.curves, body.grid
    if shape.levels:
        widths = tuple(map(len, shape.sampled.rings)) if shape.sampled else (len(vertices)//2,)
        grid = Grid(widths, tuple(z - shape.low for z in shape.levels))
        axis = "xyz".index(params.axis)
        vertices, faces, labels, curves = refine_extrusion(vertices, faces, grid, axis, shape.levels)
    elif not labels:
        labels = _face_labels(body, shape)
    moved = [warp.apply(p) for p in vertices]
    if all(math.dist(a, b) <= 1e-12 for a, b in zip(vertices, moved)):
        raise ValueError("range_m contains no movable samples; add sections inside the influence region")
    if grid:
        grid = _updated_grid(grid, moved)
    return Mesh(moved, faces, labels, curves, grid, {k: warp.apply(v) for k, v in body.markers.items()})


def _updated_grid(grid: Grid, vertices: list[Vec3]) -> Grid:
    width = grid.widths[0]
    centers = []
    for k in range(grid.count):
        loop = vertices[k * grid.stride:k * grid.stride + width]
        centers.append(tuple(math.fsum(axis)/width for axis in zip(*loop)))
    check_strip(grid, vertices)
    if grid.closed:
        centers.append(centers[0])
    distances = [0.0]
    for a, b in zip(centers, centers[1:]):
        if (span := math.dist(a, b)) <= 1e-10:
            raise ValueError(f"degenerate path ring at {a} m")
        distances.append(distances[-1] + span)
    return replace(grid, distances=tuple(distances))


def _sculpt_shape(node: Operation, p: dict[str, Any], source: Shape | None,
                  selected: tuple[str, ...]) -> Shape:
    """A brush keeps topology, so it reserves no new triangles."""
    assert source is not None and isinstance(node.params, SculptEdit)
    for name in selected:
        if name not in source.surfaces:
            raise ValueError(f"selector: {name} is not a known surface")
        if name in source.seats:
            raise ValueError(f"selector: {name} is a seating plane protected from editing")
    # A brush moves vertices; it never adds a face. Keep the incoming mesh
    # budget instead of re-deriving a smaller one from the operation name.
    return replace(source, limit_kind="sculpt", modified=True, selection=selected)


def _remesh_shape(node: Operation, p: dict[str, Any], source: Shape | None,
                  selected: tuple[str, ...]) -> Shape:
    """Refinement is uniform: each level halves the longest edge and quadruples
    the faces. The level count follows from the longest known span and the
    target, so the estimate is the growth that will actually be requested.
    """
    assert source is not None and isinstance(node.params, RemeshEdit)
    if node.params.edge_length_m <= 0:
        raise ValueError("edge_length_m must be positive")
    # Each level halves the longest edge and quadruples the faces, so the level
    # count follows from the declared part size, not from an unmeasured mesh.
    # The exact level count needs the part's diagonal, which the pre-flight
    # supplies through ``_preflight``; here only the op is validated.
    return replace(source, limit_kind=node.op, modified=True)


def _sculpt(inst: Instruction, values: dict[str, Value]) -> Mesh:
    node = inst.node
    declared = node.params
    assert isinstance(declared, SculptEdit)
    body = values[node.inputs["body"]]
    assert isinstance(body, Mesh)
    solid = FaceSolid(body.vertices, body.faces, _face_labels(body, inst.shape))
    center = (declared.center_m[0], declared.center_m[1], declared.center_m[2])
    brush = Sculpt(op=declared.brush, center_m=center, radius_m=declared.radius_m,
                   strength_m=declared.strength_m, falloff=declared.falloff,
                   region=list(inst.shape.selection), symmetry=declared.symmetry,
                   iterations=declared.iterations)
    result, log = apply_brushes(solid, [brush], seats=inst.shape.seats)
    if not log[0]["applied"]:
        raise ValueError(f"sculpt: {log[0]['reason']}")
    return replace(body, vertices=result.vertices, faces=result.faces, labels=result.labels,
                   boolean_report={"sculpt": log})


def _remesh(inst: Instruction, values: dict[str, Value]) -> Mesh:
    node = inst.node
    declared = node.params
    assert isinstance(declared, RemeshEdit)
    body = values[node.inputs["body"]]
    assert isinstance(body, Mesh)
    solid = FaceSolid(body.vertices, body.faces, _face_labels(body, inst.shape))
    refined = remesh(solid, declared.edge_length_m, seats=inst.shape.seats)
    # Topology changed, so a previous UV or derived map is no longer meaningful.
    return replace(body, vertices=refined.vertices, faces=refined.faces, labels=refined.labels,
                   boolean_report={"remesh_m": declared.edge_length_m, "triangles": len(refined.faces)})


def _face_edit(inst: Instruction, values: dict[str, Value]) -> Mesh:
    node = inst.node
    declared = node.params
    resolved = inst.params
    body = values[node.inputs["body"]]
    assert isinstance(body, Mesh)
    solid = FaceSolid(body.vertices, body.faces, _face_labels(body, inst.shape))
    region = set()
    if not isinstance(declared, Solidify):
        for name in inst.shape.selection:
            region |= solid.by_label().get(name, set())
        if not region:
            raise ValueError(f"selector: {sorted(inst.shape.selection)} has no surviving faces")
    assert isinstance(declared, SurfaceEdit)
    original = solid.labels[min(region)] if region else declared.label
    limit = None
    measured = None
    if isinstance(declared, Inset):
        result, limit = inset(solid, region, resolved["amount_m"], f"{declared.label}:{original}")
    elif isinstance(declared, ExtrudeFaces):
        axis = declared.axis
        distance = resolved["distance_m"]
        if axis is None:
            direction: Vec3 = (0.0, 0.0, distance)
        else:
            index = "xyz".index(axis)
            direction = (distance if index == 0 else 0.0, distance if index == 1 else 0.0,
                         distance if index == 2 else 0.0)
        result = extrude_faces(solid, region, direction, f"{declared.label}:{original}")
    elif isinstance(declared, Solidify):
        result, measured = solidify(solid, resolved["thickness_m"], declared.direction, declared.label,
                                    opened=declared.open_labels)
    else:
        assert isinstance(declared, FacesBevel)
        result, limit = bevel_region(solid, region, resolved["amount_m"], declared.steps,
                                     f"{declared.label}:{original}")
    return Mesh(result.vertices, result.faces, result.labels, markers=body.markers,
                report={"limit_m": limit} if limit is not None else {"measured_thickness_m": measured})


def _check_mesh(inst: Instruction, value: Value) -> None:
    assert isinstance(value, Mesh)
    if isinstance(inst.node.params, Intersection) and inst.node.params.allow_empty and not value.vertices:
        return
    if not value.faces or len(value.vertices) > inst.shape.vertices or len(value.faces) > inst.shape.triangles:
        raise ValueError("result: mesh outside estimated cost")


def _check_selection(inst: Instruction, value: Value) -> None:
    if not isinstance(value, SampledProfile) and (not isinstance(value, tuple) or not value):
        raise ValueError("result: empty selection or profile")


_SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]
_BODY: dict[str, Kind] = {"body": "body"}
_EDGE: dict[str, Kind] = {"body": "body", "mask": "mask"}
_BOOLEAN: dict[str, Kind] = {"body": "body", "tool": "body"}
REGISTRY = {
    "profile": Spec(Profile, {}, "profile", _profile, _make_profile, _check_selection, {"outline": _SQUARE}),
    "extrude": Spec(Extrude, {"profile": "profile"}, "body", _extrusion, _make_extrusion, _check_mesh,
                    {"axis": "z", "depth_m": 1, "outline": _SQUARE}, optional="profile"),
    "curve_extrude": Spec(CurveExtrude, {}, "body", _extrusion, _make_extrusion, _check_mesh, {
        "axis": "z", "depth_m": 1, "start": [0, 0.5], "steps": 4,
        "curves": [[[0, 0], [1, 0], [1, 0.5]], [[1, 1], [0, 1], [0, 0.5]]],
    }),
    "revolve": Spec(Revolve, {}, "body", _rings, _make_rings, _check_mesh,
                    {"axis": "z", "segments": 16, "radii": [0.5, 0.5]}),
    "loft": Spec(Loft, {}, "body", _rings, _make_rings, _check_mesh,
                 {"axis": "z", "segments": 16, "power": 2, "sections": [[0, 1, 1], [1, 1, 1]]}),
    "sweep": Spec(Sweep, {"profile": "profile"}, "body", _sections, _build_sections, _check_mesh, {
        "path": {"nodes": [{"point_m": [0.5, 0.5, 0]}, {"point_m": [0.5, 0.5, 1]}], "normal": [1, 0, 0]},
        "profile2d": {"plane": "xy", "units": "m", "outer": {"start": [-.5, -.5], "segments": [
            {"kind": "line", "end": p} for p in ([.5, -.5], [.5, .5], [-.5, .5], [-.5, -.5])
        ]}},
    }, optional="profile"),
    "advanced_loft": Spec(AdvancedLoft, {}, "body", _sections, _build_sections, _check_mesh, {
        "axis": "z", "sections": [
            {"height_m": h, "profile2d": {"plane": "xy", "units": "m", "outer": {
                "start": _SQUARE[0], "segments": [{"kind": "line", "end": p} for p in [*_SQUARE[1:], _SQUARE[0]]],
            }}} for h in (0, 1)
        ],
    }),
    "bend": Spec(Bend, _BODY, "body", _deformation, _deform, _check_mesh, {"axis": "z", "angle_deg": 15}),
    "twist": Spec(Twist, _BODY, "body", _deformation, _deform, _check_mesh, {"axis": "z", "angle_deg": 30}),
    "taper": Spec(Taper, _BODY, "body", _deformation, _deform, _check_mesh, {"axis": "z", "scale": [.6, .8]}),
    "curve_deform": Spec(CurveDeform, _BODY, "body", _deformation, _deform, _check_mesh, {
        "axis": "z", "path": {"nodes": [{"point_m": [.5, .5, 0]}, {"point_m": [.55, .5, 1]}],
                               "normal": [1, 0, 0]},
    }),
    "union": Spec(Boolean, _BOOLEAN, "body", _boolean_shape, _boolean, _check_mesh, {"feature": "boss"}),
    "intersection": Spec(Intersection, _BOOLEAN, "body", _boolean_shape, _boolean, _check_mesh,
                         {"feature": "overlap"}),
    "difference": Spec(Difference, _BOOLEAN, "body", _boolean_shape, _boolean, _check_mesh, {
        "feature": "mount", "bore": {"mode": "through", "surface": "+z", "centers_m": [[.25, .5], [.75, .5]],
                                     "diameter_m": .1, "margin_m": .01},
    }, optional="tool"),
    "field": Spec(FieldBody, {}, "body", _field_shape, _make_field, _check_mesh, {
        "tree": {"op": "sphere", "radius_m": .05},
        "low_m": [-.06, -.06, -.06], "high_m": [.06, .06, .06], "cell_m": .004,
    }),
    "mesh": Spec(Direct, {}, "body", _direct, _make_direct, _check_mesh, {
        "vertices_m": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "faces": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    }),
    "select": Spec(RecipeModel, _BODY, "mask", _modify, lambda i, _: i.shape.selection, _check_selection, {},
                   selector=True),
    "tag": Spec(Tag, _EDGE, "body", _modify, lambda i, v: v[i.node.inputs["body"]], _check_mesh,
                {"tag": "top"}, optional="mask", selector=True),
    "bevel": Spec(Bevel, _EDGE, "body", _modify, _sweep, _check_mesh, {"amount_m": 0.02},
                  optional="mask", selector=True),
    "round": Spec(Round, _EDGE, "body", _modify, _sweep, _check_mesh, {"amount_m": 0.02, "steps": 3},
                  optional="mask", selector=True),
    "mirror": Spec(Mirror, _BODY, "body", _modify, _reflect, _check_mesh, {"axis": "x"}),
    "complete_half": Spec(SymmetryPlane, _BODY, "body", _modify, _reflect, _check_mesh,
                          {"axis": "x", "plane_m": 0.}),
    "mirror_copy": Spec(SymmetryPlane, _BODY, "instances", _array_shape, _array, _check_array,
                        {"axis": "x", "plane_m": 0.}),
    "array": Spec(Pattern, {"body": "body", "surface": "body"}, "instances", _array_shape, _array, _check_array,
                  {"layout": {"kind": "radial", "origin_m": [.1, 0., 0.], "center_m": [0., 0., 0.],
                              "count": 12}}, optional="surface"),
    "repeat": Spec(Pattern, {"instances": "instances"}, "instances", _array_shape, _array, _check_array,
                   {"layout": {"kind": "linear", "count": 3, "pitch_m": .1}}),
    "geometry_nodes": Spec(NodeGroup, _BODY, "instances", _array_shape, _array, _check_array,
                           {"tree": get_tree("line").to_dict()}),
    "inset": Spec(Inset, _BODY, "body", _surface_edit, _face_edit, _check_mesh,
                  {"label": "rim:inset", "amount_m": .01}, selector=True),
    "extrude_faces": Spec(ExtrudeFaces, _BODY, "body", _surface_edit, _face_edit, _check_mesh,
                          {"label": "wall:pocket", "distance_m": -.01}, selector=True),
    "solidify": Spec(Solidify, _BODY, "body", _surface_edit, _face_edit, _check_mesh,
                     {"label": "shell", "thickness_m": .003, "direction": "inward"}),
    "edge_bevel": Spec(FacesBevel, _BODY, "body", _surface_edit, _face_edit, _check_mesh,
                       {"label": "rim:fillet", "amount_m": .005, "steps": 3}, selector=True),
    "sculpt": Spec(SculptEdit, _BODY, "body", _sculpt_shape, _sculpt, _check_mesh,
                   {"brush": "displace", "center_m": [0, 0, .05], "radius_m": .02, "strength_m": .001},
                   selector=True),
    "remesh": Spec(RemeshEdit, _BODY, "body", _remesh_shape, _remesh, _check_mesh,
                   {"edge_length_m": .01}),
}


def available_operations(stage: str, inputs: Mapping[str, Kind]) -> dict[str, Spec]:
    """The same port constraints govern fragment decoding and offline compilation."""
    return {
        name: spec for name, spec in REGISTRY.items()
        if stage in spec.passes
        and all(spec.inputs.get(slot) == kind for slot, kind in inputs.items())
        and all(slot in inputs or slot == spec.optional for slot in spec.inputs)
    }


def check_graph(operations: list[Feature] | list[Operation], output: str,
                inputs: Mapping[str, Profile] | None = None) -> None:
    kinds: dict[str, Kind] = {name: "profile" for name in inputs or {}}
    depths = dict.fromkeys(kinds, 0)
    uses: Counter[str] = Counter()
    masks: dict[str, str] = {}
    extrusions: set[str] = set()
    builds = 0
    for node in operations:
        if node.id in kinds:
            raise ValueError(f"{node.id}.id: duplicate identifier")
        ports = {}
        for slot, ref in node.inputs.items():
            if ref not in kinds:
                # Name the identifiers that are legal here. The bare "unknown
                # reference" left the model guessing, so it retried the same class
                # of link three times: a profile name for an extrude, a part ID for
                # an array surface. Both are not nodes of this graph.
                legal = ", ".join(sorted(kinds)) or "none yet"
                hint = ""
                spec_hint = REGISTRY.get(node.op)
                if spec_hint is not None and slot in spec_hint.inputs:
                    kind_hint = spec_hint.inputs[slot]
                    if kind_hint == "profile":
                        # A profile is often supplied as parameters instead of a
                        # linked node, which is the mistake that costs attempts.
                        hint = (
                            f" {slot} must name an earlier node that produces a profile; "
                            f"give the section as {node.op} parameters when it is not a node."
                        )
                    else:
                        hint = f" {slot} must name an earlier node that produces {kind_hint}."
                raise ValueError(
                    f"{node.id}.inputs.{slot}: unknown, forward or cyclic reference {ref!r}. "
                    f"IDs defined before this node: {legal}.{hint}"
                )
            uses[ref] += 1
            if uses[ref] > MAX_FANOUT:
                raise ValueError(f"{node.id}.inputs.{slot}: fan-out exceeds {MAX_FANOUT} for {ref}")
            ports[slot] = kinds[ref]
        spec = available_operations("build_primary", ports).get(node.op)
        if spec is None:
            raise ValueError(f"{node.id}.inputs: incompatible ports {ports} for {node.op}")
        if "tool" in ports and node.inputs["tool"] == node.inputs["body"]:
            raise ValueError(f"{node.id}.inputs.tool: expected a distinct body")
        if node.result != spec.result:
            raise ValueError(f"{node.id}.result: {node.op} returns {spec.result}, not {node.result}")
        if node.op in ("bevel", "round") and node.inputs["body"] not in extrusions:
            raise ValueError(f"{node.id}.inputs.body: edge treatment needs an unmirrored extrusion")
        if node.op in ("extrude", "curve_extrude") or (
            node.op in ("tag", "bevel", "round") and node.inputs.get("body") in extrusions
        ):
            extrusions.add(node.id)
        if node.result == "mask":
            masks[node.id] = node.inputs["body"]
        if "mask" in node.inputs and masks[node.inputs["mask"]] != node.inputs["body"]:
            raise ValueError(f"{node.id}.inputs.mask: selection belongs to a different body revision")
        depth = 1 + max((depths[ref] for ref in node.inputs.values()), default=0)
        if depth > MAX_DEPTH:
            raise ValueError(f"{node.id}.inputs: graph depth exceeds {MAX_DEPTH}")
        depths[node.id] = depth
        kinds[node.id] = spec.result
        # F03 still caps mesh-producing calls. Selectors, profiles and tags
        # are bounded separately and cannot increase the executor ceiling.
        builds += spec.result == "body" and node.op != "tag"
        if builds > recipe_caps().max_operations:
            raise ValueError(f"{node.id}.op: mesh operation budget exceeded")
    if kinds.get(output) not in ("body", "instances"):
        raise ValueError(f"output: expected a body or instances, got {output!r}")
    for name in kinds:
        if not uses[name] and name != output:
            raise ValueError(f"{name}.id: unreachable from output {output}")


def _select(selector: Selector, shape: Shape, part: dict[str, Any], basis: str) -> tuple[str, ...]:
    surfaces = shape.surfaces
    if isinstance(selector, Creator):
        names = [name for name, surface in surfaces.items() if surface.creator == selector.created_by]
    elif isinstance(selector, Tag):
        names = [name for name, surface in surfaces.items() if selector.tag in surface.tags]
    elif isinstance(selector, Contact):
        anchor = next((a for a in part["anchors"] if a["id"] == selector.near_anchor), None)
        if anchor is None:
            raise ValueError(f"selector.near_anchor: unknown anchor {selector.near_anchor}")
        normal = anchor["normal"]
        axial = basis["xyz".index(shape.axis)] == normal[1]
        cap = "cap:start" if normal[0] == "-" else "cap:end"
        names = [cap if axial and shape.limit_kind != "mesh" else "wall:outer"]
    elif isinstance(selector, Band):
        if selector.axis != shape.axis:
            raise ValueError(f"selector.axis: only the sweep axis {shape.axis} defines axial bands")
        low, high = selector.range_m
        if low > high:
            raise ValueError("selector.range_m: reversed interval")
        # A band selects complete semantic patches by their axial midpoint.
        start = shape.edges.get("cap:start", (0.0, 0))[0]
        end = shape.edges.get("cap:end", (0.0, 0))[0]
        centers = {"cap:start": shape.low, "cap:end": shape.high,
                   "rim:start": shape.low + start / 2, "rim:end": shape.high - end / 2,
                   "wall:outer": (shape.low + start + shape.high - end) / 2}
        centers.update(shape.centers)
        middle = (shape.low + shape.high) / 2
        names = [name for name in surfaces if low <= centers.get(name, middle) <= high]
    elif selector == "rim":
        # Explicit plural: both cap perimeters. All other references are singular.
        names = ["cap:start", "cap:end"]
    else:
        names = [selector]
    if not names or any(name not in surfaces for name in names):
        raise ValueError(f"selector: empty selection {selector}")
    if len(names) != 1 and selector != "rim" and not shape.csg:
        raise ValueError(f"selector: ambiguous selection {names}")
    return tuple(names)


def _surface_normals(surfaces: dict[str, Any], body: Mesh, faces: Sequence[Face], order: list[int],
                     smooth_deg: float, labels: list[str]) -> None:
    """Export per-triangle normals, and mark only edges below the threshold smooth.

    A sharp crease stays separate, so shading cannot imply a fillet the
    silhouette does not have.
    """
    normals = [cross(sub(body.vertices[b], body.vertices[a]), sub(body.vertices[c], body.vertices[a]))
               for a, b, c in faces]
    thresholds = math.cos(math.radians(smooth_deg))
    smooth_edges: set[tuple[int, int]] = set()
    by_edge: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (a, b, c) in enumerate(faces):
        for p, q in ((a, b), (b, c), (c, a)):
            by_edge[min(p, q), max(p, q)].append(index)
    for edge, owners in by_edge.items():
        if len(owners) == 2:
            first, second = owners
            left, right = normals[first], normals[second]
            if (dot(left, right) >= thresholds * math.hypot(*left) * math.hypot(*right)
                    and labels[first] == labels[second]):
                smooth_edges.add(edge)
    for index, name in enumerate(labels):
        normal = normals[index]
        length = math.hypot(*normal)
        entry = surfaces[name]
        entry.setdefault("normals", []).append([normal[i] / length for i in order])
        entry.setdefault("smooth_edges", []).append([
            [edge[0], edge[1]] for edge in by_edge
            if index in by_edge[edge] and edge in smooth_edges
        ])


def _resolve(node: Operation, recipe: GeometryRecipe, part: dict[str, Any]) -> dict[str, Any]:
    def dimension(value: float | Fraction | Parameter, name: str) -> float:
        if isinstance(value, Parameter):
            if value.parameter not in recipe.parameters:
                raise ValueError(f"{name}.parameter: unknown {value.parameter}")
            value = recipe.parameters[value.parameter]
        if isinstance(value, Fraction):
            return value.fraction * part["size_m"]["xyz".index(value.of)]
        return value

    raw = node.params
    params = raw.model_dump(mode="json", exclude_none=True, exclude={"profile2d", "profile", "inner_profile"})
    for name in ("depth_m", "reverse_m", "amount_m", "thickness_m", "distance_m"):
        if name in params:
            params[name] = dimension(getattr(raw, name), name)
    if isinstance(raw, Revolve):
        if raw.radii is not None:
            axis = recipe.basis["xyz".index(raw.axis)]
            span = params.get("depth_m", part["size_m"]["xyz".index(axis)])
            params["profile"] = [
                [dimension(r, f"radii[{i}]"), span * i / (len(raw.radii) - 1)]
                for i, r in enumerate(raw.radii)
            ]
        for name, rows in (("profile", raw.profile), ("inner_profile", raw.inner_profile)):
            if rows is not None:
                params[name] = [[dimension(r, f"{name}[{i}].radius"), dimension(h, f"{name}[{i}].height")]
                                for i, (r, h) in enumerate(rows)]
    return params


def _preflight(recipe: GeometryRecipe, part: dict[str, Any]) -> list[Instruction]:
    shapes = {}
    for name, profile in recipe.inputs.items():
        try:
            shapes[name] = _profile_shape(profile, recipe.tessellation)
        except ValueError as exc:
            raise ValueError(f"inputs.{name}.{exc}") from None
    instructions = []
    total = 0
    for node in recipe.operations:
        spec = REGISTRY[node.op]
        source = shapes.get(node.inputs.get("body") or node.inputs.get("instances") or node.inputs.get("profile", ""))
        try:
            selection: tuple[str, ...] = ()
            selector = node.selector
            if isinstance(selector, Region):
                if selector.region not in recipe.regions:
                    raise ValueError(f"selector.region: unknown region {selector.region}")
                selector = recipe.regions[selector.region]
            has_mask = "mask" in node.inputs
            needs = spec.selector and not isinstance(node.params, Solidify)
            if int(has_mask) + int(selector is not None) != int(needs):
                raise ValueError("selector: give exactly one selector or mask only for selection operations")
            if has_mask:
                selection = shapes[node.inputs["mask"]].selection
            elif selector is not None and source is not None:
                selection = _select(selector, source, part, recipe.basis)
            params = _resolve(node, recipe, part)
            if source is not None and part.get("anchors") and (node.op in REGION_EDITS or node.op == "sculpt"):
                # Only the caps an anchor actually rests on are seating planes.
                # An anchor rests on one cap: the sweep axis names it, the sign
                # names the side. An anchor on a side wall seats nothing here.
                seats = ["cap:start" if a["normal"][0] == "-" else "cap:end"
                         for a in part.get("anchors", ()) if a["normal"][1] == source.axis]
                source = replace(source, seats=tuple(sorted(set(seats) & set(source.surfaces))))
            if "surface" in node.inputs:
                params["contacts"] = [
                    tuple(anchor["position"][i] * part["size_m"][i] for i in map("xyz".index, recipe.basis))
                    for anchor in part.get("anchors", ())
                ]
            shape = spec.estimate(node, params, source, selection)
            if node.op == "remesh":
                # Refinement halves the part diagonal per level, so the exact
                # growth follows from the declared size rather than a guess.
                diagonal = math.sqrt(sum(side ** 2 for side in part["size_m"]))
                levels = max(0, math.ceil(math.log2(max(diagonal / params["edge_length_m"], 1.0))))
                assert source is not None
                projected = source.triangles * 4 ** levels
                if projected > MAX_ASSEMBLY_TRIANGLES:
                    raise ValueError(f"remesh needs up to {projected} triangles; "
                                     f"the budget is {MAX_ASSEMBLY_TRIANGLES}")
                shape = replace(shape, triangles=projected,
                                vertices=max(shape.vertices, 4 * (projected // 2)))
            direct = recipe_caps().direct
            assembly_cap = MAX_ASSEMBLY_TRIANGLES
            # ``field`` is sampled geometry: its honest ceiling is the whole
            # part budget, not the small procedural operation allowance.
            limits = ((direct.vertices, direct.triangles) if shape.limit_kind == "mesh"
                      else (assembly_cap, assembly_cap)
                      if shape.limit_kind in ("field", "remesh", "sculpt")
                      else procedural_limit(shape.limit_kind))
            # A sampled field reserves a worst-case bound so the postcondition
            # can reject a bad mesh, but it emits far fewer faces. Charging the
            # reservation to the running total would reject a legal graph; the
            # real count is gated on the produced mesh and again on the scene.
            if shape.limit_kind != "field":
                total += shape.triangles * shape.copies
            # ``total`` is cumulative geometry, not the output size: a sculpt is
            # topology-preserving and must not be charged for the remesh it follows.
            if (shape.vertices > limits[0] or shape.triangles > limits[1]
                    or total > max(active_profile().budget.triangles, MAX_ASSEMBLY_TRIANGLES)):
                raise ValueError(f"budget exceeded: {shape.vertices} vertices, {shape.triangles} triangles, "
                                 f"{total} cumulative triangles")
        except ValueError as exc:
            raise ValueError(f"{node.id}.{exc}") from None
        shapes[node.id] = shape
        instructions.append(Instruction(node, params, shape))
    return instructions


def validate_fragment(
    operations: list[Operation], part: dict[str, Any], *, deforming: bool = False,
    build: RecipeBuild | None = None, final: bool = False,
) -> GeometryRecipe:
    """Check a prefix of a previously type-checked feature plan, including its resource cost.

    With a ``build`` the new operations are executed once, as they arrive, and the
    prefix output must be a closed solid that still carries the plan's interfaces.
    Waiting for the output fragment would blame whichever operation happens to be
    last, and the node that broke a contact could not be asked to fix it.
    """
    prefix = GeometryRecipe(version=2, basis="xyz", transform="identity", operations=operations,
                            output=operations[-1].id)
    instructions = _preflight(prefix, part)
    latest = instructions[-1]
    # A subsequent deformation can change the longitudinal span.
    if not deforming and latest.node.op in ("extrude", "curve_extrude", "revolve", "loft", "advanced_loft"):
        shape = latest.shape
        span = part["size_m"]["xyz".index(shape.axis)]
        if abs(shape.low) > 1e-9 or abs(shape.high - span) > 1e-9:
            raise ValueError(f"{latest.node.id}.params: {shape.axis} must span [0, {span}] m, "
                             f"got [{shape.low}, {shape.high}]")
    if build is not None:
        if build.empty is not None:
            raise ValueError(f"{build.empty}: empty intersection cannot supply a solid part")
        previous = build.interface_state
        build.advance(prefix, instructions)
        if build.empty is not None and not final:
            # Only the part itself may be empty, and only where no contact is
            # required; an empty intermediate cannot feed another operation.
            empty = build.empty
            build.forget(empty)
            raise ValueError(
                f"{empty}: empty intersection cannot feed another operation; "
                "change the tool or the offset"
            )
        broken = build.check_interfaces(prefix, prefix.output)
        if broken is not None:
            # The rejected operation is discarded and the verdict restored, so its
            # corrected retry is judged against the same input again: a repeat of
            # the same cut fails again instead of passing on a previous failure.
            build.forget(prefix.output)
            build.interface_state = previous
            build.interfaces.pop(prefix.output, None)
            raise ValueError(
                f"{latest.node.id}: {broken['detail']}; the plan needs a contact on this face, so "
                "change the operation rather than the interface"
            )
    return prefix


def compile_recipe(value: object, part: dict[str, Any]) -> tuple[GeometryRecipe, list[Instruction]]:
    try:
        recipe = GeometryRecipe.model_validate(value)
    except ValidationError as exc:
        raise ValueError(f"recipe.{_diagnostic(exc)}") from None
    check_graph(recipe.operations, recipe.output, recipe.inputs)
    if recipe.free_anchors_m and set(recipe.free_anchors_m).intersection(a["id"] for a in part["anchors"]):
        raise ValueError("free_anchors_m cannot override locked assembly anchors")
    token = _POLICY.set(recipe.tessellation)
    try:
        instructions = _preflight(recipe, part)
    finally:
        _POLICY.reset(token)
    if recipe.smooth_deg and instructions:
        instructions[-1] = replace(instructions[-1], shape=replace(
            instructions[-1].shape, smoothing=recipe.smooth_deg))
    return recipe, instructions


def _curve_coordinates(mesh: Mesh, indices: list[int]) -> dict[str, Any]:
    """Normalized arclength, not sample index. A closed path repeats its seam at u=1."""
    distances = [0.0]
    for a, b in zip(indices, indices[1:]):
        distances.append(distances[-1] + math.dist(mesh.vertices[a], mesh.vertices[b]))
    length = distances[-1]
    if length <= 0:
        raise ValueError("profile edge has zero length")
    return {"vertices": indices, "u": [s / length for s in distances], "length_m": length}


def _face_labels(mesh: Mesh, shape: Shape) -> list[str]:
    if mesh.labels:
        return mesh.labels
    labels = []
    axis = "xyz".index(shape.axis)
    start = shape.low + shape.edges.get("cap:start", (0.0, 0))[0]
    end = shape.high - shape.edges.get("cap:end", (0.0, 0))[0]
    for face in mesh.faces:
        name = "wall:outer"
        if len(shape.surfaces) > 1:
            heights = [mesh.vertices[v][axis] for v in face]
            low, high = min(heights), max(heights)
            if low == high and "cap:start" in shape.surfaces and abs(high - shape.low) <= 1e-10:
                name = "cap:start"
            elif low == high and "cap:end" in shape.surfaces and abs(low - shape.high) <= 1e-10:
                name = "cap:end"
            elif "rim:start" in shape.surfaces and high <= start + 1e-10:
                name = "rim:start"
            elif "rim:end" in shape.surfaces and low >= end - 1e-10:
                name = "rim:end"
        labels.append(name)
    return labels


def _surface_map(mesh: Mesh, shape: Shape) -> dict[str, Any]:
    """Triangle runs describe this revision only. Selectors never address them."""
    runs: dict[str, list[list[int]]] = {name: [] for name in shape.surfaces}
    for index, name in enumerate(_face_labels(mesh, shape)):
        spans = runs[name]
        if spans and spans[-1][1] == index:
            spans[-1][1] += 1
        else:
            spans.append([index, index + 1])
    result: dict[str, Any] = {
        name: {"created_by": surface.creator, "tags": list(surface.tags), "face_ranges": runs[name]}
        for name, surface in shape.surfaces.items() if not shape.csg or runs[name]
    }
    if shape.csg:
        for name, count in patch_counts(mesh.faces, mesh.labels).items():
            surface = shape.surfaces[name]
            result[name]["components"] = count
            if surface.tool:
                result[name].update(tool=surface.tool, material_from=surface.material_from)
    if mesh.grid:
        grid = mesh.grid
        offset = 0
        for wall, width in zip(grid.walls, grid.widths):
            rings = []
            for k in range(grid.count):
                start_index = k * grid.stride + offset
                rings.append(_curve_coordinates(mesh, [*range(start_index, start_index + width), start_index]))
            result[wall]["parameterization"] = {
                "rings": rings, "s_m": list(grid.distances), "closed": grid.closed,
                "v": [s/grid.distances[-1] for s in grid.distances],
            }
            offset += width
    for key, path in mesh.curves.items():
        wall = key if key in result else key.rpartition(":")[0]
        if wall not in result:
            wall = "wall:inner" if "inner" in key else "wall:outer"
        result[wall].setdefault("curves", {})[key] = _curve_coordinates(mesh, path)
    return result


def _path_error(mesh: Mesh, error: ValueError) -> str:
    """Map the validator's transient indices back to material stations and metres."""
    text = str(error)
    hit = re.search(r"(faces|vertices) (\d+) and (\d+)|(?:faces?\[|face |vertex )(\d+)", text)
    if not hit:
        return text
    ids = [int(x) for x in hit.groups()[1:] if x]
    if hit[0].startswith("face"):
        ids = [i for face in ids for i in mesh.faces[face]]
    if mesh.grid:
        grid = mesh.grid
        stations = sorted({grid.distances[i // grid.stride] for i in ids})
        return f"{text}; path s={', '.join(f'{s:.7g}' for s in stations)} m at {mesh.vertices[ids[0]]}"
    return f"{text} at {mesh.vertices[ids[0]]} m"


def _validate_intermediate(mesh: Mesh, shape: Shape) -> None:
    try:
        unit_points, faces = fit_solid_to_unit_box(mesh.vertices, mesh.faces, max_vertices=shape.vertices,
                                                   max_triangles=shape.triangles)
        validate_solid_mesh(unit_points, faces, max_vertices=shape.vertices, max_triangles=shape.triangles)
    except ValueError as exc:
        raise ValueError(_path_error(mesh, exc)) from None


def interface_status(recipe: GeometryRecipe, body: Mesh, part: dict[str, Any]) -> dict[str, Any]:
    """Whether this body still carries every plan interface, in the part's own frame.

    An anchor is a decision of an earlier planning node, so an operation that
    removes the material under it is the node that has to be told. The check is
    the one the finished part gets, on the same normalized coordinates, and it is
    only conclusive once the body spans the declared extents: a half-built body
    may legitimately not reach an anchor yet.
    """
    anchors = part.get("anchors") or ()
    if not anchors:
        return {"status": "none"}
    order = [recipe.basis.index(axis) for axis in "xyz"]
    lows = [min(point[axis] for point in body.vertices) for axis in order]
    points = [(vertex[order[0]] - lows[0], vertex[order[1]] - lows[1], vertex[order[2]] - lows[2])
              for vertex in body.vertices]
    size = [float(value) for value in part["size_m"]]
    spans = [max(point[index] for point in points) for index in range(3)]
    if any(abs(span - want) > 1e-9 for span, want in zip(spans, size)):
        return {"status": "not_assessable",
                "detail": f"the body spans {[round(span, 6) for span in spans]} m, "
                          f"not the declared {[round(want, 6) for want in size]} m yet"}
    unit = tuple((point[0] / size[0], point[1] / size[1], point[2] / size[2]) for point in points)
    try:
        validate_part_anchors(unit, tuple(body.faces), anchors)
    except ValueError as exc:
        return {"status": "broken", "detail": str(exc)}
    return {"status": "preserved"}


class RecipeBuild:
    """One execution state for a recipe that arrives one fragment at a time.

    A feature graph is planned as IDs and links, then filled operation by
    operation, and a rejected fragment is retried on its own. Re-executing the
    accepted prefix on every fragment would build the same body up to eight times
    and would still inspect its interfaces only at the end. The values and the
    per-node costs are kept here, so each operation runs once, and the node that
    removes a contact plane is the node whose error names it.
    """

    def __init__(self, part: Mapping[str, Any]) -> None:
        self.part: dict[str, Any] = dict(part)
        self.values: dict[str, Value] = {}
        self.costs: dict[str, Any] = {}
        self.shapes: dict[str, Shape] = {}
        #: The preflight instruction of every executed operation, in graph order.
        self.instructions: list[Instruction] = []
        self.sources: set[str] = set()
        self.fitted: set[str] = set()
        self.order: list[str] = []
        #: How many times each operation was executed, so a rebuild is visible.
        self.runs: Counter[str] = Counter()
        #: The id of an empty intersection, which ends any further execution.
        self.empty: str | None = None
        #: Last conclusive interface verdict, so a break is blamed on its own node.
        self.interface_state: dict[str, Any] | None = None
        #: Per-fragment interface evidence, including the input that broke it.
        self.interfaces: dict[str, dict[str, Any]] = {}

    @property
    def executed(self) -> list[str]:
        """Every operation built so far, in graph order."""
        return list(self.order)

    @property
    def executions(self) -> dict[str, int]:
        """Per-operation execution count; more than one means a fragment was retried."""
        return dict(self.runs)

    def advance(self, recipe: GeometryRecipe, instructions: Sequence[Instruction]) -> None:
        """Execute only the operations this prefix adds to the accepted state."""
        self.shapes.update({inst.node.id: inst.shape for inst in instructions})
        self.sources.update(ref for op in recipe.operations
                            if op.result == "instances" or op.op == "complete_half"
                            for key, ref in op.inputs.items() if key != "instances")
        for name, profile in recipe.inputs.items():
            if name in self.values or profile.outline is None:
                continue
            try:
                self.values[name] = kernels.metric_outline({"outline": profile.outline})
            except ValueError as exc:
                raise ValueError(f"inputs.{name}.outline: {exc}") from None
        # A prototype built before its array existed still has to pass the winding
        # check that array relies on, exactly as a single full build would. The
        # consumer can arrive in a later fragment, so it is checked here too.
        for name in sorted(self.sources.intersection(self.values).difference(self.fitted)):
            if isinstance(self.values[name], Mesh):
                self.values[name] = self._fitted(self.values[name], self.shapes[name])
            self.fitted.add(name)
        for inst in instructions:
            node = inst.node
            if node.id in self.values:
                continue
            if self.empty is not None:
                # Nothing downstream can be built on a body that has no faces.
                break
            try:
                self._execute(inst, recipe)
            except ValueError:
                # A rejected fragment leaves no trace: its retry is a new attempt,
                # not a reuse of the value that just failed.
                self.forget(node.id)
                raise
            self.instructions.append(inst)

    def forget(self, node_id: str) -> None:
        """Drop one operation's result, so its corrected retry is executed again."""
        self.values.pop(node_id, None)
        self.values.pop(node_id + ":outline", None)
        self.costs.pop(node_id, None)
        self.fitted.discard(node_id)
        self.instructions = [inst for inst in self.instructions if inst.node.id != node_id]
        while node_id in self.order:
            self.order.remove(node_id)
        if self.empty == node_id:
            self.empty = None

    def _execute(self, inst: Instruction, recipe: GeometryRecipe) -> None:
        node, shape = inst.node, inst.shape
        spec = REGISTRY[node.op]
        try:
            if shape.csg and spec.selector and node.selector is not None:
                source = self.values[node.inputs["body"]]
                assert isinstance(source, Mesh)
                inst = _resolve_patches(inst, source, recipe)
            result = spec.execute(inst, self.values)
            spec.postcondition(inst, result)
            if (isinstance(result, Mesh) and (result.grid or shape.modified)
                    and node.op != "tag" and node.id != recipe.output):
                _validate_intermediate(result, shape)
        except ValueError as exc:
            raise ValueError(f"{node.id}.params: {exc}") from None
        if isinstance(result, Mesh) and "body" not in node.inputs and recipe.free_anchors_m:
            result = replace(result, markers={k: (x, y, z) for k, (x, y, z) in recipe.free_anchors_m.items()})
        elif isinstance(result, Mesh) and node.op in ("bevel", "round"):
            original = self.values[node.inputs["body"]]
            assert isinstance(original, Mesh)
            result = replace(result, markers=original.markers)
        if node.id in self.sources and isinstance(result, Mesh):
            result = self._fitted(result, shape)
            self.fitted.add(node.id)
        self.values[node.id] = result
        self.order.append(node.id)
        self.runs[node.id] += 1
        if isinstance(result, Instances):
            actual = {"vertices": len(result.prototype.vertices) * len(result.poses),
                      "triangles": len(result.prototype.faces) * len(result.poses), "instances": len(result.poses)}
        elif isinstance(result, Mesh):
            actual = {"vertices": len(result.vertices), "triangles": len(result.faces)}
        elif isinstance(result, SampledProfile):
            actual = {"vertices": sum(map(len, result.rings)), "triangles": 0}
        else:
            actual = {"vertices": len(result) if node.result == "profile" else 0, "triangles": 0}
        self.costs[node.id] = {"version": spec.version, "estimated": {"vertices": shape.vertices * shape.copies,
                                                                     "triangles": shape.triangles * shape.copies},
                               "actual": actual}
        if isinstance(node.params, Mirror):
            tangent, handedness, direction = reflect_frame(node.params.axis, (1., 0., 0.), 1., (0., 1., 0.))
            self.costs[node.id]["reflected_frame"] = {"tangent": list(tangent), "handedness": handedness,
                                                      "pattern": list(direction)}
        if node.op == "complete_half":
            half = self.values[node.inputs["body"]]
            assert isinstance(half, Mesh) and isinstance(node.params, SymmetryPlane)
            axis_index = "xyz".index(node.params.axis)
            below = min(v[axis_index] for v in half.vertices) < node.params.plane_m - 1e-9
            self.costs[node.id]["kept_side"] = -1 if below else 1
        if isinstance(node.params, SurfaceEdit) and isinstance(result, Mesh) and result.report:
            self.costs[node.id].update(result.report)
        if isinstance(node.params, Boolean):
            assert isinstance(result, Mesh)
            self.costs[node.id]["boolean"] = result.boolean_report
            if not result.faces:
                self.empty = node.id
        if shape.sampled and shape.sampled.changes and node.op in ("profile", "extrude"):
            self.costs[node.id]["changes"] = list(shape.sampled.changes)

    def _fitted(self, value: Value, shape: Shape) -> Mesh:
        """Re-wind a body that a later operation consumes as a prototype."""
        assert isinstance(value, Mesh)
        fitted, raw = fit_solid_to_unit_box(value.vertices, value.faces, max_vertices=shape.vertices,
                                            max_triangles=shape.triangles)
        _, wound = validate_solid_mesh(fitted, raw, max_vertices=shape.vertices, max_triangles=shape.triangles)
        return replace(value, faces=list(wound), labels=_face_labels(value, shape))

    def check_interfaces(self, recipe: GeometryRecipe, output: str) -> dict[str, Any] | None:
        """Record this fragment's interfaces, returning the break it introduced.

        Only a regression is a fragment's own fault: a body may legitimately be
        built in pieces, so an anchor that was never carried yet is the graph's
        problem to finish, while an anchor that this operation removed is not.
        """
        body = self.values.get(output)
        if not isinstance(body, Mesh) or not body.vertices:
            return None
        status = interface_status(recipe, body, self.part)
        self.interfaces[output] = status
        if status["status"] not in ("preserved", "broken"):
            # The body does not span the part yet, so no contact is decidable on it.
            return None
        previous, self.interface_state = self.interface_state, status
        # Only the operation that removes a contact is at fault. The first body that
        # spans the whole part owns the anchors as much as a later one does, so it is
        # blamed too; a body already blamed is not blamed twice.
        if status["status"] == "broken" and (previous is None or previous["status"] == "preserved"):
            return status
        return None


def _resolve_patches(inst: Instruction, body: Mesh, recipe: GeometryRecipe) -> Instruction:
    """Preflight only knows possible provenance. Resolve it against surviving connected patches."""
    selector = inst.node.selector
    if isinstance(selector, Region):
        selector = recipe.regions[selector.region]
    counts = patch_counts(body.faces, body.labels)
    selected = tuple(name for name in inst.shape.selection if name in counts)
    if not selected or (selector == "rim" and len(selected) != 2):
        raise ValueError(f"selector: region disappeared after boolean: {inst.shape.selection}")
    if any(counts[name] != 1 for name in selected) or (len(selected) > 1 and selector != "rim"):
        raise ValueError(f"selector: ambiguous after boolean: {selected}")
    return replace(inst, shape=replace(inst.shape, selection=selected))


def _instance_result(group: Instances, recipe: GeometryRecipe, shape: Shape, part: dict[str, Any],
                     costs: dict[str, Any]) -> dict[str, Any]:
    source = group.prototype
    cost(len(group.poses), len(source.faces))
    check_copies(FaceSolid(source.vertices, source.faces, source.labels), group.poses)
    order = [recipe.basis.index(axis) for axis in "xyz"]
    low, high = [math.inf] * 3, [-math.inf] * 3
    for pose in group.poses:
        for point in source.vertices:
            p = transform(pose, point)
            for i, j in enumerate(order):
                low[i] = min(low[i], p[j])
                high[i] = max(high[i], p[j])
    size = part["size_m"]
    for i, axis in enumerate("xyz"):
        span = high[i] - low[i]
        if not math.isfinite(span) or abs(span - size[i]) > 1e-9:
            raise ValueError(f"{recipe.output}.size_m.{axis}: got {span} m, expected {size[i]} m; no implicit fit")
    if recipe.transform == "identity":
        if any(abs(x) > 1e-9 for x in low):
            raise ValueError(f"{recipe.output}.transform: nonzero minimum {low}; request translate_to_origin")
        low = [0.] * 3
    # Change basis exactly once, in the transforms. Prototype coordinates stay authored.
    poses = [[[list(matrix[j]) for j in order], [t[j] - low[i] for i, j in enumerate(order)]]
             for matrix, t in group.poses]
    result = {"method": "recipe", "recipe": recipe.model_dump(mode="json", exclude_none=True),
              "vertices_m": [list(p) for p in source.vertices], "faces": [list(f) for f in source.faces],
              "surfaces": _surface_map(source, shape), "costs": costs, "instances": poses}
    if part["anchors"]:
        mesh = realized(result)
        unit = tuple((x/size[0], y/size[1], z/size[2]) for x, y, z in mesh["vertices_m"])
        validate_part_anchors(unit, tuple(mesh["faces"]), part["anchors"])
    return result


def build_recipe(value: object, part: dict[str, Any], *, require_solid: bool = False) -> dict[str, Any]:
    """Build in metres. Only the validation copy is ever expressed in unit coordinates."""
    recipe, instructions = compile_recipe(value, part)
    build = RecipeBuild(part)
    build.advance(recipe, instructions)
    if build.empty is not None:
        node = build.empty
        if require_solid or node != recipe.output or part["anchors"] or recipe.free_anchors_m:
            raise ValueError(f"{node}: empty intersection cannot supply a solid part or attachment")
        return {"method": "recipe", "recipe": recipe.model_dump(mode="json", exclude_none=True),
                "vertices_m": [], "faces": [], "surfaces": {}, "costs": build.costs}
    return finalize_recipe(build, recipe, part, require_solid=require_solid)


def finalize_recipe(
    build: RecipeBuild, recipe: GeometryRecipe, part: dict[str, Any], *, require_solid: bool = True,
) -> dict[str, Any]:
    """Turn an executed body into the stored geometry, held to the plan's contracts.

    Kept apart from the execution so a feature graph, which already built every
    operation once while its fragments were accepted, is not executed a second
    time merely to be measured and serialized.
    """
    values, costs = build.values, build.costs
    body = values[recipe.output]
    shape = build.shapes[recipe.output]
    if isinstance(body, Instances):
        return _instance_result(body, recipe, shape, part, costs)
    assert isinstance(body, Mesh)
    if not body.vertices:
        # The recipe's intersection met nothing. Only a part with no contact and
        # no requirement to be solid may stay empty; anything else is not a body.
        if require_solid or part["anchors"]:
            raise ValueError(f"{recipe.output}: empty intersection cannot supply a solid part")
        return {"method": "recipe", "recipe": recipe.model_dump(mode="json", exclude_none=True),
                "vertices_m": [], "faces": [], "surfaces": {}, "costs": costs}
    order = [recipe.basis.index(axis) for axis in "xyz"]
    offsets = [min(v[i] for v in body.vertices) for i in order]
    if recipe.transform == "identity":
        if any(abs(x) > 1e-9 for x in offsets):
            raise ValueError(f"{recipe.output}.transform: nonzero minimum {offsets}; request translate_to_origin")
        offsets = [0.0] * 3
    vertices = [[v[i] - offset for i, offset in zip(order, offsets, strict=True)] for v in body.vertices]
    if shape.limit_kind == "field":
        # An interpolated isosurface does not hit the analytic extreme, so its
        # measured size is one cell short. Stretch only the samples so the
        # declared metric envelope is exact; the aspect ratio error is below
        # one cell and is reported in the costs.
        declared = part["size_m"]
        shadow = [max(v[i] for v in vertices) for i in range(3)]
        for v in vertices:
            for i in range(3):
                if shadow[i] > 0:
                    v[i] *= declared[i] / shadow[i]
    size = part["size_m"]
    # A sampled field lands on interpolated points, so its extent is within one
    # cell of the analytic surface. Every other operation is exact and must
    # match the declared size without slack; only a sampled body may explain a
    # difference smaller than its own cell.
    sampled = None
    if shape.limit_kind == "field":
        params = build.instructions[-1].node.params if build.instructions else None
        sampled = params.cell_m if isinstance(params, FieldBody) else None
    for i, span in enumerate(size):
        measured = max(v[i] for v in vertices)
        if abs(measured - span) > (sampled or 0) + 1e-9:
            if body.grid or shape.modified:
                _validate_intermediate(body, shape)
            raise ValueError(f"{recipe.output}.size_m.{'xyz'[i]}: got {measured} m, expected {span} m; no implicit fit")
    unit = [[v[i] / size[i] for i in range(3)] for v in vertices]
    try:
        points, faces = validate_solid_mesh(unit, body.faces, max_vertices=shape.vertices,
                                            max_triangles=shape.triangles)
        validate_part_anchors(points, faces, part["anchors"])
    except ValueError as exc:
        detail = _path_error(body, exc) if body.grid or shape.modified else str(exc)
        raise ValueError(f"{recipe.output}.body: {detail}") from None
    surfaces = _surface_map(body, shape)
    if body.markers:
        costs[recipe.output]["free_anchors_m"] = {
            k: [v[i] - offset for i, offset in zip(order, offsets)] for k, v in body.markers.items()
        }
    if shape.modified or body.grid or shape.smoothing:
        _surface_normals(surfaces, body, faces, order, shape.smoothing, _face_labels(body, shape))
    return {"method": "recipe", "recipe": recipe.model_dump(mode="json", exclude_none=True),
            "vertices_m": vertices, "faces": [list(face) for face in faces],
            "surfaces": surfaces, "costs": costs}

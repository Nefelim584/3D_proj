"""Scoped A1 decisions. Only the engine joins their results into an AssemblyPlan."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .assembly import (
    _ID_PATTERN,
    MAX_INSTANCES,
    MAX_JOINTS,
    MAX_PARTS,
    AssemblyDraft,
    AssemblyPlan,
    Identifier,
    Name,
    Purpose,
    SignedAxis,
    Size3,
    SoftIntent,
    UnitCoordinate,
)
from .assembly_agent import (
    _ask,
    _AssemblyRefusal,
    _AxisIntent,
    _conflict_signature,
    _describe_validation,
    _locked_axis_conflict,
    _resolve_inferred_contacts,
    _roll_choices,
)
from .assembly_blockout import relation_checks, roll_invariant_overflow_chains
from .assembly_measurements import MeasuredAssemblyClient
from .assembly_passes import MAX_NODES, Executor, Pass, StepKey, digest_inputs, validate_steps
from .assembly_repair import repair_packet, scoped_plan_signature, unrelated_plan_signature
from .assembly_schema import with_refusal
from .composition import joint_roll_frames, posed_bounds, suggest_joint_rolls
from .generative import GenerativeError
from .geometry_recipe import REGISTRY
from .part_materials import has_natural_surface_pattern
from .quality_profile import active_profile
from .types import ExecutionContext, ExecutionPlan, PipelineStep, StepStatus

_PLACEHOLDER_VALUES = frozenset({
    "short name",
    "object name",
    "item name",
    "object",
    "item",
    "thing",
    "entity",
    "singular role",
    "role",
    "shape and function",
    "shape function",
    "part role",
    "component role",
    "component",
    "part",
    "group",
    "child",
    "child name",
    "part name",
    "component name",
    "design",
    "design id",
    "instance",
    "id",
    "requirement",
    "requirement id",
    "req id",
    "name",
    "part or whole",
    "whole",
    "feature",
    "brief functional description",
    "functional description",
    "description",
    "placeholder",
    "tbd",
    "todo",
    "none",
    "null",
    "n a",
    "unknown",
    "unspecified",
    "string",
    "text",
    "value",
    "example",
    "sample",
    "...",
    "…",
    "???",
})


_ABSENT_SENTINELS = frozenset({
    "",
    "-",
    "—",
    "–",
    "none",
    "null",
    "nil",
    "n a",
    "na",
    "no",
    "not applicable",
    "not specified",
    "unspecified",
    "absent",
    "nothing",
    "unknown",
    "empty",
})

_OPTIONAL_REQUIREMENT_FIELDS = (
    "material",
    "color",
    "pattern",
    "shape",
    "dimensions",
    "relief",
    "fabric",
    "constraint",
)


def _is_absent_sentinel(value: Any) -> bool:
    """Return True when an optional requirement value is empty or a negative filler like 'none'/'n/a'."""
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped:
        return True
    normalized = " ".join(
        stripped.casefold().replace("/", " ").replace("_", " ").replace("-", " ").split()
    )
    return not normalized or normalized in _ABSENT_SENTINELS


def _has_meaningful(fact: dict[str, Any], field: str) -> bool:
    """True when a requirement carries a real, non-sentinel value for ``field``."""
    return field in fact and not _is_absent_sentinel(fact[field])


def _is_placeholder(value: str) -> bool:
    """Detect template/meta placeholder strings copied verbatim from schema instructions."""
    stripped = value.strip()
    if not stripped:
        return True
    if (
        (stripped.startswith("<") and stripped.endswith(">"))
        or (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]"))
    ):
        return True
    normalized = " ".join(stripped.casefold().replace("_", " ").replace("-", " ").split())
    return normalized in _PLACEHOLDER_VALUES


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _Requirement(_Reply):
    id: Identifier = Field(description="Sequential requirement id such as 'r1', 'r2'; never a placeholder like 'id'.")
    target: Name
    #: ``explicit`` is the user's own words; ``inferred`` follows from the role and
    #: may never override it. The engine never promotes an inference to explicit.
    source: Literal["explicit", "inferred"] = "explicit"
    count: int | None = Field(
        default=None, strict=True, gt=0,
        description="Positive integer count of this target component; use a separate requirement per counted sub-part.",
    )
    material: Name | None = Field(default=None, description="Stated material; omit if unmentioned.")
    color: Name | None = Field(default=None, description="Stated color; omit if unmentioned.")
    pattern: Name | None = Field(default=None, description="Stated surface pattern; omit if unmentioned.")
    shape: Purpose | None = Field(default=None, description="Stated overall form or shape; omit if unmentioned.")
    dimensions: Purpose | None = Field(default=None, description="Stated size or measurement; omit if unmentioned.")
    relief: Purpose | None = Field(
        default=None,
        description=(
            "Secondary surface relief only (grooves, ribs, bevels, carving); "
            "omit unless stated; never a count of sub-parts."
        ),
    )
    fabric: Purpose | None = Field(default=None, description="Cloth or upholstery only; omit when absent.")
    constraint: Purpose | None = Field(
        default=None,
        description="Explicit geometric or functional constraint; omit when absent.",
    )

    @field_validator(*_OPTIONAL_REQUIREMENT_FIELDS, mode="before")
    @classmethod
    def _strip_absent_sentinel(cls, value: Any) -> Any:
        if isinstance(value, str) and _is_absent_sentinel(value):
            return None
        return value

    @model_validator(mode="after")
    def _has_fact(self) -> _Requirement:
        if _is_placeholder(self.id):
            raise ValueError(f"id {self.id!r} is a placeholder; use sequential ids like 'r1', 'r2'")
        if _is_placeholder(self.target):
            raise ValueError(f"target {self.target!r} is a placeholder; name a concrete object or component")
        if not self.model_dump(exclude_none=True, exclude={"target", "id", "source"}):
            raise ValueError("a requirement needs an explicit fact")
        return self


class _Forbidden(_Reply):
    target: Name
    excludes: Name

    @model_validator(mode="after")
    def _distinct(self) -> _Forbidden:
        if _is_placeholder(self.target):
            raise ValueError(f"forbidden target {self.target!r} is a placeholder")
        if _is_placeholder(self.excludes):
            raise ValueError(f"forbidden excludes {self.excludes!r} is a placeholder")
        if self.target.casefold() == self.excludes.casefold():
            raise ValueError("a negated feature cannot be the object itself")
        return self


class _Conflict(_Reply):
    requirement_ids: list[Identifier] = Field(min_length=2, max_length=8)
    question: str = Field(min_length=1, max_length=400)


class _Intent(_Reply):
    object: Name
    requirements: list[_Requirement] = Field(max_length=64)
    forbidden: list[_Forbidden] = Field(default_factory=list, max_length=32)
    conflicts: list[_Conflict] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _unique(self) -> _Intent:
        if _is_placeholder(self.object):
            raise ValueError(f"object {self.object!r} is a placeholder; name the requested item")
        if len({item.id for item in self.requirements}) != len(self.requirements):
            raise ValueError("requirement ids must be unique")
        known = {item.id for item in self.requirements}
        for conflict in self.conflicts:
            if len(set(conflict.requirement_ids)) != len(conflict.requirement_ids):
                raise ValueError("a conflict must name two different requirements")
            if set(conflict.requirement_ids) - known:
                raise ValueError(f"conflict names unknown requirements {sorted(set(conflict.requirement_ids) - known)}")
        return self


class _Construction(_Reply):
    construction: str = Field(min_length=1, max_length=1600)

    @model_validator(mode="after")
    def _not_placeholder(self) -> _Construction:
        if _is_placeholder(self.construction):
            raise ValueError("construction is a placeholder; describe how the object works")
        return self


class _Child(_Reply):
    name: Identifier
    role: Purpose
    kind: Literal["group", "part"]
    count: int = Field(strict=True, gt=0, le=MAX_INSTANCES)
    copies: list[Identifier] = Field(default_factory=list, max_length=MAX_INSTANCES)

    @model_validator(mode="after")
    def _copies(self) -> _Child:
        if _is_placeholder(self.role):
            raise ValueError(f"role {self.role!r} is a placeholder; describe concrete shape and function")
        if _is_placeholder(self.name):
            raise ValueError(f"name {self.name!r} is a placeholder; give a concrete local snake_case name")
        for copy in self.copies:
            if _is_placeholder(copy):
                raise ValueError(f"copy name {copy!r} is a placeholder")
        if self.copies and (len(self.copies) != self.count or len(set(self.copies)) != self.count):
            raise ValueError("give one distinct local name per copy or omit copies")
        return self


class _Children(_Reply):
    children: list[_Child] = Field(min_length=1, max_length=MAX_INSTANCES)


class _Size(_Reply):
    size_m: Size3


_ShareFraction = Annotated[float, Field(strict=True, gt=0.0, le=1.0, allow_inf_nan=False)]


class _Proportion(_Reply):
    """One direct child's share of its parent's extent — a fraction, never metres."""

    name: Identifier
    share: tuple[_ShareFraction, _ShareFraction, _ShareFraction]


class _Proportions(_Reply):
    proportions: list[_Proportion] = Field(min_length=1, max_length=MAX_INSTANCES)

    @model_validator(mode="after")
    def _once(self) -> _Proportions:
        if len({item.name for item in self.proportions}) != len(self.proportions):
            raise ValueError("give one share per child")
        return self


class _Link(_Reply):
    a: Identifier
    b: Identifier


class _Connections(_Reply):
    root: Identifier
    links: list[_Link] = Field(max_length=MAX_JOINTS)
    axis_relations: list[_AxisIntent] = Field(default_factory=list, max_length=12)


class _Face(_Reply):
    normal: SignedAxis
    uv: tuple[UnitCoordinate, UnitCoordinate]


class _Relation(_Reply):
    """One directed relation between two instances of a joint.

    ``a`` is the subject and ``b`` the reference: ``supported_by(pillow, mattress)``
    means the pillow rests on the mattress, ``inside(a, b)`` means ``a`` lies
    inside ``b``, and ``above(a, b)`` means ``a`` is over ``b``. The direction is
    part of the answer, so ``supported_by`` cannot be satisfied by its inverse,
    and a roll that agrees on axes while putting ``a`` underneath ``b`` fails.
    """

    kind: Literal["supported_by", "inside", "above", "behind", "aligned_with", "parallel",
                  "perpendicular", "mirrored_about"]
    a: Identifier
    b: Identifier
    required: bool = True
    gap_m: float | None = Field(default=None, ge=0.0, le=10.0)
    overlap: float | None = Field(default=None, gt=0.0, le=1.0)
    #: The plane a ``mirrored_about`` claim reflects across; a mirror without a
    #: stated plane cannot be checked, so it is refused rather than assumed.
    plane: SignedAxis | None = None

    @model_validator(mode="after")
    def _witnessed(self) -> _Relation:
        if self.a == self.b:
            raise ValueError("a relation needs two different instances")
        if self.required and self.kind == "supported_by" and self.overlap is None:
            # Only bearing needs a witness share. ``above`` is an order along Z and
            # ``inside`` is containment: demanding an overlap for them would reject
            # a truthful answer the engine can check without one.
            raise ValueError(
                f'{self.kind} needs the minimum supported overlap fraction as "overlap" in (0, 1]'
            )
        if self.required and self.kind == "mirrored_about" and self.plane is None:
            raise ValueError('mirrored_about needs a reflection plane as "plane" (+x/-x/+y/-y/+z/-z)')
        return self


_COPY_LAYOUTS = ("corners", "row_u", "row_v", "grid")


class _Relations(_Reply):
    relations: list[_Relation] = Field(default_factory=list, max_length=8)


class _Contact(_Reply):
    a: _Face
    b: _Face
    layout: Literal["corners", "row_u", "row_v", "grid"] | None = None


class _Interface(_Reply):
    """Where one design may meet a neighbour, in its own axes.

    The face is chosen here, before the world pose exists, so a decision cannot
    pick a neighbour's position. ``kind`` keeps fastening, bearing, a free touch
    and no contact apart: a pillow resting on a mattress is not pinned to it.
    ``area_fraction`` is the dimensionless share of the chosen face in ``(0, 1]``;
    the engine derives ``area_m2`` deterministically from ``size_m`` so tiny
    parts never require scientific-notation area arithmetic from the model.
    """

    node: Identifier
    kind: Literal["fastening", "bearing", "free_contact", "no_contact"]
    normal: SignedAxis
    freedom: list[Literal["+x", "-x", "+y", "-y", "+z", "-z"]] = Field(default_factory=list, max_length=6)
    area_fraction: _ShareFraction
    gap_m: float = Field(default=0.0, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def _distinct(self) -> _Interface:
        if self.kind == "no_contact" and self.freedom:
            raise ValueError("no_contact cannot also declare a freedom of movement")
        if len(set(self.freedom)) != len(self.freedom):
            raise ValueError("freedom lists each axis at most once")
        return self


class _ShapeClass(_Reply):
    """Which kind of body this design is, before any operation is chosen.

    The class is a property of the part, not of the number of triangles it needs:
    a cushion and a slab of the same extents must not share a profile.
    """

    kind: Literal["rigid", "soft_volume", "flexible_surface", "revolved", "curved", "organic"]
    reason: str = Field(min_length=1, max_length=400)


class _Interfaces(_Reply):
    # A design with no neighbour has no interface: an empty list is the truthful
    # answer, not a refusal to choose a face.
    interfaces: list[_Interface] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _unique(self) -> _Interfaces:
        # One design's copies may meet the same neighbour on opposite faces, so the
        # key is the (neighbour, face) pair, not the neighbour alone.
        keys = [(item.node, item.normal) for item in self.interfaces]
        if len(set(keys)) != len(keys):
            raise ValueError("one interface per neighbour and face")
        return self


class _ShapeMethod(_Reply):
    """Which build approach fits this class, chosen before any parameter."""

    method: Literal["extrude", "revolve", "loft", "sweep", "bend", "sculpt", "mesh"]
    reason: str = Field(min_length=1, max_length=400)


class _Binding(_Reply):
    designs: list[Identifier] = Field(min_length=1, max_length=MAX_PARTS)


_IDENTIFIER_RE = re.compile(_ID_PATTERN)
_CRITIC_FINDING_MAX_LENGTH = 800
_CRITIC_DISCREPANCY_MAX_LENGTH = 1200
_CONSTRUCTION_STRUCTURAL_FIELDS = ("count", "shape", "constraint")


class _Verdict(_Reply):
    # Finding comes before passed so grammar-constrained models compare facts
    # before committing to a boolean verdict when thinking is disabled.
    finding: str | None = Field(default=None, max_length=_CRITIC_FINDING_MAX_LENGTH, exclude=True)
    passed: bool
    violated: list[Identifier] = Field(default_factory=list, max_length=16)
    discrepancy: str | None = Field(default=None, max_length=_CRITIC_DISCREPANCY_MAX_LENGTH)

    @model_validator(mode="after")
    def _explains_a_failure(self) -> _Verdict:
        if not self.passed and not (self.discrepancy and self.discrepancy.strip()):
            raise ValueError("a failed check needs a concrete discrepancy, not a preference")
        return self


#: The tools the local detail pass can execute, one kind each.
_DETAIL_KINDS = ("groove", "ribs", "bevel", "pad", "micro", "color")


class _DetailNeed(_Reply):
    """What one region needs, before any way of building it is chosen.

    The need states the region, its importance and what must become visible. It
    does not say whether that happens by cutting, bevel or a raised pad, so a
    refused method cannot silently change the feature it was meant to make.
    """

    id: Identifier
    purpose: Purpose
    face: SignedAxis
    priority: Literal["requested", "necessary", "optional"]
    effect: Purpose
    depends_on: Annotated[tuple[Identifier, ...], Field(max_length=8)] = ()


class _Details(_Reply):
    # A design touched by a broad requirement may legitimately need no secondary
    # surface relief: an empty list is the truthful answer, not a refusal.
    detail: list[_DetailNeed] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _unique(self) -> _Details:
        ids = [item.id for item in self.detail]
        if len(set(ids)) != len(ids):
            raise ValueError("detail ids must be unique")
        known = set(ids)
        for item in self.detail:
            if item.id in item.depends_on:
                raise ValueError(f"{item.id}: a feature cannot depend on itself")
            if set(item.depends_on) - known:
                raise ValueError(f"{item.id} depends on unknown details {sorted(set(item.depends_on) - known)}")
        return self


class _DetailMethod(_Reply):
    """How one requested feature is realised, chosen against this design only.

    The kind names the tool the engine has for that effect. It is a separate
    decision from the need, so an unavailable or refused way of building it is
    answered locally instead of reshaping the requirement.
    """

    id: Identifier
    kind: Literal["groove", "ribs", "bevel", "pad", "micro", "color"]
    reason: str = Field(min_length=1, max_length=400)


class _DetailMethods(_Reply):
    method: list[_DetailMethod] = Field(min_length=1, max_length=8)


@dataclass(frozen=True)
class _Decision:
    question: str
    reply: type[BaseModel]
    max_bytes: int
    thinking: bool = True
    allow_refusal: bool = True


_DECISIONS = {
    "intent": _Decision(
        'Extract only what the user explicitly requested into JSON: object (English noun), '
        'requirements (list), forbidden (list), conflicts (list).\n'
        'Rules:\n'
        '- Assign sequential ids "r1", "r2", "r3", ... (never copy "id").\n'
        '- Put each distinct component or counted sub-part in its own requirement with singular '
        'snake_case target and integer count; never put parts or counts into relief or constraint.\n'
        '- Every requirement MUST carry at least one fact field (count, material, color, pattern, '
        'shape, dimensions, relief, fabric, or constraint); NEVER emit a bare requirement with only '
        'id/target/source. Omit a whole-object requirement if no attribute applies to the whole object.\n'
        '- For a composite part made of repeated elements (e.g. "backrest of 6 thin sticks"), '
        'keep BOTH the named composite part (target "backrest", count 1) AND its counted elements '
        'linked to it (target "backrest_stick", count 6, shape "thin", constraint linking them to '
        'the backrest).\n'
        '- Attach each material, color, pattern, shape (e.g. thin, thick, curved, round, flat, '
        'asymmetric), dimensions, relief (surface grooves/ribs/bevels/carving only), or fabric '
        'ONLY to the exact part it modifies — preserve explicit shape adjectives and never leak '
        'one part\'s color or material onto the whole object or sibling parts.\n'
        '- Omit every optional field not stated; never write empty or negative filler. '
        'Use source "explicit" only for stated words, "inferred" only for what the object implies.\n'
        '- Put negations in forbidden as {"target":"...","excludes":"..."}. Put contradictory '
        'explicit facts in conflicts as {"requirement_ids":["r1","r2"],"question":"..."}.\n'
        '- Do not design anything.\n'
        'Example for "metal table with 4 legs": '
        '{"object":"table","requirements":['
        '{"id":"r1","target":"table","source":"explicit","material":"metal"},'
        '{"id":"r2","target":"leg","source":"explicit","count":4}],'
        '"forbidden":[],"conflicts":[]}.', _Intent, 12288),
    "construction": _Decision(
        'Explain how this object is built and arranged in 3D. Return JSON {"construction":"..."} '
        'in 2-4 concise sentences.\n'
        'Rules:\n'
        '- Include every essential structural part required for the object\'s basic function '
        '(e.g. seat and supports for a chair) together with all explicitly requested parts, '
        'composite roles, shape differences (such as thin, curved, asymmetric), and sub-element '
        'counts.\n'
        '- State the 3D orientation and exact physical attachment of each part using ONE '
        'consistent global orientation across all sentences: orient upright objects and slender '
        'cylindrical or axial handheld items (bottles, cups, handles, tools, pencils, pens, '
        'brushes) vertically along +Z (never describe them as extending horizontally while '
        'mounting parts on top); reserve horizontal main bodies only for naturally wide/low '
        'objects such as tables, beds, benches, or vehicles. State which central body each '
        'secondary part connects to (e.g. legs under a seat, backrest at the rear top edge, '
        'head atop a handle).\n'
        '- Use ONE consistent name per physical part — never refer to the same part with two '
        'synonyms (such as "handle" and "shaft"), do not call a single repeated set of identical '
        'parts an "assembly", and do not invent extra connectors or sub-parts.\n'
        '- Describe only externally visible structural parts joined at outer contact surfaces — '
        'never model hidden internal cores, shafts, or mechanisms enclosed inside a solid body '
        '(for a functional tip/point or protruding element, model only its exposed exterior part '
        'attached at the outer end face).\n'
        '- Keep forbidden exclusions absent; never add them as optional elements.\n'
        '- NEVER mention colors, materials, finishes, patterns, dimensions, or coordinates.', _Construction, 4096),
    "children": _Decision(
        'List the immediate visible structural components of this construction. Return JSON '
        '{"children":[...]} where EVERY item includes name, role, kind, count, and copies.\n'
        'Format example (do not copy its words): {"name":"lid","role":"flat removable top cover",'
        '"kind":"part","count":1,"copies":[]}.\n'
        'Rules:\n'
        '- ALWAYS include a descriptive English snake_case "name" on EVERY item (never omit "name") '
        'and write each "role" specifically from construction. Leave "copies": [] unless count > 1 '
        'with distinct placement names.\n'
        '- Include the primary structural body and every visible component stated in construction; '
        'omit only the parent container itself when decomposing a subassembly.\n'
        '- If construction refers to the same part using two words (e.g. "handle" and "shaft"), '
        'emit ONE part, never duplicate roles.\n'
        '- Use kind "part" with count N for repeated identical copies of ONE component type '
        '(e.g. 4 legs or 6 thin sticks) — NEVER wrap one repeated part type in a wrapper group.\n'
        '- Use kind "group" ONLY for a separable subassembly containing 2+ distinct part types '
        'named in construction. Every group\'s role MUST be self-contained and explicitly list '
        'all sub-parts, counts, shapes, and arrangement inside it, because that group will be '
        'decomposed from its role alone.\n'
        '- Never invent unmentioned or hidden internal parts (no internal cores, inner rods, '
        'linings, padding, cushions, outer shells, extra frames, hidden hardware, fasteners, '
        'tracks, stops, hinges, or extra connectors) — list only externally visible exterior parts.\n'
        '- A solid single-piece object is one part. Never use generic placeholder text.', _Children, 8192),
    "envelope": _Decision(
        'Estimate the tight overall bounding box of this object in metres in its natural upright '
        'orientation (X = width left-right, Y = depth front-back with -Y front and +Y back, '
        'Z = height with +Z up). Return JSON {"size_m":[width_x,depth_y,height_z]}.\n'
        'Rules:\n'
        '- Satisfy any explicit dimensions in input.\n'
        '- When no dimensions are supplied, estimate realistic typical real-world dimensions in '
        'metres matching true everyday scale (e.g. slender handheld items like pens/pencils/brushes '
        '~0.007-0.02 m wide/deep and ~0.12-0.25 m long; larger hand tools/utensils ~0.10-0.40 m '
        'long and ~0.03-0.15 m wide/deep; chairs/stools/tables ~0.45-1.50 m) — never inflate small '
        'hand-held items to furniture scale.\n'
        '- For cylindrical, round, or radially symmetric upright objects (e.g. bottles, cups, poles, '
        'pencils, pens, round stools), ALWAYS set width_x == depth_y (exact same positive number, '
        'e.g. [0.008, 0.008, 0.19] — NEVER flatten one horizontal axis smaller than the other) '
        'and place the long axis along height_z.\n'
        '- Estimate the TIGHT bounding box of the assembled parts with no empty padding around them.\n'
        '- Use refusal ONLY when explicit dimensions are physically impossible or contradictory, '
        'never because dimensions were omitted.',
        _Size, 256,
    ),
    "dimensions": _Decision(
        'Give the bounding-box dimensions of ONE copy of this design in metres in its assembled '
        'orientation (X = width, Y = depth, Z = height, +Z up). Return {"size_m":[x,y,z]} '
        'consistent with envelope_m and any explicit dimensions.', _Size, 256, thinking=False),
    "interface": _Decision(
        'Declare which local face(s) of THIS design physically meet its neighbouring designs. '
        'Return JSON with key interfaces: list of {node, kind, normal, freedom, area_fraction}.\n'
        'Local axes (+Z up, -Y front, +Y back, +X right, -X left):\n'
        '- normal is the OUTWARD face of THIS design pointing toward node:\n'
        '  * "+z" = TOP face of THIS design (use when node sits ABOVE this design)\n'
        '  * "-z" = BOTTOM face of THIS design (use when node sits BELOW this design)\n'
        '  * "+x"/"-x" = right/left side face; "+y"/"-y" = back/front side face\n'
        '  Polarity check: if THIS design is the upper piece sitting on top of node, THIS design\'s '
        'contact face is "-z"; if THIS design is the lower piece supporting node on top, its contact face is "+z".\n'
        '- kind: "fastening" (rigidly joined), "bearing" (rests under load), "free_contact", or "no_contact".\n'
        '- freedom: list of local slide/lift directions ([] for rigid fastening or soft bearing).\n'
        '- area_fraction is the dimensionless fraction of the chosen face that participates in the contact, '
        'strictly > 0 and <= 1.0 as a plain decimal (e.g. 0.25, 0.5, 1.0; NEVER in m² and NEVER > 1.0).\n'
        '- Distinct parts mounted at opposite ends or opposite sides of this design (e.g. top vs bottom, '
        'tip vs rear cap, front vs back, left vs right) MUST use opposite outward normals ("+z" vs "-z", '
        '"+x" vs "-x", "+y" vs "-y"); never pile two full-face neighbours onto the same face.\n'
        '- If "repair" reports "no interface with <node> was decided", you MUST include an entry '
        'for that exact <node> with a valid outward normal and area_fraction in (0, 1].\n'
        '- If "repair" includes "preserve_normals", copy every listed unaffected neighbour\'s exact '
        'normal(s) verbatim unchanged; adjust only the failing neighbour(s).\n'
        '- Include an entry for every neighbour in neighbours that touches or may touch this '
        'design (when unsure, include it rather than omitting it). Do not move neighbours or change design size.',
        _Interfaces, 4096, thinking=False),
    "shape_class": _Decision(
        'Classify the geometric form of this design from its role, extents, contacts, and shape '
        'features. Return JSON {"kind":"...","reason":"brief form justification"}.\n'
        'Choose kind:\n'
        '- "revolved": cylindrical, round, or turned parts (handles, grips, shafts, rods, sticks, '
        'dowels, round legs/posts, bottles, cups) — prefer "revolved" for slender shafts/handles '
        'unless explicitly described as a flat board, plank, or square beam;\n'
        '- "rigid": flat slabs, boards, panels, blocks, boxes, rectangular heads, frames, or square beams;\n'
        '- "curved": swept or bent bars/rails/hooks;\n'
        '- "soft_volume": cushions/upholstery;\n'
        '- "flexible_surface": drapes/sheets;\n'
        '- "organic": sculpted irregular form.',
        _ShapeClass, 1024, thinking=False, allow_refusal=False),
    "shape_method": _Decision(
        'Pick one build method from available matching shape_class. Return JSON '
        '{"method":"...","reason":"brief justification"}.\n'
        'Typical mapping: rigid -> extrude (or loft); revolved -> revolve; curved -> sweep or bend; '
        'soft_volume/organic -> loft or sculpt; flexible_surface -> mesh or loft. '
        'Choose only from available; do not give numeric parameters.',
        _ShapeMethod, 1024, thinking=False, allow_refusal=False),
    "proportions": _Decision(
        'Size each non-fixed direct child as a fraction of its parent group.size_m = [X, Y, Z] (+Z up). '
        'Return JSON {"proportions":[{"name":"exact_child_name","share":[sx,sy,sz]}]}.\n'
        'Rules:\n'
        '- Every share value MUST be strictly positive in (0.01, 1.0] (NEVER negative, 0, or > 1). '
        'Resulting size of ONE copy is [sx*X, sy*Y, sz*Z] metres.\n'
        '- Round/cylindrical shafts (handles, poles, legs, rods, sticks): equalize physical diameter '
        '(sx * X == sy * Y, e.g. X=0.04, Y=0.12 -> sx=0.60, sy=0.20).\n'
        '- Wide horizontal parts (seats, tops, plates, tool heads): span ~0.9-1.0 on X/Y, compact Z (~0.06-0.20).\n'
        '- Stacked tiers joined end-to-end along Z (e.g. body + tip + cap + eraser, legs + seat + backrest, '
        'handle + head) MUST split Z with positive shares summing to <= 1.0 (e.g. 0.72+0.13+0.07+0.08 or '
        '0.85+0.15) — NEVER give multiple end-to-end stacked parts sz = 1.0! Stacked tiers do NOT split X/Y; '
        'side-by-side parts split X or Y. For count > 1, give ONE copy\'s share.\n'
        '- On "repair" for overflow or invalid share, reduce positive shares so stacked tiers sum to <= 1.0 '
        'with EVERY value in (0.01, 1.0]; NEVER use negative numbers or repeat rejected values.\n'
        '- Include every child not in fixed; omit fixed children. No metres, poses, or new parts.',
        _Proportions, 8192, thinking=False),
    "connections": _Decision(
        'Build the physical connectivity graph connecting all instances to one root. Return JSON '
        'with keys root (exact root instance id), links (list of {"a":"parent_id","b":"child_id"}), '
        'and axis_relations (list, [] when none apply).\n'
        'Rules:\n'
        '- Choose the central or primary load-bearing body as root (e.g. main body, seat, frame, handle).\n'
        '- Always put the piece closer to root in "a" and the attached piece in "b" (for every '
        'direct attachment to root, put a = root and b = attached instance).\n'
        '- Add links ONLY between pieces that physically touch — connect each repeated copy '
        'directly to the central body it touches (never chain independent legs/sticks together, '
        'and do not attach upper parts to legs when they mount on the main body/seat).\n'
        '- Every instance in input must be reachable from root.\n'
        '- axis_relations: leave as [] unless two elongated rod/bar/handle/head pieces explicitly '
        'meet at a known 90-degree T-joint (end+side => "perpendicular") or collinear end-to-end '
        'joint (end+end => "parallel"). NEVER add an axis_relation involving a flat slab/seat/panel '
        'or claiming two vertical bars are perpendicular; when unsure, return []. No sizes or coordinates.',
        _Connections, 12288),
    "relations": _Decision(
        'Which directed spatial relations strictly hold between these two joined pieces? Return '
        'JSON {"relations":[...]} where each item has kind, a (subject instance id), b (reference '
        'instance id), and overlap/gap_m/plane where applicable.\n'
        'Rules (a is the subject, b the reference; +Z is up, -Y is front, +Y is back):\n'
        '- supported_by(a, b) means a rests on b (a is ABOVE b along +Z and touches it) and '
        'requires "overlap" in (0, 1] (minimum fraction of a\'s footprint resting on b). '
        'Never invert a and b: the upper supported piece is a, the lower supporting piece is b. '
        'Never emit contradictory vertical claims (e.g. supported_by(X, Y) and above(Y, X)). '
        'Because overlap is a MINIMUM threshold, keep it conservative: use a small value like '
        '0.02 whenever b is narrower than a (such as one leg under a seat or a slender handle '
        'under a wider head), and at most 0.25 when a sits on a wider b. Omit gap_m (or use 0) '
        'when pieces touch directly.\n'
        '- Check contact normals when provided: if piece X meets piece Y on X\'s "-z" bottom and '
        'Y\'s "+z" top, X is above Y; if the joint attaches to a side face (+-x or +-y) rather '
        'than top/bottom (+z/-z) and construction does not state vertical stacking, do NOT claim '
        'supported_by or aligned_with (return {"relations":[]}).\n'
        '- above(a, b): all of a is higher than all of b along +Z.\n'
        '- behind(a, b): all of a lies strictly past b\'s +Y back face with zero Y overlap '
        '(do NOT use behind when a sits on top of b\'s rear edge).\n'
        '- inside(a, b) means a lies inside b (its entire volume is enclosed within b; NEVER claim '
        'inside when a is attached to an outer face of b and extends outside b).\n'
        '- aligned_with(a, b): centers of a and b lie on one shared line (do NOT use for corner '
        'or off-center attachments). parallel: collinear long axes. perpendicular: 90-degree axes. '
        'mirrored_about: requires "plane" such as "+x".\n'
        '- When "copies" is present, answer for the representative pair in joint; the engine applies '
        'the same relation to every copy.\n'
        '- If "repair" reports an overlap or relation failure, lower overlap below the measured '
        'fraction or remove the failing relation; NEVER repeat the rejected values.\n'
        '- Include gap_m only when a real non-zero gap exists. Return only relations guaranteed by '
        'construction and geometry, or {"relations":[]} when unsure.',
        _Relations, 2048, thinking=False, allow_refusal=False),
    "contact": _Decision(
        'Specify exact contact faces and UV points where pieces a and b meet. Return JSON '
        '{"a":{"normal":"...","uv":[u,v]},"b":{"normal":"...","uv":[u,v]}} '
        '(plus "layout" when "copies" lists multiple identical copies).\n'
        'Rules:\n'
        '- Local axes: +Z up (top), -Z down (bottom), -Y front, +Y back, +X right, -X left.\n'
        '- When allowed_normals is given for a or b, choose normal STRICTLY from that side\'s '
        'allowed_normals; never pick another face.\n'
        '- Mated outward faces point toward each other: if piece a sits above piece b, a uses "-z" '
        '(bottom) and b uses "+z" (top); if a sits below b, a uses "+z" (top) and b uses "-z" (bottom). '
        'Never give both stacked pieces the same Z sign.\n'
        '- uv = [u, v] MUST satisfy 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 (NEVER negative, NEVER > 1; '
        '0.5 = center): [y, z] for +-x, [x, z] for +-y, [x, y] for +-z (on +-z, u=0..1 is left-to-right X, '
        'v=0 is front -Y, v=1 is back +Y).\n'
        '- Placement & copy spacing:\n'
        '  * For a single link (no "copies"), use [0.5, 0.5] on BOTH faces whenever the attachment '
        'is centered (such as a handle, shaft, post, or pedestal meeting a head, body, or top); '
        'shift u or v away from 0.5 ONLY when the design explicitly mounts near an edge or corner.\n'
        '  * When "copies" is present, set copy_end\'s uv to [0.5, 0.5], set the host\'s uv to the '
        'group anchor ([0.5, 0.5] when centered or spread across corners; near the +Y back edge with '
        'v close to 1 when a backrest row sits along the rear edge), and pick "layout": "corners" '
        '(4 corners such as 4 legs), "row_u" (row left-to-right along u such as backrest sticks), '
        '"row_v" (row/stack along v such as stacked drawers), or "grid".\n'
        '- If "repair" reports a uv bound error, replace out-of-range coordinates with valid values '
        'in [0.0, 1.0]; NEVER repeat rejected values.',
        _Contact, 512, thinking=False, allow_refusal=False),
    "binding": _Decision(
        'Which designs does this one explicit requirement apply to? Return JSON {"designs":[...]} '
        'using exact design ids from input.\n'
        '- If requirement.target names the whole object, include all designs forming that object.\n'
        '- If requirement.target names a specific part or sub-part, include ONLY the matching '
        'design id(s); never transfer a color, material, or shape to unrelated parts.\n'
        '- Return {"designs":[]} if no design matches.', _Binding, 1024, thinking=False),
    "check_intent": _Decision(
        'Compare prompt with intent. Return JSON with finding (1-2 concise factual sentences), '
        'passed (boolean), violated (list of violated requirement ids or "object", [] when passed), '
        'and discrepancy (only when passed is false).\n'
        'Fail if:\n'
        '- object is missing, generic, or placeholder text;\n'
        '- any stated component, count, or explicit material/color/shape modifier is missing, '
        'invented, or leaked onto the wrong part/whole object;\n'
        '- a composite part with repeated elements lost either the named composite part itself '
        'or the belonging of its counted elements to that part;\n'
        '- a negation was turned into a mandatory part;\n'
        '- a count or separate component list was placed into relief or constraint instead of its '
        'own requirement with target and count.\n'
        'A wording preference is not a violation.', _Verdict, 6144),
    "check_construction": _Decision(
        'Check whether construction can perform the requested function with these structural '
        'requirements. Return JSON with finding (1-2 concise factual sentences), passed (boolean), '
        'violated (list of violated requirement ids or "construction", [] when passed), and '
        'discrepancy (only when passed is false).\n'
        'Fail (citing "construction" and any unmet requirement ids) if:\n'
        '- functional completeness of the basic object structure is missing (e.g. a chair without '
        'a seat or supports, reduced only to legs and braces);\n'
        '- any explicitly requested part, composite role, count, or shape difference is absent '
        'or disconnected;\n'
        '- a forbidden exclusion was added.\n'
        'Never fail for omitting hidden internal cores, fillings, or concealed mechanisms inside a '
        'solid body: only externally visible structural parts are modeled.\n'
        'Judge function, structural roles, counts, shape differences, and forbidden exclusions '
        'only: colors, materials, patterns, surface relief, fabrics, and numeric dimensions belong '
        'to later stages and are NEVER violations here. Do not invent requirements.', _Verdict, 6144),
    "check_children": _Decision(
        'Check whether children faithfully decompose construction and explicit requirements. '
        'Return JSON with finding (1-2 concise factual sentences), passed (boolean), violated '
        '(list of violated component names, requirement ids, or "construction", [] when passed), '
        'and discrepancy (only when passed is false).\n'
        'Fail if:\n'
        '- any component uses generic placeholder text instead of a concrete role;\n'
        '- a primary structural body or any explicitly requested part/count from construction is missing;\n'
        '- a group child\'s role drops the sub-parts, shapes, or counts from construction that belong inside it;\n'
        '- unmentioned parts, hidden internal hardware, padding/shells, or duplicate roles were invented.\n'
        'Ignore naming style and surface finishes.', _Verdict, 6144),
    "details": _Decision(
        'List secondary surface relief features requested on THIS design only. Return JSON '
        '{"detail":[...]} with id, purpose, face, priority, effect, depends_on.\n'
        '- Ground each item in an explicit surface relief requirement (grooves, ribs, bevels, '
        'carving); never add unrequested decoration.\n'
        '- If relief is empty or the requested item is already a separate component in the '
        'assembly, return {"detail":[]} instead of inventing features or refusing.',
        _Details, 4096, thinking=False),
    # FIX-13: the way of building a need is its own decision, so a method the mesh
    # cannot execute is corrected here instead of rewriting what was requested.
    "detail_method": _Decision(
        'Pick one build method per requested feature id (keep the exact id list intact). Return '
        'JSON {"method":[{"id":"...","kind":"...","reason":"..."}]}.\n'
        'Kinds: groove (cut channel), ribs (parallel raised bands), bevel (round rim/perimeter), '
        'pad (raised island inside an existing recess in depends_on), micro (surface map relief), '
        'color (tint only). Prefer micro/color for fine texture or shade rather than cutting the mesh.',
        _DetailMethods, 4096, thinking=False),
    "soft": _Decision(
        'Choose cloth simulation settings for this fabric in metres: kind, sim_edge_m, '
        'render_edge_m, and applicable cloth settings.', SoftIntent, 2048, thinking=False),
}


def _id(session: str, node: str, scope: str = "root") -> str:
    return f"{session}_planner" if node == "plan" else f"{session}_a1_{node}_{scope}"


def planning_step(session: str, node: str = "intent", scope: str = "root", *,
                  parents: list[str] | None = None, **params: Any) -> PipelineStep:
    engine = node in ("inventory", "plan")
    return PipelineStep(
        id=_id(session, node, scope), name="Assembly Planning" if node == "plan" else f"A1 {node}: {scope}",
        agent="generative", function="assembly_plan" if node == "plan" else "assembly_decision",
        params={"node": node, "scope_id": scope, **params}, depends_on=parents or [],
        pass_name=Pass.PLAN.value, key=str(StepKey(Pass.PLAN, scope, node)),
        executor=(Executor.CPU if engine else Executor.LLM).value,
    )


def _face_area(size_m: Sequence[float], normal: str) -> float:
    """Exact area in m² of the local bounding-box face for ``normal``."""
    axis = "xyz".index(normal[1])
    dims = [float(size_m[i]) for i in range(3) if i != axis]
    return dims[0] * dims[1]


def _derive_interface_areas(value: dict[str, Any], size_m: Sequence[float]) -> dict[str, Any]:
    """Attach deterministic ``area_m2`` derived from ``area_fraction * face_area`` to each interface."""
    enriched = []
    for item in value["interfaces"]:
        face_area = _face_area(size_m, item["normal"])
        raw = face_area * float(item["area_fraction"])
        area_m2 = min(face_area, float(f"{raw:.6g}")) if raw > 0.0 else 0.0
        enriched.append({**item, "area_m2": area_m2})
    return {**value, "interfaces": enriched}


def _interface_reply_view(interfaces: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Project stored interface entries back to model-owned fields, omitting derived ``area_m2``."""
    allowed = set(_Interface.model_fields)
    return [{k: v for k, v in item.items() if k in allowed} for item in interfaces]


def _rejected_fragment(
    payload: dict[str, Any], allowed_fields: set[str], exc: ValueError,
) -> dict[str, Any] | None:
    """Return only the offending sub-values for a validation retry without priming full-reply parroting."""
    if not isinstance(exc, ValidationError):
        # Custom _validate() violations already name the exact offending values and limits;
        # echoing the entire previous JSON object primes small models to copy it verbatim.
        return None
    bad_indices: dict[str, set[int]] = {}
    bad_fields: set[str] = set()
    for error in exc.errors():
        loc = error.get("loc") or ()
        if not loc or not isinstance(loc[0], str) or loc[0] not in allowed_fields:
            continue
        field = loc[0]
        if len(loc) >= 2 and isinstance(loc[1], int) and isinstance(payload.get(field), list):
            bad_indices.setdefault(field, set()).add(loc[1])
        else:
            bad_fields.add(field)
    fragment: dict[str, Any] = {}
    for field, indices in bad_indices.items():
        items = payload[field]
        selected = [items[idx] for idx in sorted(indices) if 0 <= idx < len(items)]
        if selected:
            fragment[field] = selected
    for field in bad_fields:
        if field not in fragment and field in payload:
            fragment[field] = payload[field]
    return fragment or None


def _local(child: dict[str, Any], index: int) -> str:
    return child.get("name") or f"{child['kind']}_{index + 1}"


def _scoped(parent: str, name: str) -> str:
    value = f"{parent}_{name}" if parent else name
    return value if len(value) <= 40 else f"{value[:27]}_{digest_inputs(value)[:12]}"


def _user_stated_size(context: ExecutionContext, design: str) -> list[float] | None:
    """Explicit 3D metric dimensions stated by the user in intent for this design, if any."""
    intent = context.artifacts.get(_id(context.session_id, "intent"))
    if not intent or not intent.get("requirements"):
        return None
    if not context.artifacts.get(_id(context.session_id, "inventory")):
        return None
    for fact in _facts(context, design):
        if dimensions := fact.get("dimensions"):
            # A stated size is metres or a simple relation; the engine, not a share,
            # decides what it means. Only a fully metric triple can be fixed here.
            if isinstance(dimensions, (list, tuple)) and len(dimensions) == 3 and all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value <= 10
                for value in dimensions
            ):
                width, depth, height = (float(value) for value in dimensions)
                return [width, depth, height]
    return None


def _stated_size(context: ExecutionContext, design: str) -> list[float] | None:
    """The size the user or an accepted decision fixed for this design, if any."""
    if accepted := context.artifacts.get(_id(context.session_id, "dimensions", design)):
        if accepted.get("size_m"):
            return list(accepted["size_m"])
    return _user_stated_size(context, design)


def _fixed_size(context: ExecutionContext, design: str) -> list[float] | None:
    """A size the shares may not overwrite: stated by the user or already accepted."""
    if accepted := context.artifacts.get(_id(context.session_id, "dimensions", design)):
        if accepted.get("size_m"):
            return list(accepted["size_m"])
    return _stated_size(context, design)


def _derived(context: ExecutionContext) -> dict[str, list[float]]:
    """Every size the engine derived from a group's shares.

    A pure function of what is already decided: the accepted proportion answers,
    the sizes they imply, and the envelope. Recomputing it from the artifacts means
    a cache hit, a resumed round or a replan re-derives the same metres rather than
    depending on mutable state that a fresh context would not carry.
    """
    session = context.session_id
    inventory = context.artifacts.get(_id(session, "inventory"))
    if not inventory:
        return dict(context.variables.get("_derived_sizes") or {})
    # Walk parents before their leaves, so a nested group's extent is already in
    # metres when its own children are derived. This is the same order the graph
    # uses, and it keeps the function free of recursion into itself.
    order = {item["id"]: index for index, item in enumerate(inventory["groups"])}
    sizes: dict[str, list[float]] = {}
    for group in sorted(inventory["groups"], key=lambda item: (item["id"].count("_"), order[item["id"]])):
        key = group["id"]
        decided = context.artifacts.get(_id(session, "proportions", key or "root"))
        if not decided:
            continue
        if key:
            extent = sizes.get(key)
            if extent is None:
                continue
        else:
            envelope = context.artifacts.get(_id(session, "envelope"))
            if not envelope:
                continue
            extent = list(envelope["size_m"])
        children = context.artifacts.get(_id(session, "children", key or "root"), {}).get("children", ())
        shares = {item["name"]: item["share"] for item in decided.get("proportions", ())}
        for index, child in enumerate(children):
            name = _local(child, index)
            design = _scoped(key, name)
            # An explicit size wins over a share, so a stated thickness survives a
            # change to its parent's extent.
            if stated := _stated_size(context, design):
                sizes[design] = stated
                continue
            if name in shares:
                # A share of the parent's extent is the size, in metres, at once.
                # Registering it here also gives a nested group the extent its own
                # children divide, so one walk derives the whole hierarchy.
                sizes[design] = [
                    round(float(limit) * float(share), 6) for limit, share in zip(extent, shares[name])
                ]
    sizes.update(context.variables.get("_derived_sizes") or {})
    sizes.update(context.metadata.get("derived_sizes") or {})
    return sizes


def _group_extent(context: ExecutionContext, group: str) -> tuple[float, float, float]:
    """The parent's extent: its own size, or the envelope at the root."""
    if not group:
        return tuple(context.get_artifact(_id(context.session_id, "envelope"))["size_m"])
    derived = _derived(context).get(group)
    if derived is None:
        raise GenerativeError(f"unfinished proportions:{group}: the parent's extent is not decided")
    width, depth, height = derived
    return width, depth, height


def _derived_sizes(
    context: ExecutionContext, group: str, shares: dict[str, tuple[float, float, float]],
) -> dict[str, tuple[float, float, float]]:
    """Metres per design, derived from the parent's extent and the child's share.

    The engine, not the model, turns fractions into sizes. An explicit user value
    always wins, so a repair that widens the parent rescales the children that
    depend on it and leaves a stated thickness alone.
    """
    session = context.session_id
    children = context.get_artifact(_id(session, "children", group or "root"))["children"]
    extent = _group_extent(context, group)
    sizes: dict[str, tuple[float, float, float]] = {}
    missing: list[str] = []
    for index, child in enumerate(children):
        name = _local(child, index)
        design = _scoped(group, name)
        # A group is sized by its share too: its own children divide that extent.
        explicit = context.artifacts.get(_id(session, "dimensions", design))
        if explicit and "size_m" in explicit:
            width, depth, height = explicit["size_m"]
            sizes[design] = (width, depth, height)
        elif name in shares:
            width, depth, height = (round(float(limit) * float(share), 6)
                                    for limit, share in zip(extent, shares[name]))
            sizes[design] = (width, depth, height)
        else:
            missing.append(name)
    if missing:
        raise GenerativeError(f"unfinished proportions:{group or 'root'}: no share for {', '.join(missing)}")
    return sizes


def _inventory(context: ExecutionContext) -> dict[str, Any]:
    designs: list[dict[str, Any]] = []
    instances: list[dict[str, str]] = []
    groups: list[dict[str, str]] = [{"id": "", "parent": "", "role": ""}]
    caps = active_profile().assembly

    def visit(group: str, group_parent: str, prefixes: list[str]) -> None:
        children = context.get_artifact(_id(context.session_id, "children", group or "root"))["children"]
        for index, child in enumerate(children):
            name = _local(child, index)
            design = _scoped(group, name)
            count = child["count"]
            if len(prefixes) * count + len(instances) > caps.instances:
                diagnostic = f"unfinished children:{design}: instance limit {caps.instances}"
                context.variables["_axis_failure"] = (None, {
                    "source": "graph_limit",
                    "scope_id": group or "root",
                    "instances": [],
                    "diagnostic": diagnostic,
                    "expected": f"at most {caps.instances} total instances",
                    "measured": {"instances": len(prefixes) * count + len(instances), "limit": caps.instances},
                })
                raise GenerativeError(diagnostic)
            copies = child.get("copies") or ([name] if count == 1 else [f"{name}_{i + 1}" for i in range(count)])
            names = [_scoped(prefix, copy) for prefix in prefixes for copy in copies]
            if child["kind"] == "group":
                # A group is a design with its own extent: record its place before
                # descending, so a share of it can be derived from its own parent.
                groups.append({"id": design, "parent": group, "role": child["role"]})
                visit(design, group, names)
            else:
                if len(designs) >= caps.designs:
                    diagnostic = f"unfinished children:{design}: design limit {caps.designs}"
                    context.variables["_axis_failure"] = (None, {
                        "source": "graph_limit",
                        "scope_id": group or "root",
                        "instances": [],
                        "diagnostic": diagnostic,
                        "expected": f"at most {caps.designs} distinct designs",
                        "measured": {"designs": len(designs) + 1, "limit": caps.designs},
                    })
                    raise GenerativeError(diagnostic)
                designs.append({"id": design, "role": child["role"], "count": len(names), "group": group})
                instances.extend({"id": copy, "part": design} for copy in names)

    visit("", "", [""])
    for items in (designs, instances, groups):
        if len({item["id"] for item in items}) != len(items):
            raise GenerativeError("ambiguous expanded identifiers; give distinct local names")
    return {"designs": designs, "instances": instances, "groups": groups}


def _groups(context: ExecutionContext) -> list[str]:
    """Every group with children to size, ordered parents before their leaves."""
    inventory = context.get_artifact(_id(context.session_id, "inventory"))
    return [group["id"] for group in inventory["groups"]]


def _group_parent(context: ExecutionContext, group: str) -> str:
    inventory = context.get_artifact(_id(context.session_id, "inventory"))
    return next(item["parent"] for item in inventory["groups"] if item["id"] == group)


def _targets(fact: dict[str, Any], inventory: dict[str, Any], context: ExecutionContext) -> list[str]:
    target = fact["target"].casefold()
    direct = [d["id"] for d in inventory["designs"] if target in (d["id"], d["role"].casefold())]
    if len(direct) == 1:
        return direct
    if len(inventory["designs"]) == 1:
        return [inventory["designs"][0]["id"]]
    bound = context.get_artifact(_id(context.session_id, "binding", fact["id"]))
    return bound["designs"] if bound else []


def _facts(context: ExecutionContext, design: str) -> list[dict[str, Any]]:
    inventory = context.get_artifact(_id(context.session_id, "inventory"))
    intent = context.get_artifact(_id(context.session_id, "intent"))
    return [r for r in intent["requirements"] if design in _targets(r, inventory, context)]


def _construction_intent_slice(intent: dict[str, Any]) -> dict[str, Any]:
    """Project accepted intent to functional/structural fields only for A1 check_construction."""
    requirements = []
    for item in intent.get("requirements", ()):
        projected: dict[str, Any] = {
            "id": item["id"],
            "target": item["target"],
            "source": item.get("source", "explicit"),
        }
        for field in _CONSTRUCTION_STRUCTURAL_FIELDS:
            if _has_meaningful(item, field):
                projected[field] = item[field]
        requirements.append(projected)
    return {
        "object": intent["object"],
        "requirements": requirements,
        "forbidden": intent.get("forbidden", []),
    }


def _known_critic_ids(node: str, request: dict[str, Any]) -> set[str]:
    """Recorded ids a critic may cite in ``violated``, shared by schema and local validation."""
    if node == "check_children":
        # A missing piece is named by the requirement it fails to satisfy, and an
        # invented one by the component name; both are recorded facts, so a critic
        # cannot add a new mandatory item of its own.
        known = {child.get("name") or str(index) for index, child in enumerate(request["children"])}
        known |= {item["id"] for item in request["explicit"]}
        known |= {item["target"] for item in request["explicit"]}
        known |= {"construction", "structure"}
        return known
    known = {item["id"] for item in request.get("intent", {}).get("requirements", [])}
    if node == "check_intent":
        known.add("object")
    elif node == "check_construction":
        known.add("construction")
    return known


def _critic_schema(node: str, request: dict[str, Any]) -> dict[str, Any]:
    """Critic JSON Schema: shared leading ``finding`` before ``passed``, narrowed ``violated`` enum."""
    finding_spec = {"type": "string", "minLength": 1, "maxLength": _CRITIC_FINDING_MAX_LENGTH}
    allowed_ids = sorted(item for item in _known_critic_ids(node, request) if _IDENTIFIER_RE.fullmatch(item))
    violated_item: dict[str, Any] = (
        {"type": "string", "enum": allowed_ids}
        if allowed_ids
        else {"type": "string", "pattern": _ID_PATTERN}
    )
    passing = {
        "type": "object",
        "properties": {
            "finding": finding_spec,
            "passed": {"const": True},
            "violated": {"const": []},
        },
        "required": ["finding", "passed", "violated"],
        "additionalProperties": False,
    }
    failing = {
        "type": "object",
        "properties": {
            "finding": finding_spec,
            "passed": {"const": False},
            "violated": {
                "type": "array",
                "minItems": 1,
                "maxItems": 16,
                "items": violated_item,
            },
            "discrepancy": {"type": "string", "minLength": 1, "maxLength": _CRITIC_DISCREPANCY_MAX_LENGTH},
        },
        "required": ["finding", "passed", "violated", "discrepancy"],
        "additionalProperties": False,
    }
    return with_refusal({"anyOf": [passing, failing]})


@dataclass(frozen=True)
class _LinkGroup:
    scope_id: str
    indices: tuple[int, ...]
    host_end: Literal["a", "b"] | None
    copy_end: Literal["a", "b"] | None


def _is_anonymous_copy(instance_id: str, design_id: str) -> bool:
    prefix = f"{design_id}_"
    return instance_id.startswith(prefix) and instance_id[len(prefix):].isdigit()


def _link_groups(links: Sequence[Mapping[str, str]], inventory: Mapping[str, Any]) -> list[_LinkGroup]:
    """Group repeated anonymous-copy links sharing the same host instance and copy design."""
    inst_to_part = {item["id"]: item["part"] for item in inventory["instances"]}
    buckets: dict[tuple[Any, ...], list[int]] = {}
    meta: dict[tuple[Any, ...], tuple[Literal["a", "b"] | None, Literal["a", "b"] | None]] = {}
    order: list[tuple[Any, ...]] = []
    for index, link in enumerate(links):
        a, b = link["a"], link["b"]
        pa, pb = inst_to_part[a], inst_to_part[b]
        a_anon = _is_anonymous_copy(a, pa)
        b_anon = _is_anonymous_copy(b, pb)
        if b_anon and not a_anon:
            key: tuple[Any, ...] = ("a_host", a, pb)
            ends: tuple[Literal["a", "b"] | None, Literal["a", "b"] | None] = ("a", "b")
        elif a_anon and not b_anon:
            key = ("b_host", b, pa)
            ends = ("b", "a")
        else:
            key = ("single", index)
            ends = (None, None)
        if key not in buckets:
            buckets[key] = []
            meta[key] = ends
            order.append(key)
        buckets[key].append(index)
    groups: list[_LinkGroup] = []
    for key in order:
        indices = tuple(buckets[key])
        host_end, copy_end = meta[key] if len(indices) > 1 else (None, None)
        groups.append(_LinkGroup(
            scope_id=f"link_{indices[0]}",
            indices=indices,
            host_end=host_end,
            copy_end=copy_end,
        ))
    return groups


def _face_axes(normal: str) -> tuple[int, int]:
    dropped = "xyz".index(normal[1])
    axes = [i for i in range(3) if i != dropped]
    return axes[0], axes[1]


def _linspace(lo: float, hi: float, count: int) -> list[float]:
    if count <= 1:
        return [round((lo + hi) / 2.0, 4)]
    step = (hi - lo) / (count - 1)
    return [round(lo + i * step, 4) for i in range(count)]


def _auto_copy_layout(
    base_uv: tuple[float, float],
    count: int,
    host_normal: str,
    face_u: float,
    face_v: float,
    copy_u: float,
    copy_v: float,
) -> str:
    u0, v0 = base_uv
    if (v0 < 0.25 or v0 > 0.75) and 0.25 <= u0 <= 0.75:
        return "row_u"
    if (u0 < 0.25 or u0 > 0.75) and 0.25 <= v0 <= 0.75:
        return "row_v"
    if (
        count == 4
        and host_normal[1] == "z"
        and min(face_u, face_v) / max(face_u, face_v, 1e-6) >= 0.35
        and 2.0 * copy_u <= face_u * 1.25
        and 2.0 * copy_v <= face_v * 1.25
    ):
        return "corners"
    fit_u = face_u / max(copy_u, 1e-6)
    fit_v = face_v / max(copy_v, 1e-6)
    if fit_v > fit_u * 1.2:
        return "row_v"
    return "row_u"


def _distribute_copy_uvs(
    base_uv: tuple[float, float],
    count: int,
    host_size: Sequence[float],
    host_normal: str,
    copy_size: Sequence[float],
    copy_normal: str,
    layout: str | None = None,
) -> list[tuple[float, float]]:
    """Deterministically spread `count` identical copies across the host contact face."""
    if count <= 1:
        return [(round(float(base_uv[0]), 4), round(float(base_uv[1]), 4))]
    hu_idx, hv_idx = _face_axes(host_normal)
    cu_idx, cv_idx = _face_axes(copy_normal)
    face_u = max(float(host_size[hu_idx]), 1e-6)
    face_v = max(float(host_size[hv_idx]), 1e-6)
    copy_u = max(float(copy_size[cu_idx]), 1e-6)
    copy_v = max(float(copy_size[cv_idx]), 1e-6)

    margin_u = min(0.25, max(0.08, 0.5 * copy_u / face_u))
    margin_v = min(0.25, max(0.08, 0.5 * copy_v / face_v))
    lo_u, hi_u = margin_u, 1.0 - margin_u
    lo_v, hi_v = margin_v, 1.0 - margin_v

    chosen = layout or _auto_copy_layout(base_uv, count, host_normal, face_u, face_v, copy_u, copy_v)
    u0 = round(min(1.0, max(0.0, float(base_uv[0]))), 4)
    v0 = round(min(1.0, max(0.0, float(base_uv[1]))), 4)

    if chosen == "corners":
        if count == 4:
            return [
                (round(lo_u, 4), round(lo_v, 4)),
                (round(hi_u, 4), round(lo_v, 4)),
                (round(lo_u, 4), round(hi_v, 4)),
                (round(hi_u, 4), round(hi_v, 4)),
            ]
        if count == 2:
            chosen = "row_u" if face_u >= face_v else "row_v"
        else:
            chosen = "grid"

    if chosen == "row_u":
        return [(u, v0) for u in _linspace(lo_u, hi_u, count)]
    if chosen == "row_v":
        return [(u0, v) for v in _linspace(lo_v, hi_v, count)]

    cols = max(1, min(count, round(math.sqrt(count * face_u / face_v))))
    rows = math.ceil(count / cols)
    us = _linspace(lo_u, hi_u, cols)
    vs = _linspace(lo_v, hi_v, rows)
    return [(u, v) for v in vs for u in us][:count]


def _linked_neighbour_designs(
    scope: str,
    inventory: Mapping[str, Any] | None,
    connections: Mapping[str, Any] | None,
    known_designs: Mapping[str, Any] | None = None,
) -> set[str]:
    """Return distinct other design IDs physically linked to ``scope`` in ``connections``."""
    if not isinstance(connections, Mapping) or not isinstance(inventory, Mapping):
        return set()
    inst_map = {
        item["id"]: item["part"]
        for item in inventory.get("instances", ())
        if isinstance(item, Mapping) and isinstance(item.get("id"), str) and isinstance(item.get("part"), str)
    }
    linked: set[str] = set()
    for link in connections.get("links", ()):
        if not isinstance(link, Mapping):
            continue
        pa = inst_map.get(link.get("a"))
        pb = inst_map.get(link.get("b"))
        if pa == scope and isinstance(pb, str) and pb != scope and (known_designs is None or pb in known_designs):
            linked.add(pb)
        elif pb == scope and isinstance(pa, str) and pa != scope and (known_designs is None or pa in known_designs):
            linked.add(pa)
    return linked


def _step_link_pairs(
    params: Mapping[str, Any], request: Mapping[str, Any], context: ExecutionContext,
) -> tuple[list[frozenset[str]], set[str]]:
    """Return every unordered instance pair and instance set covered by a contact/relations step."""
    connections = context.artifacts.get(_id(context.session_id, "connections"))
    raw_indices = params.get("indices")
    if isinstance(connections, dict) and isinstance(connections.get("links"), list):
        links = connections["links"]
        if isinstance(raw_indices, (list, tuple)) and raw_indices:
            indices = [int(i) for i in raw_indices if 0 <= int(i) < len(links)]
        elif "index" in params and 0 <= int(params["index"]) < len(links):
            indices = [int(params["index"])]
        else:
            indices = []
        if indices:
            pairs = [frozenset((links[i]["a"], links[i]["b"])) for i in indices]
            return pairs, {inst for pair in pairs for inst in pair}
    if "a" in request and "b" in request and isinstance(request["a"], dict) and isinstance(request["b"], dict):
        pair = frozenset((request["a"]["instance"], request["b"]["instance"]))
        return [pair], set(pair)
    joint = request.get("joint")
    if isinstance(joint, list) and len(joint) >= 2:
        pair = frozenset(piece["instance"] for piece in joint[:2] if isinstance(piece, dict))
        return [pair], set(pair)
    return [], set()


def _input(params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    """The only projection into each request. No transcript or revision IDs."""
    node, scope = params["node"], params["scope_id"]

    def get(kind: str, key: str = "root") -> Any:
        return context.get_artifact(_id(context.session_id, kind, key))

    if node == "intent":
        if not context.user_prompt.strip():
            raise GenerativeError("prompt is required")
        return {"prompt": context.user_prompt.strip()}
    if node == "check_intent":
        return {"prompt": context.user_prompt.strip(), "intent": get("intent")}
    if node == "check_construction":
        return {
            "intent": _construction_intent_slice(get("intent")),
            "construction": get("construction")["construction"],
        }
    if node == "check_children":
        intent = get("intent")
        return {"construction": get("construction")["construction"],
                "explicit": [r for r in intent["requirements"] if r.get("source", "explicit") == "explicit"],
                "children": get("children")["children"]}
    if node == "construction":
        # A conflict is a question for the user, never something to answer by design.
        intent = get("intent")
        if intent.get("conflicts"):
            raise GenerativeError("unresolved requirement conflict: " + "; ".join(
                f"{item['question']} ({', '.join(item['requirement_ids'])})" for item in intent["conflicts"]
            ))
        return intent
    if node == "children":
        if scope == "root":
            return get("construction")
        child = get("children", params["parent"])["children"][params["index"]]
        return {"construction": child["role"]}
    if node == "envelope":
        intent = get("intent")
        request: dict[str, Any] = {
            "object": intent["object"],
            "construction": get("construction")["construction"],
        }
        explicit_dimensions = [
            {"target": r["target"], "dimensions": r["dimensions"]}
            for r in intent["requirements"] if _has_meaningful(r, "dimensions")
        ]
        if explicit_dimensions:
            request["dimensions"] = explicit_dimensions
        return request
    inventory = get("inventory")
    designs = {d["id"]: d for d in inventory["designs"]}
    if node == "binding":
        fact = next(r for r in get("intent")["requirements"] if r["id"] == scope)
        return {"requirement": fact, "designs": inventory["designs"]}
    if node == "connections":
        return {**get("construction"), "instances": [
            {"id": item["id"], "role": designs[item["part"]]["role"]} for item in inventory["instances"]
        ]}
    if node == "contact":
        links = get("connections")["links"]
        indices = tuple(params.get("indices") or (params["index"],))
        link = links[indices[0]]
        parts = {
            end: next(i["part"] for i in inventory["instances"] if i["id"] == instance)
            for end, instance in link.items()
        }
        endpoints: dict[str, Any] = {}
        for end, instance in link.items():
            part = parts[end]
            other_part = parts["b" if end == "a" else "a"]
            copies = [i["id"] for i in inventory["instances"] if i["part"] == part]
            entry: dict[str, Any] = {
                "instance": instance,
                "design": part,
                "role": designs[part]["role"],
                "copy": copies.index(instance) + 1,
                "count": len(copies),
                **get("dimensions", part),
            }
            if part != other_part:
                allowed = (
                    context.artifacts.get(_id(context.session_id, "interface", part)) or {}
                ).get("interfaces", [])
                if allowed:
                    entry["allowed_normals"] = sorted({
                        item["normal"] for item in allowed if item["node"] == other_part
                    })
            endpoints[end] = entry
        if len(indices) > 1 and params.get("copy_end") in ("a", "b"):
            copy_end = params["copy_end"]
            endpoints["copies"] = [links[i][copy_end] for i in indices]
            endpoints["copy_end"] = copy_end
        return endpoints
    if node == "relations":
        links = get("connections")["links"]
        indices = tuple(params.get("indices") or (params["index"],))
        link = links[indices[0]]
        pieces = []
        for index, instance in enumerate(link.values()):
            part = next(i["part"] for i in inventory["instances"] if i["id"] == instance)
            pieces.append({"instance": instance, "role": designs[part]["role"], "side": ("parent", "child")[index],
                           **get("dimensions", part)})
        result: dict[str, Any] = {"construction": get("construction")["construction"], "joint": pieces}
        if len(indices) > 1 and params.get("copy_end") in ("a", "b"):
            copy_end = params["copy_end"]
            result["copies"] = [links[i][copy_end] for i in indices]
        if contact := context.artifacts.get(_id(context.session_id, "contact", scope)):
            result["contact"] = {
                "a": {"instance": link["a"], **contact["a"]},
                "b": {"instance": link["b"], **contact["b"]},
            }
        return result
    facts = _facts(context, scope)
    if node == "interface":
        # A design's own axes and purpose only: no neighbour pose, no world frame,
        # so the chosen face cannot depend on where anything else will stand. Restrict
        # neighbours to designs physically linked to this design in connections so a
        # design never invents contacts with distant, unconnected parts.
        connections = context.artifacts.get(_id(context.session_id, "connections"))
        if isinstance(connections, Mapping) and isinstance(connections.get("links"), list):
            neighbours = sorted(_linked_neighbour_designs(scope, inventory, connections, designs))
        else:
            neighbours = sorted(set(designs) - {scope})
        dims = get("dimensions", scope)
        neighbour_entries = [
            {
                "id": part,
                "role": designs[part]["role"],
                **({"count": designs[part]["count"]} if int(designs[part].get("count", 1)) > 1 else {}),
            }
            for part in neighbours
        ]
        return {
            "design": {**designs[scope], **dims},
            "neighbours": neighbour_entries,
        }
    if node == "proportions":
        group = "" if scope == "root" else scope
        children = get("children", group or "root")["children"]
        parent_size = _group_extent(context, group)
        return {
            "group": {"id": group or "root",
                      "role": (next(item["role"] for item in inventory["groups"] if item["id"] == group)
                               if group else get("intent")["object"]),
                      "size_m": parent_size},
            "children": [{"name": _local(child, index), "role": child["role"], "kind": child["kind"]}
                         for index, child in enumerate(children)],
            # A size the user stated, or an earlier decision already fixed, is not
            # the model's to choose. The explicit value must be read from the
            # intent on the first pass too: there is no sizing artifact yet, and a
            # share would otherwise silently replace a stated thickness.
            "fixed": {_local(child, index): size
                      for index, child in enumerate(children)
                      if (size := _fixed_size(context, _scoped(group, _local(child, index)))) is not None},
        }
    if node in ("shape_class", "shape_method"):
        role = {"id": designs[scope]["id"], "role": designs[scope]["role"]}
        if node == "shape_class":
            # The class reads the part's role, its real extents, the accepted faces
            # and the shape facts: the form follows from those, not from the prompt.
            contacts = _interface_reply_view(
                (context.artifacts.get(_id(context.session_id, "interface", scope)) or {}).get("interfaces", [])
            )
            return {"design": {**role, **get("dimensions", scope)}, "contacts": contacts,
                    "features": [r[k] for r in _facts(context, scope)
                                 for k in ("shape", "constraint", "relief") if _has_meaningful(r, k)]}
        # The method reads only the class and the operations the engine can run. No
        # extent or other number enters: the approach is not a parameter choice.
        return {"design": role, "shape_class": get("shape_class", scope),
                "available": sorted(op for op, spec in REGISTRY.items() if "build_primary" in spec.passes)}
    if node == "dimensions":
        # The envelope is an input to sizing, not a cap on it: a design may be the
        # widest part, and a repair may legitimately grow the object. The blockout
        # then proves the posed layout still fits what the plan declares.
        return {"design": designs[scope], "envelope_m": get("envelope")["size_m"],
                "dimensions": [r["dimensions"] for r in facts if _has_meaningful(r, "dimensions")]}
    if node == "detail_method":
        # Only the accepted needs are named, so the method cannot invent or drop a
        # feature; the design's class and real extents say what the mesh can hold.
        needs = (get("details", scope) or {}).get("detail") or []
        return {"design": designs[scope], "shape_class": get("shape_class", scope),
                "features": [{"id": item["id"], "purpose": item["purpose"], "face": item["face"],
                              "effect": item["effect"], "depends_on": item["depends_on"]}
                             for item in needs],
                "available": sorted(_DETAIL_KINDS)}
    key = "relief" if node == "details" else "fabric"
    return {"design": designs[scope], key: [r[key] for r in facts if _has_meaningful(r, key)],
            **get("dimensions", scope)}


def _validate(node: str, value: dict[str, Any], request: dict[str, Any]) -> None:
    if node == "detail_method":
        # The method answers the accepted needs one for one. Dropping a feature here
        # would remove work the user asked for; adding one would invent decoration.
        wanted = {item["id"]: item for item in request["features"]}
        given = {item["id"]: item for item in value["method"]}
        if set(given) != set(wanted):
            missing = sorted(set(wanted) - set(given))
            extra = sorted(set(given) - set(wanted))
            raise ValueError(f"method must answer exactly the requested ids; missing {missing}, unexpected {extra}")
        for name, item in given.items():
            # A pad is seated inside another feature's recess; without that parent
            # there is no recess to sit in, and the envelope it must preserve is open.
            if item["kind"] == "pad" and not wanted[name]["depends_on"]:
                raise ValueError(f"{name}: a pad needs a recessed parent in depends_on")
        return
    if node == "contact":
        for end in ("a", "b"):
            allowed = request[end].get("allowed_normals")
            if allowed:
                normal = value[end]["normal"]
                if normal not in allowed:
                    other_end = "b" if end == "a" else "a"
                    neighbour = request[other_end].get("design", request[other_end]["instance"])
                    raise ValueError(
                        f"{request[end]['instance']}: the contact normal {normal} is not one of the faces "
                        f"its interface with {neighbour} allows ({', '.join(allowed)})"
                    )
        return
    if node == "interface":
        known = {item["id"] for item in request["neighbours"]}
        for interface in value["interfaces"]:
            if interface["node"] not in known:
                raise ValueError(f"interface names {interface['node']!r}, which is not a neighbour of this design")
        if len(value["interfaces"]) > _interface_max_items(request):
            raise ValueError("more interfaces than neighbours")
        covered = {item["node"] for item in value["interfaces"]}
        missing = sorted(known - covered)
        if missing:
            raise ValueError(
                f"no interface with {', '.join(missing)} was decided; "
                f"include an entry for every linked neighbour ({', '.join(sorted(known))})"
            )
        repair_info = request.get("repair") or {}
        preserve = repair_info.get("preserve_normals")
        if isinstance(preserve, dict):
            by_neighbour: dict[str, set[str]] = {}
            for item in value["interfaces"]:
                by_neighbour.setdefault(item["node"], set()).add(item["normal"])
            for nbr, expected_normals in preserve.items():
                if nbr in known and by_neighbour.get(nbr, set()) != set(expected_normals):
                    raise ValueError(
                        f"repair must keep unaffected neighbour {nbr!r} on normal(s) "
                        f"{', '.join(expected_normals)} unchanged"
                    )
        return
    if node == "relations":
        known = {piece["instance"] for piece in request["joint"]}
        contact = request.get("contact") if isinstance(request.get("contact"), dict) else None
        a_contact = contact.get("a") if isinstance(contact, dict) else None
        a_normal = a_contact.get("normal") if isinstance(a_contact, dict) else None
        a_instance = a_contact.get("instance", "a") if isinstance(a_contact, dict) else "a"
        vertical_pairs: set[tuple[str, str]] = set()
        for relation in value["relations"]:
            if {relation["a"], relation["b"]} - known:
                raise ValueError(f"relation names instances outside this joint: {relation['a']}, {relation['b']}")
            if relation["kind"] == "inside" and contact is not None:
                raise ValueError(
                    f"inside({relation['a']}, {relation['b']}) cannot hold on an outer-face contact joint "
                    '(pieces meet flush outside each other); omit inside and return {"relations": []}'
                )
            if relation["kind"] == "supported_by" and isinstance(a_normal, str) and a_normal[1:] in ("x", "y"):
                raise ValueError(
                    f"supported_by({relation['a']}, {relation['b']}) cannot hold on lateral contact face "
                    f"{a_normal} of {a_instance}; omit supported_by and return "
                    '{"relations": []} for side-face attachments'
                )
            if relation["kind"] in ("supported_by", "above"):
                vertical_pairs.add((relation["a"], relation["b"]))
        if len({(r["kind"], r["a"], r["b"]) for r in value["relations"]}) != len(value["relations"]):
            raise ValueError("relation list repeats the same directed claim")
        for upper, lower in vertical_pairs:
            if (lower, upper) in vertical_pairs:
                raise ValueError(
                    f"contradictory vertical relations: {upper} and {lower} "
                    "cannot both be above or supported by each other"
                )
        return
    if node in ("check_intent", "check_construction", "check_children"):
        known = _known_critic_ids(node, request)
        if set(value["violated"]) - known:
            raise ValueError(f"verdict names unknown ids {sorted(set(value['violated']) - known)}")
        if not value["passed"] and value["violated"]:
            return
        if value["passed"] and value["violated"]:
            raise ValueError("a passing verdict cannot list violated items")
        return
    if node == "children":
        names = set()
        for index, child in enumerate(value["children"]):
            name = _local(child, index)
            if name in names or (name == "root" and child["kind"] == "group"):
                raise ValueError(f"duplicate or reserved child name {name}")
            if child["kind"] == "group" and child["role"].casefold() == request["construction"].casefold():
                raise ValueError("a group cannot contain itself")
            names.add(name)
    elif node == "binding":
        allowed = {d["id"] for d in request["designs"]}
        if len(set(value["designs"])) != len(value["designs"]) or set(value["designs"]) - allowed:
            raise ValueError("binding requires distinct known designs")
    elif node == "connections":
        known = {item["id"] for item in request["instances"]}
        if value["root"] not in known:
            raise ValueError(f"unknown root {value['root']}")
        neighbors: dict[str, set[str]] = {item: set() for item in known}
        for link in value["links"]:
            a, b = link["a"], link["b"]
            if a == b or {a, b} - known:
                raise ValueError(f"invalid link {a} -> {b}: use two different known instances")
            neighbors[a].add(b)
            neighbors[b].add(a)
        seen: set[str] = set()
        queue = {value["root"]}
        while queue:
            current = queue.pop()
            seen.add(current)
            queue.update(neighbors[current] - seen)
        if known - seen:
            raise ValueError(f"instances have no physical connection to root: {sorted(known - seen)}")
        for pair in value["axis_relations"]:
            if pair["first"] == pair["second"] or {pair["first"], pair["second"]} - known:
                raise ValueError("axis_relations must name two different instance IDs")
            contacts = {pair["first_contact"], pair["second_contact"]}
            if "end" in contacts and "any" not in contacts:
                required = "parallel" if contacts == {"end"} else "perpendicular"
                if pair["relation"] != required:
                    raise ValueError(f"{pair['first']} to {pair['second']} requires relation={required}")


def _repair(params: dict[str, Any], request: dict[str, Any], context: ExecutionContext) -> dict[str, Any] | None:
    cache = context.variables.get("_assembly_cache")
    if not cache or cache["conflict"].get("geometry_only"):
        return None
    conflict = cache["conflict"]
    node, scope = params["node"], params["scope_id"]
    affected = set(conflict.get("instances") or ())
    plan_instances = (cache.get("plan") or {}).get("instances", ())
    designs = {i["part"] for i in plan_instances if i["id"] in affected}
    source = conflict.get("source", "composition")
    if source == "condition_change":
        return None
    # Route each observed failure strictly to the decision that owns it. Every
    # unaffected node keeps its accepted answer through cache reuse.
    if source == "check_intent":
        if node != "intent":
            return None
    elif source == "check_construction":
        if node != "construction":
            return None
    elif source in ("check_children", "graph_limit"):
        if node != "children" or scope != conflict.get("scope_id", "root"):
            return None
    elif source == "envelope":
        # A new envelope reopens proportions (via changed group.size_m, or via repair
        # when the envelope stayed unchanged) and re-derives child dimensions from
        # those shares rather than asking each part independently against the full box.
        if node == "envelope":
            pass
        elif node == "proportions":
            prev_env = (cache["decisions"].get(_id(context.session_id, "envelope")) or {}).get("size_m")
            curr_env = (context.artifacts.get(_id(context.session_id, "envelope")) or {}).get("size_m")
            if prev_env is not None and curr_env is not None and list(curr_env) != list(prev_env):
                return None
        elif node == "dimensions" and scope in designs and scope not in _derived(context):
            pass
        else:
            return None
    elif source == "geometry":
        if node != "children" or not any(name.startswith(scope + "_") or scope == "root" for name in designs):
            return None
    elif source == "interface":
        if node != "interface" or (scope != conflict.get("scope_id") and scope not in designs):
            return None
    elif source == "contact":
        if node != "contact":
            return None
        _, step_instances = _step_link_pairs(params, request, context)
        if scope != conflict.get("scope_id") and not (step_instances & affected):
            return None
    elif source == "relations":
        failed_pairs = {
            frozenset(pair) for pair in (conflict.get("pairs") or ())
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        }
        measured_items = conflict.get("measured") if isinstance(conflict.get("measured"), list) else []
        overlap_only = bool(measured_items) and all(
            isinstance(item, dict) and "below the required" in str(item.get("detail", ""))
            for item in measured_items
        )
        if node == "interface":
            if overlap_only or scope not in designs:
                return None
        elif node in ("relations", "contact"):
            step_pairs, step_instances = _step_link_pairs(params, request, context)
            if scope != conflict.get("scope_id"):
                if failed_pairs:
                    if not any(pair in failed_pairs for pair in step_pairs):
                        return None
                elif len(affected) >= 2:
                    if not any(pair <= affected for pair in step_pairs):
                        return None
                elif not (step_instances & affected):
                    return None
        else:
            return None
    elif node == "dimensions":
        if scope not in designs:
            return None
        if source == "composition":
            _, coanchored_children = _shared_parent_face_collision(context, cache, affected, designs)
            if scope in coanchored_children and scope in _derived(context):
                return None
    elif node == "interface":
        if source == "visual_review":
            if scope not in designs:
                return None
        elif source == "composition":
            shared_collision, _ = _shared_parent_face_collision(context, cache, affected, designs)
            colliding_children = {child for children in shared_collision.values() for child in children}
            if scope not in shared_collision and scope not in colliding_children:
                return None
        else:
            return None
    elif node == "contact":
        _, step_instances = _step_link_pairs(params, request, context)
        if not (step_instances & affected):
            return None
    elif not (node == "connections" and source == "axes"):
        return None
    previous = cache["decisions"].get(_id(context.session_id, node, scope))
    if previous is None:
        return None
    conflict_summary = {
        key: conflict[key]
        for key in ("instances", "diagnostic", "source", "bounds_m",
                    "expected_layout", "zero_roll_size_m", "violated")
        if key in conflict
    }
    expected = (
        conflict["expected"] if "expected" in conflict
        else conflict.get("expected_layout") or conflict["diagnostic"]
    )
    shared_collision_targets: set[str] | None = None
    if node == "interface" and source == "composition":
        shared_collision, _ = _shared_parent_face_collision(context, cache, affected, designs)
        if scope in shared_collision:
            shared_collision_targets = shared_collision[scope]
            expected = (
                f"assign colliding neighbours {', '.join(sorted(shared_collision_targets))} to different "
                f"outward faces of {scope} (e.g. opposite ends +z/-z) so they do not occupy the same face; "
                "keep unaffected neighbours unchanged"
            )
    axis_share_limits: dict[str, list[str]] = {}
    if node == "proportions" and source == "envelope" and scope == "root":
        axis_share_limits = _envelope_proportions_axis_limits(cache, request)
        if axis_share_limits:
            chain_hints = "; ".join(
                f"{axis_name}: {' + '.join(names)} <= 1.0"
                for axis_name, names in axis_share_limits.items()
            )
            expected = (
                f"reduce positive shares so stacked parts sum to <= 1.0 on each overflowing axis "
                f"({chain_hints}); keep every share strictly in (0.01, 1.0]"
            )
    measured = (
        conflict["measured"] if "measured" in conflict
        else ({k: conflict[k] for k in ("bounds_m", "zero_roll_size_m", "observed_layout") if k in conflict} or None)
    )
    previous_payload = (
        {**previous, "interfaces": _interface_reply_view(previous.get("interfaces", ()))}
        if node == "interface" and isinstance(previous, Mapping)
        else previous
    )
    packet = repair_packet(
        scope_id=scope,
        condition=conflict["diagnostic"],
        expected=expected,
        measured=measured,
        tolerance=conflict.get("tolerance"),
        allowed_fields=list(_DECISIONS[node].reply.model_fields),
        previous=previous_payload,
        conflict=conflict_summary,
    )
    if axis_share_limits:
        packet["axis_share_limits"] = axis_share_limits
    if node == "interface" and (source == "relations" or shared_collision_targets is not None):
        connections = context.artifacts.get(_id(context.session_id, "connections"))
        inventory = context.artifacts.get(_id(context.session_id, "inventory"))
        linked_neighbours = _linked_neighbour_designs(scope, inventory, connections)
        mutable_neighbours = shared_collision_targets if shared_collision_targets is not None else designs
        preserve_normals: dict[str, list[str]] = {}
        for item in previous.get("interfaces", ()):
            nbr = item.get("node")
            if (
                isinstance(nbr, str)
                and nbr not in mutable_neighbours
                and (not linked_neighbours or nbr in linked_neighbours)
            ):
                preserve_normals.setdefault(nbr, [])
                if item["normal"] not in preserve_normals[nbr]:
                    preserve_normals[nbr].append(item["normal"])
        if preserve_normals:
            packet["preserve_normals"] = {k: sorted(v) for k, v in sorted(preserve_normals.items())}
    return packet


def _envelope_proportions_axis_limits(
    cache: Mapping[str, Any],
    request: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Return overflowing stacked child chains from ``cache['plan']`` applicable to root proportions."""
    raw_plan = cache.get("plan")
    if not isinstance(raw_plan, Mapping) or not all(
        k in raw_plan for k in ("name", "size_m", "root", "parts", "instances", "joints")
    ):
        return {}
    group = request.get("group")
    group_size = group.get("size_m") if isinstance(group, Mapping) else None
    if not isinstance(group_size, (list, tuple)) or len(group_size) != 3:
        return {}
    try:
        prev_plan = AssemblyPlan.model_validate(raw_plan)
    except ValidationError:
        return {}
    conflict = cache.get("conflict") or {}
    tol = float(conflict.get("tolerance") or 0.0)
    raw_chains = roll_invariant_overflow_chains(prev_plan, tol)
    if not raw_chains:
        return {}
    known_children = {
        child["name"]
        for child in request.get("children", ())
        if isinstance(child, Mapping) and isinstance(child.get("name"), str)
    }
    raw_fixed = request.get("fixed")
    fixed: Mapping[str, Any] = raw_fixed if isinstance(raw_fixed, Mapping) else {}
    filtered: dict[str, list[str]] = {}
    for axis_name, names in raw_chains.items():
        ax = "xyz".index(axis_name)
        limit_m = float(group_size[ax])
        if limit_m <= 0 or not all(name in known_children for name in names):
            continue
        if not any(name not in fixed for name in names):
            continue
        fixed_sum = sum(float(fixed[name][ax]) for name in names if name in fixed)
        if fixed_sum >= limit_m - 1e-6:
            continue
        filtered[axis_name] = names
    return filtered


def _shared_parent_face_collision(
    context: ExecutionContext,
    cache: Mapping[str, Any],
    affected: set[str],
    designs: set[str],
) -> tuple[dict[str, set[str]], set[str]]:
    """Detect distinct colliding designs trapped on the same single face of a shared parent.

    Returns ``(shared_by_parent, coanchored_children)`` where:
    - ``shared_by_parent`` maps each shared parent design id to the colliding distinct child
      designs whose cached parent interface locked them onto the exact same single normal;
    - ``coanchored_children`` is the subset of those child designs that also shared the exact
      same parent anchor point in the previous compiled plan (so resizing alone cannot separate them).
    """
    if len(designs) < 2:
        return {}, set()
    session = context.session_id
    connections = context.artifacts.get(_id(session, "connections"))
    inventory = context.artifacts.get(_id(session, "inventory"))
    if not isinstance(connections, Mapping) or not isinstance(inventory, Mapping):
        return {}, set()
    inst_to_part = {
        item["id"]: item["part"]
        for item in inventory.get("instances", ())
        if isinstance(item, Mapping) and isinstance(item.get("id"), str) and isinstance(item.get("part"), str)
    }
    colliding_by_parent: dict[str, set[str]] = {}
    for link in connections.get("links", ()):
        if not isinstance(link, Mapping):
            continue
        da = inst_to_part.get(link.get("a", ""))
        db = inst_to_part.get(link.get("b", ""))
        if not da or not db or da == db:
            continue
        if db in designs and da not in designs:
            colliding_by_parent.setdefault(da, set()).add(db)
        elif da in designs and db not in designs:
            colliding_by_parent.setdefault(db, set()).add(da)

    shared: dict[str, set[str]] = {}
    for parent_design, children in colliding_by_parent.items():
        if len(children) < 2:
            continue
        prev_iface = (cache.get("decisions") or {}).get(_id(session, "interface", parent_design))
        if not isinstance(prev_iface, Mapping):
            continue
        by_normal: dict[str, set[str]] = {}
        for child in children:
            normals = {
                item["normal"]
                for item in prev_iface.get("interfaces", ())
                if isinstance(item, Mapping) and item.get("node") == child and isinstance(item.get("normal"), str)
            }
            if len(normals) == 1:
                by_normal.setdefault(next(iter(normals)), set()).add(child)
        trapped = {child for group in by_normal.values() if len(group) >= 2 for child in group}
        if len(trapped) >= 2:
            shared[parent_design] = trapped

    if not shared:
        return {}, set()

    coanchored: set[str] = set()
    prev_plan = cache.get("plan") or {}
    by_parent_anchor: dict[tuple[str, str], set[str]] = {}
    for joint in prev_plan.get("joints", ()):
        if not isinstance(joint, Mapping):
            continue
        parent_end = joint.get("parent") or {}
        child_end = joint.get("child") or {}
        p_inst = parent_end.get("instance")
        p_anchor = parent_end.get("anchor")
        c_inst = child_end.get("instance")
        if (
            isinstance(p_inst, str)
            and isinstance(p_anchor, str)
            and isinstance(c_inst, str)
            and c_inst in affected
        ):
            p_design = inst_to_part.get(p_inst)
            c_design = inst_to_part.get(c_inst)
            if p_design in shared and c_design in shared[p_design]:
                by_parent_anchor.setdefault((p_inst, p_anchor), set()).add(c_design)
    for group in by_parent_anchor.values():
        if len(group) >= 2:
            coanchored.update(group)
    return shared, coanchored


_SIGNED_AXES = ("+x", "-x", "+y", "-y", "+z", "-z")


def _relations_schema(request: dict[str, Any]) -> dict[str, Any]:
    """Discriminated JSON Schema for A1 relations, requiring overlap/plane per kind."""
    joint_ids = sorted({
        piece["instance"]
        for piece in request.get("joint", ())
        if isinstance(piece, dict) and isinstance(piece.get("instance"), str)
    })

    def instance_spec() -> dict[str, Any]:
        return (
            {"type": "string", "enum": list(joint_ids)}
            if joint_ids
            else {"type": "string", "pattern": _ID_PATTERN}
        )

    gap_spec = {"type": "number", "minimum": 0.0, "maximum": 10.0}
    supported_by = {
        "type": "object",
        "properties": {
            "kind": {"const": "supported_by"},
            "a": instance_spec(),
            "b": instance_spec(),
            "overlap": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
            "gap_m": dict(gap_spec),
        },
        "required": ["kind", "a", "b", "overlap"],
        "additionalProperties": False,
    }
    mirrored_about = {
        "type": "object",
        "properties": {
            "kind": {"const": "mirrored_about"},
            "a": instance_spec(),
            "b": instance_spec(),
            "plane": {"type": "string", "enum": list(_SIGNED_AXES)},
        },
        "required": ["kind", "a", "b", "plane"],
        "additionalProperties": False,
    }
    ordered_with_gap = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["above", "behind"]},
            "a": instance_spec(),
            "b": instance_spec(),
            "gap_m": dict(gap_spec),
        },
        "required": ["kind", "a", "b"],
        "additionalProperties": False,
    }
    pure_spatial = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["inside", "aligned_with", "parallel", "perpendicular"]},
            "a": instance_spec(),
            "b": instance_spec(),
        },
        "required": ["kind", "a", "b"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "relations": {
                "type": "array",
                "minItems": 0,
                "maxItems": 8,
                "items": {"anyOf": [supported_by, mirrored_about, ordered_with_gap, pure_spatial]},
            },
        },
        "required": ["relations"],
        "additionalProperties": False,
    }


def _proportions_schema(request: dict[str, Any]) -> dict[str, Any]:
    """JSON Schema for A1 proportions, bounding shares to (0, 1] and names to non-fixed children."""
    fixed = set(request.get("fixed") or ())
    pending_names = sorted({
        child["name"]
        for child in request.get("children", ())
        if isinstance(child, dict)
        and isinstance(child.get("name"), str)
        and child["name"] not in fixed
        and _IDENTIFIER_RE.fullmatch(child["name"])
    })
    name_spec: dict[str, Any] = (
        {"type": "string", "enum": pending_names}
        if pending_names
        else {"type": "string", "pattern": _ID_PATTERN}
    )
    item_spec: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": name_spec,
            "share": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
            },
        },
        "required": ["name", "share"],
        "additionalProperties": False,
    }
    count = min(len(pending_names), MAX_INSTANCES) if pending_names else 0
    return with_refusal({
        "type": "object",
        "properties": {
            "proportions": {
                "type": "array",
                "minItems": count or 1,
                "maxItems": count or MAX_INSTANCES,
                "items": item_spec,
            },
        },
        "required": ["proportions"],
        "additionalProperties": False,
    })


def _interface_max_items(request: Mapping[str, Any]) -> int:
    """Upper bound on distinct (neighbour, face) interface entries for this design."""
    raw_neighbours = request.get("neighbours") or ()
    if not raw_neighbours:
        return 0
    design = request.get("design")
    design_count = max(1, int(design.get("count", 1))) if isinstance(design, Mapping) else 1
    total = 0
    for item in raw_neighbours:
        if not isinstance(item, Mapping):
            continue
        nbr_count = max(1, int(item.get("count", 1)))
        total += min(design_count * nbr_count, 6)
    return max(len(raw_neighbours), min(total or len(raw_neighbours), 8))


def _interface_schema(request: dict[str, Any]) -> dict[str, Any]:
    """JSON Schema for A1 interface, bounding node, area_fraction, and repair preserve_normals."""
    neighbour_ids = sorted({
        item["id"]
        for item in request.get("neighbours", ())
        if isinstance(item, dict)
        and isinstance(item.get("id"), str)
        and _IDENTIFIER_RE.fullmatch(item["id"])
    })

    def _entry_schema(node_spec: dict[str, Any], normal_spec: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "node": node_spec,
                "kind": {"type": "string", "enum": ["fastening", "bearing", "free_contact", "no_contact"]},
                "normal": normal_spec,
                "freedom": {
                    "type": "array",
                    "maxItems": 6,
                    "items": {"type": "string", "enum": list(_SIGNED_AXES)},
                },
                "area_fraction": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "gap_m": {"type": "number", "minimum": 0.0, "maximum": 0.5},
            },
            "required": ["node", "kind", "normal", "area_fraction"],
            "additionalProperties": False,
        }

    repair_info = request.get("repair") if isinstance(request.get("repair"), Mapping) else None
    raw_preserve = repair_info.get("preserve_normals") if isinstance(repair_info, Mapping) else None
    preserved: dict[str, list[str]] = {}
    if isinstance(raw_preserve, Mapping) and neighbour_ids:
        for nbr, normals in sorted(raw_preserve.items()):
            if nbr not in neighbour_ids or not isinstance(normals, (list, tuple)):
                continue
            valid_normals = sorted({n for n in normals if isinstance(n, str) and n in _SIGNED_AXES})
            if valid_normals:
                preserved[nbr] = valid_normals

    if preserved:
        branches: list[dict[str, Any]] = []
        for nbr, valid_normals in preserved.items():
            normal_spec: dict[str, Any] = (
                {"const": valid_normals[0]}
                if len(valid_normals) == 1
                else {"type": "string", "enum": valid_normals}
            )
            branches.append(_entry_schema({"const": nbr}, normal_spec))
        mutable_ids = [nbr for nbr in neighbour_ids if nbr not in preserved]
        if mutable_ids:
            branches.append(_entry_schema(
                {"type": "string", "enum": mutable_ids},
                {"type": "string", "enum": list(_SIGNED_AXES)},
            ))
        items_spec: dict[str, Any] = branches[0] if len(branches) == 1 else {"anyOf": branches}
    else:
        node_spec: dict[str, Any] = (
            {"type": "string", "enum": neighbour_ids}
            if neighbour_ids
            else {"type": "string", "pattern": _ID_PATTERN}
        )
        items_spec = _entry_schema(node_spec, {"type": "string", "enum": list(_SIGNED_AXES)})

    has_neighbours = bool(request.get("neighbours"))
    max_items = _interface_max_items(request) if neighbour_ids else (8 if has_neighbours else 0)
    min_items = min(len(neighbour_ids), max_items) if neighbour_ids else 0
    return {
        "type": "object",
        "properties": {
            "interfaces": {
                "type": "array",
                "minItems": min_items,
                "maxItems": max_items,
                "items": items_spec,
            },
        },
        "required": ["interfaces"],
        "additionalProperties": False,
    }


def _decision_schema(node: str, request: dict[str, Any]) -> dict[str, Any]:
    """Return the response JSON schema, narrowing proportions, interfaces, contact normals and relation fields."""
    spec = _DECISIONS[node]
    if node == "proportions":
        return _proportions_schema(request)
    if node == "interface":
        schema = _interface_schema(request)
        return with_refusal(schema) if spec.allow_refusal else schema
    if node == "relations":
        schema = _relations_schema(request)
        return with_refusal(schema) if spec.allow_refusal else schema
    if node == "contact":
        base_face = _Face.model_json_schema()
        properties: dict[str, Any] = {}
        for end in ("a", "b"):
            face_props: dict[str, Any] = dict(base_face["properties"])
            if allowed := request.get(end, {}).get("allowed_normals"):
                face_props["normal"] = {"type": "string", "enum": list(allowed)}
            properties[end] = {
                "type": "object",
                "properties": face_props,
                "required": list(base_face["required"]),
                "additionalProperties": False,
            }
        required = ["a", "b"]
        if request.get("copies"):
            properties["layout"] = {"type": "string", "enum": list(_COPY_LAYOUTS)}
            required.append("layout")
        contact_schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }
        return with_refusal(contact_schema) if spec.allow_refusal else contact_schema
    raw = spec.reply.model_json_schema()
    return with_refusal(raw) if spec.allow_refusal else raw


def prepare_decision_input(
    params: dict[str, Any], context: ExecutionContext,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(request, base_request)`` separating upstream inputs from repair overlays.

    ``base_request`` depends strictly on accepted upstream artifacts and never on
    ephemeral repair-round context (``repair``, envelope ``design_extents_m``).
    Comparing its digest across rounds preserves an accepted repair when a later
    round targets a different node, while still invalidating whenever any
    upstream artifact actually changes.
    """
    base = _input(params, context)
    extra: dict[str, Any] = {}
    if params["node"] == "envelope":
        # When the envelope itself is being revised, the extents already accepted for
        # each design bound the answer: the object cannot be smaller than its parts.
        cache = context.variables.get("_assembly_cache")
        if cache and cache["conflict"].get("source") == "envelope":
            inventory = context.artifacts.get(_id(context.session_id, "inventory"))
            if isinstance(inventory, dict):
                extents = {
                    design["id"]: context.get_artifact(_id(context.session_id, "dimensions", design["id"]))["size_m"]
                    for design in inventory.get("designs", ())
                    if context.artifacts.get(_id(context.session_id, "dimensions", design["id"]))
                }
                if extents:
                    extra["design_extents_m"] = extents
    candidate = {**base, **extra} if extra else base
    if repair := _repair(params, candidate, context):
        extra["repair"] = repair
    request = {**base, **extra} if extra else base
    return request, base


def decision_input(params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    return prepare_decision_input(params, context)[0]


def _reusable_cache_hit(
    previous: Mapping[str, Any] | None,
    record: Mapping[str, Any],
) -> bool:
    if not previous:
        return False
    prev_digest = previous.get("base_input_digest") or previous.get("input_digest")
    curr_digest = record.get("base_input_digest") or record.get("input_digest")
    return bool(prev_digest) and prev_digest == curr_digest


async def decide(client: MeasuredAssemblyClient, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    node, scope = params["node"], params["scope_id"]
    if node == "inventory":
        return _inventory(context)
    if node in ("check_intent", "check_construction", "check_children"):
        return await _critic(client, params, context)
    if node == "proportions":
        # Nothing to divide: every child already has a size, so the decision is
        # resolved by the engine without asking. A question no one can answer is
        # not a failure.
        request = params["input"]
        missing = [child["name"] for child in request["children"] if child["name"] not in request["fixed"]]
        if not missing:
            record = context.metadata["decision_traces"][_id(context.session_id, node, scope)]
            record["derived"] = "all children already sized"
            return {"proportions": [{"name": name, "share": [1.0, 1.0, 1.0]} for name in request["fixed"]]}
    if node == "dimensions":
        # A size the user stated is not the model's to choose and not the shares' to
        # overwrite. Only a design with no stated size takes its group's share, and
        # only then is re-asking avoided.
        stated = _stated_size(context, scope)
        derived = _derived(context).get(scope)
        if stated is not None:
            record = context.metadata["decision_traces"][_id(context.session_id, node, scope)]
            record["derived"] = "stated_by_user"
            return {"size_m": list(stated)}
        if derived is not None and "repair" not in params["input"]:
            record = context.metadata["decision_traces"][_id(context.session_id, node, scope)]
            record["derived"] = "proportion_of_parent"
            context.metadata["assembly_planning"].setdefault("derived", {})[f"{node}:{scope}"] = list(derived)
            return {"size_m": list(derived)}
    if node == "interface" and not params["input"]["neighbours"]:
        record = context.metadata["decision_traces"][_id(context.session_id, node, scope)]
        record["derived"] = "no linked neighbour designs"
        return {"interfaces": []}
    if node == "detail_method" and not params["input"]["features"]:
        # FIX-20: A1 details may truthfully return {"detail": []} when a design
        # needs no secondary surface relief; skip the model call cleanly.
        record = context.metadata["decision_traces"][_id(context.session_id, node, scope)]
        record["derived"] = "no secondary relief features requested"
        return {"method": []}
    spec = _DECISIONS[node]
    request = params["input"]
    trace = context.metadata["assembly_planning"]
    step_id = _id(context.session_id, node, scope)
    record = context.metadata["decision_traces"][step_id]
    if node == "contact":
        for end in ("a", "b"):
            endpoint = request[end]
            if "allowed_normals" in endpoint and not endpoint["allowed_normals"]:
                other_end = "b" if end == "a" else "a"
                design = endpoint["design"]
                neighbour = request[other_end]["design"]
                allowed = (
                    context.artifacts.get(_id(context.session_id, "interface", design)) or {}
                ).get("interfaces", [])
                diagnostic = (
                    f"{endpoint['instance']}: no interface with {neighbour} was decided, "
                    "so this joint has no allowed face"
                )
                record["validation_errors"].append(diagnostic)
                trace["validation_errors"].append(diagnostic)
                context.variables["_axis_failure"] = (None, {
                    "source": "interface",
                    "scope_id": design,
                    "instances": [endpoint["instance"], request[other_end]["instance"]],
                    "diagnostic": diagnostic,
                    "expected": {"neighbour": neighbour},
                    "measured": {"interfaces": _interface_reply_view(allowed)},
                    "tolerance": None,
                })
                raise GenerativeError(diagnostic)
    cache = context.variables.get("_assembly_cache")
    if cache and "repair" not in request:
        previous = cache["traces"]["decision_traces"].get(step_id)
        if _reusable_cache_hit(previous, record) and step_id in cache["decisions"]:
            assert previous is not None
            source_round = previous.get("reused_from_round", cache["round"])
            record["reused_from_round"] = source_round
            was_repaired = (
                previous.get("base_input_digest") is not None
                and previous.get("input_digest") != previous.get("base_input_digest")
            )
            reason_prefix = "accepted repair preserved" if was_repaired else "unchanged input digest"
            record["cache_reason"] = f"{reason_prefix} (reused from round {source_round})"
            reused = cache["decisions"][step_id]
            return reused
    schema = _decision_schema(node, request)
    suffix = ' Return only JSON or {"refusal":"reason"}.' if spec.allow_refusal else " Return only JSON."
    question = f"A1 {node}: {spec.question}{suffix}"
    for attempt in range(2):
        retry = bool(attempt or "repair" in request)
        seed_offset = attempt + (cache["round"] if cache and "repair" in request else 0)
        # Keep fast-first nodes (thinking=False) fast on attempt == 0 even during
        # repair rounds; escalate to thinking=True only on an in-node retry (attempt > 0).
        thinking = True if (attempt > 0 and spec.thinking is False) else spec.thinking
        before = client.model_calls
        try:
            payload = await _ask(
                client, f"A1 {node}", question, request, spec.max_bytes,
                schema=schema, seed_offset=seed_offset, thinking=thinking, role="planner",
            )
        except _AssemblyRefusal as exc:
            # A refusal on envelope has no new input to supply on retry, so fail
            # immediately without repeating the identical request. Other decisions
            # may hand back the reason once, never a third attempt.
            detail = str(exc)
            record["validation_errors"].append(detail)
            trace["validation_errors"].append(detail)
            if attempt or node == "envelope":
                raise
            request = {**request, "repair": {**request.get("repair", {}), "scope_id": scope, "violation": detail,
                                            "allowed_fields": list(spec.reply.model_fields)}}
            continue
        finally:
            calls = client.model_calls - before
            record["attempts"] += calls
            record["retries"] = record.get("retries", 0) + (calls if retry else 0)
            trace["attempts"] += calls
            trace["retries"] += calls if retry else 0
        try:
            value = spec.reply.model_validate(payload).model_dump(mode="json", exclude_none=True)
            _validate(node, value, request)
            if node == "interface":
                return _derive_interface_areas(value, request["design"]["size_m"])
            if node == "proportions":
                # Convert to metres here, once: the same shares then drive sizing
                # and a later parent repair, and no child can drift from its group.
                shares = {item["name"]: tuple(item["share"]) for item in value["proportions"]}
                fixed = request["fixed"]
                known = {child["name"] for child in request["children"]}
                unknown = set(shares) - known
                if unknown:
                    raise ValueError(f"unknown children: {', '.join(sorted(unknown))}")
                unstated = known - set(shares) - set(fixed)
                if unstated:
                    raise ValueError(f"no share for {', '.join(sorted(unstated))}")
                extra = set(shares) & set(fixed)
                if extra:
                    raise ValueError(f"these children already have a fixed size: {', '.join(sorted(extra))}")
                group = "" if scope == "root" else scope
                # A share is bounded by its parent, so the derived size can never be
                # larger than the volume the object was asked to occupy.
                extent = _group_extent(context, group)
                for name, share in shares.items():
                    size = [round(float(limit) * float(fraction), 6) for limit, fraction in zip(extent, share)]
                    if any(value > limit + 1e-9 for value, limit in zip(size, extent)):
                        raise ValueError(f"{name} cannot exceed its parent's extent {extent}")
                axis_limits = (request.get("repair") or {}).get("axis_share_limits")
                if not attempt and isinstance(axis_limits, Mapping):
                    for axis_name, chain_names in axis_limits.items():
                        if axis_name not in ("x", "y", "z") or not isinstance(chain_names, (list, tuple)):
                            continue
                        ax = "xyz".index(axis_name)
                        limit_m = float(extent[ax])
                        if limit_m <= 0 or not all(n in shares or n in fixed for n in chain_names):
                            continue
                        total_m = sum(
                            float(fixed[n][ax]) if n in fixed else limit_m * float(shares[n][ax])
                            for n in chain_names
                        )
                        if total_m > limit_m * (1.0 + 1e-6) + 1e-9:
                            raise ValueError(
                                f"stacked parts on {axis_name} ({' + '.join(chain_names)}) still sum to "
                                f"{total_m / limit_m:.2f} (> 1.0); reduce their {axis_name} shares so they sum <= 1.0"
                            )
                context.metadata.setdefault("derived_sizes", {}).update(
                    _derived_sizes(context, group, {**fixed, **shares})
                )
            if node == "connections" and cache and cache["conflict"].get("source") == "axes":
                if not value["axis_relations"] and cache["conflict"]["axis_constraints"]:
                    raise ValueError("cannot erase the axis relations that exposed the conflict")
            if node == "children" and "repair" in request and cache and cache["conflict"]["source"] == "geometry":
                old = cache["decisions"][step_id]["children"]
                if sum(c["count"] for c in value["children"]) <= sum(c["count"] for c in old):
                    raise ValueError("split the grouped items into more physical instances")
            return value
        except ValueError as exc:
            detail = _describe_validation(exc) if isinstance(exc, ValidationError) else str(exc)
            record["validation_errors"].append(detail)
            trace["validation_errors"].append(detail)
            if attempt:
                raise GenerativeError(f"invalid {node}:{scope}: {detail}") from exc
            repair_payload: dict[str, Any] = {
                **request.get("repair", {}),
                "scope_id": scope,
                "violation": detail,
                "allowed_fields": list(spec.reply.model_fields),
            }
            fragment = _rejected_fragment(payload, set(spec.reply.model_fields), exc)
            if fragment is not None:
                repair_payload["rejected"] = fragment
            else:
                repair_payload.pop("rejected", None)
            request = {**request, "repair": repair_payload}
    raise AssertionError("unreachable")


async def _critic(client: MeasuredAssemblyClient, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    """One independent check of one property, with no author's reasoning.

    A critic can only reject: its violated ids must name a recorded requirement or
    component, so a preference cannot become a new mandatory fact. A rejection
    fails the node, and the orchestrator routes it to the decision that owns the
    property instead of retrying the same critic.
    """
    node, scope = params["node"], params["scope_id"]
    request = params["input"]
    spec = _DECISIONS[node]
    step_id = _id(context.session_id, node, scope)
    record = context.metadata["decision_traces"][step_id]
    trace = context.metadata["assembly_planning"]
    cache = context.variables.get("_assembly_cache")
    def _critic_failure(verdict: dict[str, Any]) -> None:
        violated = list(verdict.get("violated") or ())
        discrepancy = verdict.get("discrepancy") or f"{node} rejected the plan"
        context.variables["_axis_failure"] = (None, {
            "source": node,
            "scope_id": scope,
            "instances": [],
            "violated": violated,
            "diagnostic": discrepancy,
            "expected": f"satisfy {', '.join(violated)}" if violated else "satisfy recorded requirements",
            "measured": {"violated": violated, "discrepancy": discrepancy},
            "tolerance": None,
        })

    if cache is not None:
        previous = cache["traces"]["decision_traces"].get(step_id)
        if _reusable_cache_hit(previous, record):
            assert previous is not None
            reused = cache["decisions"].get(step_id) or (
                cache["traces"].get("assembly_planning", {}).get("checks", {}).get(f"{node}:{scope}")
            )
            if reused is not None:
                # A repair that leaves this property untouched does not need the same
                # verdict again; re-asking would spend calls without new information.
                source_round = previous.get("reused_from_round", cache["round"])
                record["reused_from_round"] = source_round
                record["cache_reason"] = f"unchanged input digest (reused from round {source_round})"
                trace.setdefault("checks", {})[f"{node}:{scope}"] = reused
                if not reused["passed"]:
                    _critic_failure(reused)
                    raise GenerativeError(f"{node} rejected the plan: {reused['discrepancy']}")
                return reused
    schema = _critic_schema(node, request)
    question = f"A1 {node}: {spec.question} Return only JSON or {{\"refusal\":\"reason\"}}."
    before = client.model_calls
    try:
        payload = await _ask(
            client, f"A1 {node}", question, request, spec.max_bytes, schema=schema, thinking=spec.thinking,
            role="critic",
        )
    finally:
        calls = client.model_calls - before
        record["attempts"] += calls
        trace["attempts"] += calls
    value = spec.reply.model_validate(payload).model_dump(mode="json", exclude_none=True)
    _validate(node, value, request)
    trace.setdefault("checks", {})[f"{node}:{scope}"] = value
    if not value["passed"]:
        _critic_failure(value)
        raise GenerativeError(f"{node} rejected the plan: {value['discrepancy']}")
    return value


def _join_details(needs: list[dict[str, Any]], methods: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Combine what was requested with how it will be built, refusing half answers.

    The need is the requirement and the method is the engine's choice, so a need
    whose method is missing cannot become a silent default: the plan would claim a
    feature nobody chose how to build.
    """
    chosen = {item["id"]: item["kind"] for item in (methods or {}).get("method", ())}
    joined = []
    for need in needs:
        kind = chosen.get(need["id"])
        if kind is None:
            raise GenerativeError(f"{need['id']}: no build method was chosen for this feature")
        # The need's own wording of its effect stays out of the plan: the executor
        # works from the kind it was given, and an unused free-text field would be a
        # second, unchecked answer to the same question.
        joined.append({key: value for key, value in need.items() if key != "effect"} | {"kind": kind})
    return joined


def _harmonize_revolved_size(context: ExecutionContext, key: str, size_m: Sequence[float]) -> list[float]:
    """Equalize the two transverse axes of an unstated revolved part so A2 revolve_axes stays usable.

    Uses the geometric mean so end-cap face area (s[u] * s[v]) is preserved,
    clamped inside the object envelope and above any explicit legacy interface area.
    """
    if _user_stated_size(context, key) is not None:
        return [float(x) for x in size_m]
    s = [float(x) for x in size_m]
    if len(s) != 3 or any(x <= 0 for x in s):
        return s
    iface_artifact = context.artifacts.get(_id(context.session_id, "interface", key)) or {}
    iface_normals = {
        normal
        for item in iface_artifact.get("interfaces", ())
        if isinstance((normal := item.get("normal")), str)
        and len(normal) == 2
        and normal[0] in "+-"
        and normal[1] in "xyz"
    }
    iface_axes = {"xyz".index(normal[1]) for normal in iface_normals}
    ax_min, ax_mid, ax_max = sorted((0, 1, 2), key=lambda axis: s[axis])
    if s[ax_mid] / s[ax_max] < 0.5:
        # One clearly dominant long axis (>2x the middle extent) is always a shaft/rod:
        # never collapse the long axis into a cross-section disc even if contacts or
        # extreme flatness make min/mid smaller than mid/max.
        u, v, w = ax_min, ax_mid, ax_max
    else:
        pairs = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        u, v, w = max(pairs, key=lambda pair: min(s[pair[0]], s[pair[1]]) / max(s[pair[0]], s[pair[1]]))
        best_ratio = min(s[u], s[v]) / max(s[u], s[v])
        if best_ratio < 0.8:
            # For moderately anisotropic cylinders or discs (mid/max >= 0.5),
            # contact geometry identifies the true revolution axis: opposing
            # end caps (+a/-a) win first, then a single end-cap axis, and
            # never collapse a contacted longest axis onto an uncontacted thin axis.
            opposing = [
                ax for ax in (0, 1, 2)
                if f"+{'xyz'[ax]}" in iface_normals
                and f"-{'xyz'[ax]}" in iface_normals
                and (s[ax] == s[ax_max] or s[ax] == s[ax_min])
            ]
            if len(opposing) == 1:
                ax = opposing[0]
                u, v = (axis for axis in (0, 1, 2) if axis != ax)
                w = ax
            elif len(iface_axes) == 1:
                ax = next(iter(iface_axes))
                if s[ax] == s[ax_max] or s[ax] == s[ax_min]:
                    u, v = (axis for axis in (0, 1, 2) if axis != ax)
                    w = ax
            elif w == ax_min and w not in iface_axes and ax_max in iface_axes:
                u, v = (axis for axis in (0, 1, 2) if axis != ax_max)
                w = ax_max
    if abs(s[u] - s[v]) <= 1e-9:
        return s
    diameter = math.sqrt(s[u] * s[v])
    envelope = (context.artifacts.get(_id(context.session_id, "envelope")) or {}).get("size_m")
    if isinstance(envelope, (list, tuple)) and len(envelope) == 3:
        cap = min(float(envelope[u]), float(envelope[v]))
        if cap > 0:
            diameter = min(diameter, cap)
    # Respect explicit legacy absolute area_m2 contacts (dimensionless area_fraction
    # contacts scale proportionally with the harmonized face and never block circularizing).
    axis_names = "xyz"
    side_normals = {f"+{axis_names[u]}", f"-{axis_names[u]}", f"+{axis_names[v]}", f"-{axis_names[v]}"}
    end_normals = {f"+{axis_names[w]}", f"-{axis_names[w]}"}
    min_diam = 0.0
    for item in iface_artifact.get("interfaces", ()):
        if "area_fraction" in item:
            continue
        area = float(item.get("area_m2") or 0.0)
        normal = item.get("normal")
        if normal in side_normals and s[w] > 0:
            min_diam = max(min_diam, area / s[w])
        elif normal in end_normals and area > 0:
            min_diam = max(min_diam, math.sqrt(area))
    if min_diam > diameter:
        if isinstance(envelope, (list, tuple)) and len(envelope) == 3 and min_diam > min(
            float(envelope[u]), float(envelope[v])
        ):
            return s
        diameter = min_diam
    d = round(diameter, 6)
    harmonized = list(s)
    harmonized[u] = d
    harmonized[v] = d
    context.metadata.setdefault("assembly_planning", {}).setdefault("harmonized_revolved", {})[key] = harmonized
    return harmonized


def _has_explicit_object_dimensions(context: ExecutionContext) -> bool:
    """Return True when the user stated explicit dimensions for the overall object."""
    intent = context.get_artifact(_id(context.session_id, "intent"))
    inventory = context.get_artifact(_id(context.session_id, "inventory"))
    obj_name = str(intent.get("object", "")).casefold()
    all_designs = {design["id"] for design in inventory["designs"]}
    for fact in intent.get("requirements", ()):
        if not _has_meaningful(fact, "dimensions"):
            continue
        target = str(fact.get("target", "")).casefold()
        if target == obj_name or len(all_designs) <= 1:
            return True
        bound = set(_targets(fact, inventory, context))
        if not bound or bound == all_designs:
            return True
    return False


def _reconcile_plan_envelope(
    candidate: AssemblyPlan,
    pairs: list[_AxisIntent],
    frames: dict[str, dict[str, Any]] | None,
) -> list[float]:
    """Tighten an unstated envelope downward to match the compiled posed geometry.

    Never expands an axis past the declared envelope so genuine overflows are still
    caught by Assembly Blockout.
    """
    planned = tuple(float(value) for value in candidate.size_m)
    rolls: dict[str, int] | None = None
    if pairs:
        roll_frames = frames if frames is not None else joint_roll_frames(candidate)
        choices = _roll_choices(candidate, roll_frames, pairs)
        rolls = suggest_joint_rolls(candidate, choices)
    measured = posed_bounds(candidate, rolls)
    return [
        round(min(planned_axis, measured_axis), 6) if measured_axis > 0 else planned_axis
        for planned_axis, measured_axis in zip(planned, measured, strict=True)
    ]


def _part(context: ExecutionContext, design: dict[str, Any]) -> dict[str, Any]:
    session, key = context.session_id, design["id"]
    result = {"id": key, "purpose": design["role"], "up": "+z", "front": "-y",
              **context.get_artifact(_id(session, "dimensions", key))}
    facts = _facts(context, key)
    finishes = [r[k] for r in facts for k in ("color", "material", "pattern") if k in r]
    if finishes:
        description = ", ".join(finishes)
        result["surface"] = {
            "description": description,
            "visible_pattern": any("pattern" in r for r in facts) or has_natural_surface_pattern(description),
        }
    if (detail := context.get_artifact(_id(session, "details", key))) and detail.get("detail"):
        result["detail"] = _join_details(detail["detail"], context.artifacts.get(_id(session, "detail_method", key)))
    if soft := context.get_artifact(_id(session, "soft", key)):
        result["soft"] = soft
    if kind := context.artifacts.get(_id(session, "shape_class", key)):
        result["shape_kind"] = kind["kind"]
    if method := context.artifacts.get(_id(session, "shape_method", key)):
        result["shape_method"] = method["method"]
    if result.get("shape_kind") == "revolved" or result.get("shape_method") == "revolve":
        result["size_m"] = _harmonize_revolved_size(context, key, result["size_m"])
    return result


def compile_plan(context: ExecutionContext) -> dict[str, Any]:
    session = context.session_id
    inventory = context.get_artifact(_id(session, "inventory"))
    connections = context.get_artifact(_id(session, "connections"))
    groups = _link_groups(connections["links"], inventory)
    inst_to_part = {item["id"]: item["part"] for item in inventory["instances"]}
    compiled_parts = [_part(context, design) for design in inventory["designs"]]
    part_sizes = {item["id"]: item["size_m"] for item in compiled_parts}
    resolved_contacts: dict[int, tuple[dict[str, Any], str]] = {}
    for group in groups:
        faces = context.get_artifact(_id(session, "contact", group.scope_id))
        if len(group.indices) == 1:
            resolved_contacts[group.indices[0]] = (faces, group.scope_id)
            continue
        assert group.host_end is not None and group.copy_end is not None
        rep_link = connections["links"][group.indices[0]]
        host_part = inst_to_part[rep_link[group.host_end]]
        copy_part = inst_to_part[rep_link[group.copy_end]]
        host_size = part_sizes[host_part]
        copy_size = part_sizes[copy_part]
        uvs = _distribute_copy_uvs(
            tuple(faces[group.host_end]["uv"]),
            len(group.indices),
            host_size,
            faces[group.host_end]["normal"],
            copy_size,
            faces[group.copy_end]["normal"],
            layout=faces.get("layout"),
        )
        for idx, uv in zip(group.indices, uvs, strict=True):
            expanded: dict[str, Any] = {
                group.host_end: {"normal": faces[group.host_end]["normal"], "uv": list(uv)},
                group.copy_end: {"normal": faces[group.copy_end]["normal"], "uv": list(faces[group.copy_end]["uv"])},
            }
            resolved_contacts[idx] = (expanded, group.scope_id)
    joints = []
    for index, link in enumerate(connections["links"]):
        faces, _ = resolved_contacts[index]
        joints.append({end: {"instance": instance, **faces[end]} for end, instance in link.items()})
    candidate = AssemblyDraft.model_validate({
        "name": context.get_artifact(_id(session, "intent"))["object"],
        **context.get_artifact(_id(session, "envelope")),
        "root": connections["root"], "instances": inventory["instances"],
        "parts": compiled_parts, "joints": joints,
    }).to_plan()
    plan = candidate.model_dump(mode="json")
    cache = context.variables.get("_assembly_cache")
    conflict = cache["conflict"] if cache else {}
    fixed = conflict.get("axis_constraints") if conflict.get("source") != "axes" else None
    trace = context.metadata["assembly_planning"]
    pairs = [_AxisIntent.model_validate(item) for item in fixed or connections["axis_relations"]]
    frames: dict[str, dict[str, Any]] | None = None
    if pairs:
        frames = joint_roll_frames(candidate)
        if not fixed:
            pairs = _resolve_inferred_contacts(candidate, frames, pairs)
        trace["axis_constraints"] = [pair.model_dump() for pair in pairs]
        if proof := _locked_axis_conflict(candidate, frames, pairs):
            trace["validation_errors"].append(proof[1])
            context.variables["_axis_failure"] = (plan, {
                "source": "axes" if not fixed else "visual_review", "instances": list(proof[0]),
                "diagnostic": proof[1], "axis_constraints": trace["axis_constraints"],
                "expected": trace["axis_constraints"], "measured": {"diagnostic": proof[1]}, "tolerance": None,
            })
            raise GenerativeError(proof[1])
    # A contact must land on the face its design's interface allows, so the exact
    # point is chosen after the relation, not guessed before it.
    for index, link in enumerate(connections["links"]):
        faces, contact_scope = resolved_contacts[index]
        for end, instance in link.items():
            other = link["b" if end == "a" else "a"]
            design = inst_to_part[instance]
            neighbour = inst_to_part[other]
            # Read the accepted faces from the artifact: it is part of the plan's
            # state, so a resume sees exactly what this round saw.
            allowed = (context.artifacts.get(_id(session, "interface", design)) or {}).get("interfaces", [])
            if not allowed:
                continue
            # The face must be one the interface names FOR THIS NEIGHBOUR: a design
            # that meets two others on two different faces cannot borrow one for the
            # other, so the union of all its faces is not the permitted set.
            faces_for_neighbour = {item["normal"] for item in allowed if item["node"] == neighbour}
            if not faces_for_neighbour:
                diagnostic = (
                    f"{instance}: no interface with {neighbour} was decided, so this joint has no allowed face"
                )
                trace["validation_errors"].append(diagnostic)
                context.variables["_axis_failure"] = (plan, {
                    "source": "interface", "scope_id": design, "instances": [instance, other],
                    "diagnostic": diagnostic, "expected": {"neighbour": neighbour},
                    "measured": {"interfaces": _interface_reply_view(allowed)}, "tolerance": None,
                })
                raise GenerativeError(diagnostic)
            if faces[end]["normal"] not in faces_for_neighbour:
                diagnostic = (
                    f"{instance}: the contact normal {faces[end]['normal']} is not one of the faces its "
                    f"interface with {neighbour} allows ({', '.join(sorted(faces_for_neighbour))})"
                )
                trace["validation_errors"].append(diagnostic)
                context.variables["_axis_failure"] = (plan, {
                    "source": "contact", "scope_id": contact_scope, "instances": [instance, other],
                    "diagnostic": diagnostic,
                    "expected": {"allowed_normals": sorted(faces_for_neighbour)},
                    "measured": {"normal": faces[end]["normal"]}, "tolerance": None,
                })
                raise GenerativeError(diagnostic)
    relations: list[dict[str, Any]] = []
    for group in groups:
        group_relations = (context.get_artifact(_id(session, "relations", group.scope_id)) or {}).get("relations", ())
        if not group_relations:
            continue
        if len(group.indices) == 1 or group.copy_end is None:
            relations.extend(group_relations)
        else:
            rep_copy = connections["links"][group.indices[0]][group.copy_end]
            for idx in group.indices:
                copy_inst = connections["links"][idx][group.copy_end]
                for item in group_relations:
                    relations.append({
                        **item,
                        "a": copy_inst if item["a"] == rep_copy else item["a"],
                        "b": copy_inst if item["b"] == rep_copy else item["b"],
                    })
    if relations:
        try:
            failures = relation_checks(candidate, relations)
        except (KeyError, TypeError, ValueError) as exc:
            raise GenerativeError(f"a claimed spatial relation cannot be checked: {exc}") from exc
        if failures:
            diagnostic = "; ".join(item.detail for item in failures)
            trace["validation_errors"].append(diagnostic)
            failed_pairs = sorted({
                tuple(sorted((str(item.node), str(item.other))))
                for item in failures if item.other
            })
            context.variables["_axis_failure"] = (plan, {
                "source": "relations",
                "instances": sorted({str(item.node) for item in failures} |
                                    {str(item.other) for item in failures if item.other}),
                "pairs": [list(pair) for pair in failed_pairs],
                "diagnostic": diagnostic,
                "expected": [item.task or item.detail for item in failures],
                "measured": [{"node": item.node, "other": item.other, "check": item.check, "detail": item.detail}
                             for item in failures],
                "tolerance": 0.001,
            })
            raise GenerativeError(diagnostic)
    if not _has_explicit_object_dimensions(context):
        reconciled_size = _reconcile_plan_envelope(candidate, pairs, frames)
        if reconciled_size != list(candidate.size_m):
            trace["reconciled_envelope"] = {
                "initial_m": list(candidate.size_m),
                "reconciled_m": reconciled_size,
            }
            candidate = candidate.model_copy(update={"size_m": tuple(reconciled_size)})
            plan = candidate.model_dump(mode="json")
    if (cache and cache.get("plan") is not None and not conflict.get("geometry_only")
            and conflict.get("source") not in (
                "axes", "envelope", "condition_change",
                "check_intent", "check_construction", "check_children", "graph_limit",
            )):
        # An envelope round may legitimately republish the same plan once the
        # sizing decisions it depends on have been revised; a relations round that
        # reaches here has already satisfied relation_checks (e.g. by dropping an
        # invalid claim or lowering an overstated overlap threshold).
        affected_instances = conflict.get("instances") or ()
        if conflict.get("source") != "relations" and (
            _conflict_signature(plan) == _conflict_signature(cache["plan"])
            or scoped_plan_signature(plan, affected_instances)
            == scoped_plan_signature(cache["plan"], affected_instances)
        ):
            raise GenerativeError("the repair left the conflicting geometry unchanged")
        if (conflict.get("source") in (
                "composition", "visual_review", "dimensions", "contact", "interface", "relations",
            )
                and affected_instances
                and unrelated_plan_signature(plan, affected_instances)
                != unrelated_plan_signature(cache["plan"], affected_instances)):
            raise GenerativeError("the repair altered an unrelated part")
        if conflict.get("source") == "geometry":
            prior = cache["plan"]["instances"]
            unaffected = [i for i in prior if i["id"] not in conflict["instances"]]
            if len(plan["instances"]) <= len(prior) or any(i not in plan["instances"] for i in unaffected):
                raise GenerativeError("split the grouped items and preserve unrelated instances")
    return {"assembly_plan": plan}


def expand_planning(plan: ExecutionPlan, step: PipelineStep, context: ExecutionContext) -> None:
    """Derive only the newly ready work. Check the graph before checkpointing it."""
    session = plan.session_id
    node, scope = step.params["node"], step.params["scope_id"]
    added: list[PipelineStep] = []

    def add(kind: str, key: str = "root", parents: list[str] | None = None, **options: Any) -> None:
        derived = planning_step(session, kind, key, parents=parents or [step.id], **options)
        # A resume re-runs an upstream decision that already expanded this node.
        # Reusing the recorded step keeps one node per (question, scope); adding it
        # again would duplicate the deterministic id and break the graph.
        existing = next((item for item in plan.steps if item.id == derived.id), None)
        if existing is None:
            added.append(derived)
        elif existing.status in (StepStatus.FAILED, StepStatus.SKIPPED):
            existing.status, existing.result = StepStatus.PENDING, None
            existing.error, existing.outcome = None, None
            existing.started_at = existing.completed_at = None

    def ids(kind: str) -> list[str]:
        return [s.id for s in plan.steps if s.params.get("node") == kind]

    def done(kind: str) -> bool:
        return all(s.status == StepStatus.COMPLETED for s in plan.steps if s.params.get("node") == kind)

    if node == "intent":
        add("check_intent")
    elif node == "check_intent":
        add("construction")
    elif node == "construction":
        add("check_construction")
    elif node == "check_construction":
        add("children", depth=0)
    elif node == "children":
        for index, child in enumerate(step.result["children"]):
            if child["kind"] == "group":
                group = _scoped("" if scope == "root" else scope, _local(child, index))
                depth = step.params["depth"] + 1
                if depth > active_profile().planning_depth:
                    raise GenerativeError(f"unfinished children:{group}: depth limit {active_profile().planning_depth}")
                add("children", group, parent=scope, index=index, depth=depth)
        if not added and done("children"):
            add("check_children", parents=ids("children") + ids("construction"))
    elif node == "check_children":
        add("inventory", parents=ids("children") + [step.id])
    elif node in ("inventory", "binding"):
        inventory = context.get_artifact(_id(session, "inventory"))
        limit = min(MAX_NODES, active_profile().planning_nodes)

        def _reject_graph_overflow(projected: int) -> None:
            n_designs = len(inventory["designs"])
            n_instances = len(inventory["instances"])
            diagnostic = (
                f"unfinished children:root: {n_designs} designs and {n_instances} instances "
                f"require at least {projected} planning nodes (node limit {limit}); "
                "simplify the component tree to major visible structural parts without invented hardware"
            )
            context.variables["_axis_failure"] = (None, {
                "source": "graph_limit",
                "scope_id": "root",
                "instances": [],
                "diagnostic": diagnostic,
                "expected": f"at most {limit} total planning nodes",
                "measured": {
                    "designs": n_designs,
                    "instances": n_instances,
                    "projected_nodes": projected,
                    "node_limit": limit,
                },
            })
            raise GenerativeError(diagnostic)

        min_connection_nodes = 2 * max(len(inventory["instances"]) - 1, 0) + 1
        if node == "inventory":
            for fact in context.get_artifact(_id(session, "intent"))["requirements"]:
                if not _targets(fact, inventory, context) and any(
                    _has_meaningful(fact, k)
                    for k in ("color", "material", "pattern", "relief", "fabric", "dimensions")
                ):
                    add("binding", fact["id"], ids("intent") + ids("inventory"))
            # Check the lower-bound full planning graph cost (per-design base nodes +
            # spanning-tree contact/relations + plan) before spending calls on bindings.
            per_design_base = 4 if len(inventory["designs"]) > 1 else 3
            min_full_nodes = (
                len(plan.steps)
                + len(added)
                + 2  # envelope + connections
                + len(inventory["groups"])
                + len(inventory["designs"]) * per_design_base
                + min_connection_nodes
            )
            if min_full_nodes > limit:
                _reject_graph_overflow(min_full_nodes)
        if not added and done("binding"):
            add("envelope", parents=ids("intent") + ids("check_intent") + ids("construction"))
            add("connections", parents=ids("inventory") + ids("construction"))
            # One proportion decision per group, asked before the leaves of that
            # group are sized: the parent's extent is what makes a share metric.
            # A nested group's own size is its parent's share, so it is sized by the
            # same rule rather than by the leaf-sized envelope path.
            for group in _groups(context):
                parents = [*ids("inventory"), _id(session, "envelope")]
                if group:
                    parents.append(_id(session, "proportions", _group_parent(context, group) or "root"))
                add("proportions", group or "root", parents)
            for design in inventory["designs"]:
                key = design["id"]
                facts = _facts(context, key)
                parents = ids("inventory") + ids("intent") + ids("binding")
                # A size may be derived from the shares of this design's own group,
                # so the group's proportion decision is a real input, not merely an
                # earlier node in the queue: a resume must re-derive it too.
                group = design["group"] if "group" in design else _group_parent(context, key)
                add("dimensions", key, [*parents, _id(session, "envelope"),
                                        _id(session, "proportions", group or "root")])
                # Only a design with a neighbour has a face to choose; wire connections so
                # interface receives only designs physically linked to this design.
                if len(inventory["designs"]) > 1:
                    add("interface", key, [*parents, _id(session, "connections"), _id(session, "dimensions", key)])
                # FIX-09: the body class and the build method are two separate
                # questions, so the method cannot be picked while sizing is open.
                class_parents = [*parents, _id(session, "dimensions", key)]
                if len(inventory["designs"]) > 1:
                    class_parents.append(_id(session, "interface", key))
                add("shape_class", key, class_parents)
                add("shape_method", key, [*class_parents, _id(session, "shape_class", key)])
                for field, decision in (("relief", "details"), ("fabric", "soft")):
                    if any(_has_meaningful(r, field) for r in facts):
                        add(decision, key, [*parents, _id(session, "dimensions", key)])
                # FIX-13: how each requested relief feature is built is a second question,
                # asked once the accepted needs and the accepted shape class exist.
                if any(_has_meaningful(r, "relief") for r in facts):
                    add("detail_method", key, [*parents, _id(session, "details", key),
                                               _id(session, "shape_class", key)])
            projected_nodes = len(plan.steps) + len(added) + min_connection_nodes
            if projected_nodes > limit:
                _reject_graph_overflow(projected_nodes)
    elif node == "connections":
        inventory = context.get_artifact(_id(session, "inventory"))
        designs = {i["id"]: i["part"] for i in inventory["instances"]}
        links = step.result["links"]
        for link_group in _link_groups(links, inventory):
            rep_link = links[link_group.indices[0]]
            sizes = list(dict.fromkeys(_id(session, "dimensions", designs[i]) for i in rep_link.values()))
            # The contact point is chosen after both faces are decided. The nodes are
            # named from the inventory, which already planned them: `connections` runs
            # before `interface`, so accepted artifacts are not there yet.
            faces = ([_id(session, "interface", designs[i]) for i in dict.fromkeys(rep_link.values())]
                     if len(inventory["designs"]) > 1 else [])
            group_opts: dict[str, Any] = {"index": link_group.indices[0]}
            if len(link_group.indices) > 1:
                group_opts["indices"] = list(link_group.indices)
                group_opts["host_end"] = link_group.host_end
                group_opts["copy_end"] = link_group.copy_end
            add("contact", link_group.scope_id, [step.id, _id(session, "inventory"), *sizes, *faces], **group_opts)
            # One directed-relation decision per joint group, checked on all solved poses.
            # It also depends on the contact it interprets, so a resume cannot check a
            # relation against a point that was chosen for a different face.
            add("relations", link_group.scope_id,
                [step.id, _id(session, "inventory"), *sizes, *faces, _id(session, "contact", link_group.scope_id)],
                contact=_id(session, "contact", link_group.scope_id), **group_opts)
        # Name every upstream planning node: a resume must never publish a plan whose
        # intent, construction, composition or inventory was invalidated.
        add("plan", parents=[s.id for s in (*plan.steps, *added) if s.params.get("node") not in
                             ("plan",)])
    if added:
        limit = min(MAX_NODES, active_profile().planning_nodes)
        if len(plan.steps) + len(added) > limit:
            raise GenerativeError(f"unfinished {added[limit - len(plan.steps)].name}: node limit {limit}")
        validate_steps([*plan.steps, *added], limit=limit)
        plan.steps.extend(added)

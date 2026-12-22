"""Scoped A1 decisions. Only the engine joins their results into an AssemblyPlan."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .assembly import (
    _ID_PATTERN,
    MAX_INSTANCES,
    MAX_JOINTS,
    MAX_PARTS,
    AssemblyDraft,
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
)
from .assembly_blockout import relation_checks
from .assembly_measurements import MeasuredAssemblyClient
from .assembly_passes import MAX_NODES, Executor, Pass, StepKey, digest_inputs, validate_steps
from .assembly_repair import repair_packet, scoped_plan_signature, unrelated_plan_signature
from .assembly_schema import with_refusal
from .composition import joint_roll_frames
from .generative import GenerativeError
from .geometry_recipe import REGISTRY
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
    role: Purpose
    kind: Literal["group", "part"]
    count: int = Field(strict=True, gt=0, le=MAX_INSTANCES)
    name: Identifier | None = None
    copies: list[Identifier] = Field(default_factory=list, max_length=MAX_INSTANCES)

    @model_validator(mode="after")
    def _copies(self) -> _Child:
        if _is_placeholder(self.role):
            raise ValueError(f"role {self.role!r} is a placeholder; describe concrete shape and function")
        if self.name is not None and _is_placeholder(self.name):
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


class _Relations(_Reply):
    relations: list[_Relation] = Field(min_length=1, max_length=8)


class _Contact(_Reply):
    a: _Face
    b: _Face


class _Interface(_Reply):
    """Where one design may meet a neighbour, in its own axes.

    The face is chosen here, before the world pose exists, so a decision cannot
    pick a neighbour's position. ``kind`` keeps fastening, bearing, a free touch
    and no contact apart: a pillow resting on a mattress is not pinned to it.
    """

    node: Identifier
    kind: Literal["fastening", "bearing", "free_contact", "no_contact"]
    normal: SignedAxis
    freedom: list[Literal["+x", "-x", "+y", "-y", "+z", "-z"]] = Field(default_factory=list, max_length=6)
    area_m2: float = Field(gt=0, le=100.0)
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
        '- State the 3D orientation and exact physical attachment of each part (what is vertical '
        'or horizontal, and which main central body each secondary part connects to — e.g. legs '
        'supporting the underside of a seat, upright backrest elements rising from the rear top '
        'edge of the seat, head mounted on top of a handle).\n'
        '- Use ONE consistent name per physical part — never refer to the same part with two '
        'synonyms (such as "handle" and "shaft"), do not call a single repeated set of identical '
        'parts an "assembly", and do not invent extra connectors or sub-parts.\n'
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
        '- Never invent unmentioned parts (no padding, cushions, outer shells, extra frames, '
        'hidden hardware, fasteners, tracks, stops, hinges, or extra connectors).\n'
        '- A solid single-piece object is one part. Never use generic placeholder text.', _Children, 8192),
    "envelope": _Decision(
        'Estimate the overall bounding box of this object in metres in its natural upright '
        'orientation (X = width left-right, Y = depth front-back with -Y front and +Y back, '
        'Z = height with +Z up). Return JSON {"size_m":[width_x,depth_y,height_z]}.\n'
        'Rules:\n'
        '- Satisfy any explicit dimensions in input.\n'
        '- When no dimensions are supplied, estimate realistic typical real-world dimensions in '
        'metres for the described object and construction.\n'
        '- Use refusal ONLY when explicit dimensions are physically impossible or contradictory, '
        'never because dimensions were omitted.',
        _Size, 256,
    ),
    "dimensions": _Decision(
        'Give the bounding-box dimensions of ONE copy of this design in metres in its assembled '
        'orientation (X = width, Y = depth, Z = height, +Z up). Return {"size_m":[x,y,z]} '
        'consistent with envelope_m and any explicit dimensions.', _Size, 256),
    "interface": _Decision(
        'Declare which local face(s) of THIS design physically meet its neighbouring designs. '
        'Return JSON with key interfaces: list of {node, kind, normal, freedom, area_m2}.\n'
        'Local axes (+Z up, -Y front, +Y back, +X right, -X left):\n'
        '- normal is the OUTWARD face of THIS design pointing toward node:\n'
        '  * "+z" = TOP face of THIS design (use when node sits ABOVE this design)\n'
        '  * "-z" = BOTTOM face of THIS design (use when node sits BELOW this design)\n'
        '  * "+x"/"-x" = right/left side face; "+y"/"-y" = back/front side face\n'
        '  Polarity check: if THIS design is the upper piece sitting on top of node, THIS design\'s '
        'contact face is "-z"; if THIS design is the lower piece supporting node on top, its contact face is "+z".\n'
        '- kind: "fastening" (rigidly joined), "bearing" (rests under load), "free_contact", or "no_contact".\n'
        '- freedom: list of local slide/lift directions ([] for rigid fastening or soft bearing).\n'
        '- area_m2 MUST be strictly > 0 and <= face_areas_m2[normal] from the input '
        '(use the precomputed face_areas_m2 value for the chosen normal as the hard upper bound; '
        'pick e.g. 0.5 * face_areas_m2[normal] and NEVER exceed face_areas_m2[normal]).\n'
        '- If "repair" reports a face-area violation ("needs X m² on a Y m² face"), you MUST '
        'lower each offending area_m2 strictly below Y (e.g. 0.5 * Y); NEVER repeat rejected values.\n'
        '- If "repair" reports "no interface with <node> was decided", you MUST include an entry '
        'for that exact <node> with a valid outward normal and area_m2 <= face_areas_m2[normal].\n'
        '- Include an entry for every neighbour in neighbours that touches or may touch this '
        'design (when unsure, include it rather than omitting it). Do not move neighbours or change design size.',
        _Interfaces, 4096),
    "shape_class": _Decision(
        'Classify the geometric form of this design from its role, extents, contacts, and shape '
        'features. Return JSON {"kind":"...","reason":"brief form justification"}.\n'
        'Choose kind: "rigid" (flat slabs, boards, blocks, rectangular heads/frames), '
        '"revolved" (cylindrical or turned rods, sticks, handles, round legs), '
        '"curved" (swept or bent bars/rails), "soft_volume" (cushions/upholstery), '
        '"flexible_surface" (drapes/sheets), or "organic" (sculpted irregular form).', _ShapeClass, 1024),
    "shape_method": _Decision(
        'Pick one build method from available matching shape_class. Return JSON '
        '{"method":"...","reason":"brief justification"}.\n'
        'Typical mapping: rigid -> extrude (or loft); revolved -> revolve; curved -> sweep or bend; '
        'soft_volume/organic -> loft or sculpt; flexible_surface -> mesh or loft. '
        'Choose only from available; do not give numeric parameters.', _ShapeMethod, 1024),
    "proportions": _Decision(
        'Size each non-fixed direct child as a fraction of its parent group.size_m = [X_width, '
        'Y_depth, Z_height] (+Z up). Return JSON with key proportions: list of '
        '{"name":"exact_child_name","share":[sx,sy,sz]}.\n'
        'Rules:\n'
        '- EVERY number in share MUST be strictly POSITIVE (> 0.01 and <= 1.0; NEVER negative, '
        'NEVER 0, NEVER > 1).\n'
        '- The resulting size of ONE single copy is [sx*X, sy*Y, sz*Z] in metres.\n'
        '- Match each part\'s physical orientation:\n'
        '  * Tall slender vertical parts (handle, pole, leg, thin stick): large positive height sz '
        '(below 1.0 when stacked with another tier), small positive cross-section sx and sy '
        '(around 0.20 to 0.35 for a single handle/post; 0.05 to 0.12 for thin legs/sticks).\n'
        '  * Wide flat horizontal parts (seat, tabletop, striking head, base plate): large sx and '
        'sy (around 0.70 to 1.0), small positive height sz (around 0.06 to 0.20).\n'
        '  * Vertically stacked tiers along Z each take their own positive share of total height '
        '(e.g. 0.85 and 0.15 for 2 tiers; 0.45, 0.06, and 0.49 for 3 tiers). Never give one tier '
        '1.0 and make another tier 0 or negative.\n'
        '  * Parts stacked above/below each other do NOT split X or Y; parts side-by-side along X '
        'or Y split that axis.\n'
        '  * For a repeated part (count > 1), give the share of ONE single copy, NEVER all copies combined.\n'
        '- If "repair" reports a share violation, replace EVERY invalid number with a valid '
        'positive fraction in (0.01, 1.0]; NEVER repeat the rejected values.\n'
        '- Include every child from children not listed in fixed; omit children in fixed.\n'
        '- Do not give metres, poses, or new parts.', _Proportions, 8192),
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
        'Because overlap is a MINIMUM threshold, keep it conservative: use a small value like '
        '0.02 whenever b is narrower than a (such as one leg under a seat or a slender handle '
        'under a wider head), and at most 0.25 when a sits on a wider b. Omit gap_m (or use 0) '
        'when pieces touch directly.\n'
        '- above(a, b): all of a is higher than all of b along +Z.\n'
        '- behind(a, b): all of a lies strictly past b\'s +Y back face with zero Y overlap '
        '(do NOT use behind when a sits on top of b\'s rear edge).\n'
        '- inside(a, b) means a lies inside b.\n'
        '- aligned_with(a, b): centers of a and b lie on one shared line (do NOT use for corner '
        'or off-center attachments). parallel: collinear long axes. perpendicular: 90-degree axes. '
        'mirrored_about: requires "plane" such as "+x".\n'
        '- If "repair" reports an overlap or relation failure, lower overlap below the measured '
        'fraction or remove the failing relation; NEVER repeat the rejected values.\n'
        '- Include gap_m only when a real non-zero gap exists. Return only relations guaranteed by '
        'construction and geometry, or {"relations":[]} when unsure.', _Relations, 2048),
    "contact": _Decision(
        'Specify exact contact faces and UV points where pieces a and b meet. Return JSON '
        '{"a":{"normal":"...","uv":[u,v]},"b":{"normal":"...","uv":[u,v]}}.\n'
        'Rules:\n'
        '- Local axes: +Z up (top), -Z down (bottom), -Y front, +Y back, +X right, -X left.\n'
        '- When allowed_normals is given for a or b, choose normal STRICTLY from that side\'s '
        'allowed_normals; never pick another face.\n'
        '- Mated outward faces point toward each other (e.g. lower piece "+z" top meets upper '
        'piece "-z" bottom; upper piece "-z" bottom meets lower piece "+z" top).\n'
        '- uv = [u, v] MUST satisfy 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 (NEVER negative, NEVER > 1; '
        '0.5 = center): [y, z] for +-x, [x, z] for +-y, [x, y] for +-z (on +-z, u=0..1 is left-to-right X, '
        'v=0 is front -Y, v=1 is back +Y).\n'
        '- Copy spacing:\n'
        '  * If b.count > 1 and a.count == 1: set b.uv = [0.5, 0.5] and offset a.uv by b.copy '
        'inside [0.10, 0.90] (e.g. 4 corners: copy 1=[0.15,0.15], 2=[0.85,0.15], 3=[0.15,0.85], '
        '4=[0.85,0.85]; row of N: evenly spaced u from 0.10 to 0.90 at one edge v like 0.88).\n'
        '  * If a.count > 1 and b.count == 1: set a.uv = [0.5, 0.5] and offset b.uv by a.copy '
        'the same way.\n'
        '- If "repair" reports a uv bound error, replace out-of-range coordinates with valid values '
        'in [0.0, 1.0]; NEVER repeat rejected values.',
        _Contact, 512),
    "binding": _Decision(
        'Which designs does this one explicit requirement apply to? Return JSON {"designs":[...]} '
        'using exact design ids from input.\n'
        '- If requirement.target names the whole object, include all designs forming that object.\n'
        '- If requirement.target names a specific part or sub-part, include ONLY the matching '
        'design id(s); never transfer a color, material, or shape to unrelated parts.\n'
        '- Return {"designs":[]} if no design matches.', _Binding, 1024),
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
        _Details, 4096),
    # FIX-13: the way of building a need is its own decision, so a method the mesh
    # cannot execute is corrected here instead of rewriting what was requested.
    "detail_method": _Decision(
        'Pick one build method per requested feature id (keep the exact id list intact). Return '
        'JSON {"method":[{"id":"...","kind":"...","reason":"..."}]}.\n'
        'Kinds: groove (cut channel), ribs (parallel raised bands), bevel (round rim/perimeter), '
        'pad (raised island inside an existing recess in depends_on), micro (surface map relief), '
        'color (tint only). Prefer micro/color for fine texture or shade rather than cutting the mesh.',
        _DetailMethods, 4096),
    "soft": _Decision(
        'Choose cloth simulation settings for this fabric in metres: kind, sim_edge_m, '
        'render_edge_m, and applicable cloth settings.', SoftIntent, 2048),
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


def _safe_face_area(a: float, b: float) -> float:
    """Exact-or-lower 4-significant-figure face area in m² so copying it always validates."""
    exact = float(a) * float(b)
    if not math.isfinite(exact) or exact <= 0.0:
        return 0.0
    scale = 10 ** (3 - math.floor(math.log10(exact)))
    floored = math.floor(exact * scale + 1e-12) / scale
    return min(exact, float(f"{floored:.4g}"))


def _face_areas_m2(size_m: list[float] | tuple[float, float, float]) -> dict[str, float]:
    """Precomputed max face area in m² keyed by outward local normal."""
    sx, sy, sz = (float(value) for value in size_m)
    ax = _safe_face_area(sy, sz)
    ay = _safe_face_area(sx, sz)
    az = _safe_face_area(sx, sy)
    return {"+x": ax, "-x": ax, "+y": ay, "-y": ay, "+z": az, "-z": az}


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


def _stated_size(context: ExecutionContext, design: str) -> list[float] | None:
    """The size the user or an accepted decision fixed for this design, if any."""
    if accepted := context.artifacts.get(_id(context.session_id, "dimensions", design)):
        if accepted.get("size_m"):
            return list(accepted["size_m"])
    if not context.artifacts.get(_id(context.session_id, "intent")):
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
        # When the envelope itself is being revised, the extents already accepted for
        # each design bound the answer: the object cannot be smaller than its parts.
        cache = context.variables.get("_assembly_cache")
        if cache and cache["conflict"].get("source") == "envelope":
            extents = {
                design["id"]: get("dimensions", design["id"])["size_m"]
                for design in get("inventory")["designs"]
                if context.artifacts.get(_id(context.session_id, "dimensions", design["id"]))
            }
            if extents:
                request["design_extents_m"] = extents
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
        link = get("connections")["links"][params["index"]]
        parts = {
            end: next(i["part"] for i in inventory["instances"] if i["id"] == instance)
            for end, instance in link.items()
        }
        endpoints = {}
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
        return endpoints
    if node == "relations":
        link = get("connections")["links"][params["index"]]
        pieces = []
        for index, instance in enumerate(link.values()):
            part = next(i["part"] for i in inventory["instances"] if i["id"] == instance)
            pieces.append({"instance": instance, "role": designs[part]["role"], "side": ("parent", "child")[index],
                           **get("dimensions", part)})
        return {"construction": get("construction")["construction"], "joint": pieces}
    facts = _facts(context, scope)
    if node == "interface":
        # A design's own axes and purpose only: no neighbour pose, no world frame,
        # so the chosen face cannot depend on where anything else will stand. A
        # neighbour is another design, not the instance that happens to touch it.
        neighbours = sorted(set(designs) - {scope})
        dims = get("dimensions", scope)
        return {
            "design": {**designs[scope], **dims},
            "face_areas_m2": _face_areas_m2(dims["size_m"]),
            "neighbours": [{"id": part, "role": designs[part]["role"]} for part in neighbours],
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
            contacts = (context.artifacts.get(_id(context.session_id, "interface", scope)) or {}).get(
                "interfaces", [])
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
        too_large = []
        for interface in value["interfaces"]:
            if interface["node"] not in known:
                raise ValueError(f"interface names {interface['node']!r}, which is not a neighbour of this design")
            # The face is local to this design; the area must fit on that face, so a
            # contact region can never need a dimension the design does not have.
            size = request["design"]["size_m"]
            index = "xyz".index(interface["normal"][1])
            face = [size[other] for other in range(3) if other != index]
            if interface["area_m2"] > face[0] * face[1] + 1e-12:
                too_large.append(f"{interface['node']} needs {interface['area_m2']} m² on a "
                                 f"{_safe_face_area(face[0], face[1]):.4g} m² face")
        if too_large:
            raise ValueError("; ".join(too_large))
        if len(value["interfaces"]) > len(known):
            raise ValueError("more interfaces than neighbours")
        expected = (request.get("repair") or {}).get("expected")
        if isinstance(expected, dict) and isinstance(needed := expected.get("neighbour"), str) and needed in known:
            if not any(item["node"] == needed for item in value["interfaces"]):
                raise ValueError(f"repair requires an interface entry for neighbour {needed!r}")
        return
    if node == "relations":
        known = {piece["instance"] for piece in request["joint"]}
        for relation in value["relations"]:
            if {relation["a"], relation["b"]} - known:
                raise ValueError(f"relation names instances outside this joint: {relation['a']}, {relation['b']}")
        if len({(r["kind"], r["a"], r["b"]) for r in value["relations"]}) != len(value["relations"]):
            raise ValueError("relation list repeats the same directed claim")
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
        # The shares were chosen against the old extent: a new envelope reopens
        # every proportion decision whose children live inside it, and the sizes
        # that were derived from them.
        if node == "envelope":
            pass
        elif node == "proportions":
            pass
        elif node == "dimensions" and scope in designs:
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
        if scope != conflict.get("scope_id") and not any(request[end]["instance"] in affected for end in ("a", "b")):
            return None
    elif source == "relations":
        if node == "interface":
            if scope not in designs:
                return None
        elif node == "relations":
            joint_instances = {piece["instance"] for piece in request.get("joint", ())}
            if scope != conflict.get("scope_id") and not (joint_instances & affected):
                return None
        elif node == "contact":
            if not any(request[end]["instance"] in affected for end in ("a", "b")):
                return None
        else:
            return None
    elif node == "dimensions":
        if scope not in designs:
            return None
    elif node == "interface":
        if source != "visual_review" or scope not in designs:
            return None
    elif node == "contact":
        if not any(request[end]["instance"] in affected for end in ("a", "b")):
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
    measured = (
        conflict["measured"] if "measured" in conflict
        else ({k: conflict[k] for k in ("bounds_m", "zero_roll_size_m", "observed_layout") if k in conflict} or None)
    )
    return repair_packet(
        scope_id=scope,
        condition=conflict["diagnostic"],
        expected=expected,
        measured=measured,
        tolerance=conflict.get("tolerance"),
        allowed_fields=list(_DECISIONS[node].reply.model_fields),
        previous=previous,
        conflict=conflict_summary,
    )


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
    return with_refusal({
        "type": "object",
        "properties": {
            "relations": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {"anyOf": [supported_by, mirrored_about, ordered_with_gap, pure_spatial]},
            },
        },
        "required": ["relations"],
        "additionalProperties": False,
    })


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


def _decision_schema(node: str, request: dict[str, Any]) -> dict[str, Any]:
    """Return the response JSON schema, narrowing proportions, contact normals and relation fields."""
    spec = _DECISIONS[node]
    if node == "proportions":
        return _proportions_schema(request)
    if node == "relations":
        return _relations_schema(request)
    if node != "contact" or not any(request.get(end, {}).get("allowed_normals") for end in ("a", "b")):
        return with_refusal(spec.reply.model_json_schema())
    base_face = _Face.model_json_schema()
    properties: dict[str, Any] = {}
    for end in ("a", "b"):
        face_props: dict[str, Any] = dict(base_face["properties"])
        if allowed := request[end].get("allowed_normals"):
            face_props["normal"] = {"type": "string", "enum": list(allowed)}
        properties[end] = {
            "type": "object",
            "properties": face_props,
            "required": list(base_face["required"]),
            "additionalProperties": False,
        }
    return with_refusal({
        "type": "object",
        "properties": properties,
        "required": ["a", "b"],
        "additionalProperties": False,
    })


def decision_input(params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    request = _input(params, context)
    if repair := _repair(params, request, context):
        return {**request, "repair": repair}
    return request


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
                    "measured": {"interfaces": allowed},
                    "tolerance": None,
                })
                raise GenerativeError(diagnostic)
    cache = context.variables.get("_assembly_cache")
    if cache and "repair" not in request:
        previous = cache["traces"]["decision_traces"].get(step_id)
        if previous and previous["input_digest"] == record["input_digest"] and step_id in cache["decisions"]:
            record["reused_from_round"] = cache["round"]
            record["cache_reason"] = f"unchanged input digest (reused from round {cache['round']})"
            reused = cache["decisions"][step_id]
            return reused
    schema = _decision_schema(node, request)
    question = f"A1 {node}: {spec.question} Return only JSON or {{\"refusal\":\"reason\"}}."
    for attempt in range(2):
        retry = bool(attempt or "repair" in request)
        seed_offset = attempt + (cache["round"] if cache and "repair" in request else 0)
        before = client.model_calls
        try:
            payload = await _ask(
                client, f"A1 {node}", question, request, spec.max_bytes, schema=schema, seed_offset=seed_offset,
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
        if previous and previous["input_digest"] == record["input_digest"]:
            reused = cache["decisions"].get(step_id) or (
                cache["traces"].get("assembly_planning", {}).get("checks", {}).get(f"{node}:{scope}")
            )
            if reused is not None:
                # A repair that leaves this property untouched does not need the same
                # verdict again; re-asking would spend calls without new information.
                record["reused_from_round"] = cache["round"]
                record["cache_reason"] = f"unchanged input digest (reused from round {cache['round']})"
                trace.setdefault("checks", {})[f"{node}:{scope}"] = reused
                if not reused["passed"]:
                    _critic_failure(reused)
                    raise GenerativeError(f"{node} rejected the plan: {reused['discrepancy']}")
                return reused
    schema = _critic_schema(node, request)
    question = f"A1 {node}: {spec.question} Return only JSON or {{\"refusal\":\"reason\"}}."
    before = client.model_calls
    try:
        payload = await _ask(client, f"A1 {node}", question, request, spec.max_bytes, schema=schema)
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


def _part(context: ExecutionContext, design: dict[str, Any]) -> dict[str, Any]:
    session, key = context.session_id, design["id"]
    result = {"id": key, "purpose": design["role"], "up": "+z", "front": "-y",
              **context.get_artifact(_id(session, "dimensions", key))}
    facts = _facts(context, key)
    finishes = [r[k] for r in facts for k in ("color", "material", "pattern") if k in r]
    if finishes:
        result["surface"] = {"description": ", ".join(finishes), "visible_pattern": any("pattern" in r for r in facts)}
    if (detail := context.get_artifact(_id(session, "details", key))) and detail.get("detail"):
        result["detail"] = _join_details(detail["detail"], context.artifacts.get(_id(session, "detail_method", key)))
    if soft := context.get_artifact(_id(session, "soft", key)):
        result["soft"] = soft
    if kind := context.artifacts.get(_id(session, "shape_class", key)):
        result["shape_kind"] = kind["kind"]
    if method := context.artifacts.get(_id(session, "shape_method", key)):
        result["shape_method"] = method["method"]
    return result


def compile_plan(context: ExecutionContext) -> dict[str, Any]:
    session = context.session_id
    inventory = context.get_artifact(_id(session, "inventory"))
    connections = context.get_artifact(_id(session, "connections"))
    joints = []
    for index, link in enumerate(connections["links"]):
        faces = context.get_artifact(_id(session, "contact", f"link_{index}"))
        joints.append({end: {"instance": instance, **faces[end]} for end, instance in link.items()})
    candidate = AssemblyDraft.model_validate({
        "name": context.get_artifact(_id(session, "intent"))["object"],
        **context.get_artifact(_id(session, "envelope")),
        "root": connections["root"], "instances": inventory["instances"],
        "parts": [_part(context, design) for design in inventory["designs"]], "joints": joints,
    }).to_plan()
    plan = candidate.model_dump(mode="json")
    cache = context.variables.get("_assembly_cache")
    conflict = cache["conflict"] if cache else {}
    fixed = conflict.get("axis_constraints") if conflict.get("source") != "axes" else None
    trace = context.metadata["assembly_planning"]
    pairs = [_AxisIntent.model_validate(item) for item in fixed or connections["axis_relations"]]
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
        faces = context.get_artifact(_id(session, "contact", f"link_{index}"))
        for end, instance in link.items():
            other = link["b" if end == "a" else "a"]
            design = next(item["part"] for item in inventory["instances"] if item["id"] == instance)
            neighbour = next(item["part"] for item in inventory["instances"] if item["id"] == other)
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
                    "measured": {"interfaces": allowed}, "tolerance": None,
                })
                raise GenerativeError(diagnostic)
            if faces[end]["normal"] not in faces_for_neighbour:
                diagnostic = (
                    f"{instance}: the contact normal {faces[end]['normal']} is not one of the faces its "
                    f"interface with {neighbour} allows ({', '.join(sorted(faces_for_neighbour))})"
                )
                trace["validation_errors"].append(diagnostic)
                context.variables["_axis_failure"] = (plan, {
                    "source": "contact", "scope_id": f"link_{index}", "instances": [instance, other],
                    "diagnostic": diagnostic,
                    "expected": {"allowed_normals": sorted(faces_for_neighbour)},
                    "measured": {"normal": faces[end]["normal"]}, "tolerance": None,
                })
                raise GenerativeError(diagnostic)
    relations = [
        item for index in range(len(connections["links"]))
        for item in (context.get_artifact(_id(session, "relations", f"link_{index}")) or {}).get("relations", ())
    ]
    if relations:
        try:
            failures = relation_checks(candidate, relations)
        except (KeyError, TypeError, ValueError) as exc:
            raise GenerativeError(f"a claimed spatial relation cannot be checked: {exc}") from exc
        if failures:
            diagnostic = "; ".join(item.detail for item in failures)
            trace["validation_errors"].append(diagnostic)
            context.variables["_axis_failure"] = (plan, {
                "source": "relations", "instances": sorted({str(item.node) for item in failures} |
                                                           {str(item.other) for item in failures if item.other}),
                "diagnostic": diagnostic,
                "expected": [item.task or item.detail for item in failures],
                "measured": [{"node": item.node, "other": item.other, "check": item.check, "detail": item.detail}
                             for item in failures],
                "tolerance": 0.001,
            })
            raise GenerativeError(diagnostic)
    if (cache and cache.get("plan") is not None and not conflict.get("geometry_only")
            and conflict.get("source") not in (
                "axes", "envelope", "condition_change",
                "check_intent", "check_construction", "check_children", "graph_limit",
            )):
        # An envelope round may legitimately republish the same plan once the
        # sizing decisions it depends on have been revised; the progress check
        # belongs to the geometry sources, where the affected scope itself must change.
        affected_instances = conflict.get("instances") or ()
        if (_conflict_signature(plan) == _conflict_signature(cache["plan"])
                or scoped_plan_signature(plan, affected_instances)
                == scoped_plan_signature(cache["plan"], affected_instances)):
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
                # Only a design with a neighbour has a face to choose.
                if len(inventory["designs"]) > 1:
                    add("interface", key, [*parents, _id(session, "dimensions", key)])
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
        for index, link in enumerate(step.result["links"]):
            sizes = list(dict.fromkeys(_id(session, "dimensions", designs[i]) for i in link.values()))
            # The contact point is chosen after both faces are decided. The nodes are
            # named from the inventory, which already planned them: `connections` runs
            # before `interface`, so accepted artifacts are not there yet.
            faces = ([_id(session, "interface", designs[i]) for i in dict.fromkeys(link.values())]
                     if len(inventory["designs"]) > 1 else [])
            add("contact", f"link_{index}", [step.id, _id(session, "inventory"), *sizes, *faces], index=index)
            # One directed-relation decision per joint, checked on the solved poses.
            # It also depends on the contact it interprets, so a resume cannot check a
            # relation against a point that was chosen for a different face.
            add("relations", f"link_{index}",
                [step.id, _id(session, "inventory"), *sizes, *faces, _id(session, "contact", f"link_{index}")],
                index=index, contact=_id(session, "contact", f"link_{index}"))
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

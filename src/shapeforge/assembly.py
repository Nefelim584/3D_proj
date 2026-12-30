"""Typed, validated assembly plan for the part-decomposition pipeline.

The planner returns data, never geometry: an :class:`AssemblyPlan` names the
object, describes each unique part once, and lists where copies of those parts
sit and how they connect. A part may be instantiated many times, and the joint
graph is directed from the supporting parent to the attached child.

The plan is the trust boundary between a language model and orchestration, so
every nested object forbids unknown keys and every length, coordinate and axis
is validated here. The plan intentionally carries no vertices, mesh operations
or shader data. ``AssemblyPlan.model_validate(payload).model_dump(mode="json")``
round-trips the persisted plan format.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StrictBool,
    StringConstraints,
    model_serializer,
    model_validator,
)

from .assembly_limits import MAX_PART_LENGTH_M

__all__ = [
    "MAX_ANCHORS",
    "MAX_ID_LENGTH",
    "MAX_INSTANCES",
    "MAX_JOINTS",
    "MAX_PARTS",
    "AnchorSpec",
    "AssemblyDraft",
    "AssemblyPlan",
    "DetailIntent",
    "InstanceSpec",
    "JointEnd",
    "JointSpec",
    "PartSpec",
]

MAX_PARTS = 12
MAX_INSTANCES = 48
MAX_JOINTS = 96
MAX_ANCHORS = 16
MAX_ID_LENGTH = 40

_ID_PATTERN = rf"^[a-z][a-z0-9_-]{{0,{MAX_ID_LENGTH - 1}}}$"

Identifier = Annotated[str, StringConstraints(pattern=_ID_PATTERN)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Purpose = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
SignedAxis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]

# Strict parsing rejects booleans and numeric strings; allow_inf_nan rejects
# NaN and infinities that JSON producers can still emit as Python floats.
Length = Annotated[float, Field(strict=True, gt=0, le=MAX_PART_LENGTH_M, allow_inf_nan=False)]
UnitCoordinate = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Size3 = tuple[Length, Length, Length]
Position3 = tuple[UnitCoordinate, UnitCoordinate, UnitCoordinate]


class _AssemblyModel(BaseModel):
    """Shared policy: the wire format has no undocumented keys."""

    model_config = ConfigDict(extra="forbid")


class AnchorSpec(_AssemblyModel):
    """A connection point inside a part's local, normalized bounding box."""

    id: Identifier
    position: Position3
    normal: SignedAxis

    @model_validator(mode="after")
    def _validate_face_normal(self) -> Self:
        # Plan parts are boxes, so an outward face normal must match that face.
        index = "xyz".index(self.normal[1])
        target = 1.0 if self.normal[0] == "+" else 0.0
        if abs(self.position[index] - target) > 1e-9:
            raise ValueError(
                f"anchor {self.id!r}: normal {self.normal} requires position[{index}] == {target:g}, "
                f"but it is {self.position[index]:g}"
            )
        return self


class SurfaceIntent(_AssemblyModel):
    description: Purpose
    visible_pattern: StrictBool
    #: FIX-11: the finish still needs an artistic choice beyond what the request
    #: states, so colour, pattern and coating are decided as separate questions.
    artistic_choice: StrictBool = False


class SoftIntent(_AssemblyModel):
    """Which soft-body path a part takes, in the terms the solver accepts."""

    kind: Literal["drape", "cushion"]
    sim_edge_m: float = Field(gt=0, le=0.5)
    render_edge_m: float = Field(gt=0, le=0.25)
    hem_m: float = Field(default=0.0, ge=0, le=0.05)
    fold_frequency_m: float | None = Field(default=None, gt=0, le=2.0)
    attachments: Annotated[tuple[tuple[int, int], ...], Field(max_length=4)] = ()
    colliders: Annotated[tuple[Identifier, ...], Field(max_length=8)] = ()

    @model_validator(mode="after")
    def _shape(self) -> SoftIntent:
        if self.render_edge_m >= self.sim_edge_m:
            raise ValueError("render_edge_m must be finer than sim_edge_m")
        for low, high in self.attachments:
            if not 0 <= low < high:
                raise ValueError("soft attachments must be [low, high) with low < high")
        return self


class DetailIntent(_AssemblyModel):
    """What to refine, before the primary mesh supplies the working region."""

    id: Identifier
    purpose: Purpose
    face: SignedAxis
    kind: Literal["groove", "ribs", "bevel", "pad", "micro", "color"]
    priority: Literal["requested", "necessary", "optional"]
    depends_on: Annotated[tuple[Identifier, ...], Field(max_length=8)] = ()


class _PartLayout(_AssemblyModel):
    """Local reference frame of a design before its joints are indexed."""

    id: Identifier
    purpose: Purpose
    size_m: Size3
    up: SignedAxis
    front: SignedAxis
    surface: SurfaceIntent | None = None
    detail: Annotated[tuple[DetailIntent, ...], Field(max_length=8)] = ()
    #: Only a part that is fabric or upholstery asks for a simulation. A rigid
    #: part leaves this empty and never pays for cloth, colliders or a bake.
    soft: SoftIntent | None = None
    #: FIX-09: the body class and the build approach, decided before any parameter.
    #: They let geometry generation pick a fitting method instead of defaulting to a
    #: box, and they never carry dimensions.
    shape_kind: Literal["rigid", "soft_volume", "flexible_surface", "revolved", "curved", "organic"] | None = None
    shape_method: Literal["extrude", "revolve", "loft", "sweep", "bend", "sculpt", "mesh"] | None = None

    @model_serializer(mode="wrap")
    def _omit_unspecified_surface(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.surface is None:
            data.pop("surface", None)
        if not self.detail:
            data.pop("detail", None)
        if self.soft is None:
            data.pop("soft", None)
        if self.shape_kind is None:
            data.pop("shape_kind", None)
        if self.shape_method is None:
            data.pop("shape_method", None)
        return data

    @model_validator(mode="after")
    def _validate_local_frame(self) -> Self:
        if self.detail:
            from .detail_plan import order_plans

            order_plans(list(self.detail))
        if self.up[1] == self.front[1]:
            raise ValueError("up and front must be orthogonal signed axes")
        return self


class PartSpec(_PartLayout):
    """One design with the canonical anchor IDs used by the assembly."""

    anchors: Annotated[tuple[AnchorSpec, ...], Field(max_length=MAX_ANCHORS)]

    @model_validator(mode="after")
    def _validate_anchors(self) -> Self:
        seen: set[str] = set()
        for anchor in self.anchors:
            if anchor.id in seen:
                raise ValueError(f"duplicate anchor id {anchor.id!r} in part {self.id!r}")
            seen.add(anchor.id)
        return self


class InstanceSpec(_AssemblyModel):
    """A placed copy of a part design."""

    id: Identifier
    part: Identifier


class JointEnd(_AssemblyModel):
    """One side of a joint: an instance and one of its part's anchors."""

    instance: Identifier
    anchor: Identifier


class JointSpec(_AssemblyModel):
    """A directed connection from a parent instance to a child instance."""

    parent: JointEnd
    child: JointEnd

    @model_validator(mode="after")
    def _reject_self_link(self) -> Self:
        if self.parent.instance == self.child.instance:
            raise ValueError("a joint cannot connect an instance to itself")
        return self


class _AssemblyBase(_AssemblyModel):
    """Fields shared by the model response and the saved plan."""

    name: Name
    size_m: Size3
    root: Identifier
    instances: Annotated[tuple[InstanceSpec, ...], Field(min_length=1, max_length=MAX_INSTANCES)]


class AssemblyPlan(_AssemblyBase):
    """A complete, validated object decomposition and assembly graph."""

    parts: Annotated[tuple[PartSpec, ...], Field(min_length=1, max_length=MAX_PARTS)]
    joints: Annotated[tuple[JointSpec, ...], Field(max_length=MAX_JOINTS)]

    @model_validator(mode="after")
    def _validate_references_and_graph(self) -> Self:
        parts: dict[str, PartSpec] = {}
        for part in self.parts:
            if part.id in parts:
                raise ValueError(f"duplicate part id {part.id!r}")
            parts[part.id] = part

        instances: dict[str, InstanceSpec] = {}
        for instance in self.instances:
            if instance.id in instances:
                raise ValueError(f"duplicate instance id {instance.id!r}")
            instances[instance.id] = instance

        for instance in self.instances:
            if instance.part not in parts:
                raise ValueError(f"instance {instance.id!r} references unknown part {instance.part!r}")

        instantiated = {instance.part for instance in self.instances}
        uninstantiated = [part.id for part in self.parts if part.id not in instantiated]
        if uninstantiated:
            names = ", ".join(repr(part_id) for part_id in uninstantiated)
            raise ValueError(f"part(s) not instantiated: {names}")

        if self.root not in instances:
            raise ValueError(f"root {self.root!r} is not an instance")

        anchor_ids = {
            part.id: {anchor.id for anchor in part.anchors}
            for part in self.parts
        }

        seen_joints: set[tuple[str, str, str, str]] = set()
        for index, joint in enumerate(self.joints):
            for role, end in (("parent", joint.parent), ("child", joint.child)):
                referenced = instances.get(end.instance)
                if referenced is None:
                    raise ValueError(f"joint {index} {role} references unknown instance {end.instance!r}")
                if end.anchor not in anchor_ids[referenced.part]:
                    raise ValueError(
                        f"joint {index} {role} references unknown anchor {end.anchor!r} "
                        f"on instance {end.instance!r}"
                    )
            key = (joint.parent.instance, joint.parent.anchor, joint.child.instance, joint.child.anchor)
            if key in seen_joints:
                raise ValueError(f"duplicate joint {key[0]}/{key[1]} -> {key[2]}/{key[3]}")
            seen_joints.add(key)

        _validate_joint_graph(self.root, self.instances, self.joints)
        return self


class _DraftEnd(_AssemblyModel):
    instance: Identifier
    uv: tuple[UnitCoordinate, UnitCoordinate]
    normal: SignedAxis

    @property
    def position(self) -> Position3:
        coordinates = list(self.uv)
        coordinates.insert("xyz".index(self.normal[1]), 1.0 if self.normal[0] == "+" else 0.0)
        return coordinates[0], coordinates[1], coordinates[2]


class _DraftJoint(_AssemblyModel):
    a: _DraftEnd
    b: _DraftEnd


class AssemblyDraft(_AssemblyBase):
    """Model-facing form: declare each attachment inline, without repeating IDs."""

    parts: Annotated[tuple[_PartLayout, ...], Field(min_length=1, max_length=MAX_PARTS)]
    joints: Annotated[tuple[_DraftJoint, ...], Field(max_length=MAX_JOINTS)]

    def to_plan(self) -> AssemblyPlan:
        part_by_instance = {instance.id: instance.part for instance in self.instances}
        if self.root not in part_by_instance:
            raise ValueError(f"root {self.root!r} is not an instance")
        anchors: dict[str, dict[tuple[Position3, SignedAxis], AnchorSpec]] = {part.id: {} for part in self.parts}

        def index(end: _DraftEnd) -> JointEnd:
            part = part_by_instance.get(end.instance)
            if part is None:
                raise ValueError(f"joint references unknown instance {end.instance!r}")
            if part not in anchors:
                raise ValueError(f"instance {end.instance!r} references unknown part {part!r}")
            indexed = anchors[part]
            position = end.position
            key = position, end.normal
            anchor = indexed.get(key)
            if anchor is None:
                anchor = AnchorSpec(id=f"a{len(indexed)}", position=position, normal=end.normal)
                indexed[key] = anchor
            return JointEnd(instance=end.instance, anchor=anchor.id)

        endpoints = [(index(joint.a), index(joint.b)) for joint in self.joints]
        neighbors: dict[str, list[str]] = {instance: [] for instance in part_by_instance}
        for a, b in endpoints:
            neighbors[a.instance].append(b.instance)
            neighbors[b.instance].append(a.instance)
        depth = _depths(self.root, neighbors)
        for instance in neighbors:
            if instance not in depth:
                raise ValueError(f"instance {instance!r} has no physical connection to root {self.root!r}")

        # A physical loop is valid. Orient all its edges by a total order
        # rooted at the reference instance, without discarding any joints.
        joints = []
        for a, b in endpoints:
            if (depth[b.instance], b.instance) < (depth[a.instance], a.instance):
                a, b = b, a
            joints.append(JointSpec(parent=a, child=b))
        parts = tuple(PartSpec(**part.model_dump(), anchors=tuple(anchors[part.id].values())) for part in self.parts)
        return AssemblyPlan(
            name=self.name, size_m=self.size_m, root=self.root, instances=self.instances, parts=parts,
            joints=tuple(joints),
        )


def _depths(root: str, neighbors: dict[str, list[str]]) -> dict[str, int]:
    depth = {root: 0}
    queue = deque([root])
    while queue:
        current = queue.popleft()
        for neighbor in neighbors[current]:
            if neighbor not in depth:
                depth[neighbor] = depth[current] + 1
                queue.append(neighbor)
    return depth


def _validate_joint_graph(
    root: str,
    instances: tuple[InstanceSpec, ...],
    joints: tuple[JointSpec, ...],
) -> None:
    successors: dict[str, list[str]] = {instance.id: [] for instance in instances}
    for joint in joints:
        successors[joint.parent.instance].append(joint.child.instance)

    _reject_cycles(successors)

    seen = _depths(root, successors)
    for instance in instances:
        if instance.id not in seen:
            raise ValueError(f"instance {instance.id!r} is not reachable from root {root!r}")


def _reject_cycles(successors: dict[str, list[str]]) -> None:
    """Depth-first cycle check over the whole graph, reachable or not."""
    white, grey, black = 0, 1, 2
    color: dict[str, int] = dict.fromkeys(successors, white)
    for start in successors:
        if color[start] != white:
            continue
        color[start] = grey
        stack: list[tuple[str, Iterator[str]]] = [(start, iter(successors[start]))]
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                color[node] = black
                stack.pop()
            elif color[child] == grey:
                raise ValueError(f"joint graph contains a cycle involving instance {child!r}")
            elif color[child] == white:
                color[child] = grey
                stack.append((child, iter(successors[child])))

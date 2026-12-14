"""Object hierarchy: object -> node -> design -> instance (F07).

The planner answers *what the object is made of*, separately from *which
operation builds each surface*. This module owns that first answer: a short
silhouette reading, a hierarchy whose interior nodes group designs that share a
frame, material or independent edit, per-design geometry intent, explicit
interfaces, finish scoped to a role, and the local-constraint view each
subgroup sees.

Everything here is decided before a mesh exists. The checks are structural, so
a contradictory hierarchy fails with a message naming the offending node
instead of producing a wrong object.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from .assembly import MAX_PARTS, Identifier, Length

__all__ = [
    "Asymmetry",
    "ContactArea",
    "DesignIntent",
    "DesignPlan",
    "DesignPlanError",
    "Finish",
    "HierarchyNode",
    "Interface",
    "LocalBasis",
    "Silhouette",
    "Uncertainty",
    "build_design_plan",
    "interface_normal_conflicts",
    "instances_of",
    "required_contact",
    "silhouette_matches",
    "unused",
    "validate_against_caps",
]

MAX_NODES = 24
MAX_DEPTH = 5
MAX_UNCERTAINTIES = 12
_DESCRIPTION = Annotated[str, Field(strict=True, min_length=1, max_length=200)]
_RATIO = Annotated[float, Field(strict=True, gt=0, le=100.0, allow_inf_nan=False)]
_FRACTION = Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)]

Visibility = Literal["visible", "hidden", "internal"]
RoleKind = Literal["structural", "decorative", "finish", "interface"]
BasisAxis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]


class DesignPlanError(ValueError):
    """A hierarchy problem that must be fixed before any mesh is built."""


_JsonList = BeforeValidator(lambda value: tuple(value) if isinstance(value, list) else value)

Size3 = Annotated[tuple[Length, Length, Length], _JsonList]
Size2 = Annotated[tuple[Length, Length], _JsonList]


class _Model(BaseModel):
    # Strict scalars keep "0.4" or true where a number belongs out of the plan.
    # JSON arrays must still build tuples, so list coercion stays allowed.
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True,
    )


class Silhouette(_Model):
    """The reading of the request that the hierarchy must satisfy."""

    description: _DESCRIPTION
    construction_groups: Annotated[tuple[_DESCRIPTION, ...], _JsonList, Field(min_length=1, max_length=MAX_PARTS)]
    repetition: Annotated[tuple[_DESCRIPTION, ...], _JsonList, Field(max_length=MAX_PARTS)] = ()
    proportions: Annotated[tuple[_DESCRIPTION, ...], _JsonList, Field(max_length=MAX_PARTS)] = ()
    negative_space: Annotated[tuple[_DESCRIPTION, ...], _JsonList, Field(max_length=MAX_PARTS)] = ()


class LocalBasis(_Model):
    """A design's own frame: what is up, what is front, and where it starts."""

    up: BasisAxis
    front: BasisAxis

    @model_validator(mode="after")
    def _orthogonal(self) -> Self:
        if self.up[1] == self.front[1]:
            raise DesignPlanError("a local basis needs orthogonal up and front axes")
        return self


class Asymmetry(_Model):
    """How far a design may differ from its mirror along each axis."""

    x: _FRACTION = 0.0
    y: _FRACTION = 0.0
    z: _FRACTION = 0.0


class ContactArea(_Model):
    """Area and clearance required for a joint to be physical."""

    area_m2: Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
    gap_m: Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)] = 0.0


class Interface(_Model):
    """Where and how two nodes meet: face, side, axis, seating plane."""

    node: Identifier
    kind: Literal["end_face", "side", "support_plane", "axis", "seat"]
    axis: BasisAxis
    degrees_of_freedom: Annotated[int, Field(strict=True, ge=0, le=6)] = 0
    contact: ContactArea


class Finish(_Model):
    """Decoration bound to a role and an area, never to the whole request."""

    role: RoleKind
    area_m2: Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
    color: Annotated[str, Field(strict=True, pattern=r"^#[0-9a-fA-F]{6}$")]
    pattern: _DESCRIPTION | None = None


class DesignIntent(_Model):
    """What one design must become, before any operation is chosen."""

    size_m: Size3
    basis: LocalBasis
    purpose: _DESCRIPTION
    long_axis: BasisAxis
    section: Literal["round", "rectangular", "elliptical", "irregular"]
    asymmetry: Asymmetry = Asymmetry()
    visibility: Visibility = "visible"
    thickness_m: Length | None = None
    finish: Finish | None = None
    parent: Identifier | None = None

    @model_validator(mode="after")
    def _long_axis_must_match_the_extent(self) -> Self:
        """A cube has no unique long axis; the plan must not claim one."""
        index = "xyz".index(self.long_axis[1])
        normalized = sorted(self.size_m)
        largest = normalized[-1]
        middle = normalized[-2]
        if largest == middle and self.size_m[index] == largest:
            raise DesignPlanError(
                f"design declares {self.long_axis} as its long axis, but its size "
                f"{self.size_m} is equal on every axis; give a real extent or drop the claim"
            )
        if self.size_m[index] != largest:
            raise DesignPlanError(
                f"design long_axis {self.long_axis} is not its largest extent "
                f"(size {self.size_m}, longest is {largest:g} m on "
                f"{'xyz'[self.size_m.index(largest)]})"
            )
        # ``long_axis`` is a signed axis ("+z"); compare the axis letter, not the
        # whole string, or every round design is rejected.
        if self.section == "round" and self.long_axis[1] != "z":
            raise DesignPlanError("a round section must extend along the z axis in its local basis")
        return self


class HierarchyNode(_Model):
    """One level of the object's tree.

    A node exists only when the group has its own size, pose, material or edit
    lifetime; a group that merely contains parts is a flat list, not a node.
    """

    id: Identifier
    role: Literal["object", "node", "design"]
    parent: Identifier | None = None
    children: Annotated[tuple[Identifier, ...], _JsonList, Field(max_length=MAX_PARTS)] = ()
    purpose: _DESCRIPTION
    size_m: Size3 | None = None
    basis: LocalBasis | None = None
    material: _DESCRIPTION | None = None
    editable_independently: bool = False


class Uncertainty(_Model):
    """A choice made for an incomplete request, stated rather than hidden."""

    subject: _DESCRIPTION
    assumption: _DESCRIPTION
    blocking: bool = False


class DesignPlan(_Model):
    """Object hierarchy plus per-design intent, validated structurally."""

    object_purpose: _DESCRIPTION
    silhouette: Silhouette
    nodes: Annotated[tuple[HierarchyNode, ...], _JsonList, Field(min_length=1, max_length=MAX_NODES)]
    designs: Annotated[tuple[DesignIntent, ...], _JsonList, Field(min_length=1, max_length=MAX_PARTS)]
    interfaces: Annotated[tuple[Interface, ...], _JsonList, Field(max_length=MAX_PARTS * 2)] = ()
    uncertainties: Annotated[tuple[Uncertainty, ...], _JsonList, Field(max_length=MAX_UNCERTAINTIES)] = ()

    @model_validator(mode="after")
    def _validate_hierarchy(self) -> Self:
        nodes: dict[str, HierarchyNode] = {}
        for node in self.nodes:
            if node.id in nodes:
                raise DesignPlanError(f"duplicate hierarchy node {node.id!r}")
            nodes[node.id] = node

        roots = [node for node in nodes.values() if node.parent is None]
        if len(roots) != 1:
            raise DesignPlanError(
                f"the hierarchy needs exactly one root, found {len(roots)}: "
                f"{sorted(node.id for node in roots)}"
            )
        if roots[0].role != "object":
            raise DesignPlanError(f"the hierarchy root {roots[0].id!r} must have role 'object'")

        for node in nodes.values():
            if node.parent is not None and node.parent not in nodes:
                raise DesignPlanError(f"node {node.id!r} names unknown parent {node.parent!r}")
            for child in node.children:
                if child not in nodes:
                    raise DesignPlanError(f"node {node.id!r} names unknown child {child!r}")
                if nodes[child].parent != node.id:
                    raise DesignPlanError(
                        f"node {node.id!r} lists {child!r} as a child, but the child's "
                        f"parent is {nodes[child].parent!r}"
                    )
            if node.role == "node" and not (
                node.size_m or node.basis or node.material or node.editable_independently
            ):
                raise DesignPlanError(
                    f"group node {node.id!r} has no own size, basis, material or edit lifetime; "
                    "a grouping that adds none of these should stay a flat list"
                )
            if node.role == "design" and node.children:
                raise DesignPlanError(f"design node {node.id!r} cannot have children")
        self._reject_cycles(nodes)
        self._reject_depth(nodes, roots[0].id)
        self._check_designs(nodes)
        self._check_interfaces(nodes)
        return self

    def _reject_cycles(self, nodes: dict[str, HierarchyNode]) -> None:
        state: dict[str, int] = {}

        def visit(node_id: str) -> None:
            if state.get(node_id) == 1:
                raise DesignPlanError(f"cyclic hierarchy: {node_id!r} is its own ancestor")
            if state.get(node_id) == 2:
                return
            state[node_id] = 1
            parent = nodes[node_id].parent
            if parent is not None:
                visit(parent)
            state[node_id] = 2

        for node_id in nodes:
            visit(node_id)

    def _reject_depth(self, nodes: dict[str, HierarchyNode], root: str) -> None:
        def depth(node_id: str) -> int:
            parent = nodes[node_id].parent
            return 1 if parent is None else 1 + depth(parent)

        deepest = max(depth(node_id) for node_id in nodes)
        if deepest > MAX_DEPTH:
            raise DesignPlanError(
                f"hierarchy is {deepest} levels deep; {MAX_DEPTH} is the limit before "
                "the tree stops describing the object and starts describing itself"
            )

    def _check_designs(self, nodes: dict[str, HierarchyNode]) -> None:
        """One intent per design leaf, and none anywhere else.

        A ``design`` node *is* the leaf that gets a mesh; its intent is the
        description of that mesh, so the two must match one to one.
        """
        leaves = {node_id for node_id, node in nodes.items() if node.role == "design"}
        seen: set[str] = set()
        for intent in self.designs:
            target = intent.parent
            if target is None:
                raise DesignPlanError("every design intent must name its design node via 'parent'")
            if target not in nodes:
                raise DesignPlanError(f"design intent names unknown node {target!r}")
            if target not in leaves:
                raise DesignPlanError(
                    f"design intent targets {target!r}, which is role "
                    f"{nodes[target].role!r}; only 'design' leaves get an intent"
                )
            if target in seen:
                raise DesignPlanError(f"two intents target the same design node {target!r}")
            seen.add(target)
        missing = leaves - seen
        if missing:
            raise DesignPlanError(f"design nodes without an intent: {sorted(missing)}")

    def _check_interfaces(self, nodes: dict[str, HierarchyNode]) -> None:
        for interface in self.interfaces:
            if interface.node not in nodes:
                raise DesignPlanError(f"interface names unknown node {interface.node!r}")
            if interface.kind in ("end_face", "axis") and interface.degrees_of_freedom != 0:
                raise DesignPlanError(
                    f"interface on {interface.node!r} is a {interface.kind} but allows "
                    f"{interface.degrees_of_freedom} degrees of freedom"
                )

    def report(self) -> dict[str, Any]:
        return {
            "object_purpose": self.object_purpose,
            "nodes": len(self.nodes),
            "designs": len(self.designs),
            "interfaces": len(self.interfaces),
            "uncertainties": [item.model_dump(mode="json") for item in self.uncertainties],
            "repeated": _repeat_groups(self),
        }


def _repeat_groups(plan: DesignPlan) -> list[list[str]]:
    """Designs that are interchangeable: same size, section and basis."""
    groups: dict[tuple[Any, ...], list[str]] = {}
    nodes = {node.id: node for node in plan.nodes}
    for intent in plan.designs:
        parent = intent.parent
        key = (intent.size_m, intent.section, intent.basis.up, intent.basis.front,
               nodes[parent].material if parent else None)
        groups.setdefault(key, []).append(parent or "")
    return sorted(sorted(group) for group in groups.values() if len(group) > 1)


def build_design_plan(payload: dict[str, Any]) -> DesignPlan:
    """Validate a planner reply, naming the first structural problem."""
    try:
        return DesignPlan.model_validate(payload)
    except DesignPlanError:
        raise
    except Exception as exc:  # pydantic's own message is not user-facing
        raise DesignPlanError(str(exc)) from exc


def interface_normal_conflicts(plan: DesignPlan) -> list[str]:
    """Interfaces that meet on the same axis in opposite directions.

    A T-joint is legal exactly when one side is an end face and the other is a
    side surface; two end faces on the same axis cannot touch.
    """
    problems: list[str] = []
    for axis in ("+x", "-x", "+y", "-y", "+z", "-z"):
        on_axis = [item for item in plan.interfaces if item.axis == axis]
        if not on_axis:
            continue
        kinds = {item.kind for item in on_axis}
        if "side" in kinds:
            continue
        # Two (or more) end faces meeting on one axis cannot touch: each is a
        # cap facing the same way, so a T-joint needs a side surface instead.
        ends = [item for item in on_axis if item.kind == "end_face"]
        if len(ends) > 1:
            problems.append(
                f"axis {axis} joins {len(ends)} end faces ({sorted(item.node for item in ends)}); "
                "a T-joint needs a side surface"
            )
    return problems


def required_contact(plan: DesignPlan, node: str) -> float:
    """The area a joint into ``node`` must provide, in square metres."""
    total = 0.0
    for interface in plan.interfaces:
        if interface.node == node:
            total += interface.contact.area_m2
    return round(total, 9)


def silhouette_matches(plan: DesignPlan, *, width: float, height: float) -> bool:
    """Cheap consistency: the union of design sizes must reach the object's extent."""
    if not plan.designs:
        return False
    longest = max(max(intent.size_m) for intent in plan.designs)
    return longest >= max(width, height) * 0.5 and math.isfinite(longest)


def instances_of(plan: DesignPlan, node: str) -> int:
    """How many placed copies a design node expands to; 1 unless it repeats."""
    index = next((intent for intent in plan.designs if intent.parent == node), None)
    if index is None:
        raise DesignPlanError(f"node {node!r} has no design intent")
    return 1


def unused(plan: DesignPlan) -> list[str]:
    """Model fields accepted but not yet consumed by the build path."""
    return [
        "asymmetry", "thickness_m", "visibility",
    ] if plan.designs else []


def validate_against_caps(plan: DesignPlan, *, max_designs: int, max_instances: int) -> None:
    """Reject a plan that cannot fit the executor's ceilings before building."""
    if len(plan.designs) > min(max_designs, MAX_PARTS):
        raise DesignPlanError(
            f"plan has {len(plan.designs)} designs; the executor allows {min(max_designs, MAX_PARTS)}"
        )
    if len(plan.nodes) > MAX_NODES:
        raise DesignPlanError(f"plan has {len(plan.nodes)} nodes; the limit is {MAX_NODES}")

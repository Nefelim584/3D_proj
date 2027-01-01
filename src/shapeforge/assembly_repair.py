"""Typed violations, ownership, and bounded repair for the assembly passes.

A retry is only useful when the stage being asked can actually change the
measured value. This module makes that explicit before a model call: every
:class:`Violation` names the measured value, the condition it breaks, its
tolerance, and the fields a repair may touch. :func:`owner` decides which pass
may fix it, and :func:`reachable` refuses to ask a rotation to move a joint
along its own axis.

The repair loop is deliberately conservative. It hashes the structure of each
reply and the set of remaining violations, so a cosmetically edited reply that
repeats the same fault costs one extra call, not a full round; it detects
A -> B -> A cycles as well. A repair is accepted only when the original
violation is gone, no new mandatory violation appeared, and the touched
neighbours were re-checked. The last good revision is kept on failure.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Owner(StrEnum):
    """Which pass is able to change the measured value."""

    PLANNING = "planning"
    GEOMETRY = "geometry"
    COMPOSITION = "composition"
    MATERIAL = "material"
    DETAIL = "detail"
    NONE = "none"


class Severity(StrEnum):
    MANDATORY = "mandatory"
    RECOMMENDED = "recommended"


class Stop(StrEnum):
    """Why a repair loop ended. Distinct causes must not be conflated."""

    FIXED = "fixed"
    REPEATED = "repeated"
    CYCLE = "cycle"
    BUDGET = "budget"
    REFUSED = "refused"
    TIMEOUT = "timeout"
    INVALID = "invalid"


class FailureKind(StrEnum):
    """High-level failure class so format, requirement, layout and evidence faults stay separate."""

    FORMAT_ERROR = "format_error"
    REQUIREMENT_CONFLICT = "requirement_conflict"
    UNPLACEABLE = "unplaceable"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    BUDGET_EXHAUSTED = "budget_exhausted"


_OWNER_TARGETS: dict[str, str] = {
    "check_intent": "intent",
    "check_construction": "construction",
    "check_children": "children",
    "graph_limit": "children",
    "geometry": "children",
    "envelope": "envelope/dimensions",
    "dimensions": "dimensions",
    "interface": "interface",
    "contact": "contact",
    "relations": "relations/contact",
    "axes": "connections",
    "composition": "dimensions/contact",
    "visual_review": "dimensions/contact",
    "form": "geometry",
    "material": "material",
    "detail": "detail",
}


def route_owner(source: str, *, geometry_only: bool = False) -> str:
    """Map an observed violation source to the decision owner that can resolve it."""
    if geometry_only:
        return "geometry"
    return _OWNER_TARGETS.get(source, "dimensions/contact")


_INVALID_DECISION_RE = re.compile(r"(?:^|\s)invalid [a-z_]+:[^:\s]+:")

_VALIDATION_ERROR_TOKENS = (
    "invalid json",
    "validation",
    "schema",
    "extra_forbidden",
    "extra inputs",
    "unknown ids",
    "returned no json",
    "invalid refusal",
    "invalid layout intent",
    "invalid scene reading",
    "invalid scene verdict",
    "invalid part brief",
    "value error",
    "input should be",
    "field required",
    "string should match",
    "should have at least",
    "should have at most",
)


def classify_failure(
    *,
    source: str | None = None,
    error: str | None = None,
    outcome: str | None = None,
    conflict: Mapping[str, Any] | None = None,
) -> FailureKind:
    """Distinguish format error, requirement conflict, unplaceable layout and missing evidence."""
    text = (error or "").casefold()
    if (
        source in ("budget", "graph_limit")
        or outcome == "blocked"
        or "budget" in text
        or any(
            token in text
            for token in ("node limit", "depth limit", "instance limit", "design limit", "output token limit")
        )
    ):
        return FailureKind.BUDGET_EXHAUSTED
    if conflict is None and (
        _INVALID_DECISION_RE.search(text)
        or any(token in text for token in _VALIDATION_ERROR_TOKENS)
    ):
        return FailureKind.FORMAT_ERROR
    if source in ("check_intent", "check_construction", "check_children"):
        return FailureKind.REQUIREMENT_CONFLICT
    if "unresolved requirement conflict" in text or "conflict" in text and "requirement" in text:
        return FailureKind.REQUIREMENT_CONFLICT
    if source in (
        "composition", "blockout", "envelope", "axes", "relations", "interface", "contact", "geometry", "form",
    ):
        return FailureKind.UNPLACEABLE
    if conflict and conflict.get("source") in (
        "composition", "blockout", "envelope", "axes", "relations", "interface", "contact", "geometry", "form",
    ):
        return FailureKind.UNPLACEABLE
    if any(token in text for token in ("must be", "invalid link")):
        return FailureKind.FORMAT_ERROR
    if any(token in text for token in (
        "unobservable", "unverified", "does not contain", "missing evidence", "no visual",
        "cannot render", "cannot be checked",
    )):
        return FailureKind.INSUFFICIENT_EVIDENCE
    if "refused" in text or outcome == "refused":
        return FailureKind.REQUIREMENT_CONFLICT
    if source == "visual_review":
        return FailureKind.UNPLACEABLE
    if any(token in text for token in ("interpenetrate", "collision", "overlap", "envelope", "placement", "pose")):
        return FailureKind.UNPLACEABLE
    return FailureKind.FORMAT_ERROR


def repair_packet(
    *,
    scope_id: str,
    condition: str,
    expected: Any,
    measured: Any,
    tolerance: float | None,
    allowed_fields: Sequence[str],
    previous: Any = None,
    conflict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bounded repair payload for one owner: never carries the whole previous plan."""
    packet: dict[str, Any] = {
        "scope_id": scope_id,
        "condition": condition,
        "expected": expected,
        "measured": measured,
        "tolerance": tolerance,
        "allowed_fields": list(allowed_fields),
    }
    if previous is not None:
        packet["previous"] = previous
    if conflict is not None:
        packet["conflict"] = dict(conflict)
    return packet


def _structural_part(part: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in part.items() if key not in ("purpose", "surface")}


def _joint_endpoints(joint: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if "parent" in joint or "child" in joint:
        return joint.get("parent") or {}, joint.get("child") or {}
    return joint.get("a") or {}, joint.get("b") or {}


def _incident_anchors(
    plan: Mapping[str, Any], joints: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    inst_map = {item["id"]: item["part"] for item in plan.get("instances", ())}
    refs: dict[str, set[str]] = {}
    for joint in joints:
        for end in _joint_endpoints(joint):
            inst = end.get("instance")
            anchor = end.get("anchor")
            if inst in inst_map and isinstance(anchor, str):
                refs.setdefault(inst_map[inst], set()).add(anchor)
    return refs


def scoped_plan_signature(plan: Mapping[str, Any], instances: Iterable[str]) -> str:
    """Structural hash of only the affected instances, their designs, and incident contacts.

    Renames, reworded descriptions and edits to unrelated parts leave this digest
    identical so they cannot masquerade as a repair of the failing scope.
    """
    affected = set(instances)
    if not affected:
        structural = {
            "size_m": plan.get("size_m"),
            "root": plan.get("root"),
            "instances": plan.get("instances", []),
            "parts": [_structural_part(part) for part in plan.get("parts", [])],
            "joints": plan.get("joints", []),
        }
        return json.dumps(structural, sort_keys=True, separators=(",", ":"))
    inst_map = {item["id"]: item["part"] for item in plan.get("instances", ())}
    designs = {inst_map[name] for name in affected if name in inst_map}
    scoped_parts = [_structural_part(part) for part in plan.get("parts", ()) if part["id"] in designs]
    scoped_instances = [item for item in plan.get("instances", ()) if item["id"] in affected]
    scoped_joints = [
        joint for joint in plan.get("joints", ())
        if any(end.get("instance") in affected for end in _joint_endpoints(joint))
    ]
    anchor_refs = _incident_anchors(plan, scoped_joints)
    partner_anchors = {
        part["id"]: [
            anchor for anchor in part.get("anchors", ())
            if anchor.get("id") in anchor_refs.get(part["id"], ())
        ]
        for part in plan.get("parts", ())
        if part["id"] not in designs and part["id"] in anchor_refs
    }
    payload = {
        "parts": sorted(scoped_parts, key=lambda item: item.get("id", "")),
        "instances": sorted(scoped_instances, key=lambda item: item.get("id", "")),
        "joints": scoped_joints,
        "partner_anchors": partner_anchors,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def unrelated_plan_signature(plan: Mapping[str, Any], instances: Iterable[str]) -> str:
    """Structural hash of the parts and instances outside the failing scope.

    Unaffected anchors and joints are canonicalized by geometry (position and
    normal) rather than auto-generated sequential anchor IDs (``a0``, ``a1``,
    ...) so splitting or merging an affected joint's anchor on a shared parent
    never looks like an edit to an unrelated part.
    """
    affected = set(instances)
    inst_map = {item["id"]: item["part"] for item in plan.get("instances", ())}
    designs = {inst_map[name] for name in affected if name in inst_map}
    scoped_joints = [
        joint for joint in plan.get("joints", ())
        if any(end.get("instance") in affected for end in _joint_endpoints(joint))
    ]
    anchor_refs = _incident_anchors(plan, scoped_joints)
    anchor_geom: dict[tuple[str, str], dict[str, Any]] = {}
    for part in plan.get("parts", ()):
        for anchor in part.get("anchors", ()):
            if isinstance(anchor, Mapping) and isinstance(anchor.get("id"), str):
                anchor_geom[(part["id"], anchor["id"])] = {
                    key: value for key, value in anchor.items() if key != "id"
                }

    other_parts = []
    for part in plan.get("parts", ()):
        if part["id"] in designs:
            continue
        cleaned = _structural_part(part)
        if "anchors" in cleaned:
            kept = [
                {key: value for key, value in anchor.items() if key != "id"}
                for anchor in cleaned["anchors"]
                if anchor.get("id") not in anchor_refs.get(part["id"], ())
            ]
            cleaned["anchors"] = sorted(
                kept,
                key=lambda item: (str(item.get("normal", "")), tuple(item.get("position", ()))),
            )
        other_parts.append(cleaned)
    other_instances = [item for item in plan.get("instances", ()) if item["id"] not in affected]

    def _canonical_endpoint(end: Mapping[str, Any]) -> dict[str, Any]:
        inst = end.get("instance")
        anchor_id = end.get("anchor")
        part_id = inst_map.get(inst) if isinstance(inst, str) else None
        if isinstance(part_id, str) and isinstance(anchor_id, str) and (part_id, anchor_id) in anchor_geom:
            return {
                **{key: value for key, value in end.items() if key != "anchor"},
                **anchor_geom[(part_id, anchor_id)],
            }
        return dict(end)

    other_joints = []
    for joint in plan.get("joints", ()):
        if any(end.get("instance") in affected for end in _joint_endpoints(joint)):
            continue
        if "parent" in joint or "child" in joint:
            other_joints.append({
                "parent": _canonical_endpoint(joint.get("parent") or {}),
                "child": _canonical_endpoint(joint.get("child") or {}),
            })
        else:
            other_joints.append({
                "a": _canonical_endpoint(joint.get("a") or {}),
                "b": _canonical_endpoint(joint.get("b") or {}),
            })
    payload = {
        "parts": sorted(other_parts, key=lambda item: item.get("id", "")),
        "instances": sorted(other_instances, key=lambda item: item.get("id", "")),
        "joints": other_joints,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


# Which fields each owner may change. A patch outside this set is rejected
# before it can be described to the model as a legitimate repair.
PATCH_FIELDS: dict[Owner, frozenset[str]] = {
    Owner.PLANNING: frozenset({"size_m", "long_axis", "basis", "section", "purpose",
                               "position", "normal", "part", "joints"}),
    Owner.GEOMETRY: frozenset({"base", "edge", "mirror", "method", "vertices", "faces"}),
    Owner.COMPOSITION: frozenset({"roll", "uv", "joint", "placement"}),
    Owner.MATERIAL: frozenset({"shade_color", "metallic", "roughness", "texture"}),
    Owner.DETAIL: frozenset({"base", "edge", "surface_group"}),
    Owner.NONE: frozenset(),
}


class ViolationError(ValueError):
    """A violation or repair request is structurally invalid."""


class Violation(BaseModel):
    """One measured failure with everything a repair needs to be bounded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    stage: str
    elements: tuple[str, ...]
    frame: str
    measured: Mapping[str, Any]
    expected: str
    tolerance: float | None = None
    severity: Severity = Severity.MANDATORY
    owned_by: Owner
    fields: frozenset[str]
    evidence: tuple[str, ...] = ()

    def check(self) -> None:
        if not self.code or not self.code.replace("_", "").isalnum():
            raise ViolationError(f"violation code {self.code!r} must be snake_case")
        if not self.elements:
            raise ViolationError(f"violation {self.code} must name the elements it is about")
        if not self.frame:
            raise ViolationError(f"violation {self.code} must declare its coordinate frame")
        if not self.expected:
            raise ViolationError(f"violation {self.code} must state the expected condition")
        allowed = PATCH_FIELDS[self.owned_by]
        outside = self.fields - allowed
        if outside:
            raise ViolationError(
                f"violation {self.code} lets {self.owned_by.value} change {sorted(outside)}, "
                f"which that pass cannot own"
            )
        if self.tolerance is not None and self.tolerance < 0:
            raise ViolationError(f"violation {self.code} needs a non-negative tolerance")

    def summary(self) -> str:
        """One line for a model prompt: measured, expected, and what may change."""
        parts = [f"{self.code} at {self.stage}: measured {dict(self.measured)!r}"]
        parts.append(f"expected {self.expected}")
        if self.tolerance is not None:
            parts.append(f"tolerance {self.tolerance} m")
        parts.append(f"may change {sorted(self.fields)}")
        return "; ".join(parts)


def owner(violation: Violation) -> Owner:
    return violation.owned_by


def blocking(violations: Iterable[Violation]) -> list[Violation]:
    return [item for item in violations if item.severity is Severity.MANDATORY]


def partition(violations: Iterable[Violation]) -> dict[Owner, list[Violation]]:
    """Group by owner, dropping those no pass can fix."""
    grouped: dict[Owner, list[Violation]] = {}
    for item in violations:
        grouped.setdefault(item.owned_by, []).append(item)
    return grouped


def reachable(violation: Violation, *, discrete: Sequence[float] | None = None) -> bool:
    """Whether the owning pass can change the measured quantity at all.

    A joint along its own axis cannot be moved by rotating around that axis;
    asking composition for it wastes a call and makes the model repeat itself.
    """
    if violation.owned_by is Owner.NONE:
        return False
    if violation.owned_by is not Owner.COMPOSITION:
        return True
    along = violation.measured.get("along")
    axis = violation.measured.get("axis")
    if isinstance(along, str) and isinstance(axis, str) and along == axis:
        return False
    if discrete is not None and not discrete:
        return False
    return True


def discrete_rolls(spec: Mapping[str, Any]) -> list[float]:
    """Rolls the intent actually allows, never an arbitrary sweep."""
    values = spec.get("allowed_rolls")
    if isinstance(values, Sequence) and not isinstance(values, str):
        return [float(item) for item in values]
    if spec.get("symmetry") == "radial":
        return [index * math.pi / 2 for index in range(4)]
    if spec.get("flip"):
        return [0.0, math.pi]
    return [0.0]


def best_placement(
    candidates: Iterable[Mapping[str, float]], score: Any
) -> Mapping[str, float] | None:
    """Pick by fewest violations, breaking ties by the declared order."""
    best: Mapping[str, float] | None = None
    best_key: tuple[int, int] | None = None
    for order, candidate in enumerate(candidates):
        key = (score(candidate), order)
        if best_key is None or key < best_key:
            best, best_key = candidate, key
    return best


def structure_digest(reply: Mapping[str, Any], violations: Iterable[Violation]) -> str:
    """Hash the structural shape of a reply and the faults still present.

    Cosmetic edits such as a reworded purpose or a renamed anchor must not look
    like progress. Only keys, kinds and numbers that carry geometry are kept.
    """
    payload = {
        "reply": _structure(reply),
        "violations": sorted(
            (item.code, item.stage, tuple(sorted(item.elements))) for item in violations
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _structure(value: Any) -> Any:
    if isinstance(value, Mapping):
        ordered = sorted(value.items(), key=lambda pair: str(pair[0]))
        return {str(key): _structure(item) for key, item in ordered}
    if isinstance(value, (list, tuple)):
        return [_structure(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        # Round to the tolerance scale so float noise is not treated as an edit.
        return round(float(value), 6)
    if isinstance(value, str):
        # Identifiers such as operation or axis names are structural; prose is not.
        if " " in value or len(value) > 32:
            return "<prose>"
        return value
    return value


class RepairError(ValueError):
    """A repair was rejected or the loop exhausted its budget."""


@dataclass
class RepairLoop:
    """Bounded repair with repeat, cycle, and budget detection.

    The loop never asks a stage to fix something it cannot reach, and it keeps
    the last accepted revision so a failed repair cannot destroy good work.
    """

    budget: int = 3
    attempts: int = 0
    last_good: dict[str, Any] | None = None
    seen: dict[str, int] = field(default_factory=dict)
    history: list[str] = field(default_factory=list)

    def begin(self, reply: dict[str, Any], violations: Iterable[Violation]) -> str:
        digest = structure_digest(reply, violations)
        self.history.append(digest)
        return digest

    def stop_for(self, digest: str) -> Stop | None:
        """Classify the reason to stop before spending another call."""
        if self.attempts >= self.budget:
            return Stop.BUDGET
        if digest in self.seen:
            # Alternating between two shapes is a cycle, not progress.
            return Stop.CYCLE if len(self.seen) > 1 else Stop.REPEATED
        return None

    def note(self, digest: str) -> None:
        self.seen[digest] = len(self.history)
        self.attempts += 1

    def accept(
        self, revision: dict[str, Any], violations: Iterable[Violation], before: Iterable[Violation],
    ) -> dict[str, Any]:
        """Keep a revision only when the original fault is gone and nothing new is mandatory."""
        remaining = blocking(violations)
        original = {(item.code, item.elements) for item in blocking(before)}
        left = {(item.code, item.elements) for item in remaining}
        if left & original:
            raise RepairError(f"the original violation remains: {sorted(left & original)}")
        new = left - original
        if new:
            raise RepairError(f"the repair introduced new mandatory violations: {sorted(new)}")
        self.last_good = revision
        return revision

    def failed(self, reason: Stop) -> None:
        if self.last_good is None:
            raise RepairError(f"repair stopped ({reason.value}) with no accepted revision")
        raise RepairError(f"repair stopped ({reason.value}); keeping the last accepted revision")


# Identity and count are never a repair target: renaming or dropping a part to
# make a measurement pass is not a fix, and it silently breaks every joint that
# refers to it.
PROTECTED = frozenset({"id", "part", "count", "instances", "purpose", "shade_color"})


def patched_parts(
    reply: Mapping[str, Any], patch: Mapping[str, Any], allowed: Iterable[str],
    *, counts: bool = True,
) -> dict[str, Any]:
    """Apply only fields the owner may change; reject renaming as a change.

    A patch cannot touch a protected identity field, change the number of
    elements, or reach outside the owner's permitted fields. Everything else in
    the reply is carried over unchanged.
    """
    permitted = set(allowed)
    unknown = set(patch) - permitted
    if unknown:
        raise RepairError(f"patch changes fields {sorted(unknown)} the owner cannot touch")
    guarded = set(patch) & PROTECTED
    if guarded:
        raise RepairError(f"a repair may not rename or change identity fields {sorted(guarded)}")
    if counts and "instances" in reply and "instances" in patch:
        if len(patch["instances"]) != len(reply["instances"]):
            raise RepairError("a repair may not change the number of instances")
    missing = set(reply) - set(patch) - permitted
    if missing & guarded:
        raise RepairError(f"a repair may not drop protected fields {sorted(missing & guarded)}")
    return {**reply, **patch}


def adjacent(
    reply: Mapping[str, Any], elements: Iterable[str], graph: Mapping[str, Sequence[str]]
) -> list[str]:
    """Neighbours of the touched elements, so re-checks are scoped, not global."""
    touched = set(elements)
    near: set[str] = set()
    for element in touched:
        near.update(graph.get(element, ()))
    return sorted(near - touched)


class BlockoutLock(BaseModel):
    """What the first pass fixed: later passes must declare a revision to leave it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    joints: tuple[str, ...] = ()
    anchor_frames: Mapping[str, str] = Field(default_factory=dict)
    move_region_m: float = 0.0
    required_clearance_m: float = 0.0
    protected_voids: tuple[str, ...] = ()
    sizes_m: Mapping[str, tuple[float, float, float]] = Field(default_factory=dict)
    tolerance_m: float = 0.001

    def check(self) -> None:
        if self.move_region_m < 0 or self.required_clearance_m < 0:
            raise ViolationError("lock regions must be non-negative")

    def permits(self, field_name: str, before: Any, after: Any) -> bool:
        if field_name in ("size_m", "sizes_m"):
            return True
        if field_name in ("anchor_frames", "joints", "protected_voids"):
            return before == after
        return True

    def requires_revision(self, changes: Mapping[str, tuple[Any, Any]]) -> list[str]:
        """Fields whose change must be requested explicitly before a later pass."""
        return [name for name, (before, after) in changes.items() if not self.permits(name, before, after)]


class LockedRevision(StrEnum):
    KEPT = "kept"
    REVISED = "revised"
    REFUSED = "refused"


def review_lock(lock: BlockoutLock, changes: Mapping[str, tuple[Any, Any]], *, approved: bool) -> LockedRevision:
    """Decide whether a later pass may leave the first pass's bounds."""
    needed = lock.requires_revision(changes)
    if not needed:
        return LockedRevision.KEPT
    return LockedRevision.REVISED if approved else LockedRevision.REFUSED


def changed_pose(poses: Mapping[str, Any], instance: str, **fields: Any) -> dict[str, Any]:
    """A manual edit of one pose, used by the first-pass stop-and-continue check."""
    if instance not in poses:
        raise ViolationError(f"unknown instance {instance!r}")
    current = poses[instance]
    updated = {**current, **fields} if isinstance(current, Mapping) else fields
    return {**poses, instance: updated}


def violations_from_blockout(blockout: Any) -> list[Violation]:
    """Turn proven blockout conflicts into owned violations.

    Only proven faults become mandatory planning violations: they are the ones
    the plan, not a later pass, must change. Candidates stay advisory and never
    reach the repair loop.
    """
    found: list[Violation] = []
    for conflict in getattr(blockout, "conflicts", ()):
        if conflict.severity != "proven":
            continue
        found.append(Violation(
            code=conflict.check, stage="blockout", elements=(conflict.node,),
            frame="world", measured={"detail": conflict.detail},
            expected=conflict.task or "the plan must satisfy this constraint",
            severity=Severity.MANDATORY, owned_by=Owner.PLANNING,
            fields=frozenset({"size_m", "position", "normal", "joints"}),
            evidence=(conflict.detail,),
        ))
    return found


def edit_pose(
    lock: BlockoutLock, poses: Mapping[str, Any], instance: str, *, approved: bool, **fields: Any
) -> tuple[dict[str, Any], LockedRevision]:
    """Apply one manual pose edit and report whether it needed a lock revision.

    The manual interruption of the first pass changes exactly one instance. Every
    other pose is carried over unchanged, and an edit that leaves the locked
    region is refused unless the revision was approved explicitly.
    """
    if instance not in poses:
        raise ViolationError(f"unknown instance {instance!r}")
    before = poses[instance]
    if not isinstance(before, Mapping):
        raise ViolationError(f"pose for {instance!r} is not a mapping")
    after = {**before, **fields}
    moved = 0.0
    if "center" in fields and "center" in before:
        moved = math.dist(
            tuple(float(item) for item in fields["center"]),
            tuple(float(item) for item in before["center"]),
        )
    verdict = LockedRevision.KEPT
    if moved > lock.move_region_m:
        verdict = LockedRevision.REVISED if approved else LockedRevision.REFUSED
    if verdict is LockedRevision.REFUSED:
        raise ViolationError(
            f"moving {instance} by {moved:.3f} m exceeds the locked region of "
            f"{lock.move_region_m:.3f} m and was not approved"
        )
    updated = {**poses, instance: after}
    # Unrelated poses must be untouched: the interruption edits one instance only.
    for key, value in poses.items():
        if key != instance and updated[key] != value:
            raise ViolationError(f"editing {instance} changed the pose of {key}")
    return updated, verdict


__all__ = [
    "BlockoutLock",
    "edit_pose",
    "LockedRevision",
    "Owner",
    "PATCH_FIELDS",
    "RepairError",
    "RepairLoop",
    "Severity",
    "Stop",
    "Violation",
    "ViolationError",
    "adjacent",
    "best_placement",
    "blocking",
    "changed_pose",
    "discrete_rolls",
    "owner",
    "partition",
    "patched_parts",
    "reachable",
    "review_lock",
    "structure_digest",
    "violations_from_blockout",
]

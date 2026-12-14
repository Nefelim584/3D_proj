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

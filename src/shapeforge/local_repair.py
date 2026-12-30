"""F28: Cross-pass local repair loop with typed patches, subgraph invalidation, and unified user edits.

Closes the repair loop across all six assembly stages (``blockout``, ``primary``,
``secondary``, ``micro``, ``bake``, ``export``) so a localized defect or user edit
is fixed without rebuilding unaffected branches, breaking already-accepted
properties, or silently inheriting stale acceptance status.

Core invariants:

* **Typed, revision-bound patches** (:class:`RepairPatch`): every patch binds to
  ``base_revision_hash``, names its violation source, target, allowed parameters
  and operations, protected properties, expected change, and estimated cost. Any
  patch targeting a stale base revision is rejected (:class:`StaleBaseRevisionError`).
* **Deterministic root-cause routing** (:func:`route_root_cause`):
  composition & proportions -> ``blockout``; profile & openings -> ``primary``;
  seams, bevels & cavities -> ``secondary``; color, pattern & grain scale ->
  ``micro``; bake artifacts -> ``bake``; missing export maps -> ``export``.
* **Deterministic-first repair** (:func:`plan_repair_strategy`): try deterministic
  parameter/discrete adjustments within allowed bounds before escalating to a
  model call; request new design intent only when a substantive form or material
  choice exists (never for bake/export mechanical faults).
* **Real affected-subgraph propagation** (:func:`compute_affected_subgraph`):
  traces operations, selectors, contacts, baked maps, and review cameras.
  Editing a shared design lists all affected copies; isolating one copy
  explicitly forks it from the shared source (:func:`fork_instance_design`).
* **Isolated revision & tiered verification**: patches execute on an isolated
  copy of the scene and run cheap local checks -> neighbor/contact checks ->
  expensive renders and maps, short-circuiting immediately on mandatory failure.
* **Non-compensatory candidate comparison** (:func:`compare_candidates`):
  candidates must be judged on identical check and view sets; a mandatory
  requirement failure or regression can never be compensated by an aesthetic
  score; preference-only changes require a minimum noticeable improvement delta.
* **Bounded loop, attempt log, and status non-transfer** (:class:`LocalRepairEngine`):
  caps competing candidates, per-defect repeats, total attempts, cost, and time;
  stops on structural/measurement stagnation or cycles; preserves the last valid
  intermediate result and unresolved requirements separately on budget exhaustion
  without ever transferring an old ``accepted`` status to a failed attempt.
* **Single contract for user edits**: ``preserve_shape``, ``change_finish_only``,
  ``add_region_detail``, and ``rollback`` all compile into :class:`RepairPatch`
  and run through the exact same :meth:`LocalRepairEngine.apply_patch` pipeline.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from .assembly_cache import invalidates as cache_invalidates
from .assembly_publication import PublicationStatus
from .assembly_repair import (
    PROTECTED as IDENTITY_PROTECTED_FIELDS,
)
from .assembly_repair import (
    BlockoutLock,
    Owner,
    Severity,
    Violation,
    discrete_rolls,
    reachable,
    repair_packet,
)
from .visual_critic import (
    RepairStage,
    VerificationMethod,
    VerificationResult,
)

__all__ = [
    "ALL_STAGES",
    "FINISH_ALLOWED_OPERATIONS",
    "FINISH_PARAMETER_NAMES",
    "SHAPE_PROTECTED_FIELDS",
    "STAGE_ORDER",
    "AffectedSubgraph",
    "AttemptLogEntry",
    "CandidateComparison",
    "CandidateEvaluation",
    "IncomparableCandidateError",
    "LocalRepairEngine",
    "LocalRepairError",
    "LoopStopReason",
    "PatchCost",
    "PatchExecutionOutcome",
    "PatchScopeViolationError",
    "ProtectedProperty",
    "RepairBudget",
    "RepairPatch",
    "RepairRevision",
    "RepairSessionOutcome",
    "RepairStrategyDecision",
    "RepairTarget",
    "RevisionStore",
    "RollbackReason",
    "RootCauseRoute",
    "StageExecutors",
    "StaleBaseRevisionError",
    "TierExecutionRecord",
    "TieredVerifiers",
    "UserEditKind",
    "VerificationTier",
    "build_add_region_detail_patch",
    "build_change_finish_only_patch",
    "build_preserve_shape_patch",
    "build_rollback_patch",
    "build_user_edit_patch",
    "compare_candidates",
    "compute_affected_subgraph",
    "compute_revision_hash",
    "compute_stage_digests",
    "create_initial_revision",
    "derive_revision_publication_status",
    "fork_instance_design",
    "measurement_signature",
    "plan_repair_strategy",
    "route_root_cause",
    "shape_digest",
    "structural_scene_signature",
    "to_publication_local_repair_block",
    "validate_patch_against_base",
]

# ---------------------------------------------------------------------------
# Constants & Errors
# ---------------------------------------------------------------------------

ALL_STAGES: tuple[RepairStage, ...] = (
    "blockout",
    "primary",
    "secondary",
    "micro",
    "bake",
    "export",
)

STAGE_ORDER: dict[RepairStage, int] = {stage: idx for idx, stage in enumerate(ALL_STAGES)}

SHAPE_PROTECTED_FIELDS: frozenset[str] = frozenset({
    "plan",
    "size_m",
    "proportions",
    "joints",
    "contacts",
    "placement",
    "pose",
    "location",
    "rotation",
    "geometry",
    "profile",
    "openings",
    "holes",
    "vertices_m",
    "faces",
    "silhouette",
    "operations",
    "details",
    "bevels",
    "seams",
    "cavities",
    "wall_thickness_m",
})

FINISH_PARAMETER_NAMES: frozenset[str] = frozenset({
    "color",
    "base_color",
    "shade_color",
    "albedo",
    "tint",
    "pattern",
    "pattern_id",
    "pattern_scale",
    "pattern_rotation",
    "grain_scale",
    "grain_direction",
    "roughness",
    "metallic",
    "finish",
    "surface_finish",
    "texture_set",
    "coatings",
    "micro_relief",
    "micro_amplitude_m",
    "micro_wavelength_m",
})

FINISH_ALLOWED_OPERATIONS: tuple[str, ...] = (
    "set_color",
    "set_grain_scale",
    "set_pattern",
    "set_roughness",
    "set_metallic",
    "swap_texture_set",
    "update_coating",
    "adjust_micro_relief",
)

UserEditKind = Literal[
    "preserve_shape",
    "change_finish_only",
    "add_region_detail",
    "rollback",
]
PatchStrategy = Literal["deterministic", "llm_design", "user_direct", "rollback"]
RevisionOrigin = Literal["initial", "repair", "user_edit", "rollback"]
ProtectedKind = Literal[
    "identity",
    "shape",
    "opening",
    "contact",
    "dimension",
    "silhouette",
    "material",
    "surface_region",
    "lock",
    "other",
]


class LocalRepairError(ValueError):
    """Base error for F28 cross-pass local repair contracts."""


class StaleBaseRevisionError(LocalRepairError):
    """Raised when a RepairPatch targets an outdated base revision hash."""


class PatchScopeViolationError(LocalRepairError):
    """Raised when a RepairPatch attempts to modify disallowed parameters, operations, or protected properties."""


class IncomparableCandidateError(LocalRepairError):
    """Raised when candidate evaluations do not share the exact same check set and view set."""


class VerificationTier(StrEnum):
    """Ordered verification tiers: cheap local -> neighbor/contact -> expensive render/map."""

    LOCAL_CHEAP = "local_cheap"
    NEIGHBOR = "neighbor"
    EXPENSIVE_RENDER_MAP = "expensive_render_map"


class RollbackReason(StrEnum):
    """Explicit reason why a repair candidate was rolled back or rejected."""

    STALE_BASE = "stale_base"
    SCOPE_VIOLATION = "scope_violation"
    TIER1_LOCAL_FAILED = "tier1_local_failed"
    TIER2_NEIGHBOR_FAILED = "tier2_neighbor_failed"
    TIER3_EXPENSIVE_FAILED = "tier3_expensive_failed"
    MANDATORY_REGRESSION = "mandatory_regression"
    ORIGINAL_DEFECT_UNRESOLVED = "original_defect_unresolved"
    BELOW_IMPROVEMENT_THRESHOLD = "below_improvement_threshold"
    INCOMPARABLE_EVALUATION = "incomparable_evaluation"
    NO_PROGRESS = "no_progress"
    CYCLE_DETECTED = "cycle_detected"
    USER_ROLLBACK = "user_rollback"
    EXECUTION_ERROR = "execution_error"


class LoopStopReason(StrEnum):
    """Why a bounded cross-pass local repair loop terminated."""

    ALL_RESOLVED = "all_resolved"
    FIXED = "fixed"
    NO_PROGRESS = "no_progress"
    CYCLE = "cycle"
    DEFECT_REPEAT_LIMIT = "defect_repeat_limit"
    CANDIDATE_LIMIT = "candidate_limit"
    COST_BUDGET_EXHAUSTED = "cost_budget_exhausted"
    TIME_BUDGET_EXHAUSTED = "time_budget_exhausted"
    ATTEMPT_BUDGET_EXHAUSTED = "attempt_budget_exhausted"
    UNREACHABLE = "unreachable"
    LLM_REQUIRED_BUT_UNAVAILABLE = "llm_required_but_unavailable"


# ---------------------------------------------------------------------------
# Canonical Hashing & Scene Access Helpers
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def _sha256_obj(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _normalize_structural(value: Any) -> Any:
    """Strip cosmetic prose while preserving structural keys, identifiers, and rounded numbers."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k in sorted(value.keys(), key=str):
            ks = str(k)
            if ks in (
                "purpose",
                "description",
                "notes",
                "comment",
                "label_prose",
                "reason",
                "rebaked_by_patch",
                "reexported_by_patch",
                "revision_tag",
                "patch_id",
            ):
                continue
            out[ks] = _normalize_structural(value[k])
        return out
    if isinstance(value, (list, tuple)):
        return [_normalize_structural(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        num = float(value)
        return round(num, 6) if math.isfinite(num) else str(value)
    if isinstance(value, str):
        if " " in value and len(value) > 40:
            return "<prose>"
        return value
    return value


def _parts_mapping(scene: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return ``{part_id: part_dict}`` regardless of whether ``scene['parts']`` is a dict or list."""
    raw = scene.get("parts")
    if isinstance(raw, Mapping):
        return {str(k): dict(v) if isinstance(v, Mapping) else {} for k, v in raw.items()}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out: dict[str, dict[str, Any]] = {}
        for item in raw:
            if isinstance(item, Mapping):
                pid = str(item.get("part_id") or item.get("id") or "")
                if pid:
                    out[pid] = dict(item)
        return out
    return {}


def _get_part_mut(scene: dict[str, Any], part_id: str) -> dict[str, Any]:
    """Return mutable part dict inside ``scene``, creating an entry if missing."""
    raw = scene.get("parts")
    if raw is None:
        scene["parts"] = {}
        raw = scene["parts"]
    if isinstance(raw, dict):
        entry = raw.setdefault(part_id, {"part_id": part_id})
        if not isinstance(entry, dict):
            entry = {"part_id": part_id}
            raw[part_id] = entry
        return entry
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and str(item.get("part_id") or item.get("id") or "") == part_id:
                return item
        entry = {"part_id": part_id}
        raw.append(entry)
        return entry
    raise LocalRepairError("scene['parts'] must be a mapping or list")


def _instances_list(scene: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect normalized instance records ``{id, part, ...}`` from scene or plan."""
    seen: dict[str, dict[str, Any]] = {}
    for container in (scene.get("plan"), scene):
        if not isinstance(container, Mapping):
            continue
        raw = container.get("instances")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for item in raw:
                if isinstance(item, Mapping):
                    iid = str(item.get("id") or "")
                    if iid:
                        merged = dict(seen.get(iid, {}))
                        merged.update(item)
                        seen[iid] = merged
        elif isinstance(raw, Mapping):
            for iid, item in raw.items():
                if isinstance(item, Mapping):
                    merged = dict(seen.get(str(iid), {}))
                    merged.update(item)
                    merged.setdefault("id", str(iid))
                    seen[str(iid)] = merged
    return [seen[k] for k in sorted(seen.keys())]


def _joints_and_contacts(scene: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect all joints and contacts from scene and plan."""
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    sources = [
        scene.get("contacts"),
        scene.get("joints"),
        (scene.get("plan") or {}).get("joints") if isinstance(scene.get("plan"), Mapping) else None,
        (scene.get("plan") or {}).get("contacts") if isinstance(scene.get("plan"), Mapping) else None,
    ]
    for idx_src, raw in enumerate(sources):
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for idx, item in enumerate(raw):
                if isinstance(item, Mapping):
                    cid = str(item.get("id") or _auto_contact_id(item, f"c{idx_src}_{idx}"))
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        rec = dict(item)
                        rec.setdefault("id", cid)
                        collected.append(rec)
        elif isinstance(raw, Mapping):
            for cid, item in raw.items():
                if isinstance(item, Mapping) and str(cid) not in seen_ids:
                    seen_ids.add(str(cid))
                    rec = dict(item)
                    rec.setdefault("id", str(cid))
                    collected.append(rec)
    return collected


def _auto_contact_id(item: Mapping[str, Any], fallback: str) -> str:
    ends = _contact_endpoints(item)
    if len(ends) >= 2:
        a_i, a_s = ends[0]
        b_i, b_s = ends[1]
        left = f"{a_i}:{a_s}" if a_s else a_i
        right = f"{b_i}:{b_s}" if b_s else b_i
        return f"{left}->{right}"
    return fallback


def _contact_endpoints(item: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return ``[(instance_id, anchor_or_surface), ...]`` for one joint/contact."""
    out: list[tuple[str, str]] = []
    for key in ("parent", "child", "a", "b", "from", "to"):
        end = item.get(key)
        if isinstance(end, Mapping):
            inst = str(end.get("instance") or end.get("id") or end.get("part") or "")
            surf = str(end.get("surface") or end.get("anchor") or end.get("wall") or "")
            if inst:
                out.append((inst, surf))
        elif isinstance(end, str) and end:
            out.append((end, ""))
    if not out:
        insts = item.get("instances")
        if isinstance(insts, Sequence) and not isinstance(insts, (str, bytes)):
            for inst in insts:
                if isinstance(inst, str) and inst:
                    out.append((inst, ""))
    return out


def compute_stage_digests(scene: Mapping[str, Any]) -> dict[RepairStage, str]:
    """Compute canonical per-stage content digests so downstream vs shape changes stay distinct."""
    parts = _parts_mapping(scene)
    plan = scene.get("plan") if isinstance(scene.get("plan"), Mapping) else {}
    blockout_payload = {
        "plan": _normalize_structural(plan),
        "instances": _normalize_structural(_instances_list(scene)),
        "contacts": _normalize_structural(_joints_and_contacts(scene)),
        "size_m": _normalize_structural(scene.get("size_m")),
    }
    primary_payload: dict[str, Any] = {}
    secondary_payload: dict[str, Any] = {}
    micro_payload: dict[str, Any] = {}
    for pid in sorted(parts.keys()):
        p = parts[pid]
        primary_payload[pid] = _normalize_structural({
            "geometry": p.get("geometry"),
            "profile": p.get("profile"),
            "openings": p.get("openings"),
            "holes": p.get("holes"),
            "base_operations": p.get("base_operations"),
            "size_m": p.get("size_m"),
        })
        secondary_payload[pid] = _normalize_structural({
            "details": p.get("details"),
            "secondary_operations": p.get("secondary_operations"),
            "operations": p.get("operations"),
            "seams": p.get("seams"),
            "bevels": p.get("bevels"),
            "cavities": p.get("cavities"),
            "selectors": p.get("selectors"),
            "surface_regions": p.get("surface_regions"),
            "walls": p.get("walls"),
        })
        micro_payload[pid] = _normalize_structural({
            "material": p.get("material"),
            "material_graph": p.get("material_graph"),
            "micro": p.get("micro"),
            "finish": p.get("finish"),
            "pattern": p.get("pattern"),
            "color": p.get("color"),
            "grain_scale": p.get("grain_scale"),
            "coatings": p.get("coatings"),
            "texture_set": p.get("texture_set"),
        })
    bake_payload = _normalize_structural({
        "maps": scene.get("maps"),
        "bakes": scene.get("bakes"),
    })
    export_payload = _normalize_structural({
        "exports": scene.get("exports"),
    })
    return {
        "blockout": _sha256_obj(blockout_payload),
        "primary": _sha256_obj(primary_payload),
        "secondary": _sha256_obj(secondary_payload),
        "micro": _sha256_obj(micro_payload),
        "bake": _sha256_obj(bake_payload),
        "export": _sha256_obj(export_payload),
    }


def shape_digest(scene: Mapping[str, Any]) -> str:
    """Digest of shape-defining stages only (blockout + primary + secondary)."""
    digests = compute_stage_digests(scene)
    return _sha256_obj({
        "blockout": digests["blockout"],
        "primary": digests["primary"],
        "secondary": digests["secondary"],
    })


def compute_revision_hash(scene: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash of a revision's complete canonical scene state."""
    digests = compute_stage_digests(scene)
    cameras = _normalize_structural(scene.get("cameras") or scene.get("views") or [])
    locks = _normalize_structural(scene.get("locks") or {})
    return _sha256_obj({"stages": digests, "cameras": cameras, "locks": locks})


def structural_scene_signature(scene: Mapping[str, Any]) -> str:
    """Structural signature ignoring cosmetic prose/comments so no-op rewrites are caught."""
    return compute_revision_hash(scene)


def measurement_signature(
    results: Sequence[VerificationResult],
    metrics: Mapping[str, Any] | None = None,
) -> str:
    """Deterministic digest of measured verification results and scalar metrics."""
    res_rows = [
        {
            "check_id": r.check_id,
            "status": r.status,
            "required": r.required,
            "measured": _normalize_structural(r.measured),
            "discrepancy": r.discrepancy_kind.value if r.discrepancy_kind is not None else None,
        }
        for r in sorted(results, key=lambda x: x.check_id)
        if not (r.check_id.startswith("invariant:") and r.status == "pass")
    ]
    return _sha256_obj({
        "results": res_rows,
        "metrics": _normalize_structural(metrics or {}),
    })


# ---------------------------------------------------------------------------
# Core Data Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PatchCost:
    """Estimated execution cost of applying and verifying a RepairPatch."""

    estimated_seconds: float = 0.0
    estimated_llm_calls: int = 0
    estimated_renders: int = 0
    estimated_bakes: int = 0
    cost_units: float = 1.0

    def __post_init__(self) -> None:
        if self.estimated_seconds < 0 or not math.isfinite(self.estimated_seconds):
            raise LocalRepairError("estimated_seconds must be a finite non-negative number")
        if self.estimated_llm_calls < 0 or self.estimated_renders < 0 or self.estimated_bakes < 0:
            raise LocalRepairError("estimated call/render/bake counts must be non-negative")
        if self.cost_units < 0 or not math.isfinite(self.cost_units):
            raise LocalRepairError("cost_units must be a finite non-negative number")

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_seconds": self.estimated_seconds,
            "estimated_llm_calls": self.estimated_llm_calls,
            "estimated_renders": self.estimated_renders,
            "estimated_bakes": self.estimated_bakes,
            "cost_units": self.cost_units,
        }


@dataclass(frozen=True, slots=True)
class ProtectedProperty:
    """An already-accepted property or lock that a RepairPatch must not violate."""

    property_id: str
    kind: ProtectedKind
    scope_ids: tuple[str, ...] = ()
    locked_fields: frozenset[str] = frozenset()
    tolerance: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.property_id or not self.property_id.strip():
            raise LocalRepairError("ProtectedProperty.property_id must be non-empty")
        if self.tolerance is not None and (self.tolerance < 0 or not math.isfinite(self.tolerance)):
            raise LocalRepairError("ProtectedProperty.tolerance must be non-negative and finite")

    def to_dict(self) -> dict[str, Any]:
        return {
            "property_id": self.property_id,
            "kind": self.kind,
            "scope_ids": list(self.scope_ids),
            "locked_fields": sorted(self.locked_fields),
            "tolerance": self.tolerance,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class RepairTarget:
    """Explicit target scope of a RepairPatch across passes, parts, instances, regions, or channels."""

    stage: RepairStage
    part_ids: tuple[str, ...] = ()
    instance_ids: tuple[str, ...] = ()
    operation_ids: tuple[str, ...] = ()
    surface_regions: tuple[str, ...] = ()
    channels: tuple[str, ...] = ()
    isolate_instance: bool = False

    def __post_init__(self) -> None:
        if self.stage not in STAGE_ORDER:
            raise LocalRepairError(f"unknown repair stage: {self.stage!r}")
        if self.isolate_instance and not self.instance_ids:
            raise LocalRepairError("isolate_instance=True requires at least one instance_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "part_ids": list(self.part_ids),
            "instance_ids": list(self.instance_ids),
            "operation_ids": list(self.operation_ids),
            "surface_regions": list(self.surface_regions),
            "channels": list(self.channels),
            "isolate_instance": self.isolate_instance,
        }


@dataclass(frozen=True, slots=True)
class RepairPatch:
    """Typed, revision-bound local repair or user-edit patch contract (F28)."""

    patch_id: str
    base_revision_hash: str
    violation_source: str
    target: RepairTarget
    allowed_parameters: Mapping[str, Any]
    allowed_operations: tuple[str, ...]
    protected_properties: tuple[ProtectedProperty, ...]
    expected_change: str
    cost: PatchCost
    parameter_updates: Mapping[str, Any] = field(default_factory=dict)
    operation_edits: tuple[Mapping[str, Any], ...] = ()
    expected_metric_deltas: Mapping[str, Any] = field(default_factory=dict)
    strategy: PatchStrategy = "deterministic"
    source_check_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.patch_id or not self.patch_id.strip():
            raise LocalRepairError("RepairPatch.patch_id must be non-empty")
        if not self.base_revision_hash or len(self.base_revision_hash.strip()) < 8:
            raise LocalRepairError("RepairPatch.base_revision_hash must be a valid revision hash")
        if not self.violation_source or not self.violation_source.strip():
            raise LocalRepairError("RepairPatch.violation_source must be non-empty")
        if not self.allowed_operations:
            raise LocalRepairError("RepairPatch.allowed_operations must declare at least one permitted operation")
        if not self.expected_change or not self.expected_change.strip():
            raise LocalRepairError("RepairPatch.expected_change must describe the observable expected change")

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "base_revision_hash": self.base_revision_hash,
            "violation_source": self.violation_source,
            "target": self.target.to_dict(),
            "allowed_parameters": dict(self.allowed_parameters),
            "allowed_operations": list(self.allowed_operations),
            "protected_properties": [p.to_dict() for p in self.protected_properties],
            "expected_change": self.expected_change,
            "expected_metric_deltas": dict(self.expected_metric_deltas),
            "cost": self.cost.to_dict(),
            "parameter_updates": dict(self.parameter_updates),
            "operation_edits": [dict(op) for op in self.operation_edits],
            "strategy": self.strategy,
            "source_check_ids": list(self.source_check_ids),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class RepairRevision:
    """Immutable snapshot of one scene revision with independent verification state."""

    revision_id: str
    revision_hash: str
    parent_hash: str | None
    stage_digests: Mapping[RepairStage, str]
    scene: dict[str, Any]
    publication_status: PublicationStatus = "unverified"
    verification_results: tuple[VerificationResult, ...] = ()
    views_evaluated: tuple[str, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)
    aesthetic_score: float = 0.0
    origin: RevisionOrigin = "initial"
    patch_id: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "revision_id": self.revision_id,
            "revision_hash": self.revision_hash,
            "parent_hash": self.parent_hash,
            "stage_digests": dict(self.stage_digests),
            "publication_status": self.publication_status,
            "views_evaluated": list(self.views_evaluated),
            "aesthetic_score": self.aesthetic_score,
            "origin": self.origin,
            "patch_id": self.patch_id,
            "results_count": len(self.verification_results),
            "metrics": dict(self.metrics),
        }


def create_initial_revision(
    scene: Mapping[str, Any],
    *,
    revision_id: str = "rev_0000",
    publication_status: PublicationStatus | None = None,
    verification_results: Sequence[VerificationResult] = (),
    views_evaluated: Sequence[str] = (),
    metrics: Mapping[str, Any] | None = None,
    aesthetic_score: float = 0.0,
) -> RepairRevision:
    """Create the immutable initial :class:`RepairRevision` from a scene dict."""
    copied = copy.deepcopy(dict(scene))
    digests = compute_stage_digests(copied)
    rev_hash = compute_revision_hash(copied)
    res_tuple = tuple(verification_results)
    status = (
        publication_status
        if publication_status is not None
        else derive_revision_publication_status(res_tuple)
    )
    return RepairRevision(
        revision_id=revision_id,
        revision_hash=rev_hash,
        parent_hash=None,
        stage_digests=digests,
        scene=copied,
        publication_status=status,
        verification_results=res_tuple,
        views_evaluated=tuple(sorted(set(views_evaluated))),
        metrics=dict(metrics or {}),
        aesthetic_score=float(aesthetic_score),
        origin="initial",
        patch_id=None,
    )


# ---------------------------------------------------------------------------
# 1. Patch Validation & Stale Base Rejection
# ---------------------------------------------------------------------------


def _value_within_spec(value: Any, spec: Any) -> bool:
    """Check whether ``value`` satisfies an allowed parameter spec."""
    if spec is None or spec == "any":
        return True
    if isinstance(spec, Mapping):
        if "min" in spec or "max" in spec:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            num = float(value)
            if not math.isfinite(num):
                return False
            if "min" in spec and num < float(spec["min"]) - 1e-12:
                return False
            if "max" in spec and num > float(spec["max"]) + 1e-12:
                return False
            return True
        if "allowed" in spec:
            return value in spec["allowed"]
        if "type" in spec:
            expected_type = spec["type"]
            if expected_type == "str":
                return isinstance(value, str)
            if expected_type == "number":
                return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))
            if expected_type == "bool":
                return isinstance(value, bool)
            if expected_type == "dict":
                return isinstance(value, Mapping)
        return True
    if (
        isinstance(spec, tuple)
        and len(spec) == 2
        and all(not isinstance(x, bool) and isinstance(x, (int, float)) for x in spec)
        and float(spec[0]) <= float(spec[1])
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        num = float(value)
        return math.isfinite(num) and float(spec[0]) - 1e-12 <= num <= float(spec[1]) + 1e-12
    if isinstance(spec, (tuple, list, set, frozenset)):
        return value in spec
    return bool(value == spec)


def validate_patch_against_base(patch: RepairPatch, current_revision: RepairRevision) -> None:
    """Reject stale base revisions, out-of-range parameters, disallowed operations, or protected field edits."""
    if patch.base_revision_hash != current_revision.revision_hash:
        raise StaleBaseRevisionError(
            f"patch {patch.patch_id!r} targets stale base revision {patch.base_revision_hash[:12]}, "
            f"but current revision is {current_revision.revision_hash[:12]}"
        )

    # Rollback patches are validated against rollback contract only.
    if patch.strategy == "rollback":
        if "rollback" not in patch.allowed_operations:
            raise PatchScopeViolationError("rollback patch must declare 'rollback' in allowed_operations")
        target_hash = patch.parameter_updates.get("target_revision_hash")
        if not isinstance(target_hash, str) or len(target_hash) < 8:
            raise PatchScopeViolationError("rollback patch requires a valid target_revision_hash")
        return

    # Aggregate locked fields from all protected properties.
    locked_fields: set[str] = set()
    shape_locked = False
    for prop in patch.protected_properties:
        locked_fields.update(prop.locked_fields)
        if prop.kind == "shape":
            shape_locked = True
            locked_fields.update(SHAPE_PROTECTED_FIELDS)

    # Check parameter updates against allowed_parameters, identity protection, and locked fields.
    for param, value in patch.parameter_updates.items():
        if param in IDENTITY_PROTECTED_FIELDS and param != "shade_color":
            raise PatchScopeViolationError(
                f"patch {patch.patch_id!r} cannot modify protected identity field {param!r}"
            )
        if param == "shade_color" and patch.target.stage != "micro":
            raise PatchScopeViolationError(
                f"patch {patch.patch_id!r} cannot modify 'shade_color' in stage {patch.target.stage!r}"
            )
        if param not in patch.allowed_parameters:
            raise PatchScopeViolationError(
                f"patch {patch.patch_id!r} modifies parameter {param!r} outside allowed_parameters "
                f"{sorted(patch.allowed_parameters)}"
            )
        if param in locked_fields:
            raise PatchScopeViolationError(
                f"patch {patch.patch_id!r} modifies protected field {param!r}"
            )
        spec = patch.allowed_parameters[param]
        if not _value_within_spec(value, spec):
            raise PatchScopeViolationError(
                f"patch {patch.patch_id!r} parameter {param!r}={value!r} is outside allowed bounds {spec!r}"
            )

    if shape_locked and patch.target.stage in ("blockout", "primary", "secondary"):
        raise PatchScopeViolationError(
            f"patch {patch.patch_id!r} targets shape stage {patch.target.stage!r} while shape is protected"
        )

    # Validate operation edits against allowed_operations & protected fields.
    allowed_ops = set(patch.allowed_operations)
    for idx, op_edit in enumerate(patch.operation_edits):
        op_name = str(op_edit.get("op") or op_edit.get("operation") or "")
        if not op_name or op_name not in allowed_ops:
            raise PatchScopeViolationError(
                f"patch {patch.patch_id!r} operation_edits[{idx}] uses disallowed op {op_name!r}; "
                f"allowed={sorted(allowed_ops)}"
            )
        if shape_locked and op_name not in FINISH_ALLOWED_OPERATIONS and op_name not in (
            "rebake_channel",
            "adjust_cage",
            "increase_padding",
            "flip_normal_g",
            "rebind_map",
            "repack_glb",
            "reexport_blend",
            "reexport_bundle",
            "preserve_shape_noop",
        ):
            raise PatchScopeViolationError(
                f"patch {patch.patch_id!r} operation {op_name!r} is forbidden while shape is protected"
            )


# ---------------------------------------------------------------------------
# 2. Root-Cause Routing Across All Six Stages
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RootCauseRoute:
    """Routing decision mapping a defect source to its authoritative repair stage."""

    stage: RepairStage
    reason: str
    default_allowed_operations: tuple[str, ...]
    default_allowed_parameters: Mapping[str, Any]
    deterministic_eligible: bool
    requires_planner: bool
    requires_geometry: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "reason": self.reason,
            "default_allowed_operations": list(self.default_allowed_operations),
            "default_allowed_parameters": dict(self.default_allowed_parameters),
            "deterministic_eligible": self.deterministic_eligible,
            "requires_planner": self.requires_planner,
            "requires_geometry": self.requires_geometry,
        }


_STAGE_DEFAULTS: dict[RepairStage, tuple[tuple[str, ...], dict[str, Any]]] = {
    "blockout": (
        ("adjust_proportion", "resize_part", "adjust_placement", "adjust_joint", "update_composition"),
        {
            "size_m": {"min": 0.005, "max": 20.0},
            "proportion": {"min": 0.05, "max": 10.0},
            "scale": {"min": 0.1, "max": 5.0},
            "roll": {"min": -math.pi * 2.0, "max": math.pi * 2.0},
            "offset_m": {"min": -1.0, "max": 1.0},
            "count": {"min": 1, "max": 48},
        },
    ),
    "primary": (
        ("adjust_profile", "adjust_section", "adjust_opening", "adjust_hole", "adjust_taper", "rebuild_primary_mesh"),
        {
            "hole_radius_m": {"min": 0.001, "max": 2.0},
            "bore_depth_m": {"min": 0.001, "max": 2.0},
            "roundness": {"min": 0.5, "max": 1.0},
            "taper_ratio": {"min": 0.1, "max": 2.0},
            "segments": {"min": 8, "max": 128},
            "wall_thickness_m": {"min": 0.001, "max": 0.5},
        },
    ),
    "secondary": (
        (
            "adjust_seam",
            "adjust_bevel",
            "adjust_chamfer",
            "adjust_cavity",
            "add_region_detail",
            "remove_region_detail",
            "inset",
            "edge_bevel",
            "extrude_faces",
            "cavity_recess",
            "seam_groove",
        ),
        {
            "seam_depth_m": {"min": 0.0005, "max": 0.05},
            "seam_width_m": {"min": 0.0005, "max": 0.05},
            "bevel_width_m": {"min": 0.0002, "max": 0.05},
            "chamfer_width_m": {"min": 0.0002, "max": 0.05},
            "cavity_depth_m": {"min": 0.0005, "max": 0.08},
            "cavity_width_m": {"min": 0.001, "max": 0.2},
            "inset_m": {"min": 0.0005, "max": 0.05},
            "detail_count": {"min": 1, "max": 64},
        },
    ),
    "micro": (
        FINISH_ALLOWED_OPERATIONS,
        {
            "color": {"type": "str"},
            "base_color": {"type": "str"},
            "shade_color": {"type": "str"},
            "pattern": {"type": "str"},
            "pattern_id": {"type": "str"},
            "pattern_scale": {"min": 0.0005, "max": 5.0},
            "grain_scale": {"min": 0.0001, "max": 2.0},
            "roughness": {"min": 0.0, "max": 1.0},
            "metallic": {"min": 0.0, "max": 1.0},
            "finish": {"type": "str"},
            "texture_set": {"type": "str"},
            "micro_amplitude_m": {"min": 0.0, "max": 0.01},
        },
    ),
    "bake": (
        (
            "adjust_cage",
            "increase_padding",
            "flip_normal_g",
            "rebake_channel",
            "increase_bake_resolution",
            "repack_orm",
        ),
        {
            "cage_extrusion_m": {"min": 0.0002, "max": 0.05},
            "padding_px": {"min": 2, "max": 128},
            "flip_normal_g": {"type": "bool"},
            "resolution": {"allowed": (256, 512, 1024, 2048, 4096)},
            "rebake_channels": "any",
        },
    ),
    "export": (
        ("rebind_map", "repack_glb", "reexport_blend", "reexport_bundle"),
        {
            "rebind_maps": "any",
            "missing_channel": {"type": "str"},
            "embed_images": {"type": "bool"},
            "repack_glb": {"type": "bool"},
        },
    ),
}

# Ordered carefully so more specific tokens (export/missing_map, bake_artifact) win over generic ones.
_ROUTING_RULES: tuple[tuple[RepairStage, tuple[str, ...], str], ...] = (
    (
        "export",
        (
            "missing_map",
            "lost_map",
            "missing_channel",
            "broken_glb",
            "missing_texture_export",
            "export_parity",
            "export_manifest",
            "glb_audit",
            "glb_missing",
            "lost_texture",
            "потерянная карта",
            "потеряна карта",
            "export",
        ),
        "missing map or export packaging fault belongs to Export",
    ),
    (
        "bake",
        (
            "bake_artifact",
            "bake_seam",
            "ray_miss",
            "cage_bleed",
            "island_bleed",
            "normal_polarity",
            "normal_green",
            "ao_double_bake",
            "bake_parity",
            "bake_padding",
            "bake_resolution",
            "uv_bleed",
            "артефакт запекания",
            "bake",
        ),
        "baking/projection/normal-polarity artifact belongs to Bake",
    ),
    (
        "micro",
        (
            "grain_scale",
            "grain",
            "recipe_color",
            "base_color",
            "shade_color",
            "color",
            "albedo",
            "tint",
            "pattern",
            "weave",
            "roughness",
            "metallic",
            "surface_finish",
            "finish",
            "coating",
            "micro_detail",
            "micro_relief",
            "shader_audit",
            "texture",
            "material",
            "surface",
            "forbidden",
            "цвет",
            "масштаб зерна",
            "рисун",
            "отделк",
        ),
        "color, grain scale, pattern, and surface finish belong to Micro",
    ),
    (
        "secondary",
        (
            "seam",
            "groove",
            "bevel",
            "chamfer",
            "fillet",
            "cavity",
            "recess",
            "pocket",
            "welt",
            "rib",
            "inlay",
            "section_span",
            "secondary_detail",
            "detail_feature",
            "detail_region",
            "edge_bevel",
            "inset",
            "шов",
            "швы",
            "фаск",
            "выемк",
            "канавк",
        ),
        "seams, bevels, cavities, and regional details belong to Secondary",
    ),
    (
        "primary",
        (
            "profile",
            "through_hole",
            "open_bore",
            "bore",
            "opening",
            "hole",
            "roundness",
            "round",
            "cross_section",
            "silhouette",
            "taper",
            "clearance",
            "primary_shape",
            "primary_lock",
            "transitions",
            "wall_thickness",
            "профиль",
            "отверст",
            "силуэт",
        ),
        "profile, cross-section, silhouette, and openings belong to Primary",
    ),
    (
        "blockout",
        (
            "composition",
            "proportion",
            "proportions",
            "count",
            "size",
            "exact",
            "range",
            "relative",
            "dimension",
            "joint",
            "contact",
            "support",
            "placement",
            "pose",
            "envelope",
            "thin_axis",
            "axes",
            "relations",
            "interface",
            "binding",
            "check_intent",
            "check_construction",
            "check_children",
            "состав",
            "пропорц",
            "blockout",
        ),
        "composition, counts, proportions, and contacts belong to Blockout",
    ),
)

_OWNER_TO_STAGE: dict[Owner, RepairStage] = {
    Owner.PLANNING: "blockout",
    Owner.COMPOSITION: "blockout",
    Owner.GEOMETRY: "primary",
    Owner.DETAIL: "secondary",
    Owner.MATERIAL: "micro",
}


def route_root_cause(defect: str | VerificationResult | Violation) -> RootCauseRoute:
    """Route any defect source, F27 VerificationResult, or F09 Violation to its root-cause stage."""
    tokens_blob = ""
    explicit_stage: RepairStage | None = None
    if isinstance(defect, VerificationResult):
        tokens_blob = " ".join((defect.check_id, defect.source, defect.detail)).casefold()
        explicit_stage = defect.repair_stage
    elif isinstance(defect, Violation):
        tokens_blob = " ".join((defect.code, defect.stage, defect.expected)).casefold()
        if defect.owned_by in _OWNER_TO_STAGE:
            explicit_stage = _OWNER_TO_STAGE[defect.owned_by]
    else:
        tokens_blob = str(defect).casefold()

    chosen_stage: RepairStage | None = None
    reason = ""
    for stage, keywords, stage_reason in _ROUTING_RULES:
        if any(kw in tokens_blob for kw in keywords):
            chosen_stage = stage
            reason = stage_reason
            break

    if chosen_stage is None:
        if explicit_stage is not None:
            chosen_stage = explicit_stage
            reason = f"routed via explicit repair stage {explicit_stage!r}"
        else:
            chosen_stage = "blockout"
            reason = "default fallback to blockout for unclassified structural defect"

    ops, params = _STAGE_DEFAULTS[chosen_stage]
    return RootCauseRoute(
        stage=chosen_stage,
        reason=reason,
        default_allowed_operations=ops,
        default_allowed_parameters=dict(params),
        deterministic_eligible=True,
        requires_planner=(chosen_stage == "blockout"),
        requires_geometry=(chosen_stage in ("blockout", "primary", "secondary")),
    )


# ---------------------------------------------------------------------------
# 3. Deterministic-First Strategy & Selective LLM Escalation
# ---------------------------------------------------------------------------


_SUBSTANTIVE_DESIGN_TOKENS: tuple[str, ...] = (
    "asymmetric",
    "silhouette",
    "smooth_transitions",
    "organic",
    "creative",
    "redesign",
    "recompose",
    "new_profile",
    "new_pattern",
    "style",
    "aesthetic",
    "composition_redesign",
    "form_choice",
    "material_choice",
)


@dataclass(frozen=True, slots=True)
class RepairStrategyDecision:
    """Result of checking deterministic solvability before requesting model design intent."""

    route: RootCauseRoute
    strategy: Literal["deterministic", "llm_design", "unresolvable"]
    deterministic_possible: bool
    needs_llm: bool
    reason: str
    proposed_patch: RepairPatch | None = None
    bounded_llm_packet: dict[str, Any] | None = None
    recommended_upstream_stage: RepairStage | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route.to_dict(),
            "strategy": self.strategy,
            "deterministic_possible": self.deterministic_possible,
            "needs_llm": self.needs_llm,
            "reason": self.reason,
            "proposed_patch": self.proposed_patch.to_dict() if self.proposed_patch is not None else None,
            "bounded_llm_packet": dict(self.bounded_llm_packet) if self.bounded_llm_packet is not None else None,
            "recommended_upstream_stage": self.recommended_upstream_stage,
        }


def _extract_numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    if isinstance(value, Mapping):
        for key in ("value", "measured", "depth_m", "width_m", "radius_m", "scale", "size_m", "ratio", "current"):
            v = value.get(key)
            if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                return float(v)
    return None


def _pick_parameter_name(
    defect: VerificationResult | Violation,
    route: RootCauseRoute,
    allowed_parameters: Mapping[str, Any],
) -> str | None:
    """Identify the concrete parameter controlled by this defect, if unambiguous."""
    if isinstance(defect, VerificationResult) and isinstance(defect.expected_range, Mapping):
        explicit = defect.expected_range.get("parameter")
        if isinstance(explicit, str) and explicit in allowed_parameters:
            return explicit
    if isinstance(defect, Violation):
        for f_name in sorted(defect.fields):
            if f_name in allowed_parameters:
                return f_name

    blob = (
        f"{defect.check_id} {defect.source} {defect.detail}"
        if isinstance(defect, VerificationResult)
        else f"{defect.code} {defect.stage} {defect.expected}"
    ).casefold()

    keyword_to_param: tuple[tuple[str, str], ...] = (
        ("grain_scale", "grain_scale"),
        ("grain", "grain_scale"),
        ("pattern_scale", "pattern_scale"),
        ("pattern", "pattern"),
        ("roughness", "roughness"),
        ("metallic", "metallic"),
        ("base_color", "base_color"),
        ("shade_color", "shade_color"),
        ("color", "color"),
        ("cavity_depth", "cavity_depth_m"),
        ("cavity", "cavity_depth_m"),
        ("recess", "cavity_depth_m"),
        ("seam_depth", "seam_depth_m"),
        ("seam", "seam_depth_m"),
        ("bevel", "bevel_width_m"),
        ("chamfer", "chamfer_width_m"),
        ("bore", "bore_depth_m"),
        ("through_hole", "hole_radius_m"),
        ("hole", "hole_radius_m"),
        ("opening", "hole_radius_m"),
        ("round", "roundness"),
        ("taper", "taper_ratio"),
        ("wall_thickness", "wall_thickness_m"),
        ("cage", "cage_extrusion_m"),
        ("ray_miss", "cage_extrusion_m"),
        ("padding", "padding_px"),
        ("island_bleed", "padding_px"),
        ("normal_polarity", "flip_normal_g"),
        ("normal_green", "flip_normal_g"),
        ("resolution", "resolution"),
        ("missing_map", "rebind_maps"),
        ("lost_map", "rebind_maps"),
        ("missing_channel", "rebind_maps"),
        ("proportion", "proportion"),
        ("size", "size_m"),
        ("roll", "roll"),
    )
    for kw, pname in keyword_to_param:
        if kw in blob and pname in allowed_parameters:
            return pname
    if len(allowed_parameters) == 1:
        return next(iter(allowed_parameters.keys()))
    return None


def _compute_deterministic_target_value(
    expected_range: Mapping[str, Any] | None,
    allowed_spec: Any,
    measured_val: float | None,
) -> tuple[bool, Any, str]:
    """Solve deterministically for a target value within both expected_range and allowed_spec."""
    if not isinstance(expected_range, Mapping):
        return False, None, "no structured expected_range for deterministic calculation"

    # 1. Exact target value / discrete choice.
    if "target" in expected_range or "value" in expected_range:
        target = expected_range.get("target", expected_range.get("value"))
        if _value_within_spec(target, allowed_spec):
            return True, target, f"exact deterministic target {target!r} within allowed bounds"
        return False, None, f"target {target!r} falls outside allowed bounds {allowed_spec!r}"

    if "allowed" in expected_range and isinstance(expected_range["allowed"], Sequence):
        for option in expected_range["allowed"]:
            if _value_within_spec(option, allowed_spec):
                return True, option, f"selected allowed discrete option {option!r}"
        return False, None, "no expected discrete option lies inside allowed bounds"

    # 2. Numeric interval intersection: [req_min, req_max] ∩ [allow_min, allow_max].
    if "min" in expected_range or "max" in expected_range:
        req_lo = float(expected_range["min"]) if "min" in expected_range else -math.inf
        req_hi = float(expected_range["max"]) if "max" in expected_range else math.inf
        allow_lo, allow_hi = -math.inf, math.inf
        if isinstance(allowed_spec, Mapping):
            if "min" in allowed_spec:
                allow_lo = float(allowed_spec["min"])
            if "max" in allowed_spec:
                allow_hi = float(allowed_spec["max"])
        elif (
            isinstance(allowed_spec, tuple)
            and len(allowed_spec) == 2
            and all(not isinstance(x, bool) and isinstance(x, (int, float)) for x in allowed_spec)
        ):
            allow_lo, allow_hi = float(allowed_spec[0]), float(allowed_spec[1])

        lo = max(req_lo, allow_lo)
        hi = min(req_hi, allow_hi)
        if lo > hi + 1e-12:
            return (
                False,
                None,
                f"required range [{req_lo:g}, {req_hi:g}] does not intersect "
                f"allowed range [{allow_lo:g}, {allow_hi:g}]",
            )
        if math.isfinite(lo) and math.isfinite(hi):
            if measured_val is not None:
                # Minimal deterministic nudge into [lo, hi] with small safety margin when span > 0.
                margin = min((hi - lo) * 0.1, 1e-4)
                if measured_val < lo:
                    chosen = min(hi, lo + margin)
                elif measured_val > hi:
                    chosen = max(lo, hi - margin)
                else:
                    chosen = 0.5 * (lo + hi)
            else:
                chosen = 0.5 * (lo + hi)
        elif math.isfinite(lo):
            chosen = lo
        elif math.isfinite(hi):
            chosen = hi
        else:
            return False, None, "unbounded expected interval cannot pick a deterministic value"
        return True, round(float(chosen), 6), f"clamped deterministic value {chosen:.6g} in [{lo:g}, {hi:g}]"

    return False, None, "expected_range does not specify a deterministic value or interval"


def _default_op_for_param(stage: RepairStage, param: str) -> str:
    table: dict[str, str] = {
        "proportion": "adjust_proportion",
        "size_m": "resize_part",
        "scale": "resize_part",
        "roll": "adjust_placement",
        "offset_m": "adjust_placement",
        "hole_radius_m": "adjust_hole",
        "bore_depth_m": "adjust_hole",
        "roundness": "adjust_profile",
        "taper_ratio": "adjust_taper",
        "seam_depth_m": "adjust_seam",
        "seam_width_m": "adjust_seam",
        "bevel_width_m": "adjust_bevel",
        "chamfer_width_m": "adjust_chamfer",
        "cavity_depth_m": "adjust_cavity",
        "cavity_width_m": "adjust_cavity",
        "color": "set_color",
        "base_color": "set_color",
        "shade_color": "set_color",
        "grain_scale": "set_grain_scale",
        "pattern": "set_pattern",
        "pattern_id": "set_pattern",
        "roughness": "set_roughness",
        "metallic": "set_metallic",
        "texture_set": "swap_texture_set",
        "cage_extrusion_m": "adjust_cage",
        "padding_px": "increase_padding",
        "flip_normal_g": "flip_normal_g",
        "resolution": "increase_bake_resolution",
        "rebake_channels": "rebake_channel",
        "rebind_maps": "rebind_map",
    }
    return table.get(param, _STAGE_DEFAULTS[stage][0][0])


def plan_repair_strategy(
    base_revision: RepairRevision,
    defect: VerificationResult | Violation,
    *,
    allowed_parameters: Mapping[str, Any] | None = None,
    allowed_operations: Sequence[str] | None = None,
    protected_properties: Sequence[ProtectedProperty] = (),
    target: RepairTarget | None = None,
    placement_spec: Mapping[str, Any] | None = None,
    patch_id: str | None = None,
) -> RepairStrategyDecision:
    """Check deterministic solvability in allowed range first; escalate to LLM only for substantive design choices."""
    route = route_root_cause(defect)
    stage = route.stage
    eff_allowed_params = dict(
        allowed_parameters if allowed_parameters is not None else route.default_allowed_parameters
    )
    eff_allowed_ops = tuple(
        allowed_operations if allowed_operations is not None else route.default_allowed_operations
    )

    if isinstance(defect, VerificationResult):
        affected = defect.affected_ids
        defect_id = defect.check_id
        source_name = defect.source
        expected_range = defect.expected_range
        measured_raw = defect.measured
        detail_text = defect.detail
    else:
        affected = defect.elements
        defect_id = defect.code
        source_name = defect.code
        raw_exp = defect.measured.get("expected_range")
        expected_range = dict(raw_exp) if isinstance(raw_exp, Mapping) else None
        measured_raw = defect.measured
        detail_text = defect.expected

    # Check F09 physical reachability for Violation instances.
    if isinstance(defect, Violation) and not reachable(defect):
        return RepairStrategyDecision(
            route=route,
            strategy="unresolvable",
            deterministic_possible=False,
            needs_llm=False,
            reason=f"violation {defect.code!r} is physically unreachable by owner {defect.owned_by.value!r}",
            recommended_upstream_stage="blockout" if stage != "blockout" else None,
        )

    # Resolve concrete target scope.
    eff_target = target
    if eff_target is None:
        parts = _parts_mapping(base_revision.scene)
        inst_map = {item["id"]: str(item.get("part") or "") for item in _instances_list(base_revision.scene)}
        part_ids: list[str] = []
        inst_ids: list[str] = []
        for aid in affected:
            if aid in parts and aid not in part_ids:
                part_ids.append(aid)
            elif aid in inst_map:
                if aid not in inst_ids:
                    inst_ids.append(aid)
                if inst_map[aid] and inst_map[aid] not in part_ids:
                    part_ids.append(inst_map[aid])
        if not part_ids and not inst_ids and affected:
            part_ids = list(affected)
        op_ids: list[str] = []
        surf_regions: list[str] = []
        ch_ids: list[str] = []
        for source_map in (measured_raw, expected_range):
            if not isinstance(source_map, Mapping):
                continue
            for okey in ("operation_id", "op_id", "detail_id"):
                ov = source_map.get(okey)
                if isinstance(ov, str) and ov and ov not in op_ids:
                    op_ids.append(ov)
            for skey in ("wall", "surface", "surface_region", "region"):
                sv = source_map.get(skey)
                if isinstance(sv, str) and sv and sv not in surf_regions:
                    surf_regions.append(sv)
            for ckey in ("channel", "missing_channel"):
                cv = source_map.get(ckey)
                if isinstance(cv, str) and cv and cv not in ch_ids:
                    ch_ids.append(cv)
        eff_target = RepairTarget(
            stage=stage,
            part_ids=tuple(part_ids),
            instance_ids=tuple(inst_ids),
            operation_ids=tuple(op_ids),
            surface_regions=tuple(surf_regions),
            channels=tuple(ch_ids),
        )

    eff_patch_id = patch_id or f"patch_{stage}_{defect_id}_{base_revision.revision_hash[:8]}"
    blob = f"{defect_id} {source_name} {detail_text}".casefold()

    # Check mechanical deterministic shortcuts for Bake & Export first.
    if stage == "export":
        missing_ch = (
            expected_range.get("missing_channel")
            if isinstance(expected_range, Mapping)
            else None
        ) or (
            measured_raw.get("missing_channel")
            if isinstance(measured_raw, Mapping)
            else None
        )
        if missing_ch or "missing_map" in blob or "lost_map" in blob or "missing_channel" in blob:
            channels = (str(missing_ch),) if missing_ch else (eff_target.channels or ("base_color",))
            rebind_target = RepairTarget(
                stage="export",
                part_ids=eff_target.part_ids,
                instance_ids=eff_target.instance_ids,
                channels=channels,
            )
            patch = RepairPatch(
                patch_id=eff_patch_id,
                base_revision_hash=base_revision.revision_hash,
                violation_source=source_name,
                target=rebind_target,
                allowed_parameters=eff_allowed_params,
                allowed_operations=eff_allowed_ops,
                protected_properties=tuple(protected_properties),
                expected_change=f"rebind and repack missing export map channel(s) {list(channels)}",
                cost=PatchCost(estimated_seconds=0.2, estimated_llm_calls=0, estimated_renders=0, cost_units=0.5),
                parameter_updates={"rebind_maps": list(channels)} if "rebind_maps" in eff_allowed_params else {},
                operation_edits=({"op": "rebind_map", "channels": list(channels)},),
                strategy="deterministic",
                source_check_ids=(defect_id,),
            )
            return RepairStrategyDecision(
                route=route,
                strategy="deterministic",
                deterministic_possible=True,
                needs_llm=False,
                reason="missing export map is resolved deterministically by rebinding existing baked channel",
                proposed_patch=patch,
            )

    if stage == "bake":
        if "normal_polarity" in blob or "normal_green" in blob:
            patch = RepairPatch(
                patch_id=eff_patch_id,
                base_revision_hash=base_revision.revision_hash,
                violation_source=source_name,
                target=eff_target,
                allowed_parameters=eff_allowed_params,
                allowed_operations=eff_allowed_ops,
                protected_properties=tuple(protected_properties),
                expected_change="flip normal map green channel polarity to OpenGL +Y and rebake normal",
                cost=PatchCost(estimated_seconds=1.5, estimated_llm_calls=0, estimated_bakes=1, cost_units=2.0),
                parameter_updates={"flip_normal_g": True} if "flip_normal_g" in eff_allowed_params else {},
                operation_edits=({"op": "flip_normal_g", "channels": ["normal"]},),
                strategy="deterministic",
                source_check_ids=(defect_id,),
            )
            return RepairStrategyDecision(
                route=route,
                strategy="deterministic",
                deterministic_possible=True,
                needs_llm=False,
                reason="normal-map green polarity inversion is deterministic without LLM",
                proposed_patch=patch,
            )

    # Discrete placement rolls (F09 integration) when placement_spec provided.
    if stage == "blockout" and placement_spec is not None and "roll" in eff_allowed_params:
        rolls = discrete_rolls(placement_spec)
        if len(rolls) > 1:
            chosen_roll = rolls[1]
            if _value_within_spec(chosen_roll, eff_allowed_params["roll"]):
                patch = RepairPatch(
                    patch_id=eff_patch_id,
                    base_revision_hash=base_revision.revision_hash,
                    violation_source=source_name,
                    target=eff_target,
                    allowed_parameters=eff_allowed_params,
                    allowed_operations=eff_allowed_ops,
                    protected_properties=tuple(protected_properties),
                    expected_change=f"apply declared discrete roll {chosen_roll:.4f} rad",
                    cost=PatchCost(estimated_seconds=0.3, estimated_llm_calls=0, cost_units=1.0),
                    parameter_updates={"roll": chosen_roll},
                    operation_edits=({"op": "adjust_placement", "roll": chosen_roll},),
                    strategy="deterministic",
                    source_check_ids=(defect_id,),
                )
                return RepairStrategyDecision(
                    route=route,
                    strategy="deterministic",
                    deterministic_possible=True,
                    needs_llm=False,
                    reason="declared discrete roll available without calling LLM",
                    proposed_patch=patch,
                )

    # Check if this is explicitly a substantive qualitative design choice (unless a strict numeric target exists).
    is_substantive_choice = any(tok in blob for tok in _SUBSTANTIVE_DESIGN_TOKENS)
    param_name = _pick_parameter_name(defect, route, eff_allowed_params)
    measured_num = _extract_numeric(measured_raw)

    if param_name is not None and expected_range is not None and not is_substantive_choice:
        ok, target_val, solve_reason = _compute_deterministic_target_value(
            expected_range, eff_allowed_params[param_name], measured_num,
        )
        if ok:
            # Verify protected properties don't lock this parameter.
            locked: set[str] = set()
            for prop in protected_properties:
                locked.update(prop.locked_fields)
                if prop.kind == "shape":
                    locked.update(SHAPE_PROTECTED_FIELDS)
            if param_name not in locked:
                op_name = _default_op_for_param(stage, param_name)
                if op_name not in eff_allowed_ops:
                    op_name = eff_allowed_ops[0]
                patch = RepairPatch(
                    patch_id=eff_patch_id,
                    base_revision_hash=base_revision.revision_hash,
                    violation_source=source_name,
                    target=eff_target,
                    allowed_parameters=eff_allowed_params,
                    allowed_operations=eff_allowed_ops,
                    protected_properties=tuple(protected_properties),
                    expected_change=f"set {param_name}={target_val!r} ({solve_reason})",
                    expected_metric_deltas={param_name: target_val},
                    cost=PatchCost(
                        estimated_seconds=0.5 if stage in ("micro", "export") else 1.5,
                        estimated_llm_calls=0,
                        estimated_bakes=1 if stage in ("bake", "micro") else 0,
                        estimated_renders=1 if stage != "export" else 0,
                        cost_units=1.0 if stage in ("micro", "export") else 2.5,
                    ),
                    parameter_updates={param_name: target_val},
                    operation_edits=({"op": op_name, "parameter": param_name, "value": target_val},),
                    strategy="deterministic",
                    source_check_ids=(defect_id,),
                )
                return RepairStrategyDecision(
                    route=route,
                    strategy="deterministic",
                    deterministic_possible=True,
                    needs_llm=False,
                    reason=solve_reason,
                    proposed_patch=patch,
                )
            solve_reason = f"parameter {param_name!r} is locked by protected properties"
    else:
        solve_reason = (
            "substantive form/material design choice required"
            if is_substantive_choice
            else "no deterministic parameter solution available in allowed range"
        )

    # Bake & export faults NEVER escalate to an LLM for creative redesign.
    if stage in ("bake", "export"):
        return RepairStrategyDecision(
            route=route,
            strategy="unresolvable",
            deterministic_possible=False,
            needs_llm=False,
            reason=f"{stage} defect has no creative design choice and could not be solved deterministically: "
            f"{solve_reason}",
            recommended_upstream_stage="secondary" if stage == "bake" else "bake",
        )

    # Otherwise, build a bounded LLM escalation packet (never includes whole plan!).
    bounded = repair_packet(
        scope_id=",".join(eff_target.part_ids or eff_target.instance_ids or ("assembly",)),
        condition=detail_text or defect_id,
        expected=expected_range if expected_range is not None else detail_text,
        measured=measured_raw,
        tolerance=None,
        allowed_fields=sorted(eff_allowed_params.keys()),
    )
    bounded["stage"] = stage
    bounded["base_revision_hash"] = base_revision.revision_hash
    bounded["allowed_operations"] = list(eff_allowed_ops)
    bounded["protected_properties"] = [p.to_dict() for p in protected_properties]
    return RepairStrategyDecision(
        route=route,
        strategy="llm_design",
        deterministic_possible=False,
        needs_llm=True,
        reason=f"escalating to model design choice in stage {stage!r}: {solve_reason}",
        bounded_llm_packet=bounded,
    )


# ---------------------------------------------------------------------------
# 4. Affected Subgraph Calculation & Shared-Design Forking
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AffectedSubgraph:
    """Exact downstream scope impacted by a RepairTarget/RepairPatch across all 5 link types."""

    stage: RepairStage
    affected_parts: tuple[str, ...]
    affected_instances: tuple[str, ...]
    affected_operations: tuple[str, ...]
    affected_selectors: tuple[str, ...]
    affected_surfaces: tuple[str, ...]
    affected_contacts: tuple[str, ...]
    neighbor_instances: tuple[str, ...]
    neighbor_parts: tuple[str, ...]
    affected_maps: tuple[str, ...]
    affected_cameras: tuple[str, ...]
    affected_exports: tuple[str, ...]
    invoked_stages: tuple[RepairStage, ...]
    skipped_stages: tuple[RepairStage, ...]
    shared_design_impacts: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    requires_fork: bool = False
    fork_plan: Mapping[str, str] = field(default_factory=dict)
    untouched_sibling_copies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "affected_parts": list(self.affected_parts),
            "affected_instances": list(self.affected_instances),
            "affected_operations": list(self.affected_operations),
            "affected_selectors": list(self.affected_selectors),
            "affected_surfaces": list(self.affected_surfaces),
            "affected_contacts": list(self.affected_contacts),
            "neighbor_instances": list(self.neighbor_instances),
            "neighbor_parts": list(self.neighbor_parts),
            "affected_maps": list(self.affected_maps),
            "affected_cameras": list(self.affected_cameras),
            "affected_exports": list(self.affected_exports),
            "invoked_stages": list(self.invoked_stages),
            "skipped_stages": list(self.skipped_stages),
            "shared_design_impacts": {k: list(v) for k, v in self.shared_design_impacts.items()},
            "requires_fork": self.requires_fork,
            "fork_plan": dict(self.fork_plan),
            "untouched_sibling_copies": {k: list(v) for k, v in self.untouched_sibling_copies.items()},
        }


def _extract_part_operations(part: Mapping[str, Any]) -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    for key in ("operations", "secondary_operations", "details", "cavities", "bevels", "seams"):
        raw = part.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for idx, item in enumerate(raw):
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("id", str(item.get("id") or f"{key}_{idx}"))
                    ops.append(rec)
        elif isinstance(raw, Mapping):
            for op_id, item in raw.items():
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("id", str(op_id))
                    ops.append(rec)
    return ops


def _extract_part_selectors(part: Mapping[str, Any]) -> list[dict[str, Any]]:
    sels: list[dict[str, Any]] = []
    for key in ("selectors", "surface_regions"):
        raw = part.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for idx, item in enumerate(raw):
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("id", str(item.get("id") or item.get("name") or f"{key}_{idx}"))
                    sels.append(rec)
                elif isinstance(item, str):
                    sels.append({"id": item, "surface": item})
        elif isinstance(raw, Mapping):
            for sid, item in raw.items():
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("id", str(sid))
                    sels.append(rec)
                else:
                    sels.append({"id": str(sid), "surface": str(sid)})
    return sels


def _extract_scene_maps(scene: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in ("maps", "bakes"):
        raw = scene.get(key)
        if isinstance(raw, Mapping):
            for mid, item in raw.items():
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("id", str(mid))
                    out.append(rec)
                else:
                    out.append({"id": str(mid), "channel": str(mid)})
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for idx, item in enumerate(raw):
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("id", str(item.get("id") or f"map_{idx}"))
                    out.append(rec)
    return out


def _extract_scene_cameras(scene: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in ("cameras", "views"):
        raw = scene.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for idx, item in enumerate(raw):
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("view_id", str(item.get("view_id") or item.get("id") or f"view_{idx}"))
                    out.append(rec)
        elif isinstance(raw, Mapping):
            for vid, item in raw.items():
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("view_id", str(vid))
                    out.append(rec)
    return out


def _touched_micro_channels(patch_or_target: RepairPatch | RepairTarget) -> set[str]:
    if isinstance(patch_or_target, RepairTarget):
        return set(patch_or_target.channels) if patch_or_target.channels else {"base_color"}
    target = patch_or_target.target
    if target.channels:
        return set(target.channels)
    channels: set[str] = set()
    keys = set(patch_or_target.parameter_updates.keys())
    ops = {str(op.get("op") or op.get("operation") or "") for op in patch_or_target.operation_edits}
    if keys & {"color", "base_color", "shade_color", "albedo", "tint", "pattern", "pattern_id", "pattern_scale"} or (
        ops & {"set_color", "set_pattern", "swap_texture_set"}
    ):
        channels.add("base_color")
    if keys & {"roughness", "finish", "surface_finish"} or "set_roughness" in ops:
        channels.add("roughness")
    if keys & {"metallic"} or "set_metallic" in ops:
        channels.add("metallic")
    if keys & {"grain_scale", "micro_relief", "micro_amplitude_m", "micro_wavelength_m"} or (
        ops & {"set_grain_scale", "adjust_micro_relief"}
    ):
        channels.update({"normal", "roughness"})
    if keys & {"coatings", "texture_set"} or ops & {"update_coating", "swap_texture_set"}:
        channels.update({"base_color", "roughness"})
    return channels or {"base_color"}


def compute_affected_subgraph(
    scene: Mapping[str, Any],
    patch_or_target: RepairPatch | RepairTarget,
) -> AffectedSubgraph:
    """Trace operations, selectors, contacts, baked maps, and cameras impacted by a patch/target."""
    target = patch_or_target.target if isinstance(patch_or_target, RepairPatch) else patch_or_target
    stage = target.stage
    parts = _parts_mapping(scene)
    instances = _instances_list(scene)
    inst_to_part: dict[str, str] = {
        str(item["id"]): str(item.get("part") or "") for item in instances if item.get("id")
    }
    part_to_insts: dict[str, list[str]] = {}
    for iid, pid in inst_to_part.items():
        part_to_insts.setdefault(pid, []).append(iid)
    for pid in part_to_insts:
        part_to_insts[pid].sort()

    # 1. Resolve directly affected parts and instances + shared design impact vs single-copy fork.
    affected_parts: set[str] = set(target.part_ids)
    affected_instances: set[str] = set(target.instance_ids)
    for iid in list(affected_instances):
        if iid in inst_to_part and inst_to_part[iid]:
            affected_parts.add(inst_to_part[iid])

    shared_design_impacts: dict[str, tuple[str, ...]] = {}
    fork_plan: dict[str, str] = {}
    untouched_siblings: dict[str, tuple[str, ...]] = {}
    requires_fork = False

    if target.isolate_instance:
        # Single-copy isolation: explicitly separate targeted instances from any shared design.
        isolated_parts: set[str] = set()
        for iid in sorted(target.instance_ids):
            pid = inst_to_part.get(iid, "")
            if not pid:
                continue
            copies = tuple(part_to_insts.get(pid, ()))
            if len(copies) > 1:
                siblings = tuple(c for c in copies if c not in target.instance_ids)
                if siblings:
                    requires_fork = True
                    forked_pid = f"{pid}__fork_{iid}"
                    fork_plan[iid] = forked_pid
                    untouched_siblings[pid] = siblings
                    isolated_parts.add(forked_pid)
                else:
                    isolated_parts.add(pid)
            else:
                isolated_parts.add(pid)
        if isolated_parts:
            # Keep original part IDs only if not forked; include forked IDs in affected_parts.
            affected_parts = isolated_parts | {
                p for p in affected_parts if not any(inst_to_part.get(i) == p for i in fork_plan)
            }
        affected_instances = set(target.instance_ids)
    else:
        # Shared-design edit: expand to ALL copies of every affected shared design and surface them explicitly.
        for pid in sorted(affected_parts):
            copies = tuple(part_to_insts.get(pid, ()))
            if copies:
                affected_instances.update(copies)
            if len(copies) > 1:
                shared_design_impacts[pid] = copies

    # If target named neither parts nor instances (e.g. assembly-wide blockout), fall back to all parts/instances.
    if not affected_parts and not affected_instances:
        if stage == "blockout":
            affected_parts = set(parts.keys())
            affected_instances = set(inst_to_part.keys())
        elif stage in ("bake", "export") and target.channels:
            # Narrow to parts owning maps in those channels.
            for m in _extract_scene_maps(scene):
                if str(m.get("channel") or "") in target.channels and m.get("part"):
                    affected_parts.add(str(m["part"]))
            for pid in affected_parts:
                affected_instances.update(part_to_insts.get(pid, ()))

    # Map forked part IDs back to their template part for operation/surface lookup.
    lookup_parts: set[str] = set()
    for pid in affected_parts:
        if pid in parts:
            lookup_parts.add(pid)
        elif "__fork_" in pid:
            base_pid = pid.split("__fork_", 1)[0]
            if base_pid in parts:
                lookup_parts.add(base_pid)

    # 2. Trace operations, walls/surfaces, and selectors (only for geometry-bearing stages).
    affected_ops: set[str] = set(target.operation_ids)
    affected_surfaces: set[str] = set(target.surface_regions)
    affected_selectors: set[str] = set()

    if stage in ("blockout", "primary", "secondary"):
        for pid in sorted(lookup_parts):
            part = parts[pid]
            part_ops = _extract_part_operations(part)
            op_by_id = {str(o["id"]): o for o in part_ops}

            # Seed ops if targeting surfaces or whole part.
            if not target.operation_ids and not target.surface_regions:
                affected_ops.update(op_by_id.keys())
            else:
                for oid, op in op_by_id.items():
                    surf = str(op.get("surface") or op.get("region") or op.get("wall") or "")
                    if oid in affected_ops or (surf and surf in affected_surfaces):
                        affected_ops.add(oid)
                        if surf:
                            affected_surfaces.add(surf)
                        wall = op.get("wall")
                        if isinstance(wall, str) and wall:
                            affected_surfaces.add(wall)
                        for extra_s in op.get("adjacent_surfaces", ()):
                            if isinstance(extra_s, str) and extra_s:
                                affected_surfaces.add(extra_s)

            # Transitive closure over operation dependencies (depends_on / parent_op).
            changed = True
            while changed:
                changed = False
                for oid, op in op_by_id.items():
                    deps = set(op.get("depends_on") or ())
                    parent_op = op.get("parent_op")
                    if isinstance(parent_op, str) and parent_op:
                        deps.add(parent_op)
                    if oid not in affected_ops and (deps & affected_ops):
                        affected_ops.add(oid)
                        changed = True
                        for skey in ("surface", "region", "wall"):
                            sv = op.get(skey)
                            if isinstance(sv, str) and sv:
                                affected_surfaces.add(sv)

            # Trace selectors referencing affected operations or surfaces.
            for sel in _extract_part_selectors(part):
                sid = str(sel["id"])
                s_surf = str(sel.get("surface") or sel.get("wall") or "")
                s_op = str(sel.get("operation") or sel.get("op_id") or "")
                if (
                    stage in ("blockout", "primary")
                    or (s_surf and s_surf in affected_surfaces)
                    or (s_op and s_op in affected_ops)
                    or (not target.operation_ids and not target.surface_regions)
                ):
                    affected_selectors.add(f"{pid}:{sid}" if ":" not in sid else sid)
    elif stage == "micro":
        # Micro edits never invalidate geometry operations or geometric selectors; only surface regions if named.
        affected_ops = set(target.operation_ids)

    # 3. Trace contacts / joints & neighbor instances (ONLY for geometry/placement stages!).
    affected_contacts: set[str] = set()
    neighbor_instances: set[str] = set()
    neighbor_parts: set[str] = set()

    if stage in ("blockout", "primary", "secondary"):
        for contact in _joints_and_contacts(scene):
            cid = str(contact["id"])
            ends = _contact_endpoints(contact)
            end_insts = {inst for inst, _ in ends}
            end_surfs = {surf for _, surf in ends if surf}
            contact_walls = {
                str(w)
                for w in (
                    contact.get("wall"),
                    contact.get("surface"),
                    *(contact.get("adjacent_surfaces") or ()),
                )
                if isinstance(w, str) and w
            }
            touches_instance = bool(end_insts & affected_instances)
            touches_part = bool(
                {inst_to_part.get(i, "") for i in end_insts} & (affected_parts | lookup_parts)
            ) and not target.isolate_instance
            touches_surface = bool((end_surfs | contact_walls) & affected_surfaces)

            # For localized secondary edits on specific surface(s)/wall(s), avoid pulling in
            # unrelated contacts anchored explicitly on other non-adjacent surfaces of the part.
            if stage == "secondary" and affected_surfaces and (touches_instance or touches_part):
                inst_surfs = {
                    surf
                    for inst, surf in ends
                    if surf
                    and (
                        inst in affected_instances
                        or inst_to_part.get(inst, "") in (affected_parts | lookup_parts)
                    )
                }
                has_explicit_surface_binding = bool(inst_surfs or contact_walls)
                contact_hit = touches_surface or not has_explicit_surface_binding
            else:
                contact_hit = touches_instance or touches_part or (
                    touches_surface and (touches_instance or not end_insts)
                )

            if contact_hit:
                affected_contacts.add(cid)
                for inst in end_insts - affected_instances:
                    neighbor_instances.add(inst)
                    np = inst_to_part.get(inst)
                    if np:
                        neighbor_parts.add(np)

    # 4. Trace affected baked maps (aligned with F06 invalidates() + F25 per-channel cache).
    affected_maps: set[str] = set()
    scene_maps = _extract_scene_maps(scene)
    if stage == "export":
        # Export repairs NEVER invalidate baked maps; they only rebind/repack export outputs.
        affected_maps = set()
    elif stage == "bake":
        req_channels = set(target.channels)
        if req_channels & {"ao", "roughness", "metallic"}:
            req_channels.add("orm")
        for m in scene_maps:
            mid = str(m["id"])
            m_part = str(m.get("part") or "")
            m_ch = str(m.get("channel") or "")
            part_match = not affected_parts or not m_part or m_part in (affected_parts | lookup_parts)
            ch_match = not req_channels or not m_ch or m_ch in req_channels
            if part_match and ch_match:
                affected_maps.add(mid)
    elif stage == "micro":
        touched_channels = _touched_micro_channels(patch_or_target)
        if touched_channels & {"roughness", "metallic"}:
            touched_channels.add("orm")
        # Confirm via F06 invalidates("colour") that maps/renders are in scope, never geometry.
        _ = cache_invalidates("colour")
        for m in scene_maps:
            mid = str(m["id"])
            m_part = str(m.get("part") or "")
            m_ch = str(m.get("channel") or "")
            part_match = not affected_parts or not m_part or m_part in (affected_parts | lookup_parts)
            ch_match = not m_ch or m_ch in touched_channels
            if part_match and ch_match:
                affected_maps.add(mid)
    else:
        # blockout / primary / secondary invalidate maps on affected parts + AO on neighbor parts.
        inv_kind = "placement" if stage == "blockout" else "profile"
        _ = cache_invalidates(inv_kind)
        for m in scene_maps:
            mid = str(m["id"])
            m_part = str(m.get("part") or "")
            m_ch = str(m.get("channel") or "")
            if not m_part or m_part in (affected_parts | lookup_parts):
                affected_maps.add(mid)
            elif m_part in neighbor_parts and m_ch in ("ao", "orm", "contact_ao"):
                affected_maps.add(mid)

    # 5. Trace affected review cameras.
    affected_cameras: set[str] = set()
    cam_watch_ids = affected_instances | affected_parts | lookup_parts | affected_surfaces | neighbor_instances
    cam_watch_contacts = affected_contacts
    for cam in _extract_scene_cameras(scene):
        vid = str(cam["view_id"])
        targets_in_cam: set[str] = set()
        for ckey in ("target_ids", "visible_instances", "visible_parts", "visible_surfaces", "contacts"):
            vals = cam.get(ckey)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                targets_in_cam.update(str(v) for v in vals)
        if not targets_in_cam:
            # Overview cameras with no explicit filter see the whole assembly unless export-only.
            if stage != "export":
                affected_cameras.add(vid)
        elif (targets_in_cam & cam_watch_ids) or (targets_in_cam & cam_watch_contacts):
            affected_cameras.add(vid)

    # 6. Exports affected.
    affected_exports: set[str] = set()
    raw_exports = scene.get("exports")
    if isinstance(raw_exports, Mapping):
        affected_exports.update(str(k) for k in raw_exports.keys())
    elif stage == "export":
        affected_exports.add("glb")

    # 7. Determine exact stages to invoke vs skip.
    has_maps = bool(scene_maps) or stage == "bake"
    has_exports = bool(raw_exports) or stage == "export"
    invoked: list[RepairStage] = []
    if stage == "blockout":
        invoked.extend(["blockout", "primary", "secondary"])
        if has_maps:
            invoked.append("bake")
        if has_exports:
            invoked.append("export")
    elif stage == "primary":
        invoked.append("primary")
        if any(_extract_part_operations(parts[p]) for p in lookup_parts):
            invoked.append("secondary")
        if has_maps:
            invoked.append("bake")
        if has_exports:
            invoked.append("export")
    elif stage == "secondary":
        invoked.append("secondary")
        if has_maps and affected_maps:
            invoked.append("bake")
        if has_exports:
            invoked.append("export")
    elif stage == "micro":
        # CRITICAL: micro NEVER invokes blockout (planner), primary, or secondary (geometry)!
        invoked.append("micro")
        if affected_maps:
            invoked.append("bake")
        if has_exports:
            invoked.append("export")
    elif stage == "bake":
        invoked.append("bake")
        if has_exports:
            invoked.append("export")
    elif stage == "export":
        invoked.append("export")

    invoked_tuple = tuple(invoked)
    skipped_tuple = tuple(s for s in ALL_STAGES if s not in invoked_tuple)

    return AffectedSubgraph(
        stage=stage,
        affected_parts=tuple(sorted(affected_parts)),
        affected_instances=tuple(sorted(affected_instances)),
        affected_operations=tuple(sorted(affected_ops)),
        affected_selectors=tuple(sorted(affected_selectors)),
        affected_surfaces=tuple(sorted(affected_surfaces)),
        affected_contacts=tuple(sorted(affected_contacts)),
        neighbor_instances=tuple(sorted(neighbor_instances)),
        neighbor_parts=tuple(sorted(neighbor_parts)),
        affected_maps=tuple(sorted(affected_maps)),
        affected_cameras=tuple(sorted(affected_cameras)),
        affected_exports=tuple(sorted(affected_exports)),
        invoked_stages=invoked_tuple,
        skipped_stages=skipped_tuple,
        shared_design_impacts=shared_design_impacts,
        requires_fork=requires_fork,
        fork_plan=fork_plan,
        untouched_sibling_copies=untouched_siblings,
    )


def fork_instance_design(
    scene: Mapping[str, Any],
    instance_id: str,
    *,
    new_part_id: str | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Explicitly separate one instance from its shared design without altering sibling copies.

    Returns ``(new_scene, original_part_id, forked_part_id)``.
    """
    updated = copy.deepcopy(dict(scene))
    instances = _instances_list(updated)
    inst_record = next((i for i in instances if str(i.get("id")) == instance_id), None)
    if inst_record is None:
        raise LocalRepairError(f"cannot fork unknown instance {instance_id!r}")
    orig_part_id = str(inst_record.get("part") or "")
    if not orig_part_id:
        raise LocalRepairError(f"instance {instance_id!r} has no bound part design")
    parts = _parts_mapping(updated)
    if orig_part_id not in parts:
        raise LocalRepairError(f"instance {instance_id!r} references missing part design {orig_part_id!r}")

    forked_id = new_part_id or f"{orig_part_id}__fork_{instance_id}"
    if forked_id in parts:
        raise LocalRepairError(f"forked part id {forked_id!r} already exists in scene")

    cloned_part = copy.deepcopy(parts[orig_part_id])
    cloned_part["part_id"] = forked_id
    if "id" in cloned_part:
        cloned_part["id"] = forked_id
    cloned_part["forked_from"] = orig_part_id
    cloned_part["forked_for_instance"] = instance_id

    raw_parts = updated.get("parts")
    if isinstance(raw_parts, dict):
        raw_parts[forked_id] = cloned_part
    elif isinstance(raw_parts, list):
        raw_parts.append(cloned_part)
    else:
        updated["parts"] = {orig_part_id: copy.deepcopy(parts[orig_part_id]), forked_id: cloned_part}

    # Rebind ONLY ``instance_id`` in both top-level and plan instance tables.
    for container in (updated, updated.get("plan")):
        if not isinstance(container, dict):
            continue
        raw_insts = container.get("instances")
        if isinstance(raw_insts, list):
            for item in raw_insts:
                if isinstance(item, dict) and str(item.get("id")) == instance_id:
                    item["part"] = forked_id
        elif isinstance(raw_insts, dict) and instance_id in raw_insts:
            entry = raw_insts[instance_id]
            if isinstance(entry, dict):
                entry["part"] = forked_id

    # Clone any part-specific baked maps for the forked design so sibling maps stay intact.
    raw_maps = updated.get("maps")
    if isinstance(raw_maps, dict):
        for mid, mdata in list(raw_maps.items()):
            if isinstance(mdata, dict) and str(mdata.get("part") or "") == orig_part_id:
                new_mid = f"{forked_id}:{mdata.get('channel', mid)}"
                if new_mid not in raw_maps:
                    cloned_map = copy.deepcopy(mdata)
                    cloned_map["part"] = forked_id
                    cloned_map["forked_from"] = mid
                    raw_maps[new_mid] = cloned_map

    return updated, orig_part_id, forked_id


# ---------------------------------------------------------------------------
# 5. Candidate Evaluation & Non-Compensatory Comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Comparable evaluation snapshot for baseline or one candidate revision."""

    candidate_id: str
    revision_hash: str
    results: tuple[VerificationResult, ...]
    views_evaluated: tuple[str, ...]
    aesthetic_score: float = 0.0
    cost_units: float = 0.0

    @property
    def check_ids(self) -> frozenset[str]:
        return frozenset(r.check_id for r in self.results)

    @property
    def view_set(self) -> frozenset[str]:
        return frozenset(self.views_evaluated)

    def by_check(self) -> dict[str, VerificationResult]:
        return {r.check_id: r for r in self.results}

    def mandatory_failures(self) -> tuple[VerificationResult, ...]:
        return tuple(r for r in self.results if r.required and r.status == "fail")

    def mandatory_unverified(self) -> tuple[VerificationResult, ...]:
        return tuple(r for r in self.results if r.required and r.status == "unverified")

    def preference_score(self) -> float:
        """Combine explicit aesthetic score with optional preference check pass fraction."""
        pref = [r for r in self.results if not r.required]
        if not pref:
            return float(self.aesthetic_score)
        passed = sum(1 for r in pref if r.status == "pass") / len(pref)
        if self.aesthetic_score > 0.0:
            return 0.5 * float(self.aesthetic_score) + 0.5 * passed
        return passed


@dataclass(frozen=True, slots=True)
class CandidateComparison:
    """Outcome of comparing candidates against baseline on identical checks and views."""

    winner_id: str | None
    selected_over_baseline: bool
    reason: str
    rejected_reasons: Mapping[str, RollbackReason]
    mandatory_regressions: Mapping[str, tuple[str, ...]]
    preference_deltas: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner_id": self.winner_id,
            "selected_over_baseline": self.selected_over_baseline,
            "reason": self.reason,
            "rejected_reasons": {k: v.value for k, v in self.rejected_reasons.items()},
            "mandatory_regressions": {k: list(v) for k, v in self.mandatory_regressions.items()},
            "preference_deltas": dict(self.preference_deltas),
        }


def compare_candidates(
    baseline: CandidateEvaluation,
    candidates: Sequence[CandidateEvaluation],
    *,
    min_preference_improvement: float = 0.05,
    strict_comparable: bool = True,
    target_check_ids: Sequence[str] = (),
) -> CandidateComparison:
    """Compare candidates on identical check & view sets; mandatory faults cannot be compensated by aesthetics."""
    if min_preference_improvement <= 0.0 or not math.isfinite(min_preference_improvement):
        raise LocalRepairError("min_preference_improvement must be a positive finite float")

    base_checks = baseline.check_ids
    base_views = baseline.view_set
    base_map = baseline.by_check()
    base_mand_fail = len(baseline.mandatory_failures())
    base_mand_unver = len(baseline.mandatory_unverified())
    base_pref = baseline.preference_score()

    rejected: dict[str, RollbackReason] = {}
    regressions_map: dict[str, tuple[str, ...]] = {}
    pref_deltas: dict[str, float] = {}
    eligible: list[tuple[tuple[int, int, float, float, int], CandidateEvaluation]] = []

    for order, cand in enumerate(candidates):
        # 1. Identical check set and camera view set check.
        if cand.check_ids != base_checks or cand.view_set != base_views:
            if strict_comparable:
                raise IncomparableCandidateError(
                    f"candidate {cand.candidate_id!r} was not evaluated on identical checks/views: "
                    f"checks diff={sorted(cand.check_ids ^ base_checks)}, "
                    f"views diff={sorted(cand.view_set ^ base_views)}"
                )
            rejected[cand.candidate_id] = RollbackReason.INCOMPARABLE_EVALUATION
            continue

        cand_map = cand.by_check()
        # 2. Hard Gate: ZERO mandatory regression permitted (even if original defect is fixed or aesthetics are 1.0!).
        regressed: list[str] = []
        for cid, base_res in base_map.items():
            if not base_res.required:
                continue
            cand_res = cand_map[cid]
            if base_res.status == "pass" and cand_res.status != "pass":
                regressed.append(cid)
            elif base_res.status == "unverified" and cand_res.status == "fail":
                regressed.append(cid)
        if regressed:
            regressions_map[cand.candidate_id] = tuple(sorted(regressed))
            rejected[cand.candidate_id] = RollbackReason.MANDATORY_REGRESSION
            continue

        cand_mand_fail = len(cand.mandatory_failures())
        cand_mand_unver = len(cand.mandatory_unverified())
        delta_pref = cand.preference_score() - base_pref
        pref_deltas[cand.candidate_id] = round(delta_pref, 6)

        # 3. Mandatory improvement strictly dominates aesthetics.
        mandatory_improved = (cand_mand_fail, cand_mand_unver) < (base_mand_fail, base_mand_unver)
        mandatory_worse = (cand_mand_fail, cand_mand_unver) > (base_mand_fail, base_mand_unver)
        if mandatory_worse:
            rejected[cand.candidate_id] = RollbackReason.MANDATORY_REGRESSION
            continue

        # If specific mandatory target checks were requested and none improved, ensure we don't accept noise.
        if target_check_ids and not mandatory_improved:
            mandatory_targets = [
                cid for cid in target_check_ids if cid in base_map and base_map[cid].required
            ]
            if mandatory_targets and all(cand_map[cid].status != "pass" for cid in mandatory_targets):
                rejected[cand.candidate_id] = RollbackReason.ORIGINAL_DEFECT_UNRESOLVED
                continue

        # 4. Preference-only improvement must exceed minimum noticeable threshold.
        if not mandatory_improved and delta_pref < min_preference_improvement - 1e-12:
            rejected[cand.candidate_id] = RollbackReason.BELOW_IMPROVEMENT_THRESHOLD
            continue

        # Strict lexicographic key: fewer mandatory fails, fewer mandatory unverified, higher preference, lower cost.
        sort_key = (
            cand_mand_fail,
            cand_mand_unver,
            -round(cand.preference_score(), 6),
            round(cand.cost_units, 6),
            order,
        )
        eligible.append((sort_key, cand))

    if not eligible:
        return CandidateComparison(
            winner_id=None,
            selected_over_baseline=False,
            reason="no candidate beat baseline without mandatory regression or below threshold",
            rejected_reasons=rejected,
            mandatory_regressions=regressions_map,
            preference_deltas=pref_deltas,
        )

    eligible.sort(key=lambda item: item[0])
    winner = eligible[0][1]
    return CandidateComparison(
        winner_id=winner.candidate_id,
        selected_over_baseline=True,
        reason=f"selected candidate {winner.candidate_id!r} with strict mandatory dominance",
        rejected_reasons=rejected,
        mandatory_regressions=regressions_map,
        preference_deltas=pref_deltas,
    )


# ---------------------------------------------------------------------------
# 6. Publication Status Non-Transfer & Revision Store
# ---------------------------------------------------------------------------


def derive_revision_publication_status(
    results: Sequence[VerificationResult],
    *,
    unresolved_requirements: Sequence[VerificationResult] = (),
    technical_error: bool = False,
) -> PublicationStatus:
    """Compute a revision's own PublicationStatus solely from its own checks (NEVER inherited from parent)."""
    if technical_error:
        return "failed"
    all_checks = list(results) + list(unresolved_requirements)
    if not all_checks:
        return "unverified"
    mandatory = [r for r in all_checks if r.required]
    if any(r.status == "fail" for r in mandatory):
        return "rejected"
    if any(r.status == "unverified" for r in mandatory):
        return "unverified"
    if not mandatory:
        # Without any verified mandatory checks, do not silently claim acceptance if anything failed.
        if any(r.status == "fail" for r in all_checks):
            return "rejected"
        return "unverified"
    return "accepted"


def to_publication_local_repair_block(outcome: RepairSessionOutcome) -> dict[str, Any]:
    """Build a JSON-serializable ``local_repair`` report block wired into assembly_publication."""
    unresolved_mandatory = [
        r.to_dict() for r in outcome.unresolved_requirements if r.required
    ]
    return {
        "stop_reason": outcome.stop_reason.value,
        "status": outcome.publication_status,
        "current_revision_hash": outcome.current_revision.revision_hash,
        "last_accepted_revision_hash": (
            outcome.last_accepted_revision.revision_hash
            if outcome.last_accepted_revision is not None
            else None
        ),
        "failed_attempt_revision_hash": (
            outcome.failed_attempt_revision.revision_hash
            if outcome.failed_attempt_revision is not None
            else None
        ),
        "unresolved_mandatory": unresolved_mandatory,
        "unresolved_requirements": [r.to_dict() for r in outcome.unresolved_requirements],
        "attempts": len(outcome.attempt_log),
        "total_cost_units": outcome.total_cost_units,
        "total_elapsed_seconds": outcome.total_elapsed_seconds,
    }


class RevisionStore:
    """Immutable append-only store of scene revisions preserving last accepted and intermediate snapshots."""

    def __init__(self, initial_revision: RepairRevision) -> None:
        self._revisions: dict[str, RepairRevision] = {initial_revision.revision_hash: initial_revision}
        self._order: list[str] = [initial_revision.revision_hash]
        self._head_hash: str = initial_revision.revision_hash
        self._last_accepted_hash: str | None = (
            initial_revision.revision_hash if initial_revision.publication_status == "accepted" else None
        )
        self._counter: int = 1

    @property
    def head(self) -> RepairRevision:
        return self._revisions[self._head_hash]

    @property
    def last_accepted(self) -> RepairRevision | None:
        if self._last_accepted_hash is None:
            return None
        return self._revisions[self._last_accepted_hash]

    def get(self, revision_hash: str) -> RepairRevision | None:
        return self._revisions.get(revision_hash)

    def all_revisions(self) -> tuple[RepairRevision, ...]:
        return tuple(self._revisions[h] for h in self._order)

    def next_revision_id(self, prefix: str = "rev") -> str:
        rid = f"{prefix}_{self._counter:04d}"
        self._counter += 1
        return rid

    def record_candidate(self, revision: RepairRevision, *, promote_to_head: bool) -> RepairRevision:
        """Persist a revision without mutating any existing revision; promote to HEAD only if accepted."""
        self._revisions[revision.revision_hash] = revision
        if revision.revision_hash not in self._order:
            self._order.append(revision.revision_hash)
        if promote_to_head:
            self._head_hash = revision.revision_hash
            if revision.publication_status == "accepted":
                self._last_accepted_hash = revision.revision_hash
        return revision


# ---------------------------------------------------------------------------
# 7. Isolated Revision Execution, Tiered Verification, Attempt Log & Loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TierExecutionRecord:
    """Audit record for one verification tier during patch evaluation."""

    tier: VerificationTier
    ran: bool
    skipped_reason: str | None = None
    duration_s: float = 0.0
    cost_units: float = 0.0
    checks_run: tuple[str, ...] = ()
    mandatory_failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "ran": self.ran,
            "skipped_reason": self.skipped_reason,
            "duration_s": self.duration_s,
            "cost_units": self.cost_units,
            "checks_run": list(self.checks_run),
            "mandatory_failures": list(self.mandatory_failures),
        }


@dataclass(frozen=True, slots=True)
class AttemptLogEntry:
    """One recorded repair or user-edit attempt with rollback reason and structural/measurement digests."""

    attempt_index: int
    patch_id: str
    base_revision_hash: str
    candidate_revision_hash: str | None
    defect_key: str
    stage: RepairStage
    strategy: str
    accepted: bool
    rollback_reason: RollbackReason | None
    detail: str
    structural_signature: str
    measurement_signature: str
    tiers_executed: tuple[TierExecutionRecord, ...]
    invoked_stages: tuple[RepairStage, ...]
    cost_units: float
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_index": self.attempt_index,
            "patch_id": self.patch_id,
            "base_revision_hash": self.base_revision_hash,
            "candidate_revision_hash": self.candidate_revision_hash,
            "defect_key": self.defect_key,
            "stage": self.stage,
            "strategy": self.strategy,
            "accepted": self.accepted,
            "rollback_reason": self.rollback_reason.value if self.rollback_reason is not None else None,
            "detail": self.detail,
            "structural_signature": self.structural_signature,
            "measurement_signature": self.measurement_signature,
            "tiers_executed": [t.to_dict() for t in self.tiers_executed],
            "invoked_stages": list(self.invoked_stages),
            "cost_units": self.cost_units,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class RepairBudget:
    """Hard resource and convergence caps for the local repair loop."""

    max_candidates_per_round: int = 3
    max_repeats_per_defect: int = 2
    max_total_attempts: int = 8
    max_total_cost_units: float = 100.0
    max_total_seconds: float = 120.0
    max_no_progress_steps: int = 2
    min_preference_improvement: float = 0.05

    def __post_init__(self) -> None:
        if self.max_candidates_per_round < 1:
            raise LocalRepairError("max_candidates_per_round must be >= 1")
        if self.max_repeats_per_defect < 1:
            raise LocalRepairError("max_repeats_per_defect must be >= 1")
        if self.max_total_attempts < 1:
            raise LocalRepairError("max_total_attempts must be >= 1")
        if self.max_total_cost_units <= 0 or not math.isfinite(self.max_total_cost_units):
            raise LocalRepairError("max_total_cost_units must be positive and finite")
        if self.max_total_seconds <= 0 or not math.isfinite(self.max_total_seconds):
            raise LocalRepairError("max_total_seconds must be positive and finite")
        if self.max_no_progress_steps < 1:
            raise LocalRepairError("max_no_progress_steps must be >= 1")
        if self.min_preference_improvement <= 0 or not math.isfinite(self.min_preference_improvement):
            raise LocalRepairError("min_preference_improvement must be positive and finite")


StageExecutorFn = Callable[[dict[str, Any], RepairPatch, AffectedSubgraph], dict[str, Any]]
TierCheckFn = Callable[
    [RepairRevision, RepairRevision, RepairPatch, AffectedSubgraph],
    Sequence[VerificationResult],
]
TierExpensiveFn = Callable[
    [RepairRevision, RepairRevision, RepairPatch, AffectedSubgraph],
    tuple[Sequence[VerificationResult], Sequence[str], float],
]


@dataclass(frozen=True, slots=True)
class StageExecutors:
    """Optional stage callbacks; ONLY stages in ``subgraph.invoked_stages`` are ever called."""

    blockout: StageExecutorFn | None = None
    primary: StageExecutorFn | None = None
    secondary: StageExecutorFn | None = None
    micro: StageExecutorFn | None = None
    bake: StageExecutorFn | None = None
    export: StageExecutorFn | None = None

    def get(self, stage: RepairStage) -> StageExecutorFn | None:
        return getattr(self, stage)


@dataclass(frozen=True, slots=True)
class TieredVerifiers:
    """Pluggable tiered verification callbacks run in strict cheap -> neighbor -> expensive order."""

    tier1_local: TierCheckFn | None = None
    tier2_neighbor: TierCheckFn | None = None
    tier3_expensive: TierExpensiveFn | None = None


@dataclass(frozen=True, slots=True)
class PatchExecutionOutcome:
    """Complete result of executing one RepairPatch in an isolated revision."""

    accepted: bool
    patch: RepairPatch
    subgraph: AffectedSubgraph
    candidate_revision: RepairRevision | None
    active_revision: RepairRevision
    rollback_reason: RollbackReason | None
    detail: str
    tiers_executed: tuple[TierExecutionRecord, ...]
    invoked_stages: tuple[RepairStage, ...]
    log_entry: AttemptLogEntry
    comparison: CandidateComparison | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "patch": self.patch.to_dict(),
            "subgraph": self.subgraph.to_dict(),
            "candidate_revision": (
                self.candidate_revision.to_summary_dict() if self.candidate_revision is not None else None
            ),
            "active_revision": self.active_revision.to_summary_dict(),
            "rollback_reason": self.rollback_reason.value if self.rollback_reason is not None else None,
            "detail": self.detail,
            "tiers_executed": [t.to_dict() for t in self.tiers_executed],
            "invoked_stages": list(self.invoked_stages),
            "log_entry": self.log_entry.to_dict(),
            "comparison": self.comparison.to_dict() if self.comparison is not None else None,
        }


@dataclass(frozen=True, slots=True)
class RepairSessionOutcome:
    """Final outcome of a bounded cross-pass local repair loop."""

    stop_reason: LoopStopReason
    current_revision: RepairRevision
    last_accepted_revision: RepairRevision | None
    failed_attempt_revision: RepairRevision | None
    unresolved_requirements: tuple[VerificationResult, ...]
    attempt_log: tuple[AttemptLogEntry, ...]
    total_cost_units: float
    total_elapsed_seconds: float
    publication_status: PublicationStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "stop_reason": self.stop_reason.value,
            "current_revision": self.current_revision.to_summary_dict(),
            "last_accepted_revision": (
                self.last_accepted_revision.to_summary_dict()
                if self.last_accepted_revision is not None
                else None
            ),
            "failed_attempt_revision": (
                self.failed_attempt_revision.to_summary_dict()
                if self.failed_attempt_revision is not None
                else None
            ),
            "unresolved_requirements": [r.to_dict() for r in self.unresolved_requirements],
            "attempt_log": [e.to_dict() for e in self.attempt_log],
            "total_cost_units": self.total_cost_units,
            "total_elapsed_seconds": self.total_elapsed_seconds,
            "publication_status": self.publication_status,
        }


def _apply_default_stage_mutation(
    scene: dict[str, Any],
    stage: RepairStage,
    patch: RepairPatch,
    subgraph: AffectedSubgraph,
) -> dict[str, Any]:
    """Canonical in-memory state applier for one stage when no custom stage callback is supplied."""
    if stage != patch.target.stage:
        # Downstream invalidation stages refresh digests/metadata on affected items only.
        if stage == "bake" and subgraph.affected_maps:
            raw_maps = scene.get("maps")
            if isinstance(raw_maps, dict):
                for mid in subgraph.affected_maps:
                    entry = raw_maps.get(mid)
                    if isinstance(entry, dict):
                        entry["rebaked_by_patch"] = patch.patch_id
                        entry["revision_tag"] = _sha256_obj({
                            "mid": mid,
                            "patch": patch.patch_id,
                            "params": dict(patch.parameter_updates),
                        })[:12]
        elif stage == "export" and subgraph.affected_exports:
            raw_exports = scene.get("exports")
            if isinstance(raw_exports, dict):
                for eid in subgraph.affected_exports:
                    entry = raw_exports.get(eid)
                    if isinstance(entry, dict):
                        entry["reexported_by_patch"] = patch.patch_id
        return scene

    # Apply target-stage parameter updates and operation edits strictly to affected targets.
    if stage == "blockout":
        plan = scene.setdefault("plan", {})
        if isinstance(plan, dict):
            for k, v in patch.parameter_updates.items():
                if subgraph.affected_parts:
                    for pid in subgraph.affected_parts:
                        p = _get_part_mut(scene, pid)
                        p[k] = v
                else:
                    plan[k] = v
    elif stage == "primary":
        for pid in subgraph.affected_parts:
            p = _get_part_mut(scene, pid)
            geom = p.setdefault("geometry", {})
            if isinstance(geom, dict):
                for k, v in patch.parameter_updates.items():
                    geom[k] = v
            for op in patch.operation_edits:
                p.setdefault("base_operations", []).append(dict(op))
    elif stage == "secondary":
        for pid in subgraph.affected_parts:
            p = _get_part_mut(scene, pid)
            for k, v in patch.parameter_updates.items():
                if subgraph.affected_operations:
                    updated_any = False
                    for list_key in ("operations", "secondary_operations", "details", "cavities", "bevels", "seams"):
                        items = p.get(list_key)
                        if isinstance(items, list):
                            for item in items:
                                if isinstance(item, dict) and str(item.get("id") or "") in subgraph.affected_operations:
                                    item[k] = v
                                    updated_any = True
                    if not updated_any:
                        p.setdefault("secondary_params", {})[k] = v
                else:
                    p.setdefault("secondary_params", {})[k] = v
            for op in patch.operation_edits:
                op_name = str(op.get("op") or op.get("operation") or "")
                if op_name in (
                    "add_region_detail",
                    "inset",
                    "edge_bevel",
                    "extrude_faces",
                    "cavity_recess",
                    "seam_groove",
                ):
                    details = p.setdefault("details", [])
                    if isinstance(details, list):
                        details.append(dict(op))
    elif stage == "micro":
        for pid in subgraph.affected_parts:
            p = _get_part_mut(scene, pid)
            mat = p.setdefault("material", {})
            if isinstance(mat, dict):
                for k, v in patch.parameter_updates.items():
                    mat[k] = v
            for op in patch.operation_edits:
                if "parameter" in op and "value" in op and isinstance(mat, dict):
                    mat[str(op["parameter"])] = op["value"]
                elif "updates" in op and isinstance(op["updates"], Mapping) and isinstance(mat, dict):
                    for uk, uv in op["updates"].items():
                        mat[str(uk)] = uv
    elif stage == "bake":
        raw_maps = scene.setdefault("maps", {})
        if isinstance(raw_maps, dict):
            target_maps = list(subgraph.affected_maps) or list(raw_maps.keys())
            for mid in target_maps:
                entry = raw_maps.setdefault(mid, {"id": mid})
                if isinstance(entry, dict):
                    for k, v in patch.parameter_updates.items():
                        entry[k] = v
                    entry["rebaked_by_patch"] = patch.patch_id
    elif stage == "export":
        raw_exports = scene.setdefault("exports", {})
        if isinstance(raw_exports, dict):
            glb = raw_exports.setdefault("glb", {})
            if isinstance(glb, dict):
                bound = set(glb.get("bound_maps") or ())
                rebind = patch.parameter_updates.get("rebind_maps")
                if isinstance(rebind, Sequence) and not isinstance(rebind, (str, bytes)):
                    bound.update(str(ch) for ch in rebind)
                for op in patch.operation_edits:
                    for ch in op.get("channels") or ():
                        bound.add(str(ch))
                glb["bound_maps"] = sorted(bound)
                glb["reexported_by_patch"] = patch.patch_id
    return scene


def _builtin_tier1_protected_checks(
    base_rev: RepairRevision,
    cand_rev: RepairRevision,
    patch: RepairPatch,
    subgraph: AffectedSubgraph,
) -> list[VerificationResult]:
    """Always-on cheap Tier-1 invariant checks enforcing protected properties and locks."""
    checks: list[VerificationResult] = []
    # 1. Protected shape digest check whenever any ProtectedProperty has kind == "shape" or stage is micro/bake/export.
    shape_must_hold = (
        any(p.kind == "shape" for p in patch.protected_properties)
        or patch.target.stage in ("micro", "bake", "export")
    )
    if shape_must_hold and not subgraph.requires_fork:
        before_shape = shape_digest(base_rev.scene)
        after_shape = shape_digest(cand_rev.scene)
        ok = before_shape == after_shape
        checks.append(
            VerificationResult(
                check_id="invariant:shape_preserved",
                status="pass" if ok else "fail",
                method=VerificationMethod.ANALYTIC,
                source="local_repair:protected_shape",
                measured={"before_shape_digest": before_shape[:12], "after_shape_digest": after_shape[:12]},
                expected_range={"equal": True},
                affected_ids=subgraph.affected_parts,
                region=None,
                repair_stage=patch.target.stage,
                detail="shape unchanged" if ok else "protected shape was altered by a non-shape patch",
                required=True,
            )
        )

    # 2. Untouched sibling copies check when single-copy fork occurred.
    if subgraph.requires_fork and subgraph.untouched_sibling_copies:
        base_parts = _parts_mapping(base_rev.scene)
        cand_parts = _parts_mapping(cand_rev.scene)
        all_intact = True
        drifted: list[str] = []
        for orig_part_id in subgraph.untouched_sibling_copies:
            if _sha256_obj(base_parts.get(orig_part_id)) != _sha256_obj(cand_parts.get(orig_part_id)):
                all_intact = False
                drifted.append(orig_part_id)
        checks.append(
            VerificationResult(
                check_id="invariant:sibling_copies_untouched",
                status="pass" if all_intact else "fail",
                method=VerificationMethod.ANALYTIC,
                source="local_repair:fork_isolation",
                measured={"drifted_shared_parts": drifted},
                expected_range={"drifted_shared_parts": []},
                affected_ids=tuple(subgraph.untouched_sibling_copies.keys()),
                region=None,
                repair_stage=patch.target.stage,
                detail="shared design preserved for untouched sibling copies"
                if all_intact
                else f"isolated fork mutated shared source parts {drifted}",
                required=True,
            )
        )

    # 3. BlockoutLock check if present in scene['locks'].
    raw_locks = base_rev.scene.get("locks")
    if isinstance(raw_locks, Mapping) and isinstance(raw_locks.get("blockout"), BlockoutLock):
        lock: BlockoutLock = raw_locks["blockout"]
        base_joints = tuple(sorted(c["id"] for c in _joints_and_contacts(base_rev.scene)))
        cand_joints = tuple(sorted(c["id"] for c in _joints_and_contacts(cand_rev.scene)))
        needs_rev = lock.requires_revision({"joints": (base_joints, cand_joints)})
        if needs_rev and patch.target.stage != "blockout":
            checks.append(
                VerificationResult(
                    check_id="invariant:blockout_lock",
                    status="fail",
                    method=VerificationMethod.ANALYTIC,
                    source="local_repair:blockout_lock",
                    measured={"violated_fields": needs_rev},
                    expected_range={"violated_fields": []},
                    affected_ids=subgraph.affected_parts,
                    region=None,
                    repair_stage="blockout",
                    detail=f"patch violated BlockoutLock fields {needs_rev} without blockout revision",
                    required=True,
                )
            )
    return checks


def _merge_verification_results(
    base_results: Sequence[VerificationResult],
    updates: Sequence[VerificationResult],
) -> tuple[VerificationResult, ...]:
    merged: dict[str, VerificationResult] = {r.check_id: r for r in base_results}
    for item in updates:
        merged[item.check_id] = item
    return tuple(merged[k] for k in sorted(merged.keys()))


class LocalRepairEngine:
    """Executes typed RepairPatches in isolated revisions with tiered verification and bounded loops."""

    def __init__(
        self,
        initial_revision: RepairRevision,
        *,
        executors: StageExecutors | None = None,
        verifiers: TieredVerifiers | None = None,
        budget: RepairBudget | None = None,
    ) -> None:
        self.store = RevisionStore(initial_revision)
        self.executors = executors or StageExecutors()
        self.verifiers = verifiers or TieredVerifiers()
        self.budget = budget or RepairBudget()
        self._attempt_log: list[AttemptLogEntry] = []

    @property
    def current_revision(self) -> RepairRevision:
        return self.store.head

    @property
    def last_accepted_revision(self) -> RepairRevision | None:
        return self.store.last_accepted

    @property
    def attempt_log(self) -> tuple[AttemptLogEntry, ...]:
        return tuple(self._attempt_log)

    def preview_impact(self, patch_or_target: RepairPatch | RepairTarget) -> AffectedSubgraph:
        """Compute affected subgraph (including shared-design copies) without mutating state."""
        return compute_affected_subgraph(self.current_revision.scene, patch_or_target)

    def _evaluate_patch_candidate(
        self,
        patch: RepairPatch,
        *,
        base_revision: RepairRevision,
    ) -> tuple[
        AffectedSubgraph,
        RepairRevision | None,
        tuple[TierExecutionRecord, ...],
        tuple[RepairStage, ...],
        RollbackReason | None,
        str,
        float,
    ]:
        """Run one validated patch in an isolated revision through Tier 1 -> Tier 2 -> Tier 3."""
        subgraph = compute_affected_subgraph(base_revision.scene, patch)

        # Isolate scene copy (never mutate base_revision!).
        working_scene = copy.deepcopy(base_revision.scene)
        if subgraph.requires_fork:
            for iid, forked_pid in subgraph.fork_plan.items():
                working_scene, _, _ = fork_instance_design(working_scene, iid, new_part_id=forked_pid)

        # Invoke ONLY stages present in subgraph.invoked_stages.
        invoked_actual: list[RepairStage] = []
        try:
            for stage in subgraph.invoked_stages:
                invoked_actual.append(stage)
                fn = self.executors.get(stage)
                if fn is not None:
                    working_scene = fn(working_scene, patch, subgraph)
                else:
                    working_scene = _apply_default_stage_mutation(working_scene, stage, patch, subgraph)
        except Exception as exc:
            return (
                subgraph,
                None,
                (),
                tuple(invoked_actual),
                RollbackReason.EXECUTION_ERROR,
                f"stage execution failed: {exc}",
                patch.cost.cost_units,
            )

        cand_digests = compute_stage_digests(working_scene)
        cand_hash = compute_revision_hash(working_scene)
        # Candidate starts with unverified status (NEVER inherits parent's accepted status!).
        draft_candidate = RepairRevision(
            revision_id=self.store.next_revision_id("cand"),
            revision_hash=cand_hash,
            parent_hash=base_revision.revision_hash,
            stage_digests=cand_digests,
            scene=working_scene,
            publication_status="unverified",
            verification_results=(),
            views_evaluated=base_revision.views_evaluated,
            metrics=dict(base_revision.metrics),
            aesthetic_score=base_revision.aesthetic_score,
            origin="user_edit" if patch.strategy == "user_direct" else "repair",
            patch_id=patch.patch_id,
        )

        tier_records: list[TierExecutionRecord] = []
        collected_results: list[VerificationResult] = []
        views_eval: tuple[str, ...] = base_revision.views_evaluated
        cand_aesthetic = base_revision.aesthetic_score
        spent_cost = patch.cost.cost_units

        # --- Tier 1: Cheap local checks ---
        t1_start = time.monotonic()
        t1_results = _builtin_tier1_protected_checks(base_revision, draft_candidate, patch, subgraph)
        if self.verifiers.tier1_local is not None:
            t1_results.extend(self.verifiers.tier1_local(base_revision, draft_candidate, patch, subgraph))
        t1_dur = time.monotonic() - t1_start
        t1_mand_fails = tuple(r.check_id for r in t1_results if r.required and r.status == "fail")
        tier_records.append(
            TierExecutionRecord(
                tier=VerificationTier.LOCAL_CHEAP,
                ran=True,
                duration_s=round(t1_dur, 6),
                cost_units=0.25,
                checks_run=tuple(r.check_id for r in t1_results),
                mandatory_failures=t1_mand_fails,
            )
        )
        spent_cost += 0.25
        collected_results.extend(t1_results)

        if t1_mand_fails:
            # Short-circuit: skip Tier 2 and Tier 3 immediately!
            tier_records.append(
                TierExecutionRecord(
                    tier=VerificationTier.NEIGHBOR,
                    ran=False,
                    skipped_reason="short_circuited_by_tier1_failure",
                )
            )
            tier_records.append(
                TierExecutionRecord(
                    tier=VerificationTier.EXPENSIVE_RENDER_MAP,
                    ran=False,
                    skipped_reason="short_circuited_by_tier1_failure",
                )
            )
            merged_res = _merge_verification_results(base_revision.verification_results, collected_results)
            cand_final = RepairRevision(
                revision_id=draft_candidate.revision_id,
                revision_hash=cand_hash,
                parent_hash=base_revision.revision_hash,
                stage_digests=cand_digests,
                scene=working_scene,
                publication_status=derive_revision_publication_status(merged_res),
                verification_results=merged_res,
                views_evaluated=views_eval,
                metrics=draft_candidate.metrics,
                aesthetic_score=cand_aesthetic,
                origin=draft_candidate.origin,
                patch_id=patch.patch_id,
            )
            return (
                subgraph,
                cand_final,
                tuple(tier_records),
                tuple(invoked_actual),
                RollbackReason.TIER1_LOCAL_FAILED,
                f"tier 1 local checks failed: {list(t1_mand_fails)}",
                spent_cost,
            )

        # --- Tier 2: Neighbor & contact checks ---
        need_tier2 = (
            self.verifiers.tier2_neighbor is not None
            and (
                bool(subgraph.affected_contacts)
                or bool(subgraph.neighbor_instances)
                or bool(subgraph.affected_selectors)
                or patch.target.stage in ("blockout", "primary", "secondary")
            )
        )
        if need_tier2 and self.verifiers.tier2_neighbor is not None:
            t2_start = time.monotonic()
            t2_results = list(self.verifiers.tier2_neighbor(base_revision, draft_candidate, patch, subgraph))
            t2_dur = time.monotonic() - t2_start
            t2_mand_fails = tuple(r.check_id for r in t2_results if r.required and r.status == "fail")
            tier_records.append(
                TierExecutionRecord(
                    tier=VerificationTier.NEIGHBOR,
                    ran=True,
                    duration_s=round(t2_dur, 6),
                    cost_units=0.75,
                    checks_run=tuple(r.check_id for r in t2_results),
                    mandatory_failures=t2_mand_fails,
                )
            )
            spent_cost += 0.75
            collected_results.extend(t2_results)
            if t2_mand_fails:
                # Short-circuit: skip Tier 3 expensive renders/maps!
                tier_records.append(
                    TierExecutionRecord(
                        tier=VerificationTier.EXPENSIVE_RENDER_MAP,
                        ran=False,
                        skipped_reason="short_circuited_by_tier2_failure",
                    )
                )
                merged_res = _merge_verification_results(base_revision.verification_results, collected_results)
                cand_final = RepairRevision(
                    revision_id=draft_candidate.revision_id,
                    revision_hash=cand_hash,
                    parent_hash=base_revision.revision_hash,
                    stage_digests=cand_digests,
                    scene=working_scene,
                    publication_status=derive_revision_publication_status(merged_res),
                    verification_results=merged_res,
                    views_evaluated=views_eval,
                    metrics=draft_candidate.metrics,
                    aesthetic_score=cand_aesthetic,
                    origin=draft_candidate.origin,
                    patch_id=patch.patch_id,
                )
                return (
                    subgraph,
                    cand_final,
                    tuple(tier_records),
                    tuple(invoked_actual),
                    RollbackReason.TIER2_NEIGHBOR_FAILED,
                    f"tier 2 neighbor/contact checks failed: {list(t2_mand_fails)}",
                    spent_cost,
                )
        else:
            tier_records.append(
                TierExecutionRecord(
                    tier=VerificationTier.NEIGHBOR,
                    ran=False,
                    skipped_reason="no_neighbor_scope_affected",
                )
            )

        # --- Tier 3: Expensive re-renders & map audits ---
        if self.verifiers.tier3_expensive is not None:
            t3_start = time.monotonic()
            t3_results_raw, t3_views, t3_aesthetic = self.verifiers.tier3_expensive(
                base_revision, draft_candidate, patch, subgraph,
            )
            t3_dur = time.monotonic() - t3_start
            t3_results = list(t3_results_raw)
            t3_mand_fails = tuple(r.check_id for r in t3_results if r.required and r.status == "fail")
            tier_records.append(
                TierExecutionRecord(
                    tier=VerificationTier.EXPENSIVE_RENDER_MAP,
                    ran=True,
                    duration_s=round(t3_dur, 6),
                    cost_units=max(1.0, float(len(subgraph.affected_cameras) + len(subgraph.affected_maps))),
                    checks_run=tuple(r.check_id for r in t3_results),
                    mandatory_failures=t3_mand_fails,
                )
            )
            spent_cost += tier_records[-1].cost_units
            collected_results.extend(t3_results)
            if t3_views:
                views_eval = tuple(sorted(set(t3_views)))
            cand_aesthetic = float(t3_aesthetic)
        else:
            tier_records.append(
                TierExecutionRecord(
                    tier=VerificationTier.EXPENSIVE_RENDER_MAP,
                    ran=False,
                    skipped_reason="no_tier3_verifier_registered",
                )
            )

        merged_results = _merge_verification_results(base_revision.verification_results, collected_results)
        cand_status = derive_revision_publication_status(merged_results)
        cand_final = RepairRevision(
            revision_id=draft_candidate.revision_id,
            revision_hash=cand_hash,
            parent_hash=base_revision.revision_hash,
            stage_digests=cand_digests,
            scene=working_scene,
            publication_status=cand_status,
            verification_results=merged_results,
            views_evaluated=views_eval,
            metrics=draft_candidate.metrics,
            aesthetic_score=cand_aesthetic,
            origin=draft_candidate.origin,
            patch_id=patch.patch_id,
        )
        return (
            subgraph,
            cand_final,
            tuple(tier_records),
            tuple(invoked_actual),
            None,
            "all verification tiers completed",
            spent_cost,
        )

    def apply_patch(
        self,
        patch: RepairPatch,
        *,
        allow_equivalent_user_edit: bool = True,
    ) -> PatchExecutionOutcome:
        """Apply one RepairPatch (repair OR user edit OR rollback) through the single F28 contract."""
        t0 = time.monotonic()
        base_rev = self.current_revision

        # 1. Validate base hash & scope.
        try:
            validate_patch_against_base(patch, base_rev)
        except StaleBaseRevisionError as exc:
            subgraph = compute_affected_subgraph(base_rev.scene, patch)
            entry = AttemptLogEntry(
                attempt_index=len(self._attempt_log),
                patch_id=patch.patch_id,
                base_revision_hash=patch.base_revision_hash,
                candidate_revision_hash=None,
                defect_key=patch.violation_source,
                stage=patch.target.stage,
                strategy=patch.strategy,
                accepted=False,
                rollback_reason=RollbackReason.STALE_BASE,
                detail=str(exc),
                structural_signature=structural_scene_signature(base_rev.scene),
                measurement_signature=measurement_signature(base_rev.verification_results, base_rev.metrics),
                tiers_executed=(),
                invoked_stages=(),
                cost_units=0.0,
                elapsed_seconds=round(time.monotonic() - t0, 6),
            )
            self._attempt_log.append(entry)
            raise
        except PatchScopeViolationError as exc:
            subgraph = compute_affected_subgraph(base_rev.scene, patch)
            entry = AttemptLogEntry(
                attempt_index=len(self._attempt_log),
                patch_id=patch.patch_id,
                base_revision_hash=patch.base_revision_hash,
                candidate_revision_hash=None,
                defect_key=patch.violation_source,
                stage=patch.target.stage,
                strategy=patch.strategy,
                accepted=False,
                rollback_reason=RollbackReason.SCOPE_VIOLATION,
                detail=str(exc),
                structural_signature=structural_scene_signature(base_rev.scene),
                measurement_signature=measurement_signature(base_rev.verification_results, base_rev.metrics),
                tiers_executed=(),
                invoked_stages=(),
                cost_units=0.0,
                elapsed_seconds=round(time.monotonic() - t0, 6),
            )
            self._attempt_log.append(entry)
            raise

        # 2. Rollback patch executes through this exact same contract!
        if patch.strategy == "rollback":
            return self._apply_rollback_patch(patch, base_rev, t0)

        # 3. Execute in isolated revision with tiered verification.
        (
            subgraph,
            cand_rev,
            tiers,
            invoked_stages,
            tier_fail_reason,
            tier_detail,
            spent_cost,
        ) = self._evaluate_patch_candidate(patch, base_revision=base_rev)

        if cand_rev is None or tier_fail_reason is not None:
            if cand_rev is not None:
                self.store.record_candidate(cand_rev, promote_to_head=False)
            reason = tier_fail_reason or RollbackReason.EXECUTION_ERROR
            entry = AttemptLogEntry(
                attempt_index=len(self._attempt_log),
                patch_id=patch.patch_id,
                base_revision_hash=base_rev.revision_hash,
                candidate_revision_hash=cand_rev.revision_hash if cand_rev is not None else None,
                defect_key=patch.violation_source,
                stage=patch.target.stage,
                strategy=patch.strategy,
                accepted=False,
                rollback_reason=reason,
                detail=tier_detail,
                structural_signature=(
                    structural_scene_signature(cand_rev.scene)
                    if cand_rev is not None
                    else structural_scene_signature(base_rev.scene)
                ),
                measurement_signature=(
                    measurement_signature(cand_rev.verification_results, cand_rev.metrics)
                    if cand_rev is not None
                    else measurement_signature(base_rev.verification_results, base_rev.metrics)
                ),
                tiers_executed=tiers,
                invoked_stages=invoked_stages,
                cost_units=spent_cost,
                elapsed_seconds=round(time.monotonic() - t0, 6),
            )
            self._attempt_log.append(entry)
            return PatchExecutionOutcome(
                accepted=False,
                patch=patch,
                subgraph=subgraph,
                candidate_revision=cand_rev,
                active_revision=self.current_revision,
                rollback_reason=reason,
                detail=tier_detail,
                tiers_executed=tiers,
                invoked_stages=invoked_stages,
                log_entry=entry,
            )

        # 4. Fair candidate comparison against baseline on identical checks & views.
        # Add any newly introduced builtin invariant check to baseline as "pass" (since baseline didn't violate it).
        base_results_aligned = list(base_rev.verification_results)
        base_check_ids = {r.check_id for r in base_results_aligned}
        for cr in cand_rev.verification_results:
            if cr.check_id not in base_check_ids and cr.check_id.startswith("invariant:"):
                base_results_aligned.append(
                    VerificationResult(
                        check_id=cr.check_id,
                        status="pass",
                        method=cr.method,
                        source=cr.source,
                        measured=None,
                        expected_range=cr.expected_range,
                        affected_ids=cr.affected_ids,
                        region=None,
                        repair_stage=cr.repair_stage,
                        detail="baseline invariant held",
                        required=cr.required,
                    )
                )

        base_eval = CandidateEvaluation(
            candidate_id="baseline",
            revision_hash=base_rev.revision_hash,
            results=tuple(base_results_aligned),
            views_evaluated=base_rev.views_evaluated,
            aesthetic_score=base_rev.aesthetic_score,
            cost_units=0.0,
        )
        cand_eval = CandidateEvaluation(
            candidate_id=patch.patch_id,
            revision_hash=cand_rev.revision_hash,
            results=cand_rev.verification_results,
            views_evaluated=cand_rev.views_evaluated,
            aesthetic_score=cand_rev.aesthetic_score,
            cost_units=spent_cost,
        )

        # User direct edits (e.g. changing finish or adding a region detail) on an already-passing model
        # are accepted as long as they introduce ZERO mandatory regressions and preserve invariants.
        comparison = compare_candidates(
            base_eval,
            [cand_eval],
            min_preference_improvement=self.budget.min_preference_improvement,
            strict_comparable=False,
            target_check_ids=patch.source_check_ids,
        )

        accept_candidate = comparison.selected_over_baseline
        rollback_reason = comparison.rejected_reasons.get(patch.patch_id)
        detail = comparison.reason

        if (
            not accept_candidate
            and allow_equivalent_user_edit
            and patch.strategy == "user_direct"
            and rollback_reason == RollbackReason.BELOW_IMPROVEMENT_THRESHOLD
            and not comparison.mandatory_regressions
            and len(cand_eval.mandatory_failures()) <= len(base_eval.mandatory_failures())
        ):
            accept_candidate = True
            rollback_reason = None
            detail = "user edit accepted with zero mandatory regressions"

        self.store.record_candidate(cand_rev, promote_to_head=accept_candidate)
        entry = AttemptLogEntry(
            attempt_index=len(self._attempt_log),
            patch_id=patch.patch_id,
            base_revision_hash=base_rev.revision_hash,
            candidate_revision_hash=cand_rev.revision_hash,
            defect_key=patch.violation_source,
            stage=patch.target.stage,
            strategy=patch.strategy,
            accepted=accept_candidate,
            rollback_reason=(
                None
                if accept_candidate
                else (rollback_reason or RollbackReason.ORIGINAL_DEFECT_UNRESOLVED)
            ),
            detail=detail,
            structural_signature=structural_scene_signature(cand_rev.scene),
            measurement_signature=measurement_signature(cand_rev.verification_results, cand_rev.metrics),
            tiers_executed=tiers,
            invoked_stages=invoked_stages,
            cost_units=spent_cost,
            elapsed_seconds=round(time.monotonic() - t0, 6),
        )
        self._attempt_log.append(entry)

        return PatchExecutionOutcome(
            accepted=accept_candidate,
            patch=patch,
            subgraph=subgraph,
            candidate_revision=cand_rev,
            active_revision=self.current_revision,
            rollback_reason=entry.rollback_reason,
            detail=detail,
            tiers_executed=tiers,
            invoked_stages=invoked_stages,
            log_entry=entry,
            comparison=comparison,
        )

    def _apply_rollback_patch(
        self,
        patch: RepairPatch,
        base_rev: RepairRevision,
        t0: float,
    ) -> PatchExecutionOutcome:
        target_hash = str(patch.parameter_updates["target_revision_hash"])
        target_rev = self.store.get(target_hash)
        if target_rev is None:
            raise LocalRepairError(f"rollback target revision {target_hash!r} not found in revision store")

        restored_scene = copy.deepcopy(target_rev.scene)
        # Re-verify hash matches stored snapshot before honoring target_rev's verified status.
        restored_hash = compute_revision_hash(restored_scene)
        status: PublicationStatus = (
            target_rev.publication_status
            if restored_hash == target_rev.revision_hash
            else "unverified"
        )
        rollback_rev = RepairRevision(
            revision_id=self.store.next_revision_id("rollback"),
            revision_hash=restored_hash,
            parent_hash=base_rev.revision_hash,
            stage_digests=compute_stage_digests(restored_scene),
            scene=restored_scene,
            publication_status=status,
            verification_results=target_rev.verification_results,
            views_evaluated=target_rev.views_evaluated,
            metrics=dict(target_rev.metrics),
            aesthetic_score=target_rev.aesthetic_score,
            origin="rollback",
            patch_id=patch.patch_id,
        )
        self.store.record_candidate(rollback_rev, promote_to_head=True)
        subgraph = AffectedSubgraph(
            stage=patch.target.stage,
            affected_parts=(),
            affected_instances=(),
            affected_operations=(),
            affected_selectors=(),
            affected_surfaces=(),
            affected_contacts=(),
            neighbor_instances=(),
            neighbor_parts=(),
            affected_maps=(),
            affected_cameras=(),
            affected_exports=(),
            invoked_stages=(),
            skipped_stages=ALL_STAGES,
        )
        entry = AttemptLogEntry(
            attempt_index=len(self._attempt_log),
            patch_id=patch.patch_id,
            base_revision_hash=base_rev.revision_hash,
            candidate_revision_hash=rollback_rev.revision_hash,
            defect_key=patch.violation_source,
            stage=patch.target.stage,
            strategy="rollback",
            accepted=True,
            rollback_reason=RollbackReason.USER_ROLLBACK,
            detail=f"rolled back from {base_rev.revision_hash[:12]} to {target_rev.revision_hash[:12]}",
            structural_signature=structural_scene_signature(restored_scene),
            measurement_signature=measurement_signature(rollback_rev.verification_results, rollback_rev.metrics),
            tiers_executed=(),
            invoked_stages=(),
            cost_units=0.0,
            elapsed_seconds=round(time.monotonic() - t0, 6),
        )
        self._attempt_log.append(entry)
        return PatchExecutionOutcome(
            accepted=True,
            patch=patch,
            subgraph=subgraph,
            candidate_revision=rollback_rev,
            active_revision=self.current_revision,
            rollback_reason=RollbackReason.USER_ROLLBACK,
            detail=entry.detail,
            tiers_executed=(),
            invoked_stages=(),
            log_entry=entry,
        )

    def run_repair_loop(
        self,
        defects_provider: Callable[[RepairRevision], Sequence[VerificationResult | Violation]],
        *,
        candidate_generator: Callable[
            [RepairRevision, VerificationResult | Violation, RepairStrategyDecision],
            Sequence[RepairPatch],
        ]
        | None = None,
        llm_proposer: Callable[[dict[str, Any], RepairRevision], Sequence[RepairPatch]] | None = None,
        protected_properties: Sequence[ProtectedProperty] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> RepairSessionOutcome:
        """Bounded cross-pass repair loop with candidate caps, cycle/no-progress detection, and safe budget fallback."""
        start_time = clock()
        total_cost = 0.0
        total_attempts = 0
        no_progress_streak = 0
        defect_repeats: dict[str, int] = {}
        seen_states: dict[tuple[str, str], int] = {
            (
                structural_scene_signature(self.current_revision.scene),
                measurement_signature(self.current_revision.verification_results, self.current_revision.metrics),
            ): 0
        }
        last_failed_candidate: RepairRevision | None = None
        stop_reason: LoopStopReason = LoopStopReason.ALL_RESOLVED

        while True:
            elapsed = clock() - start_time
            if elapsed >= self.budget.max_total_seconds:
                stop_reason = LoopStopReason.TIME_BUDGET_EXHAUSTED
                break
            if total_cost >= self.budget.max_total_cost_units:
                stop_reason = LoopStopReason.COST_BUDGET_EXHAUSTED
                break
            if total_attempts >= self.budget.max_total_attempts:
                stop_reason = LoopStopReason.ATTEMPT_BUDGET_EXHAUSTED
                break

            active_defects = list(defects_provider(self.current_revision))
            if not active_defects:
                stop_reason = LoopStopReason.ALL_RESOLVED if total_attempts == 0 else LoopStopReason.FIXED
                break

            # Pick the highest-priority defect not yet over its repeat cap (mandatory first, earliest stage first).
            chosen: VerificationResult | Violation | None = None
            chosen_key = ""
            for d in active_defects:
                key = _defect_key(d)
                if defect_repeats.get(key, 0) < self.budget.max_repeats_per_defect:
                    chosen = d
                    chosen_key = key
                    break
            if chosen is None:
                stop_reason = LoopStopReason.DEFECT_REPEAT_LIMIT
                break

            defect_repeats[chosen_key] = defect_repeats.get(chosen_key, 0) + 1
            decision = plan_repair_strategy(
                self.current_revision,
                chosen,
                protected_properties=protected_properties,
            )

            # Gather candidate patches for this round (capped by max_candidates_per_round).
            candidates_patches: list[RepairPatch] = []
            if candidate_generator is not None:
                candidates_patches.extend(candidate_generator(self.current_revision, chosen, decision))
            elif decision.proposed_patch is not None:
                candidates_patches.append(decision.proposed_patch)
            elif decision.needs_llm:
                if llm_proposer is None or decision.bounded_llm_packet is None:
                    stop_reason = LoopStopReason.LLM_REQUIRED_BUT_UNAVAILABLE
                    break
                candidates_patches.extend(llm_proposer(decision.bounded_llm_packet, self.current_revision))
            else:
                stop_reason = LoopStopReason.UNREACHABLE
                break

            candidates_patches = candidates_patches[: self.budget.max_candidates_per_round]
            if not candidates_patches:
                stop_reason = LoopStopReason.NO_PROGRESS
                break

            # Evaluate all candidates for this round in isolated revisions against the SAME base revision.
            base_rev = self.current_revision
            base_eval = CandidateEvaluation(
                candidate_id="baseline",
                revision_hash=base_rev.revision_hash,
                results=base_rev.verification_results,
                views_evaluated=base_rev.views_evaluated,
                aesthetic_score=base_rev.aesthetic_score,
                cost_units=0.0,
            )
            evaluated_records: list[tuple[RepairPatch, PatchExecutionOutcome, CandidateEvaluation]] = []
            round_cycle_detected = False

            for cand_patch in candidates_patches:
                if clock() - start_time >= self.budget.max_total_seconds:
                    stop_reason = LoopStopReason.TIME_BUDGET_EXHAUSTED
                    break
                if total_cost >= self.budget.max_total_cost_units:
                    stop_reason = LoopStopReason.COST_BUDGET_EXHAUSTED
                    break
                if total_attempts >= self.budget.max_total_attempts:
                    stop_reason = LoopStopReason.ATTEMPT_BUDGET_EXHAUSTED
                    break

                total_attempts += 1
                try:
                    validate_patch_against_base(cand_patch, base_rev)
                except (StaleBaseRevisionError, PatchScopeViolationError) as exc:
                    rb = (
                        RollbackReason.STALE_BASE
                        if isinstance(exc, StaleBaseRevisionError)
                        else RollbackReason.SCOPE_VIOLATION
                    )
                    self._attempt_log.append(
                        AttemptLogEntry(
                            attempt_index=len(self._attempt_log),
                            patch_id=cand_patch.patch_id,
                            base_revision_hash=cand_patch.base_revision_hash,
                            candidate_revision_hash=None,
                            defect_key=chosen_key,
                            stage=cand_patch.target.stage,
                            strategy=cand_patch.strategy,
                            accepted=False,
                            rollback_reason=rb,
                            detail=str(exc),
                            structural_signature=structural_scene_signature(base_rev.scene),
                            measurement_signature=measurement_signature(
                                base_rev.verification_results, base_rev.metrics,
                            ),
                            tiers_executed=(),
                            invoked_stages=(),
                            cost_units=0.0,
                            elapsed_seconds=0.0,
                        )
                    )
                    continue

                t_cand = clock()
                (
                    subgraph,
                    cand_rev,
                    tiers,
                    invoked_stages,
                    tier_fail_reason,
                    tier_detail,
                    spent_cost,
                ) = self._evaluate_patch_candidate(cand_patch, base_revision=base_rev)
                cand_elapsed = clock() - t_cand
                total_cost += spent_cost

                if cand_rev is not None:
                    self.store.record_candidate(cand_rev, promote_to_head=False)
                    last_failed_candidate = cand_rev
                    s_sig = structural_scene_signature(cand_rev.scene)
                    m_sig = measurement_signature(cand_rev.verification_results, cand_rev.metrics)
                else:
                    s_sig = structural_scene_signature(base_rev.scene)
                    m_sig = measurement_signature(base_rev.verification_results, base_rev.metrics)

                state_pair = (s_sig, m_sig)
                if (
                    state_pair in seen_states
                    and cand_rev is not None
                    and cand_rev.revision_hash != base_rev.revision_hash
                ):
                    round_cycle_detected = True
                    self._attempt_log.append(
                        AttemptLogEntry(
                            attempt_index=len(self._attempt_log),
                            patch_id=cand_patch.patch_id,
                            base_revision_hash=base_rev.revision_hash,
                            candidate_revision_hash=cand_rev.revision_hash,
                            defect_key=chosen_key,
                            stage=cand_patch.target.stage,
                            strategy=cand_patch.strategy,
                            accepted=False,
                            rollback_reason=RollbackReason.CYCLE_DETECTED,
                            detail="candidate revisited an earlier structural+measurement state (cycle)",
                            structural_signature=s_sig,
                            measurement_signature=m_sig,
                            tiers_executed=tiers,
                            invoked_stages=invoked_stages,
                            cost_units=spent_cost,
                            elapsed_seconds=round(cand_elapsed, 6),
                        )
                    )
                    continue

                if cand_rev is None or tier_fail_reason is not None:
                    self._attempt_log.append(
                        AttemptLogEntry(
                            attempt_index=len(self._attempt_log),
                            patch_id=cand_patch.patch_id,
                            base_revision_hash=base_rev.revision_hash,
                            candidate_revision_hash=cand_rev.revision_hash if cand_rev is not None else None,
                            defect_key=chosen_key,
                            stage=cand_patch.target.stage,
                            strategy=cand_patch.strategy,
                            accepted=False,
                            rollback_reason=tier_fail_reason or RollbackReason.EXECUTION_ERROR,
                            detail=tier_detail,
                            structural_signature=s_sig,
                            measurement_signature=m_sig,
                            tiers_executed=tiers,
                            invoked_stages=invoked_stages,
                            cost_units=spent_cost,
                            elapsed_seconds=round(cand_elapsed, 6),
                        )
                    )
                    continue

                cand_eval = CandidateEvaluation(
                    candidate_id=cand_patch.patch_id,
                    revision_hash=cand_rev.revision_hash,
                    results=cand_rev.verification_results,
                    views_evaluated=cand_rev.views_evaluated,
                    aesthetic_score=cand_rev.aesthetic_score,
                    cost_units=spent_cost,
                )
                placeholder_entry = AttemptLogEntry(
                    attempt_index=len(self._attempt_log),
                    patch_id=cand_patch.patch_id,
                    base_revision_hash=base_rev.revision_hash,
                    candidate_revision_hash=cand_rev.revision_hash,
                    defect_key=chosen_key,
                    stage=cand_patch.target.stage,
                    strategy=cand_patch.strategy,
                    accepted=False,
                    rollback_reason=None,
                    detail="pending round comparison",
                    structural_signature=s_sig,
                    measurement_signature=m_sig,
                    tiers_executed=tiers,
                    invoked_stages=invoked_stages,
                    cost_units=spent_cost,
                    elapsed_seconds=round(cand_elapsed, 6),
                )
                outcome = PatchExecutionOutcome(
                    accepted=False,
                    patch=cand_patch,
                    subgraph=subgraph,
                    candidate_revision=cand_rev,
                    active_revision=base_rev,
                    rollback_reason=None,
                    detail="pending",
                    tiers_executed=tiers,
                    invoked_stages=invoked_stages,
                    log_entry=placeholder_entry,
                )
                evaluated_records.append((cand_patch, outcome, cand_eval))

            # Check if budget ran out mid-round.
            if stop_reason in (
                LoopStopReason.TIME_BUDGET_EXHAUSTED,
                LoopStopReason.COST_BUDGET_EXHAUSTED,
                LoopStopReason.ATTEMPT_BUDGET_EXHAUSTED,
            ) and not evaluated_records:
                break

            if round_cycle_detected and not evaluated_records:
                stop_reason = LoopStopReason.CYCLE
                break

            # Compare all completed candidates for this round against baseline simultaneously.
            base_results_aligned = list(base_eval.results)
            base_cids = {r.check_id for r in base_results_aligned}
            for _, _, ce in evaluated_records:
                for cr in ce.results:
                    if cr.check_id not in base_cids and cr.check_id.startswith("invariant:"):
                        base_cids.add(cr.check_id)
                        base_results_aligned.append(
                            VerificationResult(
                                check_id=cr.check_id,
                                status="pass",
                                method=cr.method,
                                source=cr.source,
                                measured=None,
                                expected_range=cr.expected_range,
                                affected_ids=cr.affected_ids,
                                region=None,
                                repair_stage=cr.repair_stage,
                                detail="baseline invariant held",
                                required=cr.required,
                            )
                        )
            aligned_base = CandidateEvaluation(
                candidate_id="baseline",
                revision_hash=base_rev.revision_hash,
                results=tuple(base_results_aligned),
                views_evaluated=base_eval.views_evaluated,
                aesthetic_score=base_eval.aesthetic_score,
                cost_units=0.0,
            )

            comparison = compare_candidates(
                aligned_base,
                [ce for _, _, ce in evaluated_records],
                min_preference_improvement=self.budget.min_preference_improvement,
                strict_comparable=False,
                target_check_ids=(chosen_key,),
            )

            promoted = False
            for cand_patch, outcome, _ in evaluated_records:
                is_winner = comparison.selected_over_baseline and comparison.winner_id == cand_patch.patch_id
                cand_rev = outcome.candidate_revision
                assert cand_rev is not None
                rb_reason = None if is_winner else comparison.rejected_reasons.get(
                    cand_patch.patch_id, RollbackReason.NO_PROGRESS,
                )
                entry = AttemptLogEntry(
                    attempt_index=len(self._attempt_log),
                    patch_id=cand_patch.patch_id,
                    base_revision_hash=base_rev.revision_hash,
                    candidate_revision_hash=cand_rev.revision_hash,
                    defect_key=chosen_key,
                    stage=cand_patch.target.stage,
                    strategy=cand_patch.strategy,
                    accepted=is_winner,
                    rollback_reason=rb_reason,
                    detail=(
                        comparison.reason
                        if is_winner
                        else f"rolled back: {rb_reason.value if rb_reason else 'lost'}"
                    ),
                    structural_signature=outcome.log_entry.structural_signature,
                    measurement_signature=outcome.log_entry.measurement_signature,
                    tiers_executed=outcome.tiers_executed,
                    invoked_stages=outcome.invoked_stages,
                    cost_units=outcome.log_entry.cost_units,
                    elapsed_seconds=outcome.log_entry.elapsed_seconds,
                )
                self._attempt_log.append(entry)
                if is_winner:
                    self.store.record_candidate(cand_rev, promote_to_head=True)
                    state_pair = (entry.structural_signature, entry.measurement_signature)
                    seen_states[state_pair] = len(self._attempt_log)
                    last_failed_candidate = None
                    promoted = True

            if promoted:
                no_progress_streak = 0
            else:
                no_progress_streak += 1
                if round_cycle_detected:
                    stop_reason = LoopStopReason.CYCLE
                    break
                if no_progress_streak >= self.budget.max_no_progress_steps:
                    stop_reason = LoopStopReason.NO_PROGRESS
                    break

        # Build final session outcome preserving valid intermediate revision & unresolved requirements separately.
        remaining_raw = list(defects_provider(self.current_revision))
        unresolved: list[VerificationResult] = []
        for item in remaining_raw:
            if isinstance(item, VerificationResult):
                unresolved.append(item)
            else:
                route = route_root_cause(item)
                unresolved.append(
                    VerificationResult(
                        check_id=item.code,
                        status="fail",
                        method=VerificationMethod.ANALYTIC,
                        source=item.stage,
                        measured=dict(item.measured),
                        expected_range=None,
                        affected_ids=item.elements,
                        region=None,
                        repair_stage=route.stage,
                        detail=item.expected,
                        required=(item.severity is Severity.MANDATORY),
                    )
                )

        # NEVER inherit old accepted status onto an unresolved/failed attempt!
        if unresolved:
            pub_status = derive_revision_publication_status(
                self.current_revision.verification_results,
                unresolved_requirements=unresolved,
            )
            if pub_status == "accepted":
                pub_status = "unverified"
        else:
            pub_status = self.current_revision.publication_status

        failed_rev_out: RepairRevision | None = None
        if (
            last_failed_candidate is not None
            and last_failed_candidate.revision_hash != self.current_revision.revision_hash
        ):
            # Ensure failed attempt revision explicitly carries non-accepted status.
            fail_status = last_failed_candidate.publication_status
            if fail_status == "accepted":
                fail_status = "rejected" if any(r.status == "fail" for r in unresolved) else "unverified"
            failed_rev_out = RepairRevision(
                revision_id=last_failed_candidate.revision_id,
                revision_hash=last_failed_candidate.revision_hash,
                parent_hash=last_failed_candidate.parent_hash,
                stage_digests=last_failed_candidate.stage_digests,
                scene=last_failed_candidate.scene,
                publication_status=fail_status,
                verification_results=last_failed_candidate.verification_results,
                views_evaluated=last_failed_candidate.views_evaluated,
                metrics=last_failed_candidate.metrics,
                aesthetic_score=last_failed_candidate.aesthetic_score,
                origin=last_failed_candidate.origin,
                patch_id=last_failed_candidate.patch_id,
            )

        return RepairSessionOutcome(
            stop_reason=stop_reason,
            current_revision=self.current_revision,
            last_accepted_revision=self.last_accepted_revision,
            failed_attempt_revision=failed_rev_out,
            unresolved_requirements=tuple(unresolved),
            attempt_log=self.attempt_log,
            total_cost_units=round(total_cost, 6),
            total_elapsed_seconds=round(clock() - start_time, 6),
            publication_status=pub_status,
        )


def _defect_key(defect: VerificationResult | Violation) -> str:
    if isinstance(defect, VerificationResult):
        return defect.check_id
    return defect.code


# ---------------------------------------------------------------------------
# 8. User Operations Through the Exact Same RepairPatch Contract
# ---------------------------------------------------------------------------


def build_preserve_shape_patch(
    base_revision: RepairRevision,
    *,
    parameter_updates: Mapping[str, Any] | None = None,
    target_parts: Sequence[str] = (),
    target_instances: Sequence[str] = (),
    isolate_instance: bool = False,
    patch_id: str | None = None,
) -> RepairPatch:
    """User op «сохранить форму»: freezes all shape stages and fields via ProtectedProperty."""
    updates = dict(parameter_updates) if isinstance(parameter_updates, Mapping) else {}
    disallowed = set(updates.keys()) & SHAPE_PROTECTED_FIELDS
    if disallowed:
        raise PatchScopeViolationError(
            f"preserve_shape forbids modifying shape fields {sorted(disallowed)}"
        )
    allowed_params = {k: "any" for k in FINISH_PARAMETER_NAMES}
    for k in updates:
        if k not in allowed_params:
            raise PatchScopeViolationError(
                f"preserve_shape only permits non-shape finish parameters, got {k!r}"
            )
    protected = (
        ProtectedProperty(
            property_id="user_lock:preserve_shape",
            kind="shape",
            scope_ids=tuple(target_parts) or ("all",),
            locked_fields=SHAPE_PROTECTED_FIELDS,
            tolerance=0.0,
            description="User requested preserving exact shape (blockout, primary, secondary frozen)",
        ),
    )
    ops = FINISH_ALLOWED_OPERATIONS + ("preserve_shape_noop",)
    op_edits = (
        ({"op": "preserve_shape_noop"},)
        if not updates
        else tuple(
            {"op": _default_op_for_param("micro", k), "parameter": k, "value": v}
            for k, v in sorted(updates.items())
        )
    )
    return RepairPatch(
        patch_id=patch_id or f"user_preserve_shape_{base_revision.revision_hash[:8]}",
        base_revision_hash=base_revision.revision_hash,
        violation_source="user:preserve_shape",
        target=RepairTarget(
            stage="micro",
            part_ids=tuple(target_parts),
            instance_ids=tuple(target_instances),
            isolate_instance=isolate_instance,
        ),
        allowed_parameters=allowed_params,
        allowed_operations=ops,
        protected_properties=protected,
        expected_change="preserve all geometry/shape stages while applying non-shape adjustments",
        cost=PatchCost(estimated_seconds=0.3, estimated_llm_calls=0, cost_units=0.5),
        parameter_updates=updates,
        operation_edits=op_edits,
        strategy="user_direct",
        metadata={"user_operation": "preserve_shape"},
    )


def build_change_finish_only_patch(
    base_revision: RepairRevision,
    *,
    finish_updates: Mapping[str, Any],
    target_parts: Sequence[str] = (),
    target_instances: Sequence[str] = (),
    isolate_instance: bool = False,
    channels: Sequence[str] = (),
    patch_id: str | None = None,
) -> RepairPatch:
    """User op «изменить только отделку»: strictly micro-stage finish edit with full shape lock."""
    if not finish_updates:
        raise LocalRepairError("change_finish_only requires at least one finish update")
    bad_fields = set(finish_updates.keys()) - FINISH_PARAMETER_NAMES
    if bad_fields:
        raise PatchScopeViolationError(
            f"change_finish_only cannot modify non-finish parameters {sorted(bad_fields)}"
        )
    allowed_params = dict(_STAGE_DEFAULTS["micro"][1])
    for k in FINISH_PARAMETER_NAMES:
        allowed_params.setdefault(k, "any")

    protected = (
        ProtectedProperty(
            property_id="user_lock:shape_frozen_for_finish",
            kind="shape",
            scope_ids=tuple(target_parts) or ("all",),
            locked_fields=SHAPE_PROTECTED_FIELDS,
            tolerance=0.0,
            description="Changing finish only must not invoke planner/geometry or alter shape",
        ),
    )
    op_edits = tuple(
        {"op": _default_op_for_param("micro", k), "parameter": k, "value": v}
        for k, v in sorted(finish_updates.items())
    )
    return RepairPatch(
        patch_id=patch_id or f"user_change_finish_{base_revision.revision_hash[:8]}",
        base_revision_hash=base_revision.revision_hash,
        violation_source="user:change_finish_only",
        target=RepairTarget(
            stage="micro",
            part_ids=tuple(target_parts),
            instance_ids=tuple(target_instances),
            channels=tuple(channels),
            isolate_instance=isolate_instance,
        ),
        allowed_parameters=allowed_params,
        allowed_operations=FINISH_ALLOWED_OPERATIONS,
        protected_properties=protected,
        expected_change=f"update surface finish only: {sorted(finish_updates.keys())}",
        cost=PatchCost(estimated_seconds=0.4, estimated_llm_calls=0, estimated_bakes=1, cost_units=1.0),
        parameter_updates=dict(finish_updates),
        operation_edits=op_edits,
        strategy="user_direct",
        metadata={"user_operation": "change_finish_only"},
    )


def build_add_region_detail_patch(
    base_revision: RepairRevision,
    *,
    part_id: str,
    surface_region: str,
    detail_spec: Mapping[str, Any],
    instance_id: str | None = None,
    isolate_instance: bool = False,
    patch_id: str | None = None,
) -> RepairPatch:
    """User op «добавить детали в выбранную область»: localized detail on one region through RepairPatch."""
    if not part_id or not surface_region:
        raise LocalRepairError("add_region_detail requires non-empty part_id and surface_region")
    op_name = str(detail_spec.get("op") or detail_spec.get("method") or "add_region_detail")
    impact = str(detail_spec.get("impact") or "mesh_edit")
    stage: RepairStage = "micro" if impact in ("micro", "color") else "secondary"

    if stage == "secondary":
        allowed_ops = _STAGE_DEFAULTS["secondary"][0]
        allowed_params = dict(_STAGE_DEFAULTS["secondary"][1])
    else:
        allowed_ops = FINISH_ALLOWED_OPERATIONS
        allowed_params = dict(_STAGE_DEFAULTS["micro"][1])
        if op_name not in allowed_ops:
            op_name = "adjust_micro_relief"

    if op_name not in allowed_ops:
        raise PatchScopeViolationError(
            f"add_region_detail op {op_name!r} is not allowed in stage {stage!r}"
        )

    edit_record = dict(detail_spec)
    edit_record["op"] = op_name
    edit_record["surface"] = surface_region
    edit_record.setdefault("id", str(detail_spec.get("id") or f"detail_{surface_region}"))

    protected = (
        ProtectedProperty(
            property_id=f"user_lock:outside_region_{surface_region}",
            kind="surface_region",
            scope_ids=(part_id, surface_region),
            locked_fields=frozenset({"size_m", "joints", "openings", "silhouette"}),
            tolerance=0.001,
            description=f"Keep overall silhouette, openings, joints, and regions outside {surface_region!r} intact",
        ),
    )
    inst_ids = (instance_id,) if instance_id is not None else ()
    return RepairPatch(
        patch_id=patch_id or f"user_add_detail_{part_id}_{surface_region}_{base_revision.revision_hash[:6]}",
        base_revision_hash=base_revision.revision_hash,
        violation_source="user:add_region_detail",
        target=RepairTarget(
            stage=stage,
            part_ids=(part_id,),
            instance_ids=inst_ids,
            operation_ids=(str(edit_record["id"]),),
            surface_regions=(surface_region,),
            isolate_instance=isolate_instance,
        ),
        allowed_parameters=allowed_params,
        allowed_operations=allowed_ops,
        protected_properties=protected,
        expected_change=f"add detail {edit_record['id']!r} ({op_name}) in region {surface_region!r} of {part_id!r}",
        cost=PatchCost(estimated_seconds=1.2, estimated_llm_calls=0, estimated_renders=1, cost_units=2.0),
        parameter_updates={},
        operation_edits=(edit_record,),
        strategy="user_direct",
        metadata={"user_operation": "add_region_detail", "surface_region": surface_region},
    )


def build_rollback_patch(
    base_revision: RepairRevision,
    *,
    target_revision_hash: str,
    reason: str = "user_rollback",
    patch_id: str | None = None,
) -> RepairPatch:
    """User op «откатить правку»: rolls back to a prior revision through the exact same RepairPatch contract."""
    if not target_revision_hash or len(target_revision_hash.strip()) < 8:
        raise LocalRepairError("build_rollback_patch requires a valid target_revision_hash")
    return RepairPatch(
        patch_id=patch_id or f"user_rollback_{target_revision_hash[:8]}",
        base_revision_hash=base_revision.revision_hash,
        violation_source=f"user:{reason}",
        target=RepairTarget(stage="blockout"),
        allowed_parameters={"target_revision_hash": {"type": "str"}},
        allowed_operations=("rollback",),
        protected_properties=(),
        expected_change=f"roll back revision {base_revision.revision_hash[:12]} to {target_revision_hash[:12]}",
        cost=PatchCost(estimated_seconds=0.05, estimated_llm_calls=0, cost_units=0.0),
        parameter_updates={"target_revision_hash": target_revision_hash},
        operation_edits=({"op": "rollback", "target_revision_hash": target_revision_hash},),
        strategy="rollback",
        metadata={"user_operation": "rollback", "reason": reason},
    )


def build_user_edit_patch(
    kind: UserEditKind,
    base_revision: RepairRevision,
    **kwargs: Any,
) -> RepairPatch:
    """Single entry point constructing a typed RepairPatch for any supported user edit operation."""
    if kind == "preserve_shape":
        return build_preserve_shape_patch(base_revision, **kwargs)
    if kind == "change_finish_only":
        return build_change_finish_only_patch(base_revision, **kwargs)
    if kind == "add_region_detail":
        return build_add_region_detail_patch(base_revision, **kwargs)
    if kind == "rollback":
        return build_rollback_patch(base_revision, **kwargs)
    raise LocalRepairError(f"unsupported user edit operation: {kind!r}")

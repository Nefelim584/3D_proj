"""F27: Unified deterministic measurements and independent two-phase visual critic.

Combines geometric/analytic/map measurements with an independent blind visual
critic so false approvals cannot happen when a VLM echoes planner descriptions
instead of inspecting the rendered evidence.

Core invariants:

* **Explicit, non-substitutable verification methods**: every requirement is
  bound to one of ``analytic``, ``mesh_measurement``, ``map_analysis``,
  ``image_comparison``, ``vlm_observation``, or ``manual``. Methods are never
  silently substituted (e.g. a VLM guess cannot satisfy a ``mesh_measurement``
  or ``manual`` check; a draft blockout cannot satisfy ``image_comparison``).
* **Independent pre-scene expectations**: expected visible features are derived
  from the user request (and optional independent requirements) *before* any
  scene is shown — never from the planner's descriptions, construction method,
  or generator self-assessment.
* **Two-phase blind VLM review**:
  1. Phase 1 receives only opaque target IDs, camera roles, and real visual
     frames (never prompt, expected answer, construction method, or generator
     verdict). It returns factual observations (silhouette, transitions,
     visible openings, cross-section type, pattern placement & readability)
     where every observation MUST reference a concrete image region
     (:class:`ImageRegionRef`).
  2. Phase 2 separately reconciles observations against expectations, clearly
     distinguishing ``mismatch``, ``not_visible``, and
     ``missing_required_property``. Missing visibility/evidence remains
     ``unverified``, never confident ``pass`` / ``approve``.
* **Measurement precedence**: for size, count, angles, contact, depth/bore,
  recipe color, and roundness, deterministic measurements take precedence over
  VLM answers. A VLM cannot overturn a measured failure, turn a square part
  into a round one, treat a decorative line as a through-hole, or credit
  diagnostic ID-map colors as real surface finish.
* **Matched-camera reference comparison**: when an external reference is
  available, compare silhouette, landmarks, and visible regions on matched
  cameras. Without an external reference, similarity to a draft plan is never
  declared proof of conformance to the prompt.
* **Explicit availability diagnostics**: when visual review is explicitly
  requested but the projector, vision model, or required frame is unavailable,
  return explicit diagnostics and ``unverified`` — never report a skipped
  review as successful.
* **F01 negative-pair calibration**: separately track false approvals (FP) and
  false rejections (FN) on F01 conforming/known-negative pairs, comparing
  ``single_overview``, ``multi_view``, and ``multi_view_with_closeups`` under
  an identical VLM token budget.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .assembly_export import AssemblyScene, parse_scene_document
from .assembly_inputs import CorpusCase, load_corpus
from .assembly_publication import PublicationStatus
from .assembly_quality import AssemblyRequirements, evaluate_requirements
from .microdetail import load_png_rgb
from .review_bundle import (
    DIAGNOSTIC_ONLY_PASSES,
    REAL_COLOR_PASSES,
    DiagnosticColorMisuseError,
    FeatureCoverageSummary,
    ReviewBundle,
    ReviewCamera,
    VlmProfile,
    extract_focus_targets,
    render_blockout_bundle,
    require_real_color_evidence,
)

if TYPE_CHECKING:
    from .llm_clients import LLMClient

__all__ = [
    "FORBIDDEN_OBSERVER_KEYS",
    "MEASUREMENT_AUTHORITATIVE_CATEGORIES",
    "MEASUREMENT_AUTHORITATIVE_METHODS",
    "BlindObservationReport",
    "BoundRequirement",
    "CalibrationCaseOutcome",
    "CombinedReviewReport",
    "DiscrepancyKind",
    "ExpectedObservable",
    "ExpectedObservableList",
    "FramingCalibrationSummary",
    "FramingStrategy",
    "ImageRegionRef",
    "InvalidReferenceError",
    "ManualVerdict",
    "MethodSubstitutionError",
    "ObservationAspect",
    "ObservationVisibility",
    "ObserverLeakError",
    "ReferenceBundleSpec",
    "ReferenceComparisonReport",
    "ReferenceSource",
    "ReferenceView",
    "ReferenceViewComparison",
    "RepairStage",
    "StrategyBudgetPlan",
    "VerdictStatus",
    "VerificationMethod",
    "VerificationResult",
    "VisualObservation",
    "VisualReviewDiagnostic",
    "VisualReviewUnavailableReason",
    "assert_blind_observer_payload",
    "build_blind_observer_request",
    "build_expected_observables",
    "build_strategy_budget_plan",
    "calibrate_on_f01_pairs",
    "check_visual_review_availability",
    "classify_visual_call_error",
    "compare_with_reference",
    "extract_expected_observables_llm",
    "map_combined_to_publication_status",
    "method_for_requirement",
    "observe_views_blind",
    "reconcile_measurements_and_observations",
    "reconcile_observations_llm",
    "repair_stage_for_requirement",
    "run_combined_review",
    "to_scene_report_block",
    "validate_blind_observations",
    "validate_method_match",
]


# ---------------------------------------------------------------------------
# Enums, literals & errors
# ---------------------------------------------------------------------------


class VerificationMethod(StrEnum):
    """Explicit verification method bound to a requirement; never auto-substituted."""

    ANALYTIC = "analytic"
    MESH_MEASUREMENT = "mesh_measurement"
    MAP_ANALYSIS = "map_analysis"
    IMAGE_COMPARISON = "image_comparison"
    VLM_OBSERVATION = "vlm_observation"
    MANUAL = "manual"


VerdictStatus = Literal["pass", "fail", "unverified"]
RepairStage = Literal["blockout", "primary", "secondary", "micro", "bake", "export"]
FramingStrategy = Literal["single_overview", "multi_view", "multi_view_with_closeups"]
ReferenceSource = Literal["external_reference", "draft_plan", "blockout_proxy"]
ObservationAspect = Literal[
    "silhouette",
    "transitions",
    "openings",
    "cross_section",
    "pattern_placement",
    "pattern_readability",
    "surface_color_appearance",
    "arrangement",
    "seam_or_joint",
]
ObservationVisibility = Literal[
    "clearly_visible",
    "partially_visible",
    "occluded",
    "out_of_frame",
    "too_small",
]
ExpectationCategory = Literal[
    "size",
    "count",
    "angle",
    "contact",
    "depth",
    "through_hole",
    "recipe_color",
    "roundness",
    "silhouette",
    "transitions",
    "pattern",
    "seam",
    "surface_finish",
    "symmetry",
    "arrangement",
    "other",
]


class DiscrepancyKind(StrEnum):
    """Distinguishes contradiction from missing visibility and missing mandatory properties."""

    MISMATCH = "mismatch"
    NOT_VISIBLE = "not_visible"
    MISSING_REQUIRED_PROPERTY = "missing_required_property"
    METHOD_UNAVAILABLE = "method_unavailable"
    NO_EVIDENCE = "no_evidence"


class VisualReviewUnavailableReason(StrEnum):
    """Explicit diagnostic cause when a requested visual review could not execute."""

    PROJECTOR_UNAVAILABLE = "projector_unavailable"
    MODEL_UNAVAILABLE = "model_unavailable"
    MISSING_REQUIRED_FRAME = "missing_required_frame"
    DIAGNOSTIC_PASS_ONLY = "diagnostic_pass_only"


class MethodSubstitutionError(ValueError):
    """Raised when an incompatible verification method attempts to satisfy a requirement."""


class ObserverLeakError(ValueError):
    """Raised when a Phase-1 blind VLM payload leaks prompt, answer, method, or generator verdict."""


class InvalidReferenceError(ValueError):
    """Raised when a non-external source (such as a draft plan) is passed as a conformance reference."""


MEASUREMENT_AUTHORITATIVE_METHODS: frozenset[VerificationMethod] = frozenset({
    VerificationMethod.ANALYTIC,
    VerificationMethod.MESH_MEASUREMENT,
    VerificationMethod.MAP_ANALYSIS,
})

MEASUREMENT_AUTHORITATIVE_CATEGORIES: frozenset[str] = frozenset({
    "size",
    "count",
    "angle",
    "contact",
    "depth",
    "through_hole",
    "recipe_color",
    "roundness",
})

#: Payload keys that MUST NEVER appear in a blind Phase-1 visual observer request.
FORBIDDEN_OBSERVER_KEYS: frozenset[str] = frozenset({
    "prompt",
    "user_prompt",
    "intent",
    "expected_layout",
    "expected_observables",
    "expectations",
    "requirements",
    "plan",
    "assembly_plan",
    "purpose",
    "brief",
    "part_brief",
    "method",
    "construction_method",
    "recipe",
    "operations",
    "generator_verdict",
    "self_assessment",
    "previous_verdict",
    "verdict",
    "approve",
    "passed",
    "matches",
    "confidence",
    "reason",
})

_REQUIREMENT_METHOD_BY_KIND: dict[str, VerificationMethod] = {
    "size": VerificationMethod.MESH_MEASUREMENT,
    "exact": VerificationMethod.MESH_MEASUREMENT,
    "range": VerificationMethod.MESH_MEASUREMENT,
    "relative": VerificationMethod.MESH_MEASUREMENT,
    "thin_axis": VerificationMethod.MESH_MEASUREMENT,
    "support": VerificationMethod.MESH_MEASUREMENT,
    "joint": VerificationMethod.MESH_MEASUREMENT,
    "round": VerificationMethod.MESH_MEASUREMENT,
    "section_span": VerificationMethod.MESH_MEASUREMENT,
    "clearance": VerificationMethod.MESH_MEASUREMENT,
    "count": VerificationMethod.ANALYTIC,
    "surface": VerificationMethod.ANALYTIC,
    "forbidden": VerificationMethod.ANALYTIC,
    "texture": VerificationMethod.MAP_ANALYSIS,
    "unverified": VerificationMethod.VLM_OBSERVATION,
    "preference": VerificationMethod.VLM_OBSERVATION,
    "binding": VerificationMethod.ANALYTIC,
}

_REQUIREMENT_STAGE_BY_KIND: dict[str, RepairStage] = {
    "size": "blockout",
    "exact": "blockout",
    "range": "blockout",
    "relative": "blockout",
    "count": "blockout",
    "thin_axis": "blockout",
    "support": "blockout",
    "joint": "blockout",
    "round": "primary",
    "clearance": "primary",
    "section_span": "secondary",
    "surface": "micro",
    "forbidden": "micro",
    "texture": "micro",
    "unverified": "secondary",
    "preference": "micro",
    "binding": "blockout",
}

_REQUIREMENT_CATEGORY_BY_KIND: dict[str, ExpectationCategory] = {
    "size": "size",
    "exact": "size",
    "range": "size",
    "relative": "size",
    "count": "count",
    "thin_axis": "angle",
    "support": "contact",
    "joint": "contact",
    "round": "roundness",
    "section_span": "depth",
    "clearance": "through_hole",
    "surface": "recipe_color",
    "forbidden": "recipe_color",
    "texture": "pattern",
    "unverified": "other",
    "preference": "other",
    "binding": "other",
}


def method_for_requirement(item_or_kind: Any) -> VerificationMethod:
    """Return the canonical non-substitutable verification method for a requirement or kind."""
    kind = item_or_kind if isinstance(item_or_kind, str) else getattr(item_or_kind, "kind", None)
    if not isinstance(kind, str) or kind not in _REQUIREMENT_METHOD_BY_KIND:
        raise ValueError(f"unsupported requirement kind for verification method binding: {kind!r}")
    return _REQUIREMENT_METHOD_BY_KIND[kind]


def repair_stage_for_requirement(item_or_kind: Any) -> RepairStage:
    """Return the allowed repair stage that owns the root cause of a requirement."""
    kind = item_or_kind if isinstance(item_or_kind, str) else getattr(item_or_kind, "kind", None)
    if not isinstance(kind, str) or kind not in _REQUIREMENT_STAGE_BY_KIND:
        return "primary"
    return _REQUIREMENT_STAGE_BY_KIND[kind]


def validate_method_match(
    required_method: VerificationMethod,
    supplied_method: VerificationMethod,
    *,
    check_id: str = "",
) -> None:
    """Reject automatic method substitution (e.g. VLM standing in for mesh measurement or manual)."""
    if required_method != supplied_method:
        prefix = f"requirement {check_id!r}: " if check_id else ""
        raise MethodSubstitutionError(
            f"{prefix}cannot substitute verification method {supplied_method.value!r} "
            f"for required method {required_method.value!r}",
        )


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImageRegionRef:
    """Concrete region inside a specific rendered view supporting an observation or finding."""

    view_id: str
    bbox_norm: tuple[float, float, float, float]
    bbox_px: tuple[int, int, int, int] | None = None
    pass_kind: str | None = None
    mask_overlap_ratio: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.view_id, str) or not self.view_id.strip():
            raise ValueError("ImageRegionRef.view_id must be a non-empty string")
        if len(self.bbox_norm) != 4:
            raise ValueError("ImageRegionRef.bbox_norm must be a 4-tuple (x0, y0, x1, y1)")
        x0, y0, x1, y1 = (float(c) for c in self.bbox_norm)
        if not all(math.isfinite(c) for c in (x0, y0, x1, y1)):
            raise ValueError("ImageRegionRef.bbox_norm must contain finite numbers")
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(
                f"ImageRegionRef.bbox_norm must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1; got {self.bbox_norm}",
            )
        object.__setattr__(self, "bbox_norm", (x0, y0, x1, y1))

    def to_pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        x0 = max(0, min(width - 1, int(math.floor(self.bbox_norm[0] * width))))
        y0 = max(0, min(height - 1, int(math.floor(self.bbox_norm[1] * height))))
        x1 = max(x0 + 1, min(width, int(math.ceil(self.bbox_norm[2] * width))))
        y1 = max(y0 + 1, min(height, int(math.ceil(self.bbox_norm[3] * height))))
        return (x0, y0, x1, y1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "bbox_norm": [round(c, 4) for c in self.bbox_norm],
            "bbox_px": list(self.bbox_px) if self.bbox_px is not None else None,
            "pass_kind": self.pass_kind,
            "mask_overlap_ratio": (
                round(self.mask_overlap_ratio, 4) if self.mask_overlap_ratio is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class BoundRequirement:
    """Requirement explicitly bound to its verification method, expected range, and repair stage."""

    check_id: str
    description: str
    method: VerificationMethod
    required: bool = True
    category: ExpectationCategory = "other"
    affected_ids: tuple[str, ...] = ()
    expected_range: dict[str, Any] | None = None
    repair_stage: RepairStage = "primary"
    required_views: tuple[str, ...] = ()

    @property
    def measurement_authoritative(self) -> bool:
        return (
            self.method in MEASUREMENT_AUTHORITATIVE_METHODS
            or self.category in MEASUREMENT_AUTHORITATIVE_CATEGORIES
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "description": self.description,
            "method": self.method.value,
            "required": self.required,
            "category": self.category,
            "affected_ids": list(self.affected_ids),
            "expected_range": self.expected_range,
            "repair_stage": self.repair_stage,
            "required_views": list(self.required_views),
        }


@dataclass(frozen=True, slots=True)
class ExpectedObservable:
    """One expected visible or measurable feature extracted BEFORE inspecting any scene."""

    expectation_id: str
    category: ExpectationCategory
    description: str
    method: VerificationMethod
    required: bool = True
    target_role: str | None = None
    expected_range: dict[str, Any] | None = None
    repair_stage: RepairStage = "primary"
    required_views: tuple[str, ...] = ("front", "three_quarter")
    source: Literal["user_prompt", "requirements", "llm_prompt_only"] = "user_prompt"

    def to_dict(self) -> dict[str, Any]:
        return {
            "expectation_id": self.expectation_id,
            "category": self.category,
            "description": self.description,
            "method": self.method.value,
            "required": self.required,
            "target_role": self.target_role,
            "expected_range": self.expected_range,
            "repair_stage": self.repair_stage,
            "required_views": list(self.required_views),
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class ExpectedObservableList:
    """Independent checklist formed strictly from user request/requirements prior to scene viewing."""

    prompt_digest: str
    prompt_text: str
    items: tuple[ExpectedObservable, ...]
    source_mode: Literal["deterministic", "llm", "hybrid"] = "deterministic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_digest": self.prompt_digest,
            "prompt_text": self.prompt_text,
            "source_mode": self.source_mode,
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True, slots=True)
class VisualObservation:
    """One factual Phase-1 blind observation grounded to a concrete image region."""

    observation_id: str
    target_id: str
    view_id: str
    pass_kind: str
    aspect: ObservationAspect
    visibility: ObservationVisibility
    region: ImageRegionRef
    finding: str
    observed_section_type: Literal["circular", "rectangular", "polygonal", "organic", "tapered", "unknown"] | None = (
        None
    )
    observed_transitions: Literal["sharp", "chamfered", "filleted", "smooth_organic", "stepped", "unknown"] | None = (
        None
    )
    observed_opening_type: Literal["through_hole", "blind_recess", "surface_line_only", "none", "unknown"] | None = (
        None
    )
    observed_pattern_readable: bool | None = None
    observed_color_desc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "target_id": self.target_id,
            "view_id": self.view_id,
            "pass_kind": self.pass_kind,
            "aspect": self.aspect,
            "visibility": self.visibility,
            "region": self.region.to_dict(),
            "finding": self.finding,
            "observed_section_type": self.observed_section_type,
            "observed_transitions": self.observed_transitions,
            "observed_opening_type": self.observed_opening_type,
            "observed_pattern_readable": self.observed_pattern_readable,
            "observed_color_desc": self.observed_color_desc,
        }


@dataclass(frozen=True, slots=True)
class BlindObservationReport:
    """Output of Phase 1: pure visual observations without knowing prompt, plan, or method."""

    bundle_digest: str | None
    views_inspected: tuple[str, ...]
    observations: tuple[VisualObservation, ...]
    ungrounded_observations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_digest": self.bundle_digest,
            "views_inspected": list(self.views_inspected),
            "observations": [obs.to_dict() for obs in self.observations],
            "ungrounded_observations": list(self.ungrounded_observations),
        }


@dataclass(frozen=True, slots=True)
class ManualVerdict:
    """Explicit human/manual evaluation for a ``VerificationMethod.MANUAL`` requirement."""

    check_id: str
    status: VerdictStatus
    reviewer: str
    detail: str
    region: ImageRegionRef | None = None


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Unified structured F27 check outcome for measurement, map, reference, VLM, or manual checks."""

    check_id: str
    status: VerdictStatus
    method: VerificationMethod
    source: str
    measured: Any
    expected_range: dict[str, Any] | None
    affected_ids: tuple[str, ...]
    region: ImageRegionRef | None
    repair_stage: RepairStage
    detail: str
    required: bool = True
    discrepancy_kind: DiscrepancyKind | None = None
    vlm_overridden: bool = False
    override_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status,
            "method": self.method.value,
            "source": self.source,
            "measured": self.measured,
            "expected_range": self.expected_range,
            "affected_ids": list(self.affected_ids),
            "region": self.region.to_dict() if self.region is not None else None,
            "repair_stage": self.repair_stage,
            "required": self.required,
            "discrepancy_kind": self.discrepancy_kind.value if self.discrepancy_kind is not None else None,
            "detail": self.detail,
            "vlm_overridden": self.vlm_overridden,
            "override_reason": self.override_reason,
        }


@dataclass(frozen=True, slots=True)
class VisualReviewDiagnostic:
    """Explicit diagnostic status for visual review readiness/execution."""

    requested: bool
    available: bool
    status: Literal["ran", "not_requested", "unavailable"]
    reason: VisualReviewUnavailableReason | None = None
    missing_views: tuple[str, ...] = ()
    missing_passes: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "available": self.available,
            "status": self.status,
            "reason": self.reason.value if self.reason is not None else None,
            "missing_views": list(self.missing_views),
            "missing_passes": list(self.missing_passes),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class CombinedReviewReport:
    """Final combined measurement + independent visual review verdict mapped to publication."""

    overall_status: VerdictStatus
    publication_status: PublicationStatus
    bundle_digest: str | None
    expectations: ExpectedObservableList
    observations: BlindObservationReport | None
    visual_diagnostic: VisualReviewDiagnostic
    results: tuple[VerificationResult, ...]
    reference_comparison: ReferenceComparisonReport | None = None
    vlm_overrides: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "publication_status": self.publication_status,
            "bundle_digest": self.bundle_digest,
            "expectations": self.expectations.to_dict(),
            "observations": self.observations.to_dict() if self.observations is not None else None,
            "visual_diagnostic": self.visual_diagnostic.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "reference_comparison": (
                self.reference_comparison.to_dict() if self.reference_comparison is not None else None
            ),
            "vlm_overrides": self.vlm_overrides,
        }


# ---------------------------------------------------------------------------
# Phase 0: Independent Pre-Scene Expectation Checklist
# ---------------------------------------------------------------------------


_PROMPT_PATTERNS: tuple[
    tuple[re.Pattern[str], str, ExpectationCategory, VerificationMethod, RepairStage, tuple[str, ...]],
    ...,
] = (
    (
        re.compile(r"\b(through[\s-]?hole|open\s+bore|bore|passage|сквозн\w*\s+отверст)\b", re.IGNORECASE),
        "prompt:through_hole",
        "through_hole",
        VerificationMethod.MESH_MEASUREMENT,
        "primary",
        ("top", "bottom"),
    ),
    (
        re.compile(r"\b(round|circular|cylindr\w*|кругл\w*|цилиндр\w*)\b", re.IGNORECASE),
        "prompt:round_section",
        "roundness",
        VerificationMethod.MESH_MEASUREMENT,
        "primary",
        ("top", "side", "three_quarter"),
    ),
    (
        re.compile(r"\b(recessed\s+seam|seam|groove|welt|шов|канавк\w*)\b", re.IGNORECASE),
        "prompt:seam",
        "seam",
        VerificationMethod.VLM_OBSERVATION,
        "secondary",
        ("side", "closeup"),
    ),
    (
        re.compile(r"\b(smooth\s+transition|organic|sculpt\w*|плавн\w*\s+переход|органич\w*)\b", re.IGNORECASE),
        "prompt:smooth_transitions",
        "transitions",
        VerificationMethod.VLM_OBSERVATION,
        "primary",
        ("front", "side", "three_quarter"),
    ),
    (
        re.compile(
            r"\b(asymmetric\w*|shifted\s+to\s+the\s+left|straight\s+left|taper\w*|не\s*симметр\w*)\b",
            re.IGNORECASE,
        ),
        "prompt:asymmetric_silhouette",
        "silhouette",
        VerificationMethod.VLM_OBSERVATION,
        "primary",
        ("front", "top"),
    ),
    (
        re.compile(r"\b(woven|weave|pattern|relief|ribbed|fluted|узор|рельеф)\b", re.IGNORECASE),
        "prompt:pattern_relief",
        "pattern",
        VerificationMethod.MAP_ANALYSIS,
        "micro",
        ("front", "closeup"),
    ),
    (
        re.compile(r"\b(glossy|oiled\s+oak|matte|metallic|finish|глянц\w*|матов\w*)\b", re.IGNORECASE),
        "prompt:surface_finish",
        "surface_finish",
        VerificationMethod.VLM_OBSERVATION,
        "micro",
        ("three_quarter", "grazing"),
    ),
    (
        re.compile(r"\b(butt\s+joint|joint|support\w*\s+from\s+below|стык)\b", re.IGNORECASE),
        "prompt:joint_contact",
        "contact",
        VerificationMethod.MESH_MEASUREMENT,
        "blockout",
        ("front", "side"),
    ),
)


def _views_for_requirement(item: Any) -> tuple[str, ...]:
    kind = getattr(item, "kind", "")
    if kind == "clearance":
        axis = getattr(item, "axis", "z")
        return ("top", "bottom") if axis == "z" else ("front", "side")
    if kind == "round":
        axis = getattr(item, "axis", "z")
        return ("top", "side") if axis == "z" else ("front", "side")
    if kind == "section_span":
        return ("side", "closeup")
    if kind == "texture":
        return ("front", "closeup")
    if kind in ("surface", "forbidden"):
        return ("front", "three_quarter")
    if kind in ("joint", "support"):
        return ("front", "side")
    return ("front", "side", "three_quarter")


def _expected_range_for_requirement(item: Any) -> dict[str, Any] | None:
    kind = getattr(item, "kind", "")
    if kind in ("size", "exact", "section_span"):
        return {
            "axis": getattr(item, "across", None) or getattr(item, "axis", None),
            "target_m": float(item.meters),
            "tolerance_m": float(item.tolerance_m),
            "min_m": round(float(item.meters) - float(item.tolerance_m), 9),
            "max_m": round(float(item.meters) + float(item.tolerance_m), 9),
        }
    if kind == "range":
        return {"axis": item.axis, "min_m": float(item.min_m), "max_m": float(item.max_m)}
    if kind == "relative":
        return {"axis": item.axis, "offset_m": float(item.offset_m), "tolerance_m": float(item.tolerance_m)}
    if kind == "count":
        return {"count": int(item.count)}
    if kind == "round":
        return {"axis": item.axis, "min_ratio": round(1.0 - float(item.tolerance), 6), "max_ratio": 1.0}
    if kind == "clearance":
        return {"axis": item.axis, "min_radius_m": float(item.min_radius_m)}
    if kind == "joint":
        return {
            "axis": item.axis,
            "target_m": float(item.meters),
            "tolerance_m": float(item.tolerance_m),
            "min_m": round(float(item.meters) - float(item.tolerance_m), 9),
            "max_m": round(float(item.meters) + float(item.tolerance_m), 9),
        }
    if kind == "texture":
        return {"min_rgb_delta": int(item.min_rgb_delta), "min_relief_m": float(item.min_relief_m)}
    if kind == "surface":
        return {
            "base_color": item.base_color,
            "rgb_tolerance": int(item.rgb_tolerance),
            "pattern": item.pattern,
        }
    if kind == "forbidden":
        return {"forbidden_pattern": item.pattern}
    if kind == "thin_axis":
        return {"thinnest_axis": item.axis}
    if kind == "support":
        return {"supported_by": item.by or "ground"}
    return None


def _affected_ids_for_requirement(item: Any, role_map: Mapping[str, str] | None = None) -> tuple[str, ...]:
    rmap = role_map or {}
    ids: list[str] = []
    for attr in ("part", "a", "b", "by"):
        val = getattr(item, attr, None)
        if isinstance(val, str) and val:
            resolved = rmap.get(val, val)
            if resolved not in ids:
                ids.append(resolved)
    return tuple(ids) if ids else ("assembly",)


def build_expected_observables(
    prompt: str,
    *,
    requirements: AssemblyRequirements | None = None,
    role_map: Mapping[str, str] | None = None,
) -> ExpectedObservableList:
    """Derive an independent expected-feature checklist purely from user prompt & requirements.

    Never reads planner part descriptions, construction methods, recipes, or
    generator self-assessments.
    """
    prompt_clean = prompt.strip()
    prompt_digest = hashlib.sha256(prompt_clean.encode("utf-8")).hexdigest()
    items: list[ExpectedObservable] = []
    covered_categories: set[str] = set()

    if requirements is not None:
        for check in requirements.checks:
            kind = check.kind
            method = method_for_requirement(check)
            category = _REQUIREMENT_CATEGORY_BY_KIND.get(kind, "other")
            covered_categories.add(category)
            stage = repair_stage_for_requirement(check)
            desc = getattr(check, "detail", None) or f"{kind}:{check.id}"
            target_role = (
                getattr(check, "part", None)
                or getattr(check, "a", None)
                or "assembly"
            )
            items.append(
                ExpectedObservable(
                    expectation_id=check.id,
                    category=category,
                    description=str(desc),
                    method=method,
                    required=(kind != "preference"),
                    target_role=str(target_role),
                    expected_range=_expected_range_for_requirement(check),
                    repair_stage=stage,
                    required_views=_views_for_requirement(check),
                    source="requirements",
                ),
            )

    for rx, exp_id, category, method, stage, views in _PROMPT_PATTERNS:
        if category in covered_categories:
            continue
        match = rx.search(prompt_clean)
        if match is not None:
            items.append(
                ExpectedObservable(
                    expectation_id=exp_id,
                    category=category,
                    description=f"User prompt requests {match.group(0).strip()!r}",
                    method=method,
                    required=True,
                    target_role="assembly",
                    expected_range=None,
                    repair_stage=stage,
                    required_views=views,
                    source="user_prompt",
                ),
            )

    if not items:
        items.append(
            ExpectedObservable(
                expectation_id="prompt:overall_silhouette",
                category="silhouette",
                description=f"Overall object matches requested silhouette: {prompt_clean[:200]}",
                method=VerificationMethod.VLM_OBSERVATION,
                required=True,
                target_role="assembly",
                expected_range=None,
                repair_stage="primary",
                required_views=("front", "side", "three_quarter"),
                source="user_prompt",
            ),
        )

    return ExpectedObservableList(
        prompt_digest=prompt_digest,
        prompt_text=prompt_clean,
        items=tuple(items),
        source_mode="deterministic",
    )


# ---------------------------------------------------------------------------
# Phase 1: Blind VLM Observation with Mandatory Image Region Refs
# ---------------------------------------------------------------------------


def assert_blind_observer_payload(
    payload: Mapping[str, Any],
    *,
    forbidden_substrings: Sequence[str] = (),
) -> None:
    """Enforce that a Phase-1 VLM payload leaks NO prompt, answer, method, or self-assessment."""

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                key_low = str(k).casefold()
                if key_low in FORBIDDEN_OBSERVER_KEYS:
                    raise ObserverLeakError(
                        f"blind Phase-1 observer payload leaked forbidden key {k!r} at {path or 'root'}",
                    )
                _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, str) and forbidden_substrings:
            low = node.casefold()
            for sub in forbidden_substrings:
                s = sub.strip().casefold()
                if len(s) >= 8 and s in low:
                    raise ObserverLeakError(
                        f"blind Phase-1 observer payload leaked forbidden text snippet at {path}",
                    )

    _walk(payload, "")


def build_blind_observer_request(
    bundle: ReviewBundle | None = None,
    *,
    target_ids: Sequence[str] = (),
    views: Sequence[Mapping[str, Any]] | None = None,
    include_color_passes: bool = True,
) -> dict[str, Any]:
    """Build a strictly blind Phase-1 payload: ONLY view IDs, pass kinds, and opaque target IDs.

    Diagnostic ID passes (``instance_id``, ``material_id``) are never offered as
    real-color visual evidence.
    """
    view_entries: list[dict[str, Any]] = []
    if bundle is not None:
        for v in bundle.views:
            usable_passes = [
                pk for pk in sorted(v.passes)
                if pk not in DIAGNOSTIC_ONLY_PASSES or pk in ("neutral_geometry", "silhouette")
            ]
            if not include_color_passes:
                usable_passes = [pk for pk in usable_passes if pk not in REAL_COLOR_PASSES]
            if not usable_passes:
                continue
            view_entries.append({
                "view_id": v.view_id,
                "camera_kind": v.camera.kind,
                "resolution": [v.camera.resolution_x, v.camera.resolution_y],
                "passes": usable_passes,
            })
        if not target_ids:
            target_ids = tuple(sorted(bundle.instance_palette)) or tuple(sorted(bundle.part_reports))
    elif views is not None:
        for v_spec in views:
            pk = str(v_spec.get("pass_kind", "color"))
            if pk in ("instance_id", "material_id"):
                raise DiagnosticColorMisuseError(
                    f"diagnostic pass {pk!r} cannot be sent as a visual appearance frame",
                )
            view_entries.append({
                "view_id": str(v_spec["view_id"]),
                "camera_kind": str(v_spec.get("camera_kind", "standard")),
                "resolution": list(v_spec.get("resolution", [512, 512])),
                "passes": [pk],
            })

    payload: dict[str, Any] = {
        "task": "blind_visual_observation",
        "target_ids": list(dict.fromkeys(str(t) for t in target_ids if str(t).strip())),
        "views": view_entries,
        "required_aspects": [
            "silhouette",
            "transitions",
            "openings",
            "cross_section",
            "pattern_placement",
            "pattern_readability",
        ],
    }
    assert_blind_observer_payload(payload)
    return payload


class _PydanticRegion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    view_id: str = Field(min_length=1, max_length=120)
    bbox_norm: tuple[float, float, float, float]

    @model_validator(mode="after")
    def _valid_box(self) -> _PydanticRegion:
        x0, y0, x1, y1 = self.bbox_norm
        if not all(math.isfinite(c) for c in (x0, y0, x1, y1)):
            raise ValueError("bbox_norm coordinates must be finite")
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError("bbox_norm must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        return self


class _PydanticObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation_id: str = Field(min_length=1, max_length=120)
    target_id: str = Field(min_length=1, max_length=120)
    view_id: str = Field(min_length=1, max_length=120)
    pass_kind: str = Field(min_length=1, max_length=64)
    aspect: ObservationAspect
    visibility: ObservationVisibility
    region: _PydanticRegion
    finding: str = Field(min_length=1, max_length=600)
    observed_section_type: Literal["circular", "rectangular", "polygonal", "organic", "tapered", "unknown"] | None = (
        None
    )
    observed_transitions: Literal["sharp", "chamfered", "filleted", "smooth_organic", "stepped", "unknown"] | None = (
        None
    )
    observed_opening_type: Literal["through_hole", "blind_recess", "surface_line_only", "none", "unknown"] | None = (
        None
    )
    observed_pattern_readable: bool | None = None
    observed_color_desc: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _matching_view(self) -> _PydanticObservation:
        if self.region.view_id != self.view_id:
            raise ValueError("observation.region.view_id must match observation.view_id")
        return self


class _PydanticBlindObservationResponse(BaseModel):
    """Strict Phase-1 schema: observations + regions ONLY, NO verdict/approve fields."""

    model_config = ConfigDict(extra="forbid")

    observations: list[_PydanticObservation] = Field(min_length=1, max_length=128)


def _resolve_bundle_path(bundle: ReviewBundle, raw_path: str | Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute() or p.is_file():
        return p
    bdir = bundle.metadata.get("bundle_dir")
    if isinstance(bdir, str) and bdir:
        candidate = Path(bdir) / p
        if candidate.is_file():
            return candidate
    return p


def _compute_region_mask_overlap(
    bundle: ReviewBundle,
    view_id: str,
    target_id: str,
    bbox_px: tuple[int, int, int, int],
) -> float | None:
    """Measure what fraction of pixels inside ``bbox_px`` actually belong to ``target_id``."""
    view = next((v for v in bundle.views if v.view_id == view_id), None)
    if view is None or "instance_id" not in view.passes:
        return None
    target_rgb = bundle.instance_palette.get(target_id)
    if target_rgb is None:
        # Try matching part_id -> any instance belonging to that part via visibility metrics.
        inst_ids = {m.instance_id for m in bundle.visibility_metrics if m.part_id == target_id}
        target_rgbs = {bundle.instance_palette[i] for i in inst_ids if i in bundle.instance_palette}
        if not target_rgbs:
            return None
    else:
        target_rgbs = {target_rgb}
    mask_path = _resolve_bundle_path(bundle, view.passes["instance_id"].path)
    if not mask_path.is_file():
        return None
    w, h, pixels = load_png_rgb(mask_path)
    x0, y0, x1, y1 = bbox_px
    x0, y0 = max(0, min(w - 1, x0)), max(0, min(h - 1, y0))
    x1, y1 = max(x0 + 1, min(w, x1)), max(y0 + 1, min(h, y1))
    hits = 0
    total = 0
    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            total += 1
            px = pixels[row + x]
            for tr, tg, tb in target_rgbs:
                if abs(px[0] - tr) <= 4 and abs(px[1] - tg) <= 4 and abs(px[2] - tb) <= 4:
                    hits += 1
                    break
    return hits / max(1, total)


def validate_blind_observations(
    raw_payload: Mapping[str, Any],
    *,
    allowed_view_ids: Sequence[str],
    known_target_ids: Sequence[str] = (),
    bundle: ReviewBundle | None = None,
    view_resolutions: Mapping[str, tuple[int, int]] | None = None,
) -> BlindObservationReport:
    """Validate raw Phase-1 VLM observations, enforce region refs, and forbid ID-color misuse."""
    try:
        parsed = _PydanticBlindObservationResponse.model_validate(raw_payload)
    except ValidationError as exc:
        raise ValueError(f"invalid blind observation payload: {exc}") from exc

    allowed_views = set(allowed_view_ids)
    known_targets = set(known_target_ids) | {"assembly"}
    res_map: dict[str, tuple[int, int]] = dict(view_resolutions or {})
    if bundle is not None:
        for v in bundle.views:
            res_map.setdefault(v.view_id, (v.camera.resolution_x, v.camera.resolution_y))
            allowed_views.add(v.view_id)
        known_targets.update(bundle.instance_palette.keys())
        known_targets.update(bundle.part_reports.keys())

    validated_obs: list[VisualObservation] = []
    ungrounded: list[str] = []

    for item in parsed.observations:
        if item.view_id not in allowed_views:
            raise ValueError(
                f"observation {item.observation_id!r} cites unknown view {item.view_id!r}; "
                f"supplied views: {sorted(allowed_views)}",
            )
        if known_target_ids and item.target_id not in known_targets:
            raise ValueError(
                f"observation {item.observation_id!r} cites unknown target_id {item.target_id!r}",
            )
        # Never credit diagnostic ID passes for surface color / appearance / pattern readability.
        if item.pass_kind in DIAGNOSTIC_ONLY_PASSES and item.aspect in (
            "surface_color_appearance",
            "pattern_placement",
            "pattern_readability",
        ):
            raise DiagnosticColorMisuseError(
                f"observation {item.observation_id!r} used diagnostic pass {item.pass_kind!r} "
                f"for {item.aspect!r}; diagnostic ID/auxiliary maps are never surface color evidence",
            )

        res = res_map.get(item.view_id)
        region = ImageRegionRef(
            view_id=item.region.view_id,
            bbox_norm=item.region.bbox_norm,
            pass_kind=item.pass_kind,
        )
        bbox_px = region.to_pixel_box(res[0], res[1]) if res is not None else None
        overlap: float | None = None
        if bundle is not None and bbox_px is not None and item.target_id != "assembly":
            overlap = _compute_region_mask_overlap(bundle, item.view_id, item.target_id, bbox_px)
            if overlap is not None and overlap <= 0.0 and item.visibility in ("clearly_visible", "partially_visible"):
                ungrounded.append(item.observation_id)

        grounded_region = ImageRegionRef(
            view_id=region.view_id,
            bbox_norm=region.bbox_norm,
            bbox_px=bbox_px,
            pass_kind=item.pass_kind,
            mask_overlap_ratio=overlap,
        )
        validated_obs.append(
            VisualObservation(
                observation_id=item.observation_id,
                target_id=item.target_id,
                view_id=item.view_id,
                pass_kind=item.pass_kind,
                aspect=item.aspect,
                visibility=item.visibility,
                region=grounded_region,
                finding=item.finding,
                observed_section_type=item.observed_section_type,
                observed_transitions=item.observed_transitions,
                observed_opening_type=item.observed_opening_type,
                observed_pattern_readable=item.observed_pattern_readable,
                observed_color_desc=item.observed_color_desc,
            ),
        )

    return BlindObservationReport(
        bundle_digest=bundle.bundle_digest if bundle is not None else None,
        views_inspected=tuple(sorted(allowed_views)),
        observations=tuple(validated_obs),
        ungrounded_observations=tuple(ungrounded),
    )


# ---------------------------------------------------------------------------
# Visual Review Availability Diagnostics (Bullet 9)
# ---------------------------------------------------------------------------


_PROJECTOR_ERROR_TOKENS = (
    "mmproj",
    "projector",
    "image input is not supported",
    "image_url",
    "vision is not enabled",
    "multimodal",
    "does not support image",
    "requires an openai-compatible endpoint accepting images",
)

_MODEL_ERROR_TOKENS = (
    "connection refused",
    "connection error",
    "cannot connect",
    "model not found",
    "no llm",
    "requires an llm provider",
    "service unavailable",
    "503",
    "404",
)


def classify_visual_call_error(exc: BaseException) -> VisualReviewUnavailableReason | None:
    """Classify an exception from a VLM call into an explicit unavailability reason, if applicable."""
    text = str(exc).casefold()
    if isinstance(exc, DiagnosticColorMisuseError):
        return VisualReviewUnavailableReason.DIAGNOSTIC_PASS_ONLY
    if any(tok in text for tok in _PROJECTOR_ERROR_TOKENS):
        return VisualReviewUnavailableReason.PROJECTOR_UNAVAILABLE
    if any(tok in text for tok in _MODEL_ERROR_TOKENS):
        return VisualReviewUnavailableReason.MODEL_UNAVAILABLE
    if "cannot render" in text or "missing frame" in text or "missing view" in text:
        return VisualReviewUnavailableReason.MISSING_REQUIRED_FRAME
    return None


def check_visual_review_availability(
    *,
    requested: bool,
    client: Any = None,
    projector_available: bool | None = None,
    bundle: ReviewBundle | None = None,
    available_views: Sequence[str] | None = None,
    available_passes: Mapping[str, Sequence[str]] | None = None,
    required_views: Sequence[str] = (),
    required_passes: Sequence[str] = (),
) -> VisualReviewDiagnostic:
    """Check whether a requested visual review has projector, model, and required frames."""
    if not requested:
        return VisualReviewDiagnostic(
            requested=False,
            available=True,
            status="not_requested",
            reason=None,
            detail="visual review was not requested",
        )
    if projector_available is False:
        return VisualReviewDiagnostic(
            requested=True,
            available=False,
            status="unavailable",
            reason=VisualReviewUnavailableReason.PROJECTOR_UNAVAILABLE,
            detail="visual review requested but vision projector (mmproj) is unavailable",
        )
    if client is None:
        return VisualReviewDiagnostic(
            requested=True,
            available=False,
            status="unavailable",
            reason=VisualReviewUnavailableReason.MODEL_UNAVAILABLE,
            detail="visual review requested but no VLM client/model is configured",
        )

    present_views: set[str] = set(available_views or ())
    pass_map: dict[str, set[str]] = {k: set(v) for k, v in (available_passes or {}).items()}
    if bundle is not None:
        for view in bundle.views:
            present_views.add(view.view_id)
            pass_map.setdefault(view.view_id, set()).update(view.passes.keys())

    if not present_views:
        return VisualReviewDiagnostic(
            requested=True,
            available=False,
            status="unavailable",
            reason=VisualReviewUnavailableReason.MISSING_REQUIRED_FRAME,
            missing_views=tuple(required_views) or ("front",),
            detail="visual review requested but no rendered frames are available",
        )

    missing_views: list[str] = []
    for req_v in required_views:
        if req_v == "closeup":
            if not any("closeup" in vid or "focus" in vid for vid in present_views):
                missing_views.append("closeup")
        elif req_v == "grazing":
            has_grazing = any("grazing_color" in passes for passes in pass_map.values())
            if not has_grazing:
                missing_views.append("grazing")
        elif req_v not in present_views:
            missing_views.append(req_v)

    if missing_views:
        return VisualReviewDiagnostic(
            requested=True,
            available=False,
            status="unavailable",
            reason=VisualReviewUnavailableReason.MISSING_REQUIRED_FRAME,
            missing_views=tuple(missing_views),
            detail=f"visual review missing required frame(s): {', '.join(missing_views)}",
        )

    if required_passes:
        all_passes = set().union(*pass_map.values()) if pass_map else set()
        missing_passes = [p for p in required_passes if p not in all_passes]
        if missing_passes:
            only_diag = bool(all_passes) and all_passes <= set(DIAGNOSTIC_ONLY_PASSES)
            return VisualReviewDiagnostic(
                requested=True,
                available=False,
                status="unavailable",
                reason=(
                    VisualReviewUnavailableReason.DIAGNOSTIC_PASS_ONLY
                    if only_diag
                    else VisualReviewUnavailableReason.MISSING_REQUIRED_FRAME
                ),
                missing_passes=tuple(missing_passes),
                detail=f"visual review missing required pass(es): {', '.join(missing_passes)}",
            )

    return VisualReviewDiagnostic(
        requested=True,
        available=True,
        status="ran",
        reason=None,
        detail="visual review prerequisites satisfied",
    )


# ---------------------------------------------------------------------------
# Reference vs Candidate Image Comparison on Matched Cameras (Bullet 6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReferenceView:
    """One reference view image with its camera specification and optional landmarks."""

    view_id: str
    camera: ReviewCamera
    silhouette_path: Path | None = None
    color_path: Path | None = None
    landmarks_norm: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReferenceBundleSpec:
    """Reference evidence for matched-camera visual comparison.

    Only ``source="external_reference"`` is accepted as conformance proof.
    ``draft_plan`` and ``blockout_proxy`` are explicitly rejected as prompt
    conformance proof.
    """

    source: ReferenceSource
    views: tuple[ReferenceView, ...]
    label: str = "reference"


@dataclass(frozen=True, slots=True)
class ReferenceViewComparison:
    """Per-view silhouette, landmark, and visible-region comparison on matched cameras."""

    view_id: str
    cameras_matched: bool
    camera_mismatch_reason: str | None
    silhouette_iou: float | None
    silhouette_dice: float | None
    foreground_area_ratio: float | None
    landmark_mean_error_norm: float | None
    landmark_max_error_norm: float | None
    landmark_deltas: dict[str, float]
    visible_region_iou: float | None
    worst_region: ImageRegionRef | None
    status: VerdictStatus
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "cameras_matched": self.cameras_matched,
            "camera_mismatch_reason": self.camera_mismatch_reason,
            "silhouette_iou": round(self.silhouette_iou, 4) if self.silhouette_iou is not None else None,
            "silhouette_dice": round(self.silhouette_dice, 4) if self.silhouette_dice is not None else None,
            "foreground_area_ratio": (
                round(self.foreground_area_ratio, 4) if self.foreground_area_ratio is not None else None
            ),
            "landmark_mean_error_norm": (
                round(self.landmark_mean_error_norm, 4) if self.landmark_mean_error_norm is not None else None
            ),
            "landmark_max_error_norm": (
                round(self.landmark_max_error_norm, 4) if self.landmark_max_error_norm is not None else None
            ),
            "landmark_deltas": {k: round(v, 4) for k, v in self.landmark_deltas.items()},
            "visible_region_iou": (
                round(self.visible_region_iou, 4) if self.visible_region_iou is not None else None
            ),
            "worst_region": self.worst_region.to_dict() if self.worst_region is not None else None,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class ReferenceComparisonReport:
    """Aggregated result of comparing a candidate ReviewBundle against an external reference."""

    reference_source: str | None
    valid_reference: bool
    overall_status: VerdictStatus
    views: tuple[ReferenceViewComparison, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_source": self.reference_source,
            "valid_reference": self.valid_reference,
            "overall_status": self.overall_status,
            "views": [v.to_dict() for v in self.views],
            "detail": self.detail,
        }


def _cameras_match(a: ReviewCamera, b: ReviewCamera, *, pos_tol: float = 1e-3, scale_tol: float = 1e-3) -> str | None:
    if a.projection != b.projection:
        return f"projection differs ({a.projection} vs {b.projection})"
    if (a.resolution_x, a.resolution_y) != (b.resolution_x, b.resolution_y):
        return f"resolution differs ({a.resolution_x}x{a.resolution_y} vs {b.resolution_x}x{b.resolution_y})"
    if math.dist(a.location, b.location) > pos_tol:
        return f"camera location differs by {math.dist(a.location, b.location):.4f} m"
    if math.dist(a.target, b.target) > pos_tol:
        return f"camera target differs by {math.dist(a.target, b.target):.4f} m"
    if a.projection == "ORTHO":
        sa, sb = a.ortho_scale_m or 0.0, b.ortho_scale_m or 0.0
        if abs(sa - sb) > scale_tol * max(1.0, abs(sb)):
            return f"ortho_scale_m differs ({sa:.4f} vs {sb:.4f})"
    elif abs(a.focal_length_mm - b.focal_length_mm) > 0.1:
        return f"focal_length_mm differs ({a.focal_length_mm:.2f} vs {b.focal_length_mm:.2f})"
    return None


def _binary_mask_from_png(path: Path, *, is_silhouette: bool) -> tuple[int, int, list[bool]]:
    w, h, pixels = load_png_rgb(path)
    if is_silhouette:
        mask = [(r + g + b) >= 384 for r, g, b in pixels]
        return w, h, mask
    # Detect background from image corners for rendered color/clay passes.
    corners = (pixels[0], pixels[w - 1], pixels[(h - 1) * w], pixels[h * w - 1])
    bg = tuple(round(sum(c[i] for c in corners) / 4.0) for i in range(3))
    mask = [
        max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) > 12
        for r, g, b in pixels
    ]
    return w, h, mask


def _extract_silhouette_landmarks(w: int, h: int, mask: Sequence[bool]) -> dict[str, tuple[float, float]]:
    """Extract deterministic normalized characteristic keypoints from a binary silhouette."""
    sx = sy = count = 0
    min_x, min_y = w, h
    max_x, max_y = -1, -1
    top_x_sum = top_cnt = 0
    bot_x_sum = bot_cnt = 0
    left_y_sum = left_cnt = 0
    right_y_sum = right_cnt = 0

    for y in range(h):
        row = y * w
        for x in range(w):
            if mask[row + x]:
                count += 1
                sx += x
                sy += y
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if count == 0:
        return {}
    for y in range(min_y, max_y + 1):
        row = y * w
        for x in range(min_x, max_x + 1):
            if not mask[row + x]:
                continue
            if y == min_y:
                top_x_sum += x
                top_cnt += 1
            if y == max_y:
                bot_x_sum += x
                bot_cnt += 1
            if x == min_x:
                left_y_sum += y
                left_cnt += 1
            if x == max_x:
                right_y_sum += y
                right_cnt += 1
    inv_w = 1.0 / max(1, w)
    inv_h = 1.0 / max(1, h)
    return {
        "centroid": ((sx / count) * inv_w, (sy / count) * inv_h),
        "top_apex": ((top_x_sum / max(1, top_cnt)) * inv_w, min_y * inv_h),
        "bottom_base": ((bot_x_sum / max(1, bot_cnt)) * inv_w, max_y * inv_h),
        "left_extreme": (min_x * inv_w, (left_y_sum / max(1, left_cnt)) * inv_h),
        "right_extreme": (max_x * inv_w, (right_y_sum / max(1, right_cnt)) * inv_h),
        "bbox_top_left": (min_x * inv_w, min_y * inv_h),
        "bbox_bottom_right": (max_x * inv_w, max_y * inv_h),
    }


def _grid_visible_region_comparison(
    w: int,
    h: int,
    cand_mask: Sequence[bool],
    ref_mask: Sequence[bool],
    view_id: str,
    grid: int = 4,
) -> tuple[float, ImageRegionRef | None]:
    """Compare visible regions across a ``grid x grid`` spatial partition and locate worst mismatch."""
    cell_ious: list[float] = []
    worst_iou = 1.0
    worst_box: tuple[float, float, float, float] | None = None
    for gy in range(grid):
        y0 = (gy * h) // grid
        y1 = ((gy + 1) * h) // grid
        for gx in range(grid):
            x0 = (gx * w) // grid
            x1 = ((gx + 1) * w) // grid
            inter = union = 0
            for y in range(y0, y1):
                row = y * w
                for x in range(x0, x1):
                    c = cand_mask[row + x]
                    r = ref_mask[row + x]
                    if c and r:
                        inter += 1
                        union += 1
                    elif c or r:
                        union += 1
            if union == 0:
                continue
            iou = inter / union
            cell_ious.append(iou)
            if iou < worst_iou:
                worst_iou = iou
                worst_box = (x0 / w, y0 / h, x1 / w, y1 / h)
    mean_iou = sum(cell_ious) / len(cell_ious) if cell_ious else 0.0
    worst_region = (
        ImageRegionRef(view_id=view_id, bbox_norm=worst_box, pass_kind="silhouette")
        if worst_box is not None and worst_iou < 1.0
        else None
    )
    return mean_iou, worst_region


def compare_with_reference(
    candidate_bundle: ReviewBundle,
    reference: ReferenceBundleSpec | None,
    *,
    min_silhouette_iou: float = 0.85,
    max_landmark_error_norm: float = 0.06,
    min_visible_region_iou: float = 0.75,
    strict_source: bool = True,
) -> ReferenceComparisonReport:
    """Compare candidate against an external reference on matched cameras.

    Rejects draft plans or blockout proxies as conformance references.
    """
    if reference is None:
        return ReferenceComparisonReport(
            reference_source=None,
            valid_reference=False,
            overall_status="unverified",
            views=(),
            detail=(
                "no external reference supplied; similarity to a draft plan or blockout "
                "is not proof of conformance to the user request"
            ),
        )
    if reference.source != "external_reference":
        msg = (
            f"reference source {reference.source!r} is not an external reference; "
            "similarity to a draft plan cannot be declared proof of conformance to the request"
        )
        if strict_source:
            raise InvalidReferenceError(msg)
        return ReferenceComparisonReport(
            reference_source=reference.source,
            valid_reference=False,
            overall_status="unverified",
            views=(),
            detail=msg,
        )

    cand_by_id = {v.view_id: v for v in candidate_bundle.views}
    view_results: list[ReferenceViewComparison] = []

    for ref_view in reference.views:
        cand_view = cand_by_id.get(ref_view.view_id)
        if cand_view is None:
            view_results.append(
                ReferenceViewComparison(
                    view_id=ref_view.view_id,
                    cameras_matched=False,
                    camera_mismatch_reason=f"candidate bundle missing view {ref_view.view_id!r}",
                    silhouette_iou=None,
                    silhouette_dice=None,
                    foreground_area_ratio=None,
                    landmark_mean_error_norm=None,
                    landmark_max_error_norm=None,
                    landmark_deltas={},
                    visible_region_iou=None,
                    worst_region=None,
                    status="unverified",
                    detail=f"candidate missing view {ref_view.view_id!r}",
                ),
            )
            continue

        mismatch = _cameras_match(cand_view.camera, ref_view.camera)
        if mismatch is not None:
            view_results.append(
                ReferenceViewComparison(
                    view_id=ref_view.view_id,
                    cameras_matched=False,
                    camera_mismatch_reason=mismatch,
                    silhouette_iou=None,
                    silhouette_dice=None,
                    foreground_area_ratio=None,
                    landmark_mean_error_norm=None,
                    landmark_max_error_norm=None,
                    landmark_deltas={},
                    visible_region_iou=None,
                    worst_region=None,
                    status="unverified",
                    detail=f"unmatched cameras on {ref_view.view_id!r}: {mismatch}",
                ),
            )
            continue

        cand_sil = cand_view.passes.get("silhouette")
        cand_col = cand_view.passes.get("color") or cand_view.passes.get("neutral_geometry")
        ref_path = ref_view.silhouette_path or ref_view.color_path
        if ref_path is None or not ref_path.is_file():
            view_results.append(
                ReferenceViewComparison(
                    view_id=ref_view.view_id,
                    cameras_matched=True,
                    camera_mismatch_reason=None,
                    silhouette_iou=None,
                    silhouette_dice=None,
                    foreground_area_ratio=None,
                    landmark_mean_error_norm=None,
                    landmark_max_error_norm=None,
                    landmark_deltas={},
                    visible_region_iou=None,
                    worst_region=None,
                    status="unverified",
                    detail=f"reference image missing on disk for {ref_view.view_id!r}",
                ),
            )
            continue

        cand_art = cand_sil if (ref_view.silhouette_path is not None and cand_sil is not None) else cand_col or cand_sil
        cand_path = _resolve_bundle_path(candidate_bundle, cand_art.path) if cand_art is not None else None
        if cand_art is None or cand_path is None or not cand_path.is_file():
            view_results.append(
                ReferenceViewComparison(
                    view_id=ref_view.view_id,
                    cameras_matched=True,
                    camera_mismatch_reason=None,
                    silhouette_iou=None,
                    silhouette_dice=None,
                    foreground_area_ratio=None,
                    landmark_mean_error_norm=None,
                    landmark_max_error_norm=None,
                    landmark_deltas={},
                    visible_region_iou=None,
                    worst_region=None,
                    status="unverified",
                    detail=f"candidate image missing on disk for {ref_view.view_id!r}",
                ),
            )
            continue

        cw, ch, cmask = _binary_mask_from_png(
            cand_path, is_silhouette=(cand_art.pass_kind == "silhouette"),
        )
        rw, rh, rmask = _binary_mask_from_png(
            ref_path, is_silhouette=(ref_view.silhouette_path is not None and ref_path == ref_view.silhouette_path),
        )
        if (cw, ch) != (rw, rh):
            view_results.append(
                ReferenceViewComparison(
                    view_id=ref_view.view_id,
                    cameras_matched=False,
                    camera_mismatch_reason=f"image dimensions differ ({cw}x{ch} vs {rw}x{rh})",
                    silhouette_iou=None,
                    silhouette_dice=None,
                    foreground_area_ratio=None,
                    landmark_mean_error_norm=None,
                    landmark_max_error_norm=None,
                    landmark_deltas={},
                    visible_region_iou=None,
                    worst_region=None,
                    status="unverified",
                    detail=f"image dimensions differ ({cw}x{ch} vs {rw}x{rh})",
                ),
            )
            continue

        inter = sum(1 for c, r in zip(cmask, rmask, strict=True) if c and r)
        cand_area = sum(1 for c in cmask if c)
        ref_area = sum(1 for r in rmask if r)
        union = cand_area + ref_area - inter
        iou = inter / union if union > 0 else 0.0
        dice = (2.0 * inter) / (cand_area + ref_area) if (cand_area + ref_area) > 0 else 0.0
        area_ratio = cand_area / max(1, ref_area)

        cand_lm = _extract_silhouette_landmarks(cw, ch, cmask)
        ref_lm = _extract_silhouette_landmarks(rw, rh, rmask)
        if ref_view.landmarks_norm:
            ref_lm.update(ref_view.landmarks_norm)
        common_keys = sorted(set(cand_lm) & set(ref_lm))
        lm_deltas = {
            k: math.hypot(cand_lm[k][0] - ref_lm[k][0], cand_lm[k][1] - ref_lm[k][1])
            for k in common_keys
        }
        mean_lm = sum(lm_deltas.values()) / len(lm_deltas) if lm_deltas else 1.0
        max_lm = max(lm_deltas.values()) if lm_deltas else 1.0

        vis_iou, worst_reg = _grid_visible_region_comparison(cw, ch, cmask, rmask, ref_view.view_id)

        passed = (
            iou >= min_silhouette_iou
            and max_lm <= max_landmark_error_norm
            and vis_iou >= min_visible_region_iou
        )
        status: VerdictStatus = "pass" if passed else "fail"
        detail = (
            f"silhouette IoU={iou:.3f} (min {min_silhouette_iou:.2f}), "
            f"max landmark err={max_lm:.3f} (max {max_landmark_error_norm:.2f}), "
            f"visible region IoU={vis_iou:.3f} (min {min_visible_region_iou:.2f})"
        )
        view_results.append(
            ReferenceViewComparison(
                view_id=ref_view.view_id,
                cameras_matched=True,
                camera_mismatch_reason=None,
                silhouette_iou=iou,
                silhouette_dice=dice,
                foreground_area_ratio=area_ratio,
                landmark_mean_error_norm=mean_lm,
                landmark_max_error_norm=max_lm,
                landmark_deltas=lm_deltas,
                visible_region_iou=vis_iou,
                worst_region=worst_reg,
                status=status,
                detail=detail,
            ),
        )

    statuses = {v.status for v in view_results} or {"unverified"}
    overall: VerdictStatus = "fail" if "fail" in statuses else ("unverified" if "unverified" in statuses else "pass")
    return ReferenceComparisonReport(
        reference_source=reference.source,
        valid_reference=True,
        overall_status=overall,
        views=tuple(view_results),
        detail=f"compared {len(view_results)} matched view(s) against {reference.label!r}: {overall}",
    )


# ---------------------------------------------------------------------------
# Phase 2: Measurement + Independent Visual Critic Reconciliation
# ---------------------------------------------------------------------------


def _map_quality_status(status: str) -> VerdictStatus:
    if status == "ok":
        return "pass"
    if status == "failed":
        return "fail"
    return "unverified"


def _coverage_for_target(
    bundle: ReviewBundle | None,
    target_ids: Sequence[str],
    category: str,
) -> tuple[FeatureCoverageSummary | None, ImageRegionRef | None]:
    if bundle is None:
        return None, None
    target_set = set(target_ids)
    # Prefer matching FocusTarget for seams/joints/thin walls/details.
    if category in ("seam", "contact", "pattern", "through_hole", "depth"):
        for cov in bundle.coverage:
            if cov.subject_kind == "focus_target" and (
                "assembly" in target_set
                or bool(set(cov.part_ids) & target_set)
                or category in cov.subject_id.casefold()
            ):
                reg = _best_region_for_coverage(bundle, cov)
                return cov, reg
    for cov in bundle.coverage:
        if "assembly" in target_set or cov.subject_id in target_set or bool(set(cov.part_ids) & target_set):
            reg = _best_region_for_coverage(bundle, cov)
            return cov, reg
    return None, None


def _best_region_for_coverage(bundle: ReviewBundle, cov: FeatureCoverageSummary) -> ImageRegionRef | None:
    if cov.best_view_id is None:
        return None
    view = next((v for v in bundle.views if v.view_id == cov.best_view_id), None)
    if view is None:
        return None
    w, h = view.camera.resolution_x, view.camera.resolution_y
    for vis in bundle.visibility_metrics:
        if vis.view_id == cov.best_view_id and (
            vis.instance_id == cov.subject_id or vis.part_id in cov.part_ids
        ):
            if vis.bbox_px is not None:
                x0, y0, x1, y1 = vis.bbox_px
                bx0 = max(0.0, min(0.99, x0 / max(1, w)))
                by0 = max(0.0, min(0.99, y0 / max(1, h)))
                bx1 = max(bx0 + 1e-4, min(1.0, (x1 + 1) / max(1, w)))
                by1 = max(by0 + 1e-4, min(1.0, (y1 + 1) / max(1, h)))
                return ImageRegionRef(view_id=cov.best_view_id, bbox_norm=(bx0, by0, bx1, by1), bbox_px=vis.bbox_px)
    return ImageRegionRef(view_id=cov.best_view_id, bbox_norm=(0.05, 0.05, 0.95, 0.95))


def _matching_observations(
    observations: BlindObservationReport | None,
    category: str,
    target_ids: Sequence[str],
) -> list[VisualObservation]:
    if observations is None:
        return []
    aspect_map: dict[str, set[str]] = {
        "roundness": {"cross_section", "silhouette"},
        "through_hole": {"openings", "cross_section"},
        "depth": {"seam_or_joint", "openings", "silhouette"},
        "seam": {"seam_or_joint", "transitions", "silhouette"},
        "transitions": {"transitions", "silhouette"},
        "silhouette": {"silhouette", "arrangement"},
        "pattern": {"pattern_placement", "pattern_readability"},
        "surface_finish": {"surface_color_appearance", "pattern_readability"},
        "recipe_color": {"surface_color_appearance"},
        "contact": {"seam_or_joint", "arrangement"},
        "arrangement": {"arrangement", "silhouette"},
    }
    wanted_aspects = aspect_map.get(category, {"silhouette", "arrangement", "seam_or_joint"})
    target_set = set(target_ids)
    matched: list[VisualObservation] = []
    for obs in observations.observations:
        if obs.aspect not in wanted_aspects:
            continue
        if (
            "assembly" in target_set
            or obs.target_id == "assembly"
            or obs.target_id in target_set
            or any(obs.target_id.startswith(tid) or tid.startswith(obs.target_id) for tid in target_set)
        ):
            matched.append(obs)
    return matched


def _vlm_claims_pass_for_category(category: str, obs_list: Sequence[VisualObservation]) -> bool:
    for obs in obs_list:
        if obs.visibility not in ("clearly_visible", "partially_visible"):
            continue
        low = obs.finding.casefold()
        if category == "roundness":
            if obs.observed_section_type == "circular" or ("round" in low and "not round" not in low):
                return True
        elif category == "through_hole":
            if obs.observed_opening_type == "through_hole" or (
                "through hole" in low or "through-hole" in low or "open bore" in low
            ):
                return True
        elif category == "recipe_color":
            if obs.observed_color_desc:
                return True
        elif category in ("size", "count", "angle", "contact", "depth"):
            if any(tok in low for tok in ("matches", "correct", "in contact", "flush")):
                return True
    return False


def _evaluate_vlm_expectation(
    exp: ExpectedObservable,
    observations: BlindObservationReport | None,
    bundle: ReviewBundle | None,
    *,
    visual_diagnostic: VisualReviewDiagnostic,
) -> VerificationResult:
    """Reconcile one qualitative VLM expectation, distinguishing mismatch / not_visible / missing_required."""
    target_ids = (exp.target_role,) if exp.target_role else ("assembly",)
    cov, cov_region = _coverage_for_target(bundle, target_ids, exp.category)
    obs_list = _matching_observations(observations, exp.category, target_ids)

    # 1. Visual review unavailable when explicitly requested.
    if visual_diagnostic.requested and not visual_diagnostic.available:
        return VerificationResult(
            check_id=exp.expectation_id,
            status="unverified",
            method=VerificationMethod.VLM_OBSERVATION,
            source="vlm_critic:availability",
            measured=None,
            expected_range=exp.expected_range,
            affected_ids=target_ids,
            region=cov_region,
            repair_stage=exp.repair_stage,
            required=exp.required,
            discrepancy_kind=DiscrepancyKind.METHOD_UNAVAILABLE,
            detail=visual_diagnostic.detail,
        )

    # 2. Coverage check: an occluded or under-sampled feature MUST stay unverified (NOT_VISIBLE),
    # NEVER silently pass — e.g. an invisible seam stays unverified until a suitable view is rendered!
    if cov is not None and cov.coverage_status in ("occluded", "insufficient_missing_evidence"):
        return VerificationResult(
            check_id=exp.expectation_id,
            status="unverified",
            method=VerificationMethod.VLM_OBSERVATION,
            source="review_bundle:coverage",
            measured={
                "coverage_status": cov.coverage_status,
                "max_visible_pixels": cov.max_visible_pixels,
                "max_feature_size_px": cov.max_feature_size_px,
            },
            expected_range=exp.expected_range,
            affected_ids=target_ids,
            region=cov_region,
            repair_stage=exp.repair_stage,
            required=exp.required,
            discrepancy_kind=DiscrepancyKind.NOT_VISIBLE,
            detail=(
                f"{exp.expectation_id}: feature not sufficiently visible "
                f"({cov.coverage_status}: {cov.missing_evidence_reason or 'needs better view'})"
            ),
        )

    # 3. Check required views for seams/closeups when bundle is provided.
    if bundle is not None and "closeup" in exp.required_views:
        has_closeup = any("closeup" in v.view_id or "focus" in v.view_id for v in bundle.views)
        has_closeup_obs = any(
            ("closeup" in o.view_id or "focus" in o.view_id) and o.visibility == "clearly_visible"
            for o in obs_list
        )
        if not has_closeup and not has_closeup_obs and (cov is None or cov.max_feature_size_px < 8.0):
            return VerificationResult(
                check_id=exp.expectation_id,
                status="unverified",
                method=VerificationMethod.VLM_OBSERVATION,
                source="vlm_critic:phase2_reconcile",
                measured={"views_present": [v.view_id for v in bundle.views]},
                expected_range=exp.expected_range,
                affected_ids=target_ids,
                region=cov_region,
                repair_stage=exp.repair_stage,
                required=exp.required,
                discrepancy_kind=DiscrepancyKind.NOT_VISIBLE,
                detail=f"{exp.expectation_id}: required closeup/detail view is absent; cannot verify",
            )

    # 4. No observations at all -> unverified (never approve on missing evidence!).
    if not obs_list:
        return VerificationResult(
            check_id=exp.expectation_id,
            status="unverified",
            method=VerificationMethod.VLM_OBSERVATION,
            source="vlm_critic:phase2_reconcile",
            measured=None,
            expected_range=exp.expected_range,
            affected_ids=target_ids,
            region=cov_region,
            repair_stage=exp.repair_stage,
            required=exp.required,
            discrepancy_kind=DiscrepancyKind.NO_EVIDENCE,
            detail=f"{exp.expectation_id}: no blind visual observations available for {exp.category}",
        )

    # Filter out ungrounded observations (whose bbox had 0% overlap with target mask).
    ungrounded = set(observations.ungrounded_observations) if observations is not None else set()
    grounded = [o for o in obs_list if o.observation_id not in ungrounded]
    if not grounded:
        return VerificationResult(
            check_id=exp.expectation_id,
            status="unverified",
            method=VerificationMethod.VLM_OBSERVATION,
            source="vlm_critic:grounding",
            measured={"ungrounded_ids": [o.observation_id for o in obs_list]},
            expected_range=exp.expected_range,
            affected_ids=target_ids,
            region=obs_list[0].region,
            repair_stage=exp.repair_stage,
            required=exp.required,
            discrepancy_kind=DiscrepancyKind.NO_EVIDENCE,
            detail=f"{exp.expectation_id}: cited image region does not overlap target mask",
        )

    # 5. If every observation reports occluded / out_of_frame / too_small -> NOT_VISIBLE (unverified!).
    visible_obs = [o for o in grounded if o.visibility in ("clearly_visible", "partially_visible")]
    if not visible_obs:
        first = grounded[0]
        return VerificationResult(
            check_id=exp.expectation_id,
            status="unverified",
            method=VerificationMethod.VLM_OBSERVATION,
            source="vlm_critic:phase2_reconcile",
            measured={"visibility": first.visibility, "finding": first.finding},
            expected_range=exp.expected_range,
            affected_ids=target_ids,
            region=first.region,
            repair_stage=exp.repair_stage,
            required=exp.required,
            discrepancy_kind=DiscrepancyKind.NOT_VISIBLE,
            detail=f"{exp.expectation_id}: target is {first.visibility} in {first.view_id!r}; {first.finding}",
        )

    primary = visible_obs[0]
    low = primary.finding.casefold()
    desc_low = exp.description.casefold()

    # 6. Distinguish MISSING_REQUIRED_PROPERTY vs MISMATCH vs PASS on visible surfaces.
    missing_markers = (
        "no seam",
        "no groove",
        "no hole",
        "no opening",
        "missing",
        "absent",
        "uninterrupted",
        "plain uniform",
        "no pattern",
        "none visible",
    )
    if any(m in low for m in missing_markers) or (
        exp.category == "pattern" and primary.observed_pattern_readable is False
    ):
        return VerificationResult(
            check_id=exp.expectation_id,
            status="fail",
            method=VerificationMethod.VLM_OBSERVATION,
            source="vlm_critic:phase2_reconcile",
            measured=primary.to_dict(),
            expected_range=exp.expected_range,
            affected_ids=target_ids,
            region=primary.region,
            repair_stage=exp.repair_stage,
            required=exp.required,
            discrepancy_kind=DiscrepancyKind.MISSING_REQUIRED_PROPERTY,
            detail=(
                f"{exp.expectation_id}: surface clearly visible in {primary.view_id!r} "
                f"but required feature absent: {primary.finding}"
            ),
        )

    if exp.category == "transitions":
        if ("smooth" in desc_low or "organic" in desc_low) and primary.observed_transitions in (
            "sharp",
            "stepped",
        ):
            return VerificationResult(
                check_id=exp.expectation_id,
                status="fail",
                method=VerificationMethod.VLM_OBSERVATION,
                source="vlm_critic:phase2_reconcile",
                measured=primary.to_dict(),
                expected_range=exp.expected_range,
                affected_ids=target_ids,
                region=primary.region,
                repair_stage=exp.repair_stage,
                required=exp.required,
                discrepancy_kind=DiscrepancyKind.MISMATCH,
                detail=f"{exp.expectation_id}: expected smooth transitions, observed {primary.observed_transitions}",
            )
    if exp.category == "silhouette":
        if ("asymmetric" in desc_low or "taper" in desc_low or "left" in desc_low) and (
            "symmetric" in low and "asymmetric" not in low
        ):
            return VerificationResult(
                check_id=exp.expectation_id,
                status="fail",
                method=VerificationMethod.VLM_OBSERVATION,
                source="vlm_critic:phase2_reconcile",
                measured=primary.to_dict(),
                expected_range=exp.expected_range,
                affected_ids=target_ids,
                region=primary.region,
                repair_stage=exp.repair_stage,
                required=exp.required,
                discrepancy_kind=DiscrepancyKind.MISMATCH,
                detail=f"{exp.expectation_id}: silhouette mismatch: {primary.finding}",
            )
    if exp.category == "seam":
        is_smooth = any(w in low for w in ("smooth", "flat", "flush", "continuous"))
        if is_smooth and "seam" not in low and "recess" not in low:
            return VerificationResult(
                check_id=exp.expectation_id,
                status="fail",
                method=VerificationMethod.VLM_OBSERVATION,
                source="vlm_critic:phase2_reconcile",
                measured=primary.to_dict(),
                expected_range=exp.expected_range,
                affected_ids=target_ids,
                region=primary.region,
                repair_stage=exp.repair_stage,
                required=exp.required,
                discrepancy_kind=DiscrepancyKind.MISSING_REQUIRED_PROPERTY,
                detail=f"{exp.expectation_id}: expected visible seam, observed {primary.finding}",
            )

    if primary.visibility == "partially_visible" and exp.category in ("seam", "pattern", "surface_finish"):
        return VerificationResult(
            check_id=exp.expectation_id,
            status="unverified",
            method=VerificationMethod.VLM_OBSERVATION,
            source="vlm_critic:phase2_reconcile",
            measured=primary.to_dict(),
            expected_range=exp.expected_range,
            affected_ids=target_ids,
            region=primary.region,
            repair_stage=exp.repair_stage,
            required=exp.required,
            discrepancy_kind=DiscrepancyKind.NOT_VISIBLE,
            detail=f"{exp.expectation_id}: only partially visible in {primary.view_id!r}; needs clear close-up",
        )

    return VerificationResult(
        check_id=exp.expectation_id,
        status="pass",
        method=VerificationMethod.VLM_OBSERVATION,
        source="vlm_critic:phase2_reconcile",
        measured=primary.to_dict(),
        expected_range=exp.expected_range,
        affected_ids=target_ids,
        region=primary.region,
        repair_stage=exp.repair_stage,
        required=exp.required,
        discrepancy_kind=None,
        detail=f"{exp.expectation_id}: observed in {primary.view_id!r}: {primary.finding}",
    )


def map_combined_to_publication_status(
    results: Sequence[VerificationResult],
    *,
    visual_diagnostic: VisualReviewDiagnostic | None = None,
    technical_ok: bool = True,
    export_ok: bool = True,
) -> PublicationStatus:
    """Map F27 structured verification results + diagnostics to ``assembly_publication.PublicationStatus``."""
    if not technical_ok:
        return "failed"
    required_results = [r for r in results if r.required]
    if any(r.status == "fail" for r in required_results):
        return "rejected"
    if visual_diagnostic is not None and visual_diagnostic.requested and not visual_diagnostic.available:
        return "unverified"
    if not required_results or any(r.status == "unverified" for r in required_results) or not export_ok:
        return "unverified"
    return "accepted"


def to_scene_report_block(report: CombinedReviewReport) -> dict[str, Any]:
    """Convert a CombinedReviewReport into the ``report['scene']`` block consumed by publication."""
    scene_status = {
        "pass": "approved",
        "fail": "rejected",
        "unverified": "unverified",
    }[report.overall_status]
    if report.visual_diagnostic.requested and not report.visual_diagnostic.available:
        scene_status = "unverified"
    return {
        "status": scene_status,
        "requested": report.visual_diagnostic.requested,
        "bundle_digest": report.bundle_digest,
        "diagnostic": report.visual_diagnostic.to_dict(),
        "vlm_overrides": report.vlm_overrides,
        "results": [r.to_dict() for r in report.results],
        "publication_status": report.publication_status,
    }


def reconcile_measurements_and_observations(
    *,
    prompt: str,
    scene: AssemblyScene | None = None,
    requirements: AssemblyRequirements | None = None,
    role_map: Mapping[str, str] | None = None,
    expectations: ExpectedObservableList | None = None,
    observations: BlindObservationReport | None = None,
    bundle: ReviewBundle | None = None,
    reference: ReferenceBundleSpec | None = None,
    manual_verdicts: Sequence[ManualVerdict] = (),
    extra_requirements: Sequence[BoundRequirement] = (),
    visual_diagnostic: VisualReviewDiagnostic | None = None,
    technical_ok: bool = True,
    export_ok: bool = True,
) -> CombinedReviewReport:
    """Unify deterministic measurements, map/material audits, reference diffs, and blind VLM observations.

    Enforces:
    1. Method non-substitutability (VLM never satisfies measurement/manual checks).
    2. Measurement precedence over VLM on size, count, angles, contact, depth/bore,
       recipe color, and roundness.
    3. Decorative lines never pass as through-holes.
    4. Diagnostic ID-map colors never count as real surface finish/color.
    5. Invisible/occluded features remain ``unverified``, never ``pass``.
    6. Requested-but-unavailable visual review stays ``unverified`` with explicit diagnostics.
    """
    exp_list = expectations or build_expected_observables(prompt, requirements=requirements, role_map=role_map)
    vdiag = visual_diagnostic or VisualReviewDiagnostic(
        requested=False,
        available=True,
        status="not_requested",
        detail="visual review was not requested",
    )
    manual_by_id = {mv.check_id: mv for mv in manual_verdicts}
    results: list[VerificationResult] = []
    handled_ids: set[str] = set()
    vlm_overrides = 0

    # 1. Deterministic measurement pass via assembly_quality.evaluate_requirements.
    if requirements is not None:
        quality = evaluate_requirements(scene, requirements, role_map=dict(role_map or {}))
        req_by_id = {c.id: c for c in requirements.checks}
        for chk in quality["checks"]:
            cid = chk["id"]
            kind = chk["kind"]
            req_obj = req_by_id.get(cid)
            method = method_for_requirement(kind)
            stage = repair_stage_for_requirement(kind)
            category = _REQUIREMENT_CATEGORY_BY_KIND.get(kind, "other")
            affected = _affected_ids_for_requirement(req_obj, role_map) if req_obj is not None else ("assembly",)
            expected_range = _expected_range_for_requirement(req_obj) if req_obj is not None else None
            status = _map_quality_status(chk["status"])
            required = kind != "preference"
            _, region = _coverage_for_target(bundle, affected, category)

            # For qualitative/unverified checks, delegate to VLM reconciliation (never auto-pass!).
            if kind in ("unverified", "preference"):
                exp_match = next((e for e in exp_list.items if e.expectation_id == cid), None)
                if exp_match is not None and (observations is not None or vdiag.requested):
                    v_res = _evaluate_vlm_expectation(exp_match, observations, bundle, visual_diagnostic=vdiag)
                    results.append(v_res)
                    handled_ids.add(cid)
                    continue
                results.append(
                    VerificationResult(
                        check_id=cid,
                        status="unverified",
                        method=method,
                        source=f"assembly_quality:{kind}",
                        measured=chk.get("measurement"),
                        expected_range=expected_range,
                        affected_ids=affected,
                        region=region,
                        repair_stage=stage,
                        required=required,
                        discrepancy_kind=DiscrepancyKind.NO_EVIDENCE,
                        detail=chk["detail"],
                    ),
                )
                handled_ids.add(cid)
                continue

            # Authoritative deterministic measurement: VLM CANNOT overturn measured failures!
            matched_obs = _matching_observations(observations, category, affected)
            vlm_claimed_pass = _vlm_claims_pass_for_category(category, matched_obs)
            overridden = False
            override_reason: str | None = None
            discrepancy: DiscrepancyKind | None = None
            if status == "fail":
                discrepancy = DiscrepancyKind.MISMATCH
                if vlm_claimed_pass:
                    overridden = True
                    vlm_overrides += 1
                    override_reason = (
                        f"measurement_precedence: {method.value} failed ({chk['detail']}); "
                        "VLM observation cannot overturn measured failure"
                    )
            elif status == "unverified":
                discrepancy = DiscrepancyKind.NO_EVIDENCE

            results.append(
                VerificationResult(
                    check_id=cid,
                    status=status,
                    method=method,
                    source=f"assembly_quality:{kind}",
                    measured=chk.get("measurement") if "measurement" in chk else chk["detail"],
                    expected_range=expected_range,
                    affected_ids=affected,
                    region=region,
                    repair_stage=stage,
                    required=required,
                    discrepancy_kind=discrepancy,
                    detail=chk["detail"],
                    vlm_overridden=overridden,
                    override_reason=override_reason,
                ),
            )
            handled_ids.add(cid)

    # 2. Bundle material/lit appearance audits (MAP_ANALYSIS — strictly real-color passes, never ID maps).
    if bundle is not None:
        for mat_ev in bundle.material_inspections:
            sa = mat_ev.shader_audit
            sa_passed = sa.status != "failed"
            results.append(
                VerificationResult(
                    check_id=f"shader:{mat_ev.part_id}",
                    status="pass" if sa_passed else "fail",
                    method=VerificationMethod.ANALYTIC,
                    source="review_bundle:shader_audit",
                    measured=sa.to_dict(),
                    expected_range={"base_color": sa.declared_base_color_hex},
                    affected_ids=(mat_ev.part_id,),
                    region=None,
                    repair_stage="micro",
                    required=True,
                    discrepancy_kind=None if sa_passed else DiscrepancyKind.MISMATCH,
                    detail="; ".join(sa.violations) if sa.violations else "shader parameters match spec",
                ),
            )
            la = mat_ev.lit_appearance
            # Guard: verify the audited pass is a real-color pass (never diagnostic ID!).
            view_obj = next((v for v in bundle.views if v.view_id == la.view_id), None)
            if view_obj is not None and la.color_pass_kind in view_obj.passes:
                require_real_color_evidence(view_obj.passes[la.color_pass_kind])
            lit_status: VerdictStatus = (
                "fail" if la.status == "failed"
                else ("unverified" if la.status == "unverified" else "pass")
            )
            lit_disc = (
                None if lit_status == "pass"
                else (DiscrepancyKind.NOT_VISIBLE if lit_status == "unverified" else DiscrepancyKind.MISMATCH)
            )
            lit_notes = (*la.violations, *la.warnings)
            results.append(
                VerificationResult(
                    check_id=f"lit_appearance:{mat_ev.part_id}:{la.view_id}",
                    status=lit_status,
                    method=VerificationMethod.MAP_ANALYSIS,
                    source=f"review_bundle:lit_appearance:{la.color_pass_kind}",
                    measured=la.to_dict(),
                    expected_range={"visible_pixels_min": 16},
                    affected_ids=(mat_ev.part_id,),
                    region=ImageRegionRef(
                        view_id=la.view_id,
                        bbox_norm=(0.05, 0.05, 0.95, 0.95),
                        pass_kind=la.color_pass_kind,
                    ),
                    repair_stage="micro",
                    required=True,
                    discrepancy_kind=lit_disc,
                    detail="; ".join(lit_notes) if lit_notes else f"lit appearance {la.status}",
                ),
            )

    # 3. Extra explicitly bound requirements (including MANUAL or custom checks).
    for breq in extra_requirements:
        if breq.check_id in handled_ids:
            continue
        if breq.method == VerificationMethod.MANUAL:
            mv = manual_by_id.get(breq.check_id)
            if mv is None:
                results.append(
                    VerificationResult(
                        check_id=breq.check_id,
                        status="unverified",
                        method=VerificationMethod.MANUAL,
                        source="manual:pending",
                        measured=None,
                        expected_range=breq.expected_range,
                        affected_ids=breq.affected_ids or ("assembly",),
                        region=None,
                        repair_stage=breq.repair_stage,
                        required=breq.required,
                        discrepancy_kind=DiscrepancyKind.NO_EVIDENCE,
                        detail=f"manual evaluation required for {breq.check_id!r}; automated methods cannot substitute",
                    ),
                )
            else:
                results.append(
                    VerificationResult(
                        check_id=breq.check_id,
                        status=mv.status,
                        method=VerificationMethod.MANUAL,
                        source=f"manual:{mv.reviewer}",
                        measured={"reviewer": mv.reviewer},
                        expected_range=breq.expected_range,
                        affected_ids=breq.affected_ids or ("assembly",),
                        region=mv.region,
                        repair_stage=breq.repair_stage,
                        required=breq.required,
                        discrepancy_kind=(
                            None if mv.status == "pass"
                            else (DiscrepancyKind.MISMATCH if mv.status == "fail" else DiscrepancyKind.NO_EVIDENCE)
                        ),
                        detail=mv.detail,
                    ),
                )
            handled_ids.add(breq.check_id)
        elif breq.method == VerificationMethod.VLM_OBSERVATION:
            exp_proxy = ExpectedObservable(
                expectation_id=breq.check_id,
                category=breq.category,
                description=breq.description,
                method=breq.method,
                required=breq.required,
                target_role=breq.affected_ids[0] if breq.affected_ids else "assembly",
                expected_range=breq.expected_range,
                repair_stage=breq.repair_stage,
                required_views=breq.required_views or ("front", "three_quarter"),
            )
            results.append(_evaluate_vlm_expectation(exp_proxy, observations, bundle, visual_diagnostic=vdiag))
            handled_ids.add(breq.check_id)
        else:
            # Measurement/analytic/map/image requirement without executed measurement MUST stay unverified!
            # VLM is never allowed to substitute for it.
            matched_obs = _matching_observations(observations, breq.category, breq.affected_ids or ("assembly",))
            overridden = _vlm_claims_pass_for_category(breq.category, matched_obs)
            if overridden:
                vlm_overrides += 1
            results.append(
                VerificationResult(
                    check_id=breq.check_id,
                    status="unverified",
                    method=breq.method,
                    source=f"{breq.method.value}:missing",
                    measured=None,
                    expected_range=breq.expected_range,
                    affected_ids=breq.affected_ids or ("assembly",),
                    region=matched_obs[0].region if matched_obs else None,
                    repair_stage=breq.repair_stage,
                    required=breq.required,
                    discrepancy_kind=DiscrepancyKind.NO_EVIDENCE,
                    detail=(
                        f"required {breq.method.value} measurement not provided for {breq.check_id!r}; "
                        "VLM observation cannot substitute"
                    ),
                    vlm_overridden=overridden,
                    override_reason=(
                        f"method_non_substitutable: {breq.method.value} cannot be satisfied by vlm_observation"
                        if overridden
                        else None
                    ),
                ),
            )
            handled_ids.add(breq.check_id)

    # 4. Prompt-derived independent expectations not already handled by explicit requirements.
    for exp in exp_list.items:
        if exp.expectation_id in handled_ids:
            continue
        if exp.method == VerificationMethod.VLM_OBSERVATION:
            results.append(_evaluate_vlm_expectation(exp, observations, bundle, visual_diagnostic=vdiag))
            handled_ids.add(exp.expectation_id)
        elif exp.category == "through_hole":
            # Decorative line vs through-hole invariant: VLM cannot certify a through-hole without
            # mesh measurement, and if VLM explicitly reports surface_line_only / blind_recess / none -> fail!
            matched_obs = _matching_observations(observations, "through_hole", (exp.target_role or "assembly",))
            if any(o.observed_opening_type in ("surface_line_only", "blind_recess", "none") for o in matched_obs):
                bad = next(
                    o for o in matched_obs if o.observed_opening_type in ("surface_line_only", "blind_recess", "none")
                )
                results.append(
                    VerificationResult(
                        check_id=exp.expectation_id,
                        status="fail",
                        method=VerificationMethod.MESH_MEASUREMENT,
                        source="visual_critic:through_hole_guard",
                        measured={"observed_opening_type": bad.observed_opening_type, "finding": bad.finding},
                        expected_range={"opening_type": "through_hole"},
                        affected_ids=(exp.target_role or "assembly",),
                        region=bad.region,
                        repair_stage="primary",
                        required=exp.required,
                        discrepancy_kind=DiscrepancyKind.MISMATCH,
                        detail=(
                            f"decorative line / {bad.observed_opening_type} cannot satisfy through-hole requirement"
                        ),
                    ),
                )
            else:
                vlm_claimed = _vlm_claims_pass_for_category("through_hole", matched_obs)
                if vlm_claimed:
                    vlm_overrides += 1
                results.append(
                    VerificationResult(
                        check_id=exp.expectation_id,
                        status="unverified",
                        method=VerificationMethod.MESH_MEASUREMENT,
                        source="visual_critic:through_hole_guard",
                        measured=None,
                        expected_range={"opening_type": "through_hole"},
                        affected_ids=(exp.target_role or "assembly",),
                        region=matched_obs[0].region if matched_obs else None,
                        repair_stage="primary",
                        required=exp.required,
                        discrepancy_kind=DiscrepancyKind.NO_EVIDENCE,
                        detail="through-hole requires geometric clearance measurement; VLM alone cannot pass it",
                        vlm_overridden=vlm_claimed,
                        override_reason=(
                            "measurement_precedence: through-hole requires mesh clearance check"
                            if vlm_claimed
                            else None
                        ),
                    ),
                )
            handled_ids.add(exp.expectation_id)
        elif exp.method in MEASUREMENT_AUTHORITATIVE_METHODS:
            # Prompt mentioned a measurable property (e.g. round/contact/pattern) with no measurement supplied yet:
            # stay unverified rather than letting VLM silently pass it.
            matched_obs = _matching_observations(observations, exp.category, (exp.target_role or "assembly",))
            vlm_claimed = _vlm_claims_pass_for_category(exp.category, matched_obs)
            if vlm_claimed:
                vlm_overrides += 1
            results.append(
                VerificationResult(
                    check_id=exp.expectation_id,
                    status="unverified",
                    method=exp.method,
                    source=f"{exp.method.value}:unmeasured",
                    measured=None,
                    expected_range=exp.expected_range,
                    affected_ids=(exp.target_role or "assembly",),
                    region=matched_obs[0].region if matched_obs else None,
                    repair_stage=exp.repair_stage,
                    required=exp.required,
                    discrepancy_kind=DiscrepancyKind.NO_EVIDENCE,
                    detail=f"{exp.expectation_id}: requires {exp.method.value} measurement; VLM cannot substitute",
                    vlm_overridden=vlm_claimed,
                    override_reason=(
                        f"method_non_substitutable: {exp.method.value} required" if vlm_claimed else None
                    ),
                ),
            )
            handled_ids.add(exp.expectation_id)

    # 5. External reference comparison on matched cameras (if reference provided).
    ref_report: ReferenceComparisonReport | None = None
    if reference is not None and bundle is not None:
        ref_report = compare_with_reference(bundle, reference, strict_source=True)
        for vcomp in ref_report.views:
            results.append(
                VerificationResult(
                    check_id=f"reference:{vcomp.view_id}",
                    status=vcomp.status,
                    method=VerificationMethod.IMAGE_COMPARISON,
                    source=f"reference_comparison:{vcomp.view_id}",
                    measured=vcomp.to_dict(),
                    expected_range={"min_silhouette_iou": 0.85, "max_landmark_error_norm": 0.06},
                    affected_ids=("assembly",),
                    region=vcomp.worst_region,
                    repair_stage="primary",
                    required=True,
                    discrepancy_kind=(
                        None if vcomp.status == "pass"
                        else (DiscrepancyKind.NOT_VISIBLE if vcomp.status == "unverified" else DiscrepancyKind.MISMATCH)
                    ),
                    detail=vcomp.detail,
                ),
            )

    # 6. If visual review was explicitly requested and unavailable, emit explicit diagnostic result.
    if vdiag.requested and not vdiag.available:
        results.append(
            VerificationResult(
                check_id="visual_review:availability",
                status="unverified",
                method=VerificationMethod.VLM_OBSERVATION,
                source="visual_review:availability",
                measured=vdiag.to_dict(),
                expected_range={"available": True},
                affected_ids=("assembly",),
                region=None,
                repair_stage="export",
                required=True,
                discrepancy_kind=DiscrepancyKind.METHOD_UNAVAILABLE,
                detail=vdiag.detail,
            ),
        )

    required_statuses = {r.status for r in results if r.required}
    if "fail" in required_statuses:
        overall: VerdictStatus = "fail"
    elif not required_statuses or "unverified" in required_statuses or (vdiag.requested and not vdiag.available):
        overall = "unverified"
    else:
        overall = "pass"

    pub_status = map_combined_to_publication_status(
        results,
        visual_diagnostic=vdiag,
        technical_ok=technical_ok,
        export_ok=export_ok,
    )

    return CombinedReviewReport(
        overall_status=overall,
        publication_status=pub_status,
        bundle_digest=bundle.bundle_digest if bundle is not None else None,
        expectations=exp_list,
        observations=observations,
        visual_diagnostic=vdiag,
        results=tuple(results),
        reference_comparison=ref_report,
        vlm_overrides=vlm_overrides,
    )


# ---------------------------------------------------------------------------
# Async LLM / VLM Entrypoints (Phase 0, Phase 1, Phase 2, End-to-End)
# ---------------------------------------------------------------------------


_EXPECTATION_PROMPT = (
    "Derive a checklist of expected visible features strictly from the user's request.\n"
    "You have NOT seen any 3D model, plan, or construction method. Do not guess implementation details.\n"
    'Return JSON: {"items":[{"expectation_id":"...",'
    '"category":"silhouette|transitions|through_hole|roundness|seam|pattern|'
    'surface_finish|contact|arrangement|other",'
    '"description":"what should be visibly checked","required":true,"required_views":["front","side"]}]}.'
)

_BLIND_OBSERVE_PROMPT = (
    "Inspect ONLY the supplied rendered views and report factual visual observations by target_id and view_id.\n"
    "You are NOT told what the object is supposed to be, how it was built, or any prior verdict.\n"
    "Describe ONLY what is visibly present: silhouette, transitions, visible openings "
    "(distinguish true through-holes showing background from blind recesses or dark surface lines), "
    "cross-section shape, pattern placement and readability.\n"
    'For EVERY observation you MUST provide a normalized bounding box region '
    '{"view_id":"...","bbox_norm":[x0,y0,x1,y1]} pointing to the exact image area supporting it.\n'
    "If a feature is occluded, out of frame, or too small to judge, report visibility as "
    "occluded, out_of_frame, or too_small — NEVER guess.\n"
    'Return ONLY {"observations":[...]}. Do NOT return any verdict, pass/fail, or approval.'
)

_RECONCILE_PROMPT = (
    "Compare the independent expected_observables list against the blind visual observations.\n"
    "You do NOT see the generator's plan, construction method, or self-assessment.\n"
    'For each expectation decide status: "pass", "fail", or "unverified", and discrepancy_kind:\n'
    '- null when status == "pass"\n'
    '- "mismatch" when the visible feature contradicts the expectation\n'
    '- "not_visible" when the feature is occluded, out of frame, too small, or missing a suitable view '
    '(status MUST be "unverified", NEVER "pass")\n'
    '- "missing_required_property" when the relevant area IS clearly visible and the mandatory property '
    'is absent (status MUST be "fail")\n'
    'Return ONLY {"decisions":[{"expectation_id":"...","status":"pass|fail|unverified",'
    '"discrepancy_kind":null|"mismatch"|"not_visible"|"missing_required_property",'
    '"detail":"...","observation_id":null|"..."}]}.'
)


class _PydanticExpectationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expectation_id: str = Field(min_length=1, max_length=120)
    category: ExpectationCategory
    description: str = Field(min_length=1, max_length=400)
    required: bool = True
    required_views: list[str] = Field(default_factory=lambda: ["front", "three_quarter"], max_length=8)


class _PydanticExpectationList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[_PydanticExpectationItem] = Field(min_length=1, max_length=32)


class _PydanticReconcileItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expectation_id: str = Field(min_length=1, max_length=120)
    status: VerdictStatus
    discrepancy_kind: Literal["mismatch", "not_visible", "missing_required_property", "no_evidence"] | None = None
    detail: str = Field(min_length=1, max_length=400)
    observation_id: str | None = Field(default=None, max_length=120)

    @model_validator(mode="after")
    def _consistent_verdict(self) -> _PydanticReconcileItem:
        if self.status == "pass" and self.discrepancy_kind is not None:
            raise ValueError("a passing decision cannot carry a discrepancy_kind")
        if self.discrepancy_kind in ("not_visible", "no_evidence") and self.status == "pass":
            raise ValueError("missing visibility or evidence can never be approved as pass")
        if self.discrepancy_kind == "not_visible" and self.status != "unverified":
            raise ValueError("not_visible must have status='unverified'")
        return self


class _PydanticReconcileResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[_PydanticReconcileItem] = Field(min_length=1, max_length=64)


async def extract_expected_observables_llm(
    client: LLMClient | None,
    prompt: str,
    *,
    requirements: AssemblyRequirements | None = None,
    role_map: Mapping[str, str] | None = None,
    trace: dict[str, Any] | None = None,
) -> ExpectedObservableList:
    """Phase 0 (LLM + deterministic merge): derive independent expectations from prompt ONLY."""
    base = build_expected_observables(prompt, requirements=requirements, role_map=role_map)
    if client is None:
        return base

    from .assembly_agent import _ask

    payload = await _ask(
        client,
        "F27 Independent Expectations",
        _EXPECTATION_PROMPT,
        {"prompt": prompt.strip()},
        4096,
        schema=_PydanticExpectationList.model_json_schema(),
        role="critic",
    )
    parsed = _PydanticExpectationList.model_validate(payload)
    if trace is not None:
        trace["independent_expectations"] = parsed.model_dump(mode="json")

    merged = list(base.items)
    seen_ids = {item.expectation_id for item in merged}
    for item in parsed.items:
        if item.expectation_id in seen_ids:
            continue
        method = (
            VerificationMethod.MESH_MEASUREMENT
            if item.category in ("size", "angle", "contact", "depth", "through_hole", "roundness")
            else (
                VerificationMethod.ANALYTIC
                if item.category in ("count", "recipe_color")
                else (
                    VerificationMethod.MAP_ANALYSIS
                    if item.category == "pattern"
                    else VerificationMethod.VLM_OBSERVATION
                )
            )
        )
        stage: RepairStage = (
            "blockout" if item.category in ("size", "count", "contact", "angle")
            else ("primary" if item.category in ("roundness", "through_hole", "silhouette", "transitions")
                  else ("secondary" if item.category in ("seam", "depth") else "micro"))
        )
        merged.append(
            ExpectedObservable(
                expectation_id=item.expectation_id,
                category=item.category,
                description=item.description,
                method=method,
                required=item.required,
                target_role="assembly",
                expected_range=None,
                repair_stage=stage,
                required_views=tuple(item.required_views) or ("front", "three_quarter"),
                source="llm_prompt_only",
            ),
        )
        seen_ids.add(item.expectation_id)

    return ExpectedObservableList(
        prompt_digest=base.prompt_digest,
        prompt_text=base.prompt_text,
        items=tuple(merged),
        source_mode="hybrid",
    )


async def observe_views_blind(
    client: LLMClient | None,
    bundle: ReviewBundle,
    *,
    target_ids: Sequence[str] = (),
    forbidden_substrings: Sequence[str] = (),
    trace: dict[str, Any] | None = None,
) -> BlindObservationReport:
    """Phase 1 (VLM): blindly observe rendered views by ID & view with mandatory image regions."""
    request = build_blind_observer_request(bundle, target_ids=target_ids)
    assert_blind_observer_payload(request, forbidden_substrings=forbidden_substrings)

    images_b64: list[str] = []
    allowed_views: list[str] = []
    for view in bundle.views:
        # Select real visual pass in priority order; never send instance_id/material_id as appearance!
        chosen = (
            view.passes.get("color")
            or view.passes.get("grazing_color")
            or view.passes.get("baked_color")
            or view.passes.get("neutral_geometry")
            or view.passes.get("silhouette")
        )
        if chosen is None:
            continue
        p = _resolve_bundle_path(bundle, chosen.path)
        if p.is_file():
            images_b64.append(base64.b64encode(p.read_bytes()).decode("ascii"))
            allowed_views.append(view.view_id)

    if not images_b64:
        raise ValueError("missing frame: no readable visual pass PNGs found in ReviewBundle")

    from .assembly_agent import _ask

    payload = await _ask(
        client,
        "F27 Blind Visual Observation",
        _BLIND_OBSERVE_PROMPT,
        request,
        8192,
        images=images_b64,
        schema=_PydanticBlindObservationResponse.model_json_schema(),
        role="critic",
    )
    report = validate_blind_observations(
        payload,
        allowed_view_ids=allowed_views,
        known_target_ids=request["target_ids"],
        bundle=bundle,
    )
    if trace is not None:
        trace["blind_observations"] = report.to_dict()
    return report


async def reconcile_observations_llm(
    client: LLMClient | None,
    expectations: ExpectedObservableList,
    observations: BlindObservationReport,
    *,
    trace: dict[str, Any] | None = None,
) -> dict[str, _PydanticReconcileItem]:
    """Phase 2 (LLM): separately compare blind observations to expectations without seeing generator plan."""
    if client is None:
        return {}
    qualitative = [e for e in expectations.items if e.method == VerificationMethod.VLM_OBSERVATION]
    if not qualitative:
        return {}

    from .assembly_agent import _ask

    request = {
        "expected_observables": [e.to_dict() for e in qualitative],
        "blind_observations": [o.to_dict() for o in observations.observations],
    }
    payload = await _ask(
        client,
        "F27 Independent Reconciliation",
        _RECONCILE_PROMPT,
        request,
        4096,
        schema=_PydanticReconcileResponse.model_json_schema(),
        role="critic",
    )
    parsed = _PydanticReconcileResponse.model_validate(payload)
    if trace is not None:
        trace["visual_reconciliation"] = parsed.model_dump(mode="json")
    return {item.expectation_id: item for item in parsed.decisions}


async def run_combined_review(
    *,
    prompt: str,
    scene: AssemblyScene | None = None,
    requirements: AssemblyRequirements | None = None,
    role_map: Mapping[str, str] | None = None,
    bundle: ReviewBundle | None = None,
    reference: ReferenceBundleSpec | None = None,
    client: LLMClient | None = None,
    visual_review_requested: bool = False,
    projector_available: bool | None = None,
    manual_verdicts: Sequence[ManualVerdict] = (),
    extra_requirements: Sequence[BoundRequirement] = (),
    technical_ok: bool = True,
    export_ok: bool = True,
    trace: dict[str, Any] | None = None,
) -> CombinedReviewReport:
    """End-to-end F27 async orchestrator: Phase 0 -> availability check -> Phase 1 -> Phase 2 + measurements."""
    expectations = build_expected_observables(prompt, requirements=requirements, role_map=role_map)
    required_views: list[str] = []
    for exp in expectations.items:
        if exp.method == VerificationMethod.VLM_OBSERVATION:
            for rv in exp.required_views:
                if rv not in required_views:
                    required_views.append(rv)

    vdiag = check_visual_review_availability(
        requested=visual_review_requested,
        client=client,
        projector_available=projector_available,
        bundle=bundle,
        required_views=required_views if visual_review_requested else (),
    )

    observations: BlindObservationReport | None = None
    if visual_review_requested and vdiag.available and bundle is not None and client is not None:
        try:
            observations = await observe_views_blind(
                client,
                bundle,
                forbidden_substrings=(prompt,),
                trace=trace,
            )
            llm_decisions = await reconcile_observations_llm(client, expectations, observations, trace=trace)
        except Exception as exc:
            from .generative import GenerativeError
            from .llm_clients import LLMError

            reason = classify_visual_call_error(exc)
            if reason is None and not isinstance(exc, (LLMError, GenerativeError, OSError, ValueError)):
                raise
            eff_reason = reason or VisualReviewUnavailableReason.MODEL_UNAVAILABLE
            vdiag = VisualReviewDiagnostic(
                requested=True,
                available=False,
                status="unavailable",
                reason=eff_reason,
                detail=f"visual review failed to run ({eff_reason.value}): {exc}",
            )
            llm_decisions = {}
    else:
        llm_decisions = {}

    report = reconcile_measurements_and_observations(
        prompt=prompt,
        scene=scene,
        requirements=requirements,
        role_map=role_map,
        expectations=expectations,
        observations=observations,
        bundle=bundle,
        reference=reference,
        manual_verdicts=manual_verdicts,
        extra_requirements=extra_requirements,
        visual_diagnostic=vdiag,
        technical_ok=technical_ok,
        export_ok=export_ok,
    )

    # Apply Phase-2 LLM reconciliation decisions ONLY to qualitative VLM_OBSERVATION results
    # that were not already locked to NOT_VISIBLE by mask coverage!
    if llm_decisions:
        updated: list[VerificationResult] = []
        obs_by_id = {o.observation_id: o for o in (observations.observations if observations else ())}
        for res in report.results:
            dec = llm_decisions.get(res.check_id)
            if (
                dec is not None
                and res.method == VerificationMethod.VLM_OBSERVATION
                and res.discrepancy_kind not in (DiscrepancyKind.NOT_VISIBLE, DiscrepancyKind.METHOD_UNAVAILABLE)
            ):
                obs = obs_by_id.get(dec.observation_id or "")
                dk = DiscrepancyKind(dec.discrepancy_kind) if dec.discrepancy_kind is not None else None
                updated.append(
                    VerificationResult(
                        check_id=res.check_id,
                        status=dec.status,
                        method=res.method,
                        source="vlm_critic:phase2_llm",
                        measured={"llm_decision": dec.model_dump(mode="json")},
                        expected_range=res.expected_range,
                        affected_ids=res.affected_ids,
                        region=obs.region if obs is not None else res.region,
                        repair_stage=res.repair_stage,
                        required=res.required,
                        discrepancy_kind=dk,
                        detail=dec.detail,
                    ),
                )
            else:
                updated.append(res)
        req_statuses = {r.status for r in updated if r.required}
        overall: VerdictStatus = (
            "fail" if "fail" in req_statuses
            else ("unverified" if (not req_statuses or "unverified" in req_statuses) else "pass")
        )
        pub_status = map_combined_to_publication_status(
            updated,
            visual_diagnostic=vdiag,
            technical_ok=technical_ok,
            export_ok=export_ok,
        )
        report = CombinedReviewReport(
            overall_status=overall,
            publication_status=pub_status,
            bundle_digest=report.bundle_digest,
            expectations=report.expectations,
            observations=report.observations,
            visual_diagnostic=vdiag,
            results=tuple(updated),
            reference_comparison=report.reference_comparison,
            vlm_overrides=report.vlm_overrides,
        )

    if trace is not None:
        trace["combined_review"] = report.to_dict()
    return report


# ---------------------------------------------------------------------------
# F01 Negative-Pair Calibration & Same-Budget Framing Strategy Comparison (Bullet 8)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StrategyBudgetPlan:
    """Exact image allocation and pixel density for one framing strategy under a shared VLM budget."""

    strategy: FramingStrategy
    budget_tokens: int
    tokens_used: int
    total_pixels: int
    views_sent: tuple[str, ...]
    per_view_size: dict[str, tuple[int, int]]
    min_feature_px: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "budget_tokens": self.budget_tokens,
            "tokens_used": self.tokens_used,
            "total_pixels": self.total_pixels,
            "views_sent": list(self.views_sent),
            "per_view_size": {k: list(v) for k, v in self.per_view_size.items()},
            "min_feature_px": round(self.min_feature_px, 2),
            "within_budget": self.within_budget,
        }


@dataclass(frozen=True, slots=True)
class CalibrationCaseOutcome:
    """Per-candidate evaluation under one framing strategy."""

    case_id: str
    candidate_kind: Literal["conforming", "known_negative"]
    expected_status: str
    predicted_status: VerdictStatus
    vlm_only_status: VerdictStatus
    measurement_rescued: bool
    tokens_used: int
    total_pixels: int
    views_sent: tuple[str, ...]
    min_feature_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "candidate_kind": self.candidate_kind,
            "expected_status": self.expected_status,
            "predicted_status": self.predicted_status,
            "vlm_only_status": self.vlm_only_status,
            "measurement_rescued": self.measurement_rescued,
            "tokens_used": self.tokens_used,
            "total_pixels": self.total_pixels,
            "views_sent": list(self.views_sent),
            "min_feature_px": round(self.min_feature_px, 2),
        }


@dataclass(frozen=True, slots=True)
class FramingCalibrationSummary:
    """Separate False-Approval (FP) and False-Rejection (FN) calibration metrics for one strategy."""

    strategy: FramingStrategy
    vlm_budget_tokens: int
    total_tokens_used: int
    max_tokens_per_case: int
    within_budget: bool
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    unverified_conforming: int
    unverified_negative: int
    false_approval_rate: float
    false_rejection_rate: float
    vlm_only_false_approvals: int
    vlm_only_false_rejections: int
    measurement_rescues: int
    mean_min_feature_px: float
    outcomes: tuple[CalibrationCaseOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "vlm_budget_tokens": self.vlm_budget_tokens,
            "total_tokens_used": self.total_tokens_used,
            "max_tokens_per_case": self.max_tokens_per_case,
            "within_budget": self.within_budget,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "unverified_conforming": self.unverified_conforming,
            "unverified_negative": self.unverified_negative,
            "false_approval_rate": round(self.false_approval_rate, 4),
            "false_rejection_rate": round(self.false_rejection_rate, 4),
            "vlm_only_false_approvals": self.vlm_only_false_approvals,
            "vlm_only_false_rejections": self.vlm_only_false_rejections,
            "measurement_rescues": self.measurement_rescues,
            "mean_min_feature_px": round(self.mean_min_feature_px, 2),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def _largest_square_side_for_tokens(profile: VlmProfile, token_cap: int) -> int:
    max_tiles = max(1, token_cap // max(1, profile.tokens_per_tile))
    tiles_per_side = max(1, int(math.isqrt(max_tiles)))
    side = min(profile.max_image_edge_px, tiles_per_side * profile.tile_size_px)
    return max(64, side)


def _characteristic_feature_m(case: CorpusCase, scene: AssemblyScene) -> float:
    """Smallest checkable geometric feature dimension (in metres) for pixel-legibility analysis."""
    spans = [
        max(0.001, float(part.size_m[i]))
        for part in scene.plan.parts
        for i in range(3)
    ]
    smallest = min(spans) if spans else 0.05
    for chk in case.requirements.checks:
        if chk.kind == "section_span":
            # Recessed seam depth (e.g. 5mm on 40cm cushion).
            smallest = min(smallest, max(0.002, float(chk.tolerance_m) * 5.0))
        elif chk.kind == "texture":
            smallest = min(smallest, max(0.0005, float(chk.min_relief_m) * 4.0))
        elif chk.kind == "clearance":
            smallest = min(smallest, float(chk.min_radius_m) * 2.0)
        elif chk.kind == "joint":
            smallest = min(smallest, max(0.005, float(chk.tolerance_m) * 2.0))
    return smallest


def build_strategy_budget_plan(
    case: CorpusCase,
    scene: AssemblyScene,
    *,
    strategy: FramingStrategy,
    vlm_budget: VlmProfile,
) -> StrategyBudgetPlan:
    """Allocate images and compute true feature pixel size under one identical VLM token budget."""
    budget = vlm_budget.max_vision_tokens_per_call
    max_span = max(0.01, max(scene.plan.size_m))
    feature_m = _characteristic_feature_m(case, scene)
    ortho_span_m = max_span * 1.28

    per_view: dict[str, tuple[int, int]] = {}
    views_sent: list[str] = []

    if strategy == "single_overview":
        # One single overview frame (or 2x2 collage where each quadrant is half-side).
        side = _largest_square_side_for_tokens(vlm_budget, budget)
        per_view["overview_single"] = (side, side)
        views_sent = ["overview_single"]
        tokens = vlm_budget.estimate_tokens(side, side)
        # In a single overview of the full object, small features see only object-wide PPM.
        ppm = side / ortho_span_m
        feature_px = feature_m * ppm
    elif strategy == "multi_view":
        # Four standard views sharing the exact same total token budget!
        view_names = ["front", "side", "top", "three_quarter"]
        per_view_cap = max(vlm_budget.tokens_per_tile, budget // len(view_names))
        side = _largest_square_side_for_tokens(vlm_budget, per_view_cap)
        for name in view_names:
            per_view[name] = (side, side)
        views_sent = view_names
        tokens = sum(vlm_budget.estimate_tokens(w, h) for w, h in per_view.values())
        ppm = side / ortho_span_m
        # Multi-view gives canonical axial/side views, still at object-wide scale.
        feature_px = feature_m * ppm
    else:
        # multi_view_with_closeups: 2 compact context overviews + 2 high-PPM focus closeups
        # fitting inside the EXACT SAME token budget!
        view_names = ["front", "three_quarter", "closeup_focus_0", "closeup_focus_1"]
        per_view_cap = max(vlm_budget.tokens_per_tile, budget // len(view_names))
        side = _largest_square_side_for_tokens(vlm_budget, per_view_cap)
        for name in view_names:
            per_view[name] = (side, side)
        views_sent = view_names
        tokens = sum(vlm_budget.estimate_tokens(w, h) for w, h in per_view.values())
        # Focus close-up frames a tight window (~4x feature size, clamped to >= 0.015 m).
        closeup_span_m = min(ortho_span_m, max(feature_m * 4.0, 0.015))
        closeup_ppm = side / closeup_span_m
        feature_px = feature_m * closeup_ppm

    total_pixels = sum(w * h for w, h in per_view.values())
    return StrategyBudgetPlan(
        strategy=strategy,
        budget_tokens=budget,
        tokens_used=tokens,
        total_pixels=total_pixels,
        views_sent=tuple(views_sent),
        per_view_size=per_view,
        min_feature_px=feature_px,
        within_budget=(tokens <= budget),
    )


def _default_resolution_aware_vlm_evaluator(
    case: CorpusCase,
    scene: AssemblyScene,
    candidate_kind: Literal["conforming", "known_negative"],
    plan: StrategyBudgetPlan,
) -> VerdictStatus:
    """Deterministic resolution- & viewpoint-aware VLM baseline for offline F01 calibration.

    Models real local-VLM blind spots:
    * Small features (< 8 px) cannot be resolved reliably — a naive single-overview VLM
      frequently misses small defects (false approval on seam/relief/roundness) or
      cannot see axial bores/undersides from a single front/3-4 shot.
    * Multi-view reveals axial/top/side geometry (bores, inverted supports, joints).
    * Multi-view + close-ups resolves fine seams and micro-relief within the same budget.
    """
    verdict = evaluate_requirements(scene, case.requirements)
    failed_kinds = {c["kind"] for c in verdict["checks"] if c["status"] == "failed"}
    has_unverified = any(c["status"] == "unverified" for c in verdict["checks"])

    if candidate_kind == "conforming":
        if has_unverified:
            # Conforming cases with qualitative checks stay unverified unless close-ups/multi-view show them.
            if plan.strategy == "single_overview" and plan.min_feature_px < 10.0:
                return "unverified"
            return "unverified" if case.expected_verdict == "unverified" else "pass"
        # Single overview with severe compression can cause occasional false rejection on fine features.
        if plan.strategy == "single_overview" and plan.min_feature_px < 2.0:
            return "unverified"
        return "pass"

    # Known negative: can VLM alone catch the defect with this framing strategy?
    if not failed_kinds:
        return "unverified"
    # Axial / underside defects (open-bore, inverted-support, round-handle cross-section) are missed
    # by a single overview shot -> VLM-only produces a false approval!
    if plan.strategy == "single_overview" and (
        failed_kinds & {"clearance", "round", "support", "section_span", "texture"}
    ):
        return "pass"
    # Fine detail defects (5mm recessed seam, 0.3mm relief) are < 8 px in object-wide multi-view
    # without close-ups -> VLM-only misses them unless close-ups are included!
    if plan.strategy == "multi_view" and (failed_kinds & {"section_span", "texture"}) and plan.min_feature_px < 8.0:
        return "pass"
    if plan.min_feature_px < 4.0 and (failed_kinds & {"section_span", "texture"}):
        return "pass"
    return "fail"


def calibrate_on_f01_pairs(
    corpus_path: Path,
    *,
    strategies: Sequence[FramingStrategy] = ("single_overview", "multi_view", "multi_view_with_closeups"),
    vlm_budget: VlmProfile | None = None,
    case_ids: Sequence[str] | None = None,
    use_measurements: bool = True,
    vlm_evaluator: Callable[
        [CorpusCase, AssemblyScene, Literal["conforming", "known_negative"], StrategyBudgetPlan],
        VerdictStatus,
    ]
    | None = None,
    render_bundle_dir: Path | None = None,
) -> dict[FramingStrategy, FramingCalibrationSummary]:
    """Calibrate false approvals (FP) and false rejections (FN) on F01 conforming/negative pairs.

    Compares ``single_overview``, ``multi_view``, and ``multi_view_with_closeups``
    under the exact same ``VlmProfile`` token budget.
    """
    corpus = load_corpus(corpus_path)
    profile = vlm_budget or VlmProfile(
        name="f27_calibration_shared_budget",
        max_image_edge_px=672,
        tile_size_px=336,
        tokens_per_tile=144,
        max_images_per_call=4,
        max_vision_tokens_per_call=576,  # Exact 4-tile shared budget across all 3 strategies!
    )
    evaluator = vlm_evaluator or _default_resolution_aware_vlm_evaluator
    selected_ids = set(case_ids) if case_ids is not None else None
    cases = [c for c in corpus.cases if selected_ids is None or c.id in selected_ids]

    reports: dict[FramingStrategy, FramingCalibrationSummary] = {}

    for strategy in strategies:
        outcomes: list[CalibrationCaseOutcome] = []
        tp = fp = tn = fn = unv_pos = unv_neg = 0
        vlm_fp = vlm_fn = rescues = 0
        total_tokens = max_tokens = 0
        all_within = True
        feature_px_samples: list[float] = []

        for case in cases:
            if not case.candidates:
                continue
            for kind_str in ("conforming", "known_negative"):
                cand = case.candidates.get(kind_str)
                if cand is None:
                    continue
                cand_kind: Literal["conforming", "known_negative"] = (
                    "conforming" if kind_str == "conforming" else "known_negative"
                )
                scene = parse_scene_document(cand.scene)
                plan = build_strategy_budget_plan(case, scene, strategy=strategy, vlm_budget=profile)
                all_within &= plan.within_budget
                total_tokens += plan.tokens_used
                max_tokens = max(max_tokens, plan.tokens_used)
                feature_px_samples.append(plan.min_feature_px)

                bundle: ReviewBundle | None = None
                if render_bundle_dir is not None:
                    out_dir = render_bundle_dir / strategy / f"{case.id}_{cand_kind}"
                    bundle = render_blockout_bundle(cand.scene, out_dir, resolution=(96, 96))
                    _ = extract_focus_targets(cand.scene)

                vlm_status = evaluator(case, scene, cand_kind, plan)
                if use_measurements:
                    combined = reconcile_measurements_and_observations(
                        prompt=case.prompt,
                        scene=scene,
                        requirements=case.requirements,
                        bundle=bundle,
                    )
                    # Measurement precedence: if measurements failed -> fail (even if VLM said pass!).
                    if combined.overall_status == "fail":
                        final_status: VerdictStatus = "fail"
                    elif combined.overall_status == "pass" and vlm_status == "fail":
                        final_status = "fail"
                    elif combined.overall_status == "unverified":
                        final_status = "fail" if vlm_status == "fail" else "unverified"
                    else:
                        final_status = combined.overall_status
                else:
                    final_status = vlm_status

                rescued = cand_kind == "known_negative" and vlm_status == "pass" and final_status == "fail"
                if rescued:
                    rescues += 1
                if cand_kind == "known_negative" and vlm_status == "pass":
                    vlm_fp += 1
                if cand_kind == "conforming" and vlm_status == "fail":
                    vlm_fn += 1

                if cand_kind == "conforming":
                    if final_status == "pass":
                        tp += 1
                    elif final_status == "fail":
                        fn += 1
                    else:
                        unv_pos += 1
                else:
                    if final_status == "fail":
                        tn += 1
                    elif final_status == "pass":
                        fp += 1
                    else:
                        unv_neg += 1

                outcomes.append(
                    CalibrationCaseOutcome(
                        case_id=case.id,
                        candidate_kind=cand_kind,
                        expected_status=cand.expected.status,
                        predicted_status=final_status,
                        vlm_only_status=vlm_status,
                        measurement_rescued=rescued,
                        tokens_used=plan.tokens_used,
                        total_pixels=plan.total_pixels,
                        views_sent=plan.views_sent,
                        min_feature_px=plan.min_feature_px,
                    ),
                )

        total_neg = fp + tn + unv_neg
        total_pos = tp + fn + unv_pos
        reports[strategy] = FramingCalibrationSummary(
            strategy=strategy,
            vlm_budget_tokens=profile.max_vision_tokens_per_call,
            total_tokens_used=total_tokens,
            max_tokens_per_case=max_tokens,
            within_budget=all_within,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            unverified_conforming=unv_pos,
            unverified_negative=unv_neg,
            false_approval_rate=(fp / total_neg) if total_neg > 0 else 0.0,
            false_rejection_rate=(fn / total_pos) if total_pos > 0 else 0.0,
            vlm_only_false_approvals=vlm_fp,
            vlm_only_false_rejections=vlm_fn,
            measurement_rescues=rescues,
            mean_min_feature_px=(
                sum(feature_px_samples) / len(feature_px_samples) if feature_px_samples else 0.0
            ),
            outcomes=tuple(outcomes),
        )

    return reports

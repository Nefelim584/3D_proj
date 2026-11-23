"""Visual Critic data schemas, feedback contracts, and evaluation results."""

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from photo_to_3d.models.common import ViewType


class CriticAspect(StrEnum):
    """Specific visual dimension evaluated by the Critic agent."""

    PROPORTIONS = "proportions"
    MISSING_DETAILS = "missing_details"
    COLOR_MATERIAL = "color_material"
    ALIGNMENT = "alignment"
    GENERAL = "general"


class CriticSeverity(StrEnum):
    """Impact level of a detected discrepancy."""

    MINOR = "minor"
    MODERATE = "moderate"
    CRITICAL = "critical"


class CriticFeedbackItem(BaseModel):
    """Targeted modification advice for a single component or aspect."""

    aspect: CriticAspect
    component_name: str | None = Field(
        default=None,
        description="Name of the affected component (e.g. 'tabletop', 'leg_1') if applicable",
    )
    severity: CriticSeverity = CriticSeverity.MODERATE
    observation: str = Field(description="Description of visual discrepancy with the photo")
    suggested_action: str = Field(description="Actionable instruction on how to fix or adjust")
    parameter_updates: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional structured parameter diff, "
            "e.g. {'dimensions': [1.0, 0.6, 0.08]} or {'hex_color': '#332211'}"
        ),
    )


class ViewPair(BaseModel):
    """Association between an input photograph and the matching rendered 3D projection."""

    view_name: ViewType
    source_photo_path: Path
    render_image_path: Path
    comparison_image_path: Path | None = None
    similarity_score: float = 1.0


class VisualCriticEvaluation(BaseModel):
    """Aggregate evaluation result produced by the Visual Critic agent."""

    overall_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Aggregate fidelity score from 0.0 (completely inaccurate) to 1.0 (exact match)",
    )
    proportions_score: float = Field(default=1.0, ge=0.0, le=1.0)
    color_fidelity_score: float = Field(default=1.0, ge=0.0, le=1.0)
    detail_score: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_refinement: bool = Field(
        default=False,
        description="Whether changes are significant enough to trigger another modeling iteration",
    )
    summary: str = Field(default="", description="High-level evaluation narrative")
    issues: list[CriticFeedbackItem] = Field(default_factory=list)
    coder_instructions: str = Field(
        default="",
        description="Synthesized instructions formatted for consumption by Coder agent",
    )
    critic_unavailable: bool = Field(
        default=False,
        description="Whether the critic failed and this evaluation must be excluded from scoring",
    )
    failure_reason: str | None = Field(
        default=None,
        description="Reason the critic could not produce an evaluation",
    )
    pairing_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Lowest confidence among source-photo/render pairings used for this evaluation",
    )
    silhouette_iou: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Objective mean silhouette IoU across paired views.",
    )
    silhouette_iou_by_view: dict[str, float] = Field(
        default_factory=dict,
        description="Objective silhouette IoU keyed by paired view name.",
    )
    view_azimuth_by_view: dict[str, float] = Field(
        default_factory=dict,
        description="Approximate relative camera azimuth in degrees per paired view.",
    )
    rejected_updates: list[str] = Field(default_factory=list)
    clamped_updates: list[str] = Field(default_factory=list)
    mask_confidence_by_view: dict[str, float] = Field(default_factory=dict)

"""Gatekeeper evaluation contracts, error codes, and structured diagnostic results."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class GatekeeperErrorCode(str, Enum):
    """Structured machine-readable rejection and feedback codes."""

    # Object suitability rejections (Stage 1)
    ERR_ORGANIC_SHAPE = "ERR_ORGANIC_SHAPE"
    ERR_FACE_OR_BODY = "ERR_FACE_OR_BODY"
    ERR_COMPLEX_LANDSCAPE = "ERR_COMPLEX_LANDSCAPE"
    ERR_CLOTH_OR_FLUID = "ERR_CLOTH_OR_FLUID"
    ERR_UNSUPPORTED_TYPE = "ERR_UNSUPPORTED_TYPE"

    # Viewpoint sufficiency rejections (Stage 2)
    ERR_INSUFFICIENT_VIEWS = "ERR_INSUFFICIENT_VIEWS"
    ERR_BLURRY_OR_DARK = "ERR_BLURRY_OR_DARK"
    NEED_BACK_VIEW = "NEED_BACK_VIEW"
    NEED_SIDE_VIEW = "NEED_SIDE_VIEW"
    NEED_TOP_VIEW = "NEED_TOP_VIEW"
    NEED_PERSPECTIVE_VIEW = "NEED_PERSPECTIVE_VIEW"


class ObjectSuitabilityResult(BaseModel):
    """Output schema for Stage 1: Object suitability evaluation."""

    is_supported: bool
    detected_category: str = Field(description="e.g. 'furniture/chair', 'electronics/speaker', 'organic/animal'")
    is_organic: bool = False
    approximation_allowed: bool = Field(
        default=True,
        description="Whether non-rigid decorative features should be approximated with geometric solids"
    )
    error_code: Optional[GatekeeperErrorCode] = None
    reason: Optional[str] = None


class ViewpointSufficiencyResult(BaseModel):
    """Output schema for Stage 2: Camera angle and coverage evaluation."""

    angles_sufficient: bool
    estimated_coverage_degrees: float = Field(default=360.0, ge=0.0, le=360.0)
    primary_front_index: int = Field(default=0, ge=0)
    missing_angles: list[str] = Field(default_factory=list)
    error_codes: list[GatekeeperErrorCode] = Field(default_factory=list)
    reason: Optional[str] = None


class GatekeeperAssessment(BaseModel):
    """Aggregate pre-generation assessment combining suitability and advisory views."""

    passed: bool
    suitability: ObjectSuitabilityResult
    viewpoints: Optional[ViewpointSufficiencyResult] = None
    primary_error_code: Optional[GatekeeperErrorCode] = None
    diagnostic_message: Optional[str] = None
    viewpoint_advisory: bool = False
    recommendations: list[str] = Field(default_factory=list)

"""Data models representing the final and intermediate outputs of the pipeline."""

from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.decomposition import ObjectDecomposition
from photo_to_3d.models.scale import ScaleSource


class RenderArtifact(BaseModel):
    """Metadata describing a generated render image or animation file."""

    view_name: ViewType
    path: Path
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    is_animation: bool = False


class SessionManifest(BaseModel):
    """Machine-readable summary of session execution, artifacts, and performance metrics."""

    session_id: str
    status: PipelineStatus
    start_time: float
    end_time: float
    execution_time_seconds: float
    error_message: Optional[str] = None
    stage_timings: dict[str, float] = Field(default_factory=dict)
    stages_executed: list[str] = Field(default_factory=list)
    artifacts: dict[str, Optional[str]] = Field(default_factory=dict)
    models_used: dict[str, str] = Field(default_factory=dict)
    renders: list[RenderArtifact] = Field(default_factory=list)
    degradations: list[str] = Field(default_factory=list)
    scale_source: ScaleSource = ScaleSource.PROPORTION_ONLY
    meters_per_unit: Optional[float] = None
    scale_evidence: Optional[str] = None
    silhouette_iou: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    silhouette_iou_by_view: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineOutput(BaseModel):
    """Complete summary of the pipeline execution result."""

    session_id: str
    status: PipelineStatus
    model_path: Optional[Path] = None
    blend_path: Optional[Path] = None
    script_path: Optional[Path] = None
    manifest_path: Optional[Path] = None
    decomposition: Optional[ObjectDecomposition] = None
    renders: list[RenderArtifact] = Field(default_factory=list)
    error_message: Optional[str] = None
    execution_time_seconds: float = Field(default=0.0, ge=0.0)
    degradations: list[str] = Field(default_factory=list)
    scale_source: ScaleSource = ScaleSource.PROPORTION_ONLY
    meters_per_unit: Optional[float] = None
    silhouette_iou: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    silhouette_iou_by_view: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        return self.status == PipelineStatus.SUCCESS

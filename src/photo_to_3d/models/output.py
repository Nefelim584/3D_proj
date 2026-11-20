"""Data models representing the final and intermediate outputs of the pipeline."""

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.decomposition import ObjectDecomposition


class RenderArtifact(BaseModel):
    """Metadata describing a generated render image or animation file."""

    view_name: ViewType
    path: Path
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    is_animation: bool = False


class PipelineOutput(BaseModel):
    """Complete summary of the pipeline execution result."""

    session_id: str
    status: PipelineStatus
    model_path: Optional[Path] = None
    blend_path: Optional[Path] = None
    script_path: Optional[Path] = None
    decomposition: Optional[ObjectDecomposition] = None
    renders: list[RenderArtifact] = Field(default_factory=list)
    error_message: Optional[str] = None
    execution_time_seconds: float = Field(default=0.0, ge=0.0)

    @property
    def is_success(self) -> bool:
        return self.status == PipelineStatus.SUCCESS

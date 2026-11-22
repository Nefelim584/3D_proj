"""Data models defining the input specifications for the 3D pipeline."""

from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from photo_to_3d.models.common import (
    BackgroundStyle,
    CameraProjection,
    RenderEngine,
    ViewType,
)

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class ImageInput(BaseModel):
    """Specification for a single input photograph."""

    path: Path
    view_hint: ViewType = ViewType.UNKNOWN
    weight: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("path")
    @classmethod
    def validate_image_extension(cls, value: Path) -> Path:
        ext = value.suffix.lower()
        if ext not in VALID_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension '{ext}'. Allowed: {', '.join(sorted(VALID_IMAGE_EXTENSIONS))}"
            )
        return value


class RenderSettings(BaseModel):
    """Configuration for Blender preview rendering."""

    resolution: tuple[int, int] = (1024, 1024)
    engine: RenderEngine = RenderEngine.WORKBENCH
    camera_projection: CameraProjection = CameraProjection.PERSPECTIVE
    background_style: BackgroundStyle = BackgroundStyle.STUDIO
    focal_length_mm: float = Field(default=50.0, gt=1.0, le=200.0)
    margin_factor: float = Field(default=1.3, ge=1.0, le=3.0)
    samples: int = Field(default=16, ge=1, le=128)
    generate_turntable: bool = True
    turntable_frames: int = Field(default=24, ge=4, le=120)
    turntable_fps: int = Field(default=12, ge=1, le=60)
    transparent_background: bool = False


class PipelineInput(BaseModel):
    """Primary input contract passed to the photo-to-3D pipeline."""

    session_id: str = Field(default_factory=lambda: uuid4().hex)
    images: list[ImageInput] = Field(min_length=1)
    object_prompt: Optional[str] = None
    reference_dimension_m: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Optional known physical dimension used to resolve metric scale.",
    )
    reference_axis: Literal["width", "depth", "height"] = "height"
    exif_focal_length_mm: Optional[float] = Field(default=None, gt=0.0)
    subject_distance_m: Optional[float] = Field(default=None, gt=0.0)
    render_settings: RenderSettings = Field(default_factory=RenderSettings)
    output_dir: Optional[Path] = None

"""Data models defining the input specifications for the 3D pipeline."""

from pathlib import Path
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from photo_to_3d.models.common import RenderEngine, ViewType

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
    samples: int = Field(default=16, ge=1, le=128)
    generate_turntable: bool = True
    turntable_frames: int = Field(default=24, ge=4, le=120)
    transparent_background: bool = True


class PipelineInput(BaseModel):
    """Primary input contract passed to the photo-to-3D pipeline."""

    session_id: str = Field(default_factory=lambda: uuid4().hex)
    images: list[ImageInput] = Field(min_length=1)
    object_prompt: Optional[str] = None
    render_settings: RenderSettings = Field(default_factory=RenderSettings)
    output_dir: Optional[Path] = None

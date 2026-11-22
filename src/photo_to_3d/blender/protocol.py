"""Input and output protocols for communication between host Python and headless Blender."""

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from photo_to_3d.models.input import RenderSettings


class BlenderJobInput(BaseModel):
    """Specification of work passed to a headless Blender execution."""

    session_id: str
    script_path: Path
    result_json_path: Path
    output_glb_path: Optional[Path] = None
    output_blend_path: Optional[Path] = None
    render_output_dir: Optional[Path] = None
    render_settings: RenderSettings = Field(default_factory=RenderSettings)
    extra_params: dict[str, Any] = Field(default_factory=dict)

    def save_to_json(self, destination: Path) -> Path:
        """Serializes input payload to a JSON file."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return destination

    @classmethod
    def load_from_json(cls, source: Path) -> "BlenderJobInput":
        """Deserializes input payload from a JSON file."""
        content = source.read_text(encoding="utf-8")
        return cls.model_validate_json(content)


class BlenderJobResult(BaseModel):
    """Summary of the headless Blender execution result."""

    success: bool
    exit_code: int
    timed_out: bool = False
    salvaged_partial_results: bool = False
    model_path: Optional[Path] = None
    blend_path: Optional[Path] = None
    renders: list[Path] = Field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    error_message: Optional[str] = None
    error_category: Optional[str] = None
    duration_seconds: float = Field(default=0.0, ge=0.0)

    def save_to_json(self, destination: Path) -> Path:
        """Serializes result payload to disk."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return destination

    @classmethod
    def load_from_json(cls, source: Path) -> "BlenderJobResult":
        """Deserializes result payload from disk."""
        content = source.read_text(encoding="utf-8")
        return cls.model_validate_json(content)

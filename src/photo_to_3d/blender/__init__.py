"""Blender headless execution, detection, and runtime integration."""

from photo_to_3d.blender.camera_rig import (
    BoundingBox3D,
    get_or_create_camera,
    render_canonical_views,
    render_turntable_sequence,
    setup_studio_environment,
)
from photo_to_3d.blender.detector import BlenderDetector
from photo_to_3d.blender.log_parser import BlenderErrorCategory, BlenderLogParser
from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.blender.runtime_helper import (
    load_job_input,
    parse_job_cli_args,
    write_job_result,
)
from photo_to_3d.blender.turntable import TurntableCompiler

__all__ = [
    "BoundingBox3D",
    "BlenderDetector",
    "BlenderErrorCategory",
    "BlenderLogParser",
    "BlenderJobInput",
    "BlenderJobResult",
    "BlenderRunner",
    "TurntableCompiler",
    "get_or_create_camera",
    "load_job_input",
    "parse_job_cli_args",
    "render_canonical_views",
    "render_turntable_sequence",
    "setup_studio_environment",
    "write_job_result",
]

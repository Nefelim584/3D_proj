"""Blender headless execution, detection, and runtime integration."""

import importlib as _importlib
from typing import TYPE_CHECKING

from photo_to_3d.blender.bbox import BoundingBox3D  # lightweight, always safe

if TYPE_CHECKING:
    from photo_to_3d.blender.camera_rig import (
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

# Mapping of attribute names → (module_path, attribute_name)
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "get_or_create_camera": ("photo_to_3d.blender.camera_rig", "get_or_create_camera"),
    "render_canonical_views": ("photo_to_3d.blender.camera_rig", "render_canonical_views"),
    "render_turntable_sequence": ("photo_to_3d.blender.camera_rig", "render_turntable_sequence"),
    "setup_studio_environment": ("photo_to_3d.blender.camera_rig", "setup_studio_environment"),
    "BlenderDetector": ("photo_to_3d.blender.detector", "BlenderDetector"),
    "BlenderErrorCategory": ("photo_to_3d.blender.log_parser", "BlenderErrorCategory"),
    "BlenderLogParser": ("photo_to_3d.blender.log_parser", "BlenderLogParser"),
    "BlenderJobInput": ("photo_to_3d.blender.protocol", "BlenderJobInput"),
    "BlenderJobResult": ("photo_to_3d.blender.protocol", "BlenderJobResult"),
    "BlenderRunner": ("photo_to_3d.blender.runner", "BlenderRunner"),
    "load_job_input": ("photo_to_3d.blender.runtime_helper", "load_job_input"),
    "parse_job_cli_args": ("photo_to_3d.blender.runtime_helper", "parse_job_cli_args"),
    "write_job_result": ("photo_to_3d.blender.runtime_helper", "write_job_result"),
    "TurntableCompiler": ("photo_to_3d.blender.turntable", "TurntableCompiler"),
}


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        mod = _importlib.import_module(module_path)
        value = getattr(mod, attr)
        # Cache on the module so __getattr__ is not called again.
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

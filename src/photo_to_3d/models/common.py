"""Common enums and value objects for the 3D generation pipeline."""

from enum import StrEnum

from shapeforge.primitives import PrimitiveShape

__all__ = [
    "BackgroundStyle",
    "CameraProjection",
    "PipelineStatus",
    "PrimitiveShape",
    "RenderEngine",
    "ViewType",
]


class RenderEngine(StrEnum):
    WORKBENCH = "WORKBENCH"
    EEVEE = "BLENDER_EEVEE_NEXT"
    CYCLES = "CYCLES"


class CameraProjection(StrEnum):
    PERSPECTIVE = "perspective"
    ORTHOGRAPHIC = "orthographic"


class BackgroundStyle(StrEnum):
    STUDIO = "studio"
    TRANSPARENT = "transparent"


class ViewType(StrEnum):
    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"
    ISOMETRIC = "isometric"
    TURNTABLE = "turntable"
    UNKNOWN = "unknown"


class PipelineStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCESS = "success"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"

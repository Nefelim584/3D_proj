"""Common enums and value objects for the 3D generation pipeline."""

from enum import Enum


class PrimitiveShape(str, Enum):
    BOX = "box"
    CYLINDER = "cylinder"
    SPHERE = "sphere"
    CONE = "cone"
    PLANE = "plane"


class RenderEngine(str, Enum):
    WORKBENCH = "WORKBENCH"
    EEVEE = "BLENDER_EEVEE_NEXT"
    CYCLES = "CYCLES"


class CameraProjection(str, Enum):
    PERSPECTIVE = "perspective"
    ORTHOGRAPHIC = "orthographic"


class BackgroundStyle(str, Enum):
    STUDIO = "studio"
    TRANSPARENT = "transparent"


class ViewType(str, Enum):
    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"
    ISOMETRIC = "isometric"
    TURNTABLE = "turntable"
    UNKNOWN = "unknown"


class PipelineStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCESS = "success"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"

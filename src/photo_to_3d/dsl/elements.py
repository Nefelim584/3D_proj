"""Node representations and spatial element structures for the SceneBuilder DSL."""

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from photo_to_3d.blender.camera_rig import BoundingBox3D
from photo_to_3d.models.common import PrimitiveShape


class OriginMode(str, Enum):
    """Specifies the local origin alignment of a primitive."""
    CENTER = "center"
    BOTTOM = "bottom"


class GeometryNode(BaseModel):
    """In-memory representation of a single geometric element in the scene."""

    name: str
    shape: PrimitiveShape
    size: tuple[float, float, float]
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)  # Euler angles in degrees
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: OriginMode = OriginMode.CENTER
    parent: Optional[str] = None
    children: list[str] = Field(default_factory=list)
    color: Optional[str] = None
    roughness: float = 0.5
    metallic: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_effective_center(self) -> tuple[float, float, float]:
        """Returns the world-space geometric center point of the primitive."""
        px, py, pz = self.position
        sx, sy, sz = (
            self.size[0] * self.scale[0],
            self.size[1] * self.scale[1],
            self.size[2] * self.scale[2],
        )

        if self.origin == OriginMode.BOTTOM:
            # If origin is bottom, bottom is at pz, center is at pz + sz/2
            return (px, py, pz + sz / 2.0)
        return (px, py, pz)

    def get_bounding_box(self) -> BoundingBox3D:
        """Computes the axis-aligned bounding box for this geometry node."""
        cx, cy, cz = self.get_effective_center()
        sx, sy, sz = (
            self.size[0] * self.scale[0],
            self.size[1] * self.scale[1],
            self.size[2] * self.scale[2],
        )
        return BoundingBox3D.from_extents(center=(cx, cy, cz), size=(sx, sy, sz))

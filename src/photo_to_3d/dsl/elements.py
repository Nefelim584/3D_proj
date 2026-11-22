"""Node representations and spatial element structures for the SceneBuilder DSL."""

import math
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from photo_to_3d.blender.bbox import BoundingBox3D
from photo_to_3d.models.common import PrimitiveShape


class OriginMode(str, Enum):
    """Specifies the local origin alignment of a primitive."""
    CENTER = "center"
    BOTTOM = "bottom"


class BooleanOperationType(str, Enum):
    """Supported Constructive Solid Geometry (CSG) operations."""
    DIFFERENCE = "difference"
    UNION = "union"
    INTERSECT = "intersect"


class BevelModifierSpec(BaseModel):
    """Specification for chamfering/filleting edges safely."""

    requested_radius: float = Field(gt=0.0)
    effective_radius: float = Field(gt=0.0)
    segments: int = Field(default=3, ge=1, le=16)
    clamped: bool = False

    @classmethod
    def create_safe(
        cls, requested_radius: float, dimensions: tuple[float, float, float], segments: int = 3
    ) -> "BevelModifierSpec":
        """Calculates safe bevel radius to prevent mesh self-intersection and inverted normals."""
        # Maximum radius is 95% of half the minimum dimension
        min_dim = min(dimensions)
        max_safe_radius = max(0.0001, (min_dim / 2.0) * 0.95)

        clamped = requested_radius > max_safe_radius
        effective_r = min(requested_radius, max_safe_radius)
        return cls(
            requested_radius=requested_radius,
            effective_radius=effective_r,
            segments=segments,
            clamped=clamped,
        )


class BooleanModifierSpec(BaseModel):
    """Specification for boolean cutout or union operations."""

    operation: BooleanOperationType = BooleanOperationType.DIFFERENCE
    cutter_name: str
    delete_cutter: bool = True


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
    bevel: Optional[BevelModifierSpec] = None
    booleans: list[BooleanModifierSpec] = Field(default_factory=list)
    is_cutter: bool = False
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
        """Computes the world-space axis-aligned bounding box for this geometry node."""
        cx, cy, cz = self.get_effective_center()
        sx, sy, sz = (
            self.size[0] * self.scale[0],
            self.size[1] * self.scale[1],
            self.size[2] * self.scale[2],
        )
        half_extents = (abs(sx) / 2.0, abs(sy) / 2.0, abs(sz) / 2.0)
        rx, ry, rz = (math.radians(angle) for angle in self.rotation)

        def rotate(point: tuple[float, float, float]) -> tuple[float, float, float]:
            x, y, z = point
            x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
            y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
            x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
            return x, y, z

        corners = [
            rotate((sx_sign * half_extents[0], sy_sign * half_extents[1], sz_sign * half_extents[2]))
            for sx_sign in (-1.0, 1.0)
            for sy_sign in (-1.0, 1.0)
            for sz_sign in (-1.0, 1.0)
        ]
        extents = tuple(
            max(corner[axis] for corner in corners) - min(corner[axis] for corner in corners)
            for axis in range(3)
        )
        return BoundingBox3D.from_extents(center=(cx, cy, cz), size=extents)

"""Node representations and spatial element structures for the SceneBuilder DSL."""

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from shapeforge.bbox import BoundingBox3D
from shapeforge.primitives import PrimitiveShape


class OriginMode(str, Enum):
    CENTER = "center"
    BOTTOM = "bottom"


class BooleanOperationType(str, Enum):
    DIFFERENCE = "difference"
    UNION = "union"
    INTERSECT = "intersect"


@dataclass
class BevelModifierSpec:
    requested_radius: float
    effective_radius: float
    segments: int = 3
    clamped: bool = False

    @classmethod
    def create_safe(
        cls,
        requested_radius: float,
        dimensions: tuple[float, float, float],
        segments: int = 3,
    ) -> "BevelModifierSpec":
        min_dim = min(dimensions)
        max_safe_radius = max(0.0001, (min_dim / 2.0) * 0.95)
        clamped = requested_radius > max_safe_radius
        return cls(
            requested_radius=requested_radius,
            effective_radius=min(requested_radius, max_safe_radius),
            segments=segments,
            clamped=clamped,
        )


@dataclass
class BooleanModifierSpec:
    operation: BooleanOperationType = BooleanOperationType.DIFFERENCE
    cutter_name: str = ""
    delete_cutter: bool = True


@dataclass
class GeometryNode:
    name: str
    shape: PrimitiveShape
    size: tuple[float, float, float]
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: OriginMode = OriginMode.CENTER
    parent: Optional[str] = None
    children: list[str] = field(default_factory=list)
    bevel: Optional[BevelModifierSpec] = None
    booleans: list[BooleanModifierSpec] = field(default_factory=list)
    is_cutter: bool = False
    color: Optional[str] = None
    roughness: float = 0.5
    metallic: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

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

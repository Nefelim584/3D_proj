"""Lightweight 3D axis-aligned bounding box used by ShapeForge."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox3D:
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            (self.min_x + self.max_x) / 2.0,
            (self.min_y + self.max_y) / 2.0,
            (self.min_z + self.max_z) / 2.0,
        )

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (
            max(0.001, self.max_x - self.min_x),
            max(0.001, self.max_y - self.min_y),
            max(0.001, self.max_z - self.min_z),
        )

    @property
    def max_extent(self) -> float:
        return max(self.dimensions)

    @classmethod
    def from_extents(cls, center: tuple[float, float, float], size: tuple[float, float, float]) -> "BoundingBox3D":
        cx, cy, cz = center
        sx, sy, sz = size
        return cls(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2)

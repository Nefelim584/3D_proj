"""Primitive shape identifiers owned by ShapeForge."""

from enum import StrEnum


class PrimitiveShape(StrEnum):
    BOX = "box"
    CYLINDER = "cylinder"
    SPHERE = "sphere"
    CONE = "cone"
    PLANE = "plane"

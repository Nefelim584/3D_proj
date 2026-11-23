"""Primitive shape identifiers owned by ShapeForge."""

from enum import Enum


class PrimitiveShape(str, Enum):
    BOX = "box"
    CYLINDER = "cylinder"
    SPHERE = "sphere"
    CONE = "cone"
    PLANE = "plane"

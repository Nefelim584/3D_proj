"""Geometric DSL package for procedural 3D modeling."""

from photo_to_3d.dsl.builder import SceneBuilder
from photo_to_3d.dsl.elements import (
    BevelModifierSpec,
    BooleanModifierSpec,
    BooleanOperationType,
    GeometryNode,
    OriginMode,
)
from photo_to_3d.dsl.errors import (
    DSLError,
    DuplicateNameError,
    HierarchyCycleError,
    InvalidGeometryError,
    ObjectNotFoundError,
)

__all__ = [
    "SceneBuilder",
    "GeometryNode",
    "OriginMode",
    "BevelModifierSpec",
    "BooleanModifierSpec",
    "BooleanOperationType",
    "DSLError",
    "DuplicateNameError",
    "HierarchyCycleError",
    "InvalidGeometryError",
    "ObjectNotFoundError",
]

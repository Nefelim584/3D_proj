"""Compatibility imports for the migrated ShapeForge scene builder."""

from shapeforge.scene_builder import (
    BevelModifierSpec,
    BooleanModifierSpec,
    BooleanOperationType,
    DSLError,
    DuplicateNameError,
    GeometryNode,
    HierarchyCycleError,
    InvalidGeometryError,
    ObjectNotFoundError,
    OriginMode,
    SceneBuilder,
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

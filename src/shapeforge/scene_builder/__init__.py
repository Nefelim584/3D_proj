"""ShapeForge's canonical primitive scene-builder API."""

from .builder import SceneBuilder
from .elements import (
    BevelModifierSpec,
    BooleanModifierSpec,
    BooleanOperationType,
    GeometryNode,
    OriginMode,
)
from .errors import (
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

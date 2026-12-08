"""ShapeForge: build Blender scenes from measurements instead of vertices.

Usable three ways:

* Python API: ``Scene().add(Table(width="1.6m"))`` then ``shapeforge build script.py``.
* Scene files (TOML/JSON) with the ``shapeforge`` command line tool.
* A Blender add-on: Add > ShapeForge menu with a measurement panel per structure.
"""

from typing import TYPE_CHECKING

from .core import (
    REGISTRY,
    Group,
    Params,
    Part,
    Structure,
    StructureError,
    Transform,
    angle,
    choice,
    create,
    flag,
    integer,
    items,
    length,
    material,
    nested,
    number,
    structure,
    text,
)
from .materials import PRESETS, Material
from .scene import Scene
from .structures import *  # noqa: F401,F403
from .structures import __all__ as _structure_names
from .units import default_unit, parse_angle, parse_length

if TYPE_CHECKING:
    from .orchestrator import Orchestrator

bl_info = {
    "name": "ShapeForge",
    "author": "ShapeForge",
    "version": (0, 1, 0),
    "blender": (5, 2, 0),
    "location": "View3D > Add > ShapeForge",
    "description": "Create walls, rooms, stairs, furniture and more by entering measurements",
    "category": "Add Mesh",
}


def __getattr__(name: str) -> "type[Orchestrator]":
    if name == "Orchestrator":
        # Blender imports geometry without the host's HTTP dependencies.
        from .orchestrator import Orchestrator

        globals()[name] = Orchestrator
        return Orchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register() -> None:
    from .blender import addon

    addon.register()


def unregister() -> None:
    from .blender import addon

    addon.unregister()


__all__ = [
    "Orchestrator", "REGISTRY", "Group", "Material", "PRESETS", "Params", "Part", "Scene", "Structure",
    "StructureError", "Transform", "angle", "choice", "create", "default_unit", "flag", "integer", "items",
    "length", "material", "nested", "number", "parse_angle", "parse_length", "structure", "text",
    *_structure_names,
]

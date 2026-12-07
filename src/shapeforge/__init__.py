"""ShapeForge: build Blender scenes from measurements instead of vertices.

Usable three ways:

* Python API: ``Scene().add(Table(width="1.6m"))`` then ``shapeforge build script.py``.
* Scene files (TOML/JSON) with the ``shapeforge`` command line tool.
* A Blender add-on: Add > ShapeForge menu with a measurement panel per structure.
"""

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
from .orchestrator import Orchestrator
from .scene import Scene
from .structures import __all__ as _structure_names
from .structures import *  # noqa: F401,F403
from .units import default_unit, parse_angle, parse_length

bl_info = {
    "name": "ShapeForge",
    "author": "ShapeForge",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > ShapeForge",
    "description": "Create walls, rooms, stairs, furniture and more by entering measurements",
    "category": "Add Mesh",
}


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

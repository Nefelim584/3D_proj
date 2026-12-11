"""Built-in structure library. Importing this package registers every structure type."""

from .architecture import House, Opening, Roof, Room, Stairs, Wall
from .furniture import Bed, Chair, DiningSet, Shelf, Table
from .primitives import (
    BezierCurve,
    Box,
    Cone,
    Cylinder,
    DoorFrame,
    FenceProcedural,
    FoliageCluster,
    GrassPatch,
    Lathe,
    Pipe,
    Point2D,
    Point3D,
    RockProcedural,
    RoofTile,
    Slab,
    Sphere,
    StairProcedural,
    Sweep,
    TerrainSlab,
    Torus,
    TreeProcedural,
    WindowFrame,
)

__all__ = [
    "Bed", "BezierCurve", "Box", "Chair", "Cone", "Cylinder", "DiningSet", "DoorFrame",
    "FenceProcedural", "FoliageCluster", "GrassPatch", "House", "Lathe", "Opening",
    "Pipe", "Point2D", "Point3D", "RockProcedural", "Roof", "RoofTile", "Room", "Shelf",
    "Slab", "Sphere", "StairProcedural", "Stairs", "Sweep", "Table", "TerrainSlab", "Torus",
    "TreeProcedural", "Wall", "WindowFrame",
]


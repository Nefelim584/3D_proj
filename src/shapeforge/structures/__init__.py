"""Built-in structure library. Importing this package registers every structure type."""

from .architecture import House, Opening, Roof, Room, Stairs, Wall
from .furniture import Chair, DiningSet, Shelf, Table
from .primitives import Box, Cone, Cylinder, Point2D, Slab, Sphere

__all__ = [
    "Box", "Chair", "Cone", "Cylinder", "DiningSet", "House", "Opening", "Point2D",
    "Roof", "Room", "Shelf", "Slab", "Sphere", "Stairs", "Table", "Wall",
]

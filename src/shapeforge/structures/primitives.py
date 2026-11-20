"""Basic solids. Every primitive stands on z=0 and is centered on its origin in X/Y."""

from __future__ import annotations

from typing import Any

from .. import geometry
from ..core import Params, Part, Structure, integer, items, length, nested, structure
from ..core import material as mat


@structure("box")
class Box(Structure):
    """A rectangular block standing on the floor."""

    category = "Primitives"

    width: float = length("1m", doc="Size along X")
    depth: float = length("1m", doc="Size along Y")
    height: float = length("1m", doc="Size along Z")
    material: Any = mat("white")

    def compose(self):
        return [Part("box", geometry.box(self.width, self.depth, self.height), self.material)]


@structure("cylinder")
class Cylinder(Structure):
    """A cylinder standing on the floor."""

    category = "Primitives"

    diameter: float = length("1m")
    height: float = length("1m")
    segments: int = integer(32, min=3)
    material: Any = mat("white")

    def compose(self):
        mesh = geometry.cylinder(self.diameter / 2, self.height, self.segments)
        return [Part("cylinder", mesh, self.material, smooth=True)]


@structure("cone")
class Cone(Structure):
    """A cone or truncated cone standing on the floor."""

    category = "Primitives"

    bottom_diameter: float = length("1m")
    top_diameter: float = length(0, allow_zero=True, doc="0 gives a pointed cone")
    height: float = length("1m")
    segments: int = integer(32, min=3)
    material: Any = mat("white")

    def compose(self):
        mesh = geometry.frustum(self.bottom_diameter / 2, self.top_diameter / 2, self.height, self.segments)
        return [Part("cone", mesh, self.material, smooth=True)]


@structure("sphere")
class Sphere(Structure):
    """A sphere resting on the floor."""

    category = "Primitives"

    diameter: float = length("1m")
    segments: int = integer(32, min=3)
    rings: int = integer(16, min=2)
    material: Any = mat("white")

    def compose(self):
        mesh = geometry.uv_sphere(self.diameter / 2, self.segments, self.rings)
        return [Part("sphere", mesh, self.material, smooth=True)]


@nested
class Point2D(Params):
    x: float = length(min=None)
    y: float = length(min=None)


@structure("slab")
class Slab(Structure):
    """Any flat shape given by its outline, extruded to a thickness (floors, plots, countertops)."""

    category = "Primitives"

    outline: list = items(Point2D, doc="Corner points [{x, y}, ...] in order")
    thickness: float = length("20cm")
    material: Any = mat("concrete")

    def __post_init__(self) -> None:
        self.outline = [{"x": p[0], "y": p[1]} if isinstance(p, (list, tuple)) else p for p in self.outline]
        super().__post_init__()

    def validate(self) -> None:
        if len(self.outline) < 3:
            raise ValueError("outline needs at least 3 points")
        if abs(geometry.polygon_area([(p.x, p.y) for p in self.outline])) < 1e-9:
            raise ValueError("outline has zero area")

    def info(self):
        area = abs(geometry.polygon_area([(p.x, p.y) for p in self.outline]))
        return {"area_m2": round(area, 4)}

    def compose(self):
        mesh = geometry.extrude([(p.x, p.y) for p in self.outline], self.thickness)
        return [Part("slab", mesh, self.material)]

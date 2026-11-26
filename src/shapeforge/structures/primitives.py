"""Basic solids. Every primitive stands on z=0 and is centered on its origin in X/Y."""

from __future__ import annotations
import math

from typing import Any

from .. import geometry
from ..core import Params, Part, Structure, Transform, integer, items, length, nested, structure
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


@structure("torus")
class Torus(Structure):
    """A torus (donut) standing on the floor."""

    category = "Primitives"

    major_radius: float = length("1m", doc="Distance from center to tube center")
    minor_radius: float = length("0.3m", doc="Radius of the tube")
    segments: int = integer(32, min=3, doc="Segments around major circle")
    rings: int = integer(16, min=3, doc="Segments around tube")
    material: Any = mat("white")

    def compose(self):
        mesh = geometry.torus(self.major_radius, self.minor_radius, self.segments, self.rings)
        return [Part("torus", mesh, self.material, smooth=True)]


@structure("pipe")
class Pipe(Structure):
    """A hollow cylinder (pipe) standing on the floor."""

    category = "Primitives"

    inner_radius: float = length("0.3m", doc="Inner radius")
    outer_radius: float = length("0.5m", doc="Outer radius")
    height: float = length("1m", doc="Height")
    segments: int = integer(32, min=3, doc="Segments around circumference")
    material: Any = mat("white")

    def compose(self):
        mesh = geometry.pipe(self.inner_radius, self.outer_radius, self.height, self.segments)
        return [Part("pipe", mesh, self.material, smooth=True)]


@structure("lathe")
class Lathe(Structure):
    """A solid of revolution created by revolving a profile around Z-axis."""

    category = "Primitives"

    profile: list = items(
        Point2D,
        default_factory=lambda: [
            {"x": "0.1m", "y": "0m"},
            {"x": "0.2m", "y": "0.3m"},
            {"x": "0.15m", "y": "0.6m"},
            {"x": "0.05m", "y": "0.7m"},
        ],
        doc="Profile points as [{x: radius, y: height}, ...] from bottom (z=0) to top"
    )
    segments: int = integer(32, min=3, doc="Segments around revolution")
    material: Any = mat("white")

    def compose(self):
        profile = [(p.x, p.y) for p in self.profile]
        mesh = geometry.lathe(profile, self.segments)
        return [Part("lathe", mesh, self.material, smooth=True)]



@structure("tree_procedural")
class TreeProcedural(Structure):
    """A procedural tree with trunk taper, multi-layer crown, and branch stubs."""

    category = "Nature"

    # Trunk parameters
    trunk_height: float = length("4m", doc="Height of the trunk")
    trunk_bottom_diameter: float = length("0.5m", doc="Diameter at base")
    trunk_top_diameter: float = length("0.15m", doc="Diameter at top (before crown)")
    trunk_segments: int = integer(16, min=6, doc="Segments around trunk")
    
    # Crown parameters
    crown_layers: int = integer(4, min=1, max=8, doc="Number of crown layers")
    crown_bottom_diameter: float = length("3m", doc="Diameter of bottom crown layer")
    crown_top_diameter: float = length("0.5m", doc="Diameter of top crown layer")
    crown_layer_height: float = length("1m", doc="Height of each crown layer")
    crown_overlap: float = length("0.2m", doc="Vertical overlap between layers")
    
    # Branch stubs
    branch_stubs: int = integer(6, min=0, max=12, doc="Number of branch stubs on trunk")
    branch_stub_length: float = length("0.5m", doc="Length of branch stubs")
    branch_stub_diameter: float = length("0.08m", doc="Diameter of branch stubs")
    
    # Materials
    trunk_material: Any = mat("wood")
    foliage_material: Any = mat("grass")
    
    # Randomization
    seed: int = integer(0, min=0, doc="Random seed for variation (0 = deterministic)")
    
    def compose(self):
        import random
        rng = random.Random(self.seed)
        
        parts = []
        
        # 1. Trunk (tapered cone)
        trunk_mesh = geometry.frustum(
            self.trunk_bottom_diameter / 2,
            self.trunk_top_diameter / 2,
            self.trunk_height,
            self.trunk_segments
        )
        parts.append(Part("trunk", trunk_mesh, self.trunk_material))
        
        # 2. Crown layers (stacked cones/frustums)
        current_z = self.trunk_height
        layer_diameter = self.crown_bottom_diameter
        diameter_step = (self.crown_bottom_diameter - self.crown_top_diameter) / max(1, self.crown_layers - 1)
        
        for layer in range(self.crown_layers):
            # Add some randomness to each layer
            layer_diameter_var = layer_diameter * (0.9 + 0.2 * rng.random())
            layer_height_var = self.crown_layer_height * (0.85 + 0.3 * rng.random())
            
            if layer == self.crown_layers - 1:
                # Top layer - pointed cone
                crown_mesh = geometry.frustum(
                    layer_diameter_var / 2,
                    0,  # pointed top
                    layer_height_var,
                    16
                )
            else:
                next_diameter = layer_diameter - diameter_step
                next_diameter_var = next_diameter * (0.9 + 0.2 * rng.random())
                crown_mesh = geometry.frustum(
                    layer_diameter_var / 2,
                    next_diameter_var / 2,
                    layer_height_var,
                    16
                )
            
            parts.append(Part(f"crown_layer_{layer}", crown_mesh, self.foliage_material, 
                            Transform((0, 0, current_z))))
            current_z += layer_height_var - self.crown_overlap
            layer_diameter -= diameter_step
        
        # 3. Branch stubs (small cylinders protruding from trunk)
        if self.branch_stubs > 0:
            for i in range(self.branch_stubs):
                # Random height along trunk (avoid bottom 20% and top 20%)
                height_frac = 0.2 + 0.6 * rng.random()
                stub_z = self.trunk_height * height_frac
                
                # Trunk radius at this height (linear interpolation)
                trunk_radius_at_height = (self.trunk_bottom_diameter / 2) * (1 - height_frac) + (self.trunk_top_diameter / 2) * height_frac
                
                # Random angle around trunk
                angle = rng.random() * 2 * math.pi
                angle_rad = angle
                
                # Branch stub as small cylinder
                stub_mesh = geometry.cylinder(
                    self.branch_stub_diameter / 2,
                    self.branch_stub_length,
                    8
                )
                
                # Position at trunk surface, pointing outward
                stub_x = (trunk_radius_at_height + self.branch_stub_length / 2) * math.cos(angle_rad)
                stub_y = (trunk_radius_at_height + self.branch_stub_length / 2) * math.sin(angle_rad)
                stub_z = self.trunk_height * height_frac
                
                # Rotation: point outward horizontally, slight upward angle
                stub_rot_x = -15  # slight upward
                stub_rot_z = math.degrees(angle_rad)
                
                parts.append(Part(f"branch_stub_{i}", stub_mesh, self.trunk_material,
                                Transform((stub_x, stub_y, stub_z), (stub_rot_x, 0, stub_rot_z))))
        
        return parts

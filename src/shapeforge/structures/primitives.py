"""Basic solids. Every primitive stands on z=0 and is centered on its origin in X/Y."""

from __future__ import annotations

import math
from typing import Any

from .. import geometry
from ..core import Params, Part, Structure, Transform, angle, integer, items, length, nested, structure
from ..core import material as mat
from ..units import parse_length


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

@nested
class Point3D(Params):
    x: float = length(min=None)
    y: float = length(min=None)
    z: float = length(default="0m", min=None)


def _point[P: Params](point_type: type[P], **values: Any) -> P:
    """Build a nested point from raw values (numbers or unit-tagged strings).

    Point fields are stored as floats in meters, but construction accepts the
    same human-friendly values as every other measurement (``"0.1m"``, ``0.5``).
    ``Params`` coerces and validates them; this helper is the single boundary
    where those loosely typed values enter.
    """
    return point_type(**values)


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


@structure("sweep")
class Sweep(Structure):
    """A 2D profile swept along a 3D path."""

    category = "Primitives"

    profile: list = items(
        Point2D,
        default_factory=lambda: [
            _point(Point2D, x="0.1m", y="0m"),
            _point(Point2D, x="0.2m", y="0.5m"),
            _point(Point2D, x="0.1m", y="1.0m"),
        ],
        doc="Profile points as [{x: radius, y: height}, ...] from start to end of path"
    )
    path: list = items(
        Point3D,
        default_factory=lambda: [
            _point(Point3D, x="0m", y="0m", z="0m"),
            _point(Point3D, x="1m", y="0m", z="0m"),
            _point(Point3D, x="1m", y="1m", z="0m"),
            _point(Point3D, x="0m", y="1m", z="0m"),
        ],
        doc="3D path points as [{x, y, z}, ...]"
    )
    segments: int = integer(32, min=3, doc="Segments around profile")
    material: Any = mat("white")

    def compose(self):
        # Convert path to 3D points (z defaults to 0)
        path_3d = []
        for p in self.path:
            if hasattr(p, 'z'):
                z = p.z
            else:
                z = 0
            path_3d.append((p.x, p.y, z))
        
        profile = [(p.x, p.y) for p in self.profile]
        mesh = geometry.sweep(profile, path_3d)
        return [Part("sweep", mesh, self.material, smooth=True)]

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
                trunk_radius_at_height = (
                    (self.trunk_bottom_diameter / 2) * (1 - height_frac)
                    + (self.trunk_top_diameter / 2) * height_frac
                )
                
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

@structure("bezier_curve")
class BezierCurve(Structure):
    """A Bezier curve defined by control points."""

    category = "Primitives"

    control_points: list = items(
        Point3D,
        default_factory=lambda: [
            _point(Point3D, x="0m", y="0m", z="0m"),
            _point(Point3D, x="1m", y="0m", z="0m"),
            _point(Point3D, x="2m", y="1m", z="0m"),
            _point(Point3D, x="3m", y="0m", z="0m"),
        ],
        doc="Control points for the Bezier curve"
    )
    segments: int = integer(32, min=4, doc="Number of segments to subdivide the curve")
    radius: float = length("0.05m", doc="Radius of the tube following the curve")
    material: Any = mat("white")

    def compose(self):
        control_pts = [(p.x, p.y, p.z) for p in self.control_points]
        curve_points = geometry.bezier_curve(control_pts, self.segments)
        # Profile for a solid tube: rectangle from center to radius, length 1 (normalized)
        # When swept, this creates a solid tube of constant radius
        profile: list[geometry.Vec2] = [(0, 0), (self.radius, 0), (self.radius, 1), (0, 1)]
        mesh = geometry.sweep(profile, curve_points)
        return [Part("bezier_curve", mesh, self.material, smooth=True)]


@structure("foliage_cluster")
class FoliageCluster(Structure):
    """A cluster of foliage (bushes/shrubs) using scattered spheres/cones."""

    category = "Nature"

    count: int = integer(10, min=1, max=100, doc="Number of foliage elements")
    radius: float = length("1m", doc="Radius of the cluster area")
    height_min: float = length("0.3m", doc="Minimum height of foliage elements")
    height_max: float = length("1.0m", doc="Maximum height of foliage elements")
    foliage_types: list = items(
        str,
        default_factory=lambda: ["sphere", "cone"],
        doc="Types of foliage: 'sphere' or 'cone'"
    )
    material: Any = mat("grass")
    seed: int = integer(0, min=0, doc="Random seed for reproducible placement")

    def compose(self):
        import math
        import random
        rng = random.Random(self.seed)
        
        parts = []
        for i in range(self.count):
            # Random position within cluster radius (2D disk)
            angle = rng.random() * 2 * math.pi
            r = math.sqrt(rng.random()) * self.radius
            x = r * math.cos(angle)
            y = r * math.sin(angle)
            
            # Random height
            h = rng.uniform(self.height_min, self.height_max)
            
            # Random type
            ftype = rng.choice(self.foliage_types)
            
            if ftype == "sphere":
                mesh = geometry.uv_sphere(h / 2, 12, 8)
                part_name = f"foliage_sphere_{i}"
            else:
                mesh = geometry.frustum(h / 2, 0, h, 8)
                part_name = f"foliage_cone_{i}"
            
            parts.append(Part(part_name, mesh, self.material, 
                            Transform((x, y, h / 2)), smooth=True))
        
        return parts


@structure("grass_patch")
class GrassPatch(Structure):
    """Procedural grass patch using thin boxes/cones as blades."""

    category = "Nature"

    area_width: float = length("2.0m", doc="Width of the grass patch")
    area_depth: float = length("2.0m", doc="Depth of the grass patch")
    density: float = integer(100, min=10, doc="Blades per square meter")
    length_min: float = length("0.05m", doc="Minimum blade length")
    length_max: float = length("0.15m", doc="Maximum blade length")
    width: float = length("0.005m", doc="Blade width")
    material: Any = mat("grass")
    seed: int = integer(0, min=0, doc="Random seed for reproducible placement")

    def compose(self):
        import random
        rng = random.Random(self.seed)
        
        area_w = self.area_width
        area_d = self.area_depth
        num_blades = int(self.density * area_w * area_d)
        
        parts = []
        for i in range(num_blades):
            # Random position
            x = (rng.random() - 0.5) * area_w
            y = (rng.random() - 0.5) * area_d
            
            # Random blade dimensions
            h = rng.uniform(self.length_min, self.length_max)
            
            # Create as thin box
            mesh = geometry.box(self.width, self.width, h)
            
            parts.append(Part(f"grass_blade_{i}", mesh, self.material,
                            Transform((x, y, h / 2))))
        
        return parts


@structure("rock_procedural")
class RockProcedural(Structure):
    """Procedural rock using icosphere with displacement noise."""

    category = "Nature"

    base_radius: float = length("0.5m", doc="Base radius of the rock")
    displacement: float = length("0.15m", doc="Maximum displacement amount")
    noise_scale: float = length("0.3m", doc="Scale of noise")
    noise_detail: int = integer(4, min=1, max=8, doc="Noise detail levels")
    subdivisions: int = integer(2, min=0, max=5, doc="Icosphere subdivisions")
    material: Any = mat("stone")
    seed: int = integer(0, min=0, doc="Random seed for reproducible shape")

    def compose(self):
        import math
        
        # Create base icosphere
        mesh = geometry.uv_sphere(self.base_radius, 16, 12)
        
        # Apply procedural displacement to vertices
        vertices = []
        for v in mesh.vertices:
            x, y, z = v
            # Calculate spherical coordinates
            length = math.sqrt(x*x + y*y + z*z)
            if length > 0:
                # Normalized direction
                nx, ny, nz = x/length, y/length, z/length
                
                # Simple noise using multiple octaves
                noise_val = 0.0
                amp = 1.0
                freq = 1.0 / self.noise_scale
                for _ in range(self.noise_detail):
                    # Simple hash-based noise
                    hx = math.sin(nx * freq * 100 + self.seed) * \
                         math.cos(ny * freq * 100 + self.seed * 2) * \
                         math.sin(nz * freq * 100 + self.seed * 3)
                    noise_val += hx * amp
                    amp *= 0.5
                    freq *= 2.0
                
                # Apply displacement
                new_length = length + noise_val * self.displacement
                new_length = max(0.1 * self.base_radius, new_length)
                x, y, z = nx * new_length, ny * new_length, nz * new_length
            
            vertices.append((x, y, z))
        
        displaced_mesh = geometry.Mesh(vertices, mesh.faces)
        return [Part("rock", displaced_mesh, self.material, smooth=True)]


@structure("terrain_slab")
class TerrainSlab(Structure):
    """Heightmap-based terrain slab."""

    category = "Nature"

    width: float = length("10m")
    depth: float = length("10m")
    height: float = length("2m", doc="Maximum terrain height")
    resolution: int = integer(32, min=4, max=128, doc="Grid resolution")
    noise_scale: float = length("5m", doc="Scale of noise")
    noise_detail: int = integer(4, min=1, max=8, doc="Noise octaves")
    seed: int = integer(0, min=0, doc="Random seed")
    material: Any = mat("grass")

    def compose(self):
        import math
        
        vertices = []
        faces: list[tuple[int, ...]] = []
        
        # Generate heightmap grid
        grid = []
        for z in range(self.resolution + 1):
            row = []
            for x in range(self.resolution + 1):
                # Normalized coordinates
                nx = x / self.resolution
                nz = z / self.resolution
                
                # Simple multi-octave noise
                noise_val = 0.0
                amp = 1.0
                freq = 1.0 / self.noise_scale
                for _ in range(self.noise_detail):
                    hx = math.sin(nx * freq * 50 + self.seed) * \
                         math.cos(nz * freq * 50 + self.seed * 2)
                    noise_val += hx * amp
                    amp *= 0.5
                    freq *= 2.0
                
                # Normalize to 0-1 and apply
                h = (noise_val + 1) / 2
                row.append(h)
            grid.append(row)
        
        # Create vertices and UVs
        for z in range(self.resolution + 1):
            for x in range(self.resolution + 1):
                vx = (x / self.resolution - 0.5) * self.width
                vy = (z / self.resolution - 0.5) * self.depth
                vz = grid[z][x] * self.height
                vertices.append((vx, vy, vz))
        
        # Create quad faces
        for z in range(self.resolution):
            for x in range(self.resolution):
                a = z * (self.resolution + 1) + x
                b = a + 1
                c = a + self.resolution + 1
                d = c + 1
                faces.append((a, b, d, c))
        
        mesh = geometry.Mesh(vertices, faces)
        return [Part("terrain", mesh, self.material)]


@structure("window_frame")
class WindowFrame(Structure):
    """Window frame with frame, glass pane, sill, and lintel."""

    category = "Architecture"

    width: float = length("1m")
    height: float = length("1.2m")
    depth: float = length("10cm", doc="Frame depth/thickness")
    frame_width: float = length("8cm", doc="Width of frame profile")
    glass_thickness: float = length("0.5cm", doc="Glass pane thickness")
    sill_depth: float = length("5cm", doc="Sill projection inward")
    lintel_height: float = length("15cm", doc="Lintel height above frame")
    frame_material: Any = mat("wood")
    glass_material: Any = mat("glass")

    def validate(self) -> None:
        if self.frame_width * 2 >= self.width:
            raise ValueError("frame_width too large for window width")
        if self.frame_width * 2 >= self.height:
            raise ValueError("frame_width too large for window height")
        if self.glass_thickness >= self.depth:
            raise ValueError("glass_thickness must be less than frame depth")

    def compose(self):
        parts = []
        fw = self.frame_width
        gw = self.width - 2 * fw
        gh = self.height - 2 * fw
        d = self.depth
        gt = self.glass_thickness
        
        # Bottom frame
        bottom_mesh = geometry.box(self.width, d, fw)
        parts.append(Part("frame_bottom", bottom_mesh, self.frame_material,
                        Transform((0, d/2, fw/2))))
        
        # Top frame (lintel)
        top_mesh = geometry.box(self.width, d, self.lintel_height)
        parts.append(Part("lintel", top_mesh, self.frame_material,
                        Transform((0, d/2, self.height - self.lintel_height/2))))
        
        # Left frame
        left_mesh = geometry.box(fw, d, self.height - 2*fw)
        parts.append(Part("frame_left", left_mesh, self.frame_material,
                        Transform((-self.width/2 + fw/2, d/2, self.height/2))))
        
        # Right frame
        right_mesh = geometry.box(fw, d, self.height - 2*fw)
        parts.append(Part("frame_right", right_mesh, self.frame_material,
                        Transform((self.width/2 - fw/2, d/2, self.height/2))))
        
        # Glass pane (set back by frame_width from front)
        glass_mesh = geometry.box(gw, gt, gh)
        parts.append(Part("glass", glass_mesh, self.glass_material,
                        Transform((0, d - gt/2, self.height/2))))
        
        # Sill (projects inward at bottom)
        sill_mesh = geometry.box(self.width + 2*self.sill_depth, self.sill_depth, fw)
        parts.append(Part("sill", sill_mesh, self.frame_material,
                        Transform((0, d - self.sill_depth/2, fw/2))))
        
        return parts


@structure("door_frame")
class DoorFrame(Structure):
    """Door frame with frame, door panel, and handle."""

    category = "Architecture"

    width: float = length("0.9m")
    height: float = length("2.1m")
    depth: float = length("10cm", doc="Frame depth/thickness")
    frame_width: float = length("8cm", doc="Width of frame profile")
    door_thickness: float = length("4cm", doc="Door panel thickness")
    handle_height: float = length("1m", doc="Handle height from floor")
    frame_material: Any = mat("wood")
    door_material: Any = mat("wood")
    handle_material: Any = mat("metal")

    def validate(self) -> None:
        if self.frame_width * 2 >= self.width:
            raise ValueError("frame_width too large for door width")
        if self.door_thickness >= self.depth:
            raise ValueError("door_thickness must be less than frame depth")

    def compose(self):
        parts = []
        fw = self.frame_width
        dw = self.width - 2 * fw
        dh = self.height - fw  # door sits on floor
        d = self.depth
        
        # Bottom frame (threshold)
        threshold_mesh = geometry.box(self.width, d, fw)
        parts.append(Part("threshold", threshold_mesh, self.frame_material,
                        Transform((0, d/2, fw/2))))
        
        # Top frame
        top_mesh = geometry.box(self.width, d, fw)
        parts.append(Part("frame_top", top_mesh, self.frame_material,
                        Transform((0, d/2, self.height - fw/2))))
        
        # Left frame
        left_mesh = geometry.box(fw, d, self.height - fw)
        parts.append(Part("frame_left", left_mesh, self.frame_material,
                        Transform((-self.width/2 + fw/2, d/2, self.height/2))))
        
        # Right frame
        right_mesh = geometry.box(fw, d, self.height - fw)
        parts.append(Part("frame_right", right_mesh, self.frame_material,
                        Transform((self.width/2 - fw/2, d/2, self.height/2))))
        
        # Door panel (hinged on left, swings into room)
        door_mesh = geometry.box(dw, self.door_thickness, dh)
        parts.append(Part("door", door_mesh, self.door_material,
                        Transform((-fw/2, d - self.door_thickness/2, dh/2))))
        
        # Handle (simple cylinder)
        handle_mesh = geometry.cylinder(parse_length("1.5cm"), parse_length("10cm"), 16)
        parts.append(Part("handle", handle_mesh, self.handle_material,
                        Transform((-self.width/2 + fw + parse_length("3cm"), 
                                 d - self.door_thickness/2 + parse_length("1cm"),
                                 self.handle_height), (0, -90, 0))))
        
        return parts


@structure("stair_procedural")
class StairProcedural(Structure):
    """Procedural staircase with steps, risers, stringers, and railing."""

    category = "Architecture"

    width: float = length("1m")
    step_count: int = integer(12, min=2, doc="Number of steps")
    step_height: float = length("18cm", doc="Height of each riser")
    step_depth: float = length("28cm", doc="Depth of each tread")
    step_thickness: float = length("4cm", doc="Tread thickness")
    riser_thickness: float = length("2cm", doc="Riser thickness")
    stringer_width: float = length("20cm", doc="Width of side stringers")
    stringer_thickness: float = length("4cm", doc="Stringer thickness")
    railing_height: float = length("90cm", doc="Railing height above tread")
    railing_material: Any = mat("wood")
    stair_material: Any = mat("wood")

    def validate(self) -> None:
        if self.step_height <= 0 or self.step_depth <= 0:
            raise ValueError("Step height and depth must be positive")
        if self.step_count < 2:
            raise ValueError("At least 2 steps required")

    def compose(self):
        parts = []
        
        total_height = self.step_count * self.step_height
        total_depth = self.step_count * self.step_depth
        
        # Steps and risers
        for i in range(self.step_count):
            z_base = i * self.step_height
            y_base = i * self.step_depth
            
            # Tread
            tread_mesh = geometry.box(self.width, self.step_depth, self.step_thickness)
            parts.append(Part(f"tread_{i}", tread_mesh, self.stair_material,
                            Transform((0, y_base + self.step_depth/2, 
                                       z_base + self.step_thickness/2))))
            
            # Riser
            riser_mesh = geometry.box(self.width, self.riser_thickness, 
                                      self.step_height - self.step_thickness)
            parts.append(Part(f"riser_{i}", riser_mesh, self.stair_material,
                            Transform((0, y_base + self.step_depth - self.riser_thickness/2,
                                       z_base + self.step_thickness + 
                                       (self.step_height - self.step_thickness)/2))))
        
        # Left stringer
        stringer_height = total_height + self.step_thickness
        stringer_mesh = geometry.box(self.stringer_thickness, 
                                     total_depth + self.stringer_width,
                                     stringer_height)
        parts.append(Part("stringer_left", stringer_mesh, self.stair_material,
                        Transform((-self.width/2 - self.stringer_thickness/2,
                                   total_depth/2 + self.stringer_width/2,
                                   stringer_height/2))))
        
        # Right stringer
        parts.append(Part("stringer_right", stringer_mesh, self.stair_material,
                        Transform((self.width/2 + self.stringer_thickness/2,
                                   total_depth/2 + self.stringer_width/2,
                                   stringer_height/2))))
        
        # Railing (simple top rail + posts)
        rail_mesh = geometry.box(self.width, parse_length("5cm"), parse_length("5cm"))
        
        # Angle for railing
        railing_angle = math.degrees(math.atan2(total_height, total_depth))
        
        parts.append(Part("handrail", rail_mesh, self.railing_material,
                        Transform((0, total_depth/2, total_height/2 + self.railing_height),
                                (railing_angle, 0, 0))))
        
        # Posts at bottom and top
        post_mesh = geometry.box(parse_length("5cm"), parse_length("5cm"), self.railing_height)
        parts.append(Part("post_bottom", post_mesh, self.railing_material,
                        Transform((0, -parse_length("2.5cm"), self.railing_height/2))))
        parts.append(Part("post_top", post_mesh, self.railing_material,
                        Transform((0, total_depth + parse_length("2.5cm"), 
                                   total_height + self.railing_height/2))))
        
        return parts


@structure("roof_tile")
class RoofTile(Structure):
    """Array of overlapping roof tiles."""

    category = "Architecture"

    roof_width: float = length("6m")
    roof_depth: float = length("4m")
    tile_width: float = length("30cm")
    tile_depth: float = length("20cm")
    tile_thickness: float = length("2cm")
    overlap_x: float = length("5cm")
    overlap_y: float = length("3cm")
    pitch: float = angle("30deg", doc="Roof pitch in degrees")
    material: Any = mat("terracotta")

    def validate(self) -> None:
        if self.overlap_x >= self.tile_width:
            raise ValueError("overlap_x must be less than tile_width")
        if self.overlap_y >= self.tile_depth:
            raise ValueError("overlap_y must be less than tile_depth")

    def compose(self):
        import math
        parts = []
        
        pitch_rad = math.radians(self.pitch)
        
        # Calculate number of tiles
        effective_width = self.tile_width - self.overlap_x
        effective_depth = self.tile_depth - self.overlap_y
        
        nx = math.ceil(self.roof_width / effective_width)
        ny = math.ceil(self.roof_depth / effective_depth)
        
        tile_mesh = geometry.box(self.tile_width, self.tile_depth, self.tile_thickness)
        
        for iy in range(ny):
            for ix in range(nx):
                x = (ix - nx/2 + 0.5) * effective_width
                y = (iy - ny/2 + 0.5) * effective_depth
                
                # Apply roof pitch rotation
                z = y * math.tan(pitch_rad) + self.tile_thickness/2
                rot_x = -self.pitch  # negative because Y+ is "up" the roof
                
                parts.append(Part(f"tile_{ix}_{iy}", tile_mesh, self.material,
                                Transform((x, y, z), (rot_x, 0, 0))))
        
        return parts


@structure("fence_procedural")
class FenceProcedural(Structure):
    """Procedural fence with posts, rails, and pickets."""

    category = "Architecture"

    fence_length: float = length("10m")
    height: float = length("1.2m")
    post_spacing: float = length("2m")
    post_width: float = length("10cm")
    post_depth: float = length("10cm")
    rail_count: int = integer(3, min=1, max=5)
    rail_height: float = length("5cm")
    rail_width: float = length("8cm")
    picket_spacing: float = length("5cm")
    picket_width: float = length("5cm")
    picket_depth: float = length("3cm")
    material: Any = mat("wood")

    def validate(self) -> None:
        if self.post_spacing <= self.post_width:
            raise ValueError("post_spacing must be greater than post_width")
        if self.rail_count < 1:
            raise ValueError("At least 1 rail required")

    def compose(self):
        import math
        parts = []
        
        num_posts = max(2, math.ceil(self.fence_length / self.post_spacing) + 1)
        actual_spacing = self.fence_length / (num_posts - 1)
        
        # Posts
        post_mesh = geometry.box(self.post_width, self.post_depth, self.height)
        for i in range(num_posts):
            x = (i - (num_posts - 1) / 2) * actual_spacing
            parts.append(Part(f"post_{i}", post_mesh, self.material,
                            Transform((x, 0, self.height/2))))
        
        # Rails
        rail_mesh = geometry.box(self.fence_length + self.post_width, 
                                 self.rail_width, self.rail_height)
        rail_heights = [self.height * (i + 1) / (self.rail_count + 1) 
                        for i in range(self.rail_count)]
        
        for i, rh in enumerate(rail_heights):
            parts.append(Part(f"rail_{i}", rail_mesh, self.material,
                            Transform((0, self.post_depth/2 + self.rail_width/2, rh))))
        
        # Pickets (vertical slats between posts)
        picket_mesh = geometry.box(self.picket_width, self.picket_depth, self.height)
        total_pickets = math.ceil(self.fence_length / (self.picket_width + self.picket_spacing))
        
        for i in range(total_pickets):
            x = -self.fence_length/2 + (i + 0.5) * (self.picket_width + self.picket_spacing)
            if x + self.picket_width/2 > self.fence_length/2:
                break
            parts.append(Part(f"picket_{i}", picket_mesh, self.material,
                            Transform((x, self.post_depth/2 + self.picket_depth/2, 
                                       self.height/2))))
        
        return parts

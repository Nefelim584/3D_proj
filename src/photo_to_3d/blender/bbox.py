"""Lightweight bounding-box dataclass with zero heavy dependencies.

Extracted so that the DSL layer can import it inside Blender's bundled
Python without pulling in pydantic (which is not installed there).
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox3D:
    """Axis-aligned 3D bounding box for automated scene framing."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            (self.min_x + self.max_x) / 2.0,
            (self.min_y + self.max_y) / 2.0,
            (self.min_z + self.max_z) / 2.0,
        )

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (
            max(0.001, self.max_x - self.min_x),
            max(0.001, self.max_y - self.min_y),
            max(0.001, self.max_z - self.min_z),
        )

    @property
    def max_extent(self) -> float:
        return max(self.dimensions)

    def calculate_camera_distance(
        self,
        fov_degrees: float | None = 39.6,
        margin: float = 1.3,
        *,
        focal_length_mm: float | None = None,
        aspect_ratio: float = 1.0,
    ) -> float:
        """Calculates perspective distance while accounting for lens and frame aspect."""
        if focal_length_mm is not None:
            if focal_length_mm <= 0:
                raise ValueError("focal_length_mm must be positive")
            fov_degrees = math.degrees(2.0 * math.atan(36.0 / (2.0 * focal_length_mm)))
        if fov_degrees is None:
            raise ValueError("Either fov_degrees or focal_length_mm must be provided")
        if aspect_ratio <= 0:
            raise ValueError("aspect_ratio must be positive")

        horizontal_fov = math.radians(max(5.0, min(170.0, fov_degrees)))
        vertical_fov = 2.0 * math.atan(math.tan(horizontal_fov / 2.0) / aspect_ratio)
        limiting_half_fov = min(horizontal_fov, vertical_fov) / 2.0
        base_dist = (self.max_extent / 2.0) / math.tan(limiting_half_fov)
        return max(0.1, base_dist * margin)

    def calculate_ortho_scale(self, margin: float = 1.3) -> float:
        """Calculates the orthographic scale for an orthographic camera."""
        return max(0.1, self.max_extent * margin)

    def get_view_position(
        self,
        view: str,
        distance: float,
        isometric_elevation_deg: float = 25.0,
    ) -> tuple[float, float, float]:
        """Calculates the 3D position of a camera for standard canonical views.

        ``view`` is compared by value so that callers can pass either
        a ``ViewType`` enum member or a plain string.
        """
        cx, cy, cz = self.center
        v = str(view).lower() if not isinstance(view, str) else view.lower()

        if v == "front":
            return (cx, cy - distance, cz)
        elif v == "back":
            return (cx, cy + distance, cz)
        elif v == "left":
            return (cx - distance, cy, cz)
        elif v == "right":
            return (cx + distance, cy, cz)
        elif v == "top":
            return (cx, cy, cz + distance)
        elif v == "bottom":
            return (cx, cy, cz - distance)
        elif v == "isometric":
            el_rad = math.radians(isometric_elevation_deg)
            az_rad = math.radians(45.0)  # Front-Right perspective
            proj_dist = distance * math.cos(el_rad)
            x = cx + proj_dist * math.sin(az_rad)
            y = cy - proj_dist * math.cos(az_rad)
            z = cz + distance * math.sin(el_rad)
            return (x, y, z)
        else:
            # Default fallback: 3/4 front view
            return (cx + distance * 0.7, cy - distance * 0.7, cz + distance * 0.5)

    def get_turntable_positions(
        self,
        num_frames: int,
        distance: float,
        elevation_deg: float = 20.0,
    ) -> list[tuple[float, float, float]]:
        """Computes orbital camera coordinates around the Z-axis for a 360-degree turntable."""
        cx, cy, cz = self.center
        el_rad = math.radians(elevation_deg)
        proj_dist = distance * math.cos(el_rad)
        z = cz + distance * math.sin(el_rad)

        positions = []
        for i in range(num_frames):
            theta = 2.0 * math.pi * (i / num_frames)
            x = cx + proj_dist * math.sin(theta)
            y = cy - proj_dist * math.cos(theta)
            positions.append((x, y, z))
        return positions

    @classmethod
    def from_extents(
        cls, center: tuple[float, float, float], size: tuple[float, float, float]
    ) -> "BoundingBox3D":
        """Constructs a bounding box from center and dimensions."""
        cx, cy, cz = center
        sx, sy, sz = size
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        return cls(
            min_x=cx - hx,
            max_x=cx + hx,
            min_y=cy - hy,
            max_y=cy + hy,
            min_z=cz - hz,
            max_z=cz + hz,
        )

    @classmethod
    def from_blender_scene(cls) -> "BoundingBox3D":
        """Calculates global bounding box across all visible mesh objects in active Blender scene."""
        try:
            import bpy
            import mathutils as _mu
        except ImportError:
            raise RuntimeError("Blender (bpy) is not available in the current Python environment.")

        mesh_objs = [
            obj
            for obj in bpy.context.scene.objects
            if obj.type == "MESH" and not obj.name.startswith("_studio_")
        ]
        if not mesh_objs:
            # Fallback unit box if no meshes found
            return cls(-0.5, 0.5, -0.5, 0.5, 0.0, 1.0)

        min_coords = [float("inf"), float("inf"), float("inf")]
        max_coords = [float("-inf"), float("-inf"), float("-inf")]

        for obj in mesh_objs:
            for corner in obj.bound_box:
                world_corner = obj.matrix_world @ _mu.Vector(corner)
                for i in range(3):
                    min_coords[i] = min(min_coords[i], world_corner[i])
                    max_coords[i] = max(max_coords[i], world_corner[i])

        return cls(
            min_x=min_coords[0],
            max_x=max_coords[0],
            min_y=min_coords[1],
            max_y=max_coords[1],
            min_z=min_coords[2],
            max_z=max_coords[2],
        )

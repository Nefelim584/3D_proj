"""Camera rig, auto-framing math, and multi-view rendering engine for Blender."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from photo_to_3d.models.common import (
    BackgroundStyle,
    CameraProjection,
    RenderEngine,
    ViewType,
)
from photo_to_3d.models.input import RenderSettings
from photo_to_3d.models.output import RenderArtifact

try:
    import bpy
    import mathutils

    BPY_AVAILABLE = True
except ImportError:
    BPY_AVAILABLE = False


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
        self, fov_degrees: float = 39.6, margin: float = 1.3
    ) -> float:
        """Calculates distance needed for perspective camera to encompass the bounding box."""
        half_fov_rad = math.radians(max(5.0, min(170.0, fov_degrees)) / 2.0)
        base_dist = (self.max_extent / 2.0) / math.tan(half_fov_rad)
        return max(0.1, base_dist * margin)

    def calculate_ortho_scale(self, margin: float = 1.3) -> float:
        """Calculates the orthographic scale for an orthographic camera."""
        return max(0.1, self.max_extent * margin)

    def get_view_position(
        self,
        view: ViewType,
        distance: float,
        isometric_elevation_deg: float = 25.0,
    ) -> tuple[float, float, float]:
        """Calculates the 3D position of a camera for standard canonical views."""
        cx, cy, cz = self.center

        if view == ViewType.FRONT:
            return (cx, cy - distance, cz)
        elif view == ViewType.BACK:
            return (cx, cy + distance, cz)
        elif view == ViewType.LEFT:
            return (cx - distance, cy, cz)
        elif view == ViewType.RIGHT:
            return (cx + distance, cy, cz)
        elif view == ViewType.TOP:
            return (cx, cy, cz + distance)
        elif view == ViewType.BOTTOM:
            return (cx, cy, cz - distance)
        elif view == ViewType.ISOMETRIC:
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
        if not BPY_AVAILABLE:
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
                world_corner = obj.matrix_world @ mathutils.Vector(corner)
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


# ==============================================================================
# Blender Internal Setup Functions (Executed inside Blender)
# ==============================================================================


def look_at_matrix(eye: tuple[float, float, float], target: tuple[float, float, float]):
    """Computes a 4x4 transform matrix aligning camera -Z with direction toward target."""
    if not BPY_AVAILABLE:
        return None

    eye_v = mathutils.Vector(eye)
    target_v = mathutils.Vector(target)
    direction = target_v - eye_v
    if direction.length_squared < 1e-6:
        direction = mathutils.Vector((0, 1, 0))

    rot_quat = direction.to_track_quat("-Z", "Y")
    mat = mathutils.Matrix.Translation(eye_v) @ rot_quat.to_matrix().to_4x4()
    return mat


def setup_studio_environment(
    settings: RenderSettings, bounds: BoundingBox3D
) -> None:
    """Configures camera-ready lighting and background floor within active Blender scene."""
    if not BPY_AVAILABLE:
        raise RuntimeError("Blender (bpy) is required for setup_studio_environment.")

    scene = bpy.context.scene

    # 1. Engine configuration
    if settings.engine == RenderEngine.WORKBENCH:
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
    elif settings.engine == RenderEngine.EEVEE:
        # Blender 4.2+ uses BLENDER_EEVEE_NEXT
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE"
    elif settings.engine == RenderEngine.CYCLES:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = settings.samples

    # 2. Resolution & output configuration
    scene.render.resolution_x = settings.resolution[0]
    scene.render.resolution_y = settings.resolution[1]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = (
        "RGBA"
        if settings.background_style == BackgroundStyle.TRANSPARENT
        else "RGB"
    )

    # 3. Background style
    if settings.background_style == BackgroundStyle.TRANSPARENT:
        scene.render.film_transparent = True
    else:
        scene.render.film_transparent = False
        # Create subtle ground plane under object if not already present
        if "_studio_floor" not in scene.objects:
            mesh = bpy.data.meshes.new("_studio_floor_mesh")
            floor = bpy.data.objects.new("_studio_floor", mesh)
            scene.collection.objects.link(floor)

            dim = bounds.max_extent * 8.0
            floor.location = (bounds.center[0], bounds.center[1], bounds.min_z - 0.001)

            # Create simple quad
            half = dim / 2.0
            verts = [(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)]
            faces = [(0, 1, 2, 3)]
            mesh.from_pydata(verts, [], faces)
            mesh.update()

    # 4. Standard 3-Point Light Rig (for EEVEE / Cycles)
    if settings.engine != RenderEngine.WORKBENCH:
        for light_name in ["_studio_key_light", "_studio_fill_light", "_studio_rim_light"]:
            if light_name in scene.objects:
                bpy.data.objects.remove(scene.objects[light_name], do_unlink=True)

        dist = bounds.max_extent * 3.0
        power_scale = (bounds.max_extent**2) * 200.0

        # Key Light
        key_data = bpy.data.lights.new(name="_studio_key", type="AREA")
        key_data.energy = power_scale
        key_data.size = bounds.max_extent * 1.5
        key_obj = bpy.data.objects.new("_studio_key_light", key_data)
        key_obj.location = (
            bounds.center[0] + dist * 0.7,
            bounds.center[1] - dist * 0.7,
            bounds.center[2] + dist * 0.8,
        )
        scene.collection.objects.link(key_obj)

        # Fill Light
        fill_data = bpy.data.lights.new(name="_studio_fill", type="AREA")
        fill_data.energy = power_scale * 0.45
        fill_data.size = bounds.max_extent * 2.0
        fill_obj = bpy.data.objects.new("_studio_fill_light", fill_data)
        fill_obj.location = (
            bounds.center[0] - dist * 0.8,
            bounds.center[1] - dist * 0.5,
            bounds.center[2] + dist * 0.4,
        )
        scene.collection.objects.link(fill_obj)


def get_or_create_camera(
    scene,
    projection: CameraProjection = CameraProjection.PERSPECTIVE,
    focal_length_mm: float = 50.0,
    ortho_scale: float = 2.0,
):
    """Ensures a primary render camera exists and is configured."""
    cam_name = "_studio_camera"
    if cam_name in scene.objects:
        cam_obj = scene.objects[cam_name]
    else:
        cam_data = bpy.data.cameras.new(cam_name)
        cam_obj = bpy.data.objects.new(cam_name, cam_data)
        scene.collection.objects.link(cam_obj)

    scene.camera = cam_obj
    cam = cam_obj.data

    if projection == CameraProjection.ORTHOGRAPHIC:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho_scale
    else:
        cam.type = "PERSP"
        cam.lens = focal_length_mm

    return cam_obj


def render_canonical_views(
    output_dir: Path,
    settings: RenderSettings,
    views: Sequence[ViewType] = (
        ViewType.FRONT,
        ViewType.RIGHT,
        ViewType.TOP,
        ViewType.ISOMETRIC,
    ),
) -> list[RenderArtifact]:
    """Renders fixed canonical projections of the current Blender scene."""
    if not BPY_AVAILABLE:
        raise RuntimeError("Blender (bpy) is required for render_canonical_views.")

    scene = bpy.context.scene
    bounds = BoundingBox3D.from_blender_scene()
    setup_studio_environment(settings, bounds)

    dist = bounds.calculate_camera_distance(
        fov_degrees=39.6, margin=settings.margin_factor
    )
    ortho_scale = bounds.calculate_ortho_scale(margin=settings.margin_factor)

    cam_obj = get_or_create_camera(
        scene,
        projection=settings.camera_projection,
        focal_length_mm=settings.focal_length_mm,
        ortho_scale=ortho_scale,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[RenderArtifact] = []

    for view in views:
        cam_pos = bounds.get_view_position(view, distance=dist)
        cam_obj.matrix_world = look_at_matrix(cam_pos, bounds.center)

        out_file = output_dir / f"render_{view.value}.png"
        scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)

        artifacts.append(
            RenderArtifact(
                view_name=view,
                path=out_file,
                width=settings.resolution[0],
                height=settings.resolution[1],
            )
        )

    return artifacts


def render_turntable_sequence(
    output_dir: Path,
    settings: RenderSettings,
) -> list[Path]:
    """Renders a series of orbiting camera frames for animated turntable synthesis."""
    if not BPY_AVAILABLE:
        raise RuntimeError("Blender (bpy) is required for render_turntable_sequence.")

    scene = bpy.context.scene
    bounds = BoundingBox3D.from_blender_scene()
    setup_studio_environment(settings, bounds)

    dist = bounds.calculate_camera_distance(
        fov_degrees=39.6, margin=settings.margin_factor
    )
    ortho_scale = bounds.calculate_ortho_scale(margin=settings.margin_factor)

    cam_obj = get_or_create_camera(
        scene,
        projection=settings.camera_projection,
        focal_length_mm=settings.focal_length_mm,
        ortho_scale=ortho_scale,
    )

    turntable_dir = output_dir / "turntable"
    turntable_dir.mkdir(parents=True, exist_ok=True)

    positions = bounds.get_turntable_positions(
        num_frames=settings.turntable_frames,
        distance=dist,
        elevation_deg=20.0,
    )

    frame_paths: list[Path] = []
    for idx, pos in enumerate(positions):
        cam_obj.matrix_world = look_at_matrix(pos, bounds.center)
        frame_file = turntable_dir / f"frame_{idx:03d}.png"
        scene.render.filepath = str(frame_file)
        bpy.ops.render.render(write_still=True)
        frame_paths.append(frame_file)

    return frame_paths

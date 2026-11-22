"""Camera rig, auto-framing math, and multi-view rendering engine for Blender."""

import math
from pathlib import Path
from typing import Optional, Sequence

from photo_to_3d.blender.bbox import BoundingBox3D  # noqa: F401 — re-exported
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

        rim_data = bpy.data.lights.new(name="_studio_rim", type="AREA")
        rim_data.energy = power_scale * 0.7
        rim_data.size = bounds.max_extent * 1.25
        rim_obj = bpy.data.objects.new("_studio_rim_light", rim_data)
        rim_obj.location = (
            bounds.center[0] - dist * 0.2,
            bounds.center[1] + dist * 0.9,
            bounds.center[2] + dist * 0.8,
        )
        scene.collection.objects.link(rim_obj)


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
        margin=settings.margin_factor,
        focal_length_mm=settings.focal_length_mm,
        aspect_ratio=settings.resolution[0] / settings.resolution[1],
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
        margin=settings.margin_factor,
        focal_length_mm=settings.focal_length_mm,
        aspect_ratio=settings.resolution[0] / settings.resolution[1],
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

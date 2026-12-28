"""F26 Blender multi-pass ReviewBundle renderer (Cycles/EEVEE/Workbench).

Runs inside Blender's bundled Python (``bpy``, ``mathutils``, plus pure-stdlib
``shapeforge.review_bundle`` and ``shapeforge.microdetail``).

Invariants:

* Captures full scene state (engine, samples, denoise, resolution, dithering,
  color management view_transform/look/exposure/gamma, camera, world, lights,
  object visibility, and per-slot material assignments) and ALWAYS restores it
  in ``finally`` while unlinking every temporary datablock.
* Computes canonical :class:`EvidenceDependencies` directly from live Blender
  mesh topology, final object transforms (including roll), UV layers/seams,
  materials/graphs, baked maps/GLB file hashes, locked cameras, lighting, and
  color management.
* Renders separate passes cleanly:
  - ``color`` (real materials, neutral studio lighting, locked exposure/AgX)
  - ``grazing_color`` (real materials, raking grazing light, locked exposure)
  - ``baked_color`` (imports ``baked_glb_path`` in isolation and renders exact
    exported asset with identical cameras & neutral exposure)
  - ``neutral_geometry`` (matte mid-grey clay override, zero ID tint)
  - ``silhouette`` (binary white-on-black mask, 1 sample, Raw view transform)
  - ``depth`` (16-bit lossless linear metric depth PNG, explicit near/far m)
  - ``normal`` (exact world-space normal pass, 1 sample, Raw view transform)
  - ``instance_id`` (exact RGB ID pass, 1 sample, zero AA bleed, Raw transform)
  - ``material_id`` (exact per-slot RGB ID pass, 1 sample, Raw transform)
* Evaluates mask visibility/occlusion, schedules adaptive extra views within
  :class:`ViewBudget` (or marks ``missing_evidence``), runs separated shader vs
  lit material audits, packages VLM packets while preserving originals, and
  atomically writes ``review_bundle.json``, ``part_reports/<part>.json``, and
  ``review_report.html``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Vector

from shapeforge.microdetail import (
    MeshSurface,
    Vec3,
    _add,
    _mul,
    _sub,
    _tangent_basis,
    _unit,
    load_png_rgb,
)
from shapeforge.review_bundle import (
    CameraLock,
    ColorManagementSpec,
    EvidenceDependencies,
    FramedFocusPair,
    InstanceVisibilityMetrics,
    LightingSpec,
    LitAppearanceAudit,
    MaterialEvidenceSummary,
    PassArtifact,
    RenderPassKind,
    ReviewBundle,
    ReviewBundleError,
    ReviewCamera,
    ReviewStage,
    ReviewVerdict,
    ViewBudget,
    ViewEvidence,
    VlmProfile,
    _canonical_digest,
    _estimate_unoccluded_pixels,
    _file_sha256,
    analyze_view_masks,
    annotate_closeup_scalebar,
    annotate_context_roi,
    audit_lit_appearance,
    audit_shader_parameters,
    build_camera_lock,
    build_part_reports,
    build_standard_views,
    compute_dependencies,
    deterministic_id_color,
    evaluate_coverage,
    extract_focus_targets,
    package_for_vlm,
    plan_adaptive_extra_views,
    plan_focus_views,
    stage_policy,
    write_review_bundle,
)

__all__ = [
    "execute_review_bundle",
]


def _extract_world_surface(obj: bpy.types.Object) -> tuple[MeshSurface, list[tuple[int, int]]]:
    """Extract triangulated world-space ``MeshSurface`` and UV seam vertex pairs."""
    mesh = obj.data
    mat = obj.matrix_world
    verts: list[Vec3] = []
    for v in mesh.vertices:
        pt = mat @ v.co
        verts.append((float(pt[0]), float(pt[1]), float(pt[2])))
    faces: list[tuple[int, int, int]] = []
    labels: list[str] = []
    for poly in mesh.polygons:
        v_ids = list(poly.vertices)
        lbl = f"slot:{poly.material_index}"
        for k in range(1, len(v_ids) - 1):
            faces.append((v_ids[0], v_ids[k], v_ids[k + 1]))
            labels.append(lbl)
    seams: list[tuple[int, int]] = []
    for edge in mesh.edges:
        if edge.use_seam:
            seams.append((int(edge.vertices[0]), int(edge.vertices[1])))
    return MeshSurface(vertices=tuple(verts), faces=tuple(faces), labels=tuple(labels)), seams


def _extract_uv_digest(obj: bpy.types.Object) -> dict[str, Any]:
    mesh = obj.data
    layers: dict[str, str] = {}
    for layer in mesh.uv_layers:
        coords = [[round(float(d.uv.x), 5), round(float(d.uv.y), 5)] for d in layer.data]
        layers[layer.name] = hashlib.sha256(json.dumps(coords, separators=(",", ":")).encode()).hexdigest()[:16]
    seams = sorted([min(int(e.vertices[0]), int(e.vertices[1])), max(int(e.vertices[0]), int(e.vertices[1]))]
                   for e in mesh.edges if e.use_seam)
    return {"layers": layers, "seams": seams}


def _extract_material_spec_from_blender(mat: bpy.types.Material | None) -> dict[str, Any]:
    """Read Principled BSDF defaults + ShapeForge graph metadata from a Blender material."""
    if mat is None:
        return {"name": "none"}
    info: dict[str, Any] = {"name": mat.name}
    if mat.get("shapeforge_material_graph"):
        info["shapeforge_material_graph"] = str(mat["shapeforge_material_graph"])
    if mat.use_nodes and mat.node_tree is not None:
        for node in mat.node_tree.nodes:
            if node.bl_idname == "ShaderNodeBsdfPrincipled":
                bc = node.inputs.get("Base Color")
                if bc is not None and not bc.is_linked:
                    c = tuple(float(v) for v in bc.default_value[:3])
                    # Convert linear -> approximate sRGB hex for readable spec reporting.
                    def _l2s(v: float) -> int:
                        v = max(0.0, min(1.0, v))
                        s = 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055
                        return max(0, min(255, round(s * 255.0)))
                    info["base_color"] = f"#{_l2s(c[0]):02x}{_l2s(c[1]):02x}{_l2s(c[2]):02x}"
                rg = node.inputs.get("Roughness")
                if rg is not None and not rg.is_linked:
                    info["roughness"] = round(float(rg.default_value), 4)
                mt = node.inputs.get("Metallic")
                if mt is not None and not mt.is_linked:
                    info["metallic"] = round(float(mt.default_value), 4)
                break
        # Hash all node types + input default values so any material tweak changes materials_digest!
        node_sig: list[dict[str, Any]] = []
        for node in sorted(mat.node_tree.nodes, key=lambda n: n.name):
            in_vals: dict[str, Any] = {}
            for inp in node.inputs:
                if inp.is_linked:
                    in_vals[inp.name] = "LINKED"
                elif hasattr(inp, "default_value"):
                    dv = inp.default_value
                    if hasattr(dv, "__len__") and not isinstance(dv, str):
                        in_vals[inp.name] = [round(float(x), 5) for x in dv]
                    elif isinstance(dv, (int, float)):
                        in_vals[inp.name] = round(float(dv), 5)
            node_sig.append({"name": node.name, "type": node.bl_idname, "inputs": in_vals})
        info["node_signature"] = _canonical_digest(node_sig)[:16]
    return info


def _save_scene_state() -> dict[str, Any]:
    scene = bpy.context.scene
    cm = scene.view_settings
    img = scene.render.image_settings
    cycles = getattr(scene, "cycles", None)
    obj_states: dict[str, dict[str, Any]] = {}
    for obj in bpy.data.objects:
        slot_state = (
            [
                (slot.link, slot.material.name if slot.material is not None else None)
                for slot in obj.material_slots
            ]
            if obj.type == "MESH"
            else []
        )
        data_mats = [m.name if m is not None else None for m in obj.data.materials] if obj.type == "MESH" else []
        obj_states[obj.name] = {
            "hide_render": bool(obj.hide_render),
            "hide_viewport": bool(obj.hide_viewport),
            "materials": data_mats,
            "slot_state": slot_state,
        }
    return {
        "engine": str(scene.render.engine),
        "filepath": str(scene.render.filepath),
        "resolution_x": int(scene.render.resolution_x),
        "resolution_y": int(scene.render.resolution_y),
        "resolution_percentage": int(scene.render.resolution_percentage),
        "dither_intensity": float(scene.render.dither_intensity),
        "film_transparent": bool(scene.render.film_transparent),
        "file_format": str(img.file_format),
        "color_mode": str(img.color_mode),
        "color_depth": str(img.color_depth),
        "display_device": str(scene.display_settings.display_device),
        "view_transform": str(cm.view_transform),
        "look": str(cm.look),
        "exposure": float(cm.exposure),
        "gamma": float(cm.gamma),
        "camera": scene.camera.name if scene.camera is not None else None,
        "world": scene.world.name if scene.world is not None else None,
        "cycles": {
            "samples": int(cycles.samples),
            "use_denoising": bool(cycles.use_denoising),
            "pixel_filter_type": str(getattr(cycles, "pixel_filter_type", "BLACKMAN_HARRIS")),
            "filter_width": float(getattr(cycles, "filter_width", 1.5)),
        } if cycles is not None else None,
        "objects": obj_states,
        "existing_object_names": set(bpy.data.objects.keys()),
        "existing_material_names": set(bpy.data.materials.keys()),
        "existing_world_names": set(bpy.data.worlds.keys()),
        "existing_camera_names": set(bpy.data.cameras.keys()),
        "existing_light_names": set(bpy.data.lights.keys()),
        "existing_mesh_names": set(bpy.data.meshes.keys()),
        "existing_collection_names": set(bpy.data.collections.keys()),
    }


def _restore_scene_state(state: Mapping[str, Any]) -> None:
    scene = bpy.context.scene
    # Remove any temporary objects/datablocks created during rendering.
    existing_objs: set[str] = state["existing_object_names"]
    for obj in list(bpy.data.objects):
        if obj.name not in existing_objs:
            bpy.data.objects.remove(obj, do_unlink=True)

    existing_cols: set[str] = state["existing_collection_names"]
    for col in list(bpy.data.collections):
        if col.name not in existing_cols:
            bpy.data.collections.remove(col)

    # Restore original material assignments and visibility on surviving objects.
    for obj_name, ost in state["objects"].items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            continue
        obj.hide_render = ost["hide_render"]
        obj.hide_viewport = ost["hide_viewport"]
        if obj.type == "MESH":
            obj.data.materials.clear()
            for mat_name in ost["materials"]:
                obj.data.materials.append(bpy.data.materials.get(mat_name) if mat_name is not None else None)
            for idx, (slink, smat_name) in enumerate(ost.get("slot_state") or ()):
                if idx < len(obj.material_slots):
                    obj.material_slots[idx].link = slink
                    obj.material_slots[idx].material = (
                        bpy.data.materials.get(smat_name) if smat_name is not None else None
                    )

    # Clean up temporary materials, worlds, cameras, lights, meshes.
    for col_name, data_col in (
        ("existing_material_names", bpy.data.materials),
        ("existing_world_names", bpy.data.worlds),
        ("existing_camera_names", bpy.data.cameras),
        ("existing_light_names", bpy.data.lights),
        ("existing_mesh_names", bpy.data.meshes),
    ):
        keep: set[str] = state[col_name]
        for item in list(data_col):
            if item.name not in keep:
                try:
                    data_col.remove(item, do_unlink=True)
                except Exception:
                    pass

    # Restore render, cycles, color management, camera and world.
    scene.render.engine = state["engine"]
    scene.render.filepath = state["filepath"]
    scene.render.resolution_x = state["resolution_x"]
    scene.render.resolution_y = state["resolution_y"]
    scene.render.resolution_percentage = state["resolution_percentage"]
    scene.render.dither_intensity = state["dither_intensity"]
    scene.render.film_transparent = state["film_transparent"]
    img = scene.render.image_settings
    img.file_format = state["file_format"]
    img.color_mode = state["color_mode"]
    img.color_depth = state["color_depth"]
    try:
        scene.display_settings.display_device = state["display_device"]
    except TypeError:
        pass
    for vt in (state["view_transform"], "Standard"):
        try:
            scene.view_settings.view_transform = vt
            break
        except TypeError:
            continue
    try:
        scene.view_settings.look = state["look"]
    except TypeError:
        pass
    scene.view_settings.exposure = state["exposure"]
    scene.view_settings.gamma = state["gamma"]
    if state["cycles"] is not None and hasattr(scene, "cycles"):
        scene.cycles.samples = state["cycles"]["samples"]
        scene.cycles.use_denoising = state["cycles"]["use_denoising"]
        if hasattr(scene.cycles, "pixel_filter_type"):
            try:
                scene.cycles.pixel_filter_type = state["cycles"]["pixel_filter_type"]
            except TypeError:
                pass
        if hasattr(scene.cycles, "filter_width"):
            scene.cycles.filter_width = state["cycles"]["filter_width"]
    scene.camera = bpy.data.objects.get(state["camera"]) if state["camera"] else None
    scene.world = bpy.data.worlds.get(state["world"]) if state["world"] else None


def _make_emission_material(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    emit.inputs["Strength"].default_value = 1.0
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_neutral_clay_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.55, 0.55, 0.55, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.65
    bsdf.inputs["Metallic"].default_value = 0.0
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_world_normal_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    geom = nodes.new("ShaderNodeNewGeometry")
    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    scale.inputs["Scale"].default_value = 0.5
    add = nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (0.5, 0.5, 0.5)
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(geom.outputs["Normal"], scale.inputs[0])
    links.new(scale.outputs["Vector"], add.inputs[0])
    links.new(add.outputs["Vector"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_depth_material(name: str, near_m: float, far_m: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    cam_data = nodes.new("ShaderNodeCameraData")
    mrange = nodes.new("ShaderNodeMapRange")
    mrange.clamp = True
    mrange.inputs["From Min"].default_value = float(near_m)
    mrange.inputs["From Max"].default_value = float(max(near_m + 1e-4, far_m))
    mrange.inputs["To Min"].default_value = 0.0
    mrange.inputs["To Max"].default_value = 1.0
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(cam_data.outputs["View Z Depth"], mrange.inputs["Value"])
    links.new(mrange.outputs["Result"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_solid_world(name: str, rgb: tuple[float, float, float], strength: float) -> bpy.types.World:
    world = bpy.data.worlds.new(name=name)
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bg.inputs["Strength"].default_value = float(strength)
    out = nodes.new("ShaderNodeOutputWorld")
    links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world


def _apply_color_management(scene: bpy.types.Scene, cm: ColorManagementSpec, *, raw_data: bool) -> None:
    try:
        scene.display_settings.display_device = cm.display_device
    except TypeError:
        pass
    if raw_data:
        for vt in ("Raw", "Standard"):
            try:
                scene.view_settings.view_transform = vt
                break
            except TypeError:
                continue
        try:
            scene.view_settings.look = "None"
        except TypeError:
            pass
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.render.dither_intensity = 0.0
        return
    for vt in (cm.view_transform, "AgX", "Standard"):
        try:
            scene.view_settings.view_transform = vt
            break
        except TypeError:
            continue
    try:
        scene.view_settings.look = cm.look
    except TypeError:
        pass
    scene.view_settings.exposure = cm.exposure
    scene.view_settings.gamma = cm.gamma


def _apply_camera(cam_obj: bpy.types.Object, cam: ReviewCamera) -> None:
    cam_obj.data.type = cam.projection
    cam_obj.location = Vector(cam.location)
    rx, ry, rz = cam.blender_rotation_deg()
    cam_obj.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")
    cam_obj.data.lens = cam.focal_length_mm
    cam_obj.data.sensor_width = cam.sensor_width_mm
    cam_obj.data.clip_start = cam.clip_start
    cam_obj.data.clip_end = cam.clip_end
    if cam.projection == "ORTHO" and cam.ortho_scale_m is not None:
        cam_obj.data.ortho_scale = cam.ortho_scale_m


def _create_temp_lights(
    prefix: str,
    rig: LightingSpec,
    *,
    center: Vec3,
    radius_m: float,
    camera: ReviewCamera,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []
    span = max(0.5, radius_m * 4.0)

    def _add_sun(name: str, loc: Vec3, aim: Vec3, energy: float, angle_deg: float) -> None:
        ldata = bpy.data.lights.new(name=name, type="SUN")
        ldata.energy = float(energy)
        ldata.color = (1.0, 1.0, 1.0)
        ldata.angle = math.radians(angle_deg)
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        d = Vector(aim) - Vector(loc)
        if d.length > 1e-9:
            lobj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        created.append(lobj)

    if rig.rig == "GRAZING":
        raw_pt = rig.params.get("surface_point", center)
        surf_pt: Vec3 = (float(raw_pt[0]), float(raw_pt[1]), float(raw_pt[2]))
        surf_n_in = rig.params.get("surface_normal")
        if surf_n_in is None:
            surf_n = _unit(_sub(camera.location, camera.target))
        else:
            surf_n = _unit((float(surf_n_in[0]), float(surf_n_in[1]), float(surf_n_in[2])))
        t1, t2 = _tangent_basis(surf_n)
        az = math.radians(float(rig.params.get("azimuth_deg", 15.0)))
        el = math.radians(float(rig.params.get("elevation_deg", 14.0)))
        t_dir = _unit(_add(_mul(t1, math.cos(az)), _mul(t2, math.sin(az))))
        l_dir = _unit(_add(_mul(t_dir, math.cos(el)), _mul(surf_n, math.sin(el))))
        key_loc = _add(surf_pt, _mul(l_dir, span))
        _add_sun(f"{prefix}_grazing_key", key_loc, surf_pt, float(rig.params.get("key_energy", 5.5)), 1.5)
        fill_e = float(rig.params.get("fill_energy", 0.15))
        if fill_e > 0.0:
            fill_loc = _add(surf_pt, _mul(surf_n, span))
            _add_sun(f"{prefix}_grazing_fill", fill_loc, surf_pt, fill_e, 30.0)
        return created

    # Neutral white-balanced studio three-point rig anchored to the assembly center.
    key_e = float(rig.params.get("key_energy", 3.2))
    fill_e = float(rig.params.get("fill_energy", 1.1))
    rim_e = float(rig.params.get("rim_energy", 1.4))
    _add_sun(
        f"{prefix}_key",
        (center[0] - span * 0.7, center[1] - span * 0.85, center[2] + span * 0.95),
        center,
        key_e,
        8.0,
    )
    _add_sun(
        f"{prefix}_fill",
        (center[0] + span * 0.85, center[1] - span * 0.55, center[2] + span * 0.45),
        center,
        fill_e,
        25.0,
    )
    _add_sun(
        f"{prefix}_rim",
        (center[0] + span * 0.25, center[1] + span * 0.95, center[2] + span * 0.75),
        center,
        rim_e,
        12.0,
    )
    return created


def execute_review_bundle(
    request: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute a complete multi-pass F26 ReviewBundle render on the active Blender scene."""
    stage_raw = str(request.get("stage", "primary"))
    if stage_raw not in ("blockout", "primary", "secondary", "micro"):
        raise ReviewBundleError(f"unsupported stage {stage_raw!r}")
    stage: ReviewStage = stage_raw  # type: ignore[assignment]
    policy = stage_policy(stage)
    bundle_id = str(request.get("bundle_id") or f"review_{stage}")

    res_in = request.get("resolution")
    if res_in is not None:
        resolution = (int(res_in[0]), int(res_in[1]))
    else:
        resolution = policy.default_resolution
    samples = int(request.get("samples", policy.samples))
    denoise = bool(request.get("denoise", policy.denoise))
    cm = (
        ColorManagementSpec.from_dict(request["color_management"])
        if request.get("color_management") is not None
        else policy.color_management
    )
    budget = (
        ViewBudget(**request["budget"]) if isinstance(request.get("budget"), Mapping) else ViewBudget()
    )
    vlm_profile = (
        VlmProfile(**request["vlm_profile"]) if isinstance(request.get("vlm_profile"), Mapping) else VlmProfile()
    )

    # Identify subject mesh objects.
    req_objs = request.get("object_names")
    if req_objs is not None:
        subject_objs = []
        for name in req_objs:
            obj = bpy.data.objects.get(str(name))
            if obj is None or obj.type != "MESH":
                raise ReviewBundleError(f"subject mesh object {name!r} not found in Blender scene")
            subject_objs.append(obj)
    else:
        subject_objs = [
            obj
            for obj in sorted(bpy.data.objects, key=lambda o: o.name)
            if obj.type == "MESH" and obj.name.lower() not in ("ground", "backdrop", "floor")
        ]
    if not subject_objs:
        raise ReviewBundleError("no subject MESH objects found in Blender scene")

    # Flush pending transform updates so obj.matrix_world reflects final locations, rolls, and scales!
    bpy.context.view_layer.update()

    raw_i2p = dict(request.get("instance_to_part") or {})
    instance_to_part: dict[str, str] = {}
    part_to_instances: dict[str, list[str]] = defaultdict(list)
    for obj in subject_objs:
        pid = str(raw_i2p.get(obj.name) or (obj.name[5:] if obj.name.startswith("inst_") else obj.name))
        instance_to_part[obj.name] = pid
        part_to_instances[pid].append(obj.name)

    # Extract world meshes, seams, poses (including final roll!), UVs, and material slot structure.
    world_instances: dict[str, tuple[str, MeshSurface]] = {}
    seams_by_instance: dict[str, list[tuple[int, int]]] = {}
    instance_poses: dict[str, tuple[Vec3, Vec3, Vec3]] = {}
    candidate_data: list[dict[str, Any]] = []
    poses_data: list[dict[str, Any]] = []
    uv_data: list[dict[str, Any]] = []
    materials_data: list[dict[str, Any]] = []
    mat_slot_names: dict[str, list[str]] = {}
    all_mat_names: set[str] = set()
    mat_to_part: dict[str, str] = {}
    extracted_mat_specs: dict[str, dict[str, Any]] = {}

    all_lo = [math.inf, math.inf, math.inf]
    all_hi = [-math.inf, -math.inf, -math.inf]

    for obj in subject_objs:
        pid = instance_to_part[obj.name]
        wsurf, seams = _extract_world_surface(obj)
        world_instances[obj.name] = (pid, wsurf)
        if seams:
            seams_by_instance[obj.name] = seams
        rot_deg: Vec3 = (
            math.degrees(float(obj.rotation_euler.x)),
            math.degrees(float(obj.rotation_euler.y)),
            math.degrees(float(obj.rotation_euler.z)),
        )
        loc: Vec3 = (float(obj.location.x), float(obj.location.y), float(obj.location.z))
        scl: Vec3 = (float(obj.scale.x), float(obj.scale.y), float(obj.scale.z))
        instance_poses[obj.name] = (loc, rot_deg, (0.0, 0.0, 0.0))

        lo, hi = wsurf.bounds()
        for ax in range(3):
            all_lo[ax] = min(all_lo[ax], lo[ax])
            all_hi[ax] = max(all_hi[ax], hi[ax])

        # Local topology digest + local vertex hash (decoupled from pose transform!)
        local_verts = [[round(float(v.co.x), 5), round(float(v.co.y), 5), round(float(v.co.z), 5)]
                       for v in obj.data.vertices]
        local_faces = [list(p.vertices) for p in obj.data.polygons]
        candidate_data.append({
            "instance": obj.name,
            "part_id": pid,
            "mesh_digest": _canonical_digest({"v": local_verts, "f": local_faces})[:24],
        })
        poses_data.append({
            "instance": obj.name,
            "part_id": pid,
            "location": [round(c, 6) for c in loc],
            "rotation_deg": [round(c, 6) for c in rot_deg],
            "scale": [round(c, 6) for c in scl],
        })
        uv_data.append({"instance": obj.name, "uv": _extract_uv_digest(obj)})

        slot_names: list[str] = []
        if obj.data.materials:
            for s_idx, mat in enumerate(obj.data.materials):
                mname = mat.name if mat is not None else f"{obj.name}__slot_{s_idx}"
                slot_names.append(mname)
                all_mat_names.add(mname)
                mat_to_part.setdefault(mname, pid)
                if mname not in extracted_mat_specs:
                    extracted_mat_specs[mname] = _extract_material_spec_from_blender(mat)
        else:
            mname = f"{obj.name}__default"
            slot_names.append(mname)
            all_mat_names.add(mname)
            mat_to_part.setdefault(mname, pid)
            extracted_mat_specs.setdefault(mname, {"name": mname})
        mat_slot_names[obj.name] = slot_names
        materials_data.append({
            "instance": obj.name,
            "slots": [extracted_mat_specs[mn] for mn in slot_names],
        })

    # Palettes for exact RGB ID passes.
    inst_palette = {obj.name: deterministic_id_color(i + 1) for i, obj in enumerate(subject_objs)}
    mat_palette = {mname: deterministic_id_color(i + 1) for i, mname in enumerate(sorted(all_mat_names))}

    # CameraLock + Standard views + Focus targets/closeups.
    camera_lock = (
        CameraLock.from_dict(request["camera_lock"])
        if request.get("camera_lock") is not None
        else build_camera_lock(
            (all_lo[0], all_lo[1], all_lo[2]),
            (all_hi[0], all_hi[1], all_hi[2]),
            resolution_x=resolution[0],
            resolution_y=resolution[1],
        )
    )
    detail_ledger = request.get("detail_ledger")
    changed_regions = list(request.get("changed_regions") or ())
    include_focus = (
        bool(request["include_focus_closeups"])
        if "include_focus_closeups" in request and request["include_focus_closeups"] is not None
        else policy.include_focus_closeups
    )
    focus_targets = extract_focus_targets(
        world_instances,
        seams_by_instance=seams_by_instance,
        detail_ledger=detail_ledger,
        instance_poses=instance_poses,
        changed_regions=changed_regions,
        allowed_kinds=policy.focus_kinds if policy.focus_kinds else None,
    )

    if request.get("cameras") is not None:
        std_cameras = tuple(ReviewCamera.from_dict(c) for c in request["cameras"])
    else:
        std_cameras = build_standard_views(
            camera_lock,
            stage=stage,
            include_back=bool(request.get("include_back", False)),
            include_bottom=bool(request.get("include_bottom", False)),
            focus_targets=focus_targets if include_focus else (),
        )

    focus_pairs: tuple[FramedFocusPair, ...] = (
        plan_focus_views(focus_targets, std_cameras, budget=budget, closeup_resolution=resolution)
        if include_focus and focus_targets
        else ()
    )
    fp_by_cam = {fp.closeup_camera.view_id: fp for fp in focus_pairs}

    # Resolve passes to render.
    baked_glb_path = Path(str(request["baked_glb_path"])) if request.get("baked_glb_path") else None
    raw_passes = request.get("passes")
    if raw_passes is not None:
        passes_to_render: tuple[RenderPassKind, ...] = tuple(raw_passes)
    else:
        plist = list(policy.passes)
        if stage == "micro" and baked_glb_path is not None and "baked_color" not in plist:
            plist.append("baked_color")
        passes_to_render = tuple(plist)

    # Collect external baked maps for dependency hashing & per-part reporting.
    raw_baked_maps: dict[str, Path] = {}
    baked_maps_by_part: dict[str, dict[str, str]] = defaultdict(dict)
    for key, val in (request.get("baked_maps") or {}).items():
        p = Path(str(val))
        raw_baked_maps[str(key)] = p
    for pid, mp in (request.get("baked_maps_by_part") or {}).items():
        for ch, val in mp.items():
            p = Path(str(val))
            raw_baked_maps[f"{pid}:{ch}"] = p
            baked_maps_by_part[str(pid)][str(ch)] = str(p)

    neutral_light = LightingSpec(rig="THREE_POINT", params={"key_energy": 3.2, "fill_energy": 1.1, "rim_energy": 1.4})

    render_settings_meta = {
        "stage": stage,
        "engine": str(request.get("engine") or "CYCLES"),
        "resolution": list(resolution),
        "samples": samples,
        "denoise": denoise,
        "passes": list(passes_to_render),
        "color_management": cm.to_dict(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stage_tmp = Path(tempfile.mkdtemp(prefix=f".review-{uuid.uuid4().hex[:8]}-", dir=str(output_dir.parent)))
    saved_state = _save_scene_state()

    try:
        scene = bpy.context.scene
        orig_dir = stage_tmp / "originals"
        orig_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir = stage_tmp / "overlays"
        overlays_dir.mkdir(parents=True, exist_ok=True)

        # Copy external baked maps into staging/maps/ so per-part links stay self-contained inside output_dir!
        baked_maps_rel: dict[str, str] = {}
        baked_maps_by_part_rel: dict[str, dict[str, str]] = defaultdict(dict)
        if raw_baked_maps:
            maps_dir = stage_tmp / "maps"
            maps_dir.mkdir(parents=True, exist_ok=True)
            for key, src_p in sorted(raw_baked_maps.items()):
                if src_p.is_file():
                    safe_name = "".join(c if (c.isalnum() or c in "._-") else "_" for c in key) + src_p.suffix
                    dst_p = maps_dir / safe_name
                    shutil.copy2(src_p, dst_p)
                    rel = f"maps/{safe_name}"
                    baked_maps_rel[key] = rel
                    if ":" in key:
                        pid_k, ch_k = key.split(":", 1)
                        baked_maps_by_part_rel[pid_k][ch_k] = rel

        # Pre-create reusable temporary materials & worlds.
        tag = uuid.uuid4().hex[:6]
        clay_mat = _make_neutral_clay_material(f"SF_ReviewClay_{tag}")
        sil_mat = _make_emission_material(f"SF_ReviewSil_{tag}", (1.0, 1.0, 1.0))
        nrm_mat = _make_world_normal_material(f"SF_ReviewNrm_{tag}")
        inst_id_mats = {
            name: _make_emission_material(f"SF_ReviewIID_{tag}_{i}", (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0))
            for i, (name, rgb) in enumerate(sorted(inst_palette.items()))
        }
        mat_id_mats = {
            mname: _make_emission_material(f"SF_ReviewMID_{tag}_{i}", (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0))
            for i, (mname, rgb) in enumerate(sorted(mat_palette.items()))
        }
        studio_world = _make_solid_world(f"SF_ReviewStudioWorld_{tag}", (0.18, 0.18, 0.18), 0.65)
        grazing_world = _make_solid_world(f"SF_ReviewGrazingWorld_{tag}", (0.04, 0.04, 0.04), 0.15)
        void_world = _make_solid_world(f"SF_ReviewVoidWorld_{tag}", (0.0, 0.0, 0.0), 0.0)
        white_world = _make_solid_world(f"SF_ReviewWhiteWorld_{tag}", (1.0, 1.0, 1.0), 1.0)

        # Create temporary review camera.
        cam_data = bpy.data.cameras.new(name=f"SF_ReviewCam_{tag}")
        cam_obj = bpy.data.objects.new(name=f"SF_ReviewCam_{tag}", object_data=cam_data)
        bpy.context.collection.objects.link(cam_obj)
        scene.camera = cam_obj

        # Hide all original lights during our calibrated review passes.
        for obj in bpy.data.objects:
            if obj.type == "LIGHT":
                obj.hide_render = True

        # Save original per-object material slots so shared-mesh instances override cleanly.
        orig_slots_by_obj = {
            obj.name: [(slot.link, slot.material) for slot in obj.material_slots]
            for obj in subject_objs
        }
        # Ensure every subject object has at least one material slot for OBJECT-linked overrides.
        for obj in subject_objs:
            if len(obj.material_slots) == 0:
                obj.data.materials.append(None)
        subject_names_set = {obj.name for obj in subject_objs}

        # Optional: import baked GLB once into an isolated hidden collection for "baked_color" pass!
        baked_objs: list[bpy.types.Object] = []
        if "baked_color" in passes_to_render and baked_glb_path is not None and baked_glb_path.is_file():
            before_names = set(bpy.data.objects.keys())
            bpy.ops.import_scene.gltf(filepath=str(baked_glb_path))
            for obj in bpy.data.objects:
                if obj.name not in before_names:
                    obj.hide_render = True
                    if obj.type == "MESH":
                        baked_objs.append(obj)

        def _set_only_subjects_visible(*, show_baked: bool = False) -> None:
            for obj in bpy.data.objects:
                if obj.type == "MESH":
                    if show_baked:
                        obj.hide_render = obj not in baked_objs
                    else:
                        obj.hide_render = obj.name not in subject_names_set

        def _apply_override_materials(obj: bpy.types.Object, mats: list[bpy.types.Material]) -> None:
            for idx, slot in enumerate(obj.material_slots):
                slot.link = "OBJECT"
                slot.material = mats[idx] if idx < len(mats) else mats[-1]

        def _restore_subject_materials() -> None:
            for obj in subject_objs:
                saved_slots = orig_slots_by_obj[obj.name]
                for idx, slot in enumerate(obj.material_slots):
                    if idx < len(saved_slots):
                        slink, smat = saved_slots[idx]
                        slot.link = slink
                        if slink == "OBJECT":
                            slot.material = smat
                    else:
                        slot.link = "DATA"

        def _set_cycles_mode(*, diagnostic: bool) -> None:
            scene.render.engine = "CYCLES"
            scene.render.film_transparent = False
            scene.render.image_settings.file_format = "PNG"
            if diagnostic:
                scene.cycles.samples = 1
                scene.cycles.use_denoising = False
                if hasattr(scene.cycles, "pixel_filter_type"):
                    try:
                        scene.cycles.pixel_filter_type = "BOX"
                    except TypeError:
                        pass
                if hasattr(scene.cycles, "filter_width"):
                    scene.cycles.filter_width = 0.01
            else:
                scene.cycles.samples = max(1, samples)
                scene.cycles.use_denoising = denoise
                if hasattr(scene.cycles, "pixel_filter_type"):
                    try:
                        scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
                    except TypeError:
                        pass
                if hasattr(scene.cycles, "filter_width"):
                    scene.cycles.filter_width = 1.5

        def _render_single_camera(
            cam: ReviewCamera,
            *,
            deps: EvidenceDependencies,
            added: bool = False,
        ) -> tuple[ViewEvidence, list[InstanceVisibilityMetrics], dict[str, list[tuple[int, int, int]]]]:
            _apply_camera(cam_obj, cam)
            scene.render.resolution_x = cam.resolution_x
            scene.render.resolution_y = cam.resolution_y
            scene.render.resolution_percentage = 100

            fp = fp_by_cam.get(cam.view_id)
            grazing_spec = LightingSpec(
                rig="GRAZING",
                params={
                    "surface_point": list(fp.target.center_m if fp else camera_lock.reference_center),
                    "surface_normal": list(
                        fp.target.normal if fp else _unit(_sub(cam.location, cam.target))
                    ),
                    "elevation_deg": 14.0,
                    "azimuth_deg": 15.0,
                    "key_energy": 5.5,
                    "fill_energy": 0.15,
                },
            )

            view_dep = _canonical_digest({
                "candidate": deps.candidate_digest,
                "stage": deps.detail_level,
                "poses": deps.poses_digest,
                "materials": deps.materials_digest,
                "uv": deps.uv_digest,
                "bake_maps": deps.bake_maps_digest,
                "camera": cam.digest(),
                "lighting": neutral_light.digest(),
                "render_settings": deps.render_settings_digest,
            })

            pass_artifacts: dict[str, PassArtifact] = {}
            decoded_rgb_cache: dict[str, list[tuple[int, int, int]]] = {}

            # Compute camera-anchored metric depth range for lossless 16-bit depth pass.
            dist_c = cam.distance_to_target()
            depth_near_m = max(cam.clip_start, dist_c - camera_lock.reference_radius_m * 1.4)
            depth_far_m = max(depth_near_m + 0.05, dist_c + camera_lock.reference_radius_m * 1.6)

            for pkind in passes_to_render:
                if pkind == "baked_color" and not baked_objs:
                    continue
                rel = f"originals/{cam.view_id}__{pkind}.png"
                dst = stage_tmp / rel
                temp_lights: list[bpy.types.Object] = []
                temp_depth_mat: bpy.types.Material | None = None
                extra_meta: dict[str, Any] = {}
                bit_depth = 8
                cspace = "sRGB"

                try:
                    if pkind == "color":
                        _set_only_subjects_visible(show_baked=False)
                        _restore_subject_materials()
                        _set_cycles_mode(diagnostic=False)
                        _apply_color_management(scene, cm, raw_data=False)
                        scene.world = studio_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        temp_lights = _create_temp_lights(
                            f"SF_L_{tag}", neutral_light,
                            center=camera_lock.reference_center,
                            radius_m=camera_lock.reference_radius_m,
                            camera=cam,
                        )
                    elif pkind == "grazing_color":
                        _set_only_subjects_visible(show_baked=False)
                        _restore_subject_materials()
                        _set_cycles_mode(diagnostic=False)
                        _apply_color_management(scene, cm, raw_data=False)
                        scene.world = grazing_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        temp_lights = _create_temp_lights(
                            f"SF_LG_{tag}", grazing_spec,
                            center=camera_lock.reference_center,
                            radius_m=camera_lock.reference_radius_m,
                            camera=cam,
                        )
                        extra_meta["grazing_lighting"] = grazing_spec.to_dict()
                    elif pkind == "baked_color":
                        _set_only_subjects_visible(show_baked=True)
                        _set_cycles_mode(diagnostic=False)
                        _apply_color_management(scene, cm, raw_data=False)
                        scene.world = studio_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        temp_lights = _create_temp_lights(
                            f"SF_LB_{tag}", neutral_light,
                            center=camera_lock.reference_center,
                            radius_m=camera_lock.reference_radius_m,
                            camera=cam,
                        )
                        extra_meta["baked_glb"] = str(baked_glb_path)
                    elif pkind == "neutral_geometry":
                        _set_only_subjects_visible(show_baked=False)
                        for obj in subject_objs:
                            _apply_override_materials(obj, [clay_mat])
                        _set_cycles_mode(diagnostic=False)
                        _apply_color_management(scene, cm, raw_data=False)
                        scene.world = studio_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        temp_lights = _create_temp_lights(
                            f"SF_LN_{tag}", neutral_light,
                            center=camera_lock.reference_center,
                            radius_m=camera_lock.reference_radius_m,
                            camera=cam,
                        )
                    elif pkind == "silhouette":
                        _set_only_subjects_visible(show_baked=False)
                        for obj in subject_objs:
                            _apply_override_materials(obj, [sil_mat])
                        _set_cycles_mode(diagnostic=True)
                        _apply_color_management(scene, cm, raw_data=True)
                        scene.world = void_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        cspace = "Raw"
                    elif pkind == "instance_id":
                        _set_only_subjects_visible(show_baked=False)
                        for obj in subject_objs:
                            _apply_override_materials(obj, [inst_id_mats[obj.name]])
                        _set_cycles_mode(diagnostic=True)
                        _apply_color_management(scene, cm, raw_data=True)
                        scene.world = void_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        cspace = "Raw"
                    elif pkind == "material_id":
                        _set_only_subjects_visible(show_baked=False)
                        for obj in subject_objs:
                            _apply_override_materials(
                                obj, [mat_id_mats[mname] for mname in mat_slot_names[obj.name]]
                            )
                        _set_cycles_mode(diagnostic=True)
                        _apply_color_management(scene, cm, raw_data=True)
                        scene.world = void_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        cspace = "Raw"
                    elif pkind == "normal":
                        _set_only_subjects_visible(show_baked=False)
                        for obj in subject_objs:
                            _apply_override_materials(obj, [nrm_mat])
                        _set_cycles_mode(diagnostic=True)
                        _apply_color_management(scene, cm, raw_data=True)
                        scene.world = void_world
                        scene.render.image_settings.color_mode = "RGB"
                        scene.render.image_settings.color_depth = "8"
                        cspace = "Raw"
                        extra_meta["normal_space"] = "world"
                    elif pkind == "depth":
                        _set_only_subjects_visible(show_baked=False)
                        temp_depth_mat = _make_depth_material(
                            f"SF_ReviewDepth_{tag}_{cam.view_id}", depth_near_m, depth_far_m
                        )
                        for obj in subject_objs:
                            _apply_override_materials(obj, [temp_depth_mat])
                        _set_cycles_mode(diagnostic=True)
                        _apply_color_management(scene, cm, raw_data=True)
                        scene.world = white_world
                        scene.render.image_settings.color_mode = "BW"
                        scene.render.image_settings.color_depth = "16"
                        bit_depth = 16
                        cspace = "Non-Color"
                        extra_meta["depth_near_m"] = round(depth_near_m, 6)
                        extra_meta["depth_far_m"] = round(depth_far_m, 6)

                    scene.render.filepath = str(dst)
                    bpy.ops.render.render(write_still=True)
                finally:
                    for lo_obj in temp_lights:
                        ld = lo_obj.data
                        bpy.data.objects.remove(lo_obj, do_unlink=True)
                        if ld is not None and ld.users == 0:
                            bpy.data.lights.remove(ld)
                    if temp_depth_mat is not None:
                        bpy.data.materials.remove(temp_depth_mat, do_unlink=True)

                p_dep = _canonical_digest({"view": view_dep, "pass": pkind})
                pass_artifacts[pkind] = PassArtifact(
                    pass_kind=pkind,
                    path=rel,
                    width=cam.resolution_x,
                    height=cam.resolution_y,
                    bit_depth=bit_depth,
                    color_space=cspace,
                    dependency_digest=p_dep,
                    sha256=_file_sha256(dst),
                    metadata=extra_meta,
                )
                if pkind in ("instance_id", "material_id", "silhouette", "color", "grazing_color"):
                    _, _, px = load_png_rgb(dst)
                    decoded_rgb_cache[pkind] = px

            # Compute visibility / occlusion metrics from instance_id + silhouette masks.
            vis_rows: list[InstanceVisibilityMetrics] = []
            if "instance_id" in decoded_rgb_cache:
                unocc = {iid: _estimate_unoccluded_pixels(surf, cam) for iid, (_, surf) in world_instances.items()}
                vis_rows.extend(
                    analyze_view_masks(
                        cam.view_id,
                        decoded_rgb_cache["instance_id"],
                        cam.resolution_x,
                        cam.resolution_y,
                        inst_palette,
                        instance_to_part,
                        silhouette_rgb=decoded_rgb_cache.get("silhouette"),
                        unoccluded_pixels_by_instance=unocc,
                    )
                )

            scale_ov_rel: str | None = None
            ctx_ov_rel: str | None = None
            if fp is not None:
                cu_base = (
                    pass_artifacts.get("color")
                    or pass_artifacts.get("neutral_geometry")
                    or next(iter(pass_artifacts.values()), None)
                )
                if cu_base is not None:
                    scale_ov_rel = f"overlays/{cam.view_id}__scalebar.png"
                    annotate_closeup_scalebar(stage_tmp / cu_base.path, stage_tmp / scale_ov_rel, fp.scale)
                for cand_pk in ("color", "neutral_geometry"):
                    ctx_src = stage_tmp / f"originals/{fp.context_view_id}__{cand_pk}.png"
                    if ctx_src.is_file():
                        ctx_ov_rel = f"overlays/{cam.view_id}__context_roi.png"
                        annotate_context_roi(ctx_src, stage_tmp / ctx_ov_rel, fp.context_roi_px)
                        break

            view_light = (
                grazing_spec
                if ("grazing_color" in pass_artifacts and "color" not in pass_artifacts)
                else neutral_light
            )
            ve = ViewEvidence(
                view_id=cam.view_id,
                camera=cam,
                lighting=view_light,
                passes=pass_artifacts,
                dependency_digest=view_dep,
                added_by_coverage_planner=added,
                scale=fp.scale if fp is not None else None,
                context_overlay_path=ctx_ov_rel,
                scalebar_overlay_path=scale_ov_rel,
            )
            return ve, vis_rows, decoded_rgb_cache

        initial_cameras = list(std_cameras) + [fp.closeup_camera for fp in focus_pairs]
        deps = compute_dependencies(
            candidate_data=candidate_data,
            detail_level=stage,
            poses_data=poses_data,
            materials_data=materials_data,
            uv_data=uv_data,
            cameras=initial_cameras,
            lighting={c.view_id: neutral_light for c in initial_cameras},
            render_settings=render_settings_meta,
            baked_maps=raw_baked_maps or None,
            baked_glb_path=baked_glb_path,
        )

        views: list[ViewEvidence] = []
        vis_metrics: list[InstanceVisibilityMetrics] = []
        rgb_by_view: dict[str, dict[str, list[tuple[int, int, int]]]] = {}

        for cam in initial_cameras:
            ve, rows, rgb_cache = _render_single_camera(cam, deps=deps, added=False)
            views.append(ve)
            vis_metrics.extend(rows)
            rgb_by_view[cam.view_id] = rgb_cache

        # Adaptive extra-view selection when any instance has insufficient mask coverage!
        added_ids: frozenset[str] = frozenset()
        budget_exhausted = False
        if bool(request.get("adaptive_extra_views", True)) and vis_metrics:
            cov_init = evaluate_coverage(vis_metrics)
            extra_cams, budget_exhausted = plan_adaptive_extra_views(
                cov_init, world_instances, camera_lock, initial_cameras, budget, stage=stage
            )
            if extra_cams:
                added_ids = frozenset(c.view_id for c in extra_cams)
                all_cams = initial_cameras + list(extra_cams)
                deps = compute_dependencies(
                    candidate_data=candidate_data,
                    detail_level=stage,
                    poses_data=poses_data,
                    materials_data=materials_data,
                    uv_data=uv_data,
                    cameras=all_cams,
                    lighting={c.view_id: neutral_light for c in all_cams},
                    render_settings=render_settings_meta,
                    baked_maps=raw_baked_maps or None,
                    baked_glb_path=baked_glb_path,
                )
                for cam in extra_cams:
                    ve, rows, rgb_cache = _render_single_camera(cam, deps=deps, added=True)
                    views.append(ve)
                    vis_metrics.extend(rows)
                    rgb_by_view[cam.view_id] = rgb_cache

        final_coverage = evaluate_coverage(
            vis_metrics, added_view_ids=added_ids, extra_view_budget_exhausted=budget_exhausted
        )

        # Separated Shader Parameter Audit vs Lit Appearance Audit (using real color + material_id mask!).
        user_mat_specs = dict(request.get("material_specs") or {})
        mat_inspections: list[MaterialEvidenceSummary] = []
        for mname in sorted(all_mat_names):
            pid = mat_to_part.get(mname, mname)
            spec = user_mat_specs.get(pid) or user_mat_specs.get(mname) or extracted_mat_specs.get(mname, {})
            baked_chs = sorted(baked_maps_by_part.get(pid, {}).keys())
            sh_audit = audit_shader_parameters(
                mname,
                pid,
                spec,
                material_graph={"present": True} if spec.get("shapeforge_material_graph") else None,
                baked_channels=baked_chs,
            )
            # Pick view with most masked real-color pixels for this material.
            best_lit: LitAppearanceAudit | None = None
            mcode = mat_palette[mname]
            for ve in views:
                cache = rgb_by_view.get(ve.view_id, {})
                if "color" in cache and "material_id" in cache:
                    cand_lit = audit_lit_appearance(
                        mname,
                        ve.view_id,
                        cache["color"],
                        cache["material_id"],
                        mcode,
                        color_pass_kind="color",
                        color_management=cm,
                        declared_base_color_hex=sh_audit.declared_base_color_hex,
                        grazing_color_rgb=cache.get("grazing_color"),
                    )
                    if best_lit is None or cand_lit.masked_pixels > best_lit.masked_pixels:
                        best_lit = cand_lit
            if best_lit is None:
                best_lit = LitAppearanceAudit(
                    material_id=mname,
                    view_id=views[0].view_id if views else "",
                    color_pass_kind="color",
                    masked_pixels=0,
                    neutral_mean_rgb=None,
                    neutral_luminance_mean=None,
                    neutral_luminance_p95=None,
                    clipped_white_fraction=0.0,
                    crushed_black_fraction=0.0,
                    albedo_hue_delta=None,
                    grazing_contrast_p95=None,
                    color_management=cm,
                    status="unverified",
                    violations=(),
                    warnings=("no real-color pass rendered at this stage",),
                )
            mat_inspections.append(
                MaterialEvidenceSummary(
                    material_id=mname,
                    part_id=pid,
                    shader_audit=sh_audit,
                    lit_appearance=best_lit,
                )
            )

        vlm_pkg = package_for_vlm(
            views, stage=stage, profile=vlm_profile, focus_pairs=focus_pairs, coverage_metrics=vis_metrics
        )

        # Build bundle (with optional caller-bound verdict) and write reports into staging.
        provisional_bundle = ReviewBundle(
            bundle_id=bundle_id,
            stage=stage,
            dependencies=deps,
            camera_lock=camera_lock,
            color_management=cm,
            views=tuple(views),
            focus_pairs=focus_pairs,
            instance_palette=inst_palette,
            material_palette=mat_palette,
            visibility_metrics=tuple(vis_metrics),
            coverage=final_coverage,
            material_inspections=tuple(mat_inspections),
            vlm_package=vlm_pkg,
            part_reports={},
            baked_maps=baked_maps_rel,
        )
        verdicts: tuple[ReviewVerdict, ...] = ()
        if isinstance(request.get("verdict"), Mapping):
            vd = request["verdict"]
            verdicts = (
                provisional_bundle.issue_verdict(
                    str(vd.get("verdict_id") or f"verdict_{bundle_id}"),
                    vd.get("status", "unverified"),
                    part_ids=tuple(str(p) for p in (vd.get("part_ids") or ())),
                    reasons=tuple(str(r) for r in (vd.get("reasons") or ())),
                ),
            )

        part_reports = build_part_reports(
            part_to_instances=part_to_instances,
            views=views,
            focus_pairs=focus_pairs,
            visibility_metrics=vis_metrics,
            coverage=final_coverage,
            material_inspections=mat_inspections,
            baked_maps_by_part=baked_maps_by_part_rel,
            verdicts=verdicts,
        )
        final_bundle = ReviewBundle(
            bundle_id=bundle_id,
            stage=stage,
            dependencies=deps,
            camera_lock=camera_lock,
            color_management=cm,
            views=tuple(views),
            focus_pairs=focus_pairs,
            instance_palette=inst_palette,
            material_palette=mat_palette,
            visibility_metrics=tuple(vis_metrics),
            coverage=final_coverage,
            material_inspections=tuple(mat_inspections),
            vlm_package=vlm_pkg,
            part_reports=part_reports,
            baked_maps=baked_maps_rel,
            verdicts=verdicts,
        )
        write_review_bundle(final_bundle, stage_tmp)

        # Atomic publication of staging contents into output_dir.
        for sub in ("originals", "overlays", "maps", "part_reports"):
            src_sub = stage_tmp / sub
            if src_sub.is_dir():
                dst_sub = output_dir / sub
                dst_sub.mkdir(parents=True, exist_ok=True)
                for item in src_sub.iterdir():
                    os.replace(item, dst_sub / item.name)
        for fname in ("review_bundle.json", "review_report.html"):
            src_f = stage_tmp / fname
            if src_f.is_file():
                os.replace(src_f, output_dir / fname)

        return final_bundle.to_dict()
    finally:
        if stage_tmp.exists():
            shutil.rmtree(stage_tmp, ignore_errors=True)
        _restore_scene_state(saved_state)

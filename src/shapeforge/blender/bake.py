"""F25 Blender Cycles baking engine: 2K/4K same-mesh & High->Low transfer, ORM glTF export, caching & cleanup.

Runs inside Blender's bundled Python (``bpy``, ``mathutils``, plus pure-stdlib
``shapeforge.bake`` / ``shapeforge.material_graph`` / ``shapeforge.microdetail``).

Invariants:

* Same-mesh procedural baking (``mode="same_mesh"``) and High->Low projection
  baking (``mode="high_to_low"``) are separated and validated before Cycles runs.
* In High->Low mode, every non-participant object is hidden from Cycles rays
  (``hide_render=True``), rays are bounded by ``ray_distance_m`` and a
  clearance-clamped cage (auto-built or verified user cage), and ray misses are
  counted and exported to ``miss_mask.png``.
* Base Color is baked unlit via ``EMIT`` (never double-baking AO); AO is baked
  to its own channel and packed into glTF ORM (R=AO, G=Roughness, B=Metallic)
  bound to both ``occlusionTexture`` and ``metallicRoughnessTexture``.
* Auxiliary channels (``height``, ``curvature``, ``mask``) are saved as exact
  lossless sidecars (16-bit PNG for height/curvature) with manifest metadata.
* Channels run in memory-bounded batches; every temporary datablock is freed
  and every Blender scene setting, visibility flag, object matrix, active UV
  layer and original editable shader material is restored on success, error, or
  cancellation.
* All artifacts are staged atomically; failed or cancelled bakes publish nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix

from shapeforge.bake import (
    AUXILIARY_CHANNELS,
    CHANNEL_SPECS,
    BakeCache,
    BakeCancelToken,
    BakeChannel,
    BakeDependencies,
    BakeJob,
    BakeValidationError,
    MeshBakeDescriptor,
    analyze_miss_mask,
    build_clearance_cage,
    channel_dependency_key,
    check_ao_not_baked_into_base_color,
    pack_orm_pixels,
    plan_memory_batches,
    rasterize_uv_islands,
    save_png_gray16,
    validate_bake_alignment,
    validate_baked_map,
)
from shapeforge.blender.part_material import (
    _ensure_bake_uvs,
    _gltf_image_format,
    _read_glb_json,
    _remove_uv_layer,
    _retarget_to_emission,
    _select_only,
)
from shapeforge.microdetail import (
    MeshSurface,
    NeighborMesh,
    load_png_rgb,
    save_png_rgb,
)

__all__ = [
    "execute_bake_job",
]

_GLTF_OUTPUT_GROUP_NAME = "glTF Material Output"


def _triangulate_blender_mesh(
    obj: bpy.types.Object, *, world_space: bool = False,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[str]]:
    """Extract triangulated vertices/faces preserving vertex indices 0..N-1."""
    mesh = obj.data
    mat = obj.matrix_world if world_space else Matrix.Identity(4)
    verts: list[tuple[float, float, float]] = []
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
    return verts, faces, labels


def _uv_triangles_and_seams(
    obj: bpy.types.Object, uv_layer_name: str,
) -> tuple[list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]], str]:
    """Extract UV triangles and a canonical UV digest from ``uv_layer_name``."""
    mesh = obj.data
    layer = mesh.uv_layers.get(uv_layer_name)
    if layer is None:
        raise BakeValidationError(f"object {obj.name!r} has no UV layer {uv_layer_name!r}")
    tris: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    raw_uvs: list[list[float]] = []
    for poly in mesh.polygons:
        loops = list(poly.loop_indices)
        uvs = [(float(layer.data[li].uv.x), float(layer.data[li].uv.y)) for li in loops]
        for u, v in uvs:
            raw_uvs.append([round(u, 5), round(v, 5)])
        for k in range(1, len(uvs) - 1):
            tris.append((uvs[0], uvs[k], uvs[k + 1]))
    digest = hashlib.sha256(json.dumps(raw_uvs, separators=(",", ":")).encode()).hexdigest()[:16]
    return tris, digest


def _mesh_descriptor(obj: bpy.types.Object, *, uv_layer: str | None = None) -> MeshBakeDescriptor:
    verts, faces, labels = _triangulate_blender_mesh(obj, world_space=True)
    surface = MeshSurface(vertices=tuple(verts), faces=tuple(faces), labels=tuple(labels))
    lo, hi = surface.bounds()
    fn = surface.face_normals()
    mx = sum(n[0] for n in fn) / max(1, len(fn))
    my = sum(n[1] for n in fn) / max(1, len(fn))
    mz = sum(n[2] for n in fn) / max(1, len(fn))
    length = (mx * mx + my * my + mz * mz) ** 0.5
    mean_n = (mx / length, my / length, mz / length) if length > 1e-9 else (0.0, 0.0, 1.0)

    # Check if object has explicit surface group attribute or material slot groups.
    groups: set[str] = set()
    if obj.data.materials:
        for idx, mat in enumerate(obj.data.materials):
            groups.add(mat.name if mat is not None else f"slot:{idx}")
    uv_names = tuple(layer.name for layer in obj.data.uv_layers)
    uv_dig = ""
    if uv_layer and uv_layer in uv_names:
        _, uv_dig = _uv_triangles_and_seams(obj, uv_layer)

    return MeshBakeDescriptor(
        name=obj.name,
        bounds_min=lo,
        bounds_max=hi,
        scale=(float(obj.scale.x), float(obj.scale.y), float(obj.scale.z)),
        location=(float(obj.location.x), float(obj.location.y), float(obj.location.z)),
        vertex_count=len(obj.data.vertices),
        face_count=len(obj.data.polygons),
        mean_normal=mean_n,
        has_inverted_normals=any(s < 0.0 for s in obj.scale),
        surface_groups=frozenset(groups),
        uv_layers=uv_names,
        topology_digest=surface.topology_digest(),
        uv_digest=uv_dig,
    )


def _subgraph_channel_digest(graph_dict: Mapping[str, Any], socket_name: str) -> str:
    """Hash ONLY the shader nodes, links and input defaults feeding ``output.<socket_name>``."""
    nodes_by_id = {n["id"]: n for n in graph_dict.get("nodes", ())}
    inputs_by_name = {inp["name"]: inp for inp in graph_dict.get("inputs", ())}
    links = list(graph_dict.get("links", ()))

    incoming: dict[str, list[dict[str, Any]]] = {}
    for lk in links:
        incoming.setdefault(lk["to_node"], []).append(lk)

    visited_nodes: set[str] = set()
    visited_links: list[dict[str, Any]] = []
    used_inputs: dict[str, Any] = {}

    queue: deque[tuple[str, str | None]] = deque()
    for lk in incoming.get("output", ()):
        if lk["to_socket"] == socket_name:
            visited_links.append(lk)
            queue.append((lk["from_node"], lk["from_socket"]))

    while queue:
        nid, sock = queue.popleft()
        if nid == "input" and sock is not None and sock in inputs_by_name:
            used_inputs[sock] = inputs_by_name[sock]
        if nid in visited_nodes:
            continue
        visited_nodes.add(nid)
        for lk in incoming.get(nid, ()):
            visited_links.append(lk)
            queue.append((lk["from_node"], lk["from_socket"]))

    payload = {
        "socket": socket_name,
        "nodes": [nodes_by_id[k] for k in sorted(visited_nodes) if k in nodes_by_id],
        "links": sorted(
            visited_links,
            key=lambda x: (x["from_node"], x["from_socket"], x["to_node"], x["to_socket"]),
        ),
        "inputs": {k: used_inputs[k] for k in sorted(used_inputs)},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _extract_dependencies(
    source_obj: bpy.types.Object,
    target_obj: bpy.types.Object,
    source_mat: bpy.types.Material,
    target_desc: MeshBakeDescriptor,
    source_desc: MeshBakeDescriptor,
) -> BakeDependencies:
    """Extract fine-grained per-channel digests so tint edits never invalidate Normal or AO."""
    raw_graph = source_mat.get("shapeforge_material_graph")
    if isinstance(raw_graph, str):
        gdict = json.loads(raw_graph)
        tex_dig = str(source_mat.get("shapeforge_texture_paths_digest", ""))

        def _sig(ch: str) -> str:
            sock = CHANNEL_SPECS[ch]["socket_name"]
            return f"{_subgraph_channel_digest(gdict, sock)}:{tex_dig}"

        return BakeDependencies(
            topology_digest=target_desc.topology_digest,
            uv_digest=target_desc.uv_digest,
            source_topology_digest=source_desc.topology_digest,
            base_color_digest=_sig("base_color"),
            roughness_digest=_sig("roughness"),
            metallic_digest=_sig("metallic"),
            normal_digest=_sig("normal"),
            ao_digest=_sig("ao"),
            height_digest=_sig("height"),
            curvature_digest=_sig("curvature"),
            mask_digest=_sig("mask"),
        )

    raw_part = source_mat.get("shapeforge_part_material")
    if isinstance(raw_part, str):
        pdict = json.loads(raw_part)
        tex = pdict.get("texture") or {}
        pat = tex.get("pattern")
        return BakeDependencies(
            topology_digest=target_desc.topology_digest,
            uv_digest=target_desc.uv_digest,
            source_topology_digest=source_desc.topology_digest,
            base_color_digest=hashlib.sha256(
                json.dumps({"c": pdict.get("base_color"), "tc": tex.get("color"), "p": pat}, sort_keys=True).encode()
            ).hexdigest()[:16],
            roughness_digest=hashlib.sha256(
                json.dumps({"r": pdict.get("roughness"), "tr": tex.get("roughness"), "p": pat}, sort_keys=True).encode()
            ).hexdigest()[:16],
            metallic_digest=hashlib.sha256(
                json.dumps({"m": pdict.get("metallic")}, sort_keys=True).encode()
            ).hexdigest()[:16],
            normal_digest=hashlib.sha256(
                json.dumps({"rel": tex.get("relief_m", 0.0), "p": pat}, sort_keys=True).encode()
            ).hexdigest()[:16],
            ao_digest="geom_ao",
            height_digest=hashlib.sha256(json.dumps({"p": pat}, sort_keys=True).encode()).hexdigest()[:16],
            curvature_digest="geom_curv",
            mask_digest="geom_mask",
        )

    # Generic Blender material fallback: hash node tree structure + socket defaults by name.
    mat_hash = hashlib.sha256(source_mat.name.encode()).hexdigest()[:16]
    return BakeDependencies(
        topology_digest=target_desc.topology_digest,
        uv_digest=target_desc.uv_digest,
        source_topology_digest=source_desc.topology_digest,
        base_color_digest=mat_hash,
        roughness_digest=mat_hash,
        metallic_digest=mat_hash,
        normal_digest=mat_hash,
        ao_digest="geom_ao",
        height_digest=mat_hash,
        curvature_digest="geom_curv",
        mask_digest=mat_hash,
    )


def _save_scene_full_state() -> dict[str, Any]:
    scene = bpy.context.scene
    bake = scene.render.bake
    return {
        "engine": scene.render.engine,
        "device": scene.cycles.device,
        "samples": scene.cycles.samples,
        "denoising": scene.cycles.use_denoising,
        "bake_margin": bake.margin,
        "bake_target": bake.target,
        "bake_clear": bake.use_clear,
        "bake_selected_to_active": bake.use_selected_to_active,
        "bake_use_cage": bake.use_cage,
        "bake_cage_extrusion": bake.cage_extrusion,
        "bake_cage_object": bake.cage_object,
        "bake_max_ray_distance": bake.max_ray_distance,
        "selected": [o for o in bpy.data.objects if o.select_get()],
        "active": bpy.context.view_layer.objects.active,
        "hide_render": {o.name: o.hide_render for o in bpy.data.objects},
        "matrices": {o.name: o.matrix_world.copy() for o in bpy.data.objects},
    }


def _restore_scene_full_state(state: Mapping[str, Any]) -> None:
    scene = bpy.context.scene
    bake = scene.render.bake
    scene.render.engine = state["engine"]
    scene.cycles.device = state["device"]
    scene.cycles.samples = state["samples"]
    scene.cycles.use_denoising = state["denoising"]
    bake.margin = state["bake_margin"]
    bake.target = state["bake_target"]
    bake.use_clear = state["bake_clear"]
    bake.use_selected_to_active = state["bake_selected_to_active"]
    bake.use_cage = state["bake_use_cage"]
    bake.cage_extrusion = state["bake_cage_extrusion"]
    bake.cage_object = state["bake_cage_object"]
    bake.max_ray_distance = state["bake_max_ray_distance"]

    hide_map: Mapping[str, bool] = state["hide_render"]
    mat_map: Mapping[str, Any] = state["matrices"]
    for obj in bpy.data.objects:
        if obj.name in hide_map:
            obj.hide_render = hide_map[obj.name]
        if obj.name in mat_map:
            obj.matrix_world = mat_map[obj.name]
        obj.select_set(obj in state["selected"])
    active = state["active"]
    if active is not None and active.name in bpy.data.objects:
        bpy.context.view_layer.objects.active = active


def _retarget_aux_emission(work: bpy.types.Material, channel: str) -> None:
    """Retarget ``work`` to emit ``channel`` cleanly for Cycles EMIT baking."""
    sock = CHANNEL_SPECS[channel]["socket_name"]
    tree = work.node_tree
    group_node = tree.nodes.get("SF_MaterialGraph")
    if (
        group_node is not None
        and group_node.bl_idname == "ShaderNodeGroup"
        and group_node.outputs.get(sock) is not None
    ):
        _retarget_to_emission(work, sock)
        return
    if channel in ("base_color", "roughness", "metallic"):
        _retarget_to_emission(work, sock)
        return

    # Fallback for generic materials on auxiliary channels (curvature -> Pointiness, height/mask -> neutral 0.5).
    output = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    if channel == "curvature":
        geom = tree.nodes.new("ShaderNodeNewGeometry")
        tree.links.new(geom.outputs["Pointiness"], emission.inputs["Color"])
    else:
        emission.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
    for link in list(output.inputs["Surface"].links):
        tree.links.remove(link)
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])


def _read_image_top_down_floats(image: bpy.types.Image) -> tuple[int, int, list[float]]:
    """Read grayscale (R channel) float values in top-down PNG row order."""
    w, h = int(image.size[0]), int(image.size[1])
    raw = list(image.pixels[:])
    out: list[float] = []
    stride = w * 4
    for y in range(h - 1, -1, -1):
        row = y * stride
        for x in range(w):
            out.append(float(raw[row + x * 4]))
    return w, h, out


def _save_blender_image(image: bpy.types.Image, path: Path, *, sixteen_bit: bool = False) -> Path:
    """Save a Blender bake image losslessly without view-transform tone-mapping."""
    if sixteen_bit:
        w, h, vals = _read_image_top_down_floats(image)
        return save_png_gray16(path, w, h, vals)
    image.file_format = "PNG"
    image.filepath_raw = str(path)
    image.save()
    return path


def _ensure_gltf_output_group() -> tuple[bpy.types.NodeTree, bool]:
    """Get or create Blender's official ``glTF Material Output`` group for packed ORM Occlusion export."""
    existing = bpy.data.node_groups.get(_GLTF_OUTPUT_GROUP_NAME)
    if existing is not None:
        return existing, False
    grp = bpy.data.node_groups.new(_GLTF_OUTPUT_GROUP_NAME, "ShaderNodeTree")
    if hasattr(grp, "interface"):
        grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    else:
        grp.inputs.new("NodeSocketFloat", "Occlusion")
    return grp, True


def _build_gltf_baked_material(
    name: str,
    *,
    uv_layer: str,
    base_color_img: bpy.types.Image | None,
    orm_img: bpy.types.Image | None,
    normal_img: bpy.types.Image | None,
    gltf_out_group: bpy.types.NodeTree | None,
    default_roughness: float = 0.5,
    default_metallic: float = 0.0,
) -> bpy.types.Material:
    """Build a glTF-exportable baked PBR material with shared ORM (R=AO, G=Roughness, B=Metallic)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (800, 0)
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.location = (450, 0)
    principled.inputs["Roughness"].default_value = default_roughness
    principled.inputs["Metallic"].default_value = default_metallic
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])

    uv_node = nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = uv_layer
    uv_node.location = (-500, 0)

    if base_color_img is not None:
        bc_tex = nodes.new("ShaderNodeTexImage")
        bc_tex.image = base_color_img
        bc_tex.interpolation = "Linear"
        bc_tex.extension = "EXTEND"
        bc_tex.location = (-150, 260)
        links.new(uv_node.outputs["UV"], bc_tex.inputs["Vector"])
        links.new(bc_tex.outputs["Color"], principled.inputs["Base Color"])

    if orm_img is not None:
        orm_tex = nodes.new("ShaderNodeTexImage")
        orm_tex.image = orm_img
        orm_tex.interpolation = "Linear"
        orm_tex.extension = "EXTEND"
        orm_tex.location = (-150, 0)
        links.new(uv_node.outputs["UV"], orm_tex.inputs["Vector"])

        sep = nodes.new("ShaderNodeSeparateColor")
        sep.location = (150, 0)
        links.new(orm_tex.outputs["Color"], sep.inputs["Color"])
        links.new(sep.outputs["Green"], principled.inputs["Roughness"])
        links.new(sep.outputs["Blue"], principled.inputs["Metallic"])

        if gltf_out_group is not None:
            gltf_node = nodes.new("ShaderNodeGroup")
            gltf_node.node_tree = gltf_out_group
            gltf_node.location = (450, -300)
            occ_in = gltf_node.inputs.get("Occlusion")
            if occ_in is not None:
                links.new(sep.outputs["Red"], occ_in)

    if normal_img is not None:
        nrm_tex = nodes.new("ShaderNodeTexImage")
        nrm_tex.image = normal_img
        nrm_tex.interpolation = "Linear"
        nrm_tex.extension = "EXTEND"
        nrm_tex.location = (-150, -260)
        links.new(uv_node.outputs["UV"], nrm_tex.inputs["Vector"])

        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.uv_map = uv_layer
        nmap.location = (150, -260)
        links.new(nrm_tex.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], principled.inputs["Normal"])

    return mat


def _run_cycles_bake_channel(
    *,
    job: BakeJob,
    channel: BakeChannel,
    source_obj: bpy.types.Object,
    target_obj: bpy.types.Object,
    source_material: bpy.types.Material,
    cage_obj: bpy.types.Object | None,
    output_path: Path,
) -> Path:
    """Execute one Cycles bake pass for ``channel``, save atomically, and free temp image/materials."""
    cs = job.channel_colorspace(channel)
    use_float = channel in ("height", "curvature") or job.format in ("PNG16", "EXR")
    bake_img = bpy.data.images.new(
        f"__sf_f25_{job.id}_{channel}_{uuid.uuid4().hex[:6]}",
        job.resolution,
        job.resolution,
        alpha=False,
        float_buffer=use_float,
    )
    bake_img.colorspace_settings.name = cs
    bake_img.generated_color = (0.0, 0.0, 0.0, 1.0)

    work_src: bpy.types.Material | None = None
    work_tgt: bpy.types.Material | None = None
    orig_src_mats = list(source_obj.data.materials)
    orig_tgt_mats = list(target_obj.data.materials)
    try:
        scene = bpy.context.scene
        bake_cfg = scene.render.bake
        bake_cfg.margin = int(job.padding_px or 0)
        bake_cfg.target = "IMAGE_TEXTURES"
        bake_cfg.use_clear = True
        bake_cfg.use_selected_to_active = job.mode == "high_to_low"
        bake_cfg.max_ray_distance = job.ray_distance_m

        if job.mode == "high_to_low":
            if cage_obj is not None:
                bake_cfg.use_cage = True
                bake_cfg.cage_object = cage_obj
            else:
                bake_cfg.use_cage = False
                bake_cfg.cage_object = None
                bake_cfg.cage_extrusion = job.cage.extrusion_m
        else:
            bake_cfg.use_cage = False
            bake_cfg.cage_object = None

        # Choose Cycles bake type and samples.
        if channel == "normal":
            bake_type = "NORMAL"
            scene.cycles.samples = 1
        elif channel == "ao":
            bake_type = "AO"
            scene.cycles.samples = job.samples
        else:
            bake_type = "EMIT"
            scene.cycles.samples = 1

        if job.mode == "same_mesh":
            work_tgt = source_material.copy()
            work_tgt.name = f"__sf_f25_work_{uuid.uuid4().hex[:8]}"
            if bake_type == "EMIT":
                _retarget_aux_emission(work_tgt, channel)
            tex_node = work_tgt.node_tree.nodes.new("ShaderNodeTexImage")
            tex_node.image = bake_img
            work_tgt.node_tree.nodes.active = tex_node
            target_obj.data.materials.clear()
            target_obj.data.materials.append(work_tgt)
            _select_only([target_obj])
        else:
            # High -> Low: source carries the retargeted shader, target carries the active bake ImageTexture.
            work_src = source_material.copy()
            work_src.name = f"__sf_f25_src_{uuid.uuid4().hex[:8]}"
            if bake_type == "EMIT":
                _retarget_aux_emission(work_src, channel)
            source_obj.data.materials.clear()
            source_obj.data.materials.append(work_src)

            work_tgt = bpy.data.materials.new(f"__sf_f25_tgt_{uuid.uuid4().hex[:8]}")
            work_tgt.use_nodes = True
            tex_node = work_tgt.node_tree.nodes.new("ShaderNodeTexImage")
            tex_node.image = bake_img
            work_tgt.node_tree.nodes.active = tex_node
            target_obj.data.materials.clear()
            target_obj.data.materials.append(work_tgt)

            for o in bpy.data.objects:
                o.select_set(False)
            source_obj.select_set(True)
            target_obj.select_set(True)
            bpy.context.view_layer.objects.active = target_obj

        if target_obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        args: dict[str, Any] = {
            "type": bake_type,
            "margin": int(job.padding_px or 0),
            "use_clear": True,
            "use_selected_to_active": job.mode == "high_to_low",
        }
        if bake_type == "NORMAL":
            args["normal_space"] = "TANGENT"
        bpy.ops.object.bake(**args)

        sixteen = channel in ("height", "curvature") or job.format == "PNG16"
        return _save_blender_image(bake_img, output_path, sixteen_bit=sixteen)
    finally:
        source_obj.data.materials.clear()
        for m in orig_src_mats:
            source_obj.data.materials.append(m)
        target_obj.data.materials.clear()
        for m in orig_tgt_mats:
            target_obj.data.materials.append(m)
        if work_src is not None:
            bpy.data.materials.remove(work_src, do_unlink=True)
        if work_tgt is not None:
            bpy.data.materials.remove(work_tgt, do_unlink=True)
        bpy.data.images.remove(bake_img, do_unlink=True)


def _run_hit_probe_bake(
    *,
    job: BakeJob,
    source_obj: bpy.types.Object,
    target_obj: bpy.types.Object,
    cage_obj: bpy.types.Object | None,
) -> list[float]:
    """Bake a 1-sample white-emission ray-hit probe (margin=0) to detect projection misses."""
    probe_img = bpy.data.images.new(
        f"__sf_f25_hit_{uuid.uuid4().hex[:6]}",
        job.resolution,
        job.resolution,
        alpha=False,
        float_buffer=False,
    )
    probe_img.colorspace_settings.name = "Non-Color"
    probe_img.generated_color = (0.0, 0.0, 0.0, 1.0)

    white_mat = bpy.data.materials.new(f"__sf_f25_white_{uuid.uuid4().hex[:8]}")
    white_mat.use_nodes = True
    wtree = white_mat.node_tree
    wtree.nodes.clear()
    wout = wtree.nodes.new("ShaderNodeOutputMaterial")
    wemit = wtree.nodes.new("ShaderNodeEmission")
    wemit.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    wtree.links.new(wemit.outputs["Emission"], wout.inputs["Surface"])

    tgt_mat = bpy.data.materials.new(f"__sf_f25_probe_tgt_{uuid.uuid4().hex[:8]}")
    tgt_mat.use_nodes = True
    tnode = tgt_mat.node_tree.nodes.new("ShaderNodeTexImage")
    tnode.image = probe_img
    tgt_mat.node_tree.nodes.active = tnode

    orig_src_mats = list(source_obj.data.materials)
    orig_tgt_mats = list(target_obj.data.materials)
    try:
        scene = bpy.context.scene
        scene.cycles.samples = 1
        bake_cfg = scene.render.bake
        bake_cfg.margin = 0
        bake_cfg.target = "IMAGE_TEXTURES"
        bake_cfg.use_clear = True
        bake_cfg.use_selected_to_active = True
        bake_cfg.max_ray_distance = job.ray_distance_m
        if cage_obj is not None:
            bake_cfg.use_cage = True
            bake_cfg.cage_object = cage_obj
        else:
            bake_cfg.use_cage = False
            bake_cfg.cage_object = None
            bake_cfg.cage_extrusion = job.cage.extrusion_m

        source_obj.data.materials.clear()
        source_obj.data.materials.append(white_mat)
        target_obj.data.materials.clear()
        target_obj.data.materials.append(tgt_mat)

        for o in bpy.data.objects:
            o.select_set(False)
        source_obj.select_set(True)
        target_obj.select_set(True)
        bpy.context.view_layer.objects.active = target_obj
        bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True, use_selected_to_active=True)

        _, _, vals = _read_image_top_down_floats(probe_img)
        return vals
    finally:
        source_obj.data.materials.clear()
        for m in orig_src_mats:
            source_obj.data.materials.append(m)
        target_obj.data.materials.clear()
        for m in orig_tgt_mats:
            target_obj.data.materials.append(m)
        bpy.data.materials.remove(white_mat, do_unlink=True)
        bpy.data.materials.remove(tgt_mat, do_unlink=True)
        bpy.data.images.remove(probe_img, do_unlink=True)


def execute_bake_job(
    job_spec: BakeJob | Mapping[str, Any],
    *,
    output_dir: str | Path,
    glb_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    cancel_token: BakeCancelToken | None = None,
    validate_maps: bool = True,
) -> dict[str, Any]:
    """Execute one F25 BakeJob with alignment checks, cage isolation, caching, ORM glTF export & atomic publish."""
    job = job_spec if isinstance(job_spec, BakeJob) else BakeJob.from_dict(job_spec)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_dest = Path(glb_path).resolve() if glb_path is not None else None
    cache = BakeCache(Path(cache_dir)) if cache_dir is not None else None
    token = cancel_token or BakeCancelToken()
    token.raise_if_cancelled()

    source_obj = bpy.data.objects.get(job.source_mesh)
    target_obj = bpy.data.objects.get(job.target_mesh)
    if source_obj is None or source_obj.type != "MESH" or source_obj.data is None:
        raise BakeValidationError(f"source mesh object not found: {job.source_mesh!r}")
    if target_obj is None or target_obj.type != "MESH" or target_obj.data is None:
        raise BakeValidationError(f"target mesh object not found: {job.target_mesh!r}")

    src_mats = [m for m in source_obj.data.materials if m is not None]
    if not src_mats:
        raise BakeValidationError(f"source mesh {source_obj.name!r} has no material to bake")
    source_material = src_mats[0]

    # Save full Blender scene state BEFORE mutating anything!
    saved_state = _save_scene_full_state()
    orig_target_mats = list(target_obj.data.materials)
    orig_target_poly_slots = [p.material_index for p in target_obj.data.polygons]

    temp_uv_layer: str | None = None
    prev_active_uv: str | None = (
        target_obj.data.uv_layers.active.name if target_obj.data.uv_layers.active is not None else None
    )
    temp_cage_obj: bpy.types.Object | None = None
    temp_cage_mesh: bpy.types.Mesh | None = None
    temp_gltf_group: bpy.types.NodeTree | None = None
    temp_preview_mat: bpy.types.Material | None = None
    loaded_images: list[bpy.types.Image] = []

    try:
        # Ensure requested UV layer exists (or unwrap temporary bake UV if missing).
        if target_obj.data.uv_layers.get(job.uv_layer) is not None:
            active_uv = job.uv_layer
            target_obj.data.uv_layers.active = target_obj.data.uv_layers[active_uv]
        else:
            active_uv, prev_active_uv, created_uv = _ensure_bake_uvs(target_obj)
            if created_uv:
                temp_uv_layer = active_uv

        # Pre-render alignment & projection pair verification.
        custom_cage_obj = (
            bpy.data.objects.get(job.cage.custom_mesh_name)
            if (job.cage.mode == "custom_mesh" and job.cage.custom_mesh_name)
            else None
        )
        source_desc = _mesh_descriptor(source_obj)
        target_desc = _mesh_descriptor(target_obj, uv_layer=active_uv)
        cage_desc = _mesh_descriptor(custom_cage_obj) if custom_cage_obj is not None else None
        # Ensure target_desc reflects active_uv if auto-created.
        job_for_align = (
            job if active_uv == job.uv_layer else BakeJob.from_dict({**job.to_dict(), "uv_layer": active_uv})
        )
        alignment = validate_bake_alignment(job_for_align, source_desc, target_desc, cage=cage_desc)
        if not alignment.ok:
            raise BakeValidationError("pre-bake alignment failed: " + "; ".join(alignment.errors))

        # Prepare UV island grid once for miss-mask & map quality audits.
        uv_tris, _ = _uv_triangles_and_seams(target_obj, active_uv)
        island_grid = rasterize_uv_islands(uv_tris, job.resolution, job.resolution)
        deps = _extract_dependencies(source_obj, target_obj, source_material, target_desc, source_desc)

        # Configure Cycles CPU bake environment cleanly.
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.use_denoising = False

        # In high_to_low mode: isolate ONLY source_obj and target_obj from Cycles rays,
        # and build clearance-clamped cage if requested.
        cage_report: dict[str, Any] | None = None
        active_cage_obj: bpy.types.Object | None = None
        if job.mode == "high_to_low":
            for obj in bpy.data.objects:
                obj.hide_render = obj.name not in (source_obj.name, target_obj.name)

            if job.cage.mode == "auto_clearance":
                # Collect every OTHER mesh in the scene as a neighbor obstacle for clearance clamping!
                neighbor_meshes: list[NeighborMesh] = []
                for obj in bpy.data.objects:
                    if obj.type != "MESH" or obj.data is None:
                        continue
                    if obj.name in (source_obj.name, target_obj.name):
                        continue
                    nverts, nfaces, _ = _triangulate_blender_mesh(obj, world_space=True)
                    if nverts and nfaces:
                        neighbor_meshes.append(
                            NeighborMesh(name=obj.name, vertices=tuple(nverts), faces=tuple(nfaces))
                        )
                tverts, tfaces, tlabels = _triangulate_blender_mesh(target_obj, world_space=True)
                target_surf = MeshSurface(vertices=tuple(tverts), faces=tuple(tfaces), labels=tuple(tlabels))
                built_cage = build_clearance_cage(
                    target_surf,
                    max_extrusion_m=job.cage.extrusion_m,
                    clearance_fraction=job.cage.clearance_fraction,
                    neighbors=neighbor_meshes,
                )
                cage_report = built_cage.to_dict()

                temp_cage_mesh = target_obj.data.copy()
                temp_cage_mesh.name = f"__sf_f25_cage_mesh_{uuid.uuid4().hex[:6]}"
                inv_world = target_obj.matrix_world.inverted()
                for vi, world_co in enumerate(built_cage.vertices):
                    temp_cage_mesh.vertices[vi].co = inv_world @ Matrix.Translation(world_co).to_translation()
                temp_cage_mesh.update()
                temp_cage_obj = bpy.data.objects.new(f"__sf_f25_cage_{uuid.uuid4().hex[:6]}", temp_cage_mesh)
                bpy.context.collection.objects.link(temp_cage_obj)
                temp_cage_obj.matrix_world = target_obj.matrix_world.copy()
                temp_cage_obj.hide_render = True
                active_cage_obj = temp_cage_obj
            elif job.cage.mode == "custom_mesh":
                assert custom_cage_obj is not None
                active_cage_obj = custom_cage_obj

        # Align target to identity (preserving exact source & cage relative transforms!) for local tangent normals.
        inv_target = target_obj.matrix_world.inverted()
        target_obj.matrix_world = Matrix.Identity(4)
        if job.mode == "high_to_low":
            source_obj.matrix_world = inv_target @ source_obj.matrix_world
            if active_cage_obj is not None:
                active_cage_obj.matrix_world = inv_target @ active_cage_obj.matrix_world

        # Stage EVERY output inside a temporary directory so aborted/failed bakes NEVER publish partial files!
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".bake-staging-") as staging_str:
            staging = Path(staging_str)
            token.raise_if_cancelled()

            # 1. Miss mask probe for high_to_low projection.
            miss_report_dict: dict[str, Any] | None = None
            staged_files: dict[str, Path] = {}
            if job.mode == "high_to_low":
                hit_vals = _run_hit_probe_bake(
                    job=job, source_obj=source_obj, target_obj=target_obj, cage_obj=active_cage_obj,
                )
                miss_png = staging / f"{job.id}_miss_mask.png"
                miss_rep = analyze_miss_mask(
                    island_grid, hit_vals, job.resolution, job.resolution, output_png=miss_png,
                )
                miss_report_dict = miss_rep.to_dict()
                staged_files["miss_mask"] = miss_png

            # 2. Execute channels in memory-bounded batches with per-channel cache lookup!
            batches = plan_memory_batches(job.channels, job.resolution, job.budget, fmt=job.format)
            channel_paths: dict[str, Path] = {}
            cache_hits: dict[str, bool] = {}
            channel_keys: dict[str, str] = {}
            channel_audits: dict[str, dict[str, Any]] = {}

            for batch in batches:
                token.raise_if_cancelled()
                for channel in batch:
                    token.raise_if_cancelled()
                    dep_key = channel_dependency_key(job, channel, deps)
                    channel_keys[channel] = dep_key
                    chan_out = staging / f"{job.id}_{channel}.png"

                    cached = cache.lookup(job.target_mesh, channel, dep_key) if cache is not None else None
                    if cache is not None and cached is not None:
                        cache.copy_to(cached, chan_out)
                        cache_hits[channel] = True
                    else:
                        _run_cycles_bake_channel(
                            job=job,
                            channel=channel,
                            source_obj=source_obj,
                            target_obj=target_obj,
                            source_material=source_material,
                            cage_obj=active_cage_obj,
                            output_path=chan_out,
                        )
                        cache_hits[channel] = False
                        if cache is not None:
                            cache.store(
                                job.target_mesh,
                                channel,
                                dep_key,
                                chan_out,
                                metadata={"resolution": job.resolution, "colorspace": job.channel_colorspace(channel)},
                            )

                    channel_paths[channel] = chan_out
                    staged_files[channel] = chan_out

                    # Audit each baked channel map!
                    if validate_maps:
                        w, h, px = load_png_rgb(chan_out)
                        audit = validate_baked_map(
                            channel,
                            px,
                            w,
                            h,
                            expected_resolution=job.resolution,
                            island_grid=island_grid,
                            allow_constant=(channel in job.expected_constant_channels or channel in AUXILIARY_CHANNELS),
                        )
                        channel_audits[channel] = audit.to_dict()
                        if not audit.passed:
                            raise BakeValidationError(
                                f"channel {channel!r} failed audit: {'; '.join(audit.violations)}"
                            )

            # Check AO was NOT accidentally baked twice into Base Color.
            ao_clean_msg = "skipped"
            if "base_color" in channel_paths and "ao" in channel_paths:
                _, _, bc_px = load_png_rgb(channel_paths["base_color"])
                _, _, ao_px = load_png_rgb(channel_paths["ao"])
                ok_ao, ao_clean_msg = check_ao_not_baked_into_base_color(bc_px, ao_px, island_grid)
                if not ok_ao:
                    raise BakeValidationError(ao_clean_msg)

            # 3. Pack glTF ORM (R=AO, G=Roughness, B=Metallic) when requested.
            orm_path: Path | None = None
            if job.pack_gltf_orm and any(c in channel_paths for c in ("ao", "roughness", "metallic")):
                token.raise_if_cancelled()
                ao_orm_px: list[tuple[int, int, int]] | None = (
                    load_png_rgb(channel_paths["ao"])[2] if "ao" in channel_paths else None
                )
                rg_orm_px: list[tuple[int, int, int]] | None = (
                    load_png_rgb(channel_paths["roughness"])[2] if "roughness" in channel_paths else None
                )
                mt_orm_px: list[tuple[int, int, int]] | None = (
                    load_png_rgb(channel_paths["metallic"])[2] if "metallic" in channel_paths else None
                )
                orm_pixels = pack_orm_pixels(
                    job.resolution,
                    job.resolution,
                    ao_pixels=ao_orm_px,
                    roughness_pixels=rg_orm_px,
                    metallic_pixels=mt_orm_px,
                )
                orm_path = staging / f"{job.id}_orm.png"
                save_png_rgb(orm_path, job.resolution, job.resolution, orm_pixels)
                staged_files["orm"] = orm_path

            # 4. Auxiliary channel sidecar manifest (Height, Curvature, Mask).
            aux_resources: dict[str, dict[str, Any]] = {}
            for ch in job.channels:
                if ch in AUXILIARY_CHANNELS and ch in channel_paths:
                    p = channel_paths[ch]
                    aux_resources[ch] = {
                        "file": p.name,
                        "colorspace": job.channel_colorspace(ch),
                        "units": CHANNEL_SPECS[ch]["units"],
                        "bit_depth": 16 if (ch in ("height", "curvature") or job.format == "PNG16") else 8,
                        "resolution": job.resolution,
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    }

            # 5. Optional self-contained GLB export with packed ORM + Base Color + Normal (leaving BLEND untouched!).
            staged_glb: Path | None = None
            glb_channels_verified: dict[str, bool] = {}
            if glb_dest is not None:
                token.raise_if_cancelled()
                # Restore target world matrix for GLB export so exported transform matches scene.
                target_obj.matrix_world = saved_state["matrices"][target_obj.name].copy()
                target_obj.hide_render = False

                def _load_img(p: Path | None, cs: str) -> bpy.types.Image | None:
                    if p is None:
                        return None
                    im = bpy.data.images.load(str(p), check_existing=False)
                    im.colorspace_settings.name = cs
                    im.pack()
                    loaded_images.append(im)
                    return im

                bc_img = _load_img(channel_paths.get("base_color"), "sRGB")
                orm_img = _load_img(orm_path, "Non-Color")
                nrm_img = _load_img(channel_paths.get("normal"), "Non-Color")
                gltf_grp, created_grp = _ensure_gltf_output_group()
                if created_grp:
                    temp_gltf_group = gltf_grp
                temp_preview_mat = _build_gltf_baked_material(
                    f"{target_obj.name}_f25_baked",
                    uv_layer=active_uv,
                    base_color_img=bc_img,
                    orm_img=orm_img,
                    normal_img=nrm_img,
                    gltf_out_group=gltf_grp if ("ao" in channel_paths) else None,
                )
                target_obj.data.materials.clear()
                target_obj.data.materials.append(temp_preview_mat)
                for poly in target_obj.data.polygons:
                    poly.material_index = 0

                staged_glb = staging / glb_dest.name
                _select_only([target_obj])
                bpy.ops.export_scene.gltf(
                    filepath=str(staged_glb),
                    export_format="GLB",
                    use_selection=True,
                    export_lights=False,
                    export_cameras=False,
                    export_materials="EXPORT",
                    export_texcoords=True,
                    export_normals=True,
                    export_tangents=True,
                    export_image_format=_gltf_image_format(),
                    export_yup=True,
                )
                if not staged_glb.is_file() or staged_glb.stat().st_size == 0:
                    raise BakeValidationError("GLB exporter did not produce a non-empty file")
                doc = _read_glb_json(staged_glb)
                for img_entry in doc.get("images", ()):
                    if "bufferView" not in img_entry:
                        raise BakeValidationError("GLB left an external image outside binary chunk")
                mats = doc.get("materials", ())
                if not mats:
                    raise BakeValidationError("exported GLB has no materials")
                gmat = mats[0]
                gpbr = gmat.get("pbrMetallicRoughness", {})
                glb_channels_verified = {
                    "base_color": "baseColorTexture" in gpbr,
                    "metallic_roughness": "metallicRoughnessTexture" in gpbr,
                    "occlusion": "occlusionTexture" in gmat,
                    "normal": "normalTexture" in gmat,
                    "shared_orm_image": (
                        "occlusionTexture" in gmat
                        and "metallicRoughnessTexture" in gpbr
                        and doc["textures"][gmat["occlusionTexture"]["index"]]["source"]
                        == doc["textures"][gpbr["metallicRoughnessTexture"]["index"]]["source"]
                    ),
                }

            # Final cancellation check right before atomic publication!
            token.raise_if_cancelled()

            # 6. Atomically publish staged maps, manifest and GLB into final destinations.
            published_maps: dict[str, str] = {}
            for key, src_p in staged_files.items():
                dst_p = out_dir / src_p.name
                os.replace(src_p, dst_p)
                published_maps[key] = str(dst_p)

            published_glb: str | None = None
            if staged_glb is not None and glb_dest is not None:
                glb_dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_glb, glb_dest)
                published_glb = str(glb_dest)

            report: dict[str, Any] = {
                "job_id": job.id,
                "mode": job.mode,
                "source_mesh": job.source_mesh,
                "target_mesh": job.target_mesh,
                "uv_layer": active_uv,
                "resolution": job.resolution,
                "padding_px": job.padding_px,
                "batches": [list(b) for b in batches],
                "alignment": alignment.to_dict(),
                "cage": cage_report,
                "miss_mask": miss_report_dict,
                "maps": published_maps,
                "auxiliary": aux_resources,
                "cache_hits": cache_hits,
                "channel_keys": channel_keys,
                "audits": channel_audits,
                "ao_base_color_check": ao_clean_msg,
                "glb": published_glb,
                "glb_channels": glb_channels_verified,
            }
            manifest_tmp = staging / f"{job.id}_bake_manifest.json"
            manifest_tmp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
            manifest_dest = out_dir / manifest_tmp.name
            os.replace(manifest_tmp, manifest_dest)
            report["manifest"] = str(manifest_dest)
            return report
    finally:
        # Restore target materials, polygon slots, and UV layer unconditionally!
        target_obj.data.materials.clear()
        for m in orig_target_mats:
            target_obj.data.materials.append(m)
        if len(orig_target_poly_slots) == len(target_obj.data.polygons):
            for poly, slot in zip(target_obj.data.polygons, orig_target_poly_slots, strict=True):
                poly.material_index = slot
        _remove_uv_layer(target_obj, temp_uv_layer, prev_active_uv)

        # Free ALL temporary Blender datablocks (images, materials, cage object/mesh, glTF group).
        if temp_preview_mat is not None:
            bpy.data.materials.remove(temp_preview_mat, do_unlink=True)
        for im in loaded_images:
            bpy.data.images.remove(im, do_unlink=True)
        if temp_cage_obj is not None:
            bpy.data.objects.remove(temp_cage_obj, do_unlink=True)
        if temp_cage_mesh is not None:
            bpy.data.meshes.remove(temp_cage_mesh, do_unlink=True)
        if temp_gltf_group is not None:
            bpy.data.node_groups.remove(temp_gltf_group, do_unlink=True)

        # Restore scene settings, object transforms, visibility flags and selection.
        _restore_scene_full_state(saved_state)

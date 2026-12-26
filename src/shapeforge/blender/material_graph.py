"""F22 Blender compiler: turn a validated MaterialGraph into editable ShaderNodeGroups and Materials.

* Compiles every :class:`MaterialGraph` into a reusable, editable Blender
  ``ShaderNodeTree`` group with named interface inputs and typed bake outputs.
* Preserves shared material identity across instances: copies reuse the same
  ``bpy.types.Material`` and ``NodeTree`` while ``ObjectInfo.Random`` drives
  controlled per-instance coordinate variation without duplicating networks.
* Supports multi-region material assignment on one mesh via surface labels.
* Fails loudly with Blender's exact version string and the offending node ID
  whenever an expected socket is absent in the running Blender build.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import bpy

from shapeforge.material_graph import (
    MaterialGraph,
    MaterialGraphError,
    MaterialRecipe,
    RegionAssignment,
    compile_material_recipe,
    parse_material_graph,
    parse_material_recipe,
    part_material_to_graph,
    validate_material_graph,
)
from shapeforge.part_materials import PartMaterial, parse_part_material

__all__ = [
    "MaterialGraphCompileError",
    "assign_region_materials",
    "compile_graph_to_node_group",
    "create_graph_material",
    "graph_from_material",
    "resolve_blender_socket",
]

_BLENDER_NODE_CLASS: dict[str, str] = {
    "GroupInput": "NodeGroupInput",
    "GroupOutput": "NodeGroupOutput",
    "Mapping": "ShaderNodeMapping",
    "Noise": "ShaderNodeTexNoise",
    "Voronoi": "ShaderNodeTexVoronoi",
    "Wave": "ShaderNodeTexWave",
    "ColorRamp": "ShaderNodeValToRGB",
    "Math": "ShaderNodeMath",
    "VectorMath": "ShaderNodeVectorMath",
    "Mix": "ShaderNodeMix",
    "Bump": "ShaderNodeBump",
    "NormalMap": "ShaderNodeNormalMap",
    "ImageTexture": "ShaderNodeTexImage",
    "PrincipledBSDF": "ShaderNodeBsdfPrincipled",
}

_BLENDER_SOCKET_TYPE: dict[str, str] = {
    "FLOAT": "NodeSocketFloat",
    "RGBA": "NodeSocketColor",
    "VECTOR": "NodeSocketVector",
    "SHADER": "NodeSocketShader",
}

_MIX_SOCKET_BLENDER_TYPE: dict[str, str] = {
    "FLOAT": "VALUE",
    "RGBA": "RGBA",
    "VECTOR": "VECTOR",
}

# Known cross-version socket aliases in Blender 4.x / 5.x (only when safe & exact).
_SOCKET_ALIASES: dict[tuple[str, str, bool], tuple[str, ...]] = {
    ("ShaderNodeTexNoise", "Fac", True): ("Fac", "Factor"),
    ("ShaderNodeTexWave", "Fac", True): ("Fac", "Factor"),
}


class MaterialGraphCompileError(RuntimeError):
    """Compiling a MaterialGraph to Blender failed; reports Blender version and node ID."""

    def __init__(self, message: str, *, node_id: str, socket_name: str | None = None) -> None:
        version = getattr(bpy.app, "version_string", "unknown")
        detail = f"[Blender {version}] node {node_id!r}"
        if socket_name is not None:
            detail += f" socket {socket_name!r}"
        super().__init__(f"{detail}: {message}")
        self.blender_version = version
        self.node_id = node_id
        self.socket_name = socket_name


def resolve_blender_socket(
    node: bpy.types.Node,
    socket_name: str,
    *,
    is_output: bool,
    node_id: str,
    mix_data_type: str | None = None,
) -> bpy.types.NodeSocket:
    """Resolve one input or output socket on a Blender node, or raise with Blender version + node ID."""
    collection = node.outputs if is_output else node.inputs

    # Handle ShaderNodeMix typed sockets (FLOAT / RGBA / VECTOR all share names A, B, Result).
    if node.bl_idname == "ShaderNodeMix" and mix_data_type is not None:
        want_type = "VALUE" if (not is_output and socket_name == "Factor") else _MIX_SOCKET_BLENDER_TYPE[mix_data_type]
        for sock in collection:
            if sock.name == socket_name and sock.type == want_type:
                return sock
        raise MaterialGraphCompileError(
            f"Mix ({mix_data_type}) has no {'output' if is_output else 'input'} socket matching {want_type}",
            node_id=node_id,
            socket_name=socket_name,
        )

    # Handle indexed Math / VectorMath duplicates ("Value_001", "Value_002", "Vector_001").
    if not is_output and "_" in socket_name:
        base, _, suffix = socket_name.rpartition("_")
        if suffix.isdigit():
            idx = int(suffix)
            matches = [sock for sock in collection if sock.name == base]
            if idx < len(matches):
                return matches[idx]
            raise MaterialGraphCompileError(
                f"{node.bl_idname} has only {len(matches)} input(s) named {base!r}",
                node_id=node_id,
                socket_name=socket_name,
            )

    candidates = _SOCKET_ALIASES.get((node.bl_idname, socket_name, is_output), (socket_name,))
    for cand in candidates:
        sock = collection.get(cand)
        if sock is not None:
            return sock

    direction = "output" if is_output else "input"
    available = [s.name for s in collection]
    raise MaterialGraphCompileError(
        f"{node.bl_idname} has no {direction} socket (available: {available})",
        node_id=node_id,
        socket_name=socket_name,
    )


def _set_socket_default(
    node: bpy.types.Node,
    socket_name: str,
    value: Any,
    *,
    node_id: str,
    mix_data_type: str | None = None,
) -> None:
    sock = resolve_blender_socket(node, socket_name, is_output=False, node_id=node_id, mix_data_type=mix_data_type)
    if not hasattr(sock, "default_value"):
        raise MaterialGraphCompileError(
            "socket does not accept a default_value", node_id=node_id, socket_name=socket_name,
        )
    if isinstance(value, list):
        sock.default_value = tuple(value)
    else:
        sock.default_value = value


def _configure_node(
    bnode: bpy.types.Node,
    spec_type: str,
    params: Mapping[str, Any],
    node_id: str,
    *,
    texture_paths: Mapping[str, str | Path] | None = None,
    pack_images: bool = True,
) -> None:
    if spec_type == "Math":
        bnode.operation = str(params["operation"])
        bnode.use_clamp = bool(params.get("use_clamp", False))
        for k in ("Value", "Value_001", "Value_002"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)
    elif spec_type == "VectorMath":
        bnode.operation = str(params["operation"])
        for k in ("Vector", "Vector_001", "Scale"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)
    elif spec_type == "Mix":
        dtype = str(params.get("data_type", "FLOAT"))
        bnode.data_type = dtype
        bnode.blend_type = str(params.get("blend_type", "MIX"))
        bnode.clamp_factor = True
        for k in ("Factor", "A", "B"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id, mix_data_type=dtype)
    elif spec_type == "Mapping":
        for k in ("Location", "Rotation", "Scale"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)
    elif spec_type == "Noise":
        for k in ("Scale", "Detail", "Roughness", "Distortion"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)
    elif spec_type == "Voronoi":
        if "feature" in params:
            bnode.feature = str(params["feature"])
        for k in ("Scale", "Randomness"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)
    elif spec_type == "Wave":
        if "wave_type" in params:
            bnode.wave_type = str(params["wave_type"])
        if "bands_direction" in params:
            bnode.bands_direction = str(params["bands_direction"])
        for k in ("Scale", "Distortion", "Detail", "Detail Scale", "Detail Roughness", "Phase Offset"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)
    elif spec_type == "ColorRamp":
        stops = params["stops"]
        elems = bnode.color_ramp.elements
        while len(elems) > 2:
            elems.remove(elems[-1])
        elems[0].position = float(stops[0]["position"])
        elems[0].color = tuple(float(c) for c in stops[0]["color"])
        elems[1].position = float(stops[-1]["position"])
        elems[1].color = tuple(float(c) for c in stops[-1]["color"])
        for mid in stops[1:-1]:
            created = elems.new(float(mid["position"]))
            created.color = tuple(float(c) for c in mid["color"])
    elif spec_type == "Bump":
        for k in ("Strength", "Distance"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)
    elif spec_type == "NormalMap":
        bnode.space = "TANGENT"
        if "Strength" in params:
            _set_socket_default(bnode, "Strength", params["Strength"], node_id=node_id)
    elif spec_type == "ImageTexture":
        bnode.interpolation = "Linear"
        image_id = params.get("image_id")
        if image_id is not None and texture_paths is not None:
            if image_id not in texture_paths:
                raise MaterialGraphCompileError(
                    f"missing verified texture path for image_id {image_id!r}",
                    node_id=node_id,
                )
            img_path = Path(texture_paths[image_id]).resolve()
            if not img_path.is_file():
                raise MaterialGraphCompileError(
                    f"texture file does not exist for {image_id!r}: {img_path}",
                    node_id=node_id,
                )
            img = bpy.data.images.load(str(img_path), check_existing=True)
            img.colorspace_settings.name = str(params.get("colorspace", "Non-Color"))
            bnode.image = img
            if pack_images and not img.packed_file:
                img.pack()
    elif spec_type == "PrincipledBSDF":
        for k in ("Base Color", "Metallic", "Roughness", "IOR", "Alpha", "Coat Weight", "Coat Roughness", "Coat IOR"):
            if k in params:
                _set_socket_default(bnode, k, params[k], node_id=node_id)


def compile_graph_to_node_group(
    graph: MaterialGraph,
    *,
    group_name: str | None = None,
    texture_paths: Mapping[str, str | Path] | None = None,
    pack_images: bool = True,
) -> bpy.types.ShaderNodeTree:
    """Compile a validated MaterialGraph into an editable Blender ShaderNodeTree with named inputs."""
    topo = validate_material_graph(graph)
    name = group_name or f"SF_MatGroup_{graph.id}"
    tree = bpy.data.node_groups.new(name=name, type="ShaderNodeTree")
    try:
        # 1. Declare named editable inputs and typed outputs on the NodeGroup interface.
        for inp in graph.inputs:
            sock_type = _BLENDER_SOCKET_TYPE[inp.socket_type]
            iface_sock = tree.interface.new_socket(name=inp.name, in_out="INPUT", socket_type=sock_type)
            if hasattr(iface_sock, "default_value"):
                iface_sock.default_value = (
                    tuple(inp.default) if isinstance(inp.default, (list, tuple)) else inp.default
                )
            if inp.minimum is not None and hasattr(iface_sock, "min_value"):
                iface_sock.min_value = inp.minimum
            if inp.maximum is not None and hasattr(iface_sock, "max_value"):
                iface_sock.max_value = inp.maximum

        tree.interface.new_socket(name="BSDF", in_out="OUTPUT", socket_type="NodeSocketShader")
        for ch_name in sorted(graph.outputs):
            ch = graph.outputs[ch_name]
            tree.interface.new_socket(
                name=ch.socket_name,
                in_out="OUTPUT",
                socket_type=_BLENDER_SOCKET_TYPE[ch.socket_type],
            )

        # 2. Instantiate and configure nodes in topological order.
        by_id = {n.id: n for n in graph.nodes}
        created: dict[str, bpy.types.Node] = {}
        for idx, nid in enumerate(topo):
            spec = by_id[nid]
            bl_cls = _BLENDER_NODE_CLASS.get(spec.type)
            if bl_cls is None:
                raise MaterialGraphCompileError(f"unsupported node type {spec.type!r}", node_id=nid)
            bnode = tree.nodes.new(bl_cls)
            bnode.name = nid
            bnode.label = f"{spec.layer}: {nid}" if spec.layer else nid
            bnode.location = (idx * 220 - 800, 0)
            _configure_node(
                bnode,
                spec.type,
                spec.params,
                nid,
                texture_paths=texture_paths,
                pack_images=pack_images,
            )
            created[nid] = bnode

        # Helper caches for ImageTexture channel splitting (ORM / scalar) and DirectX green-flip.
        sep_nodes: dict[str, bpy.types.Node] = {}
        dx_out_sockets: dict[str, bpy.types.NodeSocket] = {}

        def _separate_rgb(img_node_id: str) -> bpy.types.Node:
            if img_node_id not in sep_nodes:
                sep = tree.nodes.new("ShaderNodeSeparateColor")
                sep.name = f"{img_node_id}_sep_rgb"
                sep.mode = "RGB"
                sep.location = (created[img_node_id].location[0] + 160, created[img_node_id].location[1] - 140)
                img_col = resolve_blender_socket(
                    created[img_node_id], "Color", is_output=True, node_id=img_node_id,
                )
                tree.links.new(img_col, resolve_blender_socket(sep, "Color", is_output=False, node_id=sep.name))
                sep_nodes[img_node_id] = sep
            return sep_nodes[img_node_id]

        def _directx_opengl_color(img_node_id: str) -> bpy.types.NodeSocket:
            if img_node_id not in dx_out_sockets:
                sep = _separate_rgb(img_node_id)
                inv = tree.nodes.new("ShaderNodeMath")
                inv.name = f"{img_node_id}_dx_flip_g"
                inv.operation = "SUBTRACT"
                inv.use_clamp = True
                inv.location = (sep.location[0] + 160, sep.location[1] - 60)
                _set_socket_default(inv, "Value", 1.0, node_id=inv.name)
                tree.links.new(
                    resolve_blender_socket(sep, "Green", is_output=True, node_id=sep.name),
                    resolve_blender_socket(inv, "Value_001", is_output=False, node_id=inv.name),
                )
                comb = tree.nodes.new("ShaderNodeCombineColor")
                comb.name = f"{img_node_id}_dx_to_gl"
                comb.mode = "RGB"
                comb.location = (inv.location[0] + 160, sep.location[1])
                tree.links.new(
                    resolve_blender_socket(sep, "Red", is_output=True, node_id=sep.name),
                    resolve_blender_socket(comb, "Red", is_output=False, node_id=comb.name),
                )
                tree.links.new(
                    resolve_blender_socket(inv, "Value", is_output=True, node_id=inv.name),
                    resolve_blender_socket(comb, "Green", is_output=False, node_id=comb.name),
                )
                tree.links.new(
                    resolve_blender_socket(sep, "Blue", is_output=True, node_id=sep.name),
                    resolve_blender_socket(comb, "Blue", is_output=False, node_id=comb.name),
                )
                dx_out_sockets[img_node_id] = resolve_blender_socket(
                    comb, "Color", is_output=True, node_id=comb.name,
                )
            return dx_out_sockets[img_node_id]

        # 3. Connect typed links with Blender-version + node-ID error diagnostics.
        for lnk in graph.links:
            src_spec = by_id[lnk.from_node]
            dst_spec = by_id[lnk.to_node]
            if src_spec.type == "ImageTexture" and lnk.from_socket == "Color" and (
                src_spec.params.get("normal_convention") == "directx"
            ):
                src_sock = _directx_opengl_color(lnk.from_node)
            elif src_spec.type == "ImageTexture" and lnk.from_socket in ("R", "G", "B", "Value"):
                sep = _separate_rgb(lnk.from_node)
                chan_name = {"R": "Red", "Value": "Red", "G": "Green", "B": "Blue"}[lnk.from_socket]
                src_sock = resolve_blender_socket(sep, chan_name, is_output=True, node_id=sep.name)
            else:
                src_sock = resolve_blender_socket(
                    created[lnk.from_node],
                    lnk.from_socket,
                    is_output=True,
                    node_id=lnk.from_node,
                    mix_data_type=str(src_spec.params.get("data_type")) if src_spec.type == "Mix" else None,
                )
            dst_sock = resolve_blender_socket(
                created[lnk.to_node],
                lnk.to_socket,
                is_output=False,
                node_id=lnk.to_node,
                mix_data_type=str(dst_spec.params.get("data_type")) if dst_spec.type == "Mix" else None,
            )
            tree.links.new(src_sock, dst_sock)

        tree["shapeforge_material_graph"] = json.dumps(graph.to_dict(), sort_keys=True)
        return tree
    except Exception:
        bpy.data.node_groups.remove(tree, do_unlink=True)
        raise


def _coerce_graph(value: MaterialGraph | MaterialRecipe | PartMaterial | Mapping[str, Any]) -> MaterialGraph:
    if isinstance(value, MaterialGraph):
        validate_material_graph(value)
        return value
    if isinstance(value, MaterialRecipe):
        return compile_material_recipe(value)
    if isinstance(value, PartMaterial):
        return part_material_to_graph(value)
    if isinstance(value, Mapping):
        if "nodes" in value and "links" in value:
            return parse_material_graph(value)
        if "substrate" in value:
            return compile_material_recipe(parse_material_recipe(value))
        return part_material_to_graph(parse_part_material(value))
    raise MaterialGraphError("expected MaterialGraph, MaterialRecipe, PartMaterial or dict")


def create_graph_material(
    value: MaterialGraph | MaterialRecipe | PartMaterial | Mapping[str, Any],
    *,
    name: str | None = None,
    reuse_shared: bool = True,
    texture_paths: Mapping[str, str | Path] | None = None,
    pack_images: bool = True,
    mesh_attributes: Sequence[str] | None = None,
) -> bpy.types.Material:
    """Create or reuse one Blender Material backed by an editable F22 ShaderNodeGroup."""
    graph = _coerce_graph(value)
    digest = graph.digest()
    attr_set = frozenset(str(a) for a in (mesh_attributes or ()))
    tex_digest = (
        hashlib.sha256(
            json.dumps({
                "textures": {str(k): str(Path(v).resolve()) for k, v in sorted((texture_paths or {}).items())},
                "attrs": sorted(attr_set),
            }).encode()
        ).hexdigest()[:16]
        if (texture_paths or attr_set)
        else ""
    )
    mat_name = name or f"SF_Mat_{graph.id}"

    # Reuse identical material datablock across copies without duplicating node networks.
    if reuse_shared:
        for existing in bpy.data.materials:
            if (
                existing.get("shapeforge_material_id") == graph.id
                and existing.get("shapeforge_material_digest") == digest
                and existing.get("shapeforge_texture_paths_digest", "") == tex_digest
            ):
                return existing

    group = compile_graph_to_node_group(
        graph,
        group_name=f"SF_Group_{graph.id}_{digest[:8]}",
        texture_paths=texture_paths,
        pack_images=pack_images,
    )
    material = bpy.data.materials.new(mat_name)
    try:
        material.use_nodes = True
        tree = material.node_tree
        nodes = tree.nodes
        links = tree.links
        nodes.clear()

        output = nodes.new("ShaderNodeOutputMaterial")
        output.name = "MaterialOutput"
        output.location = (600, 0)

        group_node = nodes.new("ShaderNodeGroup")
        group_node.name = "SF_MaterialGraph"
        group_node.node_tree = group
        group_node.location = (200, 0)

        # Connect coordinates based on F21 MaterialCoordinates source.
        coords = graph.coordinates
        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.name = "PartObjectCoordinates"
        tex_coord.location = (-500, 150)

        vec_in = resolve_blender_socket(group_node, "Vector", is_output=False, node_id=group_node.name)
        norm_in = resolve_blender_socket(group_node, "ObjectNormal", is_output=False, node_id=group_node.name)
        links.new(tex_coord.outputs["Normal"], norm_in)

        if coords.source == "profile":
            attr = nodes.new("ShaderNodeAttribute")
            attr.name = "PartProfileCoordinates"
            attr.attribute_name = "sf_profile_uv"
            attr.location = (-500, 320)
            links.new(attr.outputs["Vector"], vec_in)
        elif coords.source == "uv":
            uv_node = nodes.new("ShaderNodeUVMap")
            uv_node.name = "PartAuthoredUV"
            uv_node.uv_map = coords.uv_layer or ""
            uv_node.location = (-500, 320)
            links.new(uv_node.outputs["UV"], vec_in)
        elif coords.source == "planar":
            sep = nodes.new("ShaderNodeSeparateXYZ")
            sep.location = (-300, 200)
            comb = nodes.new("ShaderNodeCombineXYZ")
            comb.location = (-100, 200)
            links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])
            drop_axis = (coords.axis or "z").upper()
            for comp in ("X", "Y", "Z"):
                if comp != drop_axis:
                    links.new(sep.outputs[comp], comb.inputs[comp])
            links.new(comb.outputs["Vector"], vec_in)
        else:
            # local_meters (and triplanar fallback vector input)
            links.new(tex_coord.outputs["Object"], vec_in)

        # Per-instance coordinate variation without duplicating node networks!
        obj_info = nodes.new("ShaderNodeObjectInfo")
        obj_info.name = "SF_InstanceInfo"
        obj_info.location = (-500, -80)
        rand_in = resolve_blender_socket(group_node, "ObjectRandom", is_output=False, node_id=group_node.name)
        links.new(obj_info.outputs["Random"], rand_in)

        # Physical-scale F24 mesh mask attributes (mesh-density invariant) with geometric fallbacks.
        ao_in = resolve_blender_socket(group_node, "AO", is_output=False, node_id=group_node.name)
        if "sf_mask_accessibility" in attr_set:
            ao_attr = nodes.new("ShaderNodeAttribute")
            ao_attr.name = "SF_PhysicalAccessibility"
            ao_attr.attribute_name = "sf_mask_accessibility"
            ao_attr.location = (-500, -240)
            links.new(ao_attr.outputs["Fac"], ao_in)
        else:
            ao_node = nodes.new("ShaderNodeAmbientOcclusion")
            ao_node.name = "SF_SurfaceAO"
            ao_node.samples = 4
            ao_node.location = (-500, -240)
            links.new(ao_node.outputs["AO"], ao_in)

        curv_in = resolve_blender_socket(group_node, "Curvature", is_output=False, node_id=group_node.name)
        if "sf_mask_curvature" in attr_set:
            curv_attr = nodes.new("ShaderNodeAttribute")
            curv_attr.name = "SF_PhysicalCurvature"
            curv_attr.attribute_name = "sf_mask_curvature"
            curv_attr.location = (-500, -400)
            links.new(curv_attr.outputs["Fac"], curv_in)
        else:
            geom_node = nodes.new("ShaderNodeNewGeometry")
            geom_node.name = "SF_SurfaceCurvature"
            geom_node.location = (-500, -400)
            links.new(geom_node.outputs["Pointiness"], curv_in)

        # Optional F24 physical mask sockets exposed on the NodeGroup.
        opt_attr_map = (
            ("Accessibility", "sf_mask_accessibility", -560),
            ("EdgeDistance", "sf_mask_edge_dist", -680),
            ("RegionMask", "sf_mask_region", -800),
            ("ContactMask", "sf_mask_contact", -920),
        )
        for sock_name, attr_name, loc_y in opt_attr_map:
            dst_sock = group_node.inputs.get(sock_name)
            if dst_sock is not None and attr_name in attr_set:
                attr_node = nodes.new("ShaderNodeAttribute")
                attr_node.name = f"SF_Attr_{sock_name}"
                attr_node.attribute_name = attr_name
                attr_node.location = (-500, loc_y)
                links.new(attr_node.outputs["Fac"], dst_sock)

        bsdf_out = resolve_blender_socket(group_node, "BSDF", is_output=True, node_id=group_node.name)
        links.new(bsdf_out, output.inputs["Surface"])

        material["shapeforge_material_id"] = graph.id
        material["shapeforge_material_digest"] = digest
        material["shapeforge_texture_paths_digest"] = tex_digest
        material["shapeforge_material_graph"] = json.dumps(graph.to_dict(), sort_keys=True)
        return material
    except Exception:
        bpy.data.materials.remove(material, do_unlink=True)
        bpy.data.node_groups.remove(group, do_unlink=True)
        raise


def graph_from_material(material: bpy.types.Material) -> MaterialGraph | None:
    """Recover the validated MaterialGraph stored on a Blender Material, if any."""
    raw = material.get("shapeforge_material_graph")
    if not isinstance(raw, str):
        return None
    return parse_material_graph(json.loads(raw))


def assign_region_materials(
    obj: bpy.types.Object,
    region_assignments: Sequence[RegionAssignment],
    materials_by_id: Mapping[str, bpy.types.Material],
    face_labels: Sequence[str],
    *,
    default_material: bpy.types.Material | None = None,
) -> dict[str, int]:
    """Bind finishes to multiple named surface regions of one part, returning region -> slot_index."""
    if obj.type != "MESH" or obj.data is None:
        raise RuntimeError(f"object {obj.name!r} is not a mesh")
    mesh = obj.data
    if len(face_labels) != len(mesh.polygons):
        raise ValueError(f"face_labels length ({len(face_labels)}) must match polygons ({len(mesh.polygons)})")

    region_to_mat_id = {assign.region: assign.material_id for assign in region_assignments}
    for assign in region_assignments:
        if assign.material_id not in materials_by_id:
            raise ValueError(f"region {assign.region!r} references missing material_id {assign.material_id!r}")

    mesh.materials.clear()
    slot_by_mat_id: dict[str, int] = {}
    default_slot: int | None = None
    if default_material is not None:
        mesh.materials.append(default_material)
        default_slot = 0
        default_id = default_material.get("shapeforge_material_id")
        if isinstance(default_id, str):
            slot_by_mat_id[default_id] = 0

    for assign in region_assignments:
        mid = assign.material_id
        if mid not in slot_by_mat_id:
            slot_by_mat_id[mid] = len(mesh.materials)
            mesh.materials.append(materials_by_id[mid])

    for poly, label in zip(mesh.polygons, face_labels, strict=True):
        region_mid = region_to_mat_id.get(label)
        if region_mid is not None:
            poly.material_index = slot_by_mat_id[region_mid]
        elif default_slot is not None:
            poly.material_index = default_slot
        else:
            raise ValueError(f"polygon {poly.index} with surface label {label!r} has no assigned material")

    return {region: slot_by_mat_id[mid] for region, mid in sorted(region_to_mat_id.items())}

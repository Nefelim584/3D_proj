"""Build native part shaders and bake a self-contained GLB preview.

The typed wire contract lives in :mod:`shapeforge.part_materials`; this module
is the trusted Blender side of A3. ``add_custom_mesh`` calls
:func:`create_part_material` for every part, and
``export_part_materials_glb`` uses :func:`export_part_materials_glb` to turn
the procedural node trees into a preview GLB whose textures are packed into
the binary chunk. The native procedural materials are never destroyed: the
pipeline saves the ``.blend`` first, and this export only swaps in temporary
bake/preview materials and restores the originals afterwards.

Pattern coordinates come from ``ShaderNodeTexCoord.Object``. Object space is
the part's local mesh space in meters, so moving, rotating or scaling an
object for display does not change its procedural pattern.
"""

from __future__ import annotations

import json
import math
import struct
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix

from shapeforge.part_materials import (
    MaterialCoordinates,
    PartMaterial,
    PartMaterialError,
    parse_part_material,
    srgb_to_linear,
)

# One bounded size for every baked map. 512 keeps a preview legible while
# costing ~1 MiB per RGBA map and only seconds per object on the CPU.
BAKE_RESOLUTION = 512
BAKE_MARGIN_PX = 4
BAKE_MAX_SIDE = 512  # Executor ceiling; a recorded scene may only lower it.
UV_ISLAND_MARGIN = 0.02
UV_LAYER_PREFIX = "__sf_bake_uv_"
BAKE_UV_LAYER_NAME = "SF_BakeUV"
PROFILE_ATTR_NAME = "sf_profile_uv"
_UV_PADDING = 0.01
_TWO_PI = math.tau

_PERPENDICULAR_AXIS = {"x": "y", "y": "z", "z": "x"}
_WEAVE_PLANE_AXIS = {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}


# ─── Shader construction ────────────────────────────────────────────────────


def _output(node: bpy.types.Node, *names: str):
    for name in names:
        socket = node.outputs.get(name)
        if socket is not None:
            return socket
    raise RuntimeError(f"node {node.bl_idname!r} has none of outputs {names!r}")


def _set_default(node: bpy.types.Node, name: str, value: object) -> None:
    socket = node.inputs.get(name)
    if socket is not None and hasattr(socket, "default_value"):
        socket.default_value = value


def _find_node(tree: bpy.types.NodeTree, bl_idname: str) -> bpy.types.Node:
    for node in tree.nodes:
        if node.bl_idname == bl_idname:
            return node
    raise RuntimeError(f"material has no {bl_idname} node")


def _mix_socket(node: bpy.types.Node, name: str, socket_type: str):
    for socket in node.inputs:
        if socket.name == name and socket.type == socket_type:
            return socket
    raise RuntimeError(f"mix node has no {socket_type} input {name!r}")


def _mix_output(node: bpy.types.Node, socket_type: str):
    for socket in node.outputs:
        if socket.name == "Result" and socket.type == socket_type:
            return socket
    raise RuntimeError(f"mix node has no {socket_type} result")


_MIX_SOCKET_TYPE = {"RGBA": "RGBA", "FLOAT": "VALUE", "VECTOR": "VECTOR"}


def _mix(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    *,
    data_type: str,
    factor,
    first,
    second,
):
    node = nodes.new("ShaderNodeMix")
    node.data_type = data_type
    node.blend_type = "MIX"
    node.clamp_factor = True
    socket_type = _MIX_SOCKET_TYPE[data_type]
    links.new(factor, _mix_socket(node, "Factor", "VALUE"))
    _mix_socket(node, "A", socket_type).default_value = first
    _mix_socket(node, "B", socket_type).default_value = second
    return node


def _math(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    operation: str,
    *,
    first=None,
    second=None,
    first_value: float | None = None,
    second_value: float | None = None,
):
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    if first is not None:
        links.new(first, node.inputs[0])
    elif first_value is not None:
        node.inputs[0].default_value = first_value
    if second is not None:
        links.new(second, node.inputs[1])
    elif second_value is not None:
        node.inputs[1].default_value = second_value
    return node.outputs[0]


def _separate_xyz(nodes: bpy.types.Nodes, links: bpy.types.NodeLinks, vector):
    node = nodes.new("ShaderNodeSeparateXYZ")
    links.new(vector, node.inputs["Vector"])
    return node


def _noise_pattern(nodes: bpy.types.Nodes, links: bpy.types.NodeLinks, coordinates, pattern) -> tuple[Any, Any]:
    """Anisotropic 3D noise. ``scale_m`` is a feature length, not a frequency."""
    mapping = nodes.new("ShaderNodeMapping")
    mapping.name = "PartNoiseScale"
    mapping.inputs["Scale"].default_value = tuple(1.0 / length for length in pattern.scale_m)
    links.new(coordinates, mapping.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.name = "PartNoise"
    _set_default(noise, "Scale", 1.0)
    _set_default(noise, "Detail", 4.0)
    _set_default(noise, "Roughness", 0.55)
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    factor = _output(noise, "Fac", "Factor")
    return factor, factor


def _bands_pattern(nodes: bpy.types.Nodes, links: bpy.types.NodeLinks, coordinates, pattern) -> tuple[Any, Any]:
    """Bands running along ``axis``; distortion warps their spacing."""
    separation = _separate_xyz(nodes, links, coordinates)
    perpendicular = _PERPENDICULAR_AXIS[pattern.axis]
    coordinate = separation.outputs[perpendicular.upper()]

    if pattern.distortion > 0.0:
        mapping = nodes.new("ShaderNodeMapping")
        mapping.name = "PartBandDistortionScale"
        spacing = pattern.spacing_m
        mapping.inputs["Scale"].default_value = (1.0 / spacing, 1.0 / spacing, 1.0 / spacing)
        links.new(coordinates, mapping.inputs["Vector"])
        distortion = nodes.new("ShaderNodeTexNoise")
        distortion.name = "PartBandDistortion"
        _set_default(distortion, "Scale", 1.0)
        _set_default(distortion, "Detail", 2.0)
        _set_default(distortion, "Roughness", 0.5)
        links.new(mapping.outputs["Vector"], distortion.inputs["Vector"])
        centered = _math(
            nodes, links, "SUBTRACT", first=_output(distortion, "Fac", "Factor"), second_value=0.5
        )
        offset = _math(
            nodes, links, "MULTIPLY", first=centered, second_value=pattern.distortion * spacing
        )
        coordinate = _math(nodes, links, "ADD", first=coordinate, second=offset)

    phase = _math(
        nodes,
        links,
        "MULTIPLY",
        first=coordinate,
        second_value=_TWO_PI / pattern.spacing_m,
    )
    sine = _math(nodes, links, "SINE", first=phase)
    factor = _math(nodes, links, "MULTIPLY", first=sine, second_value=0.5)
    factor = _math(nodes, links, "ADD", first=factor, second_value=0.5)
    return factor, factor


def _weave_pattern(nodes: bpy.types.Nodes, links: bpy.types.NodeLinks, coordinates, pattern) -> tuple[Any, Any]:
    """Over/under weave in the plane normal to ``axis``."""
    separation = _separate_xyz(nodes, links, coordinates)
    first_axis, second_axis = _WEAVE_PLANE_AXIS[pattern.axis]
    across = separation.outputs[first_axis.upper()]
    along = separation.outputs[second_axis.upper()]
    spacing = pattern.spacing_m
    frequency = _TWO_PI / spacing

    across_phase = _math(nodes, links, "MULTIPLY", first=across, second_value=frequency)
    along_phase = _math(nodes, links, "MULTIPLY", first=along, second_value=frequency)

    # Alternate the phase of one thread family per row, producing over/under.
    row = _math(nodes, links, "DIVIDE", first=along, second_value=spacing)
    row = _math(nodes, links, "FLOOR", first=row)
    half_row = _math(nodes, links, "DIVIDE", first=row, second_value=2.0)
    half_row = _math(nodes, links, "FLOOR", first=half_row)
    parity = _math(nodes, links, "MULTIPLY", first=half_row, second_value=2.0)
    parity = _math(nodes, links, "SUBTRACT", first=row, second=parity)
    shift = _math(nodes, links, "MULTIPLY", first=parity, second_value=math.pi / 2.0)

    across_phase = _math(nodes, links, "ADD", first=across_phase, second=shift)
    across_wave = _math(nodes, links, "SINE", first=across_phase)
    along_wave = _math(nodes, links, "SINE", first=along_phase)
    height = _math(nodes, links, "MULTIPLY", first=across_wave, second=along_wave)
    factor = _math(nodes, links, "MULTIPLY", first=height, second_value=0.5)
    factor = _math(nodes, links, "ADD", first=factor, second_value=0.5)
    return factor, factor


def create_part_material(part: PartMaterial, *, name: str | None = None) -> bpy.types.Material:
    """Create one native Principled material for a validated part material."""
    if not isinstance(part, PartMaterial):
        part = parse_part_material(part)

    if name is None:
        pattern_name = part.texture.pattern.op if part.texture is not None else "uniform"
        name = f"PartMaterial_{pattern_name}_{part.base_color[1:]}"

    material = bpy.data.materials.new(name)
    try:
        _populate_part_material(material, part)
    except Exception:
        bpy.data.materials.remove(material, do_unlink=True)
        raise
    return material


def _evaluate_pattern(nodes: bpy.types.Nodes, links: bpy.types.NodeLinks, coordinates, pattern) -> tuple[Any, Any]:
    if pattern.op == "noise":
        return _noise_pattern(nodes, links, coordinates, pattern)
    if pattern.op == "bands":
        return _bands_pattern(nodes, links, coordinates, pattern)
    if pattern.op == "weave":
        return _weave_pattern(nodes, links, coordinates, pattern)
    raise PartMaterialError(f"unsupported pattern op {pattern.op!r}")


def _planar_projection(nodes: bpy.types.Nodes, links: bpy.types.NodeLinks, vector, axis: str):
    """Project local-metre 3D coordinates onto the 2D plane normal to ``axis``."""
    sep = _separate_xyz(nodes, links, vector)
    comb = nodes.new("ShaderNodeCombineXYZ")
    comb.name = f"PartPlanar_{axis.upper()}"
    for comp in ("X", "Y", "Z"):
        if comp.lower() != axis:
            links.new(sep.outputs[comp], comb.inputs[comp])
        else:
            comb.inputs[comp].default_value = 0.0
    return comb.outputs["Vector"]


def _authored_pattern_signal(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    coords: MaterialCoordinates,
    pattern,
) -> tuple[Any, Any]:
    """Evaluate a pattern in the explicitly chosen authored coordinate space."""
    source = coords.source
    if source == "local_meters":
        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.name = "PartObjectCoordinates"
        tex_coord.location = (-1100, 0)
        return _evaluate_pattern(nodes, links, _output(tex_coord, "Object"), pattern)

    if source == "profile":
        attr = nodes.new("ShaderNodeAttribute")
        attr.name = "PartProfileCoordinates"
        attr.attribute_name = PROFILE_ATTR_NAME
        attr.location = (-1100, 0)
        return _evaluate_pattern(nodes, links, _output(attr, "Vector"), pattern)

    if source == "uv":
        uv_node = nodes.new("ShaderNodeUVMap")
        uv_node.name = "PartAuthoredUV"
        uv_node.uv_map = coords.uv_layer or "UVMap"
        uv_node.location = (-1100, 0)
        vec = _output(uv_node, "UV")
        if coords.scale_m is not None:
            mapping = nodes.new("ShaderNodeMapping")
            mapping.name = "PartUVMetricScale"
            mapping.inputs["Scale"].default_value = (coords.scale_m, coords.scale_m, 1.0)
            links.new(vec, mapping.inputs["Vector"])
            vec = mapping.outputs["Vector"]
        return _evaluate_pattern(nodes, links, vec, pattern)

    if source == "planar":
        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.name = "PartObjectCoordinates"
        tex_coord.location = (-1100, 0)
        proj = _planar_projection(nodes, links, _output(tex_coord, "Object"), coords.axis or "z")
        return _evaluate_pattern(nodes, links, proj, pattern)

    if source == "triplanar":
        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.name = "PartObjectCoordinates"
        tex_coord.location = (-1300, 0)
        obj_pos = _output(tex_coord, "Object")
        obj_norm = _output(tex_coord, "Normal")

        abs_norm = nodes.new("ShaderNodeVectorMath")
        abs_norm.name = "PartTriplanarAbsNormal"
        abs_norm.operation = "ABSOLUTE"
        links.new(obj_norm, abs_norm.inputs[0])
        sep_n = _separate_xyz(nodes, links, _output(abs_norm, "Vector"))

        blend = coords.blend if coords.blend is not None else 0.25
        exponent = 1.0 + (1.0 - blend) * 7.0
        px = _math(nodes, links, "POWER", first=sep_n.outputs["X"], second_value=exponent)
        py = _math(nodes, links, "POWER", first=sep_n.outputs["Y"], second_value=exponent)
        pz = _math(nodes, links, "POWER", first=sep_n.outputs["Z"], second_value=exponent)
        sum_xy = _math(nodes, links, "ADD", first=px, second=py)
        sum_xyz = _math(nodes, links, "ADD", first=sum_xy, second=pz)
        denom = _math(nodes, links, "MAXIMUM", first=sum_xyz, second_value=1e-6)
        wx = _math(nodes, links, "DIVIDE", first=px, second=denom)
        wy = _math(nodes, links, "DIVIDE", first=py, second=denom)
        wz = _math(nodes, links, "DIVIDE", first=pz, second=denom)

        fx, _ = _evaluate_pattern(nodes, links, _planar_projection(nodes, links, obj_pos, "x"), pattern)
        fy, _ = _evaluate_pattern(nodes, links, _planar_projection(nodes, links, obj_pos, "y"), pattern)
        fz, _ = _evaluate_pattern(nodes, links, _planar_projection(nodes, links, obj_pos, "z"), pattern)
        bx = _math(nodes, links, "MULTIPLY", first=fx, second=wx)
        by = _math(nodes, links, "MULTIPLY", first=fy, second=wy)
        bz = _math(nodes, links, "MULTIPLY", first=fz, second=wz)
        blended = _math(nodes, links, "ADD", first=_math(nodes, links, "ADD", first=bx, second=by), second=bz)
        return blended, blended

    raise PartMaterialError(f"unsupported material coordinate source {source!r}")


def _populate_part_material(material: bpy.types.Material, part: PartMaterial) -> None:
    material.use_nodes = True
    tree = material.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.name = "PartOutput"
    output.location = (900, 0)
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.name = "PartPrincipled"
    principled.location = (600, 0)
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])

    _set_default(principled, "Base Color", srgb_to_linear(part.base_color))
    _set_default(principled, "Roughness", part.roughness)
    _set_default(principled, "Metallic", part.metallic)

    if part.texture is not None:
        texture = part.texture
        factor, height = _authored_pattern_signal(
            nodes, links, texture.effective_coordinates, texture.pattern,
        )

        color_mix = _mix(
            nodes,
            links,
            data_type="RGBA",
            factor=factor,
            first=srgb_to_linear(part.base_color),
            second=srgb_to_linear(texture.color),
        )
        color_mix.name = "PartColorMix"
        color_mix.location = (300, 200)
        links.new(_mix_output(color_mix, "RGBA"), principled.inputs["Base Color"])

        roughness_mix = _mix(
            nodes,
            links,
            data_type="FLOAT",
            factor=factor,
            first=part.roughness,
            second=texture.roughness,
        )
        roughness_mix.name = "PartRoughnessMix"
        roughness_mix.location = (300, 0)
        links.new(_mix_output(roughness_mix, "VALUE"), principled.inputs["Roughness"])

        bump = nodes.new("ShaderNodeBump")
        bump.name = "PartRelief"
        bump.location = (300, -250)
        _set_default(bump, "Strength", 1.0)
        _set_default(bump, "Distance", texture.relief_m)
        links.new(height, bump.inputs["Height"])
        links.new(bump.outputs["Normal"], principled.inputs["Normal"])

    material["shapeforge_part_material"] = json.dumps(part.to_dict(), sort_keys=True)


def assign_part_material(obj: bpy.types.Object, material: bpy.types.Material) -> None:
    """Assign a material to a mesh object, replacing its first slot."""
    if obj.type != "MESH" or obj.data is None:
        raise RuntimeError(f"object {obj.name!r} is not a mesh")
    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)


def bind_pattern_coordinates(obj: Any, material: Any, coordinates: Sequence[Sequence[float]]) -> None:
    """Carry prototype-space metre coordinates through realization and UV baking."""
    attr = obj.data.attributes.new("sf_pattern_m", "FLOAT_VECTOR", "POINT")
    for value, point in zip(attr.data, coordinates, strict=True):
        value.vector = point
    tree = material.node_tree
    previous = tree.nodes.get("PartObjectCoordinates")
    if previous is None:
        return
    source = tree.nodes.new("ShaderNodeAttribute")
    source.location = previous.location
    source.attribute_name = attr.name
    for link in list(previous.outputs["Object"].links):
        tree.links.new(source.outputs["Vector"], link.to_socket)
    if not previous.outputs["Normal"].links:
        tree.nodes.remove(previous)


def bind_profile_coordinates(obj: Any, profile_uvs: Sequence[Sequence[float]]) -> None:
    """Attach metric parametric profile coordinates (``sf_profile_uv``) to a mesh."""
    mesh = obj.data
    existing = mesh.attributes.get(PROFILE_ATTR_NAME)
    if existing is not None:
        mesh.attributes.remove(existing)
    if len(profile_uvs) == len(mesh.loops):
        domain = "CORNER"
    elif len(profile_uvs) == len(mesh.vertices):
        domain = "POINT"
    else:
        raise ValueError(
            f"profile_uvs length ({len(profile_uvs)}) must match loops ({len(mesh.loops)}) "
            f"or vertices ({len(mesh.vertices)})"
        )
    attr = mesh.attributes.new(PROFILE_ATTR_NAME, "FLOAT_VECTOR", domain)
    for item, coord in zip(attr.data, profile_uvs, strict=True):
        item.vector = (float(coord[0]), float(coord[1]), float(coord[2]) if len(coord) >= 3 else 0.0)


def apply_seams(obj: Any, seams: Sequence[Sequence[int]]) -> int:
    """Mark explicit planned UV seams on a Blender mesh so .blend retains them."""
    mesh = obj.data
    edge_lookup = {
        (min(edge.vertices[0], edge.vertices[1]), max(edge.vertices[0], edge.vertices[1])): edge
        for edge in mesh.edges
    }
    marked = 0
    for pair in seams:
        key = (min(int(pair[0]), int(pair[1])), max(int(pair[0]), int(pair[1])))
        edge = edge_lookup.get(key)
        if edge is not None:
            edge.use_seam = True
            marked += 1
    return marked


def material_node_types(material: bpy.types.Material) -> list[str]:
    """Return sorted node type names for diagnostics and tests."""
    if material.node_tree is None:
        return []
    return sorted(node.bl_idname for node in material.node_tree.nodes)


# ─── Bake and export ────────────────────────────────────────────────────────


def _linear_to_hex(rgba: Sequence[float]) -> str:
    def _to_srgb(v: float) -> int:
        clamped = max(0.0, min(1.0, float(v)))
        srgb = 12.92 * clamped if clamped <= 0.0031308 else 1.055 * (clamped ** (1.0 / 2.4)) - 0.055
        return max(0, min(255, round(srgb * 255)))

    return f"#{_to_srgb(rgba[0]):02x}{_to_srgb(rgba[1]):02x}{_to_srgb(rgba[2]):02x}"


def _graph_spec_summary(material: bpy.types.Material) -> tuple[PartMaterial, Any]:
    """Build a PartMaterial compatibility summary for an F22 MaterialGraph material."""
    from shapeforge.blender.material_graph import graph_from_material
    from shapeforge.part_materials import Noise, PartTexture

    graph = graph_from_material(material)
    if graph is None:
        raise ValueError(f"material {material.name!r} is not a ShapeForge part material")

    bc = graph.outputs.get("base_color")
    rg = graph.outputs.get("roughness")
    mt = graph.outputs.get("metallic")
    nm = graph.outputs.get("normal")

    base_hex = _linear_to_hex(bc.constant_value) if (bc and bc.is_constant and bc.constant_value) else "#808080"
    rough_val = float(rg.constant_value) if (rg and rg.is_constant and rg.constant_value is not None) else 0.5
    metal_val = float(mt.constant_value) if (mt and mt.is_constant and mt.constant_value is not None) else 0.0

    # Pure constant MaterialGraph exports scalar PBR factors only (no redundant textures!).
    if not graph.needs_bake_textures:
        return PartMaterial(base_color=base_hex, roughness=rough_val, metallic=metal_val, texture=None), graph

    has_normal = nm is not None and not nm.is_constant
    summary_tex = PartTexture(
        pattern=Noise(scale_m=(0.1, 0.1, 0.1)),
        color=base_hex,
        roughness=rough_val,
        relief_m=0.002 if has_normal else 0.0,
    )
    return PartMaterial(base_color=base_hex, roughness=rough_val, metallic=metal_val, texture=summary_tex), graph


def _part_spec(material: bpy.types.Material) -> PartMaterial:
    payload = material.get("shapeforge_part_material")
    if isinstance(payload, str):
        try:
            return parse_part_material(json.loads(payload))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"material {material.name!r} has invalid part metadata: {exc}") from exc
    if isinstance(material.get("shapeforge_material_graph"), str):
        return _graph_spec_summary(material)[0]
    raise ValueError(f"material {material.name!r} is not a ShapeForge part material")


def _select_only(objects: Sequence[bpy.types.Object]) -> None:
    for obj in bpy.data.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def _ensure_bake_uvs(obj: bpy.types.Object) -> tuple[str, str | None, bool]:
    """Select the pre-packed F21 bake UV layer or unwrap a fresh non-overlapping bake layer.

    Returns ``(layer_name, previous_active_name, created_temporary)``.
    """
    mesh = obj.data
    if not mesh.polygons:
        raise ValueError(f"object {obj.name!r} has no faces to unwrap")

    previous_active = mesh.uv_layers.active.name if mesh.uv_layers.active is not None else None
    precomputed = mesh.uv_layers.get(BAKE_UV_LAYER_NAME)
    if precomputed is not None and len(precomputed.data) == len(mesh.loops):
        mesh.uv_layers.active = precomputed
        return BAKE_UV_LAYER_NAME, previous_active, False

    layer_name = f"{UV_LAYER_PREFIX}{uuid.uuid4().hex[:8]}"
    layer = mesh.uv_layers.new(name=layer_name)
    mesh.uv_layers.active = layer
    has_seams = any(edge.use_seam for edge in mesh.edges)

    try:
        _select_only([obj])
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.mesh.select_all(action="SELECT")
            if has_seams:
                bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=UV_ISLAND_MARGIN)
            else:
                bpy.ops.uv.smart_project(
                    angle_limit=math.radians(66.0),
                    island_margin=UV_ISLAND_MARGIN,
                    area_weight=0.0,
                    correct_aspect=True,
                    scale_to_bounds=False,
                )
        except Exception as exc:
            raise RuntimeError(f"UV unwrap failed for {obj.name!r}: {exc}") from exc
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        layer = mesh.uv_layers.get(layer_name)
        if layer is None:
            raise RuntimeError(f"UV projection for {obj.name!r} did not create {layer_name!r}")
        _normalize_uvs(obj, layer)
        return layer_name, previous_active, True
    except Exception:
        _remove_uv_layer(obj, layer_name, previous_active)
        raise


def _normalize_uvs(obj: bpy.types.Object, layer: bpy.types.MeshUVLoopLayer) -> None:
    coordinates = [loop.uv.copy() for loop in layer.data]
    if not coordinates:
        raise RuntimeError(f"UV projection for {obj.name!r} produced no loops")
    min_u = min(uv.x for uv in coordinates)
    max_u = max(uv.x for uv in coordinates)
    min_v = min(uv.y for uv in coordinates)
    max_v = max(uv.y for uv in coordinates)
    span = max(max_u - min_u, max_v - min_v)
    if span <= 1e-9:
        raise RuntimeError(f"UV projection for {obj.name!r} collapsed to a point")

    scale = (1.0 - 2.0 * _UV_PADDING) / span
    for loop, uv in zip(layer.data, coordinates):
        loop.uv = (
            (uv.x - min_u) * scale + _UV_PADDING,
            (uv.y - min_v) * scale + _UV_PADDING,
        )


def _new_bake_image(
    obj: bpy.types.Object, suffix: str, colorspace: str, resolution: int = BAKE_RESOLUTION,
) -> bpy.types.Image:
    image = bpy.data.images.new(
        f"__sf_bake_{obj.name}_{suffix}_{uuid.uuid4().hex[:6]}",
        resolution,
        resolution,
        alpha=False,
        float_buffer=False,
    )
    image.colorspace_settings.name = colorspace
    image.generated_color = (0.0, 0.0, 0.0, 1.0)
    return image


def _retarget_to_emission(work: bpy.types.Material, socket_name: str) -> None:
    tree = work.node_tree
    output = _find_node(tree, "ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")

    # Support F22 ShaderNodeGroup materials directly via their named typed output sockets.
    group_node = tree.nodes.get("SF_MaterialGraph")
    if group_node is not None and group_node.bl_idname == "ShaderNodeGroup":
        out_sock = group_node.outputs.get(socket_name)
        if out_sock is None:
            raise RuntimeError(f"F22 material group has no output socket {socket_name!r}")
        tree.links.new(out_sock, emission.inputs["Color"])
    else:
        principled = _find_node(tree, "ShaderNodeBsdfPrincipled")
        source = principled.inputs[socket_name]
        if source.is_linked:
            tree.links.new(source.links[0].from_socket, emission.inputs["Color"])
        else:
            value = source.default_value
            if hasattr(value, "__len__"):
                emission.inputs["Color"].default_value = tuple(value)
            else:
                emission.inputs["Color"].default_value = (value, value, value, 1.0)

    for link in list(output.inputs["Surface"].links):
        tree.links.remove(link)
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])


def _bake(
    obj: bpy.types.Object,
    source_material: bpy.types.Material,
    image: bpy.types.Image,
    bake_type: str,
    *,
    emission_socket: str | None = None,
) -> None:
    work = source_material.copy()
    work.name = f"__sf_bake_material_{uuid.uuid4().hex[:8]}"
    try:
        if emission_socket is not None:
            _retarget_to_emission(work, emission_socket)
        target = work.node_tree.nodes.new("ShaderNodeTexImage")
        target.image = image
        work.node_tree.nodes.active = target

        obj.data.materials.clear()
        obj.data.materials.append(work)
        _select_only([obj])
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        arguments: dict[str, Any] = {
            "type": bake_type,
            "margin": BAKE_MARGIN_PX,
            "use_clear": True,
        }
        if bake_type == "NORMAL":
            arguments["normal_space"] = "TANGENT"
        # Object coordinates are local, and normal baking must not inherit the
        # preview layout's rotation/scale. Bake every object at identity.
        matrix = obj.matrix_world.copy()
        try:
            obj.matrix_world = Matrix.Identity(4)
            bpy.ops.object.bake(**arguments)
        except Exception as exc:
            raise RuntimeError(f"{bake_type.lower()} bake failed for {obj.name!r}: {exc}") from exc
        finally:
            obj.matrix_world = matrix
    finally:
        obj.data.materials.clear()
        bpy.data.materials.remove(work, do_unlink=True)

    image.pack()


def _preview_material(
    obj: bpy.types.Object,
    part: PartMaterial,
    *,
    base_image: bpy.types.Image | None,
    roughness_image: bpy.types.Image | None,
    normal_image: bpy.types.Image | None,
    uv_layer: str | None,
    metallic_image: bpy.types.Image | None = None,
) -> bpy.types.Material:
    material = bpy.data.materials.new(f"{obj.name}_baked")
    try:
        material.use_nodes = True
        tree = material.node_tree
        nodes = tree.nodes
        links = tree.links
        nodes.clear()

        output = nodes.new("ShaderNodeOutputMaterial")
        output.location = (800, 0)
        principled = nodes.new("ShaderNodeBsdfPrincipled")
        principled.location = (500, 0)
        links.new(principled.outputs["BSDF"], output.inputs["Surface"])
        _set_default(principled, "Metallic", part.metallic)
        _set_default(principled, "Roughness", part.roughness)
        _set_default(principled, "Base Color", srgb_to_linear(part.base_color))

        uv_node = None
        if uv_layer is not None and any(img is not None for img in (base_image, roughness_image, normal_image)):
            uv_node = nodes.new("ShaderNodeUVMap")
            uv_node.uv_map = uv_layer
            uv_node.location = (-300, 0)

        if base_image is not None:
            node = nodes.new("ShaderNodeTexImage")
            node.image = base_image
            node.interpolation = "Linear"
            node.extension = "EXTEND"
            if uv_node is not None:
                links.new(uv_node.outputs["UV"], node.inputs["Vector"])
            links.new(node.outputs["Color"], principled.inputs["Base Color"])

        if roughness_image is not None:
            node = nodes.new("ShaderNodeTexImage")
            node.image = roughness_image
            node.interpolation = "Linear"
            node.extension = "EXTEND"
            if uv_node is not None:
                links.new(uv_node.outputs["UV"], node.inputs["Vector"])
            links.new(node.outputs["Color"], principled.inputs["Roughness"])

        if metallic_image is not None:
            node = nodes.new("ShaderNodeTexImage")
            node.image = metallic_image
            node.interpolation = "Linear"
            node.extension = "EXTEND"
            if uv_node is not None:
                links.new(uv_node.outputs["UV"], node.inputs["Vector"])
            links.new(node.outputs["Color"], principled.inputs["Metallic"])

        if normal_image is not None and uv_layer is not None:
            node = nodes.new("ShaderNodeTexImage")
            node.image = normal_image
            node.interpolation = "Linear"
            node.extension = "EXTEND"
            if uv_node is not None:
                links.new(uv_node.outputs["UV"], node.inputs["Vector"])
            normal = nodes.new("ShaderNodeNormalMap")
            normal.space = "TANGENT"
            normal.uv_map = uv_layer
            links.new(node.outputs["Color"], normal.inputs["Color"])
            links.new(normal.outputs["Normal"], principled.inputs["Normal"])

        return material
    except Exception:
        bpy.data.materials.remove(material, do_unlink=True)
        raise


def _detect_udim_slots(obj: bpy.types.Object, uv_layer_name: str) -> list[dict[str, Any]]:
    """Group polygons into UDIM tiles from ``uv_layer_name``; reject faces straddling tiles."""
    mesh = obj.data
    layer = mesh.uv_layers.get(uv_layer_name)
    if layer is None:
        return []
    tile_polys: dict[int, list[int]] = defaultdict(list)
    eps = 1e-5
    for poly in mesh.polygons:
        uvs = [layer.data[li].uv for li in poly.loop_indices]
        cu = sum(uv.x for uv in uvs) / len(uvs)
        cv = sum(uv.y for uv in uvs) / len(uvs)
        tu = math.floor(cu + eps)
        tv = math.floor(cv + eps)
        if tu < 0 or tu >= 10 or tv < 0 or tv >= 10:
            raise ValueError(f"object {obj.name!r} polygon {poly.index} UV lies outside valid UDIM tiles")
        for uv in uvs:
            if not (tu - eps <= uv.x <= tu + 1.0 + eps and tv - eps <= uv.y <= tv + 1.0 + eps):
                raise ValueError(f"object {obj.name!r} polygon {poly.index} straddles a UDIM tile boundary")
        tile_polys[1001 + tu + 10 * tv].append(poly.index)
    slots: list[dict[str, Any]] = []
    for slot_index, tile in enumerate(sorted(tile_polys)):
        tu, tv = (tile - 1001) % 10, (tile - 1001) // 10
        slots.append({
            "slot_index": slot_index,
            "udim_tile": tile,
            "tile_u": tu,
            "tile_v": tv,
            "material_name": f"{obj.name}_baked_udim_{tile}" if len(tile_polys) > 1 else f"{obj.name}_baked",
            "polygons": tile_polys[tile],
            "uv_offset": [-float(tu), -float(tv)],
        })
    return slots


def _assign_slot_polygons(obj: bpy.types.Object, slots: Sequence[Mapping[str, Any]]) -> None:
    """Assign each polygon's ``material_index`` after ``mesh.materials`` has been populated.

    Blender resets ``polygon.material_index`` to 0 whenever ``mesh.materials.clear()`` runs,
    so slot indices must be applied after every material-list replacement.
    """
    polygons = obj.data.polygons
    for slot in slots:
        slot_idx = int(slot["slot_index"])
        for poly_idx in slot["polygons"]:
            polygons[poly_idx].material_index = slot_idx


def _bake_multi_slot(
    obj: bpy.types.Object,
    source_material: bpy.types.Material,
    slot_images: Sequence[bpy.types.Image],
    slots: Sequence[Mapping[str, Any]],
    bake_type: str,
    *,
    emission_socket: str | None = None,
) -> None:
    """Bake one channel across multiple UDIM material slots in a single Cycles pass."""
    works: list[bpy.types.Material] = []
    try:
        obj.data.materials.clear()
        for idx, image in enumerate(slot_images):
            work = source_material.copy()
            work.name = f"__sf_bake_slot_{idx}_{uuid.uuid4().hex[:8]}"
            if emission_socket is not None:
                _retarget_to_emission(work, emission_socket)
            target = work.node_tree.nodes.new("ShaderNodeTexImage")
            target.image = image
            work.node_tree.nodes.active = target
            works.append(work)
            obj.data.materials.append(work)
        _assign_slot_polygons(obj, slots)

        _select_only([obj])
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        arguments: dict[str, Any] = {
            "type": bake_type,
            "margin": BAKE_MARGIN_PX,
            "use_clear": True,
        }
        if bake_type == "NORMAL":
            arguments["normal_space"] = "TANGENT"
        matrix = obj.matrix_world.copy()
        try:
            obj.matrix_world = Matrix.Identity(4)
            bpy.ops.object.bake(**arguments)
        except Exception as exc:
            raise RuntimeError(f"{bake_type.lower()} multi-slot bake failed for {obj.name!r}: {exc}") from exc
        finally:
            obj.matrix_world = matrix
    finally:
        obj.data.materials.clear()
        for work in works:
            bpy.data.materials.remove(work, do_unlink=True)

    for image in slot_images:
        image.pack()


def _bake_preview_material(
    obj: bpy.types.Object,
    source: bpy.types.Material,
    part: PartMaterial,
    resolution: int = BAKE_RESOLUTION,
) -> tuple[
    list[bpy.types.Material],
    list[bpy.types.Image],
    list[str],
    str | None,
    list[dict[str, Any]],
    tuple[str, list[tuple[float, float]]] | None,
]:
    """Build preview material(s), transferring multi-tile UDIM UVs into GLB material slots."""
    images: list[bpy.types.Image] = []
    temp_uv_layers: list[str] = []
    previous_active: str | None = None
    previews: list[bpy.types.Material] = []
    saved_udim_uvs: tuple[str, list[tuple[float, float]]] | None = None
    try:
        if part.texture is None:
            preview = _preview_material(
                obj,
                part,
                base_image=None,
                roughness_image=None,
                normal_image=None,
                uv_layer=None,
            )
            return [preview], [], [], None, [], None

        uv_layer, previous_active, created_uv = _ensure_bake_uvs(obj)
        if created_uv:
            temp_uv_layers.append(uv_layer)

        # For F22 MaterialGraph materials, also bake Metallic when it varies spatially (e.g. chipped paint).
        bake_metallic = False
        if isinstance(source.get("shapeforge_material_graph"), str):
            from shapeforge.blender.material_graph import graph_from_material

            src_graph = graph_from_material(source)
            if src_graph is not None:
                mt_out = src_graph.outputs.get("metallic")
                bake_metallic = mt_out is not None and not mt_out.is_constant

        slots = _detect_udim_slots(obj, uv_layer)
        if len(slots) <= 1:
            base_image = _new_bake_image(obj, "basecolor", "sRGB", resolution)
            images.append(base_image)
            _bake(obj, source, base_image, "EMIT", emission_socket="Base Color")

            roughness_image = _new_bake_image(obj, "roughness", "Non-Color", resolution)
            images.append(roughness_image)
            _bake(obj, source, roughness_image, "EMIT", emission_socket="Roughness")

            metallic_image = None
            if bake_metallic:
                metallic_image = _new_bake_image(obj, "metallic", "Non-Color", resolution)
                images.append(metallic_image)
                _bake(obj, source, metallic_image, "EMIT", emission_socket="Metallic")

            normal_image = None
            if part.texture.relief_m > 0.0:
                normal_image = _new_bake_image(obj, "normal", "Non-Color", resolution)
                images.append(normal_image)
                _bake(obj, source, normal_image, "NORMAL")

            preview = _preview_material(
                obj,
                part,
                base_image=base_image,
                roughness_image=roughness_image,
                normal_image=normal_image,
                uv_layer=uv_layer,
                metallic_image=metallic_image,
            )
            previews.append(preview)
            slot_summary = [
                {
                    "slot_index": 0,
                    "udim_tile": slots[0]["udim_tile"] if slots else 1001,
                    "material_name": preview.name,
                    "face_count": len(obj.data.polygons),
                    "uv_offset": [0.0, 0.0],
                    "atlas_size": resolution,
                }
            ]
            return previews, images, temp_uv_layers, previous_active, slot_summary, None

        # Multi-tile UDIM -> GLB slot transfer: remap the bake UV layer in-place into [0, 1]^2
        # so glTF TEXCOORD_0 stays strictly in [0, 1]^2 for every slot, and restore original UDIM
        # coordinates losslessly in the caller's finally block.
        mesh = obj.data
        src_uv = mesh.uv_layers[uv_layer]
        saved_udim_uvs = (uv_layer, [(float(item.uv.x), float(item.uv.y)) for item in src_uv.data])
        for slot in slots:
            tu, tv = slot["tile_u"], slot["tile_v"]
            for poly_idx in slot["polygons"]:
                poly = mesh.polygons[poly_idx]
                for li in poly.loop_indices:
                    uv = src_uv.data[li].uv
                    src_uv.data[li].uv = (max(0.0, min(1.0, uv.x - tu)), max(0.0, min(1.0, uv.y - tv)))
        mesh.uv_layers.active = src_uv
        src_uv.active_render = True

        base_images = [_new_bake_image(obj, f"udim{s['udim_tile']}_base", "sRGB", resolution) for s in slots]
        images.extend(base_images)
        _bake_multi_slot(obj, source, base_images, slots, "EMIT", emission_socket="Base Color")

        rough_images = [_new_bake_image(obj, f"udim{s['udim_tile']}_rough", "Non-Color", resolution) for s in slots]
        images.extend(rough_images)
        _bake_multi_slot(obj, source, rough_images, slots, "EMIT", emission_socket="Roughness")

        normal_images: list[bpy.types.Image | None]
        if part.texture.relief_m > 0.0:
            n_imgs = [_new_bake_image(obj, f"udim{s['udim_tile']}_normal", "Non-Color", resolution) for s in slots]
            images.extend(n_imgs)
            _bake_multi_slot(obj, source, n_imgs, slots, "NORMAL")
            normal_images = list(n_imgs)
        else:
            normal_images = [None] * len(slots)

        slot_summary = []
        for slot, b_img, r_img, n_img in zip(slots, base_images, rough_images, normal_images, strict=True):
            preview = _preview_material(
                obj,
                part,
                base_image=b_img,
                roughness_image=r_img,
                normal_image=n_img,
                uv_layer=uv_layer,
            )
            preview.name = slot["material_name"]
            previews.append(preview)
            slot_summary.append({
                "slot_index": slot["slot_index"],
                "udim_tile": slot["udim_tile"],
                "material_name": preview.name,
                "face_count": len(slot["polygons"]),
                "polygons": list(slot["polygons"]),
                "uv_offset": slot["uv_offset"],
                "atlas_size": resolution,
            })
        return previews, images, temp_uv_layers, previous_active, slot_summary, saved_udim_uvs
    except Exception:
        if saved_udim_uvs is not None:
            layer = obj.data.uv_layers.get(saved_udim_uvs[0])
            if layer is not None and len(layer.data) == len(saved_udim_uvs[1]):
                for item, orig_uv in zip(layer.data, saved_udim_uvs[1]):
                    item.uv = orig_uv
        for preview in previews:
            bpy.data.materials.remove(preview, do_unlink=True)
        for image in images:
            bpy.data.images.remove(image, do_unlink=True)
        for layer_name in reversed(temp_uv_layers):
            _remove_uv_layer(obj, layer_name, previous_active)
        if not temp_uv_layers and previous_active is not None:
            restored = obj.data.uv_layers.get(previous_active)
            if restored is not None:
                obj.data.uv_layers.active = restored
        raise


def _remove_uv_layer(obj: bpy.types.Object, layer_name: str | None, previous_active: str | None) -> None:
    if layer_name is not None:
        layer = obj.data.uv_layers.get(layer_name)
        if layer is not None:
            obj.data.uv_layers.remove(layer)
    if previous_active is not None:
        restored = obj.data.uv_layers.get(previous_active)
        if restored is not None:
            obj.data.uv_layers.active = restored


def _read_glb_json(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"glTF":
            raise RuntimeError("Blender did not write a valid binary glTF file")
        version, total = struct.unpack_from("<II", header, 4)
        if version != 2 or total != size:
            raise RuntimeError("unsupported or truncated GLB header")
        while True:
            chunk_header = handle.read(8)
            if len(chunk_header) != 8:
                break
            length, chunk_type = struct.unpack("<II", chunk_header)
            if handle.tell() + length > size:
                raise RuntimeError("truncated GLB chunk")
            if chunk_type == 0x4E4F534A:  # JSON
                return json.loads(handle.read(length))
            handle.seek(length, 1)
    raise RuntimeError("GLB file has no JSON chunk")


def _verify_glb(
    path: Path,
    objects: Sequence[bpy.types.Object],
    parts: Sequence[PartMaterial],
    expected_slots: Mapping[str, int] | None = None,
) -> None:
    """Fail loudly if the exporter dropped a requested channel, slot or wrote sidecars."""
    document = _read_glb_json(path)
    nodes = {node.get("name"): node for node in document.get("nodes", []) if node.get("name")}
    images = document.get("images", [])
    for image in images:
        if "bufferView" not in image:
            label = image.get("name", image.get("uri"))
            raise RuntimeError(f"GLB preview left image {label!r} out of the binary chunk")

    for obj, part in zip(objects, parts):
        node = nodes.get(obj.name)
        if node is None or "mesh" not in node:
            raise RuntimeError(f"GLB preview is missing mesh object {obj.name!r}")
        mesh = document["meshes"][node["mesh"]]
        primitives = mesh.get("primitives") or []
        material_indices = [
            primitive.get("material") for primitive in primitives if primitive.get("material") is not None
        ]
        unique_mats = set(material_indices)
        want_slots = max(1, (expected_slots or {}).get(obj.name, 1))
        if len(unique_mats) != want_slots:
            raise RuntimeError(
                f"GLB preview object {obj.name!r} expected {want_slots} material slot(s), got {len(unique_mats)}"
            )
        texture = part.texture
        for primitive in primitives:
            mat_idx = primitive.get("material")
            if mat_idx is None:
                raise RuntimeError(f"GLB preview object {obj.name!r} has a primitive without material")
            material = document["materials"][mat_idx]
            pbr = material.get("pbrMetallicRoughness", {})
            if texture is not None:
                if "baseColorTexture" not in pbr:
                    raise RuntimeError(f"GLB preview of {obj.name!r} has no baked base-color texture")
                if "metallicRoughnessTexture" not in pbr:
                    raise RuntimeError(f"GLB preview of {obj.name!r} has no baked roughness texture")
                attrs = primitive.get("attributes", {})
                if "TEXCOORD_0" not in attrs:
                    raise RuntimeError(f"GLB preview of {obj.name!r} has no UV coordinates")
                if texture.relief_m > 0.0:
                    if "normalTexture" not in material:
                        raise RuntimeError(f"GLB preview of {obj.name!r} has no baked tangent-space normal")
                    if "TANGENT" not in attrs:
                        raise RuntimeError(f"GLB preview of {obj.name!r} has no post-triangulation TANGENT attribute")
            elif (
                any(key in pbr for key in ("baseColorTexture", "metallicRoughnessTexture"))
                or "normalTexture" in material
            ):
                raise RuntimeError(f"uniform GLB preview of {obj.name!r} unexpectedly carries baked maps")


def _save_scene_state(*, bake: bool) -> dict[str, Any]:
    scene = bpy.context.scene
    state: dict[str, Any] = {
        "selected": [obj for obj in bpy.data.objects if obj.select_get()],
        "active": bpy.context.view_layer.objects.active,
    }
    if bake:
        state.update({
            "engine": scene.render.engine,
            "device": scene.cycles.device,
            "samples": scene.cycles.samples,
            "denoising": scene.cycles.use_denoising,
            "bake_margin": scene.render.bake.margin,
            "bake_target": scene.render.bake.target,
            "bake_clear": scene.render.bake.use_clear,
            "bake_selected_to_active": scene.render.bake.use_selected_to_active,
        })
    return state


def _restore_scene_state(state: dict[str, Any]) -> None:
    if "engine" in state:
        scene = bpy.context.scene
        scene.render.engine = state["engine"]
        scene.cycles.device = state["device"]
        scene.cycles.samples = state["samples"]
        scene.cycles.use_denoising = state["denoising"]
        scene.render.bake.margin = state["bake_margin"]
        scene.render.bake.target = state["bake_target"]
        scene.render.bake.use_clear = state["bake_clear"]
        scene.render.bake.use_selected_to_active = state["bake_selected_to_active"]
    for obj in bpy.data.objects:
        obj.select_set(obj in state["selected"])
    bpy.context.view_layer.objects.active = state["active"]


def _gltf_image_format() -> str:
    """Prefer lossless PNG when the installed exporter exposes it."""
    try:
        prop = bpy.ops.export_scene.gltf.get_rna_type().properties.get("export_image_format")
        if prop is not None and any(item.identifier == "PNG" for item in prop.enum_items):
            return "PNG"
    except Exception:
        pass
    return "AUTO"


def _gltf_supports_prop(name: str) -> bool:
    try:
        return bpy.ops.export_scene.gltf.get_rna_type().properties.get(name) is not None
    except Exception:
        return False


_GLB_EXCLUDED_ROLES = frozenset({
    "cutter", "control", "control_curve", "frame_carrier",
    "proxy", "collision", "cage", "diagnostic", "stage",
})


def _is_excluded_from_glb(obj: bpy.types.Object) -> tuple[bool, str]:
    if bool(obj.get("sf_exclude_glb", False)):
        return True, "sf_exclude_glb=True"
    role = str(obj.get("sf_role", "")).strip().lower()
    if role in _GLB_EXCLUDED_ROLES:
        return True, f"non-visual sf_role={role!r}"
    low = obj.name.strip().lower()
    if low in ("ground", "camera", "keylight", "filllight", "rimlight"):
        return True, f"stage object {obj.name!r}"
    if low.startswith((
        "cutter_", "bool_tool_", "sf_cutter_", "sf_curve_", "col_",
        "collision_", "proxy_", "cage_", "diag_", "debug_", "anchor_", "gizmo_",
    )):
        return True, f"non-visual prefix on {obj.name!r}"
    if low.endswith(("_frames", "_cutter", "_proxy", "_cage", "_control", "_curve")):
        return True, f"non-visual suffix on {obj.name!r}"
    return False, ""


def export_part_materials_glb(
    path: str | Path,
    object_names: Sequence[str],
    *,
    resolution: int = BAKE_RESOLUTION,
    part_resolutions: Mapping[str, int] | None = None,
    device: str = "CPU",
) -> dict[str, Any]:
    """Export a selected set of part meshes as a self-contained preview GLB.

    Textured parts get baked base color, roughness and, when relief is non-zero,
    tangent-space normals at ``part_resolutions[name]`` or ``resolution`` (at
    most ``BAKE_MAX_SIDE``). Multi-tile UDIM bake UVs are mapped cleanly to
    per-tile GLB material slots with ``[0, 1]^2`` UVs and recalculated tangents.
    Uniform parts export constant PBR factors without a bake. Original
    procedural materials and UV layers are restored after export.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or not 1 <= resolution <= BAKE_MAX_SIDE:
        raise ValueError(f"bake resolution must be an integer between 1 and {BAKE_MAX_SIDE}")
    res_overrides: dict[str, int] = {}
    if part_resolutions is not None:
        if not isinstance(part_resolutions, Mapping):
            raise ValueError("part_resolutions must be a mapping")
        for key, value in part_resolutions.items():
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= BAKE_MAX_SIDE:
                raise ValueError(
                    f"part resolution for {key!r} must be an integer between 1 and {BAKE_MAX_SIDE}"
                )
            res_overrides[str(key)] = min(value, resolution)
    destination = Path(path)
    names = list(object_names)
    if not names:
        raise ValueError("objects must not be empty")
    if len(set(names)) != len(names):
        raise ValueError("objects must not contain duplicates")

    objects: list[bpy.types.Object] = []
    parts: list[PartMaterial] = []
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"object not found: {name}")
        if obj.type != "MESH" or obj.data is None:
            raise ValueError(f"object is not a mesh: {name}")
        excluded, excl_reason = _is_excluded_from_glb(obj)
        if excluded:
            raise ValueError(f"refusing to export non-visual object {name!r} to GLB ({excl_reason})")
        materials = [material for material in obj.data.materials if material is not None]
        if len(materials) != 1:
            raise ValueError(f"object {name!r} must have exactly one part material")
        objects.append(obj)
        parts.append(_part_spec(materials[0]))

    originals_by_mesh: dict[str, list[bpy.types.Material | None]] = {}
    original_poly_slots_by_mesh: dict[str, list[int]] = {}
    previews: list[bpy.types.Material] = []
    created_images: list[bpy.types.Image] = []
    uv_cleanup_by_mesh: dict[str, tuple[list[str], str | None]] = {}
    udim_restore_by_mesh: dict[str, tuple[str, list[tuple[float, float]]]] = {}
    baked_mesh_summary: dict[str, tuple[str | None, list[dict[str, Any]], int]] = {}
    reported_uv_layer: dict[str, str | None] = {}
    reported_slots: dict[str, list[dict[str, Any]]] = {}
    used_resolutions: dict[str, int] = {}
    needs_bake = any(part.texture is not None for part in parts)
    state = _save_scene_state(bake=needs_bake)
    prototypes = {}
    bake_device_info: dict[str, Any] = {"requested": str(device or "CPU").upper(), "actual": "CPU", "backend": "CPU"}

    try:
        from .array_nodes import for_export, restore

        for obj in objects:
            if (prototype := for_export(obj)) is not None:
                prototypes[obj.name] = prototype
        # Snapshot originals keyed by mesh datablock AFTER for_export (which may swap in
        # a realized mesh for GN arrays) and BEFORE any bake mutates shared meshes.
        for obj in objects:
            mname = obj.data.name
            if mname not in originals_by_mesh:
                originals_by_mesh[mname] = list(obj.data.materials)
                original_poly_slots_by_mesh[mname] = [poly.material_index for poly in obj.data.polygons]
        if needs_bake:
            scene = bpy.context.scene
            scene.render.engine = "CYCLES"
            req_dev = str(device or "CPU").upper()
            if req_dev in {"METAL", "AUTO"}:
                try:
                    addon = bpy.context.preferences.addons.get("cycles")
                    if addon is None:
                        raise RuntimeError("cycles addon unavailable")
                    prefs = addon.preferences
                    prefs.compute_device_type = "METAL"
                    prefs.get_devices()
                    metal_devs = [d for d in prefs.devices if str(d.type) == "METAL"]
                    if not metal_devs:
                        raise RuntimeError("no Metal devices exposed")
                    for d in prefs.devices:
                        d.use = str(d.type) == "METAL"
                    scene.cycles.device = "GPU"
                    bake_device_info = {
                        "requested": req_dev,
                        "actual": "GPU",
                        "backend": "METAL",
                        "metal_devices": [str(d.name) for d in metal_devs],
                    }
                except Exception as exc:
                    scene.cycles.device = "CPU"
                    bake_device_info = {
                        "requested": req_dev,
                        "actual": "CPU",
                        "backend": "CPU",
                        "fallback_reason": str(exc),
                    }
            else:
                scene.cycles.device = "CPU"
                bake_device_info = {"requested": "CPU", "actual": "CPU", "backend": "CPU"}
            scene.cycles.samples = 1
            scene.cycles.use_denoising = False
            scene.render.bake.margin = BAKE_MARGIN_PX
            scene.render.bake.target = "IMAGE_TEXTURES"
            scene.render.bake.use_clear = True
            scene.render.bake.use_selected_to_active = False

        for obj, part in zip(objects, parts):
            obj_res = res_overrides.get(obj.name, resolution)
            used_resolutions[obj.name] = obj_res
            mname = obj.data.name
            if mname in baked_mesh_summary:
                prev_uv, prev_slots, prev_res = baked_mesh_summary[mname]
                reported_uv_layer[obj.name] = prev_uv
                reported_slots[obj.name] = prev_slots
                used_resolutions[obj.name] = prev_res
                continue
            source = next(material for material in originals_by_mesh[mname] if material is not None)
            obj_previews, images, temp_layers, previous_active, slot_summary, saved_udim = _bake_preview_material(
                obj, source, part, obj_res,
            )
            previews.extend(obj_previews)
            created_images.extend(images)
            uv_cleanup_by_mesh[mname] = (temp_layers, previous_active)
            if saved_udim is not None:
                udim_restore_by_mesh[mname] = saved_udim
            uv_name = (
                obj.data.uv_layers.active.name if (part.texture is not None and obj.data.uv_layers.active) else None
            )
            clean_slots = [
                {k: v for k, v in entry.items() if k != "polygons"} for entry in slot_summary
            ]
            reported_uv_layer[obj.name] = uv_name
            reported_slots[obj.name] = clean_slots
            baked_mesh_summary[mname] = (uv_name, clean_slots, obj_res)
            obj.data.materials.clear()
            for preview in obj_previews:
                obj.data.materials.append(preview)
            if len(obj_previews) > 1 and slot_summary:
                _assign_slot_polygons(obj, slot_summary)

        _select_only(objects)
        gltf_kwargs: dict[str, Any] = {
            "filepath": str(destination),
            "export_format": "GLB",
            "use_selection": True,
            "export_lights": False,
            "export_cameras": False,
            "export_materials": "EXPORT",
            "export_texcoords": True,
            "export_normals": True,
            "export_tangents": True,
            "export_image_format": _gltf_image_format(),
            "export_yup": True,
        }
        if _gltf_supports_prop("export_apply"):
            gltf_kwargs["export_apply"] = True
        bpy.ops.export_scene.gltf(**gltf_kwargs)
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("Blender reported success but did not write the GLB preview")
        expected_slot_counts = {
            obj.name: max(1, len(reported_slots.get(obj.name, ()))) for obj in objects
        }
        _verify_glb(destination, objects, parts, expected_slots=expected_slot_counts)
    finally:
        restored_meshes: set[str] = set()
        for obj in objects:
            mname = obj.data.name
            if mname not in restored_meshes and mname in originals_by_mesh:
                restored_meshes.add(mname)
                obj.data.materials.clear()
                for material in originals_by_mesh[mname]:
                    obj.data.materials.append(material)
                saved_slots = original_poly_slots_by_mesh.get(mname)
                if saved_slots is not None and len(saved_slots) == len(obj.data.polygons):
                    for poly, slot_idx in zip(obj.data.polygons, saved_slots):
                        poly.material_index = slot_idx
                if mname in udim_restore_by_mesh:
                    layer_name, orig_uvs = udim_restore_by_mesh[mname]
                    layer = obj.data.uv_layers.get(layer_name)
                    if layer is not None and len(layer.data) == len(orig_uvs):
                        for item, orig_uv in zip(layer.data, orig_uvs):
                            item.uv = orig_uv
                temp_layers, previous_active = uv_cleanup_by_mesh.get(mname, ([], None))
                for layer_name in reversed(temp_layers):
                    _remove_uv_layer(obj, layer_name, previous_active)
                if not temp_layers and previous_active is not None:
                    _remove_uv_layer(obj, None, previous_active)
            if obj.name in prototypes:
                restore(obj, prototypes[obj.name])
        for preview in previews:
            bpy.data.materials.remove(preview, do_unlink=True)
        for image in created_images:
            bpy.data.images.remove(image, do_unlink=True)
        _restore_scene_state(state)

    return {
        "path": str(destination),
        "resolution": resolution,
        "bake_device": bake_device_info,
        "object_ids": [obj.name for obj in objects],
        "objects": [
            {
                "object_id": obj.name,
                "baked": part.texture is not None,
                "base_color": part.texture is not None,
                "roughness": part.texture is not None,
                "normal": part.texture is not None and part.texture.relief_m > 0.0,
                "uv_layer": reported_uv_layer.get(obj.name),
                "resolution": used_resolutions.get(obj.name, resolution),
                **({"glb_slots": reported_slots[obj.name]} if reported_slots.get(obj.name) else {}),
            }
            for obj, part in zip(objects, parts)
        ],
    }

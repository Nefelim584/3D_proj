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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix

from shapeforge.part_materials import PartMaterial, PartMaterialError, parse_part_material, srgb_to_linear

# One bounded size for every baked map. 512 keeps a preview legible while
# costing ~1 MiB per RGBA map and only seconds per object on the CPU.
BAKE_RESOLUTION = 512
BAKE_MARGIN_PX = 4
BAKE_MAX_SIDE = 512  # Executor ceiling; a recorded scene may only lower it.
UV_ISLAND_MARGIN = 0.02
UV_LAYER_PREFIX = "__sf_bake_uv_"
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
        coordinates = nodes.new("ShaderNodeTexCoord")
        coordinates.name = "PartObjectCoordinates"
        coordinates.location = (-1100, 0)
        object_coordinates = _output(coordinates, "Object")

        if texture.pattern.op == "noise":
            factor, height = _noise_pattern(nodes, links, object_coordinates, texture.pattern)
        elif texture.pattern.op == "bands":
            factor, height = _bands_pattern(nodes, links, object_coordinates, texture.pattern)
        elif texture.pattern.op == "weave":
            factor, height = _weave_pattern(nodes, links, object_coordinates, texture.pattern)
        else:  # parse_part_material already rejects this; keep the failure loud.
            raise PartMaterialError(f"unsupported pattern op {texture.pattern.op!r}")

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
    previous = tree.nodes["PartObjectCoordinates"]
    source = tree.nodes.new("ShaderNodeAttribute")
    source.location = previous.location
    source.attribute_name = attr.name
    for link in list(previous.outputs["Object"].links):
        tree.links.new(source.outputs["Vector"], link.to_socket)
    tree.nodes.remove(previous)


def material_node_types(material: bpy.types.Material) -> list[str]:
    """Return sorted node type names for diagnostics and tests."""
    if material.node_tree is None:
        return []
    return sorted(node.bl_idname for node in material.node_tree.nodes)


# ─── Bake and export ────────────────────────────────────────────────────────


def _part_spec(material: bpy.types.Material) -> PartMaterial:
    payload = material.get("shapeforge_part_material")
    if not isinstance(payload, str):
        raise ValueError(f"material {material.name!r} is not a ShapeForge part material")
    try:
        return parse_part_material(json.loads(payload))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"material {material.name!r} has invalid part metadata: {exc}") from exc


def _select_only(objects: Sequence[bpy.types.Object]) -> None:
    for obj in bpy.data.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def _ensure_bake_uvs(obj: bpy.types.Object) -> tuple[str, str | None]:
    """Create a fresh, packed, non-overlapping UV layer for one object."""
    mesh = obj.data
    if not mesh.polygons:
        raise ValueError(f"object {obj.name!r} has no faces to unwrap")

    previous_active = mesh.uv_layers.active.name if mesh.uv_layers.active is not None else None
    layer_name = f"{UV_LAYER_PREFIX}{uuid.uuid4().hex[:8]}"
    layer = mesh.uv_layers.new(name=layer_name)
    mesh.uv_layers.active = layer

    try:
        _select_only([obj])
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(
                angle_limit=math.radians(66.0),
                island_margin=UV_ISLAND_MARGIN,
                area_weight=0.0,
                correct_aspect=True,
                scale_to_bounds=False,
            )
        except Exception as exc:
            raise RuntimeError(f"smart UV projection failed for {obj.name!r}: {exc}") from exc
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        layer = mesh.uv_layers.get(layer_name)
        if layer is None:
            raise RuntimeError(f"UV projection for {obj.name!r} did not create {layer_name!r}")
        _normalize_uvs(obj, layer)
        return layer_name, previous_active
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
    principled = _find_node(tree, "ShaderNodeBsdfPrincipled")
    output = _find_node(tree, "ShaderNodeOutputMaterial")
    source = principled.inputs[socket_name]

    emission = tree.nodes.new("ShaderNodeEmission")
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

        if base_image is not None:
            node = nodes.new("ShaderNodeTexImage")
            node.image = base_image
            node.interpolation = "Linear"
            node.extension = "EXTEND"
            links.new(node.outputs["Color"], principled.inputs["Base Color"])

        if roughness_image is not None:
            node = nodes.new("ShaderNodeTexImage")
            node.image = roughness_image
            node.interpolation = "Linear"
            node.extension = "EXTEND"
            links.new(node.outputs["Color"], principled.inputs["Roughness"])

        if normal_image is not None and uv_layer is not None:
            node = nodes.new("ShaderNodeTexImage")
            node.image = normal_image
            node.interpolation = "Linear"
            node.extension = "EXTEND"
            normal = nodes.new("ShaderNodeNormalMap")
            normal.space = "TANGENT"
            normal.uv_map = uv_layer
            links.new(node.outputs["Color"], normal.inputs["Color"])
            links.new(normal.outputs["Normal"], principled.inputs["Normal"])

        return material
    except Exception:
        bpy.data.materials.remove(material, do_unlink=True)
        raise


def _bake_preview_material(
    obj: bpy.types.Object,
    source: bpy.types.Material,
    part: PartMaterial,
    resolution: int = BAKE_RESOLUTION,
) -> tuple[bpy.types.Material, list[bpy.types.Image], str | None, str | None]:
    """Build one preview material, cleaning every component if baking fails."""
    images: list[bpy.types.Image] = []
    uv_layer: str | None = None
    previous_active: str | None = None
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
            return preview, [], None, None

        uv_layer, previous_active = _ensure_bake_uvs(obj)

        base_image = _new_bake_image(obj, "basecolor", "sRGB", resolution)
        images.append(base_image)
        _bake(obj, source, base_image, "EMIT", emission_socket="Base Color")

        roughness_image = _new_bake_image(obj, "roughness", "Non-Color", resolution)
        images.append(roughness_image)
        _bake(obj, source, roughness_image, "EMIT", emission_socket="Roughness")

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
        )
        return preview, images, uv_layer, previous_active
    except Exception:
        for image in images:
            bpy.data.images.remove(image, do_unlink=True)
        _remove_uv_layer(obj, uv_layer, previous_active)
        raise


def _remove_uv_layer(obj: bpy.types.Object, layer_name: str | None, previous_active: str | None) -> None:
    if layer_name is None:
        return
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


def _verify_glb(path: Path, objects: Sequence[bpy.types.Object], parts: Sequence[PartMaterial]) -> None:
    """Fail loudly if the exporter dropped a requested channel or wrote sidecars."""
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
        material_indices = {primitive.get("material") for primitive in primitives}
        material_indices.discard(None)
        if len(material_indices) != 1:
            raise RuntimeError(f"GLB preview object {obj.name!r} has no single material")
        material = document["materials"][material_indices.pop()]
        pbr = material.get("pbrMetallicRoughness", {})
        texture = part.texture
        if texture is not None:
            if "baseColorTexture" not in pbr:
                raise RuntimeError(f"GLB preview of {obj.name!r} has no baked base-color texture")
            if "metallicRoughnessTexture" not in pbr:
                raise RuntimeError(f"GLB preview of {obj.name!r} has no baked roughness texture")
            for primitive in primitives:
                if "TEXCOORD_0" not in primitive.get("attributes", {}):
                    raise RuntimeError(f"GLB preview of {obj.name!r} has no UV coordinates")
            if texture.relief_m > 0.0 and "normalTexture" not in material:
                raise RuntimeError(f"GLB preview of {obj.name!r} has no baked tangent-space normal")
        elif any(key in pbr for key in ("baseColorTexture", "metallicRoughnessTexture")) or "normalTexture" in material:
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


def export_part_materials_glb(
    path: str | Path, object_names: Sequence[str], *, resolution: int = BAKE_RESOLUTION,
) -> dict[str, Any]:
    """Export a selected set of part meshes as a self-contained preview GLB.

    Textured parts get baked base color, roughness and, when relief is non-zero,
    tangent-space normals at ``resolution`` (at most ``BAKE_MAX_SIDE``). Uniform
    parts export constant PBR factors without a bake. Original procedural
    materials are restored after export.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or not 1 <= resolution <= BAKE_MAX_SIDE:
        raise ValueError(f"bake resolution must be an integer between 1 and {BAKE_MAX_SIDE}")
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
        materials = [material for material in obj.data.materials if material is not None]
        if len(materials) != 1:
            raise ValueError(f"object {name!r} must have exactly one part material")
        objects.append(obj)
        parts.append(_part_spec(materials[0]))

    originals = {obj.name: list(obj.data.materials) for obj in objects}
    previews: list[bpy.types.Material] = []
    created_images: list[bpy.types.Image] = []
    uv_layers: dict[str, tuple[str | None, str | None]] = {}
    needs_bake = any(part.texture is not None for part in parts)
    state = _save_scene_state(bake=needs_bake)
    prototypes = {}

    try:
        from .array_nodes import for_export, restore

        for obj in objects:
            if (prototype := for_export(obj)) is not None:
                prototypes[obj.name] = prototype
        if needs_bake:
            scene = bpy.context.scene
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
            scene.cycles.samples = 1
            scene.cycles.use_denoising = False
            scene.render.bake.margin = BAKE_MARGIN_PX
            scene.render.bake.target = "IMAGE_TEXTURES"
            scene.render.bake.use_clear = True
            scene.render.bake.use_selected_to_active = False

        for obj, part in zip(objects, parts):
            source = next(material for material in obj.data.materials if material is not None)
            preview, images, uv_layer, previous_active = _bake_preview_material(obj, source, part, resolution)
            previews.append(preview)
            created_images.extend(images)
            uv_layers[obj.name] = (uv_layer, previous_active)
            obj.data.materials.clear()
            obj.data.materials.append(preview)

        _select_only(objects)
        bpy.ops.export_scene.gltf(
            filepath=str(destination),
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
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("Blender reported success but did not write the GLB preview")
        _verify_glb(destination, objects, parts)
    finally:
        for obj in objects:
            obj.data.materials.clear()
            for material in originals[obj.name]:
                obj.data.materials.append(material)
            uv_layer, previous_active = uv_layers.get(obj.name, (None, None))
            _remove_uv_layer(obj, uv_layer, previous_active)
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
        "object_ids": [obj.name for obj in objects],
        "objects": [
            {
                "object_id": obj.name,
                "baked": part.texture is not None,
                "base_color": part.texture is not None,
                "roughness": part.texture is not None,
                "normal": part.texture is not None and part.texture.relief_m > 0.0,
                "uv_layer": uv_layers.get(obj.name, (None, None))[0],
            }
            for obj, part in zip(objects, parts)
        ],
    }

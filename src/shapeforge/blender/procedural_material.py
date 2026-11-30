"""Build procedural Principled shader node trees for wood, bark, stone, grass."""

from __future__ import annotations

import bpy

from shapeforge.procedural_materials import ProceduralMaterialSpec


def _input(node: bpy.types.Node, *names: str):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            return socket
    raise RuntimeError(f"node {node.bl_idname!r} has none of inputs {names!r}")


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


def _ramp(material: bpy.types.Material, spec: ProceduralMaterialSpec):
    ramp = material.node_tree.nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    first, last = elements[0], elements[-1]
    first.position = 0.15
    first.color = tuple(spec.base_color)
    last.position = 0.85
    last.color = tuple(spec.secondary_color)
    if len(elements) == 2:
        middle = elements.new(0.5)
        middle.color = tuple(
            (low + high) / 2 for low, high in zip(spec.base_color, spec.secondary_color)
        )
    return ramp


def create_procedural_material(spec: ProceduralMaterialSpec) -> bpy.types.Material:
    """Create a material whose Base Color, roughness, and bump are procedural."""
    material = bpy.data.materials.new(spec.name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (700, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (450, 0)
    _set_default(bsdf, "Roughness", spec.roughness)
    _set_default(bsdf, "Metallic", 0.0)
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (-900, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    _set_default(mapping, "Scale", (1.0, 1.0, 1.0))
    links.new(_output(coordinates, "Generated"), mapping.inputs["Vector"])

    bump = nodes.new("ShaderNodeBump")
    bump.location = (250, -250)
    _set_default(bump, "Strength", spec.bump_strength)
    links.new(bump.outputs["Normal"], _input(bsdf, "Normal"))

    pattern_node: bpy.types.Node
    color_ramp = _ramp(material, spec)
    color_ramp.location = (100, 150)

    if spec.kind == "wood":
        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-500, 250)
        _set_default(noise, "Scale", max(2.0, spec.scale * 2.0))
        _set_default(noise, "Detail", spec.detail)
        _set_default(noise, "Roughness", 0.55)
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

        wave = nodes.new("ShaderNodeTexWave")
        wave.location = (-250, 150)
        for attribute, value in (
            ("wave_type", "BANDS"),
            ("bands_direction", "X"),
            ("wave_profile", "SIN"),
        ):
            if hasattr(wave, attribute):
                try:
                    setattr(wave, attribute, value)
                except (TypeError, ValueError):
                    pass
        _set_default(wave, "Scale", spec.scale)
        _set_default(wave, "Distortion", spec.distortion)
        _set_default(wave, "Detail", spec.detail)
        _set_default(wave, "Detail Scale", 1.0)
        _set_default(wave, "Detail Roughness", 0.5)
        links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
        links.new(_output(wave, "Fac", "Factor"), color_ramp.inputs["Fac"])
        links.new(_output(noise, "Fac", "Factor"), bump.inputs["Height"])
        pattern_node = wave
    elif spec.kind == "stone":
        voronoi = nodes.new("ShaderNodeTexVoronoi")
        voronoi.location = (-250, 150)
        for attribute, value in (("feature", "F1"), ("distance", "EUCLIDEAN")):
            if hasattr(voronoi, attribute):
                try:
                    setattr(voronoi, attribute, value)
                except (TypeError, ValueError):
                    pass
        _set_default(voronoi, "Scale", spec.scale)
        _set_default(voronoi, "Randomness", 1.0)
        links.new(mapping.outputs["Vector"], voronoi.inputs["Vector"])
        links.new(_output(voronoi, "Distance"), color_ramp.inputs["Fac"])
        links.new(_output(voronoi, "Distance"), bump.inputs["Height"])
        pattern_node = voronoi
    else:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-250, 150)
        _set_default(noise, "Scale", spec.scale)
        _set_default(noise, "Detail", spec.detail)
        _set_default(noise, "Roughness", 0.55)
        _set_default(noise, "Distortion", spec.distortion)
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
        links.new(_output(noise, "Fac", "Factor"), color_ramp.inputs["Fac"])
        links.new(_output(noise, "Fac", "Factor"), bump.inputs["Height"])
        pattern_node = noise

    pattern_node.location = (0, 0)
    links.new(color_ramp.outputs["Color"], _input(bsdf, "Base Color"))
    material["shapeforge_procedural"] = {
        "kind": spec.kind,
        "version": spec.version,
        "seed": spec.seed,
        "spec": spec.to_dict(),
    }
    return material


def assign_material(obj: bpy.types.Object, material: bpy.types.Material) -> None:
    if obj.type != "MESH":
        raise RuntimeError(f"object {obj.name!r} is not a mesh")
    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)


def material_node_types(material: bpy.types.Material) -> list[str]:
    if material.node_tree is None:
        return []
    return sorted(node.bl_idname for node in material.node_tree.nodes)

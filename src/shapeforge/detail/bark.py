"""Bark displacement via Geometry Nodes."""

from __future__ import annotations

import bpy


def _create_bark_node_group() -> bpy.types.NodeTree:
    """Create or get the bark displacement node group."""
    name = "SF_BarkDisplacement"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    
    gn = bpy.data.node_groups.new(name, "GeometryNodeTree")
    nodes = gn.nodes
    links = gn.links
    nodes.clear()
    
    # Interface
    inp = nodes.new("NodeGroupInput")
    out = nodes.new("NodeGroupOutput")
    inp.location = (-600, 0)
    out.location = (600, 0)
    gn.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    gn.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gn.interface.new_socket("Scale", in_out='INPUT', socket_type='NodeSocketFloat')
    gn.interface.new_socket("Detail", in_out='INPUT', socket_type='NodeSocketFloat')
    gn.interface.new_socket("Strength", in_out='INPUT', socket_type='NodeSocketFloat')
    
    # Set defaults
    gn.interface.items_tree["Scale"].default_value = 50.0
    gn.interface.items_tree["Detail"].default_value = 8.0
    gn.interface.items_tree["Strength"].default_value = 0.02
    
    # Nodes
    pos = nodes.new("GeometryNodeInputPosition")
    pos.location = (-400, 200)
    
    normal = nodes.new("GeometryNodeInputNormal")
    normal.location = (-400, 0)
    
    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-200, 200)
    noise.noise_dimensions = '4D'
    
    # Scale the position for noise
    scale_vec = nodes.new("ShaderNodeVectorMath")
    scale_vec.operation = "MULTIPLY"
    scale_vec.location = (-400, 100)
    
    links = gn.links
    links.new(gn.nodes["Group Input"].outputs["Scale"], scale_vec.inputs[1])
    links.new(pos.outputs["Position"], scale_vec.inputs[0])
    links.new(scale_vec.outputs["Vector"], noise.inputs["Vector"])
    links.new(gn.nodes["Group Input"].outputs["Detail"], noise.inputs["Detail"])
    
    # Use noise as displacement along normal
    disp = nodes.new("ShaderNodeVectorMath")
    disp.operation = "MULTIPLY"
    disp.location = (0, 0)
    
    links.new(noise.outputs["Fac"], disp.inputs[0])
    links.new(normal.outputs["Normal"], disp.inputs[1])
    
    # Strength multiplier
    strength_mul = nodes.new("ShaderNodeVectorMath")
    strength_mul.operation = "MULTIPLY"
    strength_mul.location = (200, 0)
    
    links.new(disp.outputs["Vector"], strength_mul.inputs[0])
    links.new(gn.nodes["Group Input"].outputs["Strength"], strength_mul.inputs[1])
    
    # Set Position
    set_pos = nodes.new("GeometryNodeSetPosition")
    set_pos.location = (400, 0)
    
    links.new(nodes["Group Input"].outputs["Geometry"], set_pos.inputs["Geometry"])
    links.new(strength_mul.outputs["Vector"], set_pos.inputs["Offset"])
    links.new(set_pos.outputs["Geometry"], gn.nodes["Group Output"].inputs["Geometry"])
    
    return gn


def add_bark_displacement(
    obj: bpy.types.Object,
    scale: float = 50.0,
    detail: float = 8.0,
    strength: float = 0.02,
) -> None:
    """Add bark displacement via Geometry Nodes modifier."""
    if obj.type != "MESH":
        return
    
    gn = _create_bark_node_group()
    
    mod = obj.modifiers.new(name="SF_BarkDisplacement", type="NODES")
    mod.node_group = gn
    # Set inputs by socket name (Blender 4.x+ uses IDPropertyGroup)
    # Inputs are ordered: Geometry (Socket_0), Scale (Socket_2), Detail (Socket_3), Strength (Socket_4)
    inputs = mod.properties.inputs
    inputs["Socket_2"] = scale   # Scale
    inputs["Socket_3"] = detail  # Detail
    inputs["Socket_4"] = strength  # Strength
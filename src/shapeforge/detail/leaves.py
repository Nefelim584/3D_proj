"""Leaf instancing on crown layers via Geometry Nodes."""

from __future__ import annotations

import bpy


def _create_leaf_node_group() -> bpy.types.NodeTree:
    """Create or get the leaf instancing node group."""
    name = "SF_LeafInstancing"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    
    gn = bpy.data.node_groups.new("SF_LeafInstancing", "GeometryNodeTree")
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
    gn.interface.new_socket("Density", in_out='INPUT', socket_type='NodeSocketFloat')
    gn.interface.new_socket("Scale", in_out='INPUT', socket_type='NodeSocketFloat')
    gn.interface.new_socket("Randomness", in_out='INPUT', socket_type='NodeSocketFloat')
    gn.interface.new_socket("Leaf Collection", in_out='INPUT', socket_type='NodeSocketObject')
    
    gn.interface.items_tree["Density"].default_value = 10.0
    gn.interface.items_tree["Scale"].default_value = 1.0
    gn.interface.items_tree["Randomness"].default_value = 0.3
    
    nodes = gn.nodes
    links = gn.links
    
    # Distribute Points on Faces
    dist = gn.nodes.new("GeometryNodeDistributePointsOnFaces")
    dist.location = (-400, 200)
    dist.distribute_method = "POISSON"
    links.new(nodes["Group Input"].outputs["Geometry"], dist.inputs["Mesh"])
    links.new(nodes["Group Input"].outputs["Density"], dist.inputs["Density"])
    
    # Random Value for rotation
    rand_rot = nodes.new("FunctionNodeRandomValue")
    rand_rot.data_type = "FLOAT_VECTOR"
    rand_rot.location = (-200, 200)
    links.new(nodes["Group Input"].outputs["Randomness"], rand_rot.inputs["Max"])
    links.new(nodes["Group Input"].outputs["Randomness"], rand_rot.inputs["Min"])
    
    # Random scale
    rand_scale = nodes.new("FunctionNodeRandomValue")
    rand_scale.data_type = "FLOAT"
    rand_scale.location = (-200, 0)
    links.new(nodes["Group Input"].outputs["Randomness"], rand_scale.inputs["Min"])
    links.new(nodes["Group Input"].outputs["Randomness"], rand_scale.inputs["Max"])
    
    # Instance on Points
    inst = nodes.new("GeometryNodeInstanceOnPoints")
    inst.location = (200, 0)
    inst.instance = None  # Will be set by modifier
    links.new(nodes["Distribute Points on Faces"].outputs["Points"], inst.inputs["Points"])
    links.new(nodes["Group Input"].outputs["Scale"], inst.inputs["Scale"])
    
    # Rotation
    rot_euler = nodes.new("ShaderNodeCombineXYZ")
    rot_euler.location = (0, -200)
    links.new(nodes["FunctionNodeRandomValue"].outputs["Value"], rot_euler.inputs["X"])
    links.new(nodes["FunctionNodeRandomValue"].outputs["Value"], rot_euler.inputs["Y"])
    links.new(nodes["FunctionNodeRandomValue"].outputs["Value"], rot_euler.inputs["Z"])
    links.new(rot_euler.outputs["Vector"], inst.inputs["Rotation"])
    
    # Random scale per instance
    scale_combine = nodes.new("ShaderNodeCombineXYZ")
    scale_combine.location = (0, 0)
    links.new(nodes["FunctionNodeRandomValue"].outputs["Value"], scale_combine.inputs["X"])
    links.new(nodes["FunctionNodeRandomValue"].outputs["Value"], scale_combine.inputs["Y"])
    links.new(nodes["FunctionNodeRandomValue"].outputs["Value"], scale_combine.inputs["Z"])
    links.new(scale_combine.outputs["Vector"], inst.inputs["Scale"])
    
    links.new(nodes["Group Input"].outputs["Geometry"], gn.nodes["Group Output"].inputs["Geometry"])
    links.new(nodes["Group Input"].outputs["Geometry"], nodes["Instance on Points"].inputs["Points"])
    
    # Actually need to connect properly
    links.new(nodes["Distribute Points on Faces"].outputs["Points"], gn.nodes["Group Output"].inputs["Geometry"])
    
    return gn


def add_leaf_instancing(
    obj: bpy.types.Object,
    density: float = 10.0,
    scale: float = 1.0,
    randomness: float = 0.3,
    leaf_collection: str | None = None,
) -> None:
    """Add leaf instancing via Geometry Nodes modifier."""
    if obj.type != "MESH":
        return
    
    # This is a placeholder - full implementation needs proper GN setup
    # For now, add a placeholder modifier
    mod = obj.modifiers.new(name="SF_LeafInstancing", type="NODES")
    mod.name = "SF_LeafInstancing"
    # Full implementation requires proper GN node group setup
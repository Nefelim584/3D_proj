"""Trusted lowering of checked rigid placements. No caller-supplied Blender properties."""

from __future__ import annotations

import math
from typing import Any

import bpy
from mathutils import Matrix, Vector


def _orbit(rows: list[tuple[Matrix, Vector]]) -> tuple[Vector, Vector] | None:
    """Detect a complete, equally spaced orbit, including a non-identity initial basis."""
    if len(rows) < 3:
        return None
    first, start = rows[0]
    relative = rows[1][0] @ first.transposed()
    axis = relative.to_quaternion().axis
    center = sum((point for _, point in rows), Vector()) / len(rows)
    for i, (basis, point) in enumerate(rows):
        turn = Matrix.Rotation(math.tau * i / len(rows), 3, axis)
        if (center + turn @ (start - center) - point).length > 2e-6:
            return None
        if any((a-b).length > 2e-6 for a, b in zip(turn @ first, basis)):
            return None
    return axis, center


def _authored(group: Any, graph: dict[str, Any], rows: list[tuple[Matrix, Vector]]) -> None:
    from ..gn_instances import parse_tree, tree_poses
    from .gn_compiler import build_geometry_nodes_tree

    tree = parse_tree(graph['tree'])
    poses = tree_poses(tree, len(rows))
    basis = Matrix([Matrix.Identity(3)[graph['basis'].index(axis)] for axis in 'xyz'])
    offset = rows[0][1] - basis @ Vector(poses[0][1])
    build_geometry_nodes_tree(group, tree)
    output = group.nodes[tree.output_node]
    socket = output.inputs[0]
    source = socket.links[0].from_socket
    change = group.nodes.new('GeometryNodeTransform')
    change.label = 'Recipe frame'
    change.inputs['Translation'].default_value = offset
    change.inputs['Rotation'].default_value = basis.to_euler()
    group.links.new(source, change.inputs['Geometry'])
    group.links.new(change.outputs['Geometry'], socket)


def attach(obj: Any, placements: list[Any], graph: dict[str, Any] | None) -> None:
    """Keep the input mesh and editable instance output live until a mesh export."""
    rows = [(Matrix(r), Vector(t)) for r, t in placements]
    group = bpy.data.node_groups.new(obj.name + '_Array', 'GeometryNodeTree')
    if graph is not None:
        _authored(group, graph, rows)
    else:
        _placements(group, obj, rows)
    modifier = obj.modifiers.new('ShapeForge Array', 'NODES')
    modifier.node_group = group
    group['sf_instances'] = len(rows)


def _placements(group: Any, obj: Any, rows: list[tuple[Matrix, Vector]]) -> None:
    group.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    group.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    link = group.links.new

    def node(kind: str, x: int, y: int) -> Any:
        item = group.nodes.new(kind)
        item.location = x, y
        return item

    source = node('NodeGroupInput', -900, 0)
    output = node('NodeGroupOutput', 500, 0)
    instance = node('GeometryNodeInstanceOnPoints', 0, 0)
    link(source.outputs['Geometry'], instance.inputs['Instance'])
    result = instance.outputs['Instances']
    basis, start = rows[0]
    step = rows[1][1] - start if len(rows) > 1 else Vector()
    linear = all((p-start-i*step).length < 1e-6 and r == basis for i, (r, p) in enumerate(rows))
    orbit = None if linear else _orbit(rows)
    if linear or orbit:
        count = group.interface.new_socket(name='Count', in_out='INPUT', socket_type='NodeSocketInt')
        count.min_value, count.max_value = 1, 10000
        count.default_value = len(rows)
        points = node('GeometryNodeMeshLine', -450, 260)
        points.inputs['Start Location'].default_value = start
        points.inputs['Offset'].default_value = step if linear else (0., 0., 0.)
        link(source.outputs['Count'], points.inputs['Count'])
        link(points.outputs['Mesh'], instance.inputs['Points'])
        instance.inputs['Rotation'].default_value = basis.to_euler()
        if orbit:
            axis, center = orbit
            index = node('GeometryNodeInputIndex', -900, -310)
            ratio = node('ShaderNodeMath', -680, -310)
            ratio.operation = 'DIVIDE'
            link(index.outputs['Index'], ratio.inputs[0])
            link(source.outputs['Count'], ratio.inputs[1])
            angle = node('ShaderNodeMath', -460, -310)
            angle.operation = 'MULTIPLY'
            link(ratio.outputs[0], angle.inputs[0])
            angle.inputs[1].default_value = math.tau
            rotation = node('FunctionNodeAxisAngleToRotation', -230, -310)
            rotation.inputs['Axis'].default_value = axis
            link(angle.outputs[0], rotation.inputs['Angle'])
            turn = node('GeometryNodeRotateInstances', 240, 0)
            turn.inputs['Local Space'].default_value = False
            turn.inputs['Pivot Point'].default_value = center
            link(rotation.outputs['Rotation'], turn.inputs['Rotation'])
            link(result, turn.inputs['Instances'])
            result = turn.outputs['Instances']
    else:
        # A persistent point mesh carries only frames, never copies of the source.
        table = bpy.data.meshes.new(obj.name + '_Frames')
        table.from_pydata([p for _, p in rows], [], [])
        if any(matrix.determinant() < 0 for matrix, _ in rows):
            reverse = table.attributes.new('sf_reverse', 'BOOLEAN', 'POINT')
            for item, (matrix, _) in zip(reverse.data, rows, strict=True):
                item.value = matrix.determinant() < 0
            group['sf_reflected'] = True
        carrier = bpy.data.objects.new(table.name, table)
        info = node('GeometryNodeObjectInfo', -600, 240)
        info.inputs['Object'].default_value = carrier
        link(info.outputs['Geometry'], instance.inputs['Points'])
        for k, name in enumerate(('Rotation', 'Scale')):
            attr = table.attributes.new('sf_' + name, 'FLOAT_VECTOR', 'POINT')
            for i, (matrix, _) in enumerate(rows):
                sign = -1. if matrix.determinant() < 0 else 1.
                scale = Vector((sign, 1., 1.))
                attr.data[i].vector = (matrix @ Matrix.Diagonal(scale)).to_euler() if k == 0 else scale
            field = node('GeometryNodeInputNamedAttribute', -390, -200 - 200*k)
            field.data_type = 'FLOAT_VECTOR'
            field.inputs['Name'].default_value = attr.name
            link(field.outputs['Attribute'], instance.inputs[name])
    link(result, output.inputs['Geometry'])


def for_export(obj: Any) -> Any:
    """Swap in evaluated triangles for UV baking. The saved BLEND retains its instances."""
    modifier = obj.modifiers.get('ShapeForge Array')
    if modifier is None:
        return None
    group = modifier.node_group
    output = next(n for n in group.nodes if n.type == 'GROUP_OUTPUT')
    socket = output.inputs[0]
    original = socket.links[0].from_socket
    realize = group.nodes.new('GeometryNodeRealizeInstances')
    temporary = [realize]
    try:
        group.links.new(original, realize.inputs['Geometry'])
        result = realize.outputs['Geometry']
        if group.get('sf_reflected'):
            # Blender keeps the source winding when realizing a negative scale.
            # Select by propagated parity, not by an assumed instance/face order.
            flag = group.nodes.new('GeometryNodeInputNamedAttribute')
            flip = group.nodes.new('GeometryNodeFlipFaces')
            temporary.extend((flag, flip))
            flag.data_type = 'BOOLEAN'
            flag.inputs['Name'].default_value = 'sf_reverse'
            group.links.new(flag.outputs['Attribute'], flip.inputs['Selection'])
            group.links.new(result, flip.inputs['Mesh'])
            result = flip.outputs['Mesh']
        group.links.new(result, socket)
        graph = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    finally:
        for node in temporary:
            group.nodes.remove(node)
        group.links.new(original, socket)
    if len(mesh.polygons) != len(obj.data.polygons) * group['sf_instances']:
        bpy.data.meshes.remove(mesh)
        raise ValueError(f'{obj.name}: evaluated array count differs from the accepted recipe')
    modifier.show_viewport = modifier.show_render = False
    source = obj.data
    obj.data = mesh
    return source


def restore(obj: Any, source: Any) -> None:
    mesh = obj.data
    obj.data = source
    modifier = obj.modifiers['ShapeForge Array']
    modifier.show_viewport = modifier.show_render = True
    bpy.data.meshes.remove(mesh)

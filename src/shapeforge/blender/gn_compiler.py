"""Compile validated Geometry Nodes tree specs into Blender node groups."""

from __future__ import annotations

import bpy

from shapeforge.gn import GNTreeSpec


class GNCompilationError(RuntimeError):
    """The node tree could not be created in Blender."""


def build_geometry_nodes_tree(node_group: bpy.types.NodeGroup, tree: GNTreeSpec) -> None:
    """Create interface sockets, nodes, and links from a validated spec."""
    nodes = node_group.nodes
    links = node_group.links
    for node in list(nodes):
        nodes.remove(node)
    for item in list(node_group.interface.items_tree):
        node_group.interface.remove(item)

    for socket in tree.inputs:
        node_group.interface.new_socket(
            name=socket["name"],
            in_out="INPUT",
            socket_type=socket.get("type", "NodeSocketGeometry"),
        )
    for socket in tree.outputs:
        node_group.interface.new_socket(
            name=socket["name"],
            in_out="OUTPUT",
            socket_type=socket.get("type", "NodeSocketGeometry"),
        )

    node_map: dict[str, bpy.types.Node] = {}
    for node_spec in tree.nodes:
        try:
            node = nodes.new(node_spec.type)
        except (RuntimeError, TypeError) as exc:
            raise GNCompilationError(
                f"cannot create node {node_spec.id!r} of type {node_spec.type!r}: {exc}"
            ) from exc
        node.name = node_spec.id
        node.label = node_spec.name or node_spec.id
        node.location = node_spec.location
        node_map[node_spec.id] = node

        for property_name, value in node_spec.properties.items():
            if not hasattr(node, property_name):
                raise GNCompilationError(
                    f"node {node_spec.id!r} has no property {property_name!r}"
                )
            try:
                setattr(node, property_name, value)
            except (TypeError, ValueError) as exc:
                raise GNCompilationError(
                    f"node {node_spec.id!r}: invalid property {property_name!r}: {exc}"
                ) from exc

        for input_name, value in node_spec.inputs.items():
            socket = node.inputs.get(input_name)
            if socket is None:
                raise GNCompilationError(
                    f"node {node_spec.id!r} has no input socket {input_name!r}"
                )
            if not hasattr(socket, "default_value"):
                raise GNCompilationError(
                    f"node {node_spec.id!r}: input {input_name!r} has no default value"
                )
            try:
                socket.default_value = tuple(value) if isinstance(value, list) else value
            except (TypeError, ValueError) as exc:
                raise GNCompilationError(
                    f"node {node_spec.id!r}: invalid input {input_name!r}: {exc}"
                ) from exc

    for link_spec in tree.links:
        source = node_map[link_spec.from_node]
        target = node_map[link_spec.to_node]
        try:
            output_socket = source.outputs[link_spec.from_socket]
            input_socket = target.inputs[link_spec.to_socket]
            links.new(output_socket, input_socket)
        except (KeyError, IndexError, RuntimeError) as exc:
            raise GNCompilationError(
                f"cannot link {link_spec.from_node}:{link_spec.from_socket} -> "
                f"{link_spec.to_node}:{link_spec.to_socket}: {exc}"
            ) from exc

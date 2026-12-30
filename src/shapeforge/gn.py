"""Geometry Nodes tree schema, validation, and versioning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast


class GNValidationError(ValueError):
    """A Geometry Nodes tree is structurally invalid."""


# Curated node surface. Socket names are the identifiers used by Blender 4.x/5.x.
NODE_SPECS: dict[str, dict[str, tuple[str, ...]]] = {
    "NodeGroupInput": {"inputs": (), "outputs": ()},
    "NodeGroupOutput": {"inputs": (), "outputs": ()},
    "GeometryNodeMeshLine": {
        "inputs": ("Count", "Resolution", "Start Location", "Offset"),
        "outputs": ("Mesh",),
    },
    "GeometryNodeMeshCube": {
        "inputs": ("Size", "Vertices X", "Vertices Y", "Vertices Z"),
        "outputs": ("Mesh", "UV Map"),
    },
    "GeometryNodeMeshGrid": {
        "inputs": ("Size X", "Size Y", "Vertices X", "Vertices Y"),
        "outputs": ("Mesh", "UV Map"),
    },
    "GeometryNodeMeshIcoSphere": {
        "inputs": ("Radius", "Subdivisions"),
        "outputs": ("Mesh", "UV Map"),
    },
    "GeometryNodeTransform": {
        "inputs": ("Geometry", "Mode", "Translation", "Rotation", "Scale", "Transform"),
        "outputs": ("Geometry",),
    },
    "GeometryNodeSetPosition": {
        "inputs": ("Geometry", "Selection", "Position", "Offset"),
        "outputs": ("Geometry",),
    },
    "GeometryNodeDistributePointsOnFaces": {
        "inputs": ("Mesh", "Selection", "Distance Min", "Density Max", "Density", "Density Factor", "Seed"),
        "outputs": ("Points", "Normal", "Rotation"),
    },
    "GeometryNodeInstanceOnPoints": {
        "inputs": ("Points", "Selection", "Instance", "Pick Instance", "Instance Index", "Rotation", "Scale"),
        "outputs": ("Instances",),
    },
    "GeometryNodeSetShadeSmooth": {
        "inputs": ("Mesh", "Selection", "Shade Smooth"),
        "outputs": ("Mesh",),
    },
    "GeometryNodeSubdivisionSurface": {
        "inputs": (
            "Mesh",
            "Level",
            "Edge Crease",
            "Vertex Crease",
            "Limit Surface",
            "Quality",
            "UV Smooth",
            "Boundary Smooth",
        ),
        "outputs": ("Mesh",),
    },
    "GeometryNodeExtrudeMesh": {
        "inputs": ("Mesh", "Selection", "Offset", "Offset Scale", "Individual"),
        "outputs": ("Mesh", "Top", "Side"),
    },
    "GeometryNodeRealizeInstances": {
        "inputs": ("Geometry", "Selection", "Realize All", "Depth", "Preserve Normals"),
        "outputs": ("Geometry",),
    },
    "GeometryNodeJoinGeometry": {
        "inputs": ("Geometry",),
        "outputs": ("Geometry",),
    },
    "ShaderNodeTexNoise": {
        "inputs": ("Vector", "W", "Scale", "Detail", "Roughness", "Lacunarity", "Offset", "Gain", "Distortion"),
        "outputs": ("Factor", "Color"),
    },
    "ShaderNodeCombineXYZ": {
        "inputs": ("X", "Y", "Z"),
        "outputs": ("Vector",),
    },
    "ShaderNodeVectorMath": {
        "inputs": ("Vector", "Vector", "Vector", "Scale"),
        "outputs": ("Vector", "Value"),
    },
}


@dataclass
class GNNodeSpec:
    id: str
    type: str
    name: str | None = None
    location: tuple[float, float] = (0.0, 0.0)
    properties: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GNNodeSpec:
        if not isinstance(data, dict):
            raise GNValidationError("node must be an object")
        node_id = data.get("id")
        node_type = data.get("type")
        if not isinstance(node_id, str) or not node_id:
            raise GNValidationError("node.id must be a non-empty string")
        if not isinstance(node_type, str) or not node_type:
            raise GNValidationError(f"node {node_id!r}: type must be a non-empty string")
        location = data.get("location", (0.0, 0.0))
        if not isinstance(location, (list, tuple)) or len(location) != 2:
            raise GNValidationError(f"node {node_id!r}: location must be [x, y]")
        properties = data.get("properties", {})
        inputs = data.get("inputs", {})
        if not isinstance(properties, dict) or not isinstance(inputs, dict):
            raise GNValidationError(f"node {node_id!r}: properties and inputs must be objects")
        return cls(
            id=node_id,
            type=node_type,
            name=data.get("name"),
            location=(float(location[0]), float(location[1])),
            properties=dict(properties),
            inputs=dict(inputs),
        )


@dataclass
class GNLinkSpec:
    from_node: str
    from_socket: str
    to_node: str
    to_socket: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GNLinkSpec:
        if not isinstance(data, dict):
            raise GNValidationError("link must be an object")
        keys = ("from_node", "from_socket", "to_node", "to_socket")
        values = [data.get(key) for key in keys]
        if any(not isinstance(value, str) or not value for value in values):
            raise GNValidationError(f"link must define {', '.join(keys)}")
        return cls(
            cast(str, values[0]),
            cast(str, values[1]),
            cast(str, values[2]),
            cast(str, values[3]),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "from_node": self.from_node,
            "from_socket": self.from_socket,
            "to_node": self.to_node,
            "to_socket": self.to_socket,
        }


@dataclass
class GNTreeSpec:
    name: str
    version: int = 1
    inputs: list[dict[str, str]] = field(default_factory=list)
    outputs: list[dict[str, str]] = field(default_factory=list)
    nodes: list[GNNodeSpec] = field(default_factory=list)
    links: list[GNLinkSpec] = field(default_factory=list)
    output_node: str = "group_output"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GNTreeSpec:
        if not isinstance(data, dict):
            raise GNValidationError("node_tree must be an object")
        name = data.get("name", "GN_Tree")
        version = data.get("version", 1)
        if not isinstance(name, str) or not name:
            raise GNValidationError("node_tree.name must be a non-empty string")
        if not isinstance(version, int) or version < 1:
            raise GNValidationError("node_tree.version must be a positive integer")
        interface = data.get("interface", {})
        if not isinstance(interface, dict):
            raise GNValidationError("node_tree.interface must be an object")
        inputs = interface.get("inputs", [])
        outputs = interface.get("outputs", [])
        if not isinstance(inputs, list) or not isinstance(outputs, list):
            raise GNValidationError("interface inputs/outputs must be arrays")
        nodes = [GNNodeSpec.from_dict(item) for item in data.get("nodes", [])]
        links = [GNLinkSpec.from_dict(item) for item in data.get("links", [])]
        tree = cls(
            name=name,
            version=version,
            inputs=list(inputs),
            outputs=list(outputs),
            nodes=nodes,
            links=links,
            output_node=data.get("output_node", "group_output"),
        )
        tree.validate()
        return tree

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "interface": {"inputs": self.inputs, "outputs": self.outputs},
            "nodes": [
                {
                    "id": node.id,
                    "type": node.type,
                    "name": node.name,
                    "location": list(node.location),
                    "properties": node.properties,
                    "inputs": node.inputs,
                }
                for node in self.nodes
            ],
            "links": [link.to_dict() for link in self.links],
            "output_node": self.output_node,
        }

    def socket_names(self, node: GNNodeSpec) -> tuple[set[str], set[str]]:
        if node.type == "NodeGroupInput":
            return set(), {item["name"] for item in self.inputs}
        if node.type == "NodeGroupOutput":
            return {item["name"] for item in self.outputs}, set()
        spec = NODE_SPECS.get(node.type)
        if spec is None:
            raise GNValidationError(f"node {node.id!r}: unsupported type {node.type!r}")
        return set(spec["inputs"]), set(spec["outputs"])

    def validate(self) -> None:
        if not self.nodes:
            raise GNValidationError("node tree has no nodes")
        ids = [node.id for node in self.nodes]
        duplicates = sorted({node_id for node_id in ids if ids.count(node_id) > 1})
        if duplicates:
            raise GNValidationError(f"duplicate node ids: {', '.join(duplicates)}")

        for item in self.inputs + self.outputs:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise GNValidationError("interface sockets need a name")
            socket_type = item.get("type", "NodeSocketGeometry")
            if not isinstance(socket_type, str) or not socket_type.startswith("NodeSocket"):
                raise GNValidationError(f"invalid interface socket type: {socket_type!r}")

        nodes = {node.id: node for node in self.nodes}
        if self.output_node not in nodes:
            raise GNValidationError(f"output_node {self.output_node!r} does not exist")
        if nodes[self.output_node].type != "NodeGroupOutput":
            raise GNValidationError("output_node must reference a NodeGroupOutput")
        if self.inputs and not any(node.type == "NodeGroupInput" for node in self.nodes):
            raise GNValidationError("a tree with interface inputs needs a NodeGroupInput node")

        for node in self.nodes:
            self.socket_names(node)

        seen_links: set[tuple[str, str, str, str]] = set()
        incoming: dict[str, set[str]] = {node.id: set() for node in self.nodes}
        for link in self.links:
            if link.from_node not in nodes or link.to_node not in nodes:
                raise GNValidationError(
                    f"link references unknown node: {link.from_node!r} -> {link.to_node!r}"
                )
            _, source_outputs = self.socket_names(nodes[link.from_node])
            target_inputs, _ = self.socket_names(nodes[link.to_node])
            if link.from_socket not in source_outputs:
                raise GNValidationError(
                    f"node {link.from_node!r} has no output socket {link.from_socket!r}"
                )
            if link.to_socket not in target_inputs:
                raise GNValidationError(
                    f"node {link.to_node!r} has no input socket {link.to_socket!r}"
                )
            key = (link.from_node, link.from_socket, link.to_node, link.to_socket)
            if key in seen_links:
                raise GNValidationError(f"duplicate link {key!r}")
            seen_links.add(key)
            incoming[link.to_node].add(link.from_node)

        # Geometry node graphs should be acyclic.
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visiting:
                raise GNValidationError(f"cycle detected at node {node_id!r}")
            if node_id in visited:
                return
            visiting.add(node_id)
            for parent in incoming[node_id]:
                visit(parent)
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in nodes:
            visit(node_id)


def tree_from_dict(data: dict[str, Any]) -> GNTreeSpec:
    return GNTreeSpec.from_dict(data)

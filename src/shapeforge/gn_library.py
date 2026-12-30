"""Reusable, validated Geometry Nodes tree templates."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from shapeforge.gn import GNTreeSpec, tree_from_dict

_GEOMETRY_INPUT = {"name": "Geometry", "type": "NodeSocketGeometry"}
_GEOMETRY_OUTPUT = {"name": "Geometry", "type": "NodeSocketGeometry"}

GN_LIBRARY: dict[str, dict[str, Any]] = {
    "line": {
        "name": "gn_line",
        "version": 1,
        "interface": {"inputs": [_GEOMETRY_INPUT], "outputs": [_GEOMETRY_OUTPUT]},
        "nodes": [
            {"id": "source", "type": "NodeGroupInput", "location": [-400, -160]},
            {"id": "line", "type": "GeometryNodeMeshLine", "location": [-400, 180],
             "inputs": {"Count": 3, "Offset": [.1, 0., 0.]}},
            {"id": "copies", "type": "GeometryNodeInstanceOnPoints"},
            {"id": "group_output", "type": "NodeGroupOutput", "location": [260, 0]},
        ],
        "links": [
            {"from_node": "line", "from_socket": "Mesh", "to_node": "copies", "to_socket": "Points"},
            {"from_node": "source", "from_socket": "Geometry", "to_node": "copies", "to_socket": "Instance"},
            {"from_node": "copies", "from_socket": "Instances", "to_node": "group_output", "to_socket": "Geometry"},
        ],
        "output_node": "group_output",
    },
    "cube": {
        "name": "gn_cube",
        "version": 1,
        "interface": {"inputs": [], "outputs": [_GEOMETRY_OUTPUT]},
        "nodes": [
            {"id": "cube", "type": "GeometryNodeMeshCube", "inputs": {"Size": [1.0, 1.0, 1.0]}},
            {"id": "group_output", "type": "NodeGroupOutput"},
        ],
        "links": [
            {"from_node": "cube", "from_socket": "Mesh", "to_node": "group_output", "to_socket": "Geometry"}
        ],
        "output_node": "group_output",
    },
    "scatter": {
        "name": "gn_scatter",
        "version": 1,
        "interface": {"inputs": [_GEOMETRY_INPUT], "outputs": [_GEOMETRY_OUTPUT]},
        "nodes": [
            {"id": "group_input", "type": "NodeGroupInput"},
            {
                "id": "distribute",
                "type": "GeometryNodeDistributePointsOnFaces",
                "inputs": {"Density": 20.0, "Seed": 1},
            },
            {
                "id": "instance_mesh",
                "type": "GeometryNodeMeshIcoSphere",
                "inputs": {"Radius": 0.08, "Subdivisions": 1},
            },
            {"id": "instance", "type": "GeometryNodeInstanceOnPoints"},
            {"id": "group_output", "type": "NodeGroupOutput"},
        ],
        "links": [
            {
                "from_node": "group_input",
                "from_socket": "Geometry",
                "to_node": "distribute",
                "to_socket": "Mesh",
            },
            {
                "from_node": "distribute",
                "from_socket": "Points",
                "to_node": "instance",
                "to_socket": "Points",
            },
            {
                "from_node": "instance_mesh",
                "from_socket": "Mesh",
                "to_node": "instance",
                "to_socket": "Instance",
            },
            {
                "from_node": "instance",
                "from_socket": "Instances",
                "to_node": "group_output",
                "to_socket": "Geometry",
            },
        ],
        "output_node": "group_output",
    },
    "brick": {
        "name": "gn_brick",
        "version": 1,
        "interface": {"inputs": [], "outputs": [_GEOMETRY_OUTPUT]},
        "nodes": [
            {
                "id": "grid",
                "type": "GeometryNodeMeshGrid",
                "inputs": {"Size X": 2.0, "Size Y": 2.0, "Vertices X": 8, "Vertices Y": 8},
            },
            {
                "id": "extrude",
                "type": "GeometryNodeExtrudeMesh",
                "inputs": {"Offset": [0.0, 0.0, 0.12], "Offset Scale": 1.0, "Individual": True},
            },
            {"id": "group_output", "type": "NodeGroupOutput"},
        ],
        "links": [
            {
                "from_node": "grid",
                "from_socket": "Mesh",
                "to_node": "extrude",
                "to_socket": "Mesh",
            },
            {
                "from_node": "extrude",
                "from_socket": "Mesh",
                "to_node": "group_output",
                "to_socket": "Geometry",
            },
        ],
        "output_node": "group_output",
    },
    "deform": {
        "name": "gn_deform",
        "version": 1,
        "interface": {"inputs": [_GEOMETRY_INPUT], "outputs": [_GEOMETRY_OUTPUT]},
        "nodes": [
            {"id": "group_input", "type": "NodeGroupInput"},
            {"id": "set_position", "type": "GeometryNodeSetPosition"},
            {
                "id": "noise",
                "type": "ShaderNodeTexNoise",
                "inputs": {"Scale": 2.0, "Detail": 2.0, "Roughness": 0.5},
            },
            {"id": "combine", "type": "ShaderNodeCombineXYZ"},
            {
                "id": "subdivide",
                "type": "GeometryNodeSubdivisionSurface",
                "inputs": {"Level": 2},
            },
            {"id": "group_output", "type": "NodeGroupOutput"},
        ],
        "links": [
            {
                "from_node": "group_input",
                "from_socket": "Geometry",
                "to_node": "set_position",
                "to_socket": "Geometry",
            },
            {
                "from_node": "noise",
                "from_socket": "Factor",
                "to_node": "combine",
                "to_socket": "X",
            },
            {
                "from_node": "noise",
                "from_socket": "Factor",
                "to_node": "combine",
                "to_socket": "Y",
            },
            {
                "from_node": "noise",
                "from_socket": "Factor",
                "to_node": "combine",
                "to_socket": "Z",
            },
            {
                "from_node": "combine",
                "from_socket": "Vector",
                "to_node": "set_position",
                "to_socket": "Offset",
            },
            {
                "from_node": "set_position",
                "from_socket": "Geometry",
                "to_node": "subdivide",
                "to_socket": "Mesh",
            },
            {
                "from_node": "subdivide",
                "from_socket": "Mesh",
                "to_node": "group_output",
                "to_socket": "Geometry",
            },
        ],
        "output_node": "group_output",
    },
    "subdivide": {
        "name": "gn_subdivide",
        "version": 1,
        "interface": {"inputs": [_GEOMETRY_INPUT], "outputs": [_GEOMETRY_OUTPUT]},
        "nodes": [
            {"id": "group_input", "type": "NodeGroupInput"},
            {
                "id": "subdivide",
                "type": "GeometryNodeSubdivisionSurface",
                "inputs": {"Level": 2},
            },
            {
                "id": "smooth",
                "type": "GeometryNodeSetShadeSmooth",
                "inputs": {"Shade Smooth": True},
            },
            {"id": "group_output", "type": "NodeGroupOutput"},
        ],
        "links": [
            {
                "from_node": "group_input",
                "from_socket": "Geometry",
                "to_node": "subdivide",
                "to_socket": "Mesh",
            },
            {
                "from_node": "subdivide",
                "from_socket": "Mesh",
                "to_node": "smooth",
                "to_socket": "Mesh",
            },
            {
                "from_node": "smooth",
                "from_socket": "Mesh",
                "to_node": "group_output",
                "to_socket": "Geometry",
            },
        ],
        "output_node": "group_output",
    },
}


def library_dict() -> dict[str, dict[str, Any]]:
    """Return a deep copy so callers cannot mutate the templates."""
    return deepcopy(GN_LIBRARY)


def get_tree(name: str) -> GNTreeSpec:
    """Load and validate a library tree by name."""
    if name not in GN_LIBRARY:
        raise KeyError(f"unknown GN library tree {name!r}")
    return tree_from_dict(deepcopy(GN_LIBRARY[name]))


def list_trees() -> list[str]:
    return sorted(GN_LIBRARY)

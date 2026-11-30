"""Unit tests for the Geometry Nodes schema and library."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from shapeforge.gn import GNTreeSpec, GNValidationError
from shapeforge.gn_library import get_tree, library_dict, list_trees

BASE_TREE = {
    "name": "gn_cube",
    "version": 1,
    "interface": {"inputs": [], "outputs": [{"name": "Geometry", "type": "NodeSocketGeometry"}]},
    "nodes": [
        {"id": "cube", "type": "GeometryNodeMeshCube", "inputs": {"Size": [1, 1, 1]}},
        {"id": "group_output", "type": "NodeGroupOutput"},
    ],
    "links": [
        {"from_node": "cube", "from_socket": "Mesh", "to_node": "group_output", "to_socket": "Geometry"}
    ],
    "output_node": "group_output",
}


def test_valid_tree_roundtrips():
    tree = GNTreeSpec.from_dict(BASE_TREE)
    assert tree.version == 1
    assert GNTreeSpec.from_dict(tree.to_dict()).to_dict() == tree.to_dict()


def test_library_trees_are_valid():
    assert list_trees()
    for name in list_trees():
        tree = get_tree(name)
        assert tree.nodes
        assert tree.output_node


def test_library_is_immutable_copy():
    first = library_dict()
    first["cube"]["version"] = 99
    assert library_dict()["cube"]["version"] == 1


def _add_unknown_node_link(tree):
    tree["links"].append({
        "from_node": "missing",
        "from_socket": "Mesh",
        "to_node": "group_output",
        "to_socket": "Geometry",
    })


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda tree: tree["nodes"].append({"id": "bad", "type": "DoesNotExist"}), "unsupported type"),
        (_add_unknown_node_link, "unknown node"),
        (lambda tree: tree["links"][0].update({"to_socket": "Nope"}), "no input socket"),
        (lambda tree: tree.update({"output_node": "cube"}), "output_node must reference"),
        (lambda tree: tree["nodes"].append({"id": "cube", "type": "GeometryNodeMeshCube"}), "duplicate node ids"),
    ],
)
def test_invalid_trees_raise(mutate, message):
    data = copy.deepcopy(BASE_TREE)
    mutate(data)
    with pytest.raises(GNValidationError, match=message):
        GNTreeSpec.from_dict(data)


def test_cycle_is_rejected():
    data: dict[str, Any] = copy.deepcopy(BASE_TREE)
    data["nodes"].extend([
        {"id": "set_a", "type": "GeometryNodeSetPosition"},
        {"id": "set_b", "type": "GeometryNodeSetPosition"},
    ])
    data["links"] = [
        {"from_node": "set_a", "from_socket": "Geometry", "to_node": "set_b", "to_socket": "Geometry"},
        {"from_node": "set_b", "from_socket": "Geometry", "to_node": "set_a", "to_socket": "Geometry"},
        {"from_node": "set_b", "from_socket": "Geometry", "to_node": "group_output", "to_socket": "Geometry"},
    ]
    with pytest.raises(GNValidationError, match="cycle"):
        GNTreeSpec.from_dict(data)

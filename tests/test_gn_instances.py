"""F18: bounded GNTreeSpec validator and deterministic CPU instancing evaluator."""

from __future__ import annotations

import copy

import pytest

from shapeforge.gn import GNLinkSpec, GNNodeSpec, GNTreeSpec, GNValidationError
from shapeforge.gn_instances import (
    GNInstanceError,
    Pose,
    count_tree,
    line_tree,
    parse_tree,
    tree_poses,
)

GEOMETRY = {"name": "Geometry", "type": "NodeSocketGeometry"}
IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def document(nodes: list[dict], links: list[dict], *, inputs: list[dict] | None = None,
             outputs: list[dict] | None = None) -> dict:
    return {
        "name": "gn_test",
        "version": 1,
        "interface": {
            "inputs": [GEOMETRY] if inputs is None else inputs,
            "outputs": [GEOMETRY] if outputs is None else outputs,
        },
        "nodes": nodes,
        "links": links,
        "output_node": "out",
    }


def node(node_id: str, node_type: str, **inputs: object) -> dict:
    return {"id": node_id, "type": node_type, "inputs": dict(inputs)}


def link(from_node: str, from_socket: str, to_node: str, to_socket: str) -> dict:
    return {"from_node": from_node, "from_socket": from_socket, "to_node": to_node, "to_socket": to_socket}


def line_row(count: int, start: tuple[float, float, float] = (0.0, 0.0, 0.0),
             offset: tuple[float, float, float] = (1.0, 0.0, 0.0)) -> dict:
    return node("line", "GeometryNodeMeshLine", Count=count, **{"Start Location": list(start), "Offset": list(offset)})


def assert_pose(pose: Pose, rotation: tuple[tuple[float, ...], ...], translation: tuple[float, ...]) -> None:
    for row, expected in zip(pose[0], rotation, strict=True):
        assert row == pytest.approx(expected, abs=1e-12)
    assert pose[1] == pytest.approx(translation, abs=1e-12)


def assert_rigid(pose: Pose) -> None:
    rotation = pose[0]
    for index in range(3):
        for other in range(3):
            assert sum(rotation[index][k] * rotation[other][k] for k in range(3)) == pytest.approx(
                float(index == other), abs=1e-12
            )
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    assert determinant == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------ sample + count


def test_sample_line_tree_is_valid_and_spaced_along_x():
    tree = line_tree(3, 0.1)
    assert isinstance(tree, GNTreeSpec)
    assert count_tree(tree, 3) == 3
    assert tree_poses(tree, 3) == [
        (IDENTITY, (0.0, 0.0, 0.0)),
        (IDENTITY, (pytest.approx(0.1), 0.0, 0.0)),
        (IDENTITY, (pytest.approx(0.2), 0.0, 0.0)),
    ]
    for pose in tree_poses(tree, 3):
        assert_rigid(pose)


def test_count_refuses_a_tree_over_the_limit_before_expanding():
    tree = line_tree(4, 1.0)
    assert count_tree(tree, 4) == 4
    with pytest.raises(GNInstanceError, match="4 exceeds the limit 3"):
        count_tree(tree, 3)
    with pytest.raises(GNInstanceError, match="4 exceeds the limit 3"):
        tree_poses(tree, 3)


def test_limit_must_be_a_bounded_integer():
    tree = line_tree(1, 1.0)
    for bad in (0, -1, True, 1.0, 10_001):
        with pytest.raises(GNInstanceError, match="instance limit"):
            count_tree(tree, bad)  # type: ignore[arg-type]


def test_nested_counts_multiply_and_are_exact():
    data = document(
        [
            node("in", "NodeGroupInput"),
            line_row(4, offset=(1.0, 0.0, 0.0)),
            node("inner", "GeometryNodeInstanceOnPoints"),
            {"id": "inner_line", "type": "GeometryNodeMeshLine",
             "inputs": {"Count": 3, "Start Location": [0.0, 2.0, 0.0], "Offset": [0.0, 1.0, 0.0]}},
            node("outer", "GeometryNodeInstanceOnPoints"),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "inner", "Instance"),
            link("line", "Mesh", "inner", "Points"),
            link("inner", "Instances", "outer", "Instance"),
            link("inner_line", "Mesh", "outer", "Points"),
            link("outer", "Instances", "out", "Geometry"),
        ],
    )
    tree = parse_tree(data)
    assert count_tree(tree, 12) == 12
    poses = tree_poses(tree, 12)
    assert len(poses) == 12
    assert poses[0][1] == pytest.approx((0.0, 2.0, 0.0))
    assert poses[3][1] == pytest.approx((3.0, 2.0, 0.0))
    assert poses[4][1] == pytest.approx((0.0, 3.0, 0.0))
    assert poses[-1][1] == pytest.approx((3.0, 4.0, 0.0))
    for pose in poses:
        assert_rigid(pose)


def test_outer_instancing_runs_its_points_before_inner_instances():
    """Blender realizes outer point 0 with all inner copies, then outer point 1."""
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            line_row(2, start=(10.0, 0.0, 0.0), offset=(0.0, 0.0, 10.0)),
            node("inner", "GeometryNodeInstanceOnPoints"),
            {"id": "inner_line", "type": "GeometryNodeMeshLine",
             "inputs": {"Count": 2, "Start Location": [0.0, 0.0, 0.0], "Offset": [1.0, 0.0, 0.0]}},
            node("outer", "GeometryNodeInstanceOnPoints"),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "inner", "Instance"),
            link("inner_line", "Mesh", "inner", "Points"),
            link("inner", "Instances", "outer", "Instance"),
            link("line", "Mesh", "outer", "Points"),
            link("outer", "Instances", "out", "Geometry"),
        ],
    ))
    assert [pose[1] for pose in tree_poses(tree, 4)] == [
        (10.0, 0.0, 0.0), (11.0, 0.0, 0.0), (10.0, 0.0, 10.0), (11.0, 0.0, 10.0),
    ]


# ------------------------------------------------------------------ geometry semantics


def test_source_origin_is_the_authored_local_zero_not_a_centred_box():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            node("place", "GeometryNodeTransform", Translation=[5.0, 6.0, 7.0]),
            line_row(1, start=(0.0, 0.0, 0.0), offset=(1.0, 0.0, 0.0)),
            node("instance", "GeometryNodeInstanceOnPoints"),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "place", "Geometry"),
            link("place", "Geometry", "instance", "Instance"),
            link("line", "Mesh", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    ))
    assert tree_poses(tree, 1) == [(IDENTITY, (5.0, 6.0, 7.0))]


def test_grid_vertex_order_matches_blender():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            node("grid", "GeometryNodeMeshGrid", **{"Size X": 4.0, "Size Y": 6.0,
                                                    "Vertices X": 3, "Vertices Y": 2}),
            node("instance", "GeometryNodeInstanceOnPoints"),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "instance", "Instance"),
            link("grid", "Mesh", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    ))
    assert count_tree(tree, 6) == 6
    assert [pose[1] for pose in tree_poses(tree, 6)] == pytest.approx(
        [(-2.0, -3.0, 0.0), (-2.0, 3.0, 0.0), (0.0, -3.0, 0.0), (0.0, 3.0, 0.0),
         (2.0, -3.0, 0.0), (2.0, 3.0, 0.0)]
    )


def test_single_vertex_grid_collapses_to_the_origin():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            node("grid", "GeometryNodeMeshGrid", **{"Size X": 9.0, "Size Y": 9.0,
                                                    "Vertices X": 1, "Vertices Y": 1}),
            node("instance", "GeometryNodeInstanceOnPoints"),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "instance", "Instance"),
            link("grid", "Mesh", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    ))
    assert tree_poses(tree, 1) == [(IDENTITY, (0.0, 0.0, 0.0))]


def test_transform_of_the_point_mesh_moves_instance_origins():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            line_row(2, start=(10.0, 0.0, 0.0), offset=(1.0, 0.0, 0.0)),
            node("turn", "GeometryNodeTransform", Rotation=[0.0, 0.0, 1.5707963267948966]),
            node("instance", "GeometryNodeInstanceOnPoints"),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("line", "Mesh", "turn", "Geometry"),
            link("in", "Geometry", "instance", "Instance"),
            link("turn", "Geometry", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    ))
    for pose, expected in zip(tree_poses(tree, 2), [(0.0, 10.0, 0.0), (0.0, 11.0, 0.0)], strict=True):
        assert pose[1] == pytest.approx(expected, abs=1e-12)


def test_nested_rotations_compose_outer_then_inner():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            line_row(1, start=(10.0, 0.0, 0.0), offset=(0.0, 0.0, 1.0)),
            node("inner", "GeometryNodeInstanceOnPoints", Rotation=[0.0, 0.0, 1.5707963267948966]),
            {"id": "inner_line", "type": "GeometryNodeMeshLine",
             "inputs": {"Count": 1, "Start Location": [1.0, 0.0, 0.0], "Offset": [1.0, 0.0, 0.0]}},
            node("outer", "GeometryNodeInstanceOnPoints", Rotation=[0.0, 0.0, 1.5707963267948966]),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "inner", "Instance"),
            link("inner_line", "Mesh", "inner", "Points"),
            link("inner", "Instances", "outer", "Instance"),
            link("line", "Mesh", "outer", "Points"),
            link("outer", "Instances", "out", "Geometry"),
        ],
    ))
    (pose,) = tree_poses(tree, 1)
    assert_pose(pose, ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)), (10.0, 1.0, 0.0))
    # The authored source point (1, 0, 0) lands where Blender puts it: (9, 1, 0).
    rotation, translation = pose
    point = tuple(sum(rotation[row][k] * (1.0, 0.0, 0.0)[k] for k in range(3)) + translation[row]
                  for row in range(3))
    assert point == pytest.approx((9.0, 1.0, 0.0))


def test_transform_of_instances_composes_after_the_instance_pose():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            line_row(2, start=(1.0, 0.0, 0.0), offset=(1.0, 0.0, 0.0)),
            node("instance", "GeometryNodeInstanceOnPoints"),
            node("frame", "GeometryNodeTransform", Translation=[5.0, 5.0, 5.0],
                 Rotation=[0.0, 0.0, 1.5707963267948966]),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "instance", "Instance"),
            link("line", "Mesh", "instance", "Points"),
            link("instance", "Instances", "frame", "Geometry"),
            link("frame", "Geometry", "out", "Geometry"),
        ],
    ))
    for pose, expected in zip(tree_poses(tree, 2), [(5.0, 6.0, 5.0), (5.0, 7.0, 5.0)], strict=True):
        assert pose[1] == pytest.approx(expected, abs=1e-12)


# ------------------------------------------------------------------ joins


def test_join_geometry_realizes_links_in_reverse_authored_order():
    """Blender lists multi-input links newest first; Join concatenates in that order."""
    nodes = [node("in", "NodeGroupInput"), {"id": "join", "type": "GeometryNodeJoinGeometry"},
             {"id": "out", "type": "NodeGroupOutput"}]
    links = []
    for index, x in enumerate((10.0, 100.0, 1000.0)):
        nodes.append({"id": f"line_{index}", "type": "GeometryNodeMeshLine",
                      "inputs": {"Count": 1, "Start Location": [x, 0.0, 0.0], "Offset": [0.0, 0.0, 1.0]}})
        nodes.append({"id": f"instance_{index}", "type": "GeometryNodeInstanceOnPoints"})
        links.append(link("in", "Geometry", f"instance_{index}", "Instance"))
        links.append(link(f"line_{index}", "Mesh", f"instance_{index}", "Points"))
        links.append(link(f"instance_{index}", "Instances", "join", "Geometry"))
    links.append(link("join", "Geometry", "out", "Geometry"))
    tree = parse_tree(document(nodes, links))
    assert count_tree(tree, 3) == 3
    assert [pose[1] for pose in tree_poses(tree, 3)] == [
        (1000.0, 0.0, 0.0), (100.0, 0.0, 0.0), (10.0, 0.0, 0.0),
    ]


def test_join_keeps_point_meshes_usable_as_points():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            {"id": "line_a", "type": "GeometryNodeMeshLine",
             "inputs": {"Count": 1, "Start Location": [10.0, 0.0, 0.0], "Offset": [0.0, 0.0, 0.0]}},
            {"id": "line_b", "type": "GeometryNodeMeshLine",
             "inputs": {"Count": 1, "Start Location": [100.0, 0.0, 0.0], "Offset": [0.0, 0.0, 0.0]}},
            {"id": "join", "type": "GeometryNodeJoinGeometry"},
            node("instance", "GeometryNodeInstanceOnPoints"),
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("line_a", "Mesh", "join", "Geometry"),
            link("line_b", "Mesh", "join", "Geometry"),
            link("in", "Geometry", "instance", "Instance"),
            link("join", "Geometry", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    ))
    assert [pose[1] for pose in tree_poses(tree, 2)] == [(100.0, 0.0, 0.0), (10.0, 0.0, 0.0)]


# ------------------------------------------------------------------ allowlist validation


def test_point_mesh_output_is_not_an_instance_array():
    with pytest.raises(GNInstanceError, match="bare point mesh"):
        parse_tree(document(
            [node("in", "NodeGroupInput"), node("line", "GeometryNodeMeshLine", Count=2),
             {"id": "out", "type": "NodeGroupOutput"}],
            [link("line", "Mesh", "out", "Geometry")],
        ))


def test_unsupported_node_type_is_rejected():
    with pytest.raises(GNInstanceError, match="not supported"):
        parse_tree(document(
            [node("in", "NodeGroupInput"), node("cube", "GeometryNodeMeshCube"),
             {"id": "out", "type": "NodeGroupOutput"}],
            [],
        ))


@pytest.mark.parametrize(
    ("properties", "message"),
    [
        ({"mode": "END_POINTS"}, "offset mode only"),
        ({"count_mode": "RESOLUTION"}, "Count mode only"),
        ({"size": 3}, "unsupported properties"),
    ],
)
def test_mesh_line_properties_are_restricted(properties, message):
    data = document(
        [node("in", "NodeGroupInput"), {"id": "line", "type": "GeometryNodeMeshLine",
                                         "properties": properties, "inputs": {"Count": 1}},
         node("instance", "GeometryNodeInstanceOnPoints"), {"id": "out", "type": "NodeGroupOutput"}],
        [
            link("in", "Geometry", "instance", "Instance"),
            link("line", "Mesh", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    )
    with pytest.raises(GNInstanceError, match=message):
        parse_tree(data)


def test_non_rigid_scale_is_rejected():
    for node_type in ("GeometryNodeInstanceOnPoints", "GeometryNodeTransform"):
        nodes = [node("in", "NodeGroupInput")]
        if node_type == "GeometryNodeTransform":
            nodes.append({"id": "scaled", "type": node_type, "inputs": {"Scale": [2.0, 1.0, 1.0]}})
            nodes.append({"id": "instance", "type": "GeometryNodeInstanceOnPoints"})
            nodes.append({"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 1}})
            nodes.append({"id": "out", "type": "NodeGroupOutput"})
            links = [
                link("in", "Geometry", "scaled", "Geometry"),
                link("scaled", "Geometry", "instance", "Instance"),
                link("line", "Mesh", "instance", "Points"),
                link("instance", "Instances", "out", "Geometry"),
            ]
        else:
            nodes.extend([
                {"id": "instance", "type": node_type, "inputs": {"Scale": [1.0, 0.5, 1.0]}},
                {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 1}},
                {"id": "out", "type": "NodeGroupOutput"},
            ])
            links = [
                link("in", "Geometry", "instance", "Instance"),
                link("line", "Mesh", "instance", "Points"),
                link("instance", "Instances", "out", "Geometry"),
            ]
        with pytest.raises(GNInstanceError, match="non-rigid"):
            parse_tree(document(nodes, links))


def test_non_components_transform_and_indexed_instancing_are_rejected():
    with pytest.raises(GNInstanceError, match="'Components'"):
        parse_tree(document(
            [node("in", "NodeGroupInput"), {"id": "move", "type": "GeometryNodeTransform",
                                             "inputs": {"Mode": "Instances"}},
             {"id": "out", "type": "NodeGroupOutput"}],
            [link("in", "Geometry", "move", "Geometry"), link("move", "Geometry", "out", "Geometry")],
        ))
    with pytest.raises(GNInstanceError, match="Instance Index"):
        parse_tree(document(
            [node("in", "NodeGroupInput"),
             {"id": "instance", "type": "GeometryNodeInstanceOnPoints",
              "inputs": {"Instance Index": 1}},
             {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 1}},
             {"id": "out", "type": "NodeGroupOutput"}],
            [link("in", "Geometry", "instance", "Instance"),
             link("line", "Mesh", "instance", "Points"),
             link("instance", "Instances", "out", "Geometry")],
        ))


def test_literal_on_a_linked_socket_is_rejected():
    with pytest.raises(GNInstanceError, match="'Points' must be linked"):
        parse_tree(document(
            [node("in", "NodeGroupInput"),
             {"id": "instance", "type": "GeometryNodeInstanceOnPoints",
              "inputs": {"Points": {"vertices": [[0.0, 0.0, 0.0]]}}},
             {"id": "out", "type": "NodeGroupOutput"}],
            [link("in", "Geometry", "instance", "Instance"),
             link("instance", "Instances", "out", "Geometry")],
        ))


def test_missing_required_link_and_duplicate_link_are_rejected():
    base = document(
        [node("in", "NodeGroupInput"), {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 2}},
         node("instance", "GeometryNodeInstanceOnPoints"), {"id": "out", "type": "NodeGroupOutput"}],
        [
            link("in", "Geometry", "instance", "Instance"),
            link("line", "Mesh", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    )
    missing = copy.deepcopy(base)
    missing["links"] = [item for item in missing["links"] if item["to_socket"] != "Points"]
    with pytest.raises(GNInstanceError, match="'Points' needs exactly one link, found 0"):
        parse_tree(missing)

    twice = copy.deepcopy(base)
    twice["links"].append(link("line", "Mesh", "instance", "Points"))
    with pytest.raises(GNValidationError, match="duplicate link"):
        parse_tree(twice)


def test_unreachable_nodes_are_rejected():
    data = document(
        [
            node("in", "NodeGroupInput"),
            {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 2}},
            node("instance", "GeometryNodeInstanceOnPoints"),
            {"id": "orphan", "type": "GeometryNodeMeshLine", "inputs": {"Count": 2}},
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "instance", "Instance"),
            link("line", "Mesh", "instance", "Points"),
            link("instance", "Instances", "out", "Geometry"),
        ],
    )
    with pytest.raises(GNInstanceError, match="unreachable nodes: orphan"):
        parse_tree(data)


def test_extra_document_node_and_interface_keys_are_rejected():
    valid = document(
        [node("in", "NodeGroupInput"), {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 1}},
         node("instance", "GeometryNodeInstanceOnPoints"), {"id": "out", "type": "NodeGroupOutput"}],
        [link("in", "Geometry", "instance", "Instance"),
         link("line", "Mesh", "instance", "Points"),
         link("instance", "Instances", "out", "Geometry")],
    )
    parse_tree(valid)

    extra_root = copy.deepcopy(valid) | {"description": "nope"}
    with pytest.raises(GNInstanceError, match="unsupported keys: description"):
        parse_tree(extra_root)

    extra_node = copy.deepcopy(valid)
    extra_node["nodes"][1]["blend"] = 1.0
    with pytest.raises(GNInstanceError, match="unsupported keys: blend"):
        parse_tree(extra_node)

    extra_socket = copy.deepcopy(valid)
    extra_socket["interface"]["inputs"] = [GEOMETRY | {"description": "nope"}]
    with pytest.raises(GNInstanceError, match="unsupported keys: description"):
        parse_tree(extra_socket)


def test_extra_node_properties_are_rejected_even_on_plain_nodes():
    data = document(
        [node("in", "NodeGroupInput"), {"id": "line", "type": "GeometryNodeMeshLine",
                                         "properties": {"mode": "OFFSET"}, "inputs": {"Count": 1}},
         {"id": "instance", "type": "GeometryNodeInstanceOnPoints", "properties": {"x": 1}},
         {"id": "out", "type": "NodeGroupOutput"}],
        [link("in", "Geometry", "instance", "Instance"),
         link("line", "Mesh", "instance", "Points"),
         link("instance", "Instances", "out", "Geometry")],
    )
    with pytest.raises(GNInstanceError, match="unsupported properties: x"):
        parse_tree(data)


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        ([node("in", "NodeGroupInput"), node("line", "GeometryNodeMeshLine", **{"Count": 0})],
         "between 1 and 10000"),
        ([node("in", "NodeGroupInput"), node("line", "GeometryNodeMeshLine", **{"Count": True})],
         "must be an integer"),
        ([node("in", "NodeGroupInput"),
          node("grid", "GeometryNodeMeshGrid", **{"Vertices X": 101, "Vertices Y": 101})],
         "cap is 10000"),
        ([node("in", "NodeGroupInput"), node("line", "GeometryNodeMeshLine", **{"Offset": [1.0, 0.0]})],
         "three-number vector"),
        ([node("in", "NodeGroupInput"),
          node("line", "GeometryNodeMeshLine", **{"Offset": [float("inf"), 0.0, 0.0]})],
         "must be finite"),
    ],
)
def test_numeric_literals_are_bounded(nodes, message):
    with pytest.raises(GNInstanceError, match=message):
        parse_tree(document([*nodes, {"id": "out", "type": "NodeGroupOutput"}], []))


def test_interface_must_be_one_geometry_socket_each_way():
    nodes = [GNNodeSpec("in", "NodeGroupInput"), GNNodeSpec("out", "NodeGroupOutput")]
    links = [GNLinkSpec("in", "Geometry", "out", "Geometry")]
    with pytest.raises(GNInstanceError, match="exactly one input socket"):
        count_tree(_unchecked_tree(nodes, links, inputs=[]), 1)
    with pytest.raises(GNInstanceError, match="named 'Geometry'"):
        count_tree(_unchecked_tree(nodes, links, inputs=[{"name": "Mesh", "type": "NodeSocketGeometry"}]), 1)
    with pytest.raises(GNInstanceError, match="NodeSocketGeometry"):
        count_tree(_unchecked_tree(nodes, links, outputs=[{"name": "Geometry", "type": "NodeSocketFloat"}]), 1)


def test_parse_tree_does_not_mutate_the_document():
    data = document(
        [node("in", "NodeGroupInput"), {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 2}},
         node("instance", "GeometryNodeInstanceOnPoints"), {"id": "out", "type": "NodeGroupOutput"}],
        [link("in", "Geometry", "instance", "Instance"),
         link("line", "Mesh", "instance", "Points"),
         link("instance", "Instances", "out", "Geometry")],
    )
    snapshot = copy.deepcopy(data)
    parse_tree(data)
    assert data == snapshot


# ------------------------------------------------------------------ schema bypass


def _unchecked_tree(nodes: list[GNNodeSpec], links: list[GNLinkSpec], output: str = "out",
                    inputs: list[dict[str, str]] | None = None,
                    outputs: list[dict[str, str]] | None = None) -> GNTreeSpec:
    return GNTreeSpec(name="gn_unchecked", inputs=[GEOMETRY] if inputs is None else inputs,
                      outputs=[GEOMETRY] if outputs is None else outputs,
                      nodes=nodes, links=links, output_node=output)


def test_cycle_is_rejected_on_a_spec_that_bypasses_schema_validation():
    tree = _unchecked_tree(
        [
            GNNodeSpec("in", "NodeGroupInput"),
            GNNodeSpec("a", "GeometryNodeTransform"),
            GNNodeSpec("b", "GeometryNodeTransform"),
            GNNodeSpec("line", "GeometryNodeMeshLine", inputs={"Count": 1}),
            GNNodeSpec("instance", "GeometryNodeInstanceOnPoints"),
            GNNodeSpec("out", "NodeGroupOutput"),
        ],
        [
            GNLinkSpec("a", "Geometry", "b", "Geometry"),
            GNLinkSpec("b", "Geometry", "a", "Geometry"),
            GNLinkSpec("line", "Mesh", "instance", "Points"),
            GNLinkSpec("b", "Geometry", "instance", "Instance"),
            GNLinkSpec("instance", "Instances", "out", "Geometry"),
        ],
    )
    with pytest.raises(GNInstanceError, match="cycle detected"):
        tree_poses(tree, 10)


def test_duplicate_geometry_output_consumers_and_second_group_input_are_rejected():
    two_inputs = _unchecked_tree(
        [GNNodeSpec("in", "NodeGroupInput"), GNNodeSpec("in_b", "NodeGroupInput"),
         GNNodeSpec("line", "GeometryNodeMeshLine", inputs={"Count": 1}),
         GNNodeSpec("instance", "GeometryNodeInstanceOnPoints"),
         GNNodeSpec("out", "NodeGroupOutput")],
        [
            GNLinkSpec("in", "Geometry", "instance", "Instance"),
            GNLinkSpec("line", "Mesh", "instance", "Points"),
            GNLinkSpec("instance", "Instances", "out", "Geometry"),
        ],
    )
    with pytest.raises(GNInstanceError, match="exactly one NodeGroupInput"):
        tree_poses(two_inputs, 10)


def test_join_cannot_mix_points_and_instances():
    tree = parse_tree(document(
        [
            node("in", "NodeGroupInput"),
            {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 1}},
            node("instance", "GeometryNodeInstanceOnPoints"),
            {"id": "join", "type": "GeometryNodeJoinGeometry"},
            {"id": "out", "type": "NodeGroupOutput"},
        ],
        [
            link("in", "Geometry", "instance", "Instance"),
            link("line", "Mesh", "instance", "Points"),
            link("instance", "Instances", "join", "Geometry"),
            link("line", "Mesh", "join", "Geometry"),
            link("join", "Geometry", "out", "Geometry"),
        ],
    ))
    with pytest.raises(GNInstanceError, match="cannot mix point meshes with instances"):
        count_tree(tree, 10)


def test_join_needs_at_least_one_link():
    with pytest.raises(GNInstanceError, match="at least one link"):
        parse_tree(document(
            [node("in", "NodeGroupInput"), {"id": "join", "type": "GeometryNodeJoinGeometry"},
             {"id": "out", "type": "NodeGroupOutput"}],
            [link("join", "Geometry", "out", "Geometry")],
        ))


def test_points_input_must_receive_a_point_mesh_not_instances():
    tree = parse_tree(document(
        [node("in", "NodeGroupInput"), {"id": "move", "type": "GeometryNodeTransform"},
         {"id": "line", "type": "GeometryNodeMeshLine", "inputs": {"Count": 1}},
         {"id": "instance", "type": "GeometryNodeInstanceOnPoints"},
         {"id": "out", "type": "NodeGroupOutput"}],
        [link("in", "Geometry", "move", "Geometry"),
         link("move", "Geometry", "instance", "Points"),
         link("line", "Mesh", "instance", "Instance"),
         link("instance", "Instances", "out", "Geometry")],
    ))
    with pytest.raises(GNInstanceError, match="Points must be a point mesh"):
        count_tree(tree, 10)

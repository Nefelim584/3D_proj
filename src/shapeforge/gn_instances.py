"""F18: a bounded Geometry Nodes subset executed on the CPU.

The tree language is a strict allowlist: one ``Geometry`` group input is copied
onto the points of Mesh Line or Mesh Grid meshes through Instance On Points,
optionally moved by rigid Transform nodes or combined by Join Geometry. Nothing
else is accepted, so a recipe cannot smuggle arbitrary Blender nodes into an
array.

``count_tree`` computes the exact number of source copies *before* any pose is
built. ``tree_poses`` then returns those copies' transforms in the order Blender
realizes them. A pose is ``(R, t)`` with ``point_out = R @ point_in + t``, where
``R`` is a proper right-handed orthonormal rotation stored row-major and ``t``
is in recipe metres. Array element origins are the element's authored local
zero, never an automatically centred bounding box.

Only stdlib, :mod:`shapeforge.gn`, :mod:`shapeforge.geometry` and other
pydantic-free modules are imported at runtime, so Blender's bundled Python can
evaluate a tree without loading the recipe schemas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from .assembly_limits import MAX_ASSEMBLY_COORDINATE_M
from .geometry import Vec3
from .gn import GNLinkSpec, GNNodeSpec, GNTreeSpec, GNValidationError
from .gn_library import get_tree
from .quality_profile import MAX_ARRAY_ELEMENTS

Mat3 = tuple[Vec3, Vec3, Vec3]
#: ``(R, t)`` with ``out_m = R @ in_m + t``. Identical to ``patterns.Pose``.
Pose = tuple[Mat3, Vec3]

__all__ = ["GNInstanceError", "Pose", "count_tree", "line_tree", "parse_tree", "tree_poses"]

_GEOMETRY = "NodeSocketGeometry"
_IDENTITY: Pose = (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0))

_MAX_NODES = 64
_MAX_LINKS = 256
_MAX_ROTATION_RADIANS = 1.0e6

_TREE_KEYS: Final = frozenset({"name", "version", "interface", "nodes", "links", "output_node"})
_NODE_KEYS: Final = frozenset({"id", "type", "name", "location", "properties", "inputs"})
_LINK_KEYS: Final = frozenset({"from_node", "from_socket", "to_node", "to_socket"})
_SOCKET_KEYS: Final = frozenset({"name", "type"})

_ALLOWED_NODE_TYPES: Final = frozenset({
    "NodeGroupInput",
    "NodeGroupOutput",
    "GeometryNodeMeshLine",
    "GeometryNodeMeshGrid",
    "GeometryNodeInstanceOnPoints",
    "GeometryNodeTransform",
    "GeometryNodeJoinGeometry",
})

#: Input sockets that must be literal values; linking them is outside the subset.
_LITERAL_INPUTS: Final[dict[str, frozenset[str]]] = {
    "GeometryNodeMeshLine": frozenset({"Count", "Start Location", "Offset"}),
    "GeometryNodeMeshGrid": frozenset({"Size X", "Size Y", "Vertices X", "Vertices Y"}),
    "GeometryNodeInstanceOnPoints": frozenset({"Selection", "Pick Instance", "Instance Index", "Rotation", "Scale"}),
    "GeometryNodeTransform": frozenset({"Mode", "Translation", "Rotation", "Scale"}),
}

#: Input sockets that must carry exactly one link (Join Geometry takes one or more).
_LINKED_INPUTS: Final[dict[str, tuple[str, ...]]] = {
    "GeometryNodeInstanceOnPoints": ("Points", "Instance"),
    "GeometryNodeTransform": ("Geometry",),
    "GeometryNodeJoinGeometry": ("Geometry",),
    "NodeGroupOutput": ("Geometry",),
}

_NODE_PROPERTIES: Final[dict[str, frozenset[str]]] = {
    "GeometryNodeMeshLine": frozenset({"mode", "count_mode"}),
}

_CANONICAL_OUTPUT: Final[dict[str, str]] = {
    "NodeGroupInput": "Geometry",
    "GeometryNodeMeshLine": "Mesh",
    "GeometryNodeMeshGrid": "Mesh",
    "GeometryNodeInstanceOnPoints": "Instances",
    "GeometryNodeTransform": "Geometry",
    "GeometryNodeJoinGeometry": "Geometry",
}


class GNInstanceError(GNValidationError):
    """The tree leaves the bounded instancing subset or exceeds its limit."""


# --------------------------------------------------------------------------- algebra


def _add(a: Vec3, b: Vec3) -> Vec3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _matvec(matrix: Mat3, value: Vec3) -> Vec3:
    return (
        math.fsum(matrix[0][j] * value[j] for j in range(3)),
        math.fsum(matrix[1][j] * value[j] for j in range(3)),
        math.fsum(matrix[2][j] * value[j] for j in range(3)),
    )


def _matmul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(math.fsum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def _apply(pose: Pose, point: Vec3) -> Vec3:
    return _add(_matvec(pose[0], point), pose[1])


def _compose(outer: Pose, inner: Pose) -> Pose:
    """``outer(inner(x))`` for rigid poses."""
    return _matmul(outer[0], inner[0]), _add(_matvec(outer[0], inner[1]), outer[1])


def _euler_xyz(rotation: Vec3) -> Mat3:
    """Blender's ``Euler(..., 'XYZ').to_matrix()``: ``Rz @ Ry @ Rx``."""
    x, y, z = rotation
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rotate_x: Mat3 = ((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx))
    rotate_y: Mat3 = ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy))
    rotate_z: Mat3 = ((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0))
    return _matmul(rotate_z, _matmul(rotate_y, rotate_x))


# --------------------------------------------------------------------------- literals


def _literal(node: GNNodeSpec, socket: str, default: Any) -> Any:
    return node.inputs.get(socket, default)


def _number(node: GNNodeSpec, socket: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise GNInstanceError(f"node {node.id!r}: {socket} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise GNInstanceError(f"node {node.id!r}: {socket} is out of range") from None
    if not math.isfinite(number):
        raise GNInstanceError(f"node {node.id!r}: {socket} must be finite")
    return number


def _count_input(node: GNNodeSpec, socket: str, default: int) -> int:
    value = _literal(node, socket, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise GNInstanceError(f"node {node.id!r}: {socket} must be an integer")
    if not 1 <= value <= MAX_ARRAY_ELEMENTS:
        raise GNInstanceError(
            f"node {node.id!r}: {socket} must be between 1 and {MAX_ARRAY_ELEMENTS}, got {value}"
        )
    return value


def _vector_input(node: GNNodeSpec, socket: str, default: Vec3, limit: float) -> Vec3:
    value = _literal(node, socket, default)
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise GNInstanceError(f"node {node.id!r}: {socket} must be a three-number vector")
    coordinates = tuple(_number(node, socket, item) for item in value)
    outside = [coordinate for coordinate in coordinates if abs(coordinate) > limit]
    if outside:
        raise GNInstanceError(f"node {node.id!r}: {socket} exceeds the {limit:g} coordinate limit")
    return cast(Vec3, coordinates)


def _rotation_input(node: GNNodeSpec, socket: str) -> Mat3:
    value = _literal(node, socket, None)
    if value is None:
        return _IDENTITY[0]
    return _euler_xyz(_vector_input(node, socket, (0.0, 0.0, 0.0), _MAX_ROTATION_RADIANS))


def _rigid_scale(node: GNNodeSpec, socket: str) -> None:
    """Instancing and transforms in this subset never scale."""
    value = _literal(node, socket, None)
    if value is None:
        return
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise GNInstanceError(f"node {node.id!r}: {socket} must be a three-number vector")
    if any(isinstance(item, bool) or item != 1.0
           for item in value):
        raise GNInstanceError(f"node {node.id!r}: {socket} must be [1, 1, 1]; non-rigid transforms are not supported")


def _flag_input(node: GNNodeSpec, socket: str, expected: bool) -> None:
    value = _literal(node, socket, None)
    if value is not None and (not isinstance(value, bool) or value is not expected):
        raise GNInstanceError(f"node {node.id!r}: {socket} must be {str(expected).lower()} in this subset")


def _index_input(node: GNNodeSpec, socket: str) -> None:
    value = _literal(node, socket, None)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value != 0):
        raise GNInstanceError(f"node {node.id!r}: {socket} must be 0; indexed instancing is not supported")


def _mode_input(node: GNNodeSpec, socket: str) -> None:
    value = _literal(node, socket, None)
    if value is not None and value != "Components":
        raise GNInstanceError(f"node {node.id!r}: {socket} must be 'Components', got {value!r}")


def _line_properties(node: GNNodeSpec) -> None:
    mode = node.properties.get("mode", "OFFSET")
    if mode != "OFFSET":
        raise GNInstanceError(f"node {node.id!r}: Mesh Line supports offset mode only, got {mode!r}")
    count_mode = node.properties.get("count_mode", "TOTAL")
    if count_mode != "TOTAL":
        raise GNInstanceError(f"node {node.id!r}: Mesh Line supports Count mode only, got {count_mode!r}")


def _grid_values(node: GNNodeSpec) -> tuple[float, float, int, int]:
    size_x = _number(node, "Size X", _literal(node, "Size X", 1.0))
    size_y = _number(node, "Size Y", _literal(node, "Size Y", 1.0))
    if size_x < 0.0 or size_y < 0.0 or size_x > MAX_ASSEMBLY_COORDINATE_M or size_y > MAX_ASSEMBLY_COORDINATE_M:
        raise GNInstanceError(f"node {node.id!r}: Mesh Grid sizes must be between 0 and {MAX_ASSEMBLY_COORDINATE_M}")
    vertices_x = _count_input(node, "Vertices X", 3)
    vertices_y = _count_input(node, "Vertices Y", 3)
    points = vertices_x * vertices_y
    if points > MAX_ARRAY_ELEMENTS:
        raise GNInstanceError(
            f"node {node.id!r}: Mesh Grid would create {points} points; the cap is {MAX_ARRAY_ELEMENTS}"
        )
    return size_x, size_y, vertices_x, vertices_y


def _validate_literals(node: GNNodeSpec) -> None:
    if node.type == "GeometryNodeMeshLine":
        _line_properties(node)
        _count_input(node, "Count", 10)
        _vector_input(node, "Start Location", (0.0, 0.0, 0.0), MAX_ASSEMBLY_COORDINATE_M)
        _vector_input(node, "Offset", (0.0, 0.0, 1.0), MAX_ASSEMBLY_COORDINATE_M)
    elif node.type == "GeometryNodeMeshGrid":
        _grid_values(node)
    elif node.type == "GeometryNodeInstanceOnPoints":
        _flag_input(node, "Selection", True)
        _flag_input(node, "Pick Instance", False)
        _index_input(node, "Instance Index")
        _rotation_input(node, "Rotation")
        _rigid_scale(node, "Scale")
    elif node.type == "GeometryNodeTransform":
        _mode_input(node, "Mode")
        _vector_input(node, "Translation", (0.0, 0.0, 0.0), MAX_ASSEMBLY_COORDINATE_M)
        _rotation_input(node, "Rotation")
        _rigid_scale(node, "Scale")


def _transform_pose(node: GNNodeSpec) -> Pose:
    translation = _vector_input(node, "Translation", (0.0, 0.0, 0.0), MAX_ASSEMBLY_COORDINATE_M)
    return _rotation_input(node, "Rotation"), translation


# --------------------------------------------------------------------------- point meshes


def _line_points(node: GNNodeSpec) -> tuple[Vec3, ...]:
    count = _count_input(node, "Count", 10)
    start = _vector_input(node, "Start Location", (0.0, 0.0, 0.0), MAX_ASSEMBLY_COORDINATE_M)
    offset = _vector_input(node, "Offset", (0.0, 0.0, 1.0), MAX_ASSEMBLY_COORDINATE_M)
    return tuple(
        (start[0] + index * offset[0], start[1] + index * offset[1], start[2] + index * offset[2])
        for index in range(count)
    )


def _grid_points(node: GNNodeSpec) -> tuple[Vec3, ...]:
    """Blender vertex order: the X index varies slowest, the Y index fastest."""
    size_x, size_y, vertices_x, vertices_y = _grid_values(node)

    def stations(size: float, vertices: int) -> list[float]:
        if vertices == 1:
            return [0.0]
        step = size / (vertices - 1)
        return [-size / 2.0 + index * step for index in range(vertices)]

    ys = stations(size_y, vertices_y)
    return tuple((x, y, 0.0) for x in stations(size_x, vertices_x) for y in ys)


# --------------------------------------------------------------------------- schema


def _keys(mapping: dict[Any, Any], allowed: frozenset[str], label: str) -> None:
    extra = sorted(str(key) for key in set(mapping) - allowed)
    if extra:
        raise GNInstanceError(f"{label} has unsupported keys: {', '.join(extra)}")


def _bound_tree_dict(data: dict[str, Any]) -> None:
    """Bound the raw document size and shape before the shared schema copies it."""
    if not isinstance(data, dict):
        raise GNInstanceError("node_tree must be an object")
    _keys(data, _TREE_KEYS, "node_tree")
    if not isinstance(data.get("output_node", "group_output"), str):
        raise GNInstanceError("output_node must be a string")
    if type(data.get("version", 1)) is not int or data.get("version", 1) != 1:
        raise GNInstanceError("only version 1 node trees are supported")
    interface = data.get("interface", {})
    if not isinstance(interface, dict):
        raise GNInstanceError("node_tree.interface must be an object")
    _keys(interface, frozenset({"inputs", "outputs"}), "node_tree.interface")
    for label in ("inputs", "outputs"):
        sockets = interface.get(label, [])
        if not isinstance(sockets, list):
            raise GNInstanceError(f"node_tree.interface.{label} must be an array")
        for index, socket in enumerate(sockets):
            if not isinstance(socket, dict):
                raise GNInstanceError(f"node_tree.interface.{label}[{index}] must be an object")
            _keys(socket, _SOCKET_KEYS, f"node_tree.interface.{label}[{index}]")
    nodes = data.get("nodes", [])
    if not isinstance(nodes, list) or len(nodes) > _MAX_NODES:
        raise GNInstanceError(f"node_tree.nodes must be an array of at most {_MAX_NODES} nodes")
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise GNInstanceError(f"node_tree.nodes[{index}] must be an object")
        _keys(node, _NODE_KEYS, f"node_tree.nodes[{index}]")
        location = node.get("location", [0., 0.])
        if not isinstance(location, list | tuple) or len(location) != 2 or any(
            type(x) not in (int, float) or not -1e6 <= x <= 1e6 for x in location
        ):
            raise GNInstanceError(f"node_tree.nodes[{index}].location must be two finite coordinates")
    links = data.get("links", [])
    if not isinstance(links, list) or len(links) > _MAX_LINKS:
        raise GNInstanceError(f"node_tree.links must be an array of at most {_MAX_LINKS} links")
    for index, link in enumerate(links):
        if not isinstance(link, dict):
            raise GNInstanceError(f"node_tree.links[{index}] must be an object")
        _keys(link, _LINK_KEYS, f"node_tree.links[{index}]")


def parse_tree(data: dict[str, Any]) -> GNTreeSpec:
    """Bound ``data``, validate it against the shared schema, then the subset."""
    _bound_tree_dict(data)
    tree = GNTreeSpec.from_dict(data)
    _check(tree)
    return tree


def _check_interface(tree: GNTreeSpec) -> None:
    for label, sockets in (("input", tree.inputs), ("output", tree.outputs)):
        if len(sockets) != 1:
            raise GNInstanceError(f"node tree must expose exactly one {label} socket named 'Geometry'")
        socket = sockets[0]
        if not isinstance(socket, dict):
            raise GNInstanceError(f"the {label} socket must be an object")
        _keys(socket, _SOCKET_KEYS, f"the {label} socket")
        if socket.get("name") != "Geometry":
            raise GNInstanceError(f"the {label} socket must be named 'Geometry'")
        if socket.get("type", _GEOMETRY) != _GEOMETRY:
            raise GNInstanceError(f"the {label} socket must be a {_GEOMETRY}")


def _check_nodes(tree: GNTreeSpec) -> dict[str, GNNodeSpec]:
    if not tree.nodes or len(tree.nodes) > _MAX_NODES:
        raise GNInstanceError(f"node tree must contain between 1 and {_MAX_NODES} nodes")
    nodes: dict[str, GNNodeSpec] = {}
    for node in tree.nodes:
        if node.id in nodes:
            raise GNInstanceError(f"duplicate node id {node.id!r}")
        nodes[node.id] = node
    if tree.output_node not in nodes:
        raise GNInstanceError(f"output_node {tree.output_node!r} does not exist")
    if nodes[tree.output_node].type != "NodeGroupOutput":
        raise GNInstanceError("output_node must reference a NodeGroupOutput")
    inputs = [node for node in tree.nodes if node.type == "NodeGroupInput"]
    if len(inputs) != 1:
        raise GNInstanceError("node tree must contain exactly one NodeGroupInput")

    for node in tree.nodes:
        if node.type not in _ALLOWED_NODE_TYPES:
            raise GNInstanceError(f"node {node.id!r}: type {node.type!r} is not supported by the instancing subset")
        if node.name is not None and not isinstance(node.name, str):
            raise GNInstanceError(f"node {node.id!r}: name must be a string")
        if not isinstance(node.location, tuple | list) or len(node.location) != 2:
            raise GNInstanceError(f"node {node.id!r}: location must be [x, y]")
        for coordinate in node.location:
            _number(node, "location", coordinate)
        if not isinstance(node.properties, dict):
            raise GNInstanceError(f"node {node.id!r}: properties must be an object")
        if not isinstance(node.inputs, dict):
            raise GNInstanceError(f"node {node.id!r}: inputs must be an object")

        allowed_properties = _NODE_PROPERTIES.get(node.type, frozenset())
        extra = sorted(str(key) for key in set(node.properties) - allowed_properties)
        if extra:
            raise GNInstanceError(f"node {node.id!r}: unsupported properties: {', '.join(extra)}")

        literals = _LITERAL_INPUTS.get(node.type, frozenset())
        linked = _LINKED_INPUTS.get(node.type, ())
        for socket in sorted(node.inputs, key=str):
            if node.inputs[socket] is None:
                raise GNInstanceError(f"node {node.id!r}: {socket} cannot be null")
            if socket in linked:
                raise GNInstanceError(f"node {node.id!r}: input {socket!r} must be linked, not a literal")
            if socket not in literals:
                raise GNInstanceError(f"node {node.id!r}: unsupported input socket {socket!r}")
        _validate_literals(node)
    return nodes


def _check(tree: GNTreeSpec) -> dict[str, list[GNLinkSpec]]:
    """Validate the bounded subset and return incoming links grouped by node."""
    _check_interface(tree)
    nodes = _check_nodes(tree)
    if len(tree.links) > _MAX_LINKS:
        raise GNInstanceError(f"node tree must contain at most {_MAX_LINKS} links")

    incoming: dict[str, list[GNLinkSpec]] = {node_id: [] for node_id in nodes}
    by_socket: dict[tuple[str, str], list[GNLinkSpec]] = {}
    seen: set[tuple[str, str, str, str]] = set()
    for link in tree.links:
        if link.from_node not in nodes:
            raise GNInstanceError(f"link references unknown node {link.from_node!r}")
        if link.to_node not in nodes:
            raise GNInstanceError(f"link references unknown node {link.to_node!r}")
        key = (link.from_node, link.from_socket, link.to_node, link.to_socket)
        if key in seen:
            raise GNInstanceError(f"duplicate link {key!r}")
        seen.add(key)
        expected = _CANONICAL_OUTPUT.get(nodes[link.from_node].type)
        if expected is None or link.from_socket != expected:
            raise GNInstanceError(
                f"node {link.from_node!r}: output {link.from_socket!r} is not a geometry output of this subset"
            )
        incoming[link.to_node].append(link)
        by_socket.setdefault((link.to_node, link.to_socket), []).append(link)

    for node in tree.nodes:
        linked = _LINKED_INPUTS.get(node.type, ())
        for socket in linked:
            found = by_socket.get((node.id, socket), [])
            if node.type == "GeometryNodeJoinGeometry":
                if not found:
                    raise GNInstanceError(f"node {node.id!r}: input 'Geometry' needs at least one link")
            elif len(found) != 1:
                raise GNInstanceError(
                    f"node {node.id!r}: input {socket!r} needs exactly one link, found {len(found)}"
                )
    for (to_node, socket), _links in by_socket.items():
        if socket not in _LINKED_INPUTS.get(nodes[to_node].type, ()):
            raise GNInstanceError(f"node {to_node!r}: input {socket!r} must be a literal, not a link")

    _check_cycles(tree, incoming)
    _check_reachable(tree, incoming)
    return incoming


def _check_cycles(tree: GNTreeSpec, incoming: dict[str, list[GNLinkSpec]]) -> None:
    state: dict[str, int] = {}

    def visit(node_id: str) -> None:
        if state.get(node_id) == 1:
            raise GNInstanceError(f"cycle detected at node {node_id!r}")
        if state.get(node_id) == 2:
            return
        state[node_id] = 1
        for link in incoming[node_id]:
            visit(link.from_node)
        state[node_id] = 2

    for node in tree.nodes:
        visit(node.id)


def _check_reachable(tree: GNTreeSpec, incoming: dict[str, list[GNLinkSpec]]) -> None:
    reachable = {tree.output_node}
    pending = [tree.output_node]
    while pending:
        for link in incoming[pending.pop()]:
            if link.from_node not in reachable:
                reachable.add(link.from_node)
                pending.append(link.from_node)
    group_inputs = [node.id for node in tree.nodes if node.type == "NodeGroupInput"]
    if group_inputs and group_inputs[0] not in reachable:
        raise GNInstanceError(
            "the Group Input Geometry must reach the output through Instance On Points; "
            "a bare point mesh is not an instance array"
        )
    unreachable = sorted(node.id for node in tree.nodes if node.id not in reachable)
    if unreachable:
        raise GNInstanceError(f"unreachable nodes: {', '.join(unreachable)}")


# --------------------------------------------------------------------------- evaluation


@dataclass(frozen=True, slots=True)
class _Points:
    vertices: tuple[Vec3, ...]


@dataclass(frozen=True, slots=True)
class _Sources:
    poses: tuple[Pose, ...]


_Value = _Points | _Sources


@dataclass(frozen=True, slots=True)
class _Shape:
    kind: Literal["points", "source"]
    count: int


class _Evaluator:
    """Two passes: counts only, then exact values for an already bounded tree."""

    def __init__(self, tree: GNTreeSpec) -> None:
        self.tree = tree
        self.nodes = {node.id: node for node in tree.nodes}
        self.incoming = _check(tree)
        self._shapes: dict[str, _Shape] = {}
        self._values: dict[str, _Value] = {}

    def _source(self, node: GNNodeSpec, socket: str) -> str:
        return next(link.from_node for link in self.incoming[node.id] if link.to_socket == socket)

    def measure(self, node_id: str) -> _Shape:
        cached = self._shapes.get(node_id)
        if cached is not None:
            return cached
        node = self.nodes[node_id]
        kind = node.type
        shape: _Shape
        if kind == "NodeGroupInput":
            shape = _Shape("source", 1)
        elif kind == "GeometryNodeMeshLine":
            shape = _Shape("points", _count_input(node, "Count", 10))
        elif kind == "GeometryNodeMeshGrid":
            _, _, vertices_x, vertices_y = _grid_values(node)
            shape = _Shape("points", vertices_x * vertices_y)
        elif kind == "GeometryNodeInstanceOnPoints":
            points = self.measure(self._source(node, "Points"))
            if points.kind != "points":
                raise GNInstanceError(
                    f"node {node.id!r}: Points must be a point mesh from Mesh Line or Mesh Grid, not instances"
                )
            instance = self.measure(self._source(node, "Instance"))
            if instance.kind != "source":
                raise GNInstanceError(
                    f"node {node.id!r}: Instance must be the Group Input Geometry, not a generated mesh"
                )
            shape = _Shape("source", points.count * instance.count)
        elif kind == "GeometryNodeTransform":
            shape = self.measure(self._source(node, "Geometry"))
        elif kind == "GeometryNodeJoinGeometry":
            kinds = {self.measure(link.from_node).kind for link in self.incoming[node_id]}
            if len(kinds) != 1:
                raise GNInstanceError(
                    f"node {node.id!r}: Join Geometry cannot mix point meshes with instances"
                )
            shape = _Shape(kinds.pop(), sum(self.measure(link.from_node).count
                                            for link in self.incoming[node_id]))
        elif kind == "NodeGroupOutput":
            shape = self.measure(self._source(node, "Geometry"))
        else:  # pragma: no cover - _check rejects anything else
            raise GNInstanceError(f"node {node.id!r}: unsupported type {kind!r}")
        self._shapes[node_id] = shape
        return shape

    def count(self, limit: int) -> int:
        # Validation keeps the Group Input reachable, and the only node that turns
        # a point mesh into copies requires the Group Input as its Instance. The
        # output is therefore always a source array, never a bare point mesh.
        shape = self.measure(self.tree.output_node)
        if shape.count > limit:
            raise GNInstanceError(f"instance count {shape.count} exceeds the limit {limit}")
        return shape.count

    def value(self, node_id: str) -> _Value:
        cached = self._values.get(node_id)
        if cached is not None:
            return cached
        node = self.nodes[node_id]
        kind = node.type
        value: _Value
        if kind == "NodeGroupInput":
            value = _Sources((_IDENTITY,))
        elif kind == "GeometryNodeMeshLine":
            value = _Points(_line_points(node))
        elif kind == "GeometryNodeMeshGrid":
            value = _Points(_grid_points(node))
        elif kind == "GeometryNodeTransform":
            pose = _transform_pose(node)
            inner = self.value(self._source(node, "Geometry"))
            if isinstance(inner, _Points):
                value = _Points(tuple(_apply(pose, point) for point in inner.vertices))
            else:
                value = _Sources(tuple(_compose(pose, item) for item in inner.poses))
        elif kind == "GeometryNodeInstanceOnPoints":
            points = cast(_Points, self.value(self._source(node, "Points")))
            prototype = cast(_Sources, self.value(self._source(node, "Instance")))
            rotation = _rotation_input(node, "Rotation")
            value = _Sources(tuple(
                _compose((rotation, point), item) for point in points.vertices for item in prototype.poses
            ))
        elif kind == "GeometryNodeJoinGeometry":
            # Blender's multi-input socket lists the newest link first and Join
            # Geometry concatenates in socket order, so the realized order is the
            # reverse of the authored link order.
            ordered = [self.value(link.from_node) for link in reversed(self.incoming[node_id])]
            if isinstance(ordered[0], _Points):
                value = _Points(tuple(point for part in ordered for point in cast(_Points, part).vertices))
            else:
                value = _Sources(tuple(item for part in ordered for item in cast(_Sources, part).poses))
        elif kind == "NodeGroupOutput":
            value = self.value(self._source(node, "Geometry"))
        else:  # pragma: no cover - _check rejects anything else
            raise GNInstanceError(f"node {node.id!r}: unsupported type {kind!r}")
        self._values[node_id] = value
        return value


def _limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_ARRAY_ELEMENTS:
        raise GNInstanceError(f"instance limit must be an integer between 1 and {MAX_ARRAY_ELEMENTS}")
    return limit


def count_tree(tree: GNTreeSpec, limit: int) -> int:
    """Return the exact number of source copies, rejecting anything over ``limit``."""
    return _Evaluator(tree).count(_limit(limit))


def tree_poses(tree: GNTreeSpec, limit: int) -> list[Pose]:
    """Return one rigid source pose per copy, in Blender's realized instance order."""
    evaluator = _Evaluator(tree)
    evaluator.count(_limit(limit))
    return list(cast(_Sources, evaluator.value(tree.output_node)).poses)


def line_tree(count: int, step_m: float) -> GNTreeSpec:
    """Customize the library's editable source array."""
    tree = get_tree("line")
    line = next(node for node in tree.nodes if node.id == "line")
    line.inputs.update({"Count": count, "Offset": [step_m, 0., 0.]})
    _validate_literals(line)
    return tree

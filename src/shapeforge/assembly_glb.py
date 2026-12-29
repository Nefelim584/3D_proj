"""Measure an exported assembly GLB in world space.

``assembly_publication`` already proves the container is well formed. This
module answers a different question: does the file that a user would open still
contain the geometry and the placement that the accepted scene declares? It
parses positions and node transforms directly, so a rotated part is measured by
its actual vertices instead of the axis-aligned box of its local bounds.

glTF is Y-up while the assembly scene is Blender's Z-up, so world bounds come
back mapped to the scene frame. Only the transforms the exporter can emit are
supported: translation, optional quaternion rotation and optional uniform or
per-axis scale on a flat node list.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import product
from pathlib import Path
from typing import Any

from PIL import Image

__all__ = [
    "GlbBufferAudit",
    "GlbError",
    "GlbExternalDependency",
    "GlbImageReport",
    "GlbInspection",
    "GlbMaterialReport",
    "GlbMeasurement",
    "GlbNodeReport",
    "GlbPrimitiveReport",
    "GlbSceneMatchReport",
    "inspect_glb",
    "measure_glb",
    "verify_glb_against_scene",
]

_HEADER = struct.Struct("<4sII")
_CHUNK = struct.Struct("<I4s")
_JSON = b"JSON"
_BINARY = b"BIN\x00"
_FLOAT = 5126
_ARRAY_BUFFER = 34962
_VEC3 = "VEC3"
_MAX_NODES = 4096
_MAX_FLOAT_COUNT = 12_000_000


class GlbError(ValueError):
    """The exported GLB does not describe the accepted scene."""


@dataclass(frozen=True, slots=True)
class GlbMeasurement:
    """World-space bounds of the exported meshes, plus per-name spans."""

    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    parts: dict[str, tuple[float, float, float]]
    triangles: int
    texels: int

    @property
    def size(self) -> tuple[float, float, float]:
        low, high = self.bounds_min, self.bounds_max
        return high[0] - low[0], high[1] - low[1], high[2] - low[2]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounds": {"min": list(self.bounds_min), "max": list(self.bounds_max)},
            "size_m": list(self.size),
            "parts": {name: list(span) for name, span in sorted(self.parts.items())},
            "triangles": self.triangles,
            "texels": self.texels,
        }


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    with path.open("rb") as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise GlbError("GLB header is truncated")
        magic, version, size = _HEADER.unpack(header)
        if magic != b"glTF" or version != 2 or size != path.stat().st_size:
            raise GlbError("invalid GLB version or length")
        document: dict[str, Any] | None = None
        binary = b""
        offset = _HEADER.size
        while offset < size:
            stream.seek(offset)
            chunk = stream.read(_CHUNK.size)
            if len(chunk) != _CHUNK.size:
                raise GlbError("GLB chunk header is truncated")
            length, kind = _CHUNK.unpack(chunk)
            if length > size - offset - _CHUNK.size:
                raise GlbError("GLB chunk length exceeds the file")
            payload = stream.read(length)
            if len(payload) != length:
                raise GlbError("GLB chunk is truncated")
            if kind == _JSON:
                try:
                    document = json.loads(payload)
                except ValueError as exc:
                    raise GlbError(f"GLB JSON chunk is invalid: {exc}") from None
                if not isinstance(document, dict):
                    raise GlbError("GLB JSON chunk must be an object")
            elif kind == _BINARY:
                binary = payload
            offset += _CHUNK.size + length
    if document is None:
        raise GlbError("GLB has no JSON chunk")
    return document, binary


def _array(document: dict[str, Any], name: str, label: str) -> list[Any]:
    value = document.get(name, [])
    if not isinstance(value, list):
        raise GlbError(f"{label} must be a list")
    return value


def _mapping(document: dict[str, Any], name: str, index: object, label: str) -> dict[str, Any]:
    items = _array(document, name, name)
    if type(index) is not int or not 0 <= index < len(items) or not isinstance(items[index], dict):
        raise GlbError(f"{label} references a missing {name} entry")
    return items[index]


def _positions(
    document: dict[str, Any], binary: bytes, accessor_index: object, label: str,
) -> list[tuple[float, float, float]]:
    accessor = _mapping(document, "accessors", accessor_index, label)
    if accessor.get("componentType") != _FLOAT or accessor.get("type") != _VEC3:
        raise GlbError(f"{label} must be a float VEC3 accessor")
    count = accessor.get("count")
    if type(count) is not int or not 1 <= count <= _MAX_FLOAT_COUNT:
        raise GlbError(f"{label} has an invalid vertex count")
    view = _mapping(document, "bufferViews", accessor.get("bufferView"), label)
    if view.get("target", _ARRAY_BUFFER) != _ARRAY_BUFFER:
        raise GlbError(f"{label} buffer view is not vertex data")
    stride = view.get("byteStride") or 12
    if type(stride) is not int or stride < 12 or stride % 4:
        raise GlbError(f"{label} has an invalid byte stride")
    start = (view.get("byteOffset") or 0) + (accessor.get("byteOffset") or 0)
    if type(start) is not int or start < 0:
        raise GlbError(f"{label} has an invalid byte offset")
    needed = start + stride * (count - 1) + 12
    if needed > len(binary):
        raise GlbError(f"{label} reads past the binary chunk")
    return [struct.unpack_from("<3f", binary, start + stride * index) for index in range(count)]


def _quaternion(value: object, label: str) -> tuple[float, float, float, float]:
    if value is None:
        return (0.0, 0.0, 0.0, 1.0)  # glTF stores x, y, z, w.
    if not isinstance(value, list) or len(value) != 4:
        raise GlbError(f"{label} rotation must be a quaternion")
    numbers = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)) or not math.isfinite(component):
            raise GlbError(f"{label} rotation must be finite")
        numbers.append(float(component))
    norm = math.sqrt(sum(item * item for item in numbers))
    if norm <= 0.0:
        raise GlbError(f"{label} rotation must not be zero")
    return tuple(item / norm for item in numbers)  # type: ignore[return-value]


def _transform(
    point: tuple[float, float, float],
    translation: tuple[float, float, float],
    rotation: tuple[float, float, float, float],
    scale: tuple[float, float, float],
) -> tuple[float, float, float]:
    x, y, z = (point[index] * scale[index] for index in range(3))
    qx, qy, qz, qw = rotation
    # v' = v + 2 q_vec x (q_vec x v + w v), the standard quaternion rotation.
    tx = 2.0 * (qy * z - qz * y)
    ty = 2.0 * (qz * x - qx * z)
    tz = 2.0 * (qx * y - qy * x)
    return (
        x + qw * tx + (qy * tz - qz * ty) + translation[0],
        y + qw * ty + (qz * tx - qx * tz) + translation[1],
        z + qw * tz + (qx * ty - qy * tx) + translation[2],
    )


def _vector(value: object, default: tuple[float, float, float], label: str) -> tuple[float, float, float]:
    if value is None:
        return default
    if not isinstance(value, list) or len(value) != 3:
        raise GlbError(f"{label} must be a three-number list")
    numbers = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)) or not math.isfinite(component):
            raise GlbError(f"{label} must contain finite numbers")
        numbers.append(float(component))
    return (numbers[0], numbers[1], numbers[2])


def _embedded_texels(document: dict[str, Any], binary: bytes) -> int:
    """Count base-level image pixels once per stored view, not once per instance or channel."""
    seen: set[int] = set()
    total = 0
    for image in _array(document, "images", "images"):
        if not isinstance(image, dict):
            raise GlbError("invalid GLB image")
        if "bufferView" not in image:
            raise GlbError("GLB image is not embedded")
        index = image["bufferView"]
        view = _mapping(document, "bufferViews", index, "image")
        if index in seen:
            continue
        seen.add(index)
        start, size = view.get("byteOffset", 0), view.get("byteLength")
        if (view.get("buffer") != 0 or type(start) is not int or type(size) is not int
                or start < 0 or size <= 0 or start + size > len(binary)):
            raise GlbError("invalid embedded image range")
        try:
            with Image.open(BytesIO(memoryview(binary)[start:start + size]), formats=("PNG", "JPEG")) as pixels:
                total += pixels.width * pixels.height
        except (OSError, Image.DecompressionBombError) as exc:
            raise GlbError(f"invalid embedded image: {exc}") from exc
    return total


type Point = tuple[float, float, float]
type Geometry = tuple[list[Point], list[tuple[int, int, int]]]


def _triangles(document: dict[str, Any], binary: bytes, primitive: dict[str, Any],
               points: list[Point], limit: int) -> list[tuple[Point, Point, Point]]:
    if primitive.get("mode", 4) != 4:
        raise GlbError("array primitive must be triangles")
    if "indices" not in primitive:
        indices: range | tuple[int, ...] = range(len(points))
    else:
        accessor = _mapping(document, "accessors", primitive["indices"], "indices")
        view = _mapping(document, "bufferViews", accessor.get("bufferView"), "indices")
        component = accessor.get("componentType")
        if type(component) is not int:
            raise GlbError("invalid index component type")
        code = {5121: "B", 5123: "H", 5125: "I"}.get(component)
        n = accessor.get("count")
        if not code or accessor.get("type") != "SCALAR" or type(n) is not int or not 0 < n <= limit * 3:
            raise GlbError("invalid array index count or type")
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        if type(start) is not int or start < 0 or start + n * struct.calcsize(code) > len(binary):
            raise GlbError("invalid array index range")
        indices = struct.unpack_from(f"<{n}{code}", binary, start)
    if len(indices) % 3 or len(indices) > limit * 3 or any(i >= len(points) for i in indices):
        raise GlbError("invalid array triangle indices")
    return [(points[a], points[b], points[c]) for a, b, c in zip(*[iter(indices)] * 3, strict=True)]


def _match_array(name: str, expected: Geometry, actual: list[tuple[Point, Point, Point]]) -> None:
    """Compare the triangle multiset, allowing reordered faces and split UV vertices."""
    vertices, faces = expected
    if len(faces) != len(actual):
        raise GlbError(f"{name}: evaluated and exported triangle counts differ")
    tolerance = max(2e-6, max(abs(x) for v in vertices for x in v) * 1e-6)
    cells = defaultdict(list)

    def cell(tri: tuple[Point, Point, Point]) -> tuple[int, ...]:
        return tuple(math.floor(sum(row) / (3*tolerance)) for row in zip(*tri, strict=True))

    for face in actual:
        cells[cell(face)].append(face)
    for a, b, c in faces:
        target = vertices[a], vertices[b], vertices[c]
        key = cell(target)
        for offset in product((0, -1, 1), repeat=3):
            bucket = cells.get(tuple(i+j for i, j in zip(key, offset)))
            if not bucket:
                continue
            match = next((i for i, tri in enumerate(bucket) if any(
                all(math.dist(p, tri[(j+k) % 3]) <= tolerance for j, p in enumerate(target))
                for k in range(3))), None)
            if match is not None:
                bucket.pop(match)
                break
        else:
            raise GlbError(f"{name}: exported triangles differ from evaluated array")


def measure_glb(path: Path, *, arrays: dict[str, Geometry] | None = None) -> GlbMeasurement:
    """Return world-space bounds and per-node spans for one exported GLB."""
    document, binary = _read(path)
    nodes = _array(document, "nodes", "nodes")
    if not 1 <= len(nodes) <= _MAX_NODES:
        raise GlbError("GLB must contain between 1 and 4096 nodes")
    low = [math.inf, math.inf, math.inf]
    high = [-math.inf, -math.inf, -math.inf]
    parts: dict[str, tuple[float, float, float]] = {}
    triangles = 0
    pending = dict(arrays or {})
    for index, node in enumerate(nodes):
        if not isinstance(node, dict) or "mesh" not in node:
            continue
        label = f"node[{index}]"
        name = node.get("name")
        if not isinstance(name, str) or not name:
            raise GlbError(f"{label} has no name")
        mesh = _mapping(document, "meshes", node["mesh"], label)
        translation = _vector(node.get("translation"), (0.0, 0.0, 0.0), f"{label}.translation")
        scale = _vector(node.get("scale"), (1.0, 1.0, 1.0), f"{label}.scale")
        if any(abs(component) <= 0.0 for component in scale):
            raise GlbError(f"{label}.scale must be nonzero")
        rotation = _quaternion(node.get("rotation"), label)
        node_low = [math.inf, math.inf, math.inf]
        node_high = [-math.inf, -math.inf, -math.inf]
        expected = pending.pop(name, None)
        actual: list[tuple[Point, Point, Point]] = []
        primitives = _array(mesh, "primitives", f"{label}.primitives")
        if not primitives:
            raise GlbError(f"{label} mesh has no primitives")
        for primitive_index, primitive in enumerate(primitives):
            if not isinstance(primitive, dict):
                raise GlbError(f"{label}.primitives[{primitive_index}] must be an object")
            attributes = primitive.get("attributes")
            if not isinstance(attributes, dict) or "POSITION" not in attributes:
                raise GlbError(f"{label} primitive has no POSITION attribute")
            positions = _positions(document, binary, attributes["POSITION"], f"{label} POSITION")
            for i, point in enumerate(positions):
                world = _transform(point, translation, rotation, scale)
                if expected is not None:
                    positions[i] = (world[0], -world[2], world[1])
                for axis in range(3):
                    low[axis] = min(low[axis], world[axis])
                    high[axis] = max(high[axis], world[axis])
                    node_low[axis] = min(node_low[axis], world[axis])
                    node_high[axis] = max(node_high[axis], world[axis])
            if expected is not None:
                actual.extend(_triangles(document, binary, primitive, positions, len(expected[1]) - len(actual)))
            if "indices" in primitive:
                indices = _mapping(document, "accessors", primitive["indices"], f"{label} indices")
                count = indices.get("count")
                if type(count) is not int or count < 0:
                    raise GlbError(f"{label} indices have an invalid count")
                triangles += count // 3
            else:
                triangles += len(positions) // 3
        if expected is not None:
            _match_array(name, expected, actual)
        parts[name] = (node_high[0] - node_low[0], node_high[1] - node_low[1], node_high[2] - node_low[2])
    if pending:
        raise GlbError(f"missing evaluated arrays: {sorted(pending)}")
    if not math.isfinite(low[0]):
        raise GlbError("GLB contains no measurable geometry")
    # glTF is Y-up: Blender (x, y, z) arrives as (x, z, -y).
    scene_min = (low[0], -high[2], low[1])
    scene_max = (high[0], -low[2], high[1])
    return GlbMeasurement(scene_min, scene_max, parts, triangles, _embedded_texels(document, binary))


# ─── F30: Deep GLB Inspection & Scene Verification ──────────────────────────

_COMPONENT_FORMAT: dict[int, tuple[str, int]] = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}
_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

type Mat4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

_MAT4_IDENTITY: Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
# P maps Blender Z-up (x, y, z) -> glTF Y-up (x, z, -y); det(P) = +1.
_P_ZUP_TO_GLTF: Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
_P_GLTF_TO_ZUP: Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)

_NON_VISUAL_PREFIXES = (
    "cutter_",
    "bool_tool_",
    "sf_cutter_",
    "sf_curve_",
    "col_",
    "collision_",
    "proxy_",
    "cage_",
    "diag_",
    "debug_",
    "anchor_",
    "gizmo_",
)
_NON_VISUAL_EXACT = frozenset({"ground", "camera", "keylight", "filllight", "rimlight"})
_NON_VISUAL_SUFFIXES = ("_frames", "_cutter", "_proxy", "_cage", "_control", "_curve")


def _mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    return tuple(
        tuple(
            sum(a[r][k] * b[k][c] for k in range(4))
            for c in range(4)
        )
        for r in range(4)
    )  # type: ignore[return-value]


def _mat4_point(m: Mat4, p: Point) -> Point:
    return (
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    )


def _mat3_det(m: Mat4) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _trs_to_mat4(
    translation: Point,
    rotation: tuple[float, float, float, float],
    scale: Point,
) -> Mat4:
    qx, qy, qz, qw = rotation
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    sx, sy, sz = scale
    return (
        ((1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy - wz)) * sy, (2.0 * (xz + wy)) * sz, translation[0]),
        ((2.0 * (xy + wz)) * sx, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz - wx)) * sz, translation[1]),
        ((2.0 * (xz - wy)) * sx, (2.0 * (yz + wx)) * sy, (1.0 - 2.0 * (xx + yy)) * sz, translation[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def _node_local_matrix(
    node: dict[str, Any], label: str,
) -> tuple[Mat4, Point, tuple[float, float, float, float], Point]:
    if "matrix" in node:
        raw = node["matrix"]
        if not isinstance(raw, list) or len(raw) != 16:
            raise GlbError(f"{label}.matrix must be a 16-number column-major list")
        vals: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                raise GlbError(f"{label}.matrix must contain finite numbers")
            vals.append(float(item))
        # Column-major glTF matrix -> row-major 4x4.
        mat: Mat4 = (
            (vals[0], vals[4], vals[8], vals[12]),
            (vals[1], vals[5], vals[9], vals[13]),
            (vals[2], vals[6], vals[10], vals[14]),
            (vals[3], vals[7], vals[11], vals[15]),
        )
        t = (mat[0][3], mat[1][3], mat[2][3])
        sx = math.sqrt(mat[0][0] ** 2 + mat[1][0] ** 2 + mat[2][0] ** 2)
        sy = math.sqrt(mat[0][1] ** 2 + mat[1][1] ** 2 + mat[2][1] ** 2)
        sz = math.sqrt(mat[0][2] ** 2 + mat[1][2] ** 2 + mat[2][2] ** 2)
        if _mat3_det(mat) < 0.0:
            sx = -sx
        return mat, t, (0.0, 0.0, 0.0, 1.0), (sx, sy, sz)
    translation = _vector(node.get("translation"), (0.0, 0.0, 0.0), f"{label}.translation")
    scale = _vector(node.get("scale"), (1.0, 1.0, 1.0), f"{label}.scale")
    if any(abs(component) <= 0.0 for component in scale):
        raise GlbError(f"{label}.scale must be nonzero")
    rotation = _quaternion(node.get("rotation"), label)
    return _trs_to_mat4(translation, rotation, scale), translation, rotation, scale


def _euler_xyz_deg_to_mat3(rotation_deg: Sequence[float]) -> tuple[Point, Point, Point]:
    rx, ry, rz = (math.radians(float(a)) for a in rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Rz @ Ry @ Rx, matching shapeforge.core.Transform.apply and Blender XYZ Euler.
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def _rotation_angle_deg(r_a: tuple[Point, Point, Point], r_b: tuple[Point, Point, Point]) -> float:
    trace = sum(
        r_a[i][k] * r_b[i][k]
        for i in range(3)
        for k in range(3)
    )
    cos_val = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return math.degrees(math.acos(cos_val))


def _mat4_rotation_part(m: Mat4) -> tuple[Point, Point, Point]:
    cols = []
    for c in range(3):
        vx, vy, vz = m[0][c], m[1][c], m[2][c]
        n = math.sqrt(vx * vx + vy * vy + vz * vz)
        if n <= 1e-12:
            cols.append((1.0 if c == 0 else 0.0, 1.0 if c == 1 else 0.0, 1.0 if c == 2 else 0.0))
        else:
            cols.append((vx / n, vy / n, vz / n))
    return (
        (cols[0][0], cols[1][0], cols[2][0]),
        (cols[0][1], cols[1][1], cols[2][1]),
        (cols[0][2], cols[1][2], cols[2][2]),
    )


def _is_non_visual_name(name: str) -> bool:
    low = name.strip().lower()
    if low in _NON_VISUAL_EXACT:
        return True
    if any(low.startswith(prefix) for prefix in _NON_VISUAL_PREFIXES):
        return True
    if any(low.endswith(suffix) for suffix in _NON_VISUAL_SUFFIXES):
        return True
    return False


def _unpack_accessor(
    document: dict[str, Any],
    binary: bytes,
    accessor_index: int,
    label: str,
) -> tuple[list[tuple[float | int, ...]], dict[str, Any]]:
    accessor = _mapping(document, "accessors", accessor_index, label)
    comp_type = accessor.get("componentType")
    acc_type = accessor.get("type")
    if type(comp_type) is not int or comp_type not in _COMPONENT_FORMAT:
        raise GlbError(f"{label} has unsupported componentType {comp_type!r}")
    if not isinstance(acc_type, str) or acc_type not in _TYPE_COMPONENTS:
        raise GlbError(f"{label} has unsupported accessor type {acc_type!r}")
    count = accessor.get("count")
    if type(count) is not int or not 1 <= count <= _MAX_FLOAT_COUNT:
        raise GlbError(f"{label} has invalid count {count!r}")
    if "bufferView" not in accessor:
        raise GlbError(f"{label} is missing bufferView")
    view = _mapping(document, "bufferViews", accessor["bufferView"], label)
    if view.get("buffer", 0) != 0:
        raise GlbError(f"{label} references non-zero external buffer")
    view_offset = view.get("byteOffset", 0)
    view_len = view.get("byteLength")
    acc_offset = accessor.get("byteOffset", 0)
    if (
        type(view_offset) is not int
        or type(view_len) is not int
        or type(acc_offset) is not int
        or view_offset < 0
        or view_len <= 0
        or acc_offset < 0
    ):
        raise GlbError(f"{label} has invalid byteOffset/byteLength")
    fmt_char, comp_size = _COMPONENT_FORMAT[comp_type]
    n_comp = _TYPE_COMPONENTS[acc_type]
    elem_bytes = comp_size * n_comp
    stride = view.get("byteStride") or elem_bytes
    if type(stride) is not int or stride < elem_bytes or stride % comp_size != 0:
        raise GlbError(f"{label} has invalid byteStride {stride!r}")
    if view_offset + view_len > len(binary):
        raise GlbError(f"{label} bufferView extends past binary chunk")
    end_in_view = acc_offset + stride * (count - 1) + elem_bytes
    if end_in_view > view_len:
        raise GlbError(f"{label} reads past its bufferView boundary")
    start = view_offset + acc_offset
    if start + stride * (count - 1) + elem_bytes > len(binary):
        raise GlbError(f"{label} reads past the binary chunk")
    pack_fmt = f"<{n_comp}{fmt_char}"
    rows = [
        struct.unpack_from(pack_fmt, binary, start + stride * i)
        for i in range(count)
    ]
    return rows, accessor


@dataclass(frozen=True, slots=True)
class GlbExternalDependency:
    kind: str  # "buffer_uri" | "image_uri" | "extension_required"
    location: str
    uri_or_name: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "location": self.location, "uri_or_name": self.uri_or_name}


@dataclass(frozen=True, slots=True)
class GlbBufferAudit:
    binary_bytes: int
    buffer_count: int
    buffer_view_count: int
    accessor_count: int
    errors: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "binary_bytes": self.binary_bytes,
            "buffer_count": self.buffer_count,
            "buffer_view_count": self.buffer_view_count,
            "accessor_count": self.accessor_count,
            "errors": list(self.errors),
        }


@dataclass(frozen=True, slots=True)
class GlbImageReport:
    index: int
    name: str
    mime_type: str | None
    buffer_view: int | None
    byte_length: int
    width: int
    height: int
    mode: str
    sha256: str
    is_embedded: bool
    external_uri: str | None
    mean_rgb: tuple[float, float, float]
    std_rgb: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "mime_type": self.mime_type,
            "buffer_view": self.buffer_view,
            "byte_length": self.byte_length,
            "width": self.width,
            "height": self.height,
            "mode": self.mode,
            "sha256": self.sha256,
            "is_embedded": self.is_embedded,
            "external_uri": self.external_uri,
            "mean_rgb": [round(v, 4) for v in self.mean_rgb],
            "std_rgb": [round(v, 4) for v in self.std_rgb],
        }


@dataclass(frozen=True, slots=True)
class GlbMaterialReport:
    index: int
    name: str
    base_color_factor: tuple[float, float, float, float]
    roughness_factor: float
    metallic_factor: float
    alpha_mode: str
    double_sided: bool
    channels: dict[str, dict[str, Any]]  # channel -> {texture_index, image_index, width, height, sha256}

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "base_color_factor": [round(v, 6) for v in self.base_color_factor],
            "roughness_factor": round(self.roughness_factor, 6),
            "metallic_factor": round(self.metallic_factor, 6),
            "alpha_mode": self.alpha_mode,
            "double_sided": self.double_sided,
            "channels": {k: dict(v) for k, v in sorted(self.channels.items())},
        }


@dataclass(frozen=True, slots=True)
class GlbPrimitiveReport:
    primitive_index: int
    mode: int
    vertex_count: int
    triangle_count: int
    has_indices: bool
    index_valid: bool
    attributes: tuple[str, ...]
    normals_valid: bool | None
    uv_bounds: tuple[float, float, float, float] | None  # (min_u, min_v, max_u, max_v)
    tangents_valid: bool | None
    material_index: int | None
    material_name: str | None
    winding_signed_volume_m3: float
    normal_face_agreement: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_index": self.primitive_index,
            "mode": self.mode,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "has_indices": self.has_indices,
            "index_valid": self.index_valid,
            "attributes": list(self.attributes),
            "normals_valid": self.normals_valid,
            "uv_bounds": [round(v, 6) for v in self.uv_bounds] if self.uv_bounds is not None else None,
            "tangents_valid": self.tangents_valid,
            "material_index": self.material_index,
            "material_name": self.material_name,
            "winding_signed_volume_m3": round(self.winding_signed_volume_m3, 8),
            "normal_face_agreement": (
                round(self.normal_face_agreement, 6) if self.normal_face_agreement is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class GlbNodeReport:
    index: int
    name: str
    parent_index: int | None
    mesh_index: int
    mesh_name: str | None
    has_explicit_transform: bool
    local_matrix_gltf: Mat4
    world_matrix_gltf: Mat4
    world_matrix_zup: Mat4
    translation_zup: Point
    rotation_quat_gltf: tuple[float, float, float, float]
    scale: Point
    determinant: float
    world_bounds_min_zup: Point
    world_bounds_max_zup: Point
    world_span_zup: Point
    local_bounds_center_zup: Point
    triangle_count: int
    primitives: tuple[GlbPrimitiveReport, ...]

    @property
    def is_reflected(self) -> bool:
        return self.determinant < 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "parent_index": self.parent_index,
            "mesh_index": self.mesh_index,
            "mesh_name": self.mesh_name,
            "has_explicit_transform": self.has_explicit_transform,
            "world_matrix_zup": [[round(v, 6) for v in row] for row in self.world_matrix_zup],
            "translation_zup": [round(v, 6) for v in self.translation_zup],
            "rotation_quat_gltf": [round(v, 6) for v in self.rotation_quat_gltf],
            "scale": [round(v, 6) for v in self.scale],
            "determinant": round(self.determinant, 6),
            "is_reflected": self.is_reflected,
            "world_bounds_zup": {
                "min": [round(v, 6) for v in self.world_bounds_min_zup],
                "max": [round(v, 6) for v in self.world_bounds_max_zup],
            },
            "world_span_zup": [round(v, 6) for v in self.world_span_zup],
            "triangle_count": self.triangle_count,
            "primitives": [p.to_dict() for p in self.primitives],
        }


@dataclass(frozen=True, slots=True)
class GlbInspection:
    path: str
    asset_version: str
    generator: str | None
    measurement: GlbMeasurement
    nodes: tuple[GlbNodeReport, ...]
    nodes_by_name: dict[str, GlbNodeReport]
    shared_mesh_groups: dict[int, tuple[str, ...]]
    materials: tuple[GlbMaterialReport, ...]
    images: tuple[GlbImageReport, ...]
    extensions_used: tuple[str, ...]
    extensions_required: tuple[str, ...]
    external_dependencies: tuple[GlbExternalDependency, ...]
    buffer_audit: GlbBufferAudit
    attribute_errors: tuple[str, ...]

    @property
    def self_contained(self) -> bool:
        return not any(dep.kind in ("buffer_uri", "image_uri") for dep in self.external_dependencies)

    @property
    def passed(self) -> bool:
        return self.buffer_audit.passed and self.self_contained and not self.attribute_errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "asset_version": self.asset_version,
            "generator": self.generator,
            "passed": self.passed,
            "self_contained": self.self_contained,
            "measurement": self.measurement.to_dict(),
            "instance_count": len(self.nodes),
            "shared_mesh_groups": {str(k): list(v) for k, v in sorted(self.shared_mesh_groups.items())},
            "nodes": [n.to_dict() for n in self.nodes],
            "materials": [m.to_dict() for m in self.materials],
            "images": [img.to_dict() for img in self.images],
            "extensions_used": list(self.extensions_used),
            "extensions_required": list(self.extensions_required),
            "external_dependencies": [d.to_dict() for d in self.external_dependencies],
            "buffer_audit": self.buffer_audit.to_dict(),
            "attribute_errors": list(self.attribute_errors),
        }


@dataclass(frozen=True, slots=True)
class GlbSceneMatchReport:
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    instance_checks: dict[str, dict[str, Any]]
    channel_checks: dict[str, dict[str, Any]]
    excluded_leaks: tuple[str, ...]
    inspection: GlbInspection

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.passed else "rejected",
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "instance_checks": self.instance_checks,
            "channel_checks": self.channel_checks,
            "excluded_leaks": list(self.excluded_leaks),
            "self_contained": self.inspection.self_contained,
            "buffer_audit": self.inspection.buffer_audit.to_dict(),
            "instance_count": len(self.inspection.nodes),
            "material_count": len(self.inspection.materials),
            "image_count": len(self.inspection.images),
            "triangles": self.inspection.measurement.triangles,
            "texels": self.inspection.measurement.texels,
        }


def _audit_buffers_and_externals(
    document: dict[str, Any],
    binary: bytes,
) -> tuple[GlbBufferAudit, list[GlbExternalDependency]]:
    errors: list[str] = []
    externals: list[GlbExternalDependency] = []

    buffers = _array(document, "buffers", "buffers")
    for idx, buf in enumerate(buffers):
        if not isinstance(buf, dict):
            errors.append(f"buffers[{idx}] must be an object")
            continue
        if "uri" in buf and buf["uri"] is not None:
            externals.append(GlbExternalDependency("buffer_uri", f"buffers[{idx}]", str(buf["uri"])))
        blen = buf.get("byteLength")
        if type(blen) is not int or blen < 0:
            errors.append(f"buffers[{idx}].byteLength must be a non-negative integer")
        elif idx == 0 and blen > len(binary):
            errors.append(f"buffers[0].byteLength ({blen}) exceeds binary chunk ({len(binary)})")

    views = _array(document, "bufferViews", "bufferViews")
    for idx, view in enumerate(views):
        if not isinstance(view, dict):
            errors.append(f"bufferViews[{idx}] must be an object")
            continue
        buf_idx = view.get("buffer")
        if type(buf_idx) is not int or not 0 <= buf_idx < len(buffers):
            errors.append(f"bufferViews[{idx}] references invalid buffer {buf_idx!r}")
            continue
        off = view.get("byteOffset", 0)
        length = view.get("byteLength")
        if type(off) is not int or off < 0 or type(length) is not int or length <= 0:
            errors.append(f"bufferViews[{idx}] has invalid byteOffset/byteLength")
            continue
        buf_len = buffers[buf_idx].get("byteLength", 0) if isinstance(buffers[buf_idx], dict) else 0
        if isinstance(buf_len, int) and off + length > buf_len:
            errors.append(f"bufferViews[{idx}] ({off}+{length}) exceeds buffer[{buf_idx}] byteLength ({buf_len})")
        if buf_idx == 0 and off + length > len(binary):
            errors.append(f"bufferViews[{idx}] ({off}+{length}) exceeds binary chunk ({len(binary)})")

    accessors = _array(document, "accessors", "accessors")
    for idx, acc in enumerate(accessors):
        if not isinstance(acc, dict):
            errors.append(f"accessors[{idx}] must be an object")
            continue
        comp_type = acc.get("componentType")
        acc_type = acc.get("type")
        count = acc.get("count")
        if type(comp_type) is not int or comp_type not in _COMPONENT_FORMAT:
            errors.append(f"accessors[{idx}] has unsupported componentType {comp_type!r}")
            continue
        if not isinstance(acc_type, str) or acc_type not in _TYPE_COMPONENTS:
            errors.append(f"accessors[{idx}] has unsupported type {acc_type!r}")
            continue
        if type(count) is not int or count <= 0:
            errors.append(f"accessors[{idx}] has invalid count {count!r}")
            continue
        if "bufferView" not in acc:
            if "sparse" not in acc:
                errors.append(f"accessors[{idx}] has no bufferView")
            continue
        bv_idx = acc["bufferView"]
        if type(bv_idx) is not int or not 0 <= bv_idx < len(views) or not isinstance(views[bv_idx], dict):
            errors.append(f"accessors[{idx}] references missing bufferView {bv_idx!r}")
            continue
        view = views[bv_idx]
        fmt_char, comp_size = _COMPONENT_FORMAT[comp_type]
        n_comp = _TYPE_COMPONENTS[acc_type]
        elem_bytes = comp_size * n_comp
        stride = view.get("byteStride") or elem_bytes
        acc_off = acc.get("byteOffset", 0)
        view_off = view.get("byteOffset", 0)
        view_len = view.get("byteLength", 0)
        if type(acc_off) is not int or acc_off < 0 or type(stride) is not int or stride < elem_bytes:
            errors.append(f"accessors[{idx}] has invalid offset or stride")
            continue
        if acc_off + stride * (count - 1) + elem_bytes > view_len:
            errors.append(f"accessors[{idx}] extends past bufferView[{bv_idx}]")
            continue
        if view.get("buffer") == 0 and view_off + acc_off + stride * (count - 1) + elem_bytes <= len(binary):
            # Validate finite floats and declared min/max consistency.
            if comp_type == _FLOAT:
                pack_fmt = f"<{n_comp}{fmt_char}"
                start = view_off + acc_off
                mins = [math.inf] * n_comp
                maxs = [-math.inf] * n_comp
                non_finite = False
                for i in range(count):
                    row = struct.unpack_from(pack_fmt, binary, start + stride * i)
                    for c, val in enumerate(row):
                        if not math.isfinite(val):
                            non_finite = True
                            break
                        if val < mins[c]:
                            mins[c] = val
                        if val > maxs[c]:
                            maxs[c] = val
                    if non_finite:
                        break
                if non_finite:
                    errors.append(f"accessors[{idx}] contains NaN or Inf float values")
                else:
                    dec_min = acc.get("min")
                    dec_max = acc.get("max")
                    if isinstance(dec_min, list) and len(dec_min) == n_comp:
                        if any(abs(float(a) - b) > 1e-4 for a, b in zip(dec_min, mins, strict=True)):
                            errors.append(f"accessors[{idx}].min disagrees with unpacked data")
                    if isinstance(dec_max, list) and len(dec_max) == n_comp:
                        if any(abs(float(a) - b) > 1e-4 for a, b in zip(dec_max, maxs, strict=True)):
                            errors.append(f"accessors[{idx}].max disagrees with unpacked data")

    for ext in _array(document, "extensionsRequired", "extensionsRequired"):
        if isinstance(ext, str):
            externals.append(GlbExternalDependency("extension_required", "extensionsRequired", ext))

    audit = GlbBufferAudit(
        binary_bytes=len(binary),
        buffer_count=len(buffers),
        buffer_view_count=len(views),
        accessor_count=len(accessors),
        errors=tuple(errors),
    )
    return audit, externals


def _inspect_images_and_materials(
    document: dict[str, Any],
    binary: bytes,
    externals: list[GlbExternalDependency],
) -> tuple[list[GlbImageReport], list[GlbMaterialReport], int, list[str]]:
    attr_errors: list[str] = []
    images_out: list[GlbImageReport] = []
    seen_views: set[int] = set()
    texels = 0

    for idx, image in enumerate(_array(document, "images", "images")):
        if not isinstance(image, dict):
            attr_errors.append(f"images[{idx}] must be an object")
            continue
        name = str(image.get("name") or f"image_{idx}")
        mime = image.get("mimeType")
        uri = image.get("uri")
        if uri is not None:
            externals.append(GlbExternalDependency("image_uri", f"images[{idx}]", str(uri)))
        if "bufferView" not in image:
            attr_errors.append(f"images[{idx}] ({name}) is not embedded in bufferView")
            images_out.append(
                GlbImageReport(
                    index=idx,
                    name=name,
                    mime_type=str(mime) if mime is not None else None,
                    buffer_view=None,
                    byte_length=0,
                    width=0,
                    height=0,
                    mode="",
                    sha256="",
                    is_embedded=False,
                    external_uri=str(uri) if uri is not None else None,
                    mean_rgb=(0.0, 0.0, 0.0),
                    std_rgb=(0.0, 0.0, 0.0),
                )
            )
            continue
        bv_idx = image["bufferView"]
        try:
            view = _mapping(document, "bufferViews", bv_idx, f"images[{idx}]")
        except GlbError as exc:
            attr_errors.append(str(exc))
            continue
        start = view.get("byteOffset", 0)
        size = view.get("byteLength")
        if (
            view.get("buffer", 0) != 0
            or type(start) is not int
            or type(size) is not int
            or start < 0
            or size <= 0
            or start + size > len(binary)
        ):
            attr_errors.append(f"images[{idx}] ({name}) has out-of-range bufferView")
            continue
        raw = bytes(memoryview(binary)[start : start + size])
        digest = hashlib.sha256(raw).hexdigest()
        try:
            with Image.open(BytesIO(raw), formats=("PNG", "JPEG")) as pixels:
                width, height = pixels.width, pixels.height
                mode = pixels.mode
                rgb = pixels.convert("RGB")
                # Sample up to 64x64 for fast deterministic color statistics.
                sample = rgb.resize((min(64, width), min(64, height)))
                raw_rgb = sample.tobytes()
                n_px = max(1, len(raw_rgb) // 3)
                means = tuple(sum(raw_rgb[c::3]) / (255.0 * n_px) for c in range(3))
                stds = tuple(
                    math.sqrt(sum(((b / 255.0) - means[c]) ** 2 for b in raw_rgb[c::3]) / n_px)
                    for c in range(3)
                )
        except (OSError, Image.DecompressionBombError) as exc:
            attr_errors.append(f"images[{idx}] ({name}) failed to decode: {exc}")
            continue
        if bv_idx not in seen_views:
            seen_views.add(bv_idx)
            texels += width * height
        images_out.append(
            GlbImageReport(
                index=idx,
                name=name,
                mime_type=str(mime) if mime is not None else None,
                buffer_view=bv_idx,
                byte_length=size,
                width=width,
                height=height,
                mode=mode,
                sha256=digest,
                is_embedded=True,
                external_uri=str(uri) if uri is not None else None,
                mean_rgb=(means[0], means[1], means[2]),
                std_rgb=(stds[0], stds[1], stds[2]),
            )
        )

    textures = _array(document, "textures", "textures")
    img_by_idx = {img.index: img for img in images_out}

    def _resolve_tex(info: object, label: str) -> dict[str, Any] | None:
        if info is None:
            return None
        if not isinstance(info, dict) or "index" not in info:
            attr_errors.append(f"{label} texture reference is malformed")
            return None
        t_idx = info["index"]
        if type(t_idx) is not int or not 0 <= t_idx < len(textures) or not isinstance(textures[t_idx], dict):
            attr_errors.append(f"{label} references missing texture {t_idx!r}")
            return None
        src_idx = textures[t_idx].get("source")
        if type(src_idx) is not int or src_idx not in img_by_idx:
            attr_errors.append(f"{label} texture[{t_idx}] references missing image {src_idx!r}")
            return None
        img = img_by_idx[src_idx]
        return {
            "texture_index": t_idx,
            "image_index": src_idx,
            "width": img.width,
            "height": img.height,
            "sha256": img.sha256,
            "is_embedded": img.is_embedded,
            "tex_coord": int(info.get("texCoord", 0)),
            "mean_rgb": [round(v, 4) for v in img.mean_rgb],
            "std_rgb": [round(v, 4) for v in img.std_rgb],
        }

    materials_out: list[GlbMaterialReport] = []
    for idx, mat in enumerate(_array(document, "materials", "materials")):
        if not isinstance(mat, dict):
            attr_errors.append(f"materials[{idx}] must be an object")
            continue
        name = str(mat.get("name") or f"material_{idx}")
        pbr = mat.get("pbrMetallicRoughness") or {}
        if not isinstance(pbr, dict):
            pbr = {}
        bcf_raw = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        if isinstance(bcf_raw, list) and len(bcf_raw) == 4:
            bcf = (float(bcf_raw[0]), float(bcf_raw[1]), float(bcf_raw[2]), float(bcf_raw[3]))
        else:
            bcf = (1.0, 1.0, 1.0, 1.0)
        roughness = float(pbr.get("roughnessFactor", 1.0))
        metallic = float(pbr.get("metallicFactor", 1.0))
        channels: dict[str, dict[str, Any]] = {}
        for ch_name, ref in (
            ("base_color", pbr.get("baseColorTexture")),
            ("metallic_roughness", pbr.get("metallicRoughnessTexture")),
            ("normal", mat.get("normalTexture")),
            ("occlusion", mat.get("occlusionTexture")),
            ("emissive", mat.get("emissiveTexture")),
        ):
            resolved = _resolve_tex(ref, f"materials[{idx}].{ch_name}")
            if resolved is not None:
                channels[ch_name] = resolved
        materials_out.append(
            GlbMaterialReport(
                index=idx,
                name=name,
                base_color_factor=bcf,
                roughness_factor=roughness,
                metallic_factor=metallic,
                alpha_mode=str(mat.get("alphaMode", "OPAQUE")),
                double_sided=bool(mat.get("doubleSided", False)),
                channels=channels,
            )
        )

    return images_out, materials_out, texels, attr_errors


def inspect_glb(path: Path) -> GlbInspection:
    """Perform deep F30 GLB inspection: hierarchy, matrices, buffers, attributes, materials, images & externals."""
    document, binary = _read(path)
    raw_asset = document.get("asset")
    asset: dict[str, Any] = raw_asset if isinstance(raw_asset, dict) else {}
    asset_version = str(asset.get("version", "2.0"))
    generator = str(asset["generator"]) if "generator" in asset and asset["generator"] is not None else None

    buffer_audit, externals = _audit_buffers_and_externals(document, binary)
    images, materials, texels, attr_errors = _inspect_images_and_materials(document, binary, externals)
    mat_by_idx = {m.index: m for m in materials}

    raw_nodes = _array(document, "nodes", "nodes")
    if not 1 <= len(raw_nodes) <= _MAX_NODES:
        raise GlbError("GLB must contain between 1 and 4096 nodes")

    # Build parent mapping and detect cycles.
    parent_of: dict[int, int] = {}
    for p_idx, node in enumerate(raw_nodes):
        if not isinstance(node, dict):
            continue
        for c_idx in node.get("children", []) or []:
            if type(c_idx) is not int or not 0 <= c_idx < len(raw_nodes):
                attr_errors.append(f"nodes[{p_idx}] references invalid child {c_idx!r}")
                continue
            if c_idx in parent_of:
                attr_errors.append(f"nodes[{c_idx}] has multiple parents")
            parent_of[c_idx] = p_idx

    local_cache: dict[int, tuple[Mat4, Point, tuple[float, float, float, float], Point]] = {}
    world_cache: dict[int, Mat4] = {}

    def _get_local(idx: int) -> tuple[Mat4, Point, tuple[float, float, float, float], Point]:
        if idx not in local_cache:
            node = raw_nodes[idx]
            if not isinstance(node, dict):
                raise GlbError(f"nodes[{idx}] must be an object")
            local_cache[idx] = _node_local_matrix(node, f"node[{idx}]")
        return local_cache[idx]

    def _get_world(idx: int, visiting: set[int]) -> Mat4:
        if idx in world_cache:
            return world_cache[idx]
        if idx in visiting:
            raise GlbError(f"node hierarchy contains a cycle at node[{idx}]")
        visiting.add(idx)
        local_mat = _get_local(idx)[0]
        p_idx = parent_of.get(idx)
        world = _mat4_mul(_get_world(p_idx, visiting), local_mat) if p_idx is not None else local_mat
        visiting.remove(idx)
        world_cache[idx] = world
        return world

    global_low = [math.inf, math.inf, math.inf]
    global_high = [-math.inf, -math.inf, -math.inf]
    parts_spans: dict[str, Point] = {}
    total_triangles = 0
    node_reports: list[GlbNodeReport] = []
    nodes_by_name: dict[str, GlbNodeReport] = {}
    mesh_users: dict[int, list[str]] = defaultdict(list)

    for idx, node in enumerate(raw_nodes):
        if not isinstance(node, dict) or "mesh" not in node:
            continue
        label = f"node[{idx}]"
        name = node.get("name")
        if not isinstance(name, str) or not name:
            raise GlbError(f"{label} has no name")
        mesh_idx = node["mesh"]
        mesh = _mapping(document, "meshes", mesh_idx, label)
        mesh_name = str(mesh["name"]) if isinstance(mesh.get("name"), str) else None
        local_mat, _t, rot_q, scale = _get_local(idx)
        world_mat = _get_world(idx, set())
        world_zup = _mat4_mul(_mat4_mul(_P_GLTF_TO_ZUP, world_mat), _P_ZUP_TO_GLTF)
        det = _mat3_det(world_mat)
        has_explicit = any(k in node for k in ("translation", "rotation", "scale", "matrix")) or idx in parent_of

        n_low_gltf = [math.inf, math.inf, math.inf]
        n_high_gltf = [-math.inf, -math.inf, -math.inf]
        loc_low_zup = [math.inf, math.inf, math.inf]
        loc_high_zup = [-math.inf, -math.inf, -math.inf]
        node_tris = 0
        prim_reports: list[GlbPrimitiveReport] = []

        primitives = _array(mesh, "primitives", f"{label}.primitives")
        if not primitives:
            raise GlbError(f"{label} mesh has no primitives")
        for p_idx, prim in enumerate(primitives):
            if not isinstance(prim, dict):
                raise GlbError(f"{label}.primitives[{p_idx}] must be an object")
            mode = int(prim.get("mode", 4))
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                raise GlbError(f"{label} primitive has no POSITION attribute")
            positions = _positions(document, binary, attrs["POSITION"], f"{label} POSITION")
            world_zup_pts: list[Point] = []
            for pt in positions:
                lz = (pt[0], -pt[2], pt[1])
                for a in range(3):
                    loc_low_zup[a] = min(loc_low_zup[a], lz[a])
                    loc_high_zup[a] = max(loc_high_zup[a], lz[a])
                wg = _mat4_point(world_mat, pt)
                for a in range(3):
                    global_low[a] = min(global_low[a], wg[a])
                    global_high[a] = max(global_high[a], wg[a])
                    n_low_gltf[a] = min(n_low_gltf[a], wg[a])
                    n_high_gltf[a] = max(n_high_gltf[a], wg[a])
                world_zup_pts.append((wg[0], -wg[2], wg[1]))

            # Indices check.
            has_indices = "indices" in prim
            index_valid = True
            tri_indices: list[tuple[int, int, int]] = []
            if has_indices:
                try:
                    idx_rows, _ = _unpack_accessor(document, binary, prim["indices"], f"{label}.prim[{p_idx}].indices")
                    flat_idx = [int(r[0]) for r in idx_rows]
                    if len(flat_idx) % 3 != 0:
                        index_valid = False
                        attr_errors.append(f"{label}.prim[{p_idx}] index count {len(flat_idx)} not divisible by 3")
                    if any(v < 0 or v >= len(positions) for v in flat_idx):
                        index_valid = False
                        attr_errors.append(f"{label}.prim[{p_idx}] has out-of-range vertex index")
                    else:
                        tri_indices = [
                            (flat_idx[k], flat_idx[k + 1], flat_idx[k + 2])
                            for k in range(0, len(flat_idx) - 2, 3)
                        ]
                except GlbError as exc:
                    index_valid = False
                    attr_errors.append(str(exc))
            else:
                tri_indices = [
                    (k, k + 1, k + 2)
                    for k in range(0, len(positions) - 2, 3)
                ]

            tri_count = len(tri_indices)
            node_tris += tri_count
            total_triangles += tri_count

            # Winding signed volume in Z-up world coordinates.
            signed_vol = 0.0
            for a_i, b_i, c_i in tri_indices:
                pa, pb, pc = world_zup_pts[a_i], world_zup_pts[b_i], world_zup_pts[c_i]
                signed_vol += (
                    pa[0] * (pb[1] * pc[2] - pb[2] * pc[1])
                    - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0])
                    + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0])
                ) / 6.0

            # Normals check.
            normals_valid: bool | None = None
            normal_agree: float | None = None
            if "NORMAL" in attrs:
                try:
                    n_rows, _ = _unpack_accessor(document, binary, attrs["NORMAL"], f"{label}.prim[{p_idx}].NORMAL")
                    if len(n_rows) != len(positions):
                        normals_valid = False
                        attr_errors.append(f"{label}.prim[{p_idx}] NORMAL count differs from POSITION")
                    else:
                        normals_valid = True
                        for nr in n_rows:
                            nx, ny, nz = float(nr[0]), float(nr[1]), float(nr[2])
                            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                            if not (math.isfinite(nlen) and 0.9 <= nlen <= 1.1):
                                normals_valid = False
                                attr_errors.append(f"{label}.prim[{p_idx}] contains non-unit or non-finite NORMAL")
                                break
                        if normals_valid and tri_indices:
                            # Compare face geometric normal in local space vs mean vertex normal.
                            agree_sum = 0.0
                            agree_n = 0
                            for a_i, b_i, c_i in tri_indices:
                                pa, pb, pc = positions[a_i], positions[b_i], positions[c_i]
                                ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
                                vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
                                cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                                clen = math.sqrt(cx * cx + cy * cy + cz * cz)
                                if clen <= 1e-12:
                                    continue
                                fnx, fny, fnz = cx / clen, cy / clen, cz / clen
                                an = (
                                    (float(n_rows[a_i][0]) + float(n_rows[b_i][0]) + float(n_rows[c_i][0])) / 3.0,
                                    (float(n_rows[a_i][1]) + float(n_rows[b_i][1]) + float(n_rows[c_i][1])) / 3.0,
                                    (float(n_rows[a_i][2]) + float(n_rows[b_i][2]) + float(n_rows[c_i][2])) / 3.0,
                                )
                                alen = math.sqrt(an[0] ** 2 + an[1] ** 2 + an[2] ** 2)
                                if alen > 1e-9:
                                    agree_sum += (fnx * an[0] + fny * an[1] + fnz * an[2]) / alen
                                    agree_n += 1
                            if agree_n > 0:
                                normal_agree = agree_sum / agree_n
                except GlbError as exc:
                    normals_valid = False
                    attr_errors.append(str(exc))

            # UV bounds check.
            uv_bounds: tuple[float, float, float, float] | None = None
            if "TEXCOORD_0" in attrs:
                try:
                    uv_rows, _ = _unpack_accessor(
                        document, binary, attrs["TEXCOORD_0"], f"{label}.prim[{p_idx}].TEXCOORD_0",
                    )
                    if len(uv_rows) != len(positions):
                        attr_errors.append(f"{label}.prim[{p_idx}] TEXCOORD_0 count differs from POSITION")
                    else:
                        us = [float(r[0]) for r in uv_rows]
                        vs = [float(r[1]) for r in uv_rows]
                        if not all(math.isfinite(u) for u in us) or not all(math.isfinite(v) for v in vs):
                            attr_errors.append(f"{label}.prim[{p_idx}] TEXCOORD_0 contains non-finite values")
                        else:
                            uv_bounds = (min(us), min(vs), max(us), max(vs))
                except GlbError as exc:
                    attr_errors.append(str(exc))

            # Tangent check.
            tangents_valid: bool | None = None
            if "TANGENT" in attrs:
                try:
                    t_rows, _ = _unpack_accessor(document, binary, attrs["TANGENT"], f"{label}.prim[{p_idx}].TANGENT")
                    if len(t_rows) != len(positions):
                        tangents_valid = False
                        attr_errors.append(f"{label}.prim[{p_idx}] TANGENT count differs from POSITION")
                    else:
                        tangents_valid = True
                        for tr in t_rows:
                            tx, ty, tz, tw = float(tr[0]), float(tr[1]), float(tr[2]), float(tr[3])
                            tlen = math.sqrt(tx * tx + ty * ty + tz * tz)
                            if not (math.isfinite(tlen) and 0.9 <= tlen <= 1.1 and abs(abs(tw) - 1.0) <= 0.05):
                                tangents_valid = False
                                attr_errors.append(f"{label}.prim[{p_idx}] has invalid TANGENT vector or sign")
                                break
                except GlbError as exc:
                    tangents_valid = False
                    attr_errors.append(str(exc))

            mat_idx = prim.get("material")
            mat_name = None
            if mat_idx is not None:
                if type(mat_idx) is not int or mat_idx not in mat_by_idx:
                    attr_errors.append(f"{label}.prim[{p_idx}] references missing material {mat_idx!r}")
                else:
                    mat_name = mat_by_idx[mat_idx].name

            prim_reports.append(
                GlbPrimitiveReport(
                    primitive_index=p_idx,
                    mode=mode,
                    vertex_count=len(positions),
                    triangle_count=tri_count,
                    has_indices=has_indices,
                    index_valid=index_valid,
                    attributes=tuple(sorted(str(k) for k in attrs)),
                    normals_valid=normals_valid,
                    uv_bounds=uv_bounds,
                    tangents_valid=tangents_valid,
                    material_index=mat_idx if isinstance(mat_idx, int) else None,
                    material_name=mat_name,
                    winding_signed_volume_m3=signed_vol,
                    normal_face_agreement=normal_agree,
                )
            )

        w_min_zup = (n_low_gltf[0], -n_high_gltf[2], n_low_gltf[1])
        w_max_zup = (n_high_gltf[0], -n_low_gltf[2], n_high_gltf[1])
        w_span_zup = (w_max_zup[0] - w_min_zup[0], w_max_zup[1] - w_min_zup[1], w_max_zup[2] - w_min_zup[2])
        loc_center_zup = (
            (loc_low_zup[0] + loc_high_zup[0]) * 0.5,
            (loc_low_zup[1] + loc_high_zup[1]) * 0.5,
            (loc_low_zup[2] + loc_high_zup[2]) * 0.5,
        )
        t_zup = (world_zup[0][3], world_zup[1][3], world_zup[2][3])

        parts_spans[name] = (
            n_high_gltf[0] - n_low_gltf[0],
            n_high_gltf[1] - n_low_gltf[1],
            n_high_gltf[2] - n_low_gltf[2],
        )
        rep = GlbNodeReport(
            index=idx,
            name=name,
            parent_index=parent_of.get(idx),
            mesh_index=mesh_idx,
            mesh_name=mesh_name,
            has_explicit_transform=has_explicit,
            local_matrix_gltf=local_mat,
            world_matrix_gltf=world_mat,
            world_matrix_zup=world_zup,
            translation_zup=t_zup,
            rotation_quat_gltf=rot_q,
            scale=scale,
            determinant=det,
            world_bounds_min_zup=w_min_zup,
            world_bounds_max_zup=w_max_zup,
            world_span_zup=w_span_zup,
            local_bounds_center_zup=loc_center_zup,
            triangle_count=node_tris,
            primitives=tuple(prim_reports),
        )
        node_reports.append(rep)
        nodes_by_name[name] = rep
        mesh_users[mesh_idx].append(name)

    if not math.isfinite(global_low[0]):
        raise GlbError("GLB contains no measurable geometry")

    scene_min = (global_low[0], -global_high[2], global_low[1])
    scene_max = (global_high[0], -global_low[2], global_high[1])
    measurement = GlbMeasurement(scene_min, scene_max, parts_spans, total_triangles, texels)

    exts_used = tuple(str(e) for e in _array(document, "extensionsUsed", "extensionsUsed") if isinstance(e, str))
    exts_req = tuple(
        str(e) for e in _array(document, "extensionsRequired", "extensionsRequired") if isinstance(e, str)
    )
    shared = {m_idx: tuple(names) for m_idx, names in mesh_users.items() if len(names) > 1}
    return GlbInspection(
        path=str(path),
        asset_version=asset_version,
        generator=generator,
        measurement=measurement,
        nodes=tuple(node_reports),
        nodes_by_name=nodes_by_name,
        shared_mesh_groups=shared,
        materials=tuple(materials),
        images=tuple(images),
        extensions_used=exts_used,
        extensions_required=exts_req,
        external_dependencies=tuple(externals),
        buffer_audit=buffer_audit,
        attribute_errors=tuple(attr_errors),
    )


def _srgb_hex_to_linear_rgb(hex_color: str) -> tuple[float, float, float] | None:
    text = hex_color.strip()
    if len(text) != 7 or not text.startswith("#"):
        return None
    try:
        vals = [int(text[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
    except ValueError:
        return None
    out = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals]
    return (out[0], out[1], out[2])


def verify_glb_against_scene(
    glb_path: Path,
    scene: Any,
    *,
    strict_materials: bool = False,
    strict_normals: bool = False,
    strict_indices: bool = False,
    required_channels: Mapping[str, Sequence[str]] | None = None,
    excluded_names: Iterable[str] = (),
    position_tol_m: float = 2e-3,
    rotation_tol_deg: float = 0.5,
    scale_tol: float = 1e-3,
) -> GlbSceneMatchReport:
    """Verify an exported GLB thoroughly against a declared ``AssemblyScene`` or scene dict.

    Checks buffers, external dependencies, instance presence & count, matrices
    (translation, rotation, scale/reflection), world bounds, indices, normals,
    UVs, tangents, materials, embedded images, and mandatory channels.
    """
    from .assembly_export import AssemblyScene, parse_scene_document
    from .core import Transform
    from .instance_geometry import points as geom_points

    parsed = scene if isinstance(scene, AssemblyScene) else parse_scene_document(scene)
    inspection = inspect_glb(glb_path)
    errors: list[str] = []
    warnings: list[str] = []
    instance_checks: dict[str, dict[str, Any]] = {}
    channel_checks: dict[str, dict[str, Any]] = {}

    if not inspection.buffer_audit.passed:
        errors.extend(f"buffer: {err}" for err in inspection.buffer_audit.errors)
    if not inspection.self_contained:
        for dep in inspection.external_dependencies:
            if dep.kind in ("buffer_uri", "image_uri"):
                errors.append(f"external dependency ({dep.kind}) at {dep.location}: {dep.uri_or_name!r}")
    if inspection.attribute_errors:
        errors.extend(f"attribute: {err}" for err in inspection.attribute_errors)

    expected_names = {f"inst_{inst.id}": inst for inst in parsed.instances}
    actual_names = set(inspection.nodes_by_name)
    excluded_set = {str(n).lower() for n in excluded_names}
    leaks = sorted(
        name for name in actual_names
        if name not in expected_names and (_is_non_visual_name(name) or name.lower() in excluded_set)
    )
    if leaks:
        errors.append(f"GLB leaked excluded/non-visual object(s): {', '.join(leaks)}")
    missing = sorted(set(expected_names) - actual_names)
    if missing:
        errors.append(f"GLB is missing instance(s): {', '.join(missing)}")
    unexpected = sorted(actual_names - set(expected_names) - set(leaks))
    if unexpected:
        errors.append(f"GLB contains unexpected extra object(s): {', '.join(unexpected)}")

    # Overall assembly size check.
    declared_size = tuple(hi - lo for lo, hi in zip(parsed.bounds_min, parsed.bounds_max, strict=True))
    size_diffs = [abs(a - b) for a, b in zip(inspection.measurement.size, declared_size, strict=True)]
    if any(d > position_tol_m for d in size_diffs):
        errors.append(
            f"assembly size mismatch: GLB={[round(v, 5) for v in inspection.measurement.size]}m "
            f"vs declared={[round(v, 5) for v in declared_size]}m"
        )

    part_sizes = {p.id: p.size_m for p in parsed.plan.parts}
    mat_by_idx = {m.index: m for m in inspection.materials}
    req_ch_map = {str(k): tuple(v) for k, v in (required_channels or {}).items()}

    for inst_name, inst in expected_names.items():
        node = inspection.nodes_by_name.get(inst_name)
        if node is None:
            continue
        part = parsed.parts[inst.part]
        part_size = part_sizes[inst.part]
        half = (part_size[0] * 0.5, part_size[1] * 0.5, part_size[2] * 0.5)
        pose = Transform(inst.location, inst.rotation)

        # Compute expected world bounds by transforming actual part vertices.
        w_min = [math.inf, math.inf, math.inf]
        w_max = [-math.inf, -math.inf, -math.inf]
        for pt in geom_points(part.geometry):
            centered = (pt[0] - half[0], pt[1] - half[1], pt[2] - half[2])
            wp = pose.apply(centered)
            for a in range(3):
                w_min[a] = min(w_min[a], wp[a])
                w_max[a] = max(w_max[a], wp[a])
        exp_min = (w_min[0], w_min[1], w_min[2])
        exp_max = (w_max[0], w_max[1], w_max[2])
        exp_span = (exp_max[0] - exp_min[0], exp_max[1] - exp_min[1], exp_max[2] - exp_min[2])

        bounds_err = max(
            max(abs(a - b) for a, b in zip(node.world_bounds_min_zup, exp_min, strict=True)),
            max(abs(a - b) for a, b in zip(node.world_bounds_max_zup, exp_max, strict=True)),
        )
        span_err = max(abs(a - b) for a, b in zip(node.world_span_zup, exp_span, strict=True))
        if bounds_err > position_tol_m:
            errors.append(
                f"{inst_name}: world bounds drift {bounds_err:.5f}m exceeds {position_tol_m:.5f}m "
                f"(actual={node.world_bounds_min_zup}..{node.world_bounds_max_zup}, expected={exp_min}..{exp_max})"
            )

        # Check explicit node transform matrix (translation, rotation, scale) whenever the node
        # carries an explicit TRS/matrix (as real Blender exports do) or local mesh is centered.
        rot_err_deg: float | None = None
        loc_err_m: float | None = None
        local_is_centered = max(abs(c) for c in node.local_bounds_center_zup) <= max(0.05, max(part_size) * 0.6)
        has_nonzero_pose = any(abs(a) > 1e-4 for a in inst.rotation) or any(abs(v) > 1e-4 for v in inst.location)
        check_matrix = node.has_explicit_transform or (local_is_centered and has_nonzero_pose)
        if check_matrix and (node.has_explicit_transform or any(abs(v) > 1e-4 for v in node.translation_zup)):
            loc_err_m = math.dist(node.translation_zup, inst.location)
            if loc_err_m > position_tol_m:
                errors.append(
                    f"{inst_name}: node translation mismatch {loc_err_m:.5f}m "
                    f"(actual={[round(v, 5) for v in node.translation_zup]}, "
                    f"expected={[round(v, 5) for v in inst.location]})"
                )
            exp_r = _euler_xyz_deg_to_mat3(inst.rotation)
            act_r = _mat4_rotation_part(node.world_matrix_zup)
            rot_err_deg = _rotation_angle_deg(act_r, exp_r)
            if rot_err_deg > rotation_tol_deg:
                errors.append(
                    f"{inst_name}: node rotation mismatch {rot_err_deg:.3f} deg exceeds {rotation_tol_deg} deg"
                )
            if any(abs(abs(s) - 1.0) > scale_tol for s in node.scale):
                errors.append(f"{inst_name}: unexpected non-unit node scale {node.scale}")
            if node.is_reflected:
                errors.append(
                    f"{inst_name}: reflected negative-determinant node transform (det={node.determinant:.4f})"
                )

        # Primitive attributes: indices, normals, UVs, tangents, materials & channels.
        for prim in node.primitives:
            if not prim.index_valid:
                errors.append(f"{inst_name}.prim[{prim.primitive_index}]: invalid triangle indices")
            if strict_indices and not prim.has_indices:
                errors.append(f"{inst_name}.prim[{prim.primitive_index}]: missing index buffer")
            if prim.normals_valid is False:
                errors.append(f"{inst_name}.prim[{prim.primitive_index}]: invalid NORMAL attribute")
            if strict_normals and "NORMAL" not in prim.attributes:
                errors.append(f"{inst_name}.prim[{prim.primitive_index}]: missing NORMAL attribute")
            if prim.tangents_valid is False:
                errors.append(f"{inst_name}.prim[{prim.primitive_index}]: invalid TANGENT attribute")

        # Determine required material channels for this instance.
        tex_spec = part.material.get("texture")
        has_graph_tex = bool(
            part.material_graph
            and any(
                not ch.get("is_constant", True)
                for k, ch in part.material_graph.get("outputs", {}).items()
                if k in ("base_color", "roughness", "metallic", "normal")
            )
        )
        need_channels: list[str] = list(req_ch_map.get(inst_name, req_ch_map.get(inst.part, ())))
        if tex_spec is not None:
            for ch in ("base_color", "metallic_roughness"):
                if ch not in need_channels:
                    need_channels.append(ch)
            if float(tex_spec.get("relief_m", 0.0) or 0.0) > 0.0 and "normal" not in need_channels:
                need_channels.append("normal")
        elif has_graph_tex:
            outs = (part.material_graph or {}).get("outputs", {})
            if not outs.get("base_color", {}).get("is_constant", True) and "base_color" not in need_channels:
                need_channels.append("base_color")
            if (
                (not outs.get("roughness", {}).get("is_constant", True)
                 or not outs.get("metallic", {}).get("is_constant", True))
                and "metallic_roughness" not in need_channels
            ):
                need_channels.append("metallic_roughness")
            if not outs.get("normal", {}).get("is_constant", True) and "normal" not in need_channels:
                need_channels.append("normal")

        present_channels: set[str] = set()
        has_uv = all("TEXCOORD_0" in p.attributes for p in node.primitives)
        has_tangent = all("TANGENT" in p.attributes for p in node.primitives)
        mat_present = all(p.material_index is not None and p.material_index in mat_by_idx for p in node.primitives)

        if (strict_materials or need_channels) and not mat_present:
            errors.append(f"{inst_name}: primitive is missing a bound glTF material")

        for prim in node.primitives:
            if prim.material_index is None or prim.material_index not in mat_by_idx:
                continue
            mat = mat_by_idx[prim.material_index]
            present_channels.update(mat.channels.keys())
            # For uniform parts, verify baseColorFactor & roughness/metallic match.
            if not need_channels and (strict_materials or inspection.materials):
                expected_rgb = _srgb_hex_to_linear_rgb(str(part.material.get("base_color", "")))
                if expected_rgb is not None:
                    c_err = max(abs(a - b) for a, b in zip(mat.base_color_factor[:3], expected_rgb, strict=True))
                    if c_err > 0.06:
                        warnings.append(
                            f"{inst_name}: uniform baseColorFactor differs from material by {c_err:.3f}"
                        )
                if "roughness" in part.material:
                    r_err = abs(mat.roughness_factor - float(part.material["roughness"]))
                    if r_err > 0.06:
                        warnings.append(f"{inst_name}: uniform roughnessFactor differs by {r_err:.3f}")

        missing_channels = [ch for ch in need_channels if ch not in present_channels]
        if missing_channels:
            errors.append(f"{inst_name}: missing required material channel(s): {', '.join(missing_channels)}")
        if need_channels and not has_uv:
            errors.append(f"{inst_name}: textured part is missing TEXCOORD_0 UV coordinates")
        if "normal" in need_channels and not has_tangent:
            errors.append(f"{inst_name}: normal-mapped part is missing TANGENT attribute")

        channel_checks[inst_name] = {
            "required": need_channels,
            "present": sorted(present_channels),
            "missing": missing_channels,
            "has_uv": has_uv,
            "has_tangent": has_tangent,
            "material_bound": mat_present,
        }
        instance_checks[inst_name] = {
            "part_id": inst.part,
            "bounds_err_m": round(bounds_err, 6),
            "span_err_m": round(span_err, 6),
            "loc_err_m": round(loc_err_m, 6) if loc_err_m is not None else None,
            "rot_err_deg": round(rot_err_deg, 4) if rot_err_deg is not None else None,
            "triangles": node.triangle_count,
            "shared_mesh_index": node.mesh_index,
        }

    return GlbSceneMatchReport(
        passed=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        instance_checks=instance_checks,
        channel_checks=channel_checks,
        excluded_leaks=tuple(leaks),
        inspection=inspection,
    )

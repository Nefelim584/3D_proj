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

import json
import math
import struct
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from itertools import product
from pathlib import Path
from typing import Any

from PIL import Image

__all__ = ["GlbError", "GlbMeasurement", "measure_glb"]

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

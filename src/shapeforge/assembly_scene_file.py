"""Binary scene container (schema v2) for assembly geometry.

``assembly_scene.json`` embeds every vertex and index as JSON numbers, which
caps a legal scene at :data:`MAX_SCENE_BYTES` regardless of the quality
profile. This container keeps the same document, but moves each mesh's dense
arrays into one little-endian binary payload and leaves a validated attribute
table describing offsets, types, domains, units, bounds and digests.

Scope is explicit rather than implied:

* ``position`` and ``index`` are required. ``normal``, ``uv`` (per corner),
  ``tangent`` and ``surface_group`` are carried when a producer supplies them.
  The current executor emits positions and indices only; normals and UVs are
  produced by Blender during export and are written back by a later phase, so
  the format supports them without inventing values the pipeline never made.
* Meshes are content-addressed: identical payloads are stored once and parts
  reference the shared mesh id, while placed cost stays per instance.
* ``revision`` holds content digests per graph section and ``provenance`` says
  which sections are authored and which can be recomputed from a recipe.

The container is intentionally dumb: it checks structure, ranges, digests and
finite values, then expands back into the v1-shaped document. All geometry
*semantics* stay in :func:`shapeforge.assembly_export.parse_scene_document`, so
there is exactly one validator for topology, anchors, budgets and materials and
no executable deserialization anywhere. A v1 JSON scene keeps working
unchanged; only a file that starts with the container magic is treated as v2.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from .assembly_limits import MAX_ARTIFACT_BYTES
from .wire_json import decode_json_object

CONTAINER_MAGIC = b"SFSC"
CONTAINER_VERSION = 2
CONTAINER_SCENE_FILENAME = "assembly_scene.sfsc"
BUILDER_VERSION = 1

# Parse-time caps. Products are checked before any multiplication result is used
# as a length, so a hostile header cannot request a huge allocation.
MAX_VERTICES = 20_000_000
MAX_INDICES = 60_000_000
MAX_PARTS = 4096
MAX_MESHES = 4096

_HEADER = struct.Struct("<4sIII")  # magic, version, header length, buffer length
_ALIGNMENT = 4
_EXTERNAL_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\.bin$")

# The v1 parser accepts a declared size within this distance of the measured
# mesh, so float32 must not introduce a larger error than that.
_FLOAT32_TOLERANCE_M = 1e-6

_FORMATS = {
    "f32le": ("f", 4),
    "f64le": ("d", 8),
    "u32le": ("I", 4),
    "u16le": ("H", 2),
}

# name -> (domain, components, allowed types, geometry key that supplies it)
_ATTRIBUTE_SPECS: dict[str, tuple[str, int, tuple[str, ...], str]] = {
    "position": ("vertex", 3, ("f32le", "f64le"), "vertices_m"),
    "index": ("corner", 1, ("u32le",), "faces"),
    "normal": ("vertex", 3, ("f32le", "f64le"), "normals"),
    "uv": ("corner", 2, ("f32le", "f64le"), "uvs"),
    "tangent": ("vertex", 4, ("f32le", "f64le"), "tangents"),
    "surface_group": ("face", 1, ("u16le", "u32le"), "surface_groups"),
}
_REQUIRED_ATTRIBUTES = ("position", "index")
_CANONICAL_ORDER = ("position", "index", "normal", "uv", "tangent", "surface_group")
_GEOMETRY_ARRAY_KEYS = {spec[3] for spec in _ATTRIBUTE_SPECS.values()} | {"surface_names"}


class SceneContainerError(ValueError):
    """A binary scene is truncated, inconsistent, unsafe or out of budget."""


# --------------------------------------------------------------------------- helpers


def _align(value: int) -> int:
    return (value + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def _pack(values: Any, code: str) -> bytes:
    packed = array(code, values)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def _unpack(data: bytes, code: str, count: int) -> list[float] | list[int]:
    size = array(code).itemsize
    if len(data) != count * size:
        raise SceneContainerError("binary payload length does not match its declared count")
    values = array(code)
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tolist()


def _f32_error(flat: list[float] | list[int]) -> float:
    """Largest absolute difference float32 introduces on these values (vectorized NumPy)."""
    if not flat:
        return 0.0
    arr = np.asarray(flat, dtype=np.float64)
    rounded = arr.astype(np.float32).astype(np.float64)
    return float(np.max(np.abs(arr - rounded)))


def _finite_triple(value: object, what: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise SceneContainerError(f"{what} must be a three-number array")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise SceneContainerError(f"{what} must contain finite numbers")
    return value[0], value[1], value[2]


def _object(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SceneContainerError(f"{what} must be an object")
    return value


def _positive_int(value: object, what: str, limit: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= limit:
        raise SceneContainerError(f"{what} must be an integer between 1 and {limit}")
    return value


def _offset(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SceneContainerError(f"{what} must be a non-negative integer")
    if value % _ALIGNMENT:
        raise SceneContainerError(f"{what} must be aligned to {_ALIGNMENT} bytes")
    return value


def _digest(*parts: Any) -> str:
    """Content hash over a canonical JSON prelude plus raw bytes."""
    sha = hashlib.sha256()
    for item in parts:
        if isinstance(item, bytes):
            sha.update(item)
        else:
            sha.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode())
        sha.update(b"\x00")
    return sha.hexdigest()


def _bounds(flat: list[float], which: int) -> tuple[float, float, float]:
    axes = [flat[axis::3] for axis in range(3)]
    return (min(axes[0]) if which == 0 else max(axes[0]),
            min(axes[1]) if which == 0 else max(axes[1]),
            min(axes[2]) if which == 0 else max(axes[2]))


def _non_array_keys(geometry: dict[str, Any]) -> dict[str, Any]:
    """Everything in a geometry that is not a dense array: method, operations, fit, provenance."""
    return {key: value for key, value in geometry.items() if key not in _GEOMETRY_ARRAY_KEYS}


def _check_unicode_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not _EXTERNAL_NAME.fullmatch(value):
        raise SceneContainerError(f"{what} must be a plain .bin file name, not a path or URL")
    return value


def _mesh_source(geometry: dict[str, Any]) -> str:
    """How a part's mesh can be reproduced: ``recipe`` or ``authored``.

    A recipe part is rebuilt from its declared graph and the plan, so its mesh
    need not be authored twice. The legacy procedural form carries the same
    claim through its operation list.
    """
    if geometry.get("method") == "recipe":
        return "recipe"
    return "recipe" if geometry.get("operations") else "authored"


# --------------------------------------------------------------------------- writing


def _arrays(
    geometry: dict[str, Any], index: int,
) -> tuple[dict[str, list[Any]], dict[str, tuple[str, int]]]:
    """Validate one part's dense arrays and choose a wire type per attribute."""
    vertices = geometry.get("vertices_m")
    faces = geometry.get("faces")
    if not isinstance(vertices, list) or not vertices or not isinstance(faces, list) or not faces:
        if geometry.get("method") == "recipe" and "recipe" in geometry:
            raise SceneContainerError(
                f"parts[{index}] is a recipe-only geometry; the container stores dense meshes, "
                "so keep it as JSON to regenerate offline")
        raise SceneContainerError(f"parts[{index}].geometry needs vertices_m and faces")
    if len(vertices) > MAX_VERTICES or len(faces) > MAX_INDICES // 3:
        raise SceneContainerError(f"parts[{index}] exceeds the container mesh ceiling")

    values: dict[str, list[Any]] = {}
    formats: dict[str, tuple[str, int]] = {}
    for name, (domain, components, allowed, key) in _ATTRIBUTE_SPECS.items():
        raw = vertices if key == "vertices_m" else faces if key == "faces" else geometry.get(key)
        if raw is None:
            if name in _REQUIRED_ATTRIBUTES:
                raise SceneContainerError(f"parts[{index}] is missing {key}")
            continue
        # ``faces`` and ``uvs`` are per-corner: three indices per face, two numbers per corner.
        expected = {"vertex": len(vertices), "corner": len(faces) * 3, "face": len(faces)}[domain]
        if not isinstance(raw, list) or not raw:
            raise SceneContainerError(f"parts[{index}].{key} must be a non-empty array")
        flat: list[float] | list[int]
        try:
            if name == "index":
                flat = [int(item) for face in raw for item in face]
                if len(raw) != len(faces) or any(len(face) != 3 for face in raw):
                    raise SceneContainerError(
                        f"parts[{index}].faces must hold {len(faces)} triangles of three indices")
            elif components == 1:
                if len(raw) != expected:
                    raise SceneContainerError(
                        f"parts[{index}].{key} must hold {expected} {domain} entries")
                flat = [int(item) for item in raw]
            else:
                if len(raw) != expected:
                    raise SceneContainerError(
                        f"parts[{index}].{key} must hold {expected} {domain} entries")
                flat = [float(value) for entry in raw for value in entry]
        except (TypeError, ValueError):
            raise SceneContainerError(f"parts[{index}].{key} arrays must be flat numbers") from None
        if len(flat) != expected * components:
            raise SceneContainerError(
                f"parts[{index}].{key} must be {components} numbers per {domain}, got a different length")
        values[name] = flat

        if name == "index":
            if any(item < 0 or item >= len(vertices) for item in flat):
                raise SceneContainerError(f"parts[{index}] index is out of range")
            formats[name] = ("u32le", 1)
        elif name == "surface_group":
            formats[name] = ("u16le" if max(flat) < 0x10000 else "u32le", 1)
        else:
            # A metre-scale coordinate far from the origin loses the v1
            # tolerance in float32; keep the exact value instead of rounding.
            fine = name in ("position", "normal", "tangent") and _f32_error(flat) > _FLOAT32_TOLERANCE_M
            formats[name] = ("f64le" if fine else "f32le", components)

    if any(item < 0 or item >= len(vertices) for item in values["index"]):
        raise SceneContainerError(f"parts[{index}] index is out of range")
    if not all(math.isfinite(value) for value in values["position"]):
        raise SceneContainerError(f"parts[{index}] contains a non-finite coordinate")
    names = geometry.get("surface_names")
    if "surface_group" in values:
        if not isinstance(names, list) or not names or len(names) > 4096 or not all(
            isinstance(item, str) and item for item in names
        ):
            raise SceneContainerError(f"parts[{index}] needs surface_names for its surface groups")
        if any(group >= len(names) for group in values["surface_group"]):
            raise SceneContainerError(f"parts[{index}] surface group is outside surface_names")
    elif names is not None:
        raise SceneContainerError(f"parts[{index}] has surface_names without surface groups")
    return values, formats


def _mesh_payload(values: dict[str, list[Any]], formats: dict[str, tuple[str, int]]) -> bytes:
    """Canonical content used for identity, independent of later offsets."""
    return b"".join(_pack(values[name], _FORMATS[formats[name][0]][0]) for name in _CANONICAL_ORDER
                    if name in values)


def pack_scene(document: dict[str, Any], *, directory: Path | None = None) -> tuple[bytes, dict[str, Any]]:
    """Encode a v1-shaped document as a self-contained, content-addressed container.

    Returns the container bytes and a short record for the run report. When
    ``directory`` is given each unique mesh payload is written as a sibling
    ``.bin`` file instead of being inlined, so a caller can inspect the buffers.
    """
    parts = document.get("parts")
    if not isinstance(parts, list) or not parts or len(parts) > MAX_PARTS:
        raise SceneContainerError(f"scene must describe 1 to {MAX_PARTS} parts")

    payload = bytearray()
    meshes: dict[str, dict[str, Any]] = {}
    contents: dict[str, bytes] = {}
    written: list[str] = []
    rewritten_parts: list[dict[str, Any]] = []
    revision_inputs: dict[str, Any] = {"geometry": [], "materials": []}

    for index, part in enumerate(parts):
        if not isinstance(part, dict) or not isinstance(part.get("geometry"), dict):
            raise SceneContainerError(f"parts[{index}].geometry must be an object")
        geometry = part["geometry"]
        values, formats = _arrays(geometry, index)
        content = _mesh_payload(values, formats)
        identity = _digest(
            {"vertex_count": len(values["position"]) // 3,
             "face_count": len(values["index"]) // 3,
             "attributes": {name: list(formats[name]) for name in _CANONICAL_ORDER if name in values}},
            content,
        )
        mesh_id = f"m-{identity[:16]}"
        if identity not in contents:
            if len(meshes) >= MAX_MESHES:
                raise SceneContainerError(f"scene exceeds {MAX_MESHES} unique meshes")
            contents[identity] = content
            descriptors: dict[str, Any] = {}
            offsets: list[int] = []
            here = bytearray()
            for name in _CANONICAL_ORDER:
                if name not in values:
                    continue
                wire, components = formats[name]
                offsets.append(len(here))
                here.extend(_pack(values[name], _FORMATS[wire][0]))
            mesh_bytes = bytes(here)
            span = hashlib.sha256(mesh_bytes).hexdigest()
            if directory is not None:
                name_on_disk = f"mesh-{len(meshes):04d}.bin"
                _write_private(directory / name_on_disk, mesh_bytes)
                written.append(name_on_disk)
                base_offset = 0
                buffer_name: str | None = name_on_disk
            else:
                base_offset = _align(len(payload))
                payload.extend(b"\x00" * (base_offset - len(payload)))
                payload.extend(mesh_bytes)
                buffer_name = None
            for name, relative in zip((n for n in _CANONICAL_ORDER if n in values), offsets, strict=True):
                wire, components = formats[name]
                domain = _ATTRIBUTE_SPECS[name][0]
                descriptors[name] = {
                    "domain": domain, "type": wire, "components": components,
                    "offset": base_offset + relative, "stride": _FORMATS[wire][1] * components,
                }
            flat_positions = [float(value) for value in values["position"]]
            meshes[identity] = {
                "id": mesh_id,
                "vertex_count": len(values["position"]) // 3,
                "corner_count": len(values["index"]),
                "face_count": len(values["index"]) // 3,
                "units": "m",
                "builder_version": BUILDER_VERSION,
                "attributes": descriptors,
                "bounds": {"min": list(_bounds(flat_positions, 0)),
                           "max": list(_bounds(flat_positions, 1))},
                "sha256": span,
                **({"buffer": buffer_name} if buffer_name else {}),
                **({"surface_names": list(geometry["surface_names"])}
                   if "surface_names" in geometry else {}),
            }
        rewritten = {**_non_array_keys(geometry), "mesh": mesh_id}
        rewritten_parts.append({**part, "geometry": rewritten})
        revision_inputs["geometry"].append({"mesh": mesh_id})
        revision_inputs["materials"].append(part.get("material"))

    header = _header(document, rewritten_parts, list(meshes.values()), revision_inputs)
    header_bytes = json.dumps(header, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(header_bytes) > MAX_ARTIFACT_BYTES:
        raise SceneContainerError(f"scene header exceeds {MAX_ARTIFACT_BYTES} bytes")
    framed = _HEADER.pack(CONTAINER_MAGIC, CONTAINER_VERSION, len(header_bytes), len(payload))
    record = {
        "format": "sfsc", "version": CONTAINER_VERSION,
        "bytes": len(framed) + len(header_bytes) + len(payload),
        "header_bytes": len(header_bytes), "buffer_bytes": len(payload),
        "meshes": len(parts), "unique_meshes": len(meshes),
        "shared_meshes": len(parts) - len(meshes),
        "attributes": sorted({name for mesh in meshes.values() for name in mesh["attributes"]}),
        "revision": header["revision"], "external_buffers": written,
    }
    return framed + header_bytes + bytes(payload), record


_AUTHORED_SECTIONS = ("plan", "materials", "instances")
_RECOMPUTABLE_SECTIONS = ("geometry",)


def _header(
    document: dict[str, Any], parts: list[dict[str, Any]], meshes: list[dict[str, Any]],
    revision_inputs: dict[str, Any],
) -> dict[str, Any]:
    """Build the v2 header, including content revisions and authored/recomputable provenance."""
    mesh_sources = {}
    for part in parts:
        # A recipe or procedural part can be rebuilt from its recipe; an imported mesh cannot.
        mesh_sources[part["part_id"]] = _mesh_source(part["geometry"])
    recomputable = ["geometry"] if all(source == "recipe" for source in mesh_sources.values()) else []
    revision = {
        "scene": _digest({"prompt": document.get("prompt"), "plan": document.get("plan")}),
        "plan": _digest(document.get("plan")),
        "geometry": _digest(sorted(mesh["id"] for mesh in meshes)),
        "materials": _digest(revision_inputs["materials"]),
        "composition": _digest({"instances": document.get("instances"), "bounds": document.get("bounds")}),
    }
    return {
        **{key: value for key, value in document.items() if key not in ("parts", "schema_version")},
        "schema_version": CONTAINER_VERSION,
        "revision": revision,
        "provenance": {
            "authored": list(_AUTHORED_SECTIONS),
            "recomputable": recomputable,
            "mesh_source": mesh_sources,
        },
        "meshes": meshes,
        "parts": parts,
    }


def _write_private(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)


# --------------------------------------------------------------------------- reading


def unpack_scene_meta(data: bytes, *, root: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a container and expand it back into a v1-shaped document.

    Also returns the container metadata (revision, provenance, mesh table), which
    callers record instead of re-reading the binary.
    """
    if len(data) < _HEADER.size:
        raise SceneContainerError("scene container is truncated")
    magic, version, header_length, buffer_length = _HEADER.unpack_from(data)
    if magic != CONTAINER_MAGIC:
        raise SceneContainerError("scene container has an unknown magic")
    if version != CONTAINER_VERSION:
        raise SceneContainerError(f"unsupported scene container version {version}")
    expected = _HEADER.size + header_length + buffer_length
    if expected != len(data):
        raise SceneContainerError(
            f"scene container declares {expected} bytes but has {len(data)}; it is truncated or padded")
    start = _HEADER.size
    header = decode_json_object(data[start:start + header_length], max_bytes=MAX_ARTIFACT_BYTES)
    payload = data[start + header_length:]
    if header.get("schema_version") != CONTAINER_VERSION:
        raise SceneContainerError("scene header schema_version must match the container version")

    revision = _object(header.get("revision"), "scene.revision")
    if set(revision) != {"scene", "plan", "geometry", "materials", "composition"}:
        raise SceneContainerError("scene.revision must name every graph section")
    for name, value in revision.items():
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise SceneContainerError(f"scene.revision.{name} must be a sha256 digest")
    provenance = _object(header.get("provenance"), "scene.provenance")
    if set(provenance) != {"authored", "recomputable", "mesh_source"}:
        raise SceneContainerError("scene.provenance needs authored, recomputable and mesh_source")
    authored, recomputable = provenance["authored"], provenance["recomputable"]
    for value in (authored, recomputable):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise SceneContainerError("scene.provenance sections must be string lists")
    if set(authored) & set(recomputable):
        raise SceneContainerError("a section cannot be both authored and recomputable")
    if set(authored) | set(recomputable) == set() or not set(authored) <= {
            "plan", "materials", "instances", "geometry"}:
        raise SceneContainerError("scene.provenance names an unknown section")

    raw_meshes = header.get("meshes")
    if not isinstance(raw_meshes, list) or not raw_meshes or len(raw_meshes) > MAX_MESHES:
        raise SceneContainerError(f"scene must carry 1 to {MAX_MESHES} meshes")
    meshes: dict[str, tuple[dict[str, Any], dict[str, list[Any]]]] = {}
    for position, raw in enumerate(raw_meshes):
        record = _object(raw, f"meshes[{position}]")
        mesh_id = record.get("id")
        if not isinstance(mesh_id, str) or mesh_id in meshes:
            raise SceneContainerError(f"meshes[{position}].id must be a unique string")
        meshes[mesh_id] = (record, _decode_mesh(record, payload, position, root))
    sources = _object(provenance["mesh_source"], "scene.provenance.mesh_source")

    parts = header.get("parts")
    if not isinstance(parts, list) or not parts or len(parts) > MAX_PARTS:
        raise SceneContainerError(f"scene must describe 1 to {MAX_PARTS} parts")
    expanded: list[dict[str, Any]] = []
    used: set[str] = set()
    for index, part in enumerate(parts):
        if not isinstance(part, dict) or not isinstance(part.get("geometry"), dict):
            raise SceneContainerError(f"parts[{index}].geometry must be an object")
        geometry = dict(part["geometry"])
        mesh_id = geometry.pop("mesh", None)
        if not isinstance(mesh_id, str) or mesh_id not in meshes:
            raise SceneContainerError(f"parts[{index}] references an unknown mesh")
        used.add(mesh_id)
        record, arrays = meshes[mesh_id]
        for key, name in (("vertices_m", "position"), ("faces", "index")):
            if name not in arrays:
                raise SceneContainerError(f"mesh {mesh_id!r} is missing {name}")
            geometry[key] = arrays[name]
        for key, name in (("normals", "normal"), ("uvs", "uv"), ("tangents", "tangent"),
                          ("surface_groups", "surface_group")):
            if name in arrays:
                geometry[key] = arrays[name]
        if "surface_names" in record:
            geometry["surface_names"] = list(record["surface_names"])
        expanded.append({**part, "geometry": geometry})
        part_id = part.get("part_id")
        if not isinstance(part_id, str):
            raise SceneContainerError(f"parts[{index}] needs a string part_id")
        if sources.get(part_id) != _mesh_source(geometry):
            raise SceneContainerError(
                f"scene.provenance.mesh_source disagrees for part {part.get('part_id')!r}")
    unused = sorted(set(meshes) - used)
    if unused:
        raise SceneContainerError(f"scene carries unreferenced mesh(es): {', '.join(unused)}")
    if set(sources) != {part.get("part_id") for part in parts}:
        raise SceneContainerError("scene.provenance.mesh_source must cover exactly the parts")

    document = {**{key: value for key, value in header.items()
                   if key not in ("revision", "provenance", "meshes")},
                "schema_version": 1, "parts": expanded}
    return document, {"revision": revision, "provenance": provenance,
                      "meshes": [{key: record[key] for key in (
                          "id", "vertex_count", "face_count", "attributes", "sha256")}
                          for record, _ in (meshes[name] for name in sorted(meshes))]}


def unpack_scene(data: bytes, *, root: Path | None = None) -> dict[str, Any]:
    return unpack_scene_meta(data, root=root)[0]


def _decode_mesh(
    record: dict[str, Any], payload: bytes, position: int, root: Path | None,
) -> dict[str, list[Any]]:
    allowed = {"id", "vertex_count", "corner_count", "face_count", "units", "builder_version",
               "attributes", "bounds", "sha256", "buffer", "surface_names"}
    unexpected = set(record) - allowed
    if unexpected:
        raise SceneContainerError(
            f"meshes[{position}] has unexpected field(s): {', '.join(sorted(unexpected))}")
    if record.get("units") != "m":
        raise SceneContainerError(f"meshes[{position}] units must be metres")
    if record.get("builder_version") != BUILDER_VERSION:
        raise SceneContainerError(
            f"meshes[{position}] was written by builder version {record.get('builder_version')!r}; "
            f"this reader supports {BUILDER_VERSION}")
    vertex_count = _positive_int(record.get("vertex_count"), f"meshes[{position}].vertex_count", MAX_VERTICES)
    corner_count = _positive_int(record.get("corner_count"), f"meshes[{position}].corner_count", MAX_INDICES)
    face_count = _positive_int(record.get("face_count"), f"meshes[{position}].face_count", MAX_INDICES // 3)
    if corner_count != face_count * 3:
        raise SceneContainerError(f"meshes[{position}] corner_count must be three per face")

    attributes = _object(record.get("attributes"), f"meshes[{position}].attributes")
    missing = set(_REQUIRED_ATTRIBUTES) - set(attributes)
    if missing:
        raise SceneContainerError(f"meshes[{position}] is missing {', '.join(sorted(missing))}")
    unexpected = set(attributes) - set(_ATTRIBUTE_SPECS)
    if unexpected:
        raise SceneContainerError(
            f"meshes[{position}] has unsupported attribute(s): {', '.join(sorted(unexpected))}")

    expected_counts = {"vertex": vertex_count, "corner": corner_count, "face": face_count}
    table: dict[str, dict[str, Any]] = {}
    for name, raw in attributes.items():
        domain, components, allowed_types, _key = _ATTRIBUTE_SPECS[name]
        entry = _object(raw, f"meshes[{position}].attributes.{name}")
        if set(entry) != {"domain", "type", "components", "offset", "stride"}:
            raise SceneContainerError(
            f"meshes[{position}].{name} must describe domain, type, components, offset and stride")
        if entry["domain"] != domain or entry["components"] != components:
            raise SceneContainerError(f"meshes[{position}].{name} has the wrong domain or width")
        if entry["type"] not in allowed_types:
            raise SceneContainerError(f"meshes[{position}].{name} has an unsupported type")
        wire, item = _FORMATS[entry["type"]]
        if entry["stride"] != item * components:
            raise SceneContainerError(f"meshes[{position}].{name} stride disagrees with its type")
        table[name] = {"domain": domain, "components": components, "type": entry["type"],
                       "offset": _offset(entry["offset"], f"meshes[{position}].{name}.offset"),
                       "stride": entry["stride"]}

    buffer_name = record.get("buffer")
    source = _read_external(root, _check_unicode_name(buffer_name, f"meshes[{position}].buffer"),
                            position) if buffer_name is not None else payload

    spans = []
    for name, entry in table.items():
        count = expected_counts[entry["domain"]]
        start = entry["offset"]
        length = count * entry["stride"]
        if start + length > len(source):
            raise SceneContainerError(f"meshes[{position}].{name} extends past its buffer")
        spans.append((start, start + length))
    low, high = min(span[0] for span in spans), max(span[1] for span in spans)
    for start, end in spans:
        if any(start < other_end and other_start < end
               for other_start, other_end in spans if (other_start, other_end) != (start, end)):
            raise SceneContainerError(f"meshes[{position}] has overlapping attribute spans")
    if hashlib.sha256(source[low:high]).hexdigest() != record.get("sha256"):
        raise SceneContainerError(f"meshes[{position}] fails its digest check; the buffer was altered")

    arrays: dict[str, list[Any]] = {}
    flat_positions: list[float] = []
    for name, entry in table.items():
        count = expected_counts[entry["domain"]]
        wire, _item = _FORMATS[entry["type"]]
        raw = source[entry["offset"]:entry["offset"] + count * entry["stride"]]
        values = _unpack(raw, wire, count * entry["components"])
        if name in ("position", "normal", "tangent", "uv"):
            if not all(math.isfinite(value) for value in values):
                raise SceneContainerError(f"meshes[{position}].{name} contains a non-finite value")
        if name == "position":
            flat_positions = [float(value) for value in values]
        arrays[name] = values
        if entry["components"] == 1:
            arrays[name] = [int(value) for value in values]
        else:
            # Vertex and corner domains both expand back into tuples per entry.
            arrays[name] = [[float(value) for value in values[at:at + entry["components"]]]
                            for at in range(0, len(values), entry["components"])]

    if any(value >= vertex_count for value in arrays["index"]):
        raise SceneContainerError(f"meshes[{position}] index is out of range")
    bounds = _object(record.get("bounds"), f"meshes[{position}].bounds")
    if set(bounds) != {"min", "max"}:
        raise SceneContainerError(f"meshes[{position}].bounds needs min and max")
    for edge, expect in (("min", 0), ("max", 1)):
        declared = _finite_triple(bounds[edge], f"meshes[{position}].bounds.{edge}")
        measured = _bounds(flat_positions, expect)
        if any(abs(a - b) > _FLOAT32_TOLERANCE_M for a, b in zip(declared, measured, strict=True)):
            raise SceneContainerError(f"meshes[{position}] bounds disagree with its vertices")

    arrays["index"] = [arrays["index"][at:at + 3] for at in range(0, len(arrays["index"]), 3)]
    if "surface_group" in record.get("attributes", {}):
        names = record.get("surface_names")
        if not isinstance(names, list) or not names:
            raise SceneContainerError(f"meshes[{position}] has surface groups without surface_names")
        if any(int(group) >= len(names) for group in arrays["surface_group"]):
            raise SceneContainerError(f"meshes[{position}] surface group is outside surface_names")
    return arrays


def _read_external(root: Path | None, name: str, position: int) -> bytes:
    if root is None:
        raise SceneContainerError(f"meshes[{position}] references an external buffer without a root directory")
    base = root.resolve()
    candidate = base / name
    if candidate.is_symlink():
        raise SceneContainerError(f"meshes[{position}] buffer {name!r} must not be a symlink")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        raise SceneContainerError(f"meshes[{position}] buffer {name!r} is missing") from None
    if resolved.parent != base:
        raise SceneContainerError(f"meshes[{position}] buffer {name!r} escapes the scene directory")
    fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise SceneContainerError(f"meshes[{position}] buffer {name!r} must be a regular file")
        if info.st_size > MAX_ARTIFACT_BYTES:
            raise SceneContainerError(f"meshes[{position}] buffer {name!r} is too large")
        return stream.read(MAX_ARTIFACT_BYTES + 1)


# --------------------------------------------------------------------------- files


def write_scene(path: Path, document: dict[str, Any]) -> dict[str, Any]:
    """Write a container atomically; the caller never sees a partial file."""
    data, record = pack_scene(document)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    _write_private(temporary, data)
    os.replace(temporary, path)
    return {**record, "path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def read_scene_file(path: Path) -> tuple[dict[str, Any], bool]:
    """Read a scene and report whether it is a v2 container (dense) or v1 JSON."""
    return _read(path)


def read_scene(path: Path) -> dict[str, Any]:
    return _read(path)[0]


def _read(path: Path) -> tuple[dict[str, Any], bool]:
    """Read a v1 JSON scene or a v2 container; unknown formats are rejected.

    The container has its own limit because it exists precisely for scenes that
    exceed the v1 JSON ceiling; a JSON scene keeps the historical bound.
    """
    from .assembly_limits import MAX_SCENE_BYTES

    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise SceneContainerError("scene input must be a regular file")
        prefix = stream.read(len(CONTAINER_MAGIC))
        limit = MAX_ARTIFACT_BYTES if prefix == CONTAINER_MAGIC else MAX_SCENE_BYTES
        if info.st_size > limit:
            raise SceneContainerError(f"JSON exceeds {limit} bytes")
        stream.seek(0)
        data = stream.read(limit + 1)
    if data.startswith(CONTAINER_MAGIC):
        return unpack_scene(data, root=path.parent), True
    return decode_json_object(data, max_bytes=MAX_SCENE_BYTES), False


# --------------------------------------------------------------------------- lazy on-demand reader


_NP_FORMATS: dict[str, Any] = {
    "f32le": np.dtype("<f4"),
    "f64le": np.dtype("<f8"),
    "u32le": np.dtype("<u4"),
    "u16le": np.dtype("<u2"),
}


class LazySceneContainer:
    """Demand-driven reader for v2 ``.sfsc`` containers.

    Parses ONLY the JSON header and mesh index table on open; dense binary
    mesh arrays are read, verified, and decoded into contiguous ``np.ndarray``s
    strictly on demand for the requested ``mesh_id`` / ``part_id`` with a
    byte-bounded LRU cache.
    """

    def __init__(self, path: Path, *, max_cached_bytes: int = 128 * 1024 * 1024) -> None:
        self.path = Path(path)
        self.max_cached_bytes = max(1, int(max_cached_bytes))
        self._header: dict[str, Any] = {}
        self._meshes_by_id: dict[str, tuple[int, dict[str, Any]]] = {}
        self._part_to_mesh: dict[str, str] = {}
        self._payload_offset: int = 0
        self._payload_length: int = 0
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._cached_bytes: int = 0
        self.mesh_loads: int = 0
        self._open_header()

    def _open_header(self) -> None:
        fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise SceneContainerError("scene input must be a regular file")
            if info.st_size < _HEADER.size or info.st_size > MAX_ARTIFACT_BYTES:
                raise SceneContainerError("scene container size out of valid bounds")
            raw_hdr = stream.read(_HEADER.size)
            magic, version, header_length, buffer_length = _HEADER.unpack_from(raw_hdr)
            if magic != CONTAINER_MAGIC:
                raise SceneContainerError("scene container has an unknown magic")
            if version != CONTAINER_VERSION:
                raise SceneContainerError(f"unsupported scene container version {version}")
            expected = _HEADER.size + header_length + buffer_length
            if expected != info.st_size:
                raise SceneContainerError(
                    f"scene container declares {expected} bytes but has {info.st_size}"
                )
            header_bytes = stream.read(header_length)
        self._payload_offset = _HEADER.size + header_length
        self._payload_length = buffer_length
        header = decode_json_object(header_bytes, max_bytes=MAX_ARTIFACT_BYTES)
        if header.get("schema_version") != CONTAINER_VERSION:
            raise SceneContainerError("scene header schema_version must match the container version")
        raw_meshes = header.get("meshes")
        if not isinstance(raw_meshes, list) or not raw_meshes or len(raw_meshes) > MAX_MESHES:
            raise SceneContainerError(f"scene must carry 1 to {MAX_MESHES} meshes")
        for pos, raw in enumerate(raw_meshes):
            rec = _object(raw, f"meshes[{pos}]")
            mid = rec.get("id")
            if not isinstance(mid, str) or mid in self._meshes_by_id:
                raise SceneContainerError(f"meshes[{pos}].id must be a unique string")
            self._meshes_by_id[mid] = (pos, rec)
        parts = header.get("parts")
        if not isinstance(parts, list) or not parts or len(parts) > MAX_PARTS:
            raise SceneContainerError(f"scene must describe 1 to {MAX_PARTS} parts")
        for idx, part in enumerate(parts):
            if not isinstance(part, dict) or not isinstance(part.get("geometry"), dict):
                raise SceneContainerError(f"parts[{idx}].geometry must be an object")
            pid = part.get("part_id")
            mid = part["geometry"].get("mesh")
            if not isinstance(pid, str) or not isinstance(mid, str) or mid not in self._meshes_by_id:
                raise SceneContainerError(f"parts[{idx}] references an unknown mesh")
            self._part_to_mesh[pid] = mid
        self._header = header

    @property
    def header(self) -> dict[str, Any]:
        return self._header

    @property
    def mesh_ids(self) -> tuple[str, ...]:
        return tuple(self._meshes_by_id.keys())

    @property
    def part_ids(self) -> tuple[str, ...]:
        return tuple(self._part_to_mesh.keys())

    @property
    def cached_bytes(self) -> int:
        return self._cached_bytes

    def mesh_metadata(self, mesh_id: str) -> dict[str, Any]:
        return dict(self._meshes_by_id[mesh_id][1])

    def load_part_arrays(self, part_id: str) -> dict[str, np.ndarray]:
        return self.load_mesh_arrays(self._part_to_mesh[part_id])

    def load_mesh_arrays(self, mesh_id: str) -> dict[str, np.ndarray]:
        """Load, verify digest & bounds, and return contiguous NumPy arrays for one mesh on demand."""
        if mesh_id in self._cache:
            self._cache.move_to_end(mesh_id)
            return self._cache[mesh_id]
        if mesh_id not in self._meshes_by_id:
            raise KeyError(f"unknown mesh_id {mesh_id!r}")
        position, record = self._meshes_by_id[mesh_id]
        vertex_count = _positive_int(record.get("vertex_count"), f"meshes[{position}].vertex_count", MAX_VERTICES)
        corner_count = _positive_int(record.get("corner_count"), f"meshes[{position}].corner_count", MAX_INDICES)
        face_count = _positive_int(record.get("face_count"), f"meshes[{position}].face_count", MAX_INDICES // 3)
        if corner_count != face_count * 3:
            raise SceneContainerError(f"meshes[{position}] corner_count must be three per face")
        attributes = _object(record.get("attributes"), f"meshes[{position}].attributes")
        if set(_REQUIRED_ATTRIBUTES) - set(attributes):
            raise SceneContainerError(f"meshes[{position}] is missing required attributes")

        external_name = record.get("buffer")
        ext_bytes: bytes | None = None
        if external_name is not None:
            if not isinstance(external_name, str) or not _EXTERNAL_NAME.fullmatch(external_name):
                raise SceneContainerError(f"meshes[{position}].buffer must be a safe local file name")
            ext_bytes = _read_external(self.path.parent, external_name, position)

        expected_counts = {"vertex": vertex_count, "corner": corner_count, "face": face_count}
        table: dict[str, tuple[str, int, int, int, int]] = {}
        spans: list[tuple[int, int]] = []
        source_len = len(ext_bytes) if ext_bytes is not None else self._payload_length
        for name in _CANONICAL_ORDER:
            if name not in attributes:
                continue
            entry = _object(attributes[name], f"meshes[{position}].attributes.{name}")
            domain, components, allowed_types, _ = _ATTRIBUTE_SPECS[name]
            fmt = entry.get("type")
            if fmt not in allowed_types or entry.get("domain") != domain or entry.get("components") != components:
                raise SceneContainerError(f"meshes[{position}].attributes.{name} has invalid layout")
            count = expected_counts[domain]
            offset = int(entry["offset"])
            stride = int(entry["stride"])
            nbytes = count * stride
            if offset < 0 or offset + nbytes > source_len:
                raise SceneContainerError(f"meshes[{position}].{name} out of buffer bounds")
            spans.append((offset, offset + nbytes))
            table[name] = (fmt, components, count, offset, nbytes)

        low = min(s[0] for s in spans)
        high = max(s[1] for s in spans)
        for start, end in spans:
            if any(start < oe and os_ < end for os_, oe in spans if (os_, oe) != (start, end)):
                raise SceneContainerError(f"meshes[{position}] has overlapping attribute spans")

        if ext_bytes is not None:
            span_bytes = ext_bytes[low:high]
        else:
            with self.path.open("rb") as stream:
                stream.seek(self._payload_offset + low)
                span_bytes = stream.read(high - low)
                if len(span_bytes) != (high - low):
                    raise SceneContainerError(f"meshes[{position}] truncated read")

        declared_sha = record.get("sha256")
        if not isinstance(declared_sha, str) or hashlib.sha256(span_bytes).hexdigest() != declared_sha:
            raise SceneContainerError(f"meshes[{position}] sha256 digest mismatch")

        arrays: dict[str, np.ndarray] = {}
        total_bytes = 0
        for name, (fmt, components, count, offset, nbytes) in table.items():
            rel = offset - low
            raw = span_bytes[rel : rel + nbytes]
            np_arr = np.frombuffer(raw, dtype=_NP_FORMATS[fmt]).copy()
            if name in ("position", "normal", "tangent", "uv") and not np.isfinite(np_arr).all():
                raise SceneContainerError(f"meshes[{position}].{name} contains non-finite value")
            if name == "index":
                if int(np_arr.max(initial=0)) >= vertex_count:
                    raise SceneContainerError(f"meshes[{position}] index is out of range")
                np_arr = np_arr.reshape((face_count, 3))
            elif components > 1:
                np_arr = np_arr.reshape((count, components))
            arrays[name] = np_arr
            total_bytes += int(np_arr.nbytes)
        self.mesh_loads += 1
        self._cache[mesh_id] = arrays
        self._cached_bytes += total_bytes
        while self._cached_bytes > self.max_cached_bytes and len(self._cache) > 1:
            _, evicted = self._cache.popitem(last=False)
            self._cached_bytes = max(0, self._cached_bytes - sum(int(a.nbytes) for a in evicted.values()))
        return arrays

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cached_bytes = 0


def open_lazy_scene(path: Path, *, max_cached_bytes: int = 128 * 1024 * 1024) -> LazySceneContainer:
    """Open a v2 ``.sfsc`` scene container lazily without unpacking dense meshes upfront."""
    return LazySceneContainer(path, max_cached_bytes=max_cached_bytes)

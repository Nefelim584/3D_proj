"""Bounded JSON contract between the collision check and its native worker.

The orchestrator process must not link the Boolean kernel: a malformed solid
can make Manifold3D abort, hang or exhaust memory. One short-lived subprocess
builds the solids instead, and only JSON crosses the boundary. Nothing here is
pickled, and both directions are re-validated against hard limits, so a
crashed, wedged or tampered worker can hand the parent no more than a small,
strictly typed document.

Limits stay above the assembly caps (``MAX_PARTS`` 12, ``MAX_INSTANCES`` 48)
yet small and fixed. Evaluated designs and candidate instances share the
assembly triangle budget that composition already enforces.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .assembly_budget import MAX_ASSEMBLY_TRIANGLES
from .wire_json import decode_json_object

PROTOCOL_VERSION = 1

DEADLINE_SECONDS = 20.0  # Wall-clock budget the parent enforces for one call.
CPU_SECONDS = 21  # Worker CPU budget; the parent deadline normally lands first.
MEMORY_MB = 512  # Growth allowed on top of the already-mapped process image.
FILE_BYTES = 4 * 1024 * 1024  # Worker file-output budget.

MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_RESULT_BYTES = 64 * 1024
MAX_STDERR_BYTES = 2 * 1024

MAX_DESIGNS = 64
MAX_INSTANCES = 128
MAX_PAIRS = 4096
MAX_NAME_LENGTH = 64
MAX_DETAIL_LENGTH = 400

LIMITS_KEY = "limits"

# A checked array expands here for exact contact tests. A closed tetrahedron
# has the largest vertex/triangle ratio (1:1); the scene-wide cap still applies.
_MAX_VERTICES = _MAX_TRIANGLES = MAX_ASSEMBLY_TRIANGLES


class CollisionProtocolError(ValueError):
    """A worker request or result is outside the bounded JSON contract."""


@dataclass(frozen=True, slots=True)
class CollisionDesign:
    """One design mesh recentered on its planned box, as sent to the worker."""

    part: str
    vertices: np.ndarray
    faces: np.ndarray

    def native_solid(self, *, first_face: int | None = None) -> Any:
        """Worker only. Preserve source triangle IDs when a recipe needs provenance."""
        import manifold3d

        if first_face is None:
            return manifold3d.Manifold(manifold3d.Mesh64(self.vertices, self.faces))
        native = manifold3d.Mesh64(
            self.vertices, self.faces,
            run_index=np.array([0, self.faces.size], dtype=np.uint64),
            run_original_id=np.array([manifold3d.Manifold.reserve_ids(1)], dtype=np.uint32),
            face_id=np.arange(first_face, first_face + len(self.faces), dtype=np.uint64),
        )
        return manifold3d.Manifold(native)


@dataclass(frozen=True, slots=True)
class CollisionInstance:
    """One placed instance and its 3x4 affine transform."""

    instance: str
    part: str
    affine: np.ndarray


@dataclass(frozen=True, slots=True)
class CollisionRequest:
    """A validated, bounded set of candidate pairs for one worker run."""

    contact_fraction: float
    designs: dict[str, CollisionDesign]
    instances: dict[str, CollisionInstance]
    pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class WorkerFailure:
    """A native failure the parent turns back into a collision diagnostic."""

    code: str
    first: str | None
    second: str | None
    detail: str | None


@dataclass(frozen=True, slots=True)
class WorkerViolation:
    """The first verified interpenetration, with both design volumes."""

    first: str
    second: str
    volume: float
    first_volume: float
    second_volume: float


@dataclass(frozen=True, slots=True)
class WorkerResult:
    """Exactly one of ``violation`` and ``failure`` is present."""

    violation: WorkerViolation | None
    failure: WorkerFailure | None
    limits: Mapping[str, bool]


def dumps_bounded(payload: object, *, limit: int = MAX_REQUEST_BYTES) -> bytes:
    """Serialize a request as strict JSON and enforce its byte budget."""
    try:
        data = json.dumps(payload, allow_nan=False, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise CollisionProtocolError(f"request is not bounded JSON: {exc}") from exc
    if len(data) > limit:
        raise CollisionProtocolError(f"request exceeds {limit} bytes")
    return data


def loads_bounded(data: bytes, *, limit: int = MAX_REQUEST_BYTES) -> dict[str, Any]:
    """Decode a bounded JSON object with the shared strict wire decoder."""
    try:
        return decode_json_object(data, max_bytes=limit)
    except ValueError as exc:
        raise CollisionProtocolError(f"document is not valid bounded JSON: {exc}") from exc


def parse_request(payload: object) -> CollisionRequest:
    """Validate a worker request and turn it into typed arrays."""
    request = _object(payload, "collision request")
    _keys(request, {"version", "contact_fraction", "designs", "instances", "pairs"}, "collision request")
    if isinstance(request["version"], bool) or request["version"] != PROTOCOL_VERSION:
        raise CollisionProtocolError(f"collision request version must be {PROTOCOL_VERSION}")
    fraction = _finite(request["contact_fraction"], "collision request.contact_fraction")
    if not 0.0 < fraction < 1.0:
        raise CollisionProtocolError("collision request.contact_fraction must be between 0 and 1")

    designs: dict[str, CollisionDesign] = {}
    for index, raw in enumerate(_entries(request["designs"], "collision request.designs", MAX_DESIGNS)):
        design = _design(raw, f"collision request.designs[{index}]")
        if design.part in designs:
            raise CollisionProtocolError(f"duplicate design {design.part!r}")
        designs[design.part] = design

    instances: dict[str, CollisionInstance] = {}
    for index, raw in enumerate(_entries(request["instances"], "collision request.instances", MAX_INSTANCES)):
        what = f"collision request.instances[{index}]"
        entry = _object(raw, what)
        _keys(entry, {"instance", "part", "affine"}, what)
        instance_id = _text(entry["instance"], f"{what}.instance", limit=MAX_NAME_LENGTH)
        part = _text(entry["part"], f"{what}.part", limit=MAX_NAME_LENGTH)
        if part not in designs:
            raise CollisionProtocolError(f"instance {instance_id!r} references unknown design {part!r}")
        if instance_id in instances:
            raise CollisionProtocolError(f"duplicate instance {instance_id!r}")
        affine = _matrix(entry["affine"], f"{what}.affine", rows=3, columns=4, integral=False)
        instances[instance_id] = CollisionInstance(instance_id, part, affine)

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(
        _entries(request["pairs"], "collision request.pairs", MAX_PAIRS, minimum=0)
    ):
        what = f"collision request.pairs[{index}]"
        entries = _entries(raw, what, maximum=2, minimum=2)
        first = _text(entries[0], f"{what}[0]", limit=MAX_NAME_LENGTH)
        second = _text(entries[1], f"{what}[1]", limit=MAX_NAME_LENGTH)
        if first == second:
            raise CollisionProtocolError(f"{what} connects instance {first!r} to itself")
        for name in (first, second):
            if name not in instances:
                raise CollisionProtocolError(f"{what} references unknown instance {name!r}")
        if (first, second) in seen or (second, first) in seen:
            raise CollisionProtocolError(f"{what} repeats the pair {first!r}/{second!r}")
        seen.add((first, second))
        pairs.append((first, second))

    total = sum(len(designs[instance.part].faces) for instance in instances.values())
    if total > MAX_ASSEMBLY_TRIANGLES:
        raise CollisionProtocolError(
            f"collision candidates need {total} triangles; limit is {MAX_ASSEMBLY_TRIANGLES}"
        )
    return CollisionRequest(fraction, designs, instances, tuple(pairs))


def parse_result(payload: object) -> WorkerResult:
    """Validate a worker result; anything outside the contract is rejected."""
    result = _object(payload, "collision result")
    limits = _limits(result.pop(LIMITS_KEY, None))
    status = result.get("status")
    if status == "ok":
        _keys(result, {"status", "violation"}, "collision result")
        violation = result["violation"]
        if violation is None:
            return WorkerResult(None, None, limits)
        what = "collision result.violation"
        entry = _object(violation, what)
        _keys(entry, {"first", "second", "volume", "first_volume", "second_volume"}, what)
        first = _text(entry["first"], f"{what}.first", limit=MAX_NAME_LENGTH)
        second = _text(entry["second"], f"{what}.second", limit=MAX_NAME_LENGTH)
        if first == second:
            raise CollisionProtocolError(f"{what} names one instance twice")
        volume = _finite(entry["volume"], f"{what}.volume")
        first_volume = _finite(entry["first_volume"], f"{what}.first_volume")
        second_volume = _finite(entry["second_volume"], f"{what}.second_volume")
        if volume <= 0.0 or first_volume <= 0.0 or second_volume <= 0.0:
            raise CollisionProtocolError(f"{what} needs positive volumes")
        return WorkerResult(WorkerViolation(first, second, volume, first_volume, second_volume), None, limits)
    if status == "error":
        _keys(result, {"status", "code", "first", "second", "detail"}, "collision result")
        code = _text(result["code"], "collision result.code", limit=MAX_NAME_LENGTH)
        failed_first = _optional_name(result["first"], "collision result.first")
        failed_second = _optional_name(result["second"], "collision result.second")
        detail = _optional_detail(result["detail"])
        return WorkerResult(None, WorkerFailure(code, failed_first, failed_second, detail), limits)
    raise CollisionProtocolError("collision result has no valid status")


def _design(value: object, what: str) -> CollisionDesign:
    entry = _object(value, what)
    _keys(entry, {"part", "vertices", "faces"}, what)
    part = _text(entry["part"], f"{what}.part", limit=MAX_NAME_LENGTH)
    vertices = _matrix(
        entry["vertices"], f"{what}.vertices", rows=_MAX_VERTICES, columns=3, integral=False,
    )
    faces = _matrix(
        entry["faces"], f"{what}.faces", rows=_MAX_TRIANGLES, columns=3, integral=True,
    )
    if int(faces.max()) >= len(vertices):
        raise CollisionProtocolError(f"{what}.faces has an index outside its vertices")
    return CollisionDesign(part, vertices, faces)


def _limits(value: object) -> dict[str, bool]:
    if value is None:
        return {}
    entry = _object(value, "collision result.limits")
    return {name: bool(enabled) for name, enabled in entry.items() if isinstance(name, str)}


def _object(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CollisionProtocolError(f"{what} must be a JSON object")
    return value


def _keys(value: dict[str, Any], expected: set[str], what: str) -> None:
    missing = expected - set(value)
    if missing:
        raise CollisionProtocolError(f"{what} is missing field(s): {', '.join(sorted(missing))}")
    unexpected = set(value) - expected
    if unexpected:
        raise CollisionProtocolError(f"{what} has unexpected field(s): {', '.join(sorted(unexpected))}")


def _entries(value: object, what: str, maximum: int, minimum: int = 1) -> list[Any]:
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise CollisionProtocolError(f"{what} must be a list of {minimum} to {maximum} entries")
    return value


def _text(value: object, what: str, *, limit: int) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= limit:
        raise CollisionProtocolError(f"{what} must be a string of 1 to {limit} characters")
    if not value.isprintable():
        raise CollisionProtocolError(f"{what} must be a printable string")
    return value


def _finite(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CollisionProtocolError(f"{what} must be a JSON number")
    number = float(value)
    if not math.isfinite(number):
        raise CollisionProtocolError(f"{what} must be finite")
    return number


def _matrix(
    value: object, what: str, *, rows: int, columns: int, integral: bool,
) -> np.ndarray:
    entries = _entries(value, what, maximum=rows)
    try:
        array = np.asarray(entries)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CollisionProtocolError(f"{what} must be a rectangular number matrix") from exc
    kinds = "iu" if integral else "fiu"
    if array.dtype.kind not in kinds or array.shape != (len(entries), columns):
        raise CollisionProtocolError(f"{what} must be a {columns}-column number matrix")
    if integral:
        if int(array.min()) < 0:
            raise CollisionProtocolError(f"{what} must not contain negative indices")
        return np.ascontiguousarray(array, dtype=np.uint64)
    floats = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(floats).all():
        raise CollisionProtocolError(f"{what} must be finite")
    return floats


def _optional_name(value: object, what: str) -> str | None:
    if value is None:
        return None
    return _text(value, what, limit=MAX_NAME_LENGTH)


def _optional_detail(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > MAX_DETAIL_LENGTH:
        raise CollisionProtocolError(
            f"collision result.detail must be at most {MAX_DETAIL_LENGTH} characters"
        )
    return "".join(character if character.isprintable() else " " for character in value)



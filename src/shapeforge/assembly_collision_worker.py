"""Short-lived native worker for the assembly Boolean collision check.

The orchestrator runs this file as ``python -I <worker>`` for one collision
call. It reads one bounded JSON request from standard input, builds the
designs as Manifold3D solids, intersects only the candidate pairs the parent
selected, and writes one bounded JSON result to standard output. The kernel
never runs in the calling process, and no pickle crosses the boundary.

The worker lowers its own resource limits before importing anything heavy, so
no request can influence how much CPU, address space or file output it may
use. CPU seconds, file-output bytes and core dumps are enforced on POSIX
systems, and address-space growth is capped where the platform accepts it
(Linux). macOS rejects ``RLIMIT_AS`` for the process image, so the reported
limits travel back to the parent instead of being silently assumed.

``-I`` ignores ``PYTHONPATH`` and user site packages. The worker therefore adds
its own package root before importing ShapeForge, which keeps it runnable both
from an editable install and from a bare source checkout.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

try:  # POSIX only; Windows has no resource module.
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

# ``-I`` drops PYTHONPATH; expose this checkout before importing the package.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

if TYPE_CHECKING:
    from shapeforge.assembly_collision_ipc import CollisionRequest

MEMORY_MB = 512
CPU_SECONDS = 21
FILE_BYTES = 4 * 1024 * 1024


class _Failure(Exception):
    """A kernel failure carrying the IDs the parent needs for its message."""

    def __init__(self, code: str, first: str, second: str | None, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.first = first
        self.second = second
        self.detail = detail


def apply_limits() -> dict[str, bool]:
    """Lower CPU, address space, file output and core limits before kernel use."""
    if resource is None:  # pragma: no cover - Windows
        return {"cpu": False, "memory": False, "file": False, "core": False}
    return {
        "cpu": _setrlimit(resource.RLIMIT_CPU, CPU_SECONDS),
        "memory": _memory_limit(),
        "file": _setrlimit(resource.RLIMIT_FSIZE, FILE_BYTES),
        "core": _setrlimit(resource.RLIMIT_CORE, 0),
    }


def _setrlimit(which: int, value: int) -> bool:
    if resource is None:  # pragma: no cover - Windows
        return False
    try:
        _, hard = resource.getrlimit(which)
        target = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(which, (target, target))
    except (OSError, ValueError, OverflowError):
        return False
    return True


def _memory_limit() -> bool:
    """Cap address-space growth on top of the already-mapped Python image."""
    try:
        mapped_pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split(maxsplit=1)[0])
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return False
    limit = mapped_pages * page_size + MEMORY_MB * 1024**2
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    return _setrlimit(resource.RLIMIT_AS, limit)


def evaluate(request: CollisionRequest) -> dict[str, object]:
    """Return the first verified interpenetration or a structured kernel error."""
    import manifold3d
    import numpy as np

    solids: dict[str, manifold3d.Manifold] = {}
    volumes: dict[str, float] = {}
    instance_solids: dict[str, manifold3d.Manifold] = {}

    def design_solid(part: str) -> manifold3d.Manifold:
        cached = solids.get(part)
        if cached is not None:
            return cached
        design = request.designs[part]
        try:
            solid = design.native_solid()
            volume = float(solid.volume())
        except manifold3d.ManifoldError as exc:
            raise _Failure("design", part, None, f"{type(exc).__name__}: {exc}") from exc
        if not np.isfinite(volume) or volume <= 0.0:
            raise _Failure("volume", part, None, "")
        solids[part] = solid
        volumes[part] = volume
        return solid

    def instance_solid(instance_id: str) -> manifold3d.Manifold:
        cached = instance_solids.get(instance_id)
        if cached is not None:
            return cached
        instance = request.instances[instance_id]
        try:
            solid = design_solid(instance.part).transform(instance.affine)
        except manifold3d.ManifoldError as exc:
            raise _Failure("place", instance_id, None, f"{type(exc).__name__}: {exc}") from exc
        instance_solids[instance_id] = solid
        return solid

    try:
        for first, second in request.pairs:
            try:
                intersection = instance_solid(first) ^ instance_solid(second)
                if intersection.is_empty():
                    continue
                volume = float(intersection.volume())
            except manifold3d.ManifoldError as exc:
                raise _Failure("intersect", first, second, f"{type(exc).__name__}: {exc}") from exc
            if not np.isfinite(volume):
                raise _Failure("nonfinite", first, second, "")
            first_part = request.instances[first].part
            second_part = request.instances[second].part
            limit = request.contact_fraction * min(volumes[first_part], volumes[second_part])
            if volume > limit:
                return {
                    "status": "ok",
                    "violation": {
                        "first": first,
                        "second": second,
                        "volume": volume,
                        "first_volume": volumes[first_part],
                        "second_volume": volumes[second_part],
                    },
                }
    except _Failure as failure:
        return _error(failure.code, failure.first, failure.second, failure.detail)
    return {"status": "ok", "violation": None}


def _read_request(limit: int) -> dict[str, object] | None:
    """Read at most the request budget; ``None`` means it was unusable."""
    from shapeforge.wire_json import decode_json_object

    data = sys.stdin.buffer.read(limit + 1)
    if len(data) > limit:
        return None
    try:
        return decode_json_object(data, max_bytes=limit)
    except ValueError:
        return None


def _error(code: str, first: str | None, second: str | None, detail: str) -> dict[str, object]:
    from shapeforge.assembly_collision_ipc import MAX_DETAIL_LENGTH

    # The parent's contract caps the detail length, so truncate here rather than
    # let a verbose kernel message invalidate an otherwise useful diagnostic.
    return {
        "status": "error",
        "code": code,
        "first": first,
        "second": second,
        "detail": " ".join(detail.split())[:MAX_DETAIL_LENGTH],
    }


def main() -> int:
    # Limits land before any heavy import, so a request cannot widen them.
    limits = apply_limits()
    from shapeforge.assembly_collision_ipc import (
        LIMITS_KEY,
        MAX_REQUEST_BYTES,
        CollisionProtocolError,
        parse_request,
    )

    payload = _read_request(MAX_REQUEST_BYTES)
    if payload is None:
        _report({**_error("request", None, None, "request is not bounded JSON"), LIMITS_KEY: limits})
        return 0
    if payload.get("kind") == "boolean":
        from shapeforge.boolean_worker import respond

        sys.stdout.buffer.write(respond(payload, limits))
        return 0
    try:
        request = parse_request(payload)
    except CollisionProtocolError as exc:
        _report({**_error("request", None, None, str(exc)), LIMITS_KEY: limits})
        return 0
    _report({**evaluate(request), LIMITS_KEY: limits})
    return 0


def _report(payload: dict[str, object]) -> None:
    """Write the bounded result; an oversized payload degrades to an error."""
    from shapeforge.assembly_collision_ipc import MAX_RESULT_BYTES

    data = json.dumps(payload, allow_nan=False, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(data) > MAX_RESULT_BYTES:
        data = json.dumps(
            _error("result", None, None, "result exceeds the byte limit"),
            allow_nan=False, separators=(",", ":"), ensure_ascii=True,
        ).encode("ascii")
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    sys.exit(main())

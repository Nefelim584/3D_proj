"""Volumetric collision checks for composed assembly parts.

Each design mesh is authored in its own frame: its vertices span the planned
part box, so a design-local point is ``vertex - size / 2``. An instance is
placed with an affine rigid transform, ``matrix @ local + center``, where
``center`` is the planned box center.

Bounding boxes reject most instance pairs cheaply, in this process. Candidate
pairs are then intersected as closed solids by Manifold3D, because only the
actual enclosed volume proves a collision: touching faces, edges or points
produce an empty intersection, while containment, coincident copies, rotated
overlaps and concave overlaps produce a positive volume.

The Boolean kernel is a native library that can abort the whole process on
malformed input, hang, or allocate without bound. It therefore never runs
here: one short-lived, resource-limited worker process per call evaluates every
candidate pair, and only strictly bounded JSON crosses the boundary. A call
with no candidate pairs does not start a worker at all. Any worker failure,
crash, timeout or malformed reply fails closed as :class:`MeshCollisionError`;
an absent verdict is never read as "no collision".

Meshes are sent as full-precision ``float64`` so the worker reproduces the
previous in-process kernel results exactly. Solid construction stays lazy
there: bounds only need the transformed vertices, and kernel work is reserved
for the candidate pairs that survive broad phase.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .assembly_collision_ipc import (
    DEADLINE_SECONDS,
    MAX_RESULT_BYTES,
    MAX_STDERR_BYTES,
    PROTOCOL_VERSION,
    CollisionProtocolError,
    WorkerFailure,
    WorkerResult,
    dumps_bounded,
    parse_result,
)
from .assembly_collision_sandbox import isolation_profile, log_isolation, worker_command
from .instance_geometry import realized
from .runtime_perf import SpatialIndex3D

__all__ = [
    "Mat3",
    "MeshCollisionError",
    "MeshPose",
    "Vec3",
    "mesh_bounds_and_overlaps",
]

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

# A real overlap must enclose a volume larger than kernel noise. The threshold
# is relative to the smaller design so the check means the same for a millimeter
# part and for a meter-sized one; an absolute floor would let a coincident pair
# of two tiny solids pass as mere contact.
_CONTACT_VOLUME_FRACTION = 1e-9

_WORKER_PATH = Path(__file__).with_name("assembly_collision_worker.py")
_WORKER_DEADLINE_SECONDS = DEADLINE_SECONDS
_WORKSPACE_PREFIX = "shapeforge-collision-"


class MeshCollisionError(ValueError):
    """Assembly meshes cannot be compared, or two of them interpenetrate."""


class MeshInterpenetration(MeshCollisionError):
    def __init__(self, first: str, second: str, volume: float, bounds: Mapping[str, tuple[Vec3, Vec3]]) -> None:
        self.instances = (first, second)
        self.bounds = {first: bounds[first], second: bounds[second]}
        super().__init__(
            f"instances {first!r} and {second!r} interpenetrate: their meshes "
            f"overlap by {volume:.6g} m^3; parts may touch but not overlap"
        )


@dataclass(frozen=True, slots=True)
class MeshPose:
    """An instance's design and its world placement.

    ``center`` is the planned part box center and ``matrix`` the instance's
    orthonormal 3x3 rotation, so ``matrix @ (vertex - size / 2) + center``
    yields the world vertex.
    """

    part: str
    center: Vec3
    matrix: Mat3


@dataclass(frozen=True, slots=True)
class _Design:
    """A design mesh recentered on its planned box, shared by all instances."""

    vertices: np.ndarray
    faces: np.ndarray


def mesh_bounds_and_overlaps(
    sizes: Mapping[str, Vec3],
    geometries: Mapping[str, Mapping[str, Any]],
    poses: Mapping[str, MeshPose],
) -> tuple[Vec3, Vec3]:
    """Return world mesh bounds, rejecting interpenetrating instance solids.

    ``sizes`` holds each design's planned box size in meters and ``geometries``
    the generated mesh for every design ID. Every pose is transformed into
    world space here; bounding boxes select candidates, and only a worker's
    verified positive Boolean intersection is reported as a collision.
    """
    if not poses:
        raise MeshCollisionError("assembly has no placed instances")

    designs: dict[str, _Design] = {}
    affines: dict[str, np.ndarray] = {}
    bounds: dict[str, tuple[Vec3, Vec3]] = {}
    instance_ids = list(poses)
    mins_arr = np.empty((len(instance_ids), 3), dtype=np.float64)
    maxs_arr = np.empty((len(instance_ids), 3), dtype=np.float64)
    for idx, instance_id in enumerate(instance_ids):
        pose = poses[instance_id]
        design = designs.get(pose.part)
        if design is None:
            design = _design(pose.part, sizes, geometries)
            designs[pose.part] = design
        matrix = np.asarray(pose.matrix, dtype=np.float64)
        center = np.asarray(pose.center, dtype=np.float64)
        if matrix.shape != (3, 3) or center.shape != (3,):
            raise MeshCollisionError(f"instance {instance_id!r} has a malformed placement")
        if not (np.isfinite(matrix).all() and np.isfinite(center).all()):
            raise MeshCollisionError(f"instance {instance_id!r} has a non-finite placement")
        affines[instance_id] = np.column_stack((matrix, center))
        world = design.vertices @ matrix.T + center
        wmin = world.min(axis=0)
        wmax = world.max(axis=0)
        mins_arr[idx] = wmin
        maxs_arr[idx] = wmax
        bounds[instance_id] = (
            (float(wmin[0]), float(wmin[1]), float(wmin[2])),
            (float(wmax[0]), float(wmax[1]), float(wmax[2])),
        )

    # Vectorized O(N log N) sweep-and-prune spatial index replaces quadratic pair scans.
    spatial = SpatialIndex3D(mins_arr, maxs_arr)
    pairs = [
        (instance_ids[i], instance_ids[j])
        for i, j in spatial.overlapping_pairs(tolerance=0.0)
        if _boxes_overlap(bounds[instance_ids[i]], bounds[instance_ids[j]])
    ]
    if pairs:
        _check_overlaps(poses, designs, affines, bounds, pairs)

    gmin = mins_arr.min(axis=0)
    gmax = maxs_arr.max(axis=0)
    return (
        (float(gmin[0]), float(gmin[1]), float(gmin[2])),
        (float(gmax[0]), float(gmax[1]), float(gmax[2])),
    )


def _design(
    part: str, sizes: Mapping[str, Vec3], geometries: Mapping[str, Mapping[str, Any]],
) -> _Design:
    size = sizes.get(part)
    if size is None:
        raise MeshCollisionError(f"part {part!r} has no planned size")
    geometry = geometries.get(part)
    if geometry is None:
        raise MeshCollisionError(f"part {part!r} has no geometry")
    geometry = realized(geometry)
    return _Design(
        np.asarray(geometry["vertices_m"], dtype=np.float64) - np.asarray(size) / 2.0,
        np.asarray(geometry["faces"], dtype=np.uint64),
    )


def _check_overlaps(
    poses: Mapping[str, MeshPose],
    designs: Mapping[str, _Design],
    affines: Mapping[str, np.ndarray],
    bounds: Mapping[str, tuple[Vec3, Vec3]],
    pairs: list[tuple[str, str]],
) -> None:
    """Send every candidate pair to one bounded worker and map its verdict."""
    used = {name for pair in pairs for name in pair}
    parts = sorted({poses[instance].part for instance in used})
    request = {
        "version": PROTOCOL_VERSION,
        "contact_fraction": _CONTACT_VOLUME_FRACTION,
        "designs": [
            {
                "part": part,
                "vertices": designs[part].vertices.tolist(),
                "faces": designs[part].faces.tolist(),
            }
            for part in parts
        ],
        "instances": [
            {
                "instance": instance,
                "part": poses[instance].part,
                "affine": affines[instance].tolist(),
            }
            for instance in sorted(used)
        ],
        "pairs": [list(pair) for pair in pairs],
    }
    try:
        payload = dumps_bounded(request)
    except CollisionProtocolError as exc:
        raise MeshCollisionError(f"collision request is not bounded: {exc}") from exc
    result = _run_worker(payload)
    _apply_result(result, bounds)


def _apply_result(result: WorkerResult, bounds: Mapping[str, tuple[Vec3, Vec3]]) -> None:
    failure = result.failure
    if failure is not None:
        raise _failure_error(failure)
    violation = result.violation
    if violation is None:
        return
    limit = _CONTACT_VOLUME_FRACTION * min(violation.first_volume, violation.second_volume)
    if violation.volume <= limit:
        # The threshold is contractual: a worker may only report a real overlap.
        raise MeshCollisionError(
            "collision worker reported an intersection below the contact threshold for "
            f"{violation.first!r} and {violation.second!r}"
        )
    raise MeshInterpenetration(violation.first, violation.second, violation.volume, bounds)


def _failure_error(failure: WorkerFailure) -> MeshCollisionError:
    kind, first, second, detail = failure.code, failure.first, failure.second, failure.detail
    if kind == "design":
        return MeshCollisionError(f"geometry for part {first!r} is not a closed, oriented solid: {detail}")
    if kind == "volume":
        return MeshCollisionError(
            f"geometry for part {first!r} must be an outward-oriented solid with positive volume"
        )
    if kind == "place":
        return MeshCollisionError(f"cannot place the mesh for instance {first!r}: {detail}")
    if kind == "intersect":
        return MeshCollisionError(
            f"cannot test instances {first!r} and {second!r} for interpenetration: {detail}"
        )
    if kind == "nonfinite":
        return MeshCollisionError(f"intersection of instances {first!r} and {second!r} is not finite")
    if kind == "request":
        return MeshCollisionError(f"collision worker rejected its request: {detail}")
    if kind == "result":
        return MeshCollisionError(f"collision worker could not report a result: {detail}")
    return MeshCollisionError(f"collision worker failed with code {kind!r}")


def _run_worker(payload: bytes) -> WorkerResult:
    data = run_native_worker(payload, result_limit=MAX_RESULT_BYTES)
    try:
        return parse_result(_decode(data))
    except CollisionProtocolError as exc:
        raise MeshCollisionError(f"collision worker returned an invalid result: {exc}") from exc


def run_native_worker(payload: bytes, *, result_limit: int) -> bytes:
    """Run a bounded collision or modeling request. Never accept output after an abnormal exit."""
    workspace = Path(tempfile.mkdtemp(prefix=_WORKSPACE_PREFIX))
    try:
        profile = isolation_profile(workspace)
        log_isolation(profile)
        stdout_path = workspace / "result.json"
        stderr_path = workspace / "stderr.log"
        try:
            command = worker_command(profile, workspace)
        except (OSError, RuntimeError) as exc:
            raise MeshCollisionError(f"cannot prepare the collision worker: {exc}") from exc
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=stdout,
                    stderr=stderr,
                    cwd=workspace,
                    env=_worker_env(workspace),
                    start_new_session=os.name == "posix",
                )
            except OSError as exc:
                raise MeshCollisionError(f"cannot start the collision worker: {exc}") from exc
            timed_out = _communicate(process, payload)
        stderr_text = _tail(stderr_path)
        if timed_out:
            raise MeshCollisionError(
                f"collision check did not finish within {_WORKER_DEADLINE_SECONDS:g}s; "
                "the worker was killed"
            )
        data = _read_bounded(stdout_path, result_limit)
        if data is None:
            raise MeshCollisionError(
                "collision worker wrote an oversized result" + (f": {stderr_text}" if stderr_text else "")
            )
        if not data:
            raise MeshCollisionError(
                f"collision worker exited with code {process.returncode} and no result"
                + (f": {stderr_text}" if stderr_text else "")
            )
        if process.returncode != 0:
            raise MeshCollisionError(
                f"collision worker exited with code {process.returncode} after reporting a verdict"
            )
        return data
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def _worker_env(workspace: Path) -> dict[str, str]:
    """Pass no user secrets or ambient paths into the worker."""
    env = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR")
        if os.environ.get(key)
    }
    env["HOME"] = str(workspace)
    env["TMPDIR"] = str(workspace)
    if os.name == "nt":  # pragma: no cover - Windows uses TEMP/TMP
        env["TEMP"] = str(workspace)
        env["TMP"] = str(workspace)
    return env


def _communicate(process: subprocess.Popen[bytes], payload: bytes) -> bool:
    """Feed the request and wait, killing the worker at the hard deadline."""
    try:
        process.communicate(payload, timeout=_WORKER_DEADLINE_SECONDS)
    except subprocess.TimeoutExpired:
        _terminate(process)
        return True
    return False


def _terminate(process: subprocess.Popen[bytes]) -> None:
    """Kill the worker's process group, then reap it."""
    if process.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(process.pid), 9)
            else:  # pragma: no cover - Windows
                process.kill()
        except (OSError, ProcessLookupError, PermissionError):
            pass
    try:
        process.communicate(timeout=5)
    except (subprocess.TimeoutExpired, ValueError):  # pragma: no cover - reaped defensively
        try:
            process.kill()
        finally:
            process.wait(timeout=5)


def _read_bounded(path: Path, limit: int) -> bytes | None:
    try:
        with path.open("rb") as handle:
            data = handle.read(limit + 1)
    except OSError:
        return b""
    return None if len(data) > limit else data


def _tail(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_STDERR_BYTES)
    except OSError:
        return ""
    text = "".join(
        character if character.isprintable() or character in "\n\t" else " "
        for character in data.decode("utf-8", errors="replace")
    )
    return " ".join(text.split())


def _decode(data: bytes) -> object:
    from .assembly_collision_ipc import loads_bounded

    return loads_bounded(data, limit=MAX_RESULT_BYTES)


def _boxes_overlap(first: tuple[Vec3, Vec3], second: tuple[Vec3, Vec3]) -> bool:
    """True when the boxes share positive volume on every axis."""
    return all(
        min(first[1][axis], second[1][axis]) - max(first[0][axis], second[0][axis]) > 0.0
        for axis in range(3)
    )

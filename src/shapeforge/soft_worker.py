"""Run a cloth simulation in its own Blender process, never in the daemon.

A long bake inside the shared daemon would block health checks and leave
Blender busy if the caller gave up. This module starts one short-lived
``blender -b`` process in a private directory, gives it a hard deadline, kills
its whole process group on timeout, and accepts output only from a clean exit.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .soft_body import MAX_FRAMES, MAX_SIM_VERTICES, MAX_SUBSTEPS, Physics, SoftError

#: One simulation may not run longer than this, whatever the caller asks.
DEADLINE_SECONDS = 240.0
#: The reply is bounded: frames x vertices x 3 floats can be large but not unbounded.
MAX_REPLY_BYTES = 64 * 1024 * 1024


def _driver() -> str:
    return """
import json, sys
sys.path.insert(0, %(root)r)
from shapeforge.blender.soft_sim import simulate
payload = json.load(open(%(payload)r, encoding='utf-8'))
result = simulate(payload)
json.dump(result, open(%(output)r, 'w', encoding='utf-8'))
"""


def _terminate(process: subprocess.Popen[bytes]) -> None:
    """Kill the whole process group: Blender spawns helpers of its own."""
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


def _env(workspace: Path) -> dict[str, str]:
    """No ambient secrets or user paths reach the worker."""
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR")
           if os.environ.get(key)}
    env["HOME"] = str(workspace)
    env["TMPDIR"] = str(workspace)
    return env


def _keys(data: Mapping[str, Any], label: str, allowed: set[str]) -> None:
    unexpected = set(data) - allowed
    if unexpected:
        raise SoftError(f"{label} has unsupported field(s): {', '.join(sorted(unexpected))}")


def _number(value: object, label: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SoftError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise SoftError(f"{label} must be a finite number in [{minimum:g}, {maximum:g}]")
    return number


def _vec3(value: object, label: str) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise SoftError(f"{label} must be three coordinates")
    for axis, coordinate in enumerate(value):
        _number(coordinate, f"{label}[{axis}]", minimum=-4.0, maximum=4.0)


def validate_request(params: Mapping[str, Any]) -> None:
    """Bound a simulation request before Blender allocates a cloth modifier."""
    _keys(params, "simulate_soft", {"spec", "colliders", "friction"})
    if "friction" in params:
        _number(params["friction"], "friction", minimum=0, maximum=100)
    spec = params.get("spec")
    if not isinstance(spec, dict):
        raise SoftError("spec must be an object")
    # Physics travels nested, exactly as ``SoftSpec`` serialises it, so the
    # daemon and the planner share one wire shape.
    required = {"kind", "bounds_m", "thickness_m", "cells", "physics", "attachments"}
    missing = required - set(spec)
    if missing:
        raise SoftError(f"spec is missing {', '.join(sorted(missing))}")
    if spec["kind"] not in ("drape", "cushion"):
        raise SoftError("spec.kind must be drape or cushion")
    bounds = spec["bounds_m"]
    if not isinstance(bounds, list) or len(bounds) != 3:
        raise SoftError("spec.bounds_m must have three lengths")
    for index, length in enumerate(bounds):
        _number(length, f"spec.bounds_m[{index}]", minimum=1e-4, maximum=4.0)
    cells = spec["cells"]
    if not isinstance(cells, list) or len(cells) != 3 or any(
            isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 400 for c in cells):
        raise SoftError("spec.cells must be three integers in [1, 400]")
    # The vertex ceiling is checked from the lattice itself, not trusted from the caller.
    x, y, _ = cells
    if spec["kind"] == "drape":
        expected = (x + 1) * (y + 1)
    else:
        z = cells[2]
        expected = 2 * (x + 1) * (y + 1) + 2 * (x + 1) * (z + 1) + 2 * (y + 1) * (z + 1)
    if expected > MAX_SIM_VERTICES:
        raise SoftError(f"simulation lattice needs {expected} vertices; limit is {MAX_SIM_VERTICES}")
    _number(spec["thickness_m"], "spec.thickness_m", minimum=1e-4, maximum=.1)
    physics = spec["physics"]
    if not isinstance(physics, dict):
        raise SoftError("spec.physics must be an object")
    _keys(physics, "spec.physics", {"mass_kg_m2", "tension", "bending", "friction", "damping",
                                    "pressure", "substeps", "frames", "gravity_m_s2"})
    limits = {"mass_kg_m2": (1e-4, 100), "tension": (1e-3, 1e5), "bending": (0, 1e4),
              "friction": (0, 100), "damping": (0, 100), "pressure": (-1e4, 1e4),
              "gravity_m_s2": (0, 30)}
    for key, (low, high) in limits.items():
        _number(physics[key], f"spec.physics.{key}", minimum=low, maximum=high)
    substeps, frames = physics["substeps"], physics["frames"]
    if isinstance(substeps, bool) or not isinstance(substeps, int) or not 1 <= substeps <= MAX_SUBSTEPS:
        raise SoftError(f"spec.physics.substeps must be an integer in [1, {MAX_SUBSTEPS}]")
    if isinstance(frames, bool) or not isinstance(frames, int) or not 1 <= frames <= MAX_FRAMES:
        raise SoftError(f"spec.physics.frames must be an integer in [1, {MAX_FRAMES}]")
    # Reuse the real model so the daemon and the planner cannot drift apart.
    Physics.model_validate(physics)
    colliders = params.get("colliders", [])
    if not isinstance(colliders, list) or len(colliders) > 8:
        raise SoftError("colliders must be a list of at most 8 meshes")
    for index, collider in enumerate(colliders):
        if not isinstance(collider, dict):
            raise SoftError(f"colliders[{index}] must be an object")
        _keys(collider, f"colliders[{index}]", {"part", "vertices_m", "faces", "thickness_m"})
        if "thickness_m" in collider:
            _number(collider["thickness_m"], f"colliders[{index}].thickness_m",
                    minimum=1e-4, maximum=.1)
        vertices = collider.get("vertices_m")
        faces = collider.get("faces")
        if not isinstance(vertices, list) or not 4 <= len(vertices) <= 20000:
            raise SoftError(f"colliders[{index}].vertices_m must hold 4 to 20000 points")
        for row, point in enumerate(vertices):
            _vec3(point, f"colliders[{index}].vertices_m[{row}]")
        if not isinstance(faces, list) or not 4 <= len(faces) <= 40000:
            raise SoftError(f"colliders[{index}].faces must hold 4 to 40000 triangles")
        for row, face in enumerate(faces):
            if (not isinstance(face, list) or len(face) != 3
                    or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(vertices)
                           for i in face)):
                raise SoftError(f"colliders[{index}].faces[{row}] must reference existing vertices")


def simulate_isolated(blender: str, payload: Mapping[str, Any], *,
                      deadline: float | None = None) -> dict[str, Any]:
    """Run one simulation out of process and return verified frames.

    A timeout, a crash or an oversized reply raises: a partial bake must never
    reach the snapshot or the cache as if it were a completed run.
    """
    if not blender:
        raise SoftError("no Blender executable was configured for the simulation")
    budget = DEADLINE_SECONDS if deadline is None else deadline
    if not 0 < budget <= DEADLINE_SECONDS:
        raise SoftError(f"deadline must be in (0, {DEADLINE_SECONDS:g}] seconds")
    validate_request(payload)
    requested = payload.get("spec", {})
    frames = requested.get("physics", {}).get("frames") if isinstance(requested, Mapping) else None
    if isinstance(frames, int) and frames > MAX_FRAMES:
        raise SoftError(f"requested {frames} frames; the limit is {MAX_FRAMES}")

    workspace = Path(tempfile.mkdtemp(prefix="shapeforge-soft-"))
    try:
        request_path = workspace / "request.json"
        output_path = workspace / "frames.json"
        driver_path = workspace / "driver.py"
        request_path.write_text(json.dumps(dict(payload)), encoding="utf-8")
        root = str(Path(__file__).resolve().parents[1])
        driver_path.write_text(
            _driver() % {"root": root, "payload": str(request_path), "output": str(output_path)},
            encoding="utf-8",
        )
        command = [blender, "-b", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(driver_path)]
        stderr_path = workspace / "stderr.log"
        timed_out = False
        with stderr_path.open("wb") as stderr:
            try:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                           stderr=stderr, cwd=workspace, env=_env(workspace),
                                           start_new_session=os.name == "posix")
            except OSError as exc:
                raise SoftError(f"cannot start the Blender simulation: {exc}") from exc
            try:
                process.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate(process)
        if timed_out:
            raise SoftError(f"simulation did not finish within {budget:g} s; the worker was killed")
        if process.returncode != 0:
            tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-800:]
            raise SoftError(f"Blender simulation exited with {process.returncode}: {tail}")
        if not output_path.exists():
            raise SoftError("Blender simulation produced no frames")
        if output_path.stat().st_size > MAX_REPLY_BYTES:
            raise SoftError("Blender simulation produced an oversized result")
        try:
            reply = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SoftError(f"Blender simulation produced invalid JSON: {exc}") from exc
        if not isinstance(reply, dict) or "frames" not in reply:
            raise SoftError("Blender simulation produced an unexpected payload")
        return reply
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

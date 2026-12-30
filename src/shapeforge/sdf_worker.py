"""Isolated field evaluation: a memory-limited subprocess, never inline in Blender."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .sdf_field import Domain, Node

#: A field may not ask for more than this regardless of the caller's request.
MAX_FIELD_BYTES = 512 * 1024 * 1024
#: Wall-clock budget for one evaluation.
MAX_SECONDS = 120


def worker_script() -> str:
    return f"""
import json, sys
limit, body = {MAX_FIELD_BYTES}, {MAX_SECONDS}
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
except (ImportError, ValueError):
    pass
from shapeforge.sdf_field import Domain, Node, extract, touches_domain, validate_surface
request = json.load(sys.stdin)
try:
    domain = Domain(low=tuple(request["low"]), high=tuple(request["high"]),
                    cell_m=request["cell_m"], iso=request.get("iso", 0.0))
    field = Node.model_validate(request["tree"]).compile()
    if clipped := touches_domain(domain, field):
        raise ValueError(clipped)
    mesh = extract(domain, field, max_bytes=request["max_bytes"])
    report = validate_surface(mesh)
    report["sampling"] = mesh.report
    sys.stdout.write(json.dumps({{"ok": True, "vertices": mesh.vertices, "faces": mesh.faces,
                                 "report": report}}))
except BaseException as exc:
    sys.stdout.write(json.dumps({{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}))
"""


def evaluate(tree: Node, domain: Domain, *, max_bytes: int, timeout: float | None = None) -> dict[str, Any]:
    """Run one extraction out of process.

    A crash, a memory refusal or a timeout returns a diagnostic instead of
    taking the caller with it: the caller's Blender session and cache stay
    usable, and no half-written result is treated as success.
    """
    if max_bytes > MAX_FIELD_BYTES:
        raise ValueError(f"max_bytes {max_bytes} exceeds the {MAX_FIELD_BYTES} byte field limit")
    budget = MAX_SECONDS if timeout is None else timeout
    if not 0 < budget <= MAX_SECONDS:
        raise ValueError(f"timeout must be in (0, {MAX_SECONDS}] seconds")
    request = {"tree": tree.model_dump(mode="json"), "low": list(domain.low), "high": list(domain.high),
               "cell_m": domain.cell_m, "iso": domain.iso, "max_bytes": max_bytes}
    source = Path(__file__).resolve().parents[1]
    try:
        completed = subprocess.run(
            [sys.executable, "-c", worker_script()], input=json.dumps(request), capture_output=True,
            text=True, timeout=budget, cwd=str(source),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"field evaluation exceeded {budget:g} s"}
    if completed.returncode != 0:
        return {"ok": False, "error": f"field worker exited with {completed.returncode}"}
    try:
        reply = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": "field worker produced no JSON"}
    if not isinstance(reply, dict) or "ok" not in reply:
        return {"ok": False, "error": "field worker produced an unexpected payload"}
    return reply

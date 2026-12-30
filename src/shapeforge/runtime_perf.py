"""F32: Runtime performance, separated resource queues, memory accounting, context compaction & resilience.

Provides:
- Separated bounded priority queues for ``LLM_VLM``, ``CPU``, ``NATIVE_GEOMETRY``,
  ``BLENDER`` and ``OPTIONAL_MODEL`` with backpressure, memory headroom reservation,
  critical-path DAG prioritization, and a single exclusive llama.cpp slot by default.
- Separated memory accounting (main process, live workers by PID/role, temporary
  buffers, unpacked textures, and macOS Apple Silicon Metal metrics via IOAccelerator).
  Asynchronous component high-water marks are explicitly marked non-additive and never
  summed; single-process RSS is never reported as system-wide usage.
- Role-separated LLM reply token limits (planner, operation, material, critic) and
  compact artifact-referenced context stripping dense geometry arrays and deduplicating
  reused designs.
- Heavy-mesh acceleration: vectorized NumPy batch AABB transforms, O(N log N) 3D
  sweep-and-prune spatial index, 3D uniform spatial hash grid, lazy ``DenseMeshStore``
  handles, and dense-data sanitization for ``ExecutionContext``, logs and IPC messages.
- Sequential memory-pressure eviction controller unloading unneeded models before
  baking or simulation when unified memory headroom is tight.
- Hardware profile calibration & honest F03 target comparison structures.
"""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import itertools
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from .assembly_passes import Executor, Pass
from .llm_clients import LOCAL_LLAMA_REPLY_TOKENS, LOCAL_LLAMA_THINK_BUDGET_TOKENS

T = TypeVar("T")

# ─── Role-separated LLM response token limits ───────────────────────────────


class LLMCallRole(StrEnum):
    """Logical LLM/VLM call role with an independent output token cap."""

    PLANNER = "planner"
    OPERATION = "operation"
    MATERIAL = "material"
    CRITIC = "critic"


#: Base JSON reply ceilings (without thinking tokens) per role.
#: Narrowed strictly below LOCAL_LLAMA_REPLY_TOKENS so a small color or critic
#: verdict cannot burn 15,000 tokens in a runaway loop.
ROLE_REPLY_TOKEN_LIMITS: dict[LLMCallRole, int] = {
    LLMCallRole.PLANNER: 2048,
    LLMCallRole.OPERATION: 4096,
    LLMCallRole.MATERIAL: 1024,
    LLMCallRole.CRITIC: 2048,
}

#: Extra headroom when ``enable_thinking=True`` so reasoning budget never clips JSON.
ROLE_THINKING_HEADROOM: dict[LLMCallRole, int] = {
    LLMCallRole.PLANNER: LOCAL_LLAMA_THINK_BUDGET_TOKENS,
    LLMCallRole.OPERATION: LOCAL_LLAMA_THINK_BUDGET_TOKENS * 2,
    LLMCallRole.MATERIAL: LOCAL_LLAMA_THINK_BUDGET_TOKENS,
    LLMCallRole.CRITIC: LOCAL_LLAMA_THINK_BUDGET_TOKENS,
}


def resolve_role_max_tokens(
    role: LLMCallRole | str,
    *,
    thinking: bool | None = None,
    ceiling: int = LOCAL_LLAMA_REPLY_TOKENS,
) -> int:
    """Return bounded ``max_tokens`` for ``role``, never exceeding ``ceiling``."""
    resolved = role if isinstance(role, LLMCallRole) else LLMCallRole(str(role).strip().lower())
    base = ROLE_REPLY_TOKEN_LIMITS[resolved]
    # Unknown/None thinking may inherit server thinking=True, so keep headroom unless explicitly False.
    extra = 0 if thinking is False else ROLE_THINKING_HEADROOM[resolved]
    return max(128, min(int(ceiling), base + extra))


def infer_llm_role(call_name: str) -> LLMCallRole:
    """Infer the token-limit role from an internal assembly call label."""
    low = (call_name or "").strip().lower()
    if any(tok in low for tok in ("material", "surface", "a3 ")):
        return LLMCallRole.MATERIAL
    if any(
        tok in low
        for tok in (
            "critic", "check_", "review", "reading", "verdict",
            "blind", "reconcil", "expectation", "f27", "layout intent",
        )
    ):
        return LLMCallRole.CRITIC
    if any(tok in low for tok in ("a2 ", "geometry", "detail", "operation", "recipe", "part ")):
        return LLMCallRole.OPERATION
    return LLMCallRole.PLANNER


# ─── Context compaction & artifact references ───────────────────────────────

_DENSE_ARRAY_KEYS = frozenset({
    "vertices_m",
    "vertices",
    "faces",
    "normals",
    "uvs",
    "bake_uvs",
    "profile_uvs",
    "tangents",
    "surface_groups",
    "pixels",
    "frames",
    "preview_png",
    "image_bytes",
})


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Compact content-addressed handle replacing dense data in contexts/logs/prompts."""

    ref_id: str
    kind: str
    sha256: str
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "$ref": self.ref_id,
            "kind": self.kind,
            "sha256": self.sha256,
            "summary": dict(self.summary),
        }


@dataclass(frozen=True, slots=True)
class ContextCompactionStats:
    raw_bytes: int
    compact_bytes: int
    saved_bytes: int
    stripped_arrays: int
    reused_designs: int
    compacted_recipes: int

    @property
    def compression_ratio(self) -> float:
        return round(self.compact_bytes / self.raw_bytes, 4) if self.raw_bytes > 0 else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_bytes": self.raw_bytes,
            "compact_bytes": self.compact_bytes,
            "saved_bytes": self.saved_bytes,
            "compression_ratio": self.compression_ratio,
            "stripped_arrays": self.stripped_arrays,
            "reused_designs": self.reused_designs,
            "compacted_recipes": self.compacted_recipes,
        }


def _digest_obj(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _summarize_dense_array(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        digest = hashlib.sha256(value.tobytes()).hexdigest()[:16]
        return {
            "$ref": f"dense:{key}:{digest}",
            "kind": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "bytes": int(value.nbytes),
            "sha256_prefix": digest,
        }
    if isinstance(value, (list, tuple)):
        n = len(value)
        digest = _digest_obj([key, n, value[:2] if n else [], value[-1:] if n else []])[:16]
        return {
            "$ref": f"dense:{key}:{digest}",
            "kind": "sequence",
            "length": n,
            "sha256_prefix": digest,
        }
    if isinstance(value, (bytes, bytearray)):
        digest = hashlib.sha256(bytes(value)).hexdigest()[:16]
        return {
            "$ref": f"dense:{key}:{digest}",
            "kind": "bytes",
            "bytes": len(value),
            "sha256_prefix": digest,
        }
    if isinstance(value, str):
        digest = hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]
        return {
            "$ref": f"dense:{key}:{digest}",
            "kind": "string_blob",
            "chars": len(value),
            "sha256_prefix": digest,
        }
    return {"$ref": f"dense:{key}", "kind": type(value).__name__}


def sanitize_for_context_or_log(
    value: Any,
    *,
    max_list_items: int = 48,
    max_str_chars: int = 2048,
) -> Any:
    """Return a payload free of dense mesh/pixel arrays for ExecutionContext/logs/IPC.

    Uses copy-on-write so clean dicts/lists are returned without redundant allocation.
    """
    if isinstance(value, np.ndarray):
        return _summarize_dense_array("array", value)
    if isinstance(value, (bytes, bytearray)):
        return _summarize_dense_array("bytes", value)
    if isinstance(value, str):
        if len(value) > max_str_chars:
            return value[:max_str_chars] + f"... [truncated {len(value) - max_str_chars} chars]"
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] | None = None if type(value) is dict else {}
        for idx, (k, v) in enumerate(value.items()):
            ks = k if isinstance(k, str) else str(k)
            if ks in _DENSE_ARRAY_KEYS and (
                isinstance(v, np.ndarray)
                or (isinstance(v, (list, tuple)) and len(v) > 8)
                or (isinstance(v, (str, bytes, bytearray)) and len(v) > 256)
            ):
                new_v: Any = _summarize_dense_array(ks, v)
                changed = True
            else:
                new_v = sanitize_for_context_or_log(
                    v, max_list_items=max_list_items, max_str_chars=max_str_chars,
                )
                changed = (new_v is not v) or (ks is not k)
            if out is None and changed:
                out = {str(pk): pv for pk, pv in itertools.islice(value.items(), idx)}
            if out is not None:
                out[ks] = new_v
        return value if out is None else out
    if isinstance(value, (list, tuple)):
        if len(value) > max_list_items and value and isinstance(value[0], (int, float, list, tuple)):
            return _summarize_dense_array("list", value)
        out_list: list[Any] | None = None if type(value) is list else []
        for idx, item in enumerate(value):
            new_item = sanitize_for_context_or_log(
                item, max_list_items=max_list_items, max_str_chars=max_str_chars,
            )
            if out_list is None and new_item is not item:
                out_list = list(value[:idx])
            if out_list is not None:
                out_list.append(new_item)
        return value if out_list is None else out_list
    return value


def compact_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Strip null/default-empty keys and round verbose floats in a recipe without losing metric precision."""
    out: dict[str, Any] = {}
    for k, v in recipe.items():
        if v is None or v == [] or v == {}:
            continue
        if isinstance(v, float):
            out[k] = round(v, 6)
        elif isinstance(v, Mapping):
            sub = compact_recipe(v)
            if sub:
                out[k] = sub
        elif isinstance(v, list):
            out[k] = [
                round(x, 6) if isinstance(x, float)
                else (compact_recipe(x) if isinstance(x, Mapping) else x)
                for x in v
            ]
        else:
            out[k] = v
    return out


def compact_llm_context(
    request: Mapping[str, Any],
    *,
    design_registry: dict[str, str] | None = None,
    dense_threshold: int = 16,
) -> tuple[dict[str, Any], ContextCompactionStats]:
    """Compact an LLM request via artifact refs, compact recipes, and design reuse references.

    ``design_registry`` maps ``design_id -> sha256`` across calls in a run; when an
    unchanged design specification recurs, it is referenced by ``design_ref`` instead
    of re-sending its full definition.
    """
    raw_bytes = len(json.dumps(request, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8"))
    counters = {"stripped": 0, "reused": 0, "recipes": 0}

    def _walk(obj: Any, parent_key: str = "") -> Any:
        if isinstance(obj, np.ndarray):
            counters["stripped"] += 1
            return _summarize_dense_array(parent_key or "array", obj)
        if isinstance(obj, Mapping):
            if parent_key in ("recipe", "operations", "base") and "op" in obj:
                counters["recipes"] += 1
                return compact_recipe(obj)
            # Design deduplication when registry is provided.
            if (
                design_registry is not None
                and isinstance(obj.get("id"), str)
                and "size_m" in obj
                and parent_key in ("designs", "parts", "design")
            ):
                did = str(obj["id"])
                sig = _digest_obj(obj)
                if design_registry.get(did) == sig:
                    counters["reused"] += 1
                    return {"$ref": f"design:{did}", "id": did, "sha256": sig[:16], "reused": True}
                design_registry[did] = sig
            res: dict[str, Any] = {}
            for k, v in obj.items():
                ks = str(k)
                if ks in _DENSE_ARRAY_KEYS and (
                    isinstance(v, np.ndarray)
                    or (isinstance(v, (list, tuple)) and len(v) > dense_threshold)
                ):
                    counters["stripped"] += 1
                    res[ks] = _summarize_dense_array(ks, v)
                else:
                    res[ks] = _walk(v, ks)
            return res
        if isinstance(obj, (list, tuple)):
            return [_walk(item, parent_key) for item in obj]
        return obj

    compacted = _walk(request)
    if not isinstance(compacted, dict):
        compacted = dict(request)
    compact_bytes = len(
        json.dumps(compacted, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    )
    stats = ContextCompactionStats(
        raw_bytes=raw_bytes,
        compact_bytes=compact_bytes,
        saved_bytes=max(0, raw_bytes - compact_bytes),
        stripped_arrays=counters["stripped"],
        reused_designs=counters["reused"],
        compacted_recipes=counters["recipes"],
    )
    return compacted, stats


def assert_no_dense_mesh_in_llm_payload(
    request: Mapping[str, Any], *, max_inline_vertices: int = 128,
) -> None:
    """Fail fast if a caller tries to send dense geometry arrays directly to an LLM/VLM."""
    def _scan(obj: Any, path: str) -> None:
        if isinstance(obj, np.ndarray) and obj.size > max_inline_vertices * 3:
            raise ValueError(
                f"refusing to send dense ndarray ({obj.shape}) at {path!r} to LLM/VLM; "
                "pass an ArtifactRef or MeshHandle instead"
            )
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                ks = str(k)
                sub = f"{path}.{ks}" if path else ks
                if ks in ("vertices_m", "vertices", "normals", "uvs", "tangents") and isinstance(v, (list, tuple)):
                    if len(v) > max_inline_vertices:
                        raise ValueError(
                            f"refusing to send dense mesh array {sub!r} ({len(v)} items > {max_inline_vertices}) "
                            "to LLM/VLM; pass compact summary or ArtifactRef instead"
                        )
                elif ks == "faces" and isinstance(v, (list, tuple)) and len(v) > max_inline_vertices * 2:
                    raise ValueError(
                        f"refusing to send dense face array {sub!r} ({len(v)} items) to LLM/VLM"
                    )
                else:
                    _scan(v, sub)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                if isinstance(item, (Mapping, list, tuple, np.ndarray)):
                    _scan(item, f"{path}[{idx}]")

    _scan(request, "")


# ─── Separated Memory Accounting (Main / Workers / Buffers / Textures / Metal) ─


@dataclass(frozen=True, slots=True)
class ProcessMemorySnapshot:
    pid: int
    role: str
    rss_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {"pid": self.pid, "role": self.role, "rss_bytes": self.rss_bytes}


@dataclass(frozen=True, slots=True)
class MetalMemorySnapshot:
    available: bool
    device_name: str | None = None
    alloc_system_bytes: int | None = None
    in_use_system_bytes: int | None = None
    driver_in_use_bytes: int | None = None
    device_utilization_pct: int | None = None
    renderer_utilization_pct: int | None = None
    tiler_utilization_pct: int | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "device_name": self.device_name,
            "alloc_system_bytes": self.alloc_system_bytes,
            "in_use_system_bytes": self.in_use_system_bytes,
            "driver_in_use_bytes": self.driver_in_use_bytes,
            "device_utilization_pct": self.device_utilization_pct,
            "renderer_utilization_pct": self.renderer_utilization_pct,
            "tiler_utilization_pct": self.tiler_utilization_pct,
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class HostMemorySnapshot:
    total_bytes: int | None
    available_estimate_bytes: int | None
    platform_name: str
    cpu_brand: str | None = None
    logical_cpus: int = 1
    unified_memory: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "available_estimate_bytes": self.available_estimate_bytes,
            "platform": self.platform_name,
            "cpu_brand": self.cpu_brand,
            "logical_cpus": self.logical_cpus,
            "unified_memory": self.unified_memory,
        }


@dataclass(frozen=True, slots=True)
class MemorySample:
    """One synchronous instant-in-time memory snapshot across all tracked components."""

    timestamp_s: float
    phase: str
    main_rss_bytes: int
    workers: tuple[ProcessMemorySnapshot, ...]
    temp_buffer_bytes: int
    texture_bytes: int
    metal: MetalMemorySnapshot

    @property
    def workers_rss_bytes(self) -> int:
        return sum(w.rss_bytes for w in self.workers)

    @property
    def synchronous_process_tree_rss_bytes(self) -> int:
        """Main + live child workers measured at the SAME instant."""
        return self.main_rss_bytes + self.workers_rss_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": round(self.timestamp_s, 6),
            "phase": self.phase,
            "scope": "synchronous_snapshot",
            "main_rss_bytes": self.main_rss_bytes,
            "workers": [w.to_dict() for w in self.workers],
            "workers_rss_bytes": self.workers_rss_bytes,
            "synchronous_process_tree_rss_bytes": self.synchronous_process_tree_rss_bytes,
            "temp_buffer_bytes": self.temp_buffer_bytes,
            "texture_bytes": self.texture_bytes,
            "metal": self.metal.to_dict(),
        }


def _ru_maxrss_bytes(who: int) -> int | None:
    try:
        raw = int(resource.getrusage(who).ru_maxrss)
    except OSError:
        return None
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    return raw if sys.platform == "darwin" else raw * 1024


def probe_process_rss_bytes(pids: Sequence[int]) -> dict[int, int]:
    """Read live resident set size (bytes) for ``pids`` in one bounded ``ps`` call."""
    clean_pids = sorted({int(p) for p in pids if isinstance(p, int) and p > 0})
    if not clean_pids:
        return {}
    if sys.platform.startswith("linux"):
        out: dict[int, int] = {}
        for pid in clean_pids:
            try:
                status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore")
                for line in status.splitlines():
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            out[pid] = int(parts[1]) * 1024
                        break
            except OSError:
                continue
        return out
    try:
        proc = subprocess.run(
            ["ps", "-o", "pid=,rss=", "-p", ",".join(str(p) for p in clean_pids)],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    result: dict[int, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                result[int(parts[0])] = int(parts[1]) * 1024
            except ValueError:
                continue
    return result


_IOACCEL_STAT_RE = re.compile(r'"([^"]+)"\s*=\s*(-?\d+)')
_IOACCEL_MODEL_RE = re.compile(r'"model"\s*=\s*"([^"]+)"')


def parse_ioreg_metal_output(text: str) -> MetalMemorySnapshot:
    """Parse ``ioreg -r -c IOAccelerator -d 1`` output into structured Metal stats."""
    if not text or "PerformanceStatistics" not in text:
        return MetalMemorySnapshot(available=False, note="IOAccelerator PerformanceStatistics not present")
    model_match = _IOACCEL_MODEL_RE.search(text)
    device_name = model_match.group(1) if model_match else None
    perf_block = ""
    for line in text.splitlines():
        if '"PerformanceStatistics"' in line:
            perf_block = line
            break
    if not perf_block:
        return MetalMemorySnapshot(available=False, device_name=device_name, note="PerformanceStatistics empty")
    stats: dict[str, int] = {}
    for match in _IOACCEL_STAT_RE.finditer(perf_block):
        stats[match.group(1)] = int(match.group(2))
    return MetalMemorySnapshot(
        available=True,
        device_name=device_name,
        alloc_system_bytes=stats.get("Alloc system memory"),
        in_use_system_bytes=stats.get("In use system memory"),
        driver_in_use_bytes=stats.get("In use system memory (driver)"),
        device_utilization_pct=stats.get("Device Utilization %"),
        renderer_utilization_pct=stats.get("Renderer Utilization %"),
        tiler_utilization_pct=stats.get("Tiler Utilization %"),
        note="system-wide Metal IOAccelerator counters (shared unified memory; not attributable to one PID alone)",
    )


def probe_metal_memory() -> MetalMemorySnapshot:
    """Query live Apple Silicon Metal memory/utilization counters without root privileges."""
    if sys.platform != "darwin":
        return MetalMemorySnapshot(available=False, note=f"Metal counters unsupported on {sys.platform}")
    try:
        proc = subprocess.run(
            ["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return MetalMemorySnapshot(available=False, note=f"ioreg probe unavailable: {type(exc).__name__}")
    if proc.returncode != 0:
        return MetalMemorySnapshot(available=False, note=f"ioreg exited with {proc.returncode}")
    return parse_ioreg_metal_output(proc.stdout)


def probe_host_memory() -> HostMemorySnapshot:
    """Inspect host RAM total and current available estimate."""
    logical = os.cpu_count() or 1
    plat = platform.platform()
    if sys.platform == "darwin":
        total: int | None = None
        brand: str | None = None
        avail: int | None = None
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2.0)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                total = int(r.stdout.strip())
            r2 = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2.0,
            )
            if r2.returncode == 0 and r2.stdout.strip():
                brand = r2.stdout.strip()
            r3 = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2.0)
            if r3.returncode == 0:
                page_size = 16384
                m = re.search(r"page size of (\d+) bytes", r3.stdout)
                if m:
                    page_size = int(m.group(1))
                pages: dict[str, int] = {}
                for line in r3.stdout.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        digits = v.strip().rstrip(".")
                        if digits.isdigit():
                            pages[k.strip()] = int(digits)
                reclaimable = (
                    pages.get("Pages free", 0)
                    + pages.get("Pages inactive", 0)
                    + pages.get("Pages speculative", 0)
                    + pages.get("Pages purgeable", 0)
                )
                avail = reclaimable * page_size
        except (OSError, subprocess.SubprocessError):
            pass
        unified = bool(brand and "Apple" in brand) or platform.machine() == "arm64"
        return HostMemorySnapshot(
            total_bytes=total,
            available_estimate_bytes=avail,
            platform_name=plat,
            cpu_brand=brand,
            logical_cpus=logical,
            unified_memory=unified,
        )
    # Linux fallback via /proc/meminfo
    total = None
    avail = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    return HostMemorySnapshot(
        total_bytes=total,
        available_estimate_bytes=avail,
        platform_name=plat,
        cpu_brand=platform.processor() or None,
        logical_cpus=logical,
        unified_memory=False,
    )


def unpacked_texture_bytes(
    width: int, height: int, *, channels: int = 4, bytes_per_channel: int = 1, maps: int = 1,
) -> int:
    """Compute unpacked RGBA/channel texture RAM bytes (distinct from compressed PNG/GLB size)."""
    if min(width, height, channels, bytes_per_channel, maps) < 1:
        raise ValueError("texture dimensions and channel parameters must be >= 1")
    return int(width) * int(height) * int(channels) * int(bytes_per_channel) * int(maps)


class MemoryTracker:
    """Track main process, live workers, temp buffers, textures, and Metal separately.

    Guarantees:
    - Never sums asynchronous maxima across components.
    - Reports synchronous peaks from instantaneous concurrent snapshots separately from
      non-additive per-component high-water marks.
    - Never reports single-process RSS as whole-system memory consumption.
    """

    def __init__(self, *, main_pid: int | None = None, probe_metal: bool = True) -> None:
        self.main_pid = main_pid or os.getpid()
        self._probe_metal = probe_metal
        self._workers: dict[int, str] = {}
        self._temp_buffers: dict[str, int] = {}
        self._textures: dict[str, int] = {}
        self._temp_peak = 0
        self._texture_peak = 0
        self._samples: list[MemorySample] = []
        self._started = time.monotonic()

    def register_worker(self, pid: int, role: str) -> None:
        if pid > 0 and pid != self.main_pid:
            self._workers[int(pid)] = str(role)

    def unregister_worker(self, pid: int) -> None:
        self._workers.pop(int(pid), None)

    def allocate_temp_buffer(self, name: str, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError("temp buffer size cannot be negative")
        self._temp_buffers[name] = int(nbytes)
        cur = sum(self._temp_buffers.values())
        if cur > self._temp_peak:
            self._temp_peak = cur

    def release_temp_buffer(self, name: str) -> None:
        self._temp_buffers.pop(name, None)

    @contextmanager
    def track_temp_buffer(self, name: str, nbytes: int) -> Iterator[None]:
        self.allocate_temp_buffer(name, nbytes)
        try:
            yield
        finally:
            self.release_temp_buffer(name)

    def allocate_texture(
        self, name: str, width: int, height: int, *, channels: int = 4, bytes_per_channel: int = 1, maps: int = 1,
    ) -> int:
        nbytes = unpacked_texture_bytes(
            width, height, channels=channels, bytes_per_channel=bytes_per_channel, maps=maps,
        )
        self._textures[name] = nbytes
        cur = sum(self._textures.values())
        if cur > self._texture_peak:
            self._texture_peak = cur
        return nbytes

    def release_texture(self, name: str) -> None:
        self._textures.pop(name, None)

    def sample(
        self,
        phase: str,
        *,
        rss_override: Mapping[int, int] | None = None,
        metal_override: MetalMemorySnapshot | None = None,
    ) -> MemorySample:
        """Capture one instantaneous snapshot of main RSS, live workers, buffers, textures and Metal."""
        pids = [self.main_pid, *self._workers.keys()]
        rss_map = dict(rss_override) if rss_override is not None else probe_process_rss_bytes(pids)
        main_rss = int(rss_map.get(self.main_pid, 0))
        worker_snaps: list[ProcessMemorySnapshot] = []
        for pid, role in sorted(self._workers.items()):
            rss = int(rss_map.get(pid, 0))
            if rss > 0 or rss_override is not None:
                worker_snaps.append(ProcessMemorySnapshot(pid=pid, role=role, rss_bytes=rss))
        metal = (
            metal_override
            if metal_override is not None
            else (probe_metal_memory() if self._probe_metal else MetalMemorySnapshot(available=False, note="disabled"))
        )
        snap = MemorySample(
            timestamp_s=time.monotonic() - self._started,
            phase=phase,
            main_rss_bytes=main_rss,
            workers=tuple(worker_snaps),
            temp_buffer_bytes=sum(self._temp_buffers.values()),
            texture_bytes=sum(self._textures.values()),
            metal=metal,
        )
        self._samples.append(snap)
        return snap

    @property
    def samples(self) -> tuple[MemorySample, ...]:
        return tuple(self._samples)

    def report(self) -> dict[str, Any]:
        """Build separated synchronous-peak vs non-additive high-water memory report."""
        if not self._samples:
            self.sample("report")
        sync_peak = max(self._samples, key=lambda s: s.synchronous_process_tree_rss_bytes)
        workers_peak_by_role: dict[str, int] = {}
        for s in self._samples:
            per_role_instant: dict[str, int] = {}
            for w in s.workers:
                per_role_instant[w.role] = per_role_instant.get(w.role, 0) + w.rss_bytes
            for role, total in per_role_instant.items():
                workers_peak_by_role[role] = max(workers_peak_by_role.get(role, 0), total)

        metal_in_use_vals = [
            s.metal.in_use_system_bytes
            for s in self._samples
            if s.metal.available and s.metal.in_use_system_bytes is not None
        ]
        metal_alloc_vals = [
            s.metal.alloc_system_bytes
            for s in self._samples
            if s.metal.available and s.metal.alloc_system_bytes is not None
        ]
        return {
            "accounting_policy": {
                "asynchronous_maxima_summed": False,
                "single_process_rss_equals_system_usage": False,
                "note": (
                    "Synchronous peak comes from one instant-in-time snapshot of main + live workers. "
                    "Per-component high-water marks occur at different instants and MUST NOT be summed. "
                    "Metal IOAccelerator counters are host-wide unified GPU counters, reported separately."
                ),
            },
            "host_memory": probe_host_memory().to_dict(),
            "synchronous_peak": sync_peak.to_dict(),
            "non_additive_high_water_marks": {
                "additive": False,
                "main_process_live_rss_peak_bytes": max(s.main_rss_bytes for s in self._samples),
                "main_process_ru_maxrss_bytes": _ru_maxrss_bytes(resource.RUSAGE_SELF),
                "largest_reaped_child_ru_maxrss_bytes": _ru_maxrss_bytes(resource.RUSAGE_CHILDREN),
                "workers_peak_rss_by_role_bytes": workers_peak_by_role,
                "temp_buffers_peak_bytes": max(self._temp_peak, max(s.temp_buffer_bytes for s in self._samples)),
                "unpacked_textures_peak_bytes": max(
                    self._texture_peak, max(s.texture_bytes for s in self._samples),
                ),
                "metal_system_in_use_peak_bytes": max(metal_in_use_vals) if metal_in_use_vals else None,
                "metal_system_alloc_peak_bytes": max(metal_alloc_vals) if metal_alloc_vals else None,
            },
            "timeline_sample_count": len(self._samples),
            "leaks_at_end": {
                "live_temp_buffers": dict(self._temp_buffers),
                "live_textures": dict(self._textures),
                "registered_workers": {str(pid): role for pid, role in self._workers.items()},
            },
        }


# ─── Memory Pressure Sequential Eviction Controller ─────────────────────────


@dataclass(slots=True)
class EvictionTarget:
    name: str
    priority: int  # Lower priority is evicted FIRST (e.g. optional_model=10, vlm=20, llm_slot=30, llm_server=40)
    estimated_bytes: int
    evict_fn: Callable[[], Awaitable[bool] | bool]
    evicted: bool = False


@dataclass(frozen=True, slots=True)
class EvictionEvent:
    component: str
    priority: int
    estimated_freed_bytes: int
    succeeded: bool
    phase: str
    reason: str
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "priority": self.priority,
            "estimated_freed_bytes": self.estimated_freed_bytes,
            "succeeded": self.succeeded,
            "phase": self.phase,
            "reason": self.reason,
            "detail": self.detail,
        }


class MemoryPressureManager:
    """Sequentially evict unneeded resident models before heavy phases (bake/simulation)."""

    DEFAULT_PRIORITIES: dict[str, int] = {
        "optional_model": 10,
        "vlm_projector": 20,
        "llm_slot_cache": 30,
        "llm_server": 40,
        "blender_unused_datablocks": 50,
    }

    def __init__(
        self,
        *,
        safety_headroom_bytes: int = 1024 * 1024 * 1024,  # 1 GiB default headroom on unified RAM
        available_bytes_provider: Callable[[], int | None] | None = None,
    ) -> None:
        self.safety_headroom_bytes = max(0, int(safety_headroom_bytes))
        self._available_provider = available_bytes_provider
        self._targets: dict[str, EvictionTarget] = {}
        self._history: list[EvictionEvent] = []

    def register(
        self,
        name: str,
        evict_fn: Callable[[], Awaitable[bool] | bool],
        *,
        estimated_bytes: int,
        priority: int | None = None,
    ) -> None:
        prio = self.DEFAULT_PRIORITIES.get(name, 35) if priority is None else int(priority)
        self._targets[name] = EvictionTarget(
            name=name, priority=prio, estimated_bytes=max(0, int(estimated_bytes)), evict_fn=evict_fn,
        )

    def mark_loaded(self, name: str) -> None:
        if name in self._targets:
            self._targets[name].evicted = False

    def _current_available(self) -> int | None:
        if self._available_provider is not None:
            return self._available_provider()
        return probe_host_memory().available_estimate_bytes

    async def ensure_headroom(
        self,
        required_bytes: int,
        *,
        phase: str,
        available_bytes: int | None = None,
        protect: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Sequentially evict unneeded models in priority order until headroom is met."""
        protected = set(protect)
        target_need = max(0, int(required_bytes)) + self.safety_headroom_bytes
        initial_avail = available_bytes if available_bytes is not None else self._current_available()
        events: list[EvictionEvent] = []
        est_avail = initial_avail
        if est_avail is None:
            return {
                "phase": phase,
                "required_bytes": required_bytes,
                "safety_headroom_bytes": self.safety_headroom_bytes,
                "available_before_bytes": None,
                "available_after_bytes": None,
                "evictions": [],
                "headroom_ok": True,
                "note": "host available memory unavailable; no speculative eviction",
            }
        if est_avail >= target_need:
            return {
                "phase": phase,
                "required_bytes": required_bytes,
                "safety_headroom_bytes": self.safety_headroom_bytes,
                "available_before_bytes": initial_avail,
                "available_after_bytes": est_avail,
                "evictions": [],
                "headroom_ok": True,
            }

        candidates = sorted(
            (t for t in self._targets.values() if not t.evicted and t.name not in protected),
            key=lambda t: (t.priority, t.name),
        )
        for cand in candidates:
            if est_avail >= target_need:
                break
            reason = (
                f"available {est_avail // (1024 * 1024)} MiB < needed "
                f"{target_need // (1024 * 1024)} MiB before {phase}"
            )
            succeeded = False
            detail: str | None = None
            try:
                res = cand.evict_fn()
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    succeeded = bool(await res)
                else:
                    succeeded = bool(res)
            except Exception as exc:
                succeeded = False
                detail = f"{type(exc).__name__}: {exc}"
            if succeeded:
                cand.evicted = True
                # Re-probe if provider exists, else credit conservative estimate.
                probed = self._current_available() if available_bytes is None else None
                est_avail = probed if probed is not None else (est_avail + cand.estimated_bytes)
            ev = EvictionEvent(
                component=cand.name,
                priority=cand.priority,
                estimated_freed_bytes=cand.estimated_bytes if succeeded else 0,
                succeeded=succeeded,
                phase=phase,
                reason=reason,
                detail=detail,
            )
            events.append(ev)
            self._history.append(ev)

        return {
            "phase": phase,
            "required_bytes": required_bytes,
            "safety_headroom_bytes": self.safety_headroom_bytes,
            "available_before_bytes": initial_avail,
            "available_after_bytes": est_avail,
            "evictions": [e.to_dict() for e in events],
            "headroom_ok": est_avail >= target_need,
        }

    @property
    def history(self) -> tuple[EvictionEvent, ...]:
        return tuple(self._history)


# ─── Separated Resource Queues, Backpressure & Critical-Path Scheduling ──────


class QueueKind(StrEnum):
    """Five explicitly separated execution queues by resource domain."""

    LLM_VLM = "llm_vlm"
    CPU = "cpu"
    NATIVE_GEOMETRY = "native_geometry"
    BLENDER = "blender"
    OPTIONAL_MODEL = "optional_model"


def executor_to_queue(executor: Executor | str | None) -> QueueKind:
    """Map an F05 DAG ``Executor`` to its dedicated F32 resource queue."""
    if executor is None:
        return QueueKind.CPU
    val = executor.value if isinstance(executor, Executor) else str(executor).strip().lower()
    if val in (Executor.LLM.value, Executor.VISION.value, "llm_vlm"):
        return QueueKind.LLM_VLM
    if val in (Executor.NATIVE.value, "native_geometry"):
        return QueueKind.NATIVE_GEOMETRY
    if val == Executor.BLENDER.value:
        return QueueKind.BLENDER
    if val == Executor.OPTIONAL_MODEL.value:
        return QueueKind.OPTIONAL_MODEL
    return QueueKind.CPU


@dataclass(frozen=True, slots=True)
class QueuePolicy:
    max_depth: int
    concurrency: int
    default_memory_bytes: int

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ValueError("queue max_depth must be >= 1")
        if self.concurrency < 1:
            raise ValueError("queue concurrency must be >= 1")
        if self.default_memory_bytes < 0:
            raise ValueError("queue default_memory_bytes must be >= 0")


DEFAULT_QUEUE_POLICIES: dict[QueueKind, QueuePolicy] = {
    # Single exclusive llama.cpp slot by default!
    QueueKind.LLM_VLM: QueuePolicy(max_depth=16, concurrency=1, default_memory_bytes=256 * 1024 * 1024),
    QueueKind.CPU: QueuePolicy(max_depth=32, concurrency=2, default_memory_bytes=64 * 1024 * 1024),
    QueueKind.NATIVE_GEOMETRY: QueuePolicy(max_depth=16, concurrency=1, default_memory_bytes=256 * 1024 * 1024),
    QueueKind.BLENDER: QueuePolicy(max_depth=16, concurrency=1, default_memory_bytes=512 * 1024 * 1024),
    QueueKind.OPTIONAL_MODEL: QueuePolicy(max_depth=4, concurrency=1, default_memory_bytes=1024 * 1024 * 1024),
}


class QueueBackpressureError(RuntimeError):
    """Queue depth or memory reserve prevented admitting a new task within the deadline."""


_PASS_PRIORITY_BASE: dict[str, float] = {
    Pass.ANALYZE.value: 9.0,
    Pass.PLAN.value: 8.0,
    Pass.BLOCKOUT.value: 7.0,
    Pass.BUILD_PRIMARY.value: 6.0,
    Pass.DETAIL.value: 5.0,
    Pass.SURFACE.value: 4.0,
    Pass.BAKE.value: 3.0,
    Pass.REVIEW.value: 2.0,
    Pass.EXPORT.value: 1.0,
}

_EXECUTOR_COST_WEIGHT: dict[str, float] = {
    Executor.LLM.value: 4.0,
    Executor.VISION.value: 4.0,
    Executor.BLENDER.value: 3.0,
    Executor.NATIVE.value: 2.0,
    Executor.OPTIONAL_MODEL.value: 3.0,
    Executor.CPU.value: 1.0,
}


def compute_critical_path_priorities(steps: Sequence[Any]) -> dict[str, float]:
    """Compute critical-path priority (longest weighted remaining chain to sink) for DAG steps.

    Higher priority = sits on a longer/heavier critical path and MUST be dispatched before
    off-critical-path siblings in the same queue.
    """
    by_id = {step.id: step for step in steps}
    children: dict[str, list[str]] = {step.id: [] for step in steps}
    for step in steps:
        for dep in getattr(step, "depends_on", ()) or ():
            if dep in children:
                children[dep].append(step.id)

    memo: dict[str, float] = {}
    visiting: set[str] = set()

    def _weight(step_id: str) -> float:
        if step_id in memo:
            return memo[step_id]
        if step_id in visiting:
            return 0.0
        visiting.add(step_id)
        step = by_id[step_id]
        own = _EXECUTOR_COST_WEIGHT.get(getattr(step, "executor", None) or "cpu", 1.0)
        child_max = max((_weight(cid) for cid in children.get(step_id, ())), default=0.0)
        pass_bonus = _PASS_PRIORITY_BASE.get(getattr(step, "pass_name", None) or "", 0.0) * 0.01
        total = own + child_max + pass_bonus
        visiting.remove(step_id)
        memo[step_id] = round(total, 6)
        return memo[step_id]

    for step in steps:
        _weight(step.id)
    return memo


@dataclass(slots=True)
class _QueueState:
    policy: QueuePolicy
    active: int = 0
    waiters: list[tuple[float, int, asyncio.Event]] = field(default_factory=list)
    submitted: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    max_depth_observed: int = 0
    backpressure_events: int = 0
    total_wait_s: float = 0.0
    total_run_s: float = 0.0


class ResourceScheduler:
    """Separated resource queues with bounded depth, memory reserve, backpressure & critical-path priority.

    By default:
    - ``LLM_VLM`` has strictly 1 exclusive slot (``concurrency=1``). Increasing it requires
      explicit ``allow_multi_slot_llm=True`` and a non-empty ``control_measurement_id``.
    - ``allow_independent_parallel=False`` keeps cross-queue execution serialized unless
      independent-resource parallelism is explicitly opted in after control measurements.
    """

    def __init__(
        self,
        *,
        policies: Mapping[QueueKind, QueuePolicy] | None = None,
        memory_budget_bytes: int = 6 * 1024 * 1024 * 1024,
        memory_headroom_bytes: int = 512 * 1024 * 1024,
        allow_independent_parallel: bool = False,
        allow_multi_slot_llm: bool = False,
        control_measurement_id: str | None = None,
        pressure_manager: MemoryPressureManager | None = None,
    ) -> None:
        merged = dict(DEFAULT_QUEUE_POLICIES)
        if policies:
            merged.update(policies)
        llm_policy = merged[QueueKind.LLM_VLM]
        if llm_policy.concurrency > 1:
            if not allow_multi_slot_llm or not (control_measurement_id and control_measurement_id.strip()):
                raise ValueError(
                    "LLM_VLM queue must keep 1 exclusive slot by default; concurrency > 1 requires "
                    "allow_multi_slot_llm=True and a control_measurement_id"
                )
        if memory_budget_bytes < 0 or memory_headroom_bytes < 0:
            raise ValueError("memory budget and headroom must be non-negative")
        self._queues: dict[QueueKind, _QueueState] = {k: _QueueState(policy=v) for k, v in merged.items()}
        self.memory_budget_bytes = int(memory_budget_bytes)
        self.memory_headroom_bytes = int(memory_headroom_bytes)
        self.allow_independent_parallel = bool(allow_independent_parallel)
        self.control_measurement_id = control_measurement_id
        self.pressure_manager = pressure_manager
        self._reserved_memory = 0
        self._peak_reserved_memory = 0
        self._memory_backpressure_events = 0
        self._seq = 0
        self._cond: asyncio.Condition | None = None
        self._global_serial_lock: asyncio.Lock | None = None

    def _ensure_sync(self) -> tuple[asyncio.Condition, asyncio.Lock]:
        if self._cond is None:
            self._cond = asyncio.Condition()
        if self._global_serial_lock is None:
            self._global_serial_lock = asyncio.Lock()
        return self._cond, self._global_serial_lock

    @property
    def usable_memory_bytes(self) -> int:
        return max(0, self.memory_budget_bytes - self.memory_headroom_bytes)

    def _memory_fits(self, need: int) -> bool:
        if need <= 0:
            return True
        if self._reserved_memory == 0:
            # Always allow a single task if it fits within total budget (even if > usable headroom alone).
            return need <= self.memory_budget_bytes
        return (self._reserved_memory + need) <= self.usable_memory_bytes

    async def run(
        self,
        queue: QueueKind | Executor | str,
        fn: Callable[[], Awaitable[T]],
        *,
        priority: float = 0.0,
        estimated_memory_bytes: int | None = None,
        backpressure_timeout: float | None = None,
        non_blocking: bool = False,
        label: str = "",
    ) -> T:
        """Admit and execute one task in ``queue`` respecting depth, memory reserve, and priority."""
        kind = queue if isinstance(queue, QueueKind) else executor_to_queue(queue)
        state = self._queues[kind]
        need_mem = (
            state.policy.default_memory_bytes
            if estimated_memory_bytes is None
            else max(0, int(estimated_memory_bytes))
        )
        if need_mem > self.memory_budget_bytes:
            raise QueueBackpressureError(
                f"task {label or kind.value!r} requires {need_mem} bytes, exceeding scheduler "
                f"memory_budget_bytes={self.memory_budget_bytes}"
            )
        cond, global_lock = self._ensure_sync()
        deadline = None if backpressure_timeout is None else (time.monotonic() + max(0.0, backpressure_timeout))

        t_submit = time.monotonic()
        waiter_event = asyncio.Event()
        waiter_entry: tuple[float, int, asyncio.Event] | None = None
        acquired = False
        try:
            async with cond:
                # 1. Queue depth backpressure check
                while len(state.waiters) >= state.policy.max_depth:
                    state.backpressure_events += 1
                    if non_blocking:
                        raise QueueBackpressureError(
                            f"queue {kind.value!r} full (depth={len(state.waiters)}/{state.policy.max_depth})"
                        )
                    remaining = None if deadline is None else (deadline - time.monotonic())
                    if remaining is not None and remaining <= 0:
                        raise QueueBackpressureError(
                            f"queue {kind.value!r} backpressure timed out (max_depth={state.policy.max_depth})"
                        )
                    try:
                        if remaining is None:
                            await cond.wait()
                        else:
                            await asyncio.wait_for(cond.wait(), timeout=remaining)
                    except TimeoutError:
                        raise QueueBackpressureError(
                            f"queue {kind.value!r} backpressure timed out (max_depth={state.policy.max_depth})"
                        ) from None

                state.submitted += 1
                self._seq += 1
                waiter_entry = (-float(priority), self._seq, waiter_event)
                heapq.heappush(state.waiters, waiter_entry)
                if len(state.waiters) > state.max_depth_observed:
                    state.max_depth_observed = len(state.waiters)

                # 2. Wait until we are top-priority waiter, queue has a free concurrency slot,
                #    AND memory headroom allows reservation.
                while True:
                    is_head = bool(state.waiters) and state.waiters[0][1] == waiter_entry[1]
                    has_slot = state.active < state.policy.concurrency
                    fits_mem = self._memory_fits(need_mem)
                    if is_head and has_slot and fits_mem:
                        heapq.heappop(state.waiters)
                        state.active += 1
                        self._reserved_memory += need_mem
                        if self._reserved_memory > self._peak_reserved_memory:
                            self._peak_reserved_memory = self._reserved_memory
                        acquired = True
                        cond.notify_all()
                        break

                    if is_head and has_slot and not fits_mem:
                        self._memory_backpressure_events += 1
                        if self.pressure_manager is not None:
                            # Release condition lock while running async eviction hooks.
                            cond.release()
                            try:
                                await self.pressure_manager.ensure_headroom(
                                    need_mem, phase=f"queue:{kind.value}:{label}",
                                )
                            finally:
                                await cond.acquire()
                            # Re-evaluate immediately after eviction attempt.
                            if not any(w[1] == waiter_entry[1] for w in state.waiters):
                                break
                    if non_blocking and not (is_head and has_slot and fits_mem):
                        state.backpressure_events += 1
                        raise QueueBackpressureError(
                            f"queue {kind.value!r} busy (active={state.active}/{state.policy.concurrency}, "
                            f"reserved_mem={self._reserved_memory}/{self.usable_memory_bytes})"
                        )
                    remaining = None if deadline is None else (deadline - time.monotonic())
                    if remaining is not None and remaining <= 0:
                        raise QueueBackpressureError(
                            f"queue {kind.value!r} dispatch timed out waiting for slot/memory"
                        )
                    try:
                        if remaining is None:
                            await cond.wait()
                        else:
                            await asyncio.wait_for(cond.wait(), timeout=remaining)
                    except TimeoutError:
                        raise QueueBackpressureError(
                            f"queue {kind.value!r} dispatch timed out waiting for slot/memory"
                        ) from None

            state.total_wait_s += max(0.0, time.monotonic() - t_submit)
            t_run = time.monotonic()
            try:
                if self.allow_independent_parallel:
                    result = await fn()
                else:
                    async with global_lock:
                        result = await fn()
            except asyncio.CancelledError:
                state.cancelled += 1
                raise
            except Exception:
                state.failed += 1
                raise
            else:
                state.completed += 1
                return result
            finally:
                state.total_run_s += max(0.0, time.monotonic() - t_run)
        finally:
            async with cond:
                if not acquired and waiter_entry is not None:
                    # Remove cancelled/timed-out waiter cleanly.
                    state.waiters = [w for w in state.waiters if w[1] != waiter_entry[1]]
                    heapq.heapify(state.waiters)
                if acquired:
                    state.active = max(0, state.active - 1)
                    self._reserved_memory = max(0, self._reserved_memory - need_mem)
                cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        return {
            "allow_independent_parallel": self.allow_independent_parallel,
            "control_measurement_id": self.control_measurement_id,
            "memory_budget_bytes": self.memory_budget_bytes,
            "memory_headroom_bytes": self.memory_headroom_bytes,
            "reserved_memory_bytes": self._reserved_memory,
            "peak_reserved_memory_bytes": self._peak_reserved_memory,
            "memory_backpressure_events": self._memory_backpressure_events,
            "queues": {
                kind.value: {
                    "max_depth": st.policy.max_depth,
                    "concurrency": st.policy.concurrency,
                    "default_memory_bytes": st.policy.default_memory_bytes,
                    "active": st.active,
                    "queued": len(st.waiters),
                    "submitted": st.submitted,
                    "completed": st.completed,
                    "failed": st.failed,
                    "cancelled": st.cancelled,
                    "max_depth_observed": st.max_depth_observed,
                    "backpressure_events": st.backpressure_events,
                    "total_wait_s": round(st.total_wait_s, 6),
                    "total_run_s": round(st.total_run_s, 6),
                }
                for kind, st in self._queues.items()
            },
        }


# ─── Heavy Mesh Vectorized Batching, 3D Spatial Index & Lazy Store ──────────


def batch_transform_aabbs(
    vertices_by_design: Mapping[str, np.ndarray],
    instances: Sequence[tuple[str, str, np.ndarray, np.ndarray]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Compute world-space AABBs for many instances using vectorized NumPy matrix math.

    ``instances`` items are ``(instance_id, design_id, matrix_3x3, center_3)``.
    Returns ``(instance_ids, mins_Nx3, maxs_Nx3)``.
    """
    n = len(instances)
    ids: list[str] = []
    mins = np.empty((n, 3), dtype=np.float64)
    maxs = np.empty((n, 3), dtype=np.float64)
    for idx, (inst_id, design_id, mat, center) in enumerate(instances):
        verts = vertices_by_design[design_id]
        world = verts @ mat.T + center
        ids.append(inst_id)
        mins[idx] = world.min(axis=0)
        maxs[idx] = world.max(axis=0)
    return ids, mins, maxs


class SpatialIndex3D:
    """Vectorized 3D Sweep-and-Prune spatial index for O(N log N + K) broad-phase AABB overlaps."""

    def __init__(self, bounds_min: np.ndarray, bounds_max: np.ndarray) -> None:
        mins = np.asarray(bounds_min, dtype=np.float64)
        maxs = np.asarray(bounds_max, dtype=np.float64)
        if mins.ndim != 2 or mins.shape[1] != 3 or maxs.shape != mins.shape:
            raise ValueError("bounds_min and bounds_max must be (N, 3) float arrays")
        self.mins = mins
        self.maxs = maxs
        # Pick sweep axis with highest center spread to minimize active interval overlap.
        if len(mins) > 1:
            centers = 0.5 * (mins + maxs)
            self.axis = int(np.argmax(np.var(centers, axis=0)))
        else:
            self.axis = 0
        self._order = np.argsort(self.mins[:, self.axis], kind="mergesort")
        self._sorted_mins = self.mins[self._order]
        self._sorted_maxs = self.maxs[self._order]

    def overlapping_pairs(self, *, tolerance: float = 0.0) -> list[tuple[int, int]]:
        """Return deterministic sorted ``(i, j)`` (with ``i < j``) index pairs whose AABBs overlap."""
        n = len(self._order)
        if n < 2:
            return []
        axis = self.axis
        other_a = (axis + 1) % 3
        other_b = (axis + 2) % 3
        s_mins = self._sorted_mins
        s_maxs = self._sorted_maxs
        order = self._order
        tol = float(tolerance)
        pairs: list[tuple[int, int]] = []
        min_axis = s_mins[:, axis]
        for i in range(n - 1):
            hi = s_maxs[i, axis] + tol
            # Binary search upper bound on sorted axis!
            end = int(np.searchsorted(min_axis, hi, side="right"))
            if end <= i + 1:
                continue
            cand_mins = s_mins[i + 1 : end]
            cand_maxs = s_maxs[i + 1 : end]
            mask = (
                (cand_mins[:, other_a] <= s_maxs[i, other_a] + tol)
                & (cand_maxs[:, other_a] + tol >= s_mins[i, other_a])
                & (cand_mins[:, other_b] <= s_maxs[i, other_b] + tol)
                & (cand_maxs[:, other_b] + tol >= s_mins[i, other_b])
            )
            hits = np.nonzero(mask)[0]
            if hits.size:
                oi = int(order[i])
                for offset in hits:
                    oj = int(order[i + 1 + int(offset)])
                    pairs.append((oi, oj) if oi < oj else (oj, oi))
        pairs.sort()
        return pairs

    def query_box(
        self, low: Sequence[float], high: Sequence[float], *, tolerance: float = 0.0,
    ) -> list[int]:
        """Return indices whose AABBs overlap ``[low, high]``."""
        if len(self.mins) == 0:
            return []
        lo = np.asarray(low, dtype=np.float64) - tolerance
        hi = np.asarray(high, dtype=np.float64) + tolerance
        mask = np.all((self.mins <= hi) & (self.maxs >= lo), axis=1)
        return [int(i) for i in np.nonzero(mask)[0]]


class SpatialHashGrid3D:
    """Uniform 3D spatial hash for heavy triangle meshes (vectorized AABB build)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, *, cell_size: float | None = None) -> None:
        verts = np.asarray(vertices, dtype=np.float64)
        tris = np.asarray(faces, dtype=np.int64)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError("vertices must have shape (V, 3)")
        if tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError("faces must have shape (F, 3)")
        tri_pts = verts[tris]  # (F, 3, 3)
        self.tri_mins = tri_pts.min(axis=1)
        self.tri_maxs = tri_pts.max(axis=1)
        if cell_size is None:
            spans = np.max(self.tri_maxs - self.tri_mins, axis=1)
            med = float(np.median(spans)) if len(spans) else 0.01
            self.cell_size = max(med * 2.0, 1e-4)
        else:
            if cell_size <= 0 or not math.isfinite(cell_size):
                raise ValueError("cell_size must be finite and positive")
            self.cell_size = float(cell_size)
        self.cells: dict[tuple[int, int, int], list[int]] = {}
        if len(tris):
            inv = 1.0 / self.cell_size
            lo_cells = np.floor(self.tri_mins * inv).astype(np.int64)
            hi_cells = np.floor(self.tri_maxs * inv).astype(np.int64)
            for idx in range(len(tris)):
                x0, y0, z0 = int(lo_cells[idx, 0]), int(lo_cells[idx, 1]), int(lo_cells[idx, 2])
                x1, y1, z1 = int(hi_cells[idx, 0]), int(hi_cells[idx, 1]), int(hi_cells[idx, 2])
                for cx in range(x0, x1 + 1):
                    for cy in range(y0, y1 + 1):
                        for cz in range(z0, z1 + 1):
                            self.cells.setdefault((cx, cy, cz), []).append(idx)

    def query_box(self, low: Sequence[float], high: Sequence[float]) -> list[int]:
        inv = 1.0 / self.cell_size
        x0, y0, z0 = (math.floor(float(low[i]) * inv) for i in range(3))
        x1, y1, z1 = (math.floor(float(high[i]) * inv) for i in range(3))
        seen: set[int] = set()
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                for cz in range(z0, z1 + 1):
                    seen.update(self.cells.get((cx, cy, cz), ()))
        if not seen:
            return []
        lo = np.asarray(low, dtype=np.float64)
        hi = np.asarray(high, dtype=np.float64)
        cands = np.array(sorted(seen), dtype=np.int64)
        mask = np.all((self.tri_mins[cands] <= hi) & (self.tri_maxs[cands] >= lo), axis=1)
        return [int(cands[i]) for i in np.nonzero(mask)[0]]


@dataclass(frozen=True, slots=True)
class MeshHandle:
    """Lightweight handle stored in ExecutionContext/logs/IPC instead of dense mesh arrays."""

    mesh_id: str
    sha256: str
    vertex_count: int
    face_count: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    byte_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "$mesh_handle": self.mesh_id,
            "sha256": self.sha256,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
            "byte_size": self.byte_size,
        }


class DenseMeshStore:
    """Content-addressed, memory-bounded store for dense NumPy meshes with on-demand loading.

    Avoids duplicating dense vertex/face arrays across ``ExecutionContext`` snapshots,
    logs, or IPC control frames. Optionally spills cold entries to ``spill_dir`` as
    raw ``.npz`` files and reloads them transparently when requested.
    """

    def __init__(
        self,
        *,
        max_resident_bytes: int = 256 * 1024 * 1024,
        spill_dir: Path | None = None,
        memory_tracker: MemoryTracker | None = None,
    ) -> None:
        self.max_resident_bytes = max(1, int(max_resident_bytes))
        self.spill_dir = spill_dir
        self._tracker = memory_tracker
        self._handles: dict[str, MeshHandle] = {}
        self._resident: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._spilled: dict[str, Path] = {}
        self._resident_bytes = 0
        self.loads_from_spill = 0
        self.evictions_to_spill = 0

    def put(self, vertices: Any, faces: Any) -> MeshHandle:
        v_arr = np.ascontiguousarray(vertices, dtype=np.float64)
        f_arr = np.ascontiguousarray(faces, dtype=np.uint32)
        if v_arr.ndim != 2 or v_arr.shape[1] != 3:
            raise ValueError("vertices must have shape (V, 3)")
        if f_arr.ndim != 2 or f_arr.shape[1] != 3:
            raise ValueError("faces must have shape (F, 3)")
        h = hashlib.sha256()
        h.update(v_arr.tobytes())
        h.update(f_arr.tobytes())
        digest = h.hexdigest()
        mesh_id = f"mesh_{digest[:16]}"
        if mesh_id in self._handles:
            if mesh_id in self._resident:
                self._resident.move_to_end(mesh_id)
            return self._handles[mesh_id]
        vmin = v_arr.min(axis=0)
        vmax = v_arr.max(axis=0)
        nbytes = int(v_arr.nbytes + f_arr.nbytes)
        handle = MeshHandle(
            mesh_id=mesh_id,
            sha256=digest,
            vertex_count=int(len(v_arr)),
            face_count=int(len(f_arr)),
            bounds_min=(float(vmin[0]), float(vmin[1]), float(vmin[2])),
            bounds_max=(float(vmax[0]), float(vmax[1]), float(vmax[2])),
            byte_size=nbytes,
        )
        self._handles[mesh_id] = handle
        self._resident[mesh_id] = (v_arr, f_arr)
        self._resident_bytes += nbytes
        self._evict_if_needed(keep=mesh_id)
        self._sync_tracker()
        return handle

    def get(self, handle_or_id: MeshHandle | str) -> tuple[np.ndarray, np.ndarray]:
        mesh_id = handle_or_id.mesh_id if isinstance(handle_or_id, MeshHandle) else str(handle_or_id)
        if mesh_id in self._resident:
            self._resident.move_to_end(mesh_id)
            return self._resident[mesh_id]
        if mesh_id in self._spilled:
            path = self._spilled[mesh_id]
            with np.load(path, allow_pickle=False) as data:
                v_arr = np.ascontiguousarray(data["vertices"], dtype=np.float64)
                f_arr = np.ascontiguousarray(data["faces"], dtype=np.uint32)
            self.loads_from_spill += 1
            self._resident[mesh_id] = (v_arr, f_arr)
            self._resident_bytes += int(v_arr.nbytes + f_arr.nbytes)
            self._evict_if_needed(keep=mesh_id)
            self._sync_tracker()
            return v_arr, f_arr
        raise KeyError(f"unknown mesh handle {mesh_id!r}")

    def handle(self, mesh_id: str) -> MeshHandle:
        return self._handles[mesh_id]

    def _evict_if_needed(self, *, keep: str) -> None:
        if self.spill_dir is None:
            return
        while self._resident_bytes > self.max_resident_bytes and len(self._resident) > 1:
            victim_id, (v_arr, f_arr) = next(iter(self._resident.items()))
            if victim_id == keep:
                self._resident.move_to_end(victim_id)
                victim_id, (v_arr, f_arr) = next(iter(self._resident.items()))
                if victim_id == keep:
                    break
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            spill_path = self.spill_dir / f"{victim_id}.npz"
            if not spill_path.exists():
                np.savez(spill_path, vertices=v_arr, faces=f_arr)
            self._spilled[victim_id] = spill_path
            self._resident.pop(victim_id)
            self._resident_bytes = max(0, self._resident_bytes - int(v_arr.nbytes + f_arr.nbytes))
            self.evictions_to_spill += 1

    def _sync_tracker(self) -> None:
        if self._tracker is not None:
            self._tracker.allocate_temp_buffer("dense_mesh_store", self._resident_bytes)

    def clear(self) -> None:
        self._resident.clear()
        self._resident_bytes = 0
        for p in self._spilled.values():
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        self._spilled.clear()
        self._handles.clear()
        if self._tracker is not None:
            self._tracker.release_temp_buffer("dense_mesh_store")

    def stats(self) -> dict[str, Any]:
        return {
            "total_handles": len(self._handles),
            "resident_count": len(self._resident),
            "spilled_count": len(self._spilled),
            "resident_bytes": self._resident_bytes,
            "max_resident_bytes": self.max_resident_bytes,
            "loads_from_spill": self.loads_from_spill,
            "evictions_to_spill": self.evictions_to_spill,
        }


# ─── Statistics & Calibrated Hardware Profile Reporting ─────────────────────


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile in ``[0, 100]``."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= p <= 100.0:
        raise ValueError("percentile p must be in [0, 100]")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_latencies(samples_s: Sequence[float]) -> dict[str, Any]:
    """Summarize latency series with count, min, median (p50), p95 and max."""
    if not samples_s:
        return {"count": 0, "min_s": None, "median_s": None, "p95_s": None, "max_s": None}
    vals = [float(x) for x in samples_s]
    return {
        "count": len(vals),
        "min_s": round(min(vals), 4),
        "median_s": round(percentile(vals, 50.0), 4),
        "p95_s": round(percentile(vals, 95.0), 4),
        "max_s": round(max(vals), 4),
    }


DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "f32_m1_pro_baseline.json"


def load_hardware_calibration(path: Path | None = None) -> dict[str, Any] | None:
    """Load recorded F32 real-hardware calibration baseline if present."""
    target = path or DEFAULT_CALIBRATION_PATH
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save_hardware_calibration(report: Mapping[str, Any], path: Path | None = None) -> Path:
    """Atomically write an F32 calibration JSON report."""
    target = path or DEFAULT_CALIBRATION_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


__all__ = [
    "ArtifactRef",
    "ContextCompactionStats",
    "DEFAULT_CALIBRATION_PATH",
    "DEFAULT_QUEUE_POLICIES",
    "DenseMeshStore",
    "EvictionEvent",
    "EvictionTarget",
    "HostMemorySnapshot",
    "LLMCallRole",
    "MemoryPressureManager",
    "MemorySample",
    "MemoryTracker",
    "MeshHandle",
    "MetalMemorySnapshot",
    "ProcessMemorySnapshot",
    "QueueBackpressureError",
    "QueueKind",
    "QueuePolicy",
    "ROLE_REPLY_TOKEN_LIMITS",
    "ROLE_THINKING_HEADROOM",
    "ResourceScheduler",
    "SpatialHashGrid3D",
    "SpatialIndex3D",
    "assert_no_dense_mesh_in_llm_payload",
    "batch_transform_aabbs",
    "compact_llm_context",
    "compact_recipe",
    "compute_critical_path_priorities",
    "executor_to_queue",
    "infer_llm_role",
    "load_hardware_calibration",
    "parse_ioreg_metal_output",
    "percentile",
    "probe_host_memory",
    "probe_metal_memory",
    "probe_process_rss_bytes",
    "resolve_role_max_tokens",
    "sanitize_for_context_or_log",
    "save_hardware_calibration",
    "summarize_latencies",
    "unpacked_texture_bytes",
]

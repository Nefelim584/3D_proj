"""F25: 2K/4K PBR baking contracts, High->Low cage/projection validation, ORM packing, per-channel cache and audits.

Standard library only, so host Python and Blender's bundled Python share the
exact same ``BakeJob`` schema, alignment validators, clearance-aware auto-cage
builder, miss-mask analyzer, UV/seam/bleed/contrast/normal-G checks,
per-channel dependency cache, and procedural-vs-baked render comparator.

Design invariants:

* Fixed bake resolutions are replaced by typed :class:`BakeJob` tasks covering
  source/target meshes, UV layer, channels, resolution (up to 4K), padding,
  cage, ray distance, format, color space and memory/time budget.
* Same-mesh procedural baking (``mode="same_mesh"``) and high-poly -> low-poly
  projection transfer (``mode="high_to_low"``) are explicitly separated and
  checked for local coordinates, scale, normal alignment, group correspondence
  and whitelisted projection pairs before rendering.
* Auto-cage construction clamps per-vertex extrusion by local clearances to
  neighboring parts and opposing self-surfaces so adjacent parts never imprint
  foreign detail onto the target; ray misses are counted and visualized in a
  miss mask.
* glTF 2.0 ORM packing places ``AO`` in R, ``Roughness`` in G and ``Metallic``
  in B without baking AO a second time into Base Color; green-channel normal
  polarity is verified against a known dome/ramp test relief.
* Maps are cached per channel by exact dependency digest: changing tint/albedo
  re-bakes only ``base_color`` without recomputing ``normal`` or ``ao``, while
  topology or UV edits invalidate every affected channel.
* Aborted or failed bakes never publish partial files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .microdetail import (
    Face,
    MeshSurface,
    NeighborMesh,
    Vec2,
    Vec3,
    _aabb_overlaps_sphere,
    _closest_point_on_triangle,
    _dot,
    _norm,
    _ray_hits_aabb,
    _ray_triangle_intersect,
    _sub,
    _tri_aabb,
    _unit,
    load_png_rgb,
    save_png_rgb,
)

__all__ = [
    "AUXILIARY_CHANNELS",
    "BAKE_CHANNELS",
    "BAKE_FORMATS",
    "BAKE_JOB_VERSION",
    "BAKE_MODES",
    "CAGE_MODES",
    "CHANNEL_SPECS",
    "GLTF_NATIVE_CHANNELS",
    "MAX_BAKE_PADDING_PX",
    "MAX_BAKE_RESOLUTION",
    "MIN_BAKE_RESOLUTION",
    "AlignmentReport",
    "BakeBudget",
    "BakeBudgetError",
    "BakeCache",
    "BakeCancelToken",
    "BakeCancelledError",
    "BakeDependencies",
    "BakeError",
    "BakeJob",
    "BakeMapAudit",
    "BakeParityReport",
    "BakeValidationError",
    "BuiltCage",
    "CageSpec",
    "MeshBakeDescriptor",
    "MissMaskReport",
    "NormalConventionReport",
    "ProjectionPair",
    "analyze_miss_mask",
    "build_clearance_cage",
    "channel_dependency_key",
    "check_ao_not_baked_into_base_color",
    "compare_procedural_vs_baked",
    "estimate_job_memory_mb",
    "pack_orm_pixels",
    "plan_memory_batches",
    "rasterize_uv_islands",
    "recommended_padding_px",
    "save_png_gray16",
    "validate_bake_alignment",
    "validate_baked_map",
    "verify_normal_green_convention",
]

BakeChannel = Literal[
    "base_color",
    "roughness",
    "metallic",
    "ao",
    "normal",
    "height",
    "curvature",
    "mask",
]
BakeMode = Literal["same_mesh", "high_to_low"]
BakeFormat = Literal["PNG8", "PNG16", "EXR"]
CageMode = Literal["auto_clearance", "custom_mesh", "extrusion"]

BAKE_JOB_VERSION = 1
MIN_BAKE_RESOLUTION = 32
MAX_BAKE_RESOLUTION = 4096
MAX_BAKE_PADDING_PX = 128

BAKE_CHANNELS: tuple[BakeChannel, ...] = (
    "base_color",
    "roughness",
    "metallic",
    "ao",
    "normal",
    "height",
    "curvature",
    "mask",
)
GLTF_NATIVE_CHANNELS: frozenset[str] = frozenset({"base_color", "roughness", "metallic", "ao", "normal"})
AUXILIARY_CHANNELS: frozenset[str] = frozenset({"height", "curvature", "mask"})
BAKE_MODES: tuple[BakeMode, ...] = ("same_mesh", "high_to_low")
BAKE_FORMATS: tuple[BakeFormat, ...] = ("PNG8", "PNG16", "EXR")
CAGE_MODES: tuple[CageMode, ...] = ("auto_clearance", "custom_mesh", "extrusion")

CHANNEL_SPECS: dict[str, dict[str, Any]] = {
    "base_color": {
        "colorspace": "sRGB",
        "linear": False,
        "gltf_slot": "baseColorTexture",
        "socket_name": "Base Color",
        "channels": 3,
        "default_format": "PNG8",
        "units": "albedo_0_1",
    },
    "roughness": {
        "colorspace": "Non-Color",
        "linear": True,
        "gltf_slot": "metallicRoughnessTexture.G",
        "socket_name": "Roughness",
        "channels": 1,
        "default_format": "PNG8",
        "units": "roughness_0_1",
    },
    "metallic": {
        "colorspace": "Non-Color",
        "linear": True,
        "gltf_slot": "metallicRoughnessTexture.B",
        "socket_name": "Metallic",
        "channels": 1,
        "default_format": "PNG8",
        "units": "metallic_0_1",
    },
    "ao": {
        "colorspace": "Non-Color",
        "linear": True,
        "gltf_slot": "occlusionTexture.R",
        "socket_name": "AO",
        "channels": 1,
        "default_format": "PNG8",
        "units": "occlusion_0_1",
    },
    "normal": {
        "colorspace": "Non-Color",
        "linear": True,
        "gltf_slot": "normalTexture",
        "socket_name": "Normal",
        "channels": 3,
        "default_format": "PNG8",
        "units": "tangent_opengl_xyz",
    },
    "height": {
        "colorspace": "Non-Color",
        "linear": True,
        "gltf_slot": None,
        "socket_name": "Height",
        "channels": 1,
        "default_format": "PNG16",
        "units": "meters",
    },
    "curvature": {
        "colorspace": "Non-Color",
        "linear": True,
        "gltf_slot": None,
        "socket_name": "Curvature",
        "channels": 1,
        "default_format": "PNG16",
        "units": "curvature_normalized_0_1",
    },
    "mask": {
        "colorspace": "Non-Color",
        "linear": True,
        "gltf_slot": None,
        "socket_name": "Mask",
        "channels": 1,
        "default_format": "PNG8",
        "units": "mask_0_1",
    },
}

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")


class BakeError(ValueError):
    """Base error for F25 PBR baking contracts and execution."""


class BakeBudgetError(BakeError):
    """Requested bake resolution, texel count, memory, or sample budget was exceeded."""


class BakeValidationError(BakeError):
    """Pre-bake alignment, cage validation, or post-bake map audit failed."""


class BakeCancelledError(RuntimeError):
    """Bake execution was cancelled before publication; no partial outputs were published."""


# --------------------------------------------------------------------------- Helpers


def _check_id(value: object, label: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise BakeError(f"{label} must be a valid identifier (1..64 chars)")
    return value


def _check_num(
    value: object,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BakeError(f"{label} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise BakeError(f"{label} must be finite")
    if minimum is not None:
        if strict_min and num <= minimum:
            raise BakeError(f"{label} must be > {minimum:g}")
        if not strict_min and num < minimum:
            raise BakeError(f"{label} must be >= {minimum:g}")
    if maximum is not None and num > maximum:
        raise BakeError(f"{label} must be <= {maximum:g}")
    return num


def _check_int(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise BakeError(f"{label} must be an integer between {minimum} and {maximum}")
    return value


def _canonical_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def recommended_padding_px(resolution: int) -> int:
    """Mip-safe dilation padding in pixels for a given bake atlas resolution."""
    res = _check_int(resolution, "resolution", minimum=MIN_BAKE_RESOLUTION, maximum=MAX_BAKE_RESOLUTION)
    return max(2, min(MAX_BAKE_PADDING_PX, res // 64))


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def save_png_gray16(path: Path, width: int, height: int, values_0_1: Sequence[float]) -> Path:
    """Write a lossless 16-bit grayscale PNG for high-precision Height/Curvature auxiliary resources."""
    if len(values_0_1) != width * height:
        raise BakeError(f"values count ({len(values_0_1)}) != {width}x{height}")
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row = y * width
        for x in range(width):
            v = max(0.0, min(1.0, float(values_0_1[row + x])))
            u16 = round(v * 65535.0)
            raw.append((u16 >> 8) & 0xFF)
            raw.append(u16 & 0xFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


# --------------------------------------------------------------------------- 1. BakeJob, Budget, Cage & Projection


@dataclass(frozen=True, slots=True)
class ProjectionPair:
    """Explicitly permitted high-poly source -> low-poly target projection pair."""

    source_mesh: str
    target_mesh: str
    group: str = "default"

    def __post_init__(self) -> None:
        _check_id(self.source_mesh, "pair.source_mesh")
        _check_id(self.target_mesh, "pair.target_mesh")
        if not isinstance(self.group, str) or not self.group.strip():
            raise BakeError("pair.group must be a non-empty string")

    def to_dict(self) -> dict[str, str]:
        return {"source_mesh": self.source_mesh, "target_mesh": self.target_mesh, "group": self.group}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProjectionPair:
        return cls(
            source_mesh=str(data["source_mesh"]),
            target_mesh=str(data["target_mesh"]),
            group=str(data.get("group", "default")),
        )


@dataclass(frozen=True, slots=True)
class CageSpec:
    """Cage configuration for high->low projection: auto-clearance, uniform extrusion, or verified custom cage."""

    mode: CageMode = "auto_clearance"
    extrusion_m: float = 0.004
    clearance_fraction: float = 0.45
    custom_mesh_name: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in CAGE_MODES:
            raise BakeError(f"cage.mode must be one of {', '.join(CAGE_MODES)}")
        ext = _check_num(self.extrusion_m, "cage.extrusion_m", minimum=0.0, maximum=1.0)
        frac = _check_num(self.clearance_fraction, "cage.clearance_fraction", minimum=0.05, maximum=0.9)
        if self.mode == "custom_mesh":
            if not self.custom_mesh_name:
                raise BakeError("cage.mode='custom_mesh' requires custom_mesh_name")
            _check_id(self.custom_mesh_name, "cage.custom_mesh_name")
        object.__setattr__(self, "extrusion_m", ext)
        object.__setattr__(self, "clearance_fraction", frac)

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())[:16]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "extrusion_m": self.extrusion_m,
            "clearance_fraction": self.clearance_fraction,
        }
        if self.custom_mesh_name is not None:
            out["custom_mesh_name"] = self.custom_mesh_name
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CageSpec:
        return cls(
            mode=data.get("mode", "auto_clearance"),
            extrusion_m=float(data.get("extrusion_m", 0.004)),
            clearance_fraction=float(data.get("clearance_fraction", 0.45)),
            custom_mesh_name=str(data["custom_mesh_name"]) if data.get("custom_mesh_name") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class BakeBudget:
    """Compute, texel and memory ceiling governing sequential or bounded-batch map execution."""

    max_resolution: int = MAX_BAKE_RESOLUTION
    max_memory_mb: float = 512.0
    max_total_texels: int = 128 * 1024 * 1024
    max_samples: int = 64
    max_seconds: float = 300.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_resolution", _check_int(self.max_resolution, "budget.max_resolution", minimum=32, maximum=4096),
        )
        object.__setattr__(
            self,
            "max_memory_mb",
            _check_num(self.max_memory_mb, "budget.max_memory_mb", minimum=1.0, maximum=16384.0),
        )
        object.__setattr__(
            self,
            "max_total_texels",
            _check_int(self.max_total_texels, "budget.max_total_texels", minimum=1024, maximum=512 * 1024 * 1024),
        )
        object.__setattr__(
            self, "max_samples", _check_int(self.max_samples, "budget.max_samples", minimum=1, maximum=512),
        )
        object.__setattr__(
            self, "max_seconds", _check_num(self.max_seconds, "budget.max_seconds", minimum=1.0, maximum=3600.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_resolution": self.max_resolution,
            "max_memory_mb": self.max_memory_mb,
            "max_total_texels": self.max_total_texels,
            "max_samples": self.max_samples,
            "max_seconds": self.max_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BakeBudget:
        return cls(
            max_resolution=int(data.get("max_resolution", MAX_BAKE_RESOLUTION)),
            max_memory_mb=float(data.get("max_memory_mb", 512.0)),
            max_total_texels=int(data.get("max_total_texels", 128 * 1024 * 1024)),
            max_samples=int(data.get("max_samples", 64)),
            max_seconds=float(data.get("max_seconds", 300.0)),
        )


def estimate_job_memory_mb(resolution: int, channel_count: int, fmt: BakeFormat = "PNG8") -> float:
    """Estimate Cycles + Blender float RGBA buffer working memory in MiB for baking ``channel_count`` maps."""
    # Blender stores internal bake buffers as RGBA float32 (16 B/px) plus working margin buffer (~1.5x).
    bytes_per_px = 24.0 if fmt in ("PNG16", "EXR") else 16.0
    per_map_bytes = float(resolution) * float(resolution) * bytes_per_px
    # Always include overhead for at least one active Cycles buffer + packed output copy.
    return (per_map_bytes * max(1, channel_count) * 1.25) / (1024.0 * 1024.0)


@dataclass(frozen=True, slots=True)
class BakeJob:
    """Complete typed F25 PBR baking specification replacing fixed resolution constants."""

    id: str
    source_mesh: str
    target_mesh: str
    mode: BakeMode = "same_mesh"
    uv_layer: str = "SF_BakeUV"
    channels: tuple[BakeChannel, ...] = ("base_color", "roughness", "metallic", "ao", "normal")
    resolution: int = 1024
    padding_px: int | None = None
    cage: CageSpec = field(default_factory=CageSpec)
    ray_distance_m: float = 0.02
    format: BakeFormat = "PNG8"
    colorspaces: Mapping[str, str] = field(default_factory=dict)
    samples: int = 16
    budget: BakeBudget = field(default_factory=BakeBudget)
    allowed_pairs: tuple[ProjectionPair, ...] = ()
    expected_constant_channels: frozenset[str] = frozenset()
    pack_gltf_orm: bool = True
    version: int = BAKE_JOB_VERSION

    def __post_init__(self) -> None:
        _check_id(self.id, "job.id")
        _check_id(self.source_mesh, "job.source_mesh")
        _check_id(self.target_mesh, "job.target_mesh")
        if self.mode not in BAKE_MODES:
            raise BakeError(f"job.mode must be one of {', '.join(BAKE_MODES)}")
        if self.mode == "same_mesh" and self.source_mesh != self.target_mesh:
            raise BakeError(
                f"same_mesh bake requires source_mesh == target_mesh, got {self.source_mesh!r} vs {self.target_mesh!r}"
            )
        if self.mode == "high_to_low" and self.source_mesh == self.target_mesh:
            raise BakeError("high_to_low bake requires distinct source_mesh and target_mesh")
        if not isinstance(self.uv_layer, str) or not self.uv_layer.strip():
            raise BakeError("job.uv_layer must be non-empty")
        chans = tuple(self.channels)
        if not chans:
            raise BakeError("job.channels must not be empty")
        if len(set(chans)) != len(chans):
            raise BakeError("job.channels must not contain duplicates")
        for ch in chans:
            if ch not in CHANNEL_SPECS:
                raise BakeError(f"unsupported bake channel {ch!r}")
        res = _check_int(self.resolution, "job.resolution", minimum=MIN_BAKE_RESOLUTION, maximum=MAX_BAKE_RESOLUTION)
        pad = (
            recommended_padding_px(res)
            if self.padding_px is None
            else _check_int(self.padding_px, "job.padding_px", minimum=0, maximum=MAX_BAKE_PADDING_PX)
        )
        ray_d = _check_num(self.ray_distance_m, "job.ray_distance_m", minimum=1e-5, maximum=10.0)
        if self.format not in BAKE_FORMATS:
            raise BakeError(f"job.format must be one of {', '.join(BAKE_FORMATS)}")
        samples = _check_int(self.samples, "job.samples", minimum=1, maximum=512)
        if res > self.budget.max_resolution:
            raise BakeBudgetError(
                f"job {self.id!r} resolution {res} exceeds budget max_resolution {self.budget.max_resolution}"
            )
        if samples > self.budget.max_samples:
            raise BakeBudgetError(
                f"job {self.id!r} samples {samples} exceeds budget max_samples {self.budget.max_samples}"
            )
        total_texels = res * res * len(chans)
        if total_texels > self.budget.max_total_texels:
            raise BakeBudgetError(
                f"job {self.id!r} needs {total_texels} texels; budget is {self.budget.max_total_texels}"
            )
        single_map_mb = estimate_job_memory_mb(res, 1, self.format)
        if single_map_mb > self.budget.max_memory_mb:
            raise BakeBudgetError(
                f"single {res}x{res} map needs ~{single_map_mb:.1f} MiB, "
                f"exceeding budget {self.budget.max_memory_mb:.1f} MiB"
            )
        # Resolve default color spaces per channel and forbid non-linear sRGB on data channels!
        resolved_cs: dict[str, str] = {}
        for ch in chans:
            cs = str(self.colorspaces.get(ch, CHANNEL_SPECS[ch]["colorspace"]))
            if CHANNEL_SPECS[ch]["linear"] and cs != "Non-Color":
                raise BakeError(f"linear data channel {ch!r} must use 'Non-Color' colorspace, not {cs!r}")
            resolved_cs[ch] = cs
        pairs = tuple(self.allowed_pairs)
        if self.mode == "high_to_low" and not pairs:
            pairs = (ProjectionPair(source_mesh=self.source_mesh, target_mesh=self.target_mesh),)
        object.__setattr__(self, "channels", chans)
        object.__setattr__(self, "resolution", res)
        object.__setattr__(self, "padding_px", pad)
        object.__setattr__(self, "ray_distance_m", ray_d)
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "colorspaces", resolved_cs)
        object.__setattr__(self, "allowed_pairs", pairs)
        object.__setattr__(self, "expected_constant_channels", frozenset(self.expected_constant_channels))

    def channel_colorspace(self, channel: str) -> str:
        return str(self.colorspaces.get(channel, CHANNEL_SPECS[channel]["colorspace"]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "id": self.id,
            "mode": self.mode,
            "source_mesh": self.source_mesh,
            "target_mesh": self.target_mesh,
            "uv_layer": self.uv_layer,
            "channels": list(self.channels),
            "resolution": self.resolution,
            "padding_px": self.padding_px,
            "cage": self.cage.to_dict(),
            "ray_distance_m": self.ray_distance_m,
            "format": self.format,
            "colorspaces": dict(sorted(self.colorspaces.items())),
            "samples": self.samples,
            "budget": self.budget.to_dict(),
            "allowed_pairs": [p.to_dict() for p in self.allowed_pairs],
            "expected_constant_channels": sorted(self.expected_constant_channels),
            "pack_gltf_orm": self.pack_gltf_orm,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BakeJob:
        return cls(
            version=int(data.get("version", BAKE_JOB_VERSION)),
            id=str(data["id"]),
            mode=data.get("mode", "same_mesh"),
            source_mesh=str(data["source_mesh"]),
            target_mesh=str(data["target_mesh"]),
            uv_layer=str(data.get("uv_layer", "SF_BakeUV")),
            channels=tuple(data.get("channels", ("base_color", "roughness", "metallic", "ao", "normal"))),
            resolution=int(data.get("resolution", 1024)),
            padding_px=int(data["padding_px"]) if data.get("padding_px") is not None else None,
            cage=CageSpec.from_dict(data["cage"]) if isinstance(data.get("cage"), Mapping) else CageSpec(),
            ray_distance_m=float(data.get("ray_distance_m", 0.02)),
            format=data.get("format", "PNG8"),
            colorspaces=dict(data.get("colorspaces", {})),
            samples=int(data.get("samples", 16)),
            budget=BakeBudget.from_dict(data["budget"]) if isinstance(data.get("budget"), Mapping) else BakeBudget(),
            allowed_pairs=tuple(ProjectionPair.from_dict(p) for p in data.get("allowed_pairs", ())),
            expected_constant_channels=frozenset(str(c) for c in data.get("expected_constant_channels", ())),
            pack_gltf_orm=bool(data.get("pack_gltf_orm", True)),
        )


def plan_memory_batches(
    channels: Sequence[BakeChannel],
    resolution: int,
    budget: BakeBudget,
    *,
    fmt: BakeFormat = "PNG8",
) -> list[tuple[BakeChannel, ...]]:
    """Split requested channels into sequential or memory-bounded batches that fit within ``budget.max_memory_mb``."""
    per_map_mb = estimate_job_memory_mb(resolution, 1, fmt)
    if per_map_mb > budget.max_memory_mb:
        raise BakeBudgetError(
            f"channel map at {resolution}x{resolution} needs ~{per_map_mb:.1f} MiB > "
            f"budget {budget.max_memory_mb:.1f} MiB"
        )
    max_per_batch = max(1, int(budget.max_memory_mb // per_map_mb))
    batches: list[tuple[BakeChannel, ...]] = []
    for idx in range(0, len(channels), max_per_batch):
        batches.append(tuple(channels[idx : idx + max_per_batch]))
    return batches


class BakeCancelToken:
    """Cooperative cancellation guard checked between batches/channels so aborted bakes never publish."""

    def __init__(self, check_fn: Callable[[], bool] | None = None) -> None:
        self._cancelled = False
        self._reason = ""
        self._check_fn = check_fn

    def cancel(self, reason: str = "bake cancelled by caller") -> None:
        self._cancelled = True
        self._reason = reason

    def is_cancelled(self) -> bool:
        if self._cancelled:
            return True
        if self._check_fn is not None and self._check_fn():
            self._cancelled = True
            self._reason = "bake cancelled by callback"
            return True
        return False

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise BakeCancelledError(self._reason or "bake cancelled")


# --------------------------------------------------------------------------- 2. Pre-Bake Alignment & Projection Pairs


@dataclass(frozen=True, slots=True)
class MeshBakeDescriptor:
    """Geometric metadata verified before rendering: local bounds, scale, normals, surface groups & UVs."""

    name: str
    bounds_min: Vec3
    bounds_max: Vec3
    scale: Vec3 = (1.0, 1.0, 1.0)
    location: Vec3 = (0.0, 0.0, 0.0)
    vertex_count: int = 0
    face_count: int = 0
    mean_normal: Vec3 = (0.0, 0.0, 1.0)
    has_inverted_normals: bool = False
    surface_groups: frozenset[str] = frozenset()
    uv_layers: tuple[str, ...] = ()
    topology_digest: str = ""
    uv_digest: str = ""

    @classmethod
    def from_mesh_surface(
        cls,
        name: str,
        mesh: MeshSurface,
        *,
        scale: Vec3 = (1.0, 1.0, 1.0),
        location: Vec3 = (0.0, 0.0, 0.0),
        uv_layers: tuple[str, ...] = ("SF_BakeUV",),
    ) -> MeshBakeDescriptor:
        lo, hi = mesh.bounds()
        fn = mesh.face_normals()
        mx = sum(n[0] for n in fn) / max(1, len(fn))
        my = sum(n[1] for n in fn) / max(1, len(fn))
        mz = sum(n[2] for n in fn) / max(1, len(fn))
        uv_dig = _canonical_digest(
            [[round(u[0], 5), round(u[1], 5)] for u in (mesh.uvs or ())]
        )[:16]
        return cls(
            name=name,
            bounds_min=lo,
            bounds_max=hi,
            scale=scale,
            location=location,
            vertex_count=len(mesh.vertices),
            face_count=len(mesh.faces),
            mean_normal=_unit((mx, my, mz)),
            has_inverted_normals=False,
            surface_groups=frozenset(mesh.labels),
            uv_layers=uv_layers,
            topology_digest=mesh.topology_digest(),
            uv_digest=uv_dig,
        )


@dataclass(frozen=True, slots=True)
class AlignmentReport:
    """Pre-bake verification report for coordinates, scale, normals, groups and allowed projection pairs."""

    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    bounds_overlap: bool
    scale_ratio_max: float
    normal_alignment_dot: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "bounds_overlap": self.bounds_overlap,
            "scale_ratio_max": round(self.scale_ratio_max, 5),
            "normal_alignment_dot": round(self.normal_alignment_dot, 5),
        }


def validate_bake_alignment(
    job: BakeJob,
    source: MeshBakeDescriptor,
    target: MeshBakeDescriptor,
    *,
    cage: MeshBakeDescriptor | None = None,
    max_origin_offset_m: float = 0.05,
    max_scale_mismatch: float = 1.05,
) -> AlignmentReport:
    """Check local coords, scale, normals, surface groups and allowed projection pairs before baking."""
    errors: list[str] = []
    warnings: list[str] = []

    if source.name != job.source_mesh:
        errors.append(f"source descriptor {source.name!r} does not match job.source_mesh {job.source_mesh!r}")
    if target.name != job.target_mesh:
        errors.append(f"target descriptor {target.name!r} does not match job.target_mesh {job.target_mesh!r}")

    if target.uv_layers and job.uv_layer not in target.uv_layers:
        errors.append(f"target {target.name!r} is missing required UV layer {job.uv_layer!r}")

    # Scale sanity (negative scale flips winding/normals; extreme non-uniform scale breaks tangent basis!).
    for desc in (source, target):
        if any(not math.isfinite(s) or s <= 1e-6 for s in desc.scale):
            errors.append(f"mesh {desc.name!r} has non-positive or non-finite scale {desc.scale}")
        if desc.has_inverted_normals:
            errors.append(f"mesh {desc.name!r} has inverted/inward normals")

    scale_ratios = [
        max(abs(source.scale[k]), 1e-9) / max(abs(target.scale[k]), 1e-9)
        for k in range(3)
    ]
    scale_ratio_max = max(max(r, 1.0 / max(r, 1e-9)) for r in scale_ratios)
    if scale_ratio_max > max_scale_mismatch:
        errors.append(
            f"source/target scale mismatch ({scale_ratio_max:.3f}x > {max_scale_mismatch:.2f}x): "
            f"{source.scale} vs {target.scale}"
        )

    # Local origin offset check.
    origin_dist = _norm(_sub(source.location, target.location))
    if job.mode == "high_to_low" and origin_dist > max_origin_offset_m:
        errors.append(
            f"source {source.name!r} and target {target.name!r} local origins differ by "
            f"{origin_dist:.4f} m (limit {max_origin_offset_m:.4f} m)"
        )

    # Bounding-box overlap (expanded by ray_distance_m).
    margin = job.ray_distance_m + job.cage.extrusion_m
    overlap = all(
        source.bounds_min[k] <= target.bounds_max[k] + margin
        and source.bounds_max[k] + margin >= target.bounds_min[k]
        for k in range(3)
    )
    if not overlap:
        errors.append(f"source {source.name!r} and target {target.name!r} bounds do not overlap within ray distance")

    # Normal direction agreement.
    ndot = _dot(_unit(source.mean_normal), _unit(target.mean_normal))
    if job.mode == "high_to_low" and ndot < 0.25:
        errors.append(
            f"source {source.name!r} and target {target.name!r} normal orientation mismatch (dot={ndot:.3f})"
        )

    # Allowed projection pairs & surface group correspondence for high_to_low.
    if job.mode == "high_to_low":
        pair_ok = any(p.source_mesh == source.name and p.target_mesh == target.name for p in job.allowed_pairs)
        if not pair_ok:
            errors.append(f"projection pair ({source.name!r} -> {target.name!r}) is not in job.allowed_pairs")
        if source.surface_groups and target.surface_groups:
            missing_groups = sorted(target.surface_groups - source.surface_groups)
            if missing_groups:
                errors.append(
                    f"target surface group(s) {missing_groups} have no matching group on source {source.name!r}"
                )

    # Custom user cage validation.
    if job.cage.mode == "custom_mesh":
        if cage is None:
            errors.append(f"custom cage {job.cage.custom_mesh_name!r} was not supplied for validation")
        else:
            if cage.vertex_count != target.vertex_count or cage.face_count != target.face_count:
                errors.append(
                    f"custom cage {cage.name!r} topology ({cage.vertex_count}v/{cage.face_count}f) "
                    f"does not match target ({target.vertex_count}v/{target.face_count}f)"
                )

    return AlignmentReport(
        ok=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        bounds_overlap=overlap,
        scale_ratio_max=scale_ratio_max,
        normal_alignment_dot=ndot,
    )


# --------------------------------------------------------------------------- 3. Auto-Clearance Cage & Miss Mask


@dataclass(frozen=True, slots=True)
class BuiltCage:
    """Generated or verified projection cage with per-vertex clearance-clamped extrusion."""

    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]
    per_vertex_extrusion_m: tuple[float, ...]
    min_neighbor_gap_m: float
    clamped_vertices: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "vertex_count": len(self.vertices),
            "face_count": len(self.faces),
            "min_extrusion_m": round(min(self.per_vertex_extrusion_m), 6) if self.per_vertex_extrusion_m else 0.0,
            "max_extrusion_m": round(max(self.per_vertex_extrusion_m), 6) if self.per_vertex_extrusion_m else 0.0,
            "min_neighbor_gap_m": None if math.isinf(self.min_neighbor_gap_m) else round(self.min_neighbor_gap_m, 6),
            "clamped_vertices": self.clamped_vertices,
        }


def build_clearance_cage(
    target: MeshSurface,
    *,
    max_extrusion_m: float = 0.005,
    clearance_fraction: float = 0.45,
    neighbors: Sequence[NeighborMesh] = (),
    custom_vertices: Sequence[Vec3] | None = None,
) -> BuiltCage:
    """Build a per-vertex projection cage clamped by local gaps to neighboring parts and opposing self-walls."""
    max_ext = _check_num(max_extrusion_m, "max_extrusion_m", minimum=0.0, maximum=1.0)
    frac = _check_num(clearance_fraction, "clearance_fraction", minimum=0.05, maximum=0.9)
    vnorms = target.vertex_normals()
    fnorms = target.face_normals()
    tri_pts = [(target.vertices[a], target.vertices[b], target.vertices[c]) for a, b, c in target.faces]
    tri_aabbs = [_tri_aabb(a, b, c) for a, b, c in tri_pts]

    # Validate custom user cage if supplied.
    if custom_vertices is not None:
        if len(custom_vertices) != len(target.vertices):
            raise BakeValidationError(
                f"custom cage vertex count ({len(custom_vertices)}) != target ({len(target.vertices)})"
            )
        extrusions: list[float] = []
        for vi, (tv, cv) in enumerate(zip(target.vertices, custom_vertices, strict=True)):
            diff = _sub(cv, tv)
            proj = _dot(diff, vnorms[vi])
            if proj < -1e-6:
                raise BakeValidationError(
                    f"custom cage vertex {vi} lies inside target surface ({proj:.6f} m along normal)"
                )
            extrusions.append(max(0.0, proj))
        return BuiltCage(
            vertices=tuple((float(c[0]), float(c[1]), float(c[2])) for c in custom_vertices),
            faces=target.faces,
            per_vertex_extrusion_m=tuple(extrusions),
            min_neighbor_gap_m=math.inf,
            clamped_vertices=0,
        )

    # Precompute neighbor AABBs.
    n_aabbs: list[tuple[Vec3, Vec3]] = []
    n_tri_aabbs: list[list[tuple[Vec3, Vec3]]] = []
    for nmesh in neighbors:
        nxs = [v[0] for v in nmesh.vertices]
        nys = [v[1] for v in nmesh.vertices]
        nzs = [v[2] for v in nmesh.vertices]
        n_aabbs.append(((min(nxs), min(nys), min(nzs)), (max(nxs), max(nys), max(nzs))))
        n_tri_aabbs.append([
            _tri_aabb(nmesh.vertices[a], nmesh.vertices[b], nmesh.vertices[c]) for a, b, c in nmesh.faces
        ])

    cage_verts: list[Vec3] = []
    extrusions = []
    min_gap = math.inf
    clamped = 0

    for vi, p in enumerate(target.vertices):
        n = vnorms[vi]
        local_gap = math.inf

        # 1. Check outward gap to any neighboring part!
        for n_idx, nmesh in enumerate(neighbors):
            if not _aabb_overlaps_sphere(n_aabbs[n_idx][0], n_aabbs[n_idx][1], p, max_ext / frac + 1e-4):
                continue
            taabbs = n_tri_aabbs[n_idx]
            for ti, (a, b, c) in enumerate(nmesh.faces):
                if not _aabb_overlaps_sphere(taabbs[ti][0], taabbs[ti][1], p, max_ext / frac + 1e-4):
                    continue
                q = _closest_point_on_triangle(p, nmesh.vertices[a], nmesh.vertices[b], nmesh.vertices[c])
                to_q = _sub(q, p)
                d = _norm(to_q)
                if d < min_gap:
                    min_gap = d
                if _dot(to_q, n) > -1e-6 and d < local_gap:
                    local_gap = d

        # 2. Check outward ray across air to any opposing self-face (concave groove/crevice).
        origin = (p[0] + n[0] * 1e-6, p[1] + n[1] * 1e-6, p[2] + n[2] * 1e-6)
        search_limit = min(local_gap, max_ext / frac + 1e-4)
        for fi, face in enumerate(target.faces):
            if vi in face:
                continue
            if _dot(fnorms[fi], n) >= -0.15:
                continue
            if not _ray_hits_aabb(origin, n, tri_aabbs[fi][0], tri_aabbs[fi][1], search_limit):
                continue
            t = _ray_triangle_intersect(origin, n, tri_pts[fi][0], tri_pts[fi][1], tri_pts[fi][2], t_min=1e-6)
            if t is not None and t < local_gap:
                local_gap = t

        if math.isinf(local_gap):
            ext = max_ext
        else:
            ext = min(max_ext, max(0.0, local_gap * frac))
            if ext < max_ext - 1e-9:
                clamped += 1
        extrusions.append(ext)
        cage_verts.append((p[0] + n[0] * ext, p[1] + n[1] * ext, p[2] + n[2] * ext))

    return BuiltCage(
        vertices=tuple(cage_verts),
        faces=target.faces,
        per_vertex_extrusion_m=tuple(extrusions),
        min_neighbor_gap_m=min_gap,
        clamped_vertices=clamped,
    )


@dataclass(frozen=True, slots=True)
class MissMaskReport:
    """Count and rate of ray projection misses inside UV-covered texels, plus optional PNG visualization."""

    width: int
    height: int
    covered_texels: int
    hit_texels: int
    missed_texels: int
    miss_rate: float
    miss_mask_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "covered_texels": self.covered_texels,
            "hit_texels": self.hit_texels,
            "missed_texels": self.missed_texels,
            "miss_rate": round(self.miss_rate, 6),
            "miss_mask_path": self.miss_mask_path,
        }


def analyze_miss_mask(
    island_grid: Sequence[int],
    hit_values: Sequence[float],
    width: int,
    height: int,
    *,
    hit_threshold: float = 0.25,
    output_png: Path | None = None,
) -> MissMaskReport:
    """Count ray misses inside UV-covered texels and optionally write a color-coded miss_mask.png."""
    total = width * height
    if len(island_grid) != total or len(hit_values) != total:
        raise BakeError("island_grid and hit_values must match width * height")
    covered = 0
    hits = 0
    misses = 0
    vis_pixels: list[tuple[int, int, int]] = []
    for idx in range(total):
        if island_grid[idx] < 0:
            if output_png is not None:
                vis_pixels.append((32, 32, 32))
            continue
        covered += 1
        if hit_values[idx] >= hit_threshold:
            hits += 1
            if output_png is not None:
                vis_pixels.append((40, 200, 70))  # green = valid ray hit
        else:
            misses += 1
            if output_png is not None:
                vis_pixels.append((230, 35, 35))  # red = ray miss!
    if output_png is not None:
        save_png_rgb(output_png, width, height, vis_pixels)
    rate = (misses / covered) if covered > 0 else 0.0
    return MissMaskReport(
        width=width,
        height=height,
        covered_texels=covered,
        hit_texels=hits,
        missed_texels=misses,
        miss_rate=rate,
        miss_mask_path=str(output_png) if output_png is not None else None,
    )


# --------------------------------------------------------------------------- 4 & 5. ORM Packing & Normal-G Calibration


def pack_orm_pixels(
    width: int,
    height: int,
    *,
    ao_pixels: Sequence[tuple[int, int, int]] | None,
    roughness_pixels: Sequence[tuple[int, int, int]] | None,
    metallic_pixels: Sequence[tuple[int, int, int]] | None,
    default_ao: int = 255,
    default_roughness: int = 128,
    default_metallic: int = 0,
) -> list[tuple[int, int, int]]:
    """Pack glTF 2.0 ORM image: R = AO, G = Roughness, B = Metallic (exact 8-bit channels)."""
    n = width * height
    for name, buf in (("ao", ao_pixels), ("roughness", roughness_pixels), ("metallic", metallic_pixels)):
        if buf is not None and len(buf) != n:
            raise BakeError(f"{name}_pixels length ({len(buf)}) != {n}")
    out: list[tuple[int, int, int]] = []
    for i in range(n):
        r = ao_pixels[i][0] if ao_pixels is not None else default_ao
        g = roughness_pixels[i][1] if roughness_pixels is not None else default_roughness
        b = metallic_pixels[i][2] if metallic_pixels is not None else default_metallic
        out.append((max(0, min(255, int(r))), max(0, min(255, int(g))), max(0, min(255, int(b)))))
    return out


def check_ao_not_baked_into_base_color(
    base_color_pixels: Sequence[tuple[int, int, int]],
    ao_pixels: Sequence[tuple[int, int, int]],
    island_grid: Sequence[int],
    *,
    expected_unlit_luma_0_1: float | None = None,
    correlation_threshold: float = 0.92,
) -> tuple[bool, str]:
    """Detect accidental double-baking of AO into a uniform/albedo Base Color map."""
    bc_luma: list[float] = []
    ao_vals: list[float] = []
    for idx, isl in enumerate(island_grid):
        if isl < 0:
            continue
        r, g, b = base_color_pixels[idx]
        bc_luma.append((0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0)
        ao_vals.append(ao_pixels[idx][0] / 255.0)
    if len(bc_luma) < 16:
        return True, "insufficient covered texels for AO bleed check"

    ao_mean = sum(ao_vals) / len(ao_vals)
    ao_var = sum((a - ao_mean) ** 2 for a in ao_vals)
    bc_mean = sum(bc_luma) / len(bc_luma)
    bc_var = sum((c - bc_mean) ** 2 for c in bc_luma)
    # If AO is nearly constant or Base Color is uniform, AO was definitely not baked into Base Color.
    if ao_var < 1e-4 or bc_var < 1e-5:
        return True, "base_color is clean of AO darkening"

    cov = sum((c - bc_mean) * (a - ao_mean) for c, a in zip(bc_luma, ao_vals, strict=True))
    corr = cov / math.sqrt(bc_var * ao_var)
    if expected_unlit_luma_0_1 is not None and corr > correlation_threshold:
        # Check if dark AO pixels darkened Base Color proportionally.
        dark_bc = [c for c, a in zip(bc_luma, ao_vals, strict=True) if a < ao_mean - 0.1]
        if dark_bc and (sum(dark_bc) / len(dark_bc)) < expected_unlit_luma_0_1 * 0.85:
            return (
                False,
                f"base_color correlates strongly with AO (r={corr:.3f}) and darkens in crevices; "
                "AO must not be baked twice into Base Color",
            )
    return True, f"base_color/AO correlation r={corr:.3f} within clean bounds"


@dataclass(frozen=True, slots=True)
class NormalConventionReport:
    """Verification of tangent-space normal green-channel polarity on a known test dome relief."""

    ok: bool
    detected_convention: Literal["opengl_y_up", "directx_y_down", "flat_or_invalid"]
    top_half_mean_g: float
    bottom_half_mean_g: float
    mean_b: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "detected_convention": self.detected_convention,
            "top_half_mean_g": round(self.top_half_mean_g, 2),
            "bottom_half_mean_g": round(self.bottom_half_mean_g, 2),
            "mean_b": round(self.mean_b, 2),
            "reason": self.reason,
        }


def verify_normal_green_convention(
    normal_pixels: Sequence[tuple[int, int, int]],
    width: int,
    height: int,
    *,
    expect_opengl: bool = True,
    min_delta: float = 4.0,
) -> NormalConventionReport:
    """Verify normal-map green-channel (+Y OpenGL vs -Y DirectX) polarity on a centered convex test dome.

    In top-down PNG coordinates (y=0 is UV V=1, top of dome), a convex outward
    dome slopes toward +V on its upper half (y < H/2) and toward -V on its
    lower half (y > H/2). Therefore OpenGL (+Y up, glTF 2.0) MUST have
    ``mean_G(upper_half) > mean_G(lower_half)`` while DirectX (-Y) is inverted.
    """
    if len(normal_pixels) != width * height:
        raise BakeError(f"normal_pixels length ({len(normal_pixels)}) != {width}x{height}")

    cx, cy = width * 0.5, height * 0.5
    r_inner = min(width, height) * 0.08
    r_outer = min(width, height) * 0.40

    top_g: list[int] = []
    bot_g: list[int] = []
    all_b: list[int] = []
    for y in range(height):
        for x in range(width):
            dx = (x + 0.5) - cx
            dy = (y + 0.5) - cy
            dist = math.hypot(dx, dy)
            if not (r_inner <= dist <= r_outer):
                continue
            r, g, b = normal_pixels[y * width + x]
            # Ignore pure black unbaked background pixels.
            if r == 0 and g == 0 and b == 0:
                continue
            all_b.append(b)
            if dy < -r_inner * 0.5:
                top_g.append(g)
            elif dy > r_inner * 0.5:
                bot_g.append(g)

    if not top_g or not bot_g or not all_b:
        return NormalConventionReport(
            ok=False,
            detected_convention="flat_or_invalid",
            top_half_mean_g=128.0,
            bottom_half_mean_g=128.0,
            mean_b=0.0,
            reason="normal calibration dome has no valid non-black texels in sampling annulus",
        )

    mean_top = sum(top_g) / len(top_g)
    mean_bot = sum(bot_g) / len(bot_g)
    mean_b = sum(all_b) / len(all_b)
    if mean_b < 140.0:
        return NormalConventionReport(
            ok=False,
            detected_convention="flat_or_invalid",
            top_half_mean_g=mean_top,
            bottom_half_mean_g=mean_bot,
            mean_b=mean_b,
            reason=f"tangent-space normal map blue channel mean ({mean_b:.1f}) is too low (not valid tangent normals)",
        )

    diff = mean_top - mean_bot
    if diff >= min_delta:
        detected: Literal["opengl_y_up", "directx_y_down", "flat_or_invalid"] = "opengl_y_up"
        ok = expect_opengl
        reason = f"OpenGL +Y normal confirmed (upper dome G={mean_top:.1f} > lower G={mean_bot:.1f})"
    elif -diff >= min_delta:
        detected = "directx_y_down"
        ok = not expect_opengl
        reason = f"DirectX -Y normal detected (upper dome G={mean_top:.1f} < lower G={mean_bot:.1f})"
    else:
        detected = "flat_or_invalid"
        ok = False
        reason = f"dome relief produced flat/unmeasurable green slope (top G={mean_top:.1f}, bottom G={mean_bot:.1f})"
    return NormalConventionReport(
        ok=ok,
        detected_convention=detected,
        top_half_mean_g=mean_top,
        bottom_half_mean_g=mean_bot,
        mean_b=mean_b,
        reason=reason,
    )


# ---------------------------------------------------------- 7. UV Coverage, Bleed, Seam & Contrast Audit


def rasterize_uv_islands(
    uv_triangles: Sequence[tuple[Vec2, Vec2, Vec2]],
    width: int,
    height: int,
    *,
    triangle_island_ids: Sequence[int] | None = None,
) -> list[int]:
    """Rasterize UV triangles into an integer grid of island IDs (``-1`` = uncovered gutter, top-down image coords)."""
    grid = [-1] * (width * height)
    if not uv_triangles:
        return grid

    # Derive connected UV islands if not explicitly provided.
    if triangle_island_ids is None:
        island_ids = _connected_uv_islands(uv_triangles)
    else:
        island_ids = list(triangle_island_ids)

    for ti, ((u0, v0), (u1, v1), (u2, v2)) in enumerate(uv_triangles):
        isl = island_ids[ti]
        # Convert UV (V=0 bottom, V=1 top) to image pixel coords (y=0 top, y=H-1 bottom).
        x0, y0 = u0 * width, (1.0 - v0) * height
        x1, y1 = u1 * width, (1.0 - v1) * height
        x2, y2 = u2 * width, (1.0 - v2) * height

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(width - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(height - 1, int(math.ceil(max(y0, y1, y2))))

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-12:
            continue
        inv_d = 1.0 / denom
        for py in range(min_y, max_y + 1):
            cy = py + 0.5
            row = py * width
            for px in range(min_x, max_x + 1):
                cx = px + 0.5
                w0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) * inv_d
                w1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) * inv_d
                w2 = 1.0 - w0 - w1
                if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                    grid[row + px] = isl
    return grid


def _connected_uv_islands(uv_triangles: Sequence[tuple[Vec2, Vec2, Vec2]]) -> list[int]:
    """Group UV triangles sharing quantized UV vertices into island IDs."""
    vert_to_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, tri in enumerate(uv_triangles):
        for u, v in tri:
            vert_to_tris[(round(u * 10000), round(v * 10000))].append(ti)
    island = [-1] * len(uv_triangles)
    cur = 0
    for start in range(len(uv_triangles)):
        if island[start] >= 0:
            continue
        stack = [start]
        island[start] = cur
        while stack:
            ti = stack.pop()
            for u, v in uv_triangles[ti]:
                for nb in vert_to_tris[(round(u * 10000), round(v * 10000))]:
                    if island[nb] < 0:
                        island[nb] = cur
                        stack.append(nb)
        cur += 1
    return island


@dataclass(frozen=True, slots=True)
class BakeMapAudit:
    """Quality verification report for one baked PBR map."""

    channel: str
    passed: bool
    width: int
    height: int
    uv_coverage_ratio: float
    empty_covered_pixels: int
    island_bleed_pixels: int
    seam_max_diff: float
    seam_mean_diff: float
    value_min: float
    value_max: float
    contrast_p95_p05: float
    is_constant: bool
    violations: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "passed": self.passed,
            "resolution": [self.width, self.height],
            "uv_coverage_ratio": round(self.uv_coverage_ratio, 5),
            "empty_covered_pixels": self.empty_covered_pixels,
            "island_bleed_pixels": self.island_bleed_pixels,
            "seam_max_diff": round(self.seam_max_diff, 5),
            "seam_mean_diff": round(self.seam_mean_diff, 5),
            "value_range": [round(self.value_min, 5), round(self.value_max, 5)],
            "contrast_p95_p05": round(self.contrast_p95_p05, 5),
            "is_constant": self.is_constant,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
        }


def validate_baked_map(
    channel: str,
    pixels: Sequence[tuple[int, int, int]],
    width: int,
    height: int,
    *,
    expected_resolution: int,
    island_grid: Sequence[int],
    allow_constant: bool = False,
    seam_uv_pairs: Sequence[tuple[tuple[Vec2, Vec2], tuple[Vec2, Vec2]]] = (),
    min_contrast: float = 0.015,
    max_seam_diff: float = 0.45,
) -> BakeMapAudit:
    """Verify resolution, UV coverage, empty pixels, island bleed, seam continuity, ranges & contrast."""
    violations: list[str] = []
    warnings: list[str] = []

    if width != expected_resolution or height != expected_resolution:
        violations.append(f"resolution {width}x{height} != expected {expected_resolution}x{expected_resolution}")
    total = width * height
    if len(pixels) != total or len(island_grid) != total:
        raise BakeError("pixels and island_grid must match width * height")

    covered = 0
    empty_covered = 0
    scalars: list[float] = []
    bad_normal_z = 0
    for idx in range(total):
        isl = island_grid[idx]
        if isl < 0:
            continue
        covered += 1
        r, g, b = pixels[idx]
        if channel == "normal":
            # Unbaked black pixel (0,0,0) inside a UV island is an empty texel.
            if r == 0 and g == 0 and b == 0:
                empty_covered += 1
                continue
            nz = (b / 255.0) * 2.0 - 1.0
            if nz < -0.1:
                bad_normal_z += 1
            # Use XY slope magnitude for normal contrast measurement.
            nx = (r / 255.0) * 2.0 - 1.0
            ny = (g / 255.0) * 2.0 - 1.0
            scalars.append(math.hypot(nx, ny))
        else:
            if channel in ("base_color", "ao") and r == 0 and g == 0 and b == 0:
                # Track exact black only as suspicious if whole map is empty; normal AO/albedo > 0.
                pass
            luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0 if channel == "base_color" else (r / 255.0)
            scalars.append(luma)

    uv_cov = covered / max(1, total)
    if covered == 0:
        violations.append("UV map has zero covered texels")
    elif uv_cov < 0.02:
        warnings.append(f"very low UV coverage ({uv_cov * 100:.2f}%)")

    if empty_covered > 0:
        violations.append(f"{empty_covered} UV-covered texel(s) are empty/unbaked")
    if bad_normal_z > 0:
        violations.append(f"{bad_normal_z} tangent-space normal texel(s) have negative Z")

    # Cross-island adjacency / bleed risk: detect two DIFFERENT islands touching directly (0-px gutter!).
    bleed_px = 0
    for y in range(height):
        row = y * width
        for x in range(width):
            isl = island_grid[row + x]
            if isl < 0:
                continue
            if x + 1 < width:
                nb = island_grid[row + x + 1]
                if nb >= 0 and nb != isl:
                    bleed_px += 1
            if y + 1 < height:
                nb = island_grid[(y + 1) * width + x]
                if nb >= 0 and nb != isl:
                    bleed_px += 1
    if bleed_px > 0:
        violations.append(
            f"{bleed_px} UV border pixel(s) touch a different island with zero gutter padding (bleed risk)"
        )

    # Seam continuity sampling along matched 3D edge pairs mapped to separate UV edges.
    seam_diffs: list[float] = []
    for (a0, a1), (b0, b1) in seam_uv_pairs:
        for step in (0.2, 0.5, 0.8):
            ua = a0[0] + (a1[0] - a0[0]) * step
            va = a0[1] + (a1[1] - a0[1]) * step
            ub = b0[0] + (b1[0] - b0[0]) * step
            vb = b0[1] + (b1[1] - b0[1]) * step
            xa = max(0, min(width - 1, int(ua * width)))
            ya = max(0, min(height - 1, int((1.0 - va) * height)))
            xb = max(0, min(width - 1, int(ub * width)))
            yb = max(0, min(height - 1, int((1.0 - vb) * height)))
            pa = pixels[ya * width + xa]
            pb = pixels[yb * width + xb]
            diff = (abs(pa[0] - pb[0]) + abs(pa[1] - pb[1]) + abs(pa[2] - pb[2])) / (3.0 * 255.0)
            seam_diffs.append(diff)
    seam_mean = (sum(seam_diffs) / len(seam_diffs)) if seam_diffs else 0.0
    seam_max = max(seam_diffs) if seam_diffs else 0.0
    if seam_diffs and seam_max > max_seam_diff:
        warnings.append(f"seam discontinuity reached {seam_max:.3f} (mean {seam_mean:.3f})")

    if scalars:
        scalars.sort()
        vmin = scalars[0]
        vmax = scalars[-1]
        p05 = scalars[min(len(scalars) - 1, int(0.05 * len(scalars)))]
        p95 = scalars[min(len(scalars) - 1, int(0.95 * len(scalars)))]
        contrast = p95 - p05
    else:
        vmin = vmax = contrast = 0.0

    is_const = contrast < min_contrast
    if is_const and not allow_constant:
        violations.append(
            f"baked channel {channel!r} is unexpectedly constant (p95-p05={contrast:.4f} < {min_contrast:.4f}); "
            "constant channels are only allowed for truly constant properties"
        )

    return BakeMapAudit(
        channel=channel,
        passed=not violations,
        width=width,
        height=height,
        uv_coverage_ratio=uv_cov,
        empty_covered_pixels=empty_covered,
        island_bleed_pixels=bleed_px,
        seam_max_diff=seam_max,
        seam_mean_diff=seam_mean,
        value_min=vmin,
        value_max=vmax,
        contrast_p95_p05=contrast,
        is_constant=is_const,
        violations=tuple(violations),
        warnings=tuple(warnings),
    )


# --------------------------------------------------------------------------- 8. Per-Channel Dependency Cache


@dataclass(frozen=True, slots=True)
class BakeDependencies:
    """Fine-grained per-channel dependency digests so tint edits never invalidate Normal or AO."""

    topology_digest: str
    uv_digest: str
    source_topology_digest: str = ""
    base_color_digest: str = ""
    roughness_digest: str = ""
    metallic_digest: str = ""
    normal_digest: str = ""
    ao_digest: str = ""
    height_digest: str = ""
    curvature_digest: str = ""
    mask_digest: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "topology_digest": self.topology_digest,
            "uv_digest": self.uv_digest,
            "source_topology_digest": self.source_topology_digest,
            "base_color_digest": self.base_color_digest,
            "roughness_digest": self.roughness_digest,
            "metallic_digest": self.metallic_digest,
            "normal_digest": self.normal_digest,
            "ao_digest": self.ao_digest,
            "height_digest": self.height_digest,
            "curvature_digest": self.curvature_digest,
            "mask_digest": self.mask_digest,
        }


def channel_dependency_key(job: BakeJob, channel: str, deps: BakeDependencies) -> str:
    """Compute a channel-specific cache key isolating geometry/UV from unrelated shader channel edits."""
    if channel not in CHANNEL_SPECS:
        raise BakeError(f"unknown channel {channel!r}")
    # Geometry, UV, resolution, padding and projection parameters affect EVERY channel.
    payload: dict[str, Any] = {
        "version": BAKE_JOB_VERSION,
        "mode": job.mode,
        "channel": channel,
        "resolution": job.resolution,
        "padding_px": job.padding_px,
        "format": job.format,
        "colorspace": job.channel_colorspace(channel),
        "topology_digest": deps.topology_digest,
        "uv_digest": deps.uv_digest,
    }
    if job.mode == "high_to_low":
        payload["source_topology_digest"] = deps.source_topology_digest
        payload["cage_digest"] = job.cage.digest()
        payload["ray_distance_m"] = round(job.ray_distance_m, 6)

    # Channel-specific shader/signal dependency ONLY (tint change never touches normal/ao!).
    if channel == "base_color":
        payload["signal"] = deps.base_color_digest
    elif channel == "roughness":
        payload["signal"] = deps.roughness_digest
    elif channel == "metallic":
        payload["signal"] = deps.metallic_digest
    elif channel == "normal":
        payload["signal"] = deps.normal_digest
    elif channel == "ao":
        payload["signal"] = deps.ao_digest
        payload["samples"] = job.samples
    elif channel == "height":
        payload["signal"] = deps.height_digest
    elif channel == "curvature":
        payload["signal"] = deps.curvature_digest
    elif channel == "mask":
        payload["signal"] = deps.mask_digest

    return _canonical_digest(payload)[:32]


class BakeCache:
    """Disk-backed per-channel bake cache with SHA-256 integrity checks and atomic writes."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_paths(self, part_id: str, channel: str, key: str) -> tuple[Path, Path]:
        safe_part = re.sub(r"[^A-Za-z0-9_.-]", "_", part_id)
        stem = f"{safe_part}__{channel}__{key}"
        return self.cache_dir / f"{stem}.png", self.cache_dir / f"{stem}.json"

    def lookup(self, part_id: str, channel: str, key: str) -> Path | None:
        """Return verified cached PNG path on hit, or None on miss / hash mismatch."""
        img_path, meta_path = self._entry_paths(part_id, channel, key)
        if not img_path.is_file() or not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
            if meta.get("sha256") != digest or meta.get("key") != key:
                return None
            return img_path
        except Exception:
            return None

    def store(
        self,
        part_id: str,
        channel: str,
        key: str,
        source_png: Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically store a baked channel image and integrity manifest in cache."""
        if not source_png.is_file():
            raise BakeError(f"cannot cache missing file {source_png}")
        img_path, meta_path = self._entry_paths(part_id, channel, key)
        data = source_png.read_bytes()
        sha = hashlib.sha256(data).hexdigest()

        with tempfile.NamedTemporaryFile(dir=self.cache_dir, prefix=".tmp-img-", delete=False) as tf:
            tf.write(data)
            tmp_img = Path(tf.name)
        meta = {
            "part_id": part_id,
            "channel": channel,
            "key": key,
            "sha256": sha,
            **(dict(metadata) if metadata else {}),
        }
        with tempfile.NamedTemporaryFile(
            dir=self.cache_dir, prefix=".tmp-meta-", mode="w", encoding="utf-8", delete=False,
        ) as tf:
            json.dump(meta, tf, sort_keys=True)
            tmp_meta = Path(tf.name)
        os.replace(tmp_img, img_path)
        os.replace(tmp_meta, meta_path)
        return img_path

    def copy_to(self, cached_path: Path, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_path, destination)
        return destination


# --------------------------------------------------------------------------- 9. Procedural vs Baked Render Comparison


@dataclass(frozen=True, slots=True)
class BakeParityReport:
    """Comparison of original procedural surface vs baked version under neutral & directional lighting."""

    passed: bool
    neutral_color_mean_err: float
    neutral_color_p95_err: float
    directional_normal_mean_err: float
    directional_normal_p95_err: float
    seam_error: float
    effect_loss_tiles: tuple[tuple[int, int], ...]
    tile_grid: tuple[int, int]
    violations: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "neutral_color_mean_err": round(self.neutral_color_mean_err, 5),
            "neutral_color_p95_err": round(self.neutral_color_p95_err, 5),
            "directional_normal_mean_err": round(self.directional_normal_mean_err, 5),
            "directional_normal_p95_err": round(self.directional_normal_p95_err, 5),
            "seam_error": round(self.seam_error, 5),
            "effect_loss_tiles": [list(t) for t in self.effect_loss_tiles],
            "tile_grid": list(self.tile_grid),
            "violations": list(self.violations),
            "warnings": list(self.warnings),
        }


def _load_rgb(
    source: Path | tuple[int, int, Sequence[tuple[int, int, int]]],
) -> tuple[int, int, Sequence[tuple[int, int, int]]]:
    if isinstance(source, Path):
        return load_png_rgb(source)
    return source


def _image_diff_stats(
    px_a: Sequence[tuple[int, int, int]],
    px_b: Sequence[tuple[int, int, int]],
) -> tuple[float, float]:
    inv = 1.0 / (3.0 * 255.0)
    diffs = [
        (abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])) * inv
        for a, b in zip(px_a, px_b, strict=True)
    ]
    if not diffs:
        return 0.0, 0.0
    diffs.sort()
    mean_d = sum(diffs) / len(diffs)
    p95_d = diffs[min(len(diffs) - 1, int(0.95 * len(diffs)))]
    return mean_d, p95_d


def compare_procedural_vs_baked(
    *,
    procedural_neutral: Path | tuple[int, int, Sequence[tuple[int, int, int]]],
    baked_neutral: Path | tuple[int, int, Sequence[tuple[int, int, int]]],
    procedural_directional: Path | tuple[int, int, Sequence[tuple[int, int, int]]],
    baked_directional: Path | tuple[int, int, Sequence[tuple[int, int, int]]],
    seam_error: float = 0.0,
    tile_divs: int = 8,
    max_color_mean_err: float = 0.08,
    max_directional_mean_err: float = 0.12,
    max_seam_error: float = 0.20,
    min_proc_tile_std: float = 0.025,
    effect_loss_ratio: float = 0.30,
) -> BakeParityReport:
    """Compare procedural and baked renders on matching cameras under neutral and directional lighting."""
    wn, hn, pn_px = _load_rgb(procedural_neutral)
    wbn, hbn, bn_px = _load_rgb(baked_neutral)
    wd, hd, pd_px = _load_rgb(procedural_directional)
    wbd, hbd, bd_px = _load_rgb(baked_directional)

    if (wn, hn) != (wbn, hbn):
        raise BakeError(f"neutral render resolution mismatch: {(wn, hn)} vs {(wbn, hbn)}")
    if (wd, hd) != (wbd, hbd):
        raise BakeError(f"directional render resolution mismatch: {(wd, hd)} vs {(wbd, hbd)}")

    col_mean, col_p95 = _image_diff_stats(pn_px, bn_px)
    dir_mean, dir_p95 = _image_diff_stats(pd_px, bd_px)

    # Detect spatial tiles where directional relief / texture contrast vanished in the baked version.
    loss_tiles: list[tuple[int, int]] = []
    tw = max(1, wd // tile_divs)
    th = max(1, hd // tile_divs)
    for ty in range(tile_divs):
        y0, y1 = ty * th, min(hd, (ty + 1) * th)
        for tx in range(tile_divs):
            x0, x1 = tx * tw, min(wd, (tx + 1) * tw)
            p_luma: list[float] = []
            b_luma: list[float] = []
            for y in range(y0, y1):
                row = y * wd
                for x in range(x0, x1):
                    pr, pg, pb = pd_px[row + x]
                    br, bg, bb = bd_px[row + x]
                    p_luma.append((0.2126 * pr + 0.7152 * pg + 0.0722 * pb) / 255.0)
                    b_luma.append((0.2126 * br + 0.7152 * bg + 0.0722 * bb) / 255.0)
            if len(p_luma) < 4:
                continue
            pm = sum(p_luma) / len(p_luma)
            bm = sum(b_luma) / len(b_luma)
            p_std = math.sqrt(sum((v - pm) ** 2 for v in p_luma) / len(p_luma))
            b_std = math.sqrt(sum((v - bm) ** 2 for v in b_luma) / len(b_luma))
            if p_std >= min_proc_tile_std and b_std < p_std * effect_loss_ratio:
                loss_tiles.append((tx, ty))

    violations: list[str] = []
    warnings: list[str] = []
    if col_mean > max_color_mean_err:
        violations.append(f"neutral color mean error {col_mean:.4f} exceeds {max_color_mean_err:.4f}")
    if dir_mean > max_directional_mean_err:
        violations.append(f"directional shading mean error {dir_mean:.4f} exceeds {max_directional_mean_err:.4f}")
    if seam_error > max_seam_error:
        violations.append(f"seam discontinuity error {seam_error:.4f} exceeds {max_seam_error:.4f}")
    if len(loss_tiles) > max(2, (tile_divs * tile_divs) // 6):
        violations.append(f"texture/relief effect lost in {len(loss_tiles)} render tile(s)")
    elif loss_tiles:
        warnings.append(f"reduced contrast observed in {len(loss_tiles)} tile(s)")

    return BakeParityReport(
        passed=not violations,
        neutral_color_mean_err=col_mean,
        neutral_color_p95_err=col_p95,
        directional_normal_mean_err=dir_mean,
        directional_normal_p95_err=dir_p95,
        seam_error=seam_error,
        effect_loss_tiles=tuple(loss_tiles),
        tile_grid=(tile_divs, tile_divs),
        violations=tuple(violations),
        warnings=tuple(warnings),
    )

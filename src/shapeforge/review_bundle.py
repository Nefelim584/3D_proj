"""F26: Unified multi-view evidence bundle (ReviewBundle) for stage-aware visual & geometric review.

Standard library only (plus pure-stdlib helpers from ``shapeforge.microdetail``,
``shapeforge.bake`` and ``shapeforge.assembly_limits``), so host Python and
Blender's bundled Python share the exact same contracts, dependency hashing,
camera locking, focus framing, mask analytics, material audits, VLM packaging,
and per-part evidence report schema.

Core invariants:

* **No stale verdict transfer**: every ``ReviewBundle`` hashes candidate
  geometry, detail level, final instance poses (including roll), materials,
  UVs, baked maps, cameras, lighting, and render/color-management settings.
  Changing final roll, any baked map, or a camera invalidates the affected
  evidence and rejects verdict transfer with :class:`VerdictTransferError`.
* **Stage-appropriate fidelity**: ``blockout`` uses cheap projections,
  ``primary`` uses the real mesh with neutral clay, ``secondary`` adds
  auto-framed close-ups of changed regions/joints/seams/thin walls/DetailLedger,
  and ``micro`` evaluates final materials and baked export under locked neutral
  exposure and grazing light.
* **Locked cameras across revisions**: standard views (``front``, ``side``,
  ``top``, ``three_quarter``, plus ``back``/``bottom`` when needed) share a
  :class:`CameraLock` anchored to a single reference envelope so revisions are
  compared at identical scale and framing — never normalized per frame.
* **Separate passes & strict ID-color isolation**: ``color``,
  ``neutral_geometry``, ``silhouette``, ``depth``, ``normal``, ``instance_id``,
  and ``material_id`` are separate artifacts. Using diagnostic ID passes to
  evaluate real color raises :class:`DiagnosticColorMisuseError`.
* **Mask-driven coverage & adaptive views**: visible pixel area, occlusion
  ratio, and feature size in pixels are measured from masks; insufficient
  coverage either triggers an extra view within :class:`ViewBudget` or records
  explicit ``missing_evidence``.
* **Separated shader vs lit material review**: pre-lighting shader parameters
  and post-lighting neutral/grazing appearance are audited separately under
  locked color management (``exposure=0.0``, ``look="None"``).
* **VLM-safe packaging with untouched originals**: originals are always saved
  at full resolution for manual inspection; small features and close-ups are
  never shrunk into unreadable collages.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import struct
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from shapeforge.assembly_limits import MAX_RENDER_PIXELS, MAX_RENDER_SIDE
from shapeforge.bake import save_png_gray16
from shapeforge.microdetail import (
    CameraSpec,
    MeshSurface,
    Vec3,
    _add,
    _cross,
    _dot,
    _mul,
    _norm,
    _ray_triangle_intersect,
    _sub,
    _tangent_basis,
    _unit,
    load_png_rgb,
    pixels_per_meter,
    save_png_rgb,
)

__all__ = [
    "DIAGNOSTIC_ONLY_PASSES",
    "REAL_COLOR_PASSES",
    "STANDARD_BASE_VIEWS",
    "STANDARD_OPTIONAL_VIEWS",
    "CameraLock",
    "ColorManagementSpec",
    "DiagnosticColorMisuseError",
    "EvidenceDependencies",
    "EvidenceValidityReport",
    "FeatureCoverageSummary",
    "FocusTarget",
    "FramedFocusPair",
    "InstanceVisibilityMetrics",
    "LightingSpec",
    "LitAppearanceAudit",
    "MaterialEvidenceSummary",
    "PartEvidenceReport",
    "PassArtifact",
    "RenderPassKind",
    "ReviewBundle",
    "ReviewBundleError",
    "ReviewCamera",
    "ReviewStage",
    "ReviewVerdict",
    "ScaleAnnotation",
    "ShaderParameterAudit",
    "StageRenderPolicy",
    "VerdictTransferError",
    "ViewBudget",
    "ViewEvidence",
    "VlmCallPacket",
    "VlmEvidencePackage",
    "VlmImageItem",
    "VlmProfile",
    "analyze_view_masks",
    "annotate_closeup_scalebar",
    "annotate_context_roi",
    "assert_verdict_transferable",
    "audit_lit_appearance",
    "audit_shader_parameters",
    "build_camera_lock",
    "build_part_reports",
    "build_standard_views",
    "compute_dependencies",
    "compute_scene_dependencies",
    "deterministic_id_color",
    "evaluate_coverage",
    "extract_focus_targets",
    "load_png_gray16",
    "load_review_bundle",
    "package_for_vlm",
    "plan_adaptive_extra_views",
    "plan_focus_views",
    "render_blockout_bundle",
    "require_real_color_evidence",
    "select_standard_view_names",
    "stage_policy",
    "transform_mesh_to_world",
    "validate_verdict_against",
    "write_review_bundle",
]

ReviewStage = Literal["blockout", "primary", "secondary", "micro"]
RenderPassKind = Literal[
    "color",
    "grazing_color",
    "baked_color",
    "neutral_geometry",
    "silhouette",
    "depth",
    "normal",
    "instance_id",
    "material_id",
]
FocusKind = Literal["joint", "seam", "thin_wall", "detail_feature", "changed_region"]
ViewKind = Literal["standard", "extra_coverage", "closeup", "grazing_closeup"]
CoverageStatus = Literal["covered", "insufficient_extra_view_added", "missing_evidence"]
VerdictStatus = Literal["approved", "rejected", "unverified", "needs_revision"]

REVIEW_STAGES: tuple[ReviewStage, ...] = ("blockout", "primary", "secondary", "micro")
ALL_RENDER_PASSES: tuple[RenderPassKind, ...] = (
    "color",
    "grazing_color",
    "baked_color",
    "neutral_geometry",
    "silhouette",
    "depth",
    "normal",
    "instance_id",
    "material_id",
)
REAL_COLOR_PASSES: frozenset[str] = frozenset({"color", "grazing_color", "baked_color"})
DIAGNOSTIC_ONLY_PASSES: frozenset[str] = frozenset({
    "neutral_geometry",
    "silhouette",
    "depth",
    "normal",
    "instance_id",
    "material_id",
})
STANDARD_BASE_VIEWS: tuple[str, ...] = ("front", "side", "top", "three_quarter")
STANDARD_OPTIONAL_VIEWS: tuple[str, ...] = ("back", "bottom")

_VIEW_DIRECTIONS: dict[str, tuple[Vec3, Vec3]] = {
    # (direction FROM target TOWARD camera, camera up vector)
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "side": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "side_left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "three_quarter": ((0.65, -0.85, 0.50), (0.0, 0.0, 1.0)),
    "three_quarter_back": ((-0.65, 0.85, 0.50), (0.0, 0.0, 1.0)),
    "three_quarter_left": ((-0.65, -0.85, 0.50), (0.0, 0.0, 1.0)),
    "three_quarter_bottom": ((0.65, -0.85, -0.45), (0.0, 0.0, 1.0)),
}

# Precomputed high-contrast distinct palette (distance >= 48 from black and each other).
_BASE_ID_PALETTE: tuple[tuple[int, int, int], ...] = (
    (224, 64, 64),
    (64, 192, 96),
    (64, 128, 240),
    (240, 192, 48),
    (192, 64, 224),
    (48, 208, 224),
    (240, 128, 48),
    (160, 224, 64),
    (224, 80, 160),
    (112, 96, 240),
    (64, 224, 160),
    (240, 160, 128),
    (144, 176, 240),
    (208, 160, 64),
    (176, 112, 192),
    (96, 160, 96),
)


class ReviewBundleError(ValueError):
    """Base error for F26 review bundle validation, rendering, or evidence checks."""


class VerdictTransferError(ReviewBundleError):
    """Raised when attempting to carry a review verdict onto a different revision or stale evidence."""


class DiagnosticColorMisuseError(ReviewBundleError):
    """Raised when diagnostic ID or non-color passes are supplied to evaluate real color/finish."""


# ------------------------------------------------------------------ Utilities


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _round_vec(v: Sequence[float], digits: int = 6) -> list[float]:
    return [round(float(c), digits) for c in v]


def _check_vec3(value: Sequence[float], label: str) -> Vec3:
    if len(value) != 3:
        raise ReviewBundleError(f"{label} must have 3 elements")
    out: list[float] = []
    for c in value:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(float(c)):
            raise ReviewBundleError(f"{label} must contain finite numbers")
        out.append(float(c))
    return (out[0], out[1], out[2])


def _check_pos_float(value: Any, label: str, *, minimum: float = 1e-9, maximum: float = 1e6) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ReviewBundleError(f"{label} must be a finite number")
    val = float(value)
    if not (minimum <= val <= maximum):
        raise ReviewBundleError(f"{label} must be in [{minimum:g}, {maximum:g}], got {val}")
    return val


def _euler_xyz_deg_to_matrix(rot_deg: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    """Return 3x3 rotation matrix rows for Blender XYZ Euler angles in degrees."""
    rx, ry, rz = (math.radians(a) for a in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Rz @ Ry @ Rx
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx
    return ((r00, r01, r02), (r10, r11, r12), (r20, r21, r22))


def _mat3_vec(m: tuple[Vec3, Vec3, Vec3], v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def transform_mesh_to_world(
    surface: MeshSurface,
    *,
    location: Vec3 = (0.0, 0.0, 0.0),
    rotation_deg: Vec3 = (0.0, 0.0, 0.0),
    scale: Vec3 = (1.0, 1.0, 1.0),
    pivot: Vec3 = (0.0, 0.0, 0.0),
) -> MeshSurface:
    """Transform a part-local ``MeshSurface`` into world space with full XYZ rotation (including roll)."""
    rot = _euler_xyz_deg_to_matrix(rotation_deg)
    verts: list[Vec3] = []
    for vx, vy, vz in surface.vertices:
        sx = (vx - pivot[0]) * scale[0]
        sy = (vy - pivot[1]) * scale[1]
        sz = (vz - pivot[2]) * scale[2]
        rx, ry, rz = _mat3_vec(rot, (sx, sy, sz))
        verts.append((rx + location[0], ry + location[1], rz + location[2]))
    return MeshSurface(vertices=tuple(verts), faces=surface.faces, labels=surface.labels)


def deterministic_id_color(index: int) -> tuple[int, int, int]:
    """Return a deterministic, non-black, high-contrast RGB code for 1-based ``index``."""
    if index < 1:
        raise ReviewBundleError("ID color index must be >= 1 (0 is reserved for background)")
    if index <= len(_BASE_ID_PALETTE):
        return _BASE_ID_PALETTE[index - 1]
    # Spaced 6x6x6 grid on levels [40, 82, 124, 166, 208, 250] skipping base-palette collisions.
    levels = (40, 82, 124, 166, 208, 250)
    k = index - len(_BASE_ID_PALETTE) - 1
    r = levels[(k * 7 + 1) % 6]
    g = levels[((k // 6) * 5 + 2) % 6]
    b = levels[((k // 36) * 3 + 4) % 6]
    return (r, g, b)


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int] | None:
    s = hex_str.strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return None


def _srgb_luma(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def load_png_gray16(path: Path) -> tuple[int, int, list[int]]:
    """Decode a 16-bit grayscale (or 8-bit grayscale) PNG into ``(width, height, samples_0_65535)``."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ReviewBundleError(f"{path} is not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if color_type != 0 or bit_depth not in (8, 16):
        raise ReviewBundleError(f"{path}: expected grayscale 8/16-bit PNG, got bit_depth={bit_depth} type={color_type}")
    raw = zlib.decompress(bytes(idat))
    bpp = 2 if bit_depth == 16 else 1
    stride = width * bpp
    out = bytearray(height * stride)
    for y in range(height):
        flt = raw[y * (stride + 1)]
        row = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        dst = y * stride
        prev = (y - 1) * stride
        for i in range(stride):
            a = out[dst + i - bpp] if i >= bpp else 0
            b = out[prev + i] if y > 0 else 0
            c = out[prev + i - bpp] if (y > 0 and i >= bpp) else 0
            val = row[i]
            if flt == 0:
                recon = val
            elif flt == 1:
                recon = (val + a) & 0xFF
            elif flt == 2:
                recon = (val + b) & 0xFF
            elif flt == 3:
                recon = (val + ((a + b) >> 1)) & 0xFF
            elif flt == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon = (val + pr) & 0xFF
            else:
                raise ReviewBundleError(f"unsupported PNG filter {flt}")
            out[dst + i] = recon
    if bit_depth == 16:
        samples = [struct.unpack(">H", out[2 * k : 2 * k + 2])[0] for k in range(width * height)]
    else:
        samples = [v * 257 for v in out]
    return width, height, samples


# --------------------------------------------------------- 1. Core Contracts


@dataclass(frozen=True, slots=True)
class ColorManagementSpec:
    """Locked display/view-transform/exposure settings for reproducible material inspection."""

    display_device: str = "sRGB"
    view_transform: str = "AgX"
    look: str = "None"
    exposure: float = 0.0
    gamma: float = 1.0

    def __post_init__(self) -> None:
        if not self.display_device:
            raise ReviewBundleError("color_management.display_device must be non-empty")
        if not self.view_transform:
            raise ReviewBundleError("color_management.view_transform must be non-empty")
        if isinstance(self.exposure, bool) or not math.isfinite(float(self.exposure)):
            raise ReviewBundleError("color_management.exposure must be finite")
        if not (-10.0 <= float(self.exposure) <= 10.0):
            raise ReviewBundleError("color_management.exposure must be within [-10, 10]")
        if isinstance(self.gamma, bool) or not (0.1 <= float(self.gamma) <= 5.0):
            raise ReviewBundleError("color_management.gamma must be within [0.1, 5.0]")
        object.__setattr__(self, "exposure", float(self.exposure))
        object.__setattr__(self, "gamma", float(self.gamma))

    @property
    def is_neutral_calibrated(self) -> bool:
        return (
            self.display_device == "sRGB"
            and self.look in ("None", "")
            and abs(self.exposure) <= 1e-6
            and abs(self.gamma - 1.0) <= 1e-6
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_device": self.display_device,
            "view_transform": self.view_transform,
            "look": self.look,
            "exposure": self.exposure,
            "gamma": self.gamma,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ColorManagementSpec:
        return cls(
            display_device=str(data.get("display_device", "sRGB")),
            view_transform=str(data.get("view_transform", "AgX")),
            look=str(data.get("look", "None")),
            exposure=float(data.get("exposure", 0.0)),
            gamma=float(data.get("gamma", 1.0)),
        )


@dataclass(frozen=True, slots=True)
class EvidenceDependencies:
    """Cryptographic dependency tuple binding a ReviewBundle and any verdict to one exact revision."""

    candidate_digest: str
    detail_level: ReviewStage
    poses_digest: str
    materials_digest: str
    uv_digest: str
    cameras_digest: str
    lighting_digest: str
    render_settings_digest: str
    bake_maps_digest: str = ""

    def __post_init__(self) -> None:
        if self.detail_level not in REVIEW_STAGES:
            raise ReviewBundleError(f"invalid detail_level {self.detail_level!r}")
        for field_name in (
            "candidate_digest",
            "poses_digest",
            "materials_digest",
            "uv_digest",
            "cameras_digest",
            "lighting_digest",
            "render_settings_digest",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ReviewBundleError(f"EvidenceDependencies.{field_name} must be a non-empty digest")

    @property
    def bundle_digest(self) -> str:
        return _canonical_digest(self.to_dict())

    def diff(self, other: EvidenceDependencies) -> dict[str, tuple[str, str]]:
        changed: dict[str, tuple[str, str]] = {}
        for key in (
            "candidate_digest",
            "detail_level",
            "poses_digest",
            "materials_digest",
            "uv_digest",
            "cameras_digest",
            "lighting_digest",
            "render_settings_digest",
            "bake_maps_digest",
        ):
            a = str(getattr(self, key))
            b = str(getattr(other, key))
            if a != b:
                changed[key] = (a, b)
        return changed

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_digest": self.candidate_digest,
            "detail_level": self.detail_level,
            "poses_digest": self.poses_digest,
            "materials_digest": self.materials_digest,
            "uv_digest": self.uv_digest,
            "cameras_digest": self.cameras_digest,
            "lighting_digest": self.lighting_digest,
            "render_settings_digest": self.render_settings_digest,
            "bake_maps_digest": self.bake_maps_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceDependencies:
        return cls(
            candidate_digest=str(data["candidate_digest"]),
            detail_level=data["detail_level"],
            poses_digest=str(data["poses_digest"]),
            materials_digest=str(data["materials_digest"]),
            uv_digest=str(data["uv_digest"]),
            cameras_digest=str(data["cameras_digest"]),
            lighting_digest=str(data["lighting_digest"]),
            render_settings_digest=str(data["render_settings_digest"]),
            bake_maps_digest=str(data.get("bake_maps_digest", "")),
        )


@dataclass(frozen=True, slots=True)
class LightingSpec:
    """Explicit lighting rig configuration recorded inside bundle dependencies."""

    rig: Literal["THREE_POINT", "GRAZING", "STUDIO_NEUTRAL"] = "THREE_POINT"
    params: dict[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {"rig": self.rig, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LightingSpec:
        rig = str(data.get("rig", "THREE_POINT"))
        if rig not in ("THREE_POINT", "GRAZING", "STUDIO_NEUTRAL"):
            raise ReviewBundleError(f"unsupported lighting rig {rig!r}")
        params = dict(data.get("params") or {})
        return cls(rig=rig, params=params)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class CameraLock:
    """Fixed reference envelope so standard views keep identical framing and scale across revisions."""

    reference_bounds_min: Vec3
    reference_bounds_max: Vec3
    reference_center: Vec3
    reference_radius_m: float
    fixed_ortho_scale_m: float
    fixed_distance_m: float
    focal_length_mm: float = 50.0
    sensor_width_mm: float = 36.0
    resolution_x: int = 512
    resolution_y: int = 512
    margin_factor: float = 1.28

    def __post_init__(self) -> None:
        lo = _check_vec3(self.reference_bounds_min, "camera_lock.reference_bounds_min")
        hi = _check_vec3(self.reference_bounds_max, "camera_lock.reference_bounds_max")
        ctr = _check_vec3(self.reference_center, "camera_lock.reference_center")
        if any(lo[i] > hi[i] for i in range(3)):
            raise ReviewBundleError("camera_lock bounds_min must be <= bounds_max")
        object.__setattr__(self, "reference_bounds_min", lo)
        object.__setattr__(self, "reference_bounds_max", hi)
        object.__setattr__(self, "reference_center", ctr)
        object.__setattr__(
            self, "reference_radius_m", _check_pos_float(self.reference_radius_m, "reference_radius_m")
        )
        object.__setattr__(
            self, "fixed_ortho_scale_m", _check_pos_float(self.fixed_ortho_scale_m, "fixed_ortho_scale_m")
        )
        object.__setattr__(
            self, "fixed_distance_m", _check_pos_float(self.fixed_distance_m, "fixed_distance_m")
        )
        object.__setattr__(
            self, "focal_length_mm", _check_pos_float(self.focal_length_mm, "focal_length_mm", minimum=5.0)
        )
        object.__setattr__(
            self, "sensor_width_mm", _check_pos_float(self.sensor_width_mm, "sensor_width_mm", minimum=5.0)
        )
        if not (16 <= self.resolution_x <= MAX_RENDER_SIDE and 16 <= self.resolution_y <= MAX_RENDER_SIDE):
            raise ReviewBundleError("camera_lock resolution out of allowed range")
        if self.resolution_x * self.resolution_y > MAX_RENDER_PIXELS:
            raise ReviewBundleError("camera_lock exceeds MAX_RENDER_PIXELS")

    @property
    def lock_digest(self) -> str:
        return _canonical_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_bounds_min": _round_vec(self.reference_bounds_min),
            "reference_bounds_max": _round_vec(self.reference_bounds_max),
            "reference_center": _round_vec(self.reference_center),
            "reference_radius_m": round(self.reference_radius_m, 6),
            "fixed_ortho_scale_m": round(self.fixed_ortho_scale_m, 6),
            "fixed_distance_m": round(self.fixed_distance_m, 6),
            "focal_length_mm": round(self.focal_length_mm, 4),
            "sensor_width_mm": round(self.sensor_width_mm, 4),
            "resolution_x": self.resolution_x,
            "resolution_y": self.resolution_y,
            "margin_factor": round(self.margin_factor, 4),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CameraLock:
        return cls(
            reference_bounds_min=_check_vec3(data["reference_bounds_min"], "reference_bounds_min"),
            reference_bounds_max=_check_vec3(data["reference_bounds_max"], "reference_bounds_max"),
            reference_center=_check_vec3(data["reference_center"], "reference_center"),
            reference_radius_m=float(data["reference_radius_m"]),
            fixed_ortho_scale_m=float(data["fixed_ortho_scale_m"]),
            fixed_distance_m=float(data["fixed_distance_m"]),
            focal_length_mm=float(data.get("focal_length_mm", 50.0)),
            sensor_width_mm=float(data.get("sensor_width_mm", 36.0)),
            resolution_x=int(data.get("resolution_x", 512)),
            resolution_y=int(data.get("resolution_y", 512)),
            margin_factor=float(data.get("margin_factor", 1.28)),
        )


@dataclass(frozen=True, slots=True)
class ReviewCamera:
    """Explicit camera definition shared across host projection, Blender rendering, and hashing."""

    view_id: str
    kind: ViewKind
    projection: Literal["PERSP", "ORTHO"]
    location: Vec3
    target: Vec3
    up: Vec3 = (0.0, 0.0, 1.0)
    focal_length_mm: float = 50.0
    sensor_width_mm: float = 36.0
    ortho_scale_m: float | None = None
    resolution_x: int = 512
    resolution_y: int = 512
    clip_start: float = 0.001
    clip_end: float = 1000.0
    locked_scale: bool = True
    focus_target_id: str | None = None
    context_view_id: str | None = None

    def __post_init__(self) -> None:
        if not self.view_id:
            raise ReviewBundleError("ReviewCamera.view_id must be non-empty")
        loc = _check_vec3(self.location, f"camera[{self.view_id}].location")
        tgt = _check_vec3(self.target, f"camera[{self.view_id}].target")
        if _norm(_sub(tgt, loc)) <= 1e-6:
            raise ReviewBundleError(f"camera[{self.view_id}] location and target must be distinct")
        object.__setattr__(self, "location", loc)
        object.__setattr__(self, "target", tgt)
        object.__setattr__(self, "up", _unit(_check_vec3(self.up, f"camera[{self.view_id}].up")))
        if self.projection == "ORTHO":
            _check_pos_float(self.ortho_scale_m, f"camera[{self.view_id}].ortho_scale_m")
        _check_pos_float(self.focal_length_mm, f"camera[{self.view_id}].focal_length_mm", minimum=1.0)
        _check_pos_float(self.clip_start, f"camera[{self.view_id}].clip_start", minimum=1e-5, maximum=10.0)
        _check_pos_float(self.clip_end, f"camera[{self.view_id}].clip_end", minimum=0.05, maximum=100_000.0)
        if not (16 <= self.resolution_x <= MAX_RENDER_SIDE and 16 <= self.resolution_y <= MAX_RENDER_SIDE):
            raise ReviewBundleError(f"camera[{self.view_id}] resolution out of range")
        if self.resolution_x * self.resolution_y > MAX_RENDER_PIXELS:
            raise ReviewBundleError(f"camera[{self.view_id}] exceeds MAX_RENDER_PIXELS")

    def to_camera_spec(self) -> CameraSpec:
        return CameraSpec(
            location=self.location,
            target=self.target,
            up=self.up,
            focal_length_mm=self.focal_length_mm,
            sensor_width_mm=self.sensor_width_mm,
            resolution_x=self.resolution_x,
            resolution_y=self.resolution_y,
        )

    def basis(self) -> tuple[Vec3, Vec3, Vec3]:
        return self.to_camera_spec().basis()

    def blender_rotation_deg(self) -> tuple[float, float, float]:
        return self.to_camera_spec().blender_rotation_deg()

    def distance_to_target(self) -> float:
        return _norm(_sub(self.target, self.location))

    def fov_width_m_at(self, distance_m: float | None = None) -> float:
        if self.projection == "ORTHO":
            assert self.ortho_scale_m is not None
            return self.ortho_scale_m
        d = self.distance_to_target() if distance_m is None else max(1e-6, distance_m)
        return d * (self.sensor_width_mm / self.focal_length_mm)

    def pixels_per_meter_at(self, distance_m: float | None = None) -> float:
        if self.projection == "ORTHO":
            assert self.ortho_scale_m is not None
            return self.resolution_x / max(1e-9, self.ortho_scale_m)
        d = self.distance_to_target() if distance_m is None else max(1e-6, distance_m)
        return pixels_per_meter(
            d,
            focal_length_mm=self.focal_length_mm,
            sensor_width_mm=self.sensor_width_mm,
            render_width_px=self.resolution_x,
        )

    def project_point(self, point: Vec3) -> tuple[float, float, float] | None:
        """Project 3D point to ``(px, py, depth_m)`` under either PERSP or ORTHO."""
        right, cam_up, forward = self.basis()
        rel = _sub(point, self.location)
        depth = _dot(rel, forward)
        if depth <= 1e-6:
            return None
        x_cam = _dot(rel, right)
        y_cam = _dot(rel, cam_up)
        if self.projection == "ORTHO":
            assert self.ortho_scale_m is not None
            ppm = max(self.resolution_x, self.resolution_y) / self.ortho_scale_m
            px = 0.5 * self.resolution_x + x_cam * ppm
            py = 0.5 * self.resolution_y - y_cam * ppm
            return (px, py, depth)
        return self.to_camera_spec().project_point(point)

    def to_daemon_camera_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "location": list(self.location),
            "rotation": list(self.blender_rotation_deg()),
            "focal_length": self.focal_length_mm,
            "clip_start": self.clip_start,
        }
        if self.projection == "ORTHO" and self.ortho_scale_m is not None:
            params["ortho_scale"] = self.ortho_scale_m
        return {"type": self.projection, "params": params}

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "kind": self.kind,
            "projection": self.projection,
            "location": _round_vec(self.location),
            "target": _round_vec(self.target),
            "up": _round_vec(self.up),
            "rotation_deg": _round_vec(self.blender_rotation_deg(), 4),
            "focal_length_mm": round(self.focal_length_mm, 4),
            "sensor_width_mm": round(self.sensor_width_mm, 4),
            "ortho_scale_m": round(self.ortho_scale_m, 6) if self.ortho_scale_m is not None else None,
            "resolution_x": self.resolution_x,
            "resolution_y": self.resolution_y,
            "clip_start": round(self.clip_start, 6),
            "clip_end": round(self.clip_end, 4),
            "locked_scale": self.locked_scale,
            "focus_target_id": self.focus_target_id,
            "context_view_id": self.context_view_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewCamera:
        return cls(
            view_id=str(data["view_id"]),
            kind=data["kind"],
            projection=data["projection"],
            location=_check_vec3(data["location"], "location"),
            target=_check_vec3(data["target"], "target"),
            up=_check_vec3(data.get("up", (0.0, 0.0, 1.0)), "up"),
            focal_length_mm=float(data.get("focal_length_mm", 50.0)),
            sensor_width_mm=float(data.get("sensor_width_mm", 36.0)),
            ortho_scale_m=float(data["ortho_scale_m"]) if data.get("ortho_scale_m") is not None else None,
            resolution_x=int(data.get("resolution_x", 512)),
            resolution_y=int(data.get("resolution_y", 512)),
            clip_start=float(data.get("clip_start", 0.001)),
            clip_end=float(data.get("clip_end", 1000.0)),
            locked_scale=bool(data.get("locked_scale", True)),
            focus_target_id=str(data["focus_target_id"]) if data.get("focus_target_id") else None,
            context_view_id=str(data["context_view_id"]) if data.get("context_view_id") else None,
        )


@dataclass(frozen=True, slots=True)
class ViewBudget:
    """Hard render and extra-view budget for evidence collection."""

    max_total_views: int = 16
    max_extra_views: int = 4
    max_focus_targets: int = 6
    max_total_pixels: int = 32_000_000

    def __post_init__(self) -> None:
        if self.max_total_views < 1 or self.max_extra_views < 0 or self.max_focus_targets < 0:
            raise ReviewBundleError("ViewBudget counts must be non-negative (max_total_views >= 1)")
        if self.max_total_pixels < 65_536:
            raise ReviewBundleError("ViewBudget.max_total_pixels must be >= 65536")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_total_views": self.max_total_views,
            "max_extra_views": self.max_extra_views,
            "max_focus_targets": self.max_focus_targets,
            "max_total_pixels": self.max_total_pixels,
        }


@dataclass(frozen=True, slots=True)
class StageRenderPolicy:
    """Explicit stage fidelity policy mapping Blockout / Primary / Secondary / Micro."""

    stage: ReviewStage
    engine: str
    default_resolution: tuple[int, int]
    samples: int
    denoise: bool
    use_ortho_standard_views: bool
    passes: tuple[RenderPassKind, ...]
    use_final_materials: bool
    use_baked_export: bool
    include_focus_closeups: bool
    focus_kinds: tuple[FocusKind, ...]
    include_grazing_light: bool
    color_management: ColorManagementSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "engine": self.engine,
            "default_resolution": list(self.default_resolution),
            "samples": self.samples,
            "denoise": self.denoise,
            "use_ortho_standard_views": self.use_ortho_standard_views,
            "passes": list(self.passes),
            "use_final_materials": self.use_final_materials,
            "use_baked_export": self.use_baked_export,
            "include_focus_closeups": self.include_focus_closeups,
            "focus_kinds": list(self.focus_kinds),
            "include_grazing_light": self.include_grazing_light,
            "color_management": self.color_management.to_dict(),
        }


def stage_policy(stage: ReviewStage) -> StageRenderPolicy:
    """Return the canonical rendering and evidence policy for ``stage``."""
    neutral_cm = ColorManagementSpec(display_device="sRGB", view_transform="AgX", look="None", exposure=0.0, gamma=1.0)
    if stage == "blockout":
        return StageRenderPolicy(
            stage="blockout",
            engine="SOFTWARE",
            default_resolution=(384, 384),
            samples=1,
            denoise=False,
            use_ortho_standard_views=True,
            passes=("neutral_geometry", "silhouette", "depth", "instance_id"),
            use_final_materials=False,
            use_baked_export=False,
            include_focus_closeups=False,
            focus_kinds=(),
            include_grazing_light=False,
            color_management=ColorManagementSpec(
                display_device="sRGB", view_transform="Standard", look="None", exposure=0.0, gamma=1.0,
            ),
        )
    if stage == "primary":
        return StageRenderPolicy(
            stage="primary",
            engine="CYCLES",
            default_resolution=(512, 512),
            samples=24,
            denoise=True,
            use_ortho_standard_views=False,
            passes=("neutral_geometry", "silhouette", "depth", "normal", "instance_id"),
            use_final_materials=False,
            use_baked_export=False,
            include_focus_closeups=True,
            focus_kinds=("joint", "thin_wall"),
            include_grazing_light=False,
            color_management=neutral_cm,
        )
    if stage == "secondary":
        return StageRenderPolicy(
            stage="secondary",
            engine="CYCLES",
            default_resolution=(640, 640),
            samples=32,
            denoise=True,
            use_ortho_standard_views=False,
            passes=("neutral_geometry", "silhouette", "depth", "normal", "instance_id", "material_id"),
            use_final_materials=False,
            use_baked_export=False,
            include_focus_closeups=True,
            focus_kinds=("changed_region", "joint", "seam", "thin_wall", "detail_feature"),
            include_grazing_light=True,
            color_management=neutral_cm,
        )
    if stage == "micro":
        return StageRenderPolicy(
            stage="micro",
            engine="CYCLES",
            default_resolution=(768, 768),
            samples=48,
            denoise=True,
            use_ortho_standard_views=False,
            passes=(
                "color",
                "grazing_color",
                "neutral_geometry",
                "silhouette",
                "depth",
                "normal",
                "instance_id",
                "material_id",
            ),
            use_final_materials=True,
            use_baked_export=True,
            include_focus_closeups=True,
            focus_kinds=("detail_feature", "seam", "joint", "thin_wall", "changed_region"),
            include_grazing_light=True,
            color_management=neutral_cm,
        )
    raise ReviewBundleError(f"unsupported review stage {stage!r}")


# ------------------------------------------- 2. Dependency Hashing & Verdict Guard


def compute_dependencies(
    *,
    candidate_data: Any,
    detail_level: ReviewStage,
    poses_data: Any,
    materials_data: Any,
    uv_data: Any,
    cameras: Sequence[ReviewCamera],
    lighting: Sequence[LightingSpec] | Mapping[str, LightingSpec],
    render_settings: Mapping[str, Any],
    baked_maps: Mapping[str, Path | bytes | str] | None = None,
    baked_glb_path: Path | None = None,
) -> EvidenceDependencies:
    """Compute canonical SHA-256 digests across every dependency dimension."""
    cam_payload = [c.to_dict() for c in sorted(cameras, key=lambda c: c.view_id)]
    if isinstance(lighting, Mapping):
        light_payload: Any = {k: lighting[k].to_dict() for k in sorted(lighting)}
    else:
        light_payload = [item.to_dict() for item in lighting]

    bake_hash_entries: dict[str, str] = {}
    if baked_maps:
        for map_key in sorted(baked_maps):
            val = baked_maps[map_key]
            if isinstance(val, Path):
                bake_hash_entries[map_key] = _file_sha256(val) if val.is_file() else f"missing:{val}"
            elif isinstance(val, bytes):
                bake_hash_entries[map_key] = hashlib.sha256(val).hexdigest()
            else:
                p = Path(str(val))
                bake_hash_entries[map_key] = _file_sha256(p) if p.is_file() else _canonical_digest(str(val))
    if baked_glb_path is not None:
        bake_hash_entries["__glb__"] = (
            _file_sha256(baked_glb_path) if baked_glb_path.is_file() else f"missing:{baked_glb_path}"
        )
    bake_digest = _canonical_digest(bake_hash_entries) if bake_hash_entries else ""

    return EvidenceDependencies(
        candidate_digest=_canonical_digest(candidate_data),
        detail_level=detail_level,
        poses_digest=_canonical_digest(poses_data),
        materials_digest=_canonical_digest(materials_data),
        uv_digest=_canonical_digest(uv_data),
        cameras_digest=_canonical_digest(cam_payload),
        lighting_digest=_canonical_digest(light_payload),
        render_settings_digest=_canonical_digest(render_settings),
        bake_maps_digest=bake_digest,
    )


def compute_scene_dependencies(
    scene_doc: Mapping[str, Any],
    *,
    stage: ReviewStage,
    cameras: Sequence[ReviewCamera],
    lighting: Sequence[LightingSpec] | Mapping[str, LightingSpec],
    render_settings: Mapping[str, Any],
    baked_maps: Mapping[str, Path | bytes | str] | None = None,
    baked_glb_path: Path | None = None,
    detail_ledger: Mapping[str, Any] | None = None,
) -> EvidenceDependencies:
    """Extract canonical digests directly from an AssemblyScene document dictionary.

    Explicitly separates candidate geometry, final instance poses (including
    location and full XYZ rotation/roll), materials/graphs, UVs/seams, baked
    maps, cameras, lighting, and render/color-management parameters.
    """
    parts = list(scene_doc.get("parts") or [])
    candidate_parts = []
    materials_list = []
    uv_list = []
    for part in sorted(parts, key=lambda p: str(p.get("part_id", ""))):
        pid = str(part.get("part_id", ""))
        geom = dict(part.get("geometry") or {})
        geom_without_uv = {
            k: v
            for k, v in geom.items()
            if k not in ("uvs", "bake_uvs", "profile_uvs", "seams", "uv_metadata")
        }
        candidate_parts.append({"part_id": pid, "geometry": geom_without_uv})
        materials_list.append({
            "part_id": pid,
            "material": part.get("material"),
            "material_graph": part.get("material_graph"),
        })
        uv_list.append({
            "part_id": pid,
            "uvs": geom.get("uvs"),
            "bake_uvs": geom.get("bake_uvs"),
            "profile_uvs": geom.get("profile_uvs"),
            "seams": geom.get("seams"),
            "uv_metadata": geom.get("uv_metadata"),
        })

    # Poses explicitly capture final location, rotation (including roll!), and scale for every instance.
    instances = list(scene_doc.get("instances") or [])
    poses_payload = [
        {
            "id": str(inst.get("id", "")),
            "part": str(inst.get("part", "")),
            "location": _round_vec(inst.get("location", [0.0, 0.0, 0.0]), 6),
            "rotation": _round_vec(inst.get("rotation", [0.0, 0.0, 0.0]), 6),
            "scale": _round_vec(inst.get("scale", [1.0, 1.0, 1.0]), 6),
        }
        for inst in sorted(instances, key=lambda i: str(i.get("id", "")))
    ]

    candidate_payload: dict[str, Any] = {
        "plan": scene_doc.get("plan"),
        "parts": candidate_parts,
    }
    if detail_ledger is not None:
        candidate_payload["detail_ledger"] = detail_ledger

    return compute_dependencies(
        candidate_data=candidate_payload,
        detail_level=stage,
        poses_data=poses_payload,
        materials_data=materials_list,
        uv_data=uv_list,
        cameras=cameras,
        lighting=lighting,
        render_settings=render_settings,
        baked_maps=baked_maps,
        baked_glb_path=baked_glb_path,
    )


@dataclass(frozen=True, slots=True)
class ReviewVerdict:
    """A review verdict strictly bound to one ReviewBundle's exact dependency digests."""

    verdict_id: str
    bundle_id: str
    bundle_digest: str
    dependencies: EvidenceDependencies
    status: VerdictStatus
    evidence_digests: dict[str, str]  # view_id (or view_id:pass_kind) -> dependency_digest
    part_ids: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict_id": self.verdict_id,
            "bundle_id": self.bundle_id,
            "bundle_digest": self.bundle_digest,
            "dependencies": self.dependencies.to_dict(),
            "status": self.status,
            "evidence_digests": dict(self.evidence_digests),
            "part_ids": list(self.part_ids),
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewVerdict:
        return cls(
            verdict_id=str(data["verdict_id"]),
            bundle_id=str(data["bundle_id"]),
            bundle_digest=str(data["bundle_digest"]),
            dependencies=EvidenceDependencies.from_dict(data["dependencies"]),
            status=data["status"],
            evidence_digests={str(k): str(v) for k, v in (data.get("evidence_digests") or {}).items()},
            part_ids=tuple(str(p) for p in (data.get("part_ids") or ())),
            reasons=tuple(str(r) for r in (data.get("reasons") or ())),
        )


@dataclass(frozen=True, slots=True)
class EvidenceValidityReport:
    """Result of checking whether a verdict or old evidence remains valid for a new revision."""

    valid: bool
    stale_dependencies: tuple[str, ...]
    stale_views: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "stale_dependencies": list(self.stale_dependencies),
            "stale_views": list(self.stale_views),
            "reasons": list(self.reasons),
        }


def validate_verdict_against(
    verdict: ReviewVerdict,
    current_dependencies: EvidenceDependencies,
    *,
    current_bundle: ReviewBundle | None = None,
) -> EvidenceValidityReport:
    """Verify whether ``verdict`` is valid for ``current_dependencies`` (and optional ``current_bundle``).

    Any change to candidate geometry, detail level, final poses (including roll),
    materials, UVs, baked maps, cameras, lighting, or render settings invalidates
    the verdict so it can NEVER be silently transferred onto another revision.
    """
    stale_deps: list[str] = []
    stale_views: list[str] = []
    reasons: list[str] = []

    if verdict.bundle_digest != verdict.dependencies.bundle_digest:
        stale_deps.append("bundle_digest_tampered")
        reasons.append("verdict.bundle_digest does not match its own recorded dependencies")

    diff = verdict.dependencies.diff(current_dependencies)
    for dep_name, (old_val, new_val) in diff.items():
        stale_deps.append(dep_name)
        reasons.append(f"{dep_name} changed ({old_val[:12]} -> {new_val[:12]})")

    if current_bundle is not None:
        if current_bundle.dependencies.bundle_digest != current_dependencies.bundle_digest:
            stale_deps.append("bundle_mismatch")
            reasons.append("current_bundle dependencies differ from current_dependencies")
        view_map = {v.view_id: v for v in current_bundle.views}
        for key, recorded_digest in sorted(verdict.evidence_digests.items()):
            if ":" in key:
                vid, pkind = key.split(":", 1)
                view = view_map.get(vid)
                if view is None:
                    stale_views.append(key)
                    reasons.append(f"cited view {vid!r} is absent from current bundle")
                    continue
                art = view.passes.get(pkind)
                if art is None:
                    stale_views.append(key)
                    reasons.append(f"cited pass {key!r} is absent from current bundle")
                elif art.dependency_digest != recorded_digest:
                    stale_views.append(key)
                    reasons.append(f"cited pass {key!r} evidence digest changed")
            else:
                view = view_map.get(key)
                if view is None:
                    stale_views.append(key)
                    reasons.append(f"cited view {key!r} is absent from current bundle")
                elif view.dependency_digest != recorded_digest:
                    stale_views.append(key)
                    reasons.append(f"cited view {key!r} evidence digest changed")

    return EvidenceValidityReport(
        valid=not stale_deps and not stale_views,
        stale_dependencies=tuple(stale_deps),
        stale_views=tuple(stale_views),
        reasons=tuple(reasons),
    )


def assert_verdict_transferable(verdict: ReviewVerdict, target_bundle: ReviewBundle) -> EvidenceValidityReport:
    """Forbid transferring ``verdict`` onto ``target_bundle`` unless all dependencies match."""
    report = validate_verdict_against(verdict, target_bundle.dependencies, current_bundle=target_bundle)
    if not report.valid:
        raise VerdictTransferError(
            f"cannot transfer verdict {verdict.verdict_id!r} to bundle {target_bundle.bundle_id!r}: "
            + "; ".join(report.reasons)
        )
    return report


# --------------------------------------- 3. Locked Cameras & Standard Views


def build_camera_lock(
    bounds_min: Vec3,
    bounds_max: Vec3,
    *,
    focal_length_mm: float = 50.0,
    sensor_width_mm: float = 36.0,
    resolution_x: int = 512,
    resolution_y: int = 512,
    margin_factor: float = 1.28,
) -> CameraLock:
    """Create a locked reference framing from a single reference AABB.

    All standard views derived from this lock share identical distance,
    ortho_scale, and target center across revisions so comparisons never drift
    or re-normalize individual frames independently.
    """
    lo = _check_vec3(bounds_min, "bounds_min")
    hi = _check_vec3(bounds_max, "bounds_max")
    center = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]))
    dx, dy, dz = max(1e-4, hi[0] - lo[0]), max(1e-4, hi[1] - lo[1]), max(1e-4, hi[2] - lo[2])
    radius = max(1e-4, 0.5 * math.sqrt(dx * dx + dy * dy + dz * dz))
    ortho_scale = 2.0 * radius * margin_factor

    # Perspective distance so bounding sphere fits inside both horizontal and vertical FOV.
    aspect = resolution_x / max(1.0, float(resolution_y))
    hfov_half = math.atan((0.5 * sensor_width_mm) / focal_length_mm)
    vfov_half = math.atan((0.5 * sensor_width_mm / aspect) / focal_length_mm)
    half_angle = min(hfov_half, vfov_half)
    distance = (radius * margin_factor) / max(1e-4, math.sin(half_angle))

    return CameraLock(
        reference_bounds_min=lo,
        reference_bounds_max=hi,
        reference_center=center,
        reference_radius_m=radius,
        fixed_ortho_scale_m=ortho_scale,
        fixed_distance_m=distance,
        focal_length_mm=focal_length_mm,
        sensor_width_mm=sensor_width_mm,
        resolution_x=resolution_x,
        resolution_y=resolution_y,
        margin_factor=margin_factor,
    )


def select_standard_view_names(
    *,
    include_back: bool = False,
    include_bottom: bool = False,
    focus_targets: Sequence[FocusTarget] = (),
) -> tuple[str, ...]:
    """Select standard views: front, side, top, three_quarter + back/bottom when needed."""
    names = list(STANDARD_BASE_VIEWS)
    need_back = include_back
    need_bottom = include_bottom
    for t in focus_targets:
        if t.normal[1] > 0.55:
            need_back = True
        if t.normal[2] < -0.55:
            need_bottom = True
    if need_back and "back" not in names:
        names.append("back")
    if need_bottom and "bottom" not in names:
        names.append("bottom")
    return tuple(names)


def _camera_from_direction(
    view_id: str,
    direction: Vec3,
    up: Vec3,
    camera_lock: CameraLock,
    *,
    kind: ViewKind = "standard",
    use_ortho: bool = False,
) -> ReviewCamera:
    d_unit = _unit(direction)
    loc = _add(camera_lock.reference_center, _mul(d_unit, camera_lock.fixed_distance_m))
    proj: Literal["PERSP", "ORTHO"] = "ORTHO" if use_ortho else "PERSP"
    clip_start = min(0.001, max(1e-4, camera_lock.fixed_distance_m * 0.01))
    clip_end = max(100.0, camera_lock.fixed_distance_m * 20.0)
    return ReviewCamera(
        view_id=view_id,
        kind=kind,
        projection=proj,
        location=loc,
        target=camera_lock.reference_center,
        up=up,
        focal_length_mm=camera_lock.focal_length_mm,
        sensor_width_mm=camera_lock.sensor_width_mm,
        ortho_scale_m=camera_lock.fixed_ortho_scale_m if proj == "ORTHO" else None,
        resolution_x=camera_lock.resolution_x,
        resolution_y=camera_lock.resolution_y,
        clip_start=clip_start,
        clip_end=clip_end,
        locked_scale=True,
    )


def build_standard_views(
    camera_lock: CameraLock,
    *,
    stage: ReviewStage = "primary",
    include_back: bool = False,
    include_bottom: bool = False,
    focus_targets: Sequence[FocusTarget] = (),
    view_names: Sequence[str] | None = None,
) -> tuple[ReviewCamera, ...]:
    """Build standard multi-view cameras strictly anchored to ``camera_lock``."""
    policy = stage_policy(stage)
    selected = tuple(view_names) if view_names is not None else select_standard_view_names(
        include_back=include_back,
        include_bottom=include_bottom,
        focus_targets=focus_targets,
    )
    out: list[ReviewCamera] = []
    for name in selected:
        if name not in _VIEW_DIRECTIONS:
            raise ReviewBundleError(f"unknown standard view {name!r}")
        direction, up = _VIEW_DIRECTIONS[name]
        # Blockout uses cheap ortho for cardinal views and perspective/ortho for 3/4.
        use_ortho = policy.use_ortho_standard_views and name != "three_quarter"
        out.append(_camera_from_direction(name, direction, up, camera_lock, kind="standard", use_ortho=use_ortho))
    return tuple(out)


# ----------------------------- 4. Auto-Framing Joints, Seams, Thin Walls & DetailLedger


@dataclass(frozen=True, slots=True)
class FocusTarget:
    """An important area (joint, seam, thin wall, DetailLedger feature, changed region) to frame."""

    target_id: str
    kind: FocusKind
    part_ids: tuple[str, ...]
    instance_ids: tuple[str, ...]
    center_m: Vec3
    normal: Vec3
    extent_m: Vec3
    characteristic_size_m: float
    priority: Literal["requested", "necessary", "optional"] = "necessary"
    source_ref: str = ""

    def __post_init__(self) -> None:
        if not self.target_id:
            raise ReviewBundleError("FocusTarget.target_id must be non-empty")
        object.__setattr__(self, "center_m", _check_vec3(self.center_m, f"target[{self.target_id}].center_m"))
        object.__setattr__(self, "normal", _unit(_check_vec3(self.normal, f"target[{self.target_id}].normal")))
        ext = _check_vec3(self.extent_m, f"target[{self.target_id}].extent_m")
        object.__setattr__(self, "extent_m", (max(1e-4, abs(ext[0])), max(1e-4, abs(ext[1])), max(1e-4, abs(ext[2]))))
        object.__setattr__(
            self,
            "characteristic_size_m",
            _check_pos_float(
                self.characteristic_size_m, f"target[{self.target_id}].characteristic_size_m", minimum=1e-5,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "kind": self.kind,
            "part_ids": list(self.part_ids),
            "instance_ids": list(self.instance_ids),
            "center_m": _round_vec(self.center_m),
            "normal": _round_vec(self.normal),
            "extent_m": _round_vec(self.extent_m),
            "characteristic_size_m": round(self.characteristic_size_m, 6),
            "priority": self.priority,
            "source_ref": self.source_ref,
        }


@dataclass(frozen=True, slots=True)
class ScaleAnnotation:
    """Metric scale calibration accompanying every zoomed close-up frame."""

    distance_m: float
    fov_width_m: float
    fov_height_m: float
    pixels_per_meter: float
    mm_per_pixel: float
    zoom_factor_vs_context: float
    scale_bar_m: float
    scale_bar_px: int
    scale_bar_label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance_m": round(self.distance_m, 5),
            "fov_width_m": round(self.fov_width_m, 5),
            "fov_height_m": round(self.fov_height_m, 5),
            "pixels_per_meter": round(self.pixels_per_meter, 2),
            "mm_per_pixel": round(self.mm_per_pixel, 4),
            "zoom_factor_vs_context": round(self.zoom_factor_vs_context, 2),
            "scale_bar_m": round(self.scale_bar_m, 6),
            "scale_bar_px": self.scale_bar_px,
            "scale_bar_label": self.scale_bar_label,
        }


@dataclass(frozen=True, slots=True)
class FramedFocusPair:
    """Paired context overview (with projected ROI box) + zoomed close-up with scale annotation."""

    target: FocusTarget
    context_view_id: str
    context_roi_px: tuple[int, int, int, int]  # (x0, y0, x1, y1) in context frame
    closeup_camera: ReviewCamera
    scale: ScaleAnnotation

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.to_dict(),
            "context_view_id": self.context_view_id,
            "context_roi_px": list(self.context_roi_px),
            "closeup_view_id": self.closeup_camera.view_id,
            "closeup_camera": self.closeup_camera.to_dict(),
            "scale": self.scale.to_dict(),
        }


def _choose_scale_bar(fov_width_m: float, res_x: int) -> tuple[float, int, str]:
    """Pick a clean 1/2/5 * 10^k metric scale bar spanning ~18–32% of image width."""
    target_m = fov_width_m * 0.24
    best_m = 0.001
    best_err = math.inf
    for exp in range(-4, 2):
        for mult in (1.0, 2.0, 5.0):
            cand = mult * (10.0**exp)
            px = (cand / max(1e-9, fov_width_m)) * res_x
            if px < 20.0 or px > res_x * 0.42:
                continue
            err = abs(math.log(cand / max(1e-9, target_m)))
            if err < best_err:
                best_err = err
                best_m = cand
    bar_px = max(16, min(int(res_x * 0.42), round((best_m / max(1e-9, fov_width_m)) * res_x)))
    if best_m >= 1.0:
        label = f"{best_m:g} m"
    elif best_m >= 0.01:
        label = f"{best_m * 1000.0:g} mm"
    elif best_m >= 0.001:
        label = f"{best_m * 1000.0:g} mm"
    else:
        label = f"{best_m * 1000.0:.2f} mm"
    return best_m, bar_px, label


def _estimate_thin_wall_target(
    instance_id: str,
    part_id: str,
    surface: MeshSurface,
    *,
    thin_threshold_m: float = 0.012,
) -> FocusTarget | None:
    """Locate the thinnest opposing-wall section of ``surface`` if below ``thin_threshold_m``."""
    lo, hi = surface.bounds()
    spans = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    min_axis = min(range(3), key=lambda a: spans[a])
    # First check direct opposing ray distance from face centroids (sampled up to 64 faces for speed).
    n_faces = len(surface.faces)
    if n_faces == 0:
        return None
    step = max(1, n_faces // 64)
    face_normals = surface.face_normals()
    best_thick = math.inf
    best_pt: Vec3 | None = None
    best_n: Vec3 | None = None
    for fi in range(0, n_faces, step):
        i0, i1, i2 = surface.faces[fi]
        v0, v1, v2 = surface.vertices[i0], surface.vertices[i1], surface.vertices[i2]
        centroid = ((v0[0] + v1[0] + v2[0]) / 3.0, (v0[1] + v1[1] + v2[1]) / 3.0, (v0[2] + v1[2] + v2[2]) / 3.0)
        fn = face_normals[fi]
        inward = (-fn[0], -fn[1], -fn[2])
        origin = _add(centroid, _mul(inward, 1e-5))
        for fj, (j0, j1, j2) in enumerate(surface.faces):
            if fj == fi:
                continue
            if _dot(face_normals[fj], fn) > -0.65:
                continue
            t = _ray_triangle_intersect(
                origin, inward, surface.vertices[j0], surface.vertices[j1], surface.vertices[j2]
            )
            if t is not None and 1e-5 < t < best_thick:
                best_thick = t
                best_pt = centroid
                best_n = fn

    if best_pt is None or best_n is None:
        if spans[min_axis] > thin_threshold_m:
            return None
        best_thick = max(1e-4, spans[min_axis])
        best_pt = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]))
        axis_vecs: tuple[Vec3, Vec3, Vec3] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        best_n = axis_vecs[min_axis]

    if best_thick > thin_threshold_m:
        return None
    ext_size = max(best_thick * 4.0, min(max(spans) * 0.35, 0.05))
    return FocusTarget(
        target_id=f"thin_wall_{instance_id}",
        kind="thin_wall",
        part_ids=(part_id,),
        instance_ids=(instance_id,),
        center_m=best_pt,
        normal=best_n,
        extent_m=(ext_size, ext_size, ext_size),
        characteristic_size_m=max(1e-4, best_thick),
        priority="necessary",
        source_ref=f"thin_wall:{instance_id}:{best_thick * 1000.0:.2f}mm",
    )


def extract_focus_targets(
    world_instances: Mapping[str, tuple[str, MeshSurface]],
    *,
    seams_by_instance: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    detail_ledger: Mapping[str, Any] | None = None,
    instance_poses: Mapping[str, tuple[Vec3, Vec3, Vec3]] | None = None,  # inst_id -> (loc, rot_deg, pivot)
    changed_regions: Sequence[Mapping[str, Any]] = (),
    contact_tol_m: float = 0.008,
    thin_wall_threshold_m: float = 0.012,
    allowed_kinds: Sequence[FocusKind] | None = None,
) -> tuple[FocusTarget, ...]:
    """Automatically extract joints, UV seams, thin walls, DetailLedger features, and changed regions."""
    allowed = set(allowed_kinds) if allowed_kinds is not None else {
        "joint", "seam", "thin_wall", "detail_feature", "changed_region"
    }
    targets: list[FocusTarget] = []

    # Overall assembly center for outward viewing normal orientation.
    all_lo = [math.inf, math.inf, math.inf]
    all_hi = [-math.inf, -math.inf, -math.inf]
    inst_bounds: dict[str, tuple[Vec3, Vec3]] = {}
    for iid, (_, surf) in world_instances.items():
        lo, hi = surf.bounds()
        inst_bounds[iid] = (lo, hi)
        for ax in range(3):
            all_lo[ax] = min(all_lo[ax], lo[ax])
            all_hi[ax] = max(all_hi[ax], hi[ax])
    asm_center: Vec3 = (
        0.5 * (all_lo[0] + all_hi[0]) if math.isfinite(all_lo[0]) else 0.0,
        0.5 * (all_lo[1] + all_hi[1]) if math.isfinite(all_lo[1]) else 0.0,
        0.5 * (all_lo[2] + all_hi[2]) if math.isfinite(all_lo[2]) else 0.0,
    )

    # 1. Changed regions (explicit Secondary/repair regions)
    if "changed_region" in allowed:
        for idx, reg in enumerate(changed_regions):
            tid = str(reg.get("target_id") or reg.get("id") or f"changed_region_{idx}")
            ctr = _check_vec3(reg.get("center_m", asm_center), f"{tid}.center_m")
            nrm = _unit(_check_vec3(reg.get("normal", (0.0, -1.0, 0.3)), f"{tid}.normal"))
            ext = _check_vec3(reg.get("extent_m", (0.04, 0.04, 0.04)), f"{tid}.extent_m")
            csize = float(reg.get("characteristic_size_m", min(ext) * 0.25))
            pids = tuple(str(p) for p in (reg.get("part_ids") or ()))
            iids = tuple(str(i) for i in (reg.get("instance_ids") or ()))
            targets.append(
                FocusTarget(
                    target_id=tid,
                    kind="changed_region",
                    part_ids=pids,
                    instance_ids=iids,
                    center_m=ctr,
                    normal=nrm,
                    extent_m=ext,
                    characteristic_size_m=max(1e-4, csize),
                    priority="requested",
                    source_ref=f"changed_region:{tid}",
                )
            )

    # 2. DetailLedger entries (micro_specs or plans)
    if "detail_feature" in allowed and detail_ledger:
        micro_specs = detail_ledger.get("micro_specs") or {}
        if isinstance(micro_specs, Mapping):
            for entry_id, spec in sorted(micro_specs.items()):
                if not isinstance(spec, Mapping):
                    continue
                priority_raw = str(spec.get("priority", "necessary"))
                priority: Literal["requested", "necessary", "optional"] = (
                    "requested"
                    if priority_raw == "requested"
                    else ("optional" if priority_raw == "optional" else "necessary")
                )
                if priority == "optional":
                    continue
                part_hint = str(spec.get("part_id") or "")
                matched_insts = [
                    (iid, pid, surf)
                    for iid, (pid, surf) in sorted(world_instances.items())
                    if not part_hint or pid == part_hint or iid == part_hint
                ]
                if not matched_insts:
                    continue
                iid, pid, surf = matched_insts[0]
                lo, hi = inst_bounds[iid]
                local_origin = spec.get("origin_m")
                local_normal = spec.get("normal")
                if local_origin is not None and instance_poses and iid in instance_poses:
                    loc, rot_deg, pivot = instance_poses[iid]
                    rot = _euler_xyz_deg_to_matrix(rot_deg)
                    o_local = _sub(_check_vec3(local_origin, "origin_m"), pivot)
                    ctr = _add(_mat3_vec(rot, o_local), loc)
                    nrm_in = _check_vec3(local_normal, "normal") if local_normal is not None else (0.0, -1.0, 0.35)
                    nrm = _unit(_mat3_vec(rot, nrm_in))
                elif local_origin is not None:
                    ctr = _check_vec3(local_origin, "origin_m")
                    nrm = _unit(_check_vec3(local_normal, "normal")) if local_normal is not None else (0.0, -1.0, 0.35)
                else:
                    ctr = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]))
                    outward = _sub(ctr, asm_center)
                    nrm = _unit(outward) if _norm(outward) > 1e-5 else (0.0, -1.0, 0.35)
                csize = float(spec.get("characteristic_size_m", spec.get("size_m", 0.005)))
                span = max(csize * 6.0, 0.015)
                targets.append(
                    FocusTarget(
                        target_id=f"detail_{entry_id}",
                        kind="detail_feature",
                        part_ids=(pid,),
                        instance_ids=(iid,),
                        center_m=ctr,
                        normal=nrm,
                        extent_m=(span, span, span),
                        characteristic_size_m=max(1e-4, csize),
                        priority=priority,
                        source_ref=f"detail_ledger:{entry_id}",
                    )
                )

    # 3. Joints / contacts between placed instances
    if "joint" in allowed:
        inst_ids = sorted(world_instances.keys())
        for a_idx in range(len(inst_ids)):
            for b_idx in range(a_idx + 1, len(inst_ids)):
                ia, ib = inst_ids[a_idx], inst_ids[b_idx]
                pa = world_instances[ia][0]
                pb = world_instances[ib][0]
                lo_a, hi_a = inst_bounds[ia]
                lo_b, hi_b = inst_bounds[ib]
                gaps = [max(0.0, max(lo_a[ax], lo_b[ax]) - min(hi_a[ax], hi_b[ax])) for ax in range(3)]
                if max(gaps) > contact_tol_m:
                    continue
                # Intersection / contact slab box.
                c_lo = [max(lo_a[ax], lo_b[ax]) - 0.5 * gaps[ax] for ax in range(3)]
                c_hi = [min(hi_a[ax], hi_b[ax]) + 0.5 * gaps[ax] for ax in range(3)]
                ctr = (0.5 * (c_lo[0] + c_hi[0]), 0.5 * (c_lo[1] + c_hi[1]), 0.5 * (c_lo[2] + c_hi[2]))
                ext = (
                    max(0.015, abs(c_hi[0] - c_lo[0]) * 1.5),
                    max(0.015, abs(c_hi[1] - c_lo[1]) * 1.5),
                    max(0.015, abs(c_hi[2] - c_lo[2]) * 1.5),
                )
                # Viewing normal perpendicular to separation axis & facing front/outward.
                outward = _sub(ctr, asm_center)
                if _norm(outward) < 1e-4:
                    outward = (0.5, -0.85, 0.35)
                nrm = _unit((outward[0], outward[1] - 0.35, outward[2] + 0.25))
                csize = max(0.002, min(ext) * 0.2)
                targets.append(
                    FocusTarget(
                        target_id=f"joint_{ia}__{ib}",
                        kind="joint",
                        part_ids=tuple(sorted({pa, pb})),
                        instance_ids=(ia, ib),
                        center_m=ctr,
                        normal=nrm,
                        extent_m=ext,
                        characteristic_size_m=csize,
                        priority="necessary",
                        source_ref=f"joint:{ia}<->{ib}",
                    )
                )

    # 4. UV seams
    if "seam" in allowed and seams_by_instance:
        for iid in sorted(seams_by_instance):
            if iid not in world_instances:
                continue
            pid, surf = world_instances[iid]
            seam_edges = list(seams_by_instance[iid])
            if not seam_edges:
                continue
            # Pick the longest valid seam edge midpoint + average adjacent vertex normal.
            v_norms = surf.vertex_normals()
            best_len = -1.0
            best_mid: Vec3 | None = None
            best_nrm: Vec3 = (0.0, -1.0, 0.3)
            for va, vb in seam_edges:
                if not (0 <= va < len(surf.vertices) and 0 <= vb < len(surf.vertices)):
                    continue
                pa_v, pb_v = surf.vertices[va], surf.vertices[vb]
                elen = _norm(_sub(pb_v, pa_v))
                if elen > best_len:
                    best_len = elen
                    best_mid = (0.5 * (pa_v[0] + pb_v[0]), 0.5 * (pa_v[1] + pb_v[1]), 0.5 * (pa_v[2] + pb_v[2]))
                    avg_n = _add(v_norms[va], v_norms[vb])
                    best_nrm = _unit(avg_n) if _norm(avg_n) > 1e-6 else (0.0, -1.0, 0.3)
            if best_mid is not None and best_len > 1e-5:
                span = max(0.015, best_len * 1.6)
                targets.append(
                    FocusTarget(
                        target_id=f"seam_{iid}",
                        kind="seam",
                        part_ids=(pid,),
                        instance_ids=(iid,),
                        center_m=best_mid,
                        normal=best_nrm,
                        extent_m=(span, span, span),
                        characteristic_size_m=max(0.001, best_len * 0.15),
                        priority="necessary",
                        source_ref=f"seam:{iid}",
                    )
                )

    # 5. Thin walls
    if "thin_wall" in allowed:
        for iid in sorted(world_instances):
            pid, surf = world_instances[iid]
            tw = _estimate_thin_wall_target(iid, pid, surf, thin_threshold_m=thin_wall_threshold_m)
            if tw is not None:
                targets.append(tw)

    # Priority order: requested -> necessary -> optional; changed_region & detail_feature & joint first.
    prio_rank = {"requested": 0, "necessary": 1, "optional": 2}
    kind_rank = {"changed_region": 0, "detail_feature": 1, "joint": 2, "thin_wall": 3, "seam": 4}
    targets.sort(key=lambda t: (prio_rank[t.priority], kind_rank[t.kind], t.target_id))
    return tuple(targets)


def plan_focus_views(
    targets: Sequence[FocusTarget],
    standard_views: Sequence[ReviewCamera],
    *,
    budget: ViewBudget | None = None,
    closeup_resolution: tuple[int, int] = (512, 512),
    focal_length_mm: float = 50.0,
    sensor_width_mm: float = 36.0,
    min_feature_px: float = 10.0,
    min_distance_m: float = 0.025,
    max_distance_m: float = 2.0,
    camera_tilt_deg: float = 14.0,
) -> tuple[FramedFocusPair, ...]:
    """Pair each selected FocusTarget with its best context overview + zoomed close-up & scale bar."""
    if not standard_views:
        raise ReviewBundleError("plan_focus_views requires at least one standard overview camera")
    max_targets = budget.max_focus_targets if budget is not None else len(targets)
    selected = list(targets)[:max_targets]
    pairs: list[FramedFocusPair] = []
    res_x, res_y = closeup_resolution

    for target in selected:
        # 1. Pick best context view whose viewing vector best aligns with target.normal.
        best_ctx = standard_views[0]
        best_dot = -2.0
        for cam in standard_views:
            to_cam = _unit(_sub(cam.location, target.center_m))
            score = _dot(to_cam, target.normal)
            if score > best_dot:
                best_dot = score
                best_ctx = cam

        # Project target bounding corners into context view to compute ROI box.
        hx, hy, hz = (0.5 * target.extent_m[0], 0.5 * target.extent_m[1], 0.5 * target.extent_m[2])
        proj_xs: list[float] = []
        proj_ys: list[float] = []
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    corner = (
                        target.center_m[0] + sx * hx,
                        target.center_m[1] + sy * hy,
                        target.center_m[2] + sz * hz,
                    )
                    pr = best_ctx.project_point(corner)
                    if pr is not None:
                        proj_xs.append(pr[0])
                        proj_ys.append(pr[1])
        if proj_xs and proj_ys:
            pad = 8
            x0 = max(0, min(best_ctx.resolution_x - 2, int(math.floor(min(proj_xs))) - pad))
            y0 = max(0, min(best_ctx.resolution_y - 2, int(math.floor(min(proj_ys))) - pad))
            x1 = max(x0 + 4, min(best_ctx.resolution_x - 1, int(math.ceil(max(proj_xs))) + pad))
            y1 = max(y0 + 4, min(best_ctx.resolution_y - 1, int(math.ceil(max(proj_ys))) + pad))
            roi_px = (x0, y0, x1, y1)
        else:
            cx_px, cy_px = best_ctx.resolution_x // 2, best_ctx.resolution_y // 2
            roi_px = (max(0, cx_px - 24), max(0, cy_px - 24), min(best_ctx.resolution_x - 1, cx_px + 24),
                      min(best_ctx.resolution_y - 1, cy_px + 24))

        # 2. Compute close-up camera distance so BOTH extent fits (~55% of frame) AND characteristic_size >= min_px.
        extent_diag = _norm(target.extent_m)
        dist_for_extent = (extent_diag / 0.55) * (focal_length_mm / sensor_width_mm)
        dist_for_feature = (
            (target.characteristic_size_m * focal_length_mm * res_x) / (sensor_width_mm * max(4.0, min_feature_px))
        )
        # Prefer the closer distance that still shows the feature clearly, without clipping the core extent.
        dist = min(dist_for_extent, dist_for_feature)
        dist = max(min_distance_m, min(max_distance_m, dist))

        t1, t2 = _tangent_basis(target.normal)
        tilt = math.radians(camera_tilt_deg)
        cam_dir = _unit(_add(_mul(target.normal, math.cos(tilt)), _mul(t1, math.sin(tilt))))
        cam_loc = _add(target.center_m, _mul(cam_dir, dist))
        cam_up = t2 if abs(_dot(cam_dir, (0.0, 0.0, 1.0))) > 0.94 else (0.0, 0.0, 1.0)
        clip_start = min(0.001, max(1e-4, dist * 0.04))

        closeup_cam = ReviewCamera(
            view_id=f"closeup_{target.target_id}",
            kind="closeup",
            projection="PERSP",
            location=cam_loc,
            target=target.center_m,
            up=cam_up,
            focal_length_mm=focal_length_mm,
            sensor_width_mm=sensor_width_mm,
            ortho_scale_m=None,
            resolution_x=res_x,
            resolution_y=res_y,
            clip_start=clip_start,
            clip_end=max(50.0, dist * 50.0),
            locked_scale=False,
            focus_target_id=target.target_id,
            context_view_id=best_ctx.view_id,
        )

        fov_w = closeup_cam.fov_width_m_at(dist)
        fov_h = fov_w * (res_y / max(1.0, float(res_x)))
        ppm = closeup_cam.pixels_per_meter_at(dist)
        ctx_dist = _norm(_sub(best_ctx.location, target.center_m))
        ctx_ppm = best_ctx.pixels_per_meter_at(ctx_dist)
        zoom_factor = ppm / max(1e-6, ctx_ppm)
        bar_m, bar_px, bar_label = _choose_scale_bar(fov_w, res_x)

        scale = ScaleAnnotation(
            distance_m=dist,
            fov_width_m=fov_w,
            fov_height_m=fov_h,
            pixels_per_meter=ppm,
            mm_per_pixel=1000.0 / max(1e-6, ppm),
            zoom_factor_vs_context=zoom_factor,
            scale_bar_m=bar_m,
            scale_bar_px=bar_px,
            scale_bar_label=bar_label,
        )
        pairs.append(
            FramedFocusPair(
                target=target,
                context_view_id=best_ctx.view_id,
                context_roi_px=roi_px,
                closeup_camera=closeup_cam,
                scale=scale,
            )
        )
    return tuple(pairs)


# -------------------------- 5. Separate Passes & Anti-ID-Color-Misuse Guard


@dataclass(frozen=True, slots=True)
class PassArtifact:
    """One rendered image pass inside a view, explicitly tagged for real-color vs diagnostic use."""

    pass_kind: RenderPassKind
    path: str  # relative to bundle_dir (or absolute before bundle write)
    width: int
    height: int
    bit_depth: int = 8
    color_space: str = "sRGB"
    dependency_digest: str = ""
    sha256: str = ""
    is_diagnostic_id: bool = False
    color_verified_source: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pass_kind not in ALL_RENDER_PASSES:
            raise ReviewBundleError(f"unknown pass_kind {self.pass_kind!r}")
        if self.pass_kind in DIAGNOSTIC_ONLY_PASSES:
            # Hard invariant: diagnostic passes can NEVER claim to be verified real-color evidence!
            object.__setattr__(self, "is_diagnostic_id", self.pass_kind in ("instance_id", "material_id"))
            object.__setattr__(self, "color_verified_source", False)
        else:
            object.__setattr__(self, "is_diagnostic_id", False)
            object.__setattr__(self, "color_verified_source", True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_kind": self.pass_kind,
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "color_space": self.color_space,
            "dependency_digest": self.dependency_digest,
            "sha256": self.sha256,
            "is_diagnostic_id": self.is_diagnostic_id,
            "color_verified_source": self.color_verified_source,
            "diagnostic_only": self.pass_kind in DIAGNOSTIC_ONLY_PASSES,
            "forbid_real_color_check": self.pass_kind in DIAGNOSTIC_ONLY_PASSES,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PassArtifact:
        return cls(
            pass_kind=data["pass_kind"],
            path=str(data["path"]),
            width=int(data["width"]),
            height=int(data["height"]),
            bit_depth=int(data.get("bit_depth", 8)),
            color_space=str(data.get("color_space", "sRGB")),
            dependency_digest=str(data.get("dependency_digest", "")),
            sha256=str(data.get("sha256", "")),
            is_diagnostic_id=bool(data.get("is_diagnostic_id", False)),
            color_verified_source=bool(data.get("color_verified_source", False)),
            metadata=dict(data.get("metadata") or {}),
        )


def require_real_color_evidence(artifact: PassArtifact) -> PassArtifact:
    """Enforce that diagnostic ID, clay, silhouette, depth, or normal passes NEVER verify real color."""
    if artifact.pass_kind not in REAL_COLOR_PASSES or artifact.is_diagnostic_id or not artifact.color_verified_source:
        raise DiagnosticColorMisuseError(
            f"pass {artifact.pass_kind!r} ({artifact.path}) is diagnostic/non-color and MUST NEVER be used "
            "to verify real surface color or finish"
        )
    return artifact


@dataclass(frozen=True, slots=True)
class ViewEvidence:
    """All rendered passes and metadata for one camera viewpoint."""

    view_id: str
    camera: ReviewCamera
    lighting: LightingSpec
    passes: dict[str, PassArtifact]
    dependency_digest: str
    added_by_coverage_planner: bool = False
    scale: ScaleAnnotation | None = None
    context_overlay_path: str | None = None
    scalebar_overlay_path: str | None = None

    def color_pass(self, preferred: RenderPassKind = "color") -> PassArtifact:
        if preferred not in self.passes:
            raise DiagnosticColorMisuseError(f"view {self.view_id!r} has no {preferred!r} real-color pass")
        return require_real_color_evidence(self.passes[preferred])

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "camera": self.camera.to_dict(),
            "lighting": self.lighting.to_dict(),
            "passes": {k: self.passes[k].to_dict() for k in sorted(self.passes)},
            "dependency_digest": self.dependency_digest,
            "added_by_coverage_planner": self.added_by_coverage_planner,
            "scale": self.scale.to_dict() if self.scale is not None else None,
            "context_overlay_path": self.context_overlay_path,
            "scalebar_overlay_path": self.scalebar_overlay_path,
        }


# ---------------------- 6. Mask Coverage Analytics & Adaptive Extra-View Planner


@dataclass(frozen=True, slots=True)
class InstanceVisibilityMetrics:
    """Exact per-view mask visibility, occlusion, and pixel-size metrics for one instance."""

    instance_id: str
    part_id: str
    view_id: str
    visible_pixels: int
    projected_unoccluded_pixels: int
    visible_area_fraction: float
    silhouette_share: float
    occlusion_ratio: float
    bbox_px: tuple[int, int, int, int] | None
    feature_size_px: float
    sufficient: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "part_id": self.part_id,
            "view_id": self.view_id,
            "visible_pixels": self.visible_pixels,
            "projected_unoccluded_pixels": self.projected_unoccluded_pixels,
            "visible_area_fraction": round(self.visible_area_fraction, 6),
            "silhouette_share": round(self.silhouette_share, 6),
            "occlusion_ratio": round(self.occlusion_ratio, 4),
            "bbox_px": list(self.bbox_px) if self.bbox_px is not None else None,
            "feature_size_px": round(self.feature_size_px, 2),
            "sufficient": self.sufficient,
        }


@dataclass(frozen=True, slots=True)
class FeatureCoverageSummary:
    """Aggregated multi-view coverage summary for an instance or FocusTarget."""

    subject_id: str
    subject_kind: Literal["instance", "focus_target"]
    part_ids: tuple[str, ...]
    best_view_id: str | None
    max_visible_pixels: int
    min_occlusion_ratio: float
    max_feature_size_px: float
    coverage_status: CoverageStatus
    missing_evidence_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "subject_kind": self.subject_kind,
            "part_ids": list(self.part_ids),
            "best_view_id": self.best_view_id,
            "max_visible_pixels": self.max_visible_pixels,
            "min_occlusion_ratio": round(self.min_occlusion_ratio, 4),
            "max_feature_size_px": round(self.max_feature_size_px, 2),
            "coverage_status": self.coverage_status,
            "missing_evidence_reason": self.missing_evidence_reason,
        }


def _match_palette_color(
    pixel: tuple[int, int, int],
    exact_map: dict[tuple[int, int, int], str],
    palette_items: Sequence[tuple[str, tuple[int, int, int]]],
    tol: int = 4,
) -> str | None:
    if pixel == (0, 0, 0):
        return None
    hit = exact_map.get(pixel)
    if hit is not None:
        return hit
    # Small rounding tolerance for 8-bit Cycles/OCIO quantization without conflating distant IDs.
    pr, pg, pb = pixel
    if pr <= tol and pg <= tol and pb <= tol:
        return None
    best_id: str | None = None
    best_d = tol * tol * 3 + 1
    for name, (cr, cg, cb) in palette_items:
        d = (pr - cr) ** 2 + (pg - cg) ** 2 + (pb - cb) ** 2
        if d < best_d:
            best_d = d
            best_id = name
    return best_id


def _estimate_unoccluded_pixels(surface: MeshSurface, camera: ReviewCamera) -> int:
    """Fast deterministic estimate of unoccluded screen area (pixels) of ``surface`` in ``camera``."""
    # Rasterize bounding triangles of surface in camera space (or project vertices for quick upper/exact bound).
    xs: list[float] = []
    ys: list[float] = []
    # Compute exact projected triangle area sum of front-facing triangles (clamped to screen bounds).
    total_area = 0.0
    right, cam_up, forward = camera.basis()
    w, h = camera.resolution_x, camera.resolution_y
    projected: list[tuple[float, float, float] | None] = [camera.project_point(v) for v in surface.vertices]
    for p in projected:
        if p is not None:
            xs.append(max(0.0, min(float(w), p[0])))
            ys.append(max(0.0, min(float(h), p[1])))
    if not xs:
        return 0
    for i0, i1, i2 in surface.faces:
        p0, p1, p2 = projected[i0], projected[i1], projected[i2]
        if p0 is None or p1 is None or p2 is None:
            continue
        # Signed 2D area in screen space (y-down, so CCW front-face has negative or positive area; check 3D normal).
        v0, v1, v2 = surface.vertices[i0], surface.vertices[i1], surface.vertices[i2]
        fn = _cross(_sub(v1, v0), _sub(v2, v0))
        if _dot(fn, forward) >= 0.0:
            # Back-facing relative to camera forward direction (camera looks along +forward).
            continue
        area = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])) * 0.5
        total_area += area
    bbox_area = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
    if total_area <= 0.5:
        return int(round(bbox_area * 0.65))
    return int(round(min(float(w * h), max(total_area, min(bbox_area, total_area)))))


def analyze_view_masks(
    view_id: str,
    instance_id_rgb: Sequence[tuple[int, int, int]],
    width: int,
    height: int,
    instance_palette: Mapping[str, tuple[int, int, int]],
    instance_to_part: Mapping[str, str],
    *,
    silhouette_rgb: Sequence[tuple[int, int, int]] | None = None,
    unoccluded_pixels_by_instance: Mapping[str, int] | None = None,
    min_visible_pixels: int = 64,
    max_occlusion_ratio: float = 0.70,
    min_feature_px: float = 8.0,
) -> tuple[InstanceVisibilityMetrics, ...]:
    """Compute visible area, occlusion ratio, and pixel dimensions per instance from rendered masks."""
    total_px = max(1, width * height)
    exact_map = {rgb: iid for iid, rgb in instance_palette.items()}
    palette_items = list(instance_palette.items())

    counts: dict[str, int] = {iid: 0 for iid in instance_palette}
    min_x: dict[str, int] = {iid: width for iid in instance_palette}
    min_y: dict[str, int] = {iid: height for iid in instance_palette}
    max_x: dict[str, int] = {iid: -1 for iid in instance_palette}
    max_y: dict[str, int] = {iid: -1 for iid in instance_palette}

    sil_px = 0
    for idx, px in enumerate(instance_id_rgb):
        matched = _match_palette_color(px, exact_map, palette_items)
        if matched is not None:
            counts[matched] += 1
            x = idx % width
            y = idx // width
            if x < min_x[matched]:
                min_x[matched] = x
            if x > max_x[matched]:
                max_x[matched] = x
            if y < min_y[matched]:
                min_y[matched] = y
            if y > max_y[matched]:
                max_y[matched] = y
            if silhouette_rgb is None:
                sil_px += 1
    if silhouette_rgb is not None:
        sil_px = sum(1 for r, g, b in silhouette_rgb if (r + g + b) >= 384)
    sil_px = max(1, sil_px)

    metrics: list[InstanceVisibilityMetrics] = []
    for iid in sorted(instance_palette):
        vis = counts[iid]
        if vis > 0:
            bbox = (min_x[iid], min_y[iid], max_x[iid], max_y[iid])
            bw = bbox[2] - bbox[0] + 1
            bh = bbox[3] - bbox[1] + 1
            feat_px = float(min(bw, bh))
        else:
            bbox = None
            feat_px = 0.0
        unocc_raw = (unoccluded_pixels_by_instance or {}).get(iid)
        unocc = max(vis, int(unocc_raw)) if unocc_raw is not None else vis
        occ = 0.0 if unocc <= 0 else max(0.0, min(1.0, 1.0 - (vis / float(unocc))))
        if vis == 0:
            occ = 1.0
        sufficient = vis >= min_visible_pixels and occ <= max_occlusion_ratio and feat_px >= min_feature_px
        metrics.append(
            InstanceVisibilityMetrics(
                instance_id=iid,
                part_id=instance_to_part.get(iid, iid),
                view_id=view_id,
                visible_pixels=vis,
                projected_unoccluded_pixels=unocc,
                visible_area_fraction=vis / float(total_px),
                silhouette_share=vis / float(sil_px),
                occlusion_ratio=occ,
                bbox_px=bbox,
                feature_size_px=feat_px,
                sufficient=sufficient,
            )
        )
    return tuple(metrics)


def evaluate_coverage(
    per_view_metrics: Sequence[InstanceVisibilityMetrics],
    *,
    added_view_ids: frozenset[str] = frozenset(),
    extra_view_budget_exhausted: bool = False,
) -> tuple[FeatureCoverageSummary, ...]:
    """Aggregate per-view mask measurements into per-instance coverage verdicts."""
    by_inst: dict[str, list[InstanceVisibilityMetrics]] = defaultdict(list)
    for m in per_view_metrics:
        by_inst[m.instance_id].append(m)

    summaries: list[FeatureCoverageSummary] = []
    for iid in sorted(by_inst):
        rows = by_inst[iid]
        part_id = rows[0].part_id
        best = max(rows, key=lambda r: (1 if r.sufficient else 0, r.visible_pixels, -r.occlusion_ratio))
        any_sufficient = any(r.sufficient for r in rows)
        if any_sufficient:
            was_extra = best.view_id in added_view_ids and not any(
                r.sufficient for r in rows if r.view_id not in added_view_ids
            )
            status: CoverageStatus = "insufficient_extra_view_added" if was_extra else "covered"
            reason = None
        else:
            status = "missing_evidence"
            if best.visible_pixels == 0:
                reason = (
                    "occluded_or_out_of_frame_across_all_views"
                    + ("; extra_view_budget_exhausted" if extra_view_budget_exhausted else "")
                )
            elif extra_view_budget_exhausted:
                reason = (
                    f"insufficient_coverage (max_visible={best.visible_pixels}px, "
                    f"min_occlusion={best.occlusion_ratio:.2f}, max_feature={best.feature_size_px:.1f}px); "
                    "extra_view_budget_exhausted"
                )
            else:
                reason = (
                    f"insufficient_coverage_no_unoccluded_angle (max_visible={best.visible_pixels}px, "
                    f"min_occlusion={best.occlusion_ratio:.2f}, max_feature={best.feature_size_px:.1f}px)"
                )
        summaries.append(
            FeatureCoverageSummary(
                subject_id=iid,
                subject_kind="instance",
                part_ids=(part_id,),
                best_view_id=best.view_id if best.visible_pixels > 0 else None,
                max_visible_pixels=best.visible_pixels,
                min_occlusion_ratio=min(r.occlusion_ratio for r in rows),
                max_feature_size_px=max(r.feature_size_px for r in rows),
                coverage_status=status,
                missing_evidence_reason=reason,
            )
        )
    return tuple(summaries)


def _ray_occluded_by_others(
    origin: Vec3,
    target_pt: Vec3,
    subject_id: str,
    world_instances: Mapping[str, tuple[str, MeshSurface]],
) -> bool:
    """Return True if a ray from ``origin`` to ``target_pt`` hits another instance strictly before ``target_pt``."""
    delta = _sub(target_pt, origin)
    dist = _norm(delta)
    if dist <= 1e-6:
        return False
    direction = _mul(delta, 1.0 / dist)
    max_t = dist - 1e-4
    for iid, (_, surf) in world_instances.items():
        if iid == subject_id:
            continue
        lo, hi = surf.bounds()
        # Quick ray-AABB rejection
        tmin, tmax = 0.0, max_t
        hit_box = True
        for ax in range(3):
            d = direction[ax]
            if abs(d) < 1e-12:
                if origin[ax] < lo[ax] or origin[ax] > hi[ax]:
                    hit_box = False
                    break
            else:
                t1 = (lo[ax] - origin[ax]) / d
                t2 = (hi[ax] - origin[ax]) / d
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    hit_box = False
                    break
        if not hit_box:
            continue
        for i0, i1, i2 in surf.faces:
            t = _ray_triangle_intersect(
                origin, direction, surf.vertices[i0], surf.vertices[i1], surf.vertices[i2]
            )
            if t is not None and 1e-5 < t < max_t:
                return True
    return False


def plan_adaptive_extra_views(
    coverage_summaries: Sequence[FeatureCoverageSummary],
    world_instances: Mapping[str, tuple[str, MeshSurface]],
    camera_lock: CameraLock,
    existing_views: Sequence[ReviewCamera],
    budget: ViewBudget,
    *,
    stage: ReviewStage = "primary",
) -> tuple[tuple[ReviewCamera, ...], bool]:
    """Select additional unoccluded views within ``budget`` for any under-covered instances.

    Returns ``(new_cameras, budget_exhausted)``.
    """
    uncovered = [s for s in coverage_summaries if s.coverage_status == "missing_evidence"]
    if not uncovered:
        return (), False

    existing_ids = {c.view_id for c in existing_views}
    used_pixels = sum(c.resolution_x * c.resolution_y for c in existing_views)
    rem_views = min(budget.max_extra_views, max(0, budget.max_total_views - len(existing_views)))
    if rem_views <= 0:
        return (), True

    policy = stage_policy(stage)
    candidate_names = [
        name
        for name in ("back", "bottom", "side_left", "three_quarter_back", "three_quarter_left", "three_quarter_bottom")
        if name not in existing_ids
    ]

    chosen: list[ReviewCamera] = []
    still_uncovered = {s.subject_id for s in uncovered}

    # First try unoccluded locked standard candidate directions that resolve the most uncovered instances at once.
    while still_uncovered and rem_views > 0 and candidate_names:
        best_name: str | None = None
        best_cam: ReviewCamera | None = None
        best_hits: set[str] = set()
        for cname in candidate_names:
            direction, up = _VIEW_DIRECTIONS[cname]
            use_ortho = policy.use_ortho_standard_views and not cname.startswith("three_quarter")
            cam = _camera_from_direction(
                cname, direction, up, camera_lock, kind="extra_coverage", use_ortho=use_ortho,
            )
            if used_pixels + cam.resolution_x * cam.resolution_y > budget.max_total_pixels:
                continue
            hits: set[str] = set()
            for iid in still_uncovered:
                if iid not in world_instances:
                    continue
                surf = world_instances[iid][1]
                lo, hi = surf.bounds()
                ctr = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]))
                if not _ray_occluded_by_others(cam.location, ctr, iid, world_instances):
                    if _estimate_unoccluded_pixels(surf, cam) >= 32:
                        hits.add(iid)
            if len(hits) > len(best_hits):
                best_hits = hits
                best_name = cname
                best_cam = cam
        if best_cam is None or best_name is None or not best_hits:
            break
        chosen.append(best_cam)
        used_pixels += best_cam.resolution_x * best_cam.resolution_y
        rem_views -= 1
        candidate_names.remove(best_name)
        still_uncovered -= best_hits

    # For any remaining small/occluded instance, try a targeted close-up camera along an unoccluded face normal.
    for iid in sorted(still_uncovered):
        if rem_views <= 0:
            break
        if iid not in world_instances:
            continue
        surf = world_instances[iid][1]
        lo, hi = surf.bounds()
        ctr = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]))
        diag = max(0.01, _norm(_sub(hi, lo)))
        dist = max(0.04, min(camera_lock.fixed_distance_m * 0.85, diag * 2.4))
        probe_dirs: tuple[Vec3, ...] = (
            (0.0, -1.0, 0.25),
            (0.0, 1.0, 0.25),
            (1.0, 0.0, 0.25),
            (-1.0, 0.0, 0.25),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        )
        for pdir in probe_dirs:
            loc = _add(ctr, _mul(_unit(pdir), dist))
            if not _ray_occluded_by_others(loc, ctr, iid, world_instances):
                up = (0.0, 1.0, 0.0) if abs(_dot(_unit(pdir), (0.0, 0.0, 1.0))) > 0.94 else (0.0, 0.0, 1.0)
                cam = ReviewCamera(
                    view_id=f"extra_{iid}",
                    kind="extra_coverage",
                    projection="PERSP",
                    location=loc,
                    target=ctr,
                    up=up,
                    focal_length_mm=camera_lock.focal_length_mm,
                    sensor_width_mm=camera_lock.sensor_width_mm,
                    resolution_x=camera_lock.resolution_x,
                    resolution_y=camera_lock.resolution_y,
                    clip_start=min(0.001, dist * 0.04),
                    clip_end=max(50.0, dist * 40.0),
                    locked_scale=False,
                    focus_target_id=iid,
                )
                if used_pixels + cam.resolution_x * cam.resolution_y <= budget.max_total_pixels:
                    chosen.append(cam)
                    used_pixels += cam.resolution_x * cam.resolution_y
                    rem_views -= 1
                    still_uncovered.discard(iid)
                break

    budget_exhausted = bool(still_uncovered) and (
        rem_views <= 0 or used_pixels + camera_lock.resolution_x * camera_lock.resolution_y > budget.max_total_pixels
    )
    return tuple(chosen), budget_exhausted


# ------------------------ 7. Separated Shader vs Lit Material Inspection


@dataclass(frozen=True, slots=True)
class ShaderParameterAudit:
    """Pre-lighting evaluation of authored shader / recipe / baked-map parameters."""

    material_id: str
    part_id: str
    declared_base_color_hex: str | None
    declared_roughness: float | None
    declared_metallic: float | None
    has_material_graph: bool
    has_baked_maps: bool
    baked_channels: tuple[str, ...]
    status: Literal["ok", "warning", "failed"]
    violations: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "part_id": self.part_id,
            "declared_base_color_hex": self.declared_base_color_hex,
            "declared_roughness": self.declared_roughness,
            "declared_metallic": self.declared_metallic,
            "has_material_graph": self.has_material_graph,
            "has_baked_maps": self.has_baked_maps,
            "baked_channels": list(self.baked_channels),
            "status": self.status,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class LitAppearanceAudit:
    """Post-lighting appearance audit on masked real-color pixels (never ID passes)."""

    material_id: str
    view_id: str
    color_pass_kind: RenderPassKind
    masked_pixels: int
    neutral_mean_rgb: tuple[float, float, float] | None
    neutral_luminance_mean: float | None
    neutral_luminance_p95: float | None
    clipped_white_fraction: float
    crushed_black_fraction: float
    albedo_hue_delta: float | None
    grazing_contrast_p95: float | None
    color_management: ColorManagementSpec
    status: Literal["ok", "warning", "failed", "unverified"]
    violations: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "view_id": self.view_id,
            "color_pass_kind": self.color_pass_kind,
            "masked_pixels": self.masked_pixels,
            "neutral_mean_rgb": [round(c, 2) for c in self.neutral_mean_rgb] if self.neutral_mean_rgb else None,
            "neutral_luminance_mean": (
                round(self.neutral_luminance_mean, 4) if self.neutral_luminance_mean is not None else None
            ),
            "neutral_luminance_p95": (
                round(self.neutral_luminance_p95, 4) if self.neutral_luminance_p95 is not None else None
            ),
            "clipped_white_fraction": round(self.clipped_white_fraction, 5),
            "crushed_black_fraction": round(self.crushed_black_fraction, 5),
            "albedo_hue_delta": round(self.albedo_hue_delta, 4) if self.albedo_hue_delta is not None else None,
            "grazing_contrast_p95": (
                round(self.grazing_contrast_p95, 4) if self.grazing_contrast_p95 is not None else None
            ),
            "color_management": self.color_management.to_dict(),
            "status": self.status,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class MaterialEvidenceSummary:
    """Distinct pre-lighting shader audit paired with post-lighting rendered appearance audit."""

    material_id: str
    part_id: str
    shader_audit: ShaderParameterAudit
    lit_appearance: LitAppearanceAudit

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "part_id": self.part_id,
            "shader_audit": self.shader_audit.to_dict(),
            "lit_appearance": self.lit_appearance.to_dict(),
        }


def audit_shader_parameters(
    material_id: str,
    part_id: str,
    material_spec: Mapping[str, Any] | None,
    *,
    material_graph: Mapping[str, Any] | None = None,
    baked_channels: Sequence[str] = (),
) -> ShaderParameterAudit:
    """Evaluate pre-lighting shader/recipe physical parameters independently of scene lighting."""
    violations: list[str] = []
    warnings: list[str] = []
    spec = dict(material_spec or {})

    raw_color = spec.get("base_color") or spec.get("color")
    color_hex = str(raw_color) if isinstance(raw_color, str) else None
    roughness_raw = spec.get("roughness")
    metallic_raw = spec.get("metallic")

    roughness = (
        float(roughness_raw)
        if isinstance(roughness_raw, (int, float)) and not isinstance(roughness_raw, bool)
        else None
    )
    metallic = (
        float(metallic_raw)
        if isinstance(metallic_raw, (int, float)) and not isinstance(metallic_raw, bool)
        else None
    )

    if roughness is not None and not (0.0 <= roughness <= 1.0):
        violations.append(f"roughness {roughness} outside physical range [0, 1]")
    if metallic is not None and not (0.0 <= metallic <= 1.0):
        violations.append(f"metallic {metallic} outside physical range [0, 1]")

    if color_hex is not None:
        rgb = _hex_to_rgb(color_hex)
        if rgb is None:
            violations.append(f"invalid base_color hex {color_hex!r}")
        else:
            luma = _srgb_luma((rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0))
            is_metal = (metallic or 0.0) >= 0.5
            if not is_metal and luma > 0.94:
                warnings.append(f"dielectric albedo luminance {luma:.3f} exceeds physically plausible 0.94")
            if not is_metal and luma < 0.015:
                warnings.append(f"dielectric albedo luminance {luma:.3f} is unrealistically dark (< 0.015)")

    if spec.get("texture") is not None and not material_graph and not baked_channels:
        warnings.append("material declares texture without compiled material_graph or baked_channels")

    status: Literal["ok", "warning", "failed"] = (
        "failed" if violations else ("warning" if warnings else "ok")
    )
    return ShaderParameterAudit(
        material_id=material_id,
        part_id=part_id,
        declared_base_color_hex=color_hex,
        declared_roughness=roughness,
        declared_metallic=metallic,
        has_material_graph=material_graph is not None,
        has_baked_maps=bool(baked_channels),
        baked_channels=tuple(sorted(set(baked_channels))),
        status=status,
        violations=tuple(violations),
        warnings=tuple(warnings),
    )


def audit_lit_appearance(
    material_id: str,
    view_id: str,
    color_rgb: Sequence[tuple[int, int, int]],
    material_id_rgb: Sequence[tuple[int, int, int]],
    material_color_code: tuple[int, int, int],
    *,
    color_pass_kind: RenderPassKind = "color",
    color_management: ColorManagementSpec | None = None,
    declared_base_color_hex: str | None = None,
    grazing_color_rgb: Sequence[tuple[int, int, int]] | None = None,
    min_visible_pixels: int = 32,
) -> LitAppearanceAudit:
    """Evaluate post-lighting rendered appearance strictly on real-color passes masked by ``material_id``."""
    if color_pass_kind not in REAL_COLOR_PASSES:
        raise DiagnosticColorMisuseError(
            f"audit_lit_appearance forbids diagnostic pass {color_pass_kind!r}; supply a real color pass"
        )
    cm = color_management or ColorManagementSpec()
    violations: list[str] = []
    warnings: list[str] = []
    if not cm.is_neutral_calibrated:
        violations.append(
            f"non-neutral color management (exposure={cm.exposure}, look={cm.look!r}, gamma={cm.gamma})"
        )

    cr, cg, cb = material_color_code
    tol_sq = 4 * 4 * 3
    masked_color: list[tuple[int, int, int]] = []
    masked_grazing: list[tuple[int, int, int]] = []
    for idx, mpx in enumerate(material_id_rgb):
        d = (mpx[0] - cr) ** 2 + (mpx[1] - cg) ** 2 + (mpx[2] - cb) ** 2
        if d <= tol_sq:
            masked_color.append(color_rgb[idx])
            if grazing_color_rgb is not None:
                masked_grazing.append(grazing_color_rgb[idx])

    count = len(masked_color)
    if count < min_visible_pixels:
        return LitAppearanceAudit(
            material_id=material_id,
            view_id=view_id,
            color_pass_kind=color_pass_kind,
            masked_pixels=count,
            neutral_mean_rgb=None,
            neutral_luminance_mean=None,
            neutral_luminance_p95=None,
            clipped_white_fraction=0.0,
            crushed_black_fraction=0.0,
            albedo_hue_delta=None,
            grazing_contrast_p95=None,
            color_management=cm,
            status="unverified",
            violations=tuple(violations),
            warnings=tuple(warnings + [f"insufficient visible material pixels ({count} < {min_visible_pixels})"]),
        )

    mean_r = sum(p[0] for p in masked_color) / count
    mean_g = sum(p[1] for p in masked_color) / count
    mean_b = sum(p[2] for p in masked_color) / count
    lumas = sorted(_srgb_luma((p[0] / 255.0, p[1] / 255.0, p[2] / 255.0)) for p in masked_color)
    luma_mean = sum(lumas) / count
    luma_p95 = lumas[min(count - 1, int(0.95 * count))]

    clipped = sum(1 for r, g, b in masked_color if r >= 253 and g >= 253 and b >= 253) / count
    crushed = sum(1 for r, g, b in masked_color if r <= 2 and g <= 2 and b <= 2) / count
    if clipped > 0.12:
        violations.append(f"neutral exposure clipped {clipped * 100:.1f}% highlight pixels")
    if crushed > 0.45:
        violations.append(f"neutral exposure crushed {crushed * 100:.1f}% shadow pixels to black")

    # Normalized chromaticity shift vs declared base color (decoupled from brightness/lighting intensity).
    hue_delta: float | None = None
    if declared_base_color_hex:
        decl = _hex_to_rgb(declared_base_color_hex)
        if decl is not None:
            ds = decl[0] + decl[1] + decl[2]
            ms = mean_r + mean_g + mean_b
            if ds > 15 and ms > 15:
                d_ch = (decl[0] / ds, decl[1] / ds, decl[2] / ds)
                m_ch = (mean_r / ms, mean_g / ms, mean_b / ms)
                hue_delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(d_ch, m_ch, strict=True)))
                if hue_delta > 0.25:
                    warnings.append(f"lit chromaticity drifted {hue_delta:.3f} from declared base_color")

    grazing_contrast_p95: float | None = None
    if masked_grazing:
        g_lumas = sorted(_srgb_luma((p[0] / 255.0, p[1] / 255.0, p[2] / 255.0)) for p in masked_grazing)
        p05 = g_lumas[int(0.05 * len(g_lumas))]
        p95 = g_lumas[min(len(g_lumas) - 1, int(0.95 * len(g_lumas)))]
        grazing_contrast_p95 = max(0.0, p95 - p05)

    status: Literal["ok", "warning", "failed", "unverified"] = (
        "failed" if violations else ("warning" if warnings else "ok")
    )
    return LitAppearanceAudit(
        material_id=material_id,
        view_id=view_id,
        color_pass_kind=color_pass_kind,
        masked_pixels=count,
        neutral_mean_rgb=(mean_r, mean_g, mean_b),
        neutral_luminance_mean=luma_mean,
        neutral_luminance_p95=luma_p95,
        clipped_white_fraction=clipped,
        crushed_black_fraction=crushed,
        albedo_hue_delta=hue_delta,
        grazing_contrast_p95=grazing_contrast_p95,
        color_management=cm,
        status=status,
        violations=tuple(violations),
        warnings=tuple(warnings),
    )


# ------------------------------- 8. VLM Evidence Packaging & Untouched Originals


@dataclass(frozen=True, slots=True)
class VlmProfile:
    """Local VLM vision-projector resolution, tile, image-count, and context token budget."""

    name: str = "default_local_vlm"
    max_image_edge_px: int = 1024
    tile_size_px: int = 336
    tokens_per_tile: int = 144
    max_images_per_call: int = 4
    max_vision_tokens_per_call: int = 4096
    min_feature_px_after_scale: float = 8.0
    allow_overview_collage: bool = True
    min_collage_cell_px: int = 384

    def estimate_tokens(self, width: int, height: int) -> int:
        tx = max(1, math.ceil(width / max(1, self.tile_size_px)))
        ty = max(1, math.ceil(height / max(1, self.tile_size_px)))
        return tx * ty * self.tokens_per_tile

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_image_edge_px": self.max_image_edge_px,
            "tile_size_px": self.tile_size_px,
            "tokens_per_tile": self.tokens_per_tile,
            "max_images_per_call": self.max_images_per_call,
            "max_vision_tokens_per_call": self.max_vision_tokens_per_call,
            "min_feature_px_after_scale": self.min_feature_px_after_scale,
            "allow_overview_collage": self.allow_overview_collage,
            "min_collage_cell_px": self.min_collage_cell_px,
        }


@dataclass(frozen=True, slots=True)
class VlmImageItem:
    """One image delivered to a local VLM call, linked back to its untouched full-res original."""

    view_id: str
    pass_kind: RenderPassKind
    original_path: str
    delivered_path: str
    original_size: tuple[int, int]
    delivered_size: tuple[int, int]
    scale_factor: float
    estimated_tokens: int
    is_collage: bool = False
    collage_forbidden_reason: str | None = None
    source_views: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "pass_kind": self.pass_kind,
            "original_path": self.original_path,
            "delivered_path": self.delivered_path,
            "original_size": list(self.original_size),
            "delivered_size": list(self.delivered_size),
            "scale_factor": round(self.scale_factor, 4),
            "estimated_tokens": self.estimated_tokens,
            "is_collage": self.is_collage,
            "collage_forbidden_reason": self.collage_forbidden_reason,
            "source_views": list(self.source_views),
        }


@dataclass(frozen=True, slots=True)
class VlmCallPacket:
    """One bounded VLM call payload respecting image count and vision token limits."""

    packet_id: str
    purpose: Literal["overview_geometry", "focus_inspection", "material_review", "extra_coverage"]
    images: tuple[VlmImageItem, ...]
    total_estimated_tokens: int
    forbid_real_color_claims: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "purpose": self.purpose,
            "images": [im.to_dict() for im in self.images],
            "total_estimated_tokens": self.total_estimated_tokens,
            "forbid_real_color_claims": self.forbid_real_color_claims,
        }


@dataclass(frozen=True, slots=True)
class VlmEvidencePackage:
    """Complete VLM grouping plan preserving full-resolution originals and protecting small features."""

    profile: VlmProfile
    packets: tuple[VlmCallPacket, ...]
    preserved_originals: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "packets": [p.to_dict() for p in self.packets],
            "preserved_originals": list(self.preserved_originals),
        }


def _safe_scale_for_item(
    width: int,
    height: int,
    profile: VlmProfile,
    *,
    feature_size_px: float | None = None,
    protect_small_detail: bool = False,
) -> float:
    max_edge = max(width, height)
    if max_edge <= profile.max_image_edge_px:
        return 1.0
    target_scale = profile.max_image_edge_px / float(max_edge)
    if protect_small_detail and feature_size_px is not None and feature_size_px > 0.0:
        min_allowed_scale = min(1.0, profile.min_feature_px_after_scale / feature_size_px)
        return max(target_scale, min_allowed_scale)
    if protect_small_detail:
        # Never crush close-up detail below 0.75x when projector limit would shrink it aggressively.
        return max(target_scale, 0.75)
    return target_scale


def _split_into_packets(
    prefix: str,
    purpose: Literal["overview_geometry", "focus_inspection", "material_review", "extra_coverage"],
    items: Sequence[VlmImageItem],
    profile: VlmProfile,
    *,
    forbid_real_color_claims: bool,
) -> list[VlmCallPacket]:
    packets: list[VlmCallPacket] = []
    batch: list[VlmImageItem] = []
    batch_tokens = 0
    for item in items:
        if batch and (
            len(batch) >= profile.max_images_per_call
            or batch_tokens + item.estimated_tokens > profile.max_vision_tokens_per_call
        ):
            packets.append(
                VlmCallPacket(
                    packet_id=f"{prefix}_{len(packets)}",
                    purpose=purpose,
                    images=tuple(batch),
                    total_estimated_tokens=batch_tokens,
                    forbid_real_color_claims=forbid_real_color_claims,
                )
            )
            batch = []
            batch_tokens = 0
        batch.append(item)
        batch_tokens += item.estimated_tokens
    if batch:
        packets.append(
            VlmCallPacket(
                packet_id=f"{prefix}_{len(packets)}",
                purpose=purpose,
                images=tuple(batch),
                total_estimated_tokens=batch_tokens,
                forbid_real_color_claims=forbid_real_color_claims,
            )
        )
    return packets


def package_for_vlm(
    views: Sequence[ViewEvidence],
    *,
    stage: ReviewStage,
    profile: VlmProfile | None = None,
    focus_pairs: Sequence[FramedFocusPair] = (),
    coverage_metrics: Sequence[InstanceVisibilityMetrics] = (),
) -> VlmEvidencePackage:
    """Group rendered frames into local-VLM packets respecting resolution, projector, and context.

    * Originals are always preserved verbatim.
    * Close-ups and small details are NEVER merged into an unreadable collage
      and NEVER downscaled below ``profile.min_feature_px_after_scale``.
    * Diagnostic ID passes are NEVER placed inside ``material_review`` packets.
    """
    prof = profile or VlmProfile()
    view_by_id = {v.view_id: v for v in views}
    originals = tuple(sorted({art.path for v in views for art in v.passes.values()}))

    min_feat_by_view: dict[str, float] = {}
    for m in coverage_metrics:
        if m.visible_pixels > 0:
            prev = min_feat_by_view.get(m.view_id)
            min_feat_by_view[m.view_id] = m.feature_size_px if prev is None else min(prev, m.feature_size_px)

    packets: list[VlmCallPacket] = []

    # 1. Overview geometry views (standard views)
    std_views = [v for v in views if v.camera.kind == "standard"]
    overview_items: list[VlmImageItem] = []
    preferred_overview_pass: RenderPassKind = "color" if stage == "micro" else "neutral_geometry"
    for v in std_views:
        art = v.passes.get(preferred_overview_pass) or v.passes.get("neutral_geometry") or v.passes.get("color")
        if art is None:
            continue
        feat_px = min_feat_by_view.get(v.view_id)
        # Check if a 2x2 collage would shrink cells below min_collage_cell_px or shrink small features below floor.
        collage_blocked: str | None = None
        if not prof.allow_overview_collage:
            collage_blocked = "profile_disables_collage"
        elif stage != "blockout":
            collage_blocked = f"stage_{stage}_requires_uncollapsed_individual_views"
        elif (prof.max_image_edge_px // 2) < prof.min_collage_cell_px:
            collage_blocked = (
                f"2x2_collage_cell_{prof.max_image_edge_px // 2}px_below_min_{prof.min_collage_cell_px}px"
            )
        elif feat_px is not None and (feat_px * 0.5) < prof.min_feature_px_after_scale:
            collage_blocked = f"collage_would_shrink_feature_{feat_px:.1f}px_below_{prof.min_feature_px_after_scale}px"

        scale = _safe_scale_for_item(
            art.width, art.height, prof, feature_size_px=feat_px, protect_small_detail=stage != "blockout"
        )
        dw, dh = max(1, round(art.width * scale)), max(1, round(art.height * scale))
        overview_items.append(
            VlmImageItem(
                view_id=v.view_id,
                pass_kind=art.pass_kind,
                original_path=art.path,
                delivered_path=art.path,
                original_size=(art.width, art.height),
                delivered_size=(dw, dh),
                scale_factor=scale,
                estimated_tokens=prof.estimate_tokens(dw, dh),
                is_collage=False,
                collage_forbidden_reason=collage_blocked,
                source_views=(v.view_id,),
            )
        )
    if overview_items:
        # Blockout MAY use a single 2x2 collage ONLY when explicitly safe (every cell >= min_collage_cell_px
        # and no tracked feature drops below min_feature_px_after_scale).
        can_collage = (
            stage == "blockout"
            and len(overview_items) == 4
            and all(im.collage_forbidden_reason is None for im in overview_items)
        )
        if can_collage:
            cell = min(prof.max_image_edge_px // 2, overview_items[0].original_size[0])
            cw, ch = cell * 2, cell * 2
            collage_item = VlmImageItem(
                view_id="blockout_overview_grid",
                pass_kind=overview_items[0].pass_kind,
                original_path=overview_items[0].original_path,
                delivered_path="vlm/blockout_overview_grid.png",
                original_size=(cw, ch),
                delivered_size=(cw, ch),
                scale_factor=cell / float(max(1, overview_items[0].original_size[0])),
                estimated_tokens=prof.estimate_tokens(cw, ch),
                is_collage=True,
                collage_forbidden_reason=None,
                source_views=tuple(im.view_id for im in overview_items),
            )
            packets.append(
                VlmCallPacket(
                    packet_id="overview_geometry_0",
                    purpose="overview_geometry",
                    images=(collage_item,),
                    total_estimated_tokens=collage_item.estimated_tokens,
                    forbid_real_color_claims=True,
                )
            )
        else:
            packets.extend(
                _split_into_packets(
                    "overview_geometry",
                    "overview_geometry",
                    overview_items,
                    prof,
                    forbid_real_color_claims=preferred_overview_pass in DIAGNOSTIC_ONLY_PASSES,
                )
            )

    # 2. Focus inspection packets (ALWAYS individual full-clarity context + closeup, NEVER collaged!)
    for fp in focus_pairs:
        c_view = view_by_id.get(fp.closeup_camera.view_id)
        if c_view is None:
            continue
        pair_items: list[VlmImageItem] = []
        ctx_view = view_by_id.get(fp.context_view_id)
        if ctx_view is not None:
            ctx_art = ctx_view.passes.get(preferred_overview_pass) or ctx_view.passes.get("neutral_geometry")
            if ctx_art is not None:
                ctx_path = c_view.context_overlay_path or ctx_art.path
                s_ctx = _safe_scale_for_item(ctx_art.width, ctx_art.height, prof, protect_small_detail=False)
                cw, ch = max(1, round(ctx_art.width * s_ctx)), max(1, round(ctx_art.height * s_ctx))
                pair_items.append(
                    VlmImageItem(
                        view_id=ctx_view.view_id,
                        pass_kind=ctx_art.pass_kind,
                        original_path=ctx_art.path,
                        delivered_path=ctx_path,
                        original_size=(ctx_art.width, ctx_art.height),
                        delivered_size=(cw, ch),
                        scale_factor=s_ctx,
                        estimated_tokens=prof.estimate_tokens(cw, ch),
                        is_collage=False,
                        collage_forbidden_reason="context_paired_with_closeup",
                        source_views=(ctx_view.view_id,),
                    )
                )
        cu_art = (
            c_view.passes.get("color")
            or c_view.passes.get("grazing_color")
            or c_view.passes.get("neutral_geometry")
        )
        if cu_art is not None:
            # Close-up MUST preserve small feature readability!
            feat_px_cu = fp.target.characteristic_size_m * fp.scale.pixels_per_meter
            s_cu = _safe_scale_for_item(
                cu_art.width, cu_art.height, prof, feature_size_px=feat_px_cu, protect_small_detail=True
            )
            dw, dh = max(1, round(cu_art.width * s_cu)), max(1, round(cu_art.height * s_cu))
            pair_items.append(
                VlmImageItem(
                    view_id=c_view.view_id,
                    pass_kind=cu_art.pass_kind,
                    original_path=cu_art.path,
                    delivered_path=c_view.scalebar_overlay_path or cu_art.path,
                    original_size=(cu_art.width, cu_art.height),
                    delivered_size=(dw, dh),
                    scale_factor=s_cu,
                    estimated_tokens=prof.estimate_tokens(dw, dh),
                    is_collage=False,
                    collage_forbidden_reason="closeup_small_detail_never_collaged",
                    source_views=(c_view.view_id,),
                )
            )
        if pair_items:
            packets.extend(
                _split_into_packets(
                    f"focus_{fp.target.target_id}",
                    "focus_inspection",
                    pair_items,
                    prof,
                    forbid_real_color_claims=all(
                        im.pass_kind in DIAGNOSTIC_ONLY_PASSES for im in pair_items
                    ),
                )
            )

    # 3. Extra coverage views
    extra_views = [v for v in views if v.camera.kind == "extra_coverage"]
    extra_items: list[VlmImageItem] = []
    for v in extra_views:
        art = v.passes.get(preferred_overview_pass) or v.passes.get("neutral_geometry") or v.passes.get("color")
        if art is None:
            continue
        s = _safe_scale_for_item(art.width, art.height, prof, protect_small_detail=True)
        dw, dh = max(1, round(art.width * s)), max(1, round(art.height * s))
        extra_items.append(
            VlmImageItem(
                view_id=v.view_id,
                pass_kind=art.pass_kind,
                original_path=art.path,
                delivered_path=art.path,
                original_size=(art.width, art.height),
                delivered_size=(dw, dh),
                scale_factor=s,
                estimated_tokens=prof.estimate_tokens(dw, dh),
                is_collage=False,
                collage_forbidden_reason="extra_coverage_view_kept_individual",
                source_views=(v.view_id,),
            )
        )
    if extra_items:
        packets.extend(
            _split_into_packets(
                "extra_coverage",
                "extra_coverage",
                extra_items,
                prof,
                forbid_real_color_claims=all(im.pass_kind in DIAGNOSTIC_ONLY_PASSES for im in extra_items),
            )
        )

    # 4. Material review packets (STRICTLY real-color + grazing-color + baked-color passes only!)
    mat_items: list[VlmImageItem] = []
    for v in views:
        for pkind in ("color", "grazing_color", "baked_color"):
            art = v.passes.get(pkind)
            if art is None:
                continue
            require_real_color_evidence(art)
            s = _safe_scale_for_item(art.width, art.height, prof, protect_small_detail=True)
            dw, dh = max(1, round(art.width * s)), max(1, round(art.height * s))
            mat_items.append(
                VlmImageItem(
                    view_id=v.view_id,
                    pass_kind=art.pass_kind,
                    original_path=art.path,
                    delivered_path=art.path,
                    original_size=(art.width, art.height),
                    delivered_size=(dw, dh),
                    scale_factor=s,
                    estimated_tokens=prof.estimate_tokens(dw, dh),
                    is_collage=False,
                    collage_forbidden_reason="material_color_evidence_never_collaged",
                    source_views=(v.view_id,),
                )
            )
    if mat_items:
        packets.extend(
            _split_into_packets(
                "material_review",
                "material_review",
                mat_items,
                prof,
                forbid_real_color_claims=False,
            )
        )

    return VlmEvidencePackage(profile=prof, packets=tuple(packets), preserved_originals=originals)


# ------------------------------------ 9. Pure-Stdlib Overlay Annotators (ROI & Scalebar)

# Compact 5x7 pixel font for digits, units and labels (pure stdlib, no Pillow/font dependency).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "m": ("00000", "00000", "11010", "10101", "10101", "10001", "10001"),
    "x": ("00000", "00000", "10001", "01010", "00100", "01010", "10001"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
}


def _draw_text_5x7(
    pixels: list[tuple[int, int, int]],
    width: int,
    height: int,
    x0: int,
    y0: int,
    text: str,
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    cx = x0
    for ch in text.lower():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for ry, row in enumerate(glyph):
            py = y0 + ry
            if not (0 <= py < height):
                continue
            for rx, bit in enumerate(row):
                if bit == "1":
                    px = cx + rx
                    if 0 <= px < width:
                        pixels[py * width + px] = color
        cx += 6


def annotate_context_roi(
    source_png: Path,
    dest_png: Path,
    roi_px: tuple[int, int, int, int],
    *,
    border_color: tuple[int, int, int] = (235, 64, 52),
    thickness: int = 2,
) -> Path:
    """Create a non-destructive copy of ``source_png`` with a highlighted ROI rectangle."""
    w, h, pixels = load_png_rgb(source_png)
    out = list(pixels)
    x0, y0, x1, y1 = roi_px
    x0, x1 = max(0, min(w - 1, x0)), max(0, min(w - 1, x1))
    y0, y1 = max(0, min(h - 1, y0)), max(0, min(h - 1, y1))
    for t in range(thickness):
        for x in range(max(0, x0 - t), min(w, x1 + t + 1)):
            for y in (max(0, y0 - t), min(h - 1, y1 + t)):
                out[y * w + x] = border_color
        for y in range(max(0, y0 - t), min(h, y1 + t + 1)):
            for x in (max(0, x0 - t), min(w - 1, x1 + t)):
                out[y * w + x] = border_color
    return save_png_rgb(dest_png, w, h, out)


def annotate_closeup_scalebar(
    source_png: Path,
    dest_png: Path,
    scale: ScaleAnnotation,
) -> Path:
    """Create a non-destructive copy of ``source_png`` with a crisp metric scale bar + zoom badge."""
    w, h, pixels = load_png_rgb(source_png)
    out = list(pixels)
    bar_px = max(12, min(w - 24, scale.scale_bar_px))
    label = f"{scale.scale_bar_label} {scale.zoom_factor_vs_context:.1f}x"
    box_w = max(bar_px + 16, len(label) * 6 + 16)
    box_h = 26
    bx0 = 10
    by0 = max(4, h - box_h - 10)
    bx1 = min(w - 4, bx0 + box_w)
    by1 = min(h - 4, by0 + box_h)

    # Dark semi-opaque backdrop for readability.
    for y in range(by0, by1):
        for x in range(bx0, bx1):
            r, g, b = out[y * w + x]
            out[y * w + x] = (r // 4, g // 4, b // 4)
    # Crisp white scale bar with end ticks.
    bar_y = by1 - 7
    bar_x0 = bx0 + 8
    bar_x1 = min(bx1 - 8, bar_x0 + bar_px)
    for x in range(bar_x0, bar_x1 + 1):
        for dy in (0, 1):
            if 0 <= bar_y + dy < h:
                out[(bar_y + dy) * w + x] = (255, 255, 255)
    for x in (bar_x0, bar_x1):
        for y in range(max(0, bar_y - 3), min(h, bar_y + 4)):
            out[y * w + x] = (255, 255, 255)
    _draw_text_5x7(out, w, h, bx0 + 8, by0 + 5, label, (255, 255, 255))
    return save_png_rgb(dest_png, w, h, out)


# ------------------------------------ 10. Per-Part Report & ReviewBundle Container


@dataclass(frozen=True, slots=True)
class PartEvidenceReport:
    """Per-part drilldown linking overview views, close-up fragments, maps, coverage, and verdicts."""

    part_id: str
    instance_ids: tuple[str, ...]
    overview_views: tuple[dict[str, Any], ...]
    closeup_views: tuple[dict[str, Any], ...]
    maps: tuple[dict[str, Any], ...]
    material_inspection: tuple[MaterialEvidenceSummary, ...]
    coverage: tuple[FeatureCoverageSummary, ...]
    verdict_refs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "instance_ids": list(self.instance_ids),
            "overview_views": list(self.overview_views),
            "closeup_views": list(self.closeup_views),
            "maps": list(self.maps),
            "material_inspection": [m.to_dict() for m in self.material_inspection],
            "coverage": [c.to_dict() for c in self.coverage],
            "verdict_refs": list(self.verdict_refs),
        }


@dataclass(frozen=True, slots=True)
class ReviewBundle:
    """Complete multi-view evidence bundle for one exact candidate revision."""

    bundle_id: str
    stage: ReviewStage
    dependencies: EvidenceDependencies
    camera_lock: CameraLock
    color_management: ColorManagementSpec
    views: tuple[ViewEvidence, ...]
    focus_pairs: tuple[FramedFocusPair, ...]
    instance_palette: dict[str, tuple[int, int, int]]
    material_palette: dict[str, tuple[int, int, int]]
    visibility_metrics: tuple[InstanceVisibilityMetrics, ...]
    coverage: tuple[FeatureCoverageSummary, ...]
    material_inspections: tuple[MaterialEvidenceSummary, ...]
    vlm_package: VlmEvidencePackage
    part_reports: dict[str, PartEvidenceReport]
    baked_maps: dict[str, str] = field(default_factory=dict)
    verdicts: tuple[ReviewVerdict, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def bundle_digest(self) -> str:
        return self.dependencies.bundle_digest

    def issue_verdict(
        self,
        verdict_id: str,
        status: VerdictStatus,
        *,
        part_ids: Sequence[str] = (),
        view_ids: Sequence[str] | None = None,
        reasons: Sequence[str] = (),
    ) -> ReviewVerdict:
        """Create a verdict cryptographically pinned to this bundle's dependencies and cited views."""
        ev_digests: dict[str, str] = {}
        selected_views = (
            [v for v in self.views if v.view_id in set(view_ids)] if view_ids is not None else list(self.views)
        )
        for v in selected_views:
            ev_digests[v.view_id] = v.dependency_digest
            for pk, art in v.passes.items():
                ev_digests[f"{v.view_id}:{pk}"] = art.dependency_digest
        return ReviewVerdict(
            verdict_id=verdict_id,
            bundle_id=self.bundle_id,
            bundle_digest=self.bundle_digest,
            dependencies=self.dependencies,
            status=status,
            evidence_digests=ev_digests,
            part_ids=tuple(part_ids),
            reasons=tuple(reasons),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "bundle_id": self.bundle_id,
            "bundle_digest": self.bundle_digest,
            "stage": self.stage,
            "dependencies": self.dependencies.to_dict(),
            "camera_lock": self.camera_lock.to_dict(),
            "color_management": self.color_management.to_dict(),
            "views": [v.to_dict() for v in self.views],
            "focus_pairs": [fp.to_dict() for fp in self.focus_pairs],
            "instance_palette": {k: list(v) for k, v in sorted(self.instance_palette.items())},
            "material_palette": {k: list(v) for k, v in sorted(self.material_palette.items())},
            "visibility_metrics": [m.to_dict() for m in self.visibility_metrics],
            "coverage": [c.to_dict() for c in self.coverage],
            "material_inspections": [m.to_dict() for m in self.material_inspections],
            "vlm_package": self.vlm_package.to_dict(),
            "part_reports": {k: self.part_reports[k].to_dict() for k in sorted(self.part_reports)},
            "baked_maps": dict(sorted(self.baked_maps.items())),
            "verdicts": [v.to_dict() for v in self.verdicts],
            "metadata": dict(self.metadata),
        }


def build_part_reports(
    *,
    part_to_instances: Mapping[str, Sequence[str]],
    views: Sequence[ViewEvidence],
    focus_pairs: Sequence[FramedFocusPair],
    visibility_metrics: Sequence[InstanceVisibilityMetrics],
    coverage: Sequence[FeatureCoverageSummary],
    material_inspections: Sequence[MaterialEvidenceSummary],
    baked_maps_by_part: Mapping[str, Mapping[str, str]] | None = None,
    verdicts: Sequence[ReviewVerdict] = (),
) -> dict[str, PartEvidenceReport]:
    """Build per-part drilldown reports linking overview, local closeup fragment, and maps."""
    view_by_id = {v.view_id: v for v in views}
    reports: dict[str, PartEvidenceReport] = {}

    for part_id in sorted(part_to_instances):
        inst_ids = tuple(sorted(part_to_instances[part_id]))
        inst_set = set(inst_ids)

        # 1. Overview views where this part is visible (ordered by visible pixels desc)
        part_vis = [m for m in visibility_metrics if m.instance_id in inst_set]
        by_view_vis: dict[str, list[InstanceVisibilityMetrics]] = defaultdict(list)
        for m in part_vis:
            by_view_vis[m.view_id].append(m)

        overviews: list[dict[str, Any]] = []
        for v in views:
            if v.camera.kind not in ("standard", "extra_coverage"):
                continue
            rows = by_view_vis.get(v.view_id, [])
            vis_px = sum(r.visible_pixels for r in rows)
            primary_pass = (
                v.passes.get("color")
                or v.passes.get("neutral_geometry")
                or next(iter(v.passes.values()), None)
            )
            if primary_pass is None:
                continue
            overviews.append({
                "view_id": v.view_id,
                "pass_kind": primary_pass.pass_kind,
                "path": primary_pass.path,
                "visible_pixels": vis_px,
                "min_occlusion_ratio": round(min((r.occlusion_ratio for r in rows), default=1.0), 4),
            })
        overviews.sort(key=lambda item: (-item["visible_pixels"], item["view_id"]))

        # 2. Close-up fragments touching this part (or its instances)
        closeups: list[dict[str, Any]] = []
        for fp in focus_pairs:
            if part_id not in fp.target.part_ids and not (set(fp.target.instance_ids) & inst_set):
                continue
            cu_view = view_by_id.get(fp.closeup_camera.view_id)
            if cu_view is None:
                continue
            cu_pass = (
                cu_view.passes.get("color")
                or cu_view.passes.get("grazing_color")
                or cu_view.passes.get("neutral_geometry")
                or next(iter(cu_view.passes.values()), None)
            )
            if cu_pass is None:
                continue
            closeups.append({
                "target_id": fp.target.target_id,
                "kind": fp.target.kind,
                "source_ref": fp.target.source_ref,
                "view_id": cu_view.view_id,
                "path": cu_pass.path,
                "scalebar_overlay_path": cu_view.scalebar_overlay_path,
                "context_view_id": fp.context_view_id,
                "context_overlay_path": cu_view.context_overlay_path,
                "scale": fp.scale.to_dict(),
            })

        # 3. Maps: rendered diagnostic/material passes for best overview + any baked PBR maps for this part!
        maps: list[dict[str, Any]] = []
        best_ov_id = overviews[0]["view_id"] if overviews else None
        if best_ov_id and best_ov_id in view_by_id:
            bv = view_by_id[best_ov_id]
            for pk in ("silhouette", "normal", "depth", "instance_id", "material_id", "grazing_color", "baked_color"):
                if pk in bv.passes:
                    art = bv.passes[pk]
                    maps.append({
                        "kind": f"pass:{pk}",
                        "view_id": best_ov_id,
                        "path": art.path,
                        "diagnostic_only": pk in DIAGNOSTIC_ONLY_PASSES,
                    })
        for map_name, map_path in sorted((baked_maps_by_part or {}).get(part_id, {}).items()):
            maps.append({
                "kind": f"baked:{map_name}",
                "view_id": None,
                "path": map_path,
                "diagnostic_only": False,
            })

        part_mats = tuple(m for m in material_inspections if m.part_id == part_id)
        part_cov = tuple(c for c in coverage if part_id in c.part_ids or c.subject_id in inst_set)
        part_verdicts = tuple(
            v.verdict_id for v in verdicts if not v.part_ids or part_id in v.part_ids
        )

        reports[part_id] = PartEvidenceReport(
            part_id=part_id,
            instance_ids=inst_ids,
            overview_views=tuple(overviews),
            closeup_views=tuple(closeups),
            maps=tuple(maps),
            material_inspection=part_mats,
            coverage=part_cov,
            verdict_refs=part_verdicts,
        )
    return reports


def _render_html_report(bundle: ReviewBundle) -> str:
    """Render a standalone browsable HTML inspector linking every part's overview, closeup, and maps."""
    parts_html: list[str] = []
    for pid, pr in sorted(bundle.part_reports.items()):
        ov_links = "".join(
            f'<li><a href="{html.escape(str(item["path"]))}">{html.escape(str(item["view_id"]))} '
            f'({html.escape(str(item["pass_kind"]))}, {item["visible_pixels"]} px)</a></li>'
            for item in pr.overview_views
        )
        cu_links = "".join(
            f'<li><a href="{html.escape(str(item["path"]))}">{html.escape(str(item["target_id"]))} '
            f'({html.escape(str(item["kind"]))})</a>'
            + (
                f' | <a href="{html.escape(str(item["scalebar_overlay_path"]))}">scalebar</a>'
                if item.get("scalebar_overlay_path")
                else ""
            )
            + (
                f' | <a href="{html.escape(str(item["context_overlay_path"]))}">context ROI</a>'
                if item.get("context_overlay_path")
                else ""
            )
            + "</li>"
            for item in pr.closeup_views
        )
        map_links = "".join(
            f'<li><a href="{html.escape(str(item["path"]))}">{html.escape(str(item["kind"]))}</a></li>'
            for item in pr.maps
        )
        parts_html.append(
            f"<section><h2>Part: {html.escape(pid)}</h2>"
            f"<h3>Overview views</h3><ul>{ov_links or '<li>none</li>'}</ul>"
            f"<h3>Close-up fragments</h3><ul>{cu_links or '<li>none</li>'}</ul>"
            f"<h3>Maps</h3><ul>{map_links or '<li>none</li>'}</ul>"
            f"</section>"
        )
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>ReviewBundle {html.escape(bundle.bundle_id)} ({html.escape(bundle.stage)})</title>"
        "<style>body{font-family:sans-serif;max-width:960px;margin:24px auto;line-height:1.5;}"
        "code{background:#f2f4f8;padding:2px 5px;border-radius:3px;}"
        "section{border:1px solid #d5dbe6;padding:12px 16px;margin:14px 0;border-radius:6px;}</style>"
        "</head><body>"
        f"<h1>ReviewBundle: {html.escape(bundle.bundle_id)}</h1>"
        f"<p>Stage: <code>{html.escape(bundle.stage)}</code> | "
        f"Digest: <code>{html.escape(bundle.bundle_digest[:16])}</code> | "
        f"Poses: <code>{html.escape(bundle.dependencies.poses_digest[:12])}</code> | "
        f"Materials: <code>{html.escape(bundle.dependencies.materials_digest[:12])}</code> | "
        f"Cameras: <code>{html.escape(bundle.dependencies.cameras_digest[:12])}</code></p>"
        + "".join(parts_html)
        + "</body></html>"
    )


def write_review_bundle(bundle: ReviewBundle, output_dir: Path) -> Path:
    """Atomically write ``review_bundle.json``, ``part_reports/<part>.json``, and ``review_report.html``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "part_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    def _atomic_write_text(dest: Path, text: str) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=str(dest.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp_path, dest)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    manifest_path = output_dir / "review_bundle.json"
    _atomic_write_text(manifest_path, json.dumps(bundle.to_dict(), indent=2, sort_keys=True))
    for pid, pr in bundle.part_reports.items():
        safe_pid = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in pid)
        _atomic_write_text(reports_dir / f"{safe_pid}.json", json.dumps(pr.to_dict(), indent=2, sort_keys=True))
    _atomic_write_text(output_dir / "review_report.html", _render_html_report(bundle))
    return manifest_path


def load_review_bundle(bundle_dir: Path, *, verify_files: bool = True) -> dict[str, Any]:
    """Load ``review_bundle.json`` and optionally verify all referenced evidence files exist on disk."""
    manifest_path = bundle_dir / "review_bundle.json"
    if not manifest_path.is_file():
        raise ReviewBundleError(f"missing review bundle manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify_files:
        for view in data.get("views", []):
            for pk, art in (view.get("passes") or {}).items():
                rel = art.get("path", "")
                p = Path(rel) if Path(rel).is_absolute() else (bundle_dir / rel)
                if not p.is_file():
                    raise ReviewBundleError(f"missing evidence file for {view.get('view_id')}:{pk}: {p}")
    return data


# ---------------------- 11. Pure-Stdlib Cheap Blockout Software Multi-Pass Renderer


def _rasterize_scene_view(
    world_instances: Mapping[str, tuple[str, MeshSurface]],
    camera: ReviewCamera,
    instance_palette: Mapping[str, tuple[int, int, int]],
    material_palette: Mapping[str, tuple[int, int, int]],
    instance_material_id: Mapping[str, str],
) -> dict[str, Any]:
    """Fast pure-Python Z-buffered multi-pass rasterizer for cheap Blockout projections.

    Produces aligned buffers for ``neutral_geometry``, ``silhouette``, ``depth``
    (linear metric depth), ``normal`` (world normal), ``instance_id`` (exact RGB),
    and ``material_id`` (exact RGB) without launching Blender.
    """
    w, h = camera.resolution_x, camera.resolution_y
    n_px = w * h
    bg_clay = (240, 243, 248)
    clay_buf: list[tuple[int, int, int]] = [bg_clay] * n_px
    sil_buf: list[tuple[int, int, int]] = [(0, 0, 0)] * n_px
    inst_buf: list[tuple[int, int, int]] = [(0, 0, 0)] * n_px
    mat_buf: list[tuple[int, int, int]] = [(0, 0, 0)] * n_px
    nrm_buf: list[tuple[int, int, int]] = [(128, 128, 128)] * n_px
    depth_buf: list[float] = [math.inf] * n_px

    right, cam_up, forward = camera.basis()
    light_dir = _unit(_add(_add(_mul(right, -0.35), _mul(cam_up, 0.55)), _mul(forward, -0.76)))

    for iid in sorted(world_instances):
        _, surf = world_instances[iid]
        ic = instance_palette[iid]
        mid = instance_material_id.get(iid, iid)
        mc = material_palette[mid]
        projected = [camera.project_point(v) for v in surf.vertices]
        fnorms = surf.face_normals()
        for fi, (i0, i1, i2) in enumerate(surf.faces):
            p0, p1, p2 = projected[i0], projected[i1], projected[i2]
            if p0 is None or p1 is None or p2 is None:
                continue
            fn = fnorms[fi]
            # Back-face culling against view vector.
            if _dot(fn, forward) >= 0.0:
                continue
            ax, ay, az = p0
            bx, by, bz = p1
            cx, cy, cz = p2
            area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(area) < 1e-8:
                continue
            inv_area = 1.0 / area
            x0 = max(0, int(math.floor(min(ax, bx, cx))))
            x1 = min(w - 1, int(math.ceil(max(ax, bx, cx))))
            y0 = max(0, int(math.floor(min(ay, by, cy))))
            y1 = min(h - 1, int(math.ceil(max(ay, by, cy))))
            if x0 > x1 or y0 > y1:
                continue
            # Neutral matte clay shading (purely geometric, NO instance/ID color tinting!)
            ndotl = max(0.0, _dot(fn, light_dir))
            shade = int(round((0.32 + 0.62 * ndotl) * 215.0))
            clay_rgb = (shade, shade, shade)
            nrm_rgb = (
                max(0, min(255, round((fn[0] * 0.5 + 0.5) * 255.0))),
                max(0, min(255, round((fn[1] * 0.5 + 0.5) * 255.0))),
                max(0, min(255, round((fn[2] * 0.5 + 0.5) * 255.0))),
            )
            for py in range(y0, y1 + 1):
                sy = py + 0.5
                row_off = py * w
                for px in range(x0, x1 + 1):
                    sx = px + 0.5
                    u = ((sx - ax) * (cy - ay) - (sy - ay) * (cx - ax)) * inv_area
                    if u < -1e-6:
                        continue
                    v = ((bx - ax) * (sy - ay) - (by - ay) * (sx - ax)) * inv_area
                    if v < -1e-6 or u + v > 1.0 + 1e-6:
                        continue
                    z = az + u * (bz - az) + v * (cz - az)
                    idx = row_off + px
                    if z < depth_buf[idx]:
                        depth_buf[idx] = z
                        clay_buf[idx] = clay_rgb
                        sil_buf[idx] = (255, 255, 255)
                        inst_buf[idx] = ic
                        mat_buf[idx] = mc
                        nrm_buf[idx] = nrm_rgb

    # Encode metric linear depth into 16-bit samples using camera-anchored [near, far].
    finite_depths = [d for d in depth_buf if math.isfinite(d)]
    cam_dist = camera.distance_to_target()
    near_m = max(camera.clip_start, min(finite_depths) * 0.9 if finite_depths else cam_dist * 0.25)
    far_m = max(near_m + 0.05, max(finite_depths) * 1.1 if finite_depths else cam_dist * 2.5)
    span_m = max(1e-6, far_m - near_m)
    depth01 = [
        1.0 if not math.isfinite(d) else max(0.0, min(65534.0 / 65535.0, (d - near_m) / span_m))
        for d in depth_buf
    ]
    return {
        "neutral_geometry": clay_buf,
        "silhouette": sil_buf,
        "instance_id": inst_buf,
        "material_id": mat_buf,
        "normal": nrm_buf,
        "depth01": depth01,
        "depth_near_m": near_m,
        "depth_far_m": far_m,
    }


def render_blockout_bundle(
    scene_doc: Mapping[str, Any],
    output_dir: Path,
    *,
    bundle_id: str = "blockout_review",
    camera_lock: CameraLock | None = None,
    budget: ViewBudget | None = None,
    vlm_profile: VlmProfile | None = None,
    include_back: bool = False,
    include_bottom: bool = False,
    include_focus_closeups: bool = False,
    detail_ledger: Mapping[str, Any] | None = None,
    resolution: tuple[int, int] = (256, 256),
) -> ReviewBundle:
    """Build a complete cheap Blockout ReviewBundle in pure Python (zero Blender overhead).

    Uses actual posed world meshes (including final roll!) and locked cameras so
    two blockout revisions compare directly at identical scale.
    """
    view_budget = budget or ViewBudget()
    policy = stage_policy("blockout")
    parts_by_id = {str(p["part_id"]): p for p in (scene_doc.get("parts") or [])}
    part_sizes: dict[str, Vec3] = {}
    for p in (scene_doc.get("plan") or {}).get("parts", []):
        sz = p.get("size_m") or [1.0, 1.0, 1.0]
        part_sizes[str(p["id"])] = (float(sz[0]), float(sz[1]), float(sz[2]))

    world_instances: dict[str, tuple[str, MeshSurface]] = {}
    instance_poses: dict[str, tuple[Vec3, Vec3, Vec3]] = {}
    part_to_instances: dict[str, list[str]] = defaultdict(list)
    instance_material_id: dict[str, str] = {}
    seams_by_instance: dict[str, list[tuple[int, int]]] = {}

    all_lo = [math.inf, math.inf, math.inf]
    all_hi = [-math.inf, -math.inf, -math.inf]

    for inst in sorted(scene_doc.get("instances") or [], key=lambda x: str(x["id"])):
        iid = str(inst["id"])
        pid = str(inst["part"])
        p_entry = parts_by_id[pid]
        geom = p_entry["geometry"]
        raw_verts = geom.get("vertices_m") or geom.get("vertices") or []
        raw_faces = geom.get("faces") or []
        tris: list[tuple[int, int, int]] = []
        for f in raw_faces:
            if len(f) >= 3:
                for k in range(1, len(f) - 1):
                    tris.append((int(f[0]), int(f[k]), int(f[k + 1])))
        local_surf = MeshSurface(
            vertices=tuple((float(v[0]), float(v[1]), float(v[2])) for v in raw_verts),
            faces=tuple(tris),
            labels=(pid,) * len(tris),
        )
        sz = part_sizes.get(pid)
        pivot = (0.5 * sz[0], 0.5 * sz[1], 0.5 * sz[2]) if sz is not None else (0.0, 0.0, 0.0)
        loc = _check_vec3(inst.get("location", [0.0, 0.0, 0.0]), f"instance[{iid}].location")
        rot = _check_vec3(inst.get("rotation", [0.0, 0.0, 0.0]), f"instance[{iid}].rotation")
        scl = _check_vec3(inst.get("scale", [1.0, 1.0, 1.0]), f"instance[{iid}].scale")
        wsurf = transform_mesh_to_world(local_surf, location=loc, rotation_deg=rot, scale=scl, pivot=pivot)
        world_instances[iid] = (pid, wsurf)
        instance_poses[iid] = (loc, rot, pivot)
        part_to_instances[pid].append(iid)
        instance_material_id[iid] = f"mat_{pid}"
        if geom.get("seams"):
            seams_by_instance[iid] = [(int(a), int(b)) for a, b in geom["seams"]]
        lo, hi = wsurf.bounds()
        for ax in range(3):
            all_lo[ax] = min(all_lo[ax], lo[ax])
            all_hi[ax] = max(all_hi[ax], hi[ax])

    if not world_instances:
        raise ReviewBundleError("scene_doc contains no instances")

    lock = camera_lock or build_camera_lock(
        (all_lo[0], all_lo[1], all_lo[2]),
        (all_hi[0], all_hi[1], all_hi[2]),
        resolution_x=resolution[0],
        resolution_y=resolution[1],
    )
    focus_targets = extract_focus_targets(
        world_instances,
        seams_by_instance=seams_by_instance,
        detail_ledger=detail_ledger,
        instance_poses=instance_poses,
    )
    std_cams = build_standard_views(
        lock,
        stage="blockout",
        include_back=include_back,
        include_bottom=include_bottom,
        focus_targets=focus_targets if include_focus_closeups else (),
    )
    focus_pairs = (
        plan_focus_views(focus_targets, std_cams, budget=view_budget, closeup_resolution=resolution)
        if include_focus_closeups and focus_targets
        else ()
    )

    inst_palette = {iid: deterministic_id_color(i + 1) for i, iid in enumerate(sorted(world_instances))}
    mat_ids = sorted(set(instance_material_id.values()))
    mat_palette = {mid: deterministic_id_color(i + 1) for i, mid in enumerate(mat_ids)}
    inst_to_part = {iid: pid for iid, (pid, _) in world_instances.items()}

    render_settings = {
        "stage": "blockout",
        "engine": policy.engine,
        "resolution": list(resolution),
        "samples": 1,
        "passes": list(policy.passes),
        "color_management": policy.color_management.to_dict(),
    }
    default_light = LightingSpec(rig="STUDIO_NEUTRAL", params={"mode": "blockout_headlamp"})

    orig_dir = output_dir / "originals"
    orig_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = output_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    cameras_to_render: list[ReviewCamera] = list(std_cams) + [fp.closeup_camera for fp in focus_pairs]
    fp_by_cam = {fp.closeup_camera.view_id: fp for fp in focus_pairs}

    def _render_and_record(
        cams: Sequence[ReviewCamera], *, deps: EvidenceDependencies, added: bool = False,
    ) -> tuple[list[ViewEvidence], list[InstanceVisibilityMetrics]]:
        rendered_views: list[ViewEvidence] = []
        vis_rows: list[InstanceVisibilityMetrics] = []
        for cam in cams:
            bufs = _rasterize_scene_view(world_instances, cam, inst_palette, mat_palette, instance_material_id)
            view_dep = _canonical_digest({
                "candidate": deps.candidate_digest,
                "stage": deps.detail_level,
                "poses": deps.poses_digest,
                "materials": deps.materials_digest,
                "uv": deps.uv_digest,
                "bake_maps": deps.bake_maps_digest,
                "camera": cam.digest(),
                "lighting": default_light.digest(),
                "render_settings": deps.render_settings_digest,
            })
            passes: dict[str, PassArtifact] = {}
            for pkind in ("neutral_geometry", "silhouette", "normal", "instance_id", "material_id"):
                rel = f"originals/{cam.view_id}__{pkind}.png"
                dst = output_dir / rel
                save_png_rgb(dst, cam.resolution_x, cam.resolution_y, bufs[pkind])
                p_dep = _canonical_digest({"view": view_dep, "pass": pkind})
                passes[pkind] = PassArtifact(
                    pass_kind=pkind,  # type: ignore[arg-type]
                    path=rel,
                    width=cam.resolution_x,
                    height=cam.resolution_y,
                    bit_depth=8,
                    color_space="Raw" if pkind in ("normal", "instance_id", "material_id", "silhouette") else "sRGB",
                    dependency_digest=p_dep,
                    sha256=_file_sha256(dst),
                )
            # 16-bit metric linear depth PNG
            rel_d = f"originals/{cam.view_id}__depth.png"
            dst_d = output_dir / rel_d
            save_png_gray16(dst_d, cam.resolution_x, cam.resolution_y, bufs["depth01"])
            passes["depth"] = PassArtifact(
                pass_kind="depth",
                path=rel_d,
                width=cam.resolution_x,
                height=cam.resolution_y,
                bit_depth=16,
                color_space="Non-Color",
                dependency_digest=_canonical_digest({"view": view_dep, "pass": "depth"}),
                sha256=_file_sha256(dst_d),
                metadata={
                    "depth_near_m": round(bufs["depth_near_m"], 6),
                    "depth_far_m": round(bufs["depth_far_m"], 6),
                },
            )
            unocc = {iid: _estimate_unoccluded_pixels(surf, cam) for iid, (_, surf) in world_instances.items()}
            vis_rows.extend(
                analyze_view_masks(
                    cam.view_id,
                    bufs["instance_id"],
                    cam.resolution_x,
                    cam.resolution_y,
                    inst_palette,
                    inst_to_part,
                    silhouette_rgb=bufs["silhouette"],
                    unoccluded_pixels_by_instance=unocc,
                )
            )
            fp = fp_by_cam.get(cam.view_id)
            scale_ov_rel: str | None = None
            ctx_ov_rel: str | None = None
            if fp is not None:
                scale_ov_rel = f"overlays/{cam.view_id}__scalebar.png"
                annotate_closeup_scalebar(
                    output_dir / passes["neutral_geometry"].path, output_dir / scale_ov_rel, fp.scale
                )
                ctx_src = output_dir / f"originals/{fp.context_view_id}__neutral_geometry.png"
                if ctx_src.is_file():
                    ctx_ov_rel = f"overlays/{cam.view_id}__context_roi.png"
                    annotate_context_roi(ctx_src, output_dir / ctx_ov_rel, fp.context_roi_px)
            rendered_views.append(
                ViewEvidence(
                    view_id=cam.view_id,
                    camera=cam,
                    lighting=default_light,
                    passes=passes,
                    dependency_digest=view_dep,
                    added_by_coverage_planner=added,
                    scale=fp.scale if fp is not None else None,
                    context_overlay_path=ctx_ov_rel,
                    scalebar_overlay_path=scale_ov_rel,
                )
            )
        return rendered_views, vis_rows

    # Compute initial dependencies, render initial cameras, evaluate coverage, plan adaptive extra views.
    deps = compute_scene_dependencies(
        scene_doc,
        stage="blockout",
        cameras=cameras_to_render,
        lighting={c.view_id: default_light for c in cameras_to_render},
        render_settings=render_settings,
        detail_ledger=detail_ledger,
    )
    views, vis_metrics = _render_and_record(cameras_to_render, deps=deps, added=False)
    cov_initial = evaluate_coverage(vis_metrics)
    extra_cams, budget_exhausted = plan_adaptive_extra_views(
        cov_initial, world_instances, lock, cameras_to_render, view_budget, stage="blockout"
    )
    added_ids = frozenset(c.view_id for c in extra_cams)
    if extra_cams:
        all_cams = cameras_to_render + list(extra_cams)
        deps = compute_scene_dependencies(
            scene_doc,
            stage="blockout",
            cameras=all_cams,
            lighting={c.view_id: default_light for c in all_cams},
            render_settings=render_settings,
            detail_ledger=detail_ledger,
        )
        # Re-stamp existing views' dependency digests if cameras list expanded?
        # Each view's own dependency_digest depends only on its own camera, not other cameras!
        extra_views, extra_vis = _render_and_record(extra_cams, deps=deps, added=True)
        views.extend(extra_views)
        vis_metrics.extend(extra_vis)

    final_cov = evaluate_coverage(vis_metrics, added_view_ids=added_ids, extra_view_budget_exhausted=budget_exhausted)
    vlm_pkg = package_for_vlm(
        views, stage="blockout", profile=vlm_profile, focus_pairs=focus_pairs, coverage_metrics=vis_metrics
    )
    part_reports = build_part_reports(
        part_to_instances=part_to_instances,
        views=views,
        focus_pairs=focus_pairs,
        visibility_metrics=vis_metrics,
        coverage=final_cov,
        material_inspections=(),
    )

    bundle = ReviewBundle(
        bundle_id=bundle_id,
        stage="blockout",
        dependencies=deps,
        camera_lock=lock,
        color_management=policy.color_management,
        views=tuple(views),
        focus_pairs=focus_pairs,
        instance_palette=inst_palette,
        material_palette=mat_palette,
        visibility_metrics=tuple(vis_metrics),
        coverage=final_cov,
        material_inspections=(),
        vlm_package=vlm_pkg,
        part_reports=part_reports,
        metadata={"bundle_dir": str(output_dir.resolve())},
    )
    write_review_bundle(bundle, output_dir)
    return bundle

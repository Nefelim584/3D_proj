"""F24: micro-details, physical-scale masks, localized displacement, frequency-band split and grazing-light proofs.

Standard library only (with optional ``numpy`` acceleration for large 2D map
resampling), so host Python and Blender's bundled Python share the exact same
contracts, physical mask evaluators, localized conformal subdivision, safety
clamps, anti-double-counting rules, and camera observability diagnostics.

Design invariants:

* Every :class:`DetailEntry` in :class:`MicroDetailLedger` records physical
  characteristic size, amplitude, spatial frequency, region, viewing distance,
  projected pixel width, and mandatory vs background classification.
* Representation selection is physics- and pixel-driven: contour-changing
  features become ``geometry`` (never faked by normal maps); close-up
  resolvable relief becomes localized ``displacement``; fine texture becomes
  ``normal_bump``; reflectance modulation becomes ``roughness``; coloration
  becomes ``base_color``.
* All six surface masks (curvature, accessibility, seam/edge distance,
  orientation, named region, contact) are integrated in physical metres over
  a metric neighborhood radius, so changing mesh subdivision density never
  changes wear width or mask character.
* Aging, dirt, scratches and scuffs are refused unless :class:`SurfaceIntent`
  explicitly authorizes them.
* Physical displacement subdivides ONLY triangles inside the affected active
  region (conformal Red-Green refinement, zero T-junctions, no polygon bloat
  on untouched flats), pins protected zones, clamps inward depth to preserve
  residual wall thickness, clamps outward height to preserve neighbor
  clearance, limits slope gradient, and re-measures silhouette, bounds,
  thickness and collisions after application.
* Dense ``high_source`` and simplified ``render_target`` versions are kept
  separate with an explicit disjoint :class:`FrequencyBandMap` and mask digest:
  dense normal maps strip frequencies already present in geometry/displacement;
  simplified targets bake the surface difference.
* Resolution changes pre-filter signals before downsampling while preserving
  ``physical_extent_m`` bit-for-bit, preventing moiré aliasing.
* Close-up grazing-light ON/OFF verification separates ``camera_cannot_see``
  (sub-pixel, back-facing, out-of-frustum or occluded) from ``no_effect`` and
  ``effect_verified``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import zlib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "DETAIL_CATEGORIES",
    "DISPLACEMENT_MIN_AMPLITUDE_M",
    "DISPLACEMENT_MIN_AMPLITUDE_PX",
    "DISPLACEMENT_MIN_WIDTH_PX",
    "GEOMETRY_MIN_AMPLITUDE_M",
    "INTENT_REQUIRED_KINDS",
    "MAX_DISPLACEMENT_TRIANGLES",
    "MAX_MAP_SIDE",
    "MAX_SUBDIVISION_LEVELS",
    "MICRODETAIL_VERSION",
    "MICRO_LAYER_KINDS",
    "MIN_OBSERVABLE_WIDTH_PX",
    "PHYSICAL_MASK_KINDS",
    "REPRESENTATION_KINDS",
    "SILHOUETTE_MIN_PX",
    "CameraSpec",
    "ContactZone",
    "DetailEntry",
    "DetailObservability",
    "DisplacementResult",
    "DisplacementSpec",
    "DisplacementVerification",
    "DoubleApplicationError",
    "FrequencyBand",
    "FrequencyBandMap",
    "GrazingProofReport",
    "GrazingRig",
    "MaskFieldSet",
    "MeshSurface",
    "MicroDetailBudgetError",
    "MicroDetailError",
    "MicroDetailIntentError",
    "MicroDetailLedger",
    "MicroDetailPackage",
    "MicroLayerSpec",
    "NeighborMesh",
    "NormalMap2D",
    "PhysicalMaskParams",
    "ProtectedZone",
    "RepresentationDecision",
    "ScalarMap",
    "SurfaceIntent",
    "allocate_detail_representations",
    "analyze_detail_observability",
    "apply_localized_displacement",
    "bake_surface_difference_normal_map",
    "combine_normal_maps_rnm",
    "compare_on_off_renders",
    "compute_physical_masks",
    "evaluate_micro_layer",
    "filter_micro_layers_for_intent",
    "height_to_normal_map",
    "load_png_rgb",
    "measure_aliasing_ratio",
    "measure_silhouette_extents",
    "parse_surface_intent",
    "pixels_per_meter",
    "plan_grazing_closeup_rig",
    "resample_normal_map",
    "resample_scalar_map",
    "save_png_gray",
    "save_png_rgb",
    "select_representation",
    "subdivide_affected_region",
    "validate_micro_layers_against_intent",
    "verify_displaced_mesh",
]

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Face = tuple[int, int, int]
Edge = tuple[int, int]

RepresentationKind = Literal["geometry", "displacement", "normal_bump", "roughness", "base_color"]
DetailCategory = Literal["mandatory", "background"]
MicroLayerKind = Literal["pores", "fibers", "weave", "scratches", "wear_scuffs", "dirt", "aging"]
DistributionKind = Literal[
    "uniform", "clustered", "edge_biased", "crevice_biased", "contact_biased", "directional",
]
ProofStatus = Literal["effect_verified", "no_effect", "camera_cannot_see"]

MICRODETAIL_VERSION = 1

REPRESENTATION_KINDS: tuple[RepresentationKind, ...] = (
    "geometry",
    "displacement",
    "normal_bump",
    "roughness",
    "base_color",
)
DETAIL_CATEGORIES: tuple[DetailCategory, ...] = ("mandatory", "background")
MICRO_LAYER_KINDS: tuple[MicroLayerKind, ...] = (
    "pores",
    "fibers",
    "weave",
    "scratches",
    "wear_scuffs",
    "dirt",
    "aging",
)
INTENT_REQUIRED_KINDS: frozenset[str] = frozenset({"scratches", "wear_scuffs", "dirt", "aging"})
PHYSICAL_MASK_KINDS: tuple[str, ...] = (
    "curvature",
    "accessibility",
    "seam_edge_distance",
    "orientation",
    "named_region",
    "contact",
)
DISTRIBUTION_KINDS: tuple[DistributionKind, ...] = (
    "uniform",
    "clustered",
    "edge_biased",
    "crevice_biased",
    "contact_biased",
    "directional",
)

# Representation selection thresholds (physical metres & projected pixels).
SILHOUETTE_MIN_PX = 1.5
GEOMETRY_MIN_AMPLITUDE_M = 0.002
DISPLACEMENT_MIN_AMPLITUDE_PX = 1.0
DISPLACEMENT_MIN_WIDTH_PX = 2.5
DISPLACEMENT_MIN_AMPLITUDE_M = 0.00025
MIN_OBSERVABLE_WIDTH_PX = 1.5

MAX_DISPLACEMENT_TRIANGLES = 65_536
MAX_SUBDIVISION_LEVELS = 6
MAX_MAP_SIDE = 4096

_ID_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.:-]{0,63}$")
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_EPS = 1e-12


class MicroDetailError(ValueError):
    """Base validation or geometric contract error in F24 microdetail processing."""


class MicroDetailBudgetError(MicroDetailError):
    """Subdivision, triangle, or texture resolution budget was exceeded."""


class MicroDetailIntentError(MicroDetailError):
    """Aging, dirt, scratches or wear was assigned without corresponding surface intent."""


class DoubleApplicationError(MicroDetailError):
    """The same relief signal or frequency band was assigned to both mesh and normal map."""


# --------------------------------------------------------------------------- Basic math & validation helpers


def _check_id(value: object, label: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise MicroDetailError(f"{label} must be a valid identifier (1..64 chars)")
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
        raise MicroDetailError(f"{label} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise MicroDetailError(f"{label} must be finite")
    if minimum is not None:
        if strict_min and num <= minimum:
            raise MicroDetailError(f"{label} must be > {minimum:g}")
        if not strict_min and num < minimum:
            raise MicroDetailError(f"{label} must be >= {minimum:g}")
    if maximum is not None and num > maximum:
        raise MicroDetailError(f"{label} must be <= {maximum:g}")
    return num


def _check_vec3(value: object, label: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise MicroDetailError(f"{label} must be a 3-vector")
    return (
        _check_num(value[0], f"{label}[0]"),
        _check_num(value[1], f"{label}[1]"),
        _check_num(value[2], f"{label}[2]"),
    )


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _unit(v: Vec3, fallback: Vec3 = (0.0, 0.0, 1.0)) -> Vec3:
    length = _norm(v)
    if length <= _EPS:
        return fallback
    return (v[0] / length, v[1] / length, v[2] / length)


def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0 + _EPS:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp01((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _point_to_segment_dist(p: Vec3, a: Vec3, b: Vec3) -> float:
    ab = _sub(b, a)
    ab2 = _dot(ab, ab)
    if ab2 <= _EPS:
        return _norm(_sub(p, a))
    t = _clamp01(_dot(_sub(p, a), ab) / ab2)
    proj = (a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t)
    return _norm(_sub(p, proj))


def _closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    """Exact closest point on triangle (a, b, c) to query point p (Ericson, Real-Time Collision Detection)."""
    ab = _sub(b, a)
    ac = _sub(c, a)
    ap = _sub(p, a)
    d1 = _dot(ab, ap)
    d2 = _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a

    bp = _sub(p, b)
    d3 = _dot(ab, bp)
    d4 = _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return _add(a, _mul(ab, v))

    cp = _sub(p, c)
    d5 = _dot(ab, cp)
    d6 = _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return _add(a, _mul(ac, w))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return _add(b, _mul(_sub(c, b), w))

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return (
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    )


def _ray_triangle_intersect(
    origin: Vec3,
    direction: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    *,
    t_min: float = 1e-7,
) -> float | None:
    """Möller-Trumbore ray-triangle intersection returning distance t > t_min or None."""
    e1 = _sub(b, a)
    e2 = _sub(c, a)
    h = _cross(direction, e2)
    det = _dot(e1, h)
    if abs(det) < 1e-12:
        return None
    inv_det = 1.0 / det
    s = _sub(origin, a)
    u = inv_det * _dot(s, h)
    if u < -1e-7 or u > 1.0 + 1e-7:
        return None
    q = _cross(s, e1)
    v = inv_det * _dot(direction, q)
    if v < -1e-7 or u + v > 1.0 + 1e-7:
        return None
    t = inv_det * _dot(e2, q)
    if t > t_min:
        return t
    return None


def _tri_aabb(a: Vec3, b: Vec3, c: Vec3) -> tuple[Vec3, Vec3]:
    return (
        (min(a[0], b[0], c[0]), min(a[1], b[1], c[1]), min(a[2], b[2], c[2])),
        (max(a[0], b[0], c[0]), max(a[1], b[1], c[1]), max(a[2], b[2], c[2])),
    )


def _aabb_overlaps_sphere(lo: Vec3, hi: Vec3, center: Vec3, radius: float) -> bool:
    sq = 0.0
    for k in range(3):
        if center[k] < lo[k]:
            d = lo[k] - center[k]
            sq += d * d
        elif center[k] > hi[k]:
            d = center[k] - hi[k]
            sq += d * d
    return sq <= radius * radius


def _aabb_overlaps(a_lo: Vec3, a_hi: Vec3, b_lo: Vec3, b_hi: Vec3, margin: float = 0.0) -> bool:
    return (
        a_lo[0] <= b_hi[0] + margin
        and a_hi[0] + margin >= b_lo[0]
        and a_lo[1] <= b_hi[1] + margin
        and a_hi[1] + margin >= b_lo[1]
        and a_lo[2] <= b_hi[2] + margin
        and a_hi[2] + margin >= b_lo[2]
    )


def _ray_hits_aabb(origin: Vec3, direction: Vec3, lo: Vec3, hi: Vec3, t_max: float = math.inf) -> bool:
    tmin = 0.0
    tmax = t_max
    for k in range(3):
        d = direction[k]
        if abs(d) < 1e-12:
            if origin[k] < lo[k] - 1e-9 or origin[k] > hi[k] + 1e-9:
                return False
        else:
            inv_d = 1.0 / d
            t1 = (lo[k] - origin[k]) * inv_d
            t2 = (hi[k] - origin[k]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmax < tmin:
                return False
    return True


def _tri_tri_intersect(t1: tuple[Vec3, Vec3, Vec3], t2: tuple[Vec3, Vec3, Vec3]) -> bool:
    """Exact 3D triangle-triangle strict interior penetration test via edge-triangle intersection."""
    # Check if any edge of t1 penetrates interior of t2 (or vice-versa).
    for first, second in ((t1, t2), (t2, t1)):
        sa, sb, sc = second
        for i in range(3):
            p0 = first[i]
            p1 = first[(i + 1) % 3]
            edge = _sub(p1, p0)
            elen = _norm(edge)
            if elen <= _EPS:
                continue
            d = _mul(edge, 1.0 / elen)
            t = _ray_triangle_intersect(p0, d, sa, sb, sc, t_min=1e-7)
            if t is not None and t < elen - 1e-7:
                return True
    return False


# --------------------------------------------------------------------------- 1. DetailLedger & Projection


def pixels_per_meter(
    distance_m: float,
    *,
    focal_length_mm: float = 50.0,
    sensor_width_mm: float = 36.0,
    render_width_px: int = 1024,
) -> float:
    """Pinhole perspective projection scale in pixels per metre at viewing ``distance_m``."""
    d = _check_num(distance_m, "distance_m", minimum=0.0, strict_min=True)
    f = _check_num(focal_length_mm, "focal_length_mm", minimum=1.0, maximum=5000.0)
    s = _check_num(sensor_width_mm, "sensor_width_mm", minimum=1.0, maximum=200.0)
    if isinstance(render_width_px, bool) or not isinstance(render_width_px, int) or render_width_px < 16:
        raise MicroDetailError("render_width_px must be an integer >= 16")
    return (f * float(render_width_px)) / (s * d)


@dataclass(frozen=True, slots=True)
class DetailEntry:
    """One F24 micro-detail ledger item with physical size, frequency, view distance and pixel width."""

    id: str
    region: str
    characteristic_size_m: float
    amplitude_m: float
    view_distance_m: float
    category: DetailCategory = "mandatory"
    frequency_hz_m: float | None = None
    affects_silhouette: bool = False
    affects_reflectance_only: bool = False
    affects_color_only: bool = False
    focal_length_mm: float = 50.0
    sensor_width_mm: float = 36.0
    render_width_px: int = 1024
    purpose: str = ""

    def __post_init__(self) -> None:
        _check_id(self.id, "detail.id")
        if not isinstance(self.region, str) or not self.region.strip() or len(self.region) > 128:
            raise MicroDetailError("detail.region must be a non-empty string")
        size = _check_num(self.characteristic_size_m, "detail.characteristic_size_m", minimum=1e-6, maximum=10.0)
        amp = _check_num(self.amplitude_m, "detail.amplitude_m", minimum=0.0, maximum=0.5)
        dist = _check_num(self.view_distance_m, "detail.view_distance_m", minimum=0.01, maximum=1000.0)
        if self.category not in DETAIL_CATEGORIES:
            raise MicroDetailError(f"detail.category must be one of {', '.join(DETAIL_CATEGORIES)}")
        freq = (1.0 / size) if self.frequency_hz_m is None else _check_num(
            self.frequency_hz_m, "detail.frequency_hz_m", minimum=0.01, maximum=1_000_000.0,
        )
        if not isinstance(self.affects_silhouette, bool):
            raise MicroDetailError("detail.affects_silhouette must be a boolean")
        if not isinstance(self.affects_reflectance_only, bool):
            raise MicroDetailError("detail.affects_reflectance_only must be a boolean")
        if not isinstance(self.affects_color_only, bool):
            raise MicroDetailError("detail.affects_color_only must be a boolean")
        if self.affects_color_only and self.affects_reflectance_only:
            raise MicroDetailError("detail cannot be both affects_color_only and affects_reflectance_only")
        if (self.affects_color_only or self.affects_reflectance_only) and amp > 0.0:
            raise MicroDetailError("color-only or reflectance-only detail must have amplitude_m == 0")
        if self.affects_silhouette and amp <= 0.0:
            raise MicroDetailError("silhouette detail requires amplitude_m > 0")
        fl = _check_num(self.focal_length_mm, "detail.focal_length_mm", minimum=1.0, maximum=5000.0)
        sw = _check_num(self.sensor_width_mm, "detail.sensor_width_mm", minimum=1.0, maximum=200.0)
        if isinstance(self.render_width_px, bool) or not isinstance(self.render_width_px, int):
            raise MicroDetailError("detail.render_width_px must be an integer")
        if not 16 <= self.render_width_px <= 16384:
            raise MicroDetailError("detail.render_width_px must be between 16 and 16384")
        object.__setattr__(self, "characteristic_size_m", size)
        object.__setattr__(self, "amplitude_m", amp)
        object.__setattr__(self, "view_distance_m", dist)
        object.__setattr__(self, "frequency_hz_m", freq)
        object.__setattr__(self, "focal_length_mm", fl)
        object.__setattr__(self, "sensor_width_mm", sw)

    @property
    def expected_width_px(self) -> float:
        ppm = pixels_per_meter(
            self.view_distance_m,
            focal_length_mm=self.focal_length_mm,
            sensor_width_mm=self.sensor_width_mm,
            render_width_px=self.render_width_px,
        )
        return self.characteristic_size_m * ppm

    @property
    def expected_amplitude_px(self) -> float:
        ppm = pixels_per_meter(
            self.view_distance_m,
            focal_length_mm=self.focal_length_mm,
            sensor_width_mm=self.sensor_width_mm,
            render_width_px=self.render_width_px,
        )
        return self.amplitude_m * ppm

    @property
    def is_mandatory(self) -> bool:
        return self.category == "mandatory"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "region": self.region,
            "characteristic_size_m": self.characteristic_size_m,
            "amplitude_m": self.amplitude_m,
            "frequency_hz_m": self.frequency_hz_m,
            "view_distance_m": self.view_distance_m,
            "category": self.category,
            "affects_silhouette": self.affects_silhouette,
            "affects_reflectance_only": self.affects_reflectance_only,
            "affects_color_only": self.affects_color_only,
            "focal_length_mm": self.focal_length_mm,
            "sensor_width_mm": self.sensor_width_mm,
            "render_width_px": self.render_width_px,
            "expected_width_px": round(self.expected_width_px, 4),
            "expected_amplitude_px": round(self.expected_amplitude_px, 4),
            "purpose": self.purpose,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DetailEntry:
        return cls(
            id=str(data["id"]),
            region=str(data["region"]),
            characteristic_size_m=float(data["characteristic_size_m"]),
            amplitude_m=float(data["amplitude_m"]),
            view_distance_m=float(data["view_distance_m"]),
            category=data.get("category", "mandatory"),
            frequency_hz_m=float(data["frequency_hz_m"]) if data.get("frequency_hz_m") is not None else None,
            affects_silhouette=bool(data.get("affects_silhouette", False)),
            affects_reflectance_only=bool(data.get("affects_reflectance_only", False)),
            affects_color_only=bool(data.get("affects_color_only", False)),
            focal_length_mm=float(data.get("focal_length_mm", 50.0)),
            sensor_width_mm=float(data.get("sensor_width_mm", 36.0)),
            render_width_px=int(data.get("render_width_px", 1024)),
            purpose=str(data.get("purpose", "")),
        )


@dataclass(frozen=True, slots=True)
class RepresentationDecision:
    """Allocated rendering/modeling representation for one DetailEntry."""

    detail_id: str
    representation: RepresentationKind
    reason: str
    expected_width_px: float
    expected_amplitude_px: float
    frequency_band_hz_m: tuple[float, float]
    category: DetailCategory
    subpixel_filtered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "detail_id": self.detail_id,
            "representation": self.representation,
            "reason": self.reason,
            "expected_width_px": round(self.expected_width_px, 4),
            "expected_amplitude_px": round(self.expected_amplitude_px, 4),
            "frequency_band_hz_m": [round(self.frequency_band_hz_m[0], 4), round(self.frequency_band_hz_m[1], 4)],
            "category": self.category,
            "subpixel_filtered": self.subpixel_filtered,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RepresentationDecision:
        band = data["frequency_band_hz_m"]
        return cls(
            detail_id=str(data["detail_id"]),
            representation=data["representation"],
            reason=str(data["reason"]),
            expected_width_px=float(data["expected_width_px"]),
            expected_amplitude_px=float(data["expected_amplitude_px"]),
            frequency_band_hz_m=(float(band[0]), float(band[1])),
            category=data["category"],
            subpixel_filtered=bool(data.get("subpixel_filtered", False)),
        )


def select_representation(
    entry: DetailEntry,
    *,
    force_representation: RepresentationKind | None = None,
    allow_displacement: bool = True,
) -> RepresentationDecision:
    """Choose the physical representation for one DetailEntry based on contour, relief and pixel size."""
    w_px = entry.expected_width_px
    a_px = entry.expected_amplitude_px
    freq = float(entry.frequency_hz_m or (1.0 / entry.characteristic_size_m))
    band = (max(0.0, freq * 0.5), freq * 1.5)

    if force_representation is not None:
        if force_representation not in REPRESENTATION_KINDS:
            raise MicroDetailError(f"unknown representation {force_representation!r}")
        if entry.affects_silhouette and force_representation == "normal_bump":
            raise MicroDetailError(
                f"detail {entry.id!r} changes silhouette/mating contour and cannot be faked with normal_bump"
            )
        if entry.amplitude_m == 0.0 and force_representation in ("geometry", "displacement", "normal_bump"):
            raise MicroDetailError(
                f"detail {entry.id!r} has zero amplitude_m and cannot use {force_representation!r}"
            )
        return RepresentationDecision(
            detail_id=entry.id,
            representation=force_representation,
            reason=f"explicitly assigned to {force_representation}",
            expected_width_px=w_px,
            expected_amplitude_px=a_px,
            frequency_band_hz_m=band,
            category=entry.category,
            subpixel_filtered=(w_px < 1.0 and entry.category == "background"),
        )

    # 1. Pure color change -> Base Color
    if entry.affects_color_only or (entry.amplitude_m == 0.0 and not entry.affects_reflectance_only):
        return RepresentationDecision(
            detail_id=entry.id,
            representation="base_color",
            reason="color variation without geometric relief",
            expected_width_px=w_px,
            expected_amplitude_px=a_px,
            frequency_band_hz_m=band,
            category=entry.category,
            subpixel_filtered=(w_px < 1.0 and entry.category == "background"),
        )

    # 2. Pure reflectance / gloss variation -> Roughness
    if entry.affects_reflectance_only:
        return RepresentationDecision(
            detail_id=entry.id,
            representation="roughness",
            reason="reflectance variation without geometric relief",
            expected_width_px=w_px,
            expected_amplitude_px=a_px,
            frequency_band_hz_m=band,
            category=entry.category,
            subpixel_filtered=(w_px < 1.0 and entry.category == "background"),
        )

    # 3. Noticeable contour / silhouette change -> real Geometry
    if entry.affects_silhouette and (
        a_px >= SILHOUETTE_MIN_PX
        or entry.amplitude_m >= GEOMETRY_MIN_AMPLITUDE_M
        or entry.category == "mandatory"
    ):
        return RepresentationDecision(
            detail_id=entry.id,
            representation="geometry",
            reason=(
                f"silhouette-bearing feature ({entry.amplitude_m * 1000:.2f} mm, {a_px:.2f} px) "
                "must be real geometry, never a normal map"
            ),
            expected_width_px=w_px,
            expected_amplitude_px=a_px,
            frequency_band_hz_m=band,
            category=entry.category,
        )

    # 4. Close-up resolvable relief -> localized physical Displacement
    if (
        allow_displacement
        and entry.amplitude_m >= DISPLACEMENT_MIN_AMPLITUDE_M
        and a_px >= DISPLACEMENT_MIN_AMPLITUDE_PX
        and w_px >= DISPLACEMENT_MIN_WIDTH_PX
    ):
        return RepresentationDecision(
            detail_id=entry.id,
            representation="displacement",
            reason=(
                f"close-up resolvable relief ({entry.amplitude_m * 1000:.2f} mm, "
                f"{w_px:.2f}x{a_px:.2f} px) warrants localized displacement"
            ),
            expected_width_px=w_px,
            expected_amplitude_px=a_px,
            frequency_band_hz_m=band,
            category=entry.category,
        )

    # 5. Fine surface relief -> Normal / Bump (without bloating flat-surface polygons)
    subpixel = w_px < 1.0 and entry.category == "background"
    return RepresentationDecision(
        detail_id=entry.id,
        representation="normal_bump",
        reason=(
            f"fine texture ({entry.characteristic_size_m * 1000:.2f} mm, {a_px:.2f} px amplitude) "
            "assigned to normal/bump without extra mesh polygons"
        ),
        expected_width_px=w_px,
        expected_amplitude_px=a_px,
        frequency_band_hz_m=band,
        category=entry.category,
        subpixel_filtered=subpixel,
    )


# --------------------------------------------------------------------------- 2. Frequency Band Allocation & Ledger


@dataclass(frozen=True, slots=True)
class FrequencyBand:
    """One disjoint spatial frequency range in cycles per metre assigned to a representation."""

    representation: RepresentationKind
    min_hz_m: float
    max_hz_m: float
    detail_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.representation not in REPRESENTATION_KINDS:
            raise MicroDetailError(f"invalid representation {self.representation!r}")
        lo = _check_num(self.min_hz_m, "frequency_band.min_hz_m", minimum=0.0)
        hi = _check_num(self.max_hz_m, "frequency_band.max_hz_m", minimum=0.0)
        if hi < lo:
            raise MicroDetailError("frequency_band.max_hz_m must be >= min_hz_m")
        object.__setattr__(self, "min_hz_m", lo)
        object.__setattr__(self, "max_hz_m", hi)

    def to_dict(self) -> dict[str, Any]:
        return {
            "representation": self.representation,
            "min_hz_m": round(self.min_hz_m, 4),
            "max_hz_m": round(self.max_hz_m, 4),
            "detail_ids": list(self.detail_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrequencyBand:
        return cls(
            representation=data["representation"],
            min_hz_m=float(data["min_hz_m"]),
            max_hz_m=float(data["max_hz_m"]),
            detail_ids=tuple(str(x) for x in data.get("detail_ids", ())),
        )


@dataclass(frozen=True, slots=True)
class FrequencyBandMap:
    """Disjoint frequency bands for high_source (no double-counting) and render_target surface diff."""

    mesh_cutoff_hz_m: float
    bands: tuple[FrequencyBand, ...]
    detail_assignments: Mapping[str, RepresentationKind]
    normal_high_source_min_hz_m: float
    render_target_bakes_surface_diff: bool = True

    def validate_no_double_application(self) -> None:
        """Fail if any detail or frequency range is applied in both mesh and dense normal map."""
        geom_ids: set[str] = set()
        normal_ids: set[str] = set()
        geom_max = 0.0
        normal_min = math.inf
        for band in self.bands:
            if band.representation in ("geometry", "displacement"):
                geom_ids.update(band.detail_ids)
                geom_max = max(geom_max, band.max_hz_m)
            elif band.representation == "normal_bump":
                normal_ids.update(band.detail_ids)
                normal_min = min(normal_min, band.min_hz_m)
        dup = sorted(geom_ids & normal_ids)
        if dup:
            raise DoubleApplicationError(
                f"detail(s) {dup} assigned to both geometry/displacement and dense normal_bump"
            )
        if geom_ids and normal_ids and normal_min < geom_max - 1e-6:
            raise DoubleApplicationError(
                f"dense normal_bump band starts at {normal_min:.2f} cyc/m, overlapping "
                f"geometry/displacement band up to {geom_max:.2f} cyc/m"
            )

    def high_source_normal_ids(self) -> tuple[str, ...]:
        """Detail IDs permitted in the dense model's normal/bump shader (strictly above mesh cutoff)."""
        out: list[str] = []
        for band in self.bands:
            if band.representation == "normal_bump":
                out.extend(band.detail_ids)
        return tuple(out)

    def render_target_baked_ids(self) -> tuple[str, ...]:
        """Detail IDs captured via high->low surface difference bake onto simplified render_target."""
        out: list[str] = []
        for band in self.bands:
            if band.representation in ("displacement", "normal_bump"):
                out.extend(band.detail_ids)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mesh_cutoff_hz_m": round(self.mesh_cutoff_hz_m, 4),
            "normal_high_source_min_hz_m": round(self.normal_high_source_min_hz_m, 4),
            "render_target_bakes_surface_diff": self.render_target_bakes_surface_diff,
            "bands": [b.to_dict() for b in self.bands],
            "detail_assignments": dict(sorted(self.detail_assignments.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrequencyBandMap:
        return cls(
            mesh_cutoff_hz_m=float(data["mesh_cutoff_hz_m"]),
            bands=tuple(FrequencyBand.from_dict(b) for b in data.get("bands", ())),
            detail_assignments={str(k): v for k, v in data.get("detail_assignments", {}).items()},
            normal_high_source_min_hz_m=float(data["normal_high_source_min_hz_m"]),
            render_target_bakes_surface_diff=bool(data.get("render_target_bakes_surface_diff", True)),
        )


@dataclass(frozen=True, slots=True)
class MicroDetailLedger:
    """F24 extended ledger holding physical metrics, representation choices, frequency map and mask digest."""

    entries: tuple[DetailEntry, ...]
    decisions: Mapping[str, RepresentationDecision]
    frequency_map: FrequencyBandMap
    mask_digest: str = ""
    version: int = MICRODETAIL_VERSION

    @property
    def mandatory_entries(self) -> tuple[DetailEntry, ...]:
        return tuple(e for e in self.entries if e.category == "mandatory")

    @property
    def background_entries(self) -> tuple[DetailEntry, ...]:
        return tuple(e for e in self.entries if e.category == "background")

    def to_detail_ledger(self) -> Any:
        """Convert to F17 ``detail_plan.DetailLedger`` without duplicating geometry and deferred maps."""
        from .detail_plan import DetailLedger

        planned = [e.id for e in self.entries]
        geometry: list[str] = []
        deferred: dict[str, str] = {}
        micro_specs: dict[str, dict[str, Any]] = {}
        for entry in self.entries:
            dec = self.decisions[entry.id]
            micro_specs[entry.id] = {**entry.to_dict(), "decision": dec.to_dict()}
            if dec.representation in ("geometry", "displacement"):
                geometry.append(entry.id)
            else:
                deferred[entry.id] = f"{dec.representation}: {dec.reason}"
        return DetailLedger(
            planned=planned,
            geometry=geometry,
            deferred=deferred,
            micro_specs=micro_specs,
            frequency_bands=self.frequency_map.to_dict(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "entries": [e.to_dict() for e in self.entries],
            "decisions": {k: v.to_dict() for k, v in sorted(self.decisions.items())},
            "frequency_map": self.frequency_map.to_dict(),
            "mask_digest": self.mask_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MicroDetailLedger:
        return cls(
            version=int(data.get("version", MICRODETAIL_VERSION)),
            entries=tuple(DetailEntry.from_dict(e) for e in data.get("entries", ())),
            decisions={k: RepresentationDecision.from_dict(v) for k, v in data.get("decisions", {}).items()},
            frequency_map=FrequencyBandMap.from_dict(data["frequency_map"]),
            mask_digest=str(data.get("mask_digest", "")),
        )


def allocate_detail_representations(
    entries: Sequence[DetailEntry],
    *,
    overrides: Mapping[str, RepresentationKind] | None = None,
    allow_displacement: bool = True,
    mask_digest: str = "",
) -> MicroDetailLedger:
    """Allocate every DetailEntry into a disjoint FrequencyBandMap with no double application."""
    seen: set[str] = set()
    for entry in entries:
        if entry.id in seen:
            raise MicroDetailError(f"duplicate DetailEntry id {entry.id!r}")
        seen.add(entry.id)

    decisions: dict[str, RepresentationDecision] = {}
    by_repr: dict[RepresentationKind, list[RepresentationDecision]] = defaultdict(list)
    for entry in entries:
        forced = overrides.get(entry.id) if overrides else None
        dec = select_representation(entry, force_representation=forced, allow_displacement=allow_displacement)
        decisions[entry.id] = dec
        by_repr[dec.representation].append(dec)

    # Compute mesh cutoff frequency above all geometry & displacement bands so dense normal maps never overlap!
    mesh_cutoff = 0.0
    for rkind in ("geometry", "displacement"):
        for dec in by_repr.get(rkind, ()):
            mesh_cutoff = max(mesh_cutoff, dec.frequency_band_hz_m[1])

    bands: list[FrequencyBand] = []
    for rkind in REPRESENTATION_KINDS:
        group = by_repr.get(rkind, [])
        if not group:
            continue
        lo = min(d.frequency_band_hz_m[0] for d in group)
        hi = max(d.frequency_band_hz_m[1] for d in group)
        if rkind == "normal_bump" and mesh_cutoff > 0.0:
            # High-pass clip dense normal_bump band strictly above geometric/displaced frequencies!
            lo = max(lo, mesh_cutoff)
            hi = max(hi, lo)
        bands.append(
            FrequencyBand(
                representation=rkind,
                min_hz_m=lo,
                max_hz_m=hi,
                detail_ids=tuple(d.detail_id for d in group),
            )
        )

    fmap = FrequencyBandMap(
        mesh_cutoff_hz_m=mesh_cutoff,
        bands=tuple(bands),
        detail_assignments={did: dec.representation for did, dec in decisions.items()},
        normal_high_source_min_hz_m=mesh_cutoff,
        render_target_bakes_surface_diff=bool(by_repr.get("displacement")),
    )
    fmap.validate_no_double_application()
    return MicroDetailLedger(
        entries=tuple(entries),
        decisions=decisions,
        frequency_map=fmap,
        mask_digest=mask_digest,
    )


# --------------------------------------------------------------------------- 3. MeshSurface & Physical-Scale Masks


@dataclass(frozen=True, slots=True)
class MeshSurface:
    """Metric triangle mesh surface with named face regions, optional UVs and explicit seams."""

    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]
    labels: tuple[str, ...]
    uvs: tuple[Vec2, ...] | None = None
    seams: tuple[Edge, ...] = ()

    def __post_init__(self) -> None:
        verts = tuple(_check_vec3(v, f"vertices[{i}]") for i, v in enumerate(self.vertices))
        if not verts:
            raise MicroDetailError("mesh must have at least one vertex")
        n_v = len(verts)
        faces_list: list[Face] = []
        for fi, raw in enumerate(self.faces):
            if len(raw) != 3:
                raise MicroDetailError(f"faces[{fi}] must be a triangle")
            a, b, c = int(raw[0]), int(raw[1]), int(raw[2])
            if not (0 <= a < n_v and 0 <= b < n_v and 0 <= c < n_v) or len({a, b, c}) != 3:
                raise MicroDetailError(f"faces[{fi}] has invalid or degenerate vertex indices")
            faces_list.append((a, b, c))
        if not faces_list:
            raise MicroDetailError("mesh must have at least one triangle")
        labels = tuple(str(lbl) for lbl in self.labels)
        if len(labels) != len(faces_list):
            raise MicroDetailError(f"labels length ({len(labels)}) must match faces ({len(faces_list)})")
        uvs_norm: tuple[Vec2, ...] | None = None
        if self.uvs is not None:
            uvs_norm = tuple((float(u[0]), float(u[1])) for u in self.uvs)
            if len(uvs_norm) not in (n_v, len(faces_list) * 3):
                raise MicroDetailError("uvs length must match vertices or face corners (3 * faces)")
        seams_norm = tuple((min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in self.seams)
        for u, v in seams_norm:
            if not (0 <= u < n_v and 0 <= v < n_v) or u == v:
                raise MicroDetailError(f"invalid seam edge ({u}, {v})")
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", tuple(faces_list))
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "uvs", uvs_norm)
        object.__setattr__(self, "seams", seams_norm)

    def bounds(self) -> tuple[Vec3, Vec3]:
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        zs = [v[2] for v in self.vertices]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def face_normals(self) -> list[Vec3]:
        out: list[Vec3] = []
        verts = self.vertices
        for a, b, c in self.faces:
            n = _cross(_sub(verts[b], verts[a]), _sub(verts[c], verts[a]))
            out.append(_unit(n))
        return out

    def vertex_normals(self) -> list[Vec3]:
        sums = [[0.0, 0.0, 0.0] for _ in self.vertices]
        verts = self.vertices
        for a, b, c in self.faces:
            n = _cross(_sub(verts[b], verts[a]), _sub(verts[c], verts[a]))
            for idx in (a, b, c):
                sums[idx][0] += n[0]
                sums[idx][1] += n[1]
                sums[idx][2] += n[2]
        return [_unit((s[0], s[1], s[2])) for s in sums]

    def topology_digest(self) -> str:
        payload = {
            "v": [[round(c, 6) for c in v] for v in self.vertices],
            "f": [list(f) for f in self.faces],
            "l": list(self.labels),
        }
        return _canonical_digest(payload)[:16]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "vertices": [list(v) for v in self.vertices],
            "faces": [list(f) for f in self.faces],
            "labels": list(self.labels),
            "seams": [list(e) for e in self.seams],
            "topology_digest": self.topology_digest(),
        }
        if self.uvs is not None:
            out["uvs"] = [list(u) for u in self.uvs]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MeshSurface:
        return cls(
            vertices=tuple((float(v[0]), float(v[1]), float(v[2])) for v in data["vertices"]),
            faces=tuple((int(f[0]), int(f[1]), int(f[2])) for f in data["faces"]),
            labels=tuple(str(lbl) for lbl in data["labels"]),
            uvs=tuple((float(u[0]), float(u[1])) for u in data["uvs"]) if data.get("uvs") is not None else None,
            seams=tuple((int(e[0]), int(e[1])) for e in data.get("seams", ())),
        )


@dataclass(frozen=True, slots=True)
class ContactZone:
    """Physical contact interface (joint, support, neighbor box or plane) for contact masks."""

    name: str
    kind: Literal["box", "plane", "point"] = "box"
    bounds_m: tuple[Vec3, Vec3] | None = None
    point_m: Vec3 | None = None
    normal: Vec3 | None = None
    radius_m: float = 0.01

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MicroDetailError("contact zone requires a non-empty name")
        r = _check_num(self.radius_m, "contact.radius_m", minimum=0.0, maximum=10.0)
        object.__setattr__(self, "radius_m", r)
        if self.kind == "box":
            if self.bounds_m is None:
                raise MicroDetailError("box contact zone requires bounds_m")
            lo = _check_vec3(self.bounds_m[0], "contact.bounds_m[0]")
            hi = _check_vec3(self.bounds_m[1], "contact.bounds_m[1]")
            if any(lo[i] > hi[i] for i in range(3)):
                raise MicroDetailError("contact.bounds_m low must be <= high on all axes")
            object.__setattr__(self, "bounds_m", (lo, hi))
        elif self.kind == "plane":
            if self.point_m is None or self.normal is None:
                raise MicroDetailError("plane contact zone requires point_m and normal")
            object.__setattr__(self, "point_m", _check_vec3(self.point_m, "contact.point_m"))
            object.__setattr__(self, "normal", _unit(_check_vec3(self.normal, "contact.normal")))
        elif self.kind == "point":
            if self.point_m is None:
                raise MicroDetailError("point contact zone requires point_m")
            object.__setattr__(self, "point_m", _check_vec3(self.point_m, "contact.point_m"))
        else:
            raise MicroDetailError(f"unsupported contact zone kind {self.kind!r}")

    def distance_to_point(self, p: Vec3) -> float:
        if self.kind == "box":
            assert self.bounds_m is not None
            lo, hi = self.bounds_m
            sq = 0.0
            for k in range(3):
                if p[k] < lo[k]:
                    sq += (lo[k] - p[k]) ** 2
                elif p[k] > hi[k]:
                    sq += (p[k] - hi[k]) ** 2
            return math.sqrt(sq)
        if self.kind == "plane":
            assert self.point_m is not None and self.normal is not None
            return abs(_dot(_sub(p, self.point_m), self.normal))
        assert self.point_m is not None
        return _norm(_sub(p, self.point_m))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "radius_m": self.radius_m}
        if self.bounds_m is not None:
            out["bounds_m"] = [list(self.bounds_m[0]), list(self.bounds_m[1])]
        if self.point_m is not None:
            out["point_m"] = list(self.point_m)
        if self.normal is not None:
            out["normal"] = list(self.normal)
        return out


@dataclass(frozen=True, slots=True)
class PhysicalMaskParams:
    """Metric radii and bands for mesh-density-invariant surface mask computation."""

    curvature_radius_m: float = 0.012
    accessibility_radius_m: float = 0.025
    edge_band_width_m: float = 0.008
    sharp_angle_deg: float = 30.0
    orientation_axis: Vec3 = (0.0, 0.0, 1.0)
    orientation_threshold: float = 0.5
    orientation_softness: float = 0.25
    target_regions: tuple[str, ...] = ()
    region_feather_m: float = 0.005
    contact_band_m: float = 0.015

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "curvature_radius_m",
            _check_num(self.curvature_radius_m, "curvature_radius_m", minimum=1e-4, maximum=5.0),
        )
        object.__setattr__(
            self,
            "accessibility_radius_m",
            _check_num(self.accessibility_radius_m, "accessibility_radius_m", minimum=1e-4, maximum=5.0),
        )
        object.__setattr__(
            self,
            "edge_band_width_m",
            _check_num(self.edge_band_width_m, "edge_band_width_m", minimum=1e-5, maximum=5.0),
        )
        object.__setattr__(
            self, "sharp_angle_deg", _check_num(self.sharp_angle_deg, "sharp_angle_deg", minimum=1.0, maximum=179.0),
        )
        object.__setattr__(self, "orientation_axis", _unit(_check_vec3(self.orientation_axis, "orientation_axis")))
        object.__setattr__(
            self,
            "orientation_threshold",
            _check_num(self.orientation_threshold, "orientation_threshold", minimum=-1.0, maximum=1.0),
        )
        object.__setattr__(
            self,
            "orientation_softness",
            _check_num(self.orientation_softness, "orientation_softness", minimum=0.001, maximum=1.0),
        )
        object.__setattr__(
            self, "region_feather_m", _check_num(self.region_feather_m, "region_feather_m", minimum=0.0, maximum=5.0),
        )
        object.__setattr__(
            self, "contact_band_m", _check_num(self.contact_band_m, "contact_band_m", minimum=1e-5, maximum=5.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "curvature_radius_m": self.curvature_radius_m,
            "accessibility_radius_m": self.accessibility_radius_m,
            "edge_band_width_m": self.edge_band_width_m,
            "sharp_angle_deg": self.sharp_angle_deg,
            "orientation_axis": [round(x, 6) for x in self.orientation_axis],
            "orientation_threshold": self.orientation_threshold,
            "orientation_softness": self.orientation_softness,
            "target_regions": list(self.target_regions),
            "region_feather_m": self.region_feather_m,
            "contact_band_m": self.contact_band_m,
        }


@dataclass(frozen=True, slots=True)
class MaskFieldSet:
    """All six physical-scale per-vertex masks with deterministic digest and Blender attribute export."""

    curvature: tuple[float, ...]
    curvature_signed_1_m: tuple[float, ...]
    accessibility: tuple[float, ...]
    seam_edge_distance: tuple[float, ...]
    edge_distance_m: tuple[float, ...]
    orientation: tuple[float, ...]
    named_region: tuple[float, ...]
    contact: tuple[float, ...]
    params: PhysicalMaskParams
    mask_digest: str

    def to_blender_attributes(self) -> dict[str, list[float]]:
        """Return Blender POINT FLOAT attributes that override density-dependent shader heuristics."""
        return {
            "sf_mask_curvature": list(self.curvature),
            "sf_mask_accessibility": list(self.accessibility),
            "sf_mask_edge_dist": list(self.seam_edge_distance),
            "sf_mask_orientation": list(self.orientation),
            "sf_mask_region": list(self.named_region),
            "sf_mask_contact": list(self.contact),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_digest": self.mask_digest,
            "params": self.params.to_dict(),
            "vertex_count": len(self.curvature),
            "ranges": {
                "curvature": [round(min(self.curvature), 5), round(max(self.curvature), 5)],
                "accessibility": [round(min(self.accessibility), 5), round(max(self.accessibility), 5)],
                "seam_edge_distance": [round(min(self.seam_edge_distance), 5), round(max(self.seam_edge_distance), 5)],
                "orientation": [round(min(self.orientation), 5), round(max(self.orientation), 5)],
                "named_region": [round(min(self.named_region), 5), round(max(self.named_region), 5)],
                "contact": [round(min(self.contact), 5), round(max(self.contact), 5)],
            },
        }


def _collect_ball_quadrature(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    center: Vec3,
    radius: float,
    max_sub_edge: float,
    out: list[tuple[Vec3, float]],
    *,
    depth: int = 0,
    max_depth: int = 7,
) -> None:
    """Adaptively sample area elements of triangle (a, b, c) inside sphere (center, radius)."""
    closest = _closest_point_on_triangle(center, a, b, c)
    if _norm(_sub(closest, center)) > radius:
        return
    e_ab = _norm(_sub(b, a))
    e_bc = _norm(_sub(c, b))
    e_ca = _norm(_sub(a, c))
    longest = max(e_ab, e_bc, e_ca)
    if longest <= max_sub_edge or depth >= max_depth:
        centroid = ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0)
        if _norm(_sub(centroid, center)) <= radius:
            area = 0.5 * _norm(_cross(_sub(b, a), _sub(c, a)))
            if area > 0.0:
                out.append((centroid, area))
        return

    # Bisect the longest edge so aspect ratios stay well-conditioned.
    if e_ab >= e_bc and e_ab >= e_ca:
        m = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)
        _collect_ball_quadrature(a, m, c, center, radius, max_sub_edge, out, depth=depth + 1, max_depth=max_depth)
        _collect_ball_quadrature(m, b, c, center, radius, max_sub_edge, out, depth=depth + 1, max_depth=max_depth)
    elif e_bc >= e_ca:
        m = ((b[0] + c[0]) * 0.5, (b[1] + c[1]) * 0.5, (b[2] + c[2]) * 0.5)
        _collect_ball_quadrature(a, b, m, center, radius, max_sub_edge, out, depth=depth + 1, max_depth=max_depth)
        _collect_ball_quadrature(a, m, c, center, radius, max_sub_edge, out, depth=depth + 1, max_depth=max_depth)
    else:
        m = ((c[0] + a[0]) * 0.5, (c[1] + a[1]) * 0.5, (c[2] + a[2]) * 0.5)
        _collect_ball_quadrature(a, b, m, center, radius, max_sub_edge, out, depth=depth + 1, max_depth=max_depth)
        _collect_ball_quadrature(m, b, c, center, radius, max_sub_edge, out, depth=depth + 1, max_depth=max_depth)


def _tangent_basis(normal: Vec3) -> tuple[Vec3, Vec3]:
    ref = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
    t1 = _unit(_cross(normal, ref))
    t2 = _unit(_cross(normal, t1))
    return t1, t2


def _build_tri_spatial_grid(
    tri_aabbs: Sequence[tuple[Vec3, Vec3]],
    cell_size: float,
) -> tuple[dict[tuple[int, int, int], list[int]], float]:
    cs = max(cell_size, 1e-4)
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    inv = 1.0 / cs
    for idx, (lo, hi) in enumerate(tri_aabbs):
        ix0, iy0, iz0 = math.floor(lo[0] * inv), math.floor(lo[1] * inv), math.floor(lo[2] * inv)
        ix1, iy1, iz1 = math.floor(hi[0] * inv), math.floor(hi[1] * inv), math.floor(hi[2] * inv)
        # Cap huge spanning triangles into a global bucket (-999999, 0, 0) so flat slabs never bloat the grid.
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > 64:
            grid[(-999999, 0, 0)].append(idx)
            continue
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for iz in range(iz0, iz1 + 1):
                    grid[(ix, iy, iz)].append(idx)
    return grid, cs


def _query_spatial_grid(
    grid: Mapping[tuple[int, int, int], list[int]],
    cell_size: float,
    center: Vec3,
    radius: float,
) -> set[int]:
    inv = 1.0 / cell_size
    ix0 = math.floor((center[0] - radius) * inv)
    iy0 = math.floor((center[1] - radius) * inv)
    iz0 = math.floor((center[2] - radius) * inv)
    ix1 = math.floor((center[0] + radius) * inv)
    iy1 = math.floor((center[1] + radius) * inv)
    iz1 = math.floor((center[2] + radius) * inv)
    hits: set[int] = set(grid.get((-999999, 0, 0), ()))
    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            for iz in range(iz0, iz1 + 1):
                bucket = grid.get((ix, iy, iz))
                if bucket:
                    hits.update(bucket)
    return hits


def compute_physical_masks(
    mesh: MeshSurface,
    params: PhysicalMaskParams | None = None,
    *,
    contacts: Sequence[ContactZone] = (),
) -> MaskFieldSet:
    """Compute all six surface masks in physical metres (invariant to mesh subdivision density)."""
    cfg = params or PhysicalMaskParams()
    verts = mesh.vertices
    faces = mesh.faces
    fnorms = mesh.face_normals()
    vnorms = mesh.vertex_normals()

    # Edge adjacency for sharp edges, seams, and named-region boundaries.
    edge_owners: dict[Edge, list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_owners[(min(u, v), max(u, v))].append(fi)

    cos_sharp = math.cos(math.radians(cfg.sharp_angle_deg))
    feature_edges: list[tuple[Vec3, Vec3]] = []
    seam_set = set(mesh.seams)
    for edge, owners in edge_owners.items():
        is_seam = edge in seam_set
        is_boundary = len(owners) != 2
        is_sharp = False
        if len(owners) == 2:
            if _dot(fnorms[owners[0]], fnorms[owners[1]]) < cos_sharp:
                is_sharp = True
        if is_seam or is_boundary or is_sharp:
            feature_edges.append((verts[edge[0]], verts[edge[1]]))

    # Named region vertex membership and region boundary edges for physical feathering.
    target_set = set(cfg.target_regions)
    vert_in_region = [False] * len(verts)
    vert_out_region = [False] * len(verts)
    if target_set:
        for fi, (a, b, c) in enumerate(faces):
            inside = mesh.labels[fi] in target_set
            for vi in (a, b, c):
                if inside:
                    vert_in_region[vi] = True
                else:
                    vert_out_region[vi] = True
    region_boundary_edges: list[tuple[Vec3, Vec3]] = []
    if target_set:
        for edge, owners in edge_owners.items():
            in_flags = {mesh.labels[fi] in target_set for fi in owners}
            if len(in_flags) > 1:
                region_boundary_edges.append((verts[edge[0]], verts[edge[1]]))

    # Build triangle spatial grid for O(N) ball queries.
    tri_pts = [(verts[a], verts[b], verts[c]) for a, b, c in faces]
    tri_aabbs = [_tri_aabb(a, b, c) for a, b, c in tri_pts]
    max_r = max(cfg.curvature_radius_m, cfg.accessibility_radius_m)
    grid, cell_size = _build_tri_spatial_grid(tri_aabbs, max_r)

    r_curv = cfg.curvature_radius_m
    r_acc = cfg.accessibility_radius_m
    sub_edge_curv = r_curv / 3.0
    sub_edge_acc = r_acc / 2.5
    n_sectors = 12
    sector_scale = n_sectors / (2.0 * math.pi)

    curv_vals: list[float] = []
    curv_signed: list[float] = []
    acc_vals: list[float] = []
    edge_dist_m: list[float] = []
    edge_mask_vals: list[float] = []
    orient_vals: list[float] = []
    region_vals: list[float] = []
    contact_vals: list[float] = []

    for vi, p in enumerate(verts):
        n = vnorms[vi]
        t1, t2 = _tangent_basis(n)

        # 1 & 2. Physical-scale curvature + accessibility via metric ball quadrature.
        near_tris = _query_spatial_grid(grid, cell_size, p, max_r)
        curv_samples: list[tuple[Vec3, float]] = []
        acc_samples: list[tuple[Vec3, float]] = []
        for ti in near_tris:
            lo, hi = tri_aabbs[ti]
            ta, tb, tc = tri_pts[ti]
            if _aabb_overlaps_sphere(lo, hi, p, r_curv):
                _collect_ball_quadrature(ta, tb, tc, p, r_curv, sub_edge_curv, curv_samples)
            if _aabb_overlaps_sphere(lo, hi, p, r_acc):
                if r_acc == r_curv and abs(sub_edge_acc - sub_edge_curv) < 1e-12:
                    pass
                else:
                    _collect_ball_quadrature(ta, tb, tc, p, r_acc, sub_edge_acc, acc_samples)
        if not acc_samples and r_acc == r_curv:
            acc_samples = curv_samples

        # Curvature: kappa_R = -2 * ((weighted_mean(q) - p) . n) / R^2 (units: 1/m, mesh-density invariant!)
        w_sum = 0.0
        n_off_sum = 0.0
        inv_r2 = 1.0 / (r_curv * r_curv)
        for q, area in curv_samples:
            diff = _sub(q, p)
            d2 = _dot(diff, diff)
            u2 = d2 * inv_r2
            if u2 >= 1.0:
                continue
            w = area * (1.0 - u2) * (1.0 - u2)
            w_sum += w
            n_off_sum += w * _dot(diff, n)
        if w_sum > _EPS:
            mean_n_off = n_off_sum / w_sum
            kappa = -2.0 * mean_n_off * inv_r2
        else:
            kappa = 0.0
        curv_signed.append(kappa)
        # Smooth physical mapping: 0.5 = flat, >0.5 = convex, <0.5 = concave.
        curv_vals.append(_clamp01(0.5 + 0.5 * math.tanh(kappa * r_curv * 1.5)))

        # Accessibility: hemisphere horizon elevation in 12 azimuth sectors within physical radius r_acc.
        sector_occ = [0.0] * n_sectors
        for q, _area in acc_samples:
            diff = _sub(q, p)
            dist = _norm(diff)
            if dist <= 1e-6 or dist >= r_acc:
                continue
            h = _dot(diff, n)
            if h <= 1e-6:
                continue
            sin_elev = h / dist
            falloff = 1.0 - (dist / r_acc)
            occ = sin_elev * falloff
            ang = math.atan2(_dot(diff, t2), _dot(diff, t1))
            if ang < 0.0:
                ang += 2.0 * math.pi
            sec = int(ang * sector_scale) % n_sectors
            if occ > sector_occ[sec]:
                sector_occ[sec] = occ
        acc = _clamp01(1.0 - (sum(sector_occ) / n_sectors))
        acc_vals.append(acc)

        # 3. Exact physical distance to UV seams and sharp/boundary edges.
        if feature_edges:
            d_min = min(_point_to_segment_dist(p, ea, eb) for ea, eb in feature_edges)
        else:
            d_min = cfg.edge_band_width_m * 10.0
        edge_dist_m.append(d_min)
        edge_mask_vals.append(1.0 - _smoothstep(0.0, cfg.edge_band_width_m, d_min))

        # 4. Orientation mask.
        align = _dot(n, cfg.orientation_axis)
        orient_vals.append(
            _smoothstep(cfg.orientation_threshold - cfg.orientation_softness,
                        cfg.orientation_threshold + cfg.orientation_softness, align)
        )

        # 5. Named region mask with physical feathering in metres.
        if not target_set:
            region_vals.append(1.0)
        else:
            is_in = vert_in_region[vi]
            if cfg.region_feather_m <= 1e-9 or not region_boundary_edges:
                region_vals.append(1.0 if (is_in and not vert_out_region[vi]) else (0.5 if is_in else 0.0))
            else:
                bdist = min(_point_to_segment_dist(p, ea, eb) for ea, eb in region_boundary_edges)
                signed_d = bdist if (is_in and not vert_out_region[vi]) else (0.0 if is_in else -bdist)
                region_vals.append(_smoothstep(-cfg.region_feather_m, cfg.region_feather_m, signed_d))

        # 6. Physical contact proximity mask.
        if not contacts:
            contact_vals.append(0.0)
        else:
            best_c = 0.0
            for zone in contacts:
                c_dist = zone.distance_to_point(p)
                band = zone.radius_m if zone.radius_m > 0.0 else cfg.contact_band_m
                val = 1.0 - _smoothstep(0.0, band, c_dist)
                if val > best_c:
                    best_c = val
            contact_vals.append(best_c)

    digest_payload = {
        "topology": mesh.topology_digest(),
        "params": cfg.to_dict(),
        "contacts": [c.to_dict() for c in contacts],
        "channels": {
            "curvature": [round(x, 4) for x in curv_vals],
            "accessibility": [round(x, 4) for x in acc_vals],
            "seam_edge_distance": [round(x, 4) for x in edge_mask_vals],
            "orientation": [round(x, 4) for x in orient_vals],
            "named_region": [round(x, 4) for x in region_vals],
            "contact": [round(x, 4) for x in contact_vals],
        },
    }
    digest = _canonical_digest(digest_payload)

    return MaskFieldSet(
        curvature=tuple(curv_vals),
        curvature_signed_1_m=tuple(curv_signed),
        accessibility=tuple(acc_vals),
        seam_edge_distance=tuple(edge_mask_vals),
        edge_distance_m=tuple(edge_dist_m),
        orientation=tuple(orient_vals),
        named_region=tuple(region_vals),
        contact=tuple(contact_vals),
        params=cfg,
        mask_digest=digest,
    )


# --------------------------------------------------------------------------- 4. Procedural Micro Layers & Intent Guard


@dataclass(frozen=True, slots=True)
class SurfaceIntent:
    """Explicit artistic intent authorizing (or forbidding) dirt, aging, scratches and scuffs."""

    allow_dirt: bool = False
    allow_aging: bool = False
    allow_wear: bool = False
    allow_scratches: bool = False
    requested_effects: tuple[str, ...] = ()

    def authorizes(self, layer_kind: str) -> bool:
        if layer_kind in ("pores", "fibers", "weave"):
            return True
        if layer_kind == "dirt":
            return self.allow_dirt or self.allow_aging
        if layer_kind == "aging":
            return self.allow_aging
        if layer_kind in ("wear_scuffs", "wear", "chip"):
            return self.allow_wear or self.allow_aging
        if layer_kind == "scratches":
            return self.allow_scratches or self.allow_wear or self.allow_aging
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_dirt": self.allow_dirt,
            "allow_aging": self.allow_aging,
            "allow_wear": self.allow_wear,
            "allow_scratches": self.allow_scratches,
            "requested_effects": list(self.requested_effects),
        }


_DIRT_KEYWORDS = (
    "dirty", "dirt", "dust", "dusty", "grime", "grimy", "mud", "soot", "stained", "stain",
    "гряз", "пыль", "пылн", "копот", "пятн", "загрязн",
)
_AGING_KEYWORDS = (
    "aged", "antique", "vintage", "weathered", "patina", "rusted", "rust", "old", "oxidized",
    "состарен", "старин", "антикв", "патин", "ржав", "ветх", "обветр", "винтаж",
)
_WEAR_KEYWORDS = (
    "worn", "scuff", "scuffed", "wear", "chipped", "chip", "used", "rubbed",
    "потёрт", "потерт", "изнош", "износ", "скол", "облуп", "бывший в употреб",
)
_SCRATCH_KEYWORDS = ("scratch", "scratched", "scratches", "nicked", "царап", "поцарап", "засечк")


def parse_surface_intent(prompt_text: str) -> SurfaceIntent:
    """Extract explicit dirt/aging/wear/scratch permissions from bilingual RU/EN user text."""
    lower = prompt_text.lower()
    # Respect explicit negations like "clean", "new", "without dirt", "без грязи", "без старения".
    forbid_dirt = any(tok in lower for tok in ("no dirt", "without dirt", "без грязи", "без пыли"))
    forbid_aging = any(tok in lower for tok in ("no aging", "without aging", "без старения", "без износа"))

    allow_dirt = (not forbid_dirt) and any(k in lower for k in _DIRT_KEYWORDS)
    allow_aging = (not forbid_aging) and any(k in lower for k in _AGING_KEYWORDS)
    allow_wear = (not forbid_aging) and any(k in lower for k in _WEAR_KEYWORDS)
    allow_scratches = (not forbid_aging) and any(k in lower for k in _SCRATCH_KEYWORDS)
    effects: list[str] = []
    if allow_dirt:
        effects.append("dirt")
    if allow_aging:
        effects.append("aging")
    if allow_wear:
        effects.append("wear_scuffs")
    if allow_scratches:
        effects.append("scratches")
    return SurfaceIntent(
        allow_dirt=allow_dirt,
        allow_aging=allow_aging,
        allow_wear=allow_wear,
        allow_scratches=allow_scratches,
        requested_effects=tuple(effects),
    )


@dataclass(frozen=True, slots=True)
class MicroLayerSpec:
    """One procedural micro-detail layer with physical scale, direction, distribution and seed."""

    id: str
    kind: MicroLayerKind
    region: str = "*"
    scale_m: float = 0.002
    amplitude_m: float = 0.0002
    direction_deg: float = 0.0
    anisotropy: float = 1.0
    distribution: DistributionKind = "uniform"
    density: float = 0.5
    roughness_delta: float = 0.0
    color_tint: str | None = None
    seed: int = 0
    frequency_hz_m: float | None = None
    mask_kind: str | None = None

    def __post_init__(self) -> None:
        _check_id(self.id, "micro_layer.id")
        if self.kind not in MICRO_LAYER_KINDS:
            raise MicroDetailError(f"micro_layer.kind must be one of {', '.join(MICRO_LAYER_KINDS)}")
        if not isinstance(self.region, str) or not self.region.strip():
            raise MicroDetailError("micro_layer.region must be non-empty")
        scale = _check_num(self.scale_m, "micro_layer.scale_m", minimum=5e-5, maximum=2.0)
        amp = _check_num(self.amplitude_m, "micro_layer.amplitude_m", minimum=0.0, maximum=0.01)
        angle = _check_num(self.direction_deg, "micro_layer.direction_deg", minimum=-360.0, maximum=360.0)
        aniso = _check_num(self.anisotropy, "micro_layer.anisotropy", minimum=1.0, maximum=64.0)
        if self.distribution not in DISTRIBUTION_KINDS:
            raise MicroDetailError(f"micro_layer.distribution must be one of {', '.join(DISTRIBUTION_KINDS)}")
        density = _check_num(self.density, "micro_layer.density", minimum=0.0, maximum=1.0)
        rdelta = _check_num(self.roughness_delta, "micro_layer.roughness_delta", minimum=-0.5, maximum=0.5)
        if self.color_tint is not None and (
            not isinstance(self.color_tint, str) or not _HEX_RE.fullmatch(self.color_tint)
        ):
            raise MicroDetailError("micro_layer.color_tint must be #rrggbb")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= 2**31 - 1:
            raise MicroDetailError("micro_layer.seed must be an integer in [0, 2^31 - 1]")
        freq = (1.0 / scale) if self.frequency_hz_m is None else _check_num(
            self.frequency_hz_m, "micro_layer.frequency_hz_m", minimum=0.01, maximum=1_000_000.0,
        )
        object.__setattr__(self, "scale_m", scale)
        object.__setattr__(self, "amplitude_m", amp)
        object.__setattr__(self, "direction_deg", angle)
        object.__setattr__(self, "anisotropy", aniso)
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "roughness_delta", rdelta)
        object.__setattr__(self, "frequency_hz_m", freq)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "region": self.region,
            "scale_m": self.scale_m,
            "amplitude_m": self.amplitude_m,
            "direction_deg": self.direction_deg,
            "anisotropy": self.anisotropy,
            "distribution": self.distribution,
            "density": self.density,
            "roughness_delta": self.roughness_delta,
            "seed": self.seed,
            "frequency_hz_m": self.frequency_hz_m,
        }
        if self.color_tint is not None:
            out["color_tint"] = self.color_tint
        if self.mask_kind is not None:
            out["mask_kind"] = self.mask_kind
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MicroLayerSpec:
        return cls(
            id=str(data["id"]),
            kind=data["kind"],
            region=str(data.get("region", "*")),
            scale_m=float(data.get("scale_m", 0.002)),
            amplitude_m=float(data.get("amplitude_m", 0.0002)),
            direction_deg=float(data.get("direction_deg", 0.0)),
            anisotropy=float(data.get("anisotropy", 1.0)),
            distribution=data.get("distribution", "uniform"),
            density=float(data.get("density", 0.5)),
            roughness_delta=float(data.get("roughness_delta", 0.0)),
            color_tint=str(data["color_tint"]) if data.get("color_tint") is not None else None,
            seed=int(data.get("seed", 0)),
            frequency_hz_m=float(data["frequency_hz_m"]) if data.get("frequency_hz_m") is not None else None,
            mask_kind=str(data["mask_kind"]) if data.get("mask_kind") is not None else None,
        )


def validate_micro_layers_against_intent(
    layers: Sequence[MicroLayerSpec],
    intent: SurfaceIntent,
) -> None:
    """Refuse dirt, aging, scratches or wear layers unless explicitly authorized by SurfaceIntent."""
    for layer in layers:
        if not intent.authorizes(layer.kind):
            raise MicroDetailIntentError(
                f"micro layer {layer.id!r} (kind={layer.kind!r}) requires explicit surface intent; "
                "refusing unsolicited dirt/aging/wear on a clean object"
            )


def filter_micro_layers_for_intent(
    layers: Sequence[MicroLayerSpec],
    intent: SurfaceIntent,
) -> tuple[tuple[MicroLayerSpec, ...], dict[str, str]]:
    """Keep authorized micro layers and record explicit refusal reasons for unsolicited wear/dirt/aging."""
    kept: list[MicroLayerSpec] = []
    rejected: dict[str, str] = {}
    for layer in layers:
        if intent.authorizes(layer.kind):
            kept.append(layer)
        else:
            rejected[layer.id] = f"unsolicited {layer.kind!r} refused without matching surface intent"
    return tuple(kept), rejected


def _hash2(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFFFF) / float(0x1000000)


def _value_noise2(x: float, y: float, seed: int) -> float:
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    v00 = _hash2(ix, iy, seed)
    v10 = _hash2(ix + 1, iy, seed)
    v01 = _hash2(ix, iy + 1, seed)
    v11 = _hash2(ix + 1, iy + 1, seed)
    return (v00 * (1.0 - ux) + v10 * ux) * (1.0 - uy) + (v01 * (1.0 - ux) + v11 * ux) * uy


def _voronoi_f1_2d(x: float, y: float, seed: int) -> float:
    ix, iy = math.floor(x), math.floor(y)
    best = 10.0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx = ix + dx + _hash2(ix + dx, iy + dy, seed * 3 + 11)
            cy = iy + dy + _hash2(ix + dx, iy + dy, seed * 5 + 29)
            d = math.hypot(x - cx, y - cy)
            if d < best:
                best = d
    return best


def evaluate_micro_layer(
    spec: MicroLayerSpec,
    x_m: float,
    y_m: float,
    z_m: float = 0.0,
    *,
    mask_value: float = 1.0,
) -> float:
    """Deterministically evaluate one procedural micro layer in physical metres, returning signed height in metres."""
    m = _clamp01(mask_value)
    if m <= 0.0 or spec.amplitude_m <= 0.0:
        return 0.0

    # Rotate local 2D surface coordinates by direction_deg and apply seed offset.
    rad = math.radians(spec.direction_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    seed_ox = _hash2(spec.seed, 17, 101) * 19.3
    seed_oy = _hash2(spec.seed, 53, 211) * 23.7
    u_m = (x_m * ca - y_m * sa) + z_m * 0.37
    v_m = (x_m * sa + y_m * ca) - z_m * 0.23
    u = u_m / spec.scale_m + seed_ox
    v = v_m / spec.scale_m + seed_oy

    # Distribution modulation (clustered uses low-frequency spatial envelope).
    dist_mod = 1.0
    if spec.distribution == "clustered":
        cluster = _value_noise2(u * 0.22, v * 0.22, spec.seed + 911)
        dist_mod = _smoothstep(1.0 - spec.density, min(1.0, 1.25 - spec.density), cluster)

    if spec.kind == "pores":
        d = _voronoi_f1_2d(u, v, spec.seed)
        pore_r = 0.18 + 0.24 * spec.density
        # Smooth circular dimple (negative indentation).
        dimple = 1.0 - _smoothstep(0.0, pore_r, d)
        return -spec.amplitude_m * dimple * dist_mod * m

    if spec.kind == "fibers":
        aniso = max(spec.anisotropy, 4.0)
        n1 = _value_noise2(u / aniso, v * 1.6, spec.seed)
        n2 = _value_noise2(u / (aniso * 0.5), v * 3.2, spec.seed + 7)
        signal = (0.65 * n1 + 0.35 * n2 - 0.5) * 2.0
        return spec.amplitude_m * signal * (0.4 + 0.6 * spec.density) * dist_mod * m

    if spec.kind == "weave":
        warp = math.sin(2.0 * math.pi * u)
        weft = math.sin(2.0 * math.pi * v)
        # Classic plain-weave over-under crossover height.
        checker = math.sin(math.pi * u) * math.sin(math.pi * v)
        signal = 0.5 * (warp * abs(warp) + weft * abs(weft)) * 0.5 + 0.5 * checker
        return spec.amplitude_m * signal * dist_mod * m

    if spec.kind == "scratches":
        aniso = max(spec.anisotropy, 8.0)
        # Thin anisotropic groove along u.
        band = abs(_value_noise2(u / aniso, v * 2.5, spec.seed + 31) - 0.5)
        thresh = 0.02 + 0.08 * spec.density
        groove = 1.0 - _smoothstep(0.0, thresh, band)
        return -spec.amplitude_m * groove * dist_mod * m

    if spec.kind == "wear_scuffs":
        n1 = _value_noise2(u * 0.7, v * 0.7, spec.seed + 61)
        n2 = _value_noise2(u * 1.9, v * 1.9, spec.seed + 67)
        scuff = _smoothstep(0.75 - 0.45 * spec.density, 0.95 - 0.35 * spec.density, 0.65 * n1 + 0.35 * n2)
        return -spec.amplitude_m * scuff * dist_mod * m

    # dirt / aging buildup
    n1 = _value_noise2(u * 0.8, v * 0.8, spec.seed + 131)
    n2 = _value_noise2(u * 2.3, v * 2.3, spec.seed + 137)
    buildup = _smoothstep(0.65 - 0.4 * spec.density, 0.95 - 0.25 * spec.density, 0.6 * n1 + 0.4 * n2)
    return spec.amplitude_m * buildup * dist_mod * m


# --------------------------------------------------------------------------- 5. Localized Displacement & Safety Clamps


@dataclass(frozen=True, slots=True)
class ProtectedZone:
    """Surface zone where physical displacement is zeroed (with optional smooth physical fade outside)."""

    name: str
    kind: Literal["region", "box", "plane_band", "contact"] = "region"
    regions: tuple[str, ...] = ()
    bounds_m: tuple[Vec3, Vec3] | None = None
    plane_point: Vec3 | None = None
    plane_normal: Vec3 | None = None
    half_width_m: float = 0.0
    fade_distance_m: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MicroDetailError("protected zone requires a non-empty name")
        object.__setattr__(
            self, "half_width_m", _check_num(self.half_width_m, "half_width_m", minimum=0.0, maximum=10.0),
        )
        object.__setattr__(
            self, "fade_distance_m", _check_num(self.fade_distance_m, "fade_distance_m", minimum=0.0, maximum=10.0),
        )
        if self.kind == "region" and not self.regions:
            raise MicroDetailError("region protected zone requires non-empty regions")
        if self.kind == "box":
            if self.bounds_m is None:
                raise MicroDetailError("box protected zone requires bounds_m")
            lo = _check_vec3(self.bounds_m[0], "protected.bounds_m[0]")
            hi = _check_vec3(self.bounds_m[1], "protected.bounds_m[1]")
            if any(lo[i] > hi[i] for i in range(3)):
                raise MicroDetailError("protected.bounds_m low must be <= high")
            object.__setattr__(self, "bounds_m", (lo, hi))
        if self.kind == "plane_band":
            if self.plane_point is None or self.plane_normal is None:
                raise MicroDetailError("plane_band protected zone requires plane_point and plane_normal")
            object.__setattr__(self, "plane_point", _check_vec3(self.plane_point, "protected.plane_point"))
            object.__setattr__(self, "plane_normal", _unit(_check_vec3(self.plane_normal, "protected.plane_normal")))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "half_width_m": self.half_width_m,
            "fade_distance_m": self.fade_distance_m,
        }
        if self.regions:
            out["regions"] = list(self.regions)
        if self.bounds_m is not None:
            out["bounds_m"] = [list(self.bounds_m[0]), list(self.bounds_m[1])]
        if self.plane_point is not None:
            out["plane_point"] = list(self.plane_point)
        if self.plane_normal is not None:
            out["plane_normal"] = list(self.plane_normal)
        return out


@dataclass(frozen=True, slots=True)
class NeighborMesh:
    """Neighboring solid mesh used to clamp outward displacement and re-verify collisions."""

    name: str
    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MicroDetailError("neighbor mesh requires a non-empty name")
        verts = tuple(_check_vec3(v, f"neighbor[{self.name}].vertices[{i}]") for i, v in enumerate(self.vertices))
        faces = tuple((int(f[0]), int(f[1]), int(f[2])) for f in self.faces)
        if not verts or not faces:
            raise MicroDetailError(f"neighbor mesh {self.name!r} must have vertices and faces")
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", faces)


@dataclass(frozen=True, slots=True)
class DisplacementSpec:
    """Physical displacement specification: zero level, amplitude in m, direction, gradient and safety limits."""

    id: str
    region: str
    amplitude_m: float
    wavelength_m: float
    zero_level: float = 0.5
    direction: Literal["normal", "axis", "vector"] = "normal"
    direction_vector: Vec3 | None = None
    max_gradient: float = 1.5
    pattern: Literal["ribs", "pores", "fibers", "weave", "noise", "custom"] = "ribs"
    rib_axis: Literal["x", "y", "z"] = "x"
    samples_per_wavelength: float = 4.0
    seed: int = 0
    protected_zones: tuple[ProtectedZone, ...] = ()
    min_remaining_thickness_m: float = 0.002
    min_neighbor_clearance_m: float = 0.0005
    max_subdivision_levels: int = 4
    triangle_budget: int = MAX_DISPLACEMENT_TRIANGLES
    mandatory: bool = True

    def __post_init__(self) -> None:
        _check_id(self.id, "displacement.id")
        if not isinstance(self.region, str) or not self.region.strip():
            raise MicroDetailError("displacement.region must be non-empty")
        amp = _check_num(self.amplitude_m, "displacement.amplitude_m", minimum=0.0, strict_min=True, maximum=0.2)
        wl = _check_num(self.wavelength_m, "displacement.wavelength_m", minimum=1e-4, maximum=10.0)
        zl = _check_num(self.zero_level, "displacement.zero_level", minimum=0.0, maximum=1.0)
        if self.direction not in ("normal", "axis", "vector"):
            raise MicroDetailError("displacement.direction must be 'normal', 'axis', or 'vector'")
        if self.direction in ("axis", "vector"):
            if self.direction_vector is None:
                raise MicroDetailError(f"displacement.direction={self.direction!r} requires direction_vector")
            object.__setattr__(self, "direction_vector", _unit(_check_vec3(self.direction_vector, "direction_vector")))
        mg = _check_num(self.max_gradient, "displacement.max_gradient", minimum=0.05, maximum=20.0)
        spw = _check_num(self.samples_per_wavelength, "displacement.samples_per_wavelength", minimum=2.0, maximum=16.0)
        if self.rib_axis not in ("x", "y", "z"):
            raise MicroDetailError("displacement.rib_axis must be 'x', 'y' or 'z'")
        min_t = _check_num(self.min_remaining_thickness_m, "min_remaining_thickness_m", minimum=0.0, maximum=1.0)
        min_c = _check_num(self.min_neighbor_clearance_m, "min_neighbor_clearance_m", minimum=0.0, maximum=1.0)
        if (
            isinstance(self.max_subdivision_levels, bool)
            or not isinstance(self.max_subdivision_levels, int)
            or not 0 <= self.max_subdivision_levels <= MAX_SUBDIVISION_LEVELS
        ):
            raise MicroDetailError(f"max_subdivision_levels must be an int in [0, {MAX_SUBDIVISION_LEVELS}]")
        if (
            isinstance(self.triangle_budget, bool)
            or not isinstance(self.triangle_budget, int)
            or not 4 <= self.triangle_budget <= MAX_DISPLACEMENT_TRIANGLES
        ):
            raise MicroDetailError(f"triangle_budget must be an int in [4, {MAX_DISPLACEMENT_TRIANGLES}]")
        object.__setattr__(self, "amplitude_m", amp)
        object.__setattr__(self, "wavelength_m", wl)
        object.__setattr__(self, "zero_level", zl)
        object.__setattr__(self, "max_gradient", mg)
        object.__setattr__(self, "samples_per_wavelength", spw)
        object.__setattr__(self, "min_remaining_thickness_m", min_t)
        object.__setattr__(self, "min_neighbor_clearance_m", min_c)

    @property
    def target_edge_m(self) -> float:
        return self.wavelength_m / self.samples_per_wavelength

    @property
    def spatial_frequency_hz_m(self) -> float:
        return 1.0 / self.wavelength_m

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "region": self.region,
            "amplitude_m": self.amplitude_m,
            "wavelength_m": self.wavelength_m,
            "zero_level": self.zero_level,
            "direction": self.direction,
            "direction_vector": list(self.direction_vector) if self.direction_vector is not None else None,
            "max_gradient": self.max_gradient,
            "pattern": self.pattern,
            "rib_axis": self.rib_axis,
            "samples_per_wavelength": self.samples_per_wavelength,
            "seed": self.seed,
            "protected_zones": [z.to_dict() for z in self.protected_zones],
            "min_remaining_thickness_m": self.min_remaining_thickness_m,
            "min_neighbor_clearance_m": self.min_neighbor_clearance_m,
            "max_subdivision_levels": self.max_subdivision_levels,
            "triangle_budget": self.triangle_budget,
        }


def _evaluate_protection_weights(
    mesh: MeshSurface,
    zones: Sequence[ProtectedZone],
) -> tuple[list[float], list[bool]]:
    """Return per-vertex displacement weight in [0, 1] and strict inside-protected boolean."""
    n_v = len(mesh.vertices)
    weights = [1.0] * n_v
    strict_protected = [False] * n_v
    if not zones:
        return weights, strict_protected

    edge_owners: dict[Edge, list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(mesh.faces):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_owners[(min(u, v), max(u, v))].append(fi)

    for zone in zones:
        if zone.kind == "region":
            reg_set = set(zone.regions)
            in_zone = [False] * n_v
            for fi, (a, b, c) in enumerate(mesh.faces):
                if mesh.labels[fi] in reg_set:
                    in_zone[a] = in_zone[b] = in_zone[c] = True
            # Boundary edges of the protected region for smooth physical fade outside.
            b_edges: list[tuple[Vec3, Vec3]] = []
            if zone.fade_distance_m > 0.0:
                for edge, owners in edge_owners.items():
                    flags = {mesh.labels[fi] in reg_set for fi in owners}
                    if len(flags) > 1:
                        b_edges.append((mesh.vertices[edge[0]], mesh.vertices[edge[1]]))
            for vi, p in enumerate(mesh.vertices):
                if in_zone[vi]:
                    weights[vi] = 0.0
                    strict_protected[vi] = True
                elif zone.fade_distance_m > 0.0 and b_edges:
                    d = min(_point_to_segment_dist(p, ea, eb) for ea, eb in b_edges)
                    w = _smoothstep(0.0, zone.fade_distance_m, d)
                    if w < weights[vi]:
                        weights[vi] = w
        elif zone.kind == "box":
            assert zone.bounds_m is not None
            lo, hi = zone.bounds_m
            for vi, p in enumerate(mesh.vertices):
                sq = 0.0
                for k in range(3):
                    if p[k] < lo[k]:
                        sq += (lo[k] - p[k]) ** 2
                    elif p[k] > hi[k]:
                        sq += (p[k] - hi[k]) ** 2
                d = math.sqrt(sq)
                if d <= 1e-12:
                    weights[vi] = 0.0
                    strict_protected[vi] = True
                elif zone.fade_distance_m > 0.0:
                    w = _smoothstep(0.0, zone.fade_distance_m, d)
                    if w < weights[vi]:
                        weights[vi] = w
        elif zone.kind == "plane_band":
            assert zone.plane_point is not None and zone.plane_normal is not None
            for vi, p in enumerate(mesh.vertices):
                d_plane = abs(_dot(_sub(p, zone.plane_point), zone.plane_normal)) - zone.half_width_m
                if d_plane <= 1e-12:
                    weights[vi] = 0.0
                    strict_protected[vi] = True
                elif zone.fade_distance_m > 0.0:
                    w = _smoothstep(0.0, zone.fade_distance_m, d_plane)
                    if w < weights[vi]:
                        weights[vi] = w

    return weights, strict_protected


def subdivide_affected_region(
    mesh: MeshSurface,
    active_region: str,
    target_edge_m: float,
    *,
    protected_zones: Sequence[ProtectedZone] = (),
    max_levels: int = 4,
    triangle_budget: int = MAX_DISPLACEMENT_TRIANGLES,
    mandatory: bool = True,
) -> tuple[MeshSurface, dict[str, int]]:
    """Conformal Red-Green refinement ONLY on triangles in ``active_region`` exceeding ``target_edge_m``.

    Untouched flat regions keep their original coarse triangles (zero T-junctions,
    watertight manifold preserved, budget enforced before allocating each round).
    """
    if target_edge_m <= 0.0 or not math.isfinite(target_edge_m):
        raise MicroDetailError("target_edge_m must be positive and finite")
    if len(mesh.faces) > triangle_budget:
        raise MicroDetailBudgetError(
            f"input mesh ({len(mesh.faces)} triangles) already exceeds budget ({triangle_budget})"
        )

    verts: list[Vec3] = list(mesh.vertices)
    faces: list[Face] = list(mesh.faces)
    labels: list[str] = list(mesh.labels)
    uv_mode: Literal["none", "vertex", "corner"] = "none"
    uvs_vert: list[Vec2] = []
    uvs_corner: list[tuple[Vec2, Vec2, Vec2]] = []
    if mesh.uvs is not None:
        if len(mesh.uvs) == len(verts):
            uv_mode = "vertex"
            uvs_vert = list(mesh.uvs)
        else:
            uv_mode = "corner"
            uvs_corner = [
                (mesh.uvs[3 * i], mesh.uvs[3 * i + 1], mesh.uvs[3 * i + 2])
                for i in range(len(faces))
            ]
    seams: set[Edge] = set(mesh.seams)

    # Track green 1->2 split pairs so multi-level refinement un-greens before re-splitting
    # (prevents skinny sliver triangles while maintaining conformal watertight topology!).
    # Each entry maps green child face index -> parent record dict.
    green_parents: dict[int, dict[str, Any]] = {}
    rounds_run = 0
    initial_faces = len(faces)
    inactive_faces_before = sum(1 for lbl in labels if active_region != "*" and lbl != active_region)

    for _level in range(max_levels):
        cur_mesh = MeshSurface(
            vertices=tuple(verts),
            faces=tuple(faces),
            labels=tuple(labels),
        )
        _, strict_prot = _evaluate_protection_weights(cur_mesh, protected_zones)

        # Find faces in the active region that still exceed target_edge_m and are not wholly protected.
        marked: set[int] = set()
        for fi, (a, b, c) in enumerate(faces):
            if active_region != "*" and labels[fi] != active_region:
                continue
            if strict_prot[a] and strict_prot[b] and strict_prot[c]:
                continue
            max_e = max(
                _norm(_sub(verts[b], verts[a])),
                _norm(_sub(verts[c], verts[b])),
                _norm(_sub(verts[a], verts[c])),
            )
            if max_e > target_edge_m * 1.02:
                marked.add(fi)

        if not marked:
            break

        # Un-green any previously green face pairs that are touched by this round.
        if green_parents:
            # Determine which green pairs need to be reverted back to parent before Red marking.
            split_seed_edges: set[Edge] = set()
            for fi in marked:
                a, b, c = faces[fi]
                split_seed_edges.update(((min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))))
            revert_ids: set[int] = set()
            for fi, rec in green_parents.items():
                if fi in marked:
                    revert_ids.add(rec["pair_id"])
                    continue
                a, b, c = faces[fi]
                if any((min(u, v), max(u, v)) in split_seed_edges for u, v in ((a, b), (b, c), (c, a))):
                    revert_ids.add(rec["pair_id"])

            if revert_ids:
                new_f: list[Face] = []
                new_l: list[str] = []
                new_uc: list[tuple[Vec2, Vec2, Vec2]] = []
                new_marked: set[int] = set()
                new_gp: dict[int, dict[str, Any]] = {}
                emitted_pairs: set[int] = set()
                for fi, face in enumerate(faces):
                    opt_rec = green_parents.get(fi)
                    if opt_rec is not None and opt_rec["pair_id"] in revert_ids:
                        rec = opt_rec
                        if rec["pair_id"] not in emitted_pairs:
                            emitted_pairs.add(rec["pair_id"])
                            idx = len(new_f)
                            new_f.append(rec["parent_face"])
                            new_l.append(rec["parent_label"])
                            if uv_mode == "corner":
                                new_uc.append(rec["parent_uv"])
                            new_marked.add(idx)
                        continue
                    idx = len(new_f)
                    new_f.append(face)
                    new_l.append(labels[fi])
                    if uv_mode == "corner":
                        new_uc.append(uvs_corner[fi])
                    if fi in marked:
                        new_marked.add(idx)
                    if opt_rec is not None:
                        new_gp[idx] = opt_rec
                faces = new_f
                labels = new_l
                if uv_mode == "corner":
                    uvs_corner = new_uc
                marked = new_marked
                green_parents = new_gp

        # Build split edge set and close any triangle with >= 2 split edges into a full Red 1->4 split.
        split_edges: set[Edge] = set()
        for fi in marked:
            a, b, c = faces[fi]
            split_edges.add((min(a, b), max(a, b)))
            split_edges.add((min(b, c), max(b, c)))
            split_edges.add((min(c, a), max(c, a)))

        changed = True
        while changed:
            changed = False
            for fi, (a, b, c) in enumerate(faces):
                if fi in marked:
                    continue
                e_ab = (min(a, b), max(a, b))
                e_bc = (min(b, c), max(b, c))
                e_ca = (min(c, a), max(c, a))
                cnt = (e_ab in split_edges) + (e_bc in split_edges) + (e_ca in split_edges)
                if cnt >= 2:
                    marked.add(fi)
                    split_edges.add(e_ab)
                    split_edges.add(e_bc)
                    split_edges.add(e_ca)
                    changed = True

        # Count exact resulting triangles BEFORE allocating!
        green_count = 0
        for fi, (a, b, c) in enumerate(faces):
            if fi in marked:
                continue
            if (
                ((min(a, b), max(a, b)) in split_edges)
                or ((min(b, c), max(b, c)) in split_edges)
                or ((min(c, a), max(c, a)) in split_edges)
            ):
                green_count += 1
        projected_total = len(faces) + 3 * len(marked) + green_count
        if projected_total > triangle_budget:
            if mandatory:
                raise MicroDetailBudgetError(
                    f"localized displacement refinement would need {projected_total} triangles; "
                    f"budget is {triangle_budget}"
                )
            break

        # Allocate edge midpoints once per undirected edge so adjacent faces share exact vertex IDs.
        midpoint_id: dict[Edge, int] = {}
        new_seams: set[Edge] = set(seams)
        for edge in sorted(split_edges):
            u, v = edge
            pu, pv = verts[u], verts[v]
            mid = ((pu[0] + pv[0]) * 0.5, (pu[1] + pv[1]) * 0.5, (pu[2] + pv[2]) * 0.5)
            mid_idx = len(verts)
            verts.append(mid)
            if uv_mode == "vertex":
                uvu, uvv = uvs_vert[u], uvs_vert[v]
                uvs_vert.append(((uvu[0] + uvv[0]) * 0.5, (uvu[1] + uvv[1]) * 0.5))
            midpoint_id[edge] = mid_idx
            if edge in new_seams:
                new_seams.remove(edge)
                new_seams.add((min(u, mid_idx), max(u, mid_idx)))
                new_seams.add((min(mid_idx, v), max(mid_idx, v)))
        seams = new_seams

        next_faces: list[Face] = []
        next_labels: list[str] = []
        next_uv_corner: list[tuple[Vec2, Vec2, Vec2]] = []
        next_green: dict[int, dict[str, Any]] = {}
        pair_counter = 0

        for fi, (a, b, c) in enumerate(faces):
            lbl = labels[fi]
            c_uv = uvs_corner[fi] if uv_mode == "corner" else None
            e_ab = (min(a, b), max(a, b))
            e_bc = (min(b, c), max(b, c))
            e_ca = (min(c, a), max(c, a))
            if fi in marked:
                mab = midpoint_id[e_ab]
                mbc = midpoint_id[e_bc]
                mca = midpoint_id[e_ca]
                next_faces.extend(((a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca)))
                next_labels.extend((lbl, lbl, lbl, lbl))
                if c_uv is not None:
                    ua, ub, uc = c_uv
                    uab = ((ua[0] + ub[0]) * 0.5, (ua[1] + ub[1]) * 0.5)
                    ubc = ((ub[0] + uc[0]) * 0.5, (ub[1] + uc[1]) * 0.5)
                    uca = ((uc[0] + ua[0]) * 0.5, (uc[1] + ua[1]) * 0.5)
                    next_uv_corner.extend(((ua, uab, uca), (uab, ub, ubc), (uca, ubc, uc), (uab, ubc, uca)))
            elif e_ab in split_edges or e_bc in split_edges or e_ca in split_edges:
                pair_counter += 1
                idx0 = len(next_faces)
                if e_ab in split_edges:
                    m = midpoint_id[e_ab]
                    next_faces.extend(((a, m, c), (m, b, c)))
                    if c_uv is not None:
                        ua, ub, uc = c_uv
                        um = ((ua[0] + ub[0]) * 0.5, (ua[1] + ub[1]) * 0.5)
                        next_uv_corner.extend(((ua, um, uc), (um, ub, uc)))
                elif e_bc in split_edges:
                    m = midpoint_id[e_bc]
                    next_faces.extend(((a, b, m), (a, m, c)))
                    if c_uv is not None:
                        ua, ub, uc = c_uv
                        um = ((ub[0] + uc[0]) * 0.5, (ub[1] + uc[1]) * 0.5)
                        next_uv_corner.extend(((ua, ub, um), (ua, um, uc)))
                else:
                    m = midpoint_id[e_ca]
                    next_faces.extend(((a, b, m), (m, b, c)))
                    if c_uv is not None:
                        ua, ub, uc = c_uv
                        um = ((uc[0] + ua[0]) * 0.5, (uc[1] + ua[1]) * 0.5)
                        next_uv_corner.extend(((ua, ub, um), (um, ub, uc)))
                next_labels.extend((lbl, lbl))
                rec = {
                    "pair_id": pair_counter,
                    "parent_face": (a, b, c),
                    "parent_label": lbl,
                    "parent_uv": c_uv,
                }
                next_green[idx0] = rec
                next_green[idx0 + 1] = rec
            else:
                idx = len(next_faces)
                next_faces.append((a, b, c))
                next_labels.append(lbl)
                if c_uv is not None:
                    next_uv_corner.append(c_uv)
                if fi in green_parents:
                    next_green[idx] = green_parents[fi]

        faces = next_faces
        labels = next_labels
        if uv_mode == "corner":
            uvs_corner = next_uv_corner
        green_parents = next_green
        rounds_run += 1

    final_uvs: tuple[Vec2, ...] | None = None
    if uv_mode == "vertex":
        final_uvs = tuple(uvs_vert)
    elif uv_mode == "corner":
        flat_uvs: list[Vec2] = []
        for u0, u1, u2 in uvs_corner:
            flat_uvs.extend((u0, u1, u2))
        final_uvs = tuple(flat_uvs)

    refined = MeshSurface(
        vertices=tuple(verts),
        faces=tuple(faces),
        labels=tuple(labels),
        uvs=final_uvs,
        seams=tuple(sorted(seams)),
    )
    inactive_faces_after = sum(1 for lbl in labels if active_region != "*" and lbl != active_region)
    stats = {
        "rounds": rounds_run,
        "faces_before": initial_faces,
        "faces_after": len(faces),
        "active_faces_after": sum(1 for lbl in labels if active_region == "*" or lbl == active_region),
        "inactive_faces_before": inactive_faces_before,
        "inactive_faces_after": inactive_faces_after,
    }
    return refined, stats


def measure_silhouette_extents(mesh: MeshSurface) -> dict[str, tuple[float, float]]:
    """Measure exact X/Y/Z silhouette extents in metres."""
    lo, hi = mesh.bounds()
    return {"x": (lo[0], hi[0]), "y": (lo[1], hi[1]), "z": (lo[2], hi[2])}


def _measure_vertex_wall_thickness(
    mesh: MeshSurface,
    vnorms: Sequence[Vec3],
    fnorms: Sequence[Vec3],
    tri_pts: Sequence[tuple[Vec3, Vec3, Vec3]],
    tri_aabbs: Sequence[tuple[Vec3, Vec3]],
    vi: int,
) -> float:
    """Measure local wall thickness behind vertex ``vi`` by raycasting inward along ``-n``."""
    p = mesh.vertices[vi]
    n = vnorms[vi]
    inward = (-n[0], -n[1], -n[2])
    origin = (p[0] + inward[0] * 1e-6, p[1] + inward[1] * 1e-6, p[2] + inward[2] * 1e-6)
    best = math.inf
    for fi, face in enumerate(mesh.faces):
        if vi in face:
            continue
        if _dot(fnorms[fi], n) >= -0.15:
            continue
        lo, hi = tri_aabbs[fi]
        if not _ray_hits_aabb(origin, inward, lo, hi, best):
            continue
        ta, tb, tc = tri_pts[fi]
        t = _ray_triangle_intersect(origin, inward, ta, tb, tc, t_min=1e-6)
        if t is not None and t < best:
            best = t
    return best


def _min_distance_to_neighbors(
    p: Vec3,
    neighbors: Sequence[NeighborMesh],
    neighbor_aabbs: Sequence[tuple[Vec3, Vec3]],
    neighbor_tri_aabbs: Sequence[list[tuple[Vec3, Vec3]]],
) -> tuple[float, Vec3 | None]:
    """Return (min_euclidean_distance, closest_point_on_neighbor) across all neighbor meshes."""
    best_dist = math.inf
    best_pt: Vec3 | None = None
    for n_idx, nmesh in enumerate(neighbors):
        n_lo, n_hi = neighbor_aabbs[n_idx]
        if best_dist < math.inf and not _aabb_overlaps_sphere(n_lo, n_hi, p, best_dist):
            continue
        nverts = nmesh.vertices
        taabbs = neighbor_tri_aabbs[n_idx]
        for ti, (a, b, c) in enumerate(nmesh.faces):
            if best_dist < math.inf and not _aabb_overlaps_sphere(taabbs[ti][0], taabbs[ti][1], p, best_dist):
                continue
            q = _closest_point_on_triangle(p, nverts[a], nverts[b], nverts[c])
            d = _norm(_sub(q, p))
            if d < best_dist:
                best_dist = d
                best_pt = q
    return best_dist, best_pt


@dataclass(frozen=True, slots=True)
class DisplacementVerification:
    """Post-displacement geometric audit: bounds, silhouette, thickness, collisions and protected drift."""

    bounds_before_m: tuple[Vec3, Vec3]
    bounds_after_m: tuple[Vec3, Vec3]
    silhouette_delta_m: float
    min_wall_thickness_after_m: float
    min_neighbor_clearance_after_m: float
    neighbor_collisions: tuple[str, ...]
    protected_max_drift_m: float
    manifold_ok: bool
    flipped_faces: int
    clamped_by_protected: int
    clamped_by_thickness: int
    clamped_by_neighbor: int
    clamped_by_gradient: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounds_before_m": [list(self.bounds_before_m[0]), list(self.bounds_before_m[1])],
            "bounds_after_m": [list(self.bounds_after_m[0]), list(self.bounds_after_m[1])],
            "silhouette_delta_m": round(self.silhouette_delta_m, 6),
            "min_wall_thickness_after_m": (
                None if math.isinf(self.min_wall_thickness_after_m) else round(self.min_wall_thickness_after_m, 6)
            ),
            "min_neighbor_clearance_after_m": (
                None
                if math.isinf(self.min_neighbor_clearance_after_m)
                else round(self.min_neighbor_clearance_after_m, 6)
            ),
            "neighbor_collisions": list(self.neighbor_collisions),
            "protected_max_drift_m": round(self.protected_max_drift_m, 9),
            "manifold_ok": self.manifold_ok,
            "flipped_faces": self.flipped_faces,
            "clamped_by_protected": self.clamped_by_protected,
            "clamped_by_thickness": self.clamped_by_thickness,
            "clamped_by_neighbor": self.clamped_by_neighbor,
            "clamped_by_gradient": self.clamped_by_gradient,
        }


@dataclass(frozen=True, slots=True)
class DisplacementResult:
    """Complete output of physical localized displacement including dense mesh, stats and verification."""

    high_source: MeshSurface
    base_mesh: MeshSurface
    spec: DisplacementSpec
    displacements_m: tuple[float, ...]
    subdivision_stats: Mapping[str, int]
    verification: DisplacementVerification

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "subdivision_stats": dict(self.subdivision_stats),
            "verification": self.verification.to_dict(),
            "high_source_digest": self.high_source.topology_digest(),
            "base_mesh_digest": self.base_mesh.topology_digest(),
        }


def _default_displacement_field(spec: DisplacementSpec, p: Vec3) -> float:
    """Return scalar height sample in [0, 1] for built-in physical displacement patterns."""
    if spec.pattern == "ribs":
        coord = p["xyz".index(spec.rib_axis)]
        # Smooth periodic rib crest in [0, 1].
        return 0.5 + 0.5 * math.sin(2.0 * math.pi * coord / spec.wavelength_m)
    if spec.pattern == "pores":
        d = _voronoi_f1_2d(p[0] / spec.wavelength_m, p[1] / spec.wavelength_m, spec.seed)
        return _smoothstep(0.0, 0.35, d)
    if spec.pattern == "weave":
        w1 = 0.5 + 0.5 * math.sin(2.0 * math.pi * p[0] / spec.wavelength_m)
        w2 = 0.5 + 0.5 * math.sin(2.0 * math.pi * p[1] / spec.wavelength_m)
        return 0.5 * (w1 + w2)
    if spec.pattern == "fibers":
        return _value_noise2(p[0] / (spec.wavelength_m * 4.0), p[1] / spec.wavelength_m, spec.seed)
    return _value_noise2(p[0] / spec.wavelength_m + p[2] * 3.1, p[1] / spec.wavelength_m, spec.seed)


def verify_displaced_mesh(
    before_mesh: MeshSurface,
    after_mesh: MeshSurface,
    *,
    strict_protected: Sequence[bool],
    neighbors: Sequence[NeighborMesh] = (),
    clamp_counts: tuple[int, int, int, int] = (0, 0, 0, 0),
    active_vertices: Sequence[bool] | None = None,
) -> DisplacementVerification:
    """Re-measure bounds, silhouette change, wall thickness, neighbor collisions and manifold status."""
    bounds_before = before_mesh.bounds()
    bounds_after = after_mesh.bounds()
    sil_delta = max(
        max(abs(bounds_after[0][k] - bounds_before[0][k]), abs(bounds_after[1][k] - bounds_before[1][k]))
        for k in range(3)
    )

    # Protected drift check (compare vertices that existed before move on same refined topology).
    prot_drift = 0.0
    if len(before_mesh.vertices) == len(after_mesh.vertices):
        for vi, is_prot in enumerate(strict_protected):
            if is_prot:
                drift = _norm(_sub(after_mesh.vertices[vi], before_mesh.vertices[vi]))
                if drift > prot_drift:
                    prot_drift = drift

    # Flipped face check relative to pre-move face normals.
    before_fn = before_mesh.face_normals() if len(before_mesh.faces) == len(after_mesh.faces) else []
    after_fn = after_mesh.face_normals()
    flipped = 0
    if before_fn:
        for bn, an in zip(before_fn, after_fn, strict=True):
            if _dot(bn, an) <= 0.0:
                flipped += 1

    # Edge manifold check (every edge has 1 or 2 incident faces, never > 2).
    edge_counts: dict[Edge, int] = defaultdict(int)
    for a, b, c in after_mesh.faces:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_counts[(min(u, v), max(u, v))] += 1
    manifold_ok = all(1 <= cnt <= 2 for cnt in edge_counts.values())

    # Residual wall thickness on active vertices after displacement.
    after_vn = after_mesh.vertex_normals()
    tri_pts = [(after_mesh.vertices[a], after_mesh.vertices[b], after_mesh.vertices[c]) for a, b, c in after_mesh.faces]
    tri_aabbs = [_tri_aabb(a, b, c) for a, b, c in tri_pts]
    min_thick = math.inf
    for vi in range(len(after_mesh.vertices)):
        if active_vertices is not None and not active_vertices[vi]:
            continue
        t = _measure_vertex_wall_thickness(after_mesh, after_vn, after_fn, tri_pts, tri_aabbs, vi)
        if t < min_thick:
            min_thick = t

    # Neighbor clearances & exact triangle-triangle collision re-check.
    min_clearance = math.inf
    collisions: list[str] = []
    if neighbors:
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

        for vi, p in enumerate(after_mesh.vertices):
            if active_vertices is not None and not active_vertices[vi]:
                continue
            d, _ = _min_distance_to_neighbors(p, neighbors, n_aabbs, n_tri_aabbs)
            if d < min_clearance:
                min_clearance = d

        for n_idx, nmesh in enumerate(neighbors):
            if not _aabb_overlaps(bounds_after[0], bounds_after[1], n_aabbs[n_idx][0], n_aabbs[n_idx][1], 1e-7):
                continue
            hit = False
            n_taabbs = n_tri_aabbs[n_idx]
            for fi, t1 in enumerate(tri_pts):
                if not _aabb_overlaps(tri_aabbs[fi][0], tri_aabbs[fi][1], n_aabbs[n_idx][0], n_aabbs[n_idx][1], 1e-7):
                    continue
                for ni, (na, nb, nc) in enumerate(nmesh.faces):
                    if not _aabb_overlaps(tri_aabbs[fi][0], tri_aabbs[fi][1], n_taabbs[ni][0], n_taabbs[ni][1], 1e-7):
                        continue
                    t2 = (nmesh.vertices[na], nmesh.vertices[nb], nmesh.vertices[nc])
                    if _tri_tri_intersect(t1, t2):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                collisions.append(nmesh.name)

    return DisplacementVerification(
        bounds_before_m=bounds_before,
        bounds_after_m=bounds_after,
        silhouette_delta_m=sil_delta,
        min_wall_thickness_after_m=min_thick,
        min_neighbor_clearance_after_m=min_clearance,
        neighbor_collisions=tuple(collisions),
        protected_max_drift_m=prot_drift,
        manifold_ok=manifold_ok,
        flipped_faces=flipped,
        clamped_by_protected=clamp_counts[0],
        clamped_by_thickness=clamp_counts[1],
        clamped_by_neighbor=clamp_counts[2],
        clamped_by_gradient=clamp_counts[3],
    )


def apply_localized_displacement(
    mesh: MeshSurface,
    spec: DisplacementSpec,
    *,
    height_fn: Callable[[Vec3], float] | None = None,
    neighbors: Sequence[NeighborMesh] = (),
) -> DisplacementResult:
    """Locally subdivide affected region, clamp by protected zones/thickness/neighbors/gradient, displace and verify."""
    refined, sub_stats = subdivide_affected_region(
        mesh,
        spec.region,
        spec.target_edge_m,
        protected_zones=spec.protected_zones,
        max_levels=spec.max_subdivision_levels,
        triangle_budget=spec.triangle_budget,
        mandatory=spec.mandatory,
    )

    n_v = len(refined.vertices)
    vnorms = refined.vertex_normals()
    fnorms = refined.face_normals()
    tri_pts = [(refined.vertices[a], refined.vertices[b], refined.vertices[c]) for a, b, c in refined.faces]
    tri_aabbs = [_tri_aabb(a, b, c) for a, b, c in tri_pts]

    # Active vertices belong to at least one face in spec.region (and NOT on the exterior of another locked region).
    in_active = [False] * n_v
    in_inactive = [False] * n_v
    for fi, (a, b, c) in enumerate(refined.faces):
        if spec.region == "*" or refined.labels[fi] == spec.region:
            in_active[a] = in_active[b] = in_active[c] = True
        else:
            in_inactive[a] = in_inactive[b] = in_inactive[c] = True

    # Boundary vertices shared with non-target regions are pinned smoothly to avoid tearing adjacent regions
    # unless spec.region == "*".
    region_weight = [1.0 if in_active[vi] else 0.0 for vi in range(n_v)]
    if spec.region != "*":
        for vi in range(n_v):
            if in_active[vi] and in_inactive[vi]:
                region_weight[vi] = 0.0

    prot_weights, strict_prot = _evaluate_protection_weights(refined, spec.protected_zones)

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

    # Evaluate raw displacement and apply protected, wall-thickness, and neighbor clearance clamps.
    eval_fn = height_fn if height_fn is not None else (lambda pt: _default_displacement_field(spec, pt))
    disp = [0.0] * n_v
    dirs: list[Vec3] = []
    clamped_prot = 0
    clamped_thick = 0
    clamped_neigh = 0

    for vi, p in enumerate(refined.vertices):
        dvec = vnorms[vi] if spec.direction == "normal" else (spec.direction_vector or vnorms[vi])
        dirs.append(dvec)
        if region_weight[vi] <= 0.0:
            disp[vi] = 0.0
            continue

        sample = float(eval_fn(p))
        if not math.isfinite(sample):
            raise MicroDetailError(f"displacement field returned non-finite sample at vertex {vi}")
        raw_d = (sample - spec.zero_level) * spec.amplitude_m * region_weight[vi]

        # Protected zone attenuation / zeroing.
        pw = prot_weights[vi]
        if pw < 1.0 and abs(raw_d) > 1e-12:
            clamped_prot += 1
        d = raw_d * pw

        # Residual wall thickness clamp for inward displacement.
        if d < 0.0 and spec.min_remaining_thickness_m > 0.0:
            wall_t = _measure_vertex_wall_thickness(refined, vnorms, fnorms, tri_pts, tri_aabbs, vi)
            if not math.isinf(wall_t):
                # Reserve half the excess thickness if opposite side may also displace inward.
                max_inward = max(0.0, 0.5 * (wall_t - spec.min_remaining_thickness_m))
                if -d > max_inward:
                    d = -max_inward
                    clamped_thick += 1

        # Neighbor clearance clamp for outward displacement (or movement toward neighbor).
        if neighbors and abs(d) > 1e-12:
            ndist, npt = _min_distance_to_neighbors(p, neighbors, n_aabbs, n_tri_aabbs)
            if npt is not None and not math.isinf(ndist):
                to_neighbor = _sub(npt, p)
                move_vec = _mul(dvec, d)
                # If moving toward neighbor (or already inside clearance margin), clamp!
                if ndist <= spec.min_neighbor_clearance_m:
                    if _dot(move_vec, to_neighbor) >= -1e-9:
                        d = 0.0
                        clamped_neigh += 1
                elif _dot(move_vec, to_neighbor) > 0.0:
                    max_out = max(0.0, ndist - spec.min_neighbor_clearance_m)
                    if abs(d) > max_out:
                        d = math.copysign(max_out, d)
                        clamped_neigh += 1

        disp[vi] = d

    # Edge-wise gradient limiting |d_u - d_v| <= max_gradient * L_uv while keeping pinned vertices at 0.
    edges_len: list[tuple[int, int, float]] = []
    seen_e: set[Edge] = set()
    for a, b, c in refined.faces:
        for u, v in ((a, b), (b, c), (c, a)):
            e = (min(u, v), max(u, v))
            if e not in seen_e:
                seen_e.add(e)
                edges_len.append((e[0], e[1], _norm(_sub(refined.vertices[e[1]], refined.vertices[e[0]]))))

    pinned = [strict_prot[vi] or region_weight[vi] <= 0.0 for vi in range(n_v)]
    clamped_grad = 0
    for _sweep in range(16):
        sweep_changed = False
        for u, v, elen in edges_len:
            limit = spec.max_gradient * elen
            diff = disp[v] - disp[u]
            if abs(diff) > limit + 1e-12:
                excess = abs(diff) - limit
                sign = 1.0 if diff > 0.0 else -1.0
                if pinned[u] and pinned[v]:
                    continue
                if pinned[u]:
                    disp[v] -= sign * excess
                elif pinned[v]:
                    disp[u] += sign * excess
                else:
                    disp[u] += 0.5 * sign * excess
                    disp[v] -= 0.5 * sign * excess
                clamped_grad += 1
                sweep_changed = True
        if not sweep_changed:
            break

    # Apply clamped displacements.
    moved_verts = tuple(
        (
            p[0] + dirs[vi][0] * disp[vi],
            p[1] + dirs[vi][1] * disp[vi],
            p[2] + dirs[vi][2] * disp[vi],
        )
        for vi, p in enumerate(refined.vertices)
    )
    high_mesh = MeshSurface(
        vertices=moved_verts,
        faces=refined.faces,
        labels=refined.labels,
        uvs=refined.uvs,
        seams=refined.seams,
    )

    verification = verify_displaced_mesh(
        refined,
        high_mesh,
        strict_protected=strict_prot,
        neighbors=neighbors,
        clamp_counts=(clamped_prot, clamped_thick, clamped_neigh, clamped_grad),
        active_vertices=in_active,
    )
    return DisplacementResult(
        high_source=high_mesh,
        base_mesh=mesh,
        spec=spec,
        displacements_m=tuple(disp),
        subdivision_stats=sub_stats,
        verification=verification,
    )


# ---------------------------------------------------------- 6. Maps, Surface Difference & Anti-Aliased Resampling


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def save_png_rgb(path: Path, width: int, height: int, pixels: Sequence[tuple[int, int, int]]) -> Path:
    """Write an 8-bit RGB PNG using pure stdlib (available in both host Python and Blender)."""
    if len(pixels) != width * height:
        raise MicroDetailError(f"pixel count ({len(pixels)}) != {width}x{height}")
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row_start = y * width
        for x in range(width):
            r, g, b = pixels[row_start + x]
            raw.append(max(0, min(255, int(r))))
            raw.append(max(0, min(255, int(g))))
            raw.append(max(0, min(255, int(b))))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def save_png_gray(path: Path, width: int, height: int, pixels: Sequence[int]) -> Path:
    """Write an 8-bit grayscale PNG using pure stdlib."""
    if len(pixels) != width * height:
        raise MicroDetailError(f"pixel count ({len(pixels)}) != {width}x{height}")
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row_start = y * width
        for x in range(width):
            raw.append(max(0, min(255, int(pixels[row_start + x]))))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def load_png_rgb(path: Path) -> tuple[int, int, list[tuple[int, int, int]]]:
    """Read an 8-bit or 16-bit PNG (Grayscale/RGB/Gray+Alpha/RGBA) into ``(width, height, rgb_pixels)``."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            if img.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                w, h = img.size
                raw16: list[Any] = (
                    list(img.get_flattened_data()) if hasattr(img, "get_flattened_data") else list(img.getdata())
                )
                return w, h, [(int(v) >> 8, int(v) >> 8, int(v) >> 8) for v in raw16]
            rgb = img.convert("RGB")
            w, h = rgb.size
            raw_pixels: list[Any] = (
                list(rgb.get_flattened_data()) if hasattr(rgb, "get_flattened_data") else list(rgb.getdata())
            )
            return w, h, [(int(p[0]), int(p[1]), int(p[2])) for p in raw_pixels]
    except ImportError:
        pass

    # Pure-stdlib fallback when Pillow is absent (e.g. Blender's bundled Python).
    raw_bytes = path.read_bytes()
    if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise MicroDetailError(f"{path} is not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(raw_bytes):
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        ctype = raw_bytes[pos + 4 : pos + 8]
        chunk = raw_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth not in (8, 16) or color_type not in (0, 2, 4, 6):
        raise MicroDetailError(f"unsupported PNG format bit_depth={bit_depth}, color_type={color_type}")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    sample_bytes = bit_depth // 8
    bpp = channels * sample_bytes
    decompressed = zlib.decompress(bytes(idat))
    stride = width * bpp
    pixels: list[tuple[int, int, int]] = []
    prev_row = bytearray(stride)
    idx = 0
    for _y in range(height):
        flt = decompressed[idx]
        idx += 1
        row = bytearray(decompressed[idx : idx + stride])
        idx += stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev_row[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev_row[i]
                c = prev_row[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        prev_row = row
        # PNG stores 16-bit samples big-endian, so byte 0 of each sample is sample >> 8.
        if color_type in (0, 4):
            for x in range(width):
                v = row[x * bpp]
                pixels.append((v, v, v))
        else:
            s2 = 2 * sample_bytes
            for x in range(width):
                o = x * bpp
                pixels.append((row[o], row[o + sample_bytes], row[o + s2]))
    return width, height, pixels


@dataclass(frozen=True, slots=True)
class ScalarMap:
    """2D physical scalar field (height in metres, mask, or roughness) bound to a fixed physical extent."""

    width: int
    height: int
    values: tuple[float, ...]
    physical_extent_m: tuple[float, float]
    units: str = "meters"
    frequency_band_hz_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if isinstance(self.width, bool) or not isinstance(self.width, int) or not 1 <= self.width <= MAX_MAP_SIDE:
            raise MicroDetailError(f"width must be int in [1, {MAX_MAP_SIDE}]")
        if isinstance(self.height, bool) or not isinstance(self.height, int) or not 1 <= self.height <= MAX_MAP_SIDE:
            raise MicroDetailError(f"height must be int in [1, {MAX_MAP_SIDE}]")
        if len(self.values) != self.width * self.height:
            raise MicroDetailError(f"values length ({len(self.values)}) must equal {self.width}x{self.height}")
        pw = _check_num(self.physical_extent_m[0], "physical_extent_m[0]", minimum=1e-5, maximum=1000.0)
        ph = _check_num(self.physical_extent_m[1], "physical_extent_m[1]", minimum=1e-5, maximum=1000.0)
        object.__setattr__(self, "physical_extent_m", (pw, ph))

    @property
    def texel_size_m(self) -> tuple[float, float]:
        return (self.physical_extent_m[0] / self.width, self.physical_extent_m[1] / self.height)

    @property
    def nyquist_hz_m(self) -> float:
        tx, ty = self.texel_size_m
        return 0.5 / max(tx, ty)

    def at(self, x: int, y: int) -> float:
        cx = max(0, min(self.width - 1, x))
        cy = max(0, min(self.height - 1, y))
        return self.values[cy * self.width + cx]

    def digest(self) -> str:
        raw = struct.pack(f">{len(self.values)}f", *self.values)
        ew, eh = self.physical_extent_m
        meta = f"{self.width}:{self.height}:{ew:.6f}:{eh:.6f}:{self.units}"
        return hashlib.sha256(meta.encode() + raw).hexdigest()

    def save_png(self, path: Path, *, min_val: float | None = None, max_val: float | None = None) -> Path:
        lo = min(self.values) if min_val is None else min_val
        hi = max(self.values) if max_val is None else max_val
        span = hi - lo
        if span <= 1e-12:
            gray = [128] * len(self.values)
        else:
            gray = [max(0, min(255, round(((v - lo) / span) * 255.0))) for v in self.values]
        return save_png_gray(path, self.width, self.height, gray)


@dataclass(frozen=True, slots=True)
class NormalMap2D:
    """2D tangent-space OpenGL normal map bound to a fixed physical extent in metres."""

    width: int
    height: int
    normals: tuple[Vec3, ...]
    physical_extent_m: tuple[float, float]
    frequency_band_hz_m: tuple[float, float] = (0.0, 0.0)
    toksvig_roughness_delta: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.width, bool) or not isinstance(self.width, int) or not 1 <= self.width <= MAX_MAP_SIDE:
            raise MicroDetailError(f"width must be int in [1, {MAX_MAP_SIDE}]")
        if isinstance(self.height, bool) or not isinstance(self.height, int) or not 1 <= self.height <= MAX_MAP_SIDE:
            raise MicroDetailError(f"height must be int in [1, {MAX_MAP_SIDE}]")
        if len(self.normals) != self.width * self.height:
            raise MicroDetailError(f"normals length ({len(self.normals)}) must equal {self.width}x{self.height}")
        pw = _check_num(self.physical_extent_m[0], "physical_extent_m[0]", minimum=1e-5, maximum=1000.0)
        ph = _check_num(self.physical_extent_m[1], "physical_extent_m[1]", minimum=1e-5, maximum=1000.0)
        object.__setattr__(self, "physical_extent_m", (pw, ph))

    def to_rgb_pixels(self) -> list[tuple[int, int, int]]:
        out: list[tuple[int, int, int]] = []
        for nx, ny, nz in self.normals:
            out.append((
                max(0, min(255, round((nx * 0.5 + 0.5) * 255.0))),
                max(0, min(255, round((ny * 0.5 + 0.5) * 255.0))),
                max(0, min(255, round((nz * 0.5 + 0.5) * 255.0))),
            ))
        return out

    def save_png(self, path: Path) -> Path:
        return save_png_rgb(path, self.width, self.height, self.to_rgb_pixels())

    def digest(self) -> str:
        flat = [c for n in self.normals for c in n]
        raw = struct.pack(f">{len(flat)}f", *flat)
        meta = f"{self.width}:{self.height}:{self.physical_extent_m[0]:.6f}:{self.physical_extent_m[1]:.6f}"
        return hashlib.sha256(meta.encode() + raw).hexdigest()


def height_to_normal_map(height_map: ScalarMap) -> NormalMap2D:
    """Convert a metric height map (metres) to an OpenGL tangent-space normal map using exact physical texel spacing."""
    w, h = height_map.width, height_map.height
    dx_m, dy_m = height_map.texel_size_m
    vals = height_map.values
    normals: list[Vec3] = []
    for y in range(h):
        ym = max(0, y - 1)
        yp = min(h - 1, y + 1)
        span_y = (yp - ym) * dy_m
        for x in range(w):
            xm = max(0, x - 1)
            xp = min(w - 1, x + 1)
            span_x = (xp - xm) * dx_m
            dh_dx = (vals[y * w + xp] - vals[y * w + xm]) / max(span_x, 1e-12)
            dh_dy = (vals[yp * w + x] - vals[ym * w + x]) / max(span_y, 1e-12)
            normals.append(_unit((-dh_dx, -dh_dy, 1.0)))
    return NormalMap2D(
        width=w,
        height=h,
        normals=tuple(normals),
        physical_extent_m=height_map.physical_extent_m,
        frequency_band_hz_m=height_map.frequency_band_hz_m,
    )


def combine_normal_maps_rnm(base: NormalMap2D, detail: NormalMap2D) -> NormalMap2D:
    """Reoriented Normal Mapping (RNM) directional normal blending without RGBA averaging artifacts."""
    if base.width != detail.width or base.height != detail.height:
        raise MicroDetailError("RNM normal combine requires matching map dimensions")
    out: list[Vec3] = []
    for (tx, ty, tz), (ux, uy, uz) in zip(base.normals, detail.normals, strict=True):
        # RNM: t = base + (0, 0, 1), u = (-detail.x, -detail.y, detail.z), r = t * dot(t, u) / t.z - u
        t_z = tz + 1.0
        if abs(t_z) < 1e-6:
            out.append(_unit((ux, uy, uz)))
            continue
        u_neg = (-ux, -uy, uz)
        k = (tx * u_neg[0] + ty * u_neg[1] + t_z * u_neg[2]) / t_z
        out.append(_unit((tx * k - u_neg[0], ty * k - u_neg[1], t_z * k - u_neg[2])))
    band = (
        min(base.frequency_band_hz_m[0], detail.frequency_band_hz_m[0]),
        max(base.frequency_band_hz_m[1], detail.frequency_band_hz_m[1]),
    )
    return NormalMap2D(
        width=base.width,
        height=base.height,
        normals=tuple(out),
        physical_extent_m=base.physical_extent_m,
        frequency_band_hz_m=band,
    )


def _gaussian_kernel_1d(sigma: float) -> list[float]:
    if sigma <= 0.15:
        return [1.0]
    radius = max(1, min(16, int(math.ceil(2.5 * sigma))))
    raw = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-radius, radius + 1)]
    total = sum(raw)
    return [v / total for v in raw]


def _convolve_separable_2d(
    values: Sequence[float],
    w: int,
    h: int,
    kx: Sequence[float],
    ky: Sequence[float],
) -> list[float]:
    rx = len(kx) // 2
    ry = len(ky) // 2
    # Horizontal pass
    tmp = [0.0] * (w * h)
    for y in range(h):
        row_off = y * w
        for x in range(w):
            acc = 0.0
            for i, weight in enumerate(kx):
                sx = max(0, min(w - 1, x + i - rx))
                acc += values[row_off + sx] * weight
            tmp[row_off + x] = acc
    # Vertical pass
    out = [0.0] * (w * h)
    for y in range(h):
        row_off = y * w
        for x in range(w):
            acc = 0.0
            for j, weight in enumerate(ky):
                sy = max(0, min(h - 1, y + j - ry))
                acc += tmp[sy * w + x] * weight
            out[row_off + x] = acc
    return out


def _bilinear_sample(values: Sequence[float], w: int, h: int, u: float, v: float) -> float:
    fx = max(0.0, min(float(w - 1), u * w - 0.5))
    fy = max(0.0, min(float(h - 1), v * h - 0.5))
    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    tx = fx - x0
    ty = fy - y0
    v00 = values[y0 * w + x0]
    v10 = values[y0 * w + x1]
    v01 = values[y1 * w + x0]
    v11 = values[y1 * w + x1]
    return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty


def resample_scalar_map(src: ScalarMap, target_width: int, target_height: int) -> ScalarMap:
    """Anti-aliased resampling preserving ``physical_extent_m`` exactly (Gaussian low-pass before downsampling)."""
    if isinstance(target_width, bool) or not isinstance(target_width, int) or not 1 <= target_width <= MAX_MAP_SIDE:
        raise MicroDetailError(f"target_width must be int in [1, {MAX_MAP_SIDE}]")
    if isinstance(target_height, bool) or not isinstance(target_height, int) or not 1 <= target_height <= MAX_MAP_SIDE:
        raise MicroDetailError(f"target_height must be int in [1, {MAX_MAP_SIDE}]")
    if target_width == src.width and target_height == src.height:
        return src

    scale_x = src.width / float(target_width)
    scale_y = src.height / float(target_height)
    # Apply physical Nyquist low-pass Gaussian filter whenever downsampling!
    sigma_x = 0.55 * scale_x if scale_x > 1.0 else 0.0
    sigma_y = 0.55 * scale_y if scale_y > 1.0 else 0.0
    filtered = (
        _convolve_separable_2d(
            src.values, src.width, src.height, _gaussian_kernel_1d(sigma_x), _gaussian_kernel_1d(sigma_y),
        )
        if (sigma_x > 0.0 or sigma_y > 0.0)
        else list(src.values)
    )

    out: list[float] = []
    for ty in range(target_height):
        v = (ty + 0.5) / target_height
        for tx in range(target_width):
            u = (tx + 0.5) / target_width
            out.append(_bilinear_sample(filtered, src.width, src.height, u, v))

    new_nyq = 0.5 / max(src.physical_extent_m[0] / target_width, src.physical_extent_m[1] / target_height)
    new_band = (
        min(src.frequency_band_hz_m[0], new_nyq),
        min(src.frequency_band_hz_m[1], new_nyq) if src.frequency_band_hz_m[1] > 0 else new_nyq,
    )
    return ScalarMap(
        width=target_width,
        height=target_height,
        values=tuple(out),
        physical_extent_m=src.physical_extent_m,
        units=src.units,
        frequency_band_hz_m=new_band,
    )


def resample_normal_map(src: NormalMap2D, target_width: int, target_height: int) -> NormalMap2D:
    """Anti-aliased normal map resampling preserving ``physical_extent_m`` and computing Toksvig roughness delta."""
    if target_width == src.width and target_height == src.height:
        return src
    nx_map = ScalarMap(src.width, src.height, tuple(n[0] for n in src.normals), src.physical_extent_m, "normal_x")
    ny_map = ScalarMap(src.width, src.height, tuple(n[1] for n in src.normals), src.physical_extent_m, "normal_y")
    nz_map = ScalarMap(src.width, src.height, tuple(n[2] for n in src.normals), src.physical_extent_m, "normal_z")
    rx = resample_scalar_map(nx_map, target_width, target_height)
    ry = resample_scalar_map(ny_map, target_width, target_height)
    rz = resample_scalar_map(nz_map, target_width, target_height)

    normals: list[Vec3] = []
    toksvig: list[float] = []
    for x, y, z in zip(rx.values, ry.values, rz.values, strict=True):
        raw_len = math.sqrt(x * x + y * y + z * z)
        # Toksvig variance: shortened averaged normal indicates sub-pixel micro-slope energy -> extra roughness!
        toksvig.append(_clamp01(1.0 - min(1.0, raw_len)))
        normals.append(_unit((x, y, max(1e-4, z))))

    return NormalMap2D(
        width=target_width,
        height=target_height,
        normals=tuple(normals),
        physical_extent_m=src.physical_extent_m,
        frequency_band_hz_m=rx.frequency_band_hz_m,
        toksvig_roughness_delta=tuple(toksvig),
    )


def measure_aliasing_ratio(resampled: ScalarMap, naive_subsampled: ScalarMap) -> dict[str, float]:
    """Compare filtered resampling vs naive point subsampling: variance and high-frequency energy ratio."""
    def _stats(vals: Sequence[float], w: int, h: int) -> tuple[float, float]:
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        # Local Laplacian / difference energy highlights moiré oscillation / aliasing spikes.
        diff_e = 0.0
        cnt = 0
        for y in range(h):
            for x in range(w - 1):
                d = vals[y * w + x + 1] - vals[y * w + x]
                diff_e += d * d
                cnt += 1
        for y in range(h - 1):
            for x in range(w):
                d = vals[(y + 1) * w + x] - vals[y * w + x]
                diff_e += d * d
                cnt += 1
        return var, diff_e / max(1, cnt)

    f_var, f_hf = _stats(resampled.values, resampled.width, resampled.height)
    n_var, n_hf = _stats(naive_subsampled.values, naive_subsampled.width, naive_subsampled.height)
    return {
        "filtered_variance": f_var,
        "naive_variance": n_var,
        "filtered_hf_energy": f_hf,
        "naive_hf_energy": n_hf,
        "aliasing_reduction_ratio": (f_var / n_var) if n_var > 1e-12 else 0.0,
    }


def _sample_mesh_surface_height_at_uv(
    mesh: MeshSurface,
    u: float,
    v: float,
    tri_uvs: Sequence[tuple[Vec2, Vec2, Vec2]],
    tri_uv_aabbs: Sequence[tuple[float, float, float, float]],
    base_positions: Sequence[Vec3] | None = None,
    base_normals: Sequence[Vec3] | None = None,
) -> tuple[Vec3, Vec3] | None:
    """Interpolate 3D position and face normal on ``mesh`` at UV ``(u, v)``."""
    verts = mesh.vertices
    for fi, (u0, u1, u2) in enumerate(tri_uvs):
        min_u, max_u, min_v, max_v = tri_uv_aabbs[fi]
        if u < min_u - 1e-6 or u > max_u + 1e-6 or v < min_v - 1e-6 or v > max_v + 1e-6:
            continue
        v0x, v0y = u1[0] - u0[0], u1[1] - u0[1]
        v1x, v1y = u2[0] - u0[0], u2[1] - u0[1]
        v2x, v2y = u - u0[0], v - u0[1]
        denom = v0x * v1y - v1x * v0y
        if abs(denom) < 1e-12:
            continue
        inv_d = 1.0 / denom
        b1 = (v2x * v1y - v1x * v2y) * inv_d
        b2 = (v0x * v2y - v2x * v0y) * inv_d
        b0 = 1.0 - b1 - b2
        if b0 >= -1e-5 and b1 >= -1e-5 and b2 >= -1e-5:
            a, b, c = mesh.faces[fi]
            pts = base_positions if base_positions is not None else verts
            pa, pb, pc = pts[a], pts[b], pts[c]
            pos = (
                pa[0] * b0 + pb[0] * b1 + pc[0] * b2,
                pa[1] * b0 + pb[1] * b1 + pc[1] * b2,
                pa[2] * b0 + pb[2] * b1 + pc[2] * b2,
            )
            if base_normals is not None:
                na, nb, nc = base_normals[a], base_normals[b], base_normals[c]
                nrm = _unit((
                    na[0] * b0 + nb[0] * b1 + nc[0] * b2,
                    na[1] * b0 + nb[1] * b1 + nc[1] * b2,
                    na[2] * b0 + nb[2] * b1 + nc[2] * b2,
                ))
            else:
                nrm = _unit(_cross(_sub(pb, pa), _sub(pc, pa)))
            return pos, nrm
    return None


def bake_surface_difference_normal_map(
    high_source: MeshSurface,
    render_target: MeshSurface,
    *,
    width: int = 128,
    height: int = 128,
    physical_extent_m: tuple[float, float] = (1.0, 1.0),
    frequency_band_hz_m: tuple[float, float] = (0.0, 0.0),
) -> tuple[ScalarMap, NormalMap2D]:
    """Bake signed physical surface difference (``high_source - render_target``) onto ``render_target`` UVs.

    Used for the simplified ``render_target`` version so displaced relief is
    baked cleanly into its normal map without double-applying on ``high_source``.
    """
    if high_source.uvs is None or render_target.uvs is None:
        raise MicroDetailError("surface difference bake requires UVs on both high_source and render_target")

    def _tri_uv_tables(m: MeshSurface) -> tuple[list[tuple[Vec2, Vec2, Vec2]], list[tuple[float, float, float, float]]]:
        assert m.uvs is not None
        is_vert = len(m.uvs) == len(m.vertices)
        tuvs: list[tuple[Vec2, Vec2, Vec2]] = []
        taabbs: list[tuple[float, float, float, float]] = []
        for fi, (a, b, c) in enumerate(m.faces):
            if is_vert:
                u0, u1, u2 = m.uvs[a], m.uvs[b], m.uvs[c]
            else:
                u0, u1, u2 = m.uvs[3 * fi], m.uvs[3 * fi + 1], m.uvs[3 * fi + 2]
            tuvs.append((u0, u1, u2))
            taabbs.append((
                min(u0[0], u1[0], u2[0]),
                max(u0[0], u1[0], u2[0]),
                min(u0[1], u1[1], u2[1]),
                max(u0[1], u1[1], u2[1]),
            ))
        return tuvs, taabbs

    hi_uvs, hi_aabbs = _tri_uv_tables(high_source)
    lo_uvs, lo_aabbs = _tri_uv_tables(render_target)
    lo_vnorms = render_target.vertex_normals()

    heights: list[float] = []
    for y in range(height):
        v = (y + 0.5) / height
        for x in range(width):
            u = (x + 0.5) / width
            lo_hit = _sample_mesh_surface_height_at_uv(render_target, u, v, lo_uvs, lo_aabbs, base_normals=lo_vnorms)
            hi_hit = _sample_mesh_surface_height_at_uv(high_source, u, v, hi_uvs, hi_aabbs)
            if lo_hit is None or hi_hit is None:
                heights.append(0.0)
            else:
                lo_pos, lo_n = lo_hit
                hi_pos, _ = hi_hit
                heights.append(_dot(_sub(hi_pos, lo_pos), lo_n))

    diff_height = ScalarMap(
        width=width,
        height=height,
        values=tuple(heights),
        physical_extent_m=physical_extent_m,
        units="meters",
        frequency_band_hz_m=frequency_band_hz_m,
    )
    return diff_height, height_to_normal_map(diff_height)


@dataclass(frozen=True, slots=True)
class MicroDetailPackage:
    """Separate persisted ``high_source`` and ``render_target`` versions with frequency map and mask digest."""

    part_id: str
    high_source: MeshSurface
    render_target: MeshSurface
    ledger: MicroDetailLedger
    frequency_map: FrequencyBandMap
    mask_digest: str
    high_source_normal_map: NormalMap2D | None = None
    render_target_normal_map: NormalMap2D | None = None
    version: int = MICRODETAIL_VERSION

    def to_manifest(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "part_id": self.part_id,
            "high_source_digest": self.high_source.topology_digest(),
            "render_target_digest": self.render_target.topology_digest(),
            "high_source_faces": len(self.high_source.faces),
            "render_target_faces": len(self.render_target.faces),
            "mask_digest": self.mask_digest,
            "frequency_map": self.frequency_map.to_dict(),
            "ledger": self.ledger.to_dict(),
            "maps": {
                "high_source_normal": "high_source_normal.png" if self.high_source_normal_map else None,
                "render_target_normal": "render_target_normal.png" if self.render_target_normal_map else None,
                "physical_extent_m": (
                    list(self.render_target_normal_map.physical_extent_m)
                    if self.render_target_normal_map
                    else (
                        list(self.high_source_normal_map.physical_extent_m)
                        if self.high_source_normal_map
                        else None
                    )
                ),
            },
        }

    def save(self, directory: Path) -> Path:
        """Persist separate ``high_source.json``, ``render_target.json``, maps and ``microdetail_manifest.json``."""
        self.frequency_map.validate_no_double_application()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "high_source.json").write_text(
            json.dumps(self.high_source.to_dict(), indent=2, sort_keys=True), encoding="utf-8",
        )
        (directory / "render_target.json").write_text(
            json.dumps(self.render_target.to_dict(), indent=2, sort_keys=True), encoding="utf-8",
        )
        if self.high_source_normal_map is not None:
            self.high_source_normal_map.save_png(directory / "high_source_normal.png")
        if self.render_target_normal_map is not None:
            self.render_target_normal_map.save_png(directory / "render_target_normal.png")
        manifest_path = directory / "microdetail_manifest.json"
        manifest_path.write_text(json.dumps(self.to_manifest(), indent=2, sort_keys=True), encoding="utf-8")
        return manifest_path

    @classmethod
    def load(cls, directory: Path) -> MicroDetailPackage:
        """Load and validate a persisted MicroDetailPackage, verifying topology digests and frequency bands."""
        manifest_path = directory / "microdetail_manifest.json"
        if not manifest_path.is_file():
            raise MicroDetailError(f"missing microdetail manifest: {manifest_path}")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        high = MeshSurface.from_dict(json.loads((directory / "high_source.json").read_text(encoding="utf-8")))
        target = MeshSurface.from_dict(json.loads((directory / "render_target.json").read_text(encoding="utf-8")))
        if high.topology_digest() != data["high_source_digest"]:
            raise MicroDetailError("high_source.json topology digest mismatch")
        if target.topology_digest() != data["render_target_digest"]:
            raise MicroDetailError("render_target.json topology digest mismatch")
        fmap = FrequencyBandMap.from_dict(data["frequency_map"])
        fmap.validate_no_double_application()
        ledger = MicroDetailLedger.from_dict(data["ledger"])

        def _load_nrm(fname: str | None) -> NormalMap2D | None:
            if not fname:
                return None
            p = directory / fname
            if not p.is_file():
                raise MicroDetailError(f"missing bundled normal map: {p}")
            w, h, px = load_png_rgb(p)
            ext = data["maps"].get("physical_extent_m") or [1.0, 1.0]
            nrms = tuple(
                _unit(((r / 255.0) * 2.0 - 1.0, (g / 255.0) * 2.0 - 1.0, (b / 255.0) * 2.0 - 1.0))
                for r, g, b in px
            )
            return NormalMap2D(width=w, height=h, normals=nrms, physical_extent_m=(float(ext[0]), float(ext[1])))

        return cls(
            version=int(data.get("version", MICRODETAIL_VERSION)),
            part_id=str(data["part_id"]),
            high_source=high,
            render_target=target,
            ledger=ledger,
            frequency_map=fmap,
            mask_digest=str(data["mask_digest"]),
            high_source_normal_map=_load_nrm(data["maps"].get("high_source_normal")),
            render_target_normal_map=_load_nrm(data["maps"].get("render_target_normal")),
        )


# --------------------------------------------------------------------------- 7. Grazing-Light Close-up & Observability


@dataclass(frozen=True, slots=True)
class CameraSpec:
    """Pinhole camera pose and intrinsics used for observability & close-up grazing-light proofs."""

    location: Vec3
    target: Vec3
    up: Vec3 = (0.0, 0.0, 1.0)
    focal_length_mm: float = 50.0
    sensor_width_mm: float = 36.0
    resolution_x: int = 512
    resolution_y: int = 512

    def __post_init__(self) -> None:
        loc = _check_vec3(self.location, "camera.location")
        tgt = _check_vec3(self.target, "camera.target")
        if _norm(_sub(tgt, loc)) <= 1e-6:
            raise MicroDetailError("camera.location and camera.target must be distinct")
        object.__setattr__(self, "location", loc)
        object.__setattr__(self, "target", tgt)
        object.__setattr__(self, "up", _unit(_check_vec3(self.up, "camera.up")))
        object.__setattr__(
            self,
            "focal_length_mm",
            _check_num(self.focal_length_mm, "camera.focal_length_mm", minimum=1.0, maximum=5000.0),
        )
        object.__setattr__(
            self,
            "sensor_width_mm",
            _check_num(self.sensor_width_mm, "camera.sensor_width_mm", minimum=1.0, maximum=200.0),
        )

    def basis(self) -> tuple[Vec3, Vec3, Vec3]:
        """Return camera orthonormal basis ``(right, cam_up, forward)``."""
        forward = _unit(_sub(self.target, self.location))
        ref_up = self.up if abs(_dot(forward, self.up)) < 0.99 else (0.0, 1.0, 0.0)
        right = _unit(_cross(forward, ref_up))
        cam_up = _unit(_cross(right, forward))
        return right, cam_up, forward

    def blender_rotation_deg(self) -> tuple[float, float, float]:
        """Convert look-at pose to Blender XYZ Euler angles in degrees (camera looks down -Z, +Y up)."""
        right, cam_up, forward = self.basis()
        # Columns of rotation matrix R are (right, cam_up, -forward).
        m00 = right[0]
        m10, m11, m12 = right[1], cam_up[1], -forward[1]
        m20, m21, m22 = right[2], cam_up[2], -forward[2]
        sy = math.sqrt(m00 * m00 + m10 * m10)
        if sy > 1e-6:
            rx = math.atan2(m21, m22)
            ry = math.atan2(-m20, sy)
            rz = math.atan2(m10, m00)
        else:
            rx = math.atan2(-m12, m11)
            ry = math.atan2(-m20, sy)
            rz = 0.0
        return (math.degrees(rx), math.degrees(ry), math.degrees(rz))

    def project_point(self, point: Vec3) -> tuple[float, float, float] | None:
        """Project a 3D point into pixel coordinates ``(px, py, depth_m)``; returns None if behind camera."""
        right, cam_up, forward = self.basis()
        rel = _sub(point, self.location)
        depth = _dot(rel, forward)
        if depth <= 1e-6:
            return None
        fx = (self.focal_length_mm / self.sensor_width_mm) * self.resolution_x
        x_cam = _dot(rel, right)
        y_cam = _dot(rel, cam_up)
        px = 0.5 * self.resolution_x + (x_cam / depth) * fx
        py = 0.5 * self.resolution_y - (y_cam / depth) * fx
        return (px, py, depth)


@dataclass(frozen=True, slots=True)
class GrazingRig:
    """Close-up camera + raking/grazing directional light parameters for micro-relief visual proof."""

    camera: CameraSpec
    surface_point: Vec3
    surface_normal: Vec3
    light_direction: Vec3
    grazing_elevation_deg: float
    azimuth_deg: float
    key_energy: float = 6.0
    fill_energy: float = 0.15

    def to_daemon_lighting_params(self) -> dict[str, Any]:
        return {
            "rig": "GRAZING",
            "params": {
                "surface_point": list(self.surface_point),
                "surface_normal": list(self.surface_normal),
                "elevation_deg": self.grazing_elevation_deg,
                "azimuth_deg": self.azimuth_deg,
                "key_energy": self.key_energy,
                "fill_energy": self.fill_energy,
            },
        }

    def to_daemon_camera_params(self) -> dict[str, Any]:
        return {
            "type": "PERSP",
            "params": {
                "location": list(self.camera.location),
                "rotation": list(self.camera.blender_rotation_deg()),
                "focal_length": self.camera.focal_length_mm,
            },
        }


@dataclass(frozen=True, slots=True)
class DetailObservability:
    """Optical and geometric visibility check proving whether a camera can resolve a DetailEntry."""

    observable: bool
    in_frustum: bool
    facing_camera: bool
    occluded: bool
    distance_m: float
    projected_width_px: float
    projected_amplitude_px: float
    grazing_angle_deg: float | None
    projected_center_px: tuple[float, float] | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "observable": self.observable,
            "in_frustum": self.in_frustum,
            "facing_camera": self.facing_camera,
            "occluded": self.occluded,
            "distance_m": round(self.distance_m, 5),
            "projected_width_px": round(self.projected_width_px, 3),
            "projected_amplitude_px": round(self.projected_amplitude_px, 3),
            "grazing_angle_deg": round(self.grazing_angle_deg, 2) if self.grazing_angle_deg is not None else None,
            "projected_center_px": (
                [round(self.projected_center_px[0], 2), round(self.projected_center_px[1], 2)]
                if self.projected_center_px is not None
                else None
            ),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class GrazingProofReport:
    """Comparison of close-up grazing-light ON vs OFF renders separating invisible camera from absent effect."""

    detail_id: str
    status: ProofStatus
    observability: DetailObservability
    roi_pixels: int
    roi_mean_abs_diff: float
    roi_p95_abs_diff: float
    roi_changed_fraction: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "detail_id": self.detail_id,
            "status": self.status,
            "observability": self.observability.to_dict(),
            "roi_pixels": self.roi_pixels,
            "roi_mean_abs_diff": round(self.roi_mean_abs_diff, 5),
            "roi_p95_abs_diff": round(self.roi_p95_abs_diff, 5),
            "roi_changed_fraction": round(self.roi_changed_fraction, 5),
            "reason": self.reason,
        }


def plan_grazing_closeup_rig(
    surface_point: Vec3,
    surface_normal: Vec3,
    characteristic_size_m: float,
    *,
    target_feature_px: float = 8.0,
    resolution_x: int = 384,
    resolution_y: int = 384,
    focal_length_mm: float = 50.0,
    sensor_width_mm: float = 36.0,
    grazing_elevation_deg: float = 14.0,
    azimuth_deg: float = 0.0,
    camera_tilt_deg: float = 12.0,
    min_distance_m: float = 0.03,
    max_distance_m: float = 1.5,
) -> GrazingRig:
    """Compute a close-up camera and grazing directional light where the feature resolves to ``target_feature_px``."""
    n = _unit(_check_vec3(surface_normal, "surface_normal"))
    pt = _check_vec3(surface_point, "surface_point")
    size = _check_num(characteristic_size_m, "characteristic_size_m", minimum=1e-5, maximum=5.0)
    elev = _check_num(grazing_elevation_deg, "grazing_elevation_deg", minimum=3.0, maximum=45.0)
    t1, t2 = _tangent_basis(n)

    # Distance needed so feature width spans target_feature_px pixels.
    raw_dist = (size * focal_length_mm * resolution_x) / (sensor_width_mm * max(2.0, target_feature_px))
    dist = max(min_distance_m, min(max_distance_m, raw_dist))

    az_rad = math.radians(azimuth_deg)
    light_tangent = _unit(_add(_mul(t1, math.cos(az_rad)), _mul(t2, math.sin(az_rad))))
    el_rad = math.radians(elev)
    # Direction FROM surface point TOWARD light source (at grazing elevation above tangent plane).
    light_dir = _unit(_add(_mul(light_tangent, math.cos(el_rad)), _mul(n, math.sin(el_rad))))

    # Tilt camera slightly off-normal opposite the light azimuth so highlights & micro-shadows read clearly.
    tilt_rad = math.radians(camera_tilt_deg)
    cam_dir = _unit(_add(_mul(n, math.cos(tilt_rad)), _mul(light_tangent, -math.sin(tilt_rad))))
    cam_loc = _add(pt, _mul(cam_dir, dist))
    cam_up = t2 if abs(_dot(cam_dir, (0.0, 0.0, 1.0))) > 0.95 else (0.0, 0.0, 1.0)
    cam = CameraSpec(
        location=cam_loc,
        target=pt,
        up=cam_up,
        focal_length_mm=focal_length_mm,
        sensor_width_mm=sensor_width_mm,
        resolution_x=resolution_x,
        resolution_y=resolution_y,
    )
    return GrazingRig(
        camera=cam,
        surface_point=pt,
        surface_normal=n,
        light_direction=light_dir,
        grazing_elevation_deg=elev,
        azimuth_deg=azimuth_deg,
    )


def analyze_detail_observability(
    entry: DetailEntry,
    camera: CameraSpec,
    *,
    surface_point: Vec3,
    surface_normal: Vec3,
    occluder: MeshSurface | None = None,
    light_direction: Vec3 | None = None,
    min_width_px: float = MIN_OBSERVABLE_WIDTH_PX,
) -> DetailObservability:
    """Determine whether ``camera`` can actually observe ``entry`` on ``surface_point``."""
    pt = _check_vec3(surface_point, "surface_point")
    n = _unit(_check_vec3(surface_normal, "surface_normal"))
    to_cam = _sub(camera.location, pt)
    dist = _norm(to_cam)
    view_dir = _unit(to_cam)
    facing = _dot(n, view_dir) > 0.05

    proj = camera.project_point(pt)
    in_frustum = False
    center_px: tuple[float, float] | None = None
    if proj is not None:
        px, py, _depth = proj
        center_px = (px, py)
        in_frustum = (0.0 <= px < camera.resolution_x) and (0.0 <= py < camera.resolution_y)

    # Optional ray-occlusion test from camera toward surface_point (offset slightly along +n).
    occluded = False
    if occluder is not None and dist > 1e-5:
        ray_dir = _unit(_sub(pt, camera.location))
        target_t = dist - 1e-4
        for a, b, c in occluder.faces:
            t = _ray_triangle_intersect(
                camera.location, ray_dir, occluder.vertices[a], occluder.vertices[b], occluder.vertices[c], t_min=1e-5,
            )
            if t is not None and t < target_t:
                occluded = True
                break

    ppm = pixels_per_meter(
        max(dist, 1e-4),
        focal_length_mm=camera.focal_length_mm,
        sensor_width_mm=camera.sensor_width_mm,
        render_width_px=camera.resolution_x,
    )
    # Perspective foreshortening reduces visible width by max(0, dot(n, view_dir)).
    foreshorten = max(0.0, _dot(n, view_dir))
    proj_w = entry.characteristic_size_m * ppm * foreshorten
    proj_a = entry.amplitude_m * ppm

    grazing_deg: float | None = None
    if light_direction is not None:
        ldir = _unit(_check_vec3(light_direction, "light_direction"))
        sin_e = max(-1.0, min(1.0, _dot(n, ldir)))
        grazing_deg = math.degrees(math.asin(sin_e))

    reasons: list[str] = []
    if not facing:
        reasons.append("surface is back-facing relative to camera")
    if not in_frustum:
        reasons.append("surface point projects outside camera frustum")
    if occluded:
        reasons.append("line of sight from camera to surface point is occluded")
    if proj_w < min_width_px:
        reasons.append(f"projected feature width {proj_w:.2f}px is below {min_width_px:.2f}px resolvability threshold")
    if grazing_deg is not None and grazing_deg <= 0.0:
        reasons.append("surface point is unlit (light below horizon)")

    observable = not reasons
    return DetailObservability(
        observable=observable,
        in_frustum=in_frustum,
        facing_camera=facing,
        occluded=occluded,
        distance_m=dist,
        projected_width_px=proj_w,
        projected_amplitude_px=proj_a,
        grazing_angle_deg=grazing_deg,
        projected_center_px=center_px,
        reasons=tuple(reasons),
    )


def compare_on_off_renders(
    entry: DetailEntry,
    camera: CameraSpec,
    *,
    surface_point: Vec3,
    surface_normal: Vec3,
    image_off: Path | tuple[int, int, Sequence[tuple[int, int, int]]],
    image_on: Path | tuple[int, int, Sequence[tuple[int, int, int]]],
    occluder: MeshSurface | None = None,
    light_direction: Vec3 | None = None,
    roi_radius_m: float | None = None,
    p95_diff_threshold: float = 0.018,
    pixel_diff_threshold: float = 0.015,
) -> GrazingProofReport:
    """Compare ON vs OFF close-up grazing-light renders and distinguish ``camera_cannot_see`` vs ``no_effect``."""
    obs = analyze_detail_observability(
        entry,
        camera,
        surface_point=surface_point,
        surface_normal=surface_normal,
        occluder=occluder,
        light_direction=light_direction,
    )

    px_off: Sequence[tuple[int, int, int]]
    px_on: Sequence[tuple[int, int, int]]
    if isinstance(image_off, Path):
        w_off, h_off, px_off = load_png_rgb(image_off)
    else:
        w_off, h_off, px_off = image_off
    if isinstance(image_on, Path):
        w_on, h_on, px_on = load_png_rgb(image_on)
    else:
        w_on, h_on, px_on = image_on

    if (w_off, h_off) != (w_on, h_on):
        raise MicroDetailError(f"ON/OFF render resolution mismatch: {(w_off, h_off)} vs {(w_on, h_on)}")

    # If the camera cannot see or resolve the feature, report camera_cannot_see (NEVER misdiagnose as no_effect!).
    if not obs.observable:
        return GrazingProofReport(
            detail_id=entry.id,
            status="camera_cannot_see",
            observability=obs,
            roi_pixels=0,
            roi_mean_abs_diff=0.0,
            roi_p95_abs_diff=0.0,
            roi_changed_fraction=0.0,
            reason="; ".join(obs.reasons),
        )

    assert obs.projected_center_px is not None
    cx, cy = obs.projected_center_px
    # Scale projected center if image resolution differs slightly from camera spec.
    sx = w_on / float(camera.resolution_x)
    sy = h_on / float(camera.resolution_y)
    cx_i = cx * sx
    cy_i = cy * sy

    ppm = pixels_per_meter(
        max(obs.distance_m, 1e-4),
        focal_length_mm=camera.focal_length_mm,
        sensor_width_mm=camera.sensor_width_mm,
        render_width_px=w_on,
    )
    roi_r_m = roi_radius_m if roi_radius_m is not None else max(entry.characteristic_size_m * 4.0, 0.015)
    roi_r_px = max(8, min(min(w_on, h_on) // 2, int(round(roi_r_m * ppm))))

    x0 = max(0, int(cx_i - roi_r_px))
    x1 = min(w_on, int(cx_i + roi_r_px))
    y0 = max(0, int(cy_i - roi_r_px))
    y1 = min(h_on, int(cy_i + roi_r_px))

    diffs: list[float] = []
    changed = 0
    inv_765 = 1.0 / (3.0 * 255.0)
    for y in range(y0, y1):
        row = y * w_on
        for x in range(x0, x1):
            r0, g0, b0 = px_off[row + x]
            r1, g1, b1 = px_on[row + x]
            d = (abs(r1 - r0) + abs(g1 - g0) + abs(b1 - b0)) * inv_765
            diffs.append(d)
            if d >= pixel_diff_threshold:
                changed += 1

    if not diffs:
        return GrazingProofReport(
            detail_id=entry.id,
            status="camera_cannot_see",
            observability=obs,
            roi_pixels=0,
            roi_mean_abs_diff=0.0,
            roi_p95_abs_diff=0.0,
            roi_changed_fraction=0.0,
            reason="projected ROI has zero pixels inside image bounds",
        )

    diffs.sort()
    mean_d = sum(diffs) / len(diffs)
    p95_d = diffs[min(len(diffs) - 1, int(0.95 * len(diffs)))]
    frac = changed / len(diffs)

    if p95_d >= p95_diff_threshold and frac > 0.005:
        return GrazingProofReport(
            detail_id=entry.id,
            status="effect_verified",
            observability=obs,
            roi_pixels=len(diffs),
            roi_mean_abs_diff=mean_d,
            roi_p95_abs_diff=p95_d,
            roi_changed_fraction=frac,
            reason=(
                f"grazing-light ON/OFF verified: p95 diff {p95_d:.4f}, "
                f"mean {mean_d:.4f}, {frac * 100:.1f}% ROI pixels changed"
            ),
        )

    return GrazingProofReport(
        detail_id=entry.id,
        status="no_effect",
        observability=obs,
        roi_pixels=len(diffs),
        roi_mean_abs_diff=mean_d,
        roi_p95_abs_diff=p95_d,
        roi_changed_fraction=frac,
        reason=(
            f"camera clearly resolves feature ({obs.projected_width_px:.2f}px) under grazing light, "
            f"but ON/OFF ROI diff is negligible (p95={p95_d:.4f} < {p95_diff_threshold:.4f})"
        ),
    )

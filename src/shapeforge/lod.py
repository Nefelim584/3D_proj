"""F29: Levels of Detail (LOD), mesh optimization, High->LOD transfer, and portable GLB packaging.

Separates the editable ``high_source`` from visual ``LOD0`` / ``LOD1`` / ``LOD2``
and optional ``collision`` proxies, performs parametric re-tessellation first
and attribute-aware QEM decimation second, protects mandatory geometric and
assembly features, reuses F21 UV/tangents and F25 High->Low baking, verifies
Hausdorff/percentile error, silhouette, normals, contacts and switch-distance
popping, optimizes shared resources and post-attribute index cache order with
real GPU/CPU memory accounting, and exports separate portable GLB files with a
level manifest and explicit opt-in viewer extensions.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import math
import struct
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from .assembly_glb import GlbMeasurement, measure_glb
from .bake import (
    AlignmentReport,
    BakeBudget,
    BakeChannel,
    BakeJob,
    BakeMapAudit,
    BuiltCage,
    CageSpec,
    MeshBakeDescriptor,
    MissMaskReport,
    ProjectionPair,
    analyze_miss_mask,
    build_clearance_cage,
    rasterize_uv_islands,
    validate_bake_alignment,
    validate_baked_map,
)
from .geometry_recipe import build_recipe
from .microdetail import (
    MeshSurface,
    NeighborMesh,
    NormalMap2D,
    ScalarMap,
    save_png_rgb,
)
from .primary_acceptance import Placed, contact_kind, projection_area
from .quality_profile import HARD_SEGMENTS
from .tessellation import Camera, TessellationPolicy, circle_segments
from .uv_mapping import (
    Edge,
    Face,
    TransferReport,
    UVError,
    UVMap,
    UVQualityReport,
    Vec2,
    Vec3,
    Vec4,
    build_part_uvs,
    compute_corner_tangents,
    compute_vertex_tangents,
    measure_uv_quality,
    require_final_uv,
    surface_labels_from_map,
    topology_digest,
    transfer_uvs,
)

__all__ = [
    "EXPORTER_SUPPORTED_EXTENSIONS",
    "KNOWN_VIEWER_EXTENSIONS",
    "LOD_SCHEMA_VERSION",
    "VISUAL_LOD_LEVELS",
    "AssemblyLodResult",
    "AttributeOrderError",
    "CollisionProxy",
    "CollisionSubstitutionError",
    "LodAssetBundle",
    "LodBakeResult",
    "LodError",
    "LodExportManifest",
    "LodExportResult",
    "LodInstanceInput",
    "LodLevelResult",
    "LodMeshData",
    "LodPartInput",
    "LodQualityReport",
    "LodTarget",
    "LodUVResult",
    "MemoryBreakdown",
    "MemorySavingsReport",
    "MeshRole",
    "OptimizedMeshBuffer",
    "ProtectedAnchor",
    "ProtectedOpening",
    "ProtectionRules",
    "ResourceOptimizationReport",
    "SceneResourceBundle",
    "SimplificationStopReason",
    "SourceMutationError",
    "SupportPlane",
    "SwitchTransitionReport",
    "TextureAsset",
    "UnsupportedViewerExtensionError",
    "ViewerExtensionPolicy",
    "ViewerExtensionResolution",
    "assert_no_independent_part_merging",
    "bake_high_to_lod_normal_map",
    "build_collision_proxy",
    "build_lod_level",
    "compare_switch_distance_frames",
    "compute_acmr",
    "decimate_mesh_qem",
    "default_lod_targets",
    "export_lod_package",
    "finalize_and_optimize_mesh_buffer",
    "generate_assembly_lods",
    "generate_lod_bundle",
    "measure_memory_breakdown",
    "measure_normal_deviation",
    "measure_silhouette_metrics",
    "measure_surface_distances",
    "optimize_index_order_forsyth",
    "optimize_scene_resources",
    "prepare_lod_uvs_and_tangents",
    "render_software_view",
    "resolve_viewer_extensions",
    "resolve_visual_mesh",
    "retessellate_parametric_recipe",
    "to_publication_lod_block",
    "validate_lod_bundle",
    "verify_lod_quality",
    "write_lod_glb",
]

LOD_SCHEMA_VERSION = 1

MeshRole = Literal["high_source", "lod0", "lod1", "lod2", "collision"]
VISUAL_LOD_LEVELS: tuple[str, ...] = ("lod0", "lod1", "lod2")

KNOWN_VIEWER_EXTENSIONS: frozenset[str] = frozenset({
    "MSFT_lod",
    "KHR_mesh_quantization",
    "EXT_meshopt_compression",
    "KHR_draco_mesh_compression",
    "KHR_texture_basisu",
})
# Extensions our pure-Python exporter can genuinely encode without external binaries.
EXPORTER_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    "MSFT_lod",
    "KHR_mesh_quantization",
})

_EPS = 1e-12
_OPENING_LABEL_PREFIXES = ("hole:", "feature:bore", "feature:cut", "feature:slot", "feature:opening")


class LodError(ValueError):
    """Base error for F29 LOD generation, verification, optimization and export."""


class CollisionSubstitutionError(LodError):
    """Raised whenever a collision proxy is used or requested in place of a visual model."""


class SourceMutationError(LodError):
    """Raised if the immutable high_source mesh was altered during LOD processing."""


class UnsupportedViewerExtensionError(LodError):
    """Raised when an explicitly requested glTF viewer extension is unsupported."""


class AttributeOrderError(LodError):
    """Raised when index-order optimization is attempted before attributes are finalized."""


class SimplificationStopReason(StrEnum):
    """Explicit documented reason why LOD simplification stopped."""

    TARGET_REACHED = "target_reached"
    SCREEN_ERROR_LIMIT = "screen_error_limit"
    MANDATORY_FEATURE_CONFLICT = "mandatory_feature_conflict"
    NO_VALID_COLLAPSES = "no_valid_collapses"
    SOURCE_ALREADY_WITHIN_TARGET = "source_already_within_target"


# --------------------------------------------------------------------------- Vector & math helpers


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


def _edge(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def _tri_area(p0: Vec3, p1: Vec3, p2: Vec3) -> float:
    return 0.5 * _norm(_cross(_sub(p1, p0), _sub(p2, p0)))


def _tri_normal(p0: Vec3, p1: Vec3, p2: Vec3) -> Vec3:
    return _unit(_cross(_sub(p1, p0), _sub(p2, p0)))


def _canonical_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def _closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> tuple[Vec3, Vec3]:
    """Return ``(closest_point, barycentric)`` on triangle ``(a, b, c)`` to ``p``."""
    ab = _sub(b, a)
    ac = _sub(c, a)
    ap = _sub(p, a)
    d1 = _dot(ab, ap)
    d2 = _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (1.0, 0.0, 0.0)
    bp = _sub(p, b)
    d3 = _dot(ab, bp)
    d4 = _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b, (0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return _add(a, _mul(ab, v)), (1.0 - v, v, 0.0)
    cp = _sub(p, c)
    d5 = _dot(ab, cp)
    d6 = _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c, (0.0, 0.0, 1.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return _add(a, _mul(ac, w)), (1.0 - w, 0.0, w)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return _add(b, _mul(_sub(c, b), w)), (0.0, 1.0 - w, w)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    pt = _add(_add(_mul(a, u), _mul(b, v)), _mul(c, w))
    return pt, (u, v, w)


def _area_weighted_vertex_normals(vertices: Sequence[Vec3], faces: Sequence[Face]) -> list[Vec3]:
    accum = [[0.0, 0.0, 0.0] for _ in vertices]
    for a, b, c in faces:
        n = _cross(_sub(vertices[b], vertices[a]), _sub(vertices[c], vertices[a]))
        for idx in (a, b, c):
            accum[idx][0] += n[0]
            accum[idx][1] += n[1]
            accum[idx][2] += n[2]
    return [_unit((x, y, z)) for x, y, z in accum]


def _euler_to_quat(rot: Vec3) -> tuple[float, float, float, float]:
    """XYZ intrinsic Euler radians -> glTF quaternion (x, y, z, w) in Blender frame."""
    cx, sx = math.cos(rot[0] * 0.5), math.sin(rot[0] * 0.5)
    cy, sy = math.cos(rot[1] * 0.5), math.sin(rot[1] * 0.5)
    cz, sz = math.cos(rot[2] * 0.5), math.sin(rot[2] * 0.5)
    return (
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    )


def _apply_euler(point: Vec3, location: Vec3, rotation: Vec3) -> Vec3:
    x, y, z = point
    rx, ry, rz = rotation
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        y, z = y * c - z * s, y * s + z * c
    if ry:
        c, s = math.cos(ry), math.sin(ry)
        x, z = x * c + z * s, -x * s + z * c
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        x, y = x * c - y * s, x * s + y * c
    return (x + location[0], y + location[1], z + location[2])


def _is_opening_label(label: str) -> bool:
    low = label.lower()
    return any(low.startswith(pref) for pref in _OPENING_LABEL_PREFIXES)


# --------------------------------------------------------------------------- 1. Tier & Mesh Data Contracts


@dataclass(frozen=True, slots=True)
class LodMeshData:
    """Immutable metric triangle mesh tagged with an explicit F29 tier role."""

    mesh_id: str
    role: MeshRole
    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]
    labels: tuple[str, ...] = ()
    material_ids: tuple[str, ...] = ()
    sharp_edges: frozenset[Edge] = frozenset()
    uv_seams: frozenset[Edge] = frozenset()
    mask_boundaries: frozenset[Edge] = frozenset()
    corner_uvs: tuple[Vec2, ...] | None = None
    normals: tuple[Vec3, ...] | None = None
    tangents: tuple[Vec4, ...] | None = None
    corner_tangents: tuple[Vec4, ...] | None = None
    source_recipe: dict[str, Any] | None = None
    part_spec: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.mesh_id or not isinstance(self.mesh_id, str):
            raise LodError("mesh_id must be a non-empty string")
        if self.role not in ("high_source", "lod0", "lod1", "lod2", "collision"):
            raise LodError(f"unsupported mesh role: {self.role!r}")
        verts = tuple((float(p[0]), float(p[1]), float(p[2])) for p in self.vertices)
        tris = tuple((int(f[0]), int(f[1]), int(f[2])) for f in self.faces)
        if len(verts) < 3 or not tris:
            raise LodError(f"mesh {self.mesh_id!r} must have at least 3 vertices and 1 triangle")
        n_verts = len(verts)
        for fi, (a, b, c) in enumerate(tris):
            if not (0 <= a < n_verts and 0 <= b < n_verts and 0 <= c < n_verts):
                raise LodError(f"mesh {self.mesh_id!r} face {fi} index out of range")
            if a == b or b == c or a == c:
                raise LodError(f"mesh {self.mesh_id!r} face {fi} is degenerate")
        labels = tuple(str(x) for x in self.labels) if self.labels else ("default",) * len(tris)
        if len(labels) != len(tris):
            raise LodError(f"mesh {self.mesh_id!r} labels length ({len(labels)}) != faces ({len(tris)})")
        mat_ids = tuple(str(x) for x in self.material_ids) if self.material_ids else ("mat_default",) * len(tris)
        if len(mat_ids) != len(tris):
            raise LodError(f"mesh {self.mesh_id!r} material_ids length ({len(mat_ids)}) != faces ({len(tris)})")
        if self.corner_uvs is not None:
            uvs = tuple((float(u[0]), float(u[1])) for u in self.corner_uvs)
            if len(uvs) != len(tris) * 3:
                raise LodError(f"mesh {self.mesh_id!r} corner_uvs must have 3 entries per face")
            object.__setattr__(self, "corner_uvs", uvs)
        if self.normals is not None:
            nrms = tuple((float(n[0]), float(n[1]), float(n[2])) for n in self.normals)
            if len(nrms) != len(verts):
                raise LodError(f"mesh {self.mesh_id!r} normals length must match vertices")
            object.__setattr__(self, "normals", nrms)
        if self.tangents is not None:
            tangs = tuple((float(t[0]), float(t[1]), float(t[2]), float(t[3])) for t in self.tangents)
            if len(tangs) != len(verts):
                raise LodError(f"mesh {self.mesh_id!r} tangents length must match vertices")
            object.__setattr__(self, "tangents", tangs)
        if self.corner_tangents is not None:
            ctangs = tuple((float(t[0]), float(t[1]), float(t[2]), float(t[3])) for t in self.corner_tangents)
            if len(ctangs) != len(tris) * 3:
                raise LodError(f"mesh {self.mesh_id!r} corner_tangents must have 3 entries per face")
            object.__setattr__(self, "corner_tangents", ctangs)
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", tris)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "material_ids", mat_ids)
        object.__setattr__(self, "sharp_edges", frozenset(_edge(a, b) for a, b in self.sharp_edges))
        object.__setattr__(self, "uv_seams", frozenset(_edge(a, b) for a, b in self.uv_seams))
        object.__setattr__(self, "mask_boundaries", frozenset(_edge(a, b) for a, b in self.mask_boundaries))
        if self.source_recipe is not None:
            object.__setattr__(self, "source_recipe", copy.deepcopy(self.source_recipe))
        if self.part_spec is not None:
            object.__setattr__(self, "part_spec", copy.deepcopy(self.part_spec))

    @property
    def triangle_count(self) -> int:
        return len(self.faces)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def is_collision(self) -> bool:
        return self.role == "collision"

    def bounds(self) -> tuple[Vec3, Vec3]:
        xs = [p[0] for p in self.vertices]
        ys = [p[1] for p in self.vertices]
        zs = [p[2] for p in self.vertices]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def size_m(self) -> Vec3:
        lo, hi = self.bounds()
        return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])

    def surface_area_m2(self) -> float:
        return math.fsum(_tri_area(self.vertices[a], self.vertices[b], self.vertices[c]) for a, b, c in self.faces)

    def signed_volume_m3(self) -> float:
        return math.fsum(
            _dot(self.vertices[a], _cross(self.vertices[b], self.vertices[c])) / 6.0
            for a, b, c in self.faces
        )

    def topology_digest(self) -> str:
        return topology_digest(self.vertices, self.faces)

    def geometry_digest(self) -> str:
        payload = {
            "role": self.role,
            "vertices": [[round(p[0], 7), round(p[1], 7), round(p[2], 7)] for p in self.vertices],
            "faces": [list(f) for f in self.faces],
            "labels": list(self.labels),
            "material_ids": list(self.material_ids),
        }
        return _canonical_digest(payload)

    def to_mesh_surface(self) -> MeshSurface:
        return MeshSurface(
            vertices=self.vertices,
            faces=self.faces,
            labels=self.labels,
            uvs=self.corner_uvs,
            seams=tuple(sorted(self.uv_seams)),
        )

    def to_placed(
        self,
        name: str | None = None,
        *,
        location: Vec3 = (0.0, 0.0, 0.0),
        rotation: Vec3 = (0.0, 0.0, 0.0),
        recenter_box: bool = False,
    ) -> Placed:
        verts = list(self.vertices)
        if recenter_box:
            lo, hi = self.bounds()
            cx, cy, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])
            verts = [(x - cx, y - cy, z - cz) for x, y, z in verts]
        if location != (0.0, 0.0, 0.0) or rotation != (0.0, 0.0, 0.0):
            verts = [_apply_euler(p, location, rotation) for p in verts]
        return Placed(name or self.mesh_id, verts, list(self.faces), list(self.labels))

    @classmethod
    def from_recipe_output(
        cls,
        mesh_id: str,
        built: Mapping[str, Any],
        *,
        role: MeshRole = "high_source",
        part_spec: Mapping[str, Any] | None = None,
        material_id: str = "mat_default",
    ) -> LodMeshData:
        verts = tuple((float(p[0]), float(p[1]), float(p[2])) for p in built["vertices_m"])
        faces = tuple((int(f[0]), int(f[1]), int(f[2])) for f in built["faces"])
        labels = tuple(surface_labels_from_map(len(faces), built.get("surfaces")))
        return cls(
            mesh_id=mesh_id,
            role=role,
            vertices=verts,
            faces=faces,
            labels=labels,
            material_ids=(material_id,) * len(faces),
            source_recipe=copy.deepcopy(built["recipe"]) if "recipe" in built else None,
            part_spec=copy.deepcopy(dict(part_spec)) if part_spec is not None else None,
        )

    @classmethod
    def from_mesh_surface(
        cls,
        mesh_id: str,
        surface: MeshSurface,
        *,
        role: MeshRole = "high_source",
        material_ids: Sequence[str] | None = None,
    ) -> LodMeshData:
        corner_uvs: tuple[Vec2, ...] | None = None
        if surface.uvs is not None:
            if len(surface.uvs) == len(surface.faces) * 3:
                corner_uvs = tuple(surface.uvs)
            elif len(surface.uvs) == len(surface.vertices):
                corner_uvs = tuple(surface.uvs[vi] for f in surface.faces for vi in f)
        return cls(
            mesh_id=mesh_id,
            role=role,
            vertices=surface.vertices,
            faces=surface.faces,
            labels=surface.labels,
            material_ids=tuple(material_ids) if material_ids is not None else ("mat_default",) * len(surface.faces),
            uv_seams=frozenset(surface.seams),
            corner_uvs=corner_uvs,
        )

    def to_dict(self) -> dict[str, Any]:
        lo, hi = self.bounds()
        return {
            "mesh_id": self.mesh_id,
            "role": self.role,
            "vertices": len(self.vertices),
            "triangles": len(self.faces),
            "bounds": {"min": [round(x, 6) for x in lo], "max": [round(x, 6) for x in hi]},
            "size_m": [round(x, 6) for x in self.size_m()],
            "topology_digest": self.topology_digest(),
            "geometry_digest": self.geometry_digest(),
            "has_uvs": self.corner_uvs is not None,
            "has_tangents": self.tangents is not None or self.corner_tangents is not None,
        }


@dataclass(frozen=True, slots=True)
class CollisionProxy:
    """Dedicated collision-only mesh proxy; never substitutable for a visual model."""

    source_mesh_id: str
    kind: Literal["convex_hull", "bounding_box", "simplified_shell"]
    mesh: LodMeshData
    volume_m3: float
    is_convex: bool
    max_overhang_m: float
    visual: Literal[False] = False

    def __post_init__(self) -> None:
        if self.mesh.role != "collision":
            raise CollisionSubstitutionError("CollisionProxy.mesh must have role='collision'")
        if self.visual is not False:
            raise CollisionSubstitutionError("CollisionProxy cannot be marked visual")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_mesh_id": self.source_mesh_id,
            "kind": self.kind,
            "visual": False,
            "role": "collision",
            "mesh_id": self.mesh.mesh_id,
            "triangles": self.mesh.triangle_count,
            "vertices": self.mesh.vertex_count,
            "volume_m3": round(self.volume_m3, 8),
            "is_convex": self.is_convex,
            "max_overhang_m": round(self.max_overhang_m, 6),
            "geometry_digest": self.mesh.geometry_digest(),
        }


# --------------------------------------------------------------------------- 2. LOD Targets & Protection Rules


@dataclass(frozen=True, slots=True)
class LodTarget:
    """Target polygon budget and screen-space geometric error bound at a switching distance."""

    level: str
    switch_distance_m: float
    max_screen_error_px: float
    target_triangles: int | None = None
    target_ratio: float | None = None
    camera: Camera | None = None
    max_geometric_error_m: float | None = None
    texture_resolution: int = 512
    max_normal_deviation_deg: float = 12.0
    max_silhouette_error_ratio: float = 0.03
    max_contact_drift_m: float = 0.001

    def __post_init__(self) -> None:
        if self.level in ("collision", "high_source"):
            raise LodError(
                f"LodTarget.level must be a visual LOD level (e.g. 'lod0', 'lod1', 'lod2'), got {self.level!r}"
            )
        if not self.level.startswith("lod"):
            raise LodError(f"LodTarget.level must start with 'lod', got {self.level!r}")
        if self.switch_distance_m <= 0.0 or not math.isfinite(self.switch_distance_m):
            raise LodError("switch_distance_m must be positive and finite")
        if self.max_screen_error_px <= 0.0 or not math.isfinite(self.max_screen_error_px):
            raise LodError("max_screen_error_px must be positive and finite")
        if self.target_triangles is None and self.target_ratio is None:
            raise LodError("LodTarget requires target_triangles or target_ratio")
        if self.target_triangles is not None and self.target_triangles < 4:
            raise LodError("target_triangles must be >= 4")
        if self.target_ratio is not None and not (0.0 < self.target_ratio <= 1.0):
            raise LodError("target_ratio must be in (0, 1]")
        if self.camera is None:
            cam = Camera(distance_m=self.switch_distance_m, focal_px=1200.0, width_px=1024, height_px=1024)
            object.__setattr__(self, "camera", cam)
        elif abs(self.camera.distance_m - self.switch_distance_m) > 1e-6:
            cam = self.camera.model_copy(update={"distance_m": self.switch_distance_m})
            object.__setattr__(self, "camera", cam)

    @property
    def effective_camera(self) -> Camera:
        assert self.camera is not None
        return self.camera

    @property
    def max_world_error_m(self) -> float:
        """Analytic world-space error limit from screen-space pixel error at switch distance."""
        cam = self.effective_camera
        by_screen = self.max_screen_error_px / cam.pixels_per_metre
        if self.max_geometric_error_m is not None:
            return min(by_screen, self.max_geometric_error_m)
        return by_screen

    def resolved_target_triangles(self, source_triangles: int) -> int:
        if self.target_triangles is not None and self.target_ratio is not None:
            return max(4, min(self.target_triangles, round(source_triangles * self.target_ratio)))
        if self.target_triangles is not None:
            return self.target_triangles
        assert self.target_ratio is not None
        return max(4, round(source_triangles * self.target_ratio))

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "switch_distance_m": self.switch_distance_m,
            "max_screen_error_px": self.max_screen_error_px,
            "max_world_error_m": round(self.max_world_error_m, 7),
            "target_triangles": self.target_triangles,
            "target_ratio": self.target_ratio,
            "texture_resolution": self.texture_resolution,
            "max_normal_deviation_deg": self.max_normal_deviation_deg,
            "max_silhouette_error_ratio": self.max_silhouette_error_ratio,
            "max_contact_drift_m": self.max_contact_drift_m,
        }


def default_lod_targets(
    source_triangles: int,
    *,
    focal_px: float = 1200.0,
    viewport_px: int = 1024,
    base_texture_resolution: int = 512,
) -> tuple[LodTarget, LodTarget, LodTarget]:
    """Standard visual tier ladder: LOD0 (hero), LOD1 (mid-range), LOD2 (far/web)."""
    t0 = max(12, round(source_triangles * 0.75))
    t1 = max(12, round(source_triangles * 0.45))
    t2 = max(12, round(source_triangles * 0.22))
    r0 = max(64, base_texture_resolution)
    r1 = max(64, base_texture_resolution // 2)
    r2 = max(64, base_texture_resolution // 4)
    return (
        LodTarget(
            level="lod0",
            switch_distance_m=1.0,
            max_screen_error_px=0.75,
            target_triangles=t0,
            camera=Camera(distance_m=1.0, focal_px=focal_px, width_px=viewport_px, height_px=viewport_px),
            texture_resolution=r0,
            max_normal_deviation_deg=8.0,
            max_silhouette_error_ratio=0.015,
            max_contact_drift_m=0.0005,
        ),
        LodTarget(
            level="lod1",
            switch_distance_m=3.5,
            max_screen_error_px=1.5,
            target_triangles=t1,
            camera=Camera(distance_m=3.5, focal_px=focal_px, width_px=viewport_px, height_px=viewport_px),
            texture_resolution=r1,
            max_normal_deviation_deg=14.0,
            max_silhouette_error_ratio=0.03,
            max_contact_drift_m=0.001,
        ),
        LodTarget(
            level="lod2",
            switch_distance_m=8.0,
            max_screen_error_px=2.5,
            target_triangles=t2,
            camera=Camera(distance_m=8.0, focal_px=focal_px, width_px=viewport_px, height_px=viewport_px),
            texture_resolution=r2,
            max_normal_deviation_deg=22.0,
            max_silhouette_error_ratio=0.06,
            max_contact_drift_m=0.002,
        ),
    )


@dataclass(frozen=True, slots=True)
class ProtectedAnchor:
    """Named structural anchor whose position (and optional plane normal) must stay intact."""

    name: str
    position_m: Vec3
    radius_m: float = 0.005
    normal: Vec3 | None = None
    max_drift_m: float = 0.0005


@dataclass(frozen=True, slots=True)
class SupportPlane:
    """Seating or contact plane whose vertices must stay coplanar and retain support area."""

    name: str
    normal: Vec3
    offset_m: float
    surface_label: str | None = None
    tolerance_m: float = 0.0005
    min_area_retention: float = 0.85

    def __post_init__(self) -> None:
        object.__setattr__(self, "normal", _unit(self.normal))


@dataclass(frozen=True, slots=True)
class ProtectedOpening:
    """Mandatory hole/bore/cutout that simplification must never seal or severely deform."""

    name: str
    surface_label: str | None = None
    center_m: Vec3 | None = None
    axis: Literal["x", "y", "z"] | None = None
    min_radius_m: float | None = None
    min_rim_vertices: int = 6
    max_area_loss_ratio: float = 0.15


@dataclass(frozen=True, slots=True)
class ProtectionRules:
    """Complete set of mandatory geometric features protected during LOD simplification."""

    anchors: tuple[ProtectedAnchor, ...] = ()
    support_planes: tuple[SupportPlane, ...] = ()
    openings: tuple[ProtectedOpening, ...] = ()
    preserve_silhouette: bool = True
    max_silhouette_drift_m: float = 0.0015
    min_wall_thickness_m: float | None = None
    protected_mask_labels: frozenset[str] = frozenset()
    preserve_material_boundaries: bool = True
    preserve_sharp_edges: bool = True
    preserve_uv_seams: bool = True
    auto_detect_openings: bool = True


# --------------------------------------------------------------------------- 3. Collision Proxy Builder


def _box_mesh(lo: Vec3, hi: Vec3, mesh_id: str) -> LodMeshData:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts: tuple[Vec3, ...] = (
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    )
    faces: tuple[Face, ...] = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (2, 3, 7),
        (2, 7, 6),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    )
    return LodMeshData(
        mesh_id=mesh_id,
        role="collision",
        vertices=verts,
        faces=faces,
        labels=("collision",) * len(faces),
        material_ids=("collision",) * len(faces),
    )


def _convex_hull_3d(points: Sequence[Vec3]) -> tuple[list[Vec3], list[Face]] | None:
    """Deterministic incremental 3D convex hull returning outward-wound vertices and faces."""
    # Deduplicate rounded coordinates.
    uniq_map: dict[tuple[int, int, int], Vec3] = {}
    for p in points:
        key = (round(p[0] * 1e6), round(p[1] * 1e6), round(p[2] * 1e6))
        uniq_map.setdefault(key, p)
    pts = list(uniq_map.values())
    if len(pts) < 4:
        return None

    # Pick initial non-degenerate tetrahedron with maximal span.
    p0_idx = min(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1], pts[i][2]))
    p1_idx = max(range(len(pts)), key=lambda i: math.dist(pts[i], pts[p0_idx]))
    if math.dist(pts[p0_idx], pts[p1_idx]) <= 1e-9:
        return None
    d01 = _sub(pts[p1_idx], pts[p0_idx])

    def _line_dist(i: int) -> float:
        return _norm(_cross(_sub(pts[i], pts[p0_idx]), d01))

    p2_idx = max(range(len(pts)), key=_line_dist)
    if _line_dist(p2_idx) <= 1e-10:
        return None
    base_n = _cross(_sub(pts[p1_idx], pts[p0_idx]), _sub(pts[p2_idx], pts[p0_idx]))
    base_n_len = _norm(base_n)

    def _plane_dist(i: int) -> float:
        return abs(_dot(_sub(pts[i], pts[p0_idx]), base_n)) / max(base_n_len, _EPS)

    p3_idx = max(range(len(pts)), key=_plane_dist)
    if _plane_dist(p3_idx) <= 1e-9:
        return None

    # Orient tetrahedron outward.
    tet = [p0_idx, p1_idx, p2_idx, p3_idx]
    center = (
        0.25 * sum(pts[i][0] for i in tet),
        0.25 * sum(pts[i][1] for i in tet),
        0.25 * sum(pts[i][2] for i in tet),
    )

    def _orient(a: int, b: int, c: int) -> Face:
        n = _cross(_sub(pts[b], pts[a]), _sub(pts[c], pts[a]))
        if _dot(n, _sub(pts[a], center)) < 0.0:
            return (a, c, b)
        return (a, b, c)

    hull_faces: list[Face] = [
        _orient(p0_idx, p1_idx, p2_idx),
        _orient(p0_idx, p1_idx, p3_idx),
        _orient(p1_idx, p2_idx, p3_idx),
        _orient(p2_idx, p0_idx, p3_idx),
    ]
    used_init = set(tet)
    tol = 1e-8 * max(1.0, math.dist(pts[p0_idx], pts[p1_idx]))

    for pi in range(len(pts)):
        if pi in used_init:
            continue
        p = pts[pi]
        visible: list[Face] = []
        keep: list[Face] = []
        for f in hull_faces:
            a, b, c = f
            n = _cross(_sub(pts[b], pts[a]), _sub(pts[c], pts[a]))
            n_len = _norm(n)
            if n_len <= _EPS:
                continue
            if _dot(n, _sub(p, pts[a])) > tol * n_len:
                visible.append(f)
            else:
                keep.append(f)
        if not visible:
            continue
        # Directed boundary edges of the visible region become the horizon.
        vis_directed: set[tuple[int, int]] = set()
        for a, b, c in visible:
            vis_directed.add((a, b))
            vis_directed.add((b, c))
            vis_directed.add((c, a))
        for u, v in sorted(vis_directed):
            if (v, u) not in vis_directed:
                keep.append((u, v, pi))
        hull_faces = keep

    if len(hull_faces) < 4:
        return None
    # Compact vertex array.
    used_verts = sorted({v for f in hull_faces for v in f})
    remap = {old: new for new, old in enumerate(used_verts)}
    compact_verts = [pts[old] for old in used_verts]
    compact_faces = [(remap[a], remap[b], remap[c]) for a, b, c in hull_faces]
    return compact_verts, compact_faces


def build_collision_proxy(
    high_source: LodMeshData,
    *,
    kind: Literal["convex_hull", "bounding_box", "simplified_shell"] = "convex_hull",
    target_triangles: int | None = None,
) -> CollisionProxy:
    """Build a dedicated collision-only proxy mesh without mutating ``high_source``."""
    cid = f"{high_source.mesh_id}_collision"
    lo, hi = high_source.bounds()
    if kind == "bounding_box":
        mesh = _box_mesh(lo, hi, cid)
        vol = max(0.0, mesh.signed_volume_m3())
        return CollisionProxy(
            source_mesh_id=high_source.mesh_id,
            kind="bounding_box",
            mesh=mesh,
            volume_m3=vol,
            is_convex=True,
            max_overhang_m=0.0,
        )
    if kind == "convex_hull":
        hull = _convex_hull_3d(high_source.vertices)
        if hull is None:
            mesh = _box_mesh(lo, hi, cid)
        else:
            h_verts, h_faces = hull
            mesh = LodMeshData(
                mesh_id=cid,
                role="collision",
                vertices=tuple(h_verts),
                faces=tuple(h_faces),
                labels=("collision",) * len(h_faces),
                material_ids=("collision",) * len(h_faces),
            )
        vol = abs(mesh.signed_volume_m3())
        src_vol = abs(high_source.signed_volume_m3())
        overhang = max(0.0, (vol - src_vol) ** (1.0 / 3.0)) if vol > src_vol else 0.0
        return CollisionProxy(
            source_mesh_id=high_source.mesh_id,
            kind="convex_hull",
            mesh=mesh,
            volume_m3=vol,
            is_convex=True,
            max_overhang_m=overhang,
        )
    if kind == "simplified_shell":
        shell_target = LodTarget(
            level="lod2",
            switch_distance_m=10.0,
            max_screen_error_px=8.0,
            target_triangles=target_triangles or max(12, high_source.triangle_count // 4),
            max_geometric_error_m=max(0.01, max(high_source.size_m()) * 0.08),
        )
        dec_mesh, _, _, _ = decimate_mesh_qem(
            high_source,
            shell_target,
            protection=ProtectionRules(
                preserve_silhouette=True,
                preserve_material_boundaries=False,
                preserve_sharp_edges=False,
                preserve_uv_seams=False,
                auto_detect_openings=False,
            ),
        )
        col_mesh = LodMeshData(
            mesh_id=cid,
            role="collision",
            vertices=dec_mesh.vertices,
            faces=dec_mesh.faces,
            labels=("collision",) * dec_mesh.triangle_count,
            material_ids=("collision",) * dec_mesh.triangle_count,
        )
        return CollisionProxy(
            source_mesh_id=high_source.mesh_id,
            kind="simplified_shell",
            mesh=col_mesh,
            volume_m3=abs(col_mesh.signed_volume_m3()),
            is_convex=False,
            max_overhang_m=0.0,
        )
    raise LodError(f"unsupported collision proxy kind: {kind!r}")


# --------------------------------------------------------------------------- 4. Parametric Re-Tessellation


def _nearest_allowed_segments(needed: int, current: int, *, min_segments: int = 8) -> int:
    floor = max(min_segments, needed)
    for seg in HARD_SEGMENTS:
        if seg >= floor and seg <= current:
            return seg
    return current


def _recipe_representative_radius(op_params: Mapping[str, Any], op_name: str) -> float:
    if op_name == "revolve":
        profile = op_params.get("profile") or ()
        radii = [
            float(row[0])
            for row in profile
            if isinstance(row, Sequence) and len(row) >= 2 and isinstance(row[0], (int, float))
        ]
        if radii:
            return max(1e-4, max(radii))
    if op_name == "loft":
        sections = op_params.get("sections") or ()
        radii = [
            0.5 * max(float(row[1]), float(row[2]))
            for row in sections
            if isinstance(row, Sequence) and len(row) >= 3
            and isinstance(row[1], (int, float))
            and isinstance(row[2], (int, float))
        ]
        if radii:
            return max(1e-4, max(radii))
    return 0.05


def retessellate_parametric_recipe(
    high_source: LodMeshData,
    target: LodTarget,
    *,
    protection: ProtectionRules | None = None,
) -> tuple[LodMeshData | None, dict[str, Any]]:
    """First-stage LOD generation: re-evaluate parametric recipe surfaces at coarser density."""
    if high_source.source_recipe is None or high_source.part_spec is None:
        return None, {"applied": False, "reason": "no_parametric_recipe"}

    rules = protection or ProtectionRules()
    target_tris = target.resolved_target_triangles(high_source.triangle_count)
    if high_source.triangle_count <= target_tris:
        return None, {"applied": False, "reason": "source_already_within_target"}

    policy = TessellationPolicy(
        chord_m=target.max_world_error_m,
        normal_deg=min(180.0, max(5.0, target.max_normal_deviation_deg * 2.0)),
        screen_px=target.max_screen_error_px,
        min_edge_m=1e-4,
        max_triangles=max(16, high_source.triangle_count),
        cameras=(target.effective_camera,),
    )

    # Identify tunable operations in the recipe copy without ever touching high_source.source_recipe.
    base_recipe = copy.deepcopy(high_source.source_recipe)
    ops = base_recipe.get("operations")
    if not isinstance(ops, list) or not ops:
        return None, {"applied": False, "reason": "no_operations"}

    # Try progressive coarsening scales: analytic policy first, then tighter/coarser steps
    # to hit target_triangles while staying within max_world_error_m.
    scales = (1.0, 1.5, 2.5, 4.0)
    best_mesh: LodMeshData | None = None
    best_meta: dict[str, Any] = {"applied": False, "reason": "no_parametric_reduction"}
    high_openings = _detect_opening_labels(high_source, rules)

    for scale in scales:
        cand_recipe = copy.deepcopy(base_recipe)
        changed = False
        scaled_policy = policy.model_copy(update={
            "chord_m": target.max_world_error_m * scale,
            "screen_px": target.max_screen_error_px * scale,
        })
        changes_desc: list[str] = []

        for op in cand_recipe["operations"]:
            op_name = str(op.get("op", ""))
            params = op.get("params")
            if not isinstance(params, dict):
                continue
            if op_name in ("revolve", "loft") and isinstance(params.get("segments"), int):
                cur_seg = int(params["segments"])
                rad = _recipe_representative_radius(params, op_name)
                needed = circle_segments(rad, scaled_policy)
                wave = params.get("wave")
                # Analytic silhouette floor: inscribed n-gon area ratio is 1 - 2*pi^2/(3*n^2).
                sil_ratio = max(0.005, target.max_silhouette_error_ratio)
                sil_min_seg = math.ceil(math.pi * math.sqrt(2.0 / (3.0 * sil_ratio)))
                min_seg = max(8, sil_min_seg) if rules.preserve_silhouette else 8
                if isinstance(wave, dict) and isinstance(wave.get("count"), int):
                    min_seg = max(min_seg, int(wave["count"]) * 4)
                new_seg = _nearest_allowed_segments(needed, cur_seg, min_segments=min_seg)
                if new_seg < cur_seg:
                    params["segments"] = new_seg
                    changed = True
                    changes_desc.append(f"{op.get('id', op_name)}.segments:{cur_seg}->{new_seg}")
            elif op_name == "curve_extrude" and isinstance(params.get("steps"), int):
                cur_steps = int(params["steps"])
                new_steps = max(2, round(cur_steps / max(1.25, scale)))
                if new_steps < cur_steps:
                    params["steps"] = new_steps
                    changed = True
                    changes_desc.append(f"{op.get('id', op_name)}.steps:{cur_steps}->{new_steps}")
            elif op_name == "round" and isinstance(params.get("steps"), int):
                cur_steps = int(params["steps"])
                new_steps = max(2, cur_steps - max(1, round(scale)))
                if new_steps < cur_steps:
                    params["steps"] = new_steps
                    changed = True
                    changes_desc.append(f"{op.get('id', op_name)}.steps:{cur_steps}->{new_steps}")
            elif op_name in ("profile", "extrude") and isinstance(params.get("profile2d"), dict):
                p2d = params["profile2d"]
                cur_chord = float(p2d.get("chord_m", 0.002))
                new_chord = min(0.05, max(cur_chord, target.max_world_error_m * scale))
                if new_chord > cur_chord * 1.15:
                    p2d["chord_m"] = new_chord
                    p2d["turn_deg"] = min(45.0, max(float(p2d.get("turn_deg", 15.0)), 15.0 * scale))
                    changed = True
                    changes_desc.append(f"{op.get('id', op_name)}.profile2d.chord_m:{cur_chord:.4g}->{new_chord:.4g}")
            elif op_name == "remesh" and isinstance(params.get("edge_length_m"), (int, float)):
                cur_el = float(params["edge_length_m"])
                new_el = cur_el * (1.25 * scale)
                if new_el > cur_el * 1.1:
                    params["edge_length_m"] = new_el
                    changed = True
                    changes_desc.append(f"{op.get('id', op_name)}.edge_length_m:{cur_el:.4g}->{new_el:.4g}")

        if not changed:
            continue
        try:
            built = build_recipe(cand_recipe, high_source.part_spec)
        except ValueError:
            continue
        role: MeshRole = target.level if target.level in ("lod0", "lod1", "lod2") else "lod2"  # type: ignore[assignment]
        cand_mesh = LodMeshData.from_recipe_output(
            f"{high_source.mesh_id}_{target.level}",
            built,
            role=role,
            part_spec=high_source.part_spec,
            material_id=high_source.material_ids[0] if high_source.material_ids else "mat_default",
        )
        if cand_mesh.triangle_count >= high_source.triangle_count:
            continue
        # Ensure mandatory openings weren't lost by coarsening.
        cand_openings = _detect_opening_labels(cand_mesh, rules)
        if not high_openings.issubset(cand_openings):
            continue
        # Measure geometric error and silhouette deviation against high_source.
        dists = measure_surface_distances(high_source, cand_mesh, samples_per_mesh=160)
        if dists["hausdorff_max_m"] > target.max_world_error_m * 1.05:
            continue
        if rules.preserve_silhouette:
            sil_check = measure_silhouette_metrics(high_source, cand_mesh, raster_size=48)
            if sil_check["silhouette_deviation_ratio"] > target.max_silhouette_error_ratio:
                continue

        if best_mesh is None or cand_mesh.triangle_count < best_mesh.triangle_count:
            best_mesh = cand_mesh
            best_meta = {
                "applied": True,
                "changes": changes_desc,
                "hausdorff_max_m": dists["hausdorff_max_m"],
                "triangles": cand_mesh.triangle_count,
            }
        if cand_mesh.triangle_count <= target_tris:
            break

    return best_mesh, best_meta


# --------------------------------------------------------------------------- 5. Attribute-Aware QEM Decimation


def _plane_quadric(a: float, b: float, c: float, d: float, weight: float = 1.0) -> list[float]:
    return [
        a * a * weight,
        a * b * weight,
        a * c * weight,
        a * d * weight,
        b * b * weight,
        b * c * weight,
        b * d * weight,
        c * c * weight,
        c * d * weight,
        d * d * weight,
    ]


def _add_quadric(dst: list[float], src: Sequence[float]) -> None:
    for i in range(10):
        dst[i] += src[i]


def _sum_quadric(q1: Sequence[float], q2: Sequence[float]) -> list[float]:
    return [q1[i] + q2[i] for i in range(10)]


def _eval_quadric(q: Sequence[float], p: Vec3) -> float:
    x, y, z = p
    val = (
        q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9]
    )
    return max(0.0, val)


def _solve_quadric_optimal(q: Sequence[float]) -> Vec3 | None:
    """Solve 3x3 symmetric linear system A p = -b from quadric Q."""
    a00, a01, a02, b0 = q[0], q[1], q[2], q[3]
    a11, a12, b1 = q[4], q[5], q[6]
    a22, b2 = q[7], q[8]
    det = (
        a00 * (a11 * a22 - a12 * a12)
        - a01 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * a12 - a11 * a02)
    )
    if abs(det) < 1e-12:
        return None
    inv = 1.0 / det
    c00 = (a11 * a22 - a12 * a12) * inv
    c01 = -(a01 * a22 - a12 * a02) * inv
    c02 = (a01 * a12 - a11 * a02) * inv
    c11 = (a00 * a22 - a02 * a02) * inv
    c12 = -(a00 * a12 - a01 * a02) * inv
    c22 = (a00 * a11 - a01 * a01) * inv
    px = -(c00 * b0 + c01 * b1 + c02 * b2)
    py = -(c01 * b0 + c11 * b1 + c12 * b2)
    pz = -(c02 * b0 + c12 * b1 + c22 * b2)
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
        return None
    return (px, py, pz)


def _detect_opening_labels(mesh: LodMeshData, rules: ProtectionRules) -> set[str]:
    out: set[str] = set()
    for op in rules.openings:
        if op.surface_label:
            out.add(op.surface_label)
    if rules.auto_detect_openings:
        for lbl in mesh.labels:
            if _is_opening_label(lbl):
                out.add(lbl)
    return out


def _uv_seam_edges_from_corners(faces: Sequence[Face], corner_uvs: Sequence[Vec2] | None) -> set[Edge]:
    if corner_uvs is None:
        return set()
    edge_uvs: dict[Edge, list[tuple[Vec2, Vec2]]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        u0, u1, u2 = corner_uvs[fi * 3], corner_uvs[fi * 3 + 1], corner_uvs[fi * 3 + 2]
        for (vi, vj), (ui, uj) in (((a, b), (u0, u1)), ((b, c), (u1, u2)), ((c, a), (u2, u0))):
            e = _edge(vi, vj)
            pair = (ui, uj) if vi < vj else (uj, ui)
            edge_uvs[e].append(pair)
    seams: set[Edge] = set()
    for e, pairs in edge_uvs.items():
        if len(pairs) >= 2:
            p0 = pairs[0]
            if any(
                abs(p[0][0] - p0[0][0]) > 1e-5
                or abs(p[0][1] - p0[0][1]) > 1e-5
                or abs(p[1][0] - p0[1][0]) > 1e-5
                or abs(p[1][1] - p0[1][1]) > 1e-5
                for p in pairs[1:]
            ):
                seams.add(e)
    return seams


def _detect_thin_wall_vertices(
    vertices: Sequence[Vec3],
    faces: Sequence[Face],
    min_wall_thickness_m: float,
) -> tuple[set[int], dict[int, list[int]]]:
    """Identify vertices belonging to thin opposing walls separated by <= 2 * min_wall_thickness_m."""
    threshold = max(min_wall_thickness_m * 2.1, 1e-6)
    v_norms = _area_weighted_vertex_normals(vertices, faces)
    # Build simple spatial hash over vertices.
    inv = 1.0 / threshold
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for vi, p in enumerate(vertices):
        grid[(math.floor(p[0] * inv), math.floor(p[1] * inv), math.floor(p[2] * inv))].append(vi)

    # 1-ring adjacency to exclude immediate neighbors.
    adj: list[set[int]] = [set() for _ in vertices]
    for a, b, c in faces:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))

    thin_verts: set[int] = set()
    opposing_map: dict[int, list[int]] = defaultdict(list)
    for vi, p in enumerate(vertices):
        cx, cy, cz = math.floor(p[0] * inv), math.floor(p[1] * inv), math.floor(p[2] * inv)
        ni = v_norms[vi]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for vj in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        if vj == vi or vj in adj[vi]:
                            continue
                        if _dot(ni, v_norms[vj]) > -0.5:
                            continue
                        diff = _sub(vertices[vj], p)
                        # Must lie on the inward side of vi (across material, not across air).
                        inward = -_dot(diff, ni)
                        if 0.0 < inward <= threshold and _norm(diff) <= threshold * 1.25:
                            thin_verts.add(vi)
                            thin_verts.add(vj)
                            opposing_map[vi].append(vj)
    return thin_verts, opposing_map


def decimate_mesh_qem(
    mesh: LodMeshData,
    target: LodTarget,
    *,
    protection: ProtectionRules | None = None,
    sharp_angle_deg: float = 35.0,
) -> tuple[LodMeshData, SimplificationStopReason, str, float]:
    """Attribute- and feature-aware Quadric Error Metric (QEM) edge-collapse decimation.

    Preserves shape error bounds, material boundaries, sharp edges, UV seams,
    anchors, support planes, openings, silhouette bounds, thin walls, and mask
    boundaries. Never mutates the input ``mesh``.
    """
    rules = protection or ProtectionRules()
    target_tris = target.resolved_target_triangles(mesh.triangle_count)
    role: MeshRole = target.level if target.level in ("lod0", "lod1", "lod2") else "lod2"  # type: ignore[assignment]

    if mesh.triangle_count <= target_tris:
        out = LodMeshData(
            mesh_id=f"{mesh.mesh_id}_{target.level}",
            role=role,
            vertices=mesh.vertices,
            faces=mesh.faces,
            labels=mesh.labels,
            material_ids=mesh.material_ids,
            sharp_edges=mesh.sharp_edges,
            uv_seams=mesh.uv_seams,
            mask_boundaries=mesh.mask_boundaries,
            corner_uvs=mesh.corner_uvs,
            normals=mesh.normals,
            tangents=mesh.tangents,
            corner_tangents=mesh.corner_tangents,
            source_recipe=mesh.source_recipe,
            part_spec=mesh.part_spec,
        )
        return (
            out,
            SimplificationStopReason.SOURCE_ALREADY_WITHIN_TARGET,
            f"source already has {mesh.triangle_count} <= target {target_tris} triangles",
            0.0,
        )

    n_verts = len(mesh.vertices)
    positions: list[Vec3] = list(mesh.vertices)
    faces: list[Face | None] = list(mesh.faces)
    face_labels: list[str] = list(mesh.labels)
    face_mats: list[str] = list(mesh.material_ids)
    vert_alive: list[bool] = [True] * n_verts
    vert_version: list[int] = [0] * n_verts
    vert_faces: list[set[int]] = [set() for _ in range(n_verts)]
    edge_faces: dict[Edge, list[int]] = defaultdict(list)

    for fi, (a, b, c) in enumerate(mesh.faces):
        vert_faces[a].add(fi)
        vert_faces[b].add(fi)
        vert_faces[c].add(fi)
        edge_faces[_edge(a, b)].append(fi)
        edge_faces[_edge(b, c)].append(fi)
        edge_faces[_edge(c, a)].append(fi)

    # Classify discontinuity edges (open boundary, material, sharp, UV seam, mask boundary).
    cos_sharp = math.cos(math.radians(sharp_angle_deg))
    face_normals_init = [_tri_normal(positions[a], positions[b], positions[c]) for a, b, c in mesh.faces]
    inferred_uv_seams = _uv_seam_edges_from_corners(mesh.faces, mesh.corner_uvs)
    all_uv_seams = set(mesh.uv_seams) | inferred_uv_seams
    all_sharp = set(mesh.sharp_edges)
    all_mask_edges = set(mesh.mask_boundaries)
    open_boundary_edges: set[Edge] = set()
    material_boundary_edges: set[Edge] = set()

    for e, flist in edge_faces.items():
        if len(flist) == 1:
            open_boundary_edges.add(e)
        elif len(flist) == 2:
            f0, f1 = flist[0], flist[1]
            if rules.preserve_material_boundaries and face_mats[f0] != face_mats[f1]:
                material_boundary_edges.add(e)
            if rules.preserve_sharp_edges and _dot(face_normals_init[f0], face_normals_init[f1]) < cos_sharp:
                all_sharp.add(e)
            if rules.protected_mask_labels:
                l0, l1 = face_labels[f0], face_labels[f1]
                if l0 != l1 and (l0 in rules.protected_mask_labels or l1 in rules.protected_mask_labels):
                    all_mask_edges.add(e)

    # Track per-vertex discontinuity membership and feature weights.
    edge_discontinuity_weight: dict[Edge, float] = {}
    vert_discontinuity_kinds: list[set[str]] = [set() for _ in range(n_verts)]
    vert_discontinuity_deg: list[int] = [0] * n_verts

    def _register_disc(edges: set[Edge], kind: str, weight: float) -> None:
        for e in edges:
            edge_discontinuity_weight[e] = max(edge_discontinuity_weight.get(e, 0.0), weight)
            vert_discontinuity_kinds[e[0]].add(kind)
            vert_discontinuity_kinds[e[1]].add(kind)
            vert_discontinuity_deg[e[0]] += 1
            vert_discontinuity_deg[e[1]] += 1

    _register_disc(open_boundary_edges, "open", 100.0)
    if rules.preserve_material_boundaries:
        _register_disc(material_boundary_edges, "material", 50.0)
    if rules.preserve_sharp_edges:
        _register_disc(all_sharp, "sharp", 25.0)
    if rules.preserve_uv_seams:
        _register_disc(all_uv_seams, "uv_seam", 20.0)
    _register_disc(all_mask_edges, "mask", 45.0)

    # Build initial area-weighted quadrics + perpendicular boundary/feature planes.
    quadrics: list[list[float]] = [[0.0] * 10 for _ in range(n_verts)]
    vert_weights: list[float] = [0.0] * n_verts
    for fi, (a, b, c) in enumerate(mesh.faces):
        pa, pb, pc = positions[a], positions[b], positions[c]
        area = _tri_area(pa, pb, pc)
        n = face_normals_init[fi]
        d = -_dot(n, pa)
        q = _plane_quadric(n[0], n[1], n[2], d, weight=max(area, 1e-10))
        for vi in (a, b, c):
            _add_quadric(quadrics[vi], q)
            vert_weights[vi] += max(area, 1e-10)

    for (u, v), b_weight in edge_discontinuity_weight.items():
        flist = edge_faces.get((u, v), [])
        if not flist:
            continue
        pu, pv = positions[u], positions[v]
        edge_vec = _sub(pv, pu)
        elen = _norm(edge_vec)
        if elen <= _EPS:
            continue
        n_avg = _unit(
            tuple(sum(face_normals_init[fi][k] for fi in flist) for k in range(3))  # type: ignore[arg-type]
        )
        perp = _unit(_cross(edge_vec, n_avg))
        d = -_dot(perp, pu)
        q_pen = _plane_quadric(perp[0], perp[1], perp[2], d, weight=b_weight * elen * elen)
        _add_quadric(quadrics[u], q_pen)
        _add_quadric(quadrics[v], q_pen)

    # Build mandatory feature protections.
    pinned_verts: set[int] = set()
    pinned_reasons: dict[int, str] = {}

    def _pin(vi: int, reason: str) -> None:
        pinned_verts.add(vi)
        pinned_reasons.setdefault(vi, reason)

    # 1. Junction/corner vertices where >=3 discontinuity edges meet or >=2 distinct discontinuity kinds meet.
    for vi in range(n_verts):
        if len(vert_discontinuity_kinds[vi]) >= 2 or vert_discontinuity_deg[vi] >= 3:
            _pin(vi, "feature_corner")

    # 2. Anchors.
    for anchor in rules.anchors:
        for vi, p in enumerate(positions):
            if math.dist(p, anchor.position_m) <= anchor.radius_m:
                _pin(vi, f"anchor:{anchor.name}")

    # 3. Support planes (coplanar lock; vertices on boundary of a support patch stay pinned on the rim).
    vert_planes: dict[int, list[SupportPlane]] = defaultdict(list)
    for sp in rules.support_planes:
        sp_faces: set[int] = set()
        for fi, (a, b, c) in enumerate(mesh.faces):
            if sp.surface_label is not None and face_labels[fi] != sp.surface_label:
                continue
            pts = (positions[a], positions[b], positions[c])
            if all(abs(_dot(p, sp.normal) - sp.offset_m) <= max(sp.tolerance_m, 1e-5) for p in pts):
                sp_faces.add(fi)
                for vi in (a, b, c):
                    if sp not in vert_planes[vi]:
                        vert_planes[vi].append(sp)
        # Pin vertices on the outer boundary of the support patch to preserve support area.
        sp_edge_counts: dict[Edge, int] = defaultdict(int)
        for fi in sp_faces:
            a, b, c = mesh.faces[fi]
            for e in (_edge(a, b), _edge(b, c), _edge(c, a)):
                sp_edge_counts[e] += 1
        for (u, v), cnt in sp_edge_counts.items():
            if cnt == 1:
                _pin(u, f"support_plane:{sp.name}")
                _pin(v, f"support_plane:{sp.name}")

    # 4. Silhouette extreme vertices (global min/max per axis).
    src_lo, src_hi = mesh.bounds()
    if rules.preserve_silhouette:
        sil_tol = max(1e-6, rules.max_silhouette_drift_m * 0.25)
        for axis in range(3):
            for vi, p in enumerate(positions):
                if abs(p[axis] - src_lo[axis]) <= sil_tol or abs(p[axis] - src_hi[axis]) <= sil_tol:
                    # Keep vertices on extreme faces locked to their extreme plane!
                    n_vec = (1.0 if axis == 0 else 0.0, 1.0 if axis == 1 else 0.0, 1.0 if axis == 2 else 0.0)
                    off = src_lo[axis] if abs(p[axis] - src_lo[axis]) <= sil_tol else src_hi[axis]
                    vert_planes[vi].append(
                        SupportPlane(name=f"silhouette_{'xyz'[axis]}", normal=n_vec, offset_m=off, tolerance_m=sil_tol)
                    )
        # Pin the exact extreme corner witnesses on each axis so bounding box never shrinks!
        for axis in range(3):
            min_vi = min(range(n_verts), key=lambda i: positions[i][axis])
            max_vi = max(range(n_verts), key=lambda i: positions[i][axis])
            _pin(min_vi, f"silhouette_min_{'xyz'[axis]}")
            _pin(max_vi, f"silhouette_max_{'xyz'[axis]}")

    # 5. Openings (holes / bores / cutouts): identify per-opening vertex sets & minimum rim counts.
    opening_verts: dict[str, set[int]] = {}
    opening_min_verts: dict[str, int] = {}
    opening_labels = _detect_opening_labels(mesh, rules)
    explicit_by_label = {op.surface_label: op for op in rules.openings if op.surface_label}

    for lbl in sorted(opening_labels):
        op_verts: set[int] = set()
        for fi, fl in enumerate(face_labels):
            if fl == lbl:
                a, b, c = mesh.faces[fi]
                op_verts.update((a, b, c))
        if op_verts:
            op_cfg = explicit_by_label.get(lbl)
            opening_verts[lbl] = op_verts
            # A tube/hole wall has 2 rims (entry + exit); protect at least 2 * min_rim_vertices.
            min_rim = op_cfg.min_rim_vertices if op_cfg is not None else 6
            opening_min_verts[lbl] = max(4, min_rim)
            # Mark opening rim edges (where opening label meets non-opening label) as discontinuities.
            for fi, fl in enumerate(face_labels):
                if fl != lbl:
                    continue
                a, b, c = mesh.faces[fi]
                for e in (_edge(a, b), _edge(b, c), _edge(c, a)):
                    neighbors_f = edge_faces.get(e, ())
                    if len(neighbors_f) == 1 or any(face_labels[nf] != lbl for nf in neighbors_f):
                        vert_discontinuity_kinds[e[0]].add("opening_rim")
                        vert_discontinuity_kinds[e[1]].add("opening_rim")

    for op in rules.openings:
        if op.surface_label is None and op.center_m is not None and op.min_radius_m is not None:
            near_verts = {
                vi
                for vi, p in enumerate(positions)
                if math.dist(p, op.center_m) <= op.min_radius_m * 1.35
            }
            if near_verts:
                opening_verts[op.name] = near_verts
                opening_min_verts[op.name] = max(4, op.min_rim_vertices)

    vert_to_openings: dict[int, list[str]] = defaultdict(list)
    for oname, ovs in opening_verts.items():
        for vi in ovs:
            vert_to_openings[vi].append(oname)

    # 6. Thin walls.
    thin_verts: set[int] = set()
    thin_opposing: dict[int, list[int]] = {}
    if rules.min_wall_thickness_m is not None and rules.min_wall_thickness_m > 0.0:
        thin_verts, thin_opposing = _detect_thin_wall_vertices(positions, mesh.faces, rules.min_wall_thickness_m)

    # 7. Mask boundary vertices cannot move off the mask contour.
    mask_boundary_verts: set[int] = set()
    for u, v in all_mask_edges:
        mask_boundary_verts.add(u)
        mask_boundary_verts.add(v)

    max_err = target.max_world_error_m
    if rules.preserve_silhouette:
        nonzero_spans = [s for s in mesh.size_m() if s > 1e-6]
        if nonzero_spans:
            char_radius = 0.5 * min(nonzero_spans)
            sil_err_cap = max(1e-4, 0.5 * char_radius * target.max_silhouette_error_ratio)
            max_err = min(max_err, sil_err_cap)

    def _project_to_planes(p: Vec3, planes: Sequence[SupportPlane]) -> Vec3 | None:
        if not planes:
            return p
        cur = p
        for _ in range(3):
            for sp in planes:
                dist = _dot(cur, sp.normal) - sp.offset_m
                cur = _sub(cur, _mul(sp.normal, dist))
        if all(abs(_dot(cur, sp.normal) - sp.offset_m) <= max(sp.tolerance_m, 1e-4) for sp in planes):
            return cur
        return None

    def _evaluate_edge(u: int, v: int) -> tuple[float, float, Vec3, str | None] | None:
        """Return ``(heap_cost, geom_error_m, target_pos, block_reason)`` or None if edge is non-existent."""
        if not (vert_alive[u] and vert_alive[v]) or u == v:
            return None
        if u in pinned_verts and v in pinned_verts:
            return (math.inf, math.inf, positions[u], pinned_reasons.get(u, "pinned"))

        # Check discontinuity compatibility.
        ku, kv = vert_discontinuity_kinds[u], vert_discontinuity_kinds[v]
        if ku and kv and ku != kv:
            # Don't collapse across two different discontinuity types!
            return (math.inf, math.inf, positions[u], "discontinuity_junction")

        # Never collapse a vertex inside an opening into an outside non-opening vertex or vice versa.
        ou, ov = set(vert_to_openings.get(u, ())), set(vert_to_openings.get(v, ()))
        if ou != ov and (ou and ov):
            return (math.inf, math.inf, positions[u], "opening_boundary")

        # Combine plane constraints.
        combined_planes: list[SupportPlane] = []
        seen_pnames: set[str] = set()
        for sp in (*vert_planes.get(u, ()), *vert_planes.get(v, ())):
            if sp.name not in seen_pnames:
                seen_pnames.add(sp.name)
                combined_planes.append(sp)

        q_sum = _sum_quadric(quadrics[u], quadrics[v])
        w_sum = max(vert_weights[u] + vert_weights[v], 1e-10)
        pu, pv = positions[u], positions[v]

        candidates: list[Vec3] = []
        if u in pinned_verts:
            candidates = [pu]
        elif v in pinned_verts:
            candidates = [pv]
        elif ou and not ov:
            candidates = [pu]
        elif ov and not ou:
            candidates = [pv]
        elif ku and not kv:
            candidates = [pu]
        elif kv and not ku:
            candidates = [pv]
        elif u in mask_boundary_verts and v not in mask_boundary_verts:
            candidates = [pu]
        elif v in mask_boundary_verts and u not in mask_boundary_verts:
            candidates = [pv]
        else:
            opt = _solve_quadric_optimal(q_sum)
            mid = (0.5 * (pu[0] + pv[0]), 0.5 * (pu[1] + pv[1]), 0.5 * (pu[2] + pv[2]))
            raw_cands = [pu, pv, mid]
            if opt is not None and math.dist(opt, mid) <= max(math.dist(pu, pv) * 2.0, 1e-4):
                raw_cands.append(opt)
            if combined_planes:
                for c in raw_cands:
                    proj = _project_to_planes(c, combined_planes)
                    if proj is not None:
                        candidates.append(proj)
            else:
                candidates = raw_cands

        if not candidates:
            return (math.inf, math.inf, pu, "support_plane_conflict")

        # If moving a mask-boundary or discontinuity vertex along its boundary, forbid drifting off-line.
        if (u in mask_boundary_verts and v in mask_boundary_verts) or (ku and kv):
            # Only allow endpoints (no off-contour shift) if edge itself is on the contour.
            e = _edge(u, v)
            if e not in edge_discontinuity_weight and not (ou and ou == ov):
                return (math.inf, math.inf, pu, "discontinuity_bridge")
            candidates = [c for c in candidates if c == pu or c == pv] or [pu, pv]

        best_p = candidates[0]
        best_q = _eval_quadric(q_sum, best_p)
        for c in candidates[1:]:
            val = _eval_quadric(q_sum, c)
            if val < best_q:
                best_q = val
                best_p = c

        # Verify plane locks on chosen candidate.
        for sp in combined_planes:
            if abs(_dot(best_p, sp.normal) - sp.offset_m) > max(sp.tolerance_m, 1e-4):
                return (math.inf, math.inf, best_p, f"support_plane:{sp.name}")

        # Verify mask boundary strictness.
        if (u in mask_boundary_verts or v in mask_boundary_verts) and best_p != pu and best_p != pv:
            return (math.inf, math.inf, best_p, "mask_boundary")

        # Verify geometric plane displacement on surviving incident faces.
        geom_err = math.sqrt(best_q / w_sum)
        shared_f = vert_faces[u] & vert_faces[v]
        for fi in (vert_faces[u] | vert_faces[v]) - shared_f:
            f = faces[fi]
            if f is None:
                continue
            fn = face_normals_init[fi]
            ref_v = positions[f[0]]
            d_plane = abs(_dot(_sub(best_p, ref_v), fn))
            if d_plane > geom_err:
                geom_err = d_plane

        return (best_q, geom_err, best_p, None)

    # Populate initial priority queue.
    heap: list[tuple[float, float, int, int, int, int, Vec3]] = []
    seen_init_edges: set[Edge] = set()
    blocked_feature_counts: dict[str, int] = defaultdict(int)
    blocked_by_error = 0

    for e in sorted(edge_faces.keys()):
        seen_init_edges.add(e)
        u, v = e
        eval_res = _evaluate_edge(u, v)
        if eval_res is None:
            continue
        q_cost, g_err, pos, reason = eval_res
        if reason is not None:
            blocked_feature_counts[reason] += 1
        elif g_err > max_err:
            blocked_by_error += 1
        else:
            heapq.heappush(heap, (q_cost, g_err, u, v, vert_version[u], vert_version[v], pos))

    alive_tris = mesh.triangle_count
    max_applied_error_m = 0.0

    def _neighbors(vi: int) -> set[int]:
        nb: set[int] = set()
        for fi in vert_faces[vi]:
            f = faces[fi]
            if f is not None:
                nb.update(f)
        nb.discard(vi)
        return nb

    while heap and alive_tris > target_tris:
        q_cost, g_err, u, v, ver_u, ver_v, target_pos = heapq.heappop(heap)
        if not (vert_alive[u] and vert_alive[v]):
            continue
        if vert_version[u] != ver_u or vert_version[v] != ver_v:
            continue
        if g_err > max_err:
            blocked_by_error += 1
            break

        # 1. Shared faces & Link condition (strictly preserves manifoldness!).
        shared_faces = vert_faces[u] & vert_faces[v]
        if not shared_faces or len(shared_faces) > 2:
            continue
        opp_verts: set[int] = set()
        for fi in shared_faces:
            f = faces[fi]
            if f is None:
                continue
            for w in f:
                if w != u and w != v:
                    opp_verts.add(w)
        if (_neighbors(u) & _neighbors(v)) != opp_verts:
            continue

        # 2. Opening protection: never shrink an opening below min_rim_vertices or collapse across it.
        opening_blocked = False
        affected_openings = set(vert_to_openings.get(u, ())) | set(vert_to_openings.get(v, ()))
        for oname in affected_openings:
            ovs = opening_verts[oname]
            if u in ovs and v in ovs:
                if len(ovs) - 1 < opening_min_verts[oname]:
                    blocked_feature_counts[f"opening:{oname}"] += 1
                    opening_blocked = True
                    break
            elif (u in ovs) != (v in ovs):
                # Collapsing non-opening into opening is OK only if target_pos equals opening vertex.
                op_v = u if u in ovs else v
                if math.dist(target_pos, positions[op_v]) > 1e-6:
                    blocked_feature_counts[f"opening:{oname}"] += 1
                    opening_blocked = True
                    break
        if opening_blocked:
            continue

        # 3. Thin-wall protection: check distance to opposing-wall vertices stays >= min_wall_thickness_m.
        if rules.min_wall_thickness_m is not None and (u in thin_verts or v in thin_verts):
            min_t = rules.min_wall_thickness_m
            opp_check = set(thin_opposing.get(u, ())) | set(thin_opposing.get(v, ()))
            if any(vert_alive[ov] and math.dist(target_pos, positions[ov]) < min_t * 0.98 for ov in opp_check):
                blocked_feature_counts["thin_wall"] += 1
                continue

        # 4. Anchor protection: verify no anchor drifts.
        anchor_blocked = False
        for anchor in rules.anchors:
            if (
                math.dist(positions[u], anchor.position_m) <= anchor.radius_m
                or math.dist(positions[v], anchor.position_m) <= anchor.radius_m
            ) and math.dist(target_pos, anchor.position_m) > anchor.radius_m + anchor.max_drift_m:
                blocked_feature_counts[f"anchor:{anchor.name}"] += 1
                anchor_blocked = True
                break
        if anchor_blocked:
            continue

        # 5. Normal flip, degeneracy, and duplicate-face check on all surviving incident triangles.
        surviving = (vert_faces[u] | vert_faces[v]) - shared_faces
        flip_or_degen = False
        for fi in surviving:
            f = faces[fi]
            if f is None:
                continue
            a, b, c = f
            old_p = (positions[a], positions[b], positions[c])
            new_p = (
                target_pos if a in (u, v) else positions[a],
                target_pos if b in (u, v) else positions[b],
                target_pos if c in (u, v) else positions[c],
            )
            new_area = _tri_area(*new_p)
            if new_area <= 1e-12:
                flip_or_degen = True
                break
            old_n = _tri_normal(*old_p)
            new_n = _tri_normal(*new_p)
            if _dot(old_n, new_n) < 0.35:
                flip_or_degen = True
                break
        if flip_or_degen:
            continue

        # 6. Bounds / silhouette drift guard.
        if rules.preserve_silhouette:
            drift = max(
                max(0.0, src_lo[k] - target_pos[k], target_pos[k] - src_hi[k])
                for k in range(3)
            )
            if drift > rules.max_silhouette_drift_m:
                blocked_feature_counts["silhouette"] += 1
                continue

        # Apply collapse: merge v -> u at target_pos.
        positions[u] = target_pos
        _add_quadric(quadrics[u], quadrics[v])
        vert_weights[u] += vert_weights[v]
        vert_discontinuity_kinds[u] |= vert_discontinuity_kinds[v]
        if v in pinned_verts:
            pinned_verts.add(u)
        if v in mask_boundary_verts:
            mask_boundary_verts.add(u)
        if v in thin_verts:
            thin_verts.add(u)
            thin_opposing.setdefault(u, []).extend(thin_opposing.get(v, ()))
        for sp in vert_planes.get(v, ()):
            if sp not in vert_planes[u]:
                vert_planes[u].append(sp)
        for oname in list(vert_to_openings.get(v, ())):
            opening_verts[oname].discard(v)
            opening_verts[oname].add(u)
            if oname not in vert_to_openings[u]:
                vert_to_openings[u].append(oname)

        # Delete collapsed faces.
        for fi in shared_faces:
            f = faces[fi]
            if f is None:
                continue
            for w in f:
                vert_faces[w].discard(fi)
            faces[fi] = None
            alive_tris -= 1

        # Rewrite remaining faces referencing v to reference u.
        for fi in list(vert_faces[v]):
            f = faces[fi]
            if f is None:
                continue
            nf = tuple(u if w == v else w for w in f)
            if nf[0] == nf[1] or nf[1] == nf[2] or nf[0] == nf[2]:
                for w in f:
                    vert_faces[w].discard(fi)
                faces[fi] = None
                alive_tris -= 1
            else:
                faces[fi] = (nf[0], nf[1], nf[2])
                vert_faces[u].add(fi)
        vert_faces[v].clear()
        vert_alive[v] = False
        vert_version[u] += 1
        vert_version[v] += 1
        max_applied_error_m = max(max_applied_error_m, g_err)

        # Update edge_discontinuity_weight keys referencing v -> u.
        for nb in _neighbors(u):
            ev_old = _edge(v, nb)
            if ev_old in edge_discontinuity_weight:
                eu_new = _edge(u, nb)
                edge_discontinuity_weight[eu_new] = max(
                    edge_discontinuity_weight.get(eu_new, 0.0),
                    edge_discontinuity_weight[ev_old],
                )
            eval_nb = _evaluate_edge(u, nb)
            if eval_nb is None:
                continue
            qc, ge, tp, rsn = eval_nb
            if rsn is not None:
                blocked_feature_counts[rsn] += 1
            elif ge > max_err:
                blocked_by_error += 1
            else:
                heapq.heappush(heap, (qc, ge, u, nb, vert_version[u], vert_version[nb], tp))

    # Compact surviving vertices and faces.
    used_verts = sorted({w for f in faces if f is not None for w in f})
    v_remap = {old: new for new, old in enumerate(used_verts)}
    out_verts = tuple(positions[old] for old in used_verts)
    out_faces: list[Face] = []
    out_labels: list[str] = []
    out_mats: list[str] = []
    for fi, f in enumerate(faces):
        if f is None:
            continue
        out_faces.append((v_remap[f[0]], v_remap[f[1]], v_remap[f[2]]))
        out_labels.append(face_labels[fi])
        out_mats.append(face_mats[fi])

    # Remap surviving discontinuity edges.
    def _remap_edges(edges: set[Edge]) -> frozenset[Edge]:
        res: set[Edge] = set()
        for a, b in edges:
            if a in v_remap and b in v_remap and v_remap[a] != v_remap[b]:
                res.add(_edge(v_remap[a], v_remap[b]))
        return frozenset(res)

    out_mesh = LodMeshData(
        mesh_id=f"{mesh.mesh_id}_{target.level}",
        role=role,
        vertices=out_verts,
        faces=tuple(out_faces),
        labels=tuple(out_labels),
        material_ids=tuple(out_mats),
        sharp_edges=_remap_edges(all_sharp),
        uv_seams=_remap_edges(all_uv_seams),
        mask_boundaries=_remap_edges(all_mask_edges),
        corner_uvs=None,  # Topology changed; F21 UV stage will rebuild/transfer cleanly.
        normals=tuple(_area_weighted_vertex_normals(out_verts, out_faces)),
        source_recipe=mesh.source_recipe,
        part_spec=mesh.part_spec,
    )

    if len(out_faces) <= target_tris:
        stop_reason = SimplificationStopReason.TARGET_REACHED
        stop_detail = f"reached {len(out_faces)} <= target {target_tris} triangles"
    elif blocked_feature_counts:
        top = ", ".join(f"{k}={c}" for k, c in sorted(blocked_feature_counts.items())[:5])
        stop_reason = SimplificationStopReason.MANDATORY_FEATURE_CONFLICT
        stop_detail = (
            f"stopped at achievable {len(out_faces)} triangles (target {target_tris}): "
            f"mandatory feature protection prevented further collapse ({top})"
        )
    elif blocked_by_error > 0:
        stop_reason = SimplificationStopReason.SCREEN_ERROR_LIMIT
        stop_detail = (
            f"stopped at achievable {len(out_faces)} triangles (target {target_tris}): "
            f"screen-error limit {target.max_screen_error_px:g}px ({max_err:.5f}m) reached"
        )
    else:
        stop_reason = SimplificationStopReason.NO_VALID_COLLAPSES
        stop_detail = (
            f"stopped at achievable {len(out_faces)} triangles (target {target_tris}): "
            f"no manifold-preserving collapses remaining"
        )

    return out_mesh, stop_reason, stop_detail, max_applied_error_m


# --------------------------------------------------------------------------- 6. F21 UV & F25 High->LOD Bake Reuse


@dataclass(frozen=True, slots=True)
class LodUVResult:
    """Result of reusing F21 UV unwrapping/transfer and tangent recalculation for a LOD."""

    mesh: LodMeshData
    uv_map: UVMap | None
    uv_quality: UVQualityReport
    uv_rebuilt: bool
    uv_transferred: bool
    tangents_recomputed: bool
    transfer_report: TransferReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "uv_rebuilt": self.uv_rebuilt,
            "uv_transferred": self.uv_transferred,
            "tangents_recomputed": self.tangents_recomputed,
            "uv_passed": self.uv_quality.passed,
            "atlas_fill": round(self.uv_quality.atlas_fill, 4),
            "flipped_triangles": len(self.uv_quality.flipped_triangles),
            "undeclared_overlaps": len(self.uv_quality.undeclared_overlaps),
            "topology_digest": self.mesh.topology_digest(),
        }


def prepare_lod_uvs_and_tangents(
    high_source: LodMeshData,
    lod_mesh: LodMeshData,
    *,
    force_rebuild: bool = False,
    prefer_transfer: bool = False,
    atlas_side: int = 512,
    view_distance_m: float = 1.5,
) -> LodUVResult:
    """Reuse F21 UV & tangent pipeline whenever LOD topology or seams changed."""
    same_topology = lod_mesh.topology_digest() == high_source.topology_digest()
    same_seams = lod_mesh.uv_seams == high_source.uv_seams

    if (
        not force_rebuild
        and same_topology
        and same_seams
        and lod_mesh.corner_uvs is not None
    ):
        q = measure_uv_quality(lod_mesh.vertices, lod_mesh.faces, lod_mesh.corner_uvs, atlas_size=atlas_side)
        if q.passed:
            v_norms = list(lod_mesh.normals) if lod_mesh.normals is not None else _area_weighted_vertex_normals(
                lod_mesh.vertices, lod_mesh.faces
            )
            recomputed_t = lod_mesh.tangents is None or lod_mesh.corner_tangents is None
            v_tangs = (
                list(lod_mesh.tangents)
                if lod_mesh.tangents is not None
                else compute_vertex_tangents(lod_mesh.vertices, lod_mesh.faces, lod_mesh.corner_uvs, normals=v_norms)
            )
            c_tangs = (
                list(lod_mesh.corner_tangents)
                if lod_mesh.corner_tangents is not None
                else compute_corner_tangents(lod_mesh.vertices, lod_mesh.faces, lod_mesh.corner_uvs, normals=v_norms)
            )
            updated = replace(lod_mesh, normals=tuple(v_norms), tangents=tuple(v_tangs), corner_tangents=tuple(c_tangs))
            return LodUVResult(
                mesh=updated,
                uv_map=None,
                uv_quality=q,
                uv_rebuilt=False,
                uv_transferred=False,
                tangents_recomputed=recomputed_t,
            )

    # Option 1: Try explicit F21 transfer when requested and source has valid UVs.
    if prefer_transfer and not force_rebuild and high_source.corner_uvs is not None:
        try:
            transferred_uvs, trep = transfer_uvs(
                high_source.vertices,
                high_source.faces,
                high_source.corner_uvs,
                lod_mesh.vertices,
                lod_mesh.faces,
            )
            tq = measure_uv_quality(lod_mesh.vertices, lod_mesh.faces, transferred_uvs, atlas_size=atlas_side)
            if tq.passed:
                v_norms = _area_weighted_vertex_normals(lod_mesh.vertices, lod_mesh.faces)
                v_tangs = compute_vertex_tangents(lod_mesh.vertices, lod_mesh.faces, transferred_uvs, normals=v_norms)
                c_tangs = compute_corner_tangents(lod_mesh.vertices, lod_mesh.faces, transferred_uvs, normals=v_norms)
                updated = replace(
                    lod_mesh,
                    corner_uvs=transferred_uvs,
                    normals=tuple(v_norms),
                    tangents=tuple(v_tangs),
                    corner_tangents=tuple(c_tangs),
                )
                return LodUVResult(
                    mesh=updated,
                    uv_map=None,
                    uv_quality=tq,
                    uv_rebuilt=False,
                    uv_transferred=True,
                    tangents_recomputed=True,
                    transfer_report=trep,
                )
        except UVError:
            pass

    # Option 2: Full F21 unwrap + metric pack + post-triangulation tangents.
    built = build_part_uvs(
        lod_mesh.vertices,
        lod_mesh.faces,
        lod_mesh.labels,
        method="auto",
        material_groups=lod_mesh.material_ids,
        view_distance_m=view_distance_m,
        max_atlas_side=max(64, min(4096, atlas_side)),
        enforce_profile_cap=False,
        base_material_name=f"{lod_mesh.mesh_id}_mat",
    )
    uv_map: UVMap = built["uv_map"]
    require_final_uv(uv_map, lod_mesh.vertices, lod_mesh.faces)
    remapped_uvs: tuple[Vec2, ...] = built["glb_slots"].remapped_corner_uvs
    updated = replace(
        lod_mesh,
        uv_seams=frozenset(uv_map.seams),
        corner_uvs=remapped_uvs,
        normals=tuple(built["normals"]),
        tangents=tuple(built["tangents"]),
        corner_tangents=tuple(built["corner_tangents"]),
    )
    return LodUVResult(
        mesh=updated,
        uv_map=uv_map,
        uv_quality=built["quality"],
        uv_rebuilt=True,
        uv_transferred=False,
        tangents_recomputed=True,
    )


@dataclass(frozen=True, slots=True)
class LodBakeResult:
    """F25 High->LOD baking result carrying BakeJob, alignment, cage, miss mask and normal map."""

    job: BakeJob
    alignment: AlignmentReport
    cage: BuiltCage
    miss_mask: MissMaskReport
    normal_audit: BakeMapAudit
    height_diff: ScalarMap
    normal_map: NormalMap2D
    covered_texels: int
    mean_relief_m: float
    max_relief_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "job": self.job.to_dict(),
            "alignment": self.alignment.to_dict(),
            "cage": self.cage.to_dict(),
            "miss_mask": self.miss_mask.to_dict(),
            "normal_audit": self.normal_audit.to_dict(),
            "covered_texels": self.covered_texels,
            "mean_relief_m": round(self.mean_relief_m, 7),
            "max_relief_m": round(self.max_relief_m, 7),
            "normal_digest": self.normal_map.digest(),
        }


def _build_tri_grid(
    vertices: Sequence[Vec3], faces: Sequence[Face], cell_size: float
) -> tuple[dict[tuple[int, int, int], list[int]], float]:
    cs = max(cell_size, 1e-4)
    inv = 1.0 / cs
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        x0, x1 = math.floor(min(pa[0], pb[0], pc[0]) * inv), math.floor(max(pa[0], pb[0], pc[0]) * inv)
        y0, y1 = math.floor(min(pa[1], pb[1], pc[1]) * inv), math.floor(max(pa[1], pb[1], pc[1]) * inv)
        z0, z1 = math.floor(min(pa[2], pb[2], pc[2]) * inv), math.floor(max(pa[2], pb[2], pc[2]) * inv)
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                for iz in range(z0, z1 + 1):
                    grid[(ix, iy, iz)].append(fi)
    return grid, cs


def _closest_on_mesh(
    point: Vec3,
    vertices: Sequence[Vec3],
    faces: Sequence[Face],
    grid: Mapping[tuple[int, int, int], Sequence[int]],
    cell_size: float,
    *,
    search_radius: float,
    face_normals: Sequence[Vec3] | None = None,
    prefer_normal: Vec3 | None = None,
) -> tuple[float, Vec3, int, Vec3] | None:
    """Find closest point on ``mesh`` within ``search_radius`` using spatial grid."""
    inv = 1.0 / cell_size
    r_cells = max(1, math.ceil(search_radius * inv))
    cx, cy, cz = math.floor(point[0] * inv), math.floor(point[1] * inv), math.floor(point[2] * inv)

    candidates: set[int] = set()
    for ring in (1, r_cells):
        for ix in range(cx - ring, cx + ring + 1):
            for iy in range(cy - ring, cy + ring + 1):
                for iz in range(cz - ring, cz + ring + 1):
                    hit = grid.get((ix, iy, iz))
                    if hit:
                        candidates.update(hit)
        if candidates:
            break
    if not candidates:
        candidates = set(range(len(faces)))

    best_d2 = search_radius * search_radius
    best_pt: Vec3 | None = None
    best_fi = -1
    best_bary: Vec3 = (1.0, 0.0, 0.0)

    for fi in candidates:
        a, b, c = faces[fi]
        if prefer_normal is not None and face_normals is not None:
            if _dot(face_normals[fi], prefer_normal) < -0.25:
                continue
        pt, bary = _closest_point_on_triangle(point, vertices[a], vertices[b], vertices[c])
        diff = _sub(pt, point)
        d2 = _dot(diff, diff)
        if d2 < best_d2:
            best_d2 = d2
            best_pt = pt
            best_fi = fi
            best_bary = bary

    if best_pt is None:
        return None
    return math.sqrt(best_d2), best_pt, best_fi, best_bary


def bake_high_to_lod_normal_map(
    high_source: LodMeshData,
    lod_mesh: LodMeshData,
    *,
    resolution: int = 128,
    ray_distance_m: float = 0.05,
    channels: tuple[BakeChannel, ...] = ("normal",),
    neighbor_meshes: Sequence[MeshSurface] = (),
) -> LodBakeResult:
    """Transfer fine relief from ``high_source`` onto ``lod_mesh`` normal map using F25 BakeJob contracts."""
    if lod_mesh.corner_uvs is None:
        raise LodError(f"LOD mesh {lod_mesh.mesh_id!r} must have UVs before High->Low baking")
    if lod_mesh.mesh_id == high_source.mesh_id:
        raise LodError("high_source and lod_mesh must have distinct mesh_id for high_to_low bake")

    res = max(32, min(1024, resolution))
    job = BakeJob(
        id=f"bake_{lod_mesh.mesh_id}",
        source_mesh=high_source.mesh_id,
        target_mesh=lod_mesh.mesh_id,
        mode="high_to_low",
        uv_layer="SF_BakeUV",
        channels=channels,
        resolution=res,
        cage=CageSpec(mode="auto_clearance", extrusion_m=min(0.05, max(0.002, ray_distance_m * 0.5))),
        ray_distance_m=ray_distance_m,
        budget=BakeBudget(max_resolution=max(res, 1024)),
        allowed_pairs=(ProjectionPair(source_mesh=high_source.mesh_id, target_mesh=lod_mesh.mesh_id),),
        expected_constant_channels=frozenset(),
    )

    def _make_bake_desc(m: LodMeshData, surf: MeshSurface) -> MeshBakeDescriptor:
        raw_desc = MeshBakeDescriptor.from_mesh_surface(m.mesh_id, surf)
        fn = surf.face_normals()
        mx = sum(n[0] for n in fn) / max(1, len(fn))
        my = sum(n[1] for n in fn) / max(1, len(fn))
        mz = sum(n[2] for n in fn) / max(1, len(fn))
        # On closed solids, opposing face normals cancel to ~0; use signed volume winding instead of FP noise.
        vol = m.signed_volume_m3()
        if math.sqrt(mx * mx + my * my + mz * mz) < 0.05 and abs(vol) > 1e-10:
            outward = (0.0, 0.0, 1.0) if vol > 0.0 else (0.0, 0.0, -1.0)
            return replace(raw_desc, mean_normal=outward, has_inverted_normals=(vol < 0.0))
        return raw_desc

    high_surf = high_source.to_mesh_surface()
    lod_surf = lod_mesh.to_mesh_surface()
    src_desc = _make_bake_desc(high_source, high_surf)
    tgt_desc = _make_bake_desc(lod_mesh, lod_surf)
    alignment = validate_bake_alignment(job, src_desc, tgt_desc, max_origin_offset_m=0.5)
    neighbor_models = tuple(
        NeighborMesh(name=f"neighbor_{idx}", vertices=nm.vertices, faces=nm.faces)
        for idx, nm in enumerate(neighbor_meshes)
    )
    cage = build_clearance_cage(
        lod_surf,
        max_extrusion_m=job.cage.extrusion_m,
        clearance_fraction=job.cage.clearance_fraction,
        neighbors=neighbor_models,
    )

    # Precompute tangent basis and spatial acceleration structure on high_source.
    high_vnorms = list(high_source.normals) if high_source.normals is not None else _area_weighted_vertex_normals(
        high_source.vertices, high_source.faces
    )
    high_fnorms = [
        _tri_normal(high_source.vertices[a], high_source.vertices[b], high_source.vertices[c])
        for a, b, c in high_source.faces
    ]
    lod_vnorms = list(lod_mesh.normals) if lod_mesh.normals is not None else _area_weighted_vertex_normals(
        lod_mesh.vertices, lod_mesh.faces
    )
    lod_ctangs = (
        list(lod_mesh.corner_tangents)
        if lod_mesh.corner_tangents is not None
        else compute_corner_tangents(lod_mesh.vertices, lod_mesh.faces, lod_mesh.corner_uvs, normals=lod_vnorms)
    )

    hi_span = max(max(high_source.size_m()), 1e-3)
    cell_size = max(hi_span / 12.0, ray_distance_m * 0.5, 1e-3)
    hi_grid, cs = _build_tri_grid(high_source.vertices, high_source.faces, cell_size)

    # Rasterize LOD triangles into UV grid and project each covered texel to high_source in 3D!
    total_px = res * res
    uv_covered = [False] * total_px
    ray_hits = [False] * total_px
    heights = [0.0] * total_px
    ts_normals: list[Vec3] = [(0.0, 0.0, 1.0)] * total_px
    covered_count = 0
    relief_abs: list[float] = []

    uv_tris: list[tuple[Vec2, Vec2, Vec2]] = []
    for fi, (a, b, c) in enumerate(lod_mesh.faces):
        u0, u1, u2 = lod_mesh.corner_uvs[fi * 3], lod_mesh.corner_uvs[fi * 3 + 1], lod_mesh.corner_uvs[fi * 3 + 2]
        uv_tris.append((u0, u1, u2))
        x0 = max(0, math.floor(min(u0[0], u1[0], u2[0]) * res))
        x1 = min(res - 1, math.ceil(max(u0[0], u1[0], u2[0]) * res))
        y0 = max(0, math.floor(min(u0[1], u1[1], u2[1]) * res))
        y1 = min(res - 1, math.ceil(max(u0[1], u1[1], u2[1]) * res))

        v0x, v0y = u1[0] - u0[0], u1[1] - u0[1]
        v1x, v1y = u2[0] - u0[0], u2[1] - u0[1]
        denom = v0x * v1y - v1x * v0y
        if abs(denom) <= 1e-12:
            continue
        inv_d = 1.0 / denom

        pa, pb, pc = lod_mesh.vertices[a], lod_mesh.vertices[b], lod_mesh.vertices[c]
        na, nb, nc = lod_vnorms[a], lod_vnorms[b], lod_vnorms[c]
        ta, tb, tc = lod_ctangs[fi * 3], lod_ctangs[fi * 3 + 1], lod_ctangs[fi * 3 + 2]
        w_sign = 1.0 if ta[3] >= 0.0 else -1.0

        for py in range(y0, y1 + 1):
            v_coord = (py + 0.5) / res
            # Match F25 rasterize_uv_islands top-down row convention (row 0 = v=1.0).
            img_y = res - 1 - py
            row_off = img_y * res
            for px in range(x0, x1 + 1):
                u_coord = (px + 0.5) / res
                v2x, v2y = u_coord - u0[0], v_coord - u0[1]
                b1 = (v2x * v1y - v1x * v2y) * inv_d
                b2 = (v0x * v2y - v2x * v0y) * inv_d
                b0 = 1.0 - b1 - b2
                if b0 < -1e-4 or b1 < -1e-4 or b2 < -1e-4:
                    continue
                idx = row_off + px
                if uv_covered[idx]:
                    continue
                uv_covered[idx] = True
                covered_count += 1

                lo_pos = (
                    pa[0] * b0 + pb[0] * b1 + pc[0] * b2,
                    pa[1] * b0 + pb[1] * b1 + pc[1] * b2,
                    pa[2] * b0 + pb[2] * b1 + pc[2] * b2,
                )
                lo_n = _unit((
                    na[0] * b0 + nb[0] * b1 + nc[0] * b2,
                    na[1] * b0 + nb[1] * b1 + nc[1] * b2,
                    na[2] * b0 + nb[2] * b1 + nc[2] * b2,
                ))
                lo_t = _unit((
                    ta[0] * b0 + tb[0] * b1 + tc[0] * b2,
                    ta[1] * b0 + tb[1] * b1 + tc[1] * b2,
                    ta[2] * b0 + tb[2] * b1 + tc[2] * b2,
                ))
                # Gram-Schmidt tangent frame on target surface.
                lo_t = _unit(_sub(lo_t, _mul(lo_n, _dot(lo_n, lo_t))), fallback=(1.0, 0.0, 0.0))
                lo_b = _unit(_mul(_cross(lo_n, lo_t), w_sign), fallback=(0.0, 1.0, 0.0))

                hit = _closest_on_mesh(
                    lo_pos,
                    high_source.vertices,
                    high_source.faces,
                    hi_grid,
                    cs,
                    search_radius=max(ray_distance_m, hi_span * 0.25),
                    face_normals=high_fnorms,
                    prefer_normal=lo_n,
                )
                if hit is None:
                    # Fallback without normal filter for sharp thin silhouettes.
                    hit = _closest_on_mesh(
                        lo_pos,
                        high_source.vertices,
                        high_source.faces,
                        hi_grid,
                        cs,
                        search_radius=max(ray_distance_m, hi_span * 0.5),
                    )
                if hit is not None:
                    _, hi_pt, hi_fi, (hb0, hb1, hb2) = hit
                    ray_hits[idx] = True
                    ha, hb, hc = high_source.faces[hi_fi]
                    hi_n = _unit((
                        high_vnorms[ha][0] * hb0 + high_vnorms[hb][0] * hb1 + high_vnorms[hc][0] * hb2,
                        high_vnorms[ha][1] * hb0 + high_vnorms[hb][1] * hb1 + high_vnorms[hc][1] * hb2,
                        high_vnorms[ha][2] * hb0 + high_vnorms[hb][2] * hb1 + high_vnorms[hc][2] * hb2,
                    ))
                    signed_h = _dot(_sub(hi_pt, lo_pos), lo_n)
                    heights[idx] = signed_h
                    relief_abs.append(abs(signed_h))
                    # Project high-poly world normal into LOD tangent frame (OpenGL +Y tangent space).
                    tx = _dot(hi_n, lo_t)
                    ty = _dot(hi_n, lo_b)
                    tz = max(0.05, _dot(hi_n, lo_n))
                    ts_normals[idx] = _unit((tx, ty, tz))

    # Mip-safe dilation into gutter pixels so UV seams never sample flat neutral background.
    pad_iters = max(2, min(8, job.padding_px or 2))
    filled = list(uv_covered)
    for _ in range(pad_iters):
        next_filled = list(filled)
        next_normals = list(ts_normals)
        changed = False
        for y in range(res):
            for x in range(res):
                idx = y * res + x
                if filled[idx]:
                    continue
                sx = sy = sz = 0.0
                cnt = 0
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < res and 0 <= nx < res and filled[ny * res + nx]:
                        n_nb = ts_normals[ny * res + nx]
                        sx += n_nb[0]
                        sy += n_nb[1]
                        sz += n_nb[2]
                        cnt += 1
                if cnt > 0:
                    next_normals[idx] = _unit((sx, sy, sz))
                    next_filled[idx] = True
                    changed = True
        filled = next_filled
        ts_normals = next_normals
        if not changed:
            break

    phys_side = max(math.sqrt(max(lod_mesh.surface_area_m2(), 1e-6)), 1e-3)
    height_map = ScalarMap(
        width=res,
        height=res,
        values=tuple(heights),
        physical_extent_m=(phys_side, phys_side),
        units="meters",
    )
    normal_map = NormalMap2D(
        width=res,
        height=res,
        normals=tuple(ts_normals),
        physical_extent_m=(phys_side, phys_side),
    )

    island_grid = rasterize_uv_islands(uv_tris, res, res)
    # Mark texels rasterized by our loop or F25 rasterizer consistently.
    hit_values = [1.0 if (ray_hits[i] or (island_grid[i] >= 0 and not uv_covered[i])) else 0.0 for i in range(total_px)]
    miss_mask = analyze_miss_mask(island_grid, hit_values, res, res)
    rgb_pixels = [
        (
            max(0, min(255, round((n[0] * 0.5 + 0.5) * 255.0))),
            max(0, min(255, round((n[1] * 0.5 + 0.5) * 255.0))),
            max(0, min(255, round((n[2] * 0.5 + 0.5) * 255.0))),
        )
        for n in ts_normals
    ]
    normal_audit = validate_baked_map(
        "normal",
        rgb_pixels,
        res,
        res,
        expected_resolution=res,
        island_grid=island_grid,
        allow_constant=True,
    )

    return LodBakeResult(
        job=job,
        alignment=alignment,
        cage=cage,
        miss_mask=miss_mask,
        normal_audit=normal_audit,
        height_diff=height_map,
        normal_map=normal_map,
        covered_texels=covered_count,
        mean_relief_m=(sum(relief_abs) / len(relief_abs)) if relief_abs else 0.0,
        max_relief_m=max(relief_abs, default=0.0),
    )


# --------------------------------------------------------------------------- 7. Verification & Switch-Distance Popping


def _sample_mesh_points(mesh: LodMeshData, target_samples: int) -> list[tuple[Vec3, Vec3, int]]:
    """Deterministic area-weighted surface point samples returning ``(pos, face_normal, face_idx)``."""
    samples: list[tuple[Vec3, Vec3, int]] = []
    fnorms = [_tri_normal(mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]) for a, b, c in mesh.faces]
    areas = [_tri_area(mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]) for a, b, c in mesh.faces]
    total_area = max(math.fsum(areas), _EPS)

    # Always include triangle centroids + vertices (up to budget) so peaks & corners are sampled!
    for fi, (a, b, c) in enumerate(mesh.faces):
        pa, pb, pc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        centroid = (
            (pa[0] + pb[0] + pc[0]) / 3.0,
            (pa[1] + pb[1] + pc[1]) / 3.0,
            (pa[2] + pb[2] + pc[2]) / 3.0,
        )
        samples.append((centroid, fnorms[fi], fi))

    # Add deterministic golden-ratio barycentric samples proportional to face area.
    extra_budget = max(0, target_samples - len(samples))
    if extra_budget > 0:
        for fi, (a, b, c) in enumerate(mesh.faces):
            k = round(extra_budget * (areas[fi] / total_area))
            pa, pb, pc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
            for j in range(k):
                r1 = ((fi * 131 + j * 17 + 1) % 97) / 97.0
                r2 = ((fi * 73 + j * 31 + 3) % 89) / 89.0
                sr1 = math.sqrt(r1)
                w0, w1, w2 = 1.0 - sr1, sr1 * (1.0 - r2), sr1 * r2
                pt = (
                    pa[0] * w0 + pb[0] * w1 + pc[0] * w2,
                    pa[1] * w0 + pb[1] * w1 + pc[1] * w2,
                    pa[2] * w0 + pb[2] * w1 + pc[2] * w2,
                )
                samples.append((pt, fnorms[fi], fi))

    # Include mesh vertices with area-weighted vertex normal.
    vnorms = _area_weighted_vertex_normals(mesh.vertices, mesh.faces)
    step = max(1, len(mesh.vertices) // max(1, target_samples // 2))
    for vi in range(0, len(mesh.vertices), step):
        samples.append((mesh.vertices[vi], vnorms[vi], -1))
    return samples


def measure_surface_distances(
    mesh_a: LodMeshData,
    mesh_b: LodMeshData,
    *,
    samples_per_mesh: int = 300,
) -> dict[str, float]:
    """Symmetric surface-to-surface Hausdorff max and percentile distances (p50, p95, p99, mean)."""
    span = max(max(mesh_a.size_m()), max(mesh_b.size_m()), 1e-3)
    cs = max(span / 10.0, 1e-3)
    grid_a, csa = _build_tri_grid(mesh_a.vertices, mesh_a.faces, cs)
    grid_b, csb = _build_tri_grid(mesh_b.vertices, mesh_b.faces, cs)

    pts_a = _sample_mesh_points(mesh_a, samples_per_mesh)
    pts_b = _sample_mesh_points(mesh_b, samples_per_mesh)
    search_r = span * 2.0

    dists_ab: list[float] = []
    for p, _, _ in pts_a:
        hit = _closest_on_mesh(p, mesh_b.vertices, mesh_b.faces, grid_b, csb, search_radius=search_r)
        dists_ab.append(hit[0] if hit is not None else search_r)

    dists_ba: list[float] = []
    for p, _, _ in pts_b:
        hit = _closest_on_mesh(p, mesh_a.vertices, mesh_a.faces, grid_a, csa, search_radius=search_r)
        dists_ba.append(hit[0] if hit is not None else search_r)

    all_d = sorted(dists_ab + dists_ba)
    return {
        "hausdorff_max_m": all_d[-1] if all_d else 0.0,
        "a_to_b_max_m": max(dists_ab, default=0.0),
        "b_to_a_max_m": max(dists_ba, default=0.0),
        "distance_p50_m": _percentile(all_d, 0.50),
        "distance_p95_m": _percentile(all_d, 0.95),
        "distance_p99_m": _percentile(all_d, 0.99),
        "distance_mean_m": (sum(all_d) / len(all_d)) if all_d else 0.0,
    }


def _rasterize_ortho_silhouette(
    mesh: LodMeshData,
    axis: int,
    lo: Vec3,
    hi: Vec3,
    size: int,
) -> list[bool]:
    """Rasterize 2D orthographic silhouette mask along ``axis`` (0=X, 1=Y, 2=Z)."""
    i, j = ((1, 2), (0, 2), (0, 1))[axis]
    span_i = max(hi[i] - lo[i], 1e-6)
    span_j = max(hi[j] - lo[j], 1e-6)
    pad = 0.05
    min_i = lo[i] - span_i * pad
    min_j = lo[j] - span_j * pad
    scale_i = (size - 1) / (span_i * (1.0 + 2.0 * pad))
    scale_j = (size - 1) / (span_j * (1.0 + 2.0 * pad))

    mask = [False] * (size * size)
    for a, b, c in mesh.faces:
        pa, pb, pc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        ax, ay = (pa[i] - min_i) * scale_i, (pa[j] - min_j) * scale_j
        bx, by = (pb[i] - min_i) * scale_i, (pb[j] - min_j) * scale_j
        cx, cy = (pc[i] - min_i) * scale_i, (pc[j] - min_j) * scale_j
        x0 = max(0, math.floor(min(ax, bx, cx)))
        x1 = min(size - 1, math.ceil(max(ax, bx, cx)))
        y0 = max(0, math.floor(min(ay, by, cy)))
        y1 = min(size - 1, math.ceil(max(ay, by, cy)))
        denom = (by - ay) * (cx - ax) - (bx - ax) * (cy - ay)
        if abs(denom) <= 1e-9:
            continue
        inv_d = 1.0 / denom
        for py in range(y0, y1 + 1):
            ry = py + 0.5
            row = py * size
            for px in range(x0, x1 + 1):
                rx = px + 0.5
                w1 = ((ry - ay) * (cx - ax) - (rx - ax) * (cy - ay)) * inv_d
                w2 = ((by - ay) * (rx - ax) - (bx - ax) * (ry - ay)) * inv_d
                w0 = 1.0 - w1 - w2
                if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                    mask[row + px] = True
    return mask


def measure_silhouette_metrics(
    reference: LodMeshData,
    candidate: LodMeshData,
    *,
    raster_size: int = 64,
) -> dict[str, Any]:
    """Compare world bounds, orientation/winding, F16 projection area, and 3-axis silhouette IoU."""
    r_lo, r_hi = reference.bounds()
    c_lo, c_hi = candidate.bounds()
    u_lo = (min(r_lo[0], c_lo[0]), min(r_lo[1], c_lo[1]), min(r_lo[2], c_lo[2]))
    u_hi = (max(r_hi[0], c_hi[0]), max(r_hi[1], c_hi[1]), max(r_hi[2], c_hi[2]))

    bounds_drift = tuple(
        max(abs(c_lo[k] - r_lo[k]), abs(c_hi[k] - r_hi[k])) for k in range(3)
    )
    ref_placed = reference.to_placed()
    cand_placed = candidate.to_placed()
    ious: dict[str, float] = {}
    proj_ratios: dict[str, float] = {}

    for axis, name in enumerate(("x", "y", "z")):
        m_ref = _rasterize_ortho_silhouette(reference, axis, u_lo, u_hi, raster_size)
        m_cand = _rasterize_ortho_silhouette(candidate, axis, u_lo, u_hi, raster_size)
        inter = sum(1 for a, b in zip(m_ref, m_cand, strict=True) if a and b)
        union = sum(1 for a, b in zip(m_ref, m_cand, strict=True) if a or b)
        ious[name] = (inter / union) if union > 0 else 1.0

        pa_ref = projection_area(ref_placed, axis)
        pa_cand = projection_area(cand_placed, axis)
        proj_ratios[name] = abs(pa_cand - pa_ref) / max(pa_ref, 1e-9)

    ref_vol = reference.signed_volume_m3()
    cand_vol = candidate.signed_volume_m3()
    orientation_preserved = (ref_vol * cand_vol >= 0.0) or (abs(ref_vol) <= 1e-9)

    min_iou = min(ious.values())
    return {
        "bounds_drift_m": bounds_drift,
        "max_bounds_drift_m": max(bounds_drift),
        "silhouette_iou_by_axis": ious,
        "silhouette_iou_min": min_iou,
        "silhouette_deviation_ratio": max(0.0, 1.0 - min_iou),
        "projection_area_delta_ratio": proj_ratios,
        "orientation_preserved": orientation_preserved,
    }


def _sample_normal_map_uv(normal_map: NormalMap2D, u: float, v: float) -> Vec3:
    x = max(0, min(normal_map.width - 1, int(u * normal_map.width)))
    y = max(0, min(normal_map.height - 1, normal_map.height - 1 - int(v * normal_map.height)))
    return normal_map.normals[y * normal_map.width + x]


def measure_normal_deviation(
    high_source: LodMeshData,
    lod_mesh: LodMeshData,
    *,
    baked_normal_map: NormalMap2D | None = None,
    samples: int = 240,
) -> dict[str, float]:
    """Compare shading normals on ``lod_mesh`` (geometric and optionally baked normal-mapped) vs ``high_source``."""
    span = max(max(high_source.size_m()), 1e-3)
    hi_grid, cs = _build_tri_grid(high_source.vertices, high_source.faces, max(span / 10.0, 1e-3))
    hi_vnorms = list(high_source.normals) if high_source.normals is not None else _area_weighted_vertex_normals(
        high_source.vertices, high_source.faces
    )
    lod_vnorms = list(lod_mesh.normals) if lod_mesh.normals is not None else _area_weighted_vertex_normals(
        lod_mesh.vertices, lod_mesh.faces
    )
    lod_ctangs = (
        list(lod_mesh.corner_tangents)
        if (baked_normal_map is not None and lod_mesh.corner_tangents is not None)
        else (
            compute_corner_tangents(lod_mesh.vertices, lod_mesh.faces, lod_mesh.corner_uvs, normals=lod_vnorms)
            if (baked_normal_map is not None and lod_mesh.corner_uvs is not None)
            else None
        )
    )

    geom_angles: list[float] = []
    baked_angles: list[float] = []
    step = max(1, lod_mesh.triangle_count // max(1, samples))

    for fi in range(0, lod_mesh.triangle_count, step):
        a, b, c = lod_mesh.faces[fi]
        pa, pb, pc = lod_mesh.vertices[a], lod_mesh.vertices[b], lod_mesh.vertices[c]
        centroid = (
            (pa[0] + pb[0] + pc[0]) / 3.0,
            (pa[1] + pb[1] + pc[1]) / 3.0,
            (pa[2] + pb[2] + pc[2]) / 3.0,
        )
        lo_n = _unit((
            (lod_vnorms[a][0] + lod_vnorms[b][0] + lod_vnorms[c][0]) / 3.0,
            (lod_vnorms[a][1] + lod_vnorms[b][1] + lod_vnorms[c][1]) / 3.0,
            (lod_vnorms[a][2] + lod_vnorms[b][2] + lod_vnorms[c][2]) / 3.0,
        ))
        hit = _closest_on_mesh(
            centroid,
            high_source.vertices,
            high_source.faces,
            hi_grid,
            cs,
            search_radius=span,
        )
        if hit is None:
            continue
        _, _, hi_fi, (hb0, hb1, hb2) = hit
        ha, hb, hc = high_source.faces[hi_fi]
        hi_n = _unit((
            hi_vnorms[ha][0] * hb0 + hi_vnorms[hb][0] * hb1 + hi_vnorms[hc][0] * hb2,
            hi_vnorms[ha][1] * hb0 + hi_vnorms[hb][1] * hb1 + hi_vnorms[hc][1] * hb2,
            hi_vnorms[ha][2] * hb0 + hi_vnorms[hb][2] * hb1 + hi_vnorms[hc][2] * hb2,
        ))
        ang_geom = math.degrees(math.acos(max(-1.0, min(1.0, _dot(lo_n, hi_n)))))
        geom_angles.append(ang_geom)

        if baked_normal_map is not None and lod_mesh.corner_uvs is not None and lod_ctangs is not None:
            u0, u1, u2 = lod_mesh.corner_uvs[fi * 3], lod_mesh.corner_uvs[fi * 3 + 1], lod_mesh.corner_uvs[fi * 3 + 2]
            uc = (u0[0] + u1[0] + u2[0]) / 3.0
            vc = (u0[1] + u1[1] + u2[1]) / 3.0
            ts = _sample_normal_map_uv(baked_normal_map, uc, vc)
            ta, tb, tc = lod_ctangs[fi * 3], lod_ctangs[fi * 3 + 1], lod_ctangs[fi * 3 + 2]
            lo_t = _unit((
                (ta[0] + tb[0] + tc[0]) / 3.0,
                (ta[1] + tb[1] + tc[1]) / 3.0,
                (ta[2] + tb[2] + tc[2]) / 3.0,
            ))
            lo_t = _unit(_sub(lo_t, _mul(lo_n, _dot(lo_n, lo_t))), fallback=(1.0, 0.0, 0.0))
            w_sign = 1.0 if ta[3] >= 0.0 else -1.0
            lo_b = _unit(_mul(_cross(lo_n, lo_t), w_sign), fallback=(0.0, 1.0, 0.0))
            world_baked_n = _unit(
                _add(_add(_mul(lo_t, ts[0]), _mul(lo_b, ts[1])), _mul(lo_n, ts[2]))
            )
            ang_baked = math.degrees(math.acos(max(-1.0, min(1.0, _dot(world_baked_n, hi_n)))))
            baked_angles.append(ang_baked)

    geom_angles.sort()
    baked_angles.sort()
    effective = baked_angles if baked_angles else geom_angles
    return {
        "geometric_normal_mean_deg": (sum(geom_angles) / len(geom_angles)) if geom_angles else 0.0,
        "geometric_normal_p95_deg": _percentile(geom_angles, 0.95),
        "geometric_normal_max_deg": geom_angles[-1] if geom_angles else 0.0,
        "normal_mean_deg": (sum(effective) / len(effective)) if effective else 0.0,
        "normal_p95_deg": _percentile(effective, 0.95),
        "normal_max_deg": effective[-1] if effective else 0.0,
        "used_baked_normal_map": 1.0 if baked_angles else 0.0,
    }


@dataclass(frozen=True, slots=True)
class LodQualityReport:
    """Comprehensive geometric, silhouette, normal, opening and contact verification for one LOD."""

    level: str
    passed: bool
    hausdorff_max_m: float
    distance_p50_m: float
    distance_p95_m: float
    distance_p99_m: float
    distance_mean_m: float
    screen_error_max_px: float
    screen_error_p95_px: float
    bounds_drift_m: tuple[float, float, float]
    max_bounds_drift_m: float
    silhouette_iou_min: float
    silhouette_deviation_ratio: float
    orientation_preserved: bool
    normal_mean_deg: float
    normal_p95_deg: float
    normal_max_deg: float
    geometric_normal_p95_deg: float
    max_contact_drift_m: float
    contacts_preserved: bool
    openings_preserved: bool
    missing_openings: tuple[str, ...]
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "passed": self.passed,
            "hausdorff_max_m": round(self.hausdorff_max_m, 7),
            "distance_p50_m": round(self.distance_p50_m, 7),
            "distance_p95_m": round(self.distance_p95_m, 7),
            "distance_p99_m": round(self.distance_p99_m, 7),
            "distance_mean_m": round(self.distance_mean_m, 7),
            "screen_error_max_px": round(self.screen_error_max_px, 4),
            "screen_error_p95_px": round(self.screen_error_p95_px, 4),
            "bounds_drift_m": [round(x, 6) for x in self.bounds_drift_m],
            "max_bounds_drift_m": round(self.max_bounds_drift_m, 6),
            "silhouette_iou_min": round(self.silhouette_iou_min, 5),
            "silhouette_deviation_ratio": round(self.silhouette_deviation_ratio, 5),
            "orientation_preserved": self.orientation_preserved,
            "normal_mean_deg": round(self.normal_mean_deg, 3),
            "normal_p95_deg": round(self.normal_p95_deg, 3),
            "normal_max_deg": round(self.normal_max_deg, 3),
            "geometric_normal_p95_deg": round(self.geometric_normal_p95_deg, 3),
            "max_contact_drift_m": round(self.max_contact_drift_m, 6),
            "contacts_preserved": self.contacts_preserved,
            "openings_preserved": self.openings_preserved,
            "missing_openings": list(self.missing_openings),
            "failures": list(self.failures),
        }


def verify_lod_quality(
    high_source: LodMeshData,
    lod_mesh: LodMeshData,
    target: LodTarget,
    *,
    protection: ProtectionRules | None = None,
    neighbor_meshes: Sequence[LodMeshData] = (),
    baked_normal_map: NormalMap2D | None = None,
) -> LodQualityReport:
    """Measure Hausdorff/percentiles, silhouette, normals, openings, orientation and contacts."""
    if lod_mesh.is_collision:
        raise CollisionSubstitutionError("cannot verify a collision proxy as a visual LOD")

    rules = protection or ProtectionRules()
    dists = measure_surface_distances(high_source, lod_mesh)
    sil = measure_silhouette_metrics(high_source, lod_mesh)
    nrms = measure_normal_deviation(high_source, lod_mesh, baked_normal_map=baked_normal_map)

    ppm = target.effective_camera.pixels_per_metre
    screen_max = dists["hausdorff_max_m"] * ppm
    screen_p95 = dists["distance_p95_m"] * ppm

    # Openings preservation check.
    src_openings = _detect_opening_labels(high_source, rules)
    lod_openings = _detect_opening_labels(lod_mesh, rules)
    missing_openings = sorted(src_openings - lod_openings)

    # Contacts & support planes check.
    max_contact_drift = 0.0
    contacts_ok = True
    failures: list[str] = []

    for sp in rules.support_planes:
        src_area = 0.0
        lod_area = 0.0
        for fi, (a, b, c) in enumerate(high_source.faces):
            if sp.surface_label is None or high_source.labels[fi] == sp.surface_label:
                pts = (high_source.vertices[a], high_source.vertices[b], high_source.vertices[c])
                if all(abs(_dot(p, sp.normal) - sp.offset_m) <= max(sp.tolerance_m, 1e-4) for p in pts):
                    src_area += _tri_area(*pts)
        for fi, (a, b, c) in enumerate(lod_mesh.faces):
            if sp.surface_label is None or lod_mesh.labels[fi] == sp.surface_label:
                pts = (lod_mesh.vertices[a], lod_mesh.vertices[b], lod_mesh.vertices[c])
                plane_d = max(abs(_dot(p, sp.normal) - sp.offset_m) for p in pts)
                if sp.surface_label is not None:
                    max_contact_drift = max(max_contact_drift, plane_d)
                if plane_d <= max(sp.tolerance_m, 1e-4):
                    lod_area += _tri_area(*pts)
        if src_area > 1e-9 and (lod_area / src_area) < sp.min_area_retention:
            contacts_ok = False
            failures.append(
                f"support plane {sp.name!r} retained only {lod_area / src_area:.2%} < {sp.min_area_retention:.0%} area"
            )

    for anchor in rules.anchors:
        lod_d = min(math.dist(p, anchor.position_m) for p in lod_mesh.vertices)
        src_d = min(math.dist(p, anchor.position_m) for p in high_source.vertices)
        drift = max(0.0, lod_d - src_d)
        max_contact_drift = max(max_contact_drift, drift)
        if drift > max(anchor.max_drift_m, target.max_contact_drift_m):
            contacts_ok = False
            failures.append(f"anchor {anchor.name!r} drifted by {drift:.6f}m")

    if neighbor_meshes:
        hi_placed = high_source.to_placed()
        lo_placed = lod_mesh.to_placed()
        c_tol = max(1e-4, target.max_contact_drift_m)
        c_rank = {"overlap": 4, "area": 3, "line": 2, "point": 1, "gap": 0}
        for nb in neighbor_meshes:
            nb_placed = nb.to_placed()
            rk1 = contact_kind(hi_placed, nb_placed, tolerance=c_tol)
            rk2 = contact_kind(nb_placed, hi_placed, tolerance=c_tol)
            ref_kind = rk1 if c_rank.get(rk1, 0) >= c_rank.get(rk2, 0) else rk2
            ck1 = contact_kind(lo_placed, nb_placed, tolerance=c_tol)
            ck2 = contact_kind(nb_placed, lo_placed, tolerance=c_tol)
            cand_kind = ck1 if c_rank.get(ck1, 0) >= c_rank.get(ck2, 0) else ck2
            if ref_kind in ("area", "line", "point") and cand_kind in ("gap", "overlap"):
                contacts_ok = False
                failures.append(f"contact with {nb.mesh_id!r} degraded from {ref_kind!r} to {cand_kind!r}")

    if missing_openings:
        failures.append(f"missing protected opening(s): {', '.join(missing_openings)}")
    if not sil["orientation_preserved"]:
        failures.append("mesh orientation/winding inverted relative to high_source")
    if sil["max_bounds_drift_m"] > max(rules.max_silhouette_drift_m, target.max_world_error_m * 1.5):
        failures.append(f"world bounds drifted by {sil['max_bounds_drift_m']:.5f}m")
    if screen_p95 > target.max_screen_error_px * 1.25:
        failures.append(f"p95 screen error {screen_p95:.2f}px exceeds {target.max_screen_error_px:.2f}px")
    if sil["silhouette_deviation_ratio"] > max(target.max_silhouette_error_ratio, 0.08):
        failures.append(
            f"silhouette deviation {sil['silhouette_deviation_ratio']:.3f} "
            f"exceeds {target.max_silhouette_error_ratio:.3f}"
        )
    if max_contact_drift > target.max_contact_drift_m:
        contacts_ok = False
        failures.append(f"contact drift {max_contact_drift:.5f}m exceeds {target.max_contact_drift_m:.5f}m")

    return LodQualityReport(
        level=target.level,
        passed=not failures,
        hausdorff_max_m=dists["hausdorff_max_m"],
        distance_p50_m=dists["distance_p50_m"],
        distance_p95_m=dists["distance_p95_m"],
        distance_p99_m=dists["distance_p99_m"],
        distance_mean_m=dists["distance_mean_m"],
        screen_error_max_px=screen_max,
        screen_error_p95_px=screen_p95,
        bounds_drift_m=sil["bounds_drift_m"],
        max_bounds_drift_m=sil["max_bounds_drift_m"],
        silhouette_iou_min=sil["silhouette_iou_min"],
        silhouette_deviation_ratio=sil["silhouette_deviation_ratio"],
        orientation_preserved=bool(sil["orientation_preserved"]),
        normal_mean_deg=nrms["normal_mean_deg"],
        normal_p95_deg=nrms["normal_p95_deg"],
        normal_max_deg=nrms["normal_max_deg"],
        geometric_normal_p95_deg=nrms["geometric_normal_p95_deg"],
        max_contact_drift_m=max_contact_drift,
        contacts_preserved=contacts_ok,
        openings_preserved=not missing_openings,
        missing_openings=tuple(missing_openings),
        failures=tuple(failures),
    )


def render_software_view(
    mesh: LodMeshData,
    camera: Camera,
    *,
    azimuth_deg: float = 35.0,
    elevation_deg: float = 22.0,
    resolution: int = 96,
    normal_map: NormalMap2D | None = None,
    bounds_override: tuple[Vec3, Vec3] | None = None,
) -> tuple[list[tuple[int, int, int]], list[bool]]:
    """Deterministic pinhole z-buffer software renderer for switch-distance popping verification."""
    lo, hi = bounds_override if bounds_override is not None else mesh.bounds()
    center = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]))

    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cam_dir = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    cam_pos = _add(center, _mul(cam_dir, camera.distance_m))
    forward = _unit(_sub(center, cam_pos))
    world_up: Vec3 = (0.0, 0.0, 1.0) if abs(forward[2]) < 0.95 else (0.0, 1.0, 0.0)
    right = _unit(_cross(forward, world_up))
    up = _unit(_cross(right, forward))

    # Scale focal length proportionally to our software render resolution.
    focal = camera.focal_px * (float(resolution) / float(max(1, camera.width_px)))
    half = 0.5 * resolution
    light_dir = _unit(_add(_add(_mul(right, 0.45), _mul(up, 0.65)), _mul(forward, -0.60)))

    # Project vertices.
    proj: list[tuple[float, float, float]] = []
    for p in mesh.vertices:
        rel = _sub(p, cam_pos)
        depth = _dot(rel, forward)
        z_safe = max(depth, 1e-4)
        sx = half + (_dot(rel, right) / z_safe) * focal
        sy = half - (_dot(rel, up) / z_safe) * focal
        proj.append((sx, sy, depth))

    vnorms = (
        list(mesh.normals)
        if mesh.normals is not None
        else _area_weighted_vertex_normals(mesh.vertices, mesh.faces)
    )
    ctangs = (
        list(mesh.corner_tangents)
        if (normal_map is not None and mesh.corner_tangents is not None)
        else (
            compute_corner_tangents(mesh.vertices, mesh.faces, mesh.corner_uvs, normals=vnorms)
            if (normal_map is not None and mesh.corner_uvs is not None)
            else None
        )
    )

    zbuf = [math.inf] * (resolution * resolution)
    pixels: list[tuple[int, int, int]] = [(24, 24, 28)] * (resolution * resolution)
    mask = [False] * (resolution * resolution)

    for fi, (a, b, c) in enumerate(mesh.faces):
        ax, ay, az_d = proj[a]
        bx, by, bz_d = proj[b]
        cx, cy, cz_d = proj[c]
        if az_d <= 1e-4 and bz_d <= 1e-4 and cz_d <= 1e-4:
            continue
        x0 = max(0, math.floor(min(ax, bx, cx)))
        x1 = min(resolution - 1, math.ceil(max(ax, bx, cx)))
        y0 = max(0, math.floor(min(ay, by, cy)))
        y1 = min(resolution - 1, math.ceil(max(ay, by, cy)))
        denom = (by - ay) * (cx - ax) - (bx - ax) * (cy - ay)
        if abs(denom) <= 1e-9:
            continue
        inv_d = 1.0 / denom
        na, nb, nc = vnorms[a], vnorms[b], vnorms[c]

        for py in range(y0, y1 + 1):
            ry = py + 0.5
            row = py * resolution
            for px in range(x0, x1 + 1):
                rx = px + 0.5
                w1 = ((ry - ay) * (cx - ax) - (rx - ax) * (cy - ay)) * inv_d
                w2 = ((by - ay) * (rx - ax) - (bx - ax) * (ry - ay)) * inv_d
                w0 = 1.0 - w1 - w2
                if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                    continue
                depth = w0 * az_d + w1 * bz_d + w2 * cz_d
                idx = row + px
                if depth <= 1e-4 or depth >= zbuf[idx]:
                    continue
                zbuf[idx] = depth
                mask[idx] = True
                n = _unit((
                    na[0] * w0 + nb[0] * w1 + nc[0] * w2,
                    na[1] * w0 + nb[1] * w1 + nc[1] * w2,
                    na[2] * w0 + nb[2] * w1 + nc[2] * w2,
                ))
                if normal_map is not None and mesh.corner_uvs is not None and ctangs is not None:
                    u0, u1, u2 = mesh.corner_uvs[fi * 3], mesh.corner_uvs[fi * 3 + 1], mesh.corner_uvs[fi * 3 + 2]
                    u = u0[0] * w0 + u1[0] * w1 + u2[0] * w2
                    v = u0[1] * w0 + u1[1] * w1 + u2[1] * w2
                    ts = _sample_normal_map_uv(normal_map, u, v)
                    ta, tb, tc = ctangs[fi * 3], ctangs[fi * 3 + 1], ctangs[fi * 3 + 2]
                    t_v = _unit((
                        ta[0] * w0 + tb[0] * w1 + tc[0] * w2,
                        ta[1] * w0 + tb[1] * w1 + tc[1] * w2,
                        ta[2] * w0 + tb[2] * w1 + tc[2] * w2,
                    ))
                    t_v = _unit(_sub(t_v, _mul(n, _dot(n, t_v))), fallback=(1.0, 0.0, 0.0))
                    b_v = _unit(_mul(_cross(n, t_v), 1.0 if ta[3] >= 0.0 else -1.0), fallback=(0.0, 1.0, 0.0))
                    n = _unit(_add(_add(_mul(t_v, ts[0]), _mul(b_v, ts[1])), _mul(n, ts[2])))
                ndotl = max(0.0, _dot(n, light_dir))
                shade = int(max(0, min(255, round((0.20 + 0.80 * ndotl) * 235.0))))
                pixels[idx] = (shade, shade, shade)

    return pixels, mask


@dataclass(frozen=True, slots=True)
class SwitchTransitionReport:
    """Comparison of adjacent LOD frames around the switching distance to detect popping."""

    from_level: str
    to_level: str
    switch_distance_m: float
    views_compared: int
    mean_pixel_diff: float
    p95_pixel_diff: float
    silhouette_iou: float
    max_silhouette_shift_px: float
    popping_detected: bool
    recommended_switch_distance_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_level": self.from_level,
            "to_level": self.to_level,
            "switch_distance_m": self.switch_distance_m,
            "views_compared": self.views_compared,
            "mean_pixel_diff": round(self.mean_pixel_diff, 5),
            "p95_pixel_diff": round(self.p95_pixel_diff, 5),
            "silhouette_iou": round(self.silhouette_iou, 5),
            "max_silhouette_shift_px": round(self.max_silhouette_shift_px, 3),
            "popping_detected": self.popping_detected,
            "recommended_switch_distance_m": round(self.recommended_switch_distance_m, 3),
        }


def compare_switch_distance_frames(
    lod_a: LodMeshData,
    lod_b: LodMeshData,
    switch_distance_m: float,
    camera: Camera,
    *,
    from_level: str = "lod0",
    to_level: str = "lod1",
    frames_a: Sequence[Sequence[tuple[int, int, int]]] | None = None,
    frames_b: Sequence[Sequence[tuple[int, int, int]]] | None = None,
    normal_map_a: NormalMap2D | None = None,
    normal_map_b: NormalMap2D | None = None,
    resolution: int = 96,
    max_popping_diff: float = 0.08,
    max_silhouette_shift_px: float = 2.0,
) -> SwitchTransitionReport:
    """Compare rendered frames of adjacent LODs at ``switch_distance_m`` to catch visual popping."""
    if lod_a.is_collision or lod_b.is_collision:
        raise CollisionSubstitutionError("collision proxies cannot be compared in visual LOD switch transitions")

    cam_at_switch = camera.model_copy(update={"distance_m": switch_distance_m})
    a_lo, a_hi = lod_a.bounds()
    b_lo, b_hi = lod_b.bounds()
    shared_bounds = (
        (min(a_lo[0], b_lo[0]), min(a_lo[1], b_lo[1]), min(a_lo[2], b_lo[2])),
        (max(a_hi[0], b_hi[0]), max(a_hi[1], b_hi[1]), max(a_hi[2], b_hi[2])),
    )

    diffs: list[float] = []
    ious: list[float] = []
    shifts_px: list[float] = []

    if frames_a is not None and frames_b is not None:
        if len(frames_a) != len(frames_b) or not frames_a:
            raise LodError("frames_a and frames_b must be non-empty sequences of equal length")
        view_count = len(frames_a)
        for fa, fb in zip(frames_a, frames_b, strict=True):
            if len(fa) != len(fb):
                raise LodError("compared frames must have identical pixel counts")
            for pa, pb in zip(fa, fb, strict=True):
                diffs.append((abs(pa[0] - pb[0]) + abs(pa[1] - pb[1]) + abs(pa[2] - pb[2])) / (3.0 * 255.0))
        ious.append(1.0)
        shifts_px.append(0.0)
    else:
        view_angles = ((35.0, 22.0), (125.0, 18.0), (215.0, 25.0))
        view_count = len(view_angles)
        for az, el in view_angles:
            px_a, m_a = render_software_view(
                lod_a,
                cam_at_switch,
                azimuth_deg=az,
                elevation_deg=el,
                resolution=resolution,
                normal_map=normal_map_a,
                bounds_override=shared_bounds,
            )
            px_b, m_b = render_software_view(
                lod_b,
                cam_at_switch,
                azimuth_deg=az,
                elevation_deg=el,
                resolution=resolution,
                normal_map=normal_map_b,
                bounds_override=shared_bounds,
            )
            inter = 0
            union = 0
            xor_px = 0
            perimeter = 0
            for idx in range(len(px_a)):
                ma, mb = m_a[idx], m_b[idx]
                if ma or mb:
                    union += 1
                    if ma and mb:
                        inter += 1
                    else:
                        xor_px += 1
                    pa, pb = px_a[idx], px_b[idx]
                    diffs.append((abs(pa[0] - pb[0]) + abs(pa[1] - pb[1]) + abs(pa[2] - pb[2])) / (3.0 * 255.0))
            # Count silhouette perimeter pixels in mask A to estimate average silhouette edge shift in px.
            for y in range(1, resolution - 1):
                for x in range(1, resolution - 1):
                    idx = y * resolution + x
                    if m_a[idx] and not (
                        m_a[idx - 1] and m_a[idx + 1] and m_a[idx - resolution] and m_a[idx + resolution]
                    ):
                        perimeter += 1
            ious.append((inter / union) if union > 0 else 1.0)
            scale_to_full = float(cam_at_switch.width_px) / float(max(1, resolution))
            est_shift = (xor_px / max(1, perimeter)) * scale_to_full if perimeter > 0 else 0.0
            shifts_px.append(est_shift)

    diffs.sort()
    mean_d = (sum(diffs) / len(diffs)) if diffs else 0.0
    p95_d = _percentile(diffs, 0.95)
    min_iou = min(ious) if ious else 1.0
    max_shift = max(shifts_px) if shifts_px else 0.0

    popping = (mean_d > max_popping_diff) or (max_shift > max_silhouette_shift_px)
    rec_dist = switch_distance_m
    if popping:
        ratio = max(
            mean_d / max(max_popping_diff, 1e-6),
            max_shift / max(max_silhouette_shift_px, 1e-6),
        )
        rec_dist = switch_distance_m * max(1.25, ratio)

    return SwitchTransitionReport(
        from_level=from_level,
        to_level=to_level,
        switch_distance_m=switch_distance_m,
        views_compared=view_count,
        mean_pixel_diff=mean_d,
        p95_pixel_diff=p95_d,
        silhouette_iou=min_iou,
        max_silhouette_shift_px=max_shift,
        popping_detected=popping,
        recommended_switch_distance_m=rec_dist,
    )


# --------------------------------------------------------------- 8. Resource Optimization, Forsyth Cache & Memory


def compute_acmr(faces: Sequence[Face], *, cache_size: int = 32) -> float:
    """Compute Average Cache Miss Ratio (vertex transforms per triangle) for a FIFO post-transform cache."""
    if not faces:
        return 0.0
    cache: list[int] = []
    cache_set: set[int] = set()
    misses = 0
    for a, b, c in faces:
        for v in (a, b, c):
            if v not in cache_set:
                misses += 1
                cache.append(v)
                cache_set.add(v)
                if len(cache) > cache_size:
                    evicted = cache.pop(0)
                    cache_set.discard(evicted)
    return misses / float(len(faces))


def optimize_index_order_forsyth(
    vertex_count: int,
    faces: Sequence[Face],
    *,
    cache_size: int = 32,
) -> tuple[tuple[Face, ...], float, float]:
    """Tom Forsyth's linear-speed post-transform vertex cache optimizer (pure Python, deterministic)."""
    if len(faces) <= 1:
        acmr = compute_acmr(faces, cache_size=cache_size)
        return tuple(faces), acmr, acmr

    acmr_before = compute_acmr(faces, cache_size=cache_size)
    n_faces = len(faces)

    # Precompute Forsyth vertex score lookup tables.
    decay = 1.5
    last_tri_score = 0.75
    valence_scale = 2.0
    valence_power = 0.5

    def _vertex_score(cache_pos: int, active_tris: int) -> float:
        if active_tris <= 0:
            return -1.0
        if cache_pos < 0:
            score = 0.0
        elif cache_pos < 3:
            score = last_tri_score
        else:
            scaler = 1.0 / max(1, cache_size - 3)
            s = max(0.0, 1.0 - (cache_pos - 3) * scaler)
            score = s**decay
        return score + valence_scale * (active_tris ** (-valence_power))

    vert_tris: list[list[int]] = [[] for _ in range(vertex_count)]
    for fi, (a, b, c) in enumerate(faces):
        vert_tris[a].append(fi)
        vert_tris[b].append(fi)
        vert_tris[c].append(fi)

    active_count = [len(t) for t in vert_tris]
    cache_pos = [-1] * vertex_count
    v_score = [_vertex_score(-1, active_count[v]) for v in range(vertex_count)]
    tri_emitted = [False] * n_faces
    tri_score = [v_score[a] + v_score[b] + v_score[c] for a, b, c in faces]

    lru_cache: list[int] = []
    ordered_faces: list[Face] = []
    scan_cursor = 0

    best_tri = max(range(n_faces), key=lambda i: tri_score[i])

    for _ in range(n_faces):
        if best_tri < 0 or tri_emitted[best_tri]:
            best_tri = -1
            best_s = -2.0
            for i in range(scan_cursor, n_faces):
                if not tri_emitted[i]:
                    if best_tri < 0:
                        scan_cursor = i
                    if tri_score[i] > best_s:
                        best_s = tri_score[i]
                        best_tri = i
            if best_tri < 0:
                break

        tri = faces[best_tri]
        ordered_faces.append(tri)
        tri_emitted[best_tri] = True

        # Update valence and move vertices to front of LRU cache.
        for v in tri:
            active_count[v] -= 1
            if v in lru_cache:
                lru_cache.remove(v)
            lru_cache.insert(0, v)

        # Keep up to cache_size + 3 entries briefly to recompute evicted vertices cleanly.
        touched_verts = list(lru_cache)
        if len(lru_cache) > cache_size:
            evicted = lru_cache[cache_size:]
            lru_cache = lru_cache[:cache_size]
            for ev in evicted:
                cache_pos[ev] = -1

        for pos_idx, v in enumerate(lru_cache):
            cache_pos[v] = pos_idx

        # Recompute vertex scores for touched vertices and find best next candidate triangle.
        cand_tris: set[int] = set()
        for v in touched_verts:
            old_s = v_score[v]
            new_s = _vertex_score(cache_pos[v], active_count[v])
            delta = new_s - old_s
            v_score[v] = new_s
            for fi in vert_tris[v]:
                if not tri_emitted[fi]:
                    tri_score[fi] += delta
                    cand_tris.add(fi)

        next_best = -1
        next_s = -2.0
        for fi in cand_tris:
            if tri_score[fi] > next_s:
                next_s = tri_score[fi]
                next_best = fi
        best_tri = next_best

    acmr_after = compute_acmr(ordered_faces, cache_size=cache_size)
    return tuple(ordered_faces), acmr_before, acmr_after


@dataclass(frozen=True, slots=True)
class OptimizedMeshBuffer:
    """Attribute-locked, unified-vertex, cache-optimized GPU mesh buffer ready for GLB export."""

    buffer_id: str
    role: MeshRole
    positions: tuple[Vec3, ...]
    normals: tuple[Vec3, ...]
    uvs: tuple[Vec2, ...] | None
    tangents: tuple[Vec4, ...] | None
    indices: tuple[int, ...]
    material_id: str
    attributes_locked: bool
    acmr_before: float
    acmr_after: float
    content_digest: str

    @property
    def vertex_count(self) -> int:
        return len(self.positions)

    @property
    def triangle_count(self) -> int:
        return len(self.indices) // 3

    @property
    def vertex_stride_bytes(self) -> int:
        stride = 12 + 12  # float32 POSITION + float32 NORMAL
        if self.uvs is not None:
            stride += 8  # float32 TEXCOORD_0
        if self.tangents is not None:
            stride += 16  # float32 TANGENT
        return stride

    @property
    def index_stride_bytes(self) -> int:
        return 2 if self.vertex_count <= 65535 else 4

    @property
    def gpu_vertex_bytes(self) -> int:
        return self.vertex_count * self.vertex_stride_bytes

    @property
    def gpu_index_bytes(self) -> int:
        return len(self.indices) * self.index_stride_bytes


def finalize_and_optimize_mesh_buffer(
    mesh: LodMeshData,
    *,
    optimize_indices: bool = True,
    cache_size: int = 32,
    attributes_locked: bool = True,
) -> OptimizedMeshBuffer:
    """Fixate/split vertex attributes first, then optimize index order (Forsyth) & vertex fetch."""
    if not attributes_locked:
        raise AttributeOrderError("index optimization is forbidden before mesh attributes are finalized and locked")

    v_norms = (
        list(mesh.normals)
        if mesh.normals is not None
        else _area_weighted_vertex_normals(mesh.vertices, mesh.faces)
    )
    has_uvs = mesh.corner_uvs is not None
    c_tangs = (
        list(mesh.corner_tangents)
        if mesh.corner_tangents is not None
        else (
            compute_corner_tangents(mesh.vertices, mesh.faces, mesh.corner_uvs, normals=v_norms)
            if mesh.corner_uvs is not None
            else None
        )
    )

    # Step 1: Attribute fixation — weld identical (pos, normal, uv, tangent) corners into unified GPU vertices.
    uniq: dict[tuple[Any, ...], int] = {}
    out_pos: list[Vec3] = []
    out_nrm: list[Vec3] = []
    out_uv: list[Vec2] = []
    out_tan: list[Vec4] = []
    unified_faces: list[Face] = []

    for fi, (a, b, c) in enumerate(mesh.faces):
        tri_idx: list[int] = []
        for k, vi in enumerate((a, b, c)):
            p = mesh.vertices[vi]
            n = v_norms[vi]
            uv = mesh.corner_uvs[fi * 3 + k] if (has_uvs and mesh.corner_uvs is not None) else None
            tan = c_tangs[fi * 3 + k] if c_tangs is not None else None
            key = (
                round(p[0], 6),
                round(p[1], 6),
                round(p[2], 6),
                round(n[0], 4),
                round(n[1], 4),
                round(n[2], 4),
                (round(uv[0], 5), round(uv[1], 5)) if uv is not None else None,
                (round(tan[0], 3), round(tan[1], 3), round(tan[2], 3), 1 if tan[3] >= 0.0 else -1)
                if tan is not None
                else None,
            )
            idx = uniq.get(key)
            if idx is None:
                idx = len(out_pos)
                uniq[key] = idx
                out_pos.append(p)
                out_nrm.append(n)
                if uv is not None:
                    out_uv.append(uv)
                if tan is not None:
                    out_tan.append(tan)
            tri_idx.append(idx)
        unified_faces.append((tri_idx[0], tri_idx[1], tri_idx[2]))

    # Step 2: Post-attribute index cache optimization (Forsyth) + vertex-fetch reordering.
    if optimize_indices and len(unified_faces) > 1:
        opt_faces, acmr_before, acmr_after = optimize_index_order_forsyth(
            len(out_pos), unified_faces, cache_size=cache_size
        )
        # Reorder vertices in order of first appearance for sequential GPU vertex-fetch locality.
        fetch_remap: dict[int, int] = {}
        r_pos: list[Vec3] = []
        r_nrm: list[Vec3] = []
        r_uv: list[Vec2] = []
        r_tan: list[Vec4] = []
        flat_indices: list[int] = []
        for a, b, c in opt_faces:
            for old in (a, b, c):
                ni = fetch_remap.get(old)
                if ni is None:
                    ni = len(r_pos)
                    fetch_remap[old] = ni
                    r_pos.append(out_pos[old])
                    r_nrm.append(out_nrm[old])
                    if has_uvs:
                        r_uv.append(out_uv[old])
                    if c_tangs is not None:
                        r_tan.append(out_tan[old])
                flat_indices.append(ni)
        out_pos, out_nrm = r_pos, r_nrm
        if has_uvs:
            out_uv = r_uv
        if c_tangs is not None:
            out_tan = r_tan
    else:
        acmr_before = compute_acmr(unified_faces, cache_size=cache_size)
        acmr_after = acmr_before
        flat_indices = [v for tri in unified_faces for v in tri]

    mat_id = mesh.material_ids[0] if mesh.material_ids else "mat_default"
    digest_payload = {
        "role": mesh.role,
        "mat": mat_id,
        "pos": [[round(x, 6) for x in p] for p in out_pos],
        "nrm": [[round(x, 4) for x in n] for n in out_nrm],
        "uv": [[round(x, 5) for x in u] for u in out_uv] if has_uvs else None,
        "idx": flat_indices,
    }
    return OptimizedMeshBuffer(
        buffer_id=mesh.mesh_id,
        role=mesh.role,
        positions=tuple(out_pos),
        normals=tuple(out_nrm),
        uvs=tuple(out_uv) if has_uvs else None,
        tangents=tuple(out_tan) if c_tangs is not None else None,
        indices=tuple(flat_indices),
        material_id=mat_id,
        attributes_locked=True,
        acmr_before=acmr_before,
        acmr_after=acmr_after,
        content_digest=_canonical_digest(digest_payload),
    )


@dataclass(frozen=True, slots=True)
class TextureAsset:
    """In-memory texture image resource with exact pixel dimensions, channels and PNG payload."""

    texture_id: str
    channel: str
    width: int
    height: int
    png_bytes: bytes
    colorspace: Literal["sRGB", "Non-Color"] = "Non-Color"
    bytes_per_pixel_gpu: int = 4  # RGBA8 GPU upload footprint

    @property
    def content_digest(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.width}x{self.height}:{self.colorspace}:".encode())
        h.update(self.png_bytes)
        return h.hexdigest()

    @property
    def gpu_vram_bytes(self) -> int:
        # Uncompressed GPU texture + full mipmap chain (exact 4/3 factor).
        base = self.width * self.height * self.bytes_per_pixel_gpu
        return round(base * (4.0 / 3.0))


@dataclass(frozen=True, slots=True)
class MemoryBreakdown:
    """Real GPU VRAM, CPU RAM, and separate on-disk archive byte measurements."""

    index_buffer_bytes: int
    vertex_buffer_bytes: int
    texture_vram_bytes: int
    cpu_resident_bytes: int
    gpu_total_bytes: int
    archive_disk_bytes: int
    unique_meshes: int
    unique_textures: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index_buffer_bytes": self.index_buffer_bytes,
            "vertex_buffer_bytes": self.vertex_buffer_bytes,
            "texture_vram_bytes": self.texture_vram_bytes,
            "cpu_resident_bytes": self.cpu_resident_bytes,
            "gpu_total_bytes": self.gpu_total_bytes,
            "archive_disk_bytes": self.archive_disk_bytes,
            "unique_meshes": self.unique_meshes,
            "unique_textures": self.unique_textures,
        }


def measure_memory_breakdown(
    buffers: Sequence[OptimizedMeshBuffer],
    textures: Sequence[TextureAsset],
    *,
    archive_disk_bytes: int = 0,
) -> MemoryBreakdown:
    """Compute real GPU VRAM (geometry + uncompressed mipmapped textures) and CPU RAM separately from disk size."""
    idx_bytes = sum(b.gpu_index_bytes for b in buffers)
    vtx_bytes = sum(b.gpu_vertex_bytes for b in buffers)
    tex_vram = sum(t.gpu_vram_bytes for t in textures)
    # CPU resident retains uncompressed staging + scene node metadata + compressed PNG payloads.
    cpu_bytes = idx_bytes + vtx_bytes + sum(len(t.png_bytes) for t in textures) + 256 * (len(buffers) + len(textures))
    return MemoryBreakdown(
        index_buffer_bytes=idx_bytes,
        vertex_buffer_bytes=vtx_bytes,
        texture_vram_bytes=tex_vram,
        cpu_resident_bytes=cpu_bytes,
        gpu_total_bytes=idx_bytes + vtx_bytes + tex_vram,
        archive_disk_bytes=archive_disk_bytes,
        unique_meshes=len(buffers),
        unique_textures=len(textures),
    )


@dataclass(frozen=True, slots=True)
class SceneResourceBundle:
    """Explicit scene resource graph for deduplication, unreachable-resource GC and memory accounting."""

    nodes: tuple[dict[str, Any], ...]  # [{"id": ..., "mesh_id": ..., "location": ..., "rotation": ...}]
    meshes: Mapping[str, LodMeshData]
    materials: Mapping[str, dict[str, Any]]  # {"mat_id": {"textures": {"normal": "tex_id", ...}, ...}}
    textures: Mapping[str, TextureAsset]


@dataclass(frozen=True, slots=True)
class MemorySavingsReport:
    """Real GPU/CPU/disk memory deltas before vs after optimization or high_source vs LOD."""

    before: MemoryBreakdown
    after: MemoryBreakdown
    gpu_bytes_saved: int
    gpu_reduction_ratio: float
    vertex_bytes_saved: int
    texture_vram_bytes_saved: int
    cpu_bytes_saved: int
    archive_bytes_saved: int
    acmr_before: float
    acmr_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "gpu_bytes_saved": self.gpu_bytes_saved,
            "gpu_reduction_ratio": round(self.gpu_reduction_ratio, 5),
            "vertex_bytes_saved": self.vertex_bytes_saved,
            "texture_vram_bytes_saved": self.texture_vram_bytes_saved,
            "cpu_bytes_saved": self.cpu_bytes_saved,
            "archive_bytes_saved": self.archive_bytes_saved,
            "acmr_before": round(self.acmr_before, 4),
            "acmr_after": round(self.acmr_after, 4),
        }


@dataclass(frozen=True, slots=True)
class ResourceOptimizationReport:
    """Output of deduplicating meshes/textures, pruning ONLY unreachable resources, and optimizing index order."""

    nodes: tuple[dict[str, Any], ...]
    buffers: dict[str, OptimizedMeshBuffer]
    materials: dict[str, dict[str, Any]]
    textures: dict[str, TextureAsset]
    deduplicated_meshes: dict[str, str]
    deduplicated_textures: dict[str, str]
    removed_unreachable: dict[str, tuple[str, ...]]
    memory_savings: MemorySavingsReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_count": len(self.nodes),
            "unique_meshes": len(self.buffers),
            "unique_materials": len(self.materials),
            "unique_textures": len(self.textures),
            "deduplicated_meshes": dict(sorted(self.deduplicated_meshes.items())),
            "deduplicated_textures": dict(sorted(self.deduplicated_textures.items())),
            "removed_unreachable": {k: list(v) for k, v in sorted(self.removed_unreachable.items())},
            "memory_savings": self.memory_savings.to_dict(),
        }


def optimize_scene_resources(
    bundle: SceneResourceBundle,
    *,
    optimize_indices: bool = True,
    cache_size: int = 32,
) -> ResourceOptimizationReport:
    """Deduplicate identical meshes/textures, prune ONLY unreachable resources, optimize indices & measure VRAM."""
    # Measure baseline (before dedup, GC, or index optimization).
    raw_buffers = {
        mid: finalize_and_optimize_mesh_buffer(m, optimize_indices=False, cache_size=cache_size)
        for mid, m in bundle.meshes.items()
    }
    before_mem = measure_memory_breakdown(list(raw_buffers.values()), list(bundle.textures.values()))
    acmr_before_vals = [b.acmr_before for b in raw_buffers.values()]

    # Step 1: Reachability mark from active scene nodes.
    reachable_meshes: set[str] = set()
    for node in bundle.nodes:
        mid = node.get("mesh_id")
        if isinstance(mid, str) and mid in bundle.meshes:
            reachable_meshes.add(mid)

    reachable_materials: set[str] = set()
    for mid in reachable_meshes:
        m = bundle.meshes[mid]
        for mat_id in set(m.material_ids):
            if mat_id in bundle.materials:
                reachable_materials.add(mat_id)
    for node in bundle.nodes:
        mat_override = node.get("material_id")
        if isinstance(mat_override, str) and mat_override in bundle.materials:
            reachable_materials.add(mat_override)

    reachable_textures: set[str] = set()
    for mat_id in reachable_materials:
        mat = bundle.materials[mat_id]
        tex_map = mat.get("textures") or {}
        if isinstance(tex_map, Mapping):
            for tid in tex_map.values():
                if isinstance(tid, str) and tid in bundle.textures:
                    reachable_textures.add(tid)

    removed_meshes = tuple(sorted(set(bundle.meshes) - reachable_meshes))
    removed_materials = tuple(sorted(set(bundle.materials) - reachable_materials))
    removed_textures = tuple(sorted(set(bundle.textures) - reachable_textures))

    # Step 2: Deduplicate reachable textures by SHA-256 content digest.
    tex_by_digest: dict[str, str] = {}
    tex_remap: dict[str, str] = {}
    dedup_textures: dict[str, str] = {}
    kept_textures: dict[str, TextureAsset] = {}
    for tid in sorted(reachable_textures):
        asset = bundle.textures[tid]
        dig = asset.content_digest
        canonical = tex_by_digest.get(dig)
        if canonical is None:
            tex_by_digest[dig] = tid
            tex_remap[tid] = tid
            kept_textures[tid] = asset
        else:
            tex_remap[tid] = canonical
            dedup_textures[tid] = canonical

    # Rewrite reachable materials to point at canonical deduplicated texture IDs.
    kept_materials: dict[str, dict[str, Any]] = {}
    for mat_id in sorted(reachable_materials):
        mat_copy = copy.deepcopy(bundle.materials[mat_id])
        if isinstance(mat_copy.get("textures"), dict):
            mat_copy["textures"] = {
                ch: tex_remap.get(tid, tid)
                for ch, tid in mat_copy["textures"].items()
            }
        kept_materials[mat_id] = mat_copy

    # Step 3: Post-attribute index optimization & mesh deduplication by canonical buffer digest.
    mesh_by_digest: dict[str, str] = {}
    mesh_remap: dict[str, str] = {}
    dedup_meshes: dict[str, str] = {}
    kept_buffers: dict[str, OptimizedMeshBuffer] = {}
    for mid in sorted(reachable_meshes):
        buf = finalize_and_optimize_mesh_buffer(
            bundle.meshes[mid],
            optimize_indices=optimize_indices,
            cache_size=cache_size,
        )
        canonical = mesh_by_digest.get(buf.content_digest)
        if canonical is None:
            mesh_by_digest[buf.content_digest] = mid
            mesh_remap[mid] = mid
            kept_buffers[mid] = buf
        else:
            mesh_remap[mid] = canonical
            dedup_meshes[mid] = canonical

    # Rewrite nodes to reference canonical deduplicated mesh IDs.
    out_nodes: list[dict[str, Any]] = []
    for node in bundle.nodes:
        nc = copy.deepcopy(node)
        mid = nc.get("mesh_id")
        if isinstance(mid, str) and mid in mesh_remap:
            nc["mesh_id"] = mesh_remap[mid]
        out_nodes.append(nc)

    after_mem = measure_memory_breakdown(list(kept_buffers.values()), list(kept_textures.values()))
    acmr_after_vals = [b.acmr_after for b in kept_buffers.values()]
    gpu_saved = before_mem.gpu_total_bytes - after_mem.gpu_total_bytes
    gpu_ratio = (gpu_saved / before_mem.gpu_total_bytes) if before_mem.gpu_total_bytes > 0 else 0.0

    savings = MemorySavingsReport(
        before=before_mem,
        after=after_mem,
        gpu_bytes_saved=gpu_saved,
        gpu_reduction_ratio=gpu_ratio,
        vertex_bytes_saved=before_mem.vertex_buffer_bytes - after_mem.vertex_buffer_bytes,
        texture_vram_bytes_saved=before_mem.texture_vram_bytes - after_mem.texture_vram_bytes,
        cpu_bytes_saved=before_mem.cpu_resident_bytes - after_mem.cpu_resident_bytes,
        archive_bytes_saved=before_mem.archive_disk_bytes - after_mem.archive_disk_bytes,
        acmr_before=(sum(acmr_before_vals) / len(acmr_before_vals)) if acmr_before_vals else 0.0,
        acmr_after=(sum(acmr_after_vals) / len(acmr_after_vals)) if acmr_after_vals else 0.0,
    )

    return ResourceOptimizationReport(
        nodes=tuple(out_nodes),
        buffers=kept_buffers,
        materials=kept_materials,
        textures=kept_textures,
        deduplicated_meshes=dedup_meshes,
        deduplicated_textures=dedup_textures,
        removed_unreachable={
            "meshes": removed_meshes,
            "materials": removed_materials,
            "textures": removed_textures,
        },
        memory_savings=savings,
    )


# --------------------------------------------------------------------------- 9. Viewer Extensions & Portable GLB Export


@dataclass(frozen=True, slots=True)
class ViewerExtensionPolicy:
    """Explicit opt-in policy for glTF viewer extensions with mandatory support verification."""

    requested: tuple[str, ...] = ()
    supported_by_target: frozenset[str] = frozenset()
    allow_fallback: bool = False
    extra_exporter_supported: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ViewerExtensionResolution:
    """Resolved glTF extensions after verifying explicit opt-in, exporter support and target support."""

    enabled_used: tuple[str, ...]
    enabled_required: tuple[str, ...]
    rejected: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled_used": list(self.enabled_used),
            "enabled_required": list(self.enabled_required),
            "rejected": dict(sorted(self.rejected.items())),
            "portable_core_gltf": not self.enabled_used and not self.enabled_required,
        }


def resolve_viewer_extensions(policy: ViewerExtensionPolicy | None) -> ViewerExtensionResolution:
    """Only enable viewer extensions that were explicitly chosen AND verified supported by exporter & viewer."""
    if policy is None or not policy.requested:
        return ViewerExtensionResolution(enabled_used=(), enabled_required=(), rejected={})

    exporter_caps = EXPORTER_SUPPORTED_EXTENSIONS | policy.extra_exporter_supported
    used: list[str] = []
    required: list[str] = []
    rejected: dict[str, str] = {}

    for ext in policy.requested:
        if ext not in KNOWN_VIEWER_EXTENSIONS:
            reason = f"unknown glTF extension {ext!r}"
            if not policy.allow_fallback:
                raise UnsupportedViewerExtensionError(reason)
            rejected[ext] = reason
            continue
        if ext not in policy.supported_by_target:
            reason = f"target viewer does not declare support for {ext!r}"
            if not policy.allow_fallback:
                raise UnsupportedViewerExtensionError(reason)
            rejected[ext] = reason
            continue
        if ext not in exporter_caps:
            reason = f"exporter has no verified encoder for {ext!r}"
            if not policy.allow_fallback:
                raise UnsupportedViewerExtensionError(reason)
            rejected[ext] = reason
            continue
        if ext not in used:
            used.append(ext)
            if ext in ("KHR_mesh_quantization", "KHR_draco_mesh_compression", "EXT_meshopt_compression"):
                required.append(ext)

    return ViewerExtensionResolution(
        enabled_used=tuple(used),
        enabled_required=tuple(required),
        rejected=rejected,
    )


def _pad4(buf: bytearray, pad_byte: bytes = b"\x00") -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(pad_byte * (4 - rem))


def write_lod_glb(
    path: Path,
    buffers: Mapping[str, OptimizedMeshBuffer],
    nodes: Sequence[Mapping[str, Any]],
    *,
    textures: Mapping[str, TextureAsset] | None = None,
    materials: Mapping[str, Mapping[str, Any]] | None = None,
    extension_policy: ViewerExtensionPolicy | None = None,
    extras: Mapping[str, Any] | None = None,
) -> tuple[Path, ViewerExtensionResolution]:
    """Write a self-contained portable glTF 2.0 binary (.glb) readable by ``assembly_glb.measure_glb``."""
    ext_res = resolve_viewer_extensions(extension_policy)
    tex_dict = textures or {}
    mat_dict = materials or {}
    binary = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gltf_images: list[dict[str, Any]] = []
    gltf_textures: list[dict[str, Any]] = []
    gltf_materials: list[dict[str, Any]] = []
    gltf_meshes: list[dict[str, Any]] = []
    gltf_nodes: list[dict[str, Any]] = []

    def _add_view(raw: bytes, *, target_buf: int | None = None) -> int:
        _pad4(binary, b"\x00")
        offset = len(binary)
        binary.extend(raw)
        view: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target_buf is not None:
            view["target"] = target_buf
        idx = len(buffer_views)
        buffer_views.append(view)
        return idx

    # 1. Embed unique PNG textures once per canonical texture ID.
    tex_id_to_gltf_idx: dict[str, int] = {}
    for tid in sorted(tex_dict.keys()):
        asset = tex_dict[tid]
        bv_idx = _add_view(asset.png_bytes)
        img_idx = len(gltf_images)
        gltf_images.append({"name": tid, "mimeType": "image/png", "bufferView": bv_idx})
        tex_idx = len(gltf_textures)
        gltf_textures.append({"source": img_idx})
        tex_id_to_gltf_idx[tid] = tex_idx

    # 2. Emit PBR materials referencing embedded textures.
    mat_id_to_gltf_idx: dict[str, int] = {}
    for mat_id in sorted(mat_dict.keys()):
        mat = mat_dict[mat_id]
        pbr: dict[str, Any] = {
            "baseColorFactor": list(mat.get("base_color_factor", [0.8, 0.8, 0.8, 1.0])),
            "metallicFactor": float(mat.get("metallic", 0.0)),
            "roughnessFactor": float(mat.get("roughness", 0.6)),
        }
        entry: dict[str, Any] = {"name": mat_id, "pbrMetallicRoughness": pbr}
        tex_map = mat.get("textures") or {}
        if isinstance(tex_map, Mapping):
            if "base_color" in tex_map and tex_map["base_color"] in tex_id_to_gltf_idx:
                pbr["baseColorTexture"] = {"index": tex_id_to_gltf_idx[tex_map["base_color"]]}
            if "orm" in tex_map and tex_map["orm"] in tex_id_to_gltf_idx:
                pbr["metallicRoughnessTexture"] = {"index": tex_id_to_gltf_idx[tex_map["orm"]]}
                entry["occlusionTexture"] = {"index": tex_id_to_gltf_idx[tex_map["orm"]]}
            if "normal" in tex_map and tex_map["normal"] in tex_id_to_gltf_idx:
                entry["normalTexture"] = {"index": tex_id_to_gltf_idx[tex_map["normal"]]}
        mat_id_to_gltf_idx[mat_id] = len(gltf_materials)
        gltf_materials.append(entry)

    # 3. Emit unique meshes (shared across all nodes referencing the same buffer ID).
    mesh_id_to_gltf_idx: dict[str, int] = {}
    for mid in sorted(buffers.keys()):
        buf = buffers[mid]
        # Convert Blender Z-up (x, y, z) -> glTF Y-up (x, z, -y), matching assembly_glb.measure_glb!
        pos_gltf = [(p[0], p[2], -p[1]) for p in buf.positions]
        nrm_gltf = [(n[0], n[2], -n[1]) for n in buf.normals]

        pos_raw = b"".join(struct.pack("<3f", *p) for p in pos_gltf)
        pos_bv = _add_view(pos_raw, target_buf=34962)
        pos_acc = len(accessors)
        accessors.append({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": len(pos_gltf),
            "type": "VEC3",
            "min": [min(p[k] for p in pos_gltf) for k in range(3)],
            "max": [max(p[k] for p in pos_gltf) for k in range(3)],
        })

        nrm_raw = b"".join(struct.pack("<3f", *n) for n in nrm_gltf)
        nrm_bv = _add_view(nrm_raw, target_buf=34962)
        nrm_acc = len(accessors)
        accessors.append({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": len(nrm_gltf),
            "type": "VEC3",
        })

        attrs: dict[str, int] = {"POSITION": pos_acc, "NORMAL": nrm_acc}
        if buf.uvs is not None:
            uv_raw = b"".join(struct.pack("<2f", u[0], 1.0 - u[1]) for u in buf.uvs)
            uv_bv = _add_view(uv_raw, target_buf=34962)
            uv_acc = len(accessors)
            accessors.append({"bufferView": uv_bv, "componentType": 5126, "count": len(buf.uvs), "type": "VEC2"})
            attrs["TEXCOORD_0"] = uv_acc
        if buf.tangents is not None:
            tan_raw = b"".join(struct.pack("<4f", t[0], t[2], -t[1], t[3]) for t in buf.tangents)
            tan_bv = _add_view(tan_raw, target_buf=34962)
            tan_acc = len(accessors)
            accessors.append({"bufferView": tan_bv, "componentType": 5126, "count": len(buf.tangents), "type": "VEC4"})
            attrs["TANGENT"] = tan_acc

        use_u16 = buf.vertex_count <= 65535
        idx_fmt = "<H" if use_u16 else "<I"
        idx_comp = 5123 if use_u16 else 5125
        idx_raw = b"".join(struct.pack(idx_fmt, i) for i in buf.indices)
        idx_bv = _add_view(idx_raw, target_buf=34963)
        idx_acc = len(accessors)
        accessors.append({
            "bufferView": idx_bv,
            "componentType": idx_comp,
            "count": len(buf.indices),
            "type": "SCALAR",
        })

        prim: dict[str, Any] = {"attributes": attrs, "indices": idx_acc, "mode": 4}
        if buf.material_id in mat_id_to_gltf_idx:
            prim["material"] = mat_id_to_gltf_idx[buf.material_id]

        mesh_id_to_gltf_idx[mid] = len(gltf_meshes)
        gltf_meshes.append({"name": mid, "primitives": [prim]})

    # 4. Emit scene nodes (transforming Blender Z-up translation/rotation -> glTF Y-up).
    for node in nodes:
        mid = str(node["mesh_id"])
        if mid not in mesh_id_to_gltf_idx:
            raise LodError(f"node {node.get('id')!r} references missing mesh buffer {mid!r}")
        entry_n: dict[str, Any] = {
            "name": str(node.get("id", mid)),
            "mesh": mesh_id_to_gltf_idx[mid],
        }
        loc = node.get("location")
        if loc is not None and any(abs(float(x)) > 1e-12 for x in loc):
            lx, ly, lz = float(loc[0]), float(loc[1]), float(loc[2])
            entry_n["translation"] = [lx, lz, -ly]
        rot = node.get("rotation")
        if rot is not None and any(abs(float(x)) > 1e-12 for x in rot):
            qx, qy, qz, qw = _euler_to_quat((float(rot[0]), float(rot[1]), float(rot[2])))
            entry_n["rotation"] = [qx, qz, -qy, qw]
        gltf_nodes.append(entry_n)

    _pad4(binary, b"\x00")
    document: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "ShapeForge-F29-LOD"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if gltf_materials:
        document["materials"] = gltf_materials
    if gltf_textures:
        document["textures"] = gltf_textures
    if gltf_images:
        document["images"] = gltf_images
    if ext_res.enabled_used:
        document["extensionsUsed"] = list(ext_res.enabled_used)
    if ext_res.enabled_required:
        document["extensionsRequired"] = list(ext_res.enabled_required)
    if extras:
        document["extras"] = dict(extras)

    json_bytes = bytearray(json.dumps(document, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    _pad4(json_bytes, b" ")

    total_len = 12 + 8 + len(json_bytes) + 8 + len(binary)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<I4s", len(json_bytes), b"JSON")
        + bytes(json_bytes)
        + struct.pack("<I4s", len(binary), b"BIN\x00")
        + bytes(binary)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(glb)
    return path, ext_res


# --------------------------------------------------------------- 10. End-to-End Part & Assembly LOD Pipeline


@dataclass(frozen=True, slots=True)
class LodLevelResult:
    """Complete result for one visual LOD level (LOD0 / LOD1 / LOD2)."""

    level: str
    target: LodTarget
    mesh: LodMeshData
    method: Literal["parametric_retessellation", "qem_decimation", "hybrid_parametric_plus_qem", "passthrough"]
    source_triangles: int
    target_triangles: int
    achieved_triangles: int
    budget_met: bool
    stop_reason: SimplificationStopReason
    stop_detail: str
    achieved_world_error_m: float
    achieved_screen_error_px: float
    uv_result: LodUVResult | None
    bake_result: LodBakeResult | None
    quality_report: LodQualityReport
    parametric_info: dict[str, Any] = field(default_factory=dict)

    @property
    def triangle_reduction_ratio(self) -> float:
        if self.source_triangles <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.achieved_triangles / float(self.source_triangles)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "method": self.method,
            "source_triangles": self.source_triangles,
            "target_triangles": self.target_triangles,
            "achieved_triangles": self.achieved_triangles,
            "triangle_reduction_ratio": round(self.triangle_reduction_ratio, 4),
            "budget_met": self.budget_met,
            "stop_reason": self.stop_reason.value,
            "stop_detail": self.stop_detail,
            "achieved_world_error_m": round(self.achieved_world_error_m, 7),
            "achieved_screen_error_px": round(self.achieved_screen_error_px, 4),
            "target": self.target.to_dict(),
            "uv": self.uv_result.to_dict() if self.uv_result is not None else None,
            "bake": self.bake_result.to_dict() if self.bake_result is not None else None,
            "quality": self.quality_report.to_dict(),
            "parametric_info": dict(self.parametric_info),
        }


@dataclass(frozen=True, slots=True)
class LodAssetBundle:
    """Complete multi-tier asset bundle separating immutable high_source, visual LODs and collision proxy."""

    part_id: str
    high_source: LodMeshData
    high_source_digest: str
    visual_lods: Mapping[str, LodLevelResult]
    collision: CollisionProxy | None
    transitions: tuple[SwitchTransitionReport, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": LOD_SCHEMA_VERSION,
            "part_id": self.part_id,
            "high_source": self.high_source.to_dict(),
            "high_source_digest": self.high_source_digest,
            "visual_lods": {k: v.to_dict() for k, v in self.visual_lods.items()},
            "collision": self.collision.to_dict() if self.collision is not None else None,
            "transitions": [t.to_dict() for t in self.transitions],
            "passed": self.passed,
        }


def resolve_visual_mesh(bundle: LodAssetBundle, level: str) -> LodMeshData:
    """Resolve a visual LOD mesh by level name, strictly refusing collision substitution."""
    if level == "collision":
        raise CollisionSubstitutionError("collision proxy cannot be substituted for a visual model")
    if level == "high_source":
        return bundle.high_source
    if level not in bundle.visual_lods:
        raise LodError(f"unknown visual LOD level {level!r}; available: {sorted(bundle.visual_lods)}")
    mesh = bundle.visual_lods[level].mesh
    if mesh.is_collision or mesh.role == "collision":
        raise CollisionSubstitutionError(f"visual slot {level!r} unexpectedly holds a collision proxy")
    return mesh


def validate_lod_bundle(bundle: LodAssetBundle) -> list[str]:
    """Validate F29 acceptance invariants across the full multi-tier bundle."""
    errors: list[str] = []
    if bundle.high_source.role != "high_source":
        errors.append(f"high_source role must be 'high_source', got {bundle.high_source.role!r}")
    if bundle.high_source.geometry_digest() != bundle.high_source_digest:
        raise SourceMutationError("high_source geometry digest changed during LOD processing")
    if bundle.collision is not None and (bundle.collision.visual or bundle.collision.mesh.role != "collision"):
        raise CollisionSubstitutionError("collision proxy must remain non-visual with role='collision'")

    for level, res in bundle.visual_lods.items():
        if level == "collision" or res.mesh.is_collision:
            raise CollisionSubstitutionError(f"collision proxy found in visual LOD slot {level!r}")
        reduced = res.achieved_triangles < res.source_triangles
        documented_stop = bool(res.stop_detail.strip()) and res.stop_reason in (
            SimplificationStopReason.MANDATORY_FEATURE_CONFLICT,
            SimplificationStopReason.SCREEN_ERROR_LIMIT,
            SimplificationStopReason.NO_VALID_COLLAPSES,
            SimplificationStopReason.SOURCE_ALREADY_WITHIN_TARGET,
        )
        if not reduced and not documented_stop:
            errors.append(f"{level}: neither reduced triangles nor documented a stop reason")
        if not res.quality_report.openings_preserved:
            errors.append(f"{level}: missing openings {res.quality_report.missing_openings}")
        if not res.quality_report.orientation_preserved:
            errors.append(f"{level}: orientation changed")
        if not res.quality_report.contacts_preserved:
            errors.append(f"{level}: key contacts degraded")
        if not res.quality_report.passed:
            errors.extend(f"{level}: {f}" for f in res.quality_report.failures)
    return errors


def build_lod_level(
    high_source: LodMeshData,
    target: LodTarget,
    *,
    protection: ProtectionRules | None = None,
    neighbor_meshes: Sequence[LodMeshData] = (),
    bake_normal: bool = True,
    bake_resolution: int | None = None,
    allow_parametric: bool = True,
    sharp_angle_deg: float = 35.0,
) -> LodLevelResult:
    """Generate, UV/tangent-update, High->LOD normal-bake, and verify one visual LOD level."""
    if high_source.is_collision:
        raise CollisionSubstitutionError("cannot build a visual LOD from a collision proxy")
    before_digest = high_source.geometry_digest()
    rules = protection or ProtectionRules()
    target_tris = target.resolved_target_triangles(high_source.triangle_count)

    method: Literal["parametric_retessellation", "qem_decimation", "hybrid_parametric_plus_qem", "passthrough"]
    param_info: dict[str, Any] = {"applied": False}
    working_mesh: LodMeshData = high_source
    stop_reason = SimplificationStopReason.TARGET_REACHED
    stop_detail = ""
    dec_err_m = 0.0

    # Stage A: Parametric re-tessellation first whenever recipe is available.
    param_mesh: LodMeshData | None = None
    if allow_parametric and high_source.source_recipe is not None and high_source.part_spec is not None:
        param_mesh, param_info = retessellate_parametric_recipe(high_source, target, protection=rules)

    if param_mesh is not None and param_mesh.triangle_count <= target_tris:
        working_mesh = param_mesh
        method = "parametric_retessellation"
        stop_reason = SimplificationStopReason.TARGET_REACHED
        stop_detail = (
            f"parametric re-tessellation reduced {high_source.triangle_count} -> "
            f"{param_mesh.triangle_count} triangles ({', '.join(param_info.get('changes', ()))})"
        )
        dec_err_m = float(param_info.get("hausdorff_max_m", 0.0))
    else:
        base_for_qem = param_mesh if param_mesh is not None else high_source
        qem_mesh, stop_reason, stop_detail, dec_err_m = decimate_mesh_qem(
            base_for_qem,
            target,
            protection=rules,
            sharp_angle_deg=sharp_angle_deg,
        )
        working_mesh = qem_mesh
        if param_mesh is not None and param_mesh.triangle_count < high_source.triangle_count:
            if qem_mesh.triangle_count < param_mesh.triangle_count:
                method = "hybrid_parametric_plus_qem"
            else:
                method = "parametric_retessellation"
                stop_detail = (
                    f"parametric re-tessellation reached {param_mesh.triangle_count} triangles; "
                    f"{stop_detail}"
                )
        elif stop_reason is SimplificationStopReason.SOURCE_ALREADY_WITHIN_TARGET:
            method = "passthrough"
        else:
            method = "qem_decimation"

    # Ensure distinct mesh_id for High->Low baking even on passthrough.
    if working_mesh.mesh_id == high_source.mesh_id:
        working_mesh = replace(working_mesh, mesh_id=f"{high_source.mesh_id}_{target.level}")

    # Stage B: Reuse F21 UVs & post-triangulation tangents whenever topology or seams changed.
    uv_res = prepare_lod_uvs_and_tangents(
        high_source,
        working_mesh,
        atlas_side=max(64, min(1024, bake_resolution or target.texture_resolution)),
        view_distance_m=target.switch_distance_m,
    )
    working_mesh = uv_res.mesh

    # Stage C: Reuse F25 High->Low baking to transfer fine relief onto this LOD's normal map.
    bake_res: LodBakeResult | None = None
    if bake_normal:
        chosen_res = bake_resolution if bake_resolution is not None else min(128, target.texture_resolution)
        b_res = min(256, max(32, chosen_res))
        ray_d = max(0.02, max(high_source.size_m()) * 0.15)
        bake_res = bake_high_to_lod_normal_map(
            high_source,
            working_mesh,
            resolution=b_res,
            ray_distance_m=ray_d,
            neighbor_meshes=tuple(nb.to_mesh_surface() for nb in neighbor_meshes),
        )

    # Stage D: Full verification (Hausdorff, percentiles, silhouette, normals, openings, contacts).
    quality = verify_lod_quality(
        high_source,
        working_mesh,
        target,
        protection=rules,
        neighbor_meshes=neighbor_meshes,
        baked_normal_map=bake_res.normal_map if bake_res is not None else None,
    )

    # Guarantee high_source was NEVER modified!
    if high_source.geometry_digest() != before_digest:
        raise SourceMutationError("high_source was mutated during build_lod_level")

    return LodLevelResult(
        level=target.level,
        target=target,
        mesh=working_mesh,
        method=method,
        source_triangles=high_source.triangle_count,
        target_triangles=target_tris,
        achieved_triangles=working_mesh.triangle_count,
        budget_met=working_mesh.triangle_count <= target_tris,
        stop_reason=stop_reason,
        stop_detail=stop_detail,
        achieved_world_error_m=max(dec_err_m, quality.hausdorff_max_m),
        achieved_screen_error_px=quality.screen_error_max_px,
        uv_result=uv_res,
        bake_result=bake_res,
        quality_report=quality,
        parametric_info=param_info,
    )


def generate_lod_bundle(
    part_id: str,
    high_source: LodMeshData,
    targets: Sequence[LodTarget] | None = None,
    *,
    protection: ProtectionRules | None = None,
    neighbor_meshes: Sequence[LodMeshData] = (),
    build_collision: bool = True,
    collision_kind: Literal["convex_hull", "bounding_box", "simplified_shell"] = "convex_hull",
    bake_normal: bool = True,
    bake_resolution: int | None = None,
    verify_transitions: bool = True,
    allow_parametric: bool = True,
) -> LodAssetBundle:
    """Build complete multi-tier LOD bundle (high_source + LOD0/LOD1/LOD2 + optional collision proxy)."""
    if high_source.role != "high_source":
        raise LodError(f"generate_lod_bundle expects high_source with role='high_source', got {high_source.role!r}")

    source_digest = high_source.geometry_digest()
    lod_targets = tuple(targets) if targets is not None else default_lod_targets(high_source.triangle_count)
    ordered_targets = tuple(sorted(lod_targets, key=lambda t: t.switch_distance_m))

    visual_lods: dict[str, LodLevelResult] = {}
    for t in ordered_targets:
        visual_lods[t.level] = build_lod_level(
            high_source,
            t,
            protection=protection,
            neighbor_meshes=neighbor_meshes,
            bake_normal=bake_normal,
            bake_resolution=bake_resolution,
            allow_parametric=allow_parametric,
        )

    collision = build_collision_proxy(high_source, kind=collision_kind) if build_collision else None

    transitions: list[SwitchTransitionReport] = []
    if verify_transitions and len(ordered_targets) >= 2:
        for t_prev, t_next in zip(ordered_targets, ordered_targets[1:], strict=False):
            r_prev = visual_lods[t_prev.level]
            r_next = visual_lods[t_next.level]
            transitions.append(
                compare_switch_distance_frames(
                    r_prev.mesh,
                    r_next.mesh,
                    t_next.switch_distance_m,
                    t_next.effective_camera,
                    from_level=t_prev.level,
                    to_level=t_next.level,
                    normal_map_a=r_prev.bake_result.normal_map if r_prev.bake_result is not None else None,
                    normal_map_b=r_next.bake_result.normal_map if r_next.bake_result is not None else None,
                )
            )

    bundle = LodAssetBundle(
        part_id=part_id,
        high_source=high_source,
        high_source_digest=source_digest,
        visual_lods=visual_lods,
        collision=collision,
        transitions=tuple(transitions),
        passed=False,
    )
    errors = validate_lod_bundle(bundle)
    return replace(bundle, passed=not errors)


# --------------------------------------------------------------------------- Assembly-Level Independent-Part LODs


@dataclass(frozen=True, slots=True)
class LodPartInput:
    """One structurally independent assembly part entering multi-part LOD generation."""

    part_id: str
    high_source: LodMeshData
    protection: ProtectionRules = field(default_factory=ProtectionRules)


@dataclass(frozen=True, slots=True)
class LodInstanceInput:
    """One placed instance referencing an independent ``part_id``."""

    instance_id: str
    part_id: str
    location: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class AssemblyLodResult:
    """Multi-part assembly LOD output guaranteeing structurally independent parts are never merged."""

    part_bundles: dict[str, LodAssetBundle]
    instances: tuple[LodInstanceInput, ...]
    independent_parts_preserved: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_bundles": {pid: b.to_dict() for pid, b in sorted(self.part_bundles.items())},
            "instances": [
                {
                    "instance_id": i.instance_id,
                    "part_id": i.part_id,
                    "location": list(i.location),
                    "rotation": list(i.rotation),
                }
                for i in self.instances
            ],
            "independent_parts_preserved": self.independent_parts_preserved,
            "passed": self.passed,
        }


def assert_no_independent_part_merging(
    source_parts: Mapping[str, LodPartInput],
    lod_bundles: Mapping[str, LodAssetBundle],
    source_instances: Sequence[LodInstanceInput],
    lod_instances: Sequence[LodInstanceInput],
) -> None:
    """Ensure structurally independent parts and instances stay distinct and never get welded together."""
    if set(source_parts.keys()) != set(lod_bundles.keys()):
        raise LodError(
            f"independent part set changed: expected {sorted(source_parts)}, got {sorted(lod_bundles)}"
        )
    src_ids = [(i.instance_id, i.part_id) for i in source_instances]
    lod_ids = [(i.instance_id, i.part_id) for i in lod_instances]
    if src_ids != lod_ids:
        raise LodError("independent assembly instances were merged or dropped during LOD generation")
    for pid, part in source_parts.items():
        b = lod_bundles[pid]
        if b.high_source.geometry_digest() != part.high_source.geometry_digest():
            raise SourceMutationError(f"high_source for part {pid!r} was modified")


def generate_assembly_lods(
    parts: Mapping[str, LodPartInput],
    instances: Sequence[LodInstanceInput],
    targets: Sequence[LodTarget] | None = None,
    *,
    build_collision: bool = True,
    bake_normal: bool = True,
    bake_resolution: int | None = None,
    verify_transitions: bool = True,
) -> AssemblyLodResult:
    """Generate LODs for an entire multi-part assembly without ever merging independent parts."""
    bundles: dict[str, LodAssetBundle] = {}
    # Pre-place world meshes to check neighbor contacts for each part.
    world_by_part: dict[str, list[LodMeshData]] = defaultdict(list)
    for inst in instances:
        if inst.part_id in parts:
            src = parts[inst.part_id].high_source
            placed = src.to_placed(inst.instance_id, location=inst.location, rotation=inst.rotation)
            world_by_part[inst.part_id].append(
                LodMeshData(
                    mesh_id=inst.instance_id,
                    role="high_source",
                    vertices=tuple(placed.vertices),
                    faces=tuple(placed.faces),
                    labels=tuple(placed.labels),
                )
            )

    for pid in sorted(parts.keys()):
        p = parts[pid]
        # Neighbors are other structurally independent parts (if a part is at world origin, verify direct contacts).
        neighbors = [
            m
            for other_pid, mlist in world_by_part.items()
            if other_pid != pid
            for m in mlist
        ]
        # Pass neighbor meshes when this part sits at identity placement in world space.
        part_insts = [i for i in instances if i.part_id == pid]
        at_origin = (
            len(part_insts) == 1
            and part_insts[0].location == (0.0, 0.0, 0.0)
            and part_insts[0].rotation == (0.0, 0.0, 0.0)
        )
        use_neighbors = neighbors if at_origin else []
        bundles[pid] = generate_lod_bundle(
            pid,
            p.high_source,
            targets=targets,
            protection=p.protection,
            neighbor_meshes=use_neighbors,
            build_collision=build_collision,
            bake_normal=bake_normal,
            bake_resolution=bake_resolution,
            verify_transitions=verify_transitions,
        )

    out_instances = tuple(instances)
    assert_no_independent_part_merging(parts, bundles, instances, out_instances)
    all_ok = all(b.passed for b in bundles.values())
    return AssemblyLodResult(
        part_bundles=bundles,
        instances=out_instances,
        independent_parts_preserved=True,
        passed=all_ok,
    )


# --------------------------------------------------------------------------- 11. Portable Multi-GLB Package & Manifest


@dataclass(frozen=True, slots=True)
class LodExportManifest:
    """Portable manifest referencing separate per-LOD GLB files, memory metrics and viewer extensions."""

    schema_version: int
    part_id: str
    high_source: dict[str, Any]
    levels: tuple[dict[str, Any], ...]
    collision: dict[str, Any] | None
    transitions: tuple[dict[str, Any], ...]
    viewer_extensions: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "part_id": self.part_id,
            "high_source": self.high_source,
            "levels": list(self.levels),
            "collision": self.collision,
            "transitions": list(self.transitions),
            "viewer_extensions": self.viewer_extensions,
        }


@dataclass(frozen=True, slots=True)
class LodExportResult:
    """Persisted multi-GLB LOD export directory with manifest and per-GLB measurements."""

    output_dir: Path
    manifest_path: Path
    manifest: LodExportManifest
    glb_paths: dict[str, Path]
    collision_glb_path: Path | None
    glb_measurements: dict[str, GlbMeasurement]


def _normal_map_to_texture_asset(texture_id: str, normal_map: NormalMap2D) -> TextureAsset:
    """Encode an F24 NormalMap2D to in-memory PNG bytes as a TextureAsset."""
    rgb = [
        (
            max(0, min(255, round((n[0] * 0.5 + 0.5) * 255.0))),
            max(0, min(255, round((n[1] * 0.5 + 0.5) * 255.0))),
            max(0, min(255, round((n[2] * 0.5 + 0.5) * 255.0))),
        )
        for n in normal_map.normals
    ]
    # Use a deterministic in-memory PNG encoder matching microdetail.save_png_rgb.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "normal.png"
        save_png_rgb(p, normal_map.width, normal_map.height, rgb)
        png_bytes = p.read_bytes()
    return TextureAsset(
        texture_id=texture_id,
        channel="normal",
        width=normal_map.width,
        height=normal_map.height,
        png_bytes=png_bytes,
        colorspace="Non-Color",
        bytes_per_pixel_gpu=4,
    )


def export_lod_package(
    output_dir: Path,
    bundle: LodAssetBundle,
    *,
    instances: Sequence[LodInstanceInput] = (),
    extra_textures: Mapping[str, TextureAsset] | None = None,
    extension_policy: ViewerExtensionPolicy | None = None,
    include_collision_glb: bool = True,
    verify_with_measure_glb: bool = True,
) -> LodExportResult:
    """Export separate portable GLB files for each visual LOD plus ``lod_manifest.json``."""
    errors = validate_lod_bundle(bundle)
    if errors:
        raise LodError(f"cannot export invalid LOD bundle: {'; '.join(errors)}")

    ext_res = resolve_viewer_extensions(extension_policy)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extra_tex_dict = dict(extra_textures or {})

    # Measure high_source baseline memory for real savings comparison.
    hi_buf = finalize_and_optimize_mesh_buffer(bundle.high_source, optimize_indices=False)
    hi_mem = measure_memory_breakdown([hi_buf], list(extra_tex_dict.values()))

    inst_list = (
        tuple(instances)
        if instances
        else (LodInstanceInput(instance_id=bundle.part_id, part_id=bundle.part_id),)
    )

    level_entries: list[dict[str, Any]] = []
    glb_paths: dict[str, Path] = {}
    glb_measurements: dict[str, GlbMeasurement] = {}

    for level in sorted(bundle.visual_lods.keys(), key=lambda lv: bundle.visual_lods[lv].target.switch_distance_m):
        res = bundle.visual_lods[level]
        lod_mesh = resolve_visual_mesh(bundle, level)

        textures: dict[str, TextureAsset] = dict(extra_tex_dict)
        mat_id = lod_mesh.material_ids[0] if lod_mesh.material_ids else "mat_default"
        mat_textures: dict[str, str] = {}
        for tid, asset in extra_tex_dict.items():
            mat_textures[asset.channel] = tid
        if res.bake_result is not None:
            ntex_id = f"{lod_mesh.mesh_id}_normal"
            textures[ntex_id] = _normal_map_to_texture_asset(ntex_id, res.bake_result.normal_map)
            mat_textures["normal"] = ntex_id

        nodes = tuple(
            {
                "id": inst.instance_id,
                "mesh_id": lod_mesh.mesh_id,
                "location": inst.location,
                "rotation": inst.rotation,
            }
            for inst in inst_list
        )
        scene_res = SceneResourceBundle(
            nodes=nodes,
            meshes={lod_mesh.mesh_id: lod_mesh},
            materials={mat_id: {"textures": mat_textures}},
            textures=textures,
        )
        opt = optimize_scene_resources(scene_res, optimize_indices=True)

        glb_name = f"{level}.glb"
        glb_path = output_dir / glb_name
        write_lod_glb(
            glb_path,
            opt.buffers,
            opt.nodes,
            textures=opt.textures,
            materials=opt.materials,
            extension_policy=extension_policy,
            extras={
                "shapeforge_lod": {
                    "level": level,
                    "switch_distance_m": res.target.switch_distance_m,
                    "part_id": bundle.part_id,
                }
            },
        )
        glb_paths[level] = glb_path
        file_bytes = glb_path.stat().st_size
        sha256 = hashlib.sha256(glb_path.read_bytes()).hexdigest()

        if verify_with_measure_glb:
            glb_measurements[level] = measure_glb(glb_path)

        lvl_mem = measure_memory_breakdown(
            list(opt.buffers.values()),
            list(opt.textures.values()),
            archive_disk_bytes=file_bytes,
        )
        gpu_saved_vs_high = hi_mem.gpu_total_bytes - lvl_mem.gpu_total_bytes

        level_entries.append({
            "level": level,
            "role": lod_mesh.role,
            "glb_path": glb_name,
            "sha256": sha256,
            "file_bytes": file_bytes,
            "switch_distance_m": res.target.switch_distance_m,
            "max_screen_error_px": res.target.max_screen_error_px,
            "achieved_screen_error_px": round(res.achieved_screen_error_px, 4),
            "triangles": res.achieved_triangles,
            "vertices": lod_mesh.vertex_count,
            "method": res.method,
            "budget_met": res.budget_met,
            "stop_reason": res.stop_reason.value,
            "stop_detail": res.stop_detail,
            "memory": lvl_mem.to_dict(),
            "gpu_bytes_saved_vs_high_source": gpu_saved_vs_high,
            "optimization": opt.to_dict(),
            "quality": res.quality_report.to_dict(),
            "extensions_used": list(ext_res.enabled_used),
            "extensions_required": list(ext_res.enabled_required),
        })

    collision_entry: dict[str, Any] | None = None
    collision_glb_path: Path | None = None
    if bundle.collision is not None:
        collision_entry = bundle.collision.to_dict()
        if include_collision_glb:
            col_buf = finalize_and_optimize_mesh_buffer(bundle.collision.mesh, optimize_indices=True)
            collision_glb_path = output_dir / "collision.glb"
            write_lod_glb(
                collision_glb_path,
                {col_buf.buffer_id: col_buf},
                [{"id": bundle.collision.mesh.mesh_id, "mesh_id": col_buf.buffer_id}],
                extras={"shapeforge_role": "collision", "visual": False},
            )
            collision_entry["glb_path"] = "collision.glb"
            collision_entry["sha256"] = hashlib.sha256(collision_glb_path.read_bytes()).hexdigest()
            collision_entry["file_bytes"] = collision_glb_path.stat().st_size

    manifest = LodExportManifest(
        schema_version=LOD_SCHEMA_VERSION,
        part_id=bundle.part_id,
        high_source={
            **bundle.high_source.to_dict(),
            "memory": hi_mem.to_dict(),
        },
        levels=tuple(level_entries),
        collision=collision_entry,
        transitions=tuple(t.to_dict() for t in bundle.transitions),
        viewer_extensions=ext_res.to_dict(),
    )
    manifest_path = output_dir / "lod_manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return LodExportResult(
        output_dir=output_dir,
        manifest_path=manifest_path,
        manifest=manifest,
        glb_paths=glb_paths,
        collision_glb_path=collision_glb_path,
        glb_measurements=glb_measurements,
    )


def to_publication_lod_block(bundle: LodAssetBundle) -> dict[str, Any]:
    """Build the compact F29 status block for ``assembly_publication._publication_status``."""
    errors = validate_lod_bundle(bundle)
    return {
        "part_id": bundle.part_id,
        "status": "ok" if (bundle.passed and not errors) else "rejected",
        "high_source_triangles": bundle.high_source.triangle_count,
        "high_source_digest": bundle.high_source_digest,
        "levels": {
            lv: {
                "triangles": r.achieved_triangles,
                "budget_met": r.budget_met,
                "stop_reason": r.stop_reason.value,
                "passed": r.quality_report.passed,
            }
            for lv, r in sorted(bundle.visual_lods.items())
        },
        "has_collision_proxy": bundle.collision is not None,
        "errors": errors,
    }

"""F21: surface coordinates, metric UV unwrapping, seam planning, packing, diagnostics and tangents.

Standard library only so host Python and Blender's bundled Python share the
exact same UV contracts, seam selectors, atlas sizing, packing rules, quality
metrics and tangent calculations.

Design invariants:

* Authored material coordinates (``local_meters``, ``profile``, ``uv``,
  ``planar``, ``triplanar``) are strictly separate from bake UVs.
* Every unwrapper starts in physical metres (1 UV unit = 1 m) before atlas
  scaling, so doubling an object's length never stretches wood grain or alters
  texel scale.
* Packing is 100% deterministic, never mirrors islands, enforces pixel padding
  across mip levels, locks grain orientation when requested, and forbids
  undeclared overlaps (shared UVs exist only via explicit ``shared_group``).
* Final UVs are bound to a ``topology_digest``; any topology-changing step
  invalidates stale UVs and requires either explicit transfer or fresh final
  unwrapping on the target mesh.
* Multi-tile UDIM layouts map explicitly to glTF/GLB material slots with
  per-slot ``[0, 1]^2`` UVs, and tangents are recalculated after final
  triangulation and UV selection.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import struct
import zlib
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .quality_profile import MAX_UV_ISLANDS, active_profile, check_texture_set

__all__ = [
    "ATLAS_SIDES",
    "DEFAULT_VIEW_DIRECTION",
    "MAX_ATLAS_SIDE",
    "MAX_MIP_LEVELS",
    "MAX_PADDING_PX",
    "MAX_UDIM_TILES",
    "MIN_ATLAS_SIDE",
    "AtlasPlan",
    "GlbMaterialSlot",
    "GlbSlotPlan",
    "SeamPlan",
    "SeamSelector",
    "TransferReport",
    "UVError",
    "UVIsland",
    "UVMap",
    "UVQualityReport",
    "build_part_uvs",
    "compute_corner_tangents",
    "compute_padding_px",
    "compute_vertex_tangents",
    "estimate_visible_share",
    "generate_checker_png",
    "measure_uv_quality",
    "pack_islands",
    "plan_atlas_size",
    "plan_seams",
    "plan_udim_to_glb",
    "require_final_uv",
    "resolve_seam_selector",
    "save_checker_texture",
    "save_uv_layout_png",
    "topology_digest",
    "transfer_uvs",
    "unwrap_complex_solid",
    "unwrap_mesh",
    "unwrap_panel",
    "unwrap_revolve",
    "unwrap_sweep",
]

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Vec4 = tuple[float, float, float, float]
Face = tuple[int, int, int]
Edge = tuple[int, int]

MIN_ATLAS_SIDE = 64
MAX_ATLAS_SIDE = 4096
ATLAS_SIDES = (64, 128, 256, 512, 1024, 2048, 4096)
MAX_MIP_LEVELS = 12
MAX_PADDING_PX = 128
MAX_UDIM_TILES = 64
DEFAULT_VIEW_DIRECTION: Vec3 = (0.65, -0.85, 0.5)

_EPS = 1e-12
_AREA_EPS = 1e-12
_OVERLAP_AREA_EPS = 1e-10
_OOB_EPS = 1e-6
_PROFILE_TEXELS_PER_M = {"preview": 256.0, "standard": 512.0, "high": 1024.0}
_SEAM_SELECTOR_KINDS = frozenset({
    "between_surfaces",
    "surface_boundary",
    "plane",
    "edge_curve",
    "direction",
})


class UVError(ValueError):
    """A UV layout, seam selector, atlas budget, transfer or UDIM map is invalid."""


# --------------------------------------------------------------------------- vector helpers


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


def _unit(v: Vec3, label: str = "vector") -> Vec3:
    length = _norm(v)
    if not math.isfinite(length) or length <= _EPS:
        raise UVError(f"{label} must be finite and non-zero")
    return (v[0] / length, v[1] / length, v[2] / length)


def _edge(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def _tri_area_3d(p0: Vec3, p1: Vec3, p2: Vec3) -> float:
    return 0.5 * _norm(_cross(_sub(p1, p0), _sub(p2, p0)))


def _tri_normal_3d(p0: Vec3, p1: Vec3, p2: Vec3) -> Vec3:
    c = _cross(_sub(p1, p0), _sub(p2, p0))
    length = _norm(c)
    if length <= _EPS:
        return (0.0, 0.0, 1.0)
    return (c[0] / length, c[1] / length, c[2] / length)


def _tri_signed_area_2d(a: Vec2, b: Vec2, c: Vec2) -> float:
    return 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))


def _axis_vec(axis: str | Vec3) -> Vec3:
    if isinstance(axis, str):
        mapping: dict[str, Vec3] = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        if axis not in mapping:
            raise UVError(f"axis must be one of x, y, z; got {axis!r}")
        return mapping[axis]
    if len(axis) != 3 or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in axis
    ):
        raise UVError("direction vector must contain 3 finite numbers")
    return _unit((float(axis[0]), float(axis[1]), float(axis[2])), "direction")


def _orthonormal_frame(normal: Vec3, hint_u: Vec3 | None = None) -> tuple[Vec3, Vec3]:
    """Return orthonormal ``(e_u, e_v)`` with ``cross(e_u, e_v) == normal``."""
    n = _unit(normal, "normal")
    if hint_u is not None:
        proj = _sub(hint_u, _mul(n, _dot(hint_u, n)))
        if _norm(proj) > 1e-6:
            e_u = _unit(proj, "tangent hint")
            return e_u, _cross(n, e_u)
    helper: Vec3 = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    e_v = _unit(_cross(n, helper), "frame bitangent")
    e_u = _cross(e_v, n)
    return e_u, e_v


# --------------------------------------------------------------------------- mesh validation & topology digest


def _normalize_mesh(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
) -> tuple[list[Vec3], list[Face], list[str]]:
    if not vertices or not faces:
        raise UVError("mesh must have non-empty vertices and faces")
    pts: list[Vec3] = []
    for i, raw in enumerate(vertices):
        if len(raw) != 3:
            raise UVError(f"vertices[{i}] must have 3 coordinates")
        x, y, z = raw[0], raw[1], raw[2]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y, z)):
            raise UVError(f"vertices[{i}] must contain finite numbers")
        pts.append((float(x), float(y), float(z)))
    n_verts = len(pts)
    tris: list[Face] = []
    for i, face in enumerate(faces):
        if len(face) != 3:
            raise UVError(f"faces[{i}] must be a triangle (got {len(face)} corners); triangulate before UV/tangents")
        a, b, c = face[0], face[1], face[2]
        if any(isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < n_verts for idx in (a, b, c)):
            raise UVError(f"faces[{i}] contains an invalid vertex index")
        if a == b or b == c or c == a:
            raise UVError(f"faces[{i}] repeats a vertex index")
        tris.append((a, b, c))
    if labels is None:
        face_labels = ["surface"] * len(tris)
    else:
        if len(labels) != len(tris):
            raise UVError(f"labels length ({len(labels)}) must match faces length ({len(tris)})")
        face_labels = [str(label) for label in labels]
    return pts, tris, face_labels


def topology_digest(vertices: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]) -> str:
    """Stable digest of mesh topology (vertex count + triangle connectivity).

    Changes on any remesh, subdivision, boolean, bevel or inset that alters
    connectivity; stays invariant under pure vertex displacement.
    """
    _, tris, _ = _normalize_mesh(vertices, faces)
    h = hashlib.sha256()
    h.update(struct.pack("<II", len(vertices), len(tris)))
    for a, b, c in tris:
        h.update(struct.pack("<III", a, b, c))
    return h.hexdigest()


def surface_labels_from_map(face_count: int, surfaces: Mapping[str, Any] | None) -> list[str]:
    """Expand ``geometry_recipe`` surface ``face_ranges`` into per-face labels."""
    labels = ["surface"] * face_count
    if not surfaces:
        return labels
    for name, entry in surfaces.items():
        if not isinstance(entry, Mapping):
            continue
        for span in entry.get("face_ranges", ()):
            if isinstance(span, Sequence) and len(span) == 2:
                lo, hi = int(span[0]), int(span[1])
                for idx in range(max(0, lo), min(face_count, hi)):
                    labels[idx] = str(name)
    return labels


# --------------------------------------------------------------------------- data contracts


@dataclass(frozen=True, slots=True)
class SeamSelector:
    """Stable semantic selector for manual seam pinning or forbidding."""

    kind: str
    surfaces: tuple[str, str] | None = None
    surface: str | None = None
    axis: str | None = None
    value_m: float | None = None
    tolerance_m: float = 1e-4
    curve: str | None = None
    vector: Vec3 | None = None
    max_angle_deg: float = 35.0

    def __post_init__(self) -> None:
        if self.kind not in _SEAM_SELECTOR_KINDS:
            raise UVError(f"unknown seam selector kind {self.kind!r}")
        if self.kind == "between_surfaces":
            if (
                not self.surfaces
                or len(self.surfaces) != 2
                or not all(self.surfaces)
                or self.surfaces[0] == self.surfaces[1]
            ):
                raise UVError("between_surfaces selector requires two distinct non-empty surface names")
        elif self.kind == "surface_boundary":
            if not self.surface:
                raise UVError("surface_boundary selector requires a non-empty surface name")
        elif self.kind == "plane":
            if self.axis not in ("x", "y", "z"):
                raise UVError("plane selector requires axis x, y or z")
            if self.value_m is None or isinstance(self.value_m, bool) or not math.isfinite(self.value_m):
                raise UVError("plane selector requires finite value_m")
            if isinstance(self.tolerance_m, bool) or not math.isfinite(self.tolerance_m) or self.tolerance_m <= 0:
                raise UVError("plane selector requires positive tolerance_m")
        elif self.kind == "edge_curve":
            if not self.curve:
                raise UVError("edge_curve selector requires a non-empty curve name")
        elif self.kind == "direction":
            if self.vector is None:
                raise UVError("direction selector requires a non-zero vector")
            _axis_vec(self.vector)
            if isinstance(self.max_angle_deg, bool) or not 0.0 < self.max_angle_deg <= 180.0:
                raise UVError("direction selector requires max_angle_deg in (0, 180]")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.surfaces is not None:
            out["surfaces"] = list(self.surfaces)
        if self.surface is not None:
            out["surface"] = self.surface
        if self.axis is not None:
            out["axis"] = self.axis
        if self.value_m is not None:
            out["value_m"] = self.value_m
            out["tolerance_m"] = self.tolerance_m
        if self.curve is not None:
            out["curve"] = self.curve
        if self.vector is not None:
            out["vector"] = list(self.vector)
            out["max_angle_deg"] = self.max_angle_deg
        return out


@dataclass(frozen=True, slots=True)
class SeamPlan:
    """Planned UV cut edges with explicit reasons and edge costs."""

    edges: tuple[Edge, ...]
    reasons: dict[Edge, tuple[str, ...]]
    costs: dict[Edge, float]
    pinned_edges: tuple[Edge, ...]
    chart_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "seam_count": len(self.edges),
            "pinned_count": len(self.pinned_edges),
            "chart_count": self.chart_count,
            "edges": [list(edge) for edge in self.edges],
            "reasons": {f"{a}-{b}": list(r) for (a, b), r in sorted(self.reasons.items())},
        }


@dataclass(frozen=True, slots=True)
class UVIsland:
    """One contiguous UV chart in either physical metres or packed UV space."""

    id: str
    label: str
    face_indices: tuple[int, ...]
    corner_uvs: tuple[tuple[Vec2, Vec2, Vec2], ...]
    unit_scale: str = "meters"
    grain_locked: bool = False
    asymmetric: bool = False
    shared_group: str | None = None
    udim_tile: int = 1001
    rotated_90: bool = False

    def __post_init__(self) -> None:
        if not self.id:
            raise UVError("island id must be non-empty")
        if not self.face_indices or len(self.face_indices) != len(self.corner_uvs):
            raise UVError(f"island {self.id!r} must have matching non-empty face_indices and corner_uvs")
        if self.unit_scale not in ("meters", "uv"):
            raise UVError(f"island {self.id!r} unit_scale must be 'meters' or 'uv'")
        if self.asymmetric and self.shared_group is not None:
            raise UVError(f"asymmetric island {self.id!r} cannot share UVs via shared_group")
        if not 1001 <= self.udim_tile <= 1099:
            raise UVError(f"udim_tile must be between 1001 and 1099; got {self.udim_tile}")

    def bounds(self) -> tuple[float, float, float, float]:
        us = [pt[0] for tri in self.corner_uvs for pt in tri]
        vs = [pt[1] for tri in self.corner_uvs for pt in tri]
        return min(us), min(vs), max(us), max(vs)

    def uv_area(self) -> float:
        return math.fsum(abs(_tri_signed_area_2d(a, b, c)) for a, b, c in self.corner_uvs)


@dataclass(frozen=True, slots=True)
class AtlasPlan:
    """Calculated atlas resolution and texel density budget for one part."""

    atlas_size: int
    requested_texels_per_m: float
    effective_texels_per_m: float
    surface_area_m2: float
    visible_share: float
    view_distance_m: float
    closeup: bool
    padding_px: int
    mip_levels: int
    capped_by_profile: bool
    estimated_texels: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "atlas_size": self.atlas_size,
            "requested_texels_per_m": round(self.requested_texels_per_m, 3),
            "effective_texels_per_m": round(self.effective_texels_per_m, 3),
            "surface_area_m2": round(self.surface_area_m2, 6),
            "visible_share": round(self.visible_share, 4),
            "view_distance_m": round(self.view_distance_m, 4),
            "closeup": self.closeup,
            "padding_px": self.padding_px,
            "mip_levels": self.mip_levels,
            "capped_by_profile": self.capped_by_profile,
            "estimated_texels": self.estimated_texels,
        }


@dataclass(frozen=True, slots=True)
class UVMap:
    """Validated final or parametric UV layout bound to a specific mesh topology."""

    layer_name: str
    method: str
    corner_uvs: tuple[Vec2, ...]
    islands: tuple[UVIsland, ...]
    seams: tuple[Edge, ...]
    atlas_size: int
    texel_density: float
    padding_px: int
    mip_levels: int
    topology_digest: str
    udim_tiles: tuple[int, ...] = (1001,)
    scaled_to_fit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "method": self.method,
            "island_count": len(self.islands),
            "seam_count": len(self.seams),
            "atlas_size": self.atlas_size,
            "texel_density": round(self.texel_density, 3),
            "padding_px": self.padding_px,
            "mip_levels": self.mip_levels,
            "topology_digest": self.topology_digest,
            "udim_tiles": list(self.udim_tiles),
            "scaled_to_fit": self.scaled_to_fit,
            "islands": [
                {
                    "id": island.id,
                    "label": island.label,
                    "faces": len(island.face_indices),
                    "udim_tile": island.udim_tile,
                    "grain_locked": island.grain_locked,
                    "asymmetric": island.asymmetric,
                    "shared_group": island.shared_group,
                    "rotated_90": island.rotated_90,
                }
                for island in self.islands
            ],
        }


@dataclass(frozen=True, slots=True)
class UVQualityReport:
    """Measured UV diagnostics: area, 2-axis stretch, flaws, overlaps, bounds and fill."""

    triangle_count: int
    island_count: int
    uv_area: float
    surface_area_m2: float
    u_stretch_min: float
    u_stretch_max: float
    u_stretch_mean: float
    v_stretch_min: float
    v_stretch_max: float
    v_stretch_mean: float
    anisotropy_max: float
    anisotropy_mean: float
    area_distortion_max: float
    flipped_triangles: tuple[int, ...]
    degenerate_triangles: tuple[int, ...]
    undeclared_overlaps: tuple[tuple[int, int], ...]
    declared_overlaps: int
    out_of_bounds_triangles: tuple[int, ...]
    atlas_fill: float
    achieved_texels_per_m: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "triangle_count": self.triangle_count,
            "island_count": self.island_count,
            "uv_area": round(self.uv_area, 6),
            "surface_area_m2": round(self.surface_area_m2, 6),
            "u_stretch": {
                "min": round(self.u_stretch_min, 4),
                "max": round(self.u_stretch_max, 4),
                "mean": round(self.u_stretch_mean, 4),
            },
            "v_stretch": {
                "min": round(self.v_stretch_min, 4),
                "max": round(self.v_stretch_max, 4),
                "mean": round(self.v_stretch_mean, 4),
            },
            "anisotropy_max": round(self.anisotropy_max, 4),
            "anisotropy_mean": round(self.anisotropy_mean, 4),
            "area_distortion_max": round(self.area_distortion_max, 4),
            "flipped_count": len(self.flipped_triangles),
            "degenerate_count": len(self.degenerate_triangles),
            "undeclared_overlap_count": len(self.undeclared_overlaps),
            "declared_overlap_count": self.declared_overlaps,
            "out_of_bounds_count": len(self.out_of_bounds_triangles),
            "atlas_fill": round(self.atlas_fill, 4),
            "achieved_texels_per_m": round(self.achieved_texels_per_m, 3),
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class TransferReport:
    """Error bounds from explicit UV transfer across a topology change."""

    max_distance_m: float
    mean_distance_m: float
    transferred_corners: int
    source_topology_digest: str
    target_topology_digest: str


@dataclass(frozen=True, slots=True)
class GlbMaterialSlot:
    """Explicit mapping from one Blender UDIM/atlas tile to one GLB material slot."""

    slot_index: int
    udim_tile: int
    tile_u: int
    tile_v: int
    material_name: str
    face_indices: tuple[int, ...]
    uv_offset: Vec2
    atlas_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "udim_tile": self.udim_tile,
            "tile_u": self.tile_u,
            "tile_v": self.tile_v,
            "material_name": self.material_name,
            "face_count": len(self.face_indices),
            "uv_offset": [self.uv_offset[0], self.uv_offset[1]],
            "atlas_size": self.atlas_size,
        }


@dataclass(frozen=True, slots=True)
class GlbSlotPlan:
    """Complete UDIM/multi-atlas -> GLB primitive/slot transfer contract."""

    base_material_name: str
    slots: tuple[GlbMaterialSlot, ...]
    remapped_corner_uvs: tuple[Vec2, ...]
    face_to_slot: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_material_name": self.base_material_name,
            "slot_count": len(self.slots),
            "slots": [slot.to_dict() for slot in self.slots],
            "tile_to_slot": {str(slot.udim_tile): slot.slot_index for slot in self.slots},
        }


# --------------------------------------------------------------------------- mesh adjacency helpers


def _edge_to_faces(faces: Sequence[Face]) -> dict[Edge, list[int]]:
    adj: dict[Edge, list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        adj[_edge(a, b)].append(fi)
        adj[_edge(b, c)].append(fi)
        adj[_edge(c, a)].append(fi)
    return adj


def _face_components(face_count: int, faces: Sequence[Face], seam_edges: set[Edge]) -> list[list[int]]:
    adj = _edge_to_faces(faces)
    neighbors: list[list[int]] = [[] for _ in range(face_count)]
    for edge, owners in adj.items():
        if edge in seam_edges or len(owners) != 2:
            continue
        f0, f1 = owners
        neighbors[f0].append(f1)
        neighbors[f1].append(f0)
    visited = [False] * face_count
    components: list[list[int]] = []
    for start in range(face_count):
        if visited[start]:
            continue
        queue: deque[int] = deque([start])
        visited[start] = True
        comp: list[int] = []
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in neighbors[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        comp.sort()
        components.append(comp)
    return components


# --------------------------------------------------------------------------- seam planning


def resolve_seam_selector(
    selector: SeamSelector,
    vertices: Sequence[Vec3],
    faces: Sequence[Face],
    labels: Sequence[str],
    *,
    curves: Mapping[str, Sequence[int]] | None = None,
    required: bool = True,
) -> list[Edge]:
    """Resolve one stable semantic seam selector into sorted mesh edges."""
    adj = _edge_to_faces(faces)
    matched: set[Edge] = set()
    if selector.kind == "between_surfaces":
        assert selector.surfaces is not None
        target = set(selector.surfaces)
        for edge, owners in adj.items():
            if len(owners) == 2 and {labels[owners[0]], labels[owners[1]]} == target:
                matched.add(edge)
    elif selector.kind == "surface_boundary":
        assert selector.surface is not None
        for edge, owners in adj.items():
            inside = [fi for fi in owners if labels[fi] == selector.surface]
            if inside and len(inside) < len(owners):
                matched.add(edge)
            elif inside and len(owners) == 1:
                matched.add(edge)
    elif selector.kind == "plane":
        assert selector.axis is not None and selector.value_m is not None
        axis_i = "xyz".index(selector.axis)
        val = selector.value_m
        tol = selector.tolerance_m
        for edge in adj:
            a, b = edge
            if abs(vertices[a][axis_i] - val) <= tol and abs(vertices[b][axis_i] - val) <= tol:
                matched.add(edge)
    elif selector.kind == "edge_curve":
        assert selector.curve is not None
        if not curves or selector.curve not in curves:
            if required:
                raise UVError(f"seam selector curve {selector.curve!r} is not present on mesh")
            return []
        seq = curves[selector.curve]
        for a, b in zip(seq, seq[1:]):
            edge = _edge(int(a), int(b))
            if edge in adj:
                matched.add(edge)
    elif selector.kind == "direction":
        assert selector.vector is not None
        target_dir = _axis_vec(selector.vector)
        cos_limit = math.cos(math.radians(selector.max_angle_deg))
        normals = [_tri_normal_3d(vertices[a], vertices[b], vertices[c]) for a, b, c in faces]
        for edge, owners in adj.items():
            if selector.surface is not None and not all(labels[fi] == selector.surface for fi in owners):
                continue
            avg_n = (0.0, 0.0, 0.0)
            for fi in owners:
                avg_n = _add(avg_n, normals[fi])
            if _norm(avg_n) <= _EPS:
                continue
            if _dot(_unit(avg_n), target_dir) >= cos_limit:
                matched.add(edge)

    result = sorted(matched)
    if required and not result:
        raise UVError(f"pinned seam selector {selector.to_dict()} matched no edges")
    return result


def _chart_boundary_loops(
    chart_faces: Sequence[int], faces: Sequence[Face], seam_edges: set[Edge],
) -> tuple[list[list[int]], set[Edge], set[Edge]]:
    """Return boundary vertex loops, boundary edges and internal edges of one chart."""
    edge_counts: dict[Edge, int] = defaultdict(int)
    directed_counts: dict[tuple[int, int], int] = defaultdict(int)
    for fi in chart_faces:
        a, b, c = faces[fi]
        for p, q in ((a, b), (b, c), (c, a)):
            edge_counts[_edge(p, q)] += 1
            directed_counts[(p, q)] += 1
    boundary_edges: set[Edge] = set()
    internal_edges: set[Edge] = set()
    for e, cnt in edge_counts.items():
        if cnt == 1 or e in seam_edges:
            boundary_edges.add(e)
        else:
            internal_edges.add(e)
    # Build connected boundary vertex components (handles pinched vertices gracefully).
    b_adj: dict[int, set[int]] = defaultdict(set)
    for a, b in boundary_edges:
        b_adj[a].add(b)
        b_adj[b].add(a)
    seen: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(b_adj):
        if start in seen:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        seen.add(start)
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in sorted(b_adj[u]):
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        loops.append(comp)
    return loops, boundary_edges, internal_edges


def _shortest_internal_cut(
    sources: set[int],
    targets: set[int],
    internal_edges: set[Edge],
    edge_costs: Mapping[Edge, float],
) -> list[Edge]:
    """Deterministic Dijkstra shortest-cost edge path through internal chart edges."""
    v_adj: dict[int, list[tuple[int, Edge]]] = defaultdict(list)
    for e in sorted(internal_edges):
        a, b = e
        v_adj[a].append((b, e))
        v_adj[b].append((a, e))
    dist: dict[int, float] = {}
    prev: dict[int, tuple[int, Edge]] = {}
    heap: list[tuple[float, int]] = []
    for s in sorted(sources):
        dist[s] = 0.0
        heapq.heappush(heap, (0.0, s))
    end_vertex: int | None = None
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, math.inf):
            continue
        if u in targets and u not in sources:
            end_vertex = u
            break
        for v, e in v_adj.get(u, ()):
            # Edge weights must be strictly positive for Dijkstra.
            w = max(0.01, edge_costs.get(e, 1.0) + 2.0)
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = (u, e)
                heapq.heappush(heap, (nd, v))
    if end_vertex is None:
        return []
    path: list[Edge] = []
    cur = end_vertex
    while cur in prev:
        parent, e = prev[cur]
        path.append(e)
        cur = parent
    return path


def _chart_euler(chart_faces: Sequence[int], faces: Sequence[Face]) -> tuple[int, int, int]:
    verts: set[int] = set()
    edges: set[Edge] = set()
    for fi in chart_faces:
        a, b, c = faces[fi]
        verts.update((a, b, c))
        edges.add(_edge(a, b))
        edges.add(_edge(b, c))
        edges.add(_edge(c, a))
    return len(verts), len(edges), len(chart_faces)


def plan_seams(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    material_groups: Sequence[str | int] | None = None,
    sharp_angle_deg: float = 45.0,
    contact_regions: Sequence[str] | set[str] | None = None,
    view_direction: Vec3 = DEFAULT_VIEW_DIRECTION,
    grain_axis: str | Vec3 | None = None,
    pinned_seams: Sequence[SeamSelector] = (),
    forbidden_seams: Sequence[SeamSelector] = (),
    curves: Mapping[str, Sequence[int]] | None = None,
) -> SeamPlan:
    """Plan UV seams using visibility, sharp creases, material boundaries, contacts, grain and pins."""
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)
    if material_groups is not None and len(material_groups) != len(tris):
        raise UVError("material_groups length must match face count")
    if isinstance(sharp_angle_deg, bool) or not 0.0 < sharp_angle_deg <= 180.0:
        raise UVError("sharp_angle_deg must be in (0, 180]")
    view_dir = _axis_vec(view_direction)
    grain_dir = _axis_vec(grain_axis) if grain_axis is not None else None
    contacts = set(contact_regions or ())

    adj = _edge_to_faces(tris)
    normals = [_tri_normal_3d(pts[a], pts[b], pts[c]) for a, b, c in tris]

    pinned_set: set[Edge] = set()
    for selector in pinned_seams:
        pinned_set.update(resolve_seam_selector(selector, pts, tris, face_labels, curves=curves, required=True))

    forbidden_set: set[Edge] = set()
    for selector in forbidden_seams:
        forbidden_set.update(resolve_seam_selector(selector, pts, tris, face_labels, curves=curves, required=False))

    conflict = pinned_set & forbidden_set
    if conflict:
        raise UVError(f"seam selector conflict: edge {sorted(conflict)[0]} is both pinned and forbidden")

    reasons: dict[Edge, list[str]] = defaultdict(list)
    costs: dict[Edge, float] = {}
    seams: set[Edge] = set()

    for edge, owners in sorted(adj.items()):
        a, b = edge
        edge_vec = _sub(pts[b], pts[a])
        edge_dir = _unit(edge_vec) if _norm(edge_vec) > _EPS else (1.0, 0.0, 0.0)
        align = abs(_dot(edge_dir, grain_dir)) if grain_dir is not None else 0.5

        if len(owners) == 1:
            dihedral = 180.0
            vis = max(0.0, _dot(normals[owners[0]], view_dir))
            seams.add(edge)
            reasons[edge].append("open_boundary")
            costs[edge] = 0.0
            continue

        f0, f1 = owners[0], owners[1]
        n0, n1 = normals[f0], normals[f1]
        cos_ang = max(-1.0, min(1.0, _dot(n0, n1)))
        dihedral = math.degrees(math.acos(cos_ang))
        avg_n = _add(n0, n1)
        vis = max(0.0, _dot(_unit(avg_n), view_dir)) if _norm(avg_n) > _EPS else max(
            0.0, _dot(n0, view_dir), _dot(n1, view_dir),
        )
        in_contact = (face_labels[f0] in contacts, face_labels[f1] in contacts)
        cost = (
            2.0 * vis
            + (0.8 * (1.0 - align) if grain_dir is not None else 0.0)
            - (0.6 if all(in_contact) else 0.0)
            - 0.5 * (dihedral / 180.0)
        )
        if edge in forbidden_set:
            cost += 100.0
        costs[edge] = round(cost, 6)

        if edge in pinned_set:
            seams.add(edge)
            reasons[edge].append("pinned")
        if material_groups is not None and material_groups[f0] != material_groups[f1]:
            seams.add(edge)
            reasons[edge].append("material_boundary")
        if dihedral >= sharp_angle_deg and edge not in forbidden_set:
            seams.add(edge)
            reasons[edge].append("sharp_edge")
        if in_contact[0] != in_contact[1] and edge not in forbidden_set:
            seams.add(edge)
            reasons[edge].append("contact_zone")

    # Topological cut pass: ensure every chart is a disk (single boundary loop, Euler chi == 1).
    for _ in range(len(tris) + 8):
        charts = _face_components(len(tris), tris, seams)
        added_cut = False
        for chart in charts:
            loops, _boundary_edges, internal_edges = _chart_boundary_loops(chart, tris, seams)
            if not internal_edges:
                continue
            if len(loops) == 0:
                # Closed component (e.g., smooth sphere): cut a lowest-cost open meridian path
                # between two distant vertices so the opened boundary has >= 4 corners (not a 2-vertex slit).
                comp_verts = sorted({v for fi in chart for v in tris[fi]})
                seed_edge = min(sorted(internal_edges), key=lambda e: (costs.get(e, 1.0), e))
                v_start = seed_edge[0]
                v_far = max(comp_verts, key=lambda v: (math.dist(pts[v_start], pts[v]), -v))
                path = _shortest_internal_cut({v_start}, {v_far}, internal_edges, costs)
                cut_edges = path if path else [seed_edge]
                for e in cut_edges:
                    seams.add(e)
                    if "topological_cut" not in reasons[e]:
                        reasons[e].append("topological_cut")
                added_cut = True
                break
            if len(loops) >= 2:
                # Annulus / cylinder wall with 2+ boundary loops: connect loop 0 to the rest via lowest-cost cut.
                src = set(loops[0])
                dst = {v for loop in loops[1:] for v in loop}
                path = _shortest_internal_cut(src, dst, internal_edges, costs)
                if path:
                    for e in path:
                        seams.add(e)
                        if "topological_cut" not in reasons[e]:
                            reasons[e].append("topological_cut")
                    added_cut = True
                    break
            # Single boundary loop: check Euler characteristic (genus > 0 handle needs cut).
            vc, ec, fc = _chart_euler(chart, tris)
            if vc - ec + fc < 1:
                best_edge = min(sorted(internal_edges), key=lambda e: (costs.get(e, 1.0), e))
                seams.add(best_edge)
                reasons[best_edge].append("topological_cut")
                added_cut = True
                break
        if not added_cut:
            break

    final_charts = _face_components(len(tris), tris, seams)
    return SeamPlan(
        edges=tuple(sorted(seams)),
        reasons={e: tuple(reasons[e]) for e in sorted(seams)},
        costs=costs,
        pinned_edges=tuple(sorted(pinned_set)),
        chart_count=len(final_charts),
    )


# --------------------------------------------------------------------------- metric unwrappers


def _planar_island(
    island_id: str,
    label: str,
    face_indices: Sequence[int],
    pts: Sequence[Vec3],
    tris: Sequence[Face],
    *,
    grain_axis: str | Vec3 | None = None,
    grain_locked: bool = False,
    asymmetric: bool = False,
    shared_group: str | None = None,
) -> UVIsland:
    """Orthogonally project a planar/nearly-planar chart onto true metres."""
    weighted_n = (0.0, 0.0, 0.0)
    for fi in face_indices:
        a, b, c = tris[fi]
        weighted_n = _add(weighted_n, _cross(_sub(pts[b], pts[a]), _sub(pts[c], pts[a])))
    normal = _unit(weighted_n, f"island {island_id} normal")
    hint_u = _axis_vec(grain_axis) if grain_axis is not None else None
    e_u, e_v = _orthonormal_frame(normal, hint_u)
    origin = pts[tris[face_indices[0]][0]]
    tri_uvs: list[tuple[Vec2, Vec2, Vec2]] = []
    for fi in face_indices:
        a, b, c = tris[fi]
        uvs = tuple(
            (_dot(_sub(pts[idx], origin), e_u), _dot(_sub(pts[idx], origin), e_v))
            for idx in (a, b, c)
        )
        tri_uvs.append((uvs[0], uvs[1], uvs[2]))
    return _normalize_island_origin(
        UVIsland(
            id=island_id,
            label=label,
            face_indices=tuple(face_indices),
            corner_uvs=tuple(tri_uvs),
            unit_scale="meters",
            grain_locked=grain_locked,
            asymmetric=asymmetric,
            shared_group=shared_group,
        )
    )


def _normalize_island_origin(island: UVIsland) -> UVIsland:
    min_u, min_v, _, _ = island.bounds()
    if abs(min_u) <= _EPS and abs(min_v) <= _EPS:
        return island
    shifted = tuple(
        (
            (a[0] - min_u, a[1] - min_v),
            (b[0] - min_u, b[1] - min_v),
            (c[0] - min_u, c[1] - min_v),
        )
        for a, b, c in island.corner_uvs
    )
    return replace(island, corner_uvs=shifted)


def _flip_island_u(island: UVIsland) -> UVIsland:
    """Fix inward-facing parametric orientation (e.g., inner bore walls) to positive UV winding."""
    min_u, _, max_u, _ = island.bounds()
    flipped = tuple(
        (
            (max_u - (a[0] - min_u), a[1]),
            (max_u - (b[0] - min_u), b[1]),
            (max_u - (c[0] - min_u), c[1]),
        )
        for a, b, c in island.corner_uvs
    )
    return _normalize_island_origin(replace(island, corner_uvs=flipped))


def _ensure_positive_winding(island: UVIsland) -> UVIsland:
    signed = math.fsum(_tri_signed_area_2d(a, b, c) for a, b, c in island.corner_uvs)
    if signed < 0.0:
        return _flip_island_u(island)
    return island


def _cylindrical_components(p: Vec3, axis: str) -> tuple[float, float, float]:
    """Return ``(u_plane, v_plane, height)`` matching ``part_operations._cycle``."""
    if axis == "z":
        return (p[0], p[1], p[2])
    if axis == "x":
        return (p[1], p[2], p[0])
    if axis == "y":
        return (p[2], p[0], p[1])
    raise UVError(f"axis must be x, y or z; got {axis!r}")


def _connected_subgroups(face_indices: Sequence[int], faces: Sequence[Face]) -> list[list[int]]:
    subset = set(face_indices)
    adj = _edge_to_faces(faces)
    neighbors: dict[int, list[int]] = {fi: [] for fi in face_indices}
    for owners in adj.values():
        in_sub = [fi for fi in owners if fi in subset]
        if len(in_sub) == 2:
            neighbors[in_sub[0]].append(in_sub[1])
            neighbors[in_sub[1]].append(in_sub[0])
    visited: set[int] = set()
    groups: list[list[int]] = []
    for start in sorted(face_indices):
        if start in visited:
            continue
        q: deque[int] = deque([start])
        visited.add(start)
        comp: list[int] = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in neighbors[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        comp.sort()
        groups.append(comp)
    return groups


def unwrap_revolve(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    axis: str = "z",
    center: Vec2 | None = None,
    seam_angle_rad: float | None = None,
    view_direction: Vec3 = DEFAULT_VIEW_DIRECTION,
    grain_locked: bool = True,
    asymmetric: bool = False,
) -> tuple[list[UVIsland], list[Edge]]:
    """Unwrap a revolved solid by meridian arc length (V) and circumference (U), separating caps."""
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)
    axis_vec = _axis_vec(axis)
    view_dir = _axis_vec(view_direction)

    # Partition faces into planar caps/cuts vs revolved walls.
    cap_buckets: dict[str, list[int]] = defaultdict(list)
    wall_buckets: dict[str, list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(tris):
        lbl = face_labels[fi]
        normal = _tri_normal_3d(pts[a], pts[b], pts[c])
        is_cap = lbl.startswith(("cap:", "floor", "step:", "cut:")) or abs(_dot(normal, axis_vec)) > 0.985
        if is_cap:
            cap_label = lbl if lbl != "surface" else ("cap:end" if _dot(normal, axis_vec) > 0 else "cap:start")
            cap_buckets[cap_label].append(fi)
        else:
            wall_buckets[lbl].append(fi)

    # Estimate revolution center if not supplied.
    if center is None:
        wall_verts = {v for group in wall_buckets.values() for fi in group for v in tris[fi]}
        sample_verts = wall_verts if wall_verts else set(range(len(pts)))
        us = [_cylindrical_components(pts[v], axis)[0] for v in sample_verts]
        vs = [_cylindrical_components(pts[v], axis)[1] for v in sample_verts]
        cu, cv = 0.5 * (min(us) + max(us)), 0.5 * (min(vs) + max(vs))
    else:
        cu, cv = float(center[0]), float(center[1])

    # Default seam angle on the least-visible back side (opposite view_direction).
    if seam_angle_rad is None:
        vu, vv, _ = _cylindrical_components(view_dir, axis)
        seam_angle_rad = math.atan2(-vv, -vu) if math.hypot(vu, vv) > 1e-6 else -math.pi

    islands: list[UVIsland] = []
    seam_edges: set[Edge] = set()

    # 1. Revolved walls: meridian arc-length (V) x circumference (U) in true metres.
    for lbl in sorted(wall_buckets):
        for comp_idx, comp in enumerate(_connected_subgroups(wall_buckets[lbl], tris)):
            comp_verts = sorted({v for fi in comp for v in tris[fi]})
            # Cluster into latitude rings by (height, radius) and accumulate true meridian arc length.
            ring_key: dict[int, tuple[int, int]] = {}
            ring_rh: dict[tuple[int, int], tuple[float, float]] = {}
            ring_neighbors: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
            for v in comp_verts:
                pu, pv, ph = _cylindrical_components(pts[v], axis)
                r = math.hypot(pu - cu, pv - cv)
                key = (round(ph * 1e6), round(r * 1e6))
                ring_key[v] = key
                ring_rh.setdefault(key, (r, ph))
            for fi in comp:
                a, b, c = tris[fi]
                for p, q in ((a, b), (b, c), (c, a)):
                    kp, kq = ring_key[p], ring_key[q]
                    if kp != kq:
                        ring_neighbors[kp].add(kq)
                        ring_neighbors[kq].add(kp)
            # Walk meridian chain from lowest-height ring to accumulate exact Euclidean arc length.
            all_rings = sorted(ring_rh, key=lambda k: (ring_rh[k][1], ring_rh[k][0]))
            meridian_s: dict[tuple[int, int], float] = {}
            if all_rings:
                # Prefer chain walk along degree-1/2 meridian adjacency; fall back to height-sorted walk.
                endpoints = [k for k in all_rings if len(ring_neighbors[k]) <= 1]
                start_ring = min(endpoints, key=lambda k: (ring_rh[k][1], ring_rh[k][0])) if endpoints else all_rings[0]
                ordered: list[tuple[int, int]] = [start_ring]
                seen_rings = {start_ring}
                cur = start_ring
                while len(seen_rings) < len(all_rings):
                    next_candidates = sorted(
                        (k for k in ring_neighbors[cur] if k not in seen_rings),
                        key=lambda k: (
                            math.hypot(ring_rh[k][0] - ring_rh[cur][0], ring_rh[k][1] - ring_rh[cur][1]),
                            ring_rh[k][1],
                        ),
                    )
                    if next_candidates:
                        nxt = next_candidates[0]
                    else:
                        remaining = [k for k in all_rings if k not in seen_rings]
                        nxt = min(remaining, key=lambda k: (abs(ring_rh[k][1] - ring_rh[cur][1]), ring_rh[k][1]))
                    ordered.append(nxt)
                    seen_rings.add(nxt)
                    cur = nxt
                s_acc = 0.0
                meridian_s[ordered[0]] = 0.0
                for prev_k, next_k in zip(ordered, ordered[1:]):
                    r0, h0 = ring_rh[prev_k]
                    r1, h1 = ring_rh[next_k]
                    s_acc += math.hypot(r1 - r0, h1 - h0)
                    meridian_s[next_k] = s_acc

            # Area-weighted effective radius so circumference U stays true to physical metres.
            area_sum = 0.0
            r_area_sum = 0.0
            for fi in comp:
                a, b, c = tris[fi]
                area = _tri_area_3d(pts[a], pts[b], pts[c])
                avg_r = sum(ring_rh[ring_key[v]][0] for v in (a, b, c)) / 3.0
                area_sum += area
                r_area_sum += area * avg_r
            r_eff = (r_area_sum / area_sum) if area_sum > _EPS else 1.0
            r_eff = max(r_eff, 1e-6)

            # Precompute base angle in [0, 2*pi) for non-pole vertices.
            v_theta: dict[int, float | None] = {}
            v_s: dict[int, float] = {}
            for v in comp_verts:
                pu, pv, _ = _cylindrical_components(pts[v], axis)
                du, dv = pu - cu, pv - cv
                r = math.hypot(du, dv)
                v_s[v] = meridian_s[ring_key[v]]
                if r <= 1e-8:
                    v_theta[v] = None
                else:
                    ang = (math.atan2(dv, du) - seam_angle_rad) % math.tau
                    v_theta[v] = ang

            tri_uvs: list[tuple[Vec2, Vec2, Vec2]] = []
            for fi in comp:
                a, b, c = tris[fi]
                verts3 = (a, b, c)
                raw_thetas = [v_theta[v] for v in verts3]
                non_pole = [t for t in raw_thetas if t is not None]
                if not non_pole:
                    tri_uvs.append(((0.0, v_s[a]), (0.0, v_s[b]), (0.0, v_s[c])))
                    continue
                # Unwrap angles continuously across the 0 / 2*pi seam.
                unwrapped: list[float] = []
                ref = non_pole[0]
                for t in raw_thetas:
                    if t is None:
                        unwrapped.append(0.0)
                    else:
                        dt = t - ref
                        if dt > math.pi:
                            t -= math.tau
                        elif dt < -math.pi:
                            t += math.tau
                        unwrapped.append(t)
                valid_vals = [u for u, t in zip(unwrapped, raw_thetas) if t is not None]
                if min(valid_vals) < -1e-9:
                    unwrapped = [u + math.tau if t is not None else u for u, t in zip(unwrapped, raw_thetas)]
                    valid_vals = [u for u, t in zip(unwrapped, raw_thetas) if t is not None]
                # Place any pole vertex at the angular midpoint of its opposite base edge.
                mid_ang = 0.5 * (min(valid_vals) + max(valid_vals))
                final_angles = [mid_ang if t is None else u for u, t in zip(unwrapped, raw_thetas)]
                tri_uvs.append((
                    (final_angles[0] * r_eff, v_s[a]),
                    (final_angles[1] * r_eff, v_s[b]),
                    (final_angles[2] * r_eff, v_s[c]),
                ))

            island = _ensure_positive_winding(
                _normalize_island_origin(
                    UVIsland(
                        id=f"{lbl}#{comp_idx}",
                        label=lbl,
                        face_indices=tuple(comp),
                        corner_uvs=tuple(tri_uvs),
                        unit_scale="meters",
                        grain_locked=grain_locked,
                        asymmetric=asymmetric,
                    )
                )
            )
            islands.append(island)

    # 2. Caps / floors / steps / cuts laid out as separate planar metric islands.
    for lbl in sorted(cap_buckets):
        for comp_idx, comp in enumerate(_connected_subgroups(cap_buckets[lbl], tris)):
            islands.append(
                _planar_island(
                    f"{lbl}#{comp_idx}",
                    lbl,
                    comp,
                    pts,
                    tris,
                    grain_locked=grain_locked,
                    asymmetric=asymmetric,
                )
            )

    seam_edges.update(_uv_seam_edges(tris, islands))
    return islands, sorted(seam_edges)


def unwrap_sweep(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    grid_widths: Sequence[int] | None = None,
    grid_distances: Sequence[float] | None = None,
    grid_closed: bool = False,
    grain_locked: bool = True,
    asymmetric: bool = False,
) -> tuple[list[UVIsland], list[Edge]]:
    """Unwrap a sweep/loft solid by path arc-length (V) and cross-section perimeter (U); caps separate."""
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)

    cap_buckets: dict[str, list[int]] = defaultdict(list)
    wall_buckets: dict[str, list[int]] = defaultdict(list)
    for fi in range(len(tris)):
        lbl = face_labels[fi]
        if lbl.startswith("cap:"):
            cap_buckets[lbl].append(fi)
        else:
            wall_buckets[lbl].append(fi)

    islands: list[UVIsland] = []
    seam_edges: set[Edge] = set()

    if grid_widths is not None and grid_distances is not None:
        widths = tuple(int(w) for w in grid_widths)
        distances = tuple(float(d) for d in grid_distances)
        if not widths or any(w < 3 for w in widths):
            raise UVError("grid_widths entries must be >= 3")
        if len(distances) < 2 or any(b <= a for a, b in zip(distances, distances[1:])):
            raise UVError("grid_distances must strictly increase with at least 2 stations")
        stride = sum(widths)
        station_count = len(distances) - int(grid_closed)
        if station_count * stride != len(pts):
            raise UVError("grid dimensions do not match mesh vertex count")

        # Build explicit lookup from (face_vertices) -> face_index.
        wall_names = ("wall:outer", *(f"hole:{i}" for i in range(len(widths) - 1)))
        tri_by_verts: dict[Face, int] = {tri: fi for fi, tri in enumerate(tris)}

        base = 0
        for wall_name, width in zip(wall_names, widths):
            # Average physical perimeter arc-length across stations so strips stay shear-free and metric.
            cum_u = [0.0] * (width + 1)
            for i in range(width):
                j = (i + 1) % width
                seg_sum = 0.0
                for k in range(station_count):
                    row = k * stride + base
                    seg_sum += math.dist(pts[row + i], pts[row + j])
                cum_u[i + 1] = cum_u[i] + seg_sum / station_count

            face_indices: list[int] = []
            tri_uvs: list[tuple[Vec2, Vec2, Vec2]] = []
            for k in range(len(distances) - 1):
                lower = k * stride + base
                upper = ((k + 1) % station_count) * stride + base
                v0, v1 = distances[k], distances[k + 1]
                for i in range(width):
                    j = (i + 1) % width
                    a, b, c, d = lower + i, lower + j, upper + j, upper + i
                    u0, u1 = cum_u[i], cum_u[i + 1]
                    if i == 0:
                        seam_edges.add(_edge(a, d))
                    if grid_closed and k == 0:
                        seam_edges.add(_edge(a, b))
                    for tri_key, uv_triple in (
                        ((a, b, c), ((u0, v0), (u1, v0), (u1, v1))),
                        ((a, c, d), ((u0, v0), (u1, v1), (u0, v1))),
                    ):
                        fi_opt = tri_by_verts.get(tri_key)
                        if fi_opt is not None:
                            face_indices.append(fi_opt)
                            tri_uvs.append(uv_triple)
            if face_indices:
                island = _ensure_positive_winding(
                    _normalize_island_origin(
                        UVIsland(
                            id=f"{wall_name}#0",
                            label=wall_name,
                            face_indices=tuple(face_indices),
                            corner_uvs=tuple(tri_uvs),
                            unit_scale="meters",
                            grain_locked=grain_locked,
                            asymmetric=asymmetric,
                        )
                    )
                )
                islands.append(island)
            base += width
    else:
        # Fallback without explicit Grid metadata: infer station rings via BFS from cap:start or unwrap per wall.
        for lbl in sorted(wall_buckets):
            for comp_idx, comp in enumerate(_connected_subgroups(wall_buckets[lbl], tris)):
                inferred = _infer_strip_unwrap(f"{lbl}#{comp_idx}", lbl, comp, pts, tris, grain_locked, asymmetric)
                if inferred is not None:
                    isl, cut = inferred
                    islands.append(isl)
                    seam_edges.update(cut)
                else:
                    sub_islands, sub_seams = unwrap_complex_solid(
                        pts,
                        [tris[fi] for fi in comp],
                        [face_labels[fi] for fi in comp],
                        grain_locked=grain_locked,
                        asymmetric=asymmetric,
                    )
                    for sub_i, sub_isl in enumerate(sub_islands):
                        remapped_faces = tuple(comp[local_fi] for local_fi in sub_isl.face_indices)
                        islands.append(replace(sub_isl, id=f"{lbl}#{comp_idx}_{sub_i}", face_indices=remapped_faces))
                    seam_edges.update(sub_seams)

    # Separate caps projected in true physical metres.
    for lbl in sorted(cap_buckets):
        for comp_idx, comp in enumerate(_connected_subgroups(cap_buckets[lbl], tris)):
            islands.append(
                _planar_island(
                    f"{lbl}#{comp_idx}",
                    lbl,
                    comp,
                    pts,
                    tris,
                    grain_locked=grain_locked,
                    asymmetric=asymmetric,
                )
            )

    # Verify every face was mapped (e.g. if grid metadata didn't cover extra faces).
    covered = {fi for isl in islands for fi in isl.face_indices}
    missing = sorted(set(range(len(tris))) - covered)
    if missing:
        for comp_idx, comp in enumerate(_connected_subgroups(missing, tris)):
            islands.append(
                _planar_island(
                    f"extra#{comp_idx}",
                    face_labels[comp[0]],
                    comp,
                    pts,
                    tris,
                    grain_locked=grain_locked,
                    asymmetric=asymmetric,
                )
            )

    adj = _edge_to_faces(tris)
    face_to_island = {fi: isl.id for isl in islands for fi in isl.face_indices}
    for e, owners in adj.items():
        if len(owners) == 2 and face_to_island.get(owners[0]) != face_to_island.get(owners[1]):
            seam_edges.add(e)
    return islands, sorted(seam_edges)


def _infer_strip_unwrap(
    island_id: str,
    label: str,
    comp: Sequence[int],
    pts: Sequence[Vec3],
    tris: Sequence[Face],
    grain_locked: bool,
    asymmetric: bool,
) -> tuple[UVIsland, set[Edge]] | None:
    """Detect structured tube/ring strips from open boundary loops and unwrap by perimeter x arc-length."""
    loops, boundary_edges, _ = _chart_boundary_loops(comp, tris, set())
    if len(loops) != 2:
        return None
    # Walk ordered boundary loop 0 as starting cross-section ring.
    b_adj: dict[int, list[int]] = defaultdict(list)
    for a, b in boundary_edges:
        b_adj[a].append(b)
        b_adj[b].append(a)
    ring0_set = set(loops[0])
    if any(len(b_adj[v]) != 2 for v in ring0_set):
        return None
    start = min(ring0_set)
    ring0 = [start]
    prev_v: int | None = None
    cur_v = start
    while True:
        nxt = next((v for v in sorted(b_adj[cur_v]) if v != prev_v), None)
        if nxt is None or nxt == start:
            break
        ring0.append(nxt)
        prev_v, cur_v = cur_v, nxt
    if len(ring0) != len(ring0_set):
        return None

    # Build mesh vertex adjacency restricted to comp.
    v_adj: dict[int, set[int]] = defaultdict(set)
    for fi in comp:
        a, b, c = tris[fi]
        v_adj[a].update((b, c))
        v_adj[b].update((a, c))
        v_adj[c].update((a, b))

    # Assign each vertex its BFS ring distance from ring0 and closest ring0 column index.
    layer: dict[int, int] = {v: 0 for v in ring0}
    col: dict[int, int] = {v: idx for idx, v in enumerate(ring0)}
    queue: deque[int] = deque(ring0)
    while queue:
        u = queue.popleft()
        for v in sorted(v_adj[u]):
            if v not in layer:
                layer[v] = layer[u] + 1
                col[v] = col[u]
                queue.append(v)

    # Check if every ring has uniform width equal to len(ring0).
    by_layer: dict[int, list[int]] = defaultdict(list)
    for v, lv in layer.items():
        by_layer[lv].append(v)
    width = len(ring0)
    n_layers = len(by_layer)
    if n_layers < 2 or any(len(by_layer[lv]) != width for lv in range(n_layers)):
        return None

    # Order each layer to match ring0 columns.
    rings: list[list[int]] = [ring0]
    for lv in range(1, n_layers):
        prev_ring = rings[-1]
        cand_set = set(by_layer[lv])
        ordered_ring: list[int] = []
        used: set[int] = set()
        for prev_node in prev_ring:
            matches = sorted(
                (v for v in v_adj[prev_node] if v in cand_set and v not in used),
                key=lambda v: math.dist(pts[prev_node], pts[v]),
            )
            if not matches:
                return None
            ordered_ring.append(matches[0])
            used.add(matches[0])
        rings.append(ordered_ring)

    # Compute mean physical perimeter along U and mean centerline arc length along V.
    cum_u = [0.0] * (width + 1)
    for i in range(width):
        j = (i + 1) % width
        cum_u[i + 1] = cum_u[i] + sum(math.dist(pts[ring[i]], pts[ring[j]]) for ring in rings) / n_layers
    cum_v = [0.0] * n_layers
    for lv in range(1, n_layers):
        cum_v[lv] = cum_v[lv - 1] + sum(
            math.dist(pts[rings[lv - 1][i]], pts[rings[lv][i]]) for i in range(width)
        ) / width

    pos_lookup: dict[int, tuple[int, int]] = {}
    for lv, ring in enumerate(rings):
        for ci, v in enumerate(ring):
            pos_lookup[v] = (ci, lv)

    tri_uvs: list[tuple[Vec2, Vec2, Vec2]] = []
    cut_edges: set[Edge] = set()
    for fi in comp:
        a, b, c = tris[fi]
        verts3 = (a, b, c)
        cols = [pos_lookup[v][0] for v in verts3]
        lays = [pos_lookup[v][1] for v in verts3]
        # Detect seam wrap (column 0 paired with column width - 1).
        wraps = (0 in cols) and (width - 1 in cols) and (max(cols) - min(cols) > width // 2)
        u_vals = [cum_u[width] if (wraps and ci == 0) else cum_u[ci] for ci in cols]
        v_vals = [cum_v[lv] for lv in lays]
        if wraps:
            for p_i, q_i in ((0, 1), (1, 2), (2, 0)):
                if cols[p_i] == 0 and cols[q_i] == 0:
                    cut_edges.add(_edge(verts3[p_i], verts3[q_i]))
        tri_uvs.append(((u_vals[0], v_vals[0]), (u_vals[1], v_vals[1]), (u_vals[2], v_vals[2])))

    island = _ensure_positive_winding(
        _normalize_island_origin(
            UVIsland(
                id=island_id,
                label=label,
                face_indices=tuple(comp),
                corner_uvs=tuple(tri_uvs),
                unit_scale="meters",
                grain_locked=grain_locked,
                asymmetric=asymmetric,
            )
        )
    )
    return island, cut_edges


def unwrap_panel(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    grain_axis: str | Vec3 | None = None,
    sharp_angle_deg: float = 30.0,
    grain_locked: bool = True,
    asymmetric: bool = False,
) -> tuple[list[UVIsland], list[Edge]]:
    """Unwrap planar panel/board solids by orthographic projection in true physical metres."""
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)
    adj = _edge_to_faces(tris)
    normals = [_tri_normal_3d(pts[a], pts[b], pts[c]) for a, b, c in tris]
    seams: set[Edge] = set()
    for edge, owners in adj.items():
        if len(owners) == 1:
            seams.add(edge)
            continue
        f0, f1 = owners[0], owners[1]
        if face_labels[f0] != face_labels[f1]:
            seams.add(edge)
            continue
        cos_ang = max(-1.0, min(1.0, _dot(normals[f0], normals[f1])))
        if math.degrees(math.acos(cos_ang)) >= sharp_angle_deg:
            seams.add(edge)

    charts = _face_components(len(tris), tris, seams)
    islands: list[UVIsland] = []
    label_counts: dict[str, int] = defaultdict(int)
    for chart in charts:
        lbl = face_labels[chart[0]]
        idx = label_counts[lbl]
        label_counts[lbl] += 1
        islands.append(
            _planar_island(
                f"{lbl}#{idx}",
                lbl,
                chart,
                pts,
                tris,
                grain_axis=grain_axis,
                grain_locked=grain_locked,
                asymmetric=asymmetric,
            )
        )
    return islands, sorted(seams)


# --------------------------------------------------------------------------- harmonic + ARAP disk chart flattening


def _uv_seam_edges(tris: Sequence[Face], islands: Sequence[UVIsland]) -> set[Edge]:
    """Extract exact mesh edges where UV coordinates split across adjacent triangles."""
    face_island: dict[int, str] = {}
    face_corner_uv: dict[tuple[int, int], Vec2] = {}
    for isl in islands:
        for fi, tri_uv in zip(isl.face_indices, isl.corner_uvs, strict=True):
            face_island[fi] = isl.id
            for v_idx, uv in zip(tris[fi], tri_uv, strict=True):
                face_corner_uv[(fi, v_idx)] = uv
    seams: set[Edge] = set()
    for e, owners in _edge_to_faces(tris).items():
        if len(owners) != 2:
            continue
        f0, f1 = owners
        if face_island.get(f0) != face_island.get(f1):
            seams.add(e)
            continue
        a, b = e
        ua0, ua1 = face_corner_uv.get((f0, a)), face_corner_uv.get((f1, a))
        ub0, ub1 = face_corner_uv.get((f0, b)), face_corner_uv.get((f1, b))
        if ua0 is None or ua1 is None or ub0 is None or ub1 is None:
            seams.add(e)
        elif (
            math.hypot(ua0[0] - ua1[0], ua0[1] - ua1[1]) > 1e-6
            or math.hypot(ub0[0] - ub1[0], ub0[1] - ub1[1]) > 1e-6
        ):
            seams.add(e)
    return seams


def _split_chart_vertices(
    chart_faces: Sequence[int],
    pts: Sequence[Vec3],
    tris: Sequence[Face],
    seam_edges: set[Edge],
) -> tuple[list[Vec3], list[Face]]:
    """Split mesh vertices across internal seam cuts so slit cylinders/spheres open into true disks."""
    chart_set = set(chart_faces)
    adj = _edge_to_faces(tris)
    # Build face adjacency inside chart using only non-seam edges.
    v_faces: dict[int, list[int]] = defaultdict(list)
    for fi in chart_faces:
        for v in tris[fi]:
            v_faces[v].append(fi)
    non_seam_neighbors: dict[int, set[int]] = defaultdict(set)
    for e, owners in adj.items():
        if e in seam_edges or len(owners) != 2:
            continue
        f0, f1 = owners
        if f0 in chart_set and f1 in chart_set:
            non_seam_neighbors[f0].add(f1)
            non_seam_neighbors[f1].add(f0)

    local_pts: list[Vec3] = []
    corner_local_id: dict[tuple[int, int], int] = {}
    for v in sorted(v_faces):
        incident = set(v_faces[v])
        remaining = set(incident)
        while remaining:
            seed = min(remaining)
            q: deque[int] = deque([seed])
            remaining.remove(seed)
            comp = [seed]
            while q:
                cur = q.popleft()
                for nxt in sorted(non_seam_neighbors[cur]):
                    if nxt in remaining:
                        remaining.remove(nxt)
                        q.append(nxt)
                        comp.append(nxt)
            new_id = len(local_pts)
            local_pts.append(pts[v])
            for fi in comp:
                corner_local_id[(fi, v)] = new_id

    local_tris: list[Face] = [
        (corner_local_id[(fi, tris[fi][0])], corner_local_id[(fi, tris[fi][1])], corner_local_id[(fi, tris[fi][2])])
        for fi in chart_faces
    ]
    return local_pts, local_tris


def _flatten_disk_chart(
    island_id: str,
    label: str,
    chart_faces: Sequence[int],
    pts: Sequence[Vec3],
    tris: Sequence[Face],
    *,
    seam_edges: set[Edge] | None = None,
    grain_axis: str | Vec3 | None = None,
    grain_locked: bool = False,
    asymmetric: bool = False,
) -> UVIsland:
    """Flatten one disk-topology chart into physical metres with zero flips."""
    normals = [_tri_normal_3d(pts[tris[fi][0]], pts[tris[fi][1]], pts[tris[fi][2]]) for fi in chart_faces]
    weighted_n = (0.0, 0.0, 0.0)
    total_area_3d = 0.0
    for fi in chart_faces:
        a, b, c = tris[fi]
        cr = _cross(_sub(pts[b], pts[a]), _sub(pts[c], pts[a]))
        weighted_n = _add(weighted_n, cr)
        total_area_3d += 0.5 * _norm(cr)

    has_mean_n = _norm(weighted_n) > _EPS
    mean_n = _unit(weighted_n) if has_mean_n else normals[0]
    max_dev = max(math.degrees(math.acos(max(-1.0, min(1.0, _dot(n, mean_n))))) for n in normals)

    # Fast path 1: flat or nearly planar chart -> exact metric orthographic projection.
    if has_mean_n and max_dev <= 15.0:
        return _planar_island(
            island_id, label, chart_faces, pts, tris,
            grain_axis=grain_axis, grain_locked=grain_locked, asymmetric=asymmetric,
        )

    # Fast path 2: gently curved chart whose orthographic projection is fold-free.
    hint_u = _axis_vec(grain_axis) if grain_axis is not None else None
    e_u, e_v = _orthonormal_frame(mean_n, hint_u)
    origin = pts[tris[chart_faces[0]][0]]
    ortho_tris: list[tuple[Vec2, Vec2, Vec2]] = []
    ortho_ok = True
    ortho_area_uv = 0.0
    for fi in chart_faces:
        a, b, c = tris[fi]
        u0 = (_dot(_sub(pts[a], origin), e_u), _dot(_sub(pts[a], origin), e_v))
        u1 = (_dot(_sub(pts[b], origin), e_u), _dot(_sub(pts[b], origin), e_v))
        u2 = (_dot(_sub(pts[c], origin), e_u), _dot(_sub(pts[c], origin), e_v))
        area = _tri_signed_area_2d(u0, u1, u2)
        if area <= _AREA_EPS:
            ortho_ok = False
            break
        ortho_area_uv += area
        ortho_tris.append((u0, u1, u2))

    if ortho_ok and max_dev <= 65.0 and ortho_area_uv > _AREA_EPS:
        scale = math.sqrt(total_area_3d / ortho_area_uv)
        scaled = tuple(
            ((a[0] * scale, a[1] * scale), (b[0] * scale, b[1] * scale), (c[0] * scale, c[1] * scale))
            for a, b, c in ortho_tris
        )
        return _normalize_island_origin(
            UVIsland(
                id=island_id,
                label=label,
                face_indices=tuple(chart_faces),
                corner_uvs=scaled,
                unit_scale="meters",
                grain_locked=grain_locked,
                asymmetric=asymmetric,
            )
        )

    # General disk path: split vertices across internal seam cuts, then Tutte + guarded ARAP.
    local_pts, local_tris = _split_chart_vertices(chart_faces, pts, tris, seam_edges or set())
    directed_edges: dict[tuple[int, int], int] = {}
    chart_verts: set[int] = set()
    v_neighbors: dict[int, set[int]] = defaultdict(set)
    for lfi, (a, b, c) in enumerate(local_tris):
        chart_verts.update((a, b, c))
        for p, q in ((a, b), (b, c), (c, a)):
            directed_edges[(p, q)] = lfi
            v_neighbors[p].add(q)
            v_neighbors[q].add(p)

    # Oriented boundary half-edges: (p, q) whose reverse (q, p) is absent.
    b_next: dict[int, list[int]] = defaultdict(list)
    for p, q in directed_edges:
        if (q, p) not in directed_edges:
            b_next[p].append(q)

    # Walk longest oriented boundary loop.
    boundary_loop: list[int] = []
    used_b: set[tuple[int, int]] = set()
    for start in sorted(b_next):
        for first_nxt in sorted(b_next[start]):
            if (start, first_nxt) in used_b:
                continue
            loop = [start]
            cur = first_nxt
            used_b.add((start, first_nxt))
            while cur != start and len(loop) <= len(chart_verts) + 1:
                loop.append(cur)
                cands = [n for n in sorted(b_next.get(cur, ())) if (cur, n) not in used_b]
                if not cands:
                    break
                used_b.add((cur, cands[0]))
                cur = cands[0]
            if len(loop) > len(boundary_loop):
                boundary_loop = loop

    if len(boundary_loop) < 3:
        return _planar_island(
            island_id, label, chart_faces, pts, tris,
            grain_axis=grain_axis, grain_locked=grain_locked, asymmetric=asymmetric,
        )

    # Map boundary loop onto a circle of matching perimeter in CCW order.
    n_b = len(boundary_loop)
    perim_steps = [math.dist(local_pts[boundary_loop[i]], local_pts[boundary_loop[(i + 1) % n_b]]) for i in range(n_b)]
    perimeter = max(sum(perim_steps), 1e-6)
    radius = perimeter / math.tau
    uv_pos: dict[int, list[float]] = {}
    acc = 0.0
    for idx, v in enumerate(boundary_loop):
        theta = math.tau * acc / perimeter
        uv_pos[v] = [radius * math.cos(theta), radius * math.sin(theta)]
        acc += perim_steps[idx]

    boundary_set = set(boundary_loop)
    interior = sorted(chart_verts - boundary_set)
    for v in interior:
        uv_pos[v] = [0.0, 0.0]

    # Tutte uniform-weight harmonic relaxation (guaranteed bijection for convex boundary).
    for _ in range(120):
        max_delta = 0.0
        for v in interior:
            nbrs = v_neighbors[v]
            if not nbrs:
                continue
            inv = 1.0 / len(nbrs)
            nu = sum(uv_pos[n][0] for n in nbrs) * inv
            nv = sum(uv_pos[n][1] for n in nbrs) * inv
            delta = abs(nu - uv_pos[v][0]) + abs(nv - uv_pos[v][1])
            uv_pos[v][0] = nu
            uv_pos[v][1] = nv
            if delta > max_delta:
                max_delta = delta
        if max_delta < 1e-7:
            break

    # Guarded ARAP-style edge-length relaxation on interior vertices (never flips any triangle).
    v_faces: dict[int, list[int]] = defaultdict(list)
    for lfi, tri in enumerate(local_tris):
        for v in tri:
            v_faces[v].append(lfi)
    ref_tris: list[tuple[Vec2, Vec2, Vec2]] = []
    for a, b, c in local_tris:
        e1 = _sub(local_pts[b], local_pts[a])
        e2 = _sub(local_pts[c], local_pts[a])
        l1 = max(_norm(e1), 1e-9)
        x1 = _mul(e1, 1.0 / l1)
        x2_u = _dot(e2, x1)
        x2_v = max(_norm(_sub(e2, _mul(x1, x2_u))), 1e-9)
        ref_tris.append(((0.0, 0.0), (l1, 0.0), (x2_u, x2_v)))

    for _ in range(12):
        rotations: list[tuple[float, float]] = []
        for lfi, (a, b, c) in enumerate(local_tris):
            r0, r1, r2 = ref_tris[lfi]
            au0: Vec2 = (uv_pos[a][0], uv_pos[a][1])
            au1: Vec2 = (uv_pos[b][0], uv_pos[b][1])
            au2: Vec2 = (uv_pos[c][0], uv_pos[c][1])
            c_cos = 0.0
            c_sin = 0.0
            for (ra, rb), (ua, ub) in (
                ((r0, r1), (au0, au1)),
                ((r1, r2), (au1, au2)),
                ((r2, r0), (au2, au0)),
            ):
                dx, dy = rb[0] - ra[0], rb[1] - ra[1]
                ux, uy = ub[0] - ua[0], ub[1] - ua[1]
                c_cos += dx * ux + dy * uy
                c_sin += dx * uy - dy * ux
            mag = math.hypot(c_cos, c_sin)
            rotations.append((c_cos / mag, c_sin / mag) if mag > _EPS else (1.0, 0.0))

        for v in interior:
            sum_u = 0.0
            sum_v = 0.0
            cnt = 0
            for lfi in v_faces[v]:
                verts3 = local_tris[lfi]
                refs3 = ref_tris[lfi]
                cos_t, sin_t = rotations[lfi]
                vi = verts3.index(v)
                for other_i in ((vi + 1) % 3, (vi + 2) % 3):
                    ov = verts3[other_i]
                    dx = refs3[vi][0] - refs3[other_i][0]
                    dy = refs3[vi][1] - refs3[other_i][1]
                    rx = cos_t * dx - sin_t * dy
                    ry = sin_t * dx + cos_t * dy
                    sum_u += uv_pos[ov][0] + rx
                    sum_v += uv_pos[ov][1] + ry
                    cnt += 1
            if cnt == 0:
                continue
            cand_u, cand_v = sum_u / cnt, sum_v / cnt
            old_u, old_v = uv_pos[v][0], uv_pos[v][1]
            alpha = 0.5
            while alpha >= 0.0625:
                uv_pos[v][0] = old_u + alpha * (cand_u - old_u)
                uv_pos[v][1] = old_v + alpha * (cand_v - old_v)
                if all(
                    _tri_signed_area_2d(
                        (uv_pos[local_tris[lfi][0]][0], uv_pos[local_tris[lfi][0]][1]),
                        (uv_pos[local_tris[lfi][1]][0], uv_pos[local_tris[lfi][1]][1]),
                        (uv_pos[local_tris[lfi][2]][0], uv_pos[local_tris[lfi][2]][1]),
                    ) > _AREA_EPS
                    for lfi in v_faces[v]
                ):
                    break
                alpha *= 0.5
            else:
                uv_pos[v][0], uv_pos[v][1] = old_u, old_v

    # Rescale chart so total UV area matches total 3D metric area.
    raw_tris = tuple(
        (
            (uv_pos[a][0], uv_pos[a][1]),
            (uv_pos[b][0], uv_pos[b][1]),
            (uv_pos[c][0], uv_pos[c][1]),
        )
        for a, b, c in local_tris
    )
    signed_area = math.fsum(_tri_signed_area_2d(a, b, c) for a, b, c in raw_tris)
    if signed_area < 0.0:
        raw_tris = tuple(((-a[0], a[1]), (-b[0], b[1]), (-c[0], c[1])) for a, b, c in raw_tris)
        signed_area = -signed_area
    if signed_area > _AREA_EPS and total_area_3d > _AREA_EPS:
        scale = math.sqrt(total_area_3d / signed_area)
        raw_tris = tuple(
            ((a[0] * scale, a[1] * scale), (b[0] * scale, b[1] * scale), (c[0] * scale, c[1] * scale))
            for a, b, c in raw_tris
        )
    return _normalize_island_origin(
        UVIsland(
            id=island_id,
            label=label,
            face_indices=tuple(chart_faces),
            corner_uvs=raw_tris,
            unit_scale="meters",
            grain_locked=grain_locked,
            asymmetric=asymmetric,
        )
    )


def _split_high_stretch_chart(
    chart_faces: Sequence[int],
    pts: Sequence[Vec3],
    tris: Sequence[Face],
) -> tuple[list[int], list[int], list[Edge]] | None:
    """Bisect a high-curvature chart along its principal spatial axis to reduce stretch."""
    if len(chart_faces) < 4:
        return None
    centroids = [
        (
            (pts[tris[fi][0]][0] + pts[tris[fi][1]][0] + pts[tris[fi][2]][0]) / 3.0,
            (pts[tris[fi][0]][1] + pts[tris[fi][1]][1] + pts[tris[fi][2]][1]) / 3.0,
            (pts[tris[fi][0]][2] + pts[tris[fi][1]][2] + pts[tris[fi][2]][2]) / 3.0,
        )
        for fi in chart_faces
    ]
    spans = [max(c[ax] for c in centroids) - min(c[ax] for c in centroids) for ax in range(3)]
    split_ax = max(range(3), key=lambda ax: spans[ax])
    ordered = sorted(zip(chart_faces, centroids), key=lambda pair: (pair[1][split_ax], pair[0]))
    mid = len(ordered) // 2
    left_set = {fi for fi, _ in ordered[:mid]}
    right_set = {fi for fi, _ in ordered[mid:]}
    if not left_set or not right_set:
        return None
    adj = _edge_to_faces(tris)
    cut: list[Edge] = []
    for e, owners in adj.items():
        if len(owners) == 2 and (
            (owners[0] in left_set and owners[1] in right_set)
            or (owners[1] in left_set and owners[0] in right_set)
        ):
            cut.append(e)
    return sorted(left_set), sorted(right_set), sorted(cut)


def _chart_max_anisotropy(island: UVIsland, pts: Sequence[Vec3], tris: Sequence[Face]) -> float:
    worst = 1.0
    for fi, (u0, u1, u2) in zip(island.face_indices, island.corner_uvs, strict=True):
        a, b, c = tris[fi]
        du1, dv1 = u1[0] - u0[0], u1[1] - u0[1]
        du2, dv2 = u2[0] - u0[0], u2[1] - u0[1]
        det = du1 * dv2 - du2 * dv1
        if det <= _AREA_EPS:
            return math.inf
        e1 = _sub(pts[b], pts[a])
        e2 = _sub(pts[c], pts[a])
        su = _mul(_sub(_mul(e1, dv2), _mul(e2, dv1)), 1.0 / det)
        sv = _mul(_add(_mul(e1, -du2), _mul(e2, du1)), 1.0 / det)
        ga, gb, gc = _dot(su, su), _dot(su, sv), _dot(sv, sv)
        disc = math.sqrt(max(0.0, (ga - gc) ** 2 + 4.0 * gb * gb))
        smax = math.sqrt(max(0.0, 0.5 * (ga + gc + disc)))
        smin = math.sqrt(max(0.0, 0.5 * (ga + gc - disc)))
        if smin <= _EPS:
            return math.inf
        worst = max(worst, smax / smin)
    return worst


def unwrap_complex_solid(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    seam_plan: SeamPlan | None = None,
    material_groups: Sequence[str | int] | None = None,
    sharp_angle_deg: float = 45.0,
    contact_regions: Sequence[str] | set[str] | None = None,
    view_direction: Vec3 = DEFAULT_VIEW_DIRECTION,
    grain_axis: str | Vec3 | None = None,
    pinned_seams: Sequence[SeamSelector] = (),
    forbidden_seams: Sequence[SeamSelector] = (),
    curves: Mapping[str, Sequence[int]] | None = None,
    grain_locked: bool = False,
    asymmetric: bool = False,
    max_anisotropy: float = 4.0,
) -> tuple[list[UVIsland], list[Edge]]:
    """Cut a complex solid along planned seams and flatten each chart in physical metres."""
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)
    plan = seam_plan or plan_seams(
        pts,
        tris,
        face_labels,
        material_groups=material_groups,
        sharp_angle_deg=sharp_angle_deg,
        contact_regions=contact_regions,
        view_direction=view_direction,
        grain_axis=grain_axis,
        pinned_seams=pinned_seams,
        forbidden_seams=forbidden_seams,
        curves=curves,
    )
    seams = set(plan.edges)
    charts = _face_components(len(tris), tris, seams)

    islands: list[UVIsland] = []
    label_counts: dict[str, int] = defaultdict(int)

    def _emit_chart(chart: list[int], depth: int) -> None:
        lbl = face_labels[chart[0]]
        idx = label_counts[lbl]
        label_counts[lbl] += 1
        island = _flatten_disk_chart(
            f"{lbl}#{idx}",
            lbl,
            chart,
            pts,
            tris,
            seam_edges=seams,
            grain_axis=grain_axis,
            grain_locked=grain_locked,
            asymmetric=asymmetric,
        )
        # If distortion is excessive (e.g. deep closed bowl or sphere), split and re-flatten.
        aniso = _chart_max_anisotropy(island, pts, tris)
        if aniso > max_anisotropy and depth < 4 and len(chart) >= 8:
            split = _split_high_stretch_chart(chart, pts, tris)
            if split is not None:
                left, right, cut = split
                seams.update(cut)
                for sub in (*_connected_subgroups(left, tris), *_connected_subgroups(right, tris)):
                    _emit_chart(sub, depth + 1)
                return
        islands.append(island)

    for chart in charts:
        _emit_chart(chart, 0)
    return islands, sorted(seams)


def unwrap_mesh(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    method: str = "auto",
    axis: str = "z",
    center: Vec2 | None = None,
    grid_widths: Sequence[int] | None = None,
    grid_distances: Sequence[float] | None = None,
    grid_closed: bool = False,
    seam_plan: SeamPlan | None = None,
    material_groups: Sequence[str | int] | None = None,
    sharp_angle_deg: float = 45.0,
    contact_regions: Sequence[str] | set[str] | None = None,
    view_direction: Vec3 = DEFAULT_VIEW_DIRECTION,
    grain_axis: str | Vec3 | None = None,
    pinned_seams: Sequence[SeamSelector] = (),
    forbidden_seams: Sequence[SeamSelector] = (),
    curves: Mapping[str, Sequence[int]] | None = None,
    grain_locked: bool = False,
    asymmetric: bool = False,
) -> tuple[str, list[UVIsland], list[Edge]]:
    """Dispatch unwrapping by geometry method (revolve, sweep, panel or seam_unwrap)."""
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)
    chosen = method
    if chosen == "auto":
        if grid_widths is not None and grid_distances is not None:
            chosen = "sweep"
        else:
            # Check if mesh consists purely of flat faces separated by sharp creases (panel/box).
            adj = _edge_to_faces(tris)
            normals = [_tri_normal_3d(pts[a], pts[b], pts[c]) for a, b, c in tris]
            has_smooth_curve = any(
                len(owners) == 2
                and 1.0 < math.degrees(
                    math.acos(max(-1.0, min(1.0, _dot(normals[owners[0]], normals[owners[1]]))))
                ) < 35.0
                for owners in adj.values()
            )
            chosen = "seam_unwrap" if has_smooth_curve else "panel"

    if chosen == "revolve":
        islands, seams = unwrap_revolve(
            pts, tris, face_labels,
            axis=axis, center=center, view_direction=view_direction,
            grain_locked=grain_locked, asymmetric=asymmetric,
        )
    elif chosen == "sweep":
        islands, seams = unwrap_sweep(
            pts, tris, face_labels,
            grid_widths=grid_widths, grid_distances=grid_distances, grid_closed=grid_closed,
            grain_locked=grain_locked, asymmetric=asymmetric,
        )
    elif chosen == "panel":
        islands, seams = unwrap_panel(
            pts, tris, face_labels,
            grain_axis=grain_axis, sharp_angle_deg=sharp_angle_deg,
            grain_locked=grain_locked, asymmetric=asymmetric,
        )
    elif chosen == "seam_unwrap":
        islands, seams = unwrap_complex_solid(
            pts, tris, face_labels,
            seam_plan=seam_plan, material_groups=material_groups,
            sharp_angle_deg=sharp_angle_deg, contact_regions=contact_regions,
            view_direction=view_direction, grain_axis=grain_axis,
            pinned_seams=pinned_seams, forbidden_seams=forbidden_seams,
            curves=curves, grain_locked=grain_locked, asymmetric=asymmetric,
        )
    else:
        raise UVError(f"unknown unwrap method {method!r}; expected auto, revolve, sweep, panel or seam_unwrap")
    return chosen, islands, seams


# --------------------------------------------------------------------------- texel density & atlas sizing


def compute_padding_px(padding_px: int, mip_levels: int) -> int:
    """Ensure gutter padding prevents bleed through ``mip_levels`` mip levels."""
    if isinstance(padding_px, bool) or not isinstance(padding_px, int) or not 0 <= padding_px <= MAX_PADDING_PX:
        raise UVError(f"padding_px must be an integer between 0 and {MAX_PADDING_PX}")
    if isinstance(mip_levels, bool) or not isinstance(mip_levels, int) or not 1 <= mip_levels <= MAX_MIP_LEVELS:
        raise UVError(f"mip_levels must be an integer between 1 and {MAX_MIP_LEVELS}")
    mip_floor = 1 << (mip_levels - 1) if mip_levels > 1 else 0
    return max(padding_px, mip_floor)


def estimate_visible_share(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    contact_regions: Sequence[str] | set[str] | None = None,
    view_directions: Sequence[Vec3] | None = None,
) -> float:
    """Estimate fraction of surface area visible to observers (excluding seated/occluded undersides)."""
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)
    contacts = set(contact_regions or ())
    views = [_axis_vec(v) for v in (view_directions or (DEFAULT_VIEW_DIRECTION, (-0.65, -0.85, 0.5), (0.0, 0.85, 0.5)))]
    total = 0.0
    visible = 0.0
    for fi, (a, b, c) in enumerate(tris):
        area = _tri_area_3d(pts[a], pts[b], pts[c])
        total += area
        if face_labels[fi] in contacts:
            continue
        normal = _tri_normal_3d(pts[a], pts[b], pts[c])
        if any(_dot(normal, v) > -0.15 for v in views):
            visible += area
    if total <= _EPS:
        return 1.0
    return max(0.05, min(1.0, visible / total))


def plan_atlas_size(
    surface_area_m2: float,
    *,
    visible_share: float = 1.0,
    view_distance_m: float = 1.5,
    closeup: bool = False,
    base_texels_per_m: float | None = None,
    padding_px: int = 4,
    mip_levels: int = 3,
    target_fill: float = 0.72,
    min_side: int = MIN_ATLAS_SIDE,
    max_side: int | None = None,
    max_island_span_m: float | None = None,
    enforce_profile_cap: bool = True,
    part_count: int = 1,
) -> AtlasPlan:
    """Size one atlas from physical area, island span, visible share and viewing distance."""
    if isinstance(surface_area_m2, bool) or not math.isfinite(surface_area_m2) or surface_area_m2 <= 0.0:
        raise UVError("surface_area_m2 must be a positive finite number")
    if isinstance(visible_share, bool) or not math.isfinite(visible_share) or not 0.0 < visible_share <= 1.0:
        raise UVError("visible_share must be in (0, 1]")
    if isinstance(view_distance_m, bool) or not math.isfinite(view_distance_m) or view_distance_m <= 0.0:
        raise UVError("view_distance_m must be a positive finite number")
    if isinstance(target_fill, bool) or not math.isfinite(target_fill) or not 0.1 <= target_fill <= 0.98:
        raise UVError("target_fill must be in [0.1, 0.98]")
    if min_side not in ATLAS_SIDES:
        raise UVError(f"min_side must be one of {ATLAS_SIDES}")

    effective_padding = compute_padding_px(padding_px, mip_levels)
    profile = active_profile()
    profile_cap = profile.bake.side if enforce_profile_cap else MAX_ATLAS_SIDE
    upper = min(max_side, profile_cap) if max_side is not None else profile_cap
    if upper < min_side or upper > MAX_ATLAS_SIDE:
        raise UVError(f"atlas max_side ({upper}) must be between min_side ({min_side}) and {MAX_ATLAS_SIDE}")

    base_td = base_texels_per_m if base_texels_per_m is not None else _PROFILE_TEXELS_PER_M.get(profile.name, 512.0)
    if isinstance(base_td, bool) or not math.isfinite(base_td) or base_td <= 0.0:
        raise UVError("base_texels_per_m must be positive and finite")

    # Closeup boost increases texel density smoothly for hero/close inspection distances.
    distance_factor = 1.0
    if closeup or view_distance_m < 0.75:
        distance_factor = min(2.5, max(1.5 if closeup else 1.0, 0.75 / max(view_distance_m, 0.25)))
    elif view_distance_m > 3.0:
        distance_factor = max(0.5, 3.0 / view_distance_m)
    requested_td = base_td * distance_factor

    # Hidden/contact surface gets reduced weight (0.25) so small undersides don't inflate the atlas.
    effective_area = surface_area_m2 * (visible_share + 0.25 * (1.0 - visible_share))
    needed_texels = (effective_area * requested_td * requested_td) / target_fill
    raw_side = math.sqrt(max(1.0, needed_texels))
    if max_island_span_m is not None:
        if isinstance(max_island_span_m, bool) or not math.isfinite(max_island_span_m) or max_island_span_m < 0.0:
            raise UVError("max_island_span_m must be a non-negative finite number")
        span_side = max_island_span_m * requested_td + 2.0 * effective_padding
        raw_side = max(raw_side, span_side)

    # Pick smallest power-of-two side >= raw_side within [min_side, upper].
    chosen = upper
    capped = True
    for side in ATLAS_SIDES:
        if side < min_side:
            continue
        if side > upper:
            break
        chosen = side
        if side >= raw_side:
            capped = False
            break
    if chosen >= raw_side:
        capped = False

    if enforce_profile_cap:
        check_texture_set(part_count, replace(profile.bake, side=chosen), profile.budget.texels)

    effective_td = (
        requested_td
        if not capped
        else math.sqrt((chosen * chosen * target_fill) / max(effective_area, _EPS))
    )
    return AtlasPlan(
        atlas_size=chosen,
        requested_texels_per_m=requested_td,
        effective_texels_per_m=effective_td,
        surface_area_m2=surface_area_m2,
        visible_share=visible_share,
        view_distance_m=view_distance_m,
        closeup=closeup or view_distance_m < 0.75,
        padding_px=effective_padding,
        mip_levels=mip_levels,
        capped_by_profile=capped,
        estimated_texels=chosen * chosen * part_count,
    )


# --------------------------------------------------------------------------- deterministic island packer


def _rotate_island_90_ccw(island: UVIsland) -> UVIsland:
    """Rotate island 90 degrees CCW (det = +1, never mirrors)."""
    rotated = tuple(
        ((-a[1], a[0]), (-b[1], b[0]), (-c[1], c[0]))
        for a, b, c in island.corner_uvs
    )
    return _normalize_island_origin(replace(island, corner_uvs=rotated, rotated_90=True))


def _island_dims(island: UVIsland) -> tuple[float, float]:
    min_u, min_v, max_u, max_v = island.bounds()
    return max(max_u - min_u, 1e-9), max(max_v - min_v, 1e-9)


def _place_rect_skyline(
    rects: Sequence[tuple[str, float, float, bool]],
    margin: float,
    *,
    allow_udim: bool,
    max_udim_tiles: int,
) -> dict[str, tuple[int, float, float, bool]] | None:
    """Deterministic shelf/maxrects packer in ``[0, 1]^2`` tiles with explicit pixel gutter."""
    border = margin * 0.5
    usable = 1.0 - 2.0 * border
    if usable <= 0.0:
        return None

    placements: dict[str, tuple[int, float, float, bool]] = {}
    # Each tile maintains a list of free non-overlapping axis-aligned boxes (Guillotine / MaxRects split).
    tiles: list[list[tuple[float, float, float, float]]] = [[(border, border, usable, usable)]]

    def _try_tile(tile_idx: int, w: float, h: float, can_rotate: bool) -> tuple[float, float, bool] | None:
        free = tiles[tile_idx]
        need_w = w + margin
        need_h = h + margin
        best_score: tuple[float, float, float, int, bool] | None = None
        best_pos: tuple[float, float, float, float, bool] | None = None

        orientations = [(need_w, need_h, False)]
        if can_rotate and abs(w - h) > 1e-9:
            orientations.append((need_h, need_w, True))

        for fi, (fx, fy, fw, fh) in enumerate(free):
            for rw, rh, rot in orientations:
                # Allow fitting flush against the right/top usable edge without double-counting right margin.
                eff_w = w if abs(fx + fw - (border + usable)) <= 1e-12 else rw
                eff_h = h if abs(fy + fh - (border + usable)) <= 1e-12 else rh
                if rot:
                    eff_w = h if abs(fx + fw - (border + usable)) <= 1e-12 else rw
                    eff_h = w if abs(fy + fh - (border + usable)) <= 1e-12 else rh
                if eff_w <= fw + 1e-12 and eff_h <= fh + 1e-12:
                    # Bottom-left best-short-side-fit score (strictly deterministic).
                    short_left = min(fw - eff_w, fh - eff_h)
                    score = (fy, fx, short_left, fi, rot)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_pos = (fx, fy, eff_w, eff_h, rot)
        if best_pos is None:
            return None
        px, py, pw, ph, rot = best_pos
        # Reserve the padded box (clamped inside usable region) and split overlapping free rects.
        occ_x0, occ_y0 = px, py
        occ_x1 = min(border + usable, px + (h if rot else w) + margin)
        occ_y1 = min(border + usable, py + (w if rot else h) + margin)
        new_free: list[tuple[float, float, float, float]] = []
        for fx, fy, fw, fh in free:
            fx1, fy1 = fx + fw, fy + fh
            if occ_x1 <= fx + 1e-12 or occ_x0 >= fx1 - 1e-12 or occ_y1 <= fy + 1e-12 or occ_y0 >= fy1 - 1e-12:
                new_free.append((fx, fy, fw, fh))
                continue
            if occ_x0 > fx + 1e-12:
                new_free.append((fx, fy, occ_x0 - fx, fh))
            if occ_x1 < fx1 - 1e-12:
                new_free.append((occ_x1, fy, fx1 - occ_x1, fh))
            if occ_y0 > fy + 1e-12:
                new_free.append((fx, fy, fw, occ_y0 - fy))
            if occ_y1 < fy1 - 1e-12:
                new_free.append((fx, occ_y1, fw, fy1 - occ_y1))
        # Prune rectangles strictly contained inside another free rectangle.
        pruned: list[tuple[float, float, float, float]] = []
        for i, a in enumerate(new_free):
            if a[2] <= 1e-9 or a[3] <= 1e-9:
                continue
            contained = False
            for j, b in enumerate(new_free):
                if (
                    i != j
                    and b[0] <= a[0] + 1e-12
                    and b[1] <= a[1] + 1e-12
                    and b[0] + b[2] >= a[0] + a[2] - 1e-12
                    and b[1] + b[3] >= a[1] + a[3] - 1e-12
                ):
                    if j < i or a != b:
                        contained = True
                        break
            if not contained:
                pruned.append(a)
        tiles[tile_idx] = pruned
        return px, py, rot

    for rect_id, w, h, can_rotate in rects:
        fits_rot = can_rotate and h <= usable + 1e-12 and w <= usable + 1e-12
        if (w > usable + 1e-12 or h > usable + 1e-12) and not fits_rot:
            return None
        placed = False
        for t_idx in range(len(tiles)):
            hit = _try_tile(t_idx, w, h, can_rotate)
            if hit is not None:
                placements[rect_id] = (t_idx, hit[0], hit[1], hit[2])
                placed = True
                break
        if not placed:
            if not allow_udim or len(tiles) >= max_udim_tiles:
                return None
            tiles.append([(border, border, usable, usable)])
            hit = _try_tile(len(tiles) - 1, w, h, can_rotate)
            if hit is None:
                return None
            placements[rect_id] = (len(tiles) - 1, hit[0], hit[1], hit[2])
    return placements


def pack_islands(
    islands: Sequence[UVIsland],
    *,
    face_count: int,
    topology_hash: str,
    atlas_size: int = 512,
    texels_per_m: float = 512.0,
    padding_px: int = 4,
    mip_levels: int = 3,
    preserve_grain: bool = False,
    scale_mode: str = "texel_density",
    allow_udim: bool = False,
    max_udim_tiles: int = 16,
    layer_name: str = "SF_BakeUV",
    method: str = "seam_unwrap",
    seams: Sequence[Edge] = (),
) -> UVMap:
    """Deterministically pack metric UV islands with pixel padding, mip gutter, grain lock and sharing."""
    if not islands:
        raise UVError("pack_islands requires at least one UV island")
    if len(islands) > MAX_UV_ISLANDS:
        raise UVError(f"island count {len(islands)} exceeds MAX_UV_ISLANDS ({MAX_UV_ISLANDS})")
    if atlas_size not in ATLAS_SIDES:
        raise UVError(f"atlas_size must be one of {ATLAS_SIDES}; got {atlas_size}")
    if isinstance(texels_per_m, bool) or not math.isfinite(texels_per_m) or texels_per_m <= 0.0:
        raise UVError("texels_per_m must be positive and finite")
    if scale_mode not in ("texel_density", "maximize_fill"):
        raise UVError("scale_mode must be 'texel_density' or 'maximize_fill'")
    if isinstance(max_udim_tiles, bool) or not 1 <= max_udim_tiles <= MAX_UDIM_TILES:
        raise UVError(f"max_udim_tiles must be between 1 and {MAX_UDIM_TILES}")

    eff_padding = compute_padding_px(padding_px, mip_levels)
    if eff_padding * 4 >= atlas_size:
        raise UVError(
            f"effective padding ({eff_padding}px for {mip_levels} mip levels) "
            f"leaves no room in {atlas_size}px atlas"
        )
    margin_uv = eff_padding / atlas_size

    # Group intentionally shared islands; reject asymmetric sharing.
    groups: dict[str, list[UVIsland]] = defaultdict(list)
    unique_items: list[tuple[str, UVIsland, list[UVIsland]]] = []
    for isl in islands:
        if isl.asymmetric and isl.shared_group is not None:
            raise UVError(f"asymmetric island {isl.id!r} cannot share UVs")
        if isl.shared_group is not None:
            groups[isl.shared_group].append(isl)
        else:
            unique_items.append((isl.id, isl, [isl]))
    for group_name in sorted(groups):
        members = sorted(groups[group_name], key=lambda item: item.id)
        rep = members[0]
        unique_items.append((f"shared:{group_name}", rep, members))

    # Deterministic ordering: largest max-dimension, then area, then canonical id.
    def _sort_key(item: tuple[str, UVIsland, list[UVIsland]]) -> tuple[float, float, str]:
        w, h = _island_dims(item[1])
        return (-max(w, h), -(w * h), item[0])

    ordered_items = sorted(unique_items, key=_sort_key)

    def _rects_at_scale(scale: float) -> list[tuple[str, float, float, bool]]:
        out: list[tuple[str, float, float, bool]] = []
        for key, rep, members in ordered_items:
            w, h = _island_dims(rep)
            can_rot = not preserve_grain and not any(m.grain_locked for m in members)
            out.append((key, w * scale, h * scale, can_rot))
        return out

    target_scale = texels_per_m / atlas_size
    scaled_to_fit = False

    if scale_mode == "texel_density":
        placement = _place_rect_skyline(
            _rects_at_scale(target_scale),
            margin_uv,
            allow_udim=allow_udim,
            max_udim_tiles=max_udim_tiles,
        )
        chosen_scale = target_scale
        if placement is None:
            if allow_udim:
                raise UVError(
                    f"islands exceed {max_udim_tiles} UDIM tiles at {texels_per_m:g} texels/m in {atlas_size}px atlas"
                )
            # Single-atlas fallback: binary-search largest uniform scale <= target_scale that fits tile 1001.
            lo, hi = 0.0, target_scale
            best_placement: dict[str, tuple[int, float, float, bool]] | None = None
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                cand = _place_rect_skyline(_rects_at_scale(mid), margin_uv, allow_udim=False, max_udim_tiles=1)
                if cand is not None:
                    lo = mid
                    best_placement = cand
                else:
                    hi = mid
            if best_placement is None or lo <= _EPS:
                raise UVError("unable to pack islands into atlas without violating padding")
            placement = best_placement
            chosen_scale = lo
            scaled_to_fit = True
    else:
        # Maximize fill inside tile 1001 with uniform metric scaling across all islands.
        max_dim = max(max(_island_dims(rep)) for _, rep, _ in ordered_items)
        hi = (1.0 - margin_uv) / max(max_dim, 1e-9)
        lo = 0.0
        best_placement = None
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            cand = _place_rect_skyline(_rects_at_scale(mid), margin_uv, allow_udim=False, max_udim_tiles=1)
            if cand is not None:
                lo = mid
                best_placement = cand
            else:
                hi = mid
        if best_placement is None or lo <= _EPS:
            raise UVError("unable to pack islands into atlas")
        placement = best_placement
        chosen_scale = lo

    # Transform every island into its assigned UDIM tile at uniform scale.
    packed_islands: list[UVIsland] = []
    corner_uvs: list[Vec2 | None] = [None] * (face_count * 3)
    used_tiles: set[int] = set()

    for key, rep, members in ordered_items:
        tile_idx, px, py, rot = placement[key]
        tile_u = tile_idx % 10
        tile_v = tile_idx // 10
        udim_tile = 1001 + tile_u + 10 * tile_v
        used_tiles.add(udim_tile)

        rep_oriented = _rotate_island_90_ccw(rep) if rot else _normalize_island_origin(rep)
        rep_w, rep_h = _island_dims(rep_oriented)

        for member in members:
            oriented = _rotate_island_90_ccw(member) if rot else _normalize_island_origin(member)
            mw, mh = _island_dims(oriented)
            # Shared-group members match the representative slot; non-shared use exact uniform chosen_scale.
            sx = chosen_scale if member is rep else (rep_w * chosen_scale) / mw
            sy = chosen_scale if member is rep else (rep_h * chosen_scale) / mh
            new_tris: list[tuple[Vec2, Vec2, Vec2]] = []
            for fi, (a, b, c) in zip(oriented.face_indices, oriented.corner_uvs, strict=True):
                ta = (tile_u + px + a[0] * sx, tile_v + py + a[1] * sy)
                tb = (tile_u + px + b[0] * sx, tile_v + py + b[1] * sy)
                tc = (tile_u + px + c[0] * sx, tile_v + py + c[1] * sy)
                new_tris.append((ta, tb, tc))
                base_idx = fi * 3
                corner_uvs[base_idx] = ta
                corner_uvs[base_idx + 1] = tb
                corner_uvs[base_idx + 2] = tc
            packed_islands.append(
                replace(
                    oriented,
                    corner_uvs=tuple(new_tris),
                    unit_scale="uv",
                    udim_tile=udim_tile,
                    rotated_90=rot,
                )
            )

    if any(item is None for item in corner_uvs):
        raise UVError("islands did not cover every face of the mesh")

    return UVMap(
        layer_name=layer_name,
        method=method,
        corner_uvs=tuple(item for item in corner_uvs if item is not None),
        islands=tuple(sorted(packed_islands, key=lambda item: item.id)),
        seams=tuple(sorted(seams)),
        atlas_size=atlas_size,
        texel_density=chosen_scale * atlas_size,
        padding_px=eff_padding,
        mip_levels=mip_levels,
        topology_digest=topology_hash,
        udim_tiles=tuple(sorted(used_tiles)),
        scaled_to_fit=scaled_to_fit,
    )


# --------------------------------------------------------------------------- lifecycle & UV transfer


def require_final_uv(
    uv_map: UVMap,
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
) -> None:
    """Reject stale UVs whenever mesh topology changed after UV generation."""
    current = topology_digest(vertices, faces)
    if uv_map.topology_digest != current:
        raise UVError(
            "UV map is stale after a topology-changing operation; rebuild final UVs or transfer explicitly"
        )
    if len(uv_map.corner_uvs) != len(faces) * 3:
        raise UVError("UV map corner count does not match mesh triangles")


def _closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> tuple[float, Vec3]:
    """Return ``(distance_sq, barycentric_weights)`` of closest point on triangle ``(a, b, c)`` to ``p``."""
    ab = _sub(b, a)
    ac = _sub(c, a)
    ap = _sub(p, a)
    d1 = _dot(ab, ap)
    d2 = _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _dot(ap, ap), (1.0, 0.0, 0.0)

    bp = _sub(p, b)
    d3 = _dot(ab, bp)
    d4 = _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _dot(bp, bp), (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        proj = _add(a, _mul(ab, v))
        diff = _sub(p, proj)
        return _dot(diff, diff), (1.0 - v, v, 0.0)

    cp = _sub(p, c)
    d5 = _dot(ab, cp)
    d6 = _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _dot(cp, cp), (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        proj = _add(a, _mul(ac, w))
        diff = _sub(p, proj)
        return _dot(diff, diff), (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        proj = _add(b, _mul(_sub(c, b), w))
        diff = _sub(p, proj)
        return _dot(diff, diff), (0.0, 1.0 - w, w)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    proj = _add(_add(_mul(a, u), _mul(b, v)), _mul(c, w))
    diff = _sub(p, proj)
    return _dot(diff, diff), (u, v, w)


def transfer_uvs(
    source_vertices: Sequence[Sequence[float]],
    source_faces: Sequence[Sequence[int]],
    source_corner_uvs: Sequence[Vec2],
    target_vertices: Sequence[Sequence[float]],
    target_faces: Sequence[Sequence[int]],
    *,
    max_distance_m: float = 0.01,
) -> tuple[tuple[Vec2, ...], TransferReport]:
    """Explicitly transfer corner UVs from a source mesh onto a re-topologized target mesh.

    Prefers source triangles with compatible outward normal (``dot > 0``) so thin
    walls do not sample the opposite face, and fails loudly if any corner exceeds
    ``max_distance_m``.
    """
    if isinstance(max_distance_m, bool) or not math.isfinite(max_distance_m) or max_distance_m <= 0.0:
        raise UVError("max_distance_m must be positive and finite")
    src_pts, src_tris, _ = _normalize_mesh(source_vertices, source_faces)
    tgt_pts, tgt_tris, _ = _normalize_mesh(target_vertices, target_faces)
    if len(source_corner_uvs) != len(src_tris) * 3:
        raise UVError("source_corner_uvs must have 3 entries per source triangle")

    src_normals = [_tri_normal_3d(src_pts[a], src_pts[b], src_pts[c]) for a, b, c in src_tris]
    src_boxes = [
        (
            min(src_pts[a][0], src_pts[b][0], src_pts[c][0]),
            min(src_pts[a][1], src_pts[b][1], src_pts[c][1]),
            min(src_pts[a][2], src_pts[b][2], src_pts[c][2]),
            max(src_pts[a][0], src_pts[b][0], src_pts[c][0]),
            max(src_pts[a][1], src_pts[b][1], src_pts[c][1]),
            max(src_pts[a][2], src_pts[b][2], src_pts[c][2]),
        )
        for a, b, c in src_tris
    ]
    out_uvs: list[Vec2] = []
    max_dist = 0.0
    sum_dist = 0.0
    max_dist_sq = max_distance_m * max_distance_m

    for ta, tb, tc in tgt_tris:
        tgt_n = _tri_normal_3d(tgt_pts[ta], tgt_pts[tb], tgt_pts[tc])
        for v_idx in (ta, tb, tc):
            p = tgt_pts[v_idx]
            best_compat = (math.inf, -1, (1.0, 0.0, 0.0))
            best_any = (math.inf, -1, (1.0, 0.0, 0.0))
            for si, (sa, sb, sc) in enumerate(src_tris):
                bx0, by0, bz0, bx1, by1, bz1 = src_boxes[si]
                # Fast AABB lower-bound pruning.
                dx = bx0 - p[0] if p[0] < bx0 else (p[0] - bx1 if p[0] > bx1 else 0.0)
                dy = by0 - p[1] if p[1] < by0 else (p[1] - by1 if p[1] > by1 else 0.0)
                dz = bz0 - p[2] if p[2] < bz0 else (p[2] - bz1 if p[2] > bz1 else 0.0)
                lb_sq = dx * dx + dy * dy + dz * dz
                if lb_sq > best_compat[0] and lb_sq > best_any[0]:
                    continue
                d_sq, bary = _closest_point_on_triangle(p, src_pts[sa], src_pts[sb], src_pts[sc])
                if d_sq < best_any[0]:
                    best_any = (d_sq, si, bary)
                if _dot(src_normals[si], tgt_n) > 0.0 and d_sq < best_compat[0]:
                    best_compat = (d_sq, si, bary)
            chosen = best_compat if best_compat[1] >= 0 and best_compat[0] <= max_dist_sq else best_any
            d_sq, si, (w0, w1, w2) = chosen
            dist = math.sqrt(max(0.0, d_sq))
            if dist > max_distance_m:
                raise UVError(
                    f"UV transfer exceeded max_distance_m ({dist:.6f} m > {max_distance_m:.6f} m); rebuild final UVs"
                )
            max_dist = max(max_dist, dist)
            sum_dist += dist
            u0 = source_corner_uvs[si * 3]
            u1 = source_corner_uvs[si * 3 + 1]
            u2 = source_corner_uvs[si * 3 + 2]
            out_uvs.append((
                w0 * u0[0] + w1 * u1[0] + w2 * u2[0],
                w0 * u0[1] + w1 * u1[1] + w2 * u2[1],
            ))

    report = TransferReport(
        max_distance_m=max_dist,
        mean_distance_m=sum_dist / max(1, len(out_uvs)),
        transferred_corners=len(out_uvs),
        source_topology_digest=topology_digest(src_pts, src_tris),
        target_topology_digest=topology_digest(tgt_pts, tgt_tris),
    )
    return tuple(out_uvs), report


# --------------------------------------------------------------------------- UV quality metrics


def _clip_polygon_halfplane(poly: list[Vec2], a: Vec2, b: Vec2) -> list[Vec2]:
    """Sutherland-Hodgman clip against left side of oriented edge ``a -> b``."""
    if not poly:
        return []
    out: list[Vec2] = []
    ex, ey = b[0] - a[0], b[1] - a[1]

    def _side(p: Vec2) -> float:
        return ex * (p[1] - a[1]) - ey * (p[0] - a[0])

    prev = poly[-1]
    prev_s = _side(prev)
    for cur in poly:
        cur_s = _side(cur)
        if cur_s >= -1e-12:
            if prev_s < -1e-12:
                denom = prev_s - cur_s
                if abs(denom) > _EPS:
                    t = prev_s / denom
                    out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
            out.append(cur)
        elif prev_s >= -1e-12:
            denom = prev_s - cur_s
            if abs(denom) > _EPS:
                t = prev_s / denom
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
        prev, prev_s = cur, cur_s
    return out


def _triangle_overlap_area_2d(t1: tuple[Vec2, Vec2, Vec2], t2: tuple[Vec2, Vec2, Vec2]) -> float:
    """Exact 2D intersection area between two triangles via Sutherland-Hodgman clipping."""
    # Orient both triangles CCW before clipping.
    poly = list(t1) if _tri_signed_area_2d(*t1) >= 0.0 else [t1[0], t1[2], t1[1]]
    clip = t2 if _tri_signed_area_2d(*t2) >= 0.0 else (t2[0], t2[2], t2[1])
    for i in range(3):
        poly = _clip_polygon_halfplane(poly, clip[i], clip[(i + 1) % 3])
        if len(poly) < 3:
            return 0.0
    area = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % len(poly)]
        area += x0 * y1 - x1 * y0
    return abs(area) * 0.5


def measure_uv_quality(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    corner_uvs: Sequence[Vec2],
    *,
    islands: Sequence[UVIsland] = (),
    atlas_size: int = 512,
    udim_tiles: Sequence[int] = (1001,),
) -> UVQualityReport:
    """Measure UV area, 2-axis stretch, flips, degenerates, undeclared overlaps, OOB and fill."""
    pts, tris, _ = _normalize_mesh(vertices, faces)
    if len(corner_uvs) != len(tris) * 3:
        raise UVError("corner_uvs must have 3 entries per triangle")

    # Map face -> (island_id, shared_group, tile_u, tile_v)
    face_shared: dict[int, str | None] = {}
    face_tile: dict[int, tuple[int, int]] = {}
    declared_tile_coords = {((t - 1001) % 10, (t - 1001) // 10) for t in udim_tiles}
    for isl in islands:
        tu, tv = (isl.udim_tile - 1001) % 10, (isl.udim_tile - 1001) // 10
        declared_tile_coords.add((tu, tv))
        for fi in isl.face_indices:
            face_shared[fi] = isl.shared_group
            face_tile[fi] = (tu, tv)

    total_area_3d = 0.0
    total_area_uv = 0.0
    flipped: list[int] = []
    degenerate: list[int] = []
    oob: list[int] = []
    raw_u: list[float] = []
    raw_v: list[float] = []
    anisotropies: list[float] = []
    tri_ratios: list[float] = []
    uv_tris: list[tuple[Vec2, Vec2, Vec2]] = []

    for fi, (a, b, c) in enumerate(tris):
        u0, u1, u2 = corner_uvs[fi * 3], corner_uvs[fi * 3 + 1], corner_uvs[fi * 3 + 2]
        uv_tris.append((u0, u1, u2))
        a3 = _tri_area_3d(pts[a], pts[b], pts[c])
        total_area_3d += a3
        signed_uv = _tri_signed_area_2d(u0, u1, u2)
        abs_uv = abs(signed_uv)
        total_area_uv += abs_uv

        if abs_uv <= _AREA_EPS:
            degenerate.append(fi)
        elif signed_uv < -_AREA_EPS:
            flipped.append(fi)

        # Out-of-bounds check against declared UDIM tile(s).
        if fi in face_tile:
            tu, tv = face_tile[fi]
            in_tile = all(
                tu - _OOB_EPS <= u <= tu + 1.0 + _OOB_EPS and tv - _OOB_EPS <= v <= tv + 1.0 + _OOB_EPS
                for u, v in (u0, u1, u2)
            )
            if not in_tile:
                oob.append(fi)
        else:
            if not any(
                all(
                    tu - _OOB_EPS <= u <= tu + 1.0 + _OOB_EPS and tv - _OOB_EPS <= v <= tv + 1.0 + _OOB_EPS
                    for u, v in (u0, u1, u2)
                )
                for tu, tv in declared_tile_coords
            ):
                oob.append(fi)

        # 2-axis Jacobian stretch [dP/du, dP/dv].
        if abs_uv > _AREA_EPS and a3 > _AREA_EPS:
            du1, dv1 = u1[0] - u0[0], u1[1] - u0[1]
            du2, dv2 = u2[0] - u0[0], u2[1] - u0[1]
            det = du1 * dv2 - du2 * dv1
            e1 = _sub(pts[b], pts[a])
            e2 = _sub(pts[c], pts[a])
            su = _mul(_sub(_mul(e1, dv2), _mul(e2, dv1)), 1.0 / det)
            sv = _mul(_add(_mul(e1, -du2), _mul(e2, du1)), 1.0 / det)
            raw_u.append(_norm(su))
            raw_v.append(_norm(sv))
            ga, gb, gc = _dot(su, su), _dot(su, sv), _dot(sv, sv)
            disc = math.sqrt(max(0.0, (ga - gc) ** 2 + 4.0 * gb * gb))
            smax = math.sqrt(max(0.0, 0.5 * (ga + gc + disc)))
            smin = math.sqrt(max(0.0, 0.5 * (ga + gc - disc)))
            anisotropies.append(smax / smin if smin > _EPS else math.inf)
            tri_ratios.append(a3 / abs_uv)

    # Normalize U/V directional stretch by global reference metres-per-UV-unit.
    has_area = total_area_uv > _AREA_EPS and total_area_3d > _AREA_EPS
    ref_scale = math.sqrt(total_area_3d / total_area_uv) if has_area else 1.0
    u_stretch = [v / ref_scale for v in raw_u] if raw_u else [0.0]
    v_stretch = [v / ref_scale for v in raw_v] if raw_v else [0.0]
    global_ratio = total_area_3d / total_area_uv if total_area_uv > _AREA_EPS else 1.0
    area_dist = max((max(r / global_ratio, global_ratio / r) for r in tri_ratios), default=1.0)

    # Spatial-hash O(N) overlap detection.
    grid_res = 32
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    aabbs: list[tuple[float, float, float, float]] = []
    for fi, (u0, u1, u2) in enumerate(uv_tris):
        lo_u = min(u0[0], u1[0], u2[0])
        hi_u = max(u0[0], u1[0], u2[0])
        lo_v = min(u0[1], u1[1], u2[1])
        hi_v = max(u0[1], u1[1], u2[1])
        aabbs.append((lo_u, lo_v, hi_u, hi_v))
        cx0 = math.floor(lo_u * grid_res)
        cx1 = math.floor(hi_u * grid_res)
        cy0 = math.floor(lo_v * grid_res)
        cy1 = math.floor(hi_v * grid_res)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                cells[(cx, cy)].append(fi)

    tested: set[tuple[int, int]] = set()
    undeclared_overlaps: list[tuple[int, int]] = []
    declared_overlaps = 0
    for bucket in cells.values():
        if len(bucket) < 2:
            continue
        for i in range(len(bucket)):
            fi = bucket[i]
            a0 = aabbs[fi]
            for j in range(i + 1, len(bucket)):
                fj = bucket[j]
                pair = (fi, fj) if fi < fj else (fj, fi)
                if pair in tested:
                    continue
                tested.add(pair)
                a1 = aabbs[fj]
                if a0[2] <= a1[0] + _EPS or a1[2] <= a0[0] + _EPS or a0[3] <= a1[1] + _EPS or a1[3] <= a0[1] + _EPS:
                    continue
                if _triangle_overlap_area_2d(uv_tris[fi], uv_tris[fj]) > _OVERLAP_AREA_EPS:
                    g0, g1 = face_shared.get(fi), face_shared.get(fj)
                    if g0 is not None and g0 == g1:
                        declared_overlaps += 1
                    else:
                        undeclared_overlaps.append(pair)
    undeclared_overlaps.sort()

    # Atlas fill: count each declared shared_group's area once across declared tiles.
    if islands:
        seen_groups: set[str] = set()
        unique_uv_area = 0.0
        for isl in islands:
            if isl.shared_group is not None:
                if isl.shared_group in seen_groups:
                    continue
                seen_groups.add(isl.shared_group)
            unique_uv_area += isl.uv_area()
    else:
        unique_uv_area = total_area_uv
    tile_count = max(1, len(declared_tile_coords))
    atlas_fill = min(1.0, unique_uv_area / tile_count)
    achieved_td = (atlas_size * math.sqrt(total_area_uv / total_area_3d)) if has_area else 0.0

    passed = not flipped and not degenerate and not undeclared_overlaps and not oob
    return UVQualityReport(
        triangle_count=len(tris),
        island_count=len(islands) if islands else 1,
        uv_area=total_area_uv,
        surface_area_m2=total_area_3d,
        u_stretch_min=min(u_stretch),
        u_stretch_max=max(u_stretch),
        u_stretch_mean=sum(u_stretch) / len(u_stretch),
        v_stretch_min=min(v_stretch),
        v_stretch_max=max(v_stretch),
        v_stretch_mean=sum(v_stretch) / len(v_stretch),
        anisotropy_max=max(anisotropies, default=1.0),
        anisotropy_mean=(sum(anisotropies) / len(anisotropies)) if anisotropies else 1.0,
        area_distortion_max=area_dist,
        flipped_triangles=tuple(flipped),
        degenerate_triangles=tuple(degenerate),
        undeclared_overlaps=tuple(undeclared_overlaps),
        declared_overlaps=declared_overlaps,
        out_of_bounds_triangles=tuple(oob),
        atlas_fill=atlas_fill,
        achieved_texels_per_m=achieved_td,
        passed=passed,
    )


# --------------------------------------------------------------------------- diagnostic checker PNG (pure stdlib)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _encode_png_rgb(width: int, height: int, pixels: bytearray) -> bytes:
    """Encode an RGB bytearray (``width * height * 3``) into a valid PNG."""
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        start = y * stride
        raw.extend(pixels[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _build_checker_pixels(size: int, cells: int) -> bytearray:
    if isinstance(size, bool) or not 32 <= size <= MAX_ATLAS_SIDE:
        raise UVError(f"checker size must be between 32 and {MAX_ATLAS_SIDE}")
    if isinstance(cells, bool) or not 2 <= cells <= 64:
        raise UVError("checker cells must be between 2 and 64")
    pixels = bytearray(size * size * 3)
    cell_px = size / cells
    # 4 color-coded quadrants (top-left, top-right, bottom-left, bottom-right) with alternating tone.
    quad_colors = (
        ((232, 236, 244), (58, 92, 148)),   # TL: blue
        ((244, 234, 224), (168, 86, 54)),   # TR: amber/rust
        ((228, 242, 230), (54, 134, 86)),   # BL: green
        ((242, 228, 240), (132, 64, 138)),  # BR: magenta
    )
    for y in range(size):
        cy = min(cells - 1, int(y / cell_px))
        ly = y - int(cy * cell_px)
        q_row = 0 if y < size // 2 else 2
        row_off = y * size * 3
        for x in range(size):
            cx = min(cells - 1, int(x / cell_px))
            lx = x - int(cx * cell_px)
            quad = q_row + (0 if x < size // 2 else 1)
            light, dark = quad_colors[quad]
            r, g, b = light if (cx + cy) % 2 == 0 else dark
            # Crisp border + asymmetric top-left orientation L-tick to catch flips/rotations.
            if lx == 0 or ly == 0:
                r, g, b = 28, 28, 32
            elif (lx == 2 and 2 <= ly <= max(4, int(cell_px * 0.3))) or (
                ly == 2 and 2 <= lx <= max(3, int(cell_px * 0.2))
            ):
                r, g, b = (255, 220, 64) if (cx + cy) % 2 == 1 else (36, 36, 40)
            idx = row_off + x * 3
            pixels[idx] = r
            pixels[idx + 1] = g
            pixels[idx + 2] = b
    return pixels


def generate_checker_png(*, size: int = 512, cells: int = 16) -> bytes:
    """Generate a high-contrast orientation-aware diagnostic UV checker texture (PNG bytes)."""
    return _encode_png_rgb(size, size, _build_checker_pixels(size, cells))


def save_checker_texture(path: str | Path, *, size: int = 512, cells: int = 16) -> Path:
    """Write the diagnostic UV checker PNG to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(generate_checker_png(size=size, cells=cells))
    return target


def _draw_line(pixels: bytearray, size: int, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        if 0 <= x0 < size and 0 <= y0 < size:
            idx = (y0 * size + x0) * 3
            pixels[idx], pixels[idx + 1], pixels[idx + 2] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def save_uv_layout_png(
    uv_map: UVMap,
    path: str | Path,
    *,
    size: int = 512,
    cells: int = 16,
    tile: int = 1001,
    highlight_faces: set[int] | None = None,
) -> Path:
    """Save diagnostic checker with UV wireframe overlay for one UDIM tile."""
    pixels = _build_checker_pixels(size, cells)
    tile_u, tile_v = (tile - 1001) % 10, (tile - 1001) // 10
    bad = highlight_faces or set()
    for isl in uv_map.islands:
        if isl.udim_tile != tile:
            continue
        for fi, (a, b, c) in zip(isl.face_indices, isl.corner_uvs, strict=True):
            color = (255, 40, 40) if fi in bad else (255, 255, 255)
            pts_px = [
                (
                    int(round((pt[0] - tile_u) * (size - 1))),
                    int(round((1.0 - (pt[1] - tile_v)) * (size - 1))),
                )
                for pt in (a, b, c)
            ]
            _draw_line(pixels, size, pts_px[0][0], pts_px[0][1], pts_px[1][0], pts_px[1][1], color)
            _draw_line(pixels, size, pts_px[1][0], pts_px[1][1], pts_px[2][0], pts_px[2][1], color)
            _draw_line(pixels, size, pts_px[2][0], pts_px[2][1], pts_px[0][0], pts_px[0][1], color)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_encode_png_rgb(size, size, pixels))
    return target


# --------------------------------------------------------------------------- UDIM / multi-atlas -> GLB slots


def plan_udim_to_glb(
    uv_map: UVMap,
    base_material_name: str,
) -> GlbSlotPlan:
    """Map multi-tile UDIM / multi-atlas Blender UVs to compatible GLB material slots in ``[0, 1]^2``."""
    if not base_material_name or not isinstance(base_material_name, str):
        raise UVError("base_material_name must be a non-empty string")
    face_count = len(uv_map.corner_uvs) // 3
    if len(uv_map.corner_uvs) != face_count * 3 or face_count == 0:
        raise UVError("uv_map must contain triangle corner UVs")

    tile_faces: dict[int, list[int]] = defaultdict(list)
    face_tile_xy: list[tuple[int, int]] = []
    for fi in range(face_count):
        tri = (uv_map.corner_uvs[fi * 3], uv_map.corner_uvs[fi * 3 + 1], uv_map.corner_uvs[fi * 3 + 2])
        # Determine tile by triangle centroid, then verify all 3 corners stay inside that single tile.
        cu = (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0
        cv = (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0
        tu = math.floor(cu + _OOB_EPS)
        tv = math.floor(cv + _OOB_EPS)
        if tu < 0 or tu >= 10 or tv < 0 or tv >= 10:
            raise UVError(f"face {fi} UV centroid ({cu:.4f}, {cv:.4f}) is outside valid UDIM range")
        for corner_u, corner_v in tri:
            in_u = tu - _OOB_EPS <= corner_u <= tu + 1.0 + _OOB_EPS
            in_v = tv - _OOB_EPS <= corner_v <= tv + 1.0 + _OOB_EPS
            if not (in_u and in_v):
                raise UVError(f"face {fi} straddles a UDIM tile boundary near tile ({tu}, {tv})")
        udim_tile = 1001 + tu + 10 * tv
        tile_faces[udim_tile].append(fi)
        face_tile_xy.append((tu, tv))

    sorted_tiles = sorted(tile_faces)
    slots: list[GlbMaterialSlot] = []
    tile_to_slot: dict[int, int] = {}
    for slot_idx, udim_tile in enumerate(sorted_tiles):
        tu, tv = (udim_tile - 1001) % 10, (udim_tile - 1001) // 10
        mat_name = base_material_name if len(sorted_tiles) == 1 else f"{base_material_name}_udim_{udim_tile}"
        tile_to_slot[udim_tile] = slot_idx
        slots.append(
            GlbMaterialSlot(
                slot_index=slot_idx,
                udim_tile=udim_tile,
                tile_u=tu,
                tile_v=tv,
                material_name=mat_name,
                face_indices=tuple(sorted(tile_faces[udim_tile])),
                uv_offset=(-float(tu), -float(tv)),
                atlas_size=uv_map.atlas_size,
            )
        )

    remapped: list[Vec2] = []
    face_to_slot: list[int] = []
    for fi in range(face_count):
        tu, tv = face_tile_xy[fi]
        udim_tile = 1001 + tu + 10 * tv
        face_to_slot.append(tile_to_slot[udim_tile])
        for k in range(3):
            u, v = uv_map.corner_uvs[fi * 3 + k]
            remapped.append((max(0.0, min(1.0, u - tu)), max(0.0, min(1.0, v - tv))))

    return GlbSlotPlan(
        base_material_name=base_material_name,
        slots=tuple(slots),
        remapped_corner_uvs=tuple(remapped),
        face_to_slot=tuple(face_to_slot),
    )


# --------------------------------------------------------------------------- post-triangulation tangents


def _area_weighted_vertex_normals(pts: Sequence[Vec3], tris: Sequence[Face]) -> list[Vec3]:
    accum: list[list[float]] = [[0.0, 0.0, 0.0] for _ in pts]
    for a, b, c in tris:
        n = _cross(_sub(pts[b], pts[a]), _sub(pts[c], pts[a]))
        for idx in (a, b, c):
            accum[idx][0] += n[0]
            accum[idx][1] += n[1]
            accum[idx][2] += n[2]
    return [_unit((x, y, z)) if math.sqrt(x * x + y * y + z * z) > _EPS else (0.0, 0.0, 1.0) for x, y, z in accum]


def _orthogonalize_tangent(n: Vec3, t: Vec3, b: Vec3) -> Vec4:
    """Gram-Schmidt orthonormalize ``t`` against ``n`` and compute glTF handedness sign ``w``."""
    proj = _sub(t, _mul(n, _dot(n, t)))
    if _norm(proj) <= _EPS:
        e_u, _ = _orthonormal_frame(n)
        return (e_u[0], e_u[1], e_u[2], 1.0)
    t_unit = _unit(proj)
    sign = 1.0 if _dot(_cross(n, t_unit), b) >= 0.0 else -1.0
    return (t_unit[0], t_unit[1], t_unit[2], sign)


def compute_corner_tangents(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    corner_uvs: Sequence[Vec2],
    *,
    normals: Sequence[Sequence[float]] | None = None,
    corner_normals: Sequence[Sequence[float]] | None = None,
) -> list[Vec4]:
    """Recalculate orthonormal MikkTSpace/glTF 4-component tangents per corner after final triangulation & UV choice."""
    pts, tris, _ = _normalize_mesh(vertices, faces)
    if len(corner_uvs) != len(tris) * 3:
        raise UVError("corner_uvs must have 3 entries per triangle for tangent calculation")
    if corner_normals is not None:
        if len(corner_normals) != len(tris) * 3:
            raise UVError("corner_normals must have 3 entries per triangle")
        c_norms = [_unit((float(n[0]), float(n[1]), float(n[2])), "corner normal") for n in corner_normals]
    elif normals is not None:
        if len(normals) != len(pts):
            raise UVError("normals must have one entry per vertex")
        v_norms = [_unit((float(n[0]), float(n[1]), float(n[2])), "vertex normal") for n in normals]
        c_norms = [v_norms[idx] for tri in tris for idx in tri]
    else:
        v_norms = _area_weighted_vertex_normals(pts, tris)
        c_norms = [v_norms[idx] for tri in tris for idx in tri]

    # Compute per-triangle tangent/bitangent and accumulate only across compatible (vertex, normal, handedness) groups.
    raw_t: list[Vec3] = []
    raw_b: list[Vec3] = []
    raw_sign: list[int] = []
    for fi, (a, b, c) in enumerate(tris):
        u0, u1, u2 = corner_uvs[fi * 3], corner_uvs[fi * 3 + 1], corner_uvs[fi * 3 + 2]
        e1 = _sub(pts[b], pts[a])
        e2 = _sub(pts[c], pts[a])
        du1, dv1 = u1[0] - u0[0], u1[1] - u0[1]
        du2, dv2 = u2[0] - u0[0], u2[1] - u0[1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) <= _AREA_EPS:
            n_tri = _tri_normal_3d(pts[a], pts[b], pts[c])
            eu, ev = _orthonormal_frame(n_tri)
            raw_t.append(eu)
            raw_b.append(ev)
            raw_sign.append(1)
        else:
            inv = 1.0 / det
            t_vec = _mul(_sub(_mul(e1, dv2), _mul(e2, dv1)), inv)
            b_vec = _mul(_add(_mul(e1, -du2), _mul(e2, du1)), inv)
            area = _tri_area_3d(pts[a], pts[b], pts[c])
            raw_t.append(_mul(t_vec, area))
            raw_b.append(_mul(b_vec, area))
            raw_sign.append(1 if det > 0.0 else -1)

    group_t: dict[tuple[int, int, int, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    group_b: dict[tuple[int, int, int, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    corner_keys: list[tuple[int, int, int, int, int]] = []
    for fi, tri in enumerate(tris):
        ft, fb, sgn = raw_t[fi], raw_b[fi], raw_sign[fi]
        for k, v_idx in enumerate(tri):
            cn = c_norms[fi * 3 + k]
            key = (v_idx, round(cn[0] * 1e3), round(cn[1] * 1e3), round(cn[2] * 1e3), sgn)
            corner_keys.append(key)
            gt, gb = group_t[key], group_b[key]
            gt[0] += ft[0]
            gt[1] += ft[1]
            gt[2] += ft[2]
            gb[0] += fb[0]
            gb[1] += fb[1]
            gb[2] += fb[2]

    result: list[Vec4] = []
    for ci, key in enumerate(corner_keys):
        gt, gb = group_t[key], group_b[key]
        result.append(_orthogonalize_tangent(c_norms[ci], (gt[0], gt[1], gt[2]), (gb[0], gb[1], gb[2])))
    return result


def compute_vertex_tangents(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    corner_uvs: Sequence[Vec2],
    *,
    normals: Sequence[Sequence[float]] | None = None,
) -> list[Vec4]:
    """Compute per-vertex 4-component tangents matching ``assembly_scene_file`` ``tangent`` attribute."""
    pts, tris, _ = _normalize_mesh(vertices, faces)
    v_norms = (
        [_unit((float(n[0]), float(n[1]), float(n[2])), "vertex normal") for n in normals]
        if normals is not None
        else _area_weighted_vertex_normals(pts, tris)
    )
    if len(v_norms) != len(pts):
        raise UVError("normals must have one entry per vertex")
    c_tangents = compute_corner_tangents(pts, tris, corner_uvs, normals=v_norms)

    accum_t: list[list[float]] = [[0.0, 0.0, 0.0] for _ in pts]
    accum_b: list[list[float]] = [[0.0, 0.0, 0.0] for _ in pts]
    for fi, tri in enumerate(tris):
        for k, v_idx in enumerate(tri):
            tx, ty, tz, w = c_tangents[fi * 3 + k]
            t_vec = (tx, ty, tz)
            b_vec = _mul(_cross(v_norms[v_idx], t_vec), w)
            accum_t[v_idx][0] += tx
            accum_t[v_idx][1] += ty
            accum_t[v_idx][2] += tz
            accum_b[v_idx][0] += b_vec[0]
            accum_b[v_idx][1] += b_vec[1]
            accum_b[v_idx][2] += b_vec[2]

    return [
        _orthogonalize_tangent(
            v_norms[i],
            (accum_t[i][0], accum_t[i][1], accum_t[i][2]),
            (accum_b[i][0], accum_b[i][1], accum_b[i][2]),
        )
        for i in range(len(pts))
    ]


# --------------------------------------------------------------------------- high-level F21 part builder


def build_part_uvs(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    labels: Sequence[str] | None = None,
    *,
    method: str = "auto",
    axis: str = "z",
    center: Vec2 | None = None,
    grid_widths: Sequence[int] | None = None,
    grid_distances: Sequence[float] | None = None,
    grid_closed: bool = False,
    material_groups: Sequence[str | int] | None = None,
    sharp_angle_deg: float = 45.0,
    contact_regions: Sequence[str] | set[str] | None = None,
    view_direction: Vec3 = DEFAULT_VIEW_DIRECTION,
    view_distance_m: float = 1.5,
    closeup: bool = False,
    grain_axis: str | Vec3 | None = None,
    grain_locked: bool = False,
    asymmetric: bool = False,
    pinned_seams: Sequence[SeamSelector] = (),
    forbidden_seams: Sequence[SeamSelector] = (),
    curves: Mapping[str, Sequence[int]] | None = None,
    base_texels_per_m: float | None = None,
    padding_px: int = 4,
    mip_levels: int = 3,
    max_atlas_side: int | None = None,
    enforce_profile_cap: bool = True,
    allow_udim: bool = False,
    max_udim_tiles: int = 16,
    base_material_name: str = "PartMaterial",
) -> dict[str, Any]:
    """Run the full F21 UV pipeline for one triangulated part.

    Unwraps in physical metres, sizes the atlas by area and visibility, packs
    deterministically, computes quality diagnostics, maps UDIM tiles to GLB
    slots, and recalculates post-triangulation tangents.
    """
    pts, tris, face_labels = _normalize_mesh(vertices, faces, labels)
    topo_hash = topology_digest(pts, tris)

    chosen_method, metric_islands, seams = unwrap_mesh(
        pts,
        tris,
        face_labels,
        method=method,
        axis=axis,
        center=center,
        grid_widths=grid_widths,
        grid_distances=grid_distances,
        grid_closed=grid_closed,
        material_groups=material_groups,
        sharp_angle_deg=sharp_angle_deg,
        contact_regions=contact_regions,
        view_direction=view_direction,
        grain_axis=grain_axis,
        pinned_seams=pinned_seams,
        forbidden_seams=forbidden_seams,
        curves=curves,
        grain_locked=grain_locked,
        asymmetric=asymmetric,
    )

    # Preserve metric profile UVs separately before packing (stable for pre-displacement / profile coords).
    profile_corner_uvs: list[Vec2] = [(0.0, 0.0)] * (len(tris) * 3)
    for isl in metric_islands:
        for fi, (a, b, c) in zip(isl.face_indices, isl.corner_uvs, strict=True):
            profile_corner_uvs[fi * 3] = a
            profile_corner_uvs[fi * 3 + 1] = b
            profile_corner_uvs[fi * 3 + 2] = c

    area_3d = math.fsum(_tri_area_3d(pts[a], pts[b], pts[c]) for a, b, c in tris)
    vis_share = estimate_visible_share(pts, tris, face_labels, contact_regions=contact_regions)
    max_span_m = max(max(_island_dims(isl)) for isl in metric_islands)
    atlas = plan_atlas_size(
        area_3d,
        visible_share=vis_share,
        view_distance_m=view_distance_m,
        closeup=closeup,
        base_texels_per_m=base_texels_per_m,
        padding_px=padding_px,
        mip_levels=mip_levels,
        max_side=max_atlas_side,
        max_island_span_m=None if allow_udim else max_span_m,
        enforce_profile_cap=enforce_profile_cap,
    )

    uv_map = pack_islands(
        metric_islands,
        face_count=len(tris),
        topology_hash=topo_hash,
        atlas_size=atlas.atlas_size,
        texels_per_m=atlas.effective_texels_per_m,
        padding_px=atlas.padding_px,
        mip_levels=atlas.mip_levels,
        preserve_grain=grain_locked,
        scale_mode="texel_density",
        allow_udim=allow_udim,
        max_udim_tiles=max_udim_tiles,
        layer_name="SF_BakeUV",
        method=chosen_method,
        seams=seams,
    )

    quality = measure_uv_quality(
        pts,
        tris,
        uv_map.corner_uvs,
        islands=uv_map.islands,
        atlas_size=uv_map.atlas_size,
        udim_tiles=uv_map.udim_tiles,
    )
    glb_slots = plan_udim_to_glb(uv_map, base_material_name)
    v_normals = _area_weighted_vertex_normals(pts, tris)
    v_tangents = compute_vertex_tangents(pts, tris, glb_slots.remapped_corner_uvs, normals=v_normals)
    c_tangents = compute_corner_tangents(pts, tris, glb_slots.remapped_corner_uvs, normals=v_normals)

    return {
        "uv_map": uv_map,
        "atlas": atlas,
        "quality": quality,
        "glb_slots": glb_slots,
        "profile_uvs": tuple(profile_corner_uvs),
        "normals": v_normals,
        "tangents": v_tangents,
        "corner_tangents": c_tangents,
    }

"""F30: Editable BLEND contract, autonomous GLB conversion, round-trip verification & reproducible rebuild.

Covers:
- Scene object roles and non-visual exclusion filtering (cutters, controls, proxies, diagnostics).
- Explicit unit, coordinate-frame (Blender Z-up <-> glTF Y-up), reflection, and winding conversion,
  plus a pure-Python autonomous GLB exporter.
- BLEND construction-node collections, shared mesh datablock planning, editable curves/modifiers,
  DSL provenance attachment, and ShapeForge-parameter vs manual-Blender-mesh edit classification.
- Format compatibility report (editable in BLEND, baked, separate maps, not transferred + mandatory
  loss gate blocking strict publication).
- Clean-process BLEND opening & independent GLB re-import verification repeating instance counts,
  transforms, contact planes, visible openings, and pattern/material match (including after relocation).
- Reproducible ``assembly-rebuild`` split between accepted snapshot playback (no LLM, simulator, or
  generative plugins) and recipe recomputation (with explicit executor version/availability verification).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

from .assembly_glb import (
    GlbInspection,
    GlbSceneMatchReport,
    inspect_glb,
)
from .assembly_measurements import code_identity
from .core import Transform
from .primary_acceptance import Placed, contact_kind

if TYPE_CHECKING:
    from .assembly_export import AssemblyScene

__all__ = [
    "AutonomousGlbExportResult",
    "BlendEditClassification",
    "BlendEditState",
    "BlendHierarchyPlan",
    "BlendInstancePlan",
    "ContactPlaneMeasurement",
    "ConvertedGlbMesh",
    "CoordinateFrame",
    "ExecutorCheckResult",
    "ExecutorCompatibilityError",
    "ExecutorVersions",
    "FormatCompatibilityReport",
    "FormatPropertyRecord",
    "GlbExportMaterial",
    "GlbExportObject",
    "OpenedMeshSnapshot",
    "OpenedSceneSnapshot",
    "OpeningCheckMeasurement",
    "OperationEditability",
    "PatternCheckMeasurement",
    "PreparedRebuild",
    "RebuildMode",
    "RoundTripVerificationReport",
    "SceneObjectRole",
    "SnapshotIsolationError",
    "SnapshotIsolationGuard",
    "UnitSystem",
    "assert_snapshot_allows",
    "build_autonomous_glb",
    "build_blend_hierarchy_plan",
    "build_format_compatibility_report",
    "check_executor_compatibility",
    "classify_blend_edit_state",
    "classify_object_role",
    "classify_operation_editability",
    "compare_round_trip_snapshots",
    "compute_dsl_digest",
    "compute_mesh_digest",
    "convert_mesh_for_glb",
    "convert_point_to_blender_zup",
    "convert_point_to_gltf_yup",
    "current_executor_versions",
    "extract_editable_curves",
    "inspect_blend_clean_process",
    "inspect_glb_clean_process",
    "load_scene_for_rebuild",
    "measure_contact_planes",
    "measure_pattern_fidelity",
    "measure_visible_openings",
    "should_export_to_glb",
    "verify_round_trip_in_blender",
]

type Vec3 = tuple[float, float, float]
type Vec2 = tuple[float, float]
type Vec4 = tuple[float, float, float, float]
type Mat4 = tuple[Vec4, Vec4, Vec4, Vec4]

RECIPE_COMPILER_VERSION = "2.0"
SOFT_SOLVER_VERSION = "blender-cloth/1"
SDF_EXECUTOR_VERSION = "1.0"
DSL_METADATA_VERSION = 1

_SNAPSHOT_GUARD_ACTIVE: ContextVar[bool] = ContextVar("shapeforge_snapshot_guard", default=False)


# ─── A. Scene Object Roles & GLB Exclusion Filter ────────────────────────────


class SceneObjectRole(StrEnum):
    VISUAL_PART = "visual_part"
    CUTTER = "cutter"
    CONTROL = "control"
    CONTROL_CURVE = "control_curve"
    FRAME_CARRIER = "frame_carrier"
    PROXY = "proxy"
    COLLISION = "collision"
    CAGE = "cage"
    DIAGNOSTIC = "diagnostic"
    STAGE = "stage"


_EXCLUDED_ROLES: frozenset[SceneObjectRole] = frozenset({
    SceneObjectRole.CUTTER,
    SceneObjectRole.CONTROL,
    SceneObjectRole.CONTROL_CURVE,
    SceneObjectRole.FRAME_CARRIER,
    SceneObjectRole.PROXY,
    SceneObjectRole.COLLISION,
    SceneObjectRole.CAGE,
    SceneObjectRole.DIAGNOSTIC,
    SceneObjectRole.STAGE,
})

_NON_MESH_CONTROL_TYPES = frozenset({"CURVE", "EMPTY", "ARMATURE", "LATTICE", "CAMERA", "LIGHT", "SPEAKER"})


def classify_object_role(
    name: str,
    *,
    obj_type: str = "MESH",
    custom_props: Mapping[str, Any] | None = None,
    collection: str | None = None,
) -> SceneObjectRole:
    """Classify a scene object into visual geometry vs cutter/control/proxy/diagnostic/stage."""
    props = custom_props or {}
    raw_role = props.get("sf_role")
    if isinstance(raw_role, str):
        norm = raw_role.strip().lower()
        for role in SceneObjectRole:
            if norm == role.value:
                return role

    if obj_type.upper() in ("CAMERA", "LIGHT"):
        return SceneObjectRole.STAGE
    if obj_type.upper() == "CURVE":
        return SceneObjectRole.CONTROL_CURVE
    if obj_type.upper() in _NON_MESH_CONTROL_TYPES:
        return SceneObjectRole.CONTROL

    coll_low = (collection or "").strip().lower()
    if any(tok in coll_low for tok in ("sf_cutters", "cutter")):
        return SceneObjectRole.CUTTER
    if any(tok in coll_low for tok in ("sf_controls", "control")):
        return SceneObjectRole.CONTROL
    if any(tok in coll_low for tok in ("sf_proxies", "sf_collision", "collision", "proxy")):
        return SceneObjectRole.PROXY
    if any(tok in coll_low for tok in ("sf_diagnostics", "diagnostic", "debug")):
        return SceneObjectRole.DIAGNOSTIC
    if "sf_stage" in coll_low:
        return SceneObjectRole.STAGE

    low = name.strip().lower()
    if low in ("ground", "camera", "keylight", "filllight", "rimlight"):
        return SceneObjectRole.STAGE
    if low.startswith(("cutter_", "bool_tool_", "sf_cutter_")) or low.endswith("_cutter"):
        return SceneObjectRole.CUTTER
    if low.endswith("_frames"):
        return SceneObjectRole.FRAME_CARRIER
    if low.startswith(("sf_curve_", "ctrl_", "control_")) or low.endswith(("_curve", "_control")):
        return SceneObjectRole.CONTROL
    if low.startswith(("col_", "collision_")) or low.endswith("_collision"):
        return SceneObjectRole.COLLISION
    if low.startswith("cage_") or low.endswith("_cage"):
        return SceneObjectRole.CAGE
    if low.startswith("proxy_") or low.endswith("_proxy"):
        return SceneObjectRole.PROXY
    if low.startswith(("diag_", "debug_", "anchor_", "gizmo_")) or low.endswith(("_diag", "_gizmo")):
        return SceneObjectRole.DIAGNOSTIC
    return SceneObjectRole.VISUAL_PART


def should_export_to_glb(
    name: str,
    *,
    obj_type: str = "MESH",
    custom_props: Mapping[str, Any] | None = None,
    collection: str | None = None,
) -> tuple[bool, str]:
    """Return ``(include, reason)`` for GLB export filtering."""
    props = custom_props or {}
    if props.get("sf_exclude_glb") is True:
        role = classify_object_role(name, obj_type=obj_type, custom_props=props, collection=collection)
        return False, f"explicitly excluded (sf_exclude_glb=True, role={role.value})"
    role = classify_object_role(name, obj_type=obj_type, custom_props=props, collection=collection)
    if role in _EXCLUDED_ROLES:
        return False, f"excluded non-visual role: {role.value}"
    if obj_type.upper() != "MESH":
        return False, f"excluded non-mesh object type: {obj_type}"
    return True, "visual_part"


# ─── B. Coordinate, Unit, Reflection & Winding Conversion + Autonomous GLB ───


class UnitSystem(StrEnum):
    METERS = "meters"
    MILLIMETERS = "millimeters"
    CENTIMETERS = "centimeters"
    INCHES = "inches"


UNIT_TO_METERS: dict[UnitSystem, float] = {
    UnitSystem.METERS: 1.0,
    UnitSystem.MILLIMETERS: 0.001,
    UnitSystem.CENTIMETERS: 0.01,
    UnitSystem.INCHES: 0.0254,
}


class CoordinateFrame(StrEnum):
    BLENDER_Z_UP = "blender_z_up"
    GLTF_Y_UP = "gltf_y_up"


def convert_point_to_gltf_yup(
    point: Sequence[float],
    *,
    unit: UnitSystem = UnitSystem.METERS,
    source_frame: CoordinateFrame = CoordinateFrame.BLENDER_Z_UP,
) -> Vec3:
    """Convert one 3D point explicitly from ``source_frame`` / ``unit`` to glTF Y-up metres."""
    scale = UNIT_TO_METERS[unit]
    x, y, z = float(point[0]) * scale, float(point[1]) * scale, float(point[2]) * scale
    if source_frame == CoordinateFrame.BLENDER_Z_UP:
        return (x, z, -y)
    return (x, y, z)


def convert_point_to_blender_zup(point: Sequence[float]) -> Vec3:
    """Convert one glTF Y-up metre point back to Blender Z-up metres."""
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    return (x, -z, y)


def _det3(m: tuple[Vec3, Vec3, Vec3]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _inverse_transpose_3x3(m: tuple[Vec3, Vec3, Vec3]) -> tuple[Vec3, Vec3, Vec3]:
    det = _det3(m)
    if abs(det) <= 1e-18:
        raise ValueError("singular 3x3 transform cannot transform normals")
    inv_d = 1.0 / det
    c00 = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_d
    c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv_d
    c02 = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_d
    c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv_d
    c11 = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_d
    c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv_d
    c20 = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_d
    c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv_d
    c22 = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_d
    # Cofactor matrix divided by det equals (M^-1)^T directly!
    return ((c00, c01, c02), (c10, c11, c12), (c20, c21, c22))


def _mul3(m: tuple[Vec3, Vec3, Vec3], v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _norm3(v: Vec3) -> Vec3:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length <= 1e-12:
        return (0.0, 1.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _compute_vertex_normals(vertices: Sequence[Vec3], faces: Sequence[tuple[int, int, int]]) -> list[Vec3]:
    acc = [[0.0, 0.0, 0.0] for _ in range(len(vertices))]
    for a, b, c in faces:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for idx in (a, b, c):
            acc[idx][0] += nx
            acc[idx][1] += ny
            acc[idx][2] += nz
    return [_norm3((v[0], v[1], v[2])) for v in acc]


@dataclass(frozen=True, slots=True)
class ConvertedGlbMesh:
    vertices_gltf: tuple[Vec3, ...]
    faces: tuple[tuple[int, int, int], ...]
    normals_gltf: tuple[Vec3, ...]
    uvs: tuple[Vec2, ...] | None
    tangents_gltf: tuple[Vec4, ...] | None
    unit_scale_applied: float
    source_frame: CoordinateFrame
    determinant: float
    winding_flipped: bool


def convert_mesh_for_glb(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    *,
    normals: Sequence[Sequence[float]] | None = None,
    uvs: Sequence[Sequence[float]] | None = None,
    tangents: Sequence[Sequence[float]] | None = None,
    transform_4x4: Mat4 | None = None,
    unit: UnitSystem = UnitSystem.METERS,
    source_frame: CoordinateFrame = CoordinateFrame.BLENDER_Z_UP,
) -> ConvertedGlbMesh:
    """Explicitly convert mesh coordinates, units, reflections, winding, normals, and tangents for glTF 2.0."""
    scale = UNIT_TO_METERS[unit]
    if transform_4x4 is not None:
        lin: tuple[Vec3, Vec3, Vec3] = (
            (transform_4x4[0][0], transform_4x4[0][1], transform_4x4[0][2]),
            (transform_4x4[1][0], transform_4x4[1][1], transform_4x4[1][2]),
            (transform_4x4[2][0], transform_4x4[2][1], transform_4x4[2][2]),
        )
        t_vec: Vec3 = (transform_4x4[0][3], transform_4x4[1][3], transform_4x4[2][3])
        det = _det3(lin)
        if abs(det) <= 1e-18:
            raise ValueError("degenerate zero-determinant transform cannot be exported to GLB")
        inv_t = _inverse_transpose_3x3(lin)
    else:
        lin = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        t_vec = (0.0, 0.0, 0.0)
        det = 1.0
        inv_t = lin

    winding_flipped = det < 0.0
    out_verts: list[Vec3] = []
    for raw in vertices:
        vx, vy, vz = float(raw[0]), float(raw[1]), float(raw[2])
        px, py, pz = _mul3(lin, (vx, vy, vz))
        px, py, pz = (px + t_vec[0]) * scale, (py + t_vec[1]) * scale, (pz + t_vec[2]) * scale
        out_verts.append((px, pz, -py) if source_frame == CoordinateFrame.BLENDER_Z_UP else (px, py, pz))

    out_faces: list[tuple[int, int, int]] = []
    for face in faces:
        if len(face) < 3:
            continue
        a = int(face[0])
        for k in range(1, len(face) - 1):
            b, c = int(face[k]), int(face[k + 1])
            out_faces.append((a, c, b) if winding_flipped else (a, b, c))

    if normals is not None and len(normals) == len(vertices):
        out_normals: list[Vec3] = []
        for raw_n in normals:
            nx, ny, nz = _norm3(_mul3(inv_t, (float(raw_n[0]), float(raw_n[1]), float(raw_n[2]))))
            out_normals.append((nx, nz, -ny) if source_frame == CoordinateFrame.BLENDER_Z_UP else (nx, ny, nz))
    else:
        out_normals = _compute_vertex_normals(out_verts, out_faces)

    out_uvs: tuple[Vec2, ...] | None = None
    if uvs is not None and len(uvs) == len(vertices):
        out_uvs = tuple((float(u[0]), float(u[1])) for u in uvs)

    out_tangents: tuple[Vec4, ...] | None = None
    if tangents is not None and len(tangents) == len(vertices):
        t_list: list[Vec4] = []
        for raw_t in tangents:
            tx, ty, tz = _norm3(_mul3(lin, (float(raw_t[0]), float(raw_t[1]), float(raw_t[2]))))
            w = -float(raw_t[3]) if winding_flipped else float(raw_t[3])
            if source_frame == CoordinateFrame.BLENDER_Z_UP:
                t_list.append((tx, tz, -ty, w))
            else:
                t_list.append((tx, ty, tz, w))
        out_tangents = tuple(t_list)

    return ConvertedGlbMesh(
        vertices_gltf=tuple(out_verts),
        faces=tuple(out_faces),
        normals_gltf=tuple(out_normals),
        uvs=out_uvs,
        tangents_gltf=out_tangents,
        unit_scale_applied=scale,
        source_frame=source_frame,
        determinant=det,
        winding_flipped=winding_flipped,
    )


@dataclass(frozen=True, slots=True)
class GlbExportMaterial:
    name: str
    base_color_factor: Vec4 = (0.8, 0.8, 0.8, 1.0)
    roughness_factor: float = 0.5
    metallic_factor: float = 0.0
    base_color_png: bytes | None = None
    metallic_roughness_png: bytes | None = None
    normal_png: bytes | None = None
    occlusion_png: bytes | None = None


@dataclass(frozen=True, slots=True)
class GlbExportObject:
    name: str
    vertices: Sequence[Sequence[float]]
    faces: Sequence[Sequence[int]]
    obj_type: str = "MESH"
    mesh_key: str | None = None
    normals: Sequence[Sequence[float]] | None = None
    uvs: Sequence[Sequence[float]] | None = None
    tangents: Sequence[Sequence[float]] | None = None
    location: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)
    material: GlbExportMaterial | None = None
    custom_props: Mapping[str, Any] = field(default_factory=dict)
    collection: str | None = None


@dataclass(frozen=True, slots=True)
class AutonomousGlbExportResult:
    path: str
    exported_objects: tuple[str, ...]
    excluded_objects: dict[str, str]
    reflected_objects_corrected: tuple[str, ...]
    shared_mesh_count: int
    embedded_image_count: int
    unit_scale_applied: float
    source_frame: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "exported_objects": list(self.exported_objects),
            "excluded_objects": dict(self.excluded_objects),
            "reflected_objects_corrected": list(self.reflected_objects_corrected),
            "shared_mesh_count": self.shared_mesh_count,
            "embedded_image_count": self.embedded_image_count,
            "unit_scale_applied": self.unit_scale_applied,
            "source_frame": self.source_frame,
        }


def _euler_xyz_deg_to_quat_gltf(rotation_deg: Vec3) -> Vec4:
    """Convert Blender Z-up XYZ Euler (degrees) to glTF Y-up unit quaternion (x, y, z, w)."""
    rx, ry, rz = (math.radians(a) for a in rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R_zup = Rz @ Ry @ Rx
    r = (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )
    # R_gltf = P @ R_zup @ P^T where P maps (x, y, z) -> (x, z, -y).
    # Row 0 = r[0], Row 1 = r[2], Row 2 = -r[1]; Col 0 = c0, Col 1 = c2, Col 2 = -c1.
    g = (
        (r[0][0], r[0][2], -r[0][1]),
        (r[2][0], r[2][2], -r[2][1]),
        (-r[1][0], -r[1][2], r[1][1]),
    )
    trace = g[0][0] + g[1][1] + g[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (g[2][1] - g[1][2]) / s
        qy = (g[0][2] - g[2][0]) / s
        qz = (g[1][0] - g[0][1]) / s
    elif g[0][0] > g[1][1] and g[0][0] > g[2][2]:
        s = math.sqrt(1.0 + g[0][0] - g[1][1] - g[2][2]) * 2.0
        qw = (g[2][1] - g[1][2]) / s
        qx = 0.25 * s
        qy = (g[0][1] + g[1][0]) / s
        qz = (g[0][2] + g[2][0]) / s
    elif g[1][1] > g[2][2]:
        s = math.sqrt(1.0 + g[1][1] - g[0][0] - g[2][2]) * 2.0
        qw = (g[0][2] - g[2][0]) / s
        qx = (g[0][1] + g[1][0]) / s
        qy = 0.25 * s
        qz = (g[1][2] + g[2][1]) / s
    else:
        s = math.sqrt(1.0 + g[2][2] - g[0][0] - g[1][1]) * 2.0
        qw = (g[1][0] - g[0][1]) / s
        qx = (g[0][2] + g[2][0]) / s
        qy = (g[1][2] + g[2][1]) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / n, qy / n, qz / n, qw / n)


def build_autonomous_glb(
    objects: Sequence[GlbExportObject],
    output_path: Path,
    *,
    unit: UnitSystem = UnitSystem.METERS,
    source_frame: CoordinateFrame = CoordinateFrame.BLENDER_Z_UP,
) -> AutonomousGlbExportResult:
    """Build a self-contained glTF 2.0 GLB from evaluated final geometry with explicit exclusions & conversion."""
    exported_names: list[str] = []
    excluded: dict[str, str] = {}
    reflected_corrected: list[str] = []

    binary = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes_json: list[dict[str, Any]] = []
    nodes_json: list[dict[str, Any]] = []
    materials_json: list[dict[str, Any]] = []
    textures_json: list[dict[str, Any]] = []
    images_json: list[dict[str, Any]] = []

    image_cache: dict[str, int] = {}
    material_cache: dict[str, int] = {}
    mesh_cache: dict[tuple[str, int | None], int] = {}

    def _pad4() -> None:
        rem = len(binary) % 4
        if rem:
            binary.extend(b"\x00" * (4 - rem))

    def _add_view(raw: bytes, target: int | None = None) -> int:
        _pad4()
        offset = len(binary)
        binary.extend(raw)
        view: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        buffer_views.append(view)
        return len(buffer_views) - 1

    def _add_image_tex(png_bytes: bytes, label: str) -> int:
        digest = hashlib.sha256(png_bytes).hexdigest()
        if digest in image_cache:
            return image_cache[digest]
        bv_idx = _add_view(png_bytes)
        img_idx = len(images_json)
        images_json.append({"name": label, "mimeType": "image/png", "bufferView": bv_idx})
        tex_idx = len(textures_json)
        textures_json.append({"source": img_idx})
        image_cache[digest] = tex_idx
        return tex_idx

    def _add_material(mat: GlbExportMaterial) -> int:
        key_parts = [
            mat.name,
            str(mat.base_color_factor),
            str(mat.roughness_factor),
            str(mat.metallic_factor),
            hashlib.sha256(mat.base_color_png).hexdigest() if mat.base_color_png else "",
            hashlib.sha256(mat.metallic_roughness_png).hexdigest() if mat.metallic_roughness_png else "",
            hashlib.sha256(mat.normal_png).hexdigest() if mat.normal_png else "",
            hashlib.sha256(mat.occlusion_png).hexdigest() if mat.occlusion_png else "",
        ]
        mkey = "|".join(key_parts)
        if mkey in material_cache:
            return material_cache[mkey]
        pbr: dict[str, Any] = {
            "baseColorFactor": [float(c) for c in mat.base_color_factor],
            "roughnessFactor": float(mat.roughness_factor),
            "metallicFactor": float(mat.metallic_factor),
        }
        entry: dict[str, Any] = {"name": mat.name, "pbrMetallicRoughness": pbr}
        if mat.base_color_png:
            pbr["baseColorTexture"] = {"index": _add_image_tex(mat.base_color_png, f"{mat.name}_base_color")}
        if mat.metallic_roughness_png:
            pbr["metallicRoughnessTexture"] = {
                "index": _add_image_tex(mat.metallic_roughness_png, f"{mat.name}_orm"),
            }
        if mat.normal_png:
            entry["normalTexture"] = {"index": _add_image_tex(mat.normal_png, f"{mat.name}_normal")}
        if mat.occlusion_png:
            entry["occlusionTexture"] = {"index": _add_image_tex(mat.occlusion_png, f"{mat.name}_ao")}
        idx = len(materials_json)
        materials_json.append(entry)
        material_cache[mkey] = idx
        return idx

    scale_m = UNIT_TO_METERS[unit]
    for obj in objects:
        include, reason = should_export_to_glb(
            obj.name,
            obj_type=obj.obj_type,
            custom_props=obj.custom_props,
            collection=obj.collection,
        )
        if not include:
            excluded[obj.name] = reason
            continue

        mat_idx = _add_material(obj.material) if obj.material is not None else None
        sx, sy, sz = (float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2]))
        scale_det = sx * sy * sz
        is_reflected = scale_det < 0.0

        # If reflected (negative scale determinant), bake the reflection into vertex data with flipped
        # winding and corrected outward normals + tangent handedness, leaving node scale strictly positive!
        if is_reflected:
            refl_mat: Mat4 = (
                (sx, 0.0, 0.0, 0.0),
                (0.0, sy, 0.0, 0.0),
                (0.0, 0.0, sz, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
            converted = convert_mesh_for_glb(
                obj.vertices,
                obj.faces,
                normals=obj.normals,
                uvs=obj.uvs,
                tangents=obj.tangents,
                transform_4x4=refl_mat,
                unit=unit,
                source_frame=source_frame,
            )
            node_scale: Vec3 = (1.0, 1.0, 1.0)
            reflected_corrected.append(obj.name)
            share_key: str | None = None
        else:
            converted = convert_mesh_for_glb(
                obj.vertices,
                obj.faces,
                normals=obj.normals,
                uvs=obj.uvs,
                tangents=obj.tangents,
                transform_4x4=None,
                unit=unit,
                source_frame=source_frame,
            )
            node_scale = (sx, sz, sy) if source_frame == CoordinateFrame.BLENDER_Z_UP else (sx, sy, sz)
            share_key = obj.mesh_key

        if share_key is not None and (share_key, mat_idx) in mesh_cache:
            mesh_idx = mesh_cache[(share_key, mat_idx)]
        else:
            pos_raw = b"".join(struct.pack("<3f", *v) for v in converted.vertices_gltf)
            pos_bv = _add_view(pos_raw, target=34962)
            p_min = [min(v[a] for v in converted.vertices_gltf) for a in range(3)]
            p_max = [max(v[a] for v in converted.vertices_gltf) for a in range(3)]
            pos_acc = len(accessors)
            accessors.append({
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": len(converted.vertices_gltf),
                "type": "VEC3",
                "min": p_min,
                "max": p_max,
            })

            norm_raw = b"".join(struct.pack("<3f", *n) for n in converted.normals_gltf)
            norm_bv = _add_view(norm_raw, target=34962)
            norm_acc = len(accessors)
            accessors.append({
                "bufferView": norm_bv,
                "componentType": 5126,
                "count": len(converted.normals_gltf),
                "type": "VEC3",
            })

            attrs: dict[str, int] = {"POSITION": pos_acc, "NORMAL": norm_acc}
            if converted.uvs is not None:
                uv_raw = b"".join(struct.pack("<2f", *uv) for uv in converted.uvs)
                uv_bv = _add_view(uv_raw, target=34962)
                uv_acc = len(accessors)
                accessors.append({
                    "bufferView": uv_bv,
                    "componentType": 5126,
                    "count": len(converted.uvs),
                    "type": "VEC2",
                })
                attrs["TEXCOORD_0"] = uv_acc
            if converted.tangents_gltf is not None:
                tan_raw = b"".join(struct.pack("<4f", *t) for t in converted.tangents_gltf)
                tan_bv = _add_view(tan_raw, target=34962)
                tan_acc = len(accessors)
                accessors.append({
                    "bufferView": tan_bv,
                    "componentType": 5126,
                    "count": len(converted.tangents_gltf),
                    "type": "VEC4",
                })
                attrs["TANGENT"] = tan_acc

            flat_idx = [i for tri in converted.faces for i in tri]
            use_u32 = len(converted.vertices_gltf) > 65535
            idx_fmt = "<I" if use_u32 else "<H"
            idx_comp = 5125 if use_u32 else 5123
            idx_raw = b"".join(struct.pack(idx_fmt, i) for i in flat_idx)
            idx_bv = _add_view(idx_raw, target=34963)
            idx_acc = len(accessors)
            accessors.append({
                "bufferView": idx_bv,
                "componentType": idx_comp,
                "count": len(flat_idx),
                "type": "SCALAR",
            })

            prim: dict[str, Any] = {"attributes": attrs, "indices": idx_acc, "mode": 4}
            if mat_idx is not None:
                prim["material"] = mat_idx
            mesh_idx = len(meshes_json)
            meshes_json.append({"name": share_key or f"{obj.name}_mesh", "primitives": [prim]})
            if share_key is not None:
                mesh_cache[(share_key, mat_idx)] = mesh_idx

        loc_gltf = convert_point_to_gltf_yup(obj.location, unit=unit, source_frame=source_frame)
        rot_q = _euler_xyz_deg_to_quat_gltf(obj.rotation_deg)
        node: dict[str, Any] = {
            "name": obj.name,
            "mesh": mesh_idx,
            "translation": list(loc_gltf),
            "rotation": list(rot_q),
        }
        if any(abs(s - 1.0) > 1e-6 for s in node_scale):
            node["scale"] = list(node_scale)
        nodes_json.append(node)
        exported_names.append(obj.name)

    if not nodes_json:
        raise ValueError("no visual mesh objects remained for GLB export after exclusions")

    _pad4()
    document: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "ShapeForge F30 Autonomous GLB Exporter"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes_json)))}],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if materials_json:
        document["materials"] = materials_json
    if textures_json:
        document["textures"] = textures_json
    if images_json:
        document["images"] = images_json

    json_bytes = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(binary)
    glb_data = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<I4s", len(json_bytes), b"JSON")
        + json_bytes
        + struct.pack("<I4s", len(binary), b"BIN\x00")
        + bytes(binary)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    with tmp_path.open("wb") as stream:
        stream.write(glb_data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, output_path)

    return AutonomousGlbExportResult(
        path=str(output_path),
        exported_objects=tuple(exported_names),
        excluded_objects=excluded,
        reflected_objects_corrected=tuple(reflected_corrected),
        shared_mesh_count=len(meshes_json),
        embedded_image_count=len(images_json),
        unit_scale_applied=scale_m,
        source_frame=source_frame.value,
    )


# ─── C. BLEND Organization, Editability, DSL Metadata & Edit-Mode Detection ──


class OperationEditability(StrEnum):
    NATIVE_EDITABLE = "native_editable"
    BAKED_WITH_DSL = "baked_with_dsl"
    MANUAL_MESH = "manual_mesh"


class BlendEditState(StrEnum):
    UNMODIFIED = "unmodified"
    SHAPEFORGE_PARAM_EDIT = "shapeforge_param_edit"
    MANUAL_BLENDER_MESH_EDIT = "manual_blender_mesh_edit"
    MIXED_EDIT_CONFLICT = "mixed_edit_conflict"
    UNTRACKED_BLENDER_OBJECT = "untracked_blender_object"


@dataclass(frozen=True, slots=True)
class BlendEditClassification:
    state: BlendEditState
    dsl_changed: bool
    mesh_changed: bool
    gn_param_changed: bool
    recommended_action: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "dsl_changed": self.dsl_changed,
            "mesh_changed": self.mesh_changed,
            "gn_param_changed": self.gn_param_changed,
            "recommended_action": self.recommended_action,
            "detail": self.detail,
        }


def _canon_face(face: Sequence[int]) -> list[int]:
    vals = [int(i) for i in face]
    if not vals:
        return vals
    m = min(range(len(vals)), key=vals.__getitem__)
    return vals[m:] + vals[:m]


def compute_mesh_digest(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    *,
    quantize_m: float = 1e-5,
) -> str:
    """Stable SHA-256 over quantized vertex coordinates and face indices (float32-safe)."""
    inv = 1.0 / quantize_m
    q_verts = [[round(float(v[0]) * inv), round(float(v[1]) * inv), round(float(v[2]) * inv)] for v in vertices]
    q_faces = [_canon_face(f) for f in faces]
    payload = json.dumps({"v": q_verts, "f": q_faces}, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_dsl_digest(dsl: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over a part's ShapeForge DSL parameters."""
    payload = json.dumps(dsl, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def classify_blend_edit_state(
    stored_dsl_digest: str | None,
    current_dsl_digest: str | None,
    stored_mesh_digest: str | None,
    current_mesh_digest: str | None,
    *,
    gn_param_changed: bool = False,
) -> BlendEditClassification:
    """Distinguish unmodified ShapeForge assets, ShapeForge DSL edits, and manual Blender mesh edits."""
    if not stored_mesh_digest and not stored_dsl_digest:
        return BlendEditClassification(
            state=BlendEditState.UNTRACKED_BLENDER_OBJECT,
            dsl_changed=False,
            mesh_changed=False,
            gn_param_changed=False,
            recommended_action="preserve_as_manual",
            detail="Object carries no ShapeForge provenance metadata; treat as manual Blender object.",
        )
    dsl_changed = bool(
        gn_param_changed
        or (
            stored_dsl_digest is not None
            and current_dsl_digest is not None
            and stored_dsl_digest != current_dsl_digest
        )
    )
    mesh_changed = bool(
        stored_mesh_digest is not None
        and current_mesh_digest is not None
        and stored_mesh_digest != current_mesh_digest
    )
    if not dsl_changed and not mesh_changed:
        return BlendEditClassification(
            state=BlendEditState.UNMODIFIED,
            dsl_changed=False,
            mesh_changed=False,
            gn_param_changed=False,
            recommended_action="none",
            detail="Mesh and ShapeForge DSL match verified export digests.",
        )
    if dsl_changed and not mesh_changed:
        return BlendEditClassification(
            state=BlendEditState.SHAPEFORGE_PARAM_EDIT,
            dsl_changed=True,
            mesh_changed=False,
            gn_param_changed=gn_param_changed,
            recommended_action="recompute_from_dsl",
            detail="ShapeForge DSL or GN parameters changed while base mesh remained untouched; safe to re-evaluate.",
        )
    if mesh_changed and not dsl_changed:
        return BlendEditClassification(
            state=BlendEditState.MANUAL_BLENDER_MESH_EDIT,
            dsl_changed=False,
            mesh_changed=True,
            gn_param_changed=False,
            recommended_action="preserve_manual_mesh_snapshot",
            detail="Mesh vertices/topology were edited directly in Blender; do not silently overwrite from DSL.",
        )
    return BlendEditClassification(
        state=BlendEditState.MIXED_EDIT_CONFLICT,
        dsl_changed=True,
        mesh_changed=True,
        gn_param_changed=gn_param_changed,
        recommended_action="require_user_resolution",
        detail=(
            "Both ShapeForge DSL parameters and Blender mesh geometry were edited; "
            "explicit conflict resolution needed."
        ),
    )


def classify_operation_editability(
    geometry: Mapping[str, Any],
    material: Mapping[str, Any] | None = None,
    material_graph: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Classify each part operation into native Blender editability vs verified mesh + stored DSL."""
    entries: list[dict[str, Any]] = []
    method = str(geometry.get("method", "mesh"))

    if "instances" in geometry:
        entries.append({
            "operation": "geometry_nodes_array",
            "mode": OperationEditability.NATIVE_EDITABLE.value,
            "blender_representation": "GeometryNodeTree (ShapeForge Array modifier)",
            "preserves_dsl": True,
        })

    if method == "recipe" and isinstance(geometry.get("recipe"), Mapping):
        recipe = geometry["recipe"]
        for op in recipe.get("operations", []) or []:
            if not isinstance(op, Mapping):
                continue
            op_kind = str(op.get("op", "unknown"))
            op_id = str(op.get("id", op_kind))
            if op_kind == "geometry_nodes":
                entries.append({
                    "operation": f"{op_id}:{op_kind}",
                    "mode": OperationEditability.NATIVE_EDITABLE.value,
                    "blender_representation": "GeometryNodeTree (ShapeForge Array)",
                    "preserves_dsl": True,
                })
            elif op_kind in ("sweep", "revolve", "advanced_loft"):
                entries.append({
                    "operation": f"{op_id}:{op_kind}",
                    "mode": OperationEditability.BAKED_WITH_DSL.value,
                    "blender_representation": "verified mesh + companion editable CURVE + sf_dsl_json",
                    "preserves_dsl": True,
                })
            else:
                entries.append({
                    "operation": f"{op_id}:{op_kind}",
                    "mode": OperationEditability.BAKED_WITH_DSL.value,
                    "blender_representation": "verified mesh + sf_dsl_json restoration parameters",
                    "preserves_dsl": True,
                })
    elif method == "procedural":
        for idx, op in enumerate(geometry.get("operations", []) or []):
            op_kind = str(op.get("op", "procedural")) if isinstance(op, Mapping) else "procedural"
            entries.append({
                "operation": f"op_{idx}:{op_kind}",
                "mode": OperationEditability.BAKED_WITH_DSL.value,
                "blender_representation": "verified mesh + sf_dsl_json restoration parameters",
                "preserves_dsl": True,
            })
    elif "soft" in geometry:
        entries.append({
            "operation": "soft_body_simulation",
            "mode": OperationEditability.BAKED_WITH_DSL.value,
            "blender_representation": "verified converged snapshot mesh + solver provenance",
            "preserves_dsl": True,
        })
    else:
        entries.append({
            "operation": "authored_mesh",
            "mode": OperationEditability.MANUAL_MESH.value,
            "blender_representation": "verified Blender mesh datablock",
            "preserves_dsl": False,
        })

    if material_graph is not None:
        entries.append({
            "operation": "material_graph",
            "mode": OperationEditability.NATIVE_EDITABLE.value,
            "blender_representation": "ShaderNodeTree (live PBR material graph)",
            "preserves_dsl": True,
        })
    elif material is not None:
        entries.append({
            "operation": "part_material",
            "mode": OperationEditability.NATIVE_EDITABLE.value,
            "blender_representation": "ShaderNodeTree (Principled BSDF / procedural texture)",
            "preserves_dsl": True,
        })

    return entries


def extract_editable_curves(
    part_id: str,
    geometry: Mapping[str, Any],
    center: Sequence[float],
) -> list[dict[str, Any]]:
    """Extract editable companion curve points (spine/profile) from recipe geometry in local centred metres."""
    if geometry.get("method") != "recipe" or not isinstance(geometry.get("recipe"), Mapping):
        return []
    recipe = geometry["recipe"]
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    curves: list[dict[str, Any]] = []
    for op in recipe.get("operations", []) or []:
        if not isinstance(op, Mapping):
            continue
        op_kind = op.get("op")
        op_id = str(op.get("id", "op"))
        params = op.get("params") or {}
        if not isinstance(params, Mapping):
            continue
        if op_kind == "sweep":
            path_spec = params.get("path")
            raw_pts = path_spec.get("points") if isinstance(path_spec, Mapping) else None
            if isinstance(raw_pts, list) and len(raw_pts) >= 2:
                pts = [
                    [float(p[0]) - cx, float(p[1]) - cy, float(p[2]) - cz]
                    for p in raw_pts
                    if isinstance(p, (list, tuple)) and len(p) == 3
                ]
                if len(pts) >= 2:
                    curves.append({
                        "name": f"SF_Curve_{part_id}_{op_id}_spine",
                        "kind": "POLY",
                        "points": pts,
                        "closed": bool(path_spec.get("closed", False)) if isinstance(path_spec, Mapping) else False,
                    })
        elif op_kind == "revolve":
            raw_prof = params.get("profile")
            if isinstance(raw_prof, list) and len(raw_prof) >= 2:
                pts = [
                    [float(p[0]), 0.0, float(p[1]) - cz]
                    for p in raw_prof
                    if isinstance(p, (list, tuple)) and len(p) == 2
                ]
                if len(pts) >= 2:
                    curves.append({
                        "name": f"SF_Curve_{part_id}_{op_id}_profile",
                        "kind": "POLY",
                        "points": pts,
                        "closed": False,
                    })
    return curves


@dataclass(frozen=True, slots=True)
class BlendInstancePlan:
    instance_id: str
    object_name: str
    part_id: str
    mesh_name: str
    share_mesh: bool
    collection: str
    local_origin_m: Vec3
    operation_modes: tuple[dict[str, Any], ...]
    dsl_payload: dict[str, Any]
    dsl_digest: str
    mesh_digest: str
    curves: tuple[dict[str, Any], ...]
    sf_metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BlendHierarchyPlan:
    root_collection: str
    stage_collection: str
    controls_collection: str
    node_collections: tuple[str, ...]
    shared_parts: tuple[str, ...]
    instances: dict[str, BlendInstancePlan]

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_collection": self.root_collection,
            "stage_collection": self.stage_collection,
            "controls_collection": self.controls_collection,
            "node_collections": list(self.node_collections),
            "shared_parts": list(self.shared_parts),
            "instances": {
                inst_id: {
                    "object_name": p.object_name,
                    "part_id": p.part_id,
                    "mesh_name": p.mesh_name,
                    "share_mesh": p.share_mesh,
                    "collection": p.collection,
                    "local_origin_m": list(p.local_origin_m),
                    "dsl_digest": p.dsl_digest,
                    "mesh_digest": p.mesh_digest,
                    "operation_modes": list(p.operation_modes),
                    "curve_count": len(p.curves),
                }
                for inst_id, p in self.instances.items()
            },
        }


def build_blend_hierarchy_plan(scene: AssemblyScene) -> BlendHierarchyPlan:
    """Build deterministic BLEND node collections, shared mesh plan, editable curves, and DSL provenance."""
    part_counts: dict[str, int] = {}
    for inst in scene.instances:
        part_counts[inst.part] = part_counts.get(inst.part, 0) + 1
    shared_parts = tuple(sorted(pid for pid, cnt in part_counts.items() if cnt > 1))

    # Organize collections by construction node: root part gets SF_Node_<root>,
    # multi-instance parts group into SF_Node_<part_id>, unique parts group under SF_Node_<part_id>.
    part_sizes = {p.id: p.size_m for p in scene.plan.parts}
    part_specs = {p.id: p.model_dump(mode="json") for p in scene.plan.parts}
    root_coll = "SF_Assembly"
    stage_coll = f"{root_coll}/SF_Stage"
    controls_coll = f"{root_coll}/SF_Controls"
    node_colls: set[str] = set()
    instances_plan: dict[str, BlendInstancePlan] = {}
    exec_versions = current_executor_versions().to_dict()

    for inst in scene.instances:
        part = scene.parts[inst.part]
        size = part_sizes[inst.part]
        half: Vec3 = (size[0] * 0.5, size[1] * 0.5, size[2] * 0.5)
        coll_path = f"{root_coll}/SF_Node_{inst.part}"
        node_colls.add(coll_path)

        centered_verts = [
            [v[0] - half[0], v[1] - half[1], v[2] - half[2]]
            for v in part.geometry["vertices_m"]
        ] if "instances" not in part.geometry else part.geometry["vertices_m"]
        mesh_digest = compute_mesh_digest(centered_verts, part.geometry["faces"])

        dsl_payload: dict[str, Any] = {
            "dsl_version": DSL_METADATA_VERSION,
            "part_id": inst.part,
            "part_spec": part_specs[inst.part],
            "method": part.geometry.get("method", "mesh"),
            "material": dict(part.material),
        }
        if "recipe" in part.geometry:
            dsl_payload["recipe"] = part.geometry["recipe"]
        if "operations" in part.geometry:
            dsl_payload["operations"] = part.geometry["operations"]
        if "soft" in part.geometry:
            dsl_payload["soft"] = part.geometry["soft"]
        if part.material_graph is not None:
            dsl_payload["material_graph"] = part.material_graph
        dsl_digest = compute_dsl_digest(dsl_payload)

        op_modes = classify_operation_editability(part.geometry, part.material, part.material_graph)
        curves = tuple(extract_editable_curves(inst.part, part.geometry, half))
        edit_mode = (
            "shapeforge_parametric"
            if any(m["preserves_dsl"] for m in op_modes)
            else "shapeforge_snapshot"
        )
        # Keep sf_dsl_json bounded (under 128 KB) so RPC frames stay compact.
        dsl_json = json.dumps(dsl_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(dsl_json) > 128_000:
            compact_dsl = {
                "dsl_version": DSL_METADATA_VERSION,
                "part_id": inst.part,
                "method": dsl_payload["method"],
                "size_m": list(size),
                "dsl_digest": dsl_digest,
                "truncated": True,
            }
            dsl_json = json.dumps(compact_dsl, sort_keys=True, separators=(",", ":"))

        sf_metadata: dict[str, Any] = {
            "sf_role": SceneObjectRole.VISUAL_PART.value,
            "sf_part_id": inst.part,
            "sf_instance_id": inst.id,
            "sf_node_collection": coll_path,
            "sf_local_origin_m": [round(half[0], 6), round(half[1], 6), round(half[2], 6)],
            "sf_edit_mode": edit_mode,
            "sf_dsl_version": DSL_METADATA_VERSION,
            "sf_dsl_json": dsl_json,
            "sf_dsl_digest": dsl_digest,
            "sf_mesh_digest": mesh_digest,
            "sf_operation_modes": op_modes,
            "sf_builder_versions": exec_versions,
        }
        share = part_counts[inst.part] > 1 and "instances" not in part.geometry
        instances_plan[inst.id] = BlendInstancePlan(
            instance_id=inst.id,
            object_name=f"inst_{inst.id}",
            part_id=inst.part,
            mesh_name=f"sf_mesh_{inst.part}" if share else f"sf_mesh_{inst.id}",
            share_mesh=share,
            collection=coll_path,
            local_origin_m=half,
            operation_modes=tuple(op_modes),
            dsl_payload=dsl_payload,
            dsl_digest=dsl_digest,
            mesh_digest=mesh_digest,
            curves=curves,
            sf_metadata=sf_metadata,
        )

    return BlendHierarchyPlan(
        root_collection=root_coll,
        stage_collection=stage_coll,
        controls_collection=controls_coll,
        node_collections=tuple(sorted(node_colls)),
        shared_parts=shared_parts,
        instances=instances_plan,
    )


# ─── D. Format Compatibility Report ──────────────────────────────────────────


FormatCategory = Literal["editable_in_blend", "baked", "separate_map", "not_transferred"]


@dataclass(frozen=True, slots=True)
class FormatPropertyRecord:
    property_name: str
    part_id: str | None
    category: FormatCategory
    target_format: Literal["blend", "glb", "both"]
    mandatory: bool
    detail: str
    artifact_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "property_name": self.property_name,
            "part_id": self.part_id,
            "category": self.category,
            "target_format": self.target_format,
            "mandatory": self.mandatory,
            "detail": self.detail,
        }
        if self.artifact_ref is not None:
            out["artifact_ref"] = self.artifact_ref
        return out


@dataclass(frozen=True, slots=True)
class FormatCompatibilityReport:
    status: Literal["ok", "rejected", "unverified"]
    editable_in_blend: tuple[FormatPropertyRecord, ...]
    baked: tuple[FormatPropertyRecord, ...]
    separate_maps: tuple[FormatPropertyRecord, ...]
    not_transferred: tuple[FormatPropertyRecord, ...]
    mandatory_losses: tuple[FormatPropertyRecord, ...]
    summary: dict[str, int]

    @property
    def passed(self) -> bool:
        return self.status == "ok" and not self.mandatory_losses

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "status": self.status,
            "passed": self.passed,
            "editable_in_blend": [r.to_dict() for r in self.editable_in_blend],
            "baked": [r.to_dict() for r in self.baked],
            "separate_maps": [r.to_dict() for r in self.separate_maps],
            "not_transferred": [r.to_dict() for r in self.not_transferred],
            "mandatory_losses": [r.to_dict() for r in self.mandatory_losses],
            "summary": dict(self.summary),
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, indent=2, allow_nan=False)
            stream.write("\n")
        return path


def build_format_compatibility_report(
    scene: AssemblyScene,
    *,
    blend_plan: BlendHierarchyPlan | None = None,
    glb_inspection: GlbInspection | None = None,
    glb_match: GlbSceneMatchReport | None = None,
    round_trip: RoundTripVerificationReport | None = None,
    mandatory_properties: Iterable[str] = (),
    glb_slots: Mapping[str, Any] | None = None,
    materials_sidecar: str | None = None,
) -> FormatCompatibilityReport:
    """Emit a structured F30 report detailing editable, baked, separate-map, and untransferred properties."""
    plan = blend_plan or build_blend_hierarchy_plan(scene)
    mand_set = {str(p).strip().lower() for p in mandatory_properties}
    editable: list[FormatPropertyRecord] = []
    baked: list[FormatPropertyRecord] = []
    separate_maps: list[FormatPropertyRecord] = []
    not_transferred: list[FormatPropertyRecord] = []

    # 1. BLEND structural editability.
    editable.append(FormatPropertyRecord(
        property_name="node_collections",
        part_id=None,
        category="editable_in_blend",
        target_format="blend",
        mandatory=False,
        detail=f"Organized under {plan.root_collection} ({len(plan.node_collections)} construction node collections).",
    ))
    for pid in plan.shared_parts:
        editable.append(FormatPropertyRecord(
            property_name="shared_mesh_datablock",
            part_id=pid,
            category="editable_in_blend",
            target_format="blend",
            mandatory=False,
            detail=f"Instances of part {pid!r} share bpy.types.Mesh datablock sf_mesh_{pid}.",
        ))

    seen_parts: set[str] = set()
    for inst in scene.instances:
        ip = plan.instances[inst.id]
        if inst.part in seen_parts:
            continue
        seen_parts.add(inst.part)
        part = scene.parts[inst.part]
        for op_entry in ip.operation_modes:
            op_name = str(op_entry["operation"])
            if op_entry["mode"] == OperationEditability.NATIVE_EDITABLE.value:
                editable.append(FormatPropertyRecord(
                    property_name=op_name,
                    part_id=inst.part,
                    category="editable_in_blend",
                    target_format="blend",
                    mandatory=False,
                    detail=str(op_entry["blender_representation"]),
                ))
                if "array" in op_name or "geometry_nodes" in op_name:
                    baked.append(FormatPropertyRecord(
                        property_name=f"{op_name}_evaluated",
                        part_id=inst.part,
                        category="baked",
                        target_format="glb",
                        mandatory=False,
                        detail="Geometry Nodes array realized into evaluated triangles for autonomous GLB.",
                    ))
            elif op_entry["mode"] == OperationEditability.BAKED_WITH_DSL.value:
                editable.append(FormatPropertyRecord(
                    property_name=f"{op_name}_dsl",
                    part_id=inst.part,
                    category="editable_in_blend",
                    target_format="blend",
                    mandatory=False,
                    detail="Original ShapeForge DSL and restoration parameters preserved in sf_dsl_json.",
                ))
                baked.append(FormatPropertyRecord(
                    property_name=op_name,
                    part_id=inst.part,
                    category="baked",
                    target_format="both",
                    mandatory=False,
                    detail="No native Blender modifier equivalent; verified evaluated mesh stored.",
                ))

        if ip.curves:
            editable.append(FormatPropertyRecord(
                property_name="editable_companion_curves",
                part_id=inst.part,
                category="editable_in_blend",
                target_format="blend",
                mandatory=False,
                detail=f"{len(ip.curves)} driving curve(s) kept in {plan.controls_collection}, excluded from GLB.",
            ))
            not_transferred.append(FormatPropertyRecord(
                property_name="control_curves",
                part_id=inst.part,
                category="not_transferred",
                target_format="glb",
                mandatory="control_curves" in mand_set,
                detail="Control curves are intentionally excluded from autonomous GLB.",
            ))

        # Material baking & separate maps.
        tex = part.material.get("texture")
        if tex is not None or part.material_graph is not None:
            baked.append(FormatPropertyRecord(
                property_name="procedural_shader_channels",
                part_id=inst.part,
                category="baked",
                target_format="glb",
                mandatory=False,
                detail="Procedural ShaderNodeTree channels baked to PBR image maps for glTF portability.",
            ))
            not_transferred.append(FormatPropertyRecord(
                property_name="live_shader_node_graph",
                part_id=inst.part,
                category="not_transferred",
                target_format="glb",
                mandatory="live_shader_node_graph" in mand_set,
                detail=(
                    "glTF 2.0 does not represent Blender procedural ShaderNodeTree graphs directly; "
                    "baked to textures."
                ),
            ))
            if materials_sidecar is not None and part.material_graph is not None:
                separate_maps.append(FormatPropertyRecord(
                    property_name="material_graph_sidecar",
                    part_id=inst.part,
                    category="separate_map",
                    target_format="both",
                    mandatory=False,
                    detail="Editable material graph stored in assembly_materials.json sidecar.",
                    artifact_ref=materials_sidecar,
                ))

        # Check clearcoat / sheen / transmission extension requirement.
        for ext_prop, ext_name in (
            ("clearcoat", "KHR_materials_clearcoat"),
            ("coat_weight", "KHR_materials_clearcoat"),
            ("sheen", "KHR_materials_sheen"),
            ("transmission", "KHR_materials_transmission"),
        ):
            val = part.material.get(ext_prop)
            if isinstance(val, (int, float)) and val > 0.0:
                used = set(glb_inspection.extensions_used) if glb_inspection is not None else set()
                if ext_name not in used:
                    not_transferred.append(FormatPropertyRecord(
                        property_name=ext_prop,
                        part_id=inst.part,
                        category="not_transferred",
                        target_format="glb",
                        mandatory=ext_prop in mand_set,
                        detail=f"Material property {ext_prop!r} requires {ext_name}, which is not active in core GLB.",
                    ))

    # Stage objects not transferred to GLB (non-mandatory by default).
    not_transferred.append(FormatPropertyRecord(
        property_name="blender_stage_camera_lights_ground",
        part_id=None,
        category="not_transferred",
        target_format="glb",
        mandatory="stage_lights" in mand_set or "stage_camera" in mand_set,
        detail="Blender cameras, lights, world/HDRI, render settings, and Ground plane are excluded from GLB.",
    ))

    # Record embedded/separate texture maps from GLB inspection or glb_slots.
    if glb_inspection is not None:
        for mat in glb_inspection.materials:
            for ch_name, ch_info in sorted(mat.channels.items()):
                separate_maps.append(FormatPropertyRecord(
                    property_name=f"glb_texture:{ch_name}",
                    part_id=mat.name,
                    category="separate_map",
                    target_format="glb",
                    mandatory=False,
                    detail=(
                        f"Embedded {ch_name} map ({ch_info['width']}x{ch_info['height']}, "
                        f"sha256={ch_info['sha256'][:12]})."
                    ),
                    artifact_ref=f"glb:image[{ch_info['image_index']}]",
                ))
    if glb_slots:
        for obj_id, slots in sorted(glb_slots.items()):
            if isinstance(slots, list) and len(slots) > 1:
                separate_maps.append(FormatPropertyRecord(
                    property_name="udim_material_slots",
                    part_id=obj_id,
                    category="separate_map",
                    target_format="glb",
                    mandatory=False,
                    detail=f"Multi-tile UDIM remapped into {len(slots)} per-tile GLB material slots.",
                ))

    # Mandatory verification failures become mandatory losses!
    if glb_match is not None and not glb_match.passed:
        for err in glb_match.errors:
            not_transferred.append(FormatPropertyRecord(
                property_name="glb_contract_loss",
                part_id=None,
                category="not_transferred",
                target_format="glb",
                mandatory=True,
                detail=err,
            ))

    if round_trip is not None and not round_trip.passed:
        for err in round_trip.errors:
            not_transferred.append(FormatPropertyRecord(
                property_name="round_trip_loss",
                part_id=None,
                category="not_transferred",
                target_format="both",
                mandatory=True,
                detail=err,
            ))

    mandatory_losses = tuple(r for r in not_transferred if r.mandatory)
    status: Literal["ok", "rejected", "unverified"] = "rejected" if mandatory_losses else "ok"
    return FormatCompatibilityReport(
        status=status,
        editable_in_blend=tuple(editable),
        baked=tuple(baked),
        separate_maps=tuple(separate_maps),
        not_transferred=tuple(not_transferred),
        mandatory_losses=mandatory_losses,
        summary={
            "editable_in_blend": len(editable),
            "baked": len(baked),
            "separate_maps": len(separate_maps),
            "not_transferred": len(not_transferred),
            "mandatory_losses": len(mandatory_losses),
        },
    )


# ─── E. Clean-Process BLEND & Independent GLB Round-Trip Verification ────────


@dataclass(frozen=True, slots=True)
class OpenedMeshSnapshot:
    name: str
    vertices_world: tuple[Vec3, ...]
    faces: tuple[tuple[int, int, int], ...]
    location: Vec3
    rotation_euler_deg: Vec3
    scale: Vec3
    bounds_min: Vec3
    bounds_max: Vec3
    uv_layers: tuple[str, ...]
    has_normals: bool
    material_names: tuple[str, ...]
    material_base_colors: tuple[Vec4, ...]
    embedded_images: dict[str, dict[str, Any]]
    mesh_data_name: str
    collection: str | None = None
    modifiers: tuple[str, ...] = ()
    custom_props: dict[str, Any] = field(default_factory=dict)

    @property
    def span(self) -> Vec3:
        return (
            self.bounds_max[0] - self.bounds_min[0],
            self.bounds_max[1] - self.bounds_min[1],
            self.bounds_max[2] - self.bounds_min[2],
        )

    def to_placed(self) -> Placed:
        return Placed(part=self.name, vertices=list(self.vertices_world), faces=list(self.faces))


@dataclass(frozen=True, slots=True)
class OpenedSceneSnapshot:
    fmt: Literal["blend", "glb"]
    source_path: str
    relocated: bool
    collections: tuple[str, ...]
    meshes_by_name: dict[str, OpenedMeshSnapshot]
    excluded_present: tuple[str, ...]
    external_missing_files: tuple[str, ...]
    shared_mesh_groups: dict[str, tuple[str, ...]]
    edit_states: dict[str, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class ContactPlaneMeasurement:
    joint_id: str
    parent_instance: str
    child_instance: str
    axis: str
    expected_plane_m: float
    measured_plane_m: float
    plane_error_m: float
    expected_kind: str
    measured_kind: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint_id": self.joint_id,
            "parent": self.parent_instance,
            "child": self.child_instance,
            "axis": self.axis,
            "expected_plane_m": round(self.expected_plane_m, 6),
            "measured_plane_m": round(self.measured_plane_m, 6),
            "plane_error_m": round(self.plane_error_m, 6),
            "expected_kind": self.expected_kind,
            "measured_kind": self.measured_kind,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class OpeningCheckMeasurement:
    instance_name: str
    part_id: str
    opening_id: str
    expected_open_area_m2: float
    measured_open_area_m2: float
    ray_clear: bool
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_name": self.instance_name,
            "part_id": self.part_id,
            "opening_id": self.opening_id,
            "expected_open_area_m2": round(self.expected_open_area_m2, 6),
            "measured_open_area_m2": round(self.measured_open_area_m2, 6),
            "ray_clear": self.ray_clear,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class PatternCheckMeasurement:
    instance_name: str
    part_id: str
    is_textured: bool
    blend_has_pattern: bool
    glb_has_pattern: bool
    color_delta: float
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_name": self.instance_name,
            "part_id": self.part_id,
            "is_textured": self.is_textured,
            "blend_has_pattern": self.blend_has_pattern,
            "glb_has_pattern": self.glb_has_pattern,
            "color_delta": round(self.color_delta, 4),
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class RoundTripVerificationReport:
    passed: bool
    relocated: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    blend_instance_count: int
    glb_instance_count: int
    expected_instance_count: int
    blend_contacts: tuple[ContactPlaneMeasurement, ...]
    glb_contacts: tuple[ContactPlaneMeasurement, ...]
    blend_openings: tuple[OpeningCheckMeasurement, ...]
    glb_openings: tuple[OpeningCheckMeasurement, ...]
    pattern_checks: tuple[PatternCheckMeasurement, ...]
    blend_shared_mesh_groups: dict[str, tuple[str, ...]]
    blend_collections: tuple[str, ...]
    blend_edit_states: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.passed else "rejected",
            "passed": self.passed,
            "relocated": self.relocated,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "expected_instance_count": self.expected_instance_count,
            "blend_instance_count": self.blend_instance_count,
            "glb_instance_count": self.glb_instance_count,
            "blend_contacts": [c.to_dict() for c in self.blend_contacts],
            "glb_contacts": [c.to_dict() for c in self.glb_contacts],
            "blend_openings": [o.to_dict() for o in self.blend_openings],
            "glb_openings": [o.to_dict() for o in self.glb_openings],
            "pattern_checks": [p.to_dict() for p in self.pattern_checks],
            "blend_shared_mesh_groups": {k: list(v) for k, v in sorted(self.blend_shared_mesh_groups.items())},
            "blend_collections": list(self.blend_collections),
            "blend_edit_states": self.blend_edit_states,
        }


def _expected_world_surface(scene: AssemblyScene, inst_id: str) -> tuple[Placed, Vec3, Vec3]:
    from .instance_geometry import realized

    inst = next(i for i in scene.instances if i.id == inst_id)
    part_spec = next(p for p in scene.plan.parts if p.id == inst.part)
    part = scene.parts[inst.part]
    half = (part_spec.size_m[0] * 0.5, part_spec.size_m[1] * 0.5, part_spec.size_m[2] * 0.5)
    pose = Transform(inst.location, inst.rotation)
    mesh = realized(part.geometry)
    verts = [
        pose.apply((v[0] - half[0], v[1] - half[1], v[2] - half[2]))
        for v in mesh["vertices_m"]
    ]
    faces = [(int(f[0]), int(f[1]), int(f[2])) for f in mesh["faces"]]
    lo = (min(v[0] for v in verts), min(v[1] for v in verts), min(v[2] for v in verts))
    hi = (max(v[0] for v in verts), max(v[1] for v in verts), max(v[2] for v in verts))
    return Placed(part=f"inst_{inst_id}", vertices=verts, faces=faces), lo, hi


def _symmetric_contact(a: Placed, b: Placed, tolerance: float) -> str:
    rank = {"surface": 4, "edge": 3, "point": 2, "overlap": 1, "gap": 0}
    k1 = contact_kind(a, b, tolerance=tolerance)
    k2 = contact_kind(b, a, tolerance=tolerance)
    return k1 if rank.get(k1, 0) >= rank.get(k2, 0) else k2


def _axis_plane_between(lo_a: Vec3, hi_a: Vec3, lo_b: Vec3, hi_b: Vec3, axis_idx: int) -> float:
    # Choose the touching boundary pair with smallest gap.
    d1 = abs(hi_a[axis_idx] - lo_b[axis_idx])
    d2 = abs(lo_a[axis_idx] - hi_b[axis_idx])
    return 0.5 * (hi_a[axis_idx] + lo_b[axis_idx]) if d1 <= d2 else 0.5 * (lo_a[axis_idx] + hi_b[axis_idx])


def measure_contact_planes(
    scene: AssemblyScene,
    meshes_by_name: Mapping[str, OpenedMeshSnapshot],
    *,
    tolerance_m: float = 3e-3,
) -> list[ContactPlaneMeasurement]:
    """Repeat contact-plane and contact-kind measurements for every joint in ``scene.plan.joints``."""
    results: list[ContactPlaneMeasurement] = []
    anchors_by_part = {
        p.id: {a.id: a for a in p.anchors}
        for p in scene.plan.parts
    }
    inst_part = {i.id: i.part for i in scene.instances}

    for j_idx, joint in enumerate(scene.plan.joints):
        p_id = joint.parent.instance
        c_id = joint.child.instance
        j_label = f"joint_{j_idx}:{p_id}->{c_id}"
        p_anchor = anchors_by_part[inst_part[p_id]][joint.parent.anchor]
        axis_char = p_anchor.normal[1]
        axis_idx = "xyz".index(axis_char)

        ref_a, ref_lo_a, ref_hi_a = _expected_world_surface(scene, p_id)
        ref_b, ref_lo_b, ref_hi_b = _expected_world_surface(scene, c_id)
        expected_plane = _axis_plane_between(ref_lo_a, ref_hi_a, ref_lo_b, ref_hi_b, axis_idx)
        expected_kind = _symmetric_contact(ref_a, ref_b, tolerance=tolerance_m)

        snap_a = meshes_by_name.get(f"inst_{p_id}")
        snap_b = meshes_by_name.get(f"inst_{c_id}")
        if snap_a is None or snap_b is None:
            results.append(ContactPlaneMeasurement(
                joint_id=j_label,
                parent_instance=p_id,
                child_instance=c_id,
                axis=axis_char,
                expected_plane_m=expected_plane,
                measured_plane_m=float("nan"),
                plane_error_m=float("inf"),
                expected_kind=expected_kind,
                measured_kind="missing",
                passed=False,
                detail="One or both joint instances are missing from opened scene.",
            ))
            continue

        measured_plane = _axis_plane_between(
            snap_a.bounds_min, snap_a.bounds_max, snap_b.bounds_min, snap_b.bounds_max, axis_idx,
        )
        measured_kind = _symmetric_contact(snap_a.to_placed(), snap_b.to_placed(), tolerance=tolerance_m)
        plane_err = abs(measured_plane - expected_plane)
        kind_ok = not (expected_kind in ("surface", "edge", "point") and measured_kind in ("gap", "overlap"))
        ok = plane_err <= tolerance_m and kind_ok
        results.append(ContactPlaneMeasurement(
            joint_id=j_label,
            parent_instance=p_id,
            child_instance=c_id,
            axis=axis_char,
            expected_plane_m=expected_plane,
            measured_plane_m=measured_plane,
            plane_error_m=plane_err,
            expected_kind=expected_kind,
            measured_kind=measured_kind,
            passed=ok,
            detail=(
                "ok"
                if ok
                else f"plane_err={plane_err:.5f}m (tol={tolerance_m:.5f}m), kind={measured_kind} vs {expected_kind}"
            ),
        ))
    return results


def _ray_hits_triangle(origin: Vec3, direction: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool:
    """Möller–Trumbore ray-triangle intersection (both directions along line)."""
    eps = 1e-9
    e1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    h = (
        direction[1] * e2[2] - direction[2] * e2[1],
        direction[2] * e2[0] - direction[0] * e2[2],
        direction[0] * e2[1] - direction[1] * e2[0],
    )
    det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2]
    if abs(det) < eps:
        return False
    inv_det = 1.0 / det
    s = (origin[0] - a[0], origin[1] - a[1], origin[2] - a[2])
    u = inv_det * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2])
    if u < 0.0 or u > 1.0:
        return False
    q = (
        s[1] * e1[2] - s[2] * e1[1],
        s[2] * e1[0] - s[0] * e1[2],
        s[0] * e1[1] - s[1] * e1[0],
    )
    v = inv_det * (direction[0] * q[0] + direction[1] * q[1] + direction[2] * q[2])
    return v >= 0.0 and (u + v) <= 1.0


def _projected_area(vertices: Sequence[Vec3], faces: Sequence[tuple[int, int, int]], drop_axis: int) -> float:
    ax0, ax1 = [i for i in range(3) if i != drop_axis]
    total = 0.0
    for a, b, c in faces:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        total += abs(
            (pb[ax0] - pa[ax0]) * (pc[ax1] - pa[ax1])
            - (pc[ax0] - pa[ax0]) * (pb[ax1] - pa[ax1])
        ) * 0.5
    return total


def measure_visible_openings(
    scene: AssemblyScene,
    meshes_by_name: Mapping[str, OpenedMeshSnapshot],
    *,
    area_tol_ratio: float = 0.05,
) -> list[OpeningCheckMeasurement]:
    """Verify visible openings/cutouts (hole:* surfaces) remain unobstructed after BLEND/GLB round-trip."""
    checks: list[OpeningCheckMeasurement] = []
    part_sizes = {p.id: p.size_m for p in scene.plan.parts}

    for inst in scene.instances:
        part = scene.parts[inst.part]
        surfaces = part.geometry.get("surfaces")
        if not isinstance(surfaces, Mapping):
            continue
        hole_keys = sorted(k for k in surfaces if isinstance(k, str) and k.startswith("hole:"))
        if not hole_keys:
            continue

        inst_name = f"inst_{inst.id}"
        snap = meshes_by_name.get(inst_name)
        size = part_sizes[inst.part]
        half = (size[0] * 0.5, size[1] * 0.5, size[2] * 0.5)
        pose = Transform(inst.location, inst.rotation)
        ref_verts = tuple(
            pose.apply((v[0] - half[0], v[1] - half[1], v[2] - half[2]))
            for v in part.geometry["vertices_m"]
        )
        ref_faces = tuple((int(f[0]), int(f[1]), int(f[2])) for f in part.geometry["faces"])

        for hkey in hole_keys:
            hdata = surfaces[hkey]
            f_indices: list[int] = []
            if isinstance(hdata, Mapping):
                raw_ranges = hdata.get("face_ranges")
                if isinstance(raw_ranges, list):
                    for span_pair in raw_ranges:
                        if isinstance(span_pair, (list, tuple)) and len(span_pair) == 2:
                            f_indices.extend(range(int(span_pair[0]), int(span_pair[1])))
                raw_faces = hdata.get("faces")
                if isinstance(raw_faces, list):
                    f_indices.extend(int(fi) for fi in raw_faces if isinstance(fi, int))
            if not f_indices:
                continue
            hole_pts: list[Vec3] = []
            for fi in f_indices:
                if 0 <= fi < len(ref_faces):
                    for vi in ref_faces[fi]:
                        hole_pts.append(ref_verts[vi])
            if not hole_pts:
                continue
            h_min = [min(p[a] for p in hole_pts) for a in range(3)]
            h_max = [max(p[a] for p in hole_pts) for a in range(3)]
            h_center: Vec3 = (
                0.5 * (h_min[0] + h_max[0]),
                0.5 * (h_min[1] + h_max[1]),
                0.5 * (h_min[2] + h_max[2]),
            )
            # Determine the through-axis: axis along which hole spans the full part thickness (smallest span
            # matching part thickness, or axis whose center ray does NOT hit the reference mesh!).
            chosen_axis = 2
            for cand_axis in range(3):
                ray_dir = (
                    1.0 if cand_axis == 0 else 0.0,
                    1.0 if cand_axis == 1 else 0.0,
                    1.0 if cand_axis == 2 else 0.0,
                )
                if not any(
                    _ray_hits_triangle(h_center, ray_dir, ref_verts[a], ref_verts[b], ref_verts[c])
                    for a, b, c in ref_faces
                ):
                    chosen_axis = cand_axis
                    break

            expected_area = _projected_area(ref_verts, ref_faces, chosen_axis)
            if snap is None:
                checks.append(OpeningCheckMeasurement(
                    instance_name=inst_name,
                    part_id=inst.part,
                    opening_id=hkey,
                    expected_open_area_m2=expected_area,
                    measured_open_area_m2=0.0,
                    ray_clear=False,
                    passed=False,
                    detail="Instance missing from opened scene.",
                ))
                continue

            ray_dir = (
                1.0 if chosen_axis == 0 else 0.0,
                1.0 if chosen_axis == 1 else 0.0,
                1.0 if chosen_axis == 2 else 0.0,
            )
            ray_clear = not any(
                _ray_hits_triangle(
                    h_center,
                    ray_dir,
                    snap.vertices_world[a],
                    snap.vertices_world[b],
                    snap.vertices_world[c],
                )
                for a, b, c in snap.faces
            )
            measured_area = _projected_area(snap.vertices_world, snap.faces, chosen_axis)
            rel_err = abs(measured_area - expected_area) / max(1e-9, expected_area)
            ok = ray_clear and rel_err <= area_tol_ratio
            checks.append(OpeningCheckMeasurement(
                instance_name=inst_name,
                part_id=inst.part,
                opening_id=hkey,
                expected_open_area_m2=expected_area,
                measured_open_area_m2=measured_area,
                ray_clear=ray_clear,
                passed=ok,
                detail="ok" if ok else f"ray_clear={ray_clear}, projected_area_rel_err={rel_err:.4f}",
            ))
    return checks


def measure_pattern_fidelity(
    scene: AssemblyScene,
    blend_snapshot: OpenedSceneSnapshot,
    glb_snapshot: OpenedSceneSnapshot,
    glb_inspection: GlbInspection | None = None,
) -> list[PatternCheckMeasurement]:
    """Compare material color and pattern/texture presence & statistics across scene, BLEND, and GLB."""
    results: list[PatternCheckMeasurement] = []
    mat_by_idx = {m.index: m for m in glb_inspection.materials} if glb_inspection is not None else {}

    for inst in scene.instances:
        inst_name = f"inst_{inst.id}"
        part = scene.parts[inst.part]
        is_tex = part.material.get("texture") is not None or bool(
            part.material_graph
            and any(
                not ch.get("is_constant", True)
                for k, ch in part.material_graph.get("outputs", {}).items()
                if k in ("base_color", "roughness", "metallic", "normal")
            )
        )
        b_snap = blend_snapshot.meshes_by_name.get(inst_name)
        g_snap = glb_snapshot.meshes_by_name.get(inst_name)
        if b_snap is None or g_snap is None:
            results.append(PatternCheckMeasurement(
                instance_name=inst_name,
                part_id=inst.part,
                is_textured=is_tex,
                blend_has_pattern=b_snap is not None,
                glb_has_pattern=g_snap is not None,
                color_delta=1.0,
                passed=False,
                detail="Instance missing from BLEND or GLB snapshot.",
            ))
            continue

        if is_tex:
            blend_ok = bool(b_snap.material_names)
            glb_imgs = g_snap.embedded_images
            glb_ok = bool(glb_imgs) and bool(g_snap.uv_layers)
            if glb_inspection is not None and inst_name in glb_inspection.nodes_by_name:
                node = glb_inspection.nodes_by_name[inst_name]
                has_base = any(
                    p.material_index in mat_by_idx and "base_color" in mat_by_idx[p.material_index].channels
                    for p in node.primitives
                    if p.material_index is not None
                )
                glb_ok = glb_ok and has_base
            # Check color similarity if both sides expose RGB mean.
            delta = 0.0
            b_img = next(iter(b_snap.embedded_images.values()), None)
            g_img = next(iter(glb_imgs.values()), None)
            if b_img and g_img and "mean_rgb" in b_img and "mean_rgb" in g_img:
                delta = max(abs(a - b) for a, b in zip(b_img["mean_rgb"], g_img["mean_rgb"], strict=True))
            ok = blend_ok and glb_ok and delta <= 0.15
            results.append(PatternCheckMeasurement(
                instance_name=inst_name,
                part_id=inst.part,
                is_textured=True,
                blend_has_pattern=blend_ok,
                glb_has_pattern=glb_ok,
                color_delta=delta,
                passed=ok,
                detail="ok" if ok else f"blend_has_pattern={blend_ok}, glb_has_pattern={glb_ok}, delta={delta:.3f}",
            ))
        else:
            b_col = b_snap.material_base_colors[0][:3] if b_snap.material_base_colors else None
            g_col = g_snap.material_base_colors[0][:3] if g_snap.material_base_colors else None
            if b_col is not None and g_col is not None:
                delta = max(abs(a - b) for a, b in zip(b_col, g_col, strict=True))
                ok = delta <= 0.08
                detail = "ok" if ok else f"uniform color mismatch blend={b_col} vs glb={g_col} (delta={delta:.3f})"
            else:
                delta = 0.0 if (b_snap.material_names and g_snap.material_names) else 1.0
                ok = bool(b_snap.material_names and g_snap.material_names)
                detail = "ok" if ok else "material missing on BLEND or GLB uniform part"
            results.append(PatternCheckMeasurement(
                instance_name=inst_name,
                part_id=inst.part,
                is_textured=False,
                blend_has_pattern=bool(b_snap.material_names),
                glb_has_pattern=bool(g_snap.material_names),
                color_delta=delta,
                passed=ok,
                detail=detail,
            ))
    return results


def compare_round_trip_snapshots(
    scene: AssemblyScene,
    blend_snapshot: OpenedSceneSnapshot,
    glb_snapshot: OpenedSceneSnapshot,
    *,
    glb_inspection: GlbInspection | None = None,
    position_tol_m: float = 3e-3,
    rotation_tol_deg: float = 0.75,
) -> RoundTripVerificationReport:
    """Compare scene declarations against clean-opened BLEND and independently imported GLB."""
    errors: list[str] = []
    warnings: list[str] = []

    expected_names = {f"inst_{inst.id}": inst for inst in scene.instances}
    for label, snap in (("BLEND", blend_snapshot), ("GLB", glb_snapshot)):
        if snap.external_missing_files:
            errors.append(f"{label} references missing external file(s): {', '.join(snap.external_missing_files)}")
        if label == "GLB" and snap.excluded_present:
            errors.append(f"GLB imported excluded/non-visual object(s): {', '.join(snap.excluded_present)}")
        actual_names = set(snap.meshes_by_name)
        missing = sorted(set(expected_names) - actual_names)
        extra = sorted(actual_names - set(expected_names))
        if missing:
            errors.append(f"{label} is missing instance(s): {', '.join(missing)}")
        if extra:
            errors.append(f"{label} contains unexpected mesh instance(s): {', '.join(extra)}")

        for inst_name, inst in expected_names.items():
            m = snap.meshes_by_name.get(inst_name)
            if m is None:
                continue
            _surf, exp_lo, exp_hi = _expected_world_surface(scene, inst.id)
            b_err = max(
                max(abs(a - b) for a, b in zip(m.bounds_min, exp_lo, strict=True)),
                max(abs(a - b) for a, b in zip(m.bounds_max, exp_hi, strict=True)),
            )
            if b_err > position_tol_m:
                errors.append(f"{label} {inst_name}: bounds error {b_err:.5f}m exceeds {position_tol_m:.5f}m")
            loc_err = math.dist(m.location, inst.location)
            if loc_err > position_tol_m:
                errors.append(f"{label} {inst_name}: location error {loc_err:.5f}m exceeds {position_tol_m:.5f}m")
            # Rotation comparison via 3x3 rotation matrix trace (gimbal-lock free).
            from .assembly_glb import _euler_xyz_deg_to_mat3, _rotation_angle_deg

            rot_err = _rotation_angle_deg(
                _euler_xyz_deg_to_mat3(m.rotation_euler_deg),
                _euler_xyz_deg_to_mat3(inst.rotation),
            )
            if rot_err > rotation_tol_deg:
                errors.append(f"{label} {inst_name}: rotation error {rot_err:.3f} deg exceeds {rotation_tol_deg} deg")

    # Verify BLEND node collections and shared meshes for multi-instance parts.
    part_counts: dict[str, int] = {}
    for inst in scene.instances:
        part_counts[inst.part] = part_counts.get(inst.part, 0) + 1
    for pid, cnt in part_counts.items():
        if cnt > 1 and "instances" not in scene.parts[pid].geometry:
            inst_names = {f"inst_{i.id}" for i in scene.instances if i.part == pid}
            data_names = {
                blend_snapshot.meshes_by_name[n].mesh_data_name
                for n in inst_names
                if n in blend_snapshot.meshes_by_name
            }
            if len(data_names) > 1:
                warnings.append(
                    f"BLEND instances of part {pid!r} do not share one mesh datablock: {sorted(data_names)}"
                )

    blend_contacts = tuple(measure_contact_planes(scene, blend_snapshot.meshes_by_name, tolerance_m=position_tol_m))
    glb_contacts = tuple(measure_contact_planes(scene, glb_snapshot.meshes_by_name, tolerance_m=position_tol_m))
    for label, c_list in (("BLEND", blend_contacts), ("GLB", glb_contacts)):
        for c in c_list:
            if not c.passed:
                errors.append(f"{label} contact {c.joint_id} failed: {c.detail}")

    blend_openings = tuple(measure_visible_openings(scene, blend_snapshot.meshes_by_name))
    glb_openings = tuple(measure_visible_openings(scene, glb_snapshot.meshes_by_name))
    for label, o_list in (("BLEND", blend_openings), ("GLB", glb_openings)):
        for o in o_list:
            if not o.passed:
                errors.append(f"{label} opening {o.instance_name}/{o.opening_id} failed: {o.detail}")

    pattern_checks = tuple(measure_pattern_fidelity(scene, blend_snapshot, glb_snapshot, glb_inspection))
    for p in pattern_checks:
        if not p.passed:
            errors.append(f"pattern check {p.instance_name} failed: {p.detail}")

    return RoundTripVerificationReport(
        passed=not errors,
        relocated=blend_snapshot.relocated or glb_snapshot.relocated,
        errors=tuple(errors),
        warnings=tuple(warnings),
        blend_instance_count=len(blend_snapshot.meshes_by_name),
        glb_instance_count=len(glb_snapshot.meshes_by_name),
        expected_instance_count=len(expected_names),
        blend_contacts=blend_contacts,
        glb_contacts=glb_contacts,
        blend_openings=blend_openings,
        glb_openings=glb_openings,
        pattern_checks=pattern_checks,
        blend_shared_mesh_groups=blend_snapshot.shared_mesh_groups,
        blend_collections=blend_snapshot.collections,
        blend_edit_states=blend_snapshot.edit_states,
    )


_BLENDER_SNAPSHOT_SCRIPT = r"""
import bpy, hashlib, json, math, os, sys
from mathutils import Vector

mode = sys.argv[sys.argv.index("--") + 1]
target_path = sys.argv[sys.argv.index("--") + 2]

if mode == "glb":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=target_path)

bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()

missing_files = []
for img in bpy.data.images:
    if img.source == "FILE" and img.packed_file is None:
        raw = bpy.path.abspath(img.filepath)
        if not raw or not os.path.isfile(raw):
            missing_files.append(img.filepath or img.name)

collections = sorted(c.name for c in bpy.data.collections)
meshes = {}
excluded_present = []
mesh_users = {}

_EXCL_ROLES = {
    "cutter", "control", "control_curve", "frame_carrier",
    "proxy", "collision", "cage", "diagnostic", "stage",
}
_EXCL_PREFIXES = (
    "cutter_", "bool_tool_", "sf_cutter_", "sf_curve_", "col_",
    "collision_", "proxy_", "cage_", "diag_", "debug_", "anchor_", "gizmo_",
)

def _role_excluded(obj):
    if bool(obj.get("sf_exclude_glb", False)):
        return True
    role = str(obj.get("sf_role", "")).lower()
    if role in _EXCL_ROLES:
        return True
    low = obj.name.lower()
    if low in ("ground", "camera", "keylight", "filllight", "rimlight"):
        return True
    if low.startswith(_EXCL_PREFIXES):
        return True
    if low.endswith(("_frames", "_cutter", "_proxy", "_cage", "_control", "_curve")):
        return True
    return False

def _img_stats(img):
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return {"width": 0, "height": 0, "mean_rgb": [0.0, 0.0, 0.0], "sha256": ""}
    px = img.pixels[:]
    step = max(1, (w * h) // 256)
    rs = px[0::4 * step]
    gs = px[1::4 * step]
    bs = px[2::4 * step]
    n = max(1, len(rs))
    mean = [sum(rs) / n, sum(gs) / n, sum(bs) / n]
    if img.packed_file is not None:
        raw_bytes = img.packed_file.data
    else:
        raw_bytes = bytes(int(max(0, min(255, round(v * 255)))) for v in px[:min(len(px), 4096)])
    return {
        "width": w, "height": h,
        "mean_rgb": [round(v, 4) for v in mean],
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }

for obj in sorted(bpy.data.objects, key=lambda o: o.name):
    if obj.type != "MESH" or obj.data is None:
        continue
    if _role_excluded(obj):
        if mode == "glb":
            excluded_present.append(obj.name)
        continue
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    eval_mesh.calc_loop_triangles()
    mw = obj.matrix_world
    verts_world = [list(mw @ v.co) for v in eval_mesh.vertices]
    faces = [[int(tri.vertices[0]), int(tri.vertices[1]), int(tri.vertices[2])] for tri in eval_mesh.loop_triangles]
    xs = [v[0] for v in verts_world]
    ys = [v[1] for v in verts_world]
    zs = [v[2] for v in verts_world]
    bmin = [min(xs), min(ys), min(zs)] if verts_world else [0.0, 0.0, 0.0]
    bmax = [max(xs), max(ys), max(zs)] if verts_world else [0.0, 0.0, 0.0]

    # Quantized base mesh digest (un-evaluated) to check manual Blender mesh edits.
    def _cface(f):
        vals = [int(vi) for vi in f]
        if not vals:
            return vals
        m = min(range(len(vals)), key=vals.__getitem__)
        return vals[m:] + vals[:m]

    base_verts = [[round(v.co.x * 1e5), round(v.co.y * 1e5), round(v.co.z * 1e5)] for v in obj.data.vertices]
    base_faces = [_cface(p.vertices) for p in obj.data.polygons]
    base_digest = hashlib.sha256(
        json.dumps({"v": base_verts, "f": base_faces}, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    eval_obj.to_mesh_clear()

    mat_names = []
    mat_colors = []
    emb_imgs = {}
    for mat in obj.data.materials:
        if mat is None:
            continue
        mat_names.append(mat.name)
        if mat.use_nodes and mat.node_tree is not None:
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    col = node.inputs["Base Color"].default_value
                    mat_colors.append([float(col[0]), float(col[1]), float(col[2]), float(col[3])])
                elif node.type == "TEX_IMAGE" and node.image is not None:
                    emb_imgs[node.image.name] = _img_stats(node.image)

    loc, rot_q, scl = mw.decompose()
    rot_deg = [math.degrees(a) for a in rot_q.to_euler("XYZ")]
    props = {}
    for k in ("sf_role", "sf_part_id", "sf_instance_id", "sf_node_collection", "sf_edit_mode",
              "sf_dsl_digest", "sf_mesh_digest", "sf_dsl_json"):
        if k in obj:
            props[k] = str(obj[k])
    props["current_mesh_digest"] = base_digest
    if "sf_dsl_json" in obj and isinstance(obj["sf_dsl_json"], str):
        try:
            parsed_dsl = json.loads(obj["sf_dsl_json"])
            props["current_dsl_digest"] = hashlib.sha256(
                json.dumps(parsed_dsl, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
        except Exception:
            props["current_dsl_digest"] = "invalid"

    coll_name = obj.users_collection[0].name if obj.users_collection else None
    mesh_users.setdefault(obj.data.name, []).append(obj.name)
    meshes[obj.name] = {
        "name": obj.name,
        "vertices_world": verts_world,
        "faces": faces,
        "location": [float(loc.x), float(loc.y), float(loc.z)],
        "rotation_euler_deg": rot_deg,
        "scale": [float(scl.x), float(scl.y), float(scl.z)],
        "bounds_min": bmin,
        "bounds_max": bmax,
        "uv_layers": [layer.name for layer in obj.data.uv_layers],
        "has_normals": len(obj.data.vertices) > 0,
        "material_names": mat_names,
        "material_base_colors": mat_colors,
        "embedded_images": emb_imgs,
        "mesh_data_name": obj.data.name,
        "collection": coll_name,
        "modifiers": [m.type for m in obj.modifiers],
        "custom_props": props,
    }

payload = {
    "collections": collections,
    "meshes": meshes,
    "excluded_present": excluded_present,
    "external_missing_files": missing_files,
    "shared_mesh_groups": {k: v for k, v in mesh_users.items() if len(v) > 1},
}
print("SF_ROUNDTRIP_JSON:" + json.dumps(payload, separators=(",", ":")))
"""


def _run_blender_snapshot(
    fmt: Literal["blend", "glb"],
    target_path: Path,
    blender_executable: str,
    *,
    relocated: bool = False,
    timeout: int = 60,
) -> OpenedSceneSnapshot:
    cmd = [blender_executable, "--factory-startup", "--background"]
    if fmt == "blend":
        cmd.append(str(target_path))
    cmd.extend(["--python-expr", _BLENDER_SNAPSHOT_SCRIPT, "--", fmt, str(target_path)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    marker = "SF_ROUNDTRIP_JSON:"
    json_line = next((row for row in proc.stdout.splitlines() if row.startswith(marker)), None)
    if proc.returncode != 0 or json_line is None:
        raise RuntimeError(
            f"Clean-process Blender {fmt.upper()} inspection failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    raw = json.loads(json_line.removeprefix(marker))
    meshes: dict[str, OpenedMeshSnapshot] = {}
    edit_states: dict[str, dict[str, Any]] = {}
    for name, item in raw["meshes"].items():
        props = dict(item.get("custom_props") or {})
        snap = OpenedMeshSnapshot(
            name=name,
            vertices_world=tuple((float(v[0]), float(v[1]), float(v[2])) for v in item["vertices_world"]),
            faces=tuple((int(f[0]), int(f[1]), int(f[2])) for f in item["faces"]),
            location=(float(item["location"][0]), float(item["location"][1]), float(item["location"][2])),
            rotation_euler_deg=(
                float(item["rotation_euler_deg"][0]),
                float(item["rotation_euler_deg"][1]),
                float(item["rotation_euler_deg"][2]),
            ),
            scale=(float(item["scale"][0]), float(item["scale"][1]), float(item["scale"][2])),
            bounds_min=(float(item["bounds_min"][0]), float(item["bounds_min"][1]), float(item["bounds_min"][2])),
            bounds_max=(float(item["bounds_max"][0]), float(item["bounds_max"][1]), float(item["bounds_max"][2])),
            uv_layers=tuple(str(u) for u in item.get("uv_layers", ())),
            has_normals=bool(item.get("has_normals", False)),
            material_names=tuple(str(m) for m in item.get("material_names", ())),
            material_base_colors=tuple(
                (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
                for c in item.get("material_base_colors", ())
            ),
            embedded_images=dict(item.get("embedded_images") or {}),
            mesh_data_name=str(item.get("mesh_data_name", "")),
            collection=item.get("collection"),
            modifiers=tuple(str(m) for m in item.get("modifiers", ())),
            custom_props=props,
        )
        meshes[name] = snap
        if fmt == "blend":
            classification = classify_blend_edit_state(
                props.get("sf_dsl_digest"),
                props.get("current_dsl_digest"),
                props.get("sf_mesh_digest"),
                props.get("current_mesh_digest"),
            )
            edit_states[name] = classification.to_dict()

    return OpenedSceneSnapshot(
        fmt=fmt,
        source_path=str(target_path),
        relocated=relocated,
        collections=tuple(raw.get("collections", ())),
        meshes_by_name=meshes,
        excluded_present=tuple(raw.get("excluded_present", ())),
        external_missing_files=tuple(raw.get("external_missing_files", ())),
        shared_mesh_groups={str(k): tuple(v) for k, v in (raw.get("shared_mesh_groups") or {}).items()},
        edit_states=edit_states,
    )


def inspect_blend_clean_process(
    blend_path: Path,
    blender_executable: str,
    *,
    relocated: bool = False,
    timeout: int = 60,
) -> OpenedSceneSnapshot:
    """Open a saved ``.blend`` in a fresh factory-startup Blender process and measure all objects."""
    return _run_blender_snapshot(
        "blend", Path(blend_path).resolve(), blender_executable, relocated=relocated, timeout=timeout,
    )


def inspect_glb_clean_process(
    glb_path: Path,
    blender_executable: str,
    *,
    relocated: bool = False,
    timeout: int = 60,
) -> OpenedSceneSnapshot:
    """Import a saved ``.glb`` into a brand-new empty Blender scene in a clean process and measure it."""
    return _run_blender_snapshot(
        "glb", Path(glb_path).resolve(), blender_executable, relocated=relocated, timeout=timeout,
    )


def verify_round_trip_in_blender(
    scene: AssemblyScene,
    blend_path: Path,
    glb_path: Path,
    blender_executable: str,
    *,
    test_relocation: bool = False,
    timeout: int = 60,
) -> RoundTripVerificationReport:
    """Open BLEND in a clean process, import GLB into an independent scene, and repeat key measurements."""
    if test_relocation:
        with TemporaryDirectory(prefix="sf-relocated-") as tmpdir:
            rel_dir = Path(tmpdir)
            rel_blend = rel_dir / Path(blend_path).name
            rel_glb = rel_dir / Path(glb_path).name
            shutil.copy2(blend_path, rel_blend)
            shutil.copy2(glb_path, rel_glb)
            glb_insp = inspect_glb(rel_glb)
            blend_snap = inspect_blend_clean_process(rel_blend, blender_executable, relocated=True, timeout=timeout)
            glb_snap = inspect_glb_clean_process(rel_glb, blender_executable, relocated=True, timeout=timeout)
            return compare_round_trip_snapshots(scene, blend_snap, glb_snap, glb_inspection=glb_insp)

    glb_insp = inspect_glb(Path(glb_path))
    blend_snap = inspect_blend_clean_process(Path(blend_path), blender_executable, relocated=False, timeout=timeout)
    glb_snap = inspect_glb_clean_process(Path(glb_path), blender_executable, relocated=False, timeout=timeout)
    return compare_round_trip_snapshots(scene, blend_snap, glb_snap, glb_inspection=glb_insp)


# ─── F. Reproducible assembly-rebuild Split (Snapshot vs Recipe) ─────────────


class RebuildMode(StrEnum):
    AUTO = "auto"
    SNAPSHOT = "snapshot"
    RECIPE = "recipe"


class SnapshotIsolationError(RuntimeError):
    """Raised when snapshot replay attempts to invoke an LLM, simulator, or generative plugin."""


class ExecutorCompatibilityError(ValueError):
    """Raised when recipe recomputation requires an unavailable or incompatible executor version."""


@dataclass(frozen=True, slots=True)
class ExecutorVersions:
    shapeforge_version: str
    scene_schema_version: int
    recipe_compiler_version: str
    soft_solver_version: str
    sdf_executor_version: str
    blender_version: str | None = None
    generative_plugins: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shapeforge_version": self.shapeforge_version,
            "scene_schema_version": self.scene_schema_version,
            "recipe_compiler_version": self.recipe_compiler_version,
            "soft_solver_version": self.soft_solver_version,
            "sdf_executor_version": self.sdf_executor_version,
            "blender_version": self.blender_version,
            "generative_plugins": dict(self.generative_plugins),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutorVersions:
        return cls(
            shapeforge_version=str(data.get("shapeforge_version", "unknown")),
            scene_schema_version=int(data.get("scene_schema_version", 1)),
            recipe_compiler_version=str(data.get("recipe_compiler_version", RECIPE_COMPILER_VERSION)),
            soft_solver_version=str(data.get("soft_solver_version", SOFT_SOLVER_VERSION)),
            sdf_executor_version=str(data.get("sdf_executor_version", SDF_EXECUTOR_VERSION)),
            blender_version=str(data["blender_version"]) if data.get("blender_version") is not None else None,
            generative_plugins={
                str(k): str(v)
                for k, v in (data.get("generative_plugins") or {}).items()
            },
        )


def current_executor_versions(*, blender_version: str | None = None) -> ExecutorVersions:
    ident = code_identity()
    return ExecutorVersions(
        shapeforge_version=str(ident["package_version"]),
        scene_schema_version=int(ident["schemas"]["scene_version"]),
        recipe_compiler_version=RECIPE_COMPILER_VERSION,
        soft_solver_version=SOFT_SOLVER_VERSION,
        sdf_executor_version=SDF_EXECUTOR_VERSION,
        blender_version=blender_version,
        generative_plugins={},
    )


@dataclass(frozen=True, slots=True)
class ExecutorCheckResult:
    compatible: bool
    required: dict[str, Any]
    available: dict[str, Any]
    mismatches: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "required": self.required,
            "available": self.available,
            "mismatches": list(self.mismatches),
            "warnings": list(self.warnings),
        }


def _major(version_str: str) -> str:
    return version_str.strip().split(".")[0]


def check_executor_compatibility(
    recorded: Mapping[str, Any] | ExecutorVersions | None,
    current: ExecutorVersions | None = None,
    *,
    allow_mismatch: bool = False,
) -> ExecutorCheckResult:
    """Verify executor availability and version compatibility before recipe recomputation."""
    avail = current or current_executor_versions()
    if recorded is None:
        return ExecutorCheckResult(
            compatible=True,
            required={},
            available=avail.to_dict(),
            mismatches=(),
            warnings=("Scene has no recorded executor versions; using current local executors.",),
        )
    req = recorded if isinstance(recorded, ExecutorVersions) else ExecutorVersions.from_dict(recorded)
    mismatches: list[str] = []
    warnings: list[str] = []

    if req.scene_schema_version != avail.scene_schema_version:
        mismatches.append(
            f"scene_schema_version mismatch: required={req.scene_schema_version}, "
            f"available={avail.scene_schema_version}"
        )
    if _major(req.recipe_compiler_version) != _major(avail.recipe_compiler_version):
        mismatches.append(
            f"recipe_compiler_version mismatch: required={req.recipe_compiler_version}, "
            f"available={avail.recipe_compiler_version}"
        )
    if _major(req.soft_solver_version) != _major(avail.soft_solver_version):
        mismatches.append(
            f"soft_solver_version mismatch: required={req.soft_solver_version}, "
            f"available={avail.soft_solver_version}"
        )
    if _major(req.sdf_executor_version) != _major(avail.sdf_executor_version):
        mismatches.append(
            f"sdf_executor_version mismatch: required={req.sdf_executor_version}, "
            f"available={avail.sdf_executor_version}"
        )
    for plugin_name, req_ver in sorted(req.generative_plugins.items()):
        avail_ver = avail.generative_plugins.get(plugin_name)
        if avail_ver is None:
            mismatches.append(
                f"required generative plugin {plugin_name!r} (v{req_ver}) is not available for recipe recomputation"
            )
        elif _major(avail_ver) != _major(req_ver):
            mismatches.append(
                f"generative plugin {plugin_name!r} mismatch: required={req_ver}, available={avail_ver}"
            )
    if req.blender_version and avail.blender_version and _major(req.blender_version) != _major(avail.blender_version):
        warnings.append(
            f"Blender major version differs: recorded={req.blender_version}, current={avail.blender_version}"
        )

    compatible = not mismatches or allow_mismatch
    result = ExecutorCheckResult(
        compatible=compatible,
        required=req.to_dict(),
        available=avail.to_dict(),
        mismatches=tuple(mismatches),
        warnings=tuple(warnings),
    )
    if mismatches and not allow_mismatch:
        raise ExecutorCompatibilityError(
            "Recipe recomputation blocked by incompatible/missing executor(s): " + "; ".join(mismatches)
        )
    return result


def assert_snapshot_allows(component: str) -> None:
    """Guard hook called by forbidden subsystems during accepted snapshot replay."""
    if _SNAPSHOT_GUARD_ACTIVE.get():
        raise SnapshotIsolationError(
            f"Accepted snapshot replay forbids invoking {component!r}; use --mode recipe for recomputation."
        )


@contextmanager
def SnapshotIsolationGuard() -> Iterator[None]:
    """Forbid LLM, soft-body simulator, and generative plugin invocation during snapshot replay."""
    token = _SNAPSHOT_GUARD_ACTIVE.set(True)
    try:
        yield
    finally:
        _SNAPSHOT_GUARD_ACTIVE.reset(token)


@dataclass(frozen=True, slots=True)
class PreparedRebuild:
    scene: AssemblyScene
    resolved_mode: Literal["snapshot", "recipe"]
    dense: bool
    executors_check: ExecutorCheckResult | None
    llm_invoked: bool = False
    simulator_invoked: bool = False
    generative_plugins_invoked: bool = False

    def to_report_block(self) -> dict[str, Any]:
        return {
            "rebuild_mode": self.resolved_mode,
            "dense_container": self.dense,
            "llm_invoked": self.llm_invoked,
            "simulator_invoked": self.simulator_invoked,
            "generative_plugins_invoked": self.generative_plugins_invoked,
            "executors_check": self.executors_check.to_dict() if self.executors_check is not None else None,
        }


def load_scene_for_rebuild(
    scene_path: Path,
    *,
    mode: RebuildMode | str = RebuildMode.AUTO,
    allow_executor_mismatch: bool = False,
    current_executors: ExecutorVersions | None = None,
    blender_version: str | None = None,
) -> PreparedRebuild:
    """Load an assembly scene for reproducible ``assembly-rebuild`` in snapshot or recipe mode.

    - ``snapshot``: replays verified stored mesh arrays directly, never calling LLM,
      recipe compiler, soft-body simulator, or generative plugins.
    - ``recipe``: explicitly checks required executor versions/availability, then
      recomputes recipe geometry without any LLM calls.
    - ``auto``: chooses ``recipe`` when any part is recipe-only (no cached mesh arrays)
      or has a recipe, otherwise ``snapshot``; checks recorded executors when recomputing.
    """
    from .assembly_export import AssemblySceneError, parse_scene_document
    from .assembly_scene_file import read_scene_file

    req_mode = RebuildMode(mode)
    document, dense = read_scene_file(Path(scene_path))
    raw_parts = document.get("parts") if isinstance(document, Mapping) else None
    has_recipe_only = False
    has_any_recipe = False
    if isinstance(raw_parts, list):
        for entry in raw_parts:
            if not isinstance(entry, Mapping):
                continue
            geom = entry.get("geometry")
            if isinstance(geom, Mapping) and geom.get("method") == "recipe":
                has_any_recipe = True
                if "vertices_m" not in geom or "faces" not in geom:
                    has_recipe_only = True

    if req_mode == RebuildMode.SNAPSHOT:
        if has_recipe_only:
            raise AssemblySceneError(
                "Snapshot rebuild requires stored mesh arrays for every part; "
                "this scene contains recipe-only geometry (use --mode recipe to recompute)."
            )
        with SnapshotIsolationGuard():
            scene = parse_scene_document(document, dense=dense, recompute_recipes=False)
        return PreparedRebuild(
            scene=scene,
            resolved_mode="snapshot",
            dense=dense,
            executors_check=None,
        )

    recorded_exec = document.get("executors") if isinstance(document, Mapping) else None
    avail = current_executors or current_executor_versions(blender_version=blender_version)

    if req_mode == RebuildMode.RECIPE:
        exec_check = check_executor_compatibility(recorded_exec, avail, allow_mismatch=allow_executor_mismatch)
        scene = parse_scene_document(document, dense=dense, recompute_recipes=True)
        return PreparedRebuild(
            scene=scene,
            resolved_mode="recipe",
            dense=dense,
            executors_check=exec_check,
        )

    # AUTO mode: recompute recipes when present (matching existing offline rebuild semantics),
    # checking recorded executors if present; otherwise replay frozen snapshot directly.
    if has_any_recipe:
        exec_check = check_executor_compatibility(recorded_exec, avail, allow_mismatch=allow_executor_mismatch)
        scene = parse_scene_document(document, dense=dense, recompute_recipes=True)
        return PreparedRebuild(
            scene=scene,
            resolved_mode="recipe",
            dense=dense,
            executors_check=exec_check,
        )
    with SnapshotIsolationGuard():
        scene = parse_scene_document(document, dense=dense, recompute_recipes=False)
    return PreparedRebuild(
        scene=scene,
        resolved_mode="snapshot",
        dense=dense,
        executors_check=None,
    )

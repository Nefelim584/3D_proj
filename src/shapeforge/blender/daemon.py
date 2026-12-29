"""Persistent Blender daemon with JSON-RPC over stdio for function calling."""

from __future__ import annotations

import json
import logging
import math
import os
import resource
import sys
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bmesh
import bpy
from mathutils import Euler, Vector

# Blender runs this file directly, so the package root is not on sys.path.
PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

# The daemon repeats the client's contract checks so a direct RPC cannot get a
# wider surface than the pipeline grants. Imported after the sys.path fix.
from shapeforge.assembly_limits import check_artifact_size  # noqa: E402
from shapeforge.blender.profile import (  # noqa: E402
    MAX_FRAME_BYTES,
    AssemblyProfile,
    ProfileError,
    frame_limit,
    validate_request,
)
from shapeforge.wire_json import decode_json_object  # noqa: E402

ASSEMBLY_ENV_WORKSPACE = "SHAPEFORGE_ASSEMBLY_WORKSPACE"
ASSEMBLY_ENV_STRICT = "SHAPEFORGE_ASSEMBLY_STRICT"

# Configure logging to stderr so it doesn't interfere with JSON-RPC on stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("shapeforge.blender.daemon")

# Armed by :func:`main` when the client launched a restricted assembly worker.
_assembly_profile: AssemblyProfile | None = None

# ─── JSON-RPC Protocol ──────────────────────────────────────────────────────


@dataclass
class JsonRpcRequest:
    jsonrpc: str = "2.0"
    id: str | int | None = None
    method: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JsonRpcRequest:
        return cls(
            jsonrpc=data.get("jsonrpc", "2.0"),
            id=data.get("id"),
            method=data.get("method", ""),
            params=data.get("params", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
            "method": self.method,
            "params": self.params,
        }


@dataclass
class JsonRpcResponse:
    jsonrpc: str = "2.0"
    id: str | int | None = None
    result: Any = None
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error is not None:
            d["error"] = self.error
        else:
            d["result"] = self.result
        return d


class JsonRpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        self.code = code
        self.message = message
        self.data = data
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        d = {"code": self.code, "message": self.message}
        if self.data is not None:
            d["data"] = self.data
        return d


# Standard JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# Application error codes
BLENDER_ERROR = -32000
INVALID_OBJECT = -32001
INVALID_PARAMETER = -32002
EXECUTION_FAILED = -32003


# ─── Method Registry ────────────────────────────────────────────────────────

MethodHandler = Callable[[dict[str, Any]], Any]

_method_registry: dict[str, MethodHandler] = {}


def register_method(name: str) -> Callable[[MethodHandler], MethodHandler]:
    def decorator(func: MethodHandler) -> MethodHandler:
        _method_registry[name] = func
        return func

    return decorator


def get_method(name: str) -> MethodHandler | None:
    return _method_registry.get(name)


# ─── Blender Operations ─────────────────────────────────────────────────────


def _get_object(name: str) -> bpy.types.Object | None:
    """Get object by name."""
    return bpy.data.objects.get(name)


def _ensure_object(name: str) -> bpy.types.Object:
    """Get object by name or raise error."""
    obj = bpy.data.objects.get(name)
    if obj is None:
        raise JsonRpcError(INVALID_OBJECT, f"Object not found: {name}")
    return obj


def _require_name(params: dict[str, Any], key: str = "name") -> str:
    """Return a required object name from RPC params."""
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise JsonRpcError(INVALID_PARAMETER, f"{key} is required")
    return value


def _apply_transform(obj: bpy.types.Object, transform: dict[str, Any] | None) -> None:
    """Apply transform to object."""
    if not transform:
        return
    if "location" in transform:
        obj.location = transform["location"]
    if "rotation" in transform:
        obj.rotation_euler = Euler([__import__("math").radians(a) for a in transform["rotation"]], "XYZ")
    if "scale" in transform:
        obj.scale = transform["scale"]


def _ensure_collection(path_str: str) -> bpy.types.Collection:
    """Create or retrieve a nested Blender collection hierarchy under the active scene."""
    parent = bpy.context.scene.collection
    current = parent
    for segment in (seg.strip() for seg in path_str.split("/") if seg.strip()):
        existing = bpy.data.collections.get(segment)
        if existing is None:
            existing = bpy.data.collections.new(segment)
        if existing.name not in current.children:
            current.children.link(existing)
        current = existing
    return current


def _link_exclusively(obj: bpy.types.Object, target: bpy.types.Collection) -> None:
    """Place ``obj`` solely in ``target`` collection so the Outliner stays organized by nodes."""
    for coll in list(obj.users_collection):
        coll.objects.unlink(obj)
    if obj.name not in target.objects:
        target.objects.link(obj)


def _attach_sf_metadata(obj: bpy.types.Object, meta: dict[str, Any]) -> None:
    """Attach F30 ShapeForge DSL provenance and edit-mode metadata as portable Blender custom properties."""
    for key, value in meta.items():
        if isinstance(value, (str, int, float, bool)):
            obj[key] = value
        elif value is not None:
            obj[key] = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _attach_editable_curves(
    obj: bpy.types.Object, curves: list[dict[str, Any]],
) -> None:
    """Create editable Blender CURVE helper objects in SF_Assembly/SF_Controls (excluded from GLB)."""
    controls_coll = _ensure_collection("SF_Assembly/SF_Controls")
    for spec in curves:
        c_name = str(spec["name"])
        if bpy.data.objects.get(c_name) is not None:
            continue
        curve_data = bpy.data.curves.new(name=f"{c_name}_data", type="CURVE")
        curve_data.dimensions = "3D"
        spline = curve_data.splines.new(type=str(spec.get("kind", "POLY")))
        pts = spec["points"]
        spline.points.add(len(pts) - 1)
        for idx, pt in enumerate(pts):
            spline.points[idx].co = (float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
        spline.use_cyclic_u = bool(spec.get("closed", False))
        curve_obj = bpy.data.objects.new(c_name, curve_data)
        curve_obj.location = obj.location.copy()
        curve_obj.rotation_euler = obj.rotation_euler.copy()
        curve_obj["sf_role"] = "control_curve"
        curve_obj["sf_exclude_glb"] = True
        curve_obj["sf_owner_object"] = obj.name
        controls_coll.objects.link(curve_obj)


def _attach_whitelisted_modifiers(obj: bpy.types.Object, modifiers: list[dict[str, Any]]) -> None:
    """Attach whitelisted editable Blender modifiers."""
    for spec in modifiers:
        m_type = str(spec["type"])
        m_name = str(spec["name"])
        m_params = spec.get("params") or {}
        mod = obj.modifiers.new(name=m_name, type=m_type)
        if m_type == "BEVEL":
            if "width" in m_params:
                mod.width = float(m_params["width"])
            if "segments" in m_params:
                mod.segments = int(m_params["segments"])
            if "profile" in m_params:
                mod.profile = float(m_params["profile"])
        elif m_type == "SOLIDIFY":
            if "thickness" in m_params:
                mod.thickness = float(m_params["thickness"])
            if "offset" in m_params:
                mod.offset = float(m_params["offset"])
        elif m_type == "MIRROR":
            axes = m_params.get("use_axis")
            if isinstance(axes, list) and len(axes) == 3:
                mod.use_axis = (bool(axes[0]), bool(axes[1]), bool(axes[2]))
        elif m_type == "EDGE_SPLIT":
            if "split_angle" in m_params:
                mod.split_angle = math.radians(float(m_params["split_angle"]))


def _create_material(spec: dict[str, Any]) -> bpy.types.Material:
    """Create material from spec."""
    name = spec.get("name", f"Material_{uuid.uuid4().hex[:8]}")
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Clear default nodes
    for node in list(nodes):
        nodes.remove(node)

    # Create principled BSDF
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)

    # Set properties
    if "base_color" in spec:
        bsdf.inputs["Base Color"].default_value = (*spec["base_color"], 1.0)
    if "roughness" in spec:
        bsdf.inputs["Roughness"].default_value = spec["roughness"]
    if "metallic" in spec:
        bsdf.inputs["Metallic"].default_value = spec["metallic"]
    if "emission_color" in spec:
        bsdf.inputs["Emission Color"].default_value = (*spec["emission_color"], 1.0)
    if "emission_strength" in spec:
        bsdf.inputs["Emission Strength"].default_value = spec["emission_strength"]

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (400, 0)
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    return mat


# ─── Registered Methods ─────────────────────────────────────────────────────


@register_method("add_primitive")
def add_primitive(params: dict[str, Any]) -> dict[str, Any]:
    """Add a primitive mesh object."""
    prim_type = params.get("type", "CUBE")
    name = params.get("name", f"{prim_type.lower()}_{uuid.uuid4().hex[:8]}")
    transform = params.get("transform")

    # Map primitive types to Blender operators
    prim_map = {
        "CUBE": ("mesh.primitive_cube_add", {}),
        "SPHERE": ("mesh.primitive_uv_sphere_add", {"segments": 32, "ring_count": 16}),
        "CYLINDER": ("mesh.primitive_cylinder_add", {"vertices": 32}),
        "CONE": ("mesh.primitive_cone_add", {"vertices": 32}),
        "TORUS": ("mesh.primitive_torus_add", {}),
        "PLANE": ("mesh.primitive_plane_add", {}),
        "ICOSPHERE": ("mesh.primitive_ico_sphere_add", {"subdivisions": 3}),
    }

    if prim_type not in prim_map:
        raise JsonRpcError(INVALID_PARAMETER, f"Unknown primitive type: {prim_type}")

    op_name, op_kwargs = prim_map[prim_type]
    op = getattr(bpy.ops.mesh, op_name.split(".")[-1])
    op(**op_kwargs)

    obj = bpy.context.active_object
    obj.name = name

    _apply_transform(obj, transform)

    # Place staging primitives (e.g. Ground) in SF_Assembly/SF_Stage when assembly collections exist.
    if name.lower() == "ground" and "SF_Assembly" in bpy.data.collections:
        _link_exclusively(obj, _ensure_collection("SF_Assembly/SF_Stage"))
        obj["sf_role"] = "stage"
        obj["sf_exclude_glb"] = True
    elif bpy.context.collection not in obj.users_collection:
        bpy.context.collection.objects.link(obj)

    return {"object_id": name, "type": prim_type}


@register_method("add_family")
def add_family(params: dict[str, Any]) -> dict[str, Any]:
    """Add a typed ShapeForge structure from registry parameters."""
    from shapeforge.blender.builder import Builder, remove_hierarchy
    from shapeforge.core import StructureError, create

    family = params.get("family") or params.get("type")
    name = params.get("name")
    family_params = params.get("params") or {}
    transform = params.get("transform")

    if not isinstance(family, str) or not family:
        raise JsonRpcError(INVALID_PARAMETER, "family is required")
    if not isinstance(family_params, dict):
        raise JsonRpcError(INVALID_PARAMETER, "params must be an object")

    spec = dict(family_params)
    spec["type"] = family
    if name:
        spec["name"] = name

    try:
        structure = create(spec)
        group = structure.build()
    except StructureError as exc:
        raise JsonRpcError(INVALID_PARAMETER, str(exc)) from exc
    except Exception as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"Failed to build family {family!r}: {exc}") from exc

    builder = Builder()
    try:
        root = builder.add(group)
        _apply_transform(root, transform)
    except Exception as exc:
        if "root" in locals():
            remove_hierarchy(root)
        raise JsonRpcError(INVALID_PARAMETER, f"Invalid family transform: {exc}") from exc

    mesh_count = sum(1 for obj in root.children_recursive if obj.type == "MESH")
    return {
        "object_id": root.name,
        "family": family,
        "mesh_count": mesh_count,
    }


@register_method("import_asset")
def import_asset(params: dict[str, Any]) -> dict[str, Any]:
    """Import a GLB/GLTF/OBJ/FBX/STL asset under a named root empty."""
    path_value = params.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise JsonRpcError(INVALID_PARAMETER, "path is required")
    path = Path(path_value)
    if not path.is_file():
        raise JsonRpcError(INVALID_PARAMETER, f"asset file not found: {path}")

    name = str(params.get("name") or path.stem)
    transform = params.get("transform")
    suffix = path.suffix.lower()
    before = set(bpy.data.objects)
    try:
        if suffix in {".glb", ".gltf"}:
            bpy.ops.import_scene.gltf(filepath=str(path))
        elif suffix == ".obj":
            bpy.ops.wm.obj_import(filepath=str(path))
        elif suffix == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(path))
        elif suffix == ".stl":
            importer = getattr(bpy.ops.wm, "stl_import", None)
            if importer is None:
                importer = getattr(bpy.ops.import_mesh, "stl", None)
            if importer is None:
                raise JsonRpcError(INVALID_PARAMETER, "STL import operator is unavailable")
            importer(filepath=str(path))
        else:
            raise JsonRpcError(INVALID_PARAMETER, f"Unsupported asset format: {suffix}")
    except JsonRpcError:
        raise
    except Exception as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"Failed to import {path.name}: {exc}") from exc

    imported = [obj for obj in bpy.data.objects if obj not in before]
    mesh_objects = [obj for obj in imported if obj.type == "MESH"]
    if not mesh_objects:
        raise JsonRpcError(EXECUTION_FAILED, f"Asset {path.name} contains no mesh objects")

    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    bpy.context.view_layer.update()
    imported_set = set(imported)
    parent_inverse = root.matrix_world.inverted()
    for obj in imported:
        if obj.parent is None or obj.parent not in imported_set:
            obj.parent = root
            obj.matrix_parent_inverse = parent_inverse
    _apply_transform(root, transform)
    bpy.context.view_layer.update()

    points = [
        obj.matrix_world @ Vector(corner)
        for obj in mesh_objects
        for corner in obj.bound_box
    ]
    bounds = {
        "min": [min(point[axis] for point in points) for axis in range(3)],
        "max": [max(point[axis] for point in points) for axis in range(3)],
    }
    return {
        "object_id": root.name,
        "name": name,
        "mesh_count": len(mesh_objects),
        "object_count": len(imported),
        "bounds": bounds,
    }


@register_method("add_custom_mesh")
def add_custom_mesh(params: dict[str, Any]) -> dict[str, Any]:
    """Add a custom mesh from vertices and faces."""
    from shapeforge.blender.builder import mesh_from_pydata

    name = params.get("name", f"custom_{uuid.uuid4().hex[:8]}")
    vertices = params.get("vertices", [])
    faces = params.get("faces", [])
    uvs = params.get("uvs")
    normals = params.get("normals")
    transform = params.get("transform")
    part_material_value = params.get("part_material")

    if not vertices or not faces:
        raise JsonRpcError(INVALID_PARAMETER, "vertices and faces are required")

    part_spec = None
    part_material = None
    node_types: list[str] = []
    if part_material_value is not None:
        from shapeforge.part_materials import parse_part_material

        try:
            part_spec = parse_part_material(part_material_value)
        except ValueError as exc:
            raise JsonRpcError(INVALID_PARAMETER, str(exc)) from exc

    part_id = params.get("part_id")
    share_mesh = bool(params.get("share_mesh", False))
    collection_path = params.get("collection")
    sf_metadata = params.get("sf_metadata") if isinstance(params.get("sf_metadata"), dict) else None
    mesh_digest = sf_metadata.get("sf_mesh_digest") if sf_metadata else None

    mesh_name = f"sf_mesh_{part_id}" if (share_mesh and part_id) else f"{name}_mesh"
    existing_mesh = bpy.data.meshes.get(mesh_name) if (share_mesh and part_id) else None
    reused_shared_mesh = (
        existing_mesh is not None
        and len(existing_mesh.vertices) == len(vertices)
        and len(existing_mesh.polygons) == len(faces)
        and (mesh_digest is None or existing_mesh.get("sf_mesh_digest") == mesh_digest)
    )

    if reused_shared_mesh and existing_mesh is not None:
        mesh = existing_mesh
        obj = bpy.data.objects.new(name, mesh)
        if collection_path:
            _link_exclusively(obj, _ensure_collection(str(collection_path)))
        else:
            bpy.context.collection.objects.link(obj)
        _apply_transform(obj, transform)
        if obj.data.materials:
            from shapeforge.blender.part_material import material_node_types

            part_material = obj.data.materials[0]
            if part_material is not None:
                node_types = material_node_types(part_material)
    else:
        mesh = mesh_from_pydata(mesh_name, vertices, faces)
        mesh.update()
        if mesh_digest is not None:
            mesh["sf_mesh_digest"] = str(mesh_digest)
        smooth_angle = params.get("smooth_angle")
        if smooth_angle is not None:
            angle = math.radians(smooth_angle)
            if hasattr(mesh, "set_sharp_from_angle"):
                mesh.shade_smooth()
                mesh.set_sharp_from_angle(angle=angle)
            elif hasattr(mesh, "use_auto_smooth"):
                for polygon in mesh.polygons:
                    polygon.use_smooth = True
                mesh.use_auto_smooth = True
                mesh.auto_smooth_angle = angle

        def _assign_uv_layer(layer_name: str, coords: list[Any]) -> Any:
            uv_layer = mesh.uv_layers.new(name=layer_name)
            if len(coords) == len(mesh.loops):
                for loop_idx, uv in enumerate(coords):
                    uv_layer.data[loop_idx].uv = (float(uv[0]), float(uv[1]))
            else:
                for face in mesh.polygons:
                    for loop_idx in face.loop_indices:
                        vert_idx = mesh.loops[loop_idx].vertex_index
                        if vert_idx < len(coords):
                            uv_layer.data[loop_idx].uv = (float(coords[vert_idx][0]), float(coords[vert_idx][1]))
            return uv_layer

        authored_uv_name = params.get("uv_layer") or "UVMap"
        if uvs:
            authored_layer = _assign_uv_layer(str(authored_uv_name), uvs)
            mesh.uv_layers.active = authored_layer

        bake_uvs = params.get("bake_uvs")
        if bake_uvs:
            from shapeforge.blender.part_material import BAKE_UV_LAYER_NAME

            _assign_uv_layer(BAKE_UV_LAYER_NAME, bake_uvs)

        if normals:
            mesh.normals_split_custom_set_from_vertices(normals)
            if hasattr(mesh, "use_auto_smooth"):
                mesh.use_auto_smooth = True

        obj = bpy.data.objects.new(name, mesh)
        if collection_path:
            _link_exclusively(obj, _ensure_collection(str(collection_path)))
        else:
            bpy.context.collection.objects.link(obj)

        if params.get("seams"):
            from shapeforge.blender.part_material import apply_seams

            apply_seams(obj, params["seams"])

        if params.get("profile_uvs"):
            from shapeforge.blender.part_material import bind_profile_coordinates

            bind_profile_coordinates(obj, params["profile_uvs"])

        mesh_attributes_value = params.get("mesh_attributes")
        mesh_attr_names: list[str] = []
        if isinstance(mesh_attributes_value, dict):
            for attr_name, attr_values in mesh_attributes_value.items():
                if len(attr_values) != len(mesh.vertices):
                    raise JsonRpcError(
                        INVALID_PARAMETER,
                        f"mesh_attributes[{attr_name!r}] length ({len(attr_values)}) != "
                        f"vertex count ({len(mesh.vertices)})",
                    )
                attr = mesh.attributes.new(str(attr_name), "FLOAT", "POINT")
                for item, val in zip(attr.data, attr_values, strict=True):
                    item.value = float(val)
                mesh_attr_names.append(str(attr_name))

        _apply_transform(obj, transform)

        material_graph_value = params.get("material_graph")
        region_materials_value = params.get("region_materials")
        texture_paths_value = params.get("texture_paths")

        if region_materials_value is not None:
            from shapeforge.blender.material_graph import assign_region_materials, create_graph_material
            from shapeforge.blender.part_material import material_node_types
            from shapeforge.material_graph import RegionAssignment

            try:
                mats_raw = region_materials_value.get("materials", {})
                assignments_raw = region_materials_value.get("assignments", [])
                face_labels = region_materials_value.get("face_labels")
                if face_labels is None:
                    groups = region_materials_value.get("surface_groups", [])
                    s_names = region_materials_value.get("surface_names", [])
                    face_labels = [s_names[idx] for idx in groups]
                compiled_mats = {
                    str(mid): create_graph_material(
                        spec, reuse_shared=True, texture_paths=texture_paths_value, mesh_attributes=mesh_attr_names,
                    )
                    for mid, spec in mats_raw.items()
                }
                default_mat = (
                    create_graph_material(
                        material_graph_value,
                        reuse_shared=True,
                        texture_paths=texture_paths_value,
                        mesh_attributes=mesh_attr_names,
                    )
                    if material_graph_value is not None
                    else None
                )
                assignments = [
                    RegionAssignment(region=item["region"], material_id=item["material_id"])
                    for item in assignments_raw
                ]
                assign_region_materials(obj, assignments, compiled_mats, face_labels, default_material=default_mat)
                if obj.data.materials:
                    part_material = obj.data.materials[0]
                    node_types = material_node_types(part_material)
            except Exception as exc:
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh, do_unlink=True)
                raise JsonRpcError(EXECUTION_FAILED, f"Failed to build region materials: {exc}") from exc
        elif material_graph_value is not None:
            from shapeforge.blender.material_graph import create_graph_material
            from shapeforge.blender.part_material import assign_part_material, material_node_types

            try:
                part_material = create_graph_material(
                    material_graph_value,
                    reuse_shared=True,
                    texture_paths=texture_paths_value,
                    mesh_attributes=mesh_attr_names,
                )
                assign_part_material(obj, part_material)
                node_types = material_node_types(part_material)
            except Exception as exc:
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh, do_unlink=True)
                raise JsonRpcError(EXECUTION_FAILED, f"Failed to build material graph: {exc}") from exc
        elif part_spec is not None:
            from shapeforge.blender.part_material import (
                assign_part_material,
                create_part_material,
                material_node_types,
            )

            try:
                part_material = create_part_material(part_spec)
            except Exception as exc:
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh, do_unlink=True)
                raise JsonRpcError(EXECUTION_FAILED, f"Failed to build part material: {exc}") from exc
            try:
                assign_part_material(obj, part_material)
                if part_spec.texture and ("instances" in params or "pattern_m" in params):
                    from shapeforge.blender.part_material import bind_pattern_coordinates

                    bind_pattern_coordinates(obj, part_material, params.get("pattern_m", vertices))
            except Exception as exc:
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh, do_unlink=True)
                bpy.data.materials.remove(part_material, do_unlink=True)
                raise JsonRpcError(EXECUTION_FAILED, f"Failed to assign part material: {exc}") from exc
            node_types = material_node_types(part_material)

    if sf_metadata is not None:
        _attach_sf_metadata(obj, sf_metadata)
    if params.get("curves"):
        _attach_editable_curves(obj, params["curves"])
    if params.get("modifiers"):
        _attach_whitelisted_modifiers(obj, params["modifiers"])
    if "instances" in params:
        from shapeforge.blender.array_nodes import attach

        attach(obj, params["instances"], params.get("array_tree"))
    result = {
        "object_id": obj.name,
        "mesh_name": mesh.name,
        "shared_mesh": reused_shared_mesh,
        "vertex_count": len(vertices),
        "face_count": len(faces),
    }
    if part_material is not None:
        result["material"] = part_material.name
        result["material_node_types"] = node_types
        if part_spec is not None:
            result["part_material"] = part_spec.to_dict()
    return result


@register_method("get_mesh")
def get_mesh(params: dict[str, Any]) -> dict[str, Any]:
    """Read vertices, faces, UVs, normals, materials, and transform from a mesh object."""
    name = params.get("name")
    if not name:
        raise JsonRpcError(INVALID_PARAMETER, "name is required")

    obj = bpy.data.objects.get(str(name))
    if obj is None:
        raise JsonRpcError(INVALID_PARAMETER, f"object not found: {name}")
    if obj.type != "MESH" or obj.data is None:
        raise JsonRpcError(INVALID_PARAMETER, f"object is not a mesh: {name}")
    mesh = obj.data

    world_space = bool(params.get("world_space", False))
    matrix = None
    if world_space:
        bpy.context.view_layer.update()
        matrix = obj.matrix_world

    vertices: list[list[float]] = []
    normals: list[list[float]] = []
    for vertex in mesh.vertices:
        co = matrix @ vertex.co if matrix is not None else vertex.co
        vertices.append([float(co.x), float(co.y), float(co.z)])
        normal = vertex.normal
        if matrix is not None:
            normal = matrix.to_3x3() @ normal
            normal.normalize()
        normals.append([float(normal.x), float(normal.y), float(normal.z)])

    faces = [[int(index) for index in polygon.vertices] for polygon in mesh.polygons]

    uv_by_vertex: list[list[float] | None] = [None] * len(mesh.vertices)
    if mesh.uv_layers:
        uv_layer = mesh.uv_layers.active or mesh.uv_layers[0]
        for polygon in mesh.polygons:
            for loop_index in polygon.loop_indices:
                vertex_index = mesh.loops[loop_index].vertex_index
                uv = uv_layer.data[loop_index].uv
                if uv_by_vertex[vertex_index] is None:
                    uv_by_vertex[vertex_index] = [float(uv.x), float(uv.y)]
    uvs = [uv if uv is not None else [0.0, 0.0] for uv in uv_by_vertex]

    location = obj.location
    rotation = obj.rotation_euler
    scale = obj.scale
    return {
        "object_id": obj.name,
        "mesh_name": mesh.name,
        "vertex_count": len(vertices),
        "face_count": len(faces),
        "vertices": vertices,
        "faces": faces,
        "uvs": uvs,
        "normals": normals,
        "materials": [material.name for material in mesh.materials if material is not None],
        "transform": {
            "location": [float(location.x), float(location.y), float(location.z)],
            "rotation": [float(rotation.x), float(rotation.y), float(rotation.z)],
            "scale": [float(scale.x), float(scale.y), float(scale.z)],
        },
        "world_space": world_space,
    }


@register_method("add_sdf_mesh")
def add_sdf_mesh(params: dict[str, Any]) -> dict[str, Any]:
    """Add a mesh generated from an SDF through the marching-cubes executor."""
    name = params.get("name", f"sdf_{uuid.uuid4().hex[:8]}")
    sdf_code = params.get("sdf_code")
    bounds = params.get("bounds", {"min": [-1, -1, -1], "max": [1, 1, 1]})
    resolution_param = params.get("resolution", 64)
    adaptive = bool(params.get("adaptive", True))
    dual_contouring = bool(params.get("dual_contouring", False))
    compute_normals = bool(params.get("compute_normals", True))
    transform = params.get("transform")

    if not sdf_code:
        raise JsonRpcError(INVALID_PARAMETER, "sdf_code is required")
    if not isinstance(bounds, dict) or "min" not in bounds or "max" not in bounds:
        raise JsonRpcError(INVALID_PARAMETER, "bounds must contain min and max")
    try:
        resolution = int(resolution_param)
    except (TypeError, ValueError) as exc:
        raise JsonRpcError(INVALID_PARAMETER, "resolution must be an integer") from exc
    if resolution < 1:
        raise JsonRpcError(INVALID_PARAMETER, "resolution must be >= 1")

    from shapeforge.sdf_safety import SDFSecurityError, compile_sdf_code

    try:
        sdf_func = compile_sdf_code(sdf_code)
    except SDFSecurityError as exc:
        raise JsonRpcError(INVALID_PARAMETER, f"Unsafe or invalid SDF: {exc}") from exc

    from shapeforge.marching_cubes import adaptive_marching_cubes

    bounds_min = cast(tuple[float, float, float], tuple(float(v) for v in bounds["min"]))
    bounds_max = cast(tuple[float, float, float], tuple(float(v) for v in bounds["max"]))
    if len(bounds_min) != 3 or len(bounds_max) != 3:
        raise JsonRpcError(INVALID_PARAMETER, "bounds min/max must contain three numbers")

    try:
        mesh_data = adaptive_marching_cubes(
            sdf_func,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            resolution=resolution,
            adaptive=adaptive,
            dual_contouring=dual_contouring,
            compute_normals=compute_normals,
        )
    except Exception as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"Marching cubes failed: {exc}") from exc

    if not mesh_data.faces:
        raise JsonRpcError(EXECUTION_FAILED, "Marching cubes produced an empty mesh")

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(mesh_data.vertices, [], mesh_data.faces)
    mesh.update()
    if mesh_data.normals:
        mesh.normals_split_custom_set_from_vertices(mesh_data.normals)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    _apply_transform(obj, transform)

    return {
        "object_id": name,
        "vertex_count": len(mesh_data.vertices),
        "face_count": len(mesh_data.faces),
    }



def _parse_gn_tree(params: dict[str, Any]):
    from shapeforge.gn import GNTreeSpec, GNValidationError

    node_tree_json = params.get("node_tree")
    if not node_tree_json:
        raise JsonRpcError(INVALID_PARAMETER, "node_tree is required")
    try:
        tree = GNTreeSpec.from_dict(node_tree_json)
    except GNValidationError as exc:
        raise JsonRpcError(INVALID_PARAMETER, f"Invalid Geometry Nodes tree: {exc}") from exc
    version = params.get("version", tree.version)
    try:
        tree.version = int(version)
    except (TypeError, ValueError) as exc:
        raise JsonRpcError(INVALID_PARAMETER, "version must be an integer") from exc
    if tree.version < 1:
        raise JsonRpcError(INVALID_PARAMETER, "version must be >= 1")
    return tree


@register_method("add_geometry_nodes")
def add_geometry_nodes(params: dict[str, Any]) -> dict[str, Any]:
    """Add an object with a validated Geometry Nodes modifier."""
    from shapeforge.blender.gn_compiler import GNCompilationError, build_geometry_nodes_tree

    name = params.get("name", f"gn_{uuid.uuid4().hex[:8]}")
    transform = params.get("transform")
    tree = _parse_gn_tree(params)

    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.active_object
    obj.name = name
    modifier = obj.modifiers.new(name="ShapeForgeGN", type="NODES")
    node_group = bpy.data.node_groups.new(name=f"{name}_GN_v{tree.version}", type="GeometryNodeTree")
    modifier.node_group = node_group
    try:
        build_geometry_nodes_tree(node_group, tree)
    except GNCompilationError as exc:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.node_groups.remove(node_group)
        raise JsonRpcError(EXECUTION_FAILED, str(exc)) from exc

    _apply_transform(obj, transform)
    obj["shapeforge_gn_version"] = tree.version
    return {
        "object_id": name,
        "node_group": node_group.name,
        "version": tree.version,
    }


@register_method("reload_geometry_nodes")
def reload_geometry_nodes(params: dict[str, Any]) -> dict[str, Any]:
    """Replace an object's node group with a new validated tree version."""
    from shapeforge.blender.gn_compiler import GNCompilationError, build_geometry_nodes_tree

    name = _require_name(params)
    tree = _parse_gn_tree(params)
    obj = _ensure_object(name)
    old_modifier = obj.modifiers.get("ShapeForgeGN")
    old_group = old_modifier.node_group if old_modifier is not None else None

    node_group = bpy.data.node_groups.new(name=f"{name}_GN_v{tree.version}", type="GeometryNodeTree")
    try:
        build_geometry_nodes_tree(node_group, tree)
    except GNCompilationError as exc:
        bpy.data.node_groups.remove(node_group)
        raise JsonRpcError(EXECUTION_FAILED, str(exc)) from exc

    if old_modifier is None:
        old_modifier = obj.modifiers.new(name="ShapeForgeGN", type="NODES")
    old_modifier.node_group = node_group
    obj["shapeforge_gn_version"] = tree.version
    if old_group is not None and old_group != node_group and old_group.users == 0:
        bpy.data.node_groups.remove(old_group)

    return {
        "object_id": name,
        "node_group": node_group.name,
        "version": tree.version,
    }


@register_method("add_code_mesh")
def add_code_mesh(params: dict[str, Any]) -> dict[str, Any]:
    """Execute safe Python code to generate mesh via bmesh."""
    name = params.get("name", f"code_{uuid.uuid4().hex[:8]}")
    python_code = params.get("python_code")
    transform = params.get("transform")

    if not python_code:
        raise JsonRpcError(INVALID_PARAMETER, "python_code is required")

    from shapeforge.code_sandbox import CodeValidationError, SafeCodeValidator

    try:
        SafeCodeValidator.validate(python_code)
    except CodeValidationError as exc:
        raise JsonRpcError(INVALID_PARAMETER, f"Unsafe code: {exc}") from exc

    import builtins

    safe_builtins = {
        builtin: getattr(builtins, builtin)
        for builtin in (
            "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
            "int", "len", "list", "map", "max", "min", "pow", "print", "range",
            "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        )
    }
    safe_globals: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "bpy": bpy,
        "bmesh": bmesh,
        "mathutils": __import__("mathutils"),
        "math": __import__("math"),
        "random": __import__("random"),
        "Vector": __import__("mathutils").Vector,
        "Matrix": __import__("mathutils").Matrix,
        "Euler": __import__("mathutils").Euler,
        "Color": __import__("mathutils").Color,
    }

    # Execute code - it should create a mesh and assign to variable 'mesh' or 'bm'.
    try:
        exec(python_code, safe_globals)
        mesh = safe_globals.get("mesh")
        mesh_bm = safe_globals.get("bm")
        if isinstance(mesh, bmesh.types.BMesh) or (
            mesh is None and isinstance(mesh_bm, bmesh.types.BMesh)
        ):
            source_bm = mesh if isinstance(mesh, bmesh.types.BMesh) else mesh_bm
            if not isinstance(source_bm, bmesh.types.BMesh):
                raise JsonRpcError(EXECUTION_FAILED, "SDF/BMesh source became invalid")
            mesh = bpy.data.meshes.new(name)
            source_bm.to_mesh(mesh)
            source_bm.free()
            mesh.update()
        if mesh is None:
            raise JsonRpcError(
                EXECUTION_FAILED,
                "Code must create a 'mesh' (bpy.types.Mesh) or 'bm' (bmesh.types.BMesh) variable",
            )
    except JsonRpcError:
        raise
    except Exception as e:
        raise JsonRpcError(EXECUTION_FAILED, f"Code execution failed: {e}") from e

    if len(mesh.vertices) > 200_000 or len(mesh.polygons) > 400_000:
        raise JsonRpcError(EXECUTION_FAILED, "Generated mesh exceeds the vertex/face limit")

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    _apply_transform(obj, transform)

    return {"object_id": name, "vertex_count": len(mesh.vertices), "face_count": len(mesh.polygons)}


@register_method("boolean")
def boolean_op(params: dict[str, Any]) -> dict[str, Any]:
    """Apply boolean operation between two objects."""
    target_name = _require_name(params, "target")
    tool_name = _require_name(params, "tool")
    operation = params.get("operation", "DIFFERENCE")  # UNION, DIFFERENCE, INTERSECT
    keep_tool = params.get("keep_tool", False)

    target = _ensure_object(target_name)
    tool = _ensure_object(tool_name)

    modifier = target.modifiers.new(name="Bool", type="BOOLEAN")
    modifier.operation = operation
    modifier.object = tool
    modifier.solver = "EXACT"

    # Apply modifier
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=modifier.name)

    if not keep_tool:
        bpy.data.objects.remove(tool, do_unlink=True)

    return {"object_id": target_name, "operation": operation}


@register_method("bevel")
def bevel_op(params: dict[str, Any]) -> dict[str, Any]:
    """Apply bevel modifier to object."""
    name = _require_name(params)
    radius = params.get("radius", 0.1)
    segments = params.get("segments", 4)
    profile = params.get("profile", 0.5)

    obj = _ensure_object(name)

    modifier = obj.modifiers.new(name="Bevel", type="BEVEL")
    modifier.width = radius
    modifier.segments = segments
    modifier.profile = profile
    modifier.affect = "EDGES"

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=modifier.name)

    return {"object_id": name}


@register_method("transform")
def transform_op(params: dict[str, Any]) -> dict[str, Any]:
    """Transform an object."""
    name = _require_name(params)
    obj = _ensure_object(name)

    _apply_transform(obj, params.get("transform"))

    return {
        "object_id": name,
        "location": list(obj.location),
        "rotation": list(obj.rotation_euler),
        "scale": list(obj.scale),
    }


@register_method("add_procedural_material")
def add_procedural_material(params: dict[str, Any]) -> dict[str, Any]:
    """Create a procedural wood/bark/stone/grass material and optionally assign it."""
    from shapeforge.blender.procedural_material import (
        assign_material,
        create_procedural_material,
        material_node_types,
    )
    from shapeforge.procedural_materials import ProceduralMaterialError, ProceduralMaterialSpec

    value = params.get("material")
    if value is None:
        raise JsonRpcError(INVALID_PARAMETER, "material is required")
    try:
        spec = ProceduralMaterialSpec.from_value(value)
    except ProceduralMaterialError as exc:
        raise JsonRpcError(INVALID_PARAMETER, str(exc)) from exc
    try:
        material = create_procedural_material(spec)
    except Exception as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"Failed to build material: {exc}") from exc

    object_name = params.get("object_name")
    assigned = False
    if object_name:
        obj = _ensure_object(str(object_name))
        try:
            assign_material(obj, material)
        except Exception as exc:
            bpy.data.materials.remove(material, do_unlink=True)
            raise JsonRpcError(INVALID_PARAMETER, str(exc)) from exc
        assigned = True

    node_types = material_node_types(material)
    return {
        "material": material.name,
        "kind": spec.kind,
        "version": spec.version,
        "node_count": len(node_types),
        "node_types": node_types,
        "assigned": assigned,
        "object_id": object_name,
    }


@register_method("set_material")
def set_material(params: dict[str, Any]) -> dict[str, Any]:
    """Set material on object."""
    name = _require_name(params)
    material_spec = params.get("material")

    obj = _ensure_object(name)

    if isinstance(material_spec, str):
        # Material name
        mat = bpy.data.materials.get(material_spec)
        if mat is None:
            raise JsonRpcError(INVALID_PARAMETER, f"Material not found: {material_spec}")
    elif isinstance(material_spec, dict):
        # Material spec dict
        mat = _create_material(material_spec)
    else:
        raise JsonRpcError(INVALID_PARAMETER, "material must be a name or an object")

    # Assign material
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)

    return {"object_id": name, "material": mat.name}


@register_method("set_camera")
def set_camera(params: dict[str, Any]) -> dict[str, Any]:
    """Set up camera."""
    cam_type = params.get("type", "PERSP")
    camera_params = params.get("params", {})

    # Remove existing cameras
    for obj in list(bpy.data.objects):
        if obj.type == "CAMERA":
            bpy.data.objects.remove(obj, do_unlink=True)

    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.name = "ShapeForgeCamera"
    cam.data.type = cam_type

    if "location" in camera_params:
        cam.location = camera_params["location"]
    if "rotation" in camera_params:
        cam.rotation_euler = Euler([__import__("math").radians(a) for a in camera_params["rotation"]], "XYZ")
    if "focal_length" in camera_params:
        cam.data.lens = camera_params["focal_length"]
    if "ortho_scale" in camera_params:
        cam.data.ortho_scale = camera_params["ortho_scale"]
    # Support close-up macro inspections (< 0.1 m) without clipping by Blender's 10 cm default near plane.
    cam.data.clip_start = float(camera_params.get("clip_start", 0.001))

    cam["sf_role"] = "stage"
    cam["sf_exclude_glb"] = True
    if "SF_Assembly" in bpy.data.collections:
        _link_exclusively(cam, _ensure_collection("SF_Assembly/SF_Stage"))
    bpy.context.scene.camera = cam

    return {"camera": cam.name}


def _aim_at_origin(obj: Any) -> None:
    """Rotate a light so its local -Z emission axis aims from its location toward the origin."""
    direction = Vector((0.0, 0.0, 0.0)) - Vector(obj.location)
    if direction.length > 1e-9:
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


@register_method("set_lighting")
def set_lighting(params: dict[str, Any]) -> dict[str, Any]:
    """Set up lighting rig."""
    rig = params.get("rig", "THREE_POINT")
    rig_params = params.get("params", {})

    # Remove existing lights
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    lights = []

    if rig == "THREE_POINT":
        # Key light: directional studio sun from front-left-above (~43° elevation),
        # casting a diagonal grounding shadow toward back-right.
        bpy.ops.object.light_add(type="SUN", location=(-4.0, -5.0, 6.0))
        key = bpy.context.active_object
        key.name = "KeyLight"
        key.data.energy = rig_params.get("key_energy", 5.0)
        key.data.angle = math.radians(5.0)
        _aim_at_origin(key)
        lights.append(key.name)

        # Fill light: soft broad area from front-right-above, aimed at the subject.
        bpy.ops.object.light_add(type="AREA", location=(5.0, -3.0, 4.0))
        fill = bpy.context.active_object
        fill.name = "FillLight"
        fill.data.energy = rig_params.get("fill_energy", 150.0)
        fill.data.size = 4.0
        _aim_at_origin(fill)
        lights.append(fill.name)

        # Rim light: back-left spot separating the silhouette from the backdrop.
        bpy.ops.object.light_add(type="SPOT", location=(-2.0, 6.0, 5.0))
        rim = bpy.context.active_object
        rim.name = "RimLight"
        rim.data.energy = rig_params.get("rim_energy", 250.0)
        rim.data.spot_size = math.radians(60.0)
        rim.data.spot_blend = 0.5
        for light_obj in (key, fill, rim):
            light_obj["sf_role"] = "stage"
            light_obj["sf_exclude_glb"] = True
            if "SF_Assembly" in bpy.data.collections:
                _link_exclusively(light_obj, _ensure_collection("SF_Assembly/SF_Stage"))
        _aim_at_origin(rim)
        lights.append(rim.name)

    elif rig == "GRAZING":
        surf_pt = Vector(rig_params.get("surface_point", (0.0, 0.0, 0.0)))
        surf_n = Vector(rig_params.get("surface_normal", (0.0, 0.0, 1.0)))
        if surf_n.length <= 1e-9:
            surf_n = Vector((0.0, 0.0, 1.0))
        surf_n.normalize()
        ref = Vector((1.0, 0.0, 0.0)) if abs(surf_n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        t1 = surf_n.cross(ref).normalized()
        t2 = surf_n.cross(t1).normalized()
        az = math.radians(float(rig_params.get("azimuth_deg", 0.0)))
        el = math.radians(float(rig_params.get("elevation_deg", 14.0)))
        tangent_dir = (t1 * math.cos(az) + t2 * math.sin(az)).normalized()
        light_dir = (tangent_dir * math.cos(el) + surf_n * math.sin(el)).normalized()
        key_loc = surf_pt + light_dir * 3.0

        bpy.ops.object.light_add(type="SUN", location=tuple(key_loc))
        key = bpy.context.active_object
        key.name = "GrazingKeyLight"
        key.data.energy = float(rig_params.get("key_energy", 6.0))
        key.data.angle = math.radians(1.5)
        aim_dir = surf_pt - key_loc
        if aim_dir.length > 1e-9:
            key.rotation_euler = aim_dir.to_track_quat("-Z", "Y").to_euler()
        lights.append(key.name)

        fill_energy = float(rig_params.get("fill_energy", 0.15))
        if fill_energy > 0.0:
            fill_loc = surf_pt + surf_n * 3.0
            bpy.ops.object.light_add(type="SUN", location=tuple(fill_loc))
            fill = bpy.context.active_object
            fill.name = "GrazingFillLight"
            fill.data.energy = fill_energy
            fill.data.angle = math.radians(30.0)
            f_dir = surf_pt - fill_loc
            if f_dir.length > 1e-9:
                fill.rotation_euler = f_dir.to_track_quat("-Z", "Y").to_euler()
            lights.append(fill.name)

    elif rig == "HDRI":
        hdri_path = rig_params.get("hdri_path")
        if hdri_path:
            # Setup world with HDRI
            world = bpy.data.worlds.new("World")
            bpy.context.scene.world = world
            world.use_nodes = True
            nodes = world.node_tree.nodes
            links = world.node_tree.links

            for node in list(nodes):
                nodes.remove(node)

            tex_coord = nodes.new("ShaderNodeTexCoord")
            tex_coord.location = (-600, 0)

            mapping = nodes.new("ShaderNodeMapping")
            mapping.location = (-400, 0)

            env_tex = nodes.new("ShaderNodeTexEnvironment")
            env_tex.location = (-200, 0)
            env_tex.image = bpy.data.images.load(hdri_path)

            background = nodes.new("ShaderNodeBackground")
            background.location = (0, 0)
            background.inputs["Strength"].default_value = rig_params.get("strength", 1.0)

            output = nodes.new("ShaderNodeOutputWorld")
            output.location = (200, 0)

            links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
            links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
            links.new(env_tex.outputs["Color"], background.inputs["Color"])
            links.new(background.outputs["Background"], output.inputs["Surface"])

        lights.append("HDRI_World")

    return {"lights": lights}


def _check_written_artifact(path: Path, label: str) -> None:
    """Reject a missing, empty, oversized or non-regular produced artifact."""
    try:
        check_artifact_size(path, label)
    except ValueError as exc:
        raise JsonRpcError(EXECUTION_FAILED, str(exc)) from None


_ENGINE_CANDIDATES = {
    "EEVEE": ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"),
    "BLENDER_EEVEE_NEXT": ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"),
    "BLENDER_EEVEE": ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"),
    "WORKBENCH": ("BLENDER_WORKBENCH",),
    "BLENDER_WORKBENCH": ("BLENDER_WORKBENCH",),
    "CYCLES": ("CYCLES",),
}


def _apply_render_engine(scene: Any, value: object) -> str:
    """Assign a bounded, validated render engine to the scene.

    ``enum_items`` is not a reliable capability probe in every Blender build,
    so the assignment itself decides: the first candidate the build accepts
    wins, and an unknown engine is rejected instead of being passed through.
    """
    text = str(value or "CYCLES").upper()
    candidates = _ENGINE_CANDIDATES.get(text, ())
    if not candidates:
        raise JsonRpcError(
            INVALID_PARAMETER,
            f"render engine {text!r} is not supported; choose CYCLES, EEVEE or WORKBENCH",
        )
    for candidate in candidates:
        try:
            scene.render.engine = candidate
        except TypeError:
            continue
        return candidate
    raise JsonRpcError(
        INVALID_PARAMETER,
        f"render engine {text!r} is not available in this Blender build",
    )


def _probe_cycles_metal_devices() -> list[dict[str, Any]]:
    """Inspect available Cycles Metal GPU devices without mutating active render state."""
    try:
        addon = bpy.context.preferences.addons.get("cycles")
        if addon is None:
            return []
        prefs = addon.preferences
        prev_type = getattr(prefs, "compute_device_type", "NONE")
        try:
            prefs.compute_device_type = "METAL"
            prefs.get_devices()
            devices = [
                {"name": str(d.name), "type": str(d.type), "use": bool(d.use)}
                for d in prefs.devices
                if str(d.type) == "METAL"
            ]
        finally:
            try:
                prefs.compute_device_type = prev_type
            except Exception:
                pass
        return devices
    except Exception:
        return []


def _probe_gpu_backend() -> dict[str, Any]:
    """Report Blender's active raster/EEVEE GPU backend (e.g. METAL on Apple Silicon)."""
    try:
        import gpu

        return {
            "backend": str(gpu.platform.backend_type_get()),
            "renderer": str(gpu.platform.renderer_get()),
            "vendor": str(gpu.platform.vendor_get()),
        }
    except Exception:
        return {"backend": "UNKNOWN", "renderer": None, "vendor": None}


def configure_cycles_device(scene: Any, requested: str = "CPU") -> dict[str, Any]:
    """Configure Cycles for CPU, METAL, or AUTO and report the exact active backend.

    ``AUTO`` stays on ``CPU`` unless ``SHAPEFORGE_CYCLES_METAL_READY=1`` is set,
    because cold Cycles Metal kernel compilation via ``MTLCompilerConnectionQueue``
    can stall for minutes on Apple Silicon without a pre-warmed binary archive.
    """
    mode = str(requested or "CPU").upper()
    if mode not in {"CPU", "METAL", "AUTO"}:
        raise JsonRpcError(INVALID_PARAMETER, f"Cycles device {mode!r} must be CPU, METAL or AUTO")
    t0 = time.perf_counter()
    info: dict[str, Any] = {
        "requested": mode,
        "actual": "CPU",
        "backend": "CPU",
        "metal_devices": [],
        "fallback_reason": None,
    }
    if mode == "CPU":
        scene.cycles.device = "CPU"
        info["setup_s"] = round(time.perf_counter() - t0, 6)
        return info
    if mode == "AUTO" and os.environ.get("SHAPEFORGE_CYCLES_METAL_READY", "").strip() not in {"1", "true", "yes"}:
        scene.cycles.device = "CPU"
        info["metal_devices"] = [d["name"] for d in _probe_cycles_metal_devices()]
        info["fallback_reason"] = (
            "AUTO keeps Cycles on CPU to avoid cold MTLCompilerConnectionQueue kernel-compile stalls; "
            "use EEVEE (Metal GPU) for fast renders or explicitly request device='METAL'"
        )
        info["setup_s"] = round(time.perf_counter() - t0, 6)
        return info
    try:
        addon = bpy.context.preferences.addons.get("cycles")
        if addon is None:
            raise RuntimeError("cycles addon preferences unavailable")
        prefs = addon.preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        metal_devs = [d for d in prefs.devices if str(d.type) == "METAL"]
        if not metal_devs:
            raise RuntimeError("no Metal GPU devices exposed by Cycles")
        for d in prefs.devices:
            d.use = str(d.type) == "METAL"
        scene.cycles.device = "GPU"
        info["actual"] = "GPU"
        info["backend"] = "METAL"
        info["metal_devices"] = [str(d.name) for d in metal_devs]
    except Exception as exc:
        scene.cycles.device = "CPU"
        info["actual"] = "CPU"
        info["backend"] = "CPU"
        info["fallback_reason"] = str(exc)
    info["setup_s"] = round(time.perf_counter() - t0, 6)
    return info


@register_method("render")
def render_op(params: dict[str, Any]) -> dict[str, Any]:
    """Render current scene."""
    output_path = params.get("output_path")
    settings = params.get("settings", {})

    if not output_path:
        raise JsonRpcError(INVALID_PARAMETER, "output_path is required")

    scene = bpy.context.scene

    # Configure render settings
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = output_path
    scene.render.resolution_x = settings.get("resolution_x", 1600)
    scene.render.resolution_y = settings.get("resolution_y", 1000)
    scene.render.resolution_percentage = 100

    engine = _apply_render_engine(scene, settings.get("engine", "CYCLES"))

    device_info: dict[str, Any] | None = None
    if engine == "CYCLES":
        device_info = configure_cycles_device(scene, str(settings.get("device", "CPU")))
        scene.cycles.samples = settings.get("samples", 256)
        scene.cycles.use_denoising = bool(settings.get("denoise", True))

    t_render = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    render_s = round(time.perf_counter() - t_render, 6)

    _check_written_artifact(Path(output_path), "render")
    result: dict[str, Any] = {
        "output_path": output_path,
        "success": True,
        "engine": engine,
        "render_seconds": render_s,
    }
    if device_info is not None:
        result["device_info"] = device_info
    else:
        result["device_info"] = {
            "requested": str(settings.get("device", "AUTO")).upper(),
            "actual": "GPU",
            **_probe_gpu_backend(),
        }
    return result


@register_method("export")
def export_op(params: dict[str, Any]) -> dict[str, Any]:
    """Export scene to file."""
    path = params.get("path")
    fmt = params.get("format", "GLB")

    if not path:
        raise JsonRpcError(INVALID_PARAMETER, "path is required")

    if fmt.upper() == "GLB":
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_lights=False, export_cameras=False)
        _check_written_artifact(Path(path), "GLB")
        return {
            "path": path,
            "format": fmt,
            "limitations": [
                "Blender cameras, lights, world/HDRI, color management and render settings are not exported.",
                "Clearcoat requires viewer support for KHR_materials_clearcoat.",
            ],
        }
    elif fmt.upper() == "GLTF":
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLTF_SEPARATE")
    elif fmt.upper() == "OBJ":
        bpy.ops.export_scene.obj(filepath=path)
    elif fmt.upper() == "FBX":
        bpy.ops.export_scene.fbx(filepath=path)
    elif fmt.upper() == "STL":
        bpy.ops.export_mesh.stl(filepath=path)
    elif fmt.upper() == "BLEND":
        for image in bpy.data.images:
            if image.source != "FILE" or not image.users or image.packed_file is not None:
                continue
            try:
                image.pack()
            except RuntimeError as exc:
                raise JsonRpcError(EXECUTION_FAILED, f"Could not pack image {image.filepath!r}: {exc}") from exc
            if image.packed_file is None:
                raise JsonRpcError(EXECUTION_FAILED, f"Could not pack image {image.filepath!r}")
        if _assembly_profile is not None:
            # A4 checks the canonical BLEND header without decompressing untrusted data.
            bpy.ops.wm.save_as_mainfile(filepath=path, compress=False)
        else:
            bpy.ops.wm.save_as_mainfile(filepath=path)
    else:
        raise JsonRpcError(INVALID_PARAMETER, f"Unsupported format: {fmt}")

    _check_written_artifact(Path(path), fmt.upper())
    return {"path": path, "format": fmt}


@register_method("export_part_materials_glb")
def export_part_materials_glb_op(params: dict[str, Any]) -> dict[str, Any]:
    """Bake part materials into a self-contained preview GLB."""
    from shapeforge.blender.part_material import export_part_materials_glb

    path_value = params.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise JsonRpcError(INVALID_PARAMETER, "path is required")
    path = Path(path_value)
    if not path.is_absolute():
        raise JsonRpcError(INVALID_PARAMETER, "path must be absolute")
    if not path.parent.is_dir():
        raise JsonRpcError(INVALID_PARAMETER, f"output directory does not exist: {path.parent}")

    objects_value = params.get("objects")
    if not isinstance(objects_value, list) or not objects_value:
        raise JsonRpcError(INVALID_PARAMETER, "objects must be a non-empty list of mesh names")
    if not all(isinstance(name, str) and name for name in objects_value):
        raise JsonRpcError(INVALID_PARAMETER, "objects must contain non-empty mesh names")
    if len(set(objects_value)) != len(objects_value):
        raise JsonRpcError(INVALID_PARAMETER, "objects must not contain duplicates")

    resolution = params.get("resolution", 512)
    if isinstance(resolution, bool) or not isinstance(resolution, int):
        raise JsonRpcError(INVALID_PARAMETER, "resolution must be an integer")
    part_resolutions = params.get("part_resolutions")
    device = str(params.get("device", "CPU")).upper()
    try:
        result = export_part_materials_glb(
            path, objects_value, resolution=resolution, part_resolutions=part_resolutions, device=device,
        )
    except ValueError as exc:
        raise JsonRpcError(INVALID_PARAMETER, str(exc)) from exc
    except Exception as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"Failed to export baked part materials: {exc}") from exc

    if not path.is_file() or path.stat().st_size == 0:
        raise JsonRpcError(EXECUTION_FAILED, "Blender reported success but did not write the GLB preview")
    return result


@register_method("bake_pbr_job")
def bake_pbr_job_op(params: dict[str, Any]) -> dict[str, Any]:
    """Execute one F25 PBR BakeJob (same-mesh or High->Low projection, ORM glTF, cache & audit)."""
    from shapeforge.bake import BakeCancelledError, BakeError
    from shapeforge.blender.bake import execute_bake_job

    job_spec = params.get("job")
    output_dir = params.get("output_dir")
    if not isinstance(job_spec, dict):
        raise JsonRpcError(INVALID_PARAMETER, "job must be an object")
    if not isinstance(output_dir, str) or not output_dir:
        raise JsonRpcError(INVALID_PARAMETER, "output_dir is required")
    try:
        return execute_bake_job(
            job_spec,
            output_dir=Path(output_dir),
            glb_path=Path(params["glb_path"]) if params.get("glb_path") else None,
            cache_dir=Path(params["cache_dir"]) if params.get("cache_dir") else None,
            validate_maps=bool(params.get("validate_maps", True)),
        )
    except (BakeError, ValueError) as exc:
        raise JsonRpcError(INVALID_PARAMETER, str(exc)) from exc
    except BakeCancelledError as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"Bake cancelled: {exc}") from exc
    except Exception as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"Bake job failed: {exc}") from exc


@register_method("render_review_bundle")
def render_review_bundle_op(params: dict[str, Any]) -> dict[str, Any]:
    """Execute one F26 multi-pass ReviewBundle render on the live Blender scene."""
    from shapeforge.blender.review_bundle import execute_review_bundle
    from shapeforge.review_bundle import ReviewBundleError

    req = params.get("request")
    output_dir = params.get("output_dir")
    if not isinstance(req, dict):
        raise JsonRpcError(INVALID_PARAMETER, "request must be an object")
    if not isinstance(output_dir, str) or not output_dir:
        raise JsonRpcError(INVALID_PARAMETER, "output_dir is required")
    try:
        return execute_review_bundle(req, output_dir=Path(output_dir))
    except (ReviewBundleError, ValueError) as exc:
        raise JsonRpcError(INVALID_PARAMETER, str(exc)) from exc
    except Exception as exc:
        raise JsonRpcError(EXECUTION_FAILED, f"ReviewBundle render failed: {exc}") from exc


def _current_worker_rss_bytes() -> int | None:
    try:
        raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return raw if sys.platform == "darwin" else raw * 1024
    except OSError:
        return None


@register_method("health_check")
def health_check(params: dict[str, Any]) -> dict[str, Any]:
    """Health check endpoint, including datablock counts, PID, RSS & Metal probe."""
    metal_devices = _probe_cycles_metal_devices()
    gpu_backend = _probe_gpu_backend()
    result: dict[str, Any] = {
        "status": "healthy",
        "pid": os.getpid(),
        "peak_rss_bytes": _current_worker_rss_bytes(),
        "blender_version": bpy.app.version_string,
        "objects_count": len(bpy.data.objects),
        "meshes_count": len(bpy.data.meshes),
        "materials_count": len(bpy.data.materials),
        "images_count": len(bpy.data.images),
        "textures_count": len(bpy.data.textures),
        "node_groups_count": len(bpy.data.node_groups),
        "gpu_backend": gpu_backend,
        "cycles_metal_available": bool(metal_devices),
        "cycles_metal_devices": [d["name"] for d in metal_devices],
    }
    if _assembly_profile is not None:
        result["profile"] = {
            "mode": "assembly",
            "root": str(_assembly_profile.root),
            "strict": _assembly_profile.strict,
            "scene_triangles": _assembly_profile.state.triangles,
            "confinement": os.environ.get("SHAPEFORGE_ASSEMBLY_CONFINEMENT", "unknown"),
        }
    return result


@register_method("clear_scene")
def clear_scene_op(params: dict[str, Any]) -> dict[str, Any]:
    """Clear all objects and purge orphaned meshes, materials, images, textures, node groups & collections."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # Remove all orphaned/transient datablocks including Blender images so repeated runs never leak VRAM/RAM.
    for attr in ("meshes", "curves", "materials", "textures", "node_groups", "cameras", "lights", "actions"):
        collection = getattr(bpy.data, attr, None)
        if collection is None:
            continue
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)

    # Purge transient images (baked textures, loaded HDRIs, temporary buffers) except built-in Render Result.
    for img in list(bpy.data.images):
        if img.name in {"Render Result", "Viewer Node"}:
            continue
        if img.users == 0 or img.name.startswith("__sf_"):
            bpy.data.images.remove(img, do_unlink=True)

    # Clean up extra worlds created by HDRI setups without removing the active scene world.
    active_world = bpy.context.scene.world
    for world in list(bpy.data.worlds):
        if world is not active_world and world.users == 0:
            bpy.data.worlds.remove(world)

    for coll in list(bpy.data.collections):
        if coll.name.startswith("SF_") and not coll.objects and not coll.children:
            bpy.data.collections.remove(coll)

    non_builtin_images = sum(1 for im in bpy.data.images if im.name not in {"Render Result", "Viewer Node"})
    return {
        "success": True,
        "cleared": True,
        "remaining": {
            "objects": len(bpy.data.objects),
            "meshes": len(bpy.data.meshes),
            "materials": len(bpy.data.materials),
            "images": non_builtin_images,
            "node_groups": len(bpy.data.node_groups),
        },
    }


# ─── Daemon Main Loop ───────────────────────────────────────────────────────


def _process_request(request: JsonRpcRequest) -> JsonRpcResponse:
    """Process a single JSON-RPC request.

    The request is validated before dispatch against the same versioned
    contract the client uses. In the assembly profile this is the second half
    of the boundary: a direct RPC that skipped the client is still rejected for
    a disallowed method, an argument outside the budget, or a path outside the
    attempt root.
    """
    method_name = request.method
    handler = get_method(method_name)

    if handler is None:
        return JsonRpcResponse(
            id=request.id,
            error=JsonRpcError(METHOD_NOT_FOUND, f"Method not found: {method_name}").to_dict(),
        )

    try:
        triangles = validate_request(
            method_name, request.params, assembly=_assembly_profile
        )
    except ProfileError as exc:
        return JsonRpcResponse(
            id=request.id,
            error=JsonRpcError(INVALID_PARAMS, str(exc)).to_dict(),
        )

    try:
        result = handler(request.params)
    except JsonRpcError as e:
        return JsonRpcResponse(id=request.id, error=e.to_dict())
    except Exception as e:
        logger.exception(f"Error in method {method_name}")
        return JsonRpcResponse(
            id=request.id,
            error=JsonRpcError(INTERNAL_ERROR, f"Internal error: {e}", data=traceback.format_exc()).to_dict(),
        )
    if _assembly_profile is not None:
        try:
            _assembly_profile.record(method_name, triangles)
        except Exception:  # pragma: no cover - accounting must not fail a call
            logger.exception("Could not update the assembly budget")
    return JsonRpcResponse(id=request.id, result=result)


def _read_stdin(max_bytes: int = MAX_FRAME_BYTES) -> str | None:
    """Read one bounded line from stdin.

    ``sys.stdin.readline`` would buffer an unbounded line before any check.
    Reading a bounded chunk first caps the memory a hostile or buggy peer can
    make the daemon allocate; an oversized frame is reported and discarded up
    to its newline so the stream stays aligned.
    """
    try:
        buffer = getattr(sys.stdin, "buffer", None)
        if buffer is None:  # a text-only stream (tests, wrappers)
            line = sys.stdin.readline()
            if not line:
                return None
            if len(line) > max_bytes:
                _write_stdout(JsonRpcResponse(
                    id=None,
                    error=JsonRpcError(
                        INVALID_REQUEST, f"Request exceeds {max_bytes} bytes"
                    ).to_dict(),
                ))
                return ""
            return line.strip()
        chunk: bytes = buffer.readline(max_bytes + 1)
        if not chunk:
            return None
        if len(chunk) > max_bytes and not chunk.endswith(b"\n"):
            logger.error("Discarding an oversized JSON-RPC frame (> %s bytes)", max_bytes)
            while True:
                rest = buffer.readline(max_bytes + 1)
                if not rest or rest.endswith(b"\n"):
                    break
            _write_stdout(JsonRpcResponse(
                id=None,
                error=JsonRpcError(INVALID_REQUEST, f"Request exceeds {max_bytes} bytes").to_dict(),
            ))
            return ""
        return chunk.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def _write_stdout(response: JsonRpcResponse) -> None:
    """Write response to stdout."""
    sys.stdout.write(json.dumps(response.to_dict()) + "\n")
    sys.stdout.flush()


def _arm_assembly_profile() -> AssemblyProfile | None:
    """Arm the restricted profile when the worker was launched for an attempt."""
    value = os.environ.get(ASSEMBLY_ENV_WORKSPACE)
    if not value:
        return None
    root = Path(value)
    if not root.is_absolute() or not root.is_dir():
        raise SystemExit(f"assembly workspace is not an absolute existing directory: {root}")
    strict = os.environ.get(ASSEMBLY_ENV_STRICT, "").strip().lower() in {"1", "true", "yes", "on"}
    profile = AssemblyProfile(root=root.resolve(), strict=strict)
    logger.info("Assembly profile armed; writable root: %s (strict=%s)", profile.root, strict)
    return profile


WORKER_LIMIT_ENV = {
    "RLIMIT_CPU": "SHAPEFORGE_WORKER_CPU_SECONDS",
    "RLIMIT_FSIZE": "SHAPEFORGE_WORKER_FILE_BYTES",
    "RLIMIT_AS": "SHAPEFORGE_WORKER_ADDRESS_BYTES",
    "RLIMIT_CORE": "SHAPEFORGE_WORKER_CORE_BYTES",
}
DEFAULT_WORKER_LIMITS = {"RLIMIT_CPU": 900, "RLIMIT_FSIZE": 512 * 1024 * 1024}


def _apply_worker_limits(*, assembly: bool) -> None:
    """Apply POSIX resource limits inside the worker before the request loop.

    The client passes the caps as environment values (a ``preexec_fn`` is
    unsafe in a threaded host). A worker launched directly with only
    ``SHAPEFORGE_ASSEMBLY_WORKSPACE`` gets the assembly defaults here. Limits
    only ever lower the inherited values, so a stricter launcher keeps its
    bound; a default (non-assembly) daemon only disables core dumps.
    """
    targets: dict[str, int] = {"RLIMIT_CORE": 0}
    if assembly:
        targets.update(DEFAULT_WORKER_LIMITS)
    for name, env_name in WORKER_LIMIT_ENV.items():
        raw = os.environ.get(env_name)
        if raw is not None:
            try:
                targets[name] = int(raw)
            except ValueError:
                logger.warning("Ignoring non-integer %s=%r", env_name, raw)
    for name, value in targets.items():
        resource_id = getattr(resource, name, None)
        if resource_id is None or value < 0:
            continue
        try:
            soft, hard = resource.getrlimit(resource_id)
            target = value if hard == resource.RLIM_INFINITY else min(value, hard)
            if soft == resource.RLIM_INFINITY or soft > target:
                resource.setrlimit(resource_id, (target, hard))
        except (ValueError, OSError):
            logger.warning("Could not set %s=%s in the Blender worker", name, value)


def main() -> int:
    """Main daemon entry point."""
    global _assembly_profile
    logger.info("ShapeForge Blender Daemon starting...")
    logger.info(f"Registered methods: {list(_method_registry.keys())}")
    _assembly_profile = _arm_assembly_profile()
    _apply_worker_limits(assembly=_assembly_profile is not None)

    ready: dict[str, Any] = {"status": "ready", "methods": list(_method_registry.keys())}
    if _assembly_profile is not None:
        ready["profile"] = {
            "mode": "assembly",
            "root": str(_assembly_profile.root),
            "strict": _assembly_profile.strict,
        }
    # Signal ready
    _write_stdout(JsonRpcResponse(id=0, result=ready))

    frame_cap = frame_limit(_assembly_profile is not None)
    while True:
        line = _read_stdin(frame_cap)
        if line is None:
            logger.info("EOF received, shutting down")
            break

        if not line:
            continue

        try:
            request_data = decode_json_object(line, max_bytes=frame_cap)
            request = JsonRpcRequest.from_dict(request_data)
        except ValueError as e:
            logger.error("Parse error: %s", e)
            _write_stdout(JsonRpcResponse(
                id=None,
                error=JsonRpcError(PARSE_ERROR, "Parse error").to_dict(),
            ))
            continue
        except Exception as e:
            logger.error(f"Invalid request: {e}")
            _write_stdout(JsonRpcResponse(
                id=None,
                error=JsonRpcError(INVALID_REQUEST, "Invalid request").to_dict(),
            ))
            continue

        response = _process_request(request)
        _write_stdout(response)

    return 0


if __name__ == "__main__":
    sys.exit(main())
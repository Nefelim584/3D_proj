"""Versioned limits and the assembly RPC profile shared by client and daemon.

This module must stay importable inside Blender's bundled Python: it uses only
the standard library plus :mod:`shapeforge.assembly_limits`, and never imports
``bpy``. Both sides of the RPC boundary use the same validators, so the
assembly profile does not depend on the CLI being the caller: a direct request
to a worker started with ``SHAPEFORGE_ASSEMBLY_WORKSPACE`` is rejected and
confined exactly like a CLI request.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..assembly_limits import (
    ASSEMBLY_RENDER_ENGINES,
    MAX_ASSEMBLY_COORDINATE_M,
    MAX_ASSEMBLY_TRIANGLES,
    check_lighting_budget,
    check_render_budget,
)

# A single newline-delimited JSON-RPC frame. The cap keeps a malformed or
# hostile peer from making the daemon read an unbounded line into memory before
# it can reject it. The default contract must fit the largest mesh the
# non-assembly pipeline may send; the assembly profile gets a much tighter cap
# because its meshes are bounded by the assembly triangle budget.
MAX_FRAME_BYTES = 64 * 1024 * 1024
MAX_ASSEMBLY_FRAME_BYTES = 4 * 1024 * 1024
# Responses may carry a whole mass readback, so they get a separate finite cap
# used by the client's stream reader.
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def frame_limit(assembly: bool) -> int:
    """The maximum request frame for the active contract."""
    return MAX_ASSEMBLY_FRAME_BYTES if assembly else MAX_FRAME_BYTES


MAX_PATH_CHARS = 4096
MAX_NAME_CHARS = 1024
MAX_ASSEMBLY_NAME_CHARS = 64
MAX_OBJECTS = 512
MAX_PYTHON_CHARS = 400_000
MAX_SDF_CHARS = 200_000
_MAX_UV = 1_000_000.0
_MAX_SCALE = 1_000_000.0
_MAX_ROTATION_DEGREES = 1_000_000.0
_MAX_CODE_MESH_VERTICES = 200_000
_MAX_CODE_MESH_FACES = 400_000

_ASSEMBLY_NAME = r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$"

ASSEMBLY_METHODS = frozenset({
    "clear_scene",
    "add_custom_mesh",
    "add_primitive",
    "set_camera",
    "set_lighting",
    "render",
    "export",
    "export_part_materials_glb",
    "bake_pbr_job",
    "render_review_bundle",
    "health_check",
})
ASSEMBLY_PRIMITIVES = frozenset({"PLANE"})
ASSEMBLY_CAMERA_TYPES = frozenset({"PERSP"})
ASSEMBLY_EXPORT_FORMATS = frozenset({"BLEND", "GLB"})
# The pipeline names engines EEVEE/WORKBENCH; Blender's enum uses BLENDER_*.
DEFAULT_RENDER_ENGINES = ASSEMBLY_RENDER_ENGINES | {"EEVEE", "WORKBENCH"}

DEFAULT_PRIMITIVES = frozenset({"CUBE", "SPHERE", "CYLINDER", "CONE", "TORUS", "PLANE", "ICOSPHERE"})
DEFAULT_CAMERA_TYPES = frozenset({"PERSP", "ORTHO", "PANO"})
DEFAULT_EXPORT_FORMATS = frozenset({"BLEND", "GLB", "GLTF", "OBJ", "FBX", "STL"})
BOOLEAN_OPERATIONS = frozenset({"UNION", "DIFFERENCE", "INTERSECT"})

_MESH_LIMITS = (MAX_ASSEMBLY_TRIANGLES, MAX_ASSEMBLY_TRIANGLES)
_DEFAULT_MESH_LIMITS = (_MAX_CODE_MESH_VERTICES, _MAX_CODE_MESH_FACES)

# Unknown-field rejection belongs to the strict assembly contract only; the
# default contract validates known fields and leaves extras to the handler.
_STRICT_KEYS: ContextVar[bool] = ContextVar("shapeforge_profile_strict", default=False)

_TRANSFORM_KEYS = frozenset({"location", "rotation", "scale"})
_CAMERA_PARAM_KEYS = frozenset({"location", "rotation", "focal_length", "ortho_scale", "clip_start"})
_RENDER_SETTING_KEYS = frozenset({"engine", "resolution_x", "resolution_y", "samples", "denoise", "device"})
_CYCLES_DEVICES = frozenset({"CPU", "METAL", "AUTO"})


class ProfileError(ValueError):
    """A request violates the versioned RPC contract or a server-side limit."""


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProfileError(f"{label} must be an object")
    return value


def _keys(data: dict[str, Any], label: str, allowed: Iterable[str]) -> None:
    """Reject unknown fields inside the strict assembly contract.

    In the assembly profile an unexpected field is either a mistake or an
    attempt to smuggle state into a handler that does not document it. The
    default (non-assembly) contract validates the fields it knows and leaves
    extras to the handler, so existing callers keep working.
    """
    if not _STRICT_KEYS.get():
        return
    unexpected = set(data) - set(allowed)
    if unexpected:
        raise ProfileError(f"{label} has unsupported field(s): {', '.join(sorted(unexpected))}")


def _text(value: object, label: str, *, max_chars: int) -> str:
    if not isinstance(value, str) or not value:
        raise ProfileError(f"{label} must be a non-empty string")
    if "\x00" in value:
        raise ProfileError(f"{label} must not contain NUL bytes")
    if len(value) > max_chars:
        raise ProfileError(f"{label} exceeds {max_chars} characters")
    return value


def _name(value: object, label: str, *, assembly: bool) -> str:
    if assembly:
        name = _text(value, label, max_chars=MAX_ASSEMBLY_NAME_CHARS)
        import re

        if re.fullmatch(_ASSEMBLY_NAME, name) is None:
            raise ProfileError(
                f"{label} must start with a letter and contain only letters, digits, '_', '-' or '.'"
            )
        return name
    name = _text(value, label, max_chars=MAX_NAME_CHARS)
    if any(ord(char) < 0x20 for char in name):
        raise ProfileError(f"{label} must not contain control characters")
    return name


def _number(
    value: object,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProfileError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ProfileError(f"{label} must be finite")
    if minimum is not None and number < minimum:
        raise ProfileError(f"{label} must be at least {minimum:g}")
    if maximum is not None and number > maximum:
        raise ProfileError(f"{label} must be at most {maximum:g}")
    return number


def _integer(
    value: object,
    label: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if type(value) is not int:
        raise ProfileError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise ProfileError(f"{label} must be between {minimum} and {maximum}")
    return value


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ProfileError(f"{label} must be true or false")
    return value


def _vec3(value: object, label: str, *, limit: float = MAX_ASSEMBLY_COORDINATE_M) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ProfileError(f"{label} must be a list of three numbers")
    return (
        _number(value[0], f"{label}[0]", minimum=-limit, maximum=limit),
        _number(value[1], f"{label}[1]", minimum=-limit, maximum=limit),
        _number(value[2], f"{label}[2]", minimum=-limit, maximum=limit),
    )


def _vec2(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ProfileError(f"{label} must be a list of two numbers")
    return (
        _number(value[0], f"{label}[0]", minimum=-_MAX_UV, maximum=_MAX_UV),
        _number(value[1], f"{label}[1]", minimum=-_MAX_UV, maximum=_MAX_UV),
    )


def _transform(value: object, label: str = "transform") -> None:
    if value is None and not _STRICT_KEYS.get():
        return  # default-mode callers omit a transform by passing None
    transform = _object(value, label)
    _keys(transform, label, _TRANSFORM_KEYS)
    if "location" in transform:
        _vec3(transform["location"], f"{label}.location")
    if "rotation" in transform:
        rotation = transform["rotation"]
        if not isinstance(rotation, (list, tuple)) or len(rotation) != 3:
            raise ProfileError(f"{label}.rotation must be a list of three numbers")
        for axis, component in enumerate(rotation):
            _number(
                component,
                f"{label}.rotation[{axis}]",
                minimum=-_MAX_ROTATION_DEGREES,
                maximum=_MAX_ROTATION_DEGREES,
            )
    if "scale" in transform:
        scale = transform["scale"]
        if not isinstance(scale, (list, tuple)) or len(scale) != 3:
            raise ProfileError(f"{label}.scale must be a list of three numbers")
        for axis, component in enumerate(scale):
            _number(component, f"{label}.scale[{axis}]", minimum=-_MAX_SCALE, maximum=_MAX_SCALE)


def confined_path(value: object, label: str, root: Path | None) -> Path:
    """Resolve an output path; in the assembly profile it must stay under ``root``.

    Default mode keeps the handler's own rules (``export`` accepts relative
    paths). The assembly profile requires an absolute path already inside the
    attempt root, so neither ``..`` nor a symlinked parent can redirect an
    artifact outside the private directory.
    """
    text = _text(value, label, max_chars=MAX_PATH_CHARS)
    path = Path(text)
    if not path.is_absolute():
        if root is None:
            return path
        raise ProfileError(f"{label} must be an absolute path")
    resolved = path.resolve()
    if root is not None:
        if not resolved.is_relative_to(root):
            raise ProfileError(f"{label} must stay inside the assembly workspace {root}")
        if not resolved.parent.is_dir():
            raise ProfileError(f"{label} parent directory does not exist: {resolved.parent}")
        if not resolved.parent.resolve().is_relative_to(root):
            raise ProfileError(f"{label} parent directory escapes the assembly workspace {root}")
    return resolved


def _mesh_triangles(params: dict[str, Any], *, assembly: bool, state_triangles: int) -> int:
    max_vertices, max_faces = _MESH_LIMITS if assembly else _DEFAULT_MESH_LIMITS
    label = "add_custom_mesh"
    _keys(
        params,
        label,
        {"name", "vertices", "faces", "uvs", "uv_layer", "bake_uvs", "profile_uvs", "seams",
         "normals", "transform", "smooth_angle", "part_material", "material_graph", "region_materials",
         "texture_paths", "mesh_attributes", "instances", "pattern_m", "array_tree",
         "part_id", "collection", "share_mesh", "sf_metadata", "curves", "modifiers"},
    )
    if "name" in params:
        _name(params["name"], "name", assembly=assembly)
    if "part_id" in params:
        _name(params["part_id"], "part_id", assembly=assembly)
    if "share_mesh" in params:
        _boolean(params["share_mesh"], "share_mesh")
    if "collection" in params:
        coll = _text(params["collection"], "collection", max_chars=128)
        segments = coll.split("/")
        if not 1 <= len(segments) <= 4:
            raise ProfileError("collection path must have 1 to 4 segments")
        for seg_idx, seg in enumerate(segments):
            _name(seg, f"collection[{seg_idx}]", assembly=assembly)
    if "sf_metadata" in params:
        meta = _object(params["sf_metadata"], "sf_metadata")
        _allowed_meta = {
            "sf_role", "sf_part_id", "sf_instance_id", "sf_node_collection",
            "sf_local_origin_m", "sf_edit_mode", "sf_dsl_version", "sf_dsl_json",
            "sf_dsl_digest", "sf_mesh_digest", "sf_operation_modes",
            "sf_builder_versions", "sf_exclude_glb",
        }
        _keys(meta, "sf_metadata", _allowed_meta)
        if "sf_dsl_json" in meta:
            _text(meta["sf_dsl_json"], "sf_metadata.sf_dsl_json", max_chars=200_000)
        if "sf_exclude_glb" in meta:
            _boolean(meta["sf_exclude_glb"], "sf_metadata.sf_exclude_glb")
    if "curves" in params:
        curves = params["curves"]
        if not isinstance(curves, list) or len(curves) > 16:
            raise ProfileError("curves must be a list of at most 16 entries")
        for c_idx, curve in enumerate(curves):
            c_obj = _object(curve, f"curves[{c_idx}]")
            _keys(c_obj, f"curves[{c_idx}]", {"name", "kind", "points", "closed"})
            _name(c_obj.get("name"), f"curves[{c_idx}].name", assembly=assembly)
            kind = c_obj.get("kind", "POLY")
            if kind not in ("POLY", "NURBS"):
                raise ProfileError(f"curves[{c_idx}].kind must be POLY or NURBS")
            pts = c_obj.get("points")
            if not isinstance(pts, list) or not 2 <= len(pts) <= 1024:
                raise ProfileError(f"curves[{c_idx}].points must have 2 to 1024 points")
            for p_idx, pt in enumerate(pts):
                _vec3(pt, f"curves[{c_idx}].points[{p_idx}]")
            if "closed" in c_obj:
                _boolean(c_obj["closed"], f"curves[{c_idx}].closed")
    if "modifiers" in params:
        mods = params["modifiers"]
        if not isinstance(mods, list) or len(mods) > 16:
            raise ProfileError("modifiers must be a list of at most 16 entries")
        _allowed_mod_types = {"BEVEL", "SOLIDIFY", "MIRROR", "WEIGHTED_NORMAL", "EDGE_SPLIT"}
        for m_idx, mod in enumerate(mods):
            m_obj = _object(mod, f"modifiers[{m_idx}]")
            _keys(m_obj, f"modifiers[{m_idx}]", {"name", "type", "params"})
            _name(m_obj.get("name"), f"modifiers[{m_idx}].name", assembly=assembly)
            m_type = m_obj.get("type")
            if not isinstance(m_type, str) or m_type not in _allowed_mod_types:
                raise ProfileError(
                    f"modifiers[{m_idx}].type must be one of {', '.join(sorted(_allowed_mod_types))}"
                )
            if "params" in m_obj:
                _object(m_obj["params"], f"modifiers[{m_idx}].params")
    vertices = params.get("vertices")
    if not isinstance(vertices, list) or not vertices:
        raise ProfileError("vertices must be a non-empty list")
    if len(vertices) > max_vertices:
        raise ProfileError(f"vertices exceeds the {max_vertices}-vertex limit")
    for index, vertex in enumerate(vertices):
        _vec3(vertex, f"vertices[{index}]")
    faces = params.get("faces")
    if not isinstance(faces, list) or not faces:
        raise ProfileError("faces must be a non-empty list")
    if len(faces) > max_faces:
        raise ProfileError(f"faces exceeds the {max_faces}-face limit")
    triangles = 0
    for index, face in enumerate(faces):
        if not isinstance(face, list) or not 3 <= len(face) <= 64:
            raise ProfileError(f"faces[{index}] must be a list of 3 to 64 vertex indices")
        for corner, vertex_index in enumerate(face):
            if type(vertex_index) is not int or not 0 <= vertex_index < len(vertices):
                raise ProfileError(f"faces[{index}][{corner}] must index a declared vertex")
        triangles += len(face) - 2
    if "instances" in params:
        placements = params["instances"]
        if not isinstance(placements, list) or not 1 <= len(placements) <= 10_000:
            raise ProfileError("instances must contain 1 to 10000 placements")
        triangles *= len(placements)
        for i, placement in enumerate(placements):
            if not isinstance(placement, list) or len(placement) != 2:
                raise ProfileError(f"instances[{i}] must be a matrix and translation")
            matrix, offset = placement
            _vec3(offset, f"instances[{i}].translation")
            if not isinstance(matrix, list) or len(matrix) != 3:
                raise ProfileError(f"instances[{i}] needs a 3x3 matrix")
            rows = [_vec3(row, f"instances[{i}].row", limit=1.000001) for row in matrix]
            for j, a in enumerate(rows):
                for k in range(j+1):
                    if abs(sum(x*y for x, y in zip(a, rows[k])) - int(j == k)) > 1e-6:
                        raise ProfileError(f"instances[{i}] must be orthogonal")
    if triangles > max_faces:
        raise ProfileError(f"mesh tessellates to {triangles} triangles; limit is {max_faces}")
    if assembly and state_triangles + triangles > MAX_ASSEMBLY_TRIANGLES:
        raise ProfileError(
            f"assembled object would need {state_triangles + triangles} triangles; "
            f"limit is {MAX_ASSEMBLY_TRIANGLES} including every instance"
        )
    if "array_tree" in params:
        from ..gn_instances import count_tree, parse_tree

        graph = _object(params["array_tree"], "array_tree")
        _keys(graph, "array_tree", {"tree", "basis"})
        if graph.get("basis") not in ("xyz", "yzx", "zxy") or "instances" not in params:
            raise ProfileError("array_tree requires a recipe basis and placements")
        try:
            tree = parse_tree(_object(graph.get("tree"), "array_tree.tree"))
            count = count_tree(tree, len(params["instances"]))
        except ValueError as exc:
            raise ProfileError(f"invalid instance graph: {exc}") from exc
        if count != len(params["instances"]):
            raise ProfileError("evaluated instance count differs from placements")
    if "pattern_m" in params:
        coords = params["pattern_m"]
        if not isinstance(coords, list) or len(coords) != len(vertices):
            raise ProfileError("pattern_m must have one coordinate per prototype vertex")
        for i, coord in enumerate(coords):
            _vec3(coord, f"pattern_m[{i}]")
    total_corners = sum(len(face) for face in faces)
    max_corners = max(max_vertices, max_faces * 3)
    if "uv_layer" in params:
        _name(params["uv_layer"], "uv_layer", assembly=assembly)
    for key in ("uvs", "bake_uvs", "profile_uvs"):
        values = params.get(key)
        if values is None:
            continue
        if not isinstance(values, list) or len(values) > max_corners:
            raise ProfileError(f"{key} must be a list with at most {max_corners} entries")
        if len(values) not in (len(vertices), total_corners):
            raise ProfileError(f"{key} must match vertex count ({len(vertices)}) or corner count ({total_corners})")
        for index, item in enumerate(values):
            _vec2(item, f"{key}[{index}]")
    if "seams" in params:
        seams = params["seams"]
        if not isinstance(seams, list) or len(seams) > max_corners:
            raise ProfileError(f"seams must be a list with at most {max_corners} edge pairs")
        for index, edge in enumerate(seams):
            if not isinstance(edge, list) or len(edge) != 2:
                raise ProfileError(f"seams[{index}] must be a two-index edge pair")
            for end_i, v_idx in enumerate(edge):
                if type(v_idx) is not int or not 0 <= v_idx < len(vertices):
                    raise ProfileError(f"seams[{index}][{end_i}] must index a declared vertex")
    normals = params.get("normals")
    if normals is not None:
        if not isinstance(normals, list) or len(normals) > max_vertices:
            raise ProfileError(f"normals must be a list with at most {max_vertices} entries")
        for index, item in enumerate(normals):
            _vec3(item, f"normals[{index}]", limit=_MAX_UV)
    if "smooth_angle" in params:
        _number(params["smooth_angle"], "smooth_angle", minimum=0.0, maximum=180.0)
    if "transform" in params:
        _transform(params["transform"])
    if "part_material" in params:
        _object(params["part_material"], "part_material")
    if "material_graph" in params:
        _object(params["material_graph"], "material_graph")
    if "region_materials" in params:
        _object(params["region_materials"], "region_materials")
    if "texture_paths" in params:
        tex_paths = _object(params["texture_paths"], "texture_paths")
        if len(tex_paths) > 64:
            raise ProfileError("texture_paths exceeds the 64-entry limit")
        for img_id, raw_path in tex_paths.items():
            _text(img_id, "texture_paths key", max_chars=MAX_ASSEMBLY_NAME_CHARS)
            text = _text(raw_path, f"texture_paths[{img_id!r}]", max_chars=MAX_PATH_CHARS)
            p = Path(text)
            if ".." in p.parts:
                raise ProfileError(f"texture_paths[{img_id!r}] must not contain parent '..' segments")
            if assembly and not p.is_absolute():
                raise ProfileError(f"texture_paths[{img_id!r}] must be an absolute path")
    if "mesh_attributes" in params:
        attrs = _object(params["mesh_attributes"], "mesh_attributes")
        if len(attrs) > 16:
            raise ProfileError("mesh_attributes exceeds the 16-attribute limit")
        for attr_name, values in attrs.items():
            _name(attr_name, "mesh_attributes key", assembly=True)
            if not isinstance(values, list) or len(values) != len(vertices):
                raise ProfileError(f"mesh_attributes[{attr_name!r}] must have one float per vertex ({len(vertices)})")
            for idx, v in enumerate(values):
                _number(v, f"mesh_attributes[{attr_name!r}][{idx}]", minimum=-1e6, maximum=1e6)
    return triangles


def _validate_transform_method(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "transform", {"name", "transform"})
    _name(params.get("name"), "name", assembly=assembly)
    if "transform" not in params:
        raise ProfileError("transform is required")
    _transform(params["transform"])


def _validate_camera(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "set_camera", {"type", "params"})
    camera_type = params.get("type", "PERSP")
    allowed = ASSEMBLY_CAMERA_TYPES if assembly else DEFAULT_CAMERA_TYPES
    if camera_type not in allowed:
        raise ProfileError(f"camera type must be one of {', '.join(sorted(allowed))}")
    settings = _object(params.get("params", {}), "params")
    _keys(settings, "params", _CAMERA_PARAM_KEYS)
    if "location" in settings:
        _vec3(settings["location"], "params.location")
    if "rotation" in settings:
        rotation = settings["rotation"]
        if not isinstance(rotation, (list, tuple)) or len(rotation) != 3:
            raise ProfileError("params.rotation must be a list of three numbers")
        for axis, component in enumerate(rotation):
            _number(
                component,
                f"params.rotation[{axis}]",
                minimum=-_MAX_ROTATION_DEGREES,
                maximum=_MAX_ROTATION_DEGREES,
            )
    if "focal_length" in settings:
        _number(settings["focal_length"], "params.focal_length", minimum=1.0, maximum=5000.0)
    if "ortho_scale" in settings:
        _number(settings["ortho_scale"], "params.ortho_scale", minimum=0.001, maximum=1_000_000.0)
    if "clip_start" in settings:
        _number(settings["clip_start"], "params.clip_start", minimum=0.0001, maximum=10.0)


def _validate_lighting(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "set_lighting", {"rig", "params"})
    rig = params.get("rig", "THREE_POINT")
    if not isinstance(rig, str) or not rig or len(rig) > 64:
        raise ProfileError("rig must be a short non-empty string")
    rig_params = params.get("params", {})
    if not isinstance(rig_params, dict):
        raise ProfileError("params must be an object")
    if assembly:
        try:
            check_lighting_budget(rig, rig_params)
        except ValueError as exc:
            raise ProfileError(str(exc)) from None


def _validate_render(params: dict[str, Any], *, assembly: bool, root: Path | None) -> None:
    _keys(params, "render", {"output_path", "settings"})
    confined_path(params.get("output_path"), "output_path", root)
    settings = _object(params.get("settings", {}), "settings")
    _keys(settings, "settings", _RENDER_SETTING_KEYS)
    engine = settings.get("engine", "CYCLES")
    allowed_engines = ASSEMBLY_RENDER_ENGINES if assembly else DEFAULT_RENDER_ENGINES
    if not isinstance(engine, str) or engine not in allowed_engines:
        raise ProfileError(f"render engine must be one of {', '.join(sorted(allowed_engines))}")
    try:
        check_render_budget(
            settings.get("resolution_x", 1600),
            settings.get("resolution_y", 1000),
            settings.get("samples", 256),
        )
    except ValueError as exc:
        raise ProfileError(str(exc)) from None
    if "denoise" in settings:
        _boolean(settings["denoise"], "settings.denoise")
    if "device" in settings:
        dev = settings["device"]
        if not isinstance(dev, str) or dev.upper() not in _CYCLES_DEVICES:
            raise ProfileError(f"settings.device must be one of {', '.join(sorted(_CYCLES_DEVICES))}")


def _validate_export(params: dict[str, Any], *, assembly: bool, root: Path | None) -> None:
    _keys(params, "export", {"path", "format"})
    confined_path(params.get("path"), "path", root)
    fmt = params.get("format", "GLB")
    allowed = ASSEMBLY_EXPORT_FORMATS if assembly else DEFAULT_EXPORT_FORMATS
    if not isinstance(fmt, str) or fmt.upper() not in allowed:
        raise ProfileError(f"export format must be one of {', '.join(sorted(allowed))}")


def _validate_part_export(params: dict[str, Any], *, assembly: bool, root: Path | None) -> None:
    _keys(params, "export_part_materials_glb", {"path", "objects", "resolution", "part_resolutions", "device"})
    if "device" in params:
        dev = params["device"]
        if not isinstance(dev, str) or dev.upper() not in _CYCLES_DEVICES:
            raise ProfileError(f"device must be one of {', '.join(sorted(_CYCLES_DEVICES))}")
    resolution = params.get("resolution", 512)
    # The daemon cannot raise the executor ceiling from any scene or request field.
    if isinstance(resolution, bool) or not isinstance(resolution, int) or not 1 <= resolution <= 512:
        raise ProfileError("bake resolution must be an integer between 1 and 512")
    if "part_resolutions" in params:
        overrides = _object(params["part_resolutions"], "part_resolutions")
        if len(overrides) > MAX_OBJECTS:
            raise ProfileError(f"part_resolutions exceeds the {MAX_OBJECTS}-object limit")
        for obj_name, obj_res in overrides.items():
            _name(obj_name, "part_resolutions key", assembly=assembly)
            if isinstance(obj_res, bool) or not isinstance(obj_res, int) or not 1 <= obj_res <= 512:
                raise ProfileError(
                    f"part_resolutions[{obj_name!r}] must be an integer between 1 and 512"
                )
    confined_path(params.get("path"), "path", root)
    objects = params.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ProfileError("objects must be a non-empty list of mesh names")
    if len(objects) > MAX_OBJECTS:
        raise ProfileError(f"objects exceeds the {MAX_OBJECTS}-object limit")
    seen: set[str] = set()
    for index, value in enumerate(objects):
        name = _name(value, f"objects[{index}]", assembly=assembly)
        if name in seen:
            raise ProfileError("objects must not contain duplicates")
        seen.add(name)


def _validate_primitive(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "add_primitive", {"type", "name", "transform"})
    primitive = params.get("type", "CUBE")
    allowed = ASSEMBLY_PRIMITIVES if assembly else DEFAULT_PRIMITIVES
    if primitive not in allowed:
        raise ProfileError(f"primitive type must be one of {', '.join(sorted(allowed))}")
    if "name" in params:
        _name(params["name"], "name", assembly=assembly)
    if "transform" in params:
        _transform(params["transform"])


def _validate_family(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "add_family", {"family", "type", "name", "params", "transform"})
    family = params.get("family") or params.get("type")
    if not isinstance(family, str) or not family or len(family) > 64:
        raise ProfileError("family is required")
    if "name" in params:
        _name(params["name"], "name", assembly=assembly)
    if not isinstance(params.get("params", {}), dict):
        raise ProfileError("params must be an object")
    if "transform" in params:
        _transform(params["transform"])


def _validate_get_mesh(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "get_mesh", {"name", "world_space"})
    _name(params.get("name"), "name", assembly=assembly)
    if "world_space" in params:
        _boolean(params["world_space"], "world_space")


def _validate_import_asset(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "import_asset", {"path", "name", "transform"})
    _text(params.get("path"), "path", max_chars=MAX_PATH_CHARS)
    if "name" in params:
        _name(params["name"], "name", assembly=assembly)
    if "transform" in params:
        _transform(params["transform"])


def _validate_sdf(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(
        params,
        "add_sdf_mesh",
        {"name", "sdf_code", "bounds", "resolution", "adaptive", "dual_contouring", "compute_normals", "transform"},
    )
    if "name" in params:
        _name(params["name"], "name", assembly=assembly)
    _text(params.get("sdf_code"), "sdf_code", max_chars=MAX_SDF_CHARS)
    bounds = _object(params.get("bounds", {"min": [-1, -1, -1], "max": [1, 1, 1]}), "bounds")
    _keys(bounds, "bounds", {"min", "max"})
    low = _vec3(bounds.get("min"), "bounds.min")
    high = _vec3(bounds.get("max"), "bounds.max")
    if any(high[axis] <= low[axis] for axis in range(3)):
        raise ProfileError("bounds.max must exceed bounds.min on every axis")
    _integer(params.get("resolution", 64), "resolution", minimum=1, maximum=512)
    for key in ("adaptive", "dual_contouring", "compute_normals"):
        if key in params:
            _boolean(params[key], key)
    if "transform" in params:
        _transform(params["transform"])


def _validate_geometry_nodes(params: dict[str, Any], *, assembly: bool, reload: bool) -> None:
    label = "reload_geometry_nodes" if reload else "add_geometry_nodes"
    allowed = {"name", "node_tree", "version"} | (set() if reload else {"transform"})
    _keys(params, label, allowed)
    if reload:
        _name(params.get("name"), "name", assembly=assembly)
    elif "name" in params:
        _name(params["name"], "name", assembly=assembly)
    _object(params.get("node_tree"), "node_tree")
    if "version" in params:
        _integer(params["version"], "version", minimum=1, maximum=1_000_000)
    if "transform" in params:
        _transform(params["transform"])


def _validate_code_mesh(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "add_code_mesh", {"name", "python_code", "transform"})
    if "name" in params:
        _name(params["name"], "name", assembly=assembly)
    _text(params.get("python_code"), "python_code", max_chars=MAX_PYTHON_CHARS)
    if "transform" in params:
        _transform(params["transform"])


def _validate_boolean(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "boolean", {"target", "tool", "operation", "keep_tool"})
    _name(params.get("target"), "target", assembly=assembly)
    _name(params.get("tool"), "tool", assembly=assembly)
    operation = params.get("operation", "DIFFERENCE")
    if operation not in BOOLEAN_OPERATIONS:
        raise ProfileError(f"operation must be one of {', '.join(sorted(BOOLEAN_OPERATIONS))}")
    if "keep_tool" in params:
        _boolean(params["keep_tool"], "keep_tool")


def _validate_bevel(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "bevel", {"name", "radius", "segments", "profile"})
    _name(params.get("name"), "name", assembly=assembly)
    _number(params.get("radius", 0.1), "radius", minimum=0.0, maximum=1_000_000.0)
    _integer(params.get("segments", 4), "segments", minimum=1, maximum=64)
    _number(params.get("profile", 0.5), "profile", minimum=0.0, maximum=1.0)


def _validate_bake_pbr_job(params: dict[str, Any], *, assembly: bool, root: Path | None) -> None:
    _keys(params, "bake_pbr_job", {"job", "output_dir", "glb_path", "cache_dir", "validate_maps"})
    _object(params.get("job"), "job")
    confined_path(params.get("output_dir"), "output_dir", root)
    if params.get("glb_path") is not None:
        confined_path(params.get("glb_path"), "glb_path", root)
    if params.get("cache_dir") is not None:
        confined_path(params.get("cache_dir"), "cache_dir", root)
    if "validate_maps" in params:
        _boolean(params["validate_maps"], "validate_maps")


def _validate_render_review_bundle(params: dict[str, Any], *, assembly: bool, root: Path | None) -> None:
    _keys(params, "render_review_bundle", {"request", "output_dir"})
    req = _object(params.get("request"), "request")
    confined_path(params.get("output_dir"), "output_dir", root)
    if req.get("baked_glb_path") is not None:
        confined_path(req.get("baked_glb_path"), "request.baked_glb_path", root)
    if req.get("baked_maps") is not None:
        bmaps = _object(req.get("baked_maps"), "request.baked_maps")
        for key, path_val in bmaps.items():
            confined_path(path_val, f"request.baked_maps[{key!r}]", root)
    if req.get("baked_maps_by_part") is not None:
        bpart = _object(req.get("baked_maps_by_part"), "request.baked_maps_by_part")
        for pid, ch_map in bpart.items():
            sub = _object(ch_map, f"request.baked_maps_by_part[{pid!r}]")
            for ch, path_val in sub.items():
                confined_path(path_val, f"request.baked_maps_by_part[{pid!r}][{ch!r}]", root)
    if req.get("resolution") is not None:
        res = req["resolution"]
        if not isinstance(res, list) or len(res) != 2:
            raise ProfileError("request.resolution must be [width, height]")
        check_render_budget(res[0], res[1], req.get("samples", 1))


def _validate_procedural_material(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "add_procedural_material", {"material", "object_name"})
    material = params.get("material")
    if isinstance(material, str) and not assembly:
        # Default mode keeps the documented shorthand: a preset name.
        _name(material, "material", assembly=False)
    else:
        _object(material, "material")
    if params.get("object_name") is not None:
        _name(params["object_name"], "object_name", assembly=assembly)


def _validate_set_material(params: dict[str, Any], *, assembly: bool) -> None:
    _keys(params, "set_material", {"name", "material"})
    _name(params.get("name"), "name", assembly=assembly)
    material = params.get("material")
    if isinstance(material, str):
        _name(material, "material", assembly=False)
    else:
        _object(material, "material")


_VALIDATORS = {
    "add_primitive": _validate_primitive,
    "add_family": _validate_family,
    "import_asset": _validate_import_asset,
    "get_mesh": _validate_get_mesh,
    "add_sdf_mesh": _validate_sdf,
    "add_geometry_nodes": lambda p, *, assembly: _validate_geometry_nodes(p, assembly=assembly, reload=False),
    "reload_geometry_nodes": lambda p, *, assembly: _validate_geometry_nodes(p, assembly=assembly, reload=True),
    "add_code_mesh": _validate_code_mesh,
    "boolean": _validate_boolean,
    "bevel": _validate_bevel,
    "transform": _validate_transform_method,
    "add_procedural_material": _validate_procedural_material,
    "set_material": _validate_set_material,
    "set_camera": _validate_camera,
    "set_lighting": _validate_lighting,
}


@dataclass
class SessionState:
    """Scene-dependent counters a daemon or client tracks across one scene."""

    triangles: int = 0


@dataclass
class AssemblyProfile:
    """The restricted RPC surface and limits a daemon enforces for one attempt."""

    root: Path
    strict: bool = False
    state: SessionState = field(default_factory=SessionState)

    def record(self, method: str, triangles: int) -> None:
        if method == "clear_scene":
            self.state.triangles = 0
        else:
            self.state.triangles += triangles


def validate_request(
    method: str,
    params: object,
    *,
    assembly: AssemblyProfile | None = None,
    state: SessionState | None = None,
) -> int:
    """Validate one RPC call; return the triangles it adds to the scene budget."""
    token = _STRICT_KEYS.set(assembly is not None)
    try:
        return _validate_core(method, params, assembly=assembly, state=state)
    finally:
        _STRICT_KEYS.reset(token)


def _validate_core(
    method: str,
    params: object,
    *,
    assembly: AssemblyProfile | None,
    state: SessionState | None,
) -> int:
    if not isinstance(params, dict):
        raise ProfileError("params must be an object")
    if assembly is not None and method not in ASSEMBLY_METHODS:
        raise ProfileError(f"RPC method {method!r} is not available in the assembly profile")
    if method == "health_check" or method == "clear_scene":
        _keys(params, method, set())
        return 0
    if method == "add_custom_mesh":
        tracked = state if state is not None else (assembly.state if assembly is not None else SessionState())
        return _mesh_triangles(params, assembly=assembly is not None, state_triangles=tracked.triangles)
    if method == "export_part_materials_glb":
        _validate_part_export(
            params,
            assembly=assembly is not None,
            root=assembly.root if assembly is not None else None,
        )
        return 0
    if method == "bake_pbr_job":
        _validate_bake_pbr_job(
            params,
            assembly=assembly is not None,
            root=assembly.root if assembly is not None else None,
        )
        return 0
    if method == "render_review_bundle":
        _validate_render_review_bundle(
            params,
            assembly=assembly is not None,
            root=assembly.root if assembly is not None else None,
        )
        return 0
    validator = _VALIDATORS.get(method)
    if validator is not None:
        validator(params, assembly=assembly is not None)
        return 0
    if method == "render":
        _validate_render(params, assembly=assembly is not None, root=assembly.root if assembly is not None else None)
        return 0
    if method == "export":
        _validate_export(params, assembly=assembly is not None, root=assembly.root if assembly is not None else None)
        return 0
    # The daemon's registry is the authority on known methods; an unknown name
    # reaches this point only in default mode and is answered by the handler
    # lookup with METHOD_NOT_FOUND.
    return 0

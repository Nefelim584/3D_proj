"""Blender background probe for the X3 headboard exports."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy

_EPS = 1e-6


def _top_samples(mesh: Any, lo: list[float], size: list[float]) -> list[float]:
    edges = [tuple(mesh.vertices[i].co for i in e.vertices) for e in mesh.edges]
    result = []
    for i in range(9):
        x = lo[0] + size[0] * i / 8
        heights = []
        for a, b in edges:
            if abs(a.x - x) <= _EPS:
                heights.append(a.z)
            if abs(b.x - x) <= _EPS:
                heights.append(b.z)
            if min(a.x, b.x) < x < max(a.x, b.x):
                heights.append(a.z + (b.z - a.z) * ((x - a.x) / (b.x - a.x)))
        result.append((max(heights) - lo[2]) / size[2])
    return result


def _grain_along_x(mesh: Any) -> bool:
    layer = mesh.uv_layers.active
    if layer is None:
        return False
    for sign in (-1, 1):
        cap = []
        for polygon in mesh.polygons:
            if polygon.normal.y * sign < 1 - _EPS:
                continue
            for i in polygon.loop_indices:
                cap.append((mesh.vertices[mesh.loops[i].vertex_index].co.x, layer.data[i].uv.y))
        if not cap:
            return False
        x0, v0 = min(cap)
        x1, v1 = max(cap)
        if x1 - x0 <= _EPS:
            return False
        slope = (v1 - v0) / (x1 - x0)
        if abs(slope) < 0.5 or any(not math.isclose(v, v0 + slope * (x - x0), abs_tol=1e-5) for x, v in cap):
            return False
    return True


def _fingerprint(obj: Any) -> str:
    mesh = obj.data
    layer = mesh.uv_layers.active
    corners = []
    for loop in mesh.loops:
        coord = tuple(mesh.vertices[loop.vertex_index].co)
        uv = tuple(layer.data[loop.index].uv) if layer is not None else ()
        corners.append(tuple(round(v, 6) or 0.0 for v in coord + uv))
    faces = []
    for p in mesh.polygons:
        seq = tuple(corners[i] for i in p.loop_indices)
        faces.append(min(seq[i:] + seq[:i] for i in range(len(seq))))
    transform = [round(v, 6) or 0.0 for row in obj.matrix_world for v in row]
    return hashlib.sha256(json.dumps([sorted(faces), transform], separators=(",", ":")).encode()).hexdigest()


def _topology(mesh: Any, weld_glb_seams: bool) -> tuple[bool, float]:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if weld_glb_seams:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=_EPS)
        volume = bm.calc_volume(signed=True)
        if not bm.faces or len(bm.faces) != len(mesh.polygons) or volume <= 0:
            return False, volume
        if not all(e.is_manifold and e.is_contiguous for e in bm.edges):
            return False, volume
        start = next(iter(bm.faces))
        pending = [start]
        visited = {start}
        while pending:
            for edge in pending.pop().edges:
                for face in edge.link_faces:
                    if face not in visited:
                        visited.add(face)
                        pending.append(face)
        return len(visited) == len(bm.faces) and all(v.is_manifold for v in bm.verts), volume
    finally:
        bm.free()


def _inspect(ext: str, path: str) -> dict[str, Any]:
    if ext == "blend":
        bpy.ops.wm.open_mainfile(filepath=path)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=path)
    obj = bpy.data.objects["headboard"]
    mesh = obj.data
    axes = list(zip(*(v.co for v in mesh.vertices), strict=True))
    lo = [min(values) for values in axes]
    size = [max(values) - minimum for values, minimum in zip(axes, lo, strict=True)]
    valid, volume = _topology(mesh, weld_glb_seams=ext == "glb")
    texture = obj.active_material
    mesh.calc_loop_triangles()
    return {
        "valid": valid,
        "dimensions_m": size,
        "top_samples": _top_samples(mesh, lo, size),
        "polygons": len(mesh.polygons),
        "triangles": len(mesh.loop_triangles),
        "volume_m3": volume,
        "fingerprint": _fingerprint(obj),
        "oak_texture": bool(texture and texture.node_tree and any(
            node.type == "TEX_IMAGE" and node.image for node in texture.node_tree.nodes
        )),
        "grain_along_x": _grain_along_x(mesh),
    }


def main() -> None:
    src, dst = map(Path, sys.argv[sys.argv.index("--") + 1:])
    manifest = json.loads(src.read_text(encoding="utf-8"))
    measurements = {key: {ext: _inspect(ext, path) for ext, path in paths.items()} for key, paths in manifest.items()}
    dst.write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

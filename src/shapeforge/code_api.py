"""Small bmesh helper surface exposed to sandboxed code."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import bmesh
import bpy
from mathutils import Vector


def create_primitive(kind: str, **params: Any) -> bmesh.types.BMesh:
    """Create a BMesh primitive: cube/box, sphere, cone, cylinder, icosphere."""
    bm = bmesh.new()
    normalized = kind.lower().strip()
    if normalized in {"cube", "box"}:
        bmesh.ops.create_cube(bm, size=float(params.get("size", 1.0)))
    elif normalized in {"sphere", "uv_sphere"}:
        bmesh.ops.create_uvsphere(
            bm,
            u_segments=int(params.get("segments", 32)),
            v_segments=int(params.get("rings", 16)),
            radius=float(params.get("radius", 0.5)),
        )
    elif normalized == "icosphere":
        bmesh.ops.create_icosphere(
            bm,
            subdivisions=int(params.get("subdivisions", 2)),
            radius=float(params.get("radius", 0.5)),
        )
    elif normalized == "cylinder":
        radius = float(params.get("radius", 0.5))
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=int(params.get("segments", 32)),
            radius1=radius,
            radius2=radius,
            depth=float(params.get("height", 1.0)),
        )
    elif normalized == "cone":
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=int(params.get("segments", 32)),
            radius1=float(params.get("radius1", params.get("radius", 0.5))),
            radius2=float(params.get("radius2", 0.0)),
            depth=float(params.get("height", 1.0)),
        )
    else:
        raise ValueError(f"unsupported primitive {kind!r}")
    bm.normal_update()
    return bm


def extrude(
    bm: bmesh.types.BMesh,
    offset: Sequence[float] = (0.0, 0.0, 0.1),
    faces: Iterable[bmesh.types.BMFace] | None = None,
) -> bmesh.types.BMesh:
    """Extrude selected faces (all faces by default) and translate the new cap."""
    selected = list(faces) if faces is not None else list(bm.faces)
    if not selected:
        return bm
    result = bmesh.ops.extrude_face_region(bm, geom=selected)
    vertices = [item for item in result["geom"] if isinstance(item, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=vertices, vec=Vector(offset))
    bm.normal_update()
    return bm


def bevel(
    bm: bmesh.types.BMesh,
    offset: float = 0.05,
    segments: int = 2,
    edges: Iterable[bmesh.types.BMEdge] | None = None,
) -> bmesh.types.BMesh:
    """Bevel edges (all edges by default)."""
    selected = list(edges) if edges is not None else list(bm.edges)
    if not selected:
        return bm
    bmesh.ops.bevel(
        bm,
        geom=selected,
        offset=float(offset),
        segments=int(segments),
        affect="EDGES",
        clamp_overlap=True,
    )
    bm.normal_update()
    return bm


def array(
    bm: bmesh.types.BMesh,
    count: int = 2,
    offset: Sequence[float] = (1.0, 0.0, 0.0),
) -> bmesh.types.BMesh:
    """Duplicate the mesh ``count - 1`` times with a constant offset."""
    if count <= 1:
        return bm
    step = Vector(offset)
    for index in range(1, int(count)):
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        result = bmesh.ops.duplicate(bm, geom=geom)
        vertices = [item for item in result["geom"] if isinstance(item, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, verts=vertices, vec=step * index)
    bm.normal_update()
    return bm


def boolean_ops(
    first: bmesh.types.BMesh,
    second: bmesh.types.BMesh,
    operation: str = "UNION",
) -> bmesh.types.BMesh:
    """Apply a Blender boolean modifier between two BMeshes."""
    operation_name = operation.upper()
    if operation_name not in {"UNION", "DIFFERENCE", "INTERSECT"}:
        raise ValueError(f"unsupported boolean operation {operation!r}")

    def to_object(bm: bmesh.types.BMesh, name: str) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj

    left = to_object(first, "sandbox_bool_a")
    right = to_object(second, "sandbox_bool_b")
    try:
        modifier = left.modifiers.new(name="SandboxBoolean", type="BOOLEAN")
        modifier.operation = operation_name
        modifier.object = right
        modifier.solver = "EXACT"
        bpy.context.view_layer.objects.active = left
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        result = bmesh.new()
        result.from_mesh(left.data)
        result.normal_update()
        return result
    finally:
        for obj in (left, right):
            mesh = obj.data
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
            if mesh.users == 0 and mesh.name in bpy.data.meshes:
                bpy.data.meshes.remove(mesh)


def curve_to_mesh(
    points: Sequence[Sequence[float]],
    radius: float = 0.05,
    segments: int = 8,
) -> bmesh.types.BMesh:
    """Build a simple tube through a polyline, with capped ends."""
    if len(points) < 2:
        raise ValueError("curve_to_mesh requires at least two points")
    path = [Vector(point) for point in points]
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    angles = [2.0 * math.pi * index / segments for index in range(segments)]

    for index, point in enumerate(path):
        previous = path[max(index - 1, 0)]
        following = path[min(index + 1, len(path) - 1)]
        tangent = (following - previous).normalized()
        reference = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        side = tangent.cross(reference).normalized()
        up = side.cross(tangent).normalized()
        ring = [
            bm.verts.new(point + radius * (math.cos(angle) * side + math.sin(angle) * up))
            for angle in angles
        ]
        rings.append(ring)

    for first, second in zip(rings, rings[1:]):
        for index in range(segments):
            next_index = (index + 1) % segments
            bm.faces.new(
                (first[index], first[next_index], second[next_index], second[index])
            )
    bm.faces.new(tuple(reversed(rings[0])))
    bm.faces.new(tuple(rings[-1]))
    bm.normal_update()
    return bm

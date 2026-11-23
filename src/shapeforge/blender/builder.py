"""Turn ShapeForge structure trees into Blender objects. Requires ``bpy``."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable

import bpy
from mathutils import Vector

from ..core import Group, Part, Structure, Transform
from ..materials import Material

PROP_KEY = "shapeforge"


class Builder:
    def __init__(self, collection: bpy.types.Collection | None = None) -> None:
        self.collection = collection or bpy.context.scene.collection
        self._materials: dict[Material, bpy.types.Material] = {}

    # ------------------------------------------------------------------ public

    def add(self, item: Structure | Group, parent: bpy.types.Object | None = None) -> bpy.types.Object:
        """Create the objects for a structure and return its root empty."""
        group = item.build() if isinstance(item, Structure) else item
        return self._group(group, parent)

    # ------------------------------------------------------------------ internals

    def _group(self, group: Group, parent: bpy.types.Object | None) -> bpy.types.Object:
        root = bpy.data.objects.new(group.name, None)
        root.empty_display_type = "PLAIN_AXES"
        root.empty_display_size = 0.25
        self._place(root, group.transform, parent)
        root[PROP_KEY] = json.dumps(group.source.to_dict())
        for child in group.children:
            if isinstance(child, Part):
                self._part(child, root)
            else:
                self._group(child, root)
        return root

    def _part(self, part: Part, parent: bpy.types.Object) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(part.name)
        mesh.from_pydata(part.mesh.vertices, [], part.mesh.faces)
        mesh.validate()
        if part.smooth:
            mesh.shade_smooth()
            if hasattr(mesh, "set_sharp_from_angle"):
                mesh.set_sharp_from_angle(angle=math.radians(40))
        mesh.update()
        obj = bpy.data.objects.new(part.name, mesh)
        if part.material is not None:
            obj.data.materials.append(self._material(part.material))
        self._place(obj, part.transform, parent)
        return obj

    def _place(self, obj: bpy.types.Object, transform: Transform, parent: bpy.types.Object | None) -> None:
        self.collection.objects.link(obj)
        obj.parent = parent
        obj.location = transform.location
        obj.rotation_euler = [math.radians(a) for a in transform.rotation]

    def _material(self, spec: Material) -> bpy.types.Material:
        if spec in self._materials:
            return self._materials[spec]
        mat = bpy.data.materials.new(f"SF {spec.name}")
        mat.diffuse_color = spec.color
        mat.roughness = spec.roughness
        mat.metallic = spec.metallic
        if not getattr(mat, "use_nodes", True):
            mat.use_nodes = True
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            values = {
                "Base Color": spec.color,
                "Roughness": spec.roughness,
                "Metallic": spec.metallic,
                "Transmission Weight": spec.transmission,
                "Alpha": spec.color[3],
            }
            for name, value in values.items():
                if name in bsdf.inputs:
                    bsdf.inputs[name].default_value = value
        if spec.is_transparent and hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        self._materials[spec] = mat
        return mat


def remove_hierarchy(root: bpy.types.Object) -> None:
    objects = [root, *root.children_recursive]
    meshes = {o.data for o in objects if o.type == "MESH"}
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in meshes:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def structure_root(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """The outermost ShapeForge empty above (or at) ``obj``."""
    found = None
    while obj is not None:
        if PROP_KEY in obj:
            found = obj
        obj = obj.parent
    return found


# ---------------------------------------------------------------------- scene setup


def _world_bounds(objects: Iterable[bpy.types.Object]) -> tuple[Vector, Vector] | None:
    points = [o.matrix_world @ Vector(c) for o in objects if o.type == "MESH" for c in o.bound_box]
    if not points:
        return None
    lo = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    hi = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return lo, hi


def setup_scene(
    collection: bpy.types.Collection, camera: bool = True, lights: bool = True, ground: bool = False
) -> None:
    bpy.context.view_layer.update()
    bounds = _world_bounds(collection.all_objects)
    if bounds is None:
        return
    lo, hi = bounds
    center, size = (lo + hi) / 2, hi - lo
    radius = max(size.length / 2, 0.5)
    scene = bpy.context.scene

    if ground:
        extent = max(size.x, size.y) * 1.5 + 4
        mesh = bpy.data.meshes.new("Ground")
        h = extent / 2
        mesh.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new("Ground", mesh)
        obj.location = (center.x, center.y, lo.z)
        mat = bpy.data.materials.new("SF ground")
        mat.diffuse_color = (0.55, 0.55, 0.52, 1)
        mesh.materials.append(mat)
        collection.objects.link(obj)

    if lights:
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
        sun.data.energy = 3.0
        sun.data.angle = math.radians(5)
        sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(35))
        collection.objects.link(sun)
        world = scene.world or bpy.data.worlds.new("World")
        scene.world = world
        world.color = (0.6, 0.65, 0.72)
        if getattr(world, "node_tree", None) is None and hasattr(world, "use_nodes"):
            world.use_nodes = True
        nodes = world.node_tree.nodes if world.node_tree else ()
        background = next((n for n in nodes if n.type == "BACKGROUND"), None)
        if background is not None:
            background.inputs["Color"].default_value = (0.6, 0.65, 0.72, 1)
            background.inputs["Strength"].default_value = 0.8

    if camera:
        target = bpy.data.objects.new("Camera target", None)
        target.location = center
        collection.objects.link(target)
        cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        cam.data.lens = 35
        direction = Vector((1.0, -1.4, 1.5)).normalized()
        cam.location = center + direction * radius * 2.6
        cam.data.clip_end = max(1000, radius * 20)
        track = cam.constraints.new("TRACK_TO")
        track.target = target
        track.track_axis = "TRACK_NEGATIVE_Z"
        track.up_axis = "UP_Y"
        collection.objects.link(cam)
        scene.camera = cam

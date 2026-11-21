"""High-level procedural SceneBuilder DSL for parametric 3D modeling."""

import math
from typing import Any, Optional, Union

from photo_to_3d.blender.camera_rig import BoundingBox3D
from photo_to_3d.dsl.elements import GeometryNode, OriginMode
from photo_to_3d.dsl.errors import (
    DuplicateNameError,
    HierarchyCycleError,
    InvalidGeometryError,
    ObjectNotFoundError,
)
from photo_to_3d.models.common import PrimitiveShape

try:
    import bpy
    import bmesh
    import mathutils

    BPY_AVAILABLE = True
except ImportError:
    BPY_AVAILABLE = False


class SceneBuilder:
    """Parametric scene builder supporting dual-mode (pure Python & Blender materialization)."""

    def __init__(self, scene_name: str = "Scene") -> None:
        self.scene_name = scene_name
        self._objects: dict[str, GeometryNode] = {}

    def _ensure_unique_name(self, name: str) -> None:
        if name in self._objects:
            raise DuplicateNameError(f"Object with name '{name}' already exists in scene.")

    def _resolve_origin(self, origin: Union[str, OriginMode]) -> OriginMode:
        if isinstance(origin, OriginMode):
            return origin
        try:
            return OriginMode(origin.lower())
        except ValueError:
            raise ValueError(f"Invalid origin '{origin}'. Must be 'center' or 'bottom'.")

    def add_box(
        self,
        name: str,
        size: tuple[float, float, float] = (1.0, 1.0, 1.0),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: Union[str, OriginMode] = OriginMode.CENTER,
        parent: Optional[str] = None,
        color: Optional[str] = None,
        roughness: float = 0.5,
        metallic: float = 0.0,
    ) -> GeometryNode:
        """Adds a rectangular box primitive."""
        self._ensure_unique_name(name)
        if len(size) != 3 or any(d <= 0 for d in size):
            raise InvalidGeometryError(f"Box dimensions must be positive, got {size}")

        node = GeometryNode(
            name=name,
            shape=PrimitiveShape.BOX,
            size=size,
            position=position,
            rotation=rotation,
            origin=self._resolve_origin(origin),
            color=color,
            roughness=roughness,
            metallic=metallic,
        )
        self._objects[name] = node
        if parent:
            self.set_parent(name, parent)
        return node

    def add_cylinder(
        self,
        name: str,
        radius: float = 0.5,
        height: float = 1.0,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: Union[str, OriginMode] = OriginMode.CENTER,
        parent: Optional[str] = None,
        color: Optional[str] = None,
        roughness: float = 0.5,
        metallic: float = 0.0,
    ) -> GeometryNode:
        """Adds a cylinder primitive."""
        self._ensure_unique_name(name)
        if radius <= 0 or height <= 0:
            raise InvalidGeometryError(f"Cylinder radius and height must be positive, got r={radius}, h={height}")

        node = GeometryNode(
            name=name,
            shape=PrimitiveShape.CYLINDER,
            size=(radius * 2.0, radius * 2.0, height),
            position=position,
            rotation=rotation,
            origin=self._resolve_origin(origin),
            color=color,
            roughness=roughness,
            metallic=metallic,
            metadata={"radius": radius, "height": height},
        )
        self._objects[name] = node
        if parent:
            self.set_parent(name, parent)
        return node

    def add_sphere(
        self,
        name: str,
        radius: float = 0.5,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: Union[str, OriginMode] = OriginMode.CENTER,
        parent: Optional[str] = None,
        color: Optional[str] = None,
        roughness: float = 0.5,
        metallic: float = 0.0,
    ) -> GeometryNode:
        """Adds a sphere primitive."""
        self._ensure_unique_name(name)
        if radius <= 0:
            raise InvalidGeometryError(f"Sphere radius must be positive, got r={radius}")

        node = GeometryNode(
            name=name,
            shape=PrimitiveShape.SPHERE,
            size=(radius * 2.0, radius * 2.0, radius * 2.0),
            position=position,
            origin=self._resolve_origin(origin),
            color=color,
            roughness=roughness,
            metallic=metallic,
            metadata={"radius": radius},
        )
        self._objects[name] = node
        if parent:
            self.set_parent(name, parent)
        return node

    def add_cone(
        self,
        name: str,
        radius: float = 0.5,
        height: float = 1.0,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: Union[str, OriginMode] = OriginMode.CENTER,
        parent: Optional[str] = None,
        color: Optional[str] = None,
        roughness: float = 0.5,
        metallic: float = 0.0,
    ) -> GeometryNode:
        """Adds a cone primitive."""
        self._ensure_unique_name(name)
        if radius <= 0 or height <= 0:
            raise InvalidGeometryError(f"Cone radius and height must be positive, got r={radius}, h={height}")

        node = GeometryNode(
            name=name,
            shape=PrimitiveShape.CONE,
            size=(radius * 2.0, radius * 2.0, height),
            position=position,
            rotation=rotation,
            origin=self._resolve_origin(origin),
            color=color,
            roughness=roughness,
            metallic=metallic,
            metadata={"radius": radius, "height": height},
        )
        self._objects[name] = node
        if parent:
            self.set_parent(name, parent)
        return node

    def get_object(self, name: str) -> GeometryNode:
        """Retrieves a node by name or raises ObjectNotFoundError."""
        if name not in self._objects:
            raise ObjectNotFoundError(f"Object '{name}' not found in scene.")
        return self._objects[name]

    def list_objects(self) -> list[GeometryNode]:
        """Returns all geometric nodes in the scene."""
        return list(self._objects.values())

    def set_parent(self, child_name: str, parent_name: str) -> None:
        """Establishes a hierarchical parent-child relationship with cycle prevention."""
        child = self.get_object(child_name)
        parent = self.get_object(parent_name)

        if child_name == parent_name:
            raise HierarchyCycleError(f"Cannot parent object '{child_name}' to itself.")

        # Check for circular reference
        curr = parent.parent
        while curr is not None:
            if curr == child_name:
                raise HierarchyCycleError(
                    f"Circular hierarchy detected: '{child_name}' is already an ancestor of '{parent_name}'."
                )
            curr = self.get_object(curr).parent

        # Detach from previous parent if exists
        if child.parent and child.parent in self._objects:
            prev_parent = self._objects[child.parent]
            if child_name in prev_parent.children:
                prev_parent.children.remove(child_name)

        child.parent = parent_name
        if child_name not in parent.children:
            parent.children.append(child_name)

    def snap_to_ground(self, name: str) -> None:
        """Adjusts the Z position of an object so its lowest base rests exactly at Z = 0.0."""
        node = self.get_object(name)
        bbox = node.get_bounding_box()
        delta_z = -bbox.min_z
        px, py, pz = node.position
        node.position = (px, py, pz + delta_z)

    def align_on_top_of(self, top_name: str, bottom_name: str) -> None:
        """Positions top_name so that its bottom base rests upon the top surface of bottom_name."""
        top = self.get_object(top_name)
        bottom = self.get_object(bottom_name)

        bottom_bbox = bottom.get_bounding_box()
        target_z = bottom_bbox.max_z

        tx, ty, _ = top.position
        if top.origin == OriginMode.BOTTOM:
            top.position = (tx, ty, target_z)
        else:
            top_height = top.size[2] * top.scale[2]
            top.position = (tx, ty, target_z + top_height / 2.0)

    def get_bounding_box(self) -> BoundingBox3D:
        """Computes aggregate bounding box of all geometric elements in the scene."""
        if not self._objects:
            return BoundingBox3D(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        min_coords = [float("inf"), float("inf"), float("inf")]
        max_coords = [float("-inf"), float("-inf"), float("-inf")]

        for node in self._objects.values():
            bbox = node.get_bounding_box()
            min_coords[0] = min(min_coords[0], bbox.min_x)
            min_coords[1] = min(min_coords[1], bbox.min_y)
            min_coords[2] = min(min_coords[2], bbox.min_z)
            max_coords[0] = max(max_coords[0], bbox.max_x)
            max_coords[1] = max(max_coords[1], bbox.max_y)
            max_coords[2] = max(max_coords[2], bbox.max_z)

        return BoundingBox3D(
            min_x=min_coords[0],
            max_x=max_coords[0],
            min_y=min_coords[1],
            max_y=max_coords[1],
            min_z=min_coords[2],
            max_z=max_coords[2],
        )

    # ==========================================================================
    # Dual-Mode: Materialization in Blender (bpy backend)
    # ==========================================================================

    def materialize_in_blender(self, clear_scene: bool = True) -> dict[str, Any]:
        """Creates actual Blender mesh objects from in-memory scene nodes.

        Must be executed within an active Blender Python environment.
        """
        if not BPY_AVAILABLE:
            raise RuntimeError("Blender (bpy) is not available. Cannot materialize scene.")

        scene = bpy.context.scene

        if clear_scene:
            # Clean mesh objects except studio rigs
            for obj in list(scene.objects):
                if not obj.name.startswith("_studio_"):
                    bpy.data.objects.remove(obj, do_unlink=True)

        blender_objs: dict[str, Any] = {}

        # 1. Create meshes and objects
        for name, node in self._objects.items():
            mesh = bpy.data.meshes.new(f"{name}_mesh")
            bm = bmesh.new()

            # Construct geometry inside bmesh
            if node.shape == PrimitiveShape.BOX:
                sx, sy, sz = node.size
                bmesh.ops.create_cube(bm, size=1.0)
                # Scale from unit cube to desired size
                bmesh.ops.scale(bm, vec=mathutils.Vector((sx, sy, sz)), verts=bm.verts)

            elif node.shape == PrimitiveShape.CYLINDER:
                r = node.metadata.get("radius", node.size[0] / 2.0)
                h = node.metadata.get("height", node.size[2])
                bmesh.ops.create_cone(
                    bm,
                    cap_ends=True,
                    cap_tris=False,
                    segments=32,
                    radius1=r,
                    radius2=r,
                    depth=h,
                )

            elif node.shape == PrimitiveShape.SPHERE:
                r = node.metadata.get("radius", node.size[0] / 2.0)
                bmesh.ops.create_icosphere(bm, subdivisions=3, radius=r)

            elif node.shape == PrimitiveShape.CONE:
                r = node.metadata.get("radius", node.size[0] / 2.0)
                h = node.metadata.get("height", node.size[2])
                bmesh.ops.create_cone(
                    bm,
                    cap_ends=True,
                    cap_tris=False,
                    segments=32,
                    radius1=r,
                    radius2=0.0,
                    depth=h,
                )

            # Adjust local origin if OriginMode.BOTTOM
            if node.origin == OriginMode.BOTTOM:
                offset_z = node.size[2] / 2.0
                bmesh.ops.translate(bm, vec=mathutils.Vector((0.0, 0.0, offset_z)), verts=bm.verts)

            bm.to_mesh(mesh)
            bm.free()

            obj = bpy.data.objects.new(name, mesh)
            obj.location = mathutils.Vector(node.position)
            obj.rotation_euler = mathutils.Euler(
                (
                    math.radians(node.rotation[0]),
                    math.radians(node.rotation[1]),
                    math.radians(node.rotation[2]),
                ),
                "XYZ",
            )
            obj.scale = mathutils.Vector(node.scale)

            scene.collection.objects.link(obj)
            blender_objs[name] = obj

        # 2. Establish hierarchy parenting
        for name, node in self._objects.items():
            if node.parent and node.parent in blender_objs:
                child_obj = blender_objs[name]
                parent_obj = blender_objs[node.parent]
                child_obj.parent = parent_obj

        return blender_objs

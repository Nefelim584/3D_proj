"""High-level procedural SceneBuilder DSL for parametric 3D modeling."""

import copy
import math
from pathlib import Path
from typing import Any

from shapeforge.bbox import BoundingBox3D
from shapeforge.primitives import PrimitiveShape

from .elements import (
    BevelModifierSpec,
    BooleanModifierSpec,
    BooleanOperationType,
    GeometryNode,
    OriginMode,
)
from .errors import (
    DSLError,
    DuplicateNameError,
    HierarchyCycleError,
    InvalidGeometryError,
    ObjectNotFoundError,
)

try:
    import bmesh
    import bpy
    import mathutils

    BPY_AVAILABLE = True
except ImportError:
    BPY_AVAILABLE = False


class SceneBuilder:
    """Parametric scene builder supporting dual-mode (pure Python & Blender materialization)."""

    def __init__(self, scene_name: str = "Scene") -> None:
        self.scene_name = scene_name
        self._objects: dict[str, GeometryNode] = {}
        self._cutters: dict[str, GeometryNode] = {}

    def _ensure_unique_name(self, name: str) -> None:
        if name in self._objects or name in self._cutters:
            raise DuplicateNameError(f"Object with name '{name}' already exists in scene.")

    def _resolve_origin(self, origin: str | OriginMode) -> OriginMode:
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
        origin: str | OriginMode = OriginMode.CENTER,
        parent: str | None = None,
        color: str | None = None,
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
    def add_plane(
        self,
        name: str,
        size: tuple[float, float] = (1.0, 1.0),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: str | OriginMode = OriginMode.CENTER,
        parent: str | None = None,
        color: str | None = None,
        roughness: float = 0.5,
        metallic: float = 0.0,
    ) -> GeometryNode:
        """Adds a plane primitive (thin box with Z thickness ~0)."""
        self._ensure_unique_name(name)
        if len(size) != 2 or any(d <= 0 for d in size):
            raise InvalidGeometryError(f"Plane size must be positive (width, height), got {size}")

        # Use a very thin Z dimension for the plane
        box_size = (size[0], size[1], 0.001)

        node = GeometryNode(
            name=name,
            shape=PrimitiveShape.PLANE,
            size=box_size,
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
        origin: str | OriginMode = OriginMode.CENTER,
        parent: str | None = None,
        color: str | None = None,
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
        origin: str | OriginMode = OriginMode.CENTER,
        parent: str | None = None,
        color: str | None = None,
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
        origin: str | OriginMode = OriginMode.CENTER,
        parent: str | None = None,
        color: str | None = None,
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
        if name in self._objects:
            return self._objects[name]
        if name in self._cutters:
            return self._cutters[name]
        raise ObjectNotFoundError(f"Object '{name}' not found in scene.")

    def list_objects(self) -> list[GeometryNode]:
        """Returns all visible geometric nodes in the scene."""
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

        top_bbox = top.get_bounding_box()
        tx, ty, tz = top.position
        top.position = (tx, ty, tz + target_z - top_bbox.min_z)

    def set_material(
        self,
        name: str,
        color_hex: str,
        roughness: float = 0.5,
        metallic: float = 0.0,
        transmission: float = 0.0,
    ) -> Any:
        """Assigns explicit physical PBR material values to an object."""
        from shapeforge.pbr import PBRMaterial
        node = self.get_object(name)
        mat = PBRMaterial(
            name=f"{name}_material",
            base_color_hex=color_hex,
            roughness=roughness,
            metallic=metallic,
            transmission=transmission,
        )
        node.color = mat.base_color_hex
        node.roughness = mat.roughness
        node.metallic = mat.metallic
        node.metadata["transmission"] = mat.transmission
        return mat

    # ==========================================================================
    # Phase 5: Modifiers, Booleans & Parametric Replication
    # ==========================================================================

    def apply_bevel(
        self,
        name: str,
        radius: float,
        segments: int = 3,
    ) -> BevelModifierSpec:
        """Applies a safe chamfer/bevel to the object with automated overlap clamping."""
        node = self.get_object(name)
        if radius <= 0:
            raise InvalidGeometryError(f"Bevel radius must be positive, got {radius}")

        spec = BevelModifierSpec.create_safe(
            requested_radius=radius,
            dimensions=node.size,
            segments=segments,
        )
        node.bevel = spec
        return spec

    def boolean_cut(
        self,
        target_name: str,
        cutter_name: str,
        operation: str | BooleanOperationType = BooleanOperationType.DIFFERENCE,
        delete_cutter: bool = True,
    ) -> BooleanModifierSpec:
        """Applies a Constructive Solid Geometry operation (cutout, union, or intersect).

        When delete_cutter=True, the cutter object is removed from top-level scene rendering.
        """
        if target_name == cutter_name:
            raise DSLError("Cannot perform boolean operation between an object and itself.")

        target = self.get_object(target_name)
        cutter = self.get_object(cutter_name)

        if isinstance(operation, str):
            op_enum = BooleanOperationType(operation.lower())
        else:
            op_enum = operation

        spec = BooleanModifierSpec(
            operation=op_enum,
            cutter_name=cutter_name,
            delete_cutter=delete_cutter,
        )
        target.booleans.append(spec)

        if delete_cutter:
            cutter.is_cutter = True
            # Move from active objects to cutters pool
            if cutter_name in self._objects:
                del self._objects[cutter_name]
            self._cutters[cutter_name] = cutter

        return spec

    def boolean_union(
        self,
        target_name: str,
        second_name: str,
        delete_second: bool = True,
    ) -> BooleanModifierSpec:
        """Convenience helper joining two bodies into one composite mesh."""
        return self.boolean_cut(
            target_name=target_name,
            cutter_name=second_name,
            operation=BooleanOperationType.UNION,
            delete_cutter=delete_second,
        )

    def replicate_mirror(
        self,
        name: str,
        axis: str = "x",
        new_name: str | None = None,
    ) -> GeometryNode:
        """Clones an object and reflects its position across the specified axis ('x', 'y', or 'z')."""
        src = self.get_object(name)
        axis_lower = axis.lower()
        if axis_lower not in {"x", "y", "z"}:
            raise ValueError(f"Invalid mirror axis '{axis}'. Must be 'x', 'y', or 'z'.")

        target_name = new_name or f"{name}_mirror_{axis_lower}"
        self._ensure_unique_name(target_name)

        cloned = copy.deepcopy(src)
        cloned.name = target_name
        cloned.children = []

        px, py, pz = cloned.position
        rx, ry, rz = cloned.rotation

        if axis_lower == "x":
            cloned.position = (-px, py, pz)
            cloned.rotation = (rx, -ry, -rz)
        elif axis_lower == "y":
            cloned.position = (px, -py, pz)
            cloned.rotation = (-rx, ry, -rz)
        elif axis_lower == "z":
            cloned.position = (px, py, -pz)
            cloned.rotation = (-rx, -ry, rz)

        self._objects[target_name] = cloned
        return cloned

    def replicate_quad(
        self,
        template_name: str,
        offsets: tuple[float, float],
        base_name: str = "leg",
    ) -> list[GeometryNode]:
        """Generates 4 symmetrical copies around the origin (e.g., 4 legs for tables/chairs).

        Positions generated: (+dx, -dy), (-dx, -dy), (-dx, +dy), (+dx, +dy)
        """
        src = self.get_object(template_name)
        dx, dy = abs(offsets[0]), abs(offsets[1])
        _, _, pz = src.position

        quad_positions = [
            (f"{base_name}_front_right", (dx, -dy, pz)),
            (f"{base_name}_front_left", (-dx, -dy, pz)),
            (f"{base_name}_back_left", (-dx, dy, pz)),
            (f"{base_name}_back_right", (dx, dy, pz)),
        ]

        created: list[GeometryNode] = []
        for name, pos in quad_positions:
            self._ensure_unique_name(name)
            node = copy.deepcopy(src)
            node.name = name
            node.position = pos
            node.children = []
            self._objects[name] = node
            created.append(node)

        del self._objects[template_name]
        return created

    def replicate_linear(
        self,
        template_name: str,
        count: int,
        step: tuple[float, float, float],
        base_name: str,
    ) -> list[GeometryNode]:
        """Replicates an object linearly in an array (e.g., shelves, ladder steps, slats)."""
        if count < 1:
            raise ValueError(f"Replication count must be >= 1, got {count}")

        src = self.get_object(template_name)
        created: list[GeometryNode] = []
        px, py, pz = src.position
        dx, dy, dz = step

        for i in range(count):
            name = f"{base_name}_{i + 1}"
            self._ensure_unique_name(name)
            node = copy.deepcopy(src)
            node.name = name
            node.position = (px + dx * i, py + dy * i, pz + dz * i)
            node.children = []
            self._objects[name] = node
            created.append(node)

        return created

    def validate_mesh_sanity(self, name: str | None = None) -> tuple[bool, list[str]]:
        """Verifies geometric validity, non-empty dimensions, and safe bevel constraints."""
        targets = [self.get_object(name)] if name else list(self._objects.values())
        warnings: list[str] = []

        for node in targets:
            # Check dimensions
            if any(d <= 0 for d in node.size):
                warnings.append(f"Node '{node.name}' has non-positive dimension: {node.size}")

            # Check bevel clamping
            if node.bevel and node.bevel.clamped:
                warnings.append(
                    f"Node '{node.name}' bevel radius was clamped from {node.bevel.requested_radius}m "
                    f"to safe maximum {node.bevel.effective_radius:.4f}m."
                )

            # Check booleans
            for b_spec in node.booleans:
                cutter = self._cutters.get(b_spec.cutter_name) or self._objects.get(b_spec.cutter_name)
                if not cutter:
                    warnings.append(f"Node '{node.name}' references non-existent cutter '{b_spec.cutter_name}'.")

        is_sane = len(warnings) == 0
        return is_sane, warnings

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

    def _create_blender_mesh(self, scene: Any, node: GeometryNode) -> Any:
        """Constructs an individual mesh object using bmesh inside Blender."""
        mesh = bpy.data.meshes.new(f"{node.name}_mesh")
        bm = bmesh.new()

        if node.shape == PrimitiveShape.BOX:
            sx, sy, sz = node.size
            bmesh.ops.create_cube(bm, size=1.0)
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

        obj = bpy.data.objects.new(node.name, mesh)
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
        return obj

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
        all_nodes = {**self._objects, **self._cutters}

        # 1. Create meshes and objects for all nodes (including cutters)
        for name, node in all_nodes.items():
            blender_objs[name] = self._create_blender_mesh(scene, node)

        # 2. Apply Boolean modifiers before bevels so applied booleans are first in the stack.
        for name, node in self._objects.items():
            for b_spec in node.booleans:
                target_obj = blender_objs[name]
                cutter_obj = blender_objs.get(b_spec.cutter_name)
                if not cutter_obj:
                    continue

                mod = target_obj.modifiers.new(name=f"Bool_{b_spec.cutter_name}", type="BOOLEAN")
                mod.operation = b_spec.operation.value.upper()
                mod.object = cutter_obj

                if b_spec.delete_cutter:
                    # Apply modifier immediately and delete cutter mesh from scene
                    bpy.context.view_layer.objects.active = target_obj
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                    bpy.data.objects.remove(cutter_obj, do_unlink=True)
                    if b_spec.cutter_name in blender_objs:
                        del blender_objs[b_spec.cutter_name]

        # 3. Apply Bevel modifiers after booleans.
        for name, node in self._objects.items():
            if node.bevel and name in blender_objs:
                obj = blender_objs[name]
                mod = obj.modifiers.new(name="Bevel", type="BEVEL")
                mod.width = node.bevel.effective_radius
                mod.segments = node.bevel.segments
                mod.limit_method = "ANGLE"

        # 4. Apply PBR Materials with Linear RGB conversion
        for name, node in self._objects.items():
            if node.color and name in blender_objs:
                obj = blender_objs[name]
                mat = bpy.data.materials.new(name=f"{name}_mat")
                mat.use_nodes = True
                nodes = mat.node_tree.nodes
                bsdf = nodes.get("Principled BSDF")
                if bsdf:
                    from shapeforge.color import ColorConverter
                    linear_rgba = ColorConverter.hex_to_linear_rgba(node.color)
                    bsdf.inputs["Base Color"].default_value = linear_rgba
                    bsdf.inputs["Roughness"].default_value = node.roughness
                    bsdf.inputs["Metallic"].default_value = node.metallic
                    trans = node.metadata.get("transmission", 0.0)
                    if trans > 0.0:
                        if "Transmission Weight" in bsdf.inputs:
                            bsdf.inputs["Transmission Weight"].default_value = trans
                        elif "Transmission" in bsdf.inputs:
                            bsdf.inputs["Transmission"].default_value = trans
                obj.data.materials.append(mat)

        # 5. Establish hierarchy parenting
        ordered_names: list[str] = []
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visited or name not in self._objects:
                return
            parent_name = self._objects[name].parent
            if parent_name:
                visit(parent_name)
            visited.add(name)
            ordered_names.append(name)

        for name in self._objects:
            visit(name)

        for name in ordered_names:
            node = self._objects[name]
            if node.parent and node.parent in blender_objs:
                child_obj = blender_objs[name]
                parent_obj = blender_objs[node.parent]
                # Flush the depsgraph so both matrix_world values are current
                # (critical after prior parenting iterations mutated the graph).
                if hasattr(bpy.context.view_layer, "update"):
                    bpy.context.view_layer.update()
                desired_world_matrix = child_obj.matrix_world.copy()
                parent_world_matrix = parent_obj.matrix_world.copy()
                child_obj.parent = parent_obj
                child_obj.matrix_parent_inverse = parent_world_matrix.inverted()
                child_obj.matrix_world = desired_world_matrix

        return blender_objs

    def export_asset(
        self,
        output_path: str | Path,
        format_type: Any = "glb",
        apply_modifiers: bool = True,
    ) -> Path:
        """Packages and exports the active Blender scene to a verified 3D asset file."""
        from photo_to_3d.materials.exporter import ExportFormat, SceneExporter
        if isinstance(format_type, str):
            format_type = ExportFormat(format_type.lower())
        return SceneExporter.export(
            output_path=Path(output_path),
            format_type=format_type,
            apply_modifiers=apply_modifiers,
            export_materials=True,
        )

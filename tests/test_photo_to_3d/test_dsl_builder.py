"""Unit tests for the SceneBuilder Geometric DSL."""

import pytest

from photo_to_3d.dsl.builder import SceneBuilder
from photo_to_3d.dsl.elements import OriginMode
from photo_to_3d.dsl.errors import (
    DuplicateNameError,
    HierarchyCycleError,
    InvalidGeometryError,
    ObjectNotFoundError,
)
from photo_to_3d.models.common import PrimitiveShape
from shapeforge.scene_builder import SceneBuilder as ShapeForgeSceneBuilder


class TestSceneBuilderPrimitives:
    def test_shapeforge_is_canonical_scene_builder_boundary(self):
        assert ShapeForgeSceneBuilder is SceneBuilder

    def test_add_box_center_origin(self):
        builder = SceneBuilder()
        box = builder.add_box("cube", size=(2.0, 4.0, 6.0), position=(1.0, 2.0, 3.0), origin="center")

        assert box.name == "cube"
        assert box.shape == PrimitiveShape.BOX
        assert box.size == (2.0, 4.0, 6.0)
        assert box.position == (1.0, 2.0, 3.0)
        assert box.origin == OriginMode.CENTER

        bbox = box.get_bounding_box()
        assert bbox.center == (1.0, 2.0, 3.0)
        assert bbox.min_x == 0.0 and bbox.max_x == 2.0
        assert bbox.min_z == 0.0 and bbox.max_z == 6.0

    def test_add_box_bottom_origin(self):
        builder = SceneBuilder()
        box = builder.add_box("pedestal", size=(1.0, 1.0, 2.0), position=(0.0, 0.0, 0.0), origin="bottom")

        assert box.origin == OriginMode.BOTTOM
        bbox = box.get_bounding_box()
        # Bottom is at Z=0.0, top is at Z=2.0, center is at Z=1.0
        assert bbox.min_z == 0.0
        assert bbox.max_z == 2.0
        assert bbox.center == (0.0, 0.0, 1.0)

    def test_add_cylinder(self):
        builder = SceneBuilder()
        cyl = builder.add_cylinder("leg", radius=0.05, height=0.75, position=(0.5, 0.5, 0.0), origin="bottom")

        assert cyl.shape == PrimitiveShape.CYLINDER
        assert cyl.metadata["radius"] == 0.05
        assert cyl.metadata["height"] == 0.75
        bbox = cyl.get_bounding_box()
        assert bbox.min_z == 0.0
        assert bbox.max_z == 0.75

    def test_add_sphere(self):
        builder = SceneBuilder()
        sphere = builder.add_sphere("ball", radius=0.25, position=(0.0, 0.0, 1.0))

        assert sphere.shape == PrimitiveShape.SPHERE
        assert sphere.size == (0.5, 0.5, 0.5)
        bbox = sphere.get_bounding_box()
        assert bbox.min_z == 0.75
        assert bbox.max_z == 1.25

    def test_add_cone(self):
        builder = SceneBuilder()
        cone = builder.add_cone("roof", radius=1.0, height=1.5, origin="bottom")

        assert cone.shape == PrimitiveShape.CONE
        bbox = cone.get_bounding_box()
        assert bbox.dimensions[2] == 1.5


class TestSceneBuilderErrors:
    def test_duplicate_name_raises(self):
        builder = SceneBuilder()
        builder.add_box("leg", size=(0.1, 0.1, 0.5))

        with pytest.raises(DuplicateNameError) as exc:
            builder.add_box("leg", size=(0.1, 0.1, 0.5))
        assert "already exists" in str(exc.value)

    def test_invalid_box_dimensions_raises(self):
        builder = SceneBuilder()
        with pytest.raises(InvalidGeometryError):
            builder.add_box("bad_box", size=(1.0, -0.5, 1.0))

        with pytest.raises(InvalidGeometryError):
            builder.add_box("zero_box", size=(0.0, 1.0, 1.0))

    def test_invalid_cylinder_dimensions_raises(self):
        builder = SceneBuilder()
        with pytest.raises(InvalidGeometryError):
            builder.add_cylinder("bad_cyl", radius=-0.1, height=1.0)

    def test_object_not_found(self):
        builder = SceneBuilder()
        with pytest.raises(ObjectNotFoundError):
            builder.get_object("non_existent")


class TestSceneBuilderHierarchyAndAlignment:
    def test_set_parent_success(self):
        builder = SceneBuilder()
        parent = builder.add_box("table")
        child = builder.add_box("drawer", parent="table")

        assert child.parent == "table"
        assert "drawer" in parent.children

    def test_self_parent_cycle_raises(self):
        builder = SceneBuilder()
        builder.add_box("item")
        with pytest.raises(HierarchyCycleError):
            builder.set_parent("item", "item")

    def test_circular_parent_cycle_raises(self):
        builder = SceneBuilder()
        builder.add_box("A")
        builder.add_box("B", parent="A")
        builder.add_box("C", parent="B")

        # Attempting to make A a child of C (A -> B -> C -> A)
        with pytest.raises(HierarchyCycleError):
            builder.set_parent("A", "C")

    def test_snap_to_ground(self):
        builder = SceneBuilder()
        box = builder.add_box("floating", size=(1.0, 1.0, 1.0), position=(0.0, 0.0, 10.0), origin="center")
        assert box.get_bounding_box().min_z == 9.5

        builder.snap_to_ground("floating")
        bbox = box.get_bounding_box()
        assert bbox.min_z == 0.0
        assert bbox.max_z == 1.0

    def test_align_on_top_of(self):
        builder = SceneBuilder()
        # Legs: 0.8m height standing on ground
        builder.add_cylinder("leg", radius=0.04, height=0.8, position=(0, 0, 0), origin="bottom")
        # Tabletop: 0.05m thick, origin bottom
        tabletop = builder.add_box("top", size=(1.2, 0.8, 0.05), origin="bottom")

        builder.align_on_top_of(top_name="top", bottom_name="leg")
        assert tabletop.position[2] == 0.8
        assert pytest.approx(tabletop.get_bounding_box().min_z) == 0.8
        assert pytest.approx(tabletop.get_bounding_box().max_z) == 0.85

    def test_rotated_bounds_drive_grounding_and_alignment(self):
        builder = SceneBuilder()
        rotated = builder.add_box(
            "rotated",
            size=(2.0, 1.0, 1.0),
            position=(0.0, 0.0, 3.0),
            rotation=(0.0, 45.0, 0.0),
        )
        builder.snap_to_ground("rotated")
        assert pytest.approx(rotated.get_bounding_box().min_z) == 0.0

        support = builder.add_box("support", size=(1.0, 1.0, 1.0), origin="bottom")
        builder.align_on_top_of("rotated", "support")
        assert pytest.approx(rotated.get_bounding_box().min_z) == 1.0

    def test_scene_aggregate_bounding_box(self):
        builder = SceneBuilder()
        builder.add_box("leg1", size=(0.1, 0.1, 1.0), position=(-1.0, -1.0, 0.0), origin="bottom")
        builder.add_box("leg2", size=(0.1, 0.1, 1.0), position=(1.0, 1.0, 0.0), origin="bottom")

        bbox = builder.get_bounding_box()
        assert bbox.min_x == -1.05 and bbox.max_x == 1.05
        assert bbox.min_y == -1.05 and bbox.max_y == 1.05
        assert bbox.min_z == 0.0 and bbox.max_z == 1.0

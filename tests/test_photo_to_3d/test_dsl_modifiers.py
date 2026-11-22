"""Unit tests for Geometric DSL modifiers (safe bevels, booleans, and replicators)."""

import pytest

from photo_to_3d.dsl.builder import SceneBuilder
from photo_to_3d.dsl.elements import BooleanOperationType
from photo_to_3d.dsl.errors import (
    DSLError,
    DuplicateNameError,
    InvalidGeometryError,
    ObjectNotFoundError,
)


class TestBevelModifier:
    def test_apply_bevel_safe(self):
        builder = SceneBuilder()
        builder.add_box("slab", size=(1.0, 1.0, 0.2))  # min dim = 0.2, max safe = 0.095
        spec = builder.apply_bevel("slab", radius=0.02, segments=4)

        assert spec.requested_radius == 0.02
        assert spec.effective_radius == 0.02
        assert spec.clamped is False
        assert spec.segments == 4

    def test_apply_bevel_clamped(self):
        builder = SceneBuilder()
        # Plank thickness is 0.04m -> max safe radius is 0.04 / 2 * 0.95 = 0.019m
        builder.add_box("plank", size=(1.0, 0.2, 0.04))
        spec = builder.apply_bevel("plank", radius=0.1)  # 10cm requested on 4cm plank!

        assert spec.requested_radius == 0.1
        assert spec.clamped is True
        assert pytest.approx(spec.effective_radius, rel=1e-3) == 0.019
        assert spec.effective_radius < 0.02

    def test_apply_bevel_invalid_radius(self):
        builder = SceneBuilder()
        builder.add_box("cube", size=(1.0, 1.0, 1.0))
        with pytest.raises(InvalidGeometryError):
            builder.apply_bevel("cube", radius=-0.05)


class TestBooleanOperations:
    def test_boolean_cut_difference(self):
        builder = SceneBuilder()
        builder.add_box("tabletop", size=(1.2, 0.8, 0.05), origin="bottom")
        builder.add_cylinder("cable_hole", radius=0.03, height=0.1, position=(0.4, 0.2, 0.0))

        assert "cable_hole" in builder._objects
        spec = builder.boolean_cut("tabletop", "cable_hole", operation="difference", delete_cutter=True)

        assert spec.operation == BooleanOperationType.DIFFERENCE
        assert spec.cutter_name == "cable_hole"
        # Cutter should be unlinked from active rendered objects
        assert "cable_hole" not in builder._objects
        assert "cable_hole" in builder._cutters
        assert len(builder.get_object("tabletop").booleans) == 1

    def test_boolean_union(self):
        builder = SceneBuilder()
        builder.add_box("body", size=(1.0, 1.0, 1.0))
        builder.add_box("head", size=(0.5, 0.5, 0.5), position=(0, 0, 1.0))

        spec = builder.boolean_union("body", "head", delete_second=True)
        assert spec.operation == BooleanOperationType.UNION
        assert "head" not in builder._objects

    def test_boolean_self_raises(self):
        builder = SceneBuilder()
        builder.add_box("cube", size=(1.0, 1.0, 1.0))
        with pytest.raises(DSLError):
            builder.boolean_cut("cube", "cube")

    def test_boolean_nonexistent_target_raises(self):
        builder = SceneBuilder()
        builder.add_box("cutter", size=(0.1, 0.1, 0.1))
        with pytest.raises(ObjectNotFoundError):
            builder.boolean_cut("ghost_target", "cutter")


class TestReplicationUtilities:
    def test_replicate_mirror(self):
        builder = SceneBuilder()
        builder.add_cylinder("handle_left", radius=0.02, height=0.2, position=(-0.4, 0.1, 0.5), rotation=(0, 10, 0))

        mirrored = builder.replicate_mirror("handle_left", axis="x", new_name="handle_right")
        assert mirrored.name == "handle_right"
        assert mirrored.position == (0.4, 0.1, 0.5)
        assert mirrored.rotation == (0, -10, 0)
        assert "handle_right" in builder._objects

    def test_replicate_mirror_duplicate_name_raises(self):
        builder = SceneBuilder()
        builder.add_box("arm_left", size=(0.1, 0.1, 0.5), position=(-1, 0, 0))
        builder.add_box("arm_right", size=(0.1, 0.1, 0.5), position=(1, 0, 0))

        with pytest.raises(DuplicateNameError):
            builder.replicate_mirror("arm_left", axis="x", new_name="arm_right")

    def test_replicate_quad(self):
        builder = SceneBuilder()
        # Template leg at Z=0.0
        builder.add_cylinder("template_leg", radius=0.03, height=0.75, origin="bottom")
        legs = builder.replicate_quad("template_leg", offsets=(0.5, 0.3), base_name="table_leg")

        assert len(legs) == 4
        leg_names = [leg.name for leg in legs]
        assert "table_leg_front_right" in leg_names
        assert "table_leg_front_left" in leg_names
        assert "table_leg_back_left" in leg_names
        assert "table_leg_back_right" in leg_names
        assert len(builder.list_objects()) == 4
        with pytest.raises(ObjectNotFoundError):
            builder.get_object("template_leg")

        # Verify correct quadrant coordinates
        fr = builder.get_object("table_leg_front_right")
        assert fr.position[:2] == (0.5, -0.3)

        bl = builder.get_object("table_leg_back_left")
        assert bl.position[:2] == (-0.5, 0.3)

    def test_replicate_linear(self):
        builder = SceneBuilder()
        builder.add_box("shelf_template", size=(0.8, 0.3, 0.02), position=(0.0, 0.0, 0.2))
        shelves = builder.replicate_linear("shelf_template", count=3, step=(0.0, 0.0, 0.3), base_name="shelf")

        assert len(shelves) == 3
        assert shelves[0].position[2] == 0.2
        assert pytest.approx(shelves[1].position[2]) == 0.5
        assert pytest.approx(shelves[2].position[2]) == 0.8


class TestMeshSanityValidation:
    def test_validate_mesh_sanity_clean(self):
        builder = SceneBuilder()
        builder.add_box("clean_box", size=(1.0, 1.0, 1.0))
        is_sane, warnings = builder.validate_mesh_sanity()

        assert is_sane is True
        assert len(warnings) == 0

    def test_validate_mesh_sanity_reports_clamped_bevel(self):
        builder = SceneBuilder()
        builder.add_box("thin_plank", size=(1.0, 0.2, 0.02))
        builder.apply_bevel("thin_plank", radius=0.05)  # Will be clamped

        is_sane, warnings = builder.validate_mesh_sanity()
        assert is_sane is False
        assert len(warnings) == 1
        assert "bevel radius was clamped" in warnings[0]

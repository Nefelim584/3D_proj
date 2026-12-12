"""Volumetric collision checks between placed assembly meshes."""

from __future__ import annotations

import math
from typing import Any

import pytest

from shapeforge.assembly_collision import (
    Mat3,
    MeshCollisionError,
    MeshPose,
    Vec3,
    mesh_bounds_and_overlaps,
)
from shapeforge.part_operations import build_part_operations

_BOX_OUTLINE = [[0, 0], [1, 0], [1, 1], [0, 1]]
# Open on +Z: a U-shaped prong pair over a base slab, with a notch between.
_U_OUTLINE = [[0, 0], [1, 0], [1, 1], [0.75, 1], [0.75, 0.25], [0.25, 0.25], [0.25, 1], [0, 1]]
_IDENTITY: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _solid(outline: list[list[float]], size: Vec3) -> dict[str, Any]:
    """A closed prism from a real ShapeForge extrusion, scaled into its part box."""
    vertices, faces = build_part_operations([{"op": "extrude", "axis": "z", "outline": outline}])
    return {
        "vertices_m": [[x * size[0], y * size[1], z * size[2]] for x, y, z in vertices],
        "faces": faces,
    }


def _box(size: Vec3) -> dict[str, Any]:
    return _solid(_BOX_OUTLINE, size)


def _rotation_x(degrees: float) -> Mat3:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return ((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine))


def _rotation_z(degrees: float) -> Mat3:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0))


def _apply(matrix: Mat3, point: Vec3) -> Vec3:
    return tuple(
        matrix[row][0] * point[0] + matrix[row][1] * point[1] + matrix[row][2] * point[2]
        for row in range(3)
    )


def _world_bounds(
    size: Vec3, geometry: dict[str, Any], center: Vec3, matrix: Mat3,
) -> tuple[Vec3, Vec3]:
    points = []
    for vertex in geometry["vertices_m"]:
        local: Vec3 = (
            vertex[0] - size[0] / 2,
            vertex[1] - size[1] / 2,
            vertex[2] - size[2] / 2,
        )
        points.append(tuple(_apply(matrix, local)[axis] + center[axis] for axis in range(3)))
    return (
        tuple(min(point[axis] for point in points) for axis in range(3)),
        tuple(max(point[axis] for point in points) for axis in range(3)),
    )


def test_bounds_come_from_the_rotated_world_mesh_not_the_planned_box() -> None:
    size = (0.6, 0.2, 0.1)
    center = (1.0, -2.0, 0.5)
    pose = MeshPose("panel", center, _rotation_z(45.0))

    low, high = mesh_bounds_and_overlaps({"panel": size}, {"panel": _box(size)}, {"panel": pose})

    cosine, sine = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
    half_x = (size[0] / 2) * cosine + (size[1] / 2) * sine
    half_y = (size[0] / 2) * sine + (size[1] / 2) * cosine
    assert low == pytest.approx((center[0] - half_x, center[1] - half_y, center[2] - size[2] / 2))
    assert high == pytest.approx((center[0] + half_x, center[1] + half_y, center[2] + size[2] / 2))
    assert low[0] > center[0] - size[0] / 2  # not the unrotated box extent


def test_bounds_union_every_instance_transform() -> None:
    size = (0.4, 0.2, 0.1)
    geometry = _box(size)
    poses = {
        "left": MeshPose("plank", (-1.0, 0.0, 0.3), _rotation_x(30.0)),
        "right": MeshPose("plank", (1.0, 0.25, -0.2), _rotation_z(25.0)),
    }

    low, high = mesh_bounds_and_overlaps({"plank": size}, {"plank": geometry}, poses)

    expected = [_world_bounds(size, geometry, pose.center, pose.matrix) for pose in poses.values()]
    assert low == pytest.approx(tuple(min(box[0][axis] for box in expected) for axis in range(3)))
    assert high == pytest.approx(tuple(max(box[1][axis] for box in expected) for axis in range(3)))


def test_concave_design_bounds_follow_all_vertices_under_rotation() -> None:
    size = (1.0, 1.0, 0.2)
    geometry = _solid(_U_OUTLINE, size)
    center = (0.5, 0.5, 0.1)
    pose = MeshPose("cradle", center, _rotation_z(15.0))

    low, high = mesh_bounds_and_overlaps({"cradle": size}, {"cradle": geometry}, {"cradle": pose})

    expected_low, expected_high = _world_bounds(size, geometry, center, pose.matrix)
    assert low == pytest.approx(expected_low)
    assert high == pytest.approx(expected_high)


def test_stacked_parts_that_share_a_face_are_not_a_collision() -> None:
    sizes = {"base": (0.4, 0.2, 0.1), "pad": (0.2, 0.2, 0.1)}
    geometries = {"base": _box(sizes["base"]), "pad": _box(sizes["pad"])}
    poses = {
        "base": MeshPose("base", (0.0, 0.0, 0.05), _IDENTITY),
        "pad": MeshPose("pad", (0.0, 0.0, 0.15), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.2, -0.1, 0.0))
    assert high == pytest.approx((0.2, 0.1, 0.2))


def test_meshes_separated_while_their_boxes_overlap_are_allowed() -> None:
    # The block floats inside the U's notch: every bounding box overlaps, yet
    # the solids never meet.
    sizes = {"u": (1.0, 1.0, 1.0), "block": (0.4, 0.4, 0.4)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "block": _box(sizes["block"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "block": MeshPose("block", (0.0, 0.1, 0.5), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.5, -0.5, 0.0))
    assert high == pytest.approx((0.5, 0.5, 1.0))


def test_wall_contact_inside_overlapping_boxes_is_allowed() -> None:
    # The block exactly spans the notch width, so it touches both prong walls
    # along faces while its bounding box overlaps the U's box on every axis.
    sizes = {"u": (1.0, 1.0, 1.0), "block": (0.5, 0.4, 0.4)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "block": _box(sizes["block"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "block": MeshPose("block", (0.0, 0.15, 0.5), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.5, -0.5, 0.0))
    assert high == pytest.approx((0.5, 0.5, 1.0))


def test_a_shallow_overlap_within_contact_noise_is_still_a_collision() -> None:
    sizes = {"base": (0.4, 0.2, 0.1), "pad": (0.2, 0.2, 0.1)}
    geometries = {"base": _box(sizes["base"]), "pad": _box(sizes["pad"])}
    poses = {
        "base": MeshPose("base", (0.0, 0.0, 0.05), _IDENTITY),
        "pad": MeshPose("pad", (0.0, 0.0, 0.15 - 1e-6), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError) as caught:
        mesh_bounds_and_overlaps(sizes, geometries, poses)

    message = str(caught.value)
    assert "interpenetrate" in message
    assert "'base'" in message and "'pad'" in message


def test_rotated_crossings_are_rejected() -> None:
    sizes = {"bar": (0.6, 0.06, 0.06)}
    geometries = {"bar": _box(sizes["bar"])}
    poses = {
        "one": MeshPose("bar", (0.0, 0.0, 0.5), _IDENTITY),
        "two": MeshPose("bar", (0.0, 0.0, 0.5), _rotation_z(45.0)),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps(sizes, geometries, poses)


def test_contained_solid_is_rejected_and_names_both_instances() -> None:
    sizes = {"shell": (0.6, 0.6, 0.6), "core": (0.2, 0.2, 0.2)}
    geometries = {"shell": _box(sizes["shell"]), "core": _box(sizes["core"])}
    poses = {
        "shell": MeshPose("shell", (0.0, 0.0, 0.0), _IDENTITY),
        "core": MeshPose("core", (0.0, 0.0, 0.0), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError) as caught:
        mesh_bounds_and_overlaps(sizes, geometries, poses)

    message = str(caught.value)
    assert "interpenetrate" in message
    assert "'shell'" in message and "'core'" in message


def test_coincident_copies_of_one_design_are_rejected() -> None:
    size = (0.2, 0.2, 0.2)
    poses = {
        "first": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
        "second": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps({"cube": size}, {"cube": _box(size)}, poses)


def test_tiny_coincident_solids_are_still_rejected() -> None:
    # A relative threshold must not swallow a real overlap just because the
    # design is small: an absolute volume floor would pass this pair.
    size = (1e-4, 1e-4, 1e-4)
    poses = {
        "first": MeshPose("bead", (0.0, 0.0, 0.0), _IDENTITY),
        "second": MeshPose("bead", (0.0, 0.0, 0.0), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps({"bead": size}, {"bead": _box(size)}, poses)


def test_concave_disconnected_intersection_is_rejected() -> None:
    # A bar across both prongs meets the U in two disconnected regions; volume
    # alone must still reject it.
    sizes = {"u": (1.0, 1.0, 1.0), "bar": (1.2, 0.1, 0.1)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "bar": _box(sizes["bar"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "bar": MeshPose("bar", (0.0, 0.1, 0.5), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="interpenetrate"):
        mesh_bounds_and_overlaps(sizes, geometries, poses)


def test_a_bar_crossing_the_notch_only_is_allowed() -> None:
    sizes = {"u": (1.0, 1.0, 1.0), "bar": (0.4, 0.1, 0.1)}
    geometries = {"u": _solid(_U_OUTLINE, sizes["u"]), "bar": _box(sizes["bar"])}
    poses = {
        "u": MeshPose("u", (0.0, 0.0, 0.5), _IDENTITY),
        "bar": MeshPose("bar", (0.0, -0.1, 0.5), _IDENTITY),
    }

    low, high = mesh_bounds_and_overlaps(sizes, geometries, poses)

    assert low == pytest.approx((-0.5, -0.5, 0.0))
    assert high == pytest.approx((0.5, 0.5, 1.0))


def test_missing_geometry_names_the_design() -> None:
    size = (0.2, 0.2, 0.2)

    with pytest.raises(MeshCollisionError, match="'ghost'"):
        mesh_bounds_and_overlaps({"ghost": size}, {}, {"ghost": MeshPose("ghost", (0, 0, 0), _IDENTITY)})


def test_an_open_surface_is_reported_without_a_box_fallback() -> None:
    # A2 validates meshes before composition, so a broken mesh can only reach
    # here by bypassing that path; the kernel error must surface as a collision
    # error instead of a silent approximation.
    size = (0.2, 0.2, 0.2)
    open_geometry = _box(size)
    open_geometry["faces"] = open_geometry["faces"][:-1]
    poses = {
        "first": MeshPose("cube", (0.0, 0.0, 0.1), _IDENTITY),
        "second": MeshPose("cube", (0.1, 0.0, 0.1), _IDENTITY),
    }

    with pytest.raises(MeshCollisionError, match="closed"):
        mesh_bounds_and_overlaps({"cube": size}, {"cube": open_geometry}, poses)

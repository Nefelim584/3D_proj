"""F18: bounded arrays, exact counts and deterministic surface scatter."""

import math

import pytest
from pydantic import ValidationError

from shapeforge.face_mesh import Solid
from shapeforge.patterns import (
    GridLayout,
    LinearLayout,
    PathLayout,
    Pattern,
    Pose,
    RadialLayout,
    ScatterLayout,
)

QUARTER = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]  # local +X -> world +Y, local +Y -> world -X


def pattern(**layout):
    return Pattern.model_validate({"layout": layout})


def translations(poses):
    return [pose[1] for pose in poses]


def same_points(actual, expected, tol=1e-9):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert len(got) == len(want) == 3
        assert all(abs(a - b) <= tol for a, b in zip(got, want, strict=True)), (actual, expected)


def columns(rotation):
    return [tuple(rotation[row][column] for row in range(3)) for column in range(3)]


def check_pose(pose: Pose) -> None:
    rotation, _ = pose
    basis = columns(rotation)
    for i in range(3):
        assert math.isclose(math.hypot(*basis[i]), 1.0, abs_tol=1e-12)
        for j in range(i + 1, 3):
            assert math.isclose(math.fsum(a * b for a, b in zip(basis[i], basis[j], strict=True)),
                                0.0, abs_tol=1e-12)
    cross = (basis[0][1] * basis[1][2] - basis[0][2] * basis[1][1],
             basis[0][2] * basis[1][0] - basis[0][0] * basis[1][2],
             basis[0][0] * basis[1][1] - basis[0][1] * basis[1][0])
    same_points([cross], [basis[2]], tol=1e-12)


def sheet() -> Solid:
    """Unit square on z=0 as two triangles, plus a small labelled patch."""

    vertices = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    faces = [(0, 1, 2), (0, 2, 3)]
    return Solid(vertices, faces, ["top", "top"])


def cube() -> Solid:
    vertices = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return Solid(vertices, faces, ["bottom", "bottom", "top", "top"] + ["wall"] * 8)


# --------------------------------------------------------------------------- linear


def test_linear_count_outranks_pitch_and_keeps_the_authored_zero():
    array = pattern(kind="linear", origin_m=[.1, .2, .3], count=2, pitch_m=.05, range_m=[0, .2])
    assert isinstance(array.layout, LinearLayout)
    assert array.count() == 2
    same_points(translations(array.poses()), [(.1, .2, .3), (.15, .2, .3)])


def test_linear_range_distributes_the_count_inclusively_with_margins():
    array = pattern(kind="linear", count=3, range_m=[0, .2], margin_m=.02)
    same_points(translations(array.poses()), [(.02, 0, 0), (.1, 0, 0), (.18, 0, 0)])


def test_linear_pitch_derives_the_count_from_the_trimmed_range():
    array = pattern(kind="linear", pitch_m=.05, range_m=[0, .2], margin_m=.01)
    assert array.count() == 4
    same_points(translations(array.poses()), [(.01, 0, 0), (.06, 0, 0), (.11, 0, 0), (.16, 0, 0)])


def test_exclusions_shrink_count_and_never_shift_the_remaining_stations():
    array = pattern(kind="linear", count=4, pitch_m=.05, exclude=[0, 3])
    assert array.count() == 2 == len(array.poses())
    same_points(translations(array.poses()), [(.05, 0, 0), (.1, 0, 0)])
    with pytest.raises(ValidationError, match="outside 0..3"):
        pattern(kind="linear", count=4, pitch_m=.05, exclude=[4])
    with pytest.raises(ValidationError, match="every element"):
        pattern(kind="linear", count=2, pitch_m=.05, exclude=[0, 1])


def test_linear_axis_is_a_basis_column_not_a_world_axis():
    array = pattern(kind="linear", axis="y", count=2, pitch_m=.1, basis=QUARTER)
    rotation, first = array.poses()[0]
    assert first == (0, 0, 0)
    assert rotation == ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    same_points(translations(array.poses()), [(0, 0, 0), (-.1, 0, 0)])


# --------------------------------------------------------------------------- radial


def test_full_radial_sweep_closes_without_a_duplicate_at_360():
    array = pattern(kind="radial", count=12)
    assert isinstance(array.layout, RadialLayout)
    poses = array.poses()
    assert array.count() == 12 == len(poses)
    angles = [math.degrees(math.atan2(rotation[1][0], rotation[0][0])) % 360
              for rotation, _ in poses]
    assert angles == pytest.approx([index * 30 for index in range(12)])
    assert all(not math.isclose(angle, 360, abs_tol=1e-9) for angle in angles)


def test_partial_radial_sweep_keeps_the_last_element():
    array = pattern(kind="radial", count=3, sweep_deg=180)
    angles = [math.degrees(math.atan2(rotation[1][0], rotation[0][0])) for rotation, _ in array.poses()]
    assert angles == pytest.approx([0, 90, 180])


def test_radial_pitch_and_count_must_agree_on_a_closed_circle():
    assert pattern(kind="radial", count=12, pitch_deg=30).count() == 12
    assert pattern(kind="radial", pitch_deg=45).count() == 8
    with pytest.raises(ValidationError, match="count \\* pitch_deg == 360"):
        pattern(kind="radial", count=5, pitch_deg=30)
    with pytest.raises(ValidationError, match="pitch_deg must divide 360"):
        pattern(kind="radial", pitch_deg=7)


def test_radial_origin_orbits_the_center():
    array = pattern(kind="radial", count=4, origin_m=[.3, 0, 0])
    same_points(translations(array.poses()), [(.3, 0, 0), (0, .3, 0), (-.3, 0, 0), (0, -.3, 0)])
    centered = pattern(kind="radial", count=4, origin_m=[.3, 0, 0], center_m=[.3, 0, 0])
    same_points(translations(centered.poses()), [(.3, 0, 0)] * 4)


def test_radial_negative_sweep_runs_the_other_way():
    array = pattern(kind="radial", count=3, sweep_deg=-180)
    angles = [math.degrees(math.atan2(rotation[1][0], rotation[0][0])) for rotation, _ in array.poses()]
    assert angles == pytest.approx([0, -90, -180])


# --------------------------------------------------------------------------- grid


def test_grid_count_is_the_product_and_exclusions_are_indices():
    array = pattern(kind="grid", count_u=2, count_v=3, pitch_u_m=.1, pitch_v_m=.2)
    assert isinstance(array.layout, GridLayout)
    assert array.count() == 6 == len(array.poses())
    same_points(translations(array.poses()),
                [(0, 0, 0), (0, .2, 0), (0, .4, 0), (.1, 0, 0), (.1, .2, 0), (.1, .4, 0)])
    trimmed = pattern(kind="grid", count_u=2, count_v=2, pitch_u_m=.1, pitch_v_m=.1, exclude=[1, 2])
    assert trimmed.count() == 2
    same_points(translations(trimmed.poses()), [(0, 0, 0), (.1, .1, 0)])


def test_grid_ranges_spread_each_axis_and_basis_orients_the_plane():
    array = pattern(kind="grid", count_u=2, count_v=2, range_u_m=[0, .2], range_v_m=[0, .4],
                    basis=QUARTER)
    # QUARTER: local +X is world +Y and local +Y is world -X.
    same_points(translations(array.poses()),
                [(0, 0, 0), (-.4, 0, 0), (0, .2, 0), (-.4, .2, 0)])


# --------------------------------------------------------------------------- path


def bent() -> list[list[float]]:
    return [[0, 0, 0], [.3, 0, 0], [.3, .4, 0]]


def test_path_spaces_by_arc_length_across_a_bend():
    array = pattern(kind="path", points_m=bent(), count=3)
    assert isinstance(array.layout, PathLayout)
    poses = array.poses()
    assert array.count() == 3 == len(poses)
    same_points(translations(poses), [(0, 0, 0), (.3, .05, 0), (.3, .4, 0)])
    # The middle element has turned onto the second segment: local +X is the tangent.
    assert columns(poses[1][0])[0] == pytest.approx((0, 1, 0))


def test_path_closed_seam_is_not_duplicated():
    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    array = pattern(kind="path", points_m=square, closed=True, count=4)
    poses = array.poses()
    assert array.count() == 4
    # Four stations on a length-4 square: each corner once, never the seam twice.
    same_points(translations(poses), [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    assert all(math.dist(pose[1], (0, 0, 0)) > 1e-9 for pose in poses[1:])


def test_path_margin_trims_by_arc_length_and_pitch_derives_the_count():
    line = [[0, 0, 0], [1, 0, 0]]
    array = pattern(kind="path", points_m=line, count=3, margin_m=.1)
    same_points(translations(array.poses()), [(.1, 0, 0), (.5, 0, 0), (.9, 0, 0)])
    derived = pattern(kind="path", points_m=line, pitch_m=.25, margin_m=.1)
    assert derived.count() == 4
    with pytest.raises(ValidationError, match="pitch_m must divide the closed path length"):
        pattern(kind="path", points_m=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], closed=True, pitch_m=.5)


def test_path_frame_keeps_the_tangent_on_local_x_and_projects_the_up_reference():
    array = pattern(kind="path", points_m=[[0, 0, 0], [0, 0, 1]], count=2)
    rotation, point = array.poses()[1]
    same_points([point], [(0, 0, 1)])
    x_axis, y_axis, z_axis = columns(rotation)
    same_points([x_axis], [(0, 0, 1)])  # local X is the tangent
    same_points([z_axis], [(0, 1, 0)])  # basis Z is parallel, so basis Y is used
    same_points([y_axis], [(1, 0, 0)])  # right-handed: z x tangent


# --------------------------------------------------------------------------- pose contract


def test_every_pose_is_a_proper_right_handed_transform():
    arrays = [
        pattern(kind="linear", count=2, pitch_m=.1, basis=QUARTER),
        pattern(kind="radial", count=3, start_deg=17),
        pattern(kind="grid", count_u=2, count_v=2, pitch_u_m=.1, pitch_v_m=.1),
        pattern(kind="path", points_m=bent(), count=3),
        pattern(kind="scatter", labels=["top"], count=2, seed=3),
    ]
    for array in arrays:
        for pose in array.poses(surface=sheet() if isinstance(array.layout, ScatterLayout) else None):
            check_pose(pose)


# --------------------------------------------------------------------------- bounds


def test_array_cap_and_no_fit_are_rejected_before_generation():
    with pytest.raises(ValidationError, match="less than or equal to 10000"):
        pattern(kind="linear", count=10_001, pitch_m=.001)
    with pytest.raises(ValidationError, match="exceed the 10000 array cap"):
        pattern(kind="linear", pitch_m=.01, range_m=[0, 1_000])
    with pytest.raises(ValidationError, match="count needs pitch_m or range_m"):
        pattern(kind="linear", count=3)
    with pytest.raises(ValidationError, match="pitch_deg must divide 360"):
        pattern(kind="radial", pitch_deg=7)
    with pytest.raises(ValidationError, match="grid axis v: count needs pitch or range"):
        pattern(kind="grid", count_u=2, pitch_u_m=.1, count_v=2)
    with pytest.raises(ValidationError, match="grid axis u: pitch needs range"):
        pattern(kind="grid", pitch_u_m=.1, count_v=2, pitch_v_m=.1)


def test_strict_wire_rejects_unknown_fields_kinds_and_improper_bases():
    with pytest.raises(ValidationError):
        Pattern.model_validate({"layout": {"kind": "linear", "count": 2, "pitch_m": .1, "twist": 1}})
    with pytest.raises(ValidationError):
        Pattern.model_validate({"layout": {"kind": "spiral"}})
    with pytest.raises(ValidationError, match="unit vector"):
        pattern(kind="linear", count=2, pitch_m=.1, basis=[[2, 0, 0], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValidationError, match="right-handed"):
        pattern(kind="linear", count=2, pitch_m=.1, basis=[[1, 0, 0], [0, -1, 0], [0, 0, 1]])
    with pytest.raises(ValidationError, match="mutually perpendicular"):
        pattern(kind="linear", count=2, pitch_m=.1, basis=[[1, 0, 0], [1, 0, 0], [0, 0, 1]])


# --------------------------------------------------------------------------- scatter


def scatter(**layout):
    return pattern(kind="scatter", labels=["top"], seed=7, **layout)


def test_scatter_is_deterministic_for_a_seed_and_moves_with_it():
    array = scatter(count=12, min_distance_m=.05)
    first = array.poses(surface=sheet())
    assert array.count() == 12 == len(first)
    assert first == array.poses(surface=sheet())
    assert first != pattern(kind="scatter", labels=["top"], count=12, min_distance_m=.05,
                            seed=8).poses(surface=sheet())


def test_scatter_respects_minimum_distance_between_kept_sites():
    poses = scatter(count=5, min_distance_m=.24).poses(surface=sheet())
    points = translations(poses)
    assert all(math.dist(points[i], points[j]) >= .24 - 1e-12
               for i in range(len(points)) for j in range(i + 1, len(points)))


def test_scatter_avoids_contact_zones_and_keeps_the_count():
    contacts = [(.5, .5, 0)]
    poses = scatter(count=8, contact_clearance_m=.25).poses(surface=sheet(), contacts=contacts)
    assert len(poses) == 8
    assert all(math.dist(point, contacts[0]) > .25 for point in translations(poses))
    for rotation, _ in poses:
        assert columns(rotation)[2] == pytest.approx((0, 0, 1))


def test_scatter_area_weighting_biases_sites_to_larger_faces():
    # One triangle covers 98.9% of the labelled area, the other 1.1%.
    vertices = [(0.1, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0),
                (0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)]
    faces = [(0, 1, 2), (3, 4, 5)]
    solid = Solid(vertices, faces, ["top", "top"])

    def large_fraction(weighted):
        points = translations(pattern(kind="scatter", labels=["top"], count=400, seed=5,
                                      area_weighted=weighted).poses(surface=solid))
        return sum(point[0] > .1 for point in points) / len(points)

    assert large_fraction(True) > .95
    assert .4 < large_fraction(False) < .6


def test_scatter_region_mask_crops_sites_and_excluded_labels_are_unused():
    masked = scatter(count=6, within_m=[[0, .5], [0, 1], [0, 1]]).poses(surface=sheet())
    assert all(point[0] <= .5 + 1e-12 for point in translations(masked))
    with pytest.raises(ValueError, match="placed .* of 6 sites"):
        scatter(count=6, within_m=[[0, 1e-6], [0, 1], [0, 1]]).poses(surface=sheet())
    only = pattern(kind="scatter", labels=["top", "wall"], exclude_labels=["wall"], count=3,
                   seed=2).poses(surface=cube())
    assert all(columns(rotation)[2] == pytest.approx((0, 0, 1)) for rotation, _ in only)
    with pytest.raises(ValidationError, match="exclusions remove every label"):
        pattern(kind="scatter", labels=["top"], exclude_labels=["top"], count=1)


def test_forbidden_stripe_excludes_sites_even_after_jitter():
    mask = [[.2, .8], [-1., 2.], [-1., 1.]]
    sites = scatter(count=64, forbidden_m=[mask], jitter_m=.08).poses(surface=sheet())
    assert all(x < .2 or x > .8 for x, _, _ in translations(sites))


def test_scatter_reserves_the_whole_transformed_element_after_jitter():
    sites = scatter(count=6, jitter_m=.02, within_m=[[0., .4], [0., 1.], [-1., 1.]],
                    forbidden_m=[[[.45, .55], [-1., 2.], [-1., 1.]]])
    assert all(x < .45 for x, _, _ in translations(sites.poses(surface=sheet())))
    # Every pivot is outside the stripe, but every unit cube cuts through it.
    with pytest.raises(ValueError, match="placed 0 of 6 sites"):
        sites.poses(surface=sheet(), prototype=cube().vertices)
    with pytest.raises(ValueError, match="placed 0 of 6 sites"):
        scatter(count=6).poses(surface=sheet(), contacts=[(1., 1., 0.)], prototype=cube().vertices)


def test_tiny_pitch_is_rejected_without_overflow_or_expansion():
    with pytest.raises(ValidationError, match="pitch"):
        pattern(kind="linear", range_m=[0., 1.], pitch_m=1e-320)
    with pytest.raises(ValidationError, match="pitch"):
        pattern(kind="radial", pitch_deg=1e-320)


def test_scatter_jitter_stays_on_the_sampled_surface():
    poses = scatter(count=6, jitter_m=.02).poses(surface=sheet())
    assert all(abs(point[2]) <= 1e-12 for point in translations(poses))
    assert all(-1e-12 <= point[0] <= 1 + 1e-12 and -1e-12 <= point[1] <= 1 + 1e-12
               for point in translations(poses))
    assert poses != scatter(count=6).poses(surface=sheet())


def test_scatter_reports_an_impossible_layout_instead_of_a_short_array():
    array = scatter(count=30, min_distance_m=.5)
    assert array.count() == 30
    with pytest.raises(ValueError, match="placed .* of 30 sites"):
        array.poses(surface=sheet())


def test_scatter_needs_a_surface_and_other_layouts_reject_one():
    with pytest.raises(ValueError, match="needs a surface Solid"):
        scatter(count=2).poses()
    with pytest.raises(ValueError, match="surface applies to scatter layouts only"):
        pattern(kind="linear", count=2, pitch_m=.1).poses(surface=sheet())
    with pytest.raises(ValueError, match="contacts apply to scatter layouts only"):
        pattern(kind="linear", count=2, pitch_m=.1).poses(contacts=[(0, 0, 0)])
    with pytest.raises(ValueError, match="has no faces"):
        scatter(count=1).poses(surface=Solid([(0, 0, 0)], [], []))
    with pytest.raises(ValueError, match="no faces"):
        pattern(kind="scatter", labels=["cap:top"], count=1).poses(surface=sheet())
    with pytest.raises(ValueError, match="nonzero-area faces"):
        pattern(kind="scatter", labels=["top"], count=1).poses(
            surface=Solid([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1, 2)], ["top"]))


def test_scatter_is_capped_and_validates_its_wire_fields():
    with pytest.raises(ValidationError, match="less than or equal to 10000"):
        pattern(kind="scatter", labels=["top"], count=10_001)
    with pytest.raises(ValidationError, match="labels repeat"):
        pattern(kind="scatter", labels=["top", "top"], count=1)
    with pytest.raises(ValidationError, match="within_m"):
        pattern(kind="scatter", labels=["top"], count=1, within_m=[[0, 0], [0, 1], [0, 1]])
    with pytest.raises(ValidationError):
        pattern(kind="scatter", labels=["top"], count=0)

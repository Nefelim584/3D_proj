import math
from collections import Counter

import pytest

from shapeforge.geometry import Mesh, polygon_area
from shapeforge.mesh_spec import fit_solid_to_unit_box, validate_part_anchors, validate_solid_mesh
from shapeforge.part_operations import (
    MAX_TRIANGLES,
    MAX_VERTICES,
    PartOperationsError,
    build_part_operations,
)

SQUARE = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
TRIANGLE = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
L_SHAPE = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.4], [0.4, 0.4], [0.4, 1.0], [0.0, 1.0]]
U_SHAPE = [
    [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.7, 1.0],
    [0.7, 0.3], [0.3, 0.3], [0.3, 1.0], [0.0, 1.0],
]


def _extrude(outline, axis="z"):
    return {"op": "extrude", "axis": axis, "outline": outline}


def _revolve(profile, axis="z", segments=16):
    return {"op": "revolve", "axis": axis, "profile": profile, "segments": segments}


def _volume(vertices, faces):
    return Mesh(list(vertices), [tuple(face) for face in faces]).volume()


def _assert_closed(vertices, faces):
    assert isinstance(vertices, tuple)
    assert isinstance(faces, tuple)
    assert all(isinstance(face, tuple) and len(face) == 3 for face in faces)
    assert len(vertices) <= MAX_VERTICES
    assert len(faces) <= MAX_TRIANGLES
    for vertex in vertices:
        assert all(0.0 <= coordinate <= 1.0 for coordinate in vertex)

    directed: Counter[tuple[int, int]] = Counter()
    for a, b, c in faces:
        assert len({a, b, c}) == 3
        directed[(a, b)] += 1
        directed[(b, c)] += 1
        directed[(c, a)] += 1
    for edge, count in directed.items():
        assert count == 1, f"directed edge {edge} is used {count} times"
        assert directed[(edge[1], edge[0])] == 1, f"edge {edge} has no opposite"
    assert _volume(vertices, faces) > 0


def _regular_polygon(count, radius=0.49):
    return [
        [
            0.5 + radius * math.cos(2 * math.pi * index / count),
            0.5 + radius * math.sin(2 * math.pi * index / count),
        ]
        for index in range(count)
    ]


def test_concave_extrude_fills_caps_and_keeps_volume():
    vertices, faces = build_part_operations([_extrude(L_SHAPE)])
    _assert_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(0.64)
    assert (len(vertices), len(faces)) == (12, 20)

    vertices, faces = build_part_operations([_extrude(U_SHAPE)])
    _assert_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(0.72)
    assert len(vertices) == 16 and len(faces) == 28

    star = [
        (
            0.5 + (0.49 if index % 2 == 0 else 0.2) * math.cos(math.pi / 2 + 2 * math.pi * index / 10),
            0.5 + (0.49 if index % 2 == 0 else 0.2) * math.sin(math.pi / 2 + 2 * math.pi * index / 10),
        )
        for index in range(10)
    ]
    vertices, faces = build_part_operations([_extrude(star)])
    _assert_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(polygon_area(star))


def test_collinear_outline_points_are_normalized():
    with_midpoint = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    vertices, faces = build_part_operations([_extrude(with_midpoint)])
    assert (len(vertices), len(faces)) == (8, 12)
    assert _volume(vertices, faces) == pytest.approx(1.0)


def test_triangle_extrude_has_triangular_caps():
    vertices, faces = build_part_operations([_extrude(TRIANGLE)])
    _assert_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (6, 8)
    assert _volume(vertices, faces) == pytest.approx(0.5)


def test_explicitly_closed_outline_and_clockwise_winding_are_accepted():
    closed = [*SQUARE, SQUARE[0]]
    vertices, faces = build_part_operations([_extrude(closed)])
    assert (len(vertices), len(faces)) == (8, 12)
    assert _volume(vertices, faces) == pytest.approx(1.0)

    clockwise = list(reversed(SQUARE))
    vertices, faces = build_part_operations([_extrude(clockwise)])
    assert _volume(vertices, faces) == pytest.approx(1.0)

    vertices, faces = build_part_operations([_extrude(clockwise), {"op": "bevel", "amount": 0.02}])
    _assert_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(0.9984213333333333)


@pytest.mark.parametrize(
    ("axis", "maximum"),
    [
        ("z", (0.6, 0.4, 1.0)),
        ("x", (1.0, 0.6, 0.4)),
        ("y", (0.4, 1.0, 0.6)),
    ],
)
def test_extrude_axis_cycles_planar_coordinates(axis, maximum):
    outline = [[0.0, 0.0], [0.6, 0.0], [0.6, 0.4], [0.0, 0.4]]
    vertices, faces = build_part_operations([_extrude(outline, axis)])
    _assert_closed(vertices, faces)
    assert max(coordinate for vertex in vertices for coordinate in vertex) == pytest.approx(1.0)
    assert tuple(max(vertex[index] for vertex in vertices) for index in range(3)) == pytest.approx(maximum)
    assert _volume(vertices, faces) == pytest.approx(0.24)


def test_revolve_cylinder_has_real_caps():
    segments = 16
    profile = [[0.25, 0.0], [0.25, 0.5], [0.25, 1.0]]
    vertices, faces = build_part_operations([_revolve(profile, segments=segments)])
    _assert_closed(vertices, faces)
    area = 0.5 * segments * 0.5**2 * math.sin(2 * math.pi / segments)
    assert _volume(vertices, faces) == pytest.approx(area)
    assert (len(vertices), len(faces)) == (segments * 3 + 2, 2 * segments * 3)


@pytest.mark.parametrize(("axis", "axial", "radial"), [("x", 0, 1), ("y", 1, 2), ("z", 2, 0)])
def test_revolve_centers_the_taper_on_the_requested_axis(axis, axial, radial):
    profile = [[2, 0], [1, 1]]
    vertices, faces = build_part_operations([_revolve(profile, axis=axis, segments=8)])
    _assert_closed(vertices, faces)
    top = [v[radial] for v in vertices if v[axial] == 1]
    assert (min(top), max(top)) == (0.25, 0.75)


def test_revolve_fits_to_the_envelope_without_losing_profile_ratios():
    vertices, faces = build_part_operations([_revolve([[.03, -3], [.03, -2], [.015, -1]], segments=8)])
    _assert_closed(vertices, faces)
    assert {z for _, _, z in vertices} == {0.0, 0.5, 1.0}
    assert max(x for x, _, z in vertices if z == 0) == 1.0
    assert max(x for x, _, z in vertices if z == 1) == 0.75


def test_bevel_chamfers_both_caps_and_preserves_the_straight_band():
    amount = 0.02
    vertices, faces = build_part_operations([_extrude(SQUARE), {"op": "bevel", "amount": amount}])
    _assert_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (16, 28)

    inner = 1.0 - 2 * amount
    cap = amount / 3 * (inner**2 + inner + 1.0)
    assert _volume(vertices, faces) == pytest.approx(inner + 2 * cap)
    assert min(vertex[0] for vertex in vertices) == 0.0
    assert max(vertex[0] for vertex in vertices) == 1.0
    assert min(vertex[1] for vertex in vertices) == 0.0
    assert max(vertex[1] for vertex in vertices) == 1.0

    bottom = {(round(x, 9), round(y, 9)) for x, y, z in vertices if z == 0.0}
    assert bottom == {(0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)}


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_bevel_uses_the_same_cyclic_axis_mapping(axis):
    vertices, faces = build_part_operations([_extrude(SQUARE, axis), {"op": "bevel", "amount": 0.02}])
    _assert_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (16, 28)
    assert _volume(vertices, faces) == pytest.approx(0.9984213333333333)


def test_bevel_rejects_concave_outline_and_infeasible_amounts():
    with pytest.raises(PartOperationsError, match="convex"):
        build_part_operations([_extrude(L_SHAPE), {"op": "bevel", "amount": 0.02}])

    # The right triangle's inradius is about 0.293; a 0.30 chamfer has no
    # inward offset region even though its three offset lines intersect.
    with pytest.raises(PartOperationsError, match="too large"):
        build_part_operations([_extrude(TRIANGLE), {"op": "bevel", "amount": 0.30}])
    vertices, faces = build_part_operations([_extrude(TRIANGLE), {"op": "bevel", "amount": 0.20}])
    _assert_closed(vertices, faces)


@pytest.mark.parametrize("amount", [0.0, -0.01, 0.5, 1.5, True, "0.02", float("nan")])
def test_bevel_amount_must_be_a_small_positive_number(amount):
    with pytest.raises(PartOperationsError):
        build_part_operations([_extrude(SQUARE), {"op": "bevel", "amount": amount}])


@pytest.mark.parametrize(("axis", "index"), [("x", 0), ("y", 1), ("z", 2)])
def test_mirror_reflects_coordinates_and_rewinds_faces(axis, index):
    outline = [[0.1, 0.2], [0.8, 0.1], [0.9, 0.6], [0.2, 0.9]]
    base_vertices, base_faces = build_part_operations([_extrude(outline)])
    vertices, faces = build_part_operations([_extrude(outline), {"op": "mirror", "axis": axis}])
    _assert_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(_volume(base_vertices, base_faces))

    reflected = {
        tuple(1.0 - value if position == index else value for position, value in enumerate(vertex))
        for vertex in base_vertices
    }
    assert set(vertices) == reflected


def test_mirror_can_follow_a_bevel():
    amount = 0.05
    base_vertices, base_faces = build_part_operations(
        [_extrude(SQUARE), {"op": "bevel", "amount": amount}]
    )
    vertices, faces = build_part_operations(
        [_extrude(SQUARE), {"op": "bevel", "amount": amount}, {"op": "mirror", "axis": "x"}]
    )
    _assert_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(_volume(base_vertices, base_faces))
    assert (len(vertices), len(faces)) == (16, 28)


def test_mirror_can_follow_a_revolve():
    profile = [[0.2, 0.0], [0.4, 0.4], [0.25, 1.0]]
    base_vertices, base_faces = build_part_operations([_revolve(profile, segments=12)])
    vertices, faces = build_part_operations(
        [_revolve(profile, segments=12), {"op": "mirror", "axis": "z"}]
    )
    _assert_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(_volume(base_vertices, base_faces))
    reflected = {tuple((x, y, 1.0 - z)) for x, y, z in base_vertices}
    assert set(vertices) == reflected


def test_extrude_budget_boundaries():
    vertices, faces = build_part_operations([_extrude(_regular_polygon(64))])
    _assert_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (128, 252)
    with pytest.raises(PartOperationsError, match="64"):
        build_part_operations([_extrude(_regular_polygon(65))])

    vertices, faces = build_part_operations(
        [_extrude(_regular_polygon(32)), {"op": "round", "amount": 0.02, "steps": 7}]
    )
    _assert_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (512, 1020)
    with pytest.raises(PartOperationsError, match="528 vertices"):
        build_part_operations([_extrude(_regular_polygon(33)), {"op": "round", "amount": 0.02, "steps": 7}])


@pytest.mark.parametrize(
    ("segments", "count", "expected"),
    [(8, 128, (1026, 2048)), (16, 64, (1026, 2048)), (48, 21, (1010, 2016)), (64, 16, (1026, 2048))],
)
def test_revolve_budget_boundaries(segments, count, expected):
    profile = [[0.2, index / (count - 1)] for index in range(count)]
    vertices, faces = build_part_operations([_revolve(profile, segments=segments)])
    assert (len(vertices), len(faces)) == expected
    with pytest.raises(PartOperationsError, match=rf"2 to {count} points at {segments} segments"):
        too_long = [[0.2, index / count] for index in range(count + 1)]
        build_part_operations([_revolve(too_long, segments=segments)])


def test_revolve_rejects_a_profile_written_as_strings() -> None:
    with pytest.raises(PartOperationsError, match=r"profile\[1\] is a string"):
        build_part_operations([_revolve([[0.2, 0.0], "0.2,0.5", "0.2,1.0"])])


@pytest.mark.parametrize(
    "profile",
    [
        [[0.2, 0.0], [0.2, 0.5], [0.0, 1.0]],  # tip closes in a point
        [[0.0, 0.0], [0.2, 0.5], [0.2, 1.0]],  # base closes in a point
        [[0.0, 0.0], [0.2, 0.5], [0.0, 1.0]],  # spindle
        [[0.2, 0.0], [0.0, 1.0]],  # sharp taper, the two-point case
    ],
)
def test_a_zero_radius_at_either_end_closes_that_end_in_a_point(profile):
    vertices, faces = build_part_operations([_revolve(profile)])
    _assert_closed(vertices, faces)
    # One shared apex replaces the whole ring of coincident vertices there.
    assert len({vertex for vertex in vertices}) == len(vertices)


@pytest.mark.parametrize(
    ("profile", "message"),
    [
        ([[0.2, 0.0], [0.0, 0.5], [0.2, 1.0]], "zero inside the profile"),
        ([[0.0, 0.0], [0.0, 1.0]], "at least one positive radius"),
        ([[-0.2, 0.0], [0.2, 1.0]], "must not be negative"),
    ],
)
def test_a_zero_radius_is_rejected_where_it_cannot_close_an_end(profile, message):
    with pytest.raises(PartOperationsError, match=message):
        build_part_operations([_revolve(profile)])


@pytest.mark.parametrize("ratio", [1e-5, 1e-6, 1e-9])
def test_an_end_too_thin_to_tessellate_snaps_to_a_point(ratio):
    """A tip below the duplicate tolerance would emit zero-area triangles."""
    for scale in (1.0, 1000.0):
        profile = [[scale, 0.0], [scale / 2, 0.5], [scale * ratio, 1.0]]
        vertices, faces = build_part_operations([_revolve(profile)])
        _assert_closed(vertices, faces)
        # A true apex uses one shared vertex instead of a collapsed ring.
        assert len({vertex for vertex in vertices}) == len(vertices)


@pytest.mark.parametrize(
    "profile",
    [
        # A zero radius is a legal apex at either end, so it is not an error here.
        [[-0.6, 0.0], [0.2, 1.0]],
        [[0.2, 0.0], [0.2, 0.5], [0.2, 0.5]],
        [[0.2, 0.0]],
        [[0.2, 1], [0.2, -1]],
        [[0.2, -1e308], [0.2, 1e308]],
    ],
)
def test_revolve_profile_validation(profile):
    with pytest.raises(PartOperationsError):
        build_part_operations([_revolve(profile)])


@pytest.mark.parametrize("segments", [7, 10, 8.0, True, "8"])
def test_revolve_segments_validation(segments):
    with pytest.raises(PartOperationsError):
        build_part_operations([_revolve([[0.2, 0.0], [0.2, 1.0]], segments=segments)])


@pytest.mark.parametrize(
    "operations",
    [
        "not a list",
        [],
        [1],
        [{"op": "extrude", "axis": "z"}],
        [{"op": "revolve", "axis": "z", "profile": [[0.2, 0.0], [0.2, 1.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]}],
        [{"op": "revolve", "axis": "z", "profile": [[0.2, 0.0, 0.0], [0.2, 1.0]], "segments": 8}],
        [_extrude(SQUARE), {"op": "bevel"}],
        [_extrude(SQUARE), {"op": "mirror"}],
        [_extrude(SQUARE), {"op": "bevel", "amount": 0.02}, {"op": "extra"}],
        [{"op": "scale", "axis": "z", "outline": SQUARE}],
        [{"op": "bevel", "amount": 0.02}, _extrude(SQUARE)],
        [_revolve([[0.2, 0.0], [0.2, 1.0]], segments=8), {"op": "bevel", "amount": 0.02}],
        [_extrude(SQUARE), {"op": "bevel", "amount": 0.02}, {"op": "bevel", "amount": 0.02}],
        [_extrude(SQUARE), {"op": "mirror", "axis": "x"}, {"op": "bevel", "amount": 0.02}],
        [_extrude(SQUARE), {"op": "mirror", "axis": "x"}, {"op": "mirror", "axis": "y"}],
        [
            _extrude(SQUARE),
            {"op": "mirror", "axis": "x"},
            {"op": "mirror", "axis": "y"},
            {"op": "mirror", "axis": "z"},
        ],
        [{"op": "extrude", "axis": "w", "outline": SQUARE}],
        [{"op": "extrude", "axis": "z", "outline": SQUARE, "extra": 1}],
        [{"op": "mirror", "axis": "x", "extra": 1}, _extrude(SQUARE)],
        [{"op": 1, "axis": "z", "outline": SQUARE}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [1.0, 0.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [1.0, float("nan")], [0.0, 1.0]]}],
        [{"op": "extrude", "axis": "z", "outline": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], "outline2": SQUARE}],
    ],
)
def test_operation_grammar_is_strict(operations):
    with pytest.raises(PartOperationsError):
        build_part_operations(operations)


_CIRCLE = {
    "op": "curve_extrude", "axis": "z", "steps": 8, "start": [1, 0],
    "curves": [[[1, .552], [.552, 1], [0, 1]], [[-.552, 1], [-1, .552], [-1, 0]],
               [[-1, -.552], [-.552, -1], [0, -1]], [[.552, -1], [1, -.552], [1, 0]]],
}


def _validate_detailed(operations):
    vertices, faces = fit_solid_to_unit_box(
        *build_part_operations(operations), max_vertices=MAX_VERTICES, max_triangles=MAX_TRIANGLES,
    )
    _assert_closed(vertices, faces)
    return validate_solid_mesh(vertices, faces, max_vertices=MAX_VERTICES, max_triangles=MAX_TRIANGLES)


def test_curved_outline_and_rounding_retain_real_flat_contact():
    curve_only = _validate_detailed([_CIRCLE])
    vertices, faces = _validate_detailed([_CIRCLE, {"op": "round", "amount": .12, "steps": 4}])
    assert _volume(*curve_only) == pytest.approx(math.pi / 4, abs=.006)
    assert _volume(vertices, faces) < _volume(*curve_only)
    assert len({z for _, _, z in vertices}) == 10
    validate_part_anchors(vertices, faces, [
        {"id": "mount", "position": [.5, .5, 0], "normal": "-z"},
        {"id": "crown", "position": [.5, .5, 1], "normal": "+z"},
    ])
    with pytest.raises(ValueError, match="no mesh surface"):
        validate_part_anchors(vertices, faces, [{"id": "corner", "position": [0, 0, 1], "normal": "+z"}])


def test_open_curve_is_rejected_before_tessellation():
    with pytest.raises(PartOperationsError, match="end at start"):
        build_part_operations([{**_CIRCLE, "curves": _CIRCLE["curves"][:-1]}])


def test_second_base_is_reported_before_its_shape_is_parsed():
    with pytest.raises(PartOperationsError, match=r"operations\[1\] is a second base"):
        build_part_operations([_revolve([[.1, 0], [.2, 1]]), {"op": "loft"}])


def test_loft_waves_change_silhouette_without_moving_cap_anchors():
    loft = {"op": "loft", "axis": "y", "power": 2, "segments": 32,
            "sections": [[0, .45, .55], [.2, .8, .9], [.5, 1, 1], [.8, .8, .9], [1, .45, .55]]}
    plain = _validate_detailed([loft])
    vertices, faces = _validate_detailed([{**loft, "wave": {"count": 4, "amount": .15}}])
    assert _volume(vertices, faces) < _volume(*plain)
    assert min(x for x, _, _ in vertices) == 0 and max(z for _, _, z in vertices) == 1
    validate_part_anchors(vertices, faces, [
        {"id": "end", "position": [.5, 1, .5], "normal": "+y"},
        {"id": "start", "position": [.5, 0, .5], "normal": "-y"},
    ])
    with pytest.raises(PartOperationsError, match="wave.count"):
        build_part_operations([{**loft, "wave": {"count": 9, "amount": .1}}])
    with pytest.raises(PartOperationsError, match="strictly increase"):
        build_part_operations([{**loft, "sections": [[0, 1, 1], [0, 1, 1], [1, 1, 1]]}])

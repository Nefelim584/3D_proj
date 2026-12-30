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
    metric_extrude,
    metric_loft,
    metric_outline,
    metric_revolve,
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


# --------------------------------------------------------------------------- metric kernels

# A rectangle in local metres, deliberately off the origin.
PANEL = ((0.1, 0.2), (0.5, 0.2), (0.5, 0.6), (0.1, 0.6))


def _assert_metric_closed(vertices, faces):
    """Closure and orientation without the unit-cube assumption of v1."""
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


def test_metric_outline_keeps_local_metres_without_fitting_or_translating():
    outline = metric_outline({"outline": [[0.1, 0.2], [0.5, 0.2], [0.5, 0.6], [0.1, 0.6]]})
    assert outline == PANEL

    # A two-metre part is legal in local metres; a v1 recipe would reject it.
    large = metric_outline({"outline": [[0.0, 0.0], [2.5, 0.0], [2.5, 1.0], [0.0, 1.0]]})
    assert max(u for u, _ in large) == 2.5 and max(v for _, v in large) == 1.0

    # Clockwise input is normalized in place without moving any corner.
    reversed_outline = metric_outline({"outline": [list(point) for point in reversed(PANEL)]})
    assert set(reversed_outline) == set(PANEL)


def test_metric_outline_samples_a_closed_bezier_in_metres():
    radius, center = 0.2, 0.3
    k = 0.5523 * radius
    curves = [
        [[center + radius, center + k], [center + k, center + radius], [center, center + radius]],
        [[center - k, center + radius], [center - radius, center + k], [center - radius, center]],
        [[center - radius, center - k], [center - k, center - radius], [center, center - radius]],
        [[center + k, center - radius], [center + radius, center - k], [center + radius, center]],
    ]
    outline = metric_outline({"start": [center + radius, center], "curves": curves, "steps": 8})
    assert min(u for u, _ in outline) == pytest.approx(center - radius)
    assert max(u for u, _ in outline) == pytest.approx(center + radius)
    assert min(v for _, v in outline) == pytest.approx(center - radius)
    assert max(v for _, v in outline) == pytest.approx(center + radius)
    assert not any(u > 1.0 or v > 1.0 for u, v in outline)


def test_metric_outline_rejects_an_open_bezier_contour():
    curves = [
        [[0.4, 0.0], [0.4, 0.4], [0.0, 0.4]],
        [[0.0, 0.4], [0.0, 0.4], [0.4, 0.4]],
    ]
    with pytest.raises(PartOperationsError, match="end at start"):
        metric_outline({"start": [0.0, 0.0], "curves": curves, "steps": 4})


def test_metric_extrude_keeps_metres_and_bevels_one_cap():
    amount = 0.02
    vertices, faces = metric_extrude(PANEL, "z", 0.5, (amount, 1), None)
    _assert_metric_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (len(PANEL) * 3, 2 * len(PANEL) * 3 - 4)

    assert min(z for _, _, z in vertices) == 0.0
    assert max(z for _, _, z in vertices) == 0.5
    assert max(x for x, _, _ in vertices) == 0.5
    assert min(y for _, y, _ in vertices) == 0.2

    # The untreated cap is the full outline; the chamfered one is inset in metres.
    assert {(x, y) for x, y, z in vertices if z == 0.0} == {
        (0.1 + amount, 0.2 + amount),
        (0.5 - amount, 0.2 + amount),
        (0.5 - amount, 0.6 - amount),
        (0.1 + amount, 0.6 - amount),
    }
    assert {(x, y) for x, y, z in vertices if z == 0.5} == set(PANEL)

    area = polygon_area(list(PANEL))
    inset = (0.4 - 2 * amount) * (0.4 - 2 * amount)
    chamfer = amount / 3 * (area + math.sqrt(area * inset) + inset)
    assert _volume(vertices, faces) == pytest.approx(area * (0.5 - amount) + chamfer)


def test_metric_extrude_bevels_both_caps_independently():
    start, end = 0.02, 0.03
    vertices, faces = metric_extrude(PANEL, "z", 0.5, (start, 1), (end, 1))
    _assert_metric_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (len(PANEL) * 4, 2 * len(PANEL) * 4 - 4)

    assert {(x, y) for x, y, z in vertices if z == 0.0} == {
        (0.1 + start, 0.2 + start),
        (0.5 - start, 0.2 + start),
        (0.5 - start, 0.6 - start),
        (0.1 + start, 0.6 - start),
    }
    assert {(x, y) for x, y, z in vertices if z == 0.5} == {
        (0.1 + end, 0.2 + end),
        (0.5 - end, 0.2 + end),
        (0.5 - end, 0.6 - end),
        (0.1 + end, 0.6 - end),
    }
    # The straight band keeps the full authored outline at both intermediate levels.
    for height in (start, 0.5 - end):
        assert {(x, y) for x, y, z in vertices if z == pytest.approx(height)} == set(PANEL)


def test_metric_extrude_rounds_one_cap_with_steps():
    vertices, faces = metric_extrude(PANEL, "z", 0.5, None, (0.05, 3))
    _assert_metric_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (len(PANEL) * 5, 2 * len(PANEL) * 5 - 4)
    assert {round(z, 12) for _, _, z in vertices} == {
        0.0,
        round(0.5 - 0.05, 12),
        round(0.5 - 0.05 * (1 - math.cos(math.pi / 6)), 12),
        round(0.5 - 0.05 * (1 - math.cos(math.pi / 3)), 12),
        0.5,
    }


@pytest.mark.parametrize(("axis", "planar"), [("x", (1, 2)), ("y", (2, 0)), ("z", (0, 1))])
def test_metric_extrude_maps_planar_coordinates_on_each_axis(axis, planar):
    vertices, faces = metric_extrude(PANEL, axis, 0.5, None, None)
    _assert_metric_closed(vertices, faces)
    first, second = planar
    assert {vertex[first] for vertex in vertices} == {0.1, 0.5}
    assert {vertex[second] for vertex in vertices} == {0.2, 0.6}
    assert {vertex[next(index for index in range(3) if index not in planar)] for vertex in vertices} == {0.0, 0.5}


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ((0.0, 1), None),
        ((-0.01, 1), None),
        ((0.5, 1), None),
        ((0.04, 0), None),
        ((0.04, 9), None),
        ((0.04, True), None),
        ((0.25, 1), (0.25, 1)),
        ((0.3, 1), (0.3, 1)),
        (True, None),
        ((0.02, 1, 2), None),
    ],
)
def test_metric_extrude_validates_cap_treatments(start, end):
    with pytest.raises(PartOperationsError):
        metric_extrude(PANEL, "z", 0.5, start, end)


def test_metric_extrude_requires_a_positive_depth():
    for depth in (0.0, -0.5, float("nan"), True, "0.5"):
        with pytest.raises(PartOperationsError):
            metric_extrude(PANEL, "z", depth, None, None)


def test_metric_extrude_rejects_a_bevel_on_a_concave_outline():
    with pytest.raises(PartOperationsError, match="convex"):
        metric_extrude(((0.0, 0.0), (0.4, 0.0), (0.4, 0.2), (0.2, 0.2), (0.2, 0.4), (0.0, 0.4)),
                       "z", 0.5, (0.01, 1), None)


def test_metric_revolve_keeps_absolute_heights_and_physical_radii():
    profile = [[0.03, -0.1], [0.05, 0.1], [0.04, 0.3]]
    vertices, faces = metric_revolve(profile, "z", 8)
    _assert_metric_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (8 * 3 + 2, 2 * 8 * 2 + 2 * 8)
    heights = sorted({z for _, _, z in vertices})
    assert heights == pytest.approx([-0.1, 0.1, 0.3])

    # The widest ring is centered at (max_radius, max_radius) in metres.
    widest = [(x, y) for x, y, z in vertices if z == pytest.approx(0.1)]
    assert max(x for x, _ in widest) == pytest.approx(0.1)
    assert min(x for x, _ in widest) == pytest.approx(0.0)
    assert max(y for _, y in widest) == pytest.approx(0.1)
    assert min(y for _, y in widest) == pytest.approx(0.0)


@pytest.mark.parametrize(("axis", "axis_index"), [("x", 0), ("y", 1), ("z", 2)])
def test_metric_revolve_axis_mapping_keeps_metric_extents(axis, axis_index):
    vertices, faces = metric_revolve([[0.02, 0.1], [0.06, 0.4]], axis, 8)
    _assert_metric_closed(vertices, faces)
    heights = sorted({vertex[axis_index] for vertex in vertices})
    assert heights == pytest.approx([0.1, 0.4])
    for index in range(3):
        if index != axis_index:
            assert min(vertex[index] for vertex in vertices) == pytest.approx(0.0)
            assert max(vertex[index] for vertex in vertices) == pytest.approx(0.12)


@pytest.mark.parametrize(
    ("profile", "message"),
    [
        ([[0.03, 0.1], [0.03, 0.1]], "strictly increase"),
        ([[0.03, 0.2], [0.03, 0.1]], "strictly increase"),
        ([[-0.01, 0.0], [0.02, 0.1]], "must not be negative"),
        ([[0.0, 0.0], [0.0, 0.1]], "positive radius"),
    ],
)
def test_metric_revolve_validates_its_profile(profile, message):
    with pytest.raises(PartOperationsError, match=message):
        metric_revolve(profile, "z", 8)


def test_metric_revolve_closes_a_physical_apex_without_a_duplicate_ring():
    vertices, faces = metric_revolve([[0.0, 0.2], [0.05, 0.3], [0.0, 0.4]], "z", 8)
    _assert_metric_closed(vertices, faces)
    # Two apexes are shared vertices, not eight coincident ring vertices each.
    assert len(vertices) == 8 + 2
    assert len({vertex for vertex in vertices}) == len(vertices)
    assert {z for _, _, z in vertices} == {0.2, 0.3, 0.4}


def test_metric_revolve_rejects_an_interior_ring_too_thin_to_tessellate():
    with pytest.raises(PartOperationsError, match=r"profile\[1\] radius .* too thin"):
        metric_revolve([[0.05, 0.0], [1e-12, 0.5], [0.05, 1.0]], "z", 16)


@pytest.mark.parametrize("radius", [1e-7, 1e-9, 1e-12])
def test_metric_revolve_closes_a_thin_end_in_a_shared_apex(radius):
    vertices, faces = metric_revolve([[radius, 0.0], [0.05, 0.05]], "z", 16)
    _assert_metric_closed(vertices, faces)
    assert len(vertices) == 16 + 2
    assert len({vertex for vertex in vertices}) == len(vertices)
    assert min(z for _, _, z in vertices) == 0.0


def test_metric_loft_uses_absolute_heights_and_full_section_widths():
    params = {
        "axis": "z", "segments": 8, "power": 2.0,
        "sections": [[-0.2, 0.4, 0.2], [0.4, 0.8, 0.4]],
    }
    vertices, faces = metric_loft(params)
    _assert_metric_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (8 * 2 + 2, 2 * 8 * 2)

    assert {z for _, _, z in vertices} == {-0.2, 0.4}
    assert (min(x for x, _, _ in vertices), max(x for x, _, _ in vertices)) == (0.0, 0.8)
    assert (min(y for _, y, _ in vertices), max(y for _, y, _ in vertices)) == (0.0, 0.4)

    # A narrower section keeps its own full width around the widest-section centre.
    narrow = [(x, y) for x, y, z in vertices if z == -0.2 and (x, y) != (0.4, 0.2)]
    assert min(x for x, _ in narrow) == pytest.approx(0.4 - 0.2)
    assert max(x for x, _ in narrow) == pytest.approx(0.4 + 0.2)
    assert min(y for _, y in narrow) == pytest.approx(0.2 - 0.1)
    assert max(y for _, y in narrow) == pytest.approx(0.2 + 0.1)


def test_metric_loft_wave_modulates_without_rescaling_the_sections():
    params = {
        "axis": "x", "segments": 8, "power": 4.0,
        "sections": [[0.0, 0.6, 0.4], [0.5, 0.6, 0.4], [1.2, 0.6, 0.4]],
    }
    plain = metric_loft(params)
    wavy = metric_loft({**params, "wave": {"count": 2, "amount": 0.1}})
    assert _volume(*plain) > _volume(*wavy) > 0
    for vertices, faces in (plain, wavy):
        _assert_metric_closed(vertices, faces)
        assert {vertex[0] for vertex in vertices} == {0.0, 0.5, 1.2}
        assert max(vertex[1] for vertex in vertices) == pytest.approx(0.6)


@pytest.mark.parametrize(
    "sections",
    [
        [[0.0, 0.4, 0.4], [0.0, 0.4, 0.4]],
        [[0.2, 0.4, 0.4], [0.1, 0.4, 0.4]],
        [[0.0, 0.0, 0.4], [0.2, 0.4, 0.4]],
        [[0.0, 0.4, -0.1], [0.2, 0.4, 0.4]],
        [[0.0, 0.4], [0.2, 0.4]],
    ],
)
def test_metric_loft_validates_its_sections(sections):
    with pytest.raises(PartOperationsError):
        metric_loft({"axis": "z", "segments": 8, "power": 2.0, "sections": sections})


def test_metric_extrude_over_unit_square_matches_the_v1_volume():
    vertices, faces = metric_extrude(tuple(map(tuple, SQUARE)), "z", 1.0, None, None)
    _assert_metric_closed(vertices, faces)
    assert _volume(vertices, faces) == pytest.approx(1.0)


def test_v1_recipes_keep_their_normalized_contract():
    with pytest.raises(PartOperationsError, match="unit square"):
        build_part_operations([_extrude([[0.0, 0.0], [2.5, 0.0], [2.5, 0.3], [0.0, 0.3]])])
    vertices, faces = build_part_operations([_extrude(SQUARE), {"op": "bevel", "amount": 0.02}])
    _assert_closed(vertices, faces)
    assert (len(vertices), len(faces)) == (16, 28)
    assert _volume(vertices, faces) == pytest.approx(0.9984213333333333)

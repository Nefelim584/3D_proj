"""F11 profile kernel: explicit closure, winding, holes and adaptive sampling."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from shapeforge.profile2d import Profile2D, Ring, SampledProfile, sample_profile


def _square(size: float = 1.0, origin: tuple[float, float] = (0.0, 0.0)) -> dict:
    u, v = origin
    return {
        "start": [u, v],
        "segments": [
            {"kind": "line", "end": [u + size, v]},
            {"kind": "line", "end": [u + size, v + size]},
            {"kind": "line", "end": [u, v + size]},
            {"kind": "line", "end": [u, v]},
        ],
    }


def _clockwise_square(size: float = 1.0) -> dict:
    return {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "line", "end": [0.0, size]},
            {"kind": "line", "end": [size, size]},
            {"kind": "line", "end": [size, 0.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }


def _profile(**overrides: object) -> Profile2D:
    payload: dict[str, object] = {"plane": "xy", "units": "m", "outer": _square()}
    payload.update(overrides)
    return Profile2D.model_validate(payload)


def _circle(segments: int = 4) -> dict:
    """A circle through ``segments`` equal arcs, authored with arc ``via`` points."""
    points = [(math.cos(2 * math.pi * i / segments), math.sin(2 * math.pi * i / segments)) for i in range(segments + 1)]
    rows = []
    for index in range(segments):
        start_angle = 2 * math.pi * index / segments
        end_angle = 2 * math.pi * (index + 1) / segments
        mid_angle = (start_angle + end_angle) / 2
        end = [math.cos(end_angle), math.sin(end_angle)]
        if index == segments - 1:
            end = list(points[0])
        rows.append({
            "kind": "arc",
            "via": [math.cos(mid_angle), math.sin(mid_angle)],
            "end": end,
        })
    return {"start": list(points[0]), "segments": rows}


def _area(points: tuple[tuple[float, float], ...]) -> float:
    total = 0.0
    for (u, v), (next_u, next_v) in zip(points, (*points[1:], points[0])):
        total += u * next_v - v * next_u
    return total / 2.0


def test_square_is_ccw_and_keeps_authored_corners() -> None:
    sampled = sample_profile(_profile(), max_points=8)
    assert isinstance(sampled, SampledProfile)
    assert sampled.axis == "z"
    assert sampled.offset_m == 0.0
    assert sampled.changes == ()
    assert sampled.rings == (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),)
    assert _area(sampled.rings[0]) == pytest.approx(1.0)


def test_lines_are_not_subdivided_beyond_authored_points() -> None:
    sampled = sample_profile(_profile(), max_points=128)
    assert len(sampled.rings[0]) == 4


def test_clockwise_input_is_reversed_with_a_recorded_change() -> None:
    sampled = sample_profile(_profile(outer=_clockwise_square()), max_points=8)
    assert sampled.rings[0][0] == (0.0, 0.0)
    assert _area(sampled.rings[0]) > 0
    assert "outer:reversed" in sampled.changes


def test_arc_sampling_respects_chord_error() -> None:
    sampled = sample_profile(_profile(outer=_circle(), chord_m=0.01), max_points=128)
    points = sampled.rings[0]
    assert _area(points) == pytest.approx(math.pi, rel=2e-2)
    for u, v in points:
        assert math.hypot(u, v) == pytest.approx(1.0, abs=1e-9)
    # A 1 cm chord error on a 1 m circle stays well below the 128-point budget.
    assert 8 <= len(points) <= 64


def test_cardinal_extrema_are_preserved() -> None:
    sampled = sample_profile(_profile(outer=_circle(segments=3), chord_m=0.05), max_points=128)
    points = sampled.rings[0]
    assert max(u for u, _ in points) == pytest.approx(1.0, abs=1e-9)
    assert min(u for u, _ in points) == pytest.approx(-1.0, abs=1e-9)
    assert max(v for _, v in points) == pytest.approx(1.0, abs=1e-9)
    assert min(v for _, v in points) == pytest.approx(-1.0, abs=1e-9)


def test_tangent_turn_limit_subdivides_curves() -> None:
    coarse = sample_profile(_profile(outer=_circle(), turn_deg=90, chord_m=1.0), max_points=128)
    fine = sample_profile(_profile(outer=_circle(), turn_deg=5, chord_m=1.0), max_points=128)
    assert len(fine.rings[0]) > len(coarse.rings[0])


def test_bezier_control_points_and_contact_are_preserved() -> None:
    ring = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "cubic", "control1": [0.0, 1.0], "control2": [1.0, 1.0], "end": [1.0, 0.0],
             "contacts": [0.25, 0.5]},
            {"kind": "line", "end": [1.0, -1.0]},
            {"kind": "line", "end": [0.0, -1.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    sampled = sample_profile(_profile(outer=ring, chord_m=0.005), max_points=128)
    points = sampled.rings[0]
    assert _area(points) > 0
    assert (0.0, 0.0) in points
    assert (1.0, 0.0) in points
    assert (1.0, -1.0) in points
    assert (0.0, -1.0) in points

    def cubic(t: float) -> tuple[float, float]:
        s = 1 - t
        return (3 * s * t * t + t**3, 3 * s * s * t + 3 * s * t * t)

    for contact in (0.25, 0.5):
        assert any(math.dist(point, cubic(contact)) <= 1e-9 for point in points)


def test_authored_collinear_contact_and_vertex_are_preserved() -> None:
    ring = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "line", "end": [2.0, 0.0], "contacts": [0.25, 0.75]},
            {"kind": "line", "end": [2.0, 1.0]},
            {"kind": "line", "end": [0.0, 1.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    sampled = sample_profile(_profile(outer=ring), max_points=16)
    assert sampled.rings[0] == (
        (0.0, 0.0), (0.5, 0.0), (1.5, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0),
    )
    assert sampled.changes == ()


def test_ring_start_survives_reversal_and_is_not_duplicated() -> None:
    sampled = sample_profile(_profile(outer=_clockwise_square()), max_points=8)
    outer = sampled.rings[0]
    assert outer[0] == (0.0, 0.0)
    assert outer[-1] != outer[0]
    assert len(outer) == len(set(outer))

    hole = sample_profile(_profile(holes=[_square(0.2, (0.4, 0.4))]), max_points=16).rings[1]
    assert hole[0] == (0.4, 0.4)
    assert hole[-1] != hole[0]


def test_quadratic_arc_is_sampled_within_chord_error() -> None:
    ring = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "quadratic", "control": [0.5, 1.0], "end": [1.0, 0.0]},
            {"kind": "line", "end": [1.0, -1.0]},
            {"kind": "line", "end": [0.0, -1.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    sampled = sample_profile(_profile(outer=ring, chord_m=0.001), max_points=64)
    assert max(v for _, v in sampled.rings[0]) == pytest.approx(0.5)
    assert _area(sampled.rings[0]) == pytest.approx(4 / 3, rel=1e-3)


def test_holes_are_clockwise_and_closed_without_duplicated_endpoint() -> None:
    hole = _square(0.2, (0.4, 0.4))
    sampled = sample_profile(_profile(holes=[hole]), max_points=16)
    assert len(sampled.rings) == 2
    outer, inner = sampled.rings
    assert _area(outer) > 0
    assert _area(inner) < 0
    assert inner[0] != inner[-1]
    assert set(outer).isdisjoint(set(inner))


def test_plane_origin_and_axis_are_explicit_metres() -> None:
    sampled = sample_profile(
        _profile(plane="yz", origin_m=[0.25, 2.0, 3.0], outer=_square()), max_points=8,
    )
    assert sampled.axis == "x"
    assert sampled.offset_m == 0.25
    assert sampled.rings[0] == ((2.0, 3.0), (3.0, 3.0), (3.0, 4.0), (2.0, 4.0))

    zx = sample_profile(_profile(plane="zx", origin_m=[5.0, 6.0, 7.0]), max_points=8)
    assert zx.axis == "y"
    assert zx.offset_m == 6.0
    assert zx.rings[0][0] == (7.0, 5.0)


def test_asymmetric_outline_keeps_its_shape() -> None:
    ring = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "line", "end": [2.0, 0.0]},
            {"kind": "line", "end": [2.0, 0.5]},
            {"kind": "line", "end": [0.5, 0.5]},
            {"kind": "line", "end": [0.5, 2.0]},
            {"kind": "line", "end": [0.0, 2.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    sampled = sample_profile(_profile(outer=ring), max_points=16)
    assert sampled.rings[0] == ((0.0, 0.0), (2.0, 0.0), (2.0, 0.5), (0.5, 0.5), (0.5, 2.0), (0.0, 2.0))
    assert _area(sampled.rings[0]) == pytest.approx(2.0 * 0.5 + 0.5 * 1.5)


def test_ring_requires_explicit_closure() -> None:
    with pytest.raises(ValidationError, match="ring is open"):
        Ring.model_validate({
            "start": [0.0, 0.0],
            "segments": [
                {"kind": "line", "end": [1.0, 0.0]},
                {"kind": "line", "end": [0.0, 1.0]},
            ],
        })


def test_budget_is_enforced_before_sampling() -> None:
    with pytest.raises(ValueError, match="needs at least 4 points"):
        sample_profile(_profile(), max_points=3)
    with pytest.raises(ValueError, match="max_points"):
        sample_profile(_profile(), max_points=0)
    with pytest.raises(ValueError, match="exceeds the sample point budget"):
        sample_profile(_profile(outer=_circle(), chord_m=0.001), max_points=16)


def test_max_depth_error_is_explicit() -> None:
    with pytest.raises(ValueError, match="max_depth=0"):
        sample_profile(_profile(outer=_circle(), chord_m=0.01, max_depth=0))


def test_self_intersection_and_tangency_are_rejected() -> None:
    bowtie = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "line", "end": [3.0, 3.0]},
            {"kind": "line", "end": [3.0, 0.0]},
            {"kind": "line", "end": [0.0, 2.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    with pytest.raises(ValueError, match="intersect or touch"):
        sample_profile(_profile(outer=bowtie))

    outer_hole = _square(0.2, (0.0, 0.0))
    with pytest.raises(ValueError, match=r"holes\[0\]: touches or crosses"):
        sample_profile(_profile(holes=[outer_hole]))

    crossing = _square(0.4, (0.8, 0.8))
    with pytest.raises(ValueError, match=r"holes\[0\]: touches or crosses"):
        sample_profile(_profile(holes=[crossing]))

    inside = _square(0.2, (0.2, 0.2))
    outside = _square(0.2, (1.2, 1.2))
    with pytest.raises(ValueError, match=r"holes\[0\]: is not strictly inside"):
        sample_profile(_profile(holes=[outside]))
    assert sample_profile(_profile(holes=[inside]), max_points=16).rings[1]

    nested = _square(0.1, (0.3, 0.3))
    with pytest.raises(ValueError, match="holes must not be nested"):
        sample_profile(_profile(holes=[_square(0.4, (0.2, 0.2)), nested]))


def test_zero_length_segment_and_collinear_arc_are_rejected() -> None:
    zero = {"start": [0.0, 0.0], "segments": [{"kind": "line", "end": [0.0, 0.0]}]}
    with pytest.raises(ValueError, match="zero-length segment"):
        sample_profile(_profile(outer=zero))

    collinear = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "arc", "via": [0.5, 0.0], "end": [1.0, 0.0]},
            {"kind": "line", "end": [1.0, 1.0]},
            {"kind": "line", "end": [0.0, 1.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    with pytest.raises(ValueError, match="collinear"):
        sample_profile(_profile(outer=collinear))


def test_join_levels_validate_analytic_derivatives() -> None:
    bad_tangent = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "line", "end": [1.0, 0.0]},
            {"kind": "arc", "via": [1.2, 0.2], "end": [1.0, 1.0], "join": "tangent"},
            {"kind": "line", "end": [0.0, 1.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    with pytest.raises(ValueError, match="join 'tangent' does not continue"):
        sample_profile(_profile(outer=bad_tangent))

    bad_curvature = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "line", "end": [1.0, 0.0]},
            {"kind": "arc", "via": [1.0 + math.cos(-math.pi / 4), 1.0 + math.sin(-math.pi / 4)],
             "end": [2.0, 1.0], "join": "curvature"},
            {"kind": "line", "end": [0.0, 1.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    with pytest.raises(ValueError, match="join 'curvature' is not curvature continuous"):
        sample_profile(_profile(outer=bad_curvature))

    circle = _circle()
    circle["segments"][1]["join"] = "curvature"
    circle["segments"][2]["join"] = "curvature"
    circle["segments"][3]["join"] = "curvature"
    sampled = sample_profile(_profile(outer=circle, chord_m=0.05), max_points=128)
    assert _area(sampled.rings[0]) == pytest.approx(math.pi, rel=2e-2)

    quarter = math.pi / 4
    tangent = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "line", "end": [1.0, 0.0]},
            {"kind": "arc", "via": [1 + math.cos(-quarter), 1 + math.sin(-quarter)], "end": [2.0, 1.0],
             "join": "tangent"},
            {"kind": "line", "end": [0.0, 1.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    assert sample_profile(_profile(outer=tangent), max_points=64).rings[0]
    tangent["segments"][1]["join"] = "curvature"
    with pytest.raises(ValueError, match="join 'curvature' is not curvature continuous"):
        sample_profile(_profile(outer=tangent), max_points=64)


def test_schema_is_strict_and_bounded() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Profile2D.model_validate({"plane": "xy", "units": "m", "outer": _square(), "scale": 2.0})
    with pytest.raises(ValidationError):
        Profile2D.model_validate({"plane": "xz", "units": "m", "outer": _square()})
    with pytest.raises(ValidationError):
        Profile2D.model_validate({"plane": "xy", "units": "cm", "outer": _square()})
    with pytest.raises(ValidationError):
        Profile2D.model_validate({
            "plane": "xy", "units": "m",
            "outer": {"start": [0.0, 0.0], "segments": [{"kind": "line", "end": [float("nan"), 0.0]},
                                                         {"kind": "line", "end": [0.0, 0.0]}]},
        })
    with pytest.raises(ValidationError, match="outside bounds"):
        _profile(bounds=[0.0, 0.0, 0.5, 0.5])
    with pytest.raises(ValidationError, match="both spans positive"):
        _profile(bounds=[1.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValidationError):
        _profile(chord_m=0.0)
    with pytest.raises(ValidationError):
        _profile(turn_deg=0.0)
    with pytest.raises(ValidationError):
        _profile(max_depth=21)
    with pytest.raises(ValidationError, match="strictly between 0 and 1"):
        _profile(outer={
            "start": [0.0, 0.0],
            "segments": [
                {"kind": "line", "end": [1.0, 0.0], "contacts": [1.0]},
                {"kind": "line", "end": [1.0, 1.0]},
                {"kind": "line", "end": [0.0, 1.0]},
                {"kind": "line", "end": [0.0, 0.0]},
            ],
        })


def test_clockwise_arc_uses_via_to_choose_the_side() -> None:
    upper = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "arc", "via": [1.0, 1.0], "end": [2.0, 0.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    sampled = sample_profile(_profile(outer=upper, chord_m=0.01), max_points=64)
    assert max(v for _, v in sampled.rings[0]) == pytest.approx(1.0)
    assert _area(sampled.rings[0]) > 0
    assert "outer:reversed" in sampled.changes

    mirrored = {
        "start": [0.0, 0.0],
        "segments": [
            {"kind": "arc", "via": [1.0, -1.0], "end": [2.0, 0.0]},
            {"kind": "line", "end": [0.0, 0.0]},
        ],
    }
    sampled = sample_profile(_profile(outer=mirrored, chord_m=0.01), max_points=64)
    assert min(v for _, v in sampled.rings[0]) == pytest.approx(-1.0)
    assert _area(sampled.rings[0]) > 0


def test_two_semicircles_share_both_joints_and_preserve_the_arc_end_exactly() -> None:
    circle = _circle(2)
    sampled = sample_profile(_profile(outer=circle))
    assert tuple(circle["segments"][0]["end"]) in sampled.rings[0]
    assert _area(sampled.rings[0]) == pytest.approx(math.pi, rel=.002)


def test_sampling_cannot_bridge_over_a_hole_inside_the_original_arc() -> None:
    # Inside a circle, but outside its coarse diamond approximation.
    with pytest.raises(ValueError, match="strictly inside|touches"):
        sample_profile(_profile(outer=_circle(), chord_m=1., turn_deg=180, holes=[_square(.02, (.6, .6))]))


def test_retraced_edge_cannot_be_cleaned_into_an_ordinary_rectangle() -> None:
    outline = _square()
    outline["segments"][0:1] = [{"kind": "line", "end": [1., 0.]}, {"kind": "line", "end": [.7, 0.]}]
    with pytest.raises(ValueError, match="intersect|reverses"):
        sample_profile(_profile(outer=outline))


def test_sampler_is_deterministic() -> None:
    profile = _profile(outer=_circle(), chord_m=0.005)
    first = sample_profile(profile, max_points=128)
    second = sample_profile(profile, max_points=128)
    assert first == second


def test_point_budget_is_respected_across_rings() -> None:
    holes = [_square(0.1, (0.2 * index + 0.1, 0.1)) for index in range(3)]
    sampled = sample_profile(_profile(outer=_circle(), holes=holes, chord_m=0.02), max_points=64)
    total = sum(len(ring) for ring in sampled.rings)
    assert total <= 64
    assert len(sampled.rings) == 4
    assert all(len(ring) <= 64 for ring in sampled.rings)

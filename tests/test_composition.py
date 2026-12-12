"""Deterministic composition of designed parts at plan joints."""

from __future__ import annotations

import math
from typing import Any

import pytest

from shapeforge.assembly import AssemblyPlan
from shapeforge.composition import (
    CompositionError,
    JointPlacement,
    Mat3,
    _euler_xyz_deg,
    _mat_mul,
    _rotation_axis,
    compose,
    joint_roll_frames,
    parse_joint_placements,
)
from shapeforge.core import Transform
from shapeforge.part_operations import build_part_operations


def _anchor(anchor_id: str, position: list[float], normal: str) -> dict[str, Any]:
    return {"id": anchor_id, "position": position, "normal": normal}


def _part(
    part_id: str,
    size: tuple[float, float, float],
    anchors: list[dict[str, Any]],
    *,
    up: str = "+z",
    front: str = "-y",
) -> dict[str, Any]:
    return {
        "id": part_id, "purpose": f"Build {part_id}", "size_m": list(size),
        "up": up, "front": front, "anchors": anchors,
    }


def _plan(
    parts: list[dict[str, Any]],
    instances: list[tuple[str, str]],
    joints: list[tuple[tuple[str, str], tuple[str, str]]],
    size: tuple[float, float, float],
    root: str,
) -> AssemblyPlan:
    return AssemblyPlan.model_validate({
        "name": "test object",
        "size_m": list(size),
        "root": root,
        "parts": parts,
        "instances": [{"id": instance, "part": part} for instance, part in instances],
        "joints": [
            {
                "parent": {"instance": parent[0], "anchor": parent[1]},
                "child": {"instance": child[0], "anchor": child[1]},
            }
            for parent, child in joints
        ],
    })


def _solve(plan: AssemblyPlan, **rolls: float):
    vertices, faces = build_part_operations([
        {"op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]]},
    ])
    meshes = {
        part.id: {
            "vertices_m": [tuple(a * b for a, b in zip(vertex, part.size_m, strict=True)) for vertex in vertices],
            "faces": faces,
        }
        for part in plan.parts
    }
    return compose(plan, tuple(
        JointPlacement(instance.id, rolls.get(instance.id, 0))
        for instance in plan.instances if instance.id != plan.root
    ), meshes)


def _plaque() -> AssemblyPlan:
    return _plan(
        parts=[
            _part("base", (0.24, 0.12, 0.03), [_anchor("top", [0.5, 0.5, 1], "+z")]),
            _part("pad", (0.18, 0.08, 0.02), [_anchor("bottom", [0.5, 0.5, 0], "-z")]),
        ],
        instances=[("base", "base"), ("pad", "pad")],
        joints=[(("base", "top"), ("pad", "bottom"))],
        size=(0.24, 0.12, 0.03),
        root="base",
    )


def _plank_and_panel() -> AssemblyPlan:
    return _plan(
        parts=[
            _part("plank", (0.6, 0.4, 0.05), [_anchor("top", [0.5, 0.5, 1], "+z")]),
            _part("panel", (0.5, 0.1, 0.1), [_anchor("bottom", [0.5, 0.5, 0], "-z")]),
        ],
        instances=[("plank", "plank"), ("panel", "panel")],
        joints=[(("plank", "top"), ("panel", "bottom"))],
        size=(0.6, 0.4, 0.15),
        root="plank",
    )


def test_child_is_stacked_on_the_anchor_and_starts_on_the_floor() -> None:
    composition = _solve(_plaque())
    placed = {instance.id: instance for instance in composition.instances}

    assert placed["base"].location == (0.0, 0.0, 0.015)
    assert placed["pad"].location == (0.0, 0.0, 0.04)
    assert composition.bounds_min == (-0.12, -0.06, 0.0)
    assert composition.bounds_max == (0.12, 0.06, 0.05)
    assert composition.size_m == (0.24, 0.12, 0.05)


def test_planned_envelope_mismatch_is_reported_not_hidden() -> None:
    composition = _solve(_plaque())

    assert composition.warnings == ("final Z size 0.050m differs from planned 0.030m",)


def test_roll_quarter_turn_swaps_the_panel_footprint() -> None:
    flat = _solve(_plank_and_panel())
    turned = _solve(_plank_and_panel(), panel=90)

    assert flat.size_m == (0.6, 0.4, 0.15)
    assert turned.size_m == (0.6, 0.5, 0.15)
    panel = {instance.id: instance for instance in turned.instances}["panel"]
    assert panel.rotation == (0.0, 0.0, -90.0)
    assert panel.location == (0.0, 0.0, 0.1)


def test_roll_zero_turns_the_child_front_toward_the_parent_front() -> None:
    plan = _plan(
        parts=[
            _part("base", (1.0, 1.0, 0.1), [_anchor("top", [0.5, 0.5, 1], "+z")]),
            _part("blade", (0.2, 0.4, 0.2), [_anchor("bottom", [0.5, 0.5, 0], "-z")],
                  up="+z", front="+x"),
        ],
        instances=[("base", "base"), ("blade", "blade")],
        joints=[(("base", "top"), ("blade", "bottom"))],
        size=(1.0, 1.0, 0.2),
        root="base",
    )

    blade = next(instance for instance in _solve(plan).instances if instance.id == "blade")

    assert blade.rotation == (0.0, 0.0, -90.0)
    assert joint_roll_frames(plan)["blade"] == {
        "parent": "base",
        "positive_roll_axis": "-z",
        "child_axes_at_zero_roll": {"x": "-y", "y": "+x", "z": "+z"},
    }


def test_two_different_parts_attached_to_one_spot_are_rejected() -> None:
    # Distinct designs may meet at one parent contact, but then they land on
    # the same place. The anchor guard allows it; the solver must catch it.
    plan = _plan(
        parts=[
            _part("body", (0.2, 0.2, 0.1), [_anchor("top", [0.5, 0.5, 1], "+z")]),
            _part("block", (0.2, 0.2, 0.2), [_anchor("bottom", [0.5, 0.5, 0], "-z")]),
            _part("peg", (0.2, 0.2, 0.2), [_anchor("bottom", [0.5, 0.5, 0], "-z")]),
        ],
        instances=[("body", "body"), ("block", "block"), ("peg", "peg")],
        joints=[(("body", "top"), ("block", "bottom")), (("body", "top"), ("peg", "bottom"))],
        size=(0.2, 0.2, 0.3),
        root="body",
    )

    with pytest.raises(CompositionError, match="interpenetrate"):
        _solve(plan)


def test_a_second_joint_to_the_same_child_must_close() -> None:
    cube_anchor_top = [_anchor("top", [0.5, 0.5, 1], "+z")]
    cube_anchor_bottom = [_anchor("bottom", [0.5, 0.5, 0], "-z")]
    plan = _plan(
        parts=[
            _part("a", (0.2, 0.2, 0.2), [*cube_anchor_top, _anchor("sole", [0.5, 0.5, 0], "-z")]),
            _part("b", (0.2, 0.2, 0.2), [*cube_anchor_top, *cube_anchor_bottom]),
            _part("c", (0.2, 0.2, 0.2), cube_anchor_bottom),
        ],
        instances=[("a", "a"), ("b", "b"), ("c", "c")],
        joints=[
            (("a", "top"), ("b", "bottom")),
            (("b", "top"), ("c", "bottom")),
            (("a", "sole"), ("c", "bottom")),
        ],
        size=(0.2, 0.2, 0.6),
        root="a",
    )

    with pytest.raises(CompositionError, match="is not satisfied"):
        _solve(plan)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({}, "missing required field"),
        ({"joints": []}, "missing placement"),
        ({"joints": [{"child": "ghost", "roll_deg": 0}]}, "unknown child"),
        ({"joints": [{"child": "base", "roll_deg": 0}]}, "root instance"),
        ({"joints": [{"child": "pad", "roll_deg": 0, "gap_m": 0}]}, "unexpected field"),
        ({"joints": [{"child": "pad", "roll_deg": 361}]}, "roll_deg must be a finite angle"),
        ({"joints": [{"child": "pad", "roll_deg": -361}]}, "roll_deg must be a finite angle"),
        ({"joints": [{"child": "pad", "roll_deg": float("inf")}]}, "roll_deg must be a finite angle"),
        ({"joints": [{"child": "pad", "roll_deg": float("nan")}]}, "roll_deg must be a finite angle"),
        ({"joints": [{"child": "pad", "roll_deg": True}]}, "must be a number"),
    ],
)
def test_wire_contract_rejects_malformed_placements(value: object, message: str) -> None:
    with pytest.raises(CompositionError, match=message):
        parse_joint_placements(value, _plaque())


def test_placement_parsing_is_order_independent() -> None:
    plan = _plan(
        parts=[
            _part("base", (1.0, 1.0, 0.1), [_anchor("top", [0.5, 0.5, 1], "+z")]),
            _part("left", (0.1, 0.1, 0.5), [_anchor("bottom", [0.5, 0.5, 0], "-z")]),
            _part("right", (0.1, 0.1, 0.5), [_anchor("bottom", [0.5, 0.5, 0], "-z")]),
        ],
        instances=[("base", "base"), ("left", "left"), ("right", "right")],
        joints=[
            (("base", "top"), ("left", "bottom")),
            (("base", "top"), ("right", "bottom")),
        ],
        size=(1.0, 1.0, 0.6),
        root="base",
    )

    parsed = parse_joint_placements(
        {"joints": [
            {"child": "right", "roll_deg": 270.5},
            {"child": "left", "roll_deg": -12.75},
        ]},
        plan,
    )

    assert parsed == (JointPlacement("left", -12.75), JointPlacement("right", 270.5))


def test_composition_is_deterministic() -> None:
    plan = _plank_and_panel()
    first = _solve(plan, panel=90).to_dict()
    second = _solve(plan, panel=90).to_dict()

    assert first == second


def test_rolled_parent_keeps_descendant_joint_closed_in_exported_euler() -> None:
    plan = _plan(
        parts=[
            _part("base", (.25, .20, .30), [_anchor("side", [.5, 1, .5], "+y")]),
            _part("panel", (.20, .20, .50), [
                _anchor("front", [.5, 0, .2], "-y"), _anchor("edge", [1, .5, .7], "+x"),
            ]),
            _part("tab", (.06, .06, .09), [_anchor("edge", [0, .5, .5], "-x")]),
        ],
        instances=[("base", "base"), ("panel", "panel"), ("tab", "tab")],
        joints=[(("base", "side"), ("panel", "front")), (("panel", "edge"), ("tab", "edge"))],
        size=(.32, .40, .50),
        root="base",
    )
    solved = _solve(plan, panel=24.5, tab=-17.5)
    poses = {part.id: Transform(part.location, part.rotation) for part in solved.instances}
    panel, tab = poses["panel"], poses["tab"]
    assert panel.apply((0, 0, .25))[0] < panel.apply((0, 0, -.25))[0]
    assert poses["base"].apply((0, .1, 0)) == pytest.approx(panel.apply((0, -.1, -.15)), abs=1e-8)
    assert panel.apply((.1, 0, .10)) == pytest.approx(tab.apply((-.03, 0, 0)), abs=1e-8)
    panel_normal = Transform(rotation=panel.rotation).apply((1, 0, 0))
    tab_normal = Transform(rotation=tab.rotation).apply((-1, 0, 0))
    assert abs(panel_normal[2]) > 0.1
    assert tab_normal == pytest.approx(tuple(-value for value in panel_normal), abs=1e-8)


def _matrix_from_euler(angles: tuple[float, float, float]) -> Mat3:
    def rotation(axis: int, degrees: float) -> Mat3:
        radians = math.radians(degrees)
        cosine = int(round(math.cos(radians)))
        sine = int(round(math.sin(radians)))
        if axis == 0:
            return ((1, 0, 0), (0, cosine, -sine), (0, sine, cosine))
        if axis == 1:
            return ((cosine, 0, sine), (0, 1, 0), (-sine, 0, cosine))
        return ((cosine, -sine, 0), (sine, cosine, 0), (0, 0, 1))

    x, y, z = angles
    return _mat_mul(rotation(2, z), _mat_mul(rotation(1, y), rotation(0, x)))


@pytest.mark.parametrize("axis", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
def test_blender_euler_reproduces_the_solver_matrix(axis: tuple[int, int, int], quarter: int) -> None:
    matrix = _rotation_axis(axis, quarter)
    assert _matrix_from_euler(_euler_xyz_deg(matrix)) == matrix


def test_blender_euler_reproduces_composed_matrices() -> None:
    for axis in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)]:
        matrix = _mat_mul(_rotation_axis(axis, 1), _rotation_axis(axis, 3))
        assert _matrix_from_euler(_euler_xyz_deg(matrix)) == matrix

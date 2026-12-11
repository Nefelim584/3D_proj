"""Unit tests for the text-to-parametric generative pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shapeforge.core import Transform
from shapeforge.generative import (
    GenerativeError,
    GenerativeModeler,
    GenerativePlanner,
    GenerativeRenderer,
    LayoutError,
    PlanDAG,
    PlanValidationError,
    SceneLayout,
    SceneSpec,
    camera_euler,
    fit_camera,
)
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import GenerativeAgent, Orchestrator
from shapeforge.types import PipelineBranch, StepStatus


class FakeLLM(LLMClient):
    def __init__(self, responses: list[str], model: str | None = None) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.model = model

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        self.calls += 1
        if not self.responses:
            raise RuntimeError("no scripted LLM response left")
        response: dict[str, Any] = {
            "choices": [{"message": {"role": "assistant", "content": self.responses.pop(0)}}]
        }
        if self.model:
            response["model"] = self.model
        return response


class ExplodingLLM(LLMClient):
    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        raise RuntimeError("connection refused")


class FakeDaemon:
    """Records RPC calls and writes the files the daemon would write."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, method: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        params = dict(params or {})
        self.calls.append((method, params))
        if method == "add_family":
            return {"object_id": params.get("name"), "family": params.get("family"), "mesh_count": 3}
        if method == "render":
            Path(params["output_path"]).write_bytes(b"png")
            return {"success": True, "output_path": params["output_path"]}
        if method == "export":
            Path(params["path"]).write_bytes(b"asset")
            return {"path": params["path"], "format": params.get("format")}
        return {"success": True}

    def methods(self) -> list[str]:
        return [method for method, _params in self.calls]


def build_scene(
    prompt: str, rules: dict[str, Any] | None = None, *, strict: bool = False
) -> SceneSpec:
    plan = GenerativePlanner().deterministic_plan(prompt)
    scene = GenerativeModeler().instantiate(plan)
    return SceneLayout().arrange(scene, rules, strict=strict)


def instantiate_scene(payload: dict[str, Any]) -> SceneSpec:
    return GenerativeModeler().instantiate(PlanDAG.from_dict(payload))


def xy_overlap(first: Any, second: Any) -> bool:
    first_lo, first_hi = first.world_aabb()
    second_lo, second_hi = second.world_aabb()
    return (
        min(first_hi[0], second_hi[0]) - max(first_lo[0], second_lo[0]) > 1e-6
        and min(first_hi[1], second_hi[1]) - max(first_lo[1], second_lo[1]) > 1e-6
    )


def test_deterministic_plan_builds_table_and_chairs() -> None:
    plan = GenerativePlanner().deterministic_plan(
        "a wooden dining table with four chairs in a 5x4 room"
    )

    assert plan.environment == "room"
    assert plan.area is not None
    assert plan.area["width"] == pytest.approx(5.0)
    assert plan.area["depth"] == pytest.approx(4.0)
    by_family = {node.family: node for node in plan.nodes}
    assert by_family["table"].count == 1
    assert by_family["chair"].count == 4
    assert by_family["chair"].depends_on == ["table"]
    assert by_family["chair"].placement["mode"] == "around"
    assert by_family["room"].role == "structure"


def test_planner_repairs_invalid_llm_plan() -> None:
    invalid = json.dumps({
        "environment": "room",
        "nodes": [{"id": "sofa", "family": "sofa", "role": "furniture"}],
    })
    valid = json.dumps({
        "name": "llm_scene",
        "environment": "room",
        "area": {"width": 6, "depth": 4},
        "nodes": [{
            "id": "table",
            "family": "table",
            "params": {"width": "1.2m"},
            "role": "furniture",
            "placement": {"mode": "floor"},
        }],
    })
    llm = FakeLLM([invalid, valid])
    plan = asyncio.run(GenerativePlanner(llm_client=llm).plan("a small table"))

    assert llm.calls == 2
    assert plan.name == "llm_scene"
    assert plan.area is not None and plan.area["width"] == pytest.approx(6.0)
    assert [node.id for node in plan.nodes] == ["table"]


@pytest.mark.parametrize("prompt", ["Кровать", "кровать", "Bed"])
def test_single_family_prompt_cannot_be_substituted_by_a_box(prompt: str) -> None:
    primitive = '{"nodes":[{"id":"bed","family":"box","params":{"width":1.6,"depth":2.1,"height":0.45}}]}'
    bed = '{"nodes":[{"id":"bed","family":"bed"}]}'
    llm = FakeLLM([primitive, bed])
    trace: dict[str, Any] = {}
    plan = asyncio.run(GenerativePlanner(llm_client=llm).plan(prompt, trace=trace))
    assert [node.family for node in plan.nodes] == ["bed"]
    assert trace["attempts"] == 2
    assert "missing required family 'bed'" in trace["validation_errors"][0]
    assert [node.family for node in GenerativePlanner().deterministic_plan(prompt).nodes] == ["bed"]


def test_planner_rejects_unknown_families_and_bad_params() -> None:
    planner = GenerativePlanner()
    with pytest.raises(PlanValidationError, match="could not identify"):
        planner.deterministic_plan("make something beautiful")

    bad = {
        "nodes": [{"id": "table", "family": "table", "params": {"height": "0m"}}],
    }
    with pytest.raises(PlanValidationError, match="height"):
        PlanDAG.from_dict(bad)


def test_modeler_instantiates_and_normalizes_families() -> None:
    plan = PlanDAG.from_dict({
        "name": "test_scene",
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {"id": "table", "family": "table", "params": {"width": "1.2m"}, "role": "furniture"},
            {"id": "chair", "family": "chair", "role": "furniture", "count": 3},
        ],
    })
    scene = GenerativeModeler().instantiate(plan)

    assert [obj.id for obj in scene.objects] == ["table", "chair_1", "chair_2", "chair_3"]
    table = scene.get("table")
    assert table is not None
    assert table.params["width"] == pytest.approx(1.2)
    assert table.local_max[2] == pytest.approx(0.75)
    assert "position" not in table.params
    assert all(obj.group_id == "chair" for obj in scene.objects[1:])

    restored = SceneSpec.from_dict(scene.to_dict())
    assert restored.get("table") is not None
    assert restored.get("table").params == table.params


def test_layout_seats_chairs_around_table_without_overlaps() -> None:
    scene = build_scene("a wooden table with four chairs in a 5x4 room")
    warnings = scene.metadata["layout_warnings"]
    assert warnings == []

    table = scene.get("table")
    chairs = [obj for obj in scene.objects if obj.family == "chair"]
    assert table is not None
    assert len(chairs) == 4
    for chair in chairs:
        assert not xy_overlap(chair, table)
        target = (-chair.position[0], -chair.position[1])
        forward = Transform((0, 0, 0), chair.rotation).apply((0, -1, 0))
        dot = forward[0] * target[0] + forward[1] * target[1]
        length = (target[0] ** 2 + target[1] ** 2) ** 0.5
        assert dot / length > 0.8

    positions = [chair.position for chair in chairs]
    assert len(set(positions)) == 4

    restored = SceneSpec.from_dict(scene.to_dict())
    repeated = SceneLayout().arrange(restored)
    assert [obj.position for obj in repeated.objects] == [obj.position for obj in scene.objects]


def test_layout_seats_chairs_around_a_moved_table() -> None:
    plan = PlanDAG.from_dict({
        "environment": "room",
        "nodes": [
            {
                "id": "room",
                "family": "room",
                "role": "structure",
                "params": {"width": 5, "depth": 4},
                "placement": {"mode": "explicit", "position": [3, 2, 0]},
            },
            {"id": "table", "family": "table", "role": "furniture"},
            {
                "id": "chair",
                "family": "chair",
                "role": "furniture",
                "count": 2,
                "depends_on": ["table"],
                "placement": {"mode": "around", "gap": 0.25},
            },
        ],
    })
    scene = SceneLayout().arrange(GenerativeModeler().instantiate(plan))
    table = scene.get("table")
    chairs = [obj for obj in scene.objects if obj.family == "chair"]
    assert table is not None
    assert table.position[:2] == pytest.approx((3.0, 2.0))
    assert len(chairs) == 2
    for chair in chairs:
        assert chair.position[0] == pytest.approx(3.0, abs=1.4)
        assert chair.position[1] == pytest.approx(2.0, abs=1.4)
        assert not xy_overlap(chair, table)
    assert scene.metadata["layout_warnings"] == []


def test_layout_snaps_wall_family_to_wall() -> None:
    scene = build_scene("a bookshelf in a 5x4 room")
    shelf = next(obj for obj in scene.objects if obj.family == "shelf")

    assert shelf.rotation[2] == pytest.approx(0.0)
    assert shelf.position[1] == pytest.approx(2.0 - 0.3 - 0.15)
    lo, hi = shelf.world_aabb()
    assert lo[1] >= -2.0 and hi[1] <= 2.0


def test_layout_stacks_anchor_on_dependency() -> None:
    plan = PlanDAG.from_dict({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {"id": "table", "family": "table", "role": "furniture"},
            {
                "id": "box",
                "family": "box",
                "role": "prop",
                "depends_on": ["table"],
                "placement": {"mode": "anchor"},
            },
        ],
    })
    scene = SceneLayout().arrange(GenerativeModeler().instantiate(plan))
    table = scene.get("table")
    box = scene.get("box")
    assert table is not None and box is not None
    assert box.position[2] == pytest.approx(table.local_max[2])
    assert box.position[0] == pytest.approx(table.position[0])
    assert box.position[1] == pytest.approx(table.position[1])
    assert scene.metadata["layout_warnings"] == []


def test_layout_scatter_is_deterministic_and_avoids_overlaps() -> None:
    scene = build_scene("a cabin in a forest with six pine trees")
    assert scene.area is not None and scene.area["width"] == 20.0
    trees = [obj for obj in scene.objects if obj.family == "tree_procedural"]
    assert len(trees) == 6
    assert scene.metadata["layout_warnings"] == []
    for index, tree in enumerate(trees):
        for other in trees[index + 1:]:
            assert not xy_overlap(tree, other)
        lo, hi = tree.world_aabb()
        assert lo[0] >= -10.0 and hi[0] <= 10.0
        assert lo[1] >= -10.0 and hi[1] <= 10.0

    restored = SceneSpec.from_dict(scene.to_dict())
    repeated = SceneLayout().arrange(restored)
    assert [obj.position for obj in repeated.objects] == [obj.position for obj in scene.objects]


def test_layout_respects_circulation_keep_out() -> None:
    scene = build_scene(
        "a box in a 5x4 room",
        {"circulation": [{"min": [-0.75, -0.75], "max": [0.75, 0.75]}]},
    )
    box = next(obj for obj in scene.objects if obj.family == "box")
    lo, hi = box.world_aabb()
    inside_keep_out = lo[0] < 0.75 and hi[0] > -0.75 and lo[1] < 0.75 and hi[1] > -0.75
    assert not inside_keep_out
    assert scene.metadata["layout_warnings"] == []


def test_strict_layout_accepts_table_and_chairs_in_room() -> None:
    scene = build_scene("a wooden table with four chairs in a 5x4 room", strict=True)

    assert scene.metadata["layout_warnings"] == []
    assert len(scene.objects) == 6
    assert len({obj.id for obj in scene.objects}) == 6
    assert len([obj for obj in scene.objects if obj.family == "chair"]) == 4
    for obj in scene.objects:
        if obj.family != "room":
            assert obj.world_aabb()[0][2] == pytest.approx(0.0)


def test_strict_layout_keeps_rule_metadata() -> None:
    scene = build_scene(
        "a table in a 5x4 room",
        {"margin": 0.25, "clearance": 0.2, "seed": 7},
        strict=True,
    )

    assert scene.seed == 7
    assert scene.metadata["layout"]["margin"] == pytest.approx(0.25)
    assert scene.metadata["layout"]["clearance"] == pytest.approx(0.2)
    assert scene.metadata["layout"]["object_count"] == len(scene.objects)


def test_strict_layout_rejects_unknown_rule_key() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{"id": "table", "family": "table", "role": "furniture"}],
    })

    with pytest.raises(LayoutError, match="unsupported key"):
        SceneLayout().arrange(scene, {"coridor": [{"min": [0, 0], "max": [1, 1]}]}, strict=True)


def test_strict_layout_rejects_duplicate_rooms() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "nodes": [
            {"id": "room_a", "family": "room", "role": "structure"},
            {"id": "room_b", "family": "room", "role": "structure"},
        ],
    })

    with pytest.raises(LayoutError, match="multiple rooms"):
        SceneLayout().arrange(scene, strict=True)

    arranged = SceneLayout().arrange(scene)
    assert len([obj for obj in arranged.objects if obj.family == "room"]) == 2


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        pytest.param("nonfinite", "must be finite", id="nonfinite"),
        pytest.param("empty", "empty x extent", id="empty"),
        pytest.param("mismatch", "does not match table geometry", id="geometry-mismatch"),
    ],
)
def test_strict_layout_rejects_invalid_object_bounds(mutation: str, message: str) -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{"id": "table", "family": "table", "role": "furniture"}],
    })
    table = scene.get("table")
    assert table is not None
    if mutation == "nonfinite":
        table.local_max = (float("inf"), table.local_max[1], table.local_max[2])
    elif mutation == "empty":
        table.local_max = (table.local_min[0], table.local_max[1], table.local_max[2])
    else:
        table.local_max = (table.local_max[0] + 0.5, table.local_max[1], table.local_max[2])

    with pytest.raises(LayoutError, match=message):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_rejects_duplicate_object_ids() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {"id": "table", "family": "table", "role": "furniture"},
            {"id": "box", "family": "box", "role": "prop"},
        ],
    })
    scene.objects[1].id = scene.objects[0].id

    with pytest.raises(LayoutError, match="duplicate object id"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_inherits_hard_area_center_for_size_override() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4, "center": [3, 2]},
        "nodes": [
            {
                "id": "room",
                "family": "room",
                "role": "structure",
                "params": {"width": 5.0, "depth": 4.0},
                "placement": {"mode": "explicit", "position": [3, 2, 0]},
            },
            {
                "id": "table",
                "family": "table",
                "role": "furniture",
                "placement": {"mode": "explicit", "position": [3, 2, 0]},
            },
        ],
    })

    arranged = SceneLayout().arrange(scene, {"area": {"width": 5, "depth": 4}}, strict=True)

    assert arranged.area is not None
    assert arranged.area["center"] == pytest.approx((3.0, 2.0))
    assert arranged.metadata["layout_warnings"] == []


def test_strict_layout_allows_standalone_structure_within_area() -> None:
    scene = build_scene("a wall", strict=True)

    wall = scene.get("wall")
    assert wall is not None
    lo, hi = wall.world_aabb()
    assert scene.area is not None
    assert lo[0] >= -scene.area["width"] / 2
    assert hi[0] <= scene.area["width"] / 2
    assert scene.metadata["layout_warnings"] == []


def test_strict_layout_rejects_out_of_bounds_explicit_placement() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{
            "id": "table",
            "family": "table",
            "role": "furniture",
            "placement": {"mode": "explicit", "position": [10, 0, 0]},
        }],
    })

    with pytest.raises(LayoutError, match="outside the layout area"):
        SceneLayout().arrange(scene, strict=True)


@pytest.mark.parametrize(
    ("box_x", "message"),
    [
        pytest.param(0.0, "bounds intersect", id="intersection"),
        pytest.param(1.35, "clearance", id="clearance"),
    ],
)
def test_strict_layout_rejects_intersections_and_clearance(box_x: float, message: str) -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {
                "id": "table",
                "family": "table",
                "role": "furniture",
                "placement": {"mode": "explicit", "position": [0, 0, 0]},
            },
            {
                "id": "box",
                "family": "box",
                "role": "prop",
                "placement": {"mode": "explicit", "position": [box_x, 0, 0]},
            },
        ],
    })

    with pytest.raises(LayoutError, match=message):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_rejects_floating_object() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{
            "id": "box",
            "family": "box",
            "role": "prop",
            "placement": {"mode": "explicit", "position": [0, 0, 1]},
        }],
    })

    with pytest.raises(LayoutError, match="not grounded"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_rejects_object_above_room_height() -> None:
    scene = instantiate_scene({"nodes": [
        {"id": "room", "family": "room", "role": "structure", "params": {"ceiling": True}},
        {"id": "box", "family": "box", "params": {"height": 3}},
    ]})
    with pytest.raises(LayoutError, match="above the room height 2.7m"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_accepts_grounded_anchor_contact() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {"id": "table", "family": "table", "role": "furniture"},
            {
                "id": "box",
                "family": "box",
                "role": "prop",
                "depends_on": ["table"],
                "placement": {"mode": "anchor"},
            },
        ],
    })
    arranged = SceneLayout().arrange(scene, strict=True)

    table = arranged.get("table")
    box = arranged.get("box")
    assert table is not None and box is not None
    assert box.world_aabb()[0][2] == pytest.approx(table.world_aabb()[1][2])
    assert arranged.metadata["layout_warnings"] == []


def test_strict_layout_rejects_unsupported_anchor() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {"id": "table", "family": "table", "role": "furniture"},
            {
                "id": "box",
                "family": "box",
                "role": "prop",
                "depends_on": ["table"],
                "placement": {"mode": "anchor", "offset": [2.0, 0.0]},
            },
        ],
    })

    with pytest.raises(LayoutError, match="not over anchor"):
        SceneLayout().arrange(scene, strict=True)


@pytest.mark.parametrize("ceiling", [False, True])
def test_strict_layout_requires_a_surface_above_room(ceiling: bool) -> None:
    scene = instantiate_scene({"environment": "site", "nodes": [
        {"id": "room", "family": "room", "role": "structure", "params": {"ceiling": ceiling}},
        {"id": "box", "family": "box", "depends_on": ["room"], "placement": {"mode": "anchor"}},
    ]})
    if not ceiling:
        with pytest.raises(LayoutError, match="has no top surface"):
            SceneLayout().arrange(scene, strict=True)
    else:
        arranged = SceneLayout().arrange(scene, strict=True)
        room, box = arranged.get("room"), arranged.get("box")
        assert room is not None and box is not None
        assert box.world_aabb()[0][2] == pytest.approx(room.world_aabb()[1][2])


def test_strict_layout_rejects_enclosure_area_mismatch() -> None:
    scene = GenerativeModeler().instantiate(GenerativePlanner().deterministic_plan("a room"))
    assert scene.area is None

    with pytest.raises(LayoutError, match="interior 5 x 4 m conflicts with layout area 6 x 5 m"):
        SceneLayout().arrange(scene, {"area": {"width": 6, "depth": 5}}, strict=True)


def test_strict_layout_refuses_to_override_plan_area() -> None:
    scene = GenerativeModeler().instantiate(
        GenerativePlanner().deterministic_plan("a table in a 5x4 room")
    )
    assert scene.area is not None
    assert scene.area["width"] == pytest.approx(5.0)

    with pytest.raises(LayoutError, match="refusing to override"):
        SceneLayout().arrange(scene, {"area": {"width": 6, "depth": 5}}, strict=True)

    with pytest.raises(LayoutError, match="unsupported key"):
        SceneLayout().arrange(
            scene, {"area": {"width": 5, "depth": 4, "shape": "circle"}}, strict=True
        )

    overridden = SceneLayout().arrange(scene, {"area": {"width": 6, "depth": 5}})
    assert overridden.area is not None and overridden.area["width"] == pytest.approx(6.0)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        pytest.param("rotate", "not axis-aligned", id="rotation"),
        pytest.param("shift", "conflicts with layout area center", id="center"),
        pytest.param("elevate", "room floor must be at ground level", id="floor"),
    ],
)
def test_strict_layout_rejects_misaligned_enclosure(mutation: str, message: str) -> None:
    scene = build_scene("a room")
    room = scene.get("room")
    assert room is not None
    if mutation == "rotate":
        room.rotation = (0.0, 0.0, 45.0)
    elif mutation == "elevate":
        room.placement["position"] = [0.0, 0.0, 0.1]
    else:
        room.placement["position"] = [0.5, 0.0, 0.0]

    with pytest.raises(LayoutError, match=message):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_checks_enclosure_interior_through_geometry() -> None:
    scene = build_scene("a room")
    room = scene.get("room")
    assert room is not None
    room.params["width"] = 4.0
    room.params["depth"] = 3.0
    room.local_min = (-2.2, -1.7, -0.15)
    room.local_max = (2.2, 1.7, 2.7)

    with pytest.raises(LayoutError, match="interior 4 x 3 m conflicts with layout area 5 x 4 m"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_accepts_axis_aligned_rotated_enclosure() -> None:
    scene = build_scene("a room")
    room = scene.get("room")
    assert room is not None and scene.area is not None
    room.params["width"] = 4.0
    room.params["depth"] = 5.0
    room.local_min = (-2.2, -2.7, -0.15)
    room.local_max = (2.2, 2.7, 2.7)
    room.rotation = (0.0, 0.0, 90.0)

    arranged = SceneLayout().arrange(scene, strict=True)

    assert arranged.metadata["layout_warnings"] == []
    assert arranged.area is not None
    assert arranged.area["width"] == pytest.approx(5.0)
    assert arranged.area["depth"] == pytest.approx(4.0)


def test_strict_layout_derives_area_from_rotated_enclosure() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "nodes": [{
            "id": "room",
            "family": "room",
            "role": "structure",
            "params": {"width": 4.0, "depth": 5.0},
            "placement": {"mode": "explicit", "position": [0, 0, 0], "rotation": [0, 0, 90]},
        }],
    })
    assert scene.area is None

    arranged = SceneLayout().arrange(scene, strict=True)

    assert arranged.metadata["layout_warnings"] == []
    assert arranged.area is not None
    assert arranged.area["width"] == pytest.approx(5.0)
    assert arranged.area["depth"] == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("circulation", "message"),
    [
        pytest.param([{"min": [0, 0], "max": [0, 0]}], "non-positive size", id="zero-size"),
        pytest.param([{"min": [0, 0]}], "needs min/max", id="malformed"),
        pytest.param([{"min": [-3, -3], "max": [3, 3]}], "no collision-free floor position", id="blocked"),
    ],
)
def test_strict_layout_rejects_unusable_circulation(
    circulation: list[dict[str, Any]], message: str
) -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{"id": "table", "family": "table", "role": "furniture"}],
    })

    with pytest.raises(LayoutError, match=message):
        SceneLayout().arrange(scene, {"circulation": circulation}, strict=True)


def test_strict_layout_rejects_unknown_override() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{"id": "table", "family": "table", "role": "furniture"}],
    })

    with pytest.raises(LayoutError, match="does not match any object id"):
        SceneLayout().arrange(scene, {"overrides": {"ghost": {"mode": "floor"}}}, strict=True)


def test_strict_layout_rejects_impossible_scatter() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 2, "depth": 2},
        "nodes": [{
            "id": "rock",
            "family": "box",
            "role": "scatter",
            "count": 4,
            "placement": {"mode": "scatter"},
        }],
    })

    with pytest.raises(LayoutError, match="no collision-free scatter position"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_rejects_around_collision() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {"id": "table", "family": "table", "role": "furniture"},
            {
                "id": "chair",
                "family": "chair",
                "role": "furniture",
                "count": 2,
                "depends_on": ["table"],
                "placement": {"mode": "around", "gap": 0.25},
            },
            {
                "id": "obstacle",
                "family": "box",
                "role": "prop",
                "params": {"width": 0.3, "depth": 0.3, "height": 0.3},
                "placement": {"mode": "explicit", "position": [0, 0.925, 0]},
            },
        ],
    })

    with pytest.raises(LayoutError, match="bounds intersect"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_rejects_wall_overlap() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [
            {
                "id": "table",
                "family": "table",
                "role": "furniture",
                "params": {"width": 1.2, "depth": 0.5},
                "placement": {"mode": "explicit", "position": [0, 1.4, 0]},
            },
            {
                "id": "shelf",
                "family": "shelf",
                "role": "furniture",
                "placement": {"mode": "wall", "wall": "north"},
            },
        ],
    })

    with pytest.raises(LayoutError, match="bounds intersect"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_does_not_exempt_structures_by_role() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 8, "depth": 6},
        "nodes": [
            {
                "id": "wall",
                "family": "wall",
                "role": "structure",
                "params": {"length": 3.0, "height": 2.7, "thickness": 0.2},
                "placement": {"mode": "explicit", "position": [0, 0, 0]},
            },
            {
                "id": "table",
                "family": "table",
                "role": "furniture",
                "params": {"width": 1.2, "depth": 0.5},
                "placement": {"mode": "explicit", "position": [0, 0, 0]},
            },
        ],
    })

    with pytest.raises(LayoutError, match="bounds intersect"):
        SceneLayout().arrange(scene, strict=True)


def test_strict_layout_grounds_shifted_local_bounds() -> None:
    scene = instantiate_scene({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{"id": "box", "family": "box", "role": "prop"}],
    })
    box = scene.get("box")
    assert box is not None
    box.local_min = (box.local_min[0], box.local_min[1], -0.1)
    box.local_max = (box.local_max[0], box.local_max[1], 0.9)

    arranged = SceneLayout().arrange(scene, strict=True)

    placed = arranged.get("box")
    assert placed is not None
    assert placed.position[2] == pytest.approx(0.1)
    assert placed.world_aabb()[0][2] == pytest.approx(0.0)


def test_renderer_builds_scene_and_writes_assets(tmp_path: Path) -> None:
    scene = build_scene("a wooden table with four chairs in a 5x4 room")
    daemon = FakeDaemon()

    result = asyncio.run(
        GenerativeRenderer(daemon).render(
            scene,
            output_dir=tmp_path,
            settings={"render": {"engine": "EEVEE", "resolution_x": 320, "resolution_y": 240, "samples": 4}},
        )
    )

    methods = daemon.methods()
    assert methods[0] == "clear_scene"
    assert methods.count("add_family") == len(scene.objects)
    assert methods[-3:] == ["render", "export", "export"]
    assert Path(result.render_path).is_file()
    assert result.glb_path and Path(result.glb_path).is_file()
    assert result.blend_path and Path(result.blend_path).is_file()
    assert result.settings["engine"] == "EEVEE"
    assert result.camera["location"][2] > 0
    assert len(result.objects) == len(scene.objects)


def test_fit_camera_aims_at_bounds() -> None:
    bounds = ((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    location, rotation = fit_camera(bounds, aspect=4 / 3)
    target = (0.0, 0.0, 1.0)
    forward = Transform((0, 0, 0), rotation).apply((0, 0, -1))
    direction = (target[0] - location[0], target[1] - location[1], target[2] - location[2])
    length = sum(value ** 2 for value in direction) ** 0.5
    assert sum(f * d for f, d in zip(forward, direction)) / length > 0.999
    assert rotation == camera_euler(location, target)


def test_orchestrator_runs_generative_dag_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    daemon = FakeDaemon()
    orchestrator = Orchestrator()
    orchestrator.agents["generative"] = GenerativeAgent(daemon_client=daemon)

    plan = orchestrator.create_plan(
        "a wooden table with four chairs in a 5x4 room",
        branch=PipelineBranch.GENERATIVE,
        context={
            "output_dir": str(tmp_path / "out"),
            "render_settings": {"render": {"engine": "EEVEE", "resolution_x": 64, "resolution_y": 48, "samples": 1}},
        },
    )
    context = asyncio.run(orchestrator.execute_plan(plan))

    assert [step.function for step in plan.steps] == [
        "planner_plan",
        "parametric_modeler_instantiate",
        "materials_select",
        "layout_arrange",
        "render_scene",
    ]
    assert all(step.status == StepStatus.COMPLETED for step in plan.steps)
    render_artifact = context.get_artifact(plan.steps[-1].id)
    assert render_artifact["render_path"]
    assert Path(render_artifact["render_path"]).is_file()
    assert Path(render_artifact["glb_path"]).is_file()
    assert Path(render_artifact["blend_path"]).is_file()
    layout_artifact = context.get_artifact(plan.steps[-2].id)
    assert layout_artifact["warnings"] == []
    assert context.branch == PipelineBranch.GENERATIVE


def test_renderer_requires_a_daemon() -> None:
    scene = build_scene("a box")
    with pytest.raises(GenerativeError, match="daemon client is required"):
        asyncio.run(GenerativeRenderer().render(scene, output_dir="out"))


def test_planner_trace_reports_deterministic_mode() -> None:
    trace: dict[str, Any] = {}
    plan = asyncio.run(GenerativePlanner().plan("a wooden table", trace=trace))

    assert plan.nodes
    assert trace["mode"] == "deterministic"
    assert trace["attempts"] == 0
    assert trace["validation_errors"] == []
    assert "reason" in trace
    assert "LLM" in trace["reason"]


def test_planner_trace_survives_bounded_llm_failures() -> None:
    bad = json.dumps({
        "environment": "room",
        "nodes": [{"id": "sofa", "family": "sofa", "role": "furniture"}],
    })
    llm = FakeLLM([bad, bad, bad], model="local-test")
    trace: dict[str, Any] = {}

    with pytest.raises(PlanValidationError, match="planner failed"):
        asyncio.run(GenerativePlanner(llm_client=llm, max_attempts=3).plan("a sofa", trace=trace))

    assert llm.calls == 3
    assert trace["mode"] == "llm"
    assert trace["attempts"] == 3
    assert trace["response_model"] == "local-test"
    assert "reason" not in trace
    assert trace["validation_errors"]
    assert all(isinstance(item, str) and len(item) <= 300 for item in trace["validation_errors"])


def test_planner_repairs_conflicting_area() -> None:
    conflict = json.dumps({
        "environment": "room",
        "area": {"width": 4, "depth": 4},
        "nodes": [{"id": "table", "family": "table", "role": "furniture", "placement": {"mode": "floor"}}],
    })
    valid = json.dumps({
        "environment": "room",
        "area": {"width": 5, "depth": 4},
        "nodes": [{"id": "table", "family": "table", "role": "furniture", "placement": {"mode": "floor"}}],
    })
    llm = FakeLLM([conflict, valid])
    trace: dict[str, Any] = {}

    plan = asyncio.run(
        GenerativePlanner(llm_client=llm).plan(
            "a table", {"area": {"width": 5, "depth": 4}}, trace=trace
        )
    )

    assert llm.calls == 2
    assert plan.area is not None
    assert plan.area["width"] == pytest.approx(5.0)
    assert plan.area["depth"] == pytest.approx(4.0)
    assert trace["attempts"] == 2
    assert any("conflicts" in item for item in trace["validation_errors"])


def test_planner_fills_area_and_repairs_missing_required_family() -> None:
    missing_chair = json.dumps({
        "environment": "room",
        "nodes": [{"id": "table", "family": "table", "role": "furniture", "placement": {"mode": "floor"}}],
    })
    corrected = json.dumps({
        "environment": "room",
        "nodes": [
            {"id": "table", "family": "table", "role": "furniture", "placement": {"mode": "floor"}},
            {
                "id": "chair",
                "family": "chair",
                "role": "furniture",
                "count": 2,
                "depends_on": ["table"],
                "placement": {"mode": "around", "gap": 0.25},
            },
        ],
    })
    constraints = {
        "area": {"width": 5, "depth": 4},
        "params": {"table": {"width": "1.2m", "depth": "0.7m"}},
        "counts": {"chair": 4},
    }
    llm = FakeLLM([missing_chair, corrected])
    trace: dict[str, Any] = {}

    plan = asyncio.run(GenerativePlanner(llm_client=llm).plan("a table with chairs", constraints, trace=trace))

    assert llm.calls == 2
    assert plan.area is not None
    assert plan.area["width"] == pytest.approx(5.0)
    by_family = {node.family: node for node in plan.nodes}
    assert by_family["table"].params["width"] == "1.2m"
    assert by_family["chair"].count == 4
    assert by_family["chair"].depends_on == ["table"]
    assert any("missing required family" in item for item in trace["validation_errors"])

    scene = GenerativeModeler().instantiate(plan)
    chairs = [obj for obj in scene.objects if obj.family == "chair"]
    assert len(chairs) == 4
    table = scene.get("table")
    assert table is not None
    assert table.params["width"] == pytest.approx(1.2)
    assert table.params["depth"] == pytest.approx(0.7)


def test_planner_refusal_is_reported_without_fallback() -> None:
    llm = FakeLLM([json.dumps({"refusal": "no matching family in the catalog"})])
    trace: dict[str, Any] = {}

    with pytest.raises(PlanValidationError, match="model refused"):
        asyncio.run(GenerativePlanner(llm_client=llm).plan("an impossible object", trace=trace))

    assert llm.calls == 1
    assert trace["mode"] == "llm"
    assert trace["attempts"] == 1
    assert any("refused" in item for item in trace["validation_errors"])


def test_planner_transport_failure_does_not_fall_back() -> None:
    trace: dict[str, Any] = {}

    with pytest.raises(RuntimeError, match="connection refused"):
        asyncio.run(GenerativePlanner(llm_client=ExplodingLLM()).plan("a table", trace=trace))

    assert trace["mode"] == "llm"
    assert trace["attempts"] == 1
    assert any("connection refused" in item for item in trace["validation_errors"])


def test_plan_rejects_invalid_counts_params_and_nonfinite_values() -> None:
    with pytest.raises(PlanValidationError, match="whole number"):
        PlanDAG.from_dict({"nodes": [{"id": "table", "family": "table", "count": 1.5}]})
    with pytest.raises(PlanValidationError, match="integer"):
        PlanDAG.from_dict({"nodes": [{"id": "table", "family": "table", "count": True}]})
    for params in (
        {"type": "chair"},
        {"family": "chair"},
        {"position": [0, 0, 0]},
        {"rotation": [0, 0, 0]},
    ):
        with pytest.raises(PlanValidationError, match="must not override"):
            PlanDAG.from_dict({"nodes": [{"id": "table", "family": "table", "params": params}]})

    with pytest.raises(PlanValidationError, match="finite"):
        PlanDAG.from_dict({
            "area": {"width": float("inf"), "depth": 4},
            "nodes": [{"id": "table", "family": "table"}],
        })
    with pytest.raises(PlanValidationError, match="finite"):
        PlanDAG.from_dict({
            "nodes": [{"id": "table", "family": "table", "params": {"height": float("nan")}}],
        })
    with pytest.raises(PlanValidationError, match="finite"):
        PlanDAG.from_dict({
            "nodes": [{
                "id": "table",
                "family": "table",
                "placement": {"mode": "explicit", "position": [0, float("nan"), 0]},
            }],
        })


def test_unknown_family_error_stays_compact() -> None:
    with pytest.raises(PlanValidationError) as excinfo:
        PlanDAG.from_dict({"nodes": [{"id": "weird", "family": "quantum_sofa"}]})

    message = str(excinfo.value)
    assert "unknown family" in message
    assert len(message) < 400


def test_explicit_constraints_are_authoritative_and_reject_an_llm() -> None:
    nodes = [
        {"id": "table", "family": "table", "role": "furniture", "placement": {"mode": "floor"}},
        {
            "id": "chair",
            "family": "chair",
            "role": "furniture",
            "count": 2,
            "depends_on": ["table"],
            "placement": {"mode": "around", "gap": 0.25},
        },
    ]
    constraints = {
        "nodes": nodes,
        "area": {"width": 5, "depth": 4},
        "params": {"table": {"width": "1.2m"}},
        "counts": {"chair": 4},
        "environment": "room",
        "name": "explicit_scene",
    }
    trace: dict[str, Any] = {}

    plan = asyncio.run(GenerativePlanner().plan("ignored by explicit constraints", constraints, trace=trace))

    assert trace["mode"] == "explicit"
    assert trace["attempts"] == 0
    assert "reason" in trace
    assert plan.name == "explicit_scene"
    assert plan.area is not None and plan.area["width"] == pytest.approx(5.0)
    by_family = {node.family: node for node in plan.nodes}
    assert by_family["table"].params["width"] == "1.2m"
    assert by_family["chair"].count == 4
    assert len(GenerativeModeler().instantiate(plan).objects) == 5

    llm = FakeLLM([])
    with pytest.raises(PlanValidationError, match="explicit plan"):
        asyncio.run(GenerativePlanner(llm_client=llm).plan("ignored", {"nodes": nodes}))
    assert llm.calls == 0


def test_planner_room_size_conflicts_with_area() -> None:
    plan = GenerativePlanner().deterministic_plan("a room", {"area": {"width": 6, "depth": 5}})
    room = next(node for node in plan.nodes if node.family == "room")
    assert room.params["width"] == pytest.approx(6.0)
    assert room.params["depth"] == pytest.approx(5.0)
    assert GenerativeModeler().instantiate(plan).area is not None

    conflict = json.dumps({
        "environment": "room",
        "area": {"width": 6, "depth": 5},
        "nodes": [{
            "id": "room",
            "family": "room",
            "role": "structure",
            "params": {"width": 5, "depth": 4},
            "placement": {"mode": "explicit", "position": [0, 0, 0]},
        }],
    })
    trace: dict[str, Any] = {}
    with pytest.raises(PlanValidationError, match="planner failed"):
        asyncio.run(
            GenerativePlanner(llm_client=FakeLLM([conflict, conflict]), max_attempts=2).plan(
                "a room", {"area": {"width": 6, "depth": 5}}, trace=trace
            )
        )
    assert any("room width" in item for item in trace["validation_errors"])

    with pytest.raises(PlanValidationError, match="conflicts"):
        asyncio.run(
            GenerativePlanner().plan(
                "a room",
                {"area": {"width": 6, "depth": 5}, "params": {"room": {"width": 5, "depth": 4}}},
            )
        )


def test_modeler_rejects_plainly_impossible_footprints() -> None:
    plan = GenerativePlanner().deterministic_plan(
        "a table in a room",
        {"area": {"width": 2, "depth": 2}, "params": {"table": {"width": "5m", "depth": "1m"}}},
    )
    with pytest.raises(PlanValidationError, match="cannot fit"):
        GenerativeModeler().instantiate(plan)


def test_planner_allows_diagonally_placeable_footprint() -> None:
    plan = GenerativePlanner().deterministic_plan(
        "a table in a room",
        {"area": {"width": 5, "depth": 4}, "params": {"table": {"width": "6m", "depth": "1m"}}},
    )
    assert plan.area is not None
    assert plan.area["width"] == pytest.approx(5.0)
    scene = GenerativeModeler().instantiate(plan)
    assert scene.get("table") is not None


def test_planner_treats_null_nodes_as_explicit_and_rejects_it() -> None:
    trace: dict[str, Any] = {}
    with pytest.raises(PlanValidationError, match="constraints.nodes must be an array"):
        asyncio.run(GenerativePlanner().plan("a table", {"nodes": None}, trace=trace))
    assert trace["mode"] == "explicit"
    assert trace["attempts"] == 0
    assert trace["validation_errors"]


def test_planner_constraints_area_overrides_prompt_area() -> None:
    plan = GenerativePlanner().deterministic_plan(
        "a table in a 4x3m room", {"area": {"width": 5, "depth": 4}}
    )
    assert plan.area is not None
    assert plan.area["width"] == pytest.approx(5.0)
    assert plan.area["depth"] == pytest.approx(4.0)
    room = next(node for node in plan.nodes if node.family == "room")
    assert room.params["width"] == pytest.approx(5.0)
    assert room.params["depth"] == pytest.approx(4.0)


def test_planner_handles_real_prompts_with_hard_constraints() -> None:
    single = "One dining table 1.2 m wide, 0.7 m deep and 0.75 m tall; no other objects"
    single_plan = GenerativePlanner().deterministic_plan(
        single,
        {"params": {"table": {"width": "1.2m", "depth": "0.7m", "height": "0.75m"}}},
    )
    assert [node.family for node in single_plan.nodes] == ["table"]
    assert single_plan.nodes[0].params["width"] == "1.2m"
    single_scene = GenerativeModeler().instantiate(single_plan)
    assert len(single_scene.objects) == 1
    table = single_scene.get("table")
    assert table is not None
    assert table.params["width"] == pytest.approx(1.2)
    assert table.params["depth"] == pytest.approx(0.7)
    assert table.local_max[2] == pytest.approx(0.75)

    scene_prompt = "In a 5x4m room put a 1.2m by 0.7m dining table with 4 chairs around it"
    scene_plan = GenerativePlanner().deterministic_plan(
        scene_prompt,
        {
            "area": {"width": 5, "depth": 4},
            "params": {"table": {"width": "1.2m", "depth": "0.7m"}},
            "counts": {"chair": 4},
        },
    )
    assert scene_plan.area is not None
    assert scene_plan.area["width"] == pytest.approx(5.0)
    assert scene_plan.area["depth"] == pytest.approx(4.0)
    by_family = {node.family: node for node in scene_plan.nodes}
    assert by_family["chair"].count == 4
    assert by_family["chair"].depends_on == ["table"]
    assert by_family["chair"].placement["mode"] == "around"
    scene = GenerativeModeler().instantiate(scene_plan)
    assert len([obj for obj in scene.objects if obj.family == "chair"]) == 4
    table = scene.get("table")
    assert table is not None
    assert table.params["width"] == pytest.approx(1.2)
    assert table.params["depth"] == pytest.approx(0.7)

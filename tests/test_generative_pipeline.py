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
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        self.calls += 1
        if not self.responses:
            raise RuntimeError("no scripted LLM response left")
        return {"choices": [{"message": {"role": "assistant", "content": self.responses.pop(0)}}]}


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


def build_scene(prompt: str, rules: dict[str, Any] | None = None) -> SceneSpec:
    plan = GenerativePlanner().deterministic_plan(prompt)
    scene = GenerativeModeler().instantiate(plan)
    return SceneLayout().arrange(scene, rules)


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
        "layout_arrange",
        "render_scene",
    ]
    assert all(step.status == StepStatus.COMPLETED for step in plan.steps)
    render_artifact = context.get_artifact(plan.steps[-1].id)
    assert render_artifact["render_path"]
    assert Path(render_artifact["render_path"]).is_file()
    assert Path(render_artifact["glb_path"]).is_file()
    assert Path(render_artifact["blend_path"]).is_file()
    layout_artifact = context.get_artifact(plan.steps[2].id)
    assert layout_artifact["warnings"] == []
    assert context.branch == PipelineBranch.GENERATIVE


def test_renderer_requires_a_daemon() -> None:
    scene = build_scene("a box")
    with pytest.raises(GenerativeError, match="daemon client is required"):
        asyncio.run(GenerativeRenderer().render(scene, output_dir="out"))

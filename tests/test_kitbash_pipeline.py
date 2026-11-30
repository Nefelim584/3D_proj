"""Unit and fake-daemon tests for the kitbash asset pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assets import AssetDatabase, AssetError, AssetMatch, AssetRecord
from shapeforge.generative import SceneObject, SceneSpec
from shapeforge.kitbash import (
    AssetRetriever,
    KitbashError,
    SceneComposer,
    SceneValidator,
    mmr_select,
)
from shapeforge.orchestrator import GenerativeAgent, KitbashAgent, Orchestrator
from shapeforge.types import ExecutionContext, PipelineBranch, StepStatus


class FakeDaemon:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, method: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        params = dict(params or {})
        self.calls.append((method, params))
        if method == "import_asset":
            return {"object_id": params.get("name"), "mesh_count": 2, "object_count": 2}
        if method == "add_family":
            return {"object_id": params.get("name"), "mesh_count": 3}
        if method == "render":
            Path(params["output_path"]).write_bytes(b"png")
            return {"success": True}
        if method == "export":
            Path(params["path"]).write_bytes(b"asset")
            return {"path": params["path"], "format": params.get("format")}
        return {"success": True}

    def methods(self) -> list[str]:
        return [method for method, _params in self.calls]


def record(
    asset_id: str,
    *,
    category: str = "furniture",
    style: str | None = "rustic",
    tags: list[str] | None = None,
    dimensions: dict[str, float] | None = None,
    path: str = "",
    placement: dict[str, Any] | None = None,
) -> AssetRecord:
    return AssetRecord(
        id=asset_id,
        path=path or f"/tmp/{asset_id}.glb",
        name=asset_id.replace("_", " ").title(),
        category=category,
        style=style,
        tags=tags or [category],
        dimensions=dimensions or {"width": 1.0, "depth": 1.0, "height": 1.0},
        placement=placement or {},
    )


def context() -> ExecutionContext:
    return ExecutionContext(
        session_id="kitbash-test",
        user_prompt="rustic table and pine trees",
        branch=PipelineBranch.KITBASH,
    )


def test_scan_reads_sidecars_and_infers_metadata(tmp_path: Path) -> None:
    (tmp_path / "oak_table.glb").write_bytes(b"glb")
    (tmp_path / "oak_table.meta.json").write_text(json.dumps({
        "id": "oak_table",
        "category": "furniture",
        "style": "rustic",
        "tags": ["oak", "table", "dining"],
        "dimensions": {"width": "1.6m", "depth": "90cm", "height": "75cm"},
        "anchors": [{"name": "top", "position": [0, 0, "75cm"], "kind": "surface"}],
    }))
    (tmp_path / "pine_tree.obj").write_bytes(b"obj")

    database = AssetDatabase(tmp_path / "catalog.json")
    records = database.scan(tmp_path)

    by_id = {item.id: item for item in records}
    table = by_id["oak_table"]
    assert table.dimensions == {"width": 1.6, "depth": 0.9, "height": 0.75}
    assert table.anchor("top") is not None
    assert table.version and len(table.version) == 12
    pine = by_id["pine_tree"]
    assert pine.category == "nature"
    assert "pine" in pine.tags
    with pytest.raises(AssetError, match="no dimensions"):
        pine.local_bounds()


def test_asset_database_persists_and_filters(tmp_path: Path) -> None:
    database = AssetDatabase(tmp_path / "catalog.json")
    database.upsert(record("oak_table", tags=["oak", "table"]))
    database.upsert(record("pine_tree", category="nature", tags=["pine", "tree"]))
    database.save()

    restored = AssetDatabase(tmp_path / "catalog.json")
    assert len(restored) == 2

    matches = restored.search("oak table", {"category": "furniture"})
    assert [match.asset.id for match in matches] == ["oak_table"]
    assert restored.search("table", {"tags_all": ["oak"]})[0].asset.id == "oak_table"
    assert restored.search("table", {"max_dimensions": {"height": "50cm"}}) == []


def test_mmr_prefers_diverse_results() -> None:
    first = record("chair_a", tags=["chair", "wood", "rustic"])
    second = record("chair_b", tags=["chair", "wood", "rustic"])
    different = record("pine_c", category="nature", tags=["pine", "forest"])
    matches = [
        AssetMatch(first, 10.0),
        AssetMatch(second, 9.0),
        AssetMatch(different, 5.0),
    ]

    chosen = mmr_select(matches, 2, lambda_=0.5)
    assert [match.asset.id for match in chosen] == ["chair_a", "pine_c"]


def test_retriever_validates_limit() -> None:
    retriever = AssetRetriever(AssetDatabase())
    with pytest.raises(KitbashError, match="positive integer"):
        retriever.search("table", limit=0)


def test_composer_derives_hero_and_scatter() -> None:
    table = record("oak_table", tags=["oak", "table"])
    tree = record(
        "pine_tree",
        category="nature",
        tags=["pine", "tree"],
        dimensions={"width": 3.0, "depth": 3.0, "height": 6.0},
    )
    scene = SceneComposer().compose([table, tree], {"area": {"width": 10, "depth": 10}})

    elements = scene.metadata["composition"]["elements"]
    assert elements[0]["asset_id"] == "oak_table"
    assert elements[0]["role"] == "hero"
    assert elements[1]["role"] == "scatter"
    assert scene.metadata["layout_warnings"] == []


def test_composer_places_scatter_and_anchored_props() -> None:
    table = record("oak_table", dimensions={"width": 1.6, "depth": 0.9, "height": 0.75})
    tree = record(
        "pine_tree",
        category="nature",
        tags=["pine", "tree"],
        dimensions={"width": 3.0, "depth": 3.0, "height": 6.0},
        placement={"surface": "floor", "clearance": 0.6},
    )
    vase = record(
        "vase",
        category="decor",
        tags=["vase", "ceramic"],
        dimensions={"width": 0.2, "depth": 0.2, "height": 0.3},
    )
    scene = SceneComposer().compose([table, tree, vase], {
        "area": {"width": 12, "depth": 12},
        "elements": [
            {"id": "table", "asset_id": "oak_table", "role": "hero"},
            {"id": "trees", "asset_id": "pine_tree", "role": "scatter", "count": 3},
            {"id": "vases", "asset_id": "vase", "role": "prop", "count": 2, "anchor_on": "table"},
        ],
    })

    assert scene.metadata["layout_warnings"] == []
    vases = [obj for obj in scene.objects if obj.params["asset_id"] == "vase"]
    assert len(vases) == 2
    assert all(obj.position[2] == pytest.approx(0.75) for obj in vases)
    assert vases[0].position[:2] != vases[1].position[:2]
    report = SceneValidator().validate(scene)
    assert report.valid is True
    assert [issue.code for issue in report.issues] == []


def test_composer_seats_chairs_around_table() -> None:
    table = record("oak_table", dimensions={"width": 1.6, "depth": 0.9, "height": 0.75})
    chair = record(
        "oak_chair",
        dimensions={"width": 0.45, "depth": 0.5, "height": 0.9},
    )
    scene = SceneComposer().compose([table, chair], {
        "area": {"width": 8, "depth": 8},
        "elements": [
            {"id": "table", "asset_id": "oak_table", "role": "hero"},
            {
                "id": "chairs",
                "asset_id": "oak_chair",
                "role": "prop",
                "count": 4,
                "anchor_on": "table",
                "placement": {"mode": "around", "gap": 0.25},
            },
        ],
    })
    chairs = [obj for obj in scene.objects if obj.params["asset_id"] == "oak_chair"]
    assert len(chairs) == 4
    assert len({chair.position for chair in chairs}) == 4
    assert all(chair.position[2] == pytest.approx(0.0) for chair in chairs)
    assert scene.metadata["layout_warnings"] == []
    assert SceneValidator().validate(scene).valid is True


def test_composer_rejects_unknown_asset_and_missing_dimensions() -> None:
    composer = SceneComposer()
    with pytest.raises(KitbashError, match="unknown asset"):
        composer.compose(
            [record("chair")],
            {"elements": [{"id": "x", "asset_id": "missing"}]},
        )

    no_dimensions = AssetRecord(id="mystery", category="props", tags=["mystery"])
    with pytest.raises(KitbashError, match="no dimensions"):
        composer.compose(
            [no_dimensions],
            {"elements": [{"id": "mystery", "asset_id": "mystery", "role": "hero"}]},
        )


def test_validator_detects_collision_floating_and_bounds() -> None:
    def asset_object(object_id: str, position: tuple[float, float, float]) -> SceneObject:
        return SceneObject(
            id=object_id,
            family="asset",
            params={"path": f"{object_id}.glb", "style": "modern"},
            local_min=(-0.5, -0.5, 0.0),
            local_max=(0.5, 0.5, 1.0),
            role="prop",
            position=position,
        )

    scene = SceneSpec(
        name="invalid",
        environment="room",
        area={"width": 3.0, "depth": 3.0, "center": (0.0, 0.0)},  # type: ignore[dict-item]
        objects=[
            asset_object("first", (0.0, 0.0, 0.0)),
            asset_object("second", (0.2, 0.0, 0.0)),
            asset_object("floating", (0.0, 0.0, 1.0)),
            asset_object("outside", (2.0, 0.0, 0.0)),
        ],
    )
    report = SceneValidator().validate(scene)
    codes = {issue.code for issue in report.issues}
    assert report.valid is False
    assert {"collision", "floating", "bounds"} <= codes


def test_validator_style_is_a_warning() -> None:
    scene = SceneSpec(
        area={"width": 10.0, "depth": 10.0, "center": (0.0, 0.0)},  # type: ignore[dict-item]
        objects=[
            SceneObject(
                id="rustic", family="asset", params={"path": "a.glb", "style": "rustic"},
                local_min=(-0.5, -0.5, 0.0), local_max=(0.5, 0.5, 1.0), position=(-3, 0, 0),
            ),
            SceneObject(
                id="modern", family="asset", params={"path": "b.glb", "style": "modern"},
                local_min=(-0.5, -0.5, 0.0), local_max=(0.5, 0.5, 1.0), position=(3, 0, 0),
            ),
        ],
    )
    report = SceneValidator().validate(scene, checks=["style"])
    assert report.valid is True
    assert [issue.code for issue in report.issues] == ["style_mixed"]
    assert report.issues[0].severity == "warning"


def test_kitbash_agent_functions() -> None:
    database = AssetDatabase()
    database.upsert(record("oak_table", tags=["oak", "table"]))
    database.upsert(record("pine_tree", category="nature", tags=["pine", "tree"]))
    agent = KitbashAgent(database=database, daemon_client=FakeDaemon())
    ctx = context()

    retrieved = asyncio.run(agent.execute("retriever_search", {"query": "oak table"}, ctx))
    assert retrieved["count"] >= 1
    assert retrieved["assets"][0]["id"] == "oak_table"

    composed = asyncio.run(agent.execute(
        "composer_compose",
        {
            "assets": retrieved["assets"],
            "constraints": {"elements": [{"id": "table", "asset_id": "oak_table", "role": "hero"}]},
            "area": {"width": 8, "depth": 8},
        },
        ctx,
    ))
    assert composed["object_count"] == 1

    report = asyncio.run(agent.execute(
        "validator_validate",
        {"scene_spec": composed["scene_spec"]},
        ctx,
    ))
    assert report["valid"] is True


def test_orchestrator_runs_kitbash_dag_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    for name in ("oak_table.glb", "pine_tree.glb"):
        (assets_dir / name).write_bytes(b"glb")

    database = AssetDatabase()
    database.upsert(record("oak_table", path=str(assets_dir / "oak_table.glb"), tags=["oak", "table"]))
    database.upsert(record(
        "pine_tree",
        path=str(assets_dir / "pine_tree.glb"),
        category="nature",
        tags=["pine", "tree"],
        dimensions={"width": 3.0, "depth": 3.0, "height": 6.0},
    ))

    daemon = FakeDaemon()
    orchestrator = Orchestrator()
    orchestrator.agents["kitbash"] = KitbashAgent(
        database=database, daemon_client=daemon
    )
    orchestrator.agents["generative"] = GenerativeAgent(daemon_client=daemon)

    plan = orchestrator.create_plan(
        "rustic oak table with pine trees",
        branch=PipelineBranch.KITBASH,
        context={
            "output_dir": str(tmp_path / "out"),
            "constraints": {
                "elements": [
                    {"id": "table", "asset_id": "oak_table", "role": "hero"},
                    {"id": "trees", "asset_id": "pine_tree", "role": "scatter", "count": 2},
                ]
            },
            "area": {"width": 10, "depth": 10},
            "render_settings": {"render": {"engine": "EEVEE", "resolution_x": 64, "resolution_y": 48, "samples": 1}},
        },
    )
    executed = asyncio.run(orchestrator.execute_plan(plan))

    assert [step.function for step in plan.steps] == [
        "retriever_search",
        "composer_compose",
        "validator_validate",
        "render_scene",
    ]
    assert all(step.status == StepStatus.COMPLETED for step in plan.steps)
    assert daemon.methods().count("import_asset") == 3
    assert daemon.methods()[-3:] == ["render", "export", "export"]
    render_artifact = executed.get_artifact(plan.steps[-1].id)
    assert Path(render_artifact["render_path"]).is_file()
    assert Path(render_artifact["glb_path"]).is_file()
    assert Path(render_artifact["blend_path"]).is_file()
    assert {item["kind"] for item in render_artifact["objects"]} == {"asset"}
    validator_artifact = executed.get_artifact(plan.steps[2].id)
    assert validator_artifact["valid"] is True

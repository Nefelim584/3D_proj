"""End-to-end kitbash pipeline: export GLB assets, scan them, compose, render.

Skipped when Blender is not installed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from shapeforge.assets import AssetDatabase
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.generative import GenerativeRenderer
from shapeforge.kitbash import AssetRetriever, SceneComposer, SceneValidator

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

DAEMON_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "shapeforge" / "blender" / "daemon.py"

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]


def test_kitbash_exports_imports_and_renders_assets(tmp_path: Path) -> None:
    assert BLENDER is not None
    assets_dir = tmp_path / "library"
    assets_dir.mkdir()

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {})
            await client.call("add_family", {
                "family": "table",
                "name": "table",
                "params": {"width": "1.2m", "depth": "0.7m", "height": "75cm"},
            })
            await client.call("export", {"path": str(assets_dir / "table.glb"), "format": "GLB"})

            await client.call("clear_scene", {})
            await client.call("add_family", {
                "family": "chair",
                "name": "chair",
                "params": {"width": "45cm", "depth": "50cm", "total_height": "90cm"},
            })
            await client.call("export", {"path": str(assets_dir / "chair.glb"), "format": "GLB"})

            (assets_dir / "table.meta.json").write_text(json.dumps({
                "id": "table_asset",
                "name": "Rustic oak table",
                "category": "furniture",
                "style": "rustic",
                "tags": ["oak", "table", "dining"],
                "dimensions": {"width": 1.2, "depth": 0.7, "height": 0.75},
            }), encoding="utf-8")
            (assets_dir / "chair.meta.json").write_text(json.dumps({
                "id": "chair_asset",
                "name": "Rustic chair",
                "category": "furniture",
                "style": "rustic",
                "tags": ["oak", "chair"],
                "dimensions": {"width": 0.45, "depth": 0.5, "height": 0.9},
            }), encoding="utf-8")

            database = AssetDatabase(tmp_path / "catalog.json")
            records = database.scan(assets_dir)
            assert {record.id for record in records} == {"table_asset", "chair_asset"}
            retrieved = AssetRetriever(database).search("rustic oak table", limit=5)
            assert retrieved[0].id == "table_asset"

            scene = SceneComposer().compose(records, {
                "area": {"width": 5, "depth": 5},
                "elements": [
                    {"id": "table", "asset_id": "table_asset", "role": "hero"},
                    {"id": "chair", "asset_id": "chair_asset", "role": "prop"},
                ],
            })
            assert scene.metadata["layout_warnings"] == []
            report = SceneValidator().validate(scene)
            assert report.valid is True

            probe = await client.call("import_asset", {
                "path": str(assets_dir / "table.glb"),
                "name": "probe_table",
                "transform": {"location": [3, 0, 0]},
            })
            assert probe["mesh_count"] == 5
            assert probe["bounds"]["min"][0] > 2.0

            return await GenerativeRenderer(client).render(
                scene,
                output_dir=tmp_path / "out",
                settings={
                    "render": {
                        "engine": "CYCLES",
                        "resolution_x": 320,
                        "resolution_y": 240,
                        "samples": 4,
                    },
                    "ground": False,
                },
            )
        finally:
            await client.stop_daemon()

    result = asyncio.run(scenario())

    assert len(result.objects) == 2
    assert {item["kind"] for item in result.objects} == {"asset"}
    assert all(item["mesh_count"] and item["mesh_count"] > 0 for item in result.objects)
    for path in (result.render_path, result.glb_path, result.blend_path):
        assert path is not None
        assert Path(path).is_file()
        assert Path(path).stat().st_size > 100

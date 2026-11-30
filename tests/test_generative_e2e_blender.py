"""End-to-end generative pipeline through the real Blender daemon.

Skipped when Blender is not installed.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.generative import (
    GenerativeModeler,
    GenerativePlanner,
    GenerativeRenderer,
    SceneLayout,
)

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


def test_generative_pipeline_builds_and_renders_a_room(tmp_path: Path) -> None:
    assert BLENDER is not None
    plan = GenerativePlanner().deterministic_plan(
        "a wooden table with four chairs in a 5x4 room"
    )
    scene = SceneLayout().arrange(GenerativeModeler().instantiate(plan))
    assert scene.metadata["layout_warnings"] == []

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            return await GenerativeRenderer(client).render(
                scene,
                output_dir=tmp_path,
                settings={
                    "render": {
                        "engine": "CYCLES",
                        "resolution_x": 320,
                        "resolution_y": 240,
                        "samples": 4,
                    },
                    "ground": True,
                },
            )
        finally:
            await client.stop_daemon()

    result = asyncio.run(scenario())

    assert len(result.objects) == len(scene.objects) == 6
    assert all(item["mesh_count"] and item["mesh_count"] > 0 for item in result.objects)
    for path in (result.render_path, result.glb_path, result.blend_path):
        assert path is not None
        assert Path(path).is_file()
        assert Path(path).stat().st_size > 100

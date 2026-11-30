"""Real-Blender tests for procedural materials and GN material assignment."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.generative import camera_euler
from shapeforge.gn_agent import GNAgent
from shapeforge.gn_library import get_tree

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

EXPECTED_PATTERN = {
    "wood": "ShaderNodeTexWave",
    "bark": "ShaderNodeTexNoise",
    "stone": "ShaderNodeTexVoronoi",
    "grass": "ShaderNodeTexNoise",
}


def test_procedural_materials_and_gn_assignment(tmp_path: Path) -> None:
    assert BLENDER is not None

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {})
            await client.call("add_primitive", {"type": "CUBE", "name": "wood_block"})

            materials = {}
            for name in ("wood", "bark", "stone", "grass"):
                materials[name] = await client.call(
                    "add_procedural_material",
                    {"material": name, "object_name": "wood_block"},
                )

            gn_result = await GNAgent(daemon_client=client).generate(
                "cube",
                node_tree=get_tree("cube").to_dict(),
                name="gn_wood_cube",
                material="wood",
            )

            await client.call("clear_scene", {})
            await client.call("add_primitive", {"type": "CUBE", "name": "render_cube"})
            await client.call("add_procedural_material", {
                "material": {"preset": "wood", "name": "RenderWood", "scale": 3.0},
                "object_name": "render_cube",
            })
            location = (3.5, -4.5, 3.0)
            rotation = camera_euler(location, (0.0, 0.0, 0.5))
            await client.call("set_camera", {
                "type": "PERSP",
                "params": {"location": list(location), "rotation": list(rotation), "focal_length": 50.0},
            })
            await client.call("set_lighting", {"rig": "THREE_POINT"})
            render_path = tmp_path / "material.png"
            await client.call("render", {
                "output_path": str(render_path),
                "settings": {
                    "engine": "CYCLES",
                    "resolution_x": 320,
                    "resolution_y": 240,
                    "samples": 4,
                },
            })
            return materials, gn_result, render_path
        finally:
            await client.stop_daemon()

    materials, gn_result, render_path = asyncio.run(scenario())

    for name, material in materials.items():
        assert material["assigned"] is True
        assert material["node_count"] >= 7
        node_types = set(material["node_types"])
        assert {
            "ShaderNodeBsdfPrincipled",
            "ShaderNodeOutputMaterial",
            "ShaderNodeValToRGB",
            "ShaderNodeBump",
        } <= node_types
        assert EXPECTED_PATTERN[name] in node_types

    assert gn_result["success"] is True
    assert gn_result["material"]["assigned"] is True
    assert gn_result["material"]["object_id"] == gn_result["object_id"]
    assert render_path.is_file() and render_path.stat().st_size > 100

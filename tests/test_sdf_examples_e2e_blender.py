"""Real-Blender SDF generation for screw thread, gyroid, and lattice.

Skipped when Blender is not installed.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient, BlenderDaemonError
from shapeforge.cli import find_blender
from shapeforge.sdf_agent import SDFAgent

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


def test_sdf_agent_builds_example_meshes(tmp_path: Path) -> None:
    assert BLENDER is not None
    descriptions = ["screw thread", "gyroid", "cubic lattice"]

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            agent = SDFAgent(daemon_client=client)
            results = []
            for index, description in enumerate(descriptions, 1):
                results.append(await agent.generate(
                    description,
                    name=f"sdf_example_{index}",
                    resolution=24,
                ))
            with pytest.raises(BlenderDaemonError, match="Unsafe or invalid SDF"):
                await client.call("add_sdf_mesh", {
                    "name": "unsafe",
                    "sdf_code": "import os\ndef sdf(x, y, z):\n    return 0.0\n",
                    "bounds": {"min": [-1, -1, -1], "max": [1, 1, 1]},
                    "resolution": 8,
                }, timeout=30)
            health = await client.health_check(timeout=30)
            return results, health
        finally:
            await client.stop_daemon()

    results, health = asyncio.run(scenario())

    for result in results:
        assert result["success"] is True, result.get("error")
        assert result["object_id"]
        assert result["vertex_count"] and result["vertex_count"] > 0
        assert result["face_count"] and result["face_count"] > 0
        assert all(isinstance(value, float) for value in result["test_results"].values())
    assert health["objects_count"] >= 3

"""Integration tests for the persistent Blender daemon (skipped without Blender)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient, BlenderDaemonError
from shapeforge.cli import find_blender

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


def test_daemon_health_and_add_family():
    assert BLENDER is not None

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            health = await client.call("health_check", {}, timeout=30)
            assert health["status"] == "healthy"

            await client.call("clear_scene", {}, timeout=30)
            result = await client.call(
                "add_family",
                {
                    "family": "table",
                    "name": "daemon_table",
                    "params": {"width": "1.2m", "depth": "0.7m", "height": "0.75m"},
                },
                timeout=60,
            )

            assert result["object_id"] == "daemon_table"
            assert result["family"] == "table"
            assert result["mesh_count"] == 5

            sdf_result = await client.call(
                "add_sdf_mesh",
                {
                    "name": "sdf_sphere",
                    "sdf_code": "def sdf(x, y, z):\n    return (x*x + y*y + z*z)**0.5 - 1.0\n",
                    "bounds": {"min": [-2, -2, -2], "max": [2, 2, 2]},
                    "resolution": 12,
                    "adaptive": True,
                    "dual_contouring": False,
                    "compute_normals": True,
                },
                timeout=60,
            )
            assert sdf_result["object_id"] == "sdf_sphere"
            assert sdf_result["vertex_count"] > 0
            assert sdf_result["face_count"] > 0

            code_result = await client.call(
                "add_code_mesh",
                {
                    "name": "code_cube",
                    "python_code": (
                        "bm = bmesh.new()\n"
                        "bmesh.ops.create_cube(bm, size=1.0)\n"
                        "mesh = bm\n"
                    ),
                },
                timeout=60,
            )
            assert code_result["object_id"] == "code_cube"
            assert code_result["vertex_count"] == 8
            assert code_result["face_count"] == 6

            with pytest.raises(BlenderDaemonError, match="Unsafe code"):
                await client.call(
                    "add_code_mesh",
                    {"python_code": "import os\nmesh = None\n"},
                    timeout=30,
                )

            health = await client.call("health_check", {}, timeout=30)
            assert health["objects_count"] >= 8
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())

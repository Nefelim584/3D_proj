"""Integration tests for the persistent Blender daemon (skipped without Blender)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from shapeforge.blender.client import (
    BlenderDaemonClient,
    BlenderDaemonError,
    BlenderDaemonTimeout,
    BlenderSceneLost,
)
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


def test_daemon_mesh_readback_roundtrip():
    assert BLENDER is not None
    vertices = [
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    ]
    faces = [
        [0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
        [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0],
    ]

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            added = await client.call(
                "add_custom_mesh",
                {"name": "roundtrip_cube", "vertices": vertices, "faces": faces},
                timeout=30,
            )
            assert added["vertex_count"] == 8

            read = await client.call("get_mesh", {"name": "roundtrip_cube"}, timeout=30)
            assert read["object_id"] == "roundtrip_cube"
            assert read["vertex_count"] == 8
            assert read["face_count"] == 6
            assert len(read["vertices"]) == 8
            assert len(read["uvs"]) == 8
            assert len(read["normals"]) == 8
            assert read["faces"] == faces
            assert read["transform"]["scale"] == [1.0, 1.0, 1.0]

            await client.call(
                "transform",
                {"name": "roundtrip_cube", "transform": {"location": [2.0, 0.0, 0.0]}},
                timeout=30,
            )
            world = await client.call(
                "get_mesh", {"name": "roundtrip_cube", "world_space": True}, timeout=30
            )
            assert world["vertices"][0][0] == pytest.approx(1.5)
            local = await client.call("get_mesh", {"name": "roundtrip_cube"}, timeout=30)
            assert local["vertices"][0][0] == pytest.approx(-0.5)

            await client.call("clear_scene", {}, timeout=30)
            await client.call(
                "add_custom_mesh",
                {"name": "roundtrip_again", "vertices": read["vertices"], "faces": read["faces"]},
                timeout=30,
            )
            reread = await client.call("get_mesh", {"name": "roundtrip_again"}, timeout=30)
            assert reread["vertex_count"] == 8
            assert reread["face_count"] == 6
            assert reread["faces"] == faces

            with pytest.raises(BlenderDaemonError, match="object not found"):
                await client.call("get_mesh", {"name": "missing_mesh"}, timeout=30)
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_daemon_replaces_timed_out_render_and_recovers_next_request(tmp_path: Path):
    assert BLENDER is not None

    async def scenario():
        client = BlenderDaemonClient(
            watchdog_interval=0.05,
            health_timeout=0.1,
            restart_backoff=0.01,
        )
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            first_process = client.process
            assert first_process is not None
            first_generation = client.scene_generation
            normal_render = tmp_path / "normal.png"
            await client.call("render", {
                "output_path": str(normal_render),
                "settings": {
                    "engine": "BLENDER_WORKBENCH", "resolution_x": 32, "resolution_y": 32,
                    "samples": 1, "denoise": False,
                },
            }, timeout=30)
            assert normal_render.stat().st_size > 0
            assert client.process is first_process
            assert client.scene_generation == first_generation

            # The budget cap is 512 samples; any real render still exceeds this
            # 50 ms deadline, which is what the replacement path is testing.
            with pytest.raises(BlenderDaemonTimeout):
                await client.call("render", {
                    "output_path": str(tmp_path / "interrupted.png"),
                    "settings": {
                        "engine": "CYCLES", "resolution_x": 512, "resolution_y": 512,
                        "samples": 512, "denoise": False,
                    },
                }, timeout=0.05)

            async with asyncio.timeout(20):
                while client.scene_generation == first_generation:
                    await asyncio.sleep(0.05)
            assert client.process is not None and client.process is not first_process
            assert first_process.returncode is not None
            assert client.scene_lost is True
            assert client.restarts_in_window == 1
            assert (await client.health_check(timeout=30))["status"] == "healthy"
            with pytest.raises(BlenderSceneLost, match="rebuilt from its specification"):
                await client.call("export", {
                    "path": str(tmp_path / "lost.glb"), "format": "GLB",
                }, timeout=30)

            await client.call("clear_scene", {}, timeout=30)
            assert client.scene_lost is False
            await client.call("add_primitive", {
                "type": "CUBE", "name": "recovered_cube",
            }, timeout=30)
            recovered = tmp_path / "recovered.glb"
            await client.call("export", {"path": str(recovered), "format": "GLB"}, timeout=30)
            assert recovered.stat().st_size > 0
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())

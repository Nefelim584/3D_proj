"""F32 real-Blender integration tests: CPU vs Metal fidelity, image cleanup & worker replacement on cancel/crash."""

from __future__ import annotations

import asyncio
import os
import signal
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from shapeforge.assembly_glb import measure_glb
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.generative import fit_camera
from shapeforge.part_operations import build_part_operations
from shapeforge.runtime_perf import probe_process_rss_bytes

pytestmark = pytest.mark.blender


def test_real_blender_cpu_vs_metal_fidelity_and_zero_image_leaks(tmp_path: Path) -> None:
    """Cycles CPU and Metal produce valid renders & baked GLBs, and clear_scene leaves 0 images."""
    verts, faces = build_part_operations([
        {"op": "revolve", "axis": "z", "segments": 24, "profile": [[0.04, 0.0], [0.04, 0.3]]},
    ])

    async def scenario() -> None:
        client = BlenderDaemonClient(auto_restart=True, watchdog_interval=60.0)
        await client.start_daemon(startup_timeout=30.0)
        try:
            health = await client.health_check(timeout=15.0)
            assert health["status"] == "healthy"
            assert isinstance(health.get("pid"), int) and health["pid"] > 0

            # Compare Cycles CPU vs EEVEE Metal GPU (on Apple Silicon) on the exact same scene!
            gpu_backend = (health.get("gpu_backend") or {}).get("backend", "UNKNOWN")
            modes = [("CYCLES_CPU", "CYCLES", "CPU")]
            if gpu_backend == "METAL":
                modes.append(("EEVEE_METAL", "EEVEE", "METAL"))
            results = {}
            for label, engine, dev in modes:
                await client.call("clear_scene", {}, timeout=15.0)
                await client.call("add_custom_mesh", {
                    "name": "rod",
                    "vertices": [list(v) for v in verts],
                    "faces": [list(f) for f in faces],
                    "part_material": {
                        "base_color": "#8b5a2b",
                        "roughness": 0.5,
                        "metallic": 0.0,
                        "texture": {
                            "pattern": {"op": "bands", "axis": "z", "spacing_m": 0.01, "distortion": 0.3},
                            "color": "#4f3219",
                            "roughness": 0.65,
                            "relief_m": 0.001,
                        },
                    },
                }, timeout=30.0)
                cam_loc, cam_rot = fit_camera(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), direction=(0.65, -0.85, 0.5))
                await client.call(
                    "set_camera",
                    {
                        "type": "PERSP",
                        "params": {"location": list(cam_loc), "rotation": list(cam_rot), "focal_length": 50.0},
                    },
                    timeout=15.0,
                )
                await client.call("set_lighting", {"rig": "THREE_POINT", "params": {}}, timeout=15.0)

                glb_path = tmp_path / f"rod_{label.lower()}.glb"
                bake_res = await client.call("export_part_materials_glb", {
                    "path": str(glb_path.resolve()),
                    "objects": ["rod"],
                    "resolution": 256,
                    "device": "CPU",
                }, timeout=120.0)
                assert bake_res["bake_device"]["actual"] == "CPU"

                png_path = tmp_path / f"rod_{label.lower()}.png"
                settings: dict[str, object] = {
                    "engine": engine,
                    "resolution_x": 320,
                    "resolution_y": 240,
                    "samples": 8,
                    "denoise": False,
                }
                if engine == "CYCLES":
                    settings["device"] = dev
                render_res = await client.call("render", {
                    "output_path": str(png_path.resolve()),
                    "settings": settings,
                }, timeout=120.0)
                assert render_res["success"] is True
                if engine == "EEVEE":
                    assert render_res["device_info"]["backend"] == "METAL"
                else:
                    assert render_res["device_info"]["actual"] == "CPU"

                glb_m = measure_glb(glb_path).to_dict()
                with Image.open(png_path) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                    results[label] = (glb_m["triangles"], glb_m["size_m"], float(arr.mean()), float(arr.std()))

                # clear_scene MUST remove all transient Blender images and meshes!
                cleared = await client.call("clear_scene", {}, timeout=15.0)
                assert cleared["remaining"]["objects"] == 0
                assert cleared["remaining"]["meshes"] == 0
                assert cleared["remaining"]["materials"] == 0
                assert cleared["remaining"]["images"] == 0

            if "EEVEE_METAL" in results:
                assert results["CYCLES_CPU"][0] == results["EEVEE_METAL"][0]
                assert np.allclose(results["CYCLES_CPU"][1], results["EEVEE_METAL"][1], atol=1e-4)
                assert results["CYCLES_CPU"][3] > 2.0 and results["EEVEE_METAL"][3] > 2.0
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_real_blender_cancel_and_crash_replace_worker_cleanly(tmp_path: Path) -> None:
    """Cancelling an in-flight render or killing Blender forces OS PID replacement and clean recovery."""
    async def scenario() -> None:
        client = BlenderDaemonClient(auto_restart=True, max_restarts=5, restart_backoff=0.1, watchdog_interval=60.0)
        await client.start_daemon(startup_timeout=30.0)
        try:
            pid0 = client.worker_pid
            assert pid0 is not None
            await client.call("clear_scene", {}, timeout=15.0)
            await client.call("add_primitive", {"type": "CUBE", "name": "box"}, timeout=15.0)
            await client.call(
                "set_camera",
                {"type": "PERSP", "params": {"location": [3.0, -3.0, 2.5], "rotation": [60.0, 0.0, 45.0]}},
                timeout=15.0,
            )
            await client.call("set_lighting", {"rig": "THREE_POINT", "params": {}}, timeout=15.0)

            # Cancel mid-flight render -> unconfirmed state -> forced worker OS PID replacement!
            task = asyncio.create_task(
                client.call(
                    "render",
                    {
                        "output_path": str((tmp_path / "aborted.png").resolve()),
                        "settings": {
                            "engine": "CYCLES",
                            "resolution_x": 640,
                            "resolution_y": 480,
                            "samples": 64,
                            "device": "CPU",
                        },
                    },
                    timeout=60.0,
                )
            )
            await asyncio.sleep(0.25)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            assert client.state_unconfirmed is not None
            rep = await client.verify_clean_or_replace(timeout=30.0)
            assert rep["replaced"] is True
            pid1 = client.worker_pid
            assert pid1 is not None and pid1 != pid0
            assert client.scene_lost is True

            # Clean recovery on new worker!
            await client.call("clear_scene", {}, timeout=15.0)
            assert client.scene_lost is False
            await client.call("add_primitive", {"type": "CUBE", "name": "after_cancel"}, timeout=15.0)

            # Forced SIGKILL crash -> clean respawn!
            proc = client.process
            assert proc is not None
            os.kill(proc.pid, signal.SIGKILL)
            await proc.wait()
            await asyncio.sleep(0.15)
            h = await client.health_check(timeout=30.0)
            assert h["status"] == "healthy"
            pid2 = client.worker_pid
            assert pid2 is not None and pid2 != pid1
            assert client.scene_lost is True
            await client.call("clear_scene", {}, timeout=15.0)
            assert client.scene_lost is False
            # Confirm old killed PIDs are completely gone!
            assert probe_process_rss_bytes([pid0, pid1]) == {}
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())

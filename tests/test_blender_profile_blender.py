"""Real-Blender tests for the assembly profile: allowlist, budgets, confinement.

Skipped when Blender is not installed. These are the narrow checks for the
profile end to end: a valid attempt produces the declared artifacts inside its
private root, a direct RPC bypassing the client is still rejected by the
daemon, and an over-budget mesh never reaches Blender.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.blender.profile import ProfileError


def _find_blender() -> str | None:
    """Locate Blender without importing the CLI (and its tracing stack)."""
    import os
    import shutil

    candidates = [
        os.environ.get("SHAPEFORGE_BLENDER"),
        shutil.which("blender"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


BLENDER: str | None = _find_blender()

DAEMON_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "shapeforge" / "blender" / "daemon.py"

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]

CUBE_VERTICES = [
    [-0.15, -0.15, 0.0], [0.15, -0.15, 0.0], [0.15, 0.15, 0.0], [-0.15, 0.15, 0.0],
    [-0.15, -0.15, 0.3], [0.15, -0.15, 0.3], [0.15, 0.15, 0.3], [-0.15, 0.15, 0.3],
]
CUBE_FACES = [
    [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
    [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
]


def test_assembly_profile_produces_artifacts_inside_its_root(tmp_path: Path) -> None:
    attempt = tmp_path / "attempt"

    async def scenario() -> dict[str, object]:
        client = BlenderDaemonClient()
        await client.start_daemon(
            blender_executable=BLENDER, startup_timeout=90, assembly_workspace=attempt
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            added = await client.call("add_custom_mesh", {
                "name": "part_a",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "smooth_angle": 40.0,
                "part_material": {"base_color": "#336699", "roughness": 0.4, "metallic": 0.0},
            }, timeout=60)
            await client.call("add_primitive", {
                "type": "PLANE", "name": "Ground",
                "transform": {"location": [0, 0, -0.001], "scale": [1, 1, 1]},
            }, timeout=30)
            await client.call("set_camera", {
                "type": "PERSP",
                "params": {"location": [0.8, -0.8, 0.6], "rotation": [60, 0, 45], "focal_length": 50},
            }, timeout=30)
            await client.call("set_lighting", {"rig": "THREE_POINT", "params": {"key_energy": 4}}, timeout=30)
            await client.call("render", {
                "output_path": str(attempt / "preview.png"),
                "settings": {
                    "engine": "BLENDER_WORKBENCH", "resolution_x": 64, "resolution_y": 48,
                    "samples": 1, "denoise": False,
                },
            }, timeout=120)
            await client.call("export", {"path": str(attempt / "scene.blend"), "format": "BLEND"}, timeout=120)
            await client.call("export_part_materials_glb", {
                "path": str(attempt / "scene.glb"), "objects": [added["object_id"]],
            }, timeout=180)
            health = await client.call("health_check", {}, timeout=30)
            return {
                "isolation": client.isolation_status,
                "health": health,
                "artifact_sizes": {
                    name: (attempt / name).stat().st_size
                    for name in ("preview.png", "scene.blend", "scene.glb")
                },
            }
        finally:
            await client.stop_daemon()

    result = asyncio.run(scenario())
    sizes = result["artifact_sizes"]
    assert all(size > 0 for size in sizes.values()), sizes
    assert result["health"]["profile"]["mode"] == "assembly"
    assert result["health"]["profile"]["scene_triangles"] == 12
    status = result["isolation"]
    assert status["mode"] == "assembly"
    assert status["root"] == str(attempt.resolve())
    # Whatever the host supports, the reported status is explicit: either a
    # real mechanism is enforced or the run is reported as unconfined.
    assert status["enforced"] is True or status["confinement"] in {"unconfined", "unshare-net"}
    assert "macos-sandbox-exec" == status["confinement"] or status["confinement"] in {
        "bwrap", "unconfined", "unshare-net"
    }


def test_assembly_profile_denies_methods_outside_the_allowlist(tmp_path: Path) -> None:
    async def scenario() -> None:
        client = BlenderDaemonClient()
        await client.start_daemon(
            blender_executable=BLENDER, startup_timeout=90, assembly_workspace=tmp_path / "attempt"
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "part_a", "vertices": CUBE_VERTICES, "faces": CUBE_FACES,
            }, timeout=60)
            with pytest.raises(ProfileError, match="not available in the assembly profile"):
                await client.call("get_mesh", {"name": "part_a"}, timeout=30)
            with pytest.raises(ProfileError, match="inside the assembly workspace"):
                await client.call(
                    "export", {"path": str(tmp_path / "escape.blend"), "format": "BLEND"}, timeout=30
                )
            # The refused requests never reached Blender: the scene is intact.
            health = await client.call("health_check", {}, timeout=30)
            assert health["profile"]["scene_triangles"] == 12
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_daemon_enforces_the_profile_for_a_direct_rpc(tmp_path: Path) -> None:
    """A caller that never used the client still cannot widen the surface."""
    attempt = tmp_path / "attempt"
    (attempt / "home").mkdir(parents=True)
    (attempt / "tmp").mkdir()
    env = {
        "HOME": str(attempt / "home"),
        "TMPDIR": str(attempt / "tmp"),
        "PATH": "/usr/bin:/bin",
        "SHAPEFORGE_ASSEMBLY_WORKSPACE": str(attempt.resolve()),
    }
    process = subprocess.Popen(
        [BLENDER, "--background", "--factory-startup", "--disable-autoexec", "--python", str(DAEMON_SCRIPT)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, env=env,
    )
    assert process.stdin is not None and process.stdout is not None

    def read_message() -> dict:
        while True:
            line = process.stdout.readline()
            assert line, "daemon closed stdout"
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue  # Blender's own progress lines on stdout

    def rpc(request_id: int, method: str, params: dict) -> dict:
        process.stdin.write(json.dumps({
            "jsonrpc": "2.0", "id": request_id, "method": method, "params": params,
        }) + "\n")
        process.stdin.flush()
        while True:
            message = read_message()
            if message.get("id") == request_id:
                return message

    try:
        ready = read_message()
        assert ready["result"]["profile"]["mode"] == "assembly"
        denied = {
            rpc(1, "get_mesh", {"name": "part"})["error"]["message"]: "get_mesh",
            rpc(2, "export", {"path": "/tmp/escape.glb", "format": "GLB"})["error"]["message"]: "path",
            rpc(3, "add_primitive", {"type": "CUBE", "name": "c"})["error"]["message"]: "PLANE",
            rpc(4, "set_lighting", {"rig": "HDRI", "params": {}})["error"]["message"]: "THREE_POINT",
            rpc(5, "render", {
                "output_path": str(attempt / "a.png"), "settings": {"samples": 100_000},
            })["error"]["message"]: "samples",
        }
        assert all(needle in message for message, needle in denied.items()), denied
        # An oversized frame is refused before JSON parsing and the stream
        # stays aligned, so the daemon keeps answering afterwards.
        process.stdin.write(json.dumps({
            "jsonrpc": "2.0", "id": 7, "method": "clear_scene",
            "params": {"blob": "a" * (5 * 1024 * 1024)},
        }) + "\n")
        process.stdin.flush()
        oversized = read_message()
        assert "exceeds" in oversized["error"]["message"]
        assert rpc(8, "health_check", {})["result"]["profile"]["mode"] == "assembly"
    finally:
        process.stdin.close()
        process.wait(timeout=60)

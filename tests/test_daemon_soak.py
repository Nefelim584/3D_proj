"""Optional Blender daemon soak test.

Run a short check::

    PHOTO3D_SOAK_SECONDS=10 pytest -m blender tests/test_daemon_soak.py

For the Phase 0.1 acceptance criterion use ``PHOTO3D_SOAK_SECONDS=3600``.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

DAEMON_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "shapeforge" / "blender" / "daemon.py"
SOAK_SECONDS = float(os.environ.get("PHOTO3D_SOAK_SECONDS", "0"))

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
    pytest.mark.skipif(SOAK_SECONDS <= 0, reason="set PHOTO3D_SOAK_SECONDS to run the soak test"),
]


def test_daemon_health_check_soak():
    assert BLENDER is not None

    async def scenario():
        client = BlenderDaemonClient(auto_restart=False, watchdog_interval=5.0)
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        checks = 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + SOAK_SECONDS
        try:
            while loop.time() < deadline:
                result = await client.health_check(timeout=10)
                assert result["status"] == "healthy"
                checks += 1
                await asyncio.sleep(0.05)
        finally:
            await client.stop_daemon()
        assert checks > 0

    asyncio.run(scenario())

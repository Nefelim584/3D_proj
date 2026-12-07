"""Unit tests for the JSON-RPC Blender daemon client, using a fake daemon process."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient, BlenderDaemonError, BlenderDaemonTimeout

FAKE_DAEMON = r'''
import json
import os
import sys
import time


def send(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


send({"jsonrpc": "2.0", "id": 0, "result": {"status": "ready", "methods": ["echo", "fail", "slow"]}})
for line in sys.stdin:
    request = json.loads(line)
    method = request["method"]
    params = request.get("params", {})
    if method == "echo":
        send({"jsonrpc": "2.0", "id": request["id"], "result": params})
    elif method == "fail":
        send({
            "jsonrpc": "2.0",
            "id": request["id"],
            "error": {"code": -32000, "message": "boom", "data": "detail"},
        })
    elif method == "slow":
        time.sleep(float(params.get("delay", 0.3)))
        send({
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": {"slept": params.get("delay", 0.3), "value": params.get("value")},
        })
    elif method == "health_check":
        send({"jsonrpc": "2.0", "id": request["id"], "result": {"status": "healthy"}})
    elif method == "flaky":
        flag = os.environ.get("FAKE_FLAKY_FLAG")
        if flag and not os.path.exists(flag):
            with open(flag, "w") as fh:
                fh.write("failed once")
            sys.exit(1)
        send({"jsonrpc": "2.0", "id": request["id"], "result": {"ok": True}})
    elif method == "crash":
        send({"jsonrpc": "2.0", "id": request["id"], "result": {"crashed": True}})
        sys.exit(0)
    else:
        send({
            "jsonrpc": "2.0",
            "id": request["id"],
            "error": {"code": -32601, "message": "Method not found"},
        })
'''


def _fake_daemon(tmp_path: Path) -> Path:
    script = tmp_path / "fake_daemon.py"
    script.write_text(FAKE_DAEMON, encoding="utf-8")
    return script


def test_concurrent_calls_are_matched(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(auto_restart=False)
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            results = await asyncio.gather(*[
                client.call("slow", {"delay": 0.01, "value": index}, timeout=5)
                for index in range(6)
            ])
            assert [result["value"] for result in results] == list(range(6))
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_daemon_auto_restarts_after_crash(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=2,
            restart_backoff=0.01,
            watchdog_interval=0.05,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            assert await client.call("crash", {}, timeout=5) == {"crashed": True}
            await asyncio.sleep(0.25)
            assert await client.call("echo", {"after": "restart"}, timeout=10) == {
                "after": "restart"
            }
            assert await client.health_check(timeout=10) == {"status": "healthy"}
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_call_before_start_is_rejected():
    client = BlenderDaemonClient()

    with pytest.raises(BlenderDaemonError, match="not running"):
        asyncio.run(client.call("health_check", {}))


def test_start_daemon_reports_a_missing_executable():
    client = BlenderDaemonClient()

    with pytest.raises(BlenderDaemonError, match="Failed to start"):
        asyncio.run(client.start_daemon(command=["/definitely/not/blender"], startup_timeout=2))


def test_roundtrip_errors_and_late_response_after_timeout(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            assert await client.call("echo", {"x": 1}) == {"x": 1}

            with pytest.raises(BlenderDaemonError) as error:
                await client.call("fail", {})
            assert error.value.code == -32000
            assert error.value.data == "detail"

            with pytest.raises(BlenderDaemonTimeout, match="timed out"):
                await client.call("slow", {"delay": 0.3}, timeout=0.05, retries=2)

            # The fake daemon still answers the abandoned request. That late
            # response must not be paired with the next request.
            assert await client.call("echo", {"x": 2}, timeout=2) == {"x": 2}
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_call_retries_transport_failure_and_restarts(tmp_path, monkeypatch):
    script = _fake_daemon(tmp_path)
    flag = tmp_path / "flaky.flag"
    monkeypatch.setenv("FAKE_FLAKY_FLAG", str(flag))

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=2,
            restart_backoff=0.01,
            watchdog_interval=10.0,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            result = await client.call(
                "flaky", {}, timeout=5, retries=2, retry_delay=0.01
            )
            assert result == {"ok": True}
            assert flag.is_file()
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())

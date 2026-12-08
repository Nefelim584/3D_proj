"""Unit tests for the JSON-RPC Blender daemon client, using a fake daemon process."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

from shapeforge.blender.client import (
    BlenderDaemonClient,
    BlenderDaemonError,
    BlenderDaemonTimeout,
    BlenderSceneLost,
)

FAKE_DAEMON = r'''
import json
import os
import sys
import time


objects = []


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
    elif method == "hang":
        time.sleep(60)
    elif method == "close_stdout":
        os.close(1)
        time.sleep(60)
    elif method == "add_family":
        delay = float(params.get("delay", 0))
        if delay:
            time.sleep(delay)
        objects.append(params.get("name"))
        send({"jsonrpc": "2.0", "id": request["id"], "result": {"object_id": params.get("name")}})
    elif method == "get_mesh":
        name = params.get("name")
        if name in objects:
            send({"jsonrpc": "2.0", "id": request["id"], "result": {"object_id": name}})
        else:
            send({
                "jsonrpc": "2.0",
                "id": request["id"],
                "error": {"code": -32001, "message": "object not found"},
            })
    elif method == "clear_scene":
        objects.clear()
        send({"jsonrpc": "2.0", "id": request["id"], "result": {"success": True, "cleared": True}})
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


async def _wait_for(predicate, timeout: float = 5.0, interval: float = 0.02) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("timed out waiting for condition")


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


def test_method_deadlines_are_configurable():
    client = BlenderDaemonClient(
        default_timeout=12.0,
        method_timeouts={"render": 34.0, "export": 56.0},
    )
    assert client._resolve_timeout("render", None) == 34.0
    assert client._resolve_timeout("export", None) == 56.0
    assert client._resolve_timeout("add_family", None) == 12.0
    assert client._resolve_timeout("render", 7.0) == 7.0

    defaults = BlenderDaemonClient()
    assert defaults._resolve_timeout("render", None) == 1800.0
    assert defaults._resolve_timeout("export", None) == 120.0
    assert defaults._resolve_timeout("add_family", None) == 60.0


def test_watchdog_replaces_alive_but_unresponsive_daemon(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=2,
            restart_backoff=0.01,
            watchdog_interval=0.02,
            health_timeout=0.05,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            first = client.process
            assert first is not None
            with pytest.raises(BlenderDaemonTimeout):
                await asyncio.wait_for(client.call("hang", {}, timeout=0.05), 2)

            await _wait_for(lambda: client.process is not None and client.process is not first)
            assert first.returncode is not None
            assert client.restarts_in_window == 1
            assert client.scene_lost is True
            assert await asyncio.wait_for(client.health_check(timeout=2), 3) == {
                "status": "healthy"
            }
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_alive_daemon_with_closed_stdout_is_replaced_once(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=3,
            restart_backoff=0.01,
            watchdog_interval=0.02,
            health_timeout=0.05,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            first = client.process
            assert first is not None
            with pytest.raises(BlenderDaemonError):
                await asyncio.wait_for(client.call("close_stdout", {}, timeout=0.5), 2)

            await _wait_for(lambda: client.process is not None and client.process is not first)
            assert first.returncode is not None
            assert client.restarts_in_window == 1
            assert await asyncio.wait_for(client.health_check(timeout=2), 3) == {
                "status": "healthy"
            }
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_long_call_within_deadline_is_not_restarted(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=2,
            restart_backoff=0.01,
            watchdog_interval=0.02,
            health_timeout=0.02,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            first = client.process
            result = await asyncio.wait_for(
                client.call("slow", {"delay": 0.25, "value": 7}, timeout=5), 3
            )
            assert result["value"] == 7
            assert client.process is first
            assert client.restarts_in_window == 0
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_default_timeout_covers_semaphore_wait(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=False,
            max_inflight=1,
            default_timeout=0.5,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            first = asyncio.create_task(client.call("hang", {}))
            await _wait_for(lambda: client._inflight_count == 1)
            loop = asyncio.get_running_loop()
            started = loop.time()
            with pytest.raises(BlenderDaemonTimeout):
                await asyncio.wait_for(client.call("echo", {}), 2)
            assert loop.time() - started < 0.8
            with pytest.raises(BlenderDaemonTimeout):
                await first
        finally:
            await client.stop_daemon(timeout=0.1)

    asyncio.run(scenario())


def test_default_timeout_covers_queue_wait(tmp_path, monkeypatch):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(auto_restart=False, default_timeout=0.2)
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)

        async def stalled_put(item):
            await asyncio.sleep(3600)

        monkeypatch.setattr(client._write_queue, "put", stalled_put)
        try:
            loop = asyncio.get_running_loop()
            started = loop.time()
            with pytest.raises(BlenderDaemonTimeout):
                await asyncio.wait_for(client.call("echo", {}), 2)
            assert loop.time() - started < 0.8
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_mutating_retries_are_rejected_before_start():
    client = BlenderDaemonClient()

    async def scenario():
        with pytest.raises(ValueError, match="mutates the scene"):
            await client.call("add_family", {}, retries=2)
        with pytest.raises(ValueError, match="mutates the scene"):
            await client.call("add_primitive", {}, retry_on_timeout=True)

    asyncio.run(scenario())


def test_restart_limit_uses_time_window(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=2,
            restart_backoff=0.001,
            watchdog_interval=0.01,
            health_timeout=0.05,
            restart_window=2.0,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            for _ in range(2):
                generation = client.scene_generation
                assert await client.call("crash", {}, timeout=2) == {"crashed": True}
                await _wait_for(lambda: client.scene_generation > generation)
            assert client.restarts_in_window == 2

            generation = client.scene_generation
            assert await client.call("crash", {}, timeout=2) == {"crashed": True}
            await _wait_for(lambda: not client.is_running and not client._ready.is_set())
            with pytest.raises(BlenderDaemonError, match="restart limit reached"):
                await asyncio.wait_for(client.health_check(timeout=1), 3)
            assert client.scene_generation == generation

            await asyncio.sleep(2.05)
            assert await asyncio.wait_for(client.health_check(timeout=2), 3) == {
                "status": "healthy"
            }
            assert client.restarts_in_window == 1
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_scene_loss_is_explicit_and_clear_scene_recovers(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=2,
            restart_backoff=0.01,
            watchdog_interval=0.02,
            health_timeout=0.05,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            await client.call("add_family", {"name": "table"}, timeout=2)
            assert (await client.call("get_mesh", {"name": "table"}, timeout=2)) == {
                "object_id": "table"
            }
            generation = client.scene_generation
            assert await client.call("crash", {}, timeout=2) == {"crashed": True}
            await _wait_for(
                lambda: client.scene_generation > generation and client.scene_lost
            )

            with pytest.raises(BlenderSceneLost) as error:
                await client.call("get_mesh", {"name": "table"}, timeout=2)
            assert error.value.generation == client.scene_generation
            assert await client.health_check(timeout=2) == {"status": "healthy"}

            await client.call("clear_scene", {}, timeout=2)
            assert client.scene_lost is False
            await client.call("add_family", {"name": "table2"}, timeout=2)
            assert (await client.call("get_mesh", {"name": "table2"}, timeout=2)) == {
                "object_id": "table2"
            }
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_pending_and_queued_calls_fail_promptly_on_replacement(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=2,
            restart_backoff=0.01,
            watchdog_interval=0.02,
            health_timeout=0.05,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        try:
            first = client.process
            pending = asyncio.create_task(client.call("slow", {"delay": 30}, timeout=10))
            await _wait_for(lambda: client._inflight_count == 1)
            queued = asyncio.create_task(client.call("echo", {}, timeout=10))
            await _wait_for(lambda: client._inflight_count == 2)

            await client._restart(force=True)
            for task in (pending, queued):
                with pytest.raises(BlenderDaemonError):
                    await asyncio.wait_for(task, 2)

            assert client.process is not first
            assert client.restarts_in_window == 1
            assert client.scene_lost is True
            assert await asyncio.wait_for(client.health_check(timeout=2), 3) == {
                "status": "healthy"
            }
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_stop_daemon_is_terminal_against_inflight_restart(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True, restart_backoff=0.4, watchdog_interval=10.0
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
        first = client.process
        first.terminate()
        await first.wait()
        restart = asyncio.create_task(client._restart())
        # Deterministically inside the terminate→backoff window: no process
        # and no restart slot consumed yet.
        await _wait_for(
            lambda: client.process is None and client.restarts_in_window == 0
        )
        await client.stop_daemon()
        assert client._stopped is True
        assert client.process is None
        with pytest.raises(BlenderDaemonError, match="was stopped"):
            await restart
        assert client.restarts_in_window == 0
        assert client._watchdog_task is None or client._watchdog_task.done()
        with pytest.raises(BlenderDaemonError, match="was stopped"):
            await asyncio.wait_for(client.call("echo", {}), 2)
        assert client.process is None and not client.is_running

    asyncio.run(scenario())


def test_concurrent_start_and_restart_spawn_one_process(tmp_path, monkeypatch):
    script = _fake_daemon(tmp_path)

    async def scenario():
        real_exec = asyncio.create_subprocess_exec
        spawned: list[asyncio.subprocess.Process] = []

        async def counting_exec(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            process = await real_exec(*args, **kwargs)
            spawned.append(process)
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", counting_exec)

        client = BlenderDaemonClient(
            auto_restart=True, restart_backoff=0.01, watchdog_interval=10.0
        )
        try:
            await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
            first = client.process
            first.terminate()
            await first.wait()
            assert len(spawned) == 1

            started = asyncio.create_task(
                client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
            )
            restarted = asyncio.create_task(client._restart())
            await started
            await restarted

            assert len(spawned) == 2  # exactly one replacement generation
            assert client.process is spawned[-1]
            assert client.is_running
            assert await asyncio.wait_for(client.call("echo", {"x": 1}), 5) == {"x": 1}
            for name in (
                "blender-daemon-reader",
                "blender-daemon-writer",
                "blender-daemon-watchdog",
            ):
                alive = [task for task in asyncio.all_tasks() if task.get_name() == name]
                assert len(alive) == 1, f"expected one {name}, got {len(alive)}"
        finally:
            await client.stop_daemon()
        assert spawned[-1].returncode is not None

    asyncio.run(scenario())


def test_restart_startup_failure_stays_restartable(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True, restart_backoff=0.01, watchdog_interval=10.0
        )
        try:
            await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
            first = client.process
            first.terminate()
            await first.wait()
            client._command = [sys.executable, "-c", "import sys; sys.exit(3)"]
            with pytest.raises(BlenderDaemonError, match="failed to start"):
                await asyncio.wait_for(client.call("echo", {}), 5)
            assert client.process is None
            assert client._stopped is False
            assert client._stopping is False
            assert client._starting is False
            assert client.restarts_in_window == 1
            assert client._watchdog_task is None
            client._command = [sys.executable, str(script)]
            assert await asyncio.wait_for(client.call("echo", {"x": 1}), 5) == {"x": 1}
            assert client._watchdog_task is not None
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_watchdog_survives_failed_restart_and_recovers(tmp_path):
    script = _fake_daemon(tmp_path)

    async def scenario():
        client = BlenderDaemonClient(
            auto_restart=True,
            max_restarts=3,
            restart_backoff=0.01,
            restart_window=0.5,
            watchdog_interval=0.02,
            health_timeout=0.05,
        )
        try:
            await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10)
            first = client.process
            client._command = [sys.executable, "-c", "import sys; sys.exit(3)"]
            first.terminate()
            await first.wait()
            # The watchdog restarts, hits the failing spawn, cleans up from
            # inside its own task, survives, and retries up to the limit.
            await _wait_for(
                lambda: (
                    client.restarts_in_window >= 3
                    and client.process is None
                    and not client._starting
                    and not client._stopping
                )
            )
            assert client._watchdog_task is not None and not client._watchdog_task.done()
            client._command = [sys.executable, str(script)]
            await _wait_for(lambda: client.is_running and client._ready.is_set())
            assert await asyncio.wait_for(client.call("echo", {"x": 1}), 5) == {"x": 1}
            assert client._starting is False and client._stopping is False
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())

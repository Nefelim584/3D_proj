"""Unit and process-lifecycle tests for U0: local_llm and UIJobManager."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly_limits import MAX_PROMPT_BYTES
from shapeforge.local_llm import (
    LocalLLMCancelledError,
    LocalLLMError,
    LocalLLMLease,
    build_launcher_env,
    process_group_id,
    start_local_llm_async,
    terminate_process_group,
    validate_think_budget,
)
from shapeforge.ui import (
    JobNotFoundError,
    JobSlotBusyError,
    JobSpec,
    JobStatus,
    RunnerConfig,
    UIJobManager,
)

# ─── Helpers for real POSIX child process tests ─────────────────────────────


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_fake_llm_script(path: Path, *, mode: str = "serve") -> Path:
    """Write a standalone executable fake ``llm`` server script."""
    if mode == "hang":
        script = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, signal, subprocess, sys, time
            # Also spawn a child in the same process group to prove killpg reaps trees.
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            pid_file = os.environ.get("TEST_CHILD_PID_FILE")
            if pid_file:
                with open(pid_file, "w", encoding="utf-8") as fh:
                    fh.write(f"{{os.getpid()}},{{child.pid}}\\n")
            time.sleep(120)
            """
        )
    else:
        script = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import argparse, json, os, signal, sys
            from http.server import BaseHTTPRequestHandler, HTTPServer

            parser = argparse.ArgumentParser()
            parser.add_argument("-s", action="store_true")
            parser.add_argument("-Q4u", action="store_true")
            parser.add_argument("-c", type=int, default=30000)
            parser.add_argument("-p", type=int, required=True)
            args, _ = parser.parse_known_args()

            expected_key = os.environ.get("LLAMA_API_KEY")
            pid_file = os.environ.get("TEST_LLM_PID_FILE")
            if pid_file:
                with open(pid_file, "w", encoding="utf-8") as fh:
                    fh.write(str(os.getpid()))

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return
                def do_GET(self):
                    if expected_key and self.headers.get("Authorization") != f"Bearer {{expected_key}}":
                        self.send_response(401)
                        self.end_headers()
                        return
                    if self.path == "/v1/models":
                        payload = json.dumps({{"data": [{{"id": "qwen-fake-local"}}]}}).encode("utf-8")
                    elif self.path == "/props":
                        payload = json.dumps({{"build_info": "fake-llama-build-1"}}).encode("utf-8")
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

            server = HTTPServer(("127.0.0.1", args.p), Handler)
            def _stop(_sig, _frame):
                raise SystemExit(0)
            signal.signal(signal.SIGTERM, _stop)
            signal.signal(signal.SIGINT, _stop)
            server.serve_forever()
            """
        )
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_fake_cli_module(directory: Path, *, mode: str = "ok") -> Path:
    """Write a fake ``shapeforge_fake_cli.py`` runnable via ``python -m``."""
    module_path = directory / "shapeforge_fake_cli.py"
    if mode == "ok":
        body = textwrap.dedent(
            """\
            import json, os, sys
            from pathlib import Path

            argv = sys.argv[1:]
            out_dir = Path(argv[argv.index("--output") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            # Record observed command & env checks for assertion.
            meta = {
                "argv": argv,
                "has_api_key": bool(os.environ.get("SHAPEFORGE_LLAMA_API_KEY")),
                "leaked_llama_api_key": "LLAMA_API_KEY" in os.environ,
                "runtime": os.environ.get("SHAPEFORGE_ASSEMBLY_RUNTIME"),
            }
            (out_dir / "observed.json").write_text(json.dumps(meta), encoding="utf-8")
            api_key = os.environ.get("SHAPEFORGE_LLAMA_API_KEY", "")
            print(f"A1 Plan started secret={api_key}", flush=True)
            print(
                "[pass=export] part=base branches=2/2 retries=0/3 cost=4 calls, 1.2s, 256 tris",
                file=sys.stderr,
                flush=True,
            )
            attempt_dir = out_dir / "accepted" / "att-001"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            glb = attempt_dir / "assembly.glb"
            glb.write_bytes(b"glTF-fake")
            render = attempt_dir / "render.png"
            render.write_bytes(b"\\x89PNG\\r\\n\\x1a\\n")
            html = attempt_dir / "user_report.html"
            html.write_text("<html>ok</html>", encoding="utf-8")
            report = {
                "status": "ok",
                "assembly": {"status": "ok"},
                "export": {"status": "ok"},
                "conformance": {"status": "ok", "checks": []},
                "publication": {"status": "accepted", "attempt_id": "att-001"},
                "outputs": {
                    "glb": str(glb),
                    "render": str(render),
                    "user_report": str(html),
                    "scene": "/etc/passwd",  # Must be rejected by safe relative path filter.
                },
                "materials": {"base": {"warnings": ["minor roughness clamp"]}},
            }
            (attempt_dir / "assembly_report.json").write_text(json.dumps(report), encoding="utf-8")
            sys.exit(0)
            """
        )
    elif mode == "fail":
        body = textwrap.dedent(
            """\
            import json, sys
            from pathlib import Path

            argv = sys.argv[1:]
            out_dir = Path(argv[argv.index("--output") + 1])
            attempt_dir = out_dir / "diagnostics" / "att-fail"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            html = attempt_dir / "user_report.html"
            html.write_text("<html>diag</html>", encoding="utf-8")
            report = {
                "status": "failed",
                "error": "collision check failed on leg_1",
                "assembly": {"status": "failed"},
                "export": {"status": "skipped"},
                "conformance": {"status": "failed", "checks": []},
                "publication": {"status": "diagnostic", "attempt_id": "att-fail"},
                "outputs": {"user_report": str(html)},
            }
            (attempt_dir / "assembly_report.json").write_text(json.dumps(report), encoding="utf-8")
            print("A2 Geometry failed", file=sys.stderr, flush=True)
            sys.exit(2)
            """
        )
    elif mode == "sleep_with_child":
        body = textwrap.dedent(
            """\
            import os, signal, subprocess, sys, time
            from pathlib import Path

            argv = sys.argv[1:]
            out_dir = Path(argv[argv.index("--output") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            (out_dir / "pids.txt").write_text(f"{os.getpid()},{child.pid}\\n", encoding="utf-8")
            print("A1 Plan running", flush=True)

            def _on_sigint(_sig, _frame):
                child.terminate()
                child.wait(timeout=2)
                sys.exit(130)

            signal.signal(signal.SIGINT, _on_sigint)
            time.sleep(120)
            """
        )
    else:
        raise ValueError(mode)
    module_path.write_text(body, encoding="utf-8")
    return module_path


# ─── 1. Base package independence (no [ui] extra required) ──────────────────


def test_base_shapeforge_and_ui_runner_import_without_web_extras() -> None:
    """Blocking fastapi/starlette/uvicorn must not break core or ui.runner imports."""
    code = textwrap.dedent(
        """\
        import sys
        for mod in ("fastapi", "starlette", "uvicorn"):
            sys.modules[mod] = None
        import shapeforge
        from shapeforge.local_llm import LocalLLMLease, validate_think_budget
        from shapeforge.ui import JobSpec, RunnerConfig, UIJobManager
        assert validate_think_budget(None) == "1024"
        spec = JobSpec(prompt="wooden stool")
        assert spec.quality == "preview"
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


# ─── 2. Spec / config validation & launcher env isolation ───────────────────


def test_job_spec_and_runner_config_validation() -> None:
    spec = JobSpec(prompt="  oak table  ", quality="standard", seed=42)
    assert spec.prompt == "oak table"
    assert spec.quality == "standard"
    assert spec.seed == 42

    with pytest.raises(ValueError, match="empty"):
        JobSpec(prompt="   ")
    with pytest.raises(ValueError, match="exceeds"):
        JobSpec(prompt="x" * (MAX_PROMPT_BYTES + 1))
    with pytest.raises(ValueError, match="quality"):
        JobSpec(prompt="chair", quality="ultra")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        JobSpec(prompt="chair", seed=-1)
    with pytest.raises(ValueError, match="seed"):
        JobSpec(prompt="chair", seed=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="LLAMA_ARG_THINK_BUDGET"):
        RunnerConfig(mode="local_llm", think_budget="-2")
    with pytest.raises(ValueError, match="provider"):
        RunnerConfig(mode="external", provider="bogus")


def test_build_launcher_env_strips_secrets_and_gates_mmproj(tmp_path: Path) -> None:
    base = {
        "PATH": "/usr/bin",
        "OPENAI_API_KEY": "sk-secret",
        "LANGFUSE_SECRET_KEY": "lf-secret",
        "LLAMA_ARG_MMPROJ": "/models/mmproj.gguf",
    }
    env_no_vis = build_launcher_env(
        tmp_path / "slots",
        assembly=True,
        visual_review=False,
        think_budget="512",
        api_key="ephemeral-key",
        base_env=base,
    )
    assert env_no_vis["PATH"] == "/usr/bin"
    assert env_no_vis["LLAMA_API_KEY"] == "ephemeral-key"
    assert env_no_vis["LLAMA_ARG_N_PARALLEL"] == "1"
    assert env_no_vis["LLAMA_ARG_CACHE_RAM"] == "0"
    assert env_no_vis["LLAMA_ARG_THINK_BUDGET"] == "512"
    assert "OPENAI_API_KEY" not in env_no_vis
    assert "LANGFUSE_SECRET_KEY" not in env_no_vis
    assert "LLAMA_ARG_MMPROJ" not in env_no_vis

    env_vis = build_launcher_env(
        tmp_path / "slots",
        assembly=True,
        visual_review=True,
        base_env=base,
    )
    assert env_vis["LLAMA_ARG_MMPROJ"] == "/models/mmproj.gguf"
    assert validate_think_budget("0") == "0"


# ─── 3. Real POSIX process-group teardown (including orphaned grandchildren) ─


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_terminate_process_group_reaps_surviving_grandchild_after_leader_exits(tmp_path: Path) -> None:
    """Even if the wrapper exits early, killpg(pgid) must reap surviving grandchildren."""
    pid_file = tmp_path / "grandchild.pid"
    leader = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, subprocess, sys; "
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(gc.pid))"
            ),
        ],
        start_new_session=True,
    )
    pgid = process_group_id(leader)
    assert pgid is not None
    # Wait for leader to spawn grandchild and exit.
    leader.wait(timeout=5)
    deadline = time.monotonic() + 5.0
    while not pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _pid_alive(grandchild_pid)

    terminate_process_group(leader, pgid=pgid, timeout=3.0)
    assert not _pid_alive(grandchild_pid)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_start_local_llm_async_cleans_up_process_group_on_startup_failure(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids.txt"
    fake_llm = _write_fake_llm_script(tmp_path / "llm", mode="hang")

    async def _failing_wait(*_args: Any, **_kwargs: Any) -> str:
        deadline = time.monotonic() + 5.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        raise LocalLLMError("simulated readiness timeout")

    spawned_pids: list[int] = []
    real_popen = subprocess.Popen

    def _recording_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        env = dict(kwargs["env"])
        env["TEST_CHILD_PID_FILE"] = str(pid_file)
        kwargs["env"] = env
        proc = real_popen(cmd, **kwargs)
        spawned_pids.append(proc.pid)
        return proc

    async def _run_recorded() -> None:
        with pytest.raises(LocalLLMError, match="simulated readiness timeout"):
            await start_local_llm_async(
                tmp_path / "job2",
                executable=str(fake_llm),
                popen=_recording_popen,
                wait_ready=_failing_wait,
            )

    asyncio.run(_run_recorded())
    assert spawned_pids
    leader_pid, child_pid = (int(x) for x in pid_file.read_text(encoding="utf-8").strip().split(","))
    assert leader_pid == spawned_pids[0]
    assert not _pid_alive(leader_pid)
    assert not _pid_alive(child_pid)


# ─── 4. UIJobManager: single-slot, success/fail/cancel/shutdown teardown ────


def test_single_slot_rejects_second_concurrent_job_and_releases_after_finish(tmp_path: Path) -> None:
    gate = asyncio.Event()
    started = asyncio.Event()
    lease_closed: list[bool] = []

    class _MockProcess:
        pid = None
        returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = 0
            lease_closed.append(True)

        def wait(self, timeout: float | None = None) -> int:
            return 0

    class _MockCLI:
        pid = None
        stdout = None
        stderr = None
        returncode: int | None = None

        async def wait(self) -> int:
            started.set()
            await gate.wait()
            self.returncode = 0
            return 0

    async def _fake_start_llm(output_dir: Path, _cancel: asyncio.Event) -> LocalLLMLease:
        return LocalLLMLease(
            process=_MockProcess(),
            pgid=None,
            base_url="http://127.0.0.1:9999/v1",
            port=9999,
            model="mock-qwen",
            api_key="secret-token",
            log_path=output_dir / "llm.log",
            slots_dir=output_dir / "slots",
            runtime={},
        )

    async def _fake_spawn_cli(_cmd: list[str], _env: dict[str, str]) -> _MockCLI:
        return _MockCLI()

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(output_root=tmp_path / "ui"),
            llm_starter=_fake_start_llm,
            cli_spawner=_fake_spawn_cli,
            register_atexit=False,
        )
        job1 = await manager.submit(JobSpec(prompt="wooden chair"))
        await asyncio.wait_for(started.wait(), timeout=5.0)
        assert manager.active_job_id == job1.job_id

        with pytest.raises(JobSlotBusyError) as exc_info:
            await manager.submit(JobSpec(prompt="wooden table"))
        assert exc_info.value.active_job_id == job1.job_id

        gate.set()
        done1 = await manager.wait_for_job(job1.job_id, timeout=5.0)
        assert done1.status == JobStatus.COMPLETED
        assert manager.active_job_id is None
        assert lease_closed == [True]

        # Slot is now free for a second job.
        job2 = await manager.submit(JobSpec(prompt="wooden table"))
        done2 = await manager.wait_for_job(job2.job_id, timeout=5.0)
        assert done2.status == JobStatus.COMPLETED
        assert len(manager.list_jobs()) == 2
        with pytest.raises(JobNotFoundError):
            manager.get_job("job-missing")

    asyncio.run(_exercise())


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_on_demand_llm_dies_after_success_and_artifacts_are_collected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_llm = _write_fake_llm_script(tmp_path / "llm", mode="serve")
    cli_dir = tmp_path / "cli_pkg"
    cli_dir.mkdir()
    _write_fake_cli_module(cli_dir, mode="ok")
    monkeypatch.setenv("PYTHONPATH", f"{cli_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")

    llm_pids: list[int] = []
    real_popen = subprocess.Popen

    async def _real_llm_starter(output_dir: Path, cancel_event: asyncio.Event) -> LocalLLMLease:
        def _recording_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            proc = real_popen(cmd, **kwargs)
            llm_pids.append(proc.pid)
            return proc

        return await start_local_llm_async(
            output_dir,
            executable=str(fake_llm),
            ready_timeout=15.0,
            cancel_event=cancel_event,
            popen=_recording_popen,
        )

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(
                output_root=tmp_path / "ui",
                mode="local_llm",
                cli_module="shapeforge_fake_cli",
            ),
            llm_starter=_real_llm_starter,
            register_atexit=False,
        )
        job = await manager.submit(JobSpec(prompt="wooden mallet", quality="standard", seed=7))
        done = await manager.wait_for_job(job.job_id, timeout=20.0)

        assert done.status == JobStatus.COMPLETED
        assert done.exit_code == 0
        assert done.model == "qwen-fake-local"
        assert done.publication_status == "accepted"
        assert done.verdicts is not None
        assert done.verdicts["built"] == "ok"
        assert done.verdicts["exported"] == "ok"
        assert done.artifacts["glb"] == "accepted/att-001/assembly.glb"
        assert done.artifacts["render"] == "accepted/att-001/render.png"
        assert done.artifacts["user_report"] == "accepted/att-001/user_report.html"
        assert "scene" not in done.artifacts  # /etc/passwd rejected
        assert done.progress["current_pass"] == "export"
        assert done.progress["triangles_used"] == 256
        assert done.warnings == ["base: minor roughness clamp"]

        # Verify CLI received ephemeral API key & runtime record without LLAMA_API_KEY leak.
        observed = json.loads((done.output_dir / "observed.json").read_text(encoding="utf-8"))
        assert observed["has_api_key"] is True
        assert observed["leaked_llama_api_key"] is False
        assert "--quality" in observed["argv"] and "standard" in observed["argv"]
        assert "--seed" in observed["argv"] and "7" in observed["argv"]
        assert observed["argv"][-2:] == ["--", "wooden mallet"]
        assert json.loads(observed["runtime"]) == {"llama_server_version": "fake-llama-build-1"}

        # Ephemeral API key must be redacted from logs and events.
        cli_log_text = (done.output_dir / "cli.log").read_text(encoding="utf-8")
        assert "[REDACTED]" in cli_log_text
        replayed = [ev async for ev in manager.subscribe(job.job_id)]
        assert any(ev.event == "progress" for ev in replayed)
        assert replayed[-1].event == "done"

        # Primary U0 invariant: on-demand LLM server is DEAD after job finishes.
        assert len(llm_pids) == 1
        assert not _pid_alive(llm_pids[0])
        assert manager.active_job_id is None

    asyncio.run(_exercise())


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_on_demand_llm_dies_after_cli_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_llm = _write_fake_llm_script(tmp_path / "llm", mode="serve")
    cli_dir = tmp_path / "cli_fail"
    cli_dir.mkdir()
    _write_fake_cli_module(cli_dir, mode="fail")
    monkeypatch.setenv("PYTHONPATH", f"{cli_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")

    llm_pids: list[int] = []
    real_popen = subprocess.Popen

    async def _real_llm_starter(output_dir: Path, cancel_event: asyncio.Event) -> LocalLLMLease:
        def _recording_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            proc = real_popen(cmd, **kwargs)
            llm_pids.append(proc.pid)
            return proc

        return await start_local_llm_async(
            output_dir,
            executable=str(fake_llm),
            ready_timeout=15.0,
            cancel_event=cancel_event,
            popen=_recording_popen,
        )

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(output_root=tmp_path / "ui", cli_module="shapeforge_fake_cli"),
            llm_starter=_real_llm_starter,
            register_atexit=False,
        )
        job = await manager.submit(JobSpec(prompt="broken stool"))
        done = await manager.wait_for_job(job.job_id, timeout=20.0)
        assert done.status == JobStatus.FAILED
        assert done.exit_code == 2
        assert done.error == "collision check failed on leg_1"
        assert done.publication_status == "diagnostic"
        assert done.artifacts["user_report"] == "diagnostics/att-fail/user_report.html"
        assert len(llm_pids) == 1
        assert not _pid_alive(llm_pids[0])
        assert manager.active_job_id is None

    asyncio.run(_exercise())


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_cancel_and_shutdown_kill_both_cli_tree_and_local_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_llm = _write_fake_llm_script(tmp_path / "llm", mode="serve")
    cli_dir = tmp_path / "cli_sleep"
    cli_dir.mkdir()
    _write_fake_cli_module(cli_dir, mode="sleep_with_child")
    monkeypatch.setenv("PYTHONPATH", f"{cli_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")

    llm_pids: list[int] = []
    real_popen = subprocess.Popen

    async def _real_llm_starter(output_dir: Path, cancel_event: asyncio.Event) -> LocalLLMLease:
        def _recording_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            proc = real_popen(cmd, **kwargs)
            llm_pids.append(proc.pid)
            return proc

        return await start_local_llm_async(
            output_dir,
            executable=str(fake_llm),
            ready_timeout=15.0,
            cancel_event=cancel_event,
            popen=_recording_popen,
        )

    async def _wait_for_pid_file(path: Path) -> tuple[int, int]:
        deadline = time.monotonic() + 10.0
        while not path.is_file() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert path.is_file(), f"CLI never wrote {path}"
        a, b = path.read_text(encoding="utf-8").strip().split(",")
        return int(a), int(b)

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(
                output_root=tmp_path / "ui",
                cli_module="shapeforge_fake_cli",
                cancel_grace_seconds=2.0,
                shutdown_grace_seconds=2.0,
            ),
            llm_starter=_real_llm_starter,
            register_atexit=False,
        )
        # 1) Explicit cancel() in flight.
        job1 = await manager.submit(JobSpec(prompt="long chair"))
        cli1_pid, child1_pid = await _wait_for_pid_file(job1.output_dir / "pids.txt")
        await manager.cancel(job1.job_id)
        done1 = await manager.wait_for_job(job1.job_id, timeout=15.0)
        assert done1.status == JobStatus.CANCELLED
        assert not _pid_alive(cli1_pid)
        assert not _pid_alive(child1_pid)
        assert not _pid_alive(llm_pids[0])
        assert manager.active_job_id is None

        # 2) Manager shutdown() while a second job is running.
        job2 = await manager.submit(JobSpec(prompt="second long chair"))
        cli2_pid, child2_pid = await _wait_for_pid_file(job2.output_dir / "pids.txt")
        await manager.shutdown()
        assert manager.get_job(job2.job_id).status == JobStatus.CANCELLED
        assert not _pid_alive(cli2_pid)
        assert not _pid_alive(child2_pid)
        assert not _pid_alive(llm_pids[1])
        assert manager.active_job_id is None
        with pytest.raises(RuntimeError, match="shutting down"):
            await manager.submit(JobSpec(prompt="after shutdown"))

    asyncio.run(_exercise())


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_cancel_during_starting_llm_terminates_hanging_llm(tmp_path: Path) -> None:
    fake_llm = _write_fake_llm_script(tmp_path / "llm", mode="hang")
    pid_file = tmp_path / "hang_pids.txt"
    real_popen = subprocess.Popen

    async def _hanging_llm_starter(output_dir: Path, cancel_event: asyncio.Event) -> LocalLLMLease:
        def _recording_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            env = dict(kwargs["env"])
            env["TEST_CHILD_PID_FILE"] = str(pid_file)
            kwargs["env"] = env
            return real_popen(cmd, **kwargs)

        return await start_local_llm_async(
            output_dir,
            executable=str(fake_llm),
            ready_timeout=30.0,
            cancel_event=cancel_event,
            popen=_recording_popen,
        )

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(output_root=tmp_path / "ui"),
            llm_starter=_hanging_llm_starter,
            register_atexit=False,
        )
        job = await manager.submit(JobSpec(prompt="slow start"))
        deadline = time.monotonic() + 10.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert pid_file.is_file()
        assert manager.get_job(job.job_id).status == JobStatus.STARTING_LLM
        await manager.cancel(job.job_id)
        done = await manager.wait_for_job(job.job_id, timeout=15.0)
        assert done.status == JobStatus.CANCELLED
        leader_pid, child_pid = (int(x) for x in pid_file.read_text(encoding="utf-8").strip().split(","))
        assert not _pid_alive(leader_pid)
        assert not _pid_alive(child_pid)
        assert manager.active_job_id is None

    asyncio.run(_exercise())


def test_external_provider_mode_skips_local_llm_and_redacts_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_dir = tmp_path / "cli_ext"
    cli_dir.mkdir()
    _write_fake_cli_module(cli_dir, mode="ok")
    monkeypatch.setenv("PYTHONPATH", f"{cli_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")

    async def _fail_if_called(_output_dir: Path, _cancel: asyncio.Event) -> LocalLLMLease:
        pytest.fail("local LLM must not start in external mode")

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(
                output_root=tmp_path / "ui",
                mode="external",
                provider="openai",
                base_url="http://127.0.0.1:8080/v1",
                model="gpt-test",
                api_key="sk-super-secret",
                cli_module="shapeforge_fake_cli",
            ),
            llm_starter=_fail_if_called,
            register_atexit=False,
        )
        job = await manager.submit(JobSpec(prompt="desk lamp"))
        done = await manager.wait_for_job(job.job_id, timeout=15.0)
        assert done.status == JobStatus.COMPLETED
        observed = json.loads((done.output_dir / "observed.json").read_text(encoding="utf-8"))
        assert observed["argv"][observed["argv"].index("--provider") + 1] == "openai"
        assert observed["argv"][observed["argv"].index("--base-url") + 1] == "http://127.0.0.1:8080/v1"
        assert observed["argv"][observed["argv"].index("--model") + 1] == "gpt-test"
        assert observed["runtime"] is None
        log_text = (done.output_dir / "cli.log").read_text(encoding="utf-8")
        assert "sk-super-secret" not in log_text
        assert "[REDACTED]" in log_text

    asyncio.run(_exercise())


def test_terminal_sse_event_fires_only_after_llm_stopped_and_slot_released(tmp_path: Path) -> None:
    """Receiving terminal SSE event must guarantee LLM stopped & slot immediately reusable."""
    lease_closed = False

    class _SlowCloseProcess:
        pid = None
        returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            time.sleep(0.05)
            self.returncode = 0
            nonlocal lease_closed
            lease_closed = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

    class _FastCLI:
        pid = None
        stdout = None
        stderr = None
        returncode: int | None = 0

        async def wait(self) -> int:
            return 0

    async def _fake_start_llm(output_dir: Path, _cancel: asyncio.Event) -> LocalLLMLease:
        return LocalLLMLease(
            process=_SlowCloseProcess(),
            pgid=None,
            base_url="http://127.0.0.1:9998/v1",
            port=9998,
            model="mock-qwen",
            api_key="tok",
            log_path=output_dir / "llm.log",
            slots_dir=output_dir / "slots",
            runtime={},
        )

    async def _fake_spawn_cli(_cmd: list[str], _env: dict[str, str]) -> _FastCLI:
        return _FastCLI()

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(output_root=tmp_path / "ui"),
            llm_starter=_fake_start_llm,
            cli_spawner=_fake_spawn_cli,
            register_atexit=False,
        )
        job1 = await manager.submit(JobSpec(prompt="first job"))
        saw_done = False
        async for ev in manager.subscribe(job1.job_id):
            if ev.event == "done":
                saw_done = True
                assert lease_closed is True
                assert manager.active_job_id is None
                # Immediate follow-up submit upon receiving terminal event must not 409.
                job2 = await manager.submit(JobSpec(prompt="immediate follow-up"))
                done2 = await manager.wait_for_job(job2.job_id, timeout=5.0)
                assert done2.status == JobStatus.COMPLETED
                break
        assert saw_done is True

    asyncio.run(_exercise())


def test_local_llm_cancelled_before_spawn_raises_immediately(tmp_path: Path) -> None:
    async def _exercise() -> None:
        ev = asyncio.Event()
        ev.set()
        with pytest.raises(LocalLLMCancelledError):
            await start_local_llm_async(
                tmp_path / "job",
                popen=lambda *a, **k: pytest.fail("must not spawn when already cancelled"),
                cancel_event=ev,
            )

    asyncio.run(_exercise())

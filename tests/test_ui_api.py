"""U1 tests: HTTP/SSE API, safe artifact serving, progress JSONL, CLI `shapeforge ui`, and Makefile targets."""

from __future__ import annotations

import asyncio
import builtins
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx
import pytest

import shapeforge.cli as cli
from shapeforge.assembly_limits import MAX_PROMPT_BYTES
from shapeforge.local_llm import LocalLLMLease
from shapeforge.ui.models import CreateJobRequest, validate_bind_host
from shapeforge.ui.runner import JobSpec, JobStatus, RunnerConfig, UIJobManager

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None
ROOT = Path(__file__).resolve().parents[1]


# ─── Base-env tests (run both with and without `shapeforge[ui]`) ────────────


def test_validate_bind_host_enforces_loopback_by_default() -> None:
    for host in ("127.0.0.1", "localhost", "::1", "  LOCALHOST  "):
        assert validate_bind_host(host) == host.strip()
    for remote in ("0.0.0.0", "192.168.1.10", "example.com"):
        with pytest.raises(ValueError, match="--allow-remote"):
            validate_bind_host(remote)
        assert validate_bind_host(remote, allow_remote=True) == remote
    with pytest.raises(ValueError, match="empty"):
        validate_bind_host("   ")


def test_create_job_request_validation() -> None:
    req = CreateJobRequest(prompt="  wooden stool  ", quality="high", seed=12)
    assert req.prompt == "wooden stool"
    assert req.quality == "high"
    assert req.seed == 12
    assert CreateJobRequest(prompt="lamp", seed="").seed is None  # type: ignore[arg-type]

    for bad in (
        {"prompt": "   "},
        {"prompt": "a" * (MAX_PROMPT_BYTES + 1)},
        {"prompt": "chair", "quality": "ultra"},
        {"prompt": "chair", "seed": True},
        {"prompt": "chair", "seed": -5},
        {"prompt": "chair", "unknown_field": 1},
    ):
        with pytest.raises(Exception):
            CreateJobRequest.model_validate(bad)


def test_cli_ui_rejects_non_loopback_and_reports_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Non-loopback host rejected before importing web deps.
    assert cli.main(["ui", "--host", "0.0.0.0"]) == 2
    assert "--allow-remote" in capsys.readouterr().err

    # Invalid port rejected cleanly.
    assert cli.main(["ui", "--port", "70000"]) == 2
    assert "Port must be between" in capsys.readouterr().err

    # Simulate missing optional [ui] packages.
    real_import = builtins.__import__

    def _block_uvicorn(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"uvicorn", "fastapi"} or name.startswith(("uvicorn.", "fastapi.")):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_uvicorn)
    assert cli.main(["ui"]) == 1
    err = capsys.readouterr().err
    assert "uv sync --extra ui" in err


def test_assembly_compose_writes_structured_progress_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `--progress-jsonl` captures orchestrator stage/step logs and redacts secrets."""
    import logging

    from shapeforge.types import ExecutionContext, PipelineBranch
    from tests.test_assembly_compose import (
        GEOMETRIES,
        MATERIALS,
        PLAN,
        FakeDaemon,
        FakeOrchestrator,
        _composition,
        install,
    )

    execution = ExecutionContext(session_id="s1", user_prompt="plaque", branch=PipelineBranch.ASSEMBLY)
    execution.artifacts["s1_planner"] = {"assembly_plan": PLAN}
    for part_id in ("base", "panel"):
        execution.artifacts[f"s1_part_{part_id}"] = GEOMETRIES[part_id]
        execution.artifacts[f"s1_material_{part_id}"] = {"part_id": part_id, "material": MATERIALS[part_id]}
    execution.artifacts["s1_compose"] = {
        "settings": {"joints": [{"child": "panel", "roll_deg": 0}]},
        "composition": _composition(),
    }
    execution.metadata["geometry"] = {key: {"attempts": 1, "validation_errors": []} for key in GEOMETRIES}
    execution.metadata["materials"] = {key: {"attempts": 1, "validation_errors": []} for key in MATERIALS}
    execution.metadata["composition"] = {"attempts": 1, "validation_errors": []}

    class _LoggingOrchestrator(FakeOrchestrator):
        async def run(self, *args: Any, **kwargs: Any) -> ExecutionContext:
            orch_log = logging.getLogger("shapeforge.orchestrator")
            orch_log.info("Executing step: A1 intent (planner.decide) token=sk-secret-value")
            orch_log.info("Executing step: A2 geometry: base (geometry.build)")
            orch_log.info("Executing step: A3 material: base (material.build)")
            return await super().run(*args, **kwargs)

    install(monkeypatch, _LoggingOrchestrator(execution, FakeDaemon()))
    progress_file = tmp_path / "progress.jsonl"
    out_dir = tmp_path / "out"
    code = cli.main(
        [
            "assembly-compose",
            "plaque",
            "--api-key",
            "sk-secret-value",
            "-o",
            str(out_dir),
            "--no-blender",
            "--progress-jsonl",
            str(progress_file),
        ]
    )
    assert code == 0
    assert progress_file.is_file()
    raw = progress_file.read_text(encoding="utf-8")
    assert "sk-secret-value" not in raw
    assert "[REDACTED]" in raw
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    stages = [row["stage"] for row in rows]
    steps = [row.get("step") for row in rows if row.get("step")]
    assert "A1 Plan" in stages
    assert "A2 Geometry" in stages
    assert "A3 Materials" in stages
    assert "A1 intent" in steps


def test_ui_runner_tails_progress_jsonl_into_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_dir = tmp_path / "cli_prog"
    cli_dir.mkdir()
    (cli_dir / "fake_progress_cli.py").write_text(
        textwrap.dedent(
            """\
            import json, sys, time
            from pathlib import Path

            argv = sys.argv[1:]
            p_path = Path(argv[argv.index("--progress-jsonl") + 1])
            p_path.parent.mkdir(parents=True, exist_ok=True)
            with p_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"stage": "A1 Plan", "step": "A1 intent", "message": "planning"}) + "\\n")
                fh.flush()
            time.sleep(0.2)
            with p_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"stage": "A2 Geometry", "step": "part_base", "message": "building"}) + "\\n")
                fh.flush()
            sys.exit(0)
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", f"{cli_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(
                output_root=tmp_path / "ui",
                mode="external",
                cli_module="fake_progress_cli",
            ),
            register_atexit=False,
        )
        job = await manager.submit(JobSpec(prompt="wooden box"))
        done = await manager.wait_for_job(job.job_id, timeout=15.0)
        assert done.status == JobStatus.COMPLETED
        progress_events = [ev for ev in done.events if ev.event == "progress"]
        stages = [ev.data.get("stage") for ev in progress_events]
        assert "A1 Plan" in stages
        assert "A2 Geometry" in stages

    asyncio.run(_exercise())


def test_make_ui_targets_forward_env_without_shell_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make = shutil.which("make")
    if make is None:
        pytest.skip("make is not installed")
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(ROOT / "Makefile", project / "Makefile")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record_env = tmp_path / "env.json"
    record_argv = tmp_path / "argv.json"
    shim = bin_dir / "uv"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        f"pathlib.Path({str(record_env)!r}).write_text(json.dumps(dict(os.environ)))\n"
        f"pathlib.Path({str(record_argv)!r}).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    marker = tmp_path / "pwned"
    hostile_out = f"out $(touch {marker}) ui"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    completed = subprocess.run(
        [make, "-C", str(project), "ui-traced", "UI_PORT=7890", "UI_OPEN=1", f"UI_OUTPUT={hostile_out}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert not marker.exists()
    env = json.loads(record_env.read_text(encoding="utf-8"))
    argv = json.loads(record_argv.read_text(encoding="utf-8"))
    assert env["SF_UI_PORT"] == "7890"
    assert env["SF_UI_OPEN"] == "1"
    assert env["SF_UI_OUTPUT"] == hostile_out
    assert env["SHAPEFORGE_TRACE_CONTENT"] == "1"
    assert "--extra" in argv and "ui" in argv and "tracing" in argv


# ─── FastAPI HTTP / SSE / File-security tests (require `shapeforge[ui]`) ────


def _parse_sse(text: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in text.splitlines():
        if not line:
            if cur:
                frames.append(cur)
                cur = {}
            continue
        if line.startswith(":"):
            continue
        if line.startswith("id: "):
            cur["id"] = int(line[4:])
        elif line.startswith("event: "):
            cur["event"] = line[7:]
        elif line.startswith("data: "):
            cur["data"] = json.loads(line[6:])
    if cur:
        frames.append(cur)
    return frames


def test_classify_progress_stage_handles_materials_primary_and_export() -> None:
    from shapeforge.cli import _classify_progress_stage

    assert _classify_progress_stage("Executing step: A1 intent: root") == "A1 Plan"
    assert _classify_progress_stage("[assembly r4] plan/part_1/dimensions status=completed") == "A1 Plan"
    assert _classify_progress_stage("[assembly r4] plan/part_3/interface status=failed") == "A1 Plan"
    assert (
        _classify_progress_stage(
            "Executing step: Part Material: flat_wooden_block (generative.assembly_part_material)"
        )
        == "A3 Materials"
    )
    assert (
        _classify_progress_stage("[assembly r2] surface/flat_wooden_block/material status=completed")
        == "A3 Materials"
    )
    assert (
        _classify_progress_stage(
            "Executing step: Part Geometry: flat_wooden_block (generative.assembly_part_geometry)"
        )
        == "A2 Geometry"
    )
    assert _classify_progress_stage("Executing step: Primary Acceptance (generative.assembly_primary)") == "A2 Geometry"
    assert _classify_progress_stage("Executing step: Placement Check: leg_1") == "A2 Geometry"
    assert _classify_progress_stage("Exporting assembled scene via Blender") == "A4 Export"
    assert (
        _classify_progress_stage("Executing step: Assembly Composition (generative.assembly_compose)")
        == "A4 Compose"
    )
    assert (
        _classify_progress_stage("[assembly round 1/6] start stage=compose remaining_replans=5")
        == "Running"
    )
    assert (
        _classify_progress_stage("[assembly round 4/6] action=replan source=composition target=dimensions/contact")
        == "Running"
    )


@pytest.mark.skipif(not HAS_FASTAPI, reason="requires optional extra shapeforge[ui]")
def test_api_full_job_lifecycle_sse_and_safe_artifact_serving(tmp_path: Path) -> None:
    from shapeforge.ui.app import create_app

    gate = asyncio.Event()
    cli_started = asyncio.Event()

    class _MockProcess:
        pid = None
        returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    class _MockCLI:
        pid = None
        stdout = None
        stderr = None
        returncode: int | None = None

        def __init__(self, out_dir: Path) -> None:
            self._out_dir = out_dir

        async def wait(self) -> int:
            cli_started.set()
            progress = self._out_dir / "progress.jsonl"
            progress.write_text(
                json.dumps({"stage": "A2 Geometry", "step": "part_seat", "message": "mesh ok"}) + "\n",
                encoding="utf-8",
            )
            await gate.wait()
            att = self._out_dir / "accepted" / "att-9"
            att.mkdir(parents=True, exist_ok=True)
            glb = att / "assembly.glb"
            glb.write_bytes(b"glTF\x02\x00\x00\x00")
            png = att / "render.png"
            png.write_bytes(b"\x89PNG\r\n\x1a\n")
            html = att / "user_report.html"
            html.write_text("<html><body>report</body></html>", encoding="utf-8")
            (att / "secret.py").write_text("print('forbidden')", encoding="utf-8")
            report = {
                "status": "ok",
                "assembly": {"status": "ok"},
                "export": {"status": "ok"},
                "conformance": {"status": "ok", "checks": []},
                "publication": {"status": "accepted", "attempt_id": "att-9"},
                "outputs": {
                    "glb": str(glb),
                    "render": str(png),
                    "user_report": str(html),
                },
            }
            (att / "assembly_report.json").write_text(json.dumps(report), encoding="utf-8")
            self.returncode = 0
            return 0

    async def _fake_llm(output_dir: Path, _cancel: asyncio.Event) -> LocalLLMLease:
        return LocalLLMLease(
            process=_MockProcess(),
            pgid=None,
            base_url="http://127.0.0.1:9998/v1",
            port=9998,
            model="qwen-test",
            api_key="ephemeral",
            log_path=output_dir / "llm.log",
            slots_dir=output_dir / "slots",
        )

    async def _fake_cli(cmd: list[str], _env: dict[str, str]) -> _MockCLI:
        out_dir = Path(cmd[cmd.index("--output") + 1])
        return _MockCLI(out_dir)

    async def _exercise() -> None:
        outside = tmp_path / "outside.txt"
        outside.write_text("top-secret", encoding="utf-8")

        manager = UIJobManager(
            RunnerConfig(output_root=tmp_path / "ui"),
            llm_starter=_fake_llm,
            cli_spawner=_fake_cli,
            register_atexit=False,
        )
        app = create_app(manager=manager)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            # 1) Root HTML & Health (verify self-contained UI with zero external URLs)
            root_resp = await client.get("/")
            assert root_resp.status_code == 200
            assert "text/html" in root_resp.headers["content-type"]
            assert root_resp.headers["cache-control"] == "no-store"
            html_body = root_resp.text
            assert 'id="prompt-input"' in html_body
            assert 'id="btn-generate"' in html_body
            assert 'id="btn-cancel"' in html_body
            assert 'id="viewer3d-host"' in html_body
            assert 'id="btn-viewer-reset"' in html_body
            assert 'id="btn-viewer-grid"' in html_body
            assert 'id="btn-viewer-wireframe"' in html_body
            assert 'id="viewer3d-dims"' in html_body
            assert 'id="viewer3d-tris"' in html_body
            assert '"/static/vendor/three/three.module.min.js"' in html_body
            assert 'id="render-img"' in html_body
            assert 'id="report-iframe"' in html_body
            assert "https://" not in html_body and "http://" not in html_body

            # 1b) Offline vendored Three.js ESM bundle served locally with strict MIME & cache headers
            for vendor_rel, expected_mime in (
                ("vendor/three/three.module.min.js", "application/javascript"),
                ("vendor/three/three.core.min.js", "application/javascript"),
                ("vendor/three/loaders/GLTFLoader.js", "application/javascript"),
                ("vendor/three/controls/OrbitControls.js", "application/javascript"),
                ("vendor/three/environments/RoomEnvironment.js", "application/javascript"),
                ("vendor/three/utils/BufferGeometryUtils.js", "application/javascript"),
                ("vendor/three/LICENSE.txt", "text/plain"),
                ("vendor/three/VERSION.txt", "text/plain"),
            ):
                v_resp = await client.get(f"/static/{vendor_rel}")
                assert v_resp.status_code == 200, vendor_rel
                assert expected_mime in v_resp.headers["content-type"], vendor_rel
                assert v_resp.headers["x-content-type-options"] == "nosniff"
                assert "max-age=" in v_resp.headers["cache-control"]
                assert len(v_resp.content) > 100

            # Path traversal against /static is blocked
            static_trav = await client.get("/static/..%2Fmodels.py")
            assert static_trav.status_code in (403, 404)

            health = await client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["active_job_id"] is None

            # 2) Validation rejects bad inputs with 422
            bad_empty = await client.post("/api/jobs", json={"prompt": "   "})
            assert bad_empty.status_code == 422
            bad_big = await client.post("/api/jobs", json={"prompt": "x" * (MAX_PROMPT_BYTES + 1)})
            assert bad_big.status_code == 422

            # 3) Submit job -> 202; concurrent second job -> 409
            created = await client.post("/api/jobs", json={"prompt": "oak bench", "quality": "standard", "seed": 42})
            assert created.status_code == 202
            job_id = created.json()["job_id"]
            await asyncio.wait_for(cli_started.wait(), timeout=5.0)

            busy = await client.post("/api/jobs", json={"prompt": "second bench"})
            assert busy.status_code == 409
            assert busy.json()["active_job_id"] == job_id

            # Release CLI and stream SSE until completion
            gate.set()
            sse_resp = await client.get(f"/api/jobs/{job_id}/events")
            assert sse_resp.status_code == 200
            assert sse_resp.headers["content-type"].startswith("text/event-stream")
            frames = _parse_sse(sse_resp.text)
            assert any(f["event"] == "state" for f in frames)
            assert any(f["event"] == "progress" and f["data"].get("stage") == "A2 Geometry" for f in frames)
            assert frames[-1]["event"] == "done"

            # Reconnect with Last-Event-ID replays only newer events (0 when already at tail)
            tail_id = frames[-1]["id"]
            replay = await client.get(
                f"/api/jobs/{job_id}/events",
                headers={"Last-Event-ID": str(tail_id)},
            )
            assert replay.status_code == 200
            assert _parse_sse(replay.text) == []

            # 4) Inspect completed job + artifact downloads with strict MIME types
            detail = await client.get(f"/api/jobs/{job_id}")
            assert detail.status_code == 200
            body = detail.json()
            assert body["status"] == "completed"
            assert body["publication_status"] == "accepted"
            assert body["verdicts"]["built"] == "ok"

            glb_resp = await client.get(body["file_urls"]["glb"])
            assert glb_resp.status_code == 200
            assert glb_resp.headers["content-type"] == "model/gltf-binary"
            assert glb_resp.headers["x-content-type-options"] == "nosniff"
            assert glb_resp.content == b"glTF\x02\x00\x00\x00"

            dl_resp = await client.get(f"{body['file_urls']['glb']}?download=1")
            assert dl_resp.status_code == 200
            assert 'attachment; filename="assembly.glb"' in dl_resp.headers["content-disposition"]

            png_resp = await client.get(body["file_urls"]["render"])
            assert png_resp.status_code == 200
            assert png_resp.headers["content-type"] == "image/png"

            html_resp = await client.get(body["file_urls"]["user_report"])
            assert html_resp.status_code == 200
            assert "text/html" in html_resp.headers["content-type"]

            # 5) Security: path traversal, symlink escape, and disallowed extensions blocked
            trav = await client.get(f"/api/jobs/{job_id}/files/..%2F..%2Foutside.txt")
            assert trav.status_code in (403, 404)

            symlink = manager.get_job(job_id).output_dir / "escape.txt"
            symlink.symlink_to(outside)
            sym_resp = await client.get(f"/api/jobs/{job_id}/files/escape.txt")
            assert sym_resp.status_code == 403

            disallowed = await client.get(f"/api/jobs/{job_id}/files/accepted/att-9/secret.py")
            assert disallowed.status_code == 403

            missing = await client.get(f"/api/jobs/{job_id}/files/accepted/att-9/does-not-exist.png")
            assert missing.status_code == 404

            # Listing & unknown job checks
            listed = await client.get("/api/jobs")
            assert listed.status_code == 200
            assert listed.json()["jobs"][0]["job_id"] == job_id
            assert (await client.get("/api/jobs/job-missing")).status_code == 404
        await manager.shutdown()

    asyncio.run(_exercise())


@pytest.mark.skipif(not HAS_FASTAPI, reason="requires optional extra shapeforge[ui]")
def test_api_cancel_endpoint_stops_running_job_and_is_idempotent(tmp_path: Path) -> None:
    from shapeforge.ui.app import create_app

    started = asyncio.Event()
    terminated = asyncio.Event()

    class _SlowCLI:
        pid = None
        stdout = None
        stderr = None
        returncode: int | None = None

        def send_signal(self, _sig: int) -> None:
            self.returncode = 130
            terminated.set()

        def terminate(self) -> None:
            self.returncode = 130
            terminated.set()

        async def wait(self) -> int:
            started.set()
            await terminated.wait()
            return 130

    async def _spawn_slow(_cmd: list[str], _env: dict[str, str]) -> _SlowCLI:
        return _SlowCLI()

    async def _exercise() -> None:
        manager = UIJobManager(
            RunnerConfig(output_root=tmp_path / "ui", mode="external"),
            cli_spawner=_spawn_slow,
            register_atexit=False,
        )
        app = create_app(manager=manager)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            created = await client.post("/api/jobs", json={"prompt": "tall lamp"})
            assert created.status_code == 202
            job_id = created.json()["job_id"]
            await asyncio.wait_for(started.wait(), timeout=5.0)

            cancel1 = await client.post(f"/api/jobs/{job_id}/cancel")
            assert cancel1.status_code == 200
            done = await manager.wait_for_job(job_id, timeout=5.0)
            assert done.status == JobStatus.CANCELLED

            # Second cancel is idempotent and returns cancelled status.
            cancel2 = await client.post(f"/api/jobs/{job_id}/cancel")
            assert cancel2.status_code == 200
            assert cancel2.json()["status"] == "cancelled"

            assert (await client.post("/api/jobs/job-none/cancel")).status_code == 404
        await manager.shutdown()

    asyncio.run(_exercise())


@pytest.mark.skipif(not HAS_FASTAPI, reason="requires optional extra shapeforge[ui]")
def test_cli_ui_wires_uvicorn_and_runner_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import uvicorn

    captured: dict[str, Any] = {}

    def _fake_run(app: Any, *, host: str, port: int, log_level: str) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    code = cli.main(["ui", "--port", "7891", "--output-dir", str(tmp_path / "out")])
    assert code == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 7891
    assert captured["app"].state.job_manager.config.mode == "local_llm"
    assert captured["app"].state.job_manager.config.output_root == tmp_path / "out"

    code_ext = cli.main(
        [
            "ui",
            "--provider",
            "openai",
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--model",
            "gpt-test",
        ]
    )
    assert code_ext == 0
    ext_cfg = captured["app"].state.job_manager.config
    assert ext_cfg.mode == "external"
    assert ext_cfg.provider == "openai"
    assert ext_cfg.model == "gpt-test"


def test_vendored_threejs_bundle_matches_pinned_checksums_and_license() -> None:
    import hashlib

    vendor_root = ROOT / "src" / "shapeforge" / "ui" / "static" / "vendor" / "three"
    version_txt = (vendor_root / "VERSION.txt").read_text(encoding="utf-8")
    license_txt = (vendor_root / "LICENSE.txt").read_text(encoding="utf-8")
    assert "MIT License" in license_txt
    assert "Version: 0.172.0" in version_txt

    checked = 0
    for line in version_txt.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and len(parts[0]) == 64:
            expected_sha, rel_name = parts
            target = vendor_root / rel_name
            assert target.is_file(), f"Missing vendored file: {rel_name}"
            actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"SHA-256 mismatch for {rel_name}"
            checked += 1
    assert checked == 7

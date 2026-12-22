"""Launcher tests: A4 controls, requirement snapshots and the bounded runtime record.

No model is started: the llm process and the CLI subprocess are both replaced.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("t3d_launcher", ROOT / "scripts" / "t3d.py")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot load scripts/t3d.py")
launcher = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = launcher
_SPEC.loader.exec_module(launcher)

REQUIREMENTS = {
    "schema_version": 1,
    "checks": [{"id": "overall-width", "kind": "size", "axis": "x", "meters": 0.6}],
}


def _requirements_file(directory: Path, payload: Any = REQUIREMENTS) -> Path:
    path = directory / "requirements.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "wait_for_model", lambda *a, **k: pytest.fail("model must not start"))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: pytest.fail("model must not start"))


class _FakeServer:
    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0


def _fake_llama(monkeypatch: pytest.MonkeyPatch, captures: dict[str, Any]) -> None:
    def popen(command: list[str], **kwargs: Any) -> _FakeServer:
        captures["server_command"] = command
        captures["server_env"] = kwargs.get("env")
        return _FakeServer()

    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher, "wait_for_model", lambda *a, **k: "qwen-test")
    monkeypatch.setattr(launcher, "discover_runtime", lambda *a, **k: {"model_sha256": "a" * 64})


# ─── Argument and environment controls ──────────────────────────────────────


@pytest.mark.parametrize("seed", ["0", "42", "2147483647"])
def test_a4_accepts_the_documented_seed_range(seed: str) -> None:
    mode, options = launcher.parse_launcher_args(["a4", "--seed", seed])
    assert mode == "a4"
    assert options.seed == int(seed)


@pytest.mark.parametrize("seed", ["-1", "2147483648", "many"])
def test_a4_rejects_out_of_range_and_non_integer_seeds(seed: str) -> None:
    with pytest.raises(SystemExit):
        launcher.parse_launcher_args(["a4", "--seed", seed])


def test_only_a4_accepts_launcher_flags() -> None:
    for mode in ("generative", "a1", "a2", "a3"):
        with pytest.raises(SystemExit):
            launcher.parse_launcher_args([mode, "--seed", "1"])
    with pytest.raises(SystemExit):
        launcher.parse_launcher_args(["bogus"])


def test_environment_controls_supply_requirements_strict_and_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REQUIREMENTS", "req.json")
    monkeypatch.setenv("STRICT_ACCEPTANCE", "1")
    monkeypatch.setenv("SEED", "7")
    _, options = launcher.parse_launcher_args(["a4"])
    assert options.requirements == Path("req.json")
    assert options.strict is True
    assert options.seed == 7
    _, explicit = launcher.parse_launcher_args(["a4", "--seed", "9", "--requirements", "other.json"])
    assert explicit.seed == 9
    assert explicit.requirements == Path("other.json")


def test_environment_controls_reject_a_bad_seed_or_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEED", "not-a-number")
    with pytest.raises(SystemExit, match="SEED"):
        launcher.parse_launcher_args(["a4"])
    monkeypatch.delenv("SEED")
    monkeypatch.setenv("STRICT_ACCEPTANCE", "perhaps")
    with pytest.raises(SystemExit, match="STRICT_ACCEPTANCE"):
        launcher.parse_launcher_args(["a4"])


# ─── Strict inputs stop before the prompt and the model ─────────────────────


def test_strict_without_requirements_stops_before_prompt_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REQUIREMENTS", raising=False)
    monkeypatch.delenv("STRICT_ACCEPTANCE", raising=False)
    monkeypatch.setattr(launcher, "read_prompt", lambda mode: pytest.fail("prompt must not be read"))
    _no_model(monkeypatch)
    monkeypatch.setattr(launcher, "mkdtemp", lambda **k: pytest.fail("run directory must not be created"))
    with pytest.raises(SystemExit, match="strict acceptance requires an independent requirements file"):
        launcher.main(["a4", "--strict-acceptance"])


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        {"schema_version": 1, "checks": []},
        {"schema_version": 2, "checks": REQUIREMENTS["checks"]},
    ],
)
def test_invalid_requirements_stop_before_prompt_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: Any,
) -> None:
    path = tmp_path / "requirements.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(launcher, "read_prompt", lambda mode: pytest.fail("prompt must not be read"))
    _no_model(monkeypatch)
    with pytest.raises(SystemExit, match="Требования не приняты"):
        launcher.main(["a4", "--requirements", str(path), "--strict-acceptance"])


def test_missing_requirements_file_stops_before_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "read_prompt", lambda mode: pytest.fail("prompt must not be read"))
    _no_model(monkeypatch)
    with pytest.raises(SystemExit, match="Требования не приняты"):
        launcher.main(["a4", "--requirements", str(tmp_path / "absent.json"), "--strict-acceptance"])


# ─── Snapshot isolation ─────────────────────────────────────────────────────


@pytest.mark.parametrize("review", ["0", "1"])
def test_projector_is_available_only_to_visual_review(tmp_path, monkeypatch, review):
    captures = {}
    _fake_llama(monkeypatch, captures)
    monkeypatch.chdir(tmp_path)
    Path("vision.gguf").write_bytes(b"vision weights")
    monkeypatch.setenv("LLAMA_ARG_MMPROJ", "vision.gguf")
    monkeypatch.setenv("ASSEMBLY_VISUAL_REVIEW", review)
    monkeypatch.setattr(launcher, "read_prompt", lambda mode: "plaque")
    monkeypatch.setattr(launcher, "print_output", lambda mode, output: None)
    cli = _install_run(monkeypatch)
    assert launcher.main(["a4", "--output", str(tmp_path)]) == 0
    assert captures["server_env"].get("LLAMA_ARG_MMPROJ") == ("vision.gguf" if review == "1" else None)
    assert ("--visual-review" in cli["command"]) == (review == "1")
    runtime = json.loads(cli["env"][launcher.RUNTIME_ENV])
    assert runtime.get("projector_sha256") == (hashlib.sha256(b"vision weights").hexdigest() if review == "1" else None)


def test_brief_preflight_precedes_model_and_freezes_user_input(tmp_path, monkeypatch):
    _no_model(monkeypatch)
    project = tmp_path / "project.json"
    data = {"schema_version": 1, "constraints": [{"id": "copies", "kind": "count", "count": 2}]}
    project.write_text(json.dumps(data))
    monkeypatch.setenv("T3D_BRIEF", str(project))
    monkeypatch.setattr(launcher, "read_prompt", lambda mode: "3 parts")
    args = ["a4", "--output", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="conflicting counts"):
        launcher.main(args)
    _fake_llama(monkeypatch, {})
    cli = _install_run(monkeypatch)
    monkeypatch.setattr(launcher, "print_output", lambda *args: 0)

    def revise(mode):
        project.write_text("{}")
        return "2 parts"

    monkeypatch.setattr(launcher, "read_prompt", revise)
    assert launcher.main(args) == 0
    command = cli["command"]
    frozen = Path(command[command.index("--brief") + 1])
    assert frozen.parent.name == "launcher" and json.loads(frozen.read_text()) == data


def test_launcher_passes_a_frozen_requirements_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _requirements_file(tmp_path)
    expected = launcher.read_requirements(source, strict=True)
    assert expected is not None
    captures: dict[str, Any] = {}
    _fake_llama(monkeypatch, captures)

    def prompt(mode: str) -> str:
        # The user or another process rewrites the original file after startup.
        source.write_text(json.dumps({"schema_version": 1, "checks": []}), encoding="utf-8")
        return "plaque"

    def command(mode: str, value: str, output: Path, base_url: str, model: str, **kwargs: Any):
        captures["mode"] = mode
        captures["output"] = output
        captures["kwargs"] = kwargs
        snapshot = kwargs["requirements"]
        captures["snapshot"] = snapshot
        captures["snapshot_data"] = json.loads(snapshot.read_text(encoding="utf-8"))
        return subprocess.CompletedProcess([], 0)

    monkeypatch.setattr(launcher, "read_prompt", prompt)
    monkeypatch.setattr(launcher, "run_command", command)
    monkeypatch.setattr(launcher, "print_output", lambda mode, output: 0)

    assert (
        launcher.main(
            [
                "a4",
                "--requirements",
                str(source),
                "--strict-acceptance",
                "--seed",
                "7",
                "--output",
                str(tmp_path / "runs"),
            ]
        )
        == 0
    )
    output = captures["output"]
    assert output.parent == (tmp_path / "runs").resolve()
    assert output.name.startswith("run-")
    snapshot = captures["snapshot"]
    assert snapshot == output / "launcher" / "requirements.json"
    assert captures["snapshot_data"] == expected.model_dump(mode="json")
    assert captures["kwargs"]["strict"] is True
    assert captures["kwargs"]["seed"] == 7
    assert not (output / "assembly_report.json").exists()
    # Only the launcher's private inputs live at the run root before the CLI publishes.
    assert {path.name for path in output.iterdir()} == {"launcher", "slots", "llm.log"}


# ─── CLI forwarding and the bounded runtime record ──────────────────────────


def _install_run(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured["command"] = command
        captured["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    return captured


def test_a4_forwards_requirements_strict_seed_and_record_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_run(monkeypatch)
    snapshot = _requirements_file(tmp_path)
    launcher.run_command(
        "a4",
        "plaque",
        tmp_path / "out",
        "http://127.0.0.1:9/v1",
        "m",
        requirements=snapshot,
        strict=True,
        seed=11,
        record_replay=True,
    )
    command = captured["command"]
    assert command[3] == "assembly-compose"
    assert command[command.index("--requirements") + 1] == str(snapshot)
    assert "--strict-acceptance" in command
    assert command[command.index("--seed") + 1] == "11"
    assert "--record-replay" in command
    assert command[-2:] == ["--", "plaque"]


def test_a4_without_controls_keeps_cli_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install_run(monkeypatch)
    launcher.run_command("a4", "plaque", tmp_path / "out", "http://127.0.0.1:9/v1", "m")
    command = captured["command"]
    for flag in ("--requirements", "--strict-acceptance", "--seed", "--record-replay"):
        assert flag not in command


@pytest.mark.parametrize("mode", ["a1", "a2", "a3", "generative"])
def test_earlier_stages_ignore_launcher_controls(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_run(monkeypatch)
    launcher.run_command(
        mode,
        "plaque",
        tmp_path / "out",
        "http://127.0.0.1:9/v1",
        "m",
        requirements=tmp_path / "requirements.json",
        strict=True,
        seed=3,
        record_replay=True,
    )
    command = captured["command"]
    assert "--requirements" not in command
    assert "--strict-acceptance" not in command
    assert "--seed" not in command
    assert "--record-replay" not in command
    assert command[-2:] == ["--", "plaque"]


def test_api_key_stays_out_of_the_runtime_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install_run(monkeypatch)
    runtime = {
        "model_sha256": "b" * 64,
        "llama_server_version": "version: 1.0.0",
        "api_key": "leak",
        "authorization": "Bearer leak",
    }
    launcher.run_command(
        "a4",
        "plaque",
        tmp_path / "out",
        "http://127.0.0.1:9/v1",
        "m",
        api_key="session-secret",
        runtime=runtime,
    )
    env = captured["env"]
    assert env["SHAPEFORGE_LLAMA_API_KEY"] == "session-secret"
    payload = json.loads(env[launcher.RUNTIME_ENV])
    assert payload == {"model_sha256": "b" * 64, "llama_server_version": "version: 1.0.0"}
    assert "leak" not in env[launcher.RUNTIME_ENV]
    assert "session-secret" not in env[launcher.RUNTIME_ENV]


def test_runtime_payload_is_bounded_and_keeps_the_digest() -> None:
    runtime = {
        "model_sha256": "c" * 64,
        "llama_server_version": "v" * 200,
        "model_path": "/models/" + "x" * 5000 + ".gguf",
    }
    payload = launcher.runtime_payload(runtime)
    assert payload is not None
    assert len(payload.encode("utf-8")) <= 4096
    data = json.loads(payload)
    assert data["model_sha256"] == "c" * 64
    assert "model_path" not in data
    assert launcher.runtime_payload({"model_sha256": "not-a-digest"}) is None
    assert launcher.runtime_payload(None) is None


def test_generative_run_gets_no_assembly_runtime_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install_run(monkeypatch)
    launcher.run_command(
        "generative", "desk", tmp_path / "out", "http://127.0.0.1:9/v1", "m", runtime={"model_sha256": "d" * 64}
    )
    assert captured["env"] is None


def test_a4_run_without_runtime_leaves_environment_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_run(monkeypatch)
    launcher.run_command("a4", "plaque", tmp_path / "out", "http://127.0.0.1:9/v1", "m")
    assert captured["env"] is None


# ─── Runtime discovery from llama.cpp /props ────────────────────────────────


class _PropsResponse:
    status_code = 200

    def __init__(self, body: bytes) -> None:
        self.body = body

    def iter_raw(self) -> Any:
        yield self.body


class _PropsClient:
    """Minimal streaming client; ``httpx.MockTransport`` pre-reads bodies."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    @contextmanager
    def stream(self, method: str, url: str):
        yield _PropsResponse(self.body)

    def close(self) -> None:
        return None


def _client(payload: dict[str, Any]) -> _PropsClient:
    return _PropsClient(json.dumps(payload).encode("utf-8"))


def test_runtime_records_the_model_digest_and_server_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    monkeypatch.setattr(launcher, "_server_version", lambda: pytest.fail("props already names the build"))
    runtime = launcher.discover_runtime(
        "http://127.0.0.1:1/v1",
        client=_client({"model_path": str(model), "build_info": "build 12359", "api_key": "leak"}),
    )
    assert runtime == {"model_sha256": hashlib.sha256(b"weights").hexdigest(), "llama_server_version": "build 12359"}


def test_runtime_falls_back_to_the_binary_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "_server_version", lambda: "version: 1.0.0 (build 12359)")
    # A path that no longer resolves is not reproducible evidence, so it is not recorded.
    runtime = launcher.discover_runtime(
        "http://127.0.0.1:1/v1",
        client=_client({"model_path": str(tmp_path / "gone.gguf")}),
    )
    assert runtime == {"llama_server_version": "version: 1.0.0 (build 12359)"}


def test_runtime_keeps_a_resolved_model_path_when_the_hash_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    monkeypatch.setattr(launcher, "_server_version", lambda: "version: 1.0.0")
    monkeypatch.setattr(launcher, "_file_sha256", lambda path: None)
    runtime = launcher.discover_runtime(
        "http://127.0.0.1:1/v1",
        client=_client({"model_path": str(model)}),
    )
    assert runtime == {"llama_server_version": "version: 1.0.0", "model_path": str(model)}


def test_runtime_hashes_through_a_symlink_but_refuses_special_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(launcher, "_server_version", lambda: "version: 1.0.0")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    link = tmp_path / "link.gguf"
    link.symlink_to(model)
    digest = hashlib.sha256(b"weights").hexdigest()
    assert launcher.discover_runtime(
        "http://127.0.0.1:1/v1",
        client=_client({"model_path": str(link)}),
    ) == {"model_sha256": digest, "llama_server_version": "version: 1.0.0"}


@pytest.mark.parametrize("kind", ["fifo", "device", "relative", "wrong-suffix"])
def test_runtime_never_opens_a_non_model_route(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(launcher, "_server_version", lambda: "version: 1.0.0")
    monkeypatch.setattr(launcher, "_file_sha256", lambda path: pytest.fail(f"opened {path}"))
    if kind == "fifo":
        candidate = tmp_path / "pipe.gguf"
        os.mkfifo(candidate)
    elif kind == "device":
        candidate = Path("/dev/zero")
    elif kind == "relative":
        candidate = Path("relative.gguf")
    else:
        candidate = tmp_path / "weights.bin"
        candidate.write_bytes(b"weights")
    assert launcher.discover_runtime(
        "http://127.0.0.1:1/v1",
        client=_client({"model_path": str(candidate)}),
    ) == {"llama_server_version": "version: 1.0.0"}


def test_version_probe_runs_without_provider_or_tracing_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho version: 1.0.0\n", encoding="utf-8")
    binary.chmod(0o755)
    captured: dict[str, Any] = {}

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(command, 0, b"version: 1.0.0 (build 1)\n", b"")

    monkeypatch.setenv("LLAMA_SERVER", str(binary))
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("SHAPEFORGE_LLAMA_API_KEY", "secret")
    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher._server_version() == "version: 1.0.0 (build 1)"
    env = captured["env"]
    assert env is not None
    assert set(env) <= launcher._PROBE_ENV
    assert "PATH" in env
    assert not any("secret" in value for value in env.values())


def test_runtime_survives_a_missing_or_lying_props_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "_server_version", lambda: "version: 1.0.0")

    assert launcher.discover_runtime(
        "http://127.0.0.1:1/v1",
        client=_client({}),
    ) == {"llama_server_version": "version: 1.0.0"}
    assert launcher.discover_runtime(
        "http://127.0.0.1:1/v1",
        client=_PropsClient(b"x" * (launcher._PROPS_MAX_BYTES + 1)),
    ) == {"llama_server_version": "version: 1.0.0"}


# ─── Own-run reporting ──────────────────────────────────────────────────────


def test_a4_returns_the_cli_exit_code_even_when_printing_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launcher, "read_prompt", lambda value: "plaque")
    monkeypatch.setattr(launcher, "print_output", lambda mode, output: None)
    _fake_llama(monkeypatch, {})
    for code in (0, 1, 2):
        monkeypatch.setattr(launcher, "run_command", lambda *a, _c=code, **k: subprocess.CompletedProcess([], _c))
        assert launcher.main(["a4"]) == code


def _report(directory: Path, *, status: str = "accepted", attempt: str = "abc") -> Path:
    target = directory / "accepted" / attempt
    target.mkdir(parents=True)
    report = {
        "status": "ok",
        "publication": {"status": status, "attempt_id": attempt},
        "outputs": {"scene": str(target / "assembly_scene.json"), "glb": str(target / "assembly.glb")},
    }
    path = target / "assembly_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_a4_output_reads_only_this_runs_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "run-1"
    report = _report(output)
    # A stale file at the root must never be read or advertised.
    (output / "assembly_report.json").write_text(
        json.dumps({"status": "ok", "outputs": {"scene": "/old/assembly_scene.json"}}),
        encoding="utf-8",
    )
    assert launcher.print_a4_output(output) is None
    printed = capsys.readouterr().out
    assert "Публикация: accepted (попытка abc)" in printed
    assert f"Директория попытки: {report.parent}" in printed
    assert f"Run: {output.resolve()}" in printed
    assert f"Report: {report.resolve()}" in printed
    assert "/old/" not in printed


def test_a4_output_never_guesses_between_two_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "run-1"
    _report(output, attempt="one")
    (output / "diagnostics" / "two").mkdir(parents=True)
    (output / "diagnostics" / "two" / "assembly_report.json").write_text("{}", encoding="utf-8")
    assert launcher.print_a4_output(output) is None
    assert "несколько отчётов" in capsys.readouterr().err


def test_a4_output_reports_a_missing_or_corrupt_attempt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert launcher.print_a4_output(empty) is None
    assert "не найден" in capsys.readouterr().err
    broken = tmp_path / "broken"
    (broken / "accepted" / "x").mkdir(parents=True)
    (broken / "accepted" / "x" / "assembly_report.json").write_text("{", encoding="utf-8")
    assert launcher.print_a4_output(broken) is None
    assert "Не удалось прочитать отчёт" in capsys.readouterr().err


# ─── Make targets ──────────────────────────────────────────────────────────


def _make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *arguments: str) -> tuple[dict[str, str], Path]:
    """Run the real Makefile gate with a fake ``uv`` that only records its environment."""
    make = shutil.which("make")
    if make is None:
        pytest.skip("make is not installed")
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(ROOT / "Makefile", project / "Makefile")
    (project / "scripts").mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "env.json"
    shim = bin_dir / "uv"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        f"pathlib.Path({str(record)!r}).write_text(json.dumps(dict(os.environ)))\n"
        f"pathlib.Path({str(tmp_path / 'argv.json')!r}).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    marker = tmp_path / "injected"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    completed = subprocess.run(
        [make, "-C", str(project), *arguments],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert not marker.exists(), "a Make recipe pasted a variable into the shell"
    return json.loads(record.read_text(encoding="utf-8")), tmp_path / "argv.json"


def test_make_a4_forwards_literal_controls_without_shell_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hostile = f"req $(touch {tmp_path / 'injected'}) ; echo 'quoted'"
    env, _ = _make(
        tmp_path,
        monkeypatch,
        "a4",
        f"REQUIREMENTS={hostile}",
        "STRICT_ACCEPTANCE=1",
        "SEED=7",
        f"OUTPUT={tmp_path / 'runs'}",
    )
    assert env["T3D_REQUIREMENTS"] == hostile
    assert env["T3D_STRICT_ACCEPTANCE"] == "1"
    assert env["T3D_SEED"] == "7"
    assert env["T3D_OUTPUT"] == str(tmp_path / "runs")
    assert "REQUIREMENTS" not in env


def test_make_a4_env_is_readable_by_the_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hostile = "req $(id) ; echo 'quoted'"
    env, _ = _make(
        tmp_path,
        monkeypatch,
        "a4",
        f"REQUIREMENTS={hostile}",
        "STRICT_ACCEPTANCE=yes",
        "SEED=11",
        f"OUTPUT={tmp_path / 'runs'}",
    )
    for name in ("REQUIREMENTS", "STRICT_ACCEPTANCE", "SEED", "OUTPUT"):
        monkeypatch.delenv(name, raising=False)
    for name in ("T3D_REQUIREMENTS", "T3D_STRICT_ACCEPTANCE", "T3D_SEED", "T3D_OUTPUT"):
        monkeypatch.setenv(name, env[name])
    _, options = launcher.parse_launcher_args(["a4"])
    assert options.requirements == Path(hostile)
    assert options.strict is True
    assert options.seed == 11
    assert options.output == tmp_path / "runs"


def test_cli_flags_override_make_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("T3D_REQUIREMENTS", "env.json")
    monkeypatch.setenv("T3D_SEED", "3")
    _, options = launcher.parse_launcher_args(
        ["a4", "--requirements", "flag.json", "--seed", "4", "--output", str(tmp_path)],
    )
    assert options.requirements == Path("flag.json")
    assert options.seed == 4
    assert options.output == tmp_path


def test_make_a4_defaults_to_no_controls_and_leaks_none_to_other_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty, _ = _make(tmp_path, monkeypatch, "a4")
    for name in ("T3D_REQUIREMENTS", "T3D_STRICT_ACCEPTANCE", "T3D_SEED", "T3D_OUTPUT"):
        assert empty.get(name, "") == ""
    for name in ("REQUIREMENTS", "STRICT_ACCEPTANCE", "SEED", "OUTPUT"):
        assert name not in empty


def test_make_a4_traced_enables_content_by_default_and_allows_opt_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run_dir(name: str) -> Path:
        target = tmp_path / name
        target.mkdir()
        return target

    monkeypatch.delenv("SHAPEFORGE_TRACE_CONTENT", raising=False)
    env, argv_path = _make(run_dir("default"), monkeypatch, "a4-traced")
    argv = json.loads(argv_path.read_text(encoding="utf-8"))
    assert env["SHAPEFORGE_TRACE_CONTENT"] == "1"
    assert "--extra" in argv and "tracing" in argv
    assert "--env-file" in argv and "out/langfuse/client.env" in argv

    # Explicit opt-out via Make argument overrides the default.
    opt_out_arg, _ = _make(run_dir("opt_out_arg"), monkeypatch, "a4-traced", "SHAPEFORGE_TRACE_CONTENT=0")
    assert opt_out_arg["SHAPEFORGE_TRACE_CONTENT"] == "0"

    # Explicit opt-out via environment variable overrides the default.
    monkeypatch.setenv("SHAPEFORGE_TRACE_CONTENT", "0")
    opt_out_env, _ = _make(run_dir("opt_out_env"), monkeypatch, "a4-traced")
    assert opt_out_env["SHAPEFORGE_TRACE_CONTENT"] == "0"

    # Plain `make a4` stays untraced without Langfuse credentials or tracing extra.
    monkeypatch.delenv("SHAPEFORGE_TRACE_CONTENT", raising=False)
    plain_env, plain_argv_path = _make(run_dir("plain"), monkeypatch, "a4")
    plain_argv = json.loads(plain_argv_path.read_text(encoding="utf-8"))
    assert "SHAPEFORGE_TRACE_CONTENT" not in plain_env
    assert "tracing" not in plain_argv
    assert "out/langfuse/client.env" not in plain_argv


def test_assembly_launcher_sets_and_validates_think_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLAMA_ARG_THINK_BUDGET", raising=False)
    monkeypatch.delenv("THINK_BUDGET", raising=False)
    captures: dict[str, Any] = {}
    _fake_llama(monkeypatch, captures)
    _install_run(monkeypatch)
    monkeypatch.setattr(launcher, "read_prompt", lambda mode: "hammer")
    monkeypatch.setattr(launcher, "print_output", lambda mode, output: None)

    assert launcher.main(["a4", "--output", str(tmp_path / "default")]) == 0
    assert captures["server_env"]["LLAMA_ARG_THINK_BUDGET"] == "1024"

    monkeypatch.setenv("THINK_BUDGET", "512")
    assert launcher.main(["a4", "--output", str(tmp_path / "override")]) == 0
    assert captures["server_env"]["LLAMA_ARG_THINK_BUDGET"] == "512"

    monkeypatch.setenv("LLAMA_ARG_THINK_BUDGET", "2048")
    assert launcher.main(["a4", "--output", str(tmp_path / "explicit")]) == 0
    assert captures["server_env"]["LLAMA_ARG_THINK_BUDGET"] == "2048"

    # Non-assembly generative mode does not force an assembly think budget.
    monkeypatch.chdir(tmp_path)
    assert launcher.main(["generative"]) == 0
    assert "LLAMA_ARG_THINK_BUDGET" not in captures["server_env"]


@pytest.mark.parametrize("bad", ["abc", "-2", "15001"])
def test_invalid_think_budget_stops_before_prompt_and_model(
    monkeypatch: pytest.MonkeyPatch,
    bad: str,
) -> None:
    monkeypatch.setenv("LLAMA_ARG_THINK_BUDGET", bad)
    monkeypatch.setattr(launcher, "read_prompt", lambda mode: pytest.fail("prompt must not be read"))
    _no_model(monkeypatch)
    with pytest.raises(SystemExit, match="LLAMA_ARG_THINK_BUDGET"):
        launcher.main(["a4"])

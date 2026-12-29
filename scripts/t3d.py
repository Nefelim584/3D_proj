"""Run Text → 3D or the assembly stages with the local llm launcher."""

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import httpx

from shapeforge.assembly_brief import build_design_brief, read_project
from shapeforge.assembly_inputs import read_requirements
from shapeforge.assembly_limits import MAX_PROMPT_BYTES
from shapeforge.assembly_quality import bind_roles
from shapeforge.llm_clients import (
    LOCAL_LLAMA_CONTEXT_TOKENS,
    LOCAL_LLAMA_REPLY_TOKENS,
    LOCAL_LLAMA_THINK_BUDGET_TOKENS,
)
from shapeforge.wire_json import decode_json_object, read_json_object

ASSEMBLY_COMMANDS = {
    "a1": "assembly-plan",
    "a2": "assembly-geometry",
    "a3": "assembly-materials",
    "a4": "assembly-compose",
}
USAGE = (
    "Использование: scripts/t3d.py [generative|a1|a2|a3] "
    "или scripts/t3d.py a4 [--brief JSON] [--requirements JSON] [--strict-acceptance] "
    "[--seed N] [--record-replay] [--output DIR]"
)
RUNTIME_ENV = "SHAPEFORGE_ASSEMBLY_RUNTIME"
_RUNTIME_MAX_BYTES = 4096
_PROPS_MAX_BYTES = 65_536
_REPORT_MAX_BYTES = 16 * 1024 * 1024
_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_VERSION_TIMEOUT_SECONDS = 5
_PROPS_TIMEOUT_SECONDS = 5.0
_MODEL_SUFFIX = ".gguf"
_MODEL_PATH_MAX_BYTES = 4096
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SEED_MAX = 2**31 - 1
# The version probe runs a local binary; it needs its own directory on PATH and
# nothing that could identify a user or a provider account.
_PROBE_ENV = frozenset({"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"})


def wait_for_model(
    server: subprocess.Popen[bytes],
    base_url: str,
    log: Path,
    *,
    api_key: str | None = None,
) -> str:
    deadline = time.monotonic() + 90
    headers = {"Accept-Encoding": "identity"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    with httpx.Client(timeout=1, trust_env=False, headers=headers) as client:
        while time.monotonic() < deadline:
            if (code := server.poll()) is not None:
                raise SystemExit(f"llm завершился с кодом {code}. Лог: {log}")
            try:
                with client.stream("GET", f"{base_url}/models") as response:
                    if response.status_code >= 400:
                        raise ValueError(f"model list failed with HTTP {response.status_code}")
                    body = bytearray()
                    for chunk in response.iter_raw():
                        if time.monotonic() >= deadline:
                            raise SystemExit(f"llm не готов за 90 с. Лог: {log}")
                        if len(body) + len(chunk) > 65_536:
                            raise ValueError("model list exceeds its byte budget")
                        body.extend(chunk)
                    models = decode_json_object(bytes(body), max_bytes=65_536).get("data")
                    if isinstance(models, list) and models and isinstance(models[0], dict):
                        model = models[0].get("id")
                        if isinstance(model, str) and model and server.poll() is None:
                            return model
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(0.25)
    raise SystemExit(f"llm не готов за 90 с. Лог: {log}")


def on_terminate(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def _file_sha256(path: Path) -> str | None:
    """Hash one regular file; never block on a FIFO or read a device node."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return None
            while chunk := stream.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _model_file(raw: object) -> Path | None:
    """Resolve a served ``.gguf`` path; never open a device, FIFO or symlink route.

    ``/props`` echoes the path the server was started with. Canonicalizing it
    first means a symlink to a regular model file still hashes the real bytes,
    while a device node or a symlink loop is rejected before any read.
    """
    if not isinstance(raw, str) or not raw or "\x00" in raw or len(raw) > _MODEL_PATH_MAX_BYTES:
        return None
    path = Path(raw)
    if not path.is_absolute() or path.suffix.lower() != _MODEL_SUFFIX:
        return None
    try:
        resolved = path.resolve(strict=True)
        if not stat.S_ISREG(resolved.stat().st_mode):
            return None
    except (OSError, RuntimeError):
        return None
    return resolved


def _server_version() -> str | None:
    """Read ``llama-server --version`` without loading a model."""
    binary = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
    if not binary:
        return None
    env = {key: value for key, value in os.environ.items() if key in _PROBE_ENV}
    try:
        completed = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            timeout=_VERSION_TIMEOUT_SECONDS,
            stdin=subprocess.DEVNULL,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for stream in (completed.stdout, completed.stderr):
        for raw in stream.splitlines()[:4]:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                return line[:200]
    return None


def discover_runtime(
    base_url: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, str]:
    """Read the served model identity from llama.cpp's bounded ``/props`` reply.

    Only the model digest, the server build string and, when the digest cannot
    be computed, the model path are kept. The Authorization header and every
    other server field stay out of the returned mapping.
    """
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    runtime: dict[str, str] = {}
    owned = client is None
    if client is None:
        headers = {"Accept-Encoding": "identity"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        client = httpx.Client(timeout=5, trust_env=False, headers=headers)
    deadline = time.monotonic() + _PROPS_TIMEOUT_SECONDS
    try:
        with client.stream("GET", f"{root}/props") as response:
            if response.status_code >= 400:
                raise ValueError(f"props request failed with HTTP {response.status_code}")
            body = bytearray()
            for chunk in response.iter_raw():
                if time.monotonic() >= deadline:
                    raise ValueError("server properties exceeded their deadline")
                if len(body) + len(chunk) > _PROPS_MAX_BYTES:
                    raise ValueError("server properties exceed their byte budget")
                body.extend(chunk)
        props = decode_json_object(bytes(body), max_bytes=_PROPS_MAX_BYTES)
    except (httpx.HTTPError, ValueError):
        props = {}
    finally:
        if owned:
            client.close()
    model_path = _model_file(props.get("model_path"))
    digest = _file_sha256(model_path) if model_path is not None else None
    if digest is not None:
        runtime["model_sha256"] = digest
    raw_version = props.get("build_info")
    version = raw_version.strip()[:200] if isinstance(raw_version, str) and raw_version.strip() else None
    version = version or _server_version()
    if version is not None:
        runtime["llama_server_version"] = version
    if model_path is not None and digest is None:
        runtime["model_path"] = str(model_path)
    return runtime


def runtime_payload(runtime: dict[str, str] | None) -> str | None:
    """Serialize the whitelisted runtime fields into one bounded environment value."""
    if not runtime:
        return None
    version = runtime.get("llama_server_version")
    model_path = runtime.get("model_path")
    cleaned: dict[str, str] = {}
    for key in ("model_sha256", "projector_sha256"):
        digest = runtime.get(key)
        if isinstance(digest, str) and _DIGEST.fullmatch(digest):
            cleaned[key] = digest
    if isinstance(version, str) and version.strip():
        cleaned["llama_server_version"] = version.strip()[:200]
    if isinstance(model_path, str) and model_path and "\x00" not in model_path:
        cleaned["model_path"] = model_path[:4096]
    while cleaned:
        payload = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(payload.encode("utf-8")) <= _RUNTIME_MAX_BYTES:
            return payload
        # Drop the least essential field first; the digest is what must survive.
        cleaned.pop("model_path" if "model_path" in cleaned else "llama_server_version", None)
    return None


def run_command(
    mode: str,
    prompt: str,
    output: Path,
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    requirements: Path | None = None,
    brief: Path | None = None,
    quality: str | None = None,
    strict: bool = False,
    seed: int | None = None,
    record_replay: bool = False,
    stop_after: str | None = None,
    resume: Path | None = None,
    max_seconds: float | None = None,
    max_triangles: int | None = None,
    max_map_size: int | None = None,
    dry_run: bool = False,
    targets: list[str] | None = None,
    edit_scope: str | None = None,
    set_values: list[str] | None = None,
    runtime: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    if mode in ASSEMBLY_COMMANDS:
        command = [
            sys.executable,
            "-m",
            "shapeforge.cli",
            ASSEMBLY_COMMANDS[mode],
            "--provider",
            "llamacpp",
            "--base-url",
            base_url,
            "--model",
            model,
            "--output",
            str(output),
        ]
        if mode == "a4":
            if brief is not None:
                command += ["--brief", str(brief)]
            if requirements is not None:
                command += ["--requirements", str(requirements)]
            if strict:
                command.append("--strict-acceptance")
            if seed is not None:
                command += ["--seed", str(seed)]
            if record_replay:
                command.append("--record-replay")
            if quality is not None:
                command += ["--quality", quality]
            if stop_after is not None:
                command += ["--stop-after", stop_after]
            if resume is not None:
                command += ["--resume", str(resume)]
            if max_seconds is not None:
                command += ["--max-seconds", str(max_seconds)]
            if max_triangles is not None:
                command += ["--max-triangles", str(max_triangles)]
            if max_map_size is not None:
                command += ["--max-map-size", str(max_map_size)]
            if dry_run:
                command.append("--dry-run")
            for target_id in targets or ():
                command += ["--target", target_id]
            if edit_scope is not None:
                command += ["--edit-scope", edit_scope]
            for assign in set_values or ():
                command += ["--set", assign]
        if mode == "a4" and os.environ.get("ASSEMBLY_VISUAL_REVIEW") == "1":
            command.append("--visual-review")
    else:
        headboard = os.environ.get("HEADBOARD")
        detail_args = ["--headboard", headboard] if headboard else []
        command = [
            sys.executable,
            "-m",
            "shapeforge.cli",
            "generative",
            "--provider",
            "llamacpp",
            "--base-url",
            base_url,
            "--model",
            model,
            "--output",
            str(output),
            *detail_args,
        ]
    env = None
    if api_key is not None or (mode == "a4" and runtime):
        env = dict(os.environ)
        if api_key is not None:
            env["SHAPEFORGE_LLAMA_API_KEY"] = api_key
        if mode == "a4" and (payload := runtime_payload(runtime)):
            env[RUNTIME_ENV] = payload
    return subprocess.run([*command, "--", prompt], env=env)


def run_report(output: Path) -> Path | None:
    """Return the single report of this launcher run, or None when there is none."""
    reports = sorted(
        path for bucket in ("accepted", "diagnostics") for path in (output / bucket).glob("*/assembly_report.json")
    )
    if len(reports) > 1:
        print(f"Найдено несколько отчётов попытки: {', '.join(map(str, reports))}", file=sys.stderr)
        return None
    return reports[0] if reports else None


def print_a4_output(output: Path) -> None:
    """Print only this run's publication report; never a previous root-level file."""
    report_path = run_report(output)
    if report_path is None:
        print(f"Отчёт своей попытки не найден: {output}", file=sys.stderr)
        return
    try:
        report = read_json_object(report_path, max_bytes=_REPORT_MAX_BYTES)
    except (OSError, ValueError) as exc:
        print(f"Не удалось прочитать отчёт {report_path}: {exc}", file=sys.stderr)
        return
    publication = report.get("publication") or {}
    print(f"Публикация: {publication.get('status', 'unknown')} (попытка {publication.get('attempt_id', '?')})")
    print(f"Директория попытки: {report_path.parent}")
    print(f"Run: {output.resolve()}")
    print(f"Report: {report_path.resolve()}")
    outputs = report.get("outputs") or {}
    for label, key in (
        ("Геометрия", "geometry"),
        ("Материалы", "materials"),
        ("Сцена", "scene"),
        ("Превью", "render"),
        ("Blender", "blend"),
        ("GLB", "glb"),
        ("Отчёт HTML", "user_report"),
    ):
        if path := outputs.get(key):
            print(f"{label}: {Path(path).resolve()}")
    if report.get("status") != "ok":
        print(f"Ошибка: {report.get('error')}", file=sys.stderr)


def print_output(mode: str, output: Path) -> None:
    if mode == "a4":
        print_a4_output(output)
        return
    if mode in ASSEMBLY_COMMANDS:
        report_path = output / "assembly_report.json"
        if not report_path.is_file():
            print(f"Директория плана: {output}")
            return
        report = json.loads(report_path.read_text(encoding="utf-8"))
        outputs = report.get("outputs") or {}
        plan_path = outputs.get("plan")
        print(f"Директория плана: {Path(plan_path).resolve().parent if plan_path else output}")
        if mode != "a1":
            for label, key in (
                ("Геометрия", "geometry"),
                ("Материалы", "materials"),
                ("Сцена", "scene"),
                ("Превью", "render"),
                ("Blender", "blend"),
                ("GLB", "glb"),
            ):
                if path := outputs.get(key):
                    print(f"{label}: {Path(path).resolve()}")
                elif key == "blend" and mode == "a2":
                    print("Blender: не экспортирован")
        if report.get("status") != "ok":
            print(f"Ошибка: {report.get('error')}", file=sys.stderr)
        return
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    print(f"Директория рендера: {Path(report['outputs']['render']).resolve().parent}")


def _think_budget(raw: str | None) -> str:
    if raw is None or not raw.strip():
        return str(LOCAL_LLAMA_THINK_BUDGET_TOKENS)
    try:
        value = int(raw.strip())
    except ValueError:
        raise SystemExit(
            f"LLAMA_ARG_THINK_BUDGET должен быть целым числом (-1 или 0..{LOCAL_LLAMA_REPLY_TOKENS})."
        ) from None
    if value < -1 or value > LOCAL_LLAMA_REPLY_TOKENS:
        raise SystemExit(
            f"LLAMA_ARG_THINK_BUDGET вне диапазона (-1 или 0..{LOCAL_LLAMA_REPLY_TOKENS}): {value}."
        )
    return str(value)


def seed_value(value: str) -> int:
    try:
        seed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("seed must be an integer") from None
    if not 0 <= seed <= _SEED_MAX:
        raise argparse.ArgumentTypeError("seed must be between 0 and 2147483647")
    return seed


def _flag(raw: str, name: str) -> bool:
    value = raw.strip().lower()
    if value in {"", "0", "false", "no", "off"}:
        return False
    if value in {"1", "true", "yes", "on"}:
        return True
    raise SystemExit(f"{name} должен быть 1 или 0, получено: {value!r}")


def _env(*names: str) -> str:
    for name in names:
        if value := os.environ.get(name, ""):
            return value
    return ""


def env_controls() -> argparse.Namespace:
    """Makefile/environment defaults; only A4 consumes them.

    ``T3D_*`` names come from the Makefile, which exports the raw command-line
    values verbatim; the bare names serve direct invocation. Make expands the
    bare names before exporting them, so they cannot carry a literal ``$(...)``.
    """
    options = argparse.Namespace(
        brief=None,
        requirements=None,
        strict=False,
        seed=None,
        output=None,
        quality="preview",
        stop_after=None,
        resume=None,
        max_seconds=None,
        max_triangles=None,
        max_map_size=None,
        dry_run=False,
        targets=[],
        edit_scope=None,
        set_values=[],
    )
    if raw := _env("T3D_BRIEF", "BRIEF"):
        options.brief = Path(raw)
    if raw := _env("T3D_QUALITY", "QUALITY").strip():
        options.quality = raw
    if raw := _env("T3D_REQUIREMENTS", "REQUIREMENTS"):
        options.requirements = Path(raw)
    options.strict = _flag(_env("T3D_STRICT_ACCEPTANCE", "STRICT_ACCEPTANCE"), "STRICT_ACCEPTANCE")
    if raw := _env("T3D_SEED", "SEED").strip():
        try:
            options.seed = seed_value(raw)
        except argparse.ArgumentTypeError as exc:
            raise SystemExit(f"SEED: {exc}") from None
    if raw := os.environ.get("T3D_OUTPUT", "").strip():
        options.output = Path(raw)
    if raw := _env("T3D_STOP_AFTER", "STOP_AFTER").strip():
        if raw not in ("blockout", "primary", "secondary", "micro"):
            raise SystemExit(f"STOP_AFTER должен быть blockout|primary|secondary|micro, получено: {raw!r}")
        options.stop_after = raw
    if raw := _env("T3D_RESUME", "RESUME"):
        options.resume = Path(raw)
    if raw := _env("T3D_MAX_SECONDS", "MAX_SECONDS").strip():
        try:
            options.max_seconds = float(raw)
        except ValueError:
            raise SystemExit(f"MAX_SECONDS должен быть числом: {raw!r}") from None
    if raw := _env("T3D_MAX_TRIANGLES", "MAX_TRIANGLES").strip():
        try:
            options.max_triangles = int(raw)
        except ValueError:
            raise SystemExit(f"MAX_TRIANGLES должен быть целым числом: {raw!r}") from None
    if raw := _env("T3D_MAX_MAP_SIZE", "MAX_MAP_SIZE").strip():
        try:
            options.max_map_size = int(raw)
        except ValueError:
            raise SystemExit(f"MAX_MAP_SIZE должен быть целым числом: {raw!r}") from None
    options.dry_run = _flag(_env("T3D_DRY_RUN", "DRY_RUN"), "DRY_RUN")
    if raw := _env("T3D_TARGET", "TARGET").strip():
        options.targets = [item.strip() for item in raw.split(",") if item.strip()]
    if raw := _env("T3D_EDIT_SCOPE", "EDIT_SCOPE").strip():
        if raw not in ("all-copies", "this-instance", "preserve-shape", "material-only"):
            raise SystemExit(f"EDIT_SCOPE: неподдерживаемое значение {raw!r}")
        options.edit_scope = raw
    if raw := _env("T3D_SET", "SET").strip():
        options.set_values = [item.strip() for item in raw.split(";") if item.strip()]
    return options


def parse_launcher_args(argv: list[str]) -> tuple[str, argparse.Namespace]:
    mode = argv[0] if argv else "generative"
    if mode != "generative" and mode not in ASSEMBLY_COMMANDS:
        raise SystemExit(USAGE)
    rest = argv[1:]
    if mode != "a4":
        if rest:
            raise SystemExit(f"Параметры поддерживаются только для a4. {USAGE}")
        return mode, argparse.Namespace(
            requirements=None, strict=False, seed=None, output=None, record_replay=False, quality="preview",
        )
    parser = argparse.ArgumentParser(
        prog="scripts/t3d.py a4",
        description="Compose an assembly with strict acceptance controls.",
        allow_abbrev=False,
    )
    parser.add_argument("--brief", type=Path, metavar="JSON", help="User design inputs shared with the planner")
    parser.add_argument("--requirements", metavar="JSON", help="Independently authored requirements file")
    parser.add_argument(
        "--strict-acceptance",
        action="store_true",
        dest="strict",
        help="Exit nonzero unless a valid requirements file, export and checks pass",
    )
    parser.add_argument("--quality", choices=("preview", "standard", "high"), default=None,
                        help="Enforced tessellation and baking caps")
    parser.add_argument(
        "--stop-after", choices=("blockout", "primary", "secondary", "micro"), default=None,
        help="Stop cleanly after the chosen pass (exit code 4)",
    )
    parser.add_argument(
        "--resume", type=Path, metavar="PATH", help="Resume from attempt dir, report, scene, or checkpoint",
    )
    parser.add_argument("--max-seconds", type=float, default=None, help="Wall-clock budget in seconds")
    parser.add_argument("--max-triangles", type=int, default=None, help="Maximum triangle cap")
    parser.add_argument("--max-map-size", type=int, default=None, help="Maximum texture map side in pixels")
    parser.add_argument("--dry-run", action="store_true", help="Preflight upcoming nodes, cache hits & cost range")
    parser.add_argument(
        "--target", dest="targets", action="append", metavar="ID", help="Target stable part/instance ID",
    )
    parser.add_argument(
        "--edit-scope", choices=("all-copies", "this-instance", "preserve-shape", "material-only"), default=None,
        help="Edit scope for targeted changes",
    )
    parser.add_argument("--set", dest="set_values", action="append", metavar="KEY=VAL", help="Targeted parameter edit")
    parser.add_argument("--seed", type=seed_value, help="llama.cpp decoding seed (default: CLI default)")
    parser.add_argument(
        "--record-replay", action="store_true", help="Save model replies inside the private attempt for offline replay"
    )
    parser.add_argument("--output", metavar="DIR", help="Parent for this run's exclusive run-* directory")
    options = parser.parse_args(rest)
    defaults = env_controls()
    options.brief = options.brief or defaults.brief
    options.quality = options.quality or defaults.quality
    options.requirements = Path(options.requirements) if options.requirements is not None else defaults.requirements
    options.strict = options.strict or defaults.strict
    options.seed = defaults.seed if options.seed is None else options.seed
    options.output = Path(options.output) if options.output is not None else defaults.output
    options.stop_after = options.stop_after or defaults.stop_after
    options.resume = options.resume or defaults.resume
    options.max_seconds = options.max_seconds if options.max_seconds is not None else defaults.max_seconds
    options.max_triangles = options.max_triangles if options.max_triangles is not None else defaults.max_triangles
    options.max_map_size = options.max_map_size if options.max_map_size is not None else defaults.max_map_size
    options.dry_run = bool(options.dry_run or defaults.dry_run)
    options.targets = list(options.targets or defaults.targets)
    options.edit_scope = options.edit_scope or defaults.edit_scope
    options.set_values = list(options.set_values or defaults.set_values)
    return mode, options


def _snapshot(data: dict[str, Any], output: Path, name: str) -> Path:
    """Freeze the validated file so later edits to the original cannot reach the CLI."""
    directory = output / "launcher"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return path


def read_prompt(mode: str) -> str:
    if mode in ASSEMBLY_COMMANDS:
        print("Промпт: ", end="", flush=True)
        line = sys.stdin.buffer.readline(MAX_PROMPT_BYTES + 2).removesuffix(b"\n")
        if len(line) > MAX_PROMPT_BYTES:
            raise SystemExit(f"prompt exceeds {MAX_PROMPT_BYTES} bytes")
        try:
            return line.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise SystemExit("prompt must be UTF-8") from None
    try:
        return input("Промпт: ").strip()
    except EOFError:
        return ""


def _run_root(parent: Path | None) -> Path:
    base = (parent if parent is not None else Path("out/t3d")).resolve()
    try:
        base.mkdir(parents=True, exist_ok=True)
        if not base.is_dir():
            raise SystemExit(f"Каталог запуска не является каталогом: {base}")
        return Path(mkdtemp(prefix="run-", dir=base))
    except OSError as exc:
        raise SystemExit(f"Не удалось создать каталог запуска {base}: {exc}") from None


def main(argv: list[str] | None = None) -> int:
    try:
        signal.signal(signal.SIGTERM, on_terminate)
    except ValueError:
        pass
    mode, options = parse_launcher_args(sys.argv[1:] if argv is None else argv)
    think_budget = (
        _think_budget(os.environ.get("LLAMA_ARG_THINK_BUDGET") or os.environ.get("THINK_BUDGET"))
        if mode in ASSEMBLY_COMMANDS
        else None
    )
    requirements = None
    project = None
    if mode == "a4":
        try:
            requirements = read_requirements(options.requirements, strict=options.strict)
            if options.brief:
                project = read_project(options.brief)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Требования не приняты: {exc}") from None
    prompt = read_prompt(mode)
    if not prompt:
        raise SystemExit("Промпт не введён.")
    if mode == "a4":
        try:
            brief = build_design_brief(prompt, project)
            if requirements:
                bind_roles(requirements, brief.project.role_map)
        except ValueError as exc:
            raise SystemExit(f"Противоречие или ошибка в параметрах проекта: {exc}") from None
    output = _run_root(options.output if mode == "a4" else None)
    snapshot = _snapshot(requirements.model_dump(mode="json"), output, "requirements.json") if requirements else None
    brief_snapshot = _snapshot(project, output, "brief.json") if project is not None else None
    log = output / "llm.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}/v1"
    print("Запускаю локальную модель…", flush=True)
    slots = output / "slots"
    slots.mkdir()
    # One slot owns the whole window; the save path also enables slot erasure.
    # The model process needs launcher settings, not tracing or provider credentials.
    launcher_env = {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "LLAMA_SERVER",
        "LLAMA_CLI",
        "THREADS",
        "THREADS_BATCH",
        "NGL",
        "QWEN35_4B_UC_PATH",
    }
    if mode == "a4" and os.environ.get("ASSEMBLY_VISUAL_REVIEW") == "1":
        launcher_env.add("LLAMA_ARG_MMPROJ")
    env = {key: value for key, value in os.environ.items() if key in launcher_env}
    env.update(LLAMA_ARG_N_PARALLEL="1", LLAMA_ARG_SLOT_SAVE_PATH=str(slots))
    api_key = None
    if mode in ASSEMBLY_COMMANDS:
        api_key = secrets.token_urlsafe(32)
        env["LLAMA_API_KEY"] = api_key
        env["LLAMA_ARG_CACHE_RAM"] = "0"
        assert think_budget is not None
        env["LLAMA_ARG_THINK_BUDGET"] = think_budget
    with log.open("wb") as stream:
        try:
            server = subprocess.Popen(
                ["llm", "-s", "-Q4u", "-c", str(LOCAL_LLAMA_CONTEXT_TOKENS), "-p", str(port)],
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
        except FileNotFoundError:
            raise SystemExit("Скрипт llm не найден в PATH.") from None
    try:
        model = wait_for_model(server, base_url, log, api_key=api_key)
        runtime = discover_runtime(base_url, api_key=api_key) if mode == "a4" else None
        if runtime is not None and (projector := env.get("LLAMA_ARG_MMPROJ")):
            path = _model_file(str(Path(projector).absolute()))
            if path is not None and (digest := _file_sha256(path)):
                runtime["projector_sha256"] = digest
        result = run_command(
            mode,
            prompt,
            output,
            base_url,
            model,
            api_key=api_key,
            requirements=snapshot,
            brief=brief_snapshot,
            strict=options.strict,
            seed=options.seed,
            record_replay=options.record_replay,
            quality=options.quality,
            stop_after=getattr(options, "stop_after", None),
            resume=getattr(options, "resume", None),
            max_seconds=getattr(options, "max_seconds", None),
            max_triangles=getattr(options, "max_triangles", None),
            max_map_size=getattr(options, "max_map_size", None),
            dry_run=bool(getattr(options, "dry_run", False)),
            targets=getattr(options, "targets", None),
            edit_scope=getattr(options, "edit_scope", None),
            set_values=getattr(options, "set_values", None),
            runtime=runtime,
        )
        if mode == "a4":
            print_output(mode, output)
            return result.returncode
        if result.returncode:
            return result.returncode
        print_output(mode, output)
        return 0
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None

"""Run Text → 3D or the assembly stages with the local llm launcher."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import URLError
from urllib.request import urlopen

ASSEMBLY_COMMANDS = {"a1": "assembly-plan", "a2": "assembly-geometry", "a3": "assembly-materials",
                     "a4": "assembly-compose"}


def wait_for_model(server: subprocess.Popen[bytes], base_url: str, log: Path) -> str:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if (code := server.poll()) is not None:
            raise SystemExit(f"llm завершился с кодом {code}. Лог: {log}")
        try:
            with urlopen(f"{base_url}/models", timeout=1) as response:
                models = json.load(response)["data"]
                if models and server.poll() is None:
                    return str(models[0]["id"])
        except (URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise SystemExit(f"llm не готов за 90 с. Лог: {log}")


def on_terminate(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def run_command(
    mode: str, prompt: str, output: Path, base_url: str, model: str,
) -> subprocess.CompletedProcess[bytes]:
    if mode in ASSEMBLY_COMMANDS:
        command = [
            sys.executable, "-m", "shapeforge.cli",
            ASSEMBLY_COMMANDS[mode],
            "--provider", "llamacpp", "--base-url", base_url, "--model", model,
            "--output", str(output),
        ]
        if mode == "a4" and os.environ.get("ASSEMBLY_VISUAL_REVIEW") == "1":
            command.append("--visual-review")
    else:
        headboard = os.environ.get("HEADBOARD")
        detail_args = ["--headboard", headboard] if headboard else []
        command = [
            sys.executable, "-m", "shapeforge.cli", "generative",
            "--provider", "llamacpp", "--base-url", base_url, "--model", model,
            "--output", str(output), *detail_args,
        ]
    return subprocess.run([*command, "--", prompt])


def print_output(mode: str, output: Path) -> None:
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
            for label, key in (("Геометрия", "geometry"), ("Материалы", "materials"),
                               ("Сцена", "scene"), ("Превью", "render"),
                               ("Blender", "blend"), ("GLB", "glb")):
                if path := outputs.get(key):
                    print(f"{label}: {Path(path).resolve()}")
                elif key == "blend" and mode == "a2":
                    print("Blender: не экспортирован")
        if report.get("status") != "ok":
            print(f"Ошибка: {report.get('error')}", file=sys.stderr)
        return
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    print(f"Директория рендера: {Path(report['outputs']['render']).resolve().parent}")


def main() -> int:
    signal.signal(signal.SIGTERM, on_terminate)
    mode = sys.argv[1] if len(sys.argv) > 1 else "generative"
    if mode != "generative" and mode not in ASSEMBLY_COMMANDS:
        raise SystemExit("Использование: scripts/t3d.py [generative|a1|a2|a3|a4]")
    root = Path("out/t3d").resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=root))
    log = output / "llm.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}/v1"
    print("Запускаю локальную модель…", flush=True)
    with log.open("wb") as stream:
        try:
            server = subprocess.Popen(
                ["llm", "-s", "-Q4u", "-c", "8192", "-p", str(port)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            )
        except FileNotFoundError:
            raise SystemExit("Скрипт llm не найден в PATH.") from None
    try:
        model = wait_for_model(server, base_url, log)
        try:
            prompt = input("Промпт: ").strip()
        except EOFError:
            prompt = ""
        if not prompt:
            raise SystemExit("Промпт не введён.")
        result = run_command(mode, prompt, output, base_url, model)
        if mode in ASSEMBLY_COMMANDS:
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

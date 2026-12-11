"""Compare stock, direct mesh and profile headboards with a fixed scene and local Qwen."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image, ImageDraw

from benchmarks.headboard_metrics import compare_exports, score_silhouette
from benchmarks.run_generative_text import REPO_ROOT, blender_version, run_bounded
from scripts.t3d import wait_for_model
from shapeforge.cli import find_blender
from shapeforge.generative import GenerativeError, _ModelRefusal, detail_headboards, fit_camera
from shapeforge.llm_clients import LLMClient, LLMError, OpenAICompatibleClient
from shapeforge.tracing import observation, trace_pipeline

_HERE = Path(__file__).resolve().parent
_MODES = ("stock", "mesh", "profile")
_WIDTH, _DEPTH, _HEIGHT, _FRAME, _THICKNESS = 1.6, 2.1, 1.1, 0.3, 0.06
_BED = {"width": _WIDTH, "depth": _DEPTH, "height": _HEIGHT, "frame_height": _FRAME, "material": "oak_oiled_v1"}
_LAUNCHER = ["llm", "-s", "-Q4u", "-c", "8192"]
_COMPLETION = {"temperature": 0.0, "seed": 42, "max_tokens": 1200, "chat_template_kwargs": {"enable_thinking": False}}
_LOCATION, _ROTATION = fit_camera(((-0.8, -1.05, 0), (0.8, 1.05, 1.1)), direction=(0.45, -1, 0.53), aspect=4 / 3)
_SETTINGS = {
    "engine": "CYCLES", "resolution_x": 640, "resolution_y": 480, "samples": 8, "denoise": True,
    "ground": False,
    "camera": {"location": list(_LOCATION), "rotation": list(_ROTATION), "focal_length": 50},
    "lighting": {"rig": "THREE_POINT", "params": {"key_energy": 5, "fill_energy": 2, "rim_energy": 3}},
}


def _save(path: Path, data: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _local_model(root: Path) -> Iterator[tuple[str, str]]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    log = root / "llm.log"
    with log.open("ab") as stream:
        server = subprocess.Popen([*_LAUNCHER, "-p", str(port)], stdin=subprocess.DEVNULL,
                                  stdout=stream, stderr=subprocess.STDOUT)
        try:
            yield url, wait_for_model(server, url, log)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


class _MeteredClient(LLMClient):
    def __init__(self, client: LLMClient, model: str) -> None:
        self.client = client
        self.model = model
        self.calls: list[dict[str, Any]] = []

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        call: dict[str, Any] = {}
        self.calls.append(call)
        start = time.perf_counter()
        try:
            response = await self.client.chat_with_functions(messages, functions, function_call)
        finally:
            call["seconds"] = time.perf_counter() - start
        usage = response.get("usage") or {}
        call.update({key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")})
        call["finish_reason"] = response["choices"][0].get("finish_reason")
        return response


def _spec(plan: dict[str, Any]) -> dict[str, Any]:
    stored_plan = {key: value for key, value in plan.items() if key != "constraints"}
    return {"schema_version": 1, "plan": stored_plan, "layout_rules": {"seed": 42}, "render_settings": _SETTINGS}


async def _design(root: Path, cases: list[dict[str, Any]], url: str, model: str) -> list[dict[str, Any]]:
    client = OpenAICompatibleClient(base_url=url, model=model, completion_options=_COMPLETION)
    rows = []
    try:
        for case in cases:
            for mode in _MODES:
                tag = f"{case['id']}-{mode}"
                checkpoint = root / f"{tag}.result.json"
                if checkpoint.is_file():
                    saved = _load(checkpoint)
                    if saved["status"] == "rejected" or (
                        saved["status"] == "designed" and Path(saved["spec"]).is_file()
                    ):
                        rows.append(saved)
                        print(f"{tag}: {saved['status']} (checkpoint)", flush=True)
                        continue
                plan = {"prompt": case["prompt"], "environment": "room", "nodes": [{
                    "id": "bed", "family": "bed", "params": dict(_BED),
                    "placement": {"mode": "explicit", "position": [0, 0, 0]},
                }]}
                meter = _MeteredClient(client, model)
                geometry: dict[str, Any] = {}
                row: dict[str, Any] = {"id": tag, "case": case["id"], "mode": mode, "status": "designed",
                                       "geometry": geometry, "calls": meter.calls, "trace_id": None}
                if mode != "stock":
                    with trace_pipeline(case["prompt"]) as span:
                        if span is not None:
                            row["trace_id"] = span.trace_id
                        with observation("Geometry Detail", {"mode": mode, "plan": plan}) as stage:
                            try:
                                plan = (await detail_headboards(plan, meter, geometry, mode=mode)).to_dict()
                            except _ModelRefusal as exc:
                                row.update(status="rejected", error=str(exc), refusal="model")
                            except (GenerativeError, LLMError) as exc:
                                if geometry.get("validation_errors") and isinstance(exc, GenerativeError):
                                    row.update(status="rejected", error=str(exc), refusal="validation")
                                else:
                                    row.update(status="error", error=str(exc))
                            if stage is not None:
                                stage.update(output={**row, "plan": plan} if row["status"] == "designed" else row)
                                if row["status"] != "designed":
                                    stage.update(level="ERROR", status_message=row["error"])
                if row["status"] == "designed":
                    spec = root / f"{tag}.json"
                    _save(spec, _spec(plan))
                    row["spec"] = str(spec)
                _save(checkpoint, row)
                rows.append(row)
                print(f"{tag}: {row['status']} ({len(meter.calls)} LLM calls)", flush=True)
    finally:
        await client.aclose()
    return rows


def _render(blender: Path, src: str, out: Path) -> dict[str, Any]:
    proc = run_bounded([sys.executable, "-m", "shapeforge.cli", "rebuild", src, "-o", str(out),
                        "--blender", str(blender)], cwd=REPO_ROOT, timeout=90)
    log = out.with_suffix(".log")
    log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"render failed: {log}")
    report = _load(out / "generative_report.json")
    if report["planning"]["attempts"] or report["materials"]["attempts"]:
        raise RuntimeError(f"rebuild called the LLM: {log}")
    return report["outputs"]


def _check_exports(root: Path, rows: list[dict[str, Any]], blender: Path) -> None:
    manifest: dict[str, Any] = {}
    stock = None
    for row in rows:
        if row["status"] != "designed":
            continue
        try:
            tag = "stock" if row["mode"] == "stock" else row["id"]
            # The stock geometry and render settings are identical for all prompts.
            if row["mode"] == "stock" and stock is not None:
                row["artifacts"], row["replay"] = stock
            else:
                start = time.perf_counter()
                first = _render(blender, row["spec"], root / tag)
                row["render_seconds"] = time.perf_counter() - start
                replay = _render(blender, first["spec"], root / f"{tag}-replay")
                row["artifacts"], row["replay"] = first, replay
                if row["mode"] == "stock":
                    stock = first, replay
            row["status"] = "rendered"
            for key, files in ((tag, row["artifacts"]), (tag + "-replay", row["replay"])):
                manifest[key] = {ext: files[ext] for ext in ("blend", "glb")}
        except RuntimeError as exc:
            row.update(status="error", error=str(exc))
    if not manifest:
        return
    manifest_path, measurements = root / "exports.json", root / "measurements.json"
    _save(manifest_path, manifest)
    proc = run_bounded([str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(_HERE / "inspect_headboards.py"), "--", str(manifest_path), str(measurements)],
                       cwd=REPO_ROOT, timeout=90)
    log = root / "inspect.log"
    log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"export inspection failed: {log}")
    data = _load(measurements)
    for row in rows:
        if row["status"] != "rendered":
            continue
        tag = "stock" if row["mode"] == "stock" else row["id"]
        row["exports"] = data[tag]
        row["checks"] = compare_exports(data[tag], data[tag + "-replay"])
        expected = (_WIDTH, _THICKNESS, _HEIGHT - _FRAME)
        row["checks"]["fixed_dimensions"] = all(
            math.isclose(a, b, abs_tol=1e-5)
            for series in (data[tag], data[tag + "-replay"])
            for measured in series.values()
            for a, b in zip(expected, measured["dimensions_m"], strict=True)
        )


def _aggregate(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {c["id"]: c for c in cases}
    metrics = {}
    for row in rows:
        exports = row.get("exports")
        samples = exports["blend"]["top_samples"] if exports else None
        row["score"] = score_silhouette(by_id[row["case"]], row["status"], samples)
    for mode in _MODES:
        items = [r for r in rows if r["mode"] == mode]
        calls = [c for r in items for c in r["calls"]]
        tokens = [c["total_tokens"] for c in calls if c.get("total_tokens") is not None]
        triangles = [r["exports"]["glb"]["triangles"] for r in items if "exports" in r]
        metrics[mode] = {
            "cases": len(items), "matches": sum(r["score"]["matches_request"] for r in items),
            "valid_exports": sum(bool(r.get("checks")) and all(r["checks"].values()) for r in items),
            "rejections": sum(r["status"] == "rejected" for r in items),
            "retries": sum(len(r["calls"]) > 1 for r in items), "llm_calls": len(calls),
            "total_tokens": sum(tokens) if len(tokens) == len(calls) else None,
            "token_reports": len(tokens), "llm_seconds": round(sum(c["seconds"] for c in calls), 3),
            "mean_exported_triangles": round(mean(triangles), 1) if triangles else None,
        }
    return metrics


def _contact_sheet(path: Path, rows: list[dict[str, Any]]) -> None:
    width, height, banner = 320, 240, 24
    sheet = Image.new("RGB", (width * len(_MODES), (height + banner) * (len(rows) // len(_MODES))), "#212121")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x, y = width * (i % len(_MODES)), (height + banner) * (i // len(_MODES))
        label = f"{row['case']} / {row['mode']} - {row['status']}"
        draw.text((x + 7, y + 5), label, fill="white")
        if files := row.get("artifacts"):
            with Image.open(files["render"]) as tile:
                sheet.paste(tile.resize((width, height), Image.Resampling.LANCZOS), (x, y + banner))
    sheet.save(path)


def _conditions(suite: dict[str, Any], model: str) -> dict[str, Any]:
    return {"suite": suite, "model": model, "launch": _LAUNCHER, "completion_options": _COMPLETION,
            "settings": _SETTINGS, "bed": _BED}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Reuse completed designs in the output directory")
    parser.add_argument("--blender", help="Blender executable (otherwise auto-detected)")
    args = parser.parse_args()
    root = args.output.resolve()
    executable = shutil.which(args.blender) or args.blender if args.blender else find_blender()
    blender = Path(executable).expanduser().resolve()
    conditions_path = root / "conditions.json"
    if args.resume:
        saved = _load(conditions_path)
    else:
        root.mkdir(parents=True, exist_ok=False)
    suite = _load(_HERE / "headboard_v1.json")
    if not args.resume:
        _save(root / "suite.json", suite)
    with _local_model(root) as (url, model):
        conditions = _conditions(suite, model)
        if args.resume and saved != conditions:
            parser.error("cannot resume with a different corpus, model, or benchmark configuration")
        _save(conditions_path, conditions)
        rows = asyncio.run(_design(root, suite["cases"], url, model))
    summary = {**conditions, "suite": suite["suite_id"], "blender": blender_version(blender), "rows": rows}
    try:
        _check_exports(root, rows, blender)
        summary["metrics"] = _aggregate(rows, suite["cases"])
        _contact_sheet(root / "comparison.png", rows)
    finally:
        _save(root / "summary.json", summary)
    print(root / "summary.json")
    return int(any(r["status"] == "error" or not all(r.get("checks", {}).values()) for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())

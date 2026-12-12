"""A11: separate known-candidate, exact-replay and live Qwen/Blender baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from shapeforge.assembly_export import parse_scene_document
from shapeforge.assembly_inputs import CorpusCandidate, CorpusCase, load_corpus
from shapeforge.assembly_limits import MAX_SCENE_BYTES
from shapeforge.assembly_publication import REPORT_NAME
from shapeforge.assembly_quality import evaluate_requirements
from shapeforge.wire_json import read_json_object

_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = Path(__file__).with_name("assembly_v1") / "corpus.json"
_STATUSES = ("accepted", "verified_offline", "violation", "unverified", "technical_failure")
_THRESHOLDS = {
    "known_false_approvals": 0,
    "new_technical_failures": 0,
    "lost_accepted_or_verified": 0,
    "median_elapsed_s_growth": 0.25,
    "median_model_calls_growth": 0.20,
    "median_prompt_tokens_growth": 0.20,
    "median_completion_tokens_growth": 0.20,
}
# Sampled process-tree RSS includes model load and varies by tens of percent
# between identical runs, so it is reported but never gates a regression.


def _load_corpus(spec: Path) -> tuple[tuple[CorpusCase, ...], str]:
    corpus = load_corpus(spec)
    snapshot = [
        {"id": case.id, "prompt": case.prompt, "requirements": case.requirements.model_dump(mode="json"),
         "expected": case.expected_verdict, "candidates": {
             kind: [item.scene, item.expected.status, item.expected.checks]
             for kind, item in (case.candidates or {}).items()
         }}
        for case in corpus.cases
    ]
    return corpus.cases, hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


def _dimensions(verdict: dict[str, Any]) -> dict[str, Any]:
    return {
        "measured_m": verdict.get("measured_size_m"), "planner_estimate_m": verdict.get("planned_size_m"),
        "delta_from_planner_m": verdict.get("planner_size_delta_m"),
        "explicit": {
            check["id"]: check["measurement"] for check in verdict.get("checks", []) if "measurement" in check
        },
    }


def _offline_status(conformance: str) -> str:
    return {"ok": "verified_offline", "failed": "violation", "unverified": "unverified"}[conformance]


def _candidate(case: CorpusCase, fixture: CorpusCandidate) -> dict[str, Any]:
    started = time.perf_counter()
    verdict = evaluate_requirements(parse_scene_document(fixture.scene), case.requirements)
    expected = fixture.expected
    checks = {item["id"]: item["status"] for item in verdict["checks"]}
    return {
        "status": _offline_status(verdict["status"]), "conformance": verdict["status"], "expected": expected.status,
        "matches_expected": verdict["status"] == expected.status and checks == expected.checks,
        "false_approval": expected.status != "ok" and verdict["status"] == "ok", "source": fixture.source,
        "dimensions": _dimensions(verdict), "metrics": {"elapsed_s": round(time.perf_counter() - started, 6)},
    }


def _tree_rss(pid: int) -> int | None:
    """One sampling point: total RSS of the currently visible process tree."""
    try:
        listing = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, timeout=2, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [tuple(map(int, row.split())) for row in listing.splitlines() if row.strip()]
    children: dict[int, list[tuple[int, int]]] = {}
    parent_rss = None
    for process, parent, rss in rows:
        children.setdefault(parent, []).append((process, rss))
        if process == pid:
            parent_rss = rss
    if parent_rss is None:
        return None
    pending = children.get(pid, []).copy()
    total = parent_rss
    while pending:
        child, rss = pending.pop()
        total += rss
        pending.extend(children.get(child, ()))
    return total * 1024


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def _execute(
    command: list[str], directory: Path, timeout: float, *, stdin: str | None = None,
) -> tuple[int, float, int | None, bool]:
    start = time.perf_counter()
    peak = None
    timed_out = False
    env = {key: value for key, value in os.environ.items() if not key.startswith("LANGFUSE_")}
    with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
        process = subprocess.Popen(
            command, cwd=_ROOT, start_new_session=True, stdout=stdout, stderr=stderr,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL, env=env,
        )
        try:
            if stdin is not None and process.stdin is not None:
                try:
                    with process.stdin as stream:
                        stream.write((stdin + "\n").encode())
                except BrokenPipeError:
                    pass  # Strict preflight may reject before reading a prompt.
            while process.poll() is None:
                sample = _tree_rss(process.pid)
                if sample is not None:
                    peak = max(peak or 0, sample)
                remaining = timeout - (time.perf_counter() - start)
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    process.wait(timeout=min(0.5, remaining))
                except subprocess.TimeoutExpired:
                    continue
        finally:
            _terminate(process)
    return process.returncode, round(time.perf_counter() - start, 6), peak, timed_out


def _pipeline(
    case: CorpusCase, args: argparse.Namespace, directory: Path, seed: int,
) -> dict[str, Any]:
    output = directory / "attempts"
    directory.mkdir()
    snapshot = directory / "requirements.json"
    snapshot.write_text(case.requirements.model_dump_json(), encoding="utf-8")
    requirements = ["--requirements", str(snapshot)]
    command = [sys.executable]
    if args.mode == "live":
        command += [str(_ROOT / "scripts" / "t3d.py"), "a4", "--output", str(output),
                    "--record-replay", "--strict-acceptance", *requirements, "--seed", str(seed)]
    else:
        recording = args.recording or (args.recordings / f"{case.id}.json")
        command += ["-m", "shapeforge.cli", "assembly-compose", "--output", str(output),
                    "--replay", str(recording.resolve()), *requirements]
        if not args.export:
            command.append("--no-blender")
        command += ["--", case.prompt]
    code, elapsed, peak, timed_out = _execute(
        command, directory, args.timeout, stdin=case.prompt if args.mode == "live" else None,
    )
    reports = sorted(output.glob(f"run-*/*/*/{REPORT_NAME}" if args.mode == "live" else f"*/*/{REPORT_NAME}"))
    if len(reports) != 1 or timed_out:
        return {"status": "technical_failure", "exit_code": code, "timed_out": timed_out,
                "metrics": {"elapsed_s": elapsed, "process_tree_peak_rss_bytes": peak}}
    report = read_json_object(reports[0], max_bytes=64 * 1024 * 1024)
    publication = report["publication"]["status"]
    conformance = report["conformance"]["status"]
    status = {"accepted": "accepted", "rejected": "violation", "unverified": "unverified",
              "failed": "technical_failure"}[publication]
    if args.mode == "replay" and not args.export and status != "technical_failure":
        status = _offline_status(conformance)
    return {
        "status": status, "exit_code": code, "conformance": conformance, "publication": publication,
        "report": str(reports[0].relative_to(directory.parent)), "configuration": report.get("configuration"),
        "metrics": {**report.get("metrics", {}), "elapsed_s": elapsed, "process_tree_peak_rss_bytes": peak},
        "dimensions": _dimensions(report["conformance"]), "failed_step": report.get("failed_step"),
        **({"replay": str(Path(report["outputs"]["replay"]).relative_to(directory.parent))}
           if report["outputs"].get("replay") else {}),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = dict.fromkeys(_STATUSES, 0)
    for row in rows:
        counts[row["status"]] += 1
    summary = {"counts": counts, "fractions": {key: value / len(rows) for key, value in counts.items()},
               "known_false_approvals": sum(row.get("false_approval", False) for row in rows)}
    for metric in ("elapsed_s", "model_calls", "prompt_tokens", "completion_tokens", "process_tree_peak_rss_bytes"):
        values = [value for row in rows if (value := row.get("metrics", {}).get(metric)) is not None]
        if values:
            key = "peak_process_tree_rss_bytes" if metric == "process_tree_peak_rss_bytes" else f"median_{metric}"
            summary[key] = max(values) if metric == "process_tree_peak_rss_bytes" else statistics.median(values)
    return summary


def _compare(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    if any(current[key] != baseline[key] for key in ("schema_version", "mode", "corpus_sha256", "seeds")):
        raise ValueError("baseline mode, schema, corpus or seeds differ")
    new, old = (
        {(row["id"], row.get("seed"), row.get("candidate")): row for row in doc["rows"]}
        for doc in (current, baseline)
    )
    if new.keys() != old.keys():
        raise ValueError("baseline case/seed coverage differs")
    for key in new:
        before, after = old[key].get("configuration") or {}, new[key].get("configuration") or {}
        if current["mode"] == "live" and before and after and any(
            before.get(field) != after.get(field)
            for field in ("model", "model_sha256", "llama_server_version", "blender_version",
                          "decoding", "visual_review")
        ):
            raise ValueError(f"baseline backend configuration differs for {key}")
        if current["mode"] == "replay" and before.get("replay_sha256") != after.get("replay_sha256"):
            raise ValueError(f"baseline replay transcript differs for {key}")
    issues = []
    if any(new[key]["status"] == "technical_failure" and old[key]["status"] != "technical_failure" for key in new):
        issues.append("new technical failure")
    good = {"accepted", "verified_offline"}
    if any(old[key]["status"] in good and new[key]["status"] not in good for key in new):
        issues.append("lost accepted or verified result")
    if current["mode"] == "candidates":
        return issues  # These checks are too fast for a useful wall-clock gate.
    for key, maximum in _THRESHOLDS.items():
        if key.endswith("_growth"):
            metric = key.removesuffix("_growth")
            previous = baseline["summary"].get(metric)
            actual = current["summary"].get(metric)
            if previous and actual is not None and actual > previous * (1 + maximum):
                issues.append(f"{metric} grew by more than {maximum:.0%}")
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("candidates", "replay", "live"))
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--recording", type=Path, help="One transcript; requires exactly one replay case")
    parser.add_argument("--recordings", type=Path, help="Directory with <case-id>.json transcripts")
    parser.add_argument("--export", action="store_true", help="Use Blender in replay mode (live always exports)")
    parser.add_argument("--baseline", type=Path, help="Compare against a baseline generated in the same mode")
    parser.add_argument("--timeout", type=float, default=900, help="Whole pipeline timeout per subprocess")
    args = parser.parse_args(argv)
    try:
        cases, digest = _load_corpus(args.corpus)
        if args.case:
            if missing := set(args.case) - {case.id for case in cases}:
                raise ValueError(f"unknown cases: {', '.join(sorted(missing))}")
            cases = tuple(case for case in cases if case.id in args.case)
        if args.mode == "replay" and not (args.recording or args.recordings):
            raise ValueError("replay requires --recording or --recordings")
        if args.recording and len(cases) != 1:
            raise ValueError("--recording requires exactly one case")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if args.seed and args.mode != "live":
            raise ValueError("seeds apply only to live sampling; replay uses recorded replies")
        seeds = sorted(set(args.seed or [42])) if args.mode == "live" else []
        if any(not 0 <= seed <= 2**31 - 1 for seed in seeds):
            raise ValueError("invalid llama.cpp seed")
        args.output.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix=f"{args.mode}-", dir=args.output.resolve()))
        rows = []
        for case in cases:
            if args.mode == "candidates":
                if not case.candidates:
                    raise ValueError(f"{case.id}: no known candidates")
                for kind, fixture in sorted(case.candidates.items()):
                    row = _candidate(case, fixture)
                    rows.append({**row, "id": case.id, "candidate": kind})
                    print(f"{case.id}/{kind}: {row['status']}", flush=True)
            else:
                for seed in (seeds or [None]):
                    try:
                        name = case.id if seed is None else f"{case.id}-{seed}"
                        row = _pipeline(case, args, root / name, seed or 0)
                    except (KeyError, OSError, ValueError) as exc:
                        row = {"status": "technical_failure", "error": str(exc)}
                    rows.append({**row, "id": case.id, "seed": seed})
                    print(f"{case.id}: {row['status']}", flush=True)
        document = {"schema_version": 1, "mode": args.mode, "corpus_sha256": digest, "seeds": seeds,
                    "thresholds": _THRESHOLDS, "summary": _aggregate(rows), "rows": rows}
        issues = []
        if args.mode == "candidates" and any(not row.get("matches_expected") for row in rows):
            issues.append("known candidate verdict mismatch")
        if document["summary"]["known_false_approvals"] > _THRESHOLDS["known_false_approvals"]:
            issues.append("known false approval")
        if args.baseline:
            issues += _compare(document, read_json_object(args.baseline, max_bytes=MAX_SCENE_BYTES))
        document["regressions"] = issues
        path = root / "baseline.json"
        path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Baseline: {path}")
        return int(bool(issues))
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

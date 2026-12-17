"""Separate fixed-scene, exact-replay and live Qwen/Blender baselines."""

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
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StrictInt, StringConstraints

from shapeforge.assembly_export import parse_scene_document
from shapeforge.assembly_inputs import CorpusCandidate, CorpusCase, load_corpus
from shapeforge.assembly_limits import MAX_SCENE_BYTES
from shapeforge.assembly_publication import MANIFEST_NAME, REPORT_NAME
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


_Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class _Observation(BaseModel, extra="forbid"):
    required: _Label
    allowed: _Label
    absent: _Label
    views: list[_Label] = Field(min_length=1)


class _Protocol(BaseModel, extra="forbid"):
    schema_version: Literal[1]
    seeds: list[StrictInt] = Field(min_length=1)
    holdout: list[str]
    exclusions: dict[str, _Label]
    cases: dict[str, _Observation]


def _protocol(spec: Path, ids: set[str]) -> _Protocol | None:
    path = spec.with_name("protocol.json")
    if not path.exists() and spec.resolve() != DEFAULT_CORPUS.resolve():
        return None  # External A11 corpora have no pre-registered holdout.
    protocol = _Protocol.model_validate(read_json_object(path, max_bytes=MAX_SCENE_BYTES))
    if set(protocol.cases) != ids or not set(protocol.holdout) <= ids or not protocol.exclusions.keys() <= ids:
        raise ValueError("protocol and corpus case IDs differ")
    if not protocol.holdout or set(protocol.holdout) == ids:
        raise ValueError("protocol needs non-empty development and holdout sets")
    if sorted(set(protocol.seeds)) != protocol.seeds or not all(0 <= seed < 2**31 for seed in protocol.seeds):
        raise ValueError("protocol requires unique ordered llama.cpp seeds")
    return protocol


def _load_corpus(spec: Path) -> tuple[tuple[CorpusCase, ...], str, _Protocol | None]:
    corpus = load_corpus(spec)
    protocol = _protocol(spec, {case.id for case in corpus.cases})
    snapshot = [
        {"id": case.id, "prompt": case.prompt, "requirements": case.requirements.model_dump(mode="json"),
         "expected": case.expected_verdict, "candidates": {
             kind: [item.scene, item.expected.status, item.expected.checks]
             for kind, item in (case.candidates or {}).items()
         }}
        for case in corpus.cases
    ]
    data = [snapshot, protocol.model_dump() if protocol else None]
    return corpus.cases, hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(), protocol


def _select(
    cases: tuple[CorpusCase, ...], protocol: _Protocol | None, split: str, requested: list[str],
) -> tuple[list[CorpusCase], dict[str, str]]:
    if split == "holdout" and not protocol:
        raise ValueError("holdout requires a protocol")
    if missing := set(requested) - {case.id for case in cases}:
        raise ValueError(f"unknown cases: {', '.join(sorted(missing))}")
    selected = []
    skipped = {}
    for case in cases:
        group = "holdout" if protocol and case.id in protocol.holdout else "development"
        if split != "all" and split != group:
            skipped[case.id] = f"reserved for {group}"
        elif protocol and case.id in protocol.exclusions:
            skipped[case.id] = protocol.exclusions[case.id]
        elif requested and case.id not in requested:
            skipped[case.id] = "not selected by --case"
        else:
            selected.append(case)
    if excluded := set(requested) & skipped.keys():
        raise ValueError("; ".join(f"{key}: {skipped[key]}" for key in sorted(excluded)))
    if not selected:
        raise ValueError("no eligible cases")
    return selected, skipped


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
    scene = parse_scene_document(fixture.scene)
    verdict = evaluate_requirements(scene, case.requirements)
    expected = fixture.expected
    checks = {item["id"]: item["status"] for item in verdict["checks"]}
    return {
        "status": _offline_status(verdict["status"]), "conformance": verdict["status"], "expected": expected.status,
        "matches_expected": verdict["status"] == expected.status and checks == expected.checks,
        "false_approval": expected.status != "ok" and verdict["status"] == "ok", "source": fixture.source,
        "dimensions": _dimensions(verdict), "checks": checks,
        "metrics": {"elapsed_s": round(time.perf_counter() - started, 6),
                    "triangles": sum(len(scene.parts[item.part].geometry["faces"]) for item in scene.instances)},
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
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LANGFUSE_") and key not in {"BRIEF", "T3D_BRIEF", "QUALITY", "T3D_QUALITY"}}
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


def _diagnostic(report: dict[str, Any]) -> dict[str, Any]:
    """Distinguish a failed step from a valid scene that missed an independent requirement."""
    failure = {"failed_step": report.get("failed_step") or "pipeline", "error": report.get("error")}
    if report.get("failed_step") != "Assembly acceptance" and (report.get("failed_step") or report.get("error")):
        return failure
    for check in report.get("acceptance", {}).get("checks", []):
        if not check["ok"]:
            return {"failed_step": f"acceptance:{check['id']}", "error": check["detail"]}
    verdict = report["conformance"]
    for check in verdict["checks"]:
        if check["status"] == verdict["status"] != "ok":
            return {"failed_step": f"conformance:{check['id']}", "error": check["detail"]}
    return failure if report.get("error") else {}


def _scenario_evidence(report: dict[str, Any]) -> dict[str, Any]:
    """Extract FIX-15 per-scenario features, violations, and repair return reasons."""
    plan = report.get("plan") or {}
    conformance = report.get("conformance") or {}
    acceptance = report.get("acceptance") or {}
    repair = report.get("repair") or {}
    scene = report.get("scene") or {}
    violations: list[dict[str, Any]] = []
    for check in conformance.get("checks", ()):
        if check.get("status") == "failed":
            violations.append({"source": "conformance", "id": check.get("id"), "detail": check.get("detail")})
    for check in acceptance.get("checks", ()):
        if not check.get("ok"):
            violations.append({"source": "acceptance", "id": check.get("id"), "detail": check.get("detail")})
    return_reasons = [
        {
            "round": item.get("round"),
            "source": route.get("source"),
            "target": route.get("target"),
            "action": route.get("action"),
            "failure_kind": route.get("failure_kind"),
            "reason": route.get("reason"),
        }
        for item in repair.get("rounds", ())
        if (route := item.get("route") or {}).get("action") not in (None, "complete")
    ]
    observed_features = {
        "parts": [part.get("id") for part in plan.get("parts", ())],
        "instances": [inst.get("id") for inst in plan.get("instances", ())],
        "measured_size_m": conformance.get("measured_size_m"),
        "passed_checks": [
            check.get("id") for check in conformance.get("checks", ()) if check.get("status") == "ok"
        ],
        **({"scene_reading": scene["reading"]} if scene.get("reading") else {}),
    }
    return {
        "observed_features": observed_features,
        "violations": violations,
        "return_reasons": return_reasons,
    }


def _run_metrics(report: dict[str, Any], directory: Path) -> dict[str, Any]:
    manifest = read_json_object(directory / MANIFEST_NAME, max_bytes=MAX_SCENE_BYTES)
    sizes = {item["path"]: item["bytes"] for item in manifest["files"]}
    repair = report.get("repair", {})
    nodes = report.get("nodes") or []
    exported = report.get("export", {}).get("exported_glb", {})
    triangles = exported.get("triangles")
    if triangles is None and report.get("composition"):
        counts = {p["part_id"]: len(p["geometry"]["faces"]) for p in report["part_geometries"]}
        instances = report["composition"]["composition"]["instances"]
        triangles = sum(counts[instance["part"]] for instance in instances)
    return {
        **report.get("metrics", {}), "replans": repair.get("replans"), "retry_calls": repair.get("retry_calls"),
        "decisions": sum(int(node.get("decisions", 0)) for node in nodes),
        "reused_nodes": sum(1 for node in nodes if node.get("cached")),
        "artifact_bytes": sum(sizes.values()), "file_bytes": sizes,
        "triangles": triangles, "texels": exported.get("texels"),
    }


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
        if os.environ.get("ASSEMBLY_VISUAL_REVIEW") == "1":
            command.append("--visual-review")
        command += ["--", case.prompt]
    code, elapsed, peak, timed_out = _execute(
        command, directory, args.timeout, stdin=case.prompt if args.mode == "live" else None,
    )
    reports = sorted(output.glob(f"run-*/*/*/{REPORT_NAME}" if args.mode == "live" else f"*/*/{REPORT_NAME}"))
    if len(reports) != 1 or timed_out:
        reason = f"timeout after {args.timeout:g}s" if timed_out else f"expected one report, found {len(reports)}"
        return {"status": "technical_failure", "exit_code": code, "timed_out": timed_out,
                "failed_step": "timeout" if timed_out else "launcher", "error": reason,
                "logs": [f"{directory.name}/{name}.log" for name in ("stderr", "stdout")],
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
        "metrics": {**_run_metrics(report, reports[0].parent),
                    "elapsed_s": elapsed, "process_tree_peak_rss_bytes": peak},
        "dimensions": _dimensions(report["conformance"]),
        **_scenario_evidence(report),
        **_diagnostic(report),
        **({"replay": str(Path(report["outputs"]["replay"]).relative_to(directory.parent))}
           if report["outputs"].get("replay") else {}),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = dict.fromkeys(_STATUSES, 0)
    for row in rows:
        counts[row["status"]] += 1
    summary: dict[str, Any] = {
        "counts": counts, "fractions": {key: value / len(rows) for key, value in counts.items()},
        "known_false_approvals": sum(row.get("false_approval", False) for row in rows),
    }
    if not any("candidate" in row for row in rows):
        first = sum(row["status"] in {"accepted", "verified_offline"} and
                    row.get("metrics", {}).get("retry_calls") == 0 for row in rows)
        summary["first_pass_fraction"] = first / len(rows)
        stages: dict[str, Any] = {}
        for row in rows:
            for step in row.get("metrics", {}).get("steps", []):
                stage = stages.setdefault(step["stage"], {
                    "executions": 0, "failed": 0, "retries": 0, "elapsed_s": 0.0, "model_calls": 0,
                    "first_pass": 0, "reused": 0, "skipped": 0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                })
                if step["status"] == "skipped" or step.get("reused"):
                    stage["reused" if step.get("reused") else "skipped"] += 1
                    continue
                stage["first_pass"] += int(step["status"] in {"completed", "ok"} and not step.get("retries"))
                stage["executions"] += 1
                stage["failed"] += int(step["status"] == "failed")
                stage["retries"] += step.get("retries", 0)
                stage["elapsed_s"] += step["elapsed_s"]
                stage["model_calls"] += step["model_calls"]
                for key in ("prompt_tokens", "completion_tokens"):
                    stage[key] = None if stage[key] is None or step[key] is None else stage[key] + step[key]
        for stage in stages.values():
            stage["first_pass_fraction"] = stage["first_pass"] / stage["executions"] if stage["executions"] else None
        summary["stages"] = stages
    for metric in ("elapsed_s", "model_calls", "prompt_tokens", "completion_tokens", "process_tree_peak_rss_bytes",
                   "retry_calls", "replans", "artifact_bytes", "triangles", "texels"):
        values = [value for row in rows if (value := row.get("metrics", {}).get(metric)) is not None]
        if values:
            key = "peak_process_tree_rss_bytes" if metric == "process_tree_peak_rss_bytes" else f"median_{metric}"
            summary[key] = max(values) if metric == "process_tree_peak_rss_bytes" else statistics.median(values)
    return summary


def _compare(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    if any(current[key] != baseline.get(key)
           for key in ("schema_version", "mode", "corpus_sha256", "seeds", "split", "export")):
        raise ValueError("baseline mode, schema, corpus, split, export or seeds differ")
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
            for field in ("model", "model_sha256", "projector_sha256", "machine", "llama_server_version",
                          "blender_version", "decoding", "visual_review")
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
    for threshold, maximum in _THRESHOLDS.items():
        if threshold.endswith("_growth"):
            metric = threshold.removesuffix("_growth")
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
    parser.add_argument("--split", choices=("development", "holdout"),
                        help="Default: all fixed candidates; development only for model runs")
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--recording", type=Path, help="One transcript; requires exactly one replay case")
    parser.add_argument("--recordings", type=Path, help="Directory with <case-id>.json transcripts")
    parser.add_argument("--export", action="store_true", help="Use Blender in replay mode (live always exports)")
    parser.add_argument("--baseline", type=Path, help="Compare against a baseline generated in the same mode")
    parser.add_argument("--timeout", type=float, default=900, help="Whole pipeline timeout per subprocess")
    args = parser.parse_args(argv)
    try:
        corpus, digest, protocol = _load_corpus(args.corpus)
        split = args.split or ("all" if args.mode == "candidates" else "development")
        cases, skipped = _select(corpus, protocol, split, args.case)
        if args.mode == "replay" and not (args.recording or args.recordings):
            raise ValueError("replay requires --recording or --recordings")
        if args.recording and len(cases) != 1:
            raise ValueError("--recording requires exactly one case")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if args.seed and args.mode != "live":
            raise ValueError("seeds apply only to live sampling; replay uses recorded replies")
        registered = protocol.seeds if protocol else [42]
        seeds = sorted(set(args.seed or registered)) if args.mode == "live" else []
        if args.mode == "live" and split == "holdout" and (seeds != registered or args.case):
            raise ValueError("live holdout requires all registered cases and seeds")
        if any(not 0 <= seed <= 2**31 - 1 for seed in seeds):
            raise ValueError("invalid llama.cpp seed")
        args.output.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix=f"{args.mode}-", dir=args.output.resolve()))
        experiment = {
            "schema_version": 2, "mode": args.mode, "corpus_sha256": digest, "seeds": seeds,
            "split": split, "skipped": skipped, "thresholds": _THRESHOLDS, "timeout_s": args.timeout,
            "export": args.mode == "live" or (args.mode == "replay" and args.export),
            "cases": {
                case.id: {"prompt": case.prompt, "requirements": case.requirements.model_dump(mode="json"),
                          **(protocol.cases[case.id].model_dump() if protocol else {})}
                for case in cases
            },
        }
        (root / "experiment.json").write_text(json.dumps(experiment, indent=2, ensure_ascii=False) + "\n")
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
                        row = {"status": "technical_failure", "failed_step": "benchmark", "error": str(exc)}
                    rows.append({**row, "id": case.id, "seed": seed})
                    print(f"{case.id}: {row['status']}", flush=True)
        document = {**experiment, "summary": _aggregate(rows), "rows": rows}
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

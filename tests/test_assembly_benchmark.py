"""Selection bias, misleading denominators and diagnostic loss in assembly baselines."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from shapeforge.assembly_measurements import assembly_configuration

_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "run_assembly.py"
_SPEC = importlib.util.spec_from_file_location("assembly_benchmark", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)


def test_holdout_cannot_leak_into_development_or_be_cherry_picked(tmp_path):
    cases, _, protocol = bench._load_corpus(bench.DEFAULT_CORPUS)
    selected, skipped = bench._select(cases, protocol, "development", [])
    reserved = set(protocol.holdout)
    assert reserved.isdisjoint(case.id for case in selected)
    assert all(skipped[key] == "reserved for holdout" for key in reserved)
    with pytest.raises(ValueError, match="reserved for holdout"):
        bench._select(cases, protocol, "development", [protocol.holdout[0]])
    for options in (["--case", protocol.holdout[0]], ["--seed", "42", "--seed", "43"]):
        with pytest.raises(SystemExit) as exc:
            bench.main(["live", "--output", str(tmp_path), "--split", "holdout", *options])
        assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_protocol_requires_exact_coverage_and_reason_for_exclusion(tmp_path):
    spec = tmp_path / "corpus.json"
    path = spec.with_name("protocol.json")
    protocol = json.loads(bench.DEFAULT_CORPUS.with_name(path.name).read_text())
    ids = set(protocol["cases"])
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="IDs differ"):
        bench._protocol(spec, ids | {"unregistered"})
    protocol["exclusions"] = {"round-handle": " "}
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="exclusions"):
        bench._protocol(spec, ids)


def test_failure_and_retries_are_not_first_pass_successes_and_cache_is_not_a_sample():
    step = {"stage": "geometry", "model_calls": 1, "prompt_tokens": 30, "completion_tokens": 2,
            "elapsed_s": 1, "status": "completed"}
    result = bench._aggregate([
        {"status": "accepted", "metrics": {"retry_calls": 0, "steps": [step, {**step, "reused": True}]}},
        {"status": "accepted", "metrics": {"retry_calls": 2, "steps": [{**step, "retries": 2}]}},
        {"status": "technical_failure", "metrics": {"steps": [{**step, "status": "failed", "prompt_tokens": None}]}},
        {"status": "unverified", "metrics": {"retry_calls": 0}},
    ])
    assert result["first_pass_fraction"] == 0.25
    geometry = result["stages"]["geometry"]
    assert geometry["first_pass_fraction"] == pytest.approx(1 / 3)
    assert geometry["failed"] == 1 and geometry["retries"] == 2
    assert geometry["prompt_tokens"] is None and geometry["completion_tokens"] == 6


def test_strict_wrapper_does_not_hide_unmet_requirement_or_pipeline_error():
    report = {"failed_step": "Assembly acceptance", "error": "conformance=failed", "conformance": {
        "status": "failed", "checks": [
            {"status": "unverified", "id": "gloss", "detail": "not measured"},
            {"status": "failed", "id": "section", "detail": "missing handle"},
        ]}}
    assert bench._diagnostic(report) == {"failed_step": "conformance:section", "error": "missing handle"}
    report.update(failed_step="Part Geometry: handle", error="degenerate profile")
    assert bench._diagnostic(report)["error"] == "degenerate profile"


def test_different_projectors_and_export_modes_are_not_comparable(monkeypatch):
    def baseline(digit):
        monkeypatch.setenv("SHAPEFORGE_ASSEMBLY_RUNTIME", json.dumps({"projector_sha256": digit * 64}))
        config = assembly_configuration("llamacpp", "local", {}, visual_review=True)
        return {"mode": "live", "schema_version": 2, "seeds": [42], "split": "development", "export": True,
                "corpus_sha256": "fixture", "rows": [{"id": "panel", "configuration": config, "status": "accepted"}]}

    before, after = baseline("a"), baseline("b")
    with pytest.raises(ValueError, match="backend configuration"):
        bench._compare(after, before)
    with pytest.raises(ValueError, match="export"):
        bench._compare({**before, "export": False}, before)

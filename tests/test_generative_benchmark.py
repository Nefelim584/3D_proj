"""Focused tests for the T4 generative text benchmark runner and evaluator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

RUNNER_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "run_generative_text.py"
_SPEC = importlib.util.spec_from_file_location("run_generative_text", RUNNER_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"cannot load benchmark runner from {RUNNER_PATH}")
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)


# ─── Fixtures ───────────────────────────────────────────────────────────────


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _suite_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "suite_id": "t4-mini",
        "cases": [
            {
                "id": "single-table",
                "kind": "single",
                "prompt": "one wooden table",
                "constraints": {"counts": {"table": 1}},
                "expect": {"status": "ok", "counts": {"table": 1}},
            }
        ],
    }


def _write_suite(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "suite.json"
    _write_json(path, payload)
    return path


def _write_glb(
    path: Path,
    nodes: list[dict[str, Any]],
    *,
    magic: bytes = b"glTF",
    version: int = 2,
    asset_version: str = "2.0",
    chunk_type: int = 0x4E4F534A,
    raw_json: bytes | None = None,
    declared_length: int | None = None,
) -> None:
    payload = raw_json if raw_json is not None else json.dumps(
        {"asset": {"version": asset_version}, "nodes": nodes}
    ).encode("utf-8")
    padded = payload + b" " * ((4 - len(payload) % 4) % 4)
    total = 12 + 8 + len(padded) if declared_length is None else declared_length
    data = (
        struct.pack("<4sII", magic, version, total)
        + struct.pack("<II", len(padded), chunk_type)
        + padded
    )
    path.write_bytes(data)


def _positive_case(expect: dict[str, Any] | None = None) -> Any:
    if expect is None:
        expect = {
            "status": "ok",
            "counts": {"table": 1, "chair": 4},
            "params": {"table": {"width": 1.2}},
            "area": {"width": 4.0, "depth": 3.0},
            "placement": {"chair": {"mode": "around", "depends_on": "table"}},
        }
    return bench.SuiteCase(
        id="scene",
        kind="scene",
        prompt="a table with four chairs in a 4x3 room",
        constraints={
            "counts": {"table": 1, "chair": 4},
            "params": {"table": {"width": 1.2}},
            "area": {"width": 4.0, "depth": 3.0},
        },
        expect=expect,
    )


def _build_positive(root: Path) -> tuple[Any, dict[str, Any], Path]:
    root.mkdir(parents=True, exist_ok=True)
    case_dir = root / "case"
    case_dir.mkdir()
    attempt = case_dir / "attempts" / "attempt-1"
    attempt.mkdir(parents=True)

    objects = [
        {
            "id": "table",
            "family": "table",
            "group_id": "table",
            "params": {"width": 1.2, "depth": 0.8, "height": 0.74},
        }
    ]
    for index in range(1, 5):
        objects.append(
            {
                "id": f"chair_{index}",
                "family": "chair",
                "group_id": "chairs",
                "params": {"width": 0.45},
            }
        )
    scene_spec = {
        "name": "dining",
        "environment": "room",
        "area": {"width": 4.0, "depth": 3.0, "center": [0.0, 0.0]},
        "seed": 7,
        "metadata": {},
        "objects": objects,
    }
    plan_nodes = [
        {
            "id": "table",
            "family": "table",
            "params": {"width": 1.2, "depth": 0.8, "height": 0.74},
            "count": 1,
            "depends_on": [],
            "placement": {"mode": "floor"},
        },
        {
            "id": "chairs",
            "family": "chair",
            "params": {"width": 0.45},
            "count": 4,
            "depends_on": ["table"],
            "placement": {"mode": "around", "gap": 0.25},
        },
    ]
    render_objects = [
        {"id": obj["id"], "object_id": obj["id"], "family": obj["family"]}
        for obj in objects
    ]

    png_path = attempt / "render.png"
    blend_path = attempt / "scene.blend"
    glb_path = attempt / "scene.glb"
    png_path.write_bytes(bench.PNG_SIGNATURE + b"preview")
    blend_path.write_bytes(b"BLENDER-v403\x00rest")
    _write_glb(
        glb_path,
        [{"name": obj["object_id"], "mesh": 0} for obj in render_objects],
    )
    spec_path = case_dir / "scene_spec.json"
    _write_json(spec_path, {"schema_version": 1, "layout": scene_spec})

    report: dict[str, Any] = {
        "status": "ok",
        "prompt": "a table with four chairs in a 4x3 room",
        "planning": {
            "mode": "llm",
            "provider": "llamacpp",
            "requested_model": "qwen-test",
            "response_model": "qwen-test",
        },
        "plan": {"nodes": plan_nodes},
        "layout": {"validated": True, "object_count": 5, "scene_spec": scene_spec},
        "render": {"objects": render_objects},
        "outputs": {
            "render": str(png_path),
            "glb": str(glb_path),
            "blend": str(blend_path),
            "spec": str(spec_path),
            "report": str(case_dir / bench.REPORT_FILENAME),
        },
    }
    _write_json(case_dir / bench.REPORT_FILENAME, report)
    return _positive_case(), report, case_dir


def _evaluate_positive(
    case: Any,
    report: dict[str, Any] | None,
    case_dir: Path,
    *,
    exit_code: int = 0,
    timed_out: bool = False,
) -> Any:
    return bench.evaluate_case(
        case,
        exit_code=exit_code,
        timed_out=timed_out,
        report=report,
        report_path=case_dir / bench.REPORT_FILENAME,
        case_dir=case_dir,
    )


# ─── Suite schema ───────────────────────────────────────────────────────────


def test_load_suite_records_hash_and_cases(tmp_path: Path) -> None:
    path = _write_suite(tmp_path, _suite_payload())
    suite = bench.load_suite(path)

    assert suite.suite_id == "t4-mini"
    assert suite.schema_version == 1
    assert [case.id for case in suite.cases] == ["single-table"]
    assert suite.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert suite.cases[0].expect == {"status": "ok", "counts": {"table": 1}}


def _bad_schema_version(payload: dict[str, Any]) -> None:
    payload["schema_version"] = 2


def _extra_top_level(payload: dict[str, Any]) -> None:
    payload["notes"] = "ignored typos would weaken the suite"


def _duplicate_id(payload: dict[str, Any]) -> None:
    payload["cases"].append(dict(payload["cases"][0]))


def _extra_case_field(payload: dict[str, Any]) -> None:
    payload["cases"][0]["notes"] = "ignored"


def _extra_expect_field(payload: dict[str, Any]) -> None:
    payload["cases"][0]["expect"]["colours"] = {"table": "oak"}


def _failed_with_positive_expectation(payload: dict[str, Any]) -> None:
    payload["cases"][0]["expect"] = {"status": "failed", "counts": {"table": 1}}


def _empty_error_needles(payload: dict[str, Any]) -> None:
    payload["cases"][0]["expect"] = {"status": "failed", "error_contains": []}


def _unsafe_case_id(payload: dict[str, Any]) -> None:
    payload["cases"][0]["id"] = "../escape"


def _bool_count(payload: dict[str, Any]) -> None:
    payload["cases"][0]["expect"] = {"status": "ok", "counts": {"table": True}}


def _string_param(payload: dict[str, Any]) -> None:
    payload["cases"][0]["expect"] = {
        "status": "ok",
        "params": {"table": {"width": "1.2m"}},
    }


def _area_extra_key(payload: dict[str, Any]) -> None:
    payload["cases"][0]["expect"] = {
        "status": "ok",
        "area": {"width": 4.0, "depth": 3.0, "height": 2.5},
    }


def _placement_without_mode(payload: dict[str, Any]) -> None:
    payload["cases"][0]["expect"] = {
        "status": "ok",
        "placement": {"chair": {"depends_on": "table"}},
    }


def _missing_constraints(payload: dict[str, Any]) -> None:
    del payload["cases"][0]["constraints"]


@pytest.mark.parametrize(
    "mutate",
    [
        _bad_schema_version,
        _extra_top_level,
        _duplicate_id,
        _extra_case_field,
        _extra_expect_field,
        _failed_with_positive_expectation,
        _empty_error_needles,
        _unsafe_case_id,
        _bool_count,
        _string_param,
        _area_extra_key,
        _placement_without_mode,
        _missing_constraints,
    ],
)
def test_suite_schema_rejects_malformed_expectations(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    payload = _suite_payload()
    mutate(payload)
    path = _write_suite(tmp_path, payload)

    with pytest.raises(bench.SuiteValidationError):
        bench.load_suite(path)


# ─── Runner configuration ───────────────────────────────────────────────────


def test_local_providers_only_and_no_api_key_in_commands(tmp_path: Path) -> None:
    assert bench.normalize_provider("LLAMACPP") == "llamacpp"
    assert bench.normalize_provider("local") == "local"
    for provider in ("openai", "gemini"):
        with pytest.raises(bench.BenchmarkError):
            bench.normalize_provider(provider)

    constraints = tmp_path / "constraints.json"
    blender = tmp_path / "blender"
    output = tmp_path / "out"
    prompt = "--a prompt that starts like an option"

    deterministic = bench.build_case_command(
        mode="deterministic",
        prompt=prompt,
        constraints_path=constraints,
        output_dir=output,
        blender=blender,
    )
    assert "--deterministic" in deterministic
    assert deterministic[deterministic.index("--deterministic-reason") + 1] == "T4-baseline"
    assert deterministic[deterministic.index("--engine") + 1] == "CYCLES"
    assert deterministic[deterministic.index("--resolution") + 1] == "160x120"
    assert deterministic[deterministic.index("--samples") + 1] == "2"
    assert "--no-denoiser" in deterministic
    assert "--provider" not in deterministic
    assert "--api-key" not in deterministic
    assert deterministic[-2:] == ["--", prompt]

    llm = bench.build_case_command(
        mode="llm",
        prompt=prompt,
        constraints_path=constraints,
        output_dir=output,
        blender=blender,
        provider="llamacpp",
        base_url="http://localhost:8080/v1",
        model="qwen-test",
    )
    assert llm[llm.index("--provider") + 1] == "llamacpp"
    assert llm[llm.index("--base-url") + 1] == "http://localhost:8080/v1"
    assert llm[llm.index("--model") + 1] == "qwen-test"
    assert "--deterministic" not in llm
    assert "--api-key" not in llm
    assert llm[-2:] == ["--", prompt]


def test_modes_base_url_and_blender_version_helpers() -> None:
    assert bench.normalize_modes("llm,deterministic") == ("llm", "deterministic")
    assert bench.normalize_modes("deterministic") == ("deterministic",)
    with pytest.raises(bench.BenchmarkError):
        bench.normalize_modes("llm,cloud")
    with pytest.raises(bench.BenchmarkError):
        bench.normalize_modes("llm,llm")
    with pytest.raises(bench.BenchmarkError):
        bench.normalize_modes("")

    assert bench.validate_base_url("http://localhost:8080/v1/") == "http://localhost:8080/v1"
    for bad in (
        "http://user:secret@localhost:8080/v1",
        "http://localhost:8080/v1?api_key=secret",
        "ftp://localhost/v1",
        "https://api.openai.com/v1",
    ):
        with pytest.raises(bench.BenchmarkError):
            bench.validate_base_url(bad)

    assert bench.parse_blender_version("Blender 4.3.2\nbuild abc") == "4.3.2"


def test_nonempty_output_is_rejected_without_replacing_prior_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    suite = _write_suite(tmp_path, _suite_payload())
    output = tmp_path / "out"
    previous = output / "cases/deterministic/single-table/stdout.log"
    previous.parent.mkdir(parents=True)
    previous.write_text("previous measurement", encoding="utf-8")

    assert bench.main([
        "--suite", str(suite), "--output", str(output), "--modes", "deterministic",
        "--blender", str(tmp_path / "not-installed"),
    ]) == 2
    assert "output directory must be empty" in capsys.readouterr().err
    assert previous.read_text(encoding="utf-8") == "previous measurement"


# ─── GLB / artifact validation ──────────────────────────────────────────────


def test_glb_export_requires_glb2_and_named_mesh_or_child_nodes(tmp_path: Path) -> None:
    object_ids = ["table", "chair_1"]

    good = tmp_path / "good.glb"
    _write_glb(
        good,
        [
            {"name": "table", "mesh": 0},
            {"name": "chair_1", "children": [2]},
            {"name": "chair_mesh", "mesh": 1},
        ],
    )
    result = bench.validate_glb_export(good, object_ids)
    assert result.ok, result.errors
    assert set(object_ids) <= set(result.node_names)

    missing = tmp_path / "missing.glb"
    _write_glb(missing, [{"name": "table", "mesh": 0}])
    result = bench.validate_glb_export(missing, object_ids)
    assert not result.ok
    assert any("chair_1" in error for error in result.errors)

    empty_node = tmp_path / "empty-node.glb"
    _write_glb(empty_node, [{"name": "table", "mesh": 0}, {"name": "chair_1"}])
    result = bench.validate_glb_export(empty_node, object_ids)
    assert not result.ok
    assert any("neither a mesh nor children" in error for error in result.errors)

    bad_magic = tmp_path / "bad-magic.glb"
    bad_magic.write_bytes(b"not a glb at all")
    assert not bench.validate_glb_export(bad_magic, object_ids).ok

    bad_version = tmp_path / "bad-version.glb"
    _write_glb(bad_version, [{"name": "table", "mesh": 0}], version=1)
    assert not bench.validate_glb_export(bad_version, object_ids).ok

    bad_asset = tmp_path / "bad-asset.glb"
    _write_glb(bad_asset, [{"name": "table", "mesh": 0}], asset_version="1.0")
    assert not bench.validate_glb_export(bad_asset, object_ids).ok

    bad_chunk = tmp_path / "bad-chunk.glb"
    _write_glb(bad_chunk, [{"name": "table", "mesh": 0}], chunk_type=0x004E4942)
    assert not bench.validate_glb_export(bad_chunk, object_ids).ok

    bad_json = tmp_path / "bad-json.glb"
    _write_glb(bad_json, [], raw_json=b"{not json")
    assert not bench.validate_glb_export(bad_json, object_ids).ok

    truncated = tmp_path / "truncated.glb"
    _write_glb(truncated, [{"name": "table", "mesh": 0}])
    truncated.write_bytes(truncated.read_bytes()[:-4])
    assert not bench.validate_glb_export(truncated, object_ids).ok


def test_png_and_blend_signature_checks(tmp_path: Path) -> None:
    png = tmp_path / "preview.png"
    png.write_bytes(bench.PNG_SIGNATURE + b"body")
    assert bench.has_png_signature(png)
    png.write_bytes(b"\x89PNG\r\n\x1a")
    assert not bench.has_png_signature(png)

    blend = tmp_path / "scene.blend"
    blend.write_bytes(b"BLENDER-v403\x00")
    assert bench.has_blend_signature(blend)
    blend.write_bytes(b"\x1f\x8b-compressed")
    assert bench.has_blend_signature(blend)
    blend.write_bytes(b"\x28\xb5\x2f\xfd-compressed")
    assert bench.has_blend_signature(blend)
    blend.write_bytes(b"not a blend")
    assert not bench.has_blend_signature(blend)


# ─── Positive evaluation ────────────────────────────────────────────────────


def test_positive_case_passes_only_with_constraints_and_verified_exports(tmp_path: Path) -> None:
    case, report, case_dir = _build_positive(tmp_path)
    result = _evaluate_positive(case, report, case_dir)

    assert result.passed
    assert result.positive is True
    assert result.constraint_compliance is True
    assert result.scene_validity is True
    assert result.correct_refusal is None
    assert result.failures == []
    assert result.checks["counts"] is True
    assert result.checks["params"] is True
    assert result.checks["placement"] is True
    assert result.checks["glb_export"] is True
    assert result.attempt_dirs == [str(case_dir / "attempts" / "attempt-1")]


def _wrong_count(report: dict[str, Any]) -> None:
    report["layout"]["scene_spec"]["objects"].pop()


def _wrong_scene_param(report: dict[str, Any]) -> None:
    table = next(item for item in report["layout"]["scene_spec"]["objects"] if item["id"] == "table")
    table["params"]["width"] = 1.3


def test_compliance_uses_effective_parameters_not_raw_plan_values(tmp_path: Path) -> None:
    case, report, case_dir = _build_positive(tmp_path)
    table = next(item for item in report["plan"]["nodes"] if item["id"] == "table")
    table["params"] = {"width": "120cm"}

    result = _evaluate_positive(case, report, case_dir)
    assert result.passed


def _wrong_placement_mode(report: dict[str, Any]) -> None:
    chairs = next(item for item in report["plan"]["nodes"] if item["id"] == "chairs")
    chairs["placement"]["mode"] = "floor"


def _wrong_placement_dependency(report: dict[str, Any]) -> None:
    chairs = next(item for item in report["plan"]["nodes"] if item["id"] == "chairs")
    chairs["depends_on"] = ["shelf"]


def _broken_group_link(report: dict[str, Any]) -> None:
    chair = next(item for item in report["layout"]["scene_spec"]["objects"] if item["family"] == "chair")
    chair["group_id"] = "elsewhere"


def _wrong_area(report: dict[str, Any]) -> None:
    report["layout"]["scene_spec"]["area"]["width"] = 5.0


def _layout_not_validated(report: dict[str, Any]) -> None:
    report["layout"]["validated"] = False


def _wrong_status(report: dict[str, Any]) -> None:
    report["status"] = "failed"


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (_wrong_count, "counts"),
        (_wrong_scene_param, "params"),
        (_wrong_placement_mode, "placement"),
        (_wrong_placement_dependency, "placement"),
        (_broken_group_link, "placement"),
        (_wrong_area, "area"),
        (_layout_not_validated, "layout"),
        (_wrong_status, "report"),
    ],
)
def test_positive_compliance_rejects_wrong_expectations(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], None],
    needle: str,
) -> None:
    case, report, case_dir = _build_positive(tmp_path / needle)
    mutate(report)
    result = _evaluate_positive(case, report, case_dir)

    assert result.constraint_compliance is False
    assert result.passed is False
    assert any(needle in failure for failure in result.failures)


@pytest.mark.parametrize(
    ("artifact", "content"),
    [
        ("render", b"not a png"),
        ("blend", b"not a blend"),
        ("glb", b"not a glb"),
    ],
)
def test_positive_scene_validity_rejects_wrong_artifact_content(
    tmp_path: Path,
    artifact: str,
    content: bytes,
) -> None:
    case, report, case_dir = _build_positive(tmp_path / artifact)
    Path(report["outputs"][artifact]).write_bytes(content)

    result = _evaluate_positive(case, report, case_dir)
    assert result.constraint_compliance is True
    assert result.scene_validity is False
    assert result.passed is False
    assert result.failures


def test_artifacts_must_come_from_the_current_attempt(tmp_path: Path) -> None:
    case, report, case_dir = _build_positive(tmp_path)
    second_attempt = case_dir / "attempts" / "attempt-2"
    second_attempt.mkdir()
    blend = second_attempt / "scene.blend"
    blend.write_bytes(b"BLENDER-v403\x00other run")
    report["outputs"]["blend"] = str(blend)

    result = _evaluate_positive(case, report, case_dir)
    assert result.constraint_compliance is True
    assert result.scene_validity is False
    assert result.passed is False
    assert any("attempt" in failure for failure in result.failures)


# ─── Refusal evaluation ─────────────────────────────────────────────────────


REFUSAL_ERROR = "UNSUPPORTED family 'Sofa'; choose a supported family"


def _refusal_case() -> Any:
    return bench.SuiteCase(
        id="refusal",
        kind="refusal",
        prompt="build a sofa",
        constraints={},
        expect={
            "status": "failed",
            "error_contains": ["UNSUPPORTED family", "SoFa"],
        },
    )


def _evaluate_refusal(
    tmp_path: Path,
    *,
    exit_code: int = 1,
    timed_out: bool = False,
    status: str = "failed",
    error: str = REFUSAL_ERROR,
    outputs: dict[str, Any] | None = None,
    write_report: bool = True,
) -> Any:
    case_dir = tmp_path / "refusal"
    case_dir.mkdir(parents=True, exist_ok=True)
    report_path = case_dir / bench.REPORT_FILENAME
    report = {
        "status": status,
        "error": error,
        "outputs": {"report": str(report_path)} if outputs is None else outputs,
    }
    if write_report:
        _write_json(report_path, report)
    return bench.evaluate_case(
        _refusal_case(),
        exit_code=exit_code,
        timed_out=timed_out,
        report=report,
        report_path=report_path,
        case_dir=case_dir,
    )


def test_correct_refusal_passes_with_report_path_only(tmp_path: Path) -> None:
    result = _evaluate_refusal(tmp_path)

    assert result.passed
    assert result.positive is False
    assert result.correct_refusal is True
    assert result.constraint_compliance is None
    assert result.scene_validity is None
    assert result.failures == []


@pytest.mark.parametrize(
    ("kwargs", "failed_check"),
    [
        ({"exit_code": 0}, "nonzero_exit"),
        ({"status": "ok"}, "report_status_failed"),
        ({"error": "unsupported family only"}, "error_contains"),
        ({"outputs": {"report": "r.json", "glb": "scene.glb"}}, "no_claimed_outputs"),
        ({"timed_out": True}, "not_timed_out"),
        ({"write_report": False}, "report_written"),
    ],
)
def test_false_success_and_incomplete_refusals_fail(
    tmp_path: Path,
    kwargs: dict[str, Any],
    failed_check: str,
) -> None:
    result = _evaluate_refusal(tmp_path, **kwargs)

    assert result.correct_refusal is False
    assert result.passed is False
    assert result.checks[failed_check] is False


# ─── Aggregates ─────────────────────────────────────────────────────────────


def _metric_case(case_id: str, status: str) -> Any:
    return bench.SuiteCase(
        id=case_id,
        kind="metric",
        prompt="prompt",
        constraints={},
        expect={"status": status},
    )


def _metric_run(
    case_id: str,
    mode: str,
    duration: float,
    *,
    passed: bool,
    compliance: bool | None,
    validity: bool | None,
    refusal: bool | None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "mode": mode,
        "duration_seconds": duration,
        "passed": passed,
        "constraint_compliance": compliance,
        "scene_validity": validity,
        "correct_refusal": refusal,
    }


def test_aggregate_metrics_and_llm_minus_baseline_deltas() -> None:
    cases = [
        _metric_case("p1", "ok"),
        _metric_case("p2", "ok"),
        _metric_case("n1", "failed"),
    ]
    runs = [
        _metric_run("p1", "llm", 10.0, passed=True, compliance=True, validity=True, refusal=None),
        _metric_run("p2", "llm", 20.0, passed=False, compliance=False, validity=True, refusal=None),
        _metric_run("n1", "llm", 5.0, passed=True, compliance=None, validity=None, refusal=True),
        _metric_run("p1", "deterministic", 2.0, passed=True, compliance=True, validity=True, refusal=None),
        _metric_run("p2", "deterministic", 4.0, passed=True, compliance=True, validity=True, refusal=None),
        _metric_run("n1", "deterministic", 1.0, passed=True, compliance=None, validity=None, refusal=True),
    ]

    metrics = bench.aggregate_metrics(cases, runs, modes=("llm", "deterministic"))
    llm = metrics["llm"]
    baseline = metrics["deterministic"]

    assert llm["constraint_compliance"] == pytest.approx(0.5)
    assert llm["constraint_compliance_cases"] == {"passed": 1, "total": 2}
    assert llm["scene_validity"] == pytest.approx(1.0)
    assert llm["correct_refusal_rate"] == pytest.approx(1.0)
    assert llm["correct_refusal_rate_cases"] == {"passed": 1, "total": 1}
    assert llm["all_case_pass_rate"] == pytest.approx(2 / 3)
    assert llm["all_case_pass_rate_cases"] == {"passed": 2, "total": 3}
    assert llm["latency_seconds"]["total"] == pytest.approx(35.0)
    assert llm["latency_seconds"]["mean"] == pytest.approx(35.0 / 3)

    assert baseline["constraint_compliance"] == pytest.approx(1.0)
    assert baseline["all_case_pass_rate"] == pytest.approx(1.0)
    assert baseline["latency_seconds"]["mean"] == pytest.approx(7.0 / 3)

    comparison = bench.build_comparison(metrics)
    assert comparison is not None
    deltas = comparison["llm_minus_deterministic"]
    assert deltas["constraint_compliance"] == pytest.approx(-0.5)
    assert deltas["all_case_pass_rate"] == pytest.approx(2 / 3 - 1.0)
    assert deltas["scene_validity"] == pytest.approx(0.0)
    assert deltas["correct_refusal_rate"] == pytest.approx(0.0)


def test_aggregate_metrics_uses_null_for_undefined_rates() -> None:
    cases = [_metric_case("p1", "ok")]
    runs = [
        _metric_run("p1", "llm", 3.0, passed=True, compliance=True, validity=True, refusal=None)
    ]

    metrics = bench.aggregate_metrics(cases, runs, modes=("llm",))

    assert metrics["llm"]["correct_refusal_rate"] is None
    assert metrics["llm"]["correct_refusal_rate_cases"] == {"passed": 0, "total": 0}
    assert bench.build_comparison(metrics) is None

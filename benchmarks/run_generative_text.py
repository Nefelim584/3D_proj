#!/usr/bin/env python3
"""Run and evaluate the T4 text-to-3D benchmark against real local models.

The runner executes the real ``shapeforge generative`` CLI once per suite case
and mode, keeps every run in an isolated directory, then evaluates the written
``generative_report.json`` and exported artifacts.  Evaluation functions are
pure (apart from reading the files they validate) so they can be exercised
without a model or Blender.

Usage::

    python benchmarks/run_generative_text.py \
        --suite benchmarks/generative_text_v1.json \
        --output out/t4 --provider llamacpp \
        --base-url http://localhost:8080/v1 --model qwen2.5:7b \
        --blender /Applications/Blender.app/Contents/MacOS/Blender

Only local providers are accepted.  The runner never accepts or forwards an
API key, so an accidental cloud call cannot be benchmarked as a local result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

DEFAULT_MODES = ("llm", "deterministic")
LOCAL_PROVIDERS = frozenset({"llamacpp", "llama.cpp", "local", "ollama"})
FORBIDDEN_PROVIDERS = frozenset({"openai", "gemini", "google"})
DETERMINISTIC_REASON = "T4-baseline"

RENDER_ENGINE = "CYCLES"
RENDER_RESOLUTION = "160x120"
RENDER_SAMPLES = 2
RENDER_DENOISE = False

DEFAULT_CASE_TIMEOUT = 900.0
SUMMARY_FILENAME = "summary.json"
REPORT_FILENAME = "generative_report.json"
CONSTRAINTS_FILENAME = "constraints.json"
STDOUT_FILENAME = "stdout.log"
STDERR_FILENAME = "stderr.log"

PARAM_TOLERANCE = 1e-4
AREA_TOLERANCE = 1e-4

GLB_MAGIC = b"glTF"
GLB_JSON_CHUNK_TYPE = 0x4E4F534A
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
BLEND_SIGNATURE = b"BLENDER"
GZIP_SIGNATURE = b"\x1f\x8b"
ZSTD_SIGNATURE = b"\x28\xb5\x2f\xfd"

_SAFE_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_SUITE_KEYS = frozenset({"schema_version", "suite_id", "cases"})
_CASE_KEYS = frozenset({"id", "kind", "prompt", "constraints", "expect"})
_EXPECT_KEYS = frozenset({"status", "counts", "params", "area", "placement", "error_contains"})
_POSITIVE_ONLY_KEYS = frozenset({"counts", "params", "area", "placement"})


class BenchmarkError(RuntimeError):
    """The benchmark could not be configured or measured."""


class SuiteValidationError(BenchmarkError):
    """The suite fixture does not follow the benchmark schema."""


# ─── Suite schema ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SuiteCase:
    id: str
    kind: str
    prompt: str
    constraints: dict[str, Any]
    expect: dict[str, Any]


@dataclass(frozen=True)
class Suite:
    path: Path
    sha256: str
    schema_version: int
    suite_id: str
    cases: tuple[SuiteCase, ...]


def _reject_unknown(mapping: dict[str, Any], allowed: frozenset[str], what: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise SuiteValidationError(f"{what}: unknown field(s): {', '.join(unknown)}")


def _require_object(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SuiteValidationError(f"{what} must be an object")
    return value


def _require_nonempty_string(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SuiteValidationError(f"{what} must be a non-empty string")
    return value


def _require_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SuiteValidationError(f"{what} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise SuiteValidationError(f"{what} must be finite")
    return number


def _validate_counts(value: Any, what: str) -> None:
    counts = _require_object(value, what)
    for family, count in counts.items():
        _require_nonempty_string(family, f"{what} family")
        if isinstance(count, bool) or not isinstance(count, int):
            raise SuiteValidationError(f"{what}[{family!r}] must be an integer")
        if count < 0:
            raise SuiteValidationError(f"{what}[{family!r}] must be non-negative")


def _validate_params(value: Any, what: str) -> None:
    params = _require_object(value, what)
    for family, values in params.items():
        _require_nonempty_string(family, f"{what} family")
        values = _require_object(values, f"{what}[{family!r}]")
        for name, number in values.items():
            _require_nonempty_string(name, f"{what}[{family!r}] parameter")
            _require_number(number, f"{what}[{family!r}].{name}")


def _validate_area(value: Any, what: str) -> None:
    area = _require_object(value, what)
    _reject_unknown(area, frozenset({"width", "depth"}), what)
    for key in ("width", "depth"):
        if key not in area:
            raise SuiteValidationError(f"{what} is missing {key!r}")
        if _require_number(area[key], f"{what}.{key}") <= 0:
            raise SuiteValidationError(f"{what}.{key} must be positive")


def _validate_placement(value: Any, what: str) -> None:
    placement = _require_object(value, what)
    for family, spec in placement.items():
        _require_nonempty_string(family, f"{what} family")
        spec = _require_object(spec, f"{what}[{family!r}]")
        _reject_unknown(spec, frozenset({"mode", "depends_on"}), f"{what}[{family!r}]")
        if "mode" not in spec:
            raise SuiteValidationError(f"{what}[{family!r}] is missing 'mode'")
        _require_nonempty_string(spec["mode"], f"{what}[{family!r}].mode")
        if "depends_on" in spec:
            _require_nonempty_string(spec["depends_on"], f"{what}[{family!r}].depends_on")


def _validate_expect(value: Any, case_id: str) -> None:
    expect = _require_object(value, f"case {case_id!r}: expect")
    _reject_unknown(expect, _EXPECT_KEYS, f"case {case_id!r}: expect")
    status = expect.get("status")
    if status not in {"ok", "failed"}:
        raise SuiteValidationError(f"case {case_id!r}: expect.status must be 'ok' or 'failed'")

    if status == "ok":
        if "error_contains" in expect:
            raise SuiteValidationError(
                f"case {case_id!r}: error_contains only applies to failed expectations"
            )
    else:
        for key in _POSITIVE_ONLY_KEYS:
            if key in expect:
                raise SuiteValidationError(
                    f"case {case_id!r}: {key} cannot be asserted for a failed expectation"
                )

    if "counts" in expect:
        _validate_counts(expect["counts"], f"case {case_id!r}: expect.counts")
    if "params" in expect:
        _validate_params(expect["params"], f"case {case_id!r}: expect.params")
    if "area" in expect:
        _validate_area(expect["area"], f"case {case_id!r}: expect.area")
    if "placement" in expect:
        _validate_placement(expect["placement"], f"case {case_id!r}: expect.placement")
    if "error_contains" in expect:
        needles = expect["error_contains"]
        if not isinstance(needles, list) or not needles:
            raise SuiteValidationError(
                f"case {case_id!r}: error_contains must be a non-empty array of strings"
            )
        for needle in needles:
            _require_nonempty_string(needle, f"case {case_id!r}: error_contains entry")


def _validate_case(value: Any, index: int) -> SuiteCase:
    case = _require_object(value, f"case {index}")
    _reject_unknown(case, _CASE_KEYS, f"case {index}")

    case_id = _require_nonempty_string(case.get("id"), f"case {index}: id")
    if not _SAFE_CASE_ID.fullmatch(case_id):
        raise SuiteValidationError(
            f"case {index}: id {case_id!r} must match {_SAFE_CASE_ID.pattern} (safe directory name)"
        )
    kind = _require_nonempty_string(case.get("kind"), f"case {case_id!r}: kind")
    prompt = _require_nonempty_string(case.get("prompt"), f"case {case_id!r}: prompt")
    constraints = _require_object(case.get("constraints"), f"case {case_id!r}: constraints")
    if "expect" not in case:
        raise SuiteValidationError(f"case {case_id!r}: missing expect")
    _validate_expect(case["expect"], case_id)
    return SuiteCase(
        id=case_id,
        kind=kind,
        prompt=prompt,
        constraints=constraints,
        expect=dict(case["expect"]),
    )


def load_suite(path: str | Path) -> Suite:
    """Load and strictly validate a benchmark suite fixture."""
    suite_path = Path(path)
    try:
        raw = suite_path.read_bytes()
    except OSError as exc:
        raise SuiteValidationError(f"cannot read suite {suite_path}: {exc}") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SuiteValidationError(f"suite {suite_path} is not valid UTF-8 JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise SuiteValidationError("suite must contain a JSON object")
    _reject_unknown(payload, _SUITE_KEYS, "suite")

    version = payload.get("schema_version")
    if type(version) is not int or version != 1:
        raise SuiteValidationError("suite.schema_version must be the integer 1")
    suite_id = _require_nonempty_string(payload.get("suite_id"), "suite.suite_id")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise SuiteValidationError("suite.cases must be a non-empty array")

    cases: list[SuiteCase] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_cases):
        case = _validate_case(item, index)
        if case.id in seen:
            raise SuiteValidationError(f"duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)

    return Suite(
        path=suite_path.resolve(),
        sha256=hashlib.sha256(raw).hexdigest(),
        schema_version=version,
        suite_id=suite_id,
        cases=tuple(cases),
    )


# ─── Export validation ──────────────────────────────────────────────────────


@dataclass
class GlbValidation:
    ok: bool
    errors: list[str] = field(default_factory=list)
    node_names: list[str] = field(default_factory=list)


def read_glb_json(path: str | Path) -> dict[str, Any]:
    """Parse the JSON chunk of a binary glTF 2.0 file without loading the BIN chunk."""
    glb_path = Path(path)
    try:
        size = glb_path.stat().st_size
        with glb_path.open("rb") as handle:
            header = handle.read(12)
            if len(header) != 12:
                raise ValueError("file is shorter than the 12-byte GLB header")
            magic, version, declared_length = struct.unpack("<4sII", header)
            if magic != GLB_MAGIC:
                raise ValueError(f"bad GLB magic {magic!r}")
            if version != 2:
                raise ValueError(f"unsupported GLB container version {version}")
            if declared_length != size:
                raise ValueError(
                    f"GLB header declares {declared_length} bytes but file has {size}"
                )
            chunk_header = handle.read(8)
            if len(chunk_header) != 8:
                raise ValueError("file has no JSON chunk")
            chunk_length, chunk_type = struct.unpack("<II", chunk_header)
            if chunk_type != GLB_JSON_CHUNK_TYPE:
                raise ValueError("first GLB chunk is not JSON")
            remaining = size - 20
            if chunk_length > remaining:
                raise ValueError("GLB JSON chunk extends past the end of the file")
            data = handle.read(chunk_length)
            if len(data) != chunk_length:
                raise ValueError("GLB JSON chunk is truncated")
    except OSError as exc:
        raise ValueError(f"cannot read GLB {glb_path}: {exc}") from None

    try:
        payload = json.loads(data.rstrip(b" \t\r\n\x00").decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"GLB JSON chunk is invalid: {exc}") from None
    if not isinstance(payload, dict):
        raise ValueError("GLB JSON chunk must contain an object")
    asset = payload.get("asset")
    if not isinstance(asset, dict):
        raise ValueError("GLB JSON is missing 'asset'")
    asset_version = asset.get("version")
    if not isinstance(asset_version, str) or not asset_version.startswith("2"):
        raise ValueError("GLB asset.version must be 2.x")
    return payload


def validate_glb_export(path: str | Path, object_ids: Iterable[str]) -> GlbValidation:
    """Validate GLB 2.0 structure and that every reported object is an exported node."""
    try:
        gltf = read_glb_json(path)
    except ValueError as exc:
        return GlbValidation(ok=False, errors=[str(exc)])

    nodes = gltf.get("nodes")
    if not isinstance(nodes, list):
        return GlbValidation(ok=False, errors=["GLB JSON has no 'nodes' array"])
    named: dict[str, list[dict[str, Any]]] = {}
    node_names: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        name = node.get("name")
        if isinstance(name, str) and name:
            node_names.append(name)
            named.setdefault(name, []).append(node)

    errors: list[str] = []
    checked: list[str] = []
    for raw_id in object_ids:
        object_id = str(raw_id).strip()
        if not object_id:
            errors.append("report render object has an empty object_id")
            continue
        checked.append(object_id)
        matches = named.get(object_id)
        if not matches:
            errors.append(f"GLB has no node named {object_id!r}")
            continue
        if not any(node.get("mesh") is not None or bool(node.get("children")) for node in matches):
            errors.append(
                f"GLB node {object_id!r} has neither a mesh nor children"
            )
    return GlbValidation(ok=not errors, errors=errors, node_names=node_names)


def has_png_signature(path: str | Path) -> bool:
    try:
        with Path(path).open("rb") as handle:
            return handle.read(len(PNG_SIGNATURE)) == PNG_SIGNATURE
    except OSError:
        return False


def has_blend_signature(path: str | Path) -> bool:
    try:
        with Path(path).open("rb") as handle:
            head = handle.read(len(BLEND_SIGNATURE))
    except OSError:
        return False
    return head == BLEND_SIGNATURE or head.startswith((GZIP_SIGNATURE, ZSTD_SIGNATURE))


# ─── Case evaluation ────────────────────────────────────────────────────────


@dataclass
class Evaluation:
    passed: bool
    positive: bool
    constraint_compliance: bool | None
    scene_validity: bool | None
    correct_refusal: bool | None
    checks: dict[str, bool] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    attempt_dirs: list[str] = field(default_factory=list)
    report_status: str | None = None


@dataclass
class _OutputPaths:
    artifact_ok: bool
    spec_ok: bool
    paths: dict[str, Path]
    attempt_dirs: list[str]
    errors: list[str]
    spec_errors: list[str]


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _approx(actual: Any, expected: Any, tolerance: float) -> bool:
    if not _is_number(actual) or not _is_number(expected):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance)


def _current_report_file(report_path: str | Path | None, case_dir: Path) -> Path | None:
    if report_path is None:
        return None
    try:
        resolved = Path(report_path).resolve()
        root = case_dir.resolve()
    except OSError:
        return None
    if resolved.name != REPORT_FILENAME or resolved.parent != root:
        return None
    return resolved if resolved.is_file() else None


def _resolve_output(raw: Any, case_dir: Path) -> Path | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = case_dir / path
    try:
        resolved = path.resolve()
        root = case_dir.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(root):
        return None
    return resolved


def _check_outputs(report: dict[str, Any] | None, case_dir: Path) -> _OutputPaths:
    outputs = report.get("outputs") if isinstance(report, dict) else None
    if not isinstance(outputs, dict):
        outputs = {}
    errors: list[str] = []
    spec_errors: list[str] = []
    paths: dict[str, Path] = {}

    for key in ("render", "glb", "blend"):
        raw = outputs.get(key)
        resolved = _resolve_output(raw, case_dir)
        if resolved is None:
            if isinstance(raw, str) and raw.strip():
                errors.append(f"outputs.{key} is not inside the current case directory: {raw!r}")
            else:
                errors.append(f"outputs.{key} is missing")
            continue
        if not resolved.is_file() or resolved.stat().st_size <= 0:
            errors.append(f"outputs.{key} does not exist or is empty: {resolved}")
            continue
        paths[key] = resolved

    attempt_dirs: list[str] = []
    if len(paths) == 3:
        parents = {path.parent for path in paths.values()}
        if len(parents) != 1:
            errors.append("render, GLB and BLEND were written to different attempt directories")
        else:
            attempt = parents.pop()
            expected_root = case_dir.resolve() / "attempts"
            if (
                attempt.parent != expected_root
                or not attempt.name.startswith("attempt-")
                or not attempt.is_dir()
            ):
                errors.append(f"artifacts are not in a current attempt directory: {attempt}")
            else:
                attempt_dirs.append(str(attempt))

    spec_ok = True
    raw_spec = outputs.get("spec")
    if raw_spec not in (None, ""):
        resolved = _resolve_output(raw_spec, case_dir)
        if resolved is None:
            spec_ok = False
            spec_errors.append(f"outputs.spec is not inside the current case directory: {raw_spec!r}")
        elif not resolved.is_file() or resolved.stat().st_size <= 0:
            spec_ok = False
            spec_errors.append(f"outputs.spec does not exist or is empty: {resolved}")

    return _OutputPaths(
        artifact_ok=not errors,
        spec_ok=spec_ok,
        paths=paths,
        attempt_dirs=attempt_dirs,
        errors=errors,
        spec_errors=spec_errors,
    )


def _scene_objects(report: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not isinstance(report, dict):
        return None
    layout = report.get("layout")
    if not isinstance(layout, dict):
        return None
    scene = layout.get("scene_spec")
    if not isinstance(scene, dict):
        return None
    objects = scene.get("objects")
    if not isinstance(objects, list) or not all(isinstance(item, dict) for item in objects):
        return None
    return objects


def _plan_nodes(report: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not isinstance(report, dict):
        return None
    plan = report.get("plan")
    if not isinstance(plan, dict):
        return None
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not all(isinstance(item, dict) for item in nodes):
        return None
    return nodes


def _render_objects(report: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not isinstance(report, dict):
        return None
    rendered = report.get("render")
    if not isinstance(rendered, dict):
        return None
    objects = rendered.get("objects")
    if not isinstance(objects, list) or not all(isinstance(item, dict) for item in objects):
        return None
    return objects


def _check_counts(
    objects: list[dict[str, Any]] | None,
    expected: dict[str, Any],
    failures: list[str],
) -> bool:
    if not expected:
        return True
    if objects is None:
        failures.append("counts: layout.scene_spec.objects is missing")
        return False
    ok = True
    for family, wanted in expected.items():
        actual = sum(1 for item in objects if item.get("family") == family)
        if actual != wanted:
            ok = False
            failures.append(f"counts: {family} expected {wanted}, got {actual}")
    return ok


def _check_params(
    objects: list[dict[str, Any]] | None,
    expected: dict[str, Any],
    failures: list[str],
) -> bool:
    if not expected:
        return True
    if objects is None:
        failures.append("params: layout.scene_spec.objects is missing")
        return False
    ok = True
    for family, param_values in expected.items():
        scene_items = [item for item in objects if item.get("family") == family]
        if not scene_items:
            ok = False
            failures.append(f"params: no layout object for family {family!r}")
        for item in scene_items:
            params = item.get("params")
            for name, wanted in param_values.items():
                actual = params.get(name) if isinstance(params, dict) else None
                if not _approx(actual, wanted, PARAM_TOLERANCE):
                    ok = False
                    item_id = item.get("id") or item.get("group_id") or family
                    failures.append(
                        f"params: object {item_id!r} {family}.{name} expected {wanted}, got {actual!r}"
                    )
    return ok


def _check_area(
    objects: list[dict[str, Any]] | None,
    report: dict[str, Any] | None,
    expected: dict[str, Any],
    failures: list[str],
) -> bool:
    if not expected:
        return True
    if objects is None:
        failures.append("area: layout.scene_spec is missing")
        return False
    layout = report.get("layout") if isinstance(report, dict) else None
    scene = layout.get("scene_spec") if isinstance(layout, dict) else None
    area = scene.get("area") if isinstance(scene, dict) else None
    if not isinstance(area, dict):
        failures.append("area: layout.scene_spec.area is missing")
        return False
    ok = True
    for key in ("width", "depth"):
        actual = area.get(key)
        if not _approx(actual, expected[key], AREA_TOLERANCE):
            ok = False
            failures.append(f"area: {key} expected {expected[key]}, got {actual!r}")
    return ok


def _check_placement(
    objects: list[dict[str, Any]] | None,
    nodes: list[dict[str, Any]] | None,
    expected: dict[str, Any],
    failures: list[str],
) -> bool:
    if not expected:
        return True
    if objects is None:
        failures.append("placement: layout.scene_spec.objects is missing")
        return False
    if nodes is None:
        failures.append("placement: plan.nodes is missing")
        return False
    ok = True
    for family, spec in expected.items():
        family_nodes = [node for node in nodes if node.get("family") == family]
        family_objects = [item for item in objects if item.get("family") == family]
        if not family_nodes:
            ok = False
            failures.append(f"placement: no plan node for family {family!r}")
        if not family_objects:
            ok = False
            failures.append(f"placement: no layout object for family {family!r}")
        node_ids = {
            str(node.get("id"))
            for node in family_nodes
            if isinstance(node.get("id"), str) and node["id"].strip()
        }
        for item in family_objects:
            group_id = item.get("group_id")
            if group_id not in node_ids:
                ok = False
                failures.append(
                    f"placement: {family} object {item.get('id')!r} group_id "
                    f"{group_id!r} is not linked to a {family} plan node"
                )
        for node in family_nodes:
            placement = node.get("placement")
            mode = placement.get("mode") if isinstance(placement, dict) else None
            if mode != spec["mode"]:
                ok = False
                failures.append(
                    f"placement: {family} plan node {node.get('id')!r} mode "
                    f"expected {spec['mode']!r}, got {mode!r}"
                )
            if "depends_on" not in spec:
                continue
            wanted = spec["depends_on"]
            target_ids = {
                str(target.get("id"))
                for target in nodes
                if isinstance(target.get("id"), str)
                and (target["id"] == wanted or target.get("family") == wanted)
            }
            if not target_ids:
                ok = False
                failures.append(f"placement: {family} dependency {wanted!r} is not in plan.nodes")
                continue
            raw_deps = node.get("depends_on")
            deps = [str(dep) for dep in raw_deps] if isinstance(raw_deps, list) else []
            if not any(target in deps for target in target_ids):
                ok = False
                failures.append(
                    f"placement: {family} plan node {node.get('id')!r} depends_on "
                    f"expected {wanted!r}, got {deps!r}"
                )
    return ok


def _evaluate_positive(
    expect: dict[str, Any],
    *,
    exit_code: int,
    timed_out: bool,
    report: dict[str, Any] | None,
    report_path: str | Path | None,
    case_dir: Path,
    report_error: str | None,
) -> Evaluation:
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(name: str, condition: bool, message: str | None = None) -> bool:
        checks[name] = bool(condition)
        if not condition and message:
            failures.append(message)
        return checks[name]

    exit_ok = check(
        "exit_code_zero",
        exit_code == 0 and not timed_out,
        f"exit: expected success, got exit {exit_code}"
        + (" after timeout" if timed_out else ""),
    )
    report_file = _current_report_file(report_path, case_dir)
    report_written = check(
        "report_written",
        report_file is not None,
        "report: generative_report.json was not written in the current case directory",
    )
    report_loaded = check(
        "report_loaded",
        isinstance(report, dict),
        report_error or "report: generative_report.json is not a JSON object",
    )

    layout = report.get("layout") if isinstance(report, dict) else None
    scene = layout.get("scene_spec") if isinstance(layout, dict) else None
    objects = _scene_objects(report)
    nodes = _plan_nodes(report)
    render_objects = _render_objects(report)

    status_ok = check(
        "report_status_ok",
        isinstance(report, dict) and report.get("status") == "ok",
        f"report: status expected 'ok', got {report.get('status') if isinstance(report, dict) else None!r}",
    )
    validated = check(
        "layout_validated",
        isinstance(layout, dict) and layout.get("validated") is True,
        "layout: validated is not true",
    )
    scene_ok = check(
        "layout_scene",
        isinstance(scene, dict) and objects is not None and bool(objects),
        "layout: scene_spec.objects is missing or empty",
    )
    plan_ok = check(
        "plan_nodes",
        nodes is not None and bool(nodes),
        "plan: nodes are missing or empty",
    )
    render_ok = check(
        "render_objects",
        render_objects is not None and bool(render_objects),
        "render: objects are missing or empty",
    )

    counts_ok = _check_counts(objects, expect.get("counts") or {}, failures)
    checks["counts"] = counts_ok
    params_ok = _check_params(objects, expect.get("params") or {}, failures)
    checks["params"] = params_ok
    area_ok = _check_area(objects, report, expect.get("area") or {}, failures)
    checks["area"] = area_ok
    placement_ok = _check_placement(objects, nodes, expect.get("placement") or {}, failures)
    checks["placement"] = placement_ok

    output_check = _check_outputs(report, case_dir)
    artifacts_ok = check(
        "artifacts",
        output_check.artifact_ok,
        "; ".join(output_check.errors) or None,
    )
    spec_ok = check(
        "spec_artifact",
        output_check.spec_ok,
        "; ".join(output_check.spec_errors) or None,
    )

    png_path = output_check.paths.get("render")
    blend_path = output_check.paths.get("blend")
    glb_path = output_check.paths.get("glb")
    png_ok = check(
        "png_signature",
        png_path is not None and has_png_signature(png_path),
        "render: file does not have a PNG signature",
    )
    blend_ok = check(
        "blend_signature",
        blend_path is not None and has_blend_signature(blend_path),
        "blend: file does not have a BLEND, gzip or Zstandard signature",
    )

    object_ids: list[str] = []
    if render_objects is not None:
        for item in render_objects:
            value = item.get("object_id")
            if isinstance(value, str) and value.strip():
                object_ids.append(value.strip())
    glb_check = (
        validate_glb_export(glb_path, object_ids)
        if glb_path is not None
        else GlbValidation(ok=False, errors=["GLB artifact is missing"])
    )
    glb_ok = check(
        "glb_export",
        glb_check.ok and bool(object_ids),
        "; ".join(glb_check.errors) or "render: no object ids to verify in GLB",
    )

    scene_validity = bool(
        exit_ok
        and report_written
        and report_loaded
        and status_ok
        and render_ok
        and artifacts_ok
        and png_ok
        and blend_ok
        and glb_ok
    )
    constraint_compliance = bool(
        exit_ok
        and report_written
        and report_loaded
        and status_ok
        and validated
        and scene_ok
        and counts_ok
        and params_ok
        and area_ok
        and placement_ok
    )
    report_structure = bool(scene_ok and plan_ok and render_ok)
    passed = bool(constraint_compliance and scene_validity and report_structure and spec_ok)

    return Evaluation(
        passed=passed,
        positive=True,
        constraint_compliance=constraint_compliance,
        scene_validity=scene_validity,
        correct_refusal=None,
        checks=checks,
        failures=failures,
        artifacts=dict(report.get("outputs") or {}) if isinstance(report, dict) else {},
        attempt_dirs=output_check.attempt_dirs,
        report_status=report.get("status") if isinstance(report, dict) else None,
    )


def _evaluate_negative(
    expect: dict[str, Any],
    *,
    exit_code: int,
    timed_out: bool,
    report: dict[str, Any] | None,
    report_path: str | Path | None,
    case_dir: Path,
    report_error: str | None,
) -> Evaluation:
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(name: str, condition: bool, message: str | None = None) -> bool:
        checks[name] = bool(condition)
        if not condition and message:
            failures.append(message)
        return checks[name]

    not_timed_out = check(
        "not_timed_out",
        not timed_out,
        "exit: timed out instead of refusing the request",
    )
    nonzero = check(
        "nonzero_exit",
        exit_code != 0,
        f"exit: expected a nonzero exit code, got {exit_code}",
    )
    report_file = _current_report_file(report_path, case_dir)
    report_written = check(
        "report_written",
        report_file is not None,
        "report: generative_report.json was not written in the current case directory",
    )
    report_loaded = check(
        "report_loaded",
        isinstance(report, dict),
        report_error or "report: generative_report.json is not a JSON object",
    )
    status_failed = check(
        "report_status_failed",
        isinstance(report, dict) and report.get("status") == "failed",
        f"report: status expected 'failed', got {report.get('status') if isinstance(report, dict) else None!r}",
    )

    outputs = report.get("outputs") if isinstance(report, dict) else None
    outputs = outputs if isinstance(outputs, dict) else {}
    claimed = [
        key for key in ("render", "glb", "blend", "spec")
        if outputs.get(key) not in (None, "")
    ]
    no_claims = check(
        "no_claimed_outputs",
        not claimed,
        f"report: claimed artifact output(s) for a refusal: {', '.join(claimed)}",
    )

    error_text = report.get("error") if isinstance(report, dict) else None
    haystack = str(error_text or "").casefold()
    missing = [
        needle for needle in expect.get("error_contains") or []
        if needle.casefold() not in haystack
    ]
    error_ok = check(
        "error_contains",
        not missing,
        "report.error is missing expected substring(s): "
        + ", ".join(repr(needle) for needle in missing),
    )

    refused = bool(
        not_timed_out
        and nonzero
        and report_written
        and report_loaded
        and status_failed
        and no_claims
        and error_ok
    )
    return Evaluation(
        passed=refused,
        positive=False,
        constraint_compliance=None,
        scene_validity=None,
        correct_refusal=refused,
        checks=checks,
        failures=failures,
        artifacts=dict(outputs),
        report_status=report.get("status") if isinstance(report, dict) else None,
    )


def evaluate_case(
    case: SuiteCase,
    *,
    exit_code: int,
    timed_out: bool,
    report: dict[str, Any] | None,
    report_path: str | Path | None,
    case_dir: str | Path,
    report_error: str | None = None,
) -> Evaluation:
    """Evaluate one CLI run against the case's expectation."""
    case_dir = Path(case_dir)
    if case.expect.get("status") == "ok":
        return _evaluate_positive(
            case.expect,
            exit_code=exit_code,
            timed_out=timed_out,
            report=report,
            report_path=report_path,
            case_dir=case_dir,
            report_error=report_error,
        )
    return _evaluate_negative(
        case.expect,
        exit_code=exit_code,
        timed_out=timed_out,
        report=report,
        report_path=report_path,
        case_dir=case_dir,
        report_error=report_error,
    )


# ─── Aggregates ─────────────────────────────────────────────────────────────


def _rate(flags: Sequence[bool]) -> float | None:
    return None if not flags else sum(1 for flag in flags if flag) / len(flags)


def _metric(flags: Sequence[bool], key: str) -> dict[str, Any]:
    passed = sum(1 for flag in flags if flag)
    return {
        key: _rate(flags),
        f"{key}_cases": {"passed": passed, "total": len(flags)},
    }


def aggregate_metrics(
    cases: Sequence[SuiteCase],
    runs: Sequence[dict[str, Any]],
    *,
    modes: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-mode benchmark metrics from detailed run records."""
    by_id = {case.id: case for case in cases}
    selected = list(modes) if modes is not None else sorted({str(run["mode"]) for run in runs})
    metrics: dict[str, dict[str, Any]] = {}

    for mode in selected:
        mode_runs = [run for run in runs if run.get("mode") == mode]
        positive: list[dict[str, Any]] = []
        refusals: list[dict[str, Any]] = []
        for run in mode_runs:
            case = by_id.get(str(run.get("case_id")))
            if case is None:
                continue
            if case.expect.get("status") == "ok":
                positive.append(run)
            else:
                refusals.append(run)

        compliance = [bool(run.get("constraint_compliance")) for run in positive]
        validity = [bool(run.get("scene_validity")) for run in positive]
        refusal = [bool(run.get("correct_refusal")) for run in refusals]
        all_pass = [bool(run.get("passed")) for run in mode_runs]
        durations = [float(run.get("duration_seconds") or 0.0) for run in mode_runs]
        total_latency = sum(durations)

        entry: dict[str, Any] = {
            "case_count": len(mode_runs),
            "positive_case_count": len(positive),
            "refusal_case_count": len(refusals),
        }
        entry.update(_metric(compliance, "constraint_compliance"))
        entry.update(_metric(validity, "scene_validity"))
        entry.update(_metric(refusal, "correct_refusal_rate"))
        entry.update(_metric(all_pass, "all_case_pass_rate"))
        entry["latency_seconds"] = {
            "total": total_latency,
            "mean": (total_latency / len(durations)) if durations else None,
        }
        metrics[mode] = entry
    return metrics


def build_comparison(metrics: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Return LLM-minus-deterministic metric deltas when both modes ran."""
    if "llm" not in metrics or "deterministic" not in metrics:
        return None
    llm = metrics["llm"]
    baseline = metrics["deterministic"]
    deltas: dict[str, float | None] = {}
    for key in (
        "constraint_compliance",
        "scene_validity",
        "correct_refusal_rate",
        "all_case_pass_rate",
    ):
        first, second = llm.get(key), baseline.get(key)
        deltas[key] = (
            float(first) - float(second)
            if isinstance(first, (int, float)) and isinstance(second, (int, float))
            else None
        )
    return {"llm_minus_deterministic": deltas}


# ─── Process execution ──────────────────────────────────────────────────────


@dataclass
class ProcessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def _kill_process_group(process: subprocess.Popen[str]) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except (ProcessLookupError, PermissionError):
            pass
        else:
            return
    try:
        process.kill()
    except OSError:
        pass


def run_bounded(
    command: Sequence[str],
    *,
    cwd: Path,
    timeout: float,
    env: dict[str, str] | None = None,
) -> ProcessResult:
    """Run a command with a deadline and kill its whole process group on timeout."""
    kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(list(command), **kwargs)
    except OSError as exc:
        raise BenchmarkError(f"cannot start {command[0]!r}: {exc}") from None

    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(process)
        try:
            stdout, stderr = process.communicate(timeout=10.0)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
    except BaseException:
        _kill_process_group(process)
        raise

    return ProcessResult(
        returncode=process.returncode if process.returncode is not None else -1,
        stdout=stdout or "",
        stderr=stderr or "",
        timed_out=timed_out,
    )


# ─── CLI commands and orchestration ─────────────────────────────────────────


def normalize_provider(value: str) -> str:
    provider = str(value).strip().lower()
    if provider in FORBIDDEN_PROVIDERS:
        raise BenchmarkError(
            f"provider {value!r} is not local; use one of: {', '.join(sorted(LOCAL_PROVIDERS))}"
        )
    if provider not in LOCAL_PROVIDERS:
        raise BenchmarkError(
            f"unsupported local provider {value!r}; use one of: {', '.join(sorted(LOCAL_PROVIDERS))}"
        )
    return provider


def normalize_modes(value: str | Sequence[str]) -> tuple[str, ...]:
    raw = value.split(",") if isinstance(value, str) else list(value)
    modes: list[str] = []
    for item in raw:
        mode = str(item).strip().lower()
        if not mode:
            continue
        if mode not in DEFAULT_MODES:
            raise BenchmarkError(f"unknown mode {item!r}; use llm and/or deterministic")
        if mode in modes:
            raise BenchmarkError(f"duplicate mode {mode!r}")
        modes.append(mode)
    if not modes:
        raise BenchmarkError("at least one mode is required")
    return tuple(modes)


def validate_base_url(value: str) -> str:
    text = str(value).strip()
    parts = urlsplit(text)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise BenchmarkError("--base-url must be an http(s) URL")
    if parts.username or parts.password:
        raise BenchmarkError("--base-url must not contain credentials")
    if parts.query or parts.fragment:
        raise BenchmarkError("--base-url must not contain a query or fragment")
    if parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise BenchmarkError("--base-url must point to a loopback address")
    return text.rstrip("/")


def validate_case_timeout(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise BenchmarkError("--case-timeout must be a positive number of seconds")
    return float(value)


def resolve_blender(value: str) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    found = shutil.which(value)
    if found:
        return Path(found).resolve()
    raise BenchmarkError(f"Blender executable not found: {value}")


def parse_blender_version(text: str) -> str:
    for line in text.splitlines():
        match = re.search(r"Blender\s+([0-9]+(?:\.[0-9]+)+)", line, re.IGNORECASE)
        if match:
            return match.group(1)
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return "unknown"


def blender_version(executable: Path) -> str:
    try:
        result = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BenchmarkError(f"cannot query Blender version from {executable}: {exc}") from None
    output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    if result.returncode != 0:
        raise BenchmarkError(f"Blender version command failed with exit {result.returncode}")
    version = parse_blender_version(output)
    if version == "unknown":
        raise BenchmarkError("Blender version command produced no version output")
    return version


def build_case_command(
    *,
    mode: str,
    prompt: str,
    constraints_path: Path,
    output_dir: Path,
    blender: Path,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> list[str]:
    """Build the real CLI invocation for one case and mode."""
    if mode not in DEFAULT_MODES:
        raise BenchmarkError(f"unknown mode {mode!r}")
    command = [
        sys.executable,
        "-m",
        "shapeforge.cli",
        "generative",
        "--constraints",
        str(constraints_path),
        "--output",
        str(output_dir),
        "--blender",
        str(blender),
        "--engine",
        RENDER_ENGINE,
        "--resolution",
        RENDER_RESOLUTION,
        "--samples",
        str(RENDER_SAMPLES),
        "--no-denoiser",
    ]
    if mode == "deterministic":
        command.extend(["--deterministic", "--deterministic-reason", DETERMINISTIC_REASON])
    else:
        if not provider or not base_url or not model:
            raise BenchmarkError("llm mode requires provider, base-url and model")
        command.extend(
            ["--provider", provider, "--base-url", base_url, "--model", model]
        )
    # Never add --api-key: local providers must not need or receive a secret.
    command.extend(["--", prompt])
    return command


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    if SRC_ROOT.is_dir():
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(SRC_ROOT) + (os.pathsep + existing if existing else "")
    return env


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_report(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "report: generative_report.json was not written"
    except OSError as exc:
        return None, f"report: cannot read generative_report.json: {exc}"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"report: generative_report.json is invalid JSON: {exc}"
    if not isinstance(payload, dict):
        return None, "report: generative_report.json must contain an object"
    return payload, None


@dataclass
class RunOptions:
    output_dir: Path
    provider: str
    base_url: str | None
    model: str | None
    blender: Path
    case_timeout: float = DEFAULT_CASE_TIMEOUT
    modes: tuple[str, ...] = DEFAULT_MODES


def run_case_mode(case: SuiteCase, mode: str, options: RunOptions) -> dict[str, Any]:
    case_dir = options.output_dir / "cases" / mode / case.id
    case_dir.mkdir(parents=True)
    constraints_path = case_dir / CONSTRAINTS_FILENAME
    _write_json(constraints_path, case.constraints)
    command = build_case_command(
        mode=mode,
        prompt=case.prompt,
        constraints_path=constraints_path,
        output_dir=case_dir,
        blender=options.blender,
        provider=options.provider if mode == "llm" else None,
        base_url=options.base_url if mode == "llm" else None,
        model=options.model if mode == "llm" else None,
    )

    started = time.perf_counter()
    process = run_bounded(
        command,
        cwd=case_dir,
        timeout=options.case_timeout,
        env=_child_env(),
    )
    duration = time.perf_counter() - started
    stdout_path = case_dir / STDOUT_FILENAME
    stderr_path = case_dir / STDERR_FILENAME
    stdout_path.write_text(process.stdout, encoding="utf-8")
    stderr_path.write_text(process.stderr, encoding="utf-8")

    report_path = case_dir / REPORT_FILENAME
    report, report_error = read_report(report_path)
    evaluation = evaluate_case(
        case,
        exit_code=process.returncode,
        timed_out=process.timed_out,
        report=report,
        report_path=report_path,
        case_dir=case_dir,
        report_error=report_error,
    )
    planning = report.get("planning") if isinstance(report, dict) else None
    planning = planning if isinstance(planning, dict) else {}
    return {
        "case_id": case.id,
        "mode": mode,
        "command": command,
        "exit_code": process.returncode,
        "timed_out": process.timed_out,
        "duration_seconds": duration,
        "output_dir": str(case_dir),
        "constraints_path": str(constraints_path),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "report_path": str(report_path),
        "report_error": report_error,
        "report_status": evaluation.report_status,
        "requested_model": options.model if mode == "llm" else None,
        "reported_requested_model": planning.get("requested_model"),
        "response_model": planning.get("response_model"),
        "provider": planning.get("provider"),
        "planning_mode": planning.get("mode"),
        "outputs": evaluation.artifacts,
        "attempt_dirs": evaluation.attempt_dirs,
        "passed": evaluation.passed,
        "constraint_compliance": evaluation.constraint_compliance,
        "scene_validity": evaluation.scene_validity,
        "correct_refusal": evaluation.correct_refusal,
        "checks": evaluation.checks,
        "failures": evaluation.failures,
    }


def utc_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_summary(
    *,
    suite: Suite,
    options: RunOptions,
    blender_version_value: str,
    case_details: list[dict[str, Any]],
    metrics: dict[str, dict[str, Any]],
    timestamp: str | None = None,
    python_version: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "suite": {
            "id": suite.suite_id,
            "sha256": suite.sha256,
            "path": str(suite.path),
            "case_count": len(suite.cases),
        },
        "timestamp_utc": timestamp or utc_timestamp(),
        "python_version": python_version or platform.python_version(),
        "python_executable": sys.executable,
        "blender_version": blender_version_value,
        "settings": {
            "modes": list(options.modes),
            "provider": options.provider,
            "base_url": options.base_url,
            "model": options.model,
            "case_timeout_seconds": options.case_timeout,
            "blender": str(options.blender),
            "output_dir": str(options.output_dir),
            "deterministic_reason": DETERMINISTIC_REASON,
            "render": {
                "engine": RENDER_ENGINE,
                "resolution": RENDER_RESOLUTION,
                "samples": RENDER_SAMPLES,
                "denoise": RENDER_DENOISE,
            },
        },
        "metrics": metrics,
        "comparison": build_comparison(metrics),
        "cases": case_details,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the T4 text-to-3D benchmark against a local model and Blender.",
    )
    parser.add_argument("--suite", required=True, help="Benchmark suite JSON")
    parser.add_argument("--output", required=True, help="Directory for runs and summary.json")
    parser.add_argument(
        "--provider",
        default="llamacpp",
        help="Local provider: llamacpp, local or ollama (cloud providers are rejected)",
    )
    parser.add_argument("--base-url", help="Local OpenAI-compatible base URL")
    parser.add_argument("--model", help="Requested model id")
    parser.add_argument("--blender", required=True, help="Blender executable")
    parser.add_argument(
        "--case-timeout",
        type=float,
        default=DEFAULT_CASE_TIMEOUT,
        help=f"Per-case timeout in seconds (default: {DEFAULT_CASE_TIMEOUT:g})",
    )
    parser.add_argument(
        "--modes",
        default=",".join(DEFAULT_MODES),
        help="Comma-separated modes: llm,deterministic (default: both)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        provider = normalize_provider(args.provider)
        modes = normalize_modes(args.modes)
        case_timeout = validate_case_timeout(args.case_timeout)
        suite = load_suite(args.suite)

        base_url = None
        model = None
        if "llm" in modes:
            if not args.base_url:
                raise BenchmarkError("--base-url is required for llm mode")
            if not args.model or not args.model.strip():
                raise BenchmarkError("--model is required for llm mode")
            base_url = validate_base_url(args.base_url)
            model = args.model.strip()

        output_dir = Path(args.output).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            raise BenchmarkError(f"output directory must be empty: {output_dir}")

        blender = resolve_blender(args.blender)
        version = blender_version(blender)
    except (BenchmarkError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    options = RunOptions(
        output_dir=output_dir,
        provider=provider,
        base_url=base_url,
        model=model,
        blender=blender,
        case_timeout=case_timeout,
        modes=modes,
    )

    print(
        f"Suite {suite.suite_id}: {len(suite.cases)} case(s), "
        f"modes {', '.join(modes)}"
    )
    case_details: list[dict[str, Any]] = []
    flat_runs: list[dict[str, Any]] = []
    try:
        for case in suite.cases:
            runs: dict[str, dict[str, Any]] = {}
            for mode in modes:
                detail = run_case_mode(case, mode, options)
                runs[mode] = detail
                flat_runs.append(detail)
                state = "pass" if detail["passed"] else "FAIL"
                print(
                    f"[{mode}] {case.id}: {state} "
                    f"({detail['duration_seconds']:.1f}s, exit {detail['exit_code']})"
                )
            case_details.append(
                {
                    "id": case.id,
                    "kind": case.kind,
                    "prompt": case.prompt,
                    "constraints": case.constraints,
                    "expect": case.expect,
                    "runs": runs,
                }
            )

        metrics = aggregate_metrics(suite.cases, flat_runs, modes=modes)
        summary = build_summary(
            suite=suite,
            options=options,
            blender_version_value=version,
            case_details=case_details,
            metrics=metrics,
        )
        summary_path = output_dir / SUMMARY_FILENAME
        _write_json(summary_path, summary)
    except (BenchmarkError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

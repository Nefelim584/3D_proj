"""End-to-end acceptance checks for the part-decomposition pipeline (A5).

The checks read the ``assembly_report.json`` produced by ``assembly-compose``.
They verify that the object's composition came from the planner, that every
part got its own geometry and material call, that the model chose each
construction method, and that validation results are recorded per part. The
offline rebuild is checked by the caller, because it runs a separate command.

This module uses only the standard library so it also runs in Blender's Python.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["acceptance_summary", "verify_assembly_acceptance", "verify_combined_acceptance"]

_METHODS = frozenset({"mesh", "procedural", "recipe"})
_VALID_VERIFICATION_METHODS = frozenset({
    "analytic",
    "mesh_measurement",
    "map_analysis",
    "image_comparison",
    "vlm_observation",
    "manual",
})


def verify_assembly_acceptance(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a check-by-check verdict for one compose report."""
    checks: list[dict[str, Any]] = []

    def record(identifier: str, description: str, ok: bool, detail: str) -> None:
        checks.append({"id": identifier, "description": description, "ok": ok, "detail": detail})

    plan = _mapping(report.get("plan"))
    parts = _sequence(plan.get("parts"))
    part_ids = [item["id"] for item in parts if isinstance(item, Mapping) and isinstance(item.get("id"), str)]
    instances = _sequence(plan.get("instances"))
    instance_ids = [item["id"] for item in instances if isinstance(item, Mapping) and isinstance(item.get("id"), str)]
    step_status = {
        step["name"]: step.get("status")
        for step in _sequence(report.get("steps"))
        if isinstance(step, Mapping) and isinstance(step.get("name"), str)
    }

    record(
        "planner_decomposition",
        "The planner produced a validated decomposition with parts and instances",
        bool(part_ids) and len(instance_ids) == len(instances)
        and step_status.get("Assembly Planning") == "completed",
        f"{len(part_ids)} part(s), {len(instance_ids)} instance(s), "
        f"planner step {step_status.get('Assembly Planning')!r}",
    )

    geometries = _by_part(report.get("part_geometries"))
    materials = _by_part(report.get("part_materials"))

    missing_geometry = [part_id for part_id in part_ids if part_id not in geometries]
    record(
        "geometry_per_part",
        "Every part has its own geometry call and artifact",
        not missing_geometry
        and all(step_status.get(f"Part Geometry: {part_id}") == "completed" for part_id in part_ids),
        "missing: " + ", ".join(missing_geometry) if missing_geometry else "all parts covered",
    )
    missing_material = [part_id for part_id in part_ids if part_id not in materials]
    record(
        "material_per_part",
        "Every part has its own material call and artifact",
        not missing_material
        and all(step_status.get(f"Part Material: {part_id}") == "completed" for part_id in part_ids),
        "missing: " + ", ".join(missing_material) if missing_material else "all parts covered",
    )

    methods: dict[str, str] = {}
    method_errors: list[str] = []
    for part_id in part_ids:
        geometry = _mapping(geometries.get(part_id, {}).get("geometry"))
        method = geometry.get("method")
        methods[part_id] = str(method)
        if method not in _METHODS:
            method_errors.append(f"{part_id}: method {method!r}")
        if any(key in geometry for key in ("family", "preset", "catalog_id")):
            method_errors.append(f"{part_id}: geometry refers to a family or preset")
        if method == "recipe" and not isinstance(geometry.get("recipe"), dict):
            method_errors.append(f"{part_id}: recipe geometry has no recipe object")
    record(
        "model_chosen_construction",
        "The model chose mesh, procedural or recipe for every part, without a family fallback",
        not method_errors and bool(methods),
        "; ".join(method_errors) if method_errors else ", ".join(sorted(set(methods.values()))),
    )

    composition = _mapping(report.get("composition"))
    solved = _mapping(composition.get("composition"))
    placed = _sequence(solved.get("instances"))
    joints = _sequence(_mapping(composition.get("settings")).get("joints"))
    root = plan.get("root")
    placed_ids = {item.get("id") for item in placed if isinstance(item, Mapping)}
    joint_children = {item.get("child") for item in joints if isinstance(item, Mapping)}
    expected_children = {instance_id for instance_id in instance_ids if instance_id != root}
    composition_ok = (
        step_status.get("Assembly Composition") == "completed"
        and placed_ids == set(instance_ids)
        and joint_children == expected_children
    )
    record(
        "composition_from_model",
        "Composition was solved from the model's joint decisions for every instance",
        composition_ok,
        f"placed {len(placed_ids)}/{len(instance_ids)}, joints {len(joint_children)}/{len(expected_children)}",
    )

    size_ok, size_detail = _check_bounds(solved)
    record(
        "composition_bounds",
        "Solved transforms agree with the stored bounds and final size",
        size_ok,
        size_detail,
    )

    rounds = _sequence(_mapping(report.get("repair")).get("rounds"))
    trace_errors: list[str] = []
    for section, label in (("geometry", "geometry"), ("materials", "material")):
        part_traces = _mapping(report.get(section))
        for part_id in part_ids:
            trace = part_traces.get(part_id)
            shared = _mapping(trace).get("shared_with") if section == "materials" else None
            if isinstance(shared, str) and shared in part_ids and shared != part_id:
                trace = part_traces.get(shared)
            source = _mapping(trace).get("reused_from_round")
            if source == "checkpoint":
                if _mapping(trace).get("error") or _mapping(trace).get("attempts") != 0:
                    trace_errors.append(f"{label} {part_id}: invalid reused artifact")
                continue
            if source is not None:
                if type(source) is not int or not 1 <= source < len(rounds):
                    trace_errors.append(f"{label} {part_id}: invalid reuse source")
                    continue
                original = _mapping(_mapping(rounds[source - 1]).get(section))
                if _mapping(original.get(part_id)).get("error") or _mapping(trace).get("attempts") != 0:
                    trace_errors.append(f"{label} {part_id}: invalid reused artifact")
                    continue
                trace = original.get(part_id)
            _has_attempt(trace_errors, f"{label} {part_id}", trace)
    _has_attempt(trace_errors, "composition", report.get("composition_trace"))
    record(
        "validation_recorded",
        "Attempts and validation errors are recorded for each part and the composition",
        not trace_errors,
        "; ".join(trace_errors) if trace_errors else "all traces present",
    )

    failed = [check["id"] for check in checks if not check["ok"]]
    return {
        "status": "ok" if not failed else "failed",
        "checks": checks,
        "failed": failed,
    }


def verify_combined_acceptance(report: Mapping[str, Any]) -> dict[str, Any]:
    """F27 acceptance gate combining A5 technical checks with measurement & visual-critic invariants."""
    base = verify_assembly_acceptance(report)
    checks: list[dict[str, Any]] = list(base["checks"])

    def record(identifier: str, description: str, ok: bool, detail: str) -> None:
        checks.append({"id": identifier, "description": description, "ok": ok, "detail": detail})

    scene = _mapping(report.get("scene"))
    diag = _mapping(scene.get("diagnostic"))
    requested = bool(scene.get("requested"))
    if requested:
        unavailable = diag.get("status") == "unavailable" or scene.get("status") == "unverified"
        if diag.get("status") == "unavailable":
            record(
                "visual_review_executed",
                "Requested visual review must not pass silently when projector, model, or frame is unavailable",
                False,
                str(diag.get("detail") or diag.get("reason") or "visual review unavailable"),
            )
        else:
            record(
                "visual_review_executed",
                "Requested visual review completed with an explicit verdict",
                not unavailable and scene.get("status") == "approved",
                f"scene status={scene.get('status')!r}",
            )

    combined = _mapping(report.get("combined_review"))
    if combined:
        raw_results = _sequence(combined.get("results"))
        bad_methods = [
            str(item.get("check_id"))
            for item in raw_results
            if isinstance(item, Mapping) and item.get("method") not in _VALID_VERIFICATION_METHODS
        ]
        record(
            "verification_methods_bound",
            "Every F27 review result binds one explicit non-substitutable verification method",
            bool(raw_results) and not bad_methods,
            "invalid method on: " + ", ".join(bad_methods) if bad_methods else f"{len(raw_results)} bound check(s)",
        )
        overall = combined.get("overall_status")
        pub_status = combined.get("publication_status")
        unverified_or_fail = [
            str(item.get("check_id"))
            for item in raw_results
            if isinstance(item, Mapping) and item.get("required", True) and item.get("status") != "pass"
        ]
        gate_ok = overall == "pass" and not unverified_or_fail and pub_status == "accepted"
        record(
            "combined_review_verdict",
            "Measurements and independent visual critic agree without unverified or failing required checks",
            gate_ok,
            (
                f"overall={overall!r}, publication={pub_status!r}, "
                f"non-passing={', '.join(unverified_or_fail) or 'none'}"
            ),
        )

    failed = [check["id"] for check in checks if not check["ok"]]
    return {
        "status": "ok" if not failed else "failed",
        "checks": checks,
        "failed": failed,
    }


def acceptance_summary(report: Mapping[str, Any]) -> str:
    """One-line verdict used by the CLI."""
    verdict = verify_assembly_acceptance(report)
    if verdict["status"] == "ok":
        return f"Acceptance: ok ({len(verdict['checks'])} checks)"
    return f"Acceptance: failed ({', '.join(verdict['failed'])})"


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _sequence(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _by_part(value: object) -> dict[str, Mapping[str, Any]]:
    return {
        item["part_id"]: item
        for item in _sequence(value)
        if isinstance(item, Mapping) and isinstance(item.get("part_id"), str)
    }


def _has_attempt(errors: list[str], label: str, trace: object) -> bool:
    if not isinstance(trace, Mapping):
        errors.append(f"{label}: no trace")
        return False
    attempts = trace.get("attempts")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        errors.append(f"{label}: no attempt count")
        return False
    if not isinstance(trace.get("validation_errors"), list):
        errors.append(f"{label}: no validation errors list")
        return False
    return True


def _check_bounds(solved: Mapping[str, Any]) -> tuple[bool, str]:
    bounds = _mapping(solved.get("bounds"))
    low, high = bounds.get("min"), bounds.get("max")
    size = solved.get("size_m")
    if not (
        isinstance(low, Sequence) and isinstance(high, Sequence) and isinstance(size, Sequence)
        and len(low) == len(high) == len(size) == 3
    ):
        return False, "missing bounds or size"
    for index in range(3):
        values = (low[index], high[index], size[index])
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                   for value in values):
            return False, "non-finite bounds"
        if high[index] <= low[index] or size[index] <= 0:
            return False, "empty bounds"
        if abs((high[index] - low[index]) - size[index]) > 1e-6:
            return False, f"axis {index}: bounds {high[index] - low[index]:.6f} != size {size[index]:.6f}"
    return True, "bounds and size agree"

"""Score exported headboard geometry against a fixed request and its replay."""

from __future__ import annotations

import math
from typing import Any


def score_silhouette(case: dict[str, Any], status: str, top_samples: list[float] | None) -> dict[str, Any]:
    expected = case.get("expected_top")
    if expected is None:
        return {"matches_request": status == "rejected", "max_error": None}
    if status != "rendered" or not top_samples or len(top_samples) != len(expected):
        return {"matches_request": False, "max_error": None}
    error = max(abs(a - b) for a, b in zip(expected, top_samples, strict=True))
    return {"matches_request": error <= case["tolerance"], "max_error": error}


def _near(a: list[float], b: list[float], abs_tol: float) -> bool:
    return len(a) == len(b) and all(math.isclose(x, y, abs_tol=abs_tol) for x, y in zip(a, b, strict=True))


def _same_shape(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        a["triangles"] == b["triangles"]
        and _near(a["dimensions_m"], b["dimensions_m"], 1e-5)
        and _near(a["top_samples"], b["top_samples"], 1e-5)
        and math.isclose(a["volume_m3"], b["volume_m3"], abs_tol=1e-6)
    )


def compare_exports(exports: dict[str, Any], replay: dict[str, Any]) -> dict[str, bool]:
    formats = ("blend", "glb")
    measurements = tuple(series[ext] for series in (exports, replay) for ext in formats)
    return {
        "topology_consistent": all(m["valid"] for m in measurements),
        "texture_grain_present": all(m["oak_texture"] and m["grain_along_x"] for m in measurements),
        "geometry_same": all(_same_shape(measurements[0], m) for m in measurements[1:]),
        "fingerprint_equal": all(exports[ext]["fingerprint"] == replay[ext]["fingerprint"] for ext in formats),
    }

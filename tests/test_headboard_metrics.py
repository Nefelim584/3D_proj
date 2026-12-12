"""Consumer-visible benchmark decisions for silhouettes and rebuilt exports."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from benchmarks.headboard_metrics import compare_exports, score_silhouette
from benchmarks.run_headboard import _design


@pytest.mark.parametrize("status", ["error", "rendered", "rejected"])
def test_only_rejection_passes_impossible_shape(status: str) -> None:
    assert score_silhouette({}, status, None)["matches_request"] is (status == "rejected")


def test_score_rejects_flat_and_mirrored_silhouettes() -> None:
    suite_path = Path(__file__).resolve().parents[1] / "benchmarks" / "headboard_v1.json"
    suite = json.loads(suite_path.read_text())
    slope = next(c for c in suite["cases"] if c["id"] == "asymmetry")
    samples = [1.0 - 0.58 * (i / 8) for i in range(9)]
    assert score_silhouette(slope, "rendered", samples)["matches_request"]
    assert not score_silhouette(slope, "rendered", list(reversed(samples)))["matches_request"]
    assert not score_silhouette(slope, "rendered", [1.0] * 9)["matches_request"]
    assert not score_silhouette(slope, "rendered", samples[:-1])["matches_request"]


@pytest.mark.parametrize(("deviation", "failed_check"), [
    ({"valid": False}, "topology_consistent"),
    ({"oak_texture": False}, "texture_grain_present"),
    ({"grain_along_x": False}, "texture_grain_present"),
    ({"top_samples": [1.0] * 9}, "geometry_same"),
    ({"dimensions_m": [1.6, 0.05, 0.8]}, "geometry_same"),
    ({"fingerprint": "other"}, "fingerprint_equal"),
])
def test_detects_mismatch_in_second_glb(deviation: dict, failed_check: str) -> None:
    blend = {
        "valid": True, "oak_texture": True, "grain_along_x": True, "fingerprint": "blend-hash",
        "top_samples": [0.6, 0.7, 0.8, 0.9, 1, 0.9, 0.8, 0.7, 0.6],
        "dimensions_m": [1.6, 0.06, 0.8], "volume_m3": 0.062, "polygons": 22, "triangles": 32,
    }
    glb = {**blend, "polygons": 32, "fingerprint": "glb-hash", "volume_m3": 0.062000001}
    original = {"blend": blend, "glb": glb}
    replay = {"blend": dict(blend), "glb": {**glb, **deviation}}
    assert not compare_exports(original, replay)[failed_check]
    assert all(compare_exports(original, original).values())


def test_resume_preserves_completed_refusal_and_requests_only_missing_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {"id": "bed-mesh", "case": "bed", "mode": "mesh", "status": "rejected", "trace_id": "original-trace"}
    (tmp_path / "bed-mesh.result.json").write_text(json.dumps(row))
    payloads = []
    profile = {"part": "headboard", "outline": [[0, 0], [1, 0], [1, 0.6], [0, 1]], "thickness": 0.06, "bevel": 0.002}
    reply = {"choices": [{"message": {"content": json.dumps(profile)}}]}

    async def handle(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(handle)),
    )
    rows = asyncio.run(_design(tmp_path, [{"id": "bed", "prompt": "One bed"}], "http://127.0.0.1:8080/v1", "m"))
    assert len(payloads) == 1
    assert rows[1] == row
    rebuilt = json.loads(Path(rows[2]["spec"]).read_text())
    assert rebuilt["plan"]["nodes"][0]["params"]["headboard_profile"] == profile

"""A4 recording and provider-free replay through the actual assembly pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from shapeforge import assembly_measurements, cli
from shapeforge.assembly_measurements import MeasuredAssemblyClient
from shapeforge.llm_clients import LLMClient, LLMError
from tests.planning_replies import planning_reply

_PROMPT = "A single plaque, overall width 40 cm, black paint."
_SIZE = [0.4, 0.03, 0.3]
_PLAN = {"name": "Plaque", "size_m": _SIZE, "root": "plaque",
         "parts": [{"id": "plaque", "purpose": "display panel", "size_m": _SIZE, "up": "+z", "front": "-y"}],
         "instances": [{"id": "plaque", "part": "plaque"}], "joints": []}
_BOX = {"part": "plaque", "method": "mesh",
        "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]}


class PlaqueFixture(LLMClient):
    model = "authored-test-fixture"
    supports_json_schema = True

    async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
        system = messages[0]["content"]
        for prefix, reply in (
            ("A1 ", None), ("Generate geometry", _BOX),
            ("Design the surface", {"part": "plaque", "material": {"base_color": "#000000", "roughness": 0.5,
                                                                  "metallic": 0.0}}),
            ("Place the already designed", {"joints": []}),
        ):
            if system.startswith(prefix):
                if reply is None:
                    reply = planning_reply(_PLAN, messages)
                return {"choices": [{"message": {"content": json.dumps(reply)}}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 7}}
        pytest.fail(f"unexpected model request: {system[:40]}")


def _report(directory: Path) -> dict:
    [path] = directory.glob("*/*/assembly_report.json")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["matching", "changed-prompt", "unused-reply", "explicit-violation"])
def test_recorded_model_replies_reach_the_same_checks_without_a_provider(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "OpenAICompatibleClient", lambda **kwargs: PlaqueFixture())
    requirements = tmp_path / "requirements.json"
    requirements.write_text(json.dumps({
        "schema_version": 1,
        "checks": [{"kind": "size", "id": "width", "axis": "x",
                    "meters": 0.55 if mode == "explicit-violation" else 0.4}],
    }), encoding="utf-8")
    original, repeated = (tmp_path / name for name in ("original", "repeated"))
    common = ["assembly-compose", "--no-blender", "--requirements", str(requirements)]
    assert cli.main([*common, "--record-replay", "-o", str(original), "--", _PROMPT]) == 0
    before = _report(original)
    recording = Path(before["outputs"]["replay"])
    calls = json.loads(recording.read_text())["calls"]
    assert json.loads(calls[0]["messages"][1]["content"]) == {"prompt": _PROMPT}
    assert [entry["key"] for entry in calls[:6]] == [
        "plan/root/intent", "plan/root/check_intent", "plan/root/construction",
        "plan/root/check_construction", "plan/root/children", "plan/root/check_children",
    ]
    # Each downstream node reads the previous accepted decision verbatim; a critic
    # reads the record it checks, so only the chain's data nodes are compared.
    by_key = {entry["key"]: entry for entry in calls}
    construction = json.loads(by_key["plan/root/construction"]["messages"][1]["content"])
    # The reply lacks the schema defaults; the accepted intent carries them.
    assert construction["object"] == "Plaque"
    assert construction["requirements"] == json.loads(
        by_key["plan/root/intent"]["reply"]["choices"][0]["message"]["content"]
    )["requirements"]
    assert construction["forbidden"] == [] and construction["conflicts"] == []
    children = json.loads(by_key["plan/root/children"]["messages"][1]["content"])
    assert children == json.loads(
        by_key["plan/root/construction"]["reply"]["choices"][0]["message"]["content"]
    )
    assert all("messages" not in step for step in before["metrics"]["steps"])
    if mode == "unused-reply":
        payload = json.loads(recording.read_text())
        payload["calls"].append(payload["calls"][-1])
        recording = tmp_path / "with-extra-reply.json"
        recording.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(cli, "OpenAICompatibleClient", lambda **kwargs: pytest.fail("replay started a provider"))
    prompt = _PROMPT + " Revised." if mode == "changed-prompt" else _PROMPT
    code = cli.main([*common, "--replay", str(recording), "-o", str(repeated), "--", prompt])
    after = _report(repeated)
    assert after["configuration"]["mode"] == "replay"
    if mode in {"changed-prompt", "unused-reply"}:
        assert code == 1
        assert after["publication"]["status"] == "failed"
        assert after["outputs"]["scene"] is None
        assert ("mismatch" if mode == "changed-prompt" else "unused call") in after["error"]
    else:
        assert code == 0
        assert after["conformance"] == before["conformance"]
        assert after["publication"]["status"] == ("rejected" if mode == "explicit-violation" else "unverified")
        assert after["metrics"]["model_calls"] == len(calls)
        assert after["metrics"]["prompt_tokens"] == 12 * len(calls)
        assert after["metrics"]["completion_tokens"] == 7 * len(calls)
        steps = after["metrics"]["steps"]
        assert sum(step["model_calls"] for step in steps) == len(calls)
        assert sum(step["prompt_tokens"] for step in steps) == 12 * len(calls)
        assert sum(step["completion_tokens"] for step in steps) == 7 * len(calls)
        assert steps[-1]["status"] == "skipped" and steps[-1]["model_calls"] == 0
        assert after["conformance"]["planner_size_delta_m"] == [0, 0, 0]


def test_oversize_recording_cannot_emit_a_partial_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(assembly_measurements, "MAX_REPLAY_BYTES", 1024)
    meter = MeasuredAssemblyClient(PlaqueFixture(), capture=True)
    with pytest.raises(LLMError, match="exceeds its budget"):
        asyncio.run(meter.chat_with_functions([{"role": "system", "content": "Generate geometry"}], []))
    path = tmp_path / "partial.json"
    with pytest.raises(ValueError, match="incomplete"):
        meter.save_replay(path)
    assert not path.exists()

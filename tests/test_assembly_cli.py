"""Tests for the ``shapeforge assembly-plan`` CLI without Blender."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.llm_clients import LLMError
from shapeforge.types import ExecutionContext, PipelineBranch

PLAN = {
    "name": "writing desk",
    "parts": [
        {"id": "top", "role": "work surface"},
        {"id": "leg", "role": "support"},
    ],
}


class FakeOrchestrator:
    """Minimal orchestrator surface used by the assembly CLI."""

    def __init__(self, execution: ExecutionContext | None = None, error: Exception | None = None) -> None:
        self.execution = execution
        self.error = error
        self.calls: list[tuple[str, PipelineBranch | None]] = []
        self.closed = False

    async def run(
        self, prompt: str, branch: PipelineBranch | None = None, context: dict[str, Any] | None = None,
    ) -> ExecutionContext:
        self.calls.append((prompt, branch))
        if self.error is not None:
            raise self.error
        assert self.execution is not None
        return self.execution

    async def aclose(self) -> None:
        self.closed = True


def install(monkeypatch: pytest.MonkeyPatch, orchestrator: FakeOrchestrator) -> None:
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: orchestrator)


def execution_with(*artifacts: dict[str, Any], steps: list[dict[str, Any]] | None = None) -> ExecutionContext:
    execution = ExecutionContext(
        session_id="s1", user_prompt="writing desk", branch=PipelineBranch.ASSEMBLY,
    )
    for index, artifact in enumerate(artifacts):
        execution.artifacts[f"step_{index}"] = artifact
    execution.metadata["steps"] = steps or []
    return execution


def test_assembly_cli_writes_plan_when_a_part_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    execution = execution_with(
        {"assembly_plan": PLAN},
        {"part_id": "top", "brief": {"kind": "slab", "dimensions": [1.2, 0.6, 0.04]}},
        steps=[
            {"id": "s1_planner", "name": "Plan", "depends_on": [], "status": "completed"},
            {"id": "s1_part_top", "name": "Part: top", "depends_on": ["s1_planner"],
             "status": "completed"},
            {"id": "s1_part_leg", "name": "Part: leg", "depends_on": ["s1_planner"],
             "status": "failed"},
        ],
    )
    execution.metadata["error"] = "leg brief was rejected"
    execution.metadata["failed_step"] = "Part: leg"
    orchestrator = FakeOrchestrator(execution)
    install(monkeypatch, orchestrator)
    monkeypatch.setattr(cli, "find_blender", lambda: pytest.fail("assembly-plan must not launch Blender"))

    output = tmp_path / "assembly_out"
    code = cli.main(["assembly-plan", "writing desk", "-o", str(output)])

    assert code == 1
    assert orchestrator.calls == [("writing desk", PipelineBranch.ASSEMBLY)]
    assert orchestrator.closed is True
    plan_path = output / "assembly_plan.json"
    assert json.loads(plan_path.read_text(encoding="utf-8")) == PLAN
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["session_id"] == "s1"
    assert report["prompt"] == "writing desk"
    assert report["branch"] == "assembly"
    assert report["plan"] == PLAN
    assert report["part_designs"] == [
        {"part_id": "top", "brief": {"kind": "slab", "dimensions": [1.2, 0.6, 0.04]}},
    ]
    assert [step["id"] for step in report["steps"]] == ["s1_planner", "s1_part_top", "s1_part_leg"]
    assert report["steps"][1]["status"] == "completed"
    assert report["steps"][2]["status"] == "failed"
    assert report["outputs"] == {
        "plan": str(plan_path),
        "report": str(output / "assembly_report.json"),
    }
    assert report["error"] == "leg brief was rejected"
    assert report["failed_step"] == "Part: leg"
    captured = capsys.readouterr()
    assert "Assembly pipeline failed at Part: leg" in captured.err
    assert f"Plan: {plan_path}" in captured.err


def test_assembly_cli_reports_success_without_blender(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    execution = execution_with(
        {"assembly_plan": PLAN},
        {"part_id": "top", "brief": {"kind": "slab"}},
        {"part_id": "leg", "brief": {"kind": "tube"}},
        steps=[{"id": "s1_planner", "name": "Plan", "depends_on": [], "status": "completed"}],
    )
    orchestrator = FakeOrchestrator(execution)
    install(monkeypatch, orchestrator)
    monkeypatch.setattr(cli, "find_blender", lambda: pytest.fail("assembly-plan must not launch Blender"))

    output = tmp_path / "ok_out"
    code = cli.main(["assembly-plan", "writing desk", "-o", str(output)])

    assert code == 0
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert "error" not in report
    assert report["part_designs"] == [
        {"part_id": "top", "brief": {"kind": "slab"}},
        {"part_id": "leg", "brief": {"kind": "tube"}},
    ]
    assert (output / "assembly_plan.json").is_file()
    captured = capsys.readouterr()
    assert "Planned 2 unique part(s); designed 2 part(s)" in captured.out


def test_assembly_cli_writes_only_the_report_when_planning_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    execution = execution_with(steps=[
        {"id": "s1_planner", "name": "Plan", "depends_on": [], "status": "failed"},
    ])
    execution.metadata["error"] = "planner returned invalid JSON"
    execution.metadata["failed_step"] = "Plan"
    install(monkeypatch, FakeOrchestrator(execution))

    output = tmp_path / "failed_plan"
    code = cli.main(["assembly-plan", "writing desk", "-o", str(output)])

    assert code == 1
    assert not (output / "assembly_plan.json").exists()
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["plan"] == {}
    assert report["part_designs"] == []
    assert report["outputs"]["plan"] is None
    assert report["failed_step"] == "Plan"
    assert "planner returned invalid JSON" in capsys.readouterr().err


def test_assembly_cli_reports_unexpected_run_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    orchestrator = FakeOrchestrator(error=RuntimeError("model endpoint vanished"))
    install(monkeypatch, orchestrator)

    output = tmp_path / "crashed"
    code = cli.main(["assembly-plan", "writing desk", "-o", str(output)])

    assert code == 1
    assert orchestrator.closed is True
    report = json.loads((output / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["error"] == "model endpoint vanished"
    assert report["plan"] == {}
    assert "model endpoint vanished" in capsys.readouterr().err


def test_assembly_cli_writes_report_for_client_setup_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sensitive-custom-provider-credential"

    def fail_build(args: Any) -> Any:
        raise LLMError(f"server rejected the API key: {secret}")

    monkeypatch.setattr(cli, "_build_assembly_orchestrator", fail_build)

    output = tmp_path / "bad_client"
    code = cli.main([
        "assembly-plan", "writing desk", "-o", str(output), "--provider", "openai", "--api-key", secret,
    ])

    assert code == 2
    assert not (output / "assembly_plan.json").exists()
    stored = (output / "assembly_report.json").read_text(encoding="utf-8")
    assert secret not in stored
    report = json.loads(stored)
    assert report["status"] == "failed"
    assert report["failed_step"] == "Setup"
    assert report["error"].startswith("server rejected the API key")
    stderr = capsys.readouterr().err
    assert "server rejected the API key" in stderr
    assert secret not in stderr


def test_assembly_cli_builds_llamacpp_client_with_bounded_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    client = object()

    def fake_client(**kwargs: Any) -> object:
        captured.update(kwargs)
        return client

    monkeypatch.setattr(cli, "OpenAICompatibleClient", fake_client)
    monkeypatch.setattr(cli, "Orchestrator", lambda llm_client: argparse.Namespace(llm_client=llm_client))

    orchestrator = cli._build_assembly_orchestrator(
        argparse.Namespace(provider="llamacpp", base_url=None, model=None, api_key=None)
    )

    assert orchestrator.llm_client is client
    assert captured["base_url"] == "http://localhost:8080/v1"
    assert captured["api_key"] == "local"
    assert captured["model"] == "qwen2.5-coder:7b"
    assert captured["timeout"] == 1200.0
    assert captured["reset_context"] is True
    assert captured["completion_options"] == {
        "response_format": {"type": "json_object"},
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "dry_multiplier": 0.8,
        "max_tokens": 15_000,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }


def test_assembly_llamacpp_rejects_non_loopback_endpoint(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "OpenAICompatibleClient", lambda **kwargs: pytest.fail("untrusted endpoint was used"))
    assert cli.main([
        "assembly-plan", "desk", "--base-url", "http://example.test/v1", "-o", str(tmp_path),
    ]) == 2
    assert "loopback endpoint" in capsys.readouterr().err


def test_assembly_rejects_oversize_prompt_before_client_setup(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: pytest.fail("oversize prompt reached setup"))
    assert cli.main(["assembly-plan", "ю" * 8193, "-o", str(tmp_path)]) == 2
    assert "prompt exceeds" in capsys.readouterr().err


def test_assembly_cli_uses_the_factory_for_other_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    client = object()

    def fake_factory(provider: str, **kwargs: Any) -> object:
        captured.update(provider=provider, **kwargs)
        return client

    monkeypatch.setattr(cli, "create_llm_client", fake_factory)
    monkeypatch.setattr(cli, "OpenAICompatibleClient", lambda **kwargs: pytest.fail("wrong client"))
    monkeypatch.setattr(cli, "Orchestrator", lambda llm_client: argparse.Namespace(llm_client=llm_client))

    orchestrator = cli._build_assembly_orchestrator(
        argparse.Namespace(provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen2.5:3b", api_key=None)
    )

    assert orchestrator.llm_client is client
    assert captured == {
        "provider": "ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key": None,
        "model": "qwen2.5:3b",
    }


def test_assembly_plan_persists_incremental_diagnostics_and_applies_plan_replan_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """FIX-29: assembly-plan defaults to 3 replans (overridable via --max-replans) and persists round diagnostics."""
    from shapeforge.orchestrator import _MAX_PLAN_REPLANS, Orchestrator
    from tests.test_assembly_planning import Decisions

    class AlwaysInvertedContact(Decisions):
        """Returns distinct invalid-overlap claims each round to trigger replanning until budget exhausts."""

        def __init__(self) -> None:
            intent = {
                "object": "hammer",
                "requirements": [{"id": "r1", "target": "hammer", "source": "explicit", "material": "wood"}],
            }
            construction = {"construction": "A head mounted on top of a vertical handle."}
            children = {
                "children": [
                    {"name": "head", "role": "striking head", "kind": "part", "count": 1},
                    {"name": "handle", "role": "vertical handle", "kind": "part", "count": 1},
                ],
            }
            links = {"root": "head", "links": [{"a": "head", "b": "handle"}], "axis_relations": []}
            super().__init__(
                intent, construction, children, {"designs": ["head", "handle"]},
                {"size_m": [0.04, 0.12, 0.35]}, links,
                {"size_m": [0.025, 0.025, 0.29]}, {"size_m": [0.04, 0.12, 0.06]},
            )
            self._rel_round = 0

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "head", "share": [1.0, 1.0, 0.2]},
                    {"name": "handle", "share": [0.5, 0.2, 0.8]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                did = payload["design"]["id"]
                nbr = payload["neighbours"][0]["id"]
                normal = "-z" if did == "head" else "+z"
                return {"choices": [{"message": {"content": json.dumps({
                    "interfaces": [{"node": nbr, "kind": "fastening", "normal": normal, "area_fraction": 0.5}],
                })}}]}
            if system.startswith("A1 contact:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "-z", "uv": [0.5, 0.5]},
                    "b": {"normal": "+z", "uv": [0.5, 0.5]},
                })}}]}
            if system.startswith("A1 relations:"):
                self._rel_round += 1
                a_inst = payload["joint"][0]["instance"]
                b_inst = payload["joint"][1]["instance"]
                # Slightly different impossible overlap each round so cycle detector doesn't stop before replan cap.
                overlap = round(0.99 - 0.01 * self._rel_round, 2)
                return {"choices": [{"message": {"content": json.dumps({"relations": [
                    {"kind": "supported_by", "a": a_inst, "b": b_inst, "overlap": overlap},
                ]})}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    monkeypatch.setattr(
        cli, "_build_assembly_orchestrator", lambda args: Orchestrator(llm_client=AlwaysInvertedContact()),
    )
    out_default = tmp_path / "default_limit"
    with caplog.at_level("INFO", logger="shapeforge.orchestrator"):
        code = cli.main(["assembly-plan", "hammer", "-o", str(out_default)])
    assert code == 1
    report = json.loads((out_default / "assembly_report.json").read_text(encoding="utf-8"))
    assert report["repair"]["max_replans"] == _MAX_PLAN_REPLANS == 3
    assert report["repair"]["replans"] == 3
    assert report["repair"]["stop_reason"] == "budget"
    diag_path = out_default / "assembly_diagnostics.json"
    assert diag_path.is_file()
    assert report["outputs"]["diagnostics"] == str(diag_path)
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["status"] == "failed"
    assert diag["max_replans"] == 3
    assert len(diag["rounds"]) == 4
    assert diag["rounds"][0]["route"]["action"] == "replan"
    assert diag["rounds"][0]["conflict"]["source"] == "relations"
    assert diag["rounds"][-1]["route"]["action"] == "budget_exhausted"
    assert any("[assembly round 1/4]" in rec.message for rec in caplog.records)
    assert any("[assembly r1]" in rec.message for rec in caplog.records)

    # Explicit --max-replans 1 bounds planning to 2 rounds total.
    out_custom = tmp_path / "custom_limit"
    code_custom = cli.main(["assembly-plan", "hammer", "--max-replans", "1", "-o", str(out_custom)])
    assert code_custom == 1
    diag_custom = json.loads((out_custom / "assembly_diagnostics.json").read_text(encoding="utf-8"))
    assert diag_custom["max_replans"] == 1
    assert len(diag_custom["rounds"]) == 2


def test_assembly_plan_preserves_incremental_diagnostics_when_interrupted_mid_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FIX-29: interrupting a1 mid-round leaves readable diagnostics of prior rounds and in-flight steps."""
    from shapeforge.orchestrator import Orchestrator
    from tests.test_assembly_planning import Decisions

    class InterruptInRoundTwo(Decisions):
        def __init__(self) -> None:
            intent = {
                "object": "hammer",
                "requirements": [{"id": "r1", "target": "hammer", "source": "explicit", "material": "wood"}],
            }
            construction = {"construction": "A head mounted on top of a vertical handle."}
            children = {
                "children": [
                    {"name": "head", "role": "striking head", "kind": "part", "count": 1},
                    {"name": "handle", "role": "vertical handle", "kind": "part", "count": 1},
                ],
            }
            links = {"root": "head", "links": [{"a": "head", "b": "handle"}], "axis_relations": []}
            super().__init__(
                intent, construction, children, {"designs": ["head", "handle"]},
                {"size_m": [0.04, 0.12, 0.35]}, links,
                {"size_m": [0.025, 0.025, 0.29]}, {"size_m": [0.04, 0.12, 0.06]},
            )
            self._rel_calls = 0

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 proportions:"):
                return {"choices": [{"message": {"content": json.dumps({"proportions": [
                    {"name": "head", "share": [1.0, 1.0, 0.2]},
                    {"name": "handle", "share": [0.5, 0.2, 0.8]},
                ]})}}]}
            if system.startswith("A1 interface:"):
                did = payload["design"]["id"]
                nbr = payload["neighbours"][0]["id"]
                normal = "-z" if did == "head" else "+z"
                return {"choices": [{"message": {"content": json.dumps({
                    "interfaces": [{"node": nbr, "kind": "fastening", "normal": normal, "area_fraction": 0.5}],
                })}}]}
            if system.startswith("A1 contact:"):
                return {"choices": [{"message": {"content": json.dumps({
                    "a": {"normal": "-z", "uv": [0.5, 0.5]},
                    "b": {"normal": "+z", "uv": [0.5, 0.5]},
                })}}]}
            if system.startswith("A1 relations:"):
                self._rel_calls += 1
                if self._rel_calls == 1:
                    a_inst = payload["joint"][0]["instance"]
                    b_inst = payload["joint"][1]["instance"]
                    return {"choices": [{"message": {"content": json.dumps({"relations": [
                        {"kind": "supported_by", "a": a_inst, "b": b_inst, "overlap": 0.99},
                    ]})}}]}
                raise KeyboardInterrupt("simulated timeout interrupt in round 2")
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    monkeypatch.setattr(
        cli, "_build_assembly_orchestrator", lambda args: Orchestrator(llm_client=InterruptInRoundTwo()),
    )
    output = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        cli.main(["assembly-plan", "hammer", "-o", str(output)])

    diag_path = output / "assembly_diagnostics.json"
    assert diag_path.is_file()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["status"] == "interrupted"
    assert diag["round"] == 2
    assert len(diag["rounds"]) == 1
    assert diag["rounds"][0]["route"]["action"] == "replan"
    assert diag["rounds"][0]["conflict"]["source"] == "relations"
    assert diag["current_round"]["round"] == 2
    assert diag["current_round"]["steps_completed"] >= 1

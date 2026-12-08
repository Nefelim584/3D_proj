"""Tests for the ``shapeforge generative`` CLI using a fake Blender daemon."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.assets import AssetDatabase
from shapeforge.llm_clients import LLMClient, LLMError
from shapeforge.orchestrator import Orchestrator


class FakeDaemon:
    """Minimal daemon surface used by the generative renderer."""

    def __init__(self, fail_render: bool = False) -> None:
        self.is_running = False
        self.fail_render = fail_render
        self.calls: list[str] = []

    async def start_daemon(self, blender_executable: str = "blender", **kwargs: Any) -> None:
        self.is_running = True

    async def stop_daemon(self, timeout: float = 5.0) -> None:
        self.is_running = False

    async def call(self, method: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        params = dict(params or {})
        self.calls.append(method)
        if method == "add_family":
            return {"object_id": params.get("name"), "mesh_count": 2}
        if method == "render":
            if self.fail_render:
                raise RuntimeError("render exploded")
            Path(params["output_path"]).write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 200)
            return {"success": True}
        if method == "export":
            Path(params["path"]).write_bytes(b"x" * 200)
            return {"path": params["path"], "format": params.get("format")}
        return {"success": True}


def install_orchestrator(monkeypatch: pytest.MonkeyPatch, daemon: FakeDaemon) -> None:
    monkeypatch.setattr(
        cli,
        "Orchestrator",
        lambda llm_client=None: Orchestrator(
            llm_client=llm_client, daemon_client=daemon, asset_database=AssetDatabase()
        ),
    )


def test_generative_cli_plans_and_renders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    daemon = FakeDaemon()
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, daemon)

    output = tmp_path / "scene_out"
    code = cli.main([
        "generative", "wooden table with four chairs",
        "--deterministic", "--deterministic-reason", "comparison",
        "--area", "5x5m",
        "--seed", "3",
        "-o", str(output),
        "--resolution", "320x240",
        "--samples", "4",
        "--engine", "WORKBENCH",
        "--no-ground",
        "--blender", "/fake/blender",
    ])

    assert code == 0
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["planning"]["mode"] == "deterministic"
    assert report["planning"]["reason"] == "comparison"
    assert report["planning"]["attempts"] == 0
    assert report["plan"]["nodes"]
    assert report["modeler"]["object_count"] == 5
    assert report["layout"]["object_count"] == 5
    for key in ("render", "glb", "blend"):
        path = Path(report["outputs"][key])
        assert path.is_file()
        assert path.stat().st_size > 0
    assert daemon.is_running is False
    assert "render" in daemon.calls
    assert "Planned" in capsys.readouterr().out


def test_generative_cli_writes_failed_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    daemon = FakeDaemon(fail_render=True)
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, daemon)

    output = tmp_path / "failed_out"
    code = cli.main([
        "generative", "wooden table",
        "--deterministic",
        "--area", "4x4m",
        "-o", str(output),
        "--resolution", "64x64",
        "--samples", "1",
        "--blender", "/fake/blender",
    ])

    assert code == 1
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert "render exploded" in report["error"]
    assert report["failed_step"] == "Render & Export"
    assert "Generative pipeline failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--resolution", "bad"],
        ["--area", "oops"],
        ["--samples", "0"],
    ],
)
def test_generative_cli_rejects_invalid_values(tmp_path: Path, extra: list[str]) -> None:
    assert cli.main(["generative", "x", "-o", str(tmp_path / "out"), *extra]) == 2


def test_generative_cli_rejects_bad_constraints(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{bad", encoding="utf-8")
    assert cli.main(["generative", "x", "--constraints", str(invalid), "-o", str(tmp_path / "out")]) == 2

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    assert cli.main(["generative", "x", "--constraints", str(array), "-o", str(tmp_path / "out")]) == 2


def test_generative_cli_requires_api_key_for_cloud_provider(tmp_path: Path) -> None:
    code = cli.main(["generative", "x", "--provider", "openai", "-o", str(tmp_path / "out")])
    assert code == 2


class ScriptedLLM(LLMClient):
    def __init__(self, *responses: str | LLMError) -> None:
        self.responses = iter(responses)

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        value = next(self.responses)
        if isinstance(value, LLMError):
            raise value
        return {"model": "reported-model", "choices": [{"message": {"content": value}}]}


def test_model_planning_repairs_and_instantiates_without_blender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    constraints = {"area": {"width": 5, "depth": 4}, "params": {"table": {"width": "120cm"}}}
    constraints_file = tmp_path / "constraints.json"
    constraints_file.write_text(json.dumps(constraints), encoding="utf-8")
    response = {"nodes": [{"id": "dining", "family": "table", "role": "furniture"}]}
    provider = ScriptedLLM("not JSON", json.dumps(response))
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: provider)

    code = cli.main([
        "generative", "one dining table", "--provider", "llamacpp", "--model", "local-fixture",
        "--constraints", str(constraints_file), "--plan-only", "--blender", "/missing", "-o", "scene",
    ])

    assert code == 0
    report = json.loads(Path("scene/generative_report.json").read_text(encoding="utf-8"))
    planning = report["planning"]
    assert report["status"] == "ok"
    assert planning["mode"] == "llm"
    assert planning["provider"] == "llamacpp"
    assert planning["requested_model"] == "local-fixture"
    assert planning["response_model"] == "reported-model"
    assert planning["attempts"] == 2
    assert "JSON" in planning["validation_errors"][0]
    assert report["constraints"] == constraints
    assert report["modeler"]["scene_spec"]["objects"][0]["params"]["width"] == pytest.approx(1.2)
    assert report["modeler"]["object_count"] == 1
    assert report["outputs"]["glb"] is None


def test_default_model_unavailable_has_no_deterministic_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    unavailable = ScriptedLLM(LLMError("local model unavailable"))
    monkeypatch.setattr(cli, "create_llm_client", lambda *args, **kwargs: unavailable)

    code = cli.main(["generative", "one wooden table", "--blender", "/missing", "-o", "failed"])

    assert code == 1
    report = json.loads(Path("failed/generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["failed_step"] == "Execution Planning"
    assert report["planning"]["mode"] == "llm"
    assert report["planning"]["provider"] == "local"
    assert report["planning"]["attempts"] == 1
    assert "local model unavailable" in report["error"]
    assert report["modeler"]["object_count"] is None
    assert "local model unavailable" in capsys.readouterr().err


def test_conflicting_area_sources_are_not_silently_overridden(tmp_path: Path) -> None:
    constraints = {"area": {"width": "6m", "depth": "4m"}}
    constraints_file = tmp_path / "constraints.json"
    constraints_file.write_text(json.dumps(constraints), encoding="utf-8")

    assert cli.main([
        "generative", "one table", "--constraints", str(constraints_file),
        "--area", "5x4m", "--plan-only", "-o", str(tmp_path),
    ]) == 2
    report = json.loads((tmp_path / "generative_report.json").read_text(encoding="utf-8"))
    assert report["constraints"] == constraints
    assert report["requested_area"] == {"width": 5.0, "depth": 4.0}
    assert report["planning"]["attempts"] == 0
    assert "conflicts with constraints.area.width" in report["error"]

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

    def __init__(
        self, fail_render: bool = False, fail_export: str | None = None,
        export_content: bytes = b"x" * 200,
    ) -> None:
        self.is_running = False
        self.fail_render = fail_render
        self.fail_export = fail_export
        self.export_content = export_content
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
            Path(params["path"]).write_bytes(self.export_content)
            if params.get("format") == self.fail_export:
                raise RuntimeError(f"{self.fail_export} export failed after partial output")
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
    assert report["layout"]["validated"] is True
    spec = json.loads(Path(report["outputs"]["spec"]).read_text(encoding="utf-8"))
    assert report["outputs"]["spec"] == str(output / "scene_spec.json")
    table = next(node for node in spec["plan"]["nodes"] if node["family"] == "table")
    assert table["params"]["depth"] == pytest.approx(0.9)
    assert spec["layout_rules"]["seed"] == 3
    for key in ("render", "glb", "blend"):
        path = Path(report["outputs"][key])
        assert path.is_file()
        assert path.stat().st_size > 0
    assert daemon.is_running is False
    assert "render" in daemon.calls
    assert "Planned" in capsys.readouterr().out


def test_failed_repeat_does_not_replace_previous_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "reused"
    arguments = [
        "generative", "one table", "--deterministic", "--area", "4x4m",
        "--samples", "1", "--resolution", "64x64", "--blender", "/fake/blender",
        "-o", str(output),
    ]
    install_orchestrator(monkeypatch, FakeDaemon(export_content=b"original"))
    assert cli.main(arguments) == 0
    first = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    previous = {key: Path(first["outputs"][key]) for key in ("render", "glb", "blend")}
    previous_spec = Path(first["outputs"]["spec"]).read_bytes()

    install_orchestrator(monkeypatch, FakeDaemon(
        fail_export="BLEND", export_content=b"partial",
    ))
    assert cli.main(arguments) == 1

    failed = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["failed_step"] == "Render & Export"
    assert all(failed["outputs"][key] is None for key in ("render", "glb", "blend", "spec"))
    for key, path in previous.items():
        assert path.is_file()
        if key != "render":
            assert path.read_bytes() == b"original"
    assert Path(first["outputs"]["spec"]).read_bytes() == previous_spec
    attempts = list((output / "attempts").glob("attempt-*"))
    assert len(attempts) == 2
    failed_attempt = next(path for path in attempts if path != previous["glb"].parent)
    assert str(failed_attempt) in failed["error"]
    assert (failed_attempt / "scene.blend").read_bytes() == b"partial"


def test_rebuild_replays_the_saved_layout_without_an_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, FakeDaemon())

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A saved specification must not open an LLM client")

    monkeypatch.setattr(cli, "create_llm_client", forbidden)
    assert cli.main(["generative", "a table and four chairs in a 5x4 room", "--deterministic",
                     "--seed", "13", "-o", "original"]) == 0
    assert cli.main(["rebuild", "original/scene_spec.json", "-o", "replayed"]) == 0
    first = json.loads(Path("original/generative_report.json").read_text(encoding="utf-8"))
    replayed = json.loads(Path("replayed/generative_report.json").read_text(encoding="utf-8"))
    assert replayed["layout"]["scene_spec"] == first["layout"]["scene_spec"]
    assert replayed["render"]["settings"] == first["render"]["settings"]
    assert replayed["planning"]["attempts"] == 0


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
    assert report["outputs"]["spec"] is None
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


def test_generative_does_not_export_with_blocked_circulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    daemon = FakeDaemon()
    install_orchestrator(monkeypatch, daemon)
    rules = tmp_path / "layout.json"
    rules.write_text(json.dumps({"circulation": [{"min": [-2.5, -2.5], "max": [2.5, 2.5]}]}), encoding="utf-8")
    output = tmp_path / "blocked"

    assert cli.main([
        "generative", "one table", "--deterministic", "--area", "5x5m",
        "--layout-rules", str(rules), "-o", str(output),
    ]) == 1
    assert daemon.calls == []
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["failed_step"] == "Layout Arrangement"
    assert report["layout"]["validated"] is False
    assert all(report["outputs"][key] is None for key in ("spec", "render", "glb", "blend"))
    assert not (output / "scene_spec.json").exists()
    assert not (output / "scene.glb").exists()


def test_rebuild_refuses_an_unsupported_spec_version(tmp_path: Path) -> None:
    spec = tmp_path / "scene_spec.json"
    spec.write_text('{"schema_version": 2}', encoding="utf-8")
    output = tmp_path / "rebuilt"

    assert cli.main(["rebuild", str(spec), "-o", str(output)]) == 2
    report = json.loads((output / "generative_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert "unsupported scene specification version: 2" in report["error"]
    assert report["outputs"]["spec"] is None

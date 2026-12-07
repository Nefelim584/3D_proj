"""Tests for the ``shapeforge reconstruct`` CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import shapeforge.cli as cli
from shapeforge.types import ExecutionContext, PipelineBranch


class FakeDaemonClient:
    is_running = False


class FakeOrchestrator:
    def __init__(self, execution: ExecutionContext) -> None:
        self.execution = execution
        self.daemon_client = FakeDaemonClient()
        self.seen_context: dict[str, Any] | None = None

    async def run(self, prompt: str, *, branch: PipelineBranch, context: dict[str, Any]) -> ExecutionContext:
        self.seen_context = context
        assert branch == PipelineBranch.RECONSTRUCTION
        return self.execution

    async def aclose(self) -> None:
        return None


def make_execution(image: Path, *, failed: bool = False) -> ExecutionContext:
    artifacts: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    if failed:
        metadata = {
            "failed_step": "Gatekeeper Analysis",
            "error": "[ERR_UNSUPPORTED_TYPE] rejected",
        }
    else:
        artifacts = {
            "sess1_gatekeeper": {
                "passed": True,
                "contact_sheet_path": "sheet.png",
                "image_paths": [str(image)],
            },
            "sess1_analyzer": {
                "decomposition": {"family": {"type": "table"}},
                "decomposition_path": "decomposition.json",
                "scale": {"meters_per_unit": 1.0},
            },
            "sess1_modeler": {
                "model_path": "model.glb",
                "blend_path": "scene.blend",
                "script_path": "scene.py",
                "renders": ["front.png", "top.png"],
            },
            "sess1_critic": {
                "critic_score": 0.8,
                "silhouette_iou": 0.75,
                "refinement_applied": False,
            },
        }
    return ExecutionContext(
        session_id="sess1",
        user_prompt="wooden table",
        branch=PipelineBranch.RECONSTRUCTION,
        artifacts=artifacts,
        metadata=metadata,
    )


def install_orchestrator(monkeypatch, execution: ExecutionContext) -> FakeOrchestrator:
    orchestrator = FakeOrchestrator(execution)
    monkeypatch.setattr(cli, "_build_reconstruct_orchestrator", lambda args: orchestrator)
    return orchestrator


def test_reconstruct_cli_runs_dag_and_writes_report(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(b"png")
    orchestrator = install_orchestrator(monkeypatch, make_execution(image))
    output = tmp_path / "out"

    code = cli.main([
        "reconstruct", str(image),
        "--prompt", "wooden table",
        "--reference-dimension", "1.2",
        "--reference-axis", "width",
        "--enable-critic",
        "-o", str(output),
    ])

    assert code == 0
    report = json.loads((output / "reconstruction_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["decomposition"]["family"]["type"] == "table"
    assert report["model"]["model_path"] == "model.glb"
    assert report["outputs"]["renders"] == ["front.png", "top.png"]
    assert report["critic"]["critic_score"] == 0.8
    assert orchestrator.seen_context is not None
    assert orchestrator.seen_context["image_paths"] == [str(image.resolve())]
    assert orchestrator.seen_context["reference_dimension_m"] == 1.2
    assert orchestrator.seen_context["reference_axis"] == "width"
    assert orchestrator.seen_context["enable_critic"] is True
    stdout = capsys.readouterr().out
    assert "Reconstructed table" in stdout
    assert "Critic score: 0.8" in stdout


def test_reconstruct_cli_writes_failed_report(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(b"png")
    install_orchestrator(monkeypatch, make_execution(image, failed=True))
    output = tmp_path / "failed_out"

    code = cli.main(["reconstruct", str(image), "-o", str(output)])

    assert code == 1
    report = json.loads((output / "reconstruction_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["failed_step"] == "Gatekeeper Analysis"
    assert "ERR_UNSUPPORTED_TYPE" in report["error"]
    assert "Reconstruction failed" in capsys.readouterr().err


def test_reconstruct_cli_rejects_missing_photo_and_bad_dimension(tmp_path: Path) -> None:
    missing = tmp_path / "missing.png"
    assert cli.main(["reconstruct", str(missing)]) == 2

    image = tmp_path / "photo.png"
    image.write_bytes(b"png")
    assert cli.main(["reconstruct", str(image), "--reference-dimension", "0"]) == 2


def test_reconstruct_cli_rejects_cloud_provider_without_vision_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(b"png")
    monkeypatch.delenv("PHOTO3D_VISION_MODEL", raising=False)
    assert cli.main(["reconstruct", str(image), "--provider", "openai"]) == 2


def test_build_reconstruct_orchestrator_applies_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(
        provider="openai",
        vision_model="gpt-4o",
        api_key="secret",
        base_url="https://example.test/v1",
        blender="/opt/blender",
    )
    orchestrator = cli._build_reconstruct_orchestrator(args)
    config = orchestrator.agents["reconstruction"].config
    assert config.models.provider == "openai"
    assert config.models.vision_model == "gpt-4o"
    assert config.models.api_key == "secret"
    assert config.models.base_url == "https://example.test/v1"
    assert config.blender.executable == Path("/opt/blender")

"""Tests for the ``shapeforge generative`` CLI using a fake Blender daemon."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.assets import AssetDatabase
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
        "_build_generative_orchestrator",
        lambda args: Orchestrator(daemon_client=daemon, asset_database=AssetDatabase()),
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
    assert cli.main(["generative", "x", *extra]) == 2


def test_generative_cli_rejects_bad_constraints(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{bad", encoding="utf-8")
    assert cli.main(["generative", "x", "--constraints", str(invalid)]) == 2

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    assert cli.main(["generative", "x", "--constraints", str(array)]) == 2


def test_generative_cli_requires_api_key_for_cloud_provider(tmp_path: Path) -> None:
    code = cli.main(["generative", "x", "--provider", "openai"])
    assert code == 2

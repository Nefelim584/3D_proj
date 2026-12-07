"""Tests for the ``shapeforge compose`` CLI using a fake Blender daemon."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.assets import AssetDatabase
from shapeforge.orchestrator import Orchestrator

SIDECARS = {
    "table": {
        "id": "oak_table",
        "name": "Rustic oak table",
        "category": "furniture",
        "style": "rustic",
        "tags": ["oak", "table", "dining"],
        "dimensions": {"width": 1.2, "depth": 0.7, "height": 0.75},
    },
    "chair": {
        "id": "oak_chair",
        "name": "Rustic oak chair",
        "category": "furniture",
        "style": "rustic",
        "tags": ["oak", "chair"],
        "dimensions": {"width": 0.45, "depth": 0.5, "height": 0.9},
    },
}


class FakeDaemon:
    """Minimal daemon surface used by the kitbash renderer."""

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
        if method == "render":
            if self.fail_render:
                raise RuntimeError("render exploded")
            Path(params["output_path"]).write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 200)
            return {"success": True}
        if method == "export":
            Path(params["path"]).write_bytes(b"x" * 200)
            return {"path": params["path"], "format": params.get("format")}
        if method == "import_asset":
            return {
                "object_id": params.get("name"),
                "mesh_count": 2,
                "bounds": {"min": [0, 0, 0], "max": [1, 1, 1]},
            }
        return {"success": True}


def write_library(root: Path) -> tuple[Path, Path, AssetDatabase]:
    library = root / "library"
    library.mkdir()
    for name, meta in SIDECARS.items():
        (library / f"{name}.glb").write_bytes(b"glb")
        (library / f"{name}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    catalog = root / "catalog.json"
    database = AssetDatabase(catalog)
    database.scan(library, save=True)
    return library, catalog, database


def install_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
    database: AssetDatabase,
    daemon: FakeDaemon,
) -> None:
    monkeypatch.setattr(
        cli,
        "_build_compose_orchestrator",
        lambda args: Orchestrator(daemon_client=daemon, asset_database=database),
    )


def test_compose_cli_writes_report_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    library, catalog, database = write_library(tmp_path)
    daemon = FakeDaemon()
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, database, daemon)

    constraints = tmp_path / "constraints.json"
    constraints.write_text(
        json.dumps({
            "elements": [
                {"id": "table", "asset_id": "oak_table", "role": "hero"},
                {"id": "chair", "asset_id": "oak_chair", "role": "prop"},
            ],
            "environment": "room",
        }),
        encoding="utf-8",
    )
    output = tmp_path / "scene_out"
    code = cli.main([
        "compose", "rustic oak table",
        "--catalog", str(catalog),
        "--library", str(library),
        "--constraints", str(constraints),
        "--filters", '{"category": "furniture"}',
        "--area", "5x4m",
        "--limit", "10",
        "--no-diversify",
        "--seed", "7",
        "-o", str(output),
        "--resolution", "320x240",
        "--samples", "4",
        "--engine", "WORKBENCH",
        "--no-ground",
        "--blender", "/fake/blender",
    ])

    assert code == 0
    report = json.loads((output / "composition_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["retrieved"]["count"] == 2
    assert report["composition"]["object_count"] == 2
    assert report["validation"]["valid"] is True
    for key in ("render", "glb", "blend"):
        path = Path(report["outputs"][key])
        assert path.is_file()
        assert path.stat().st_size > 0
    assert daemon.is_running is False
    assert "render" in daemon.calls
    assert "Composed 2 object(s)" in capsys.readouterr().out


def test_compose_cli_writes_failed_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    library, catalog, database = write_library(tmp_path)
    daemon = FakeDaemon(fail_render=True)
    monkeypatch.chdir(tmp_path)
    install_orchestrator(monkeypatch, database, daemon)

    output = tmp_path / "failed_out"
    code = cli.main([
        "compose", "rustic oak table and chairs",
        "--catalog", str(catalog),
        "--library", str(library),
        "--area", "5x5m",
        "-o", str(output),
        "--resolution", "64x64",
        "--samples", "1",
        "--blender", "/fake/blender",
    ])

    assert code == 1
    report = json.loads((output / "composition_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert "render exploded" in report["error"]
    assert report["failed_step"] == "Render & Export"
    assert "Compose failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--filters", "{"],
        ["--resolution", "bad"],
        ["--area", "oops"],
        ["--limit", "0"],
        ["--samples", "0"],
    ],
)
def test_compose_cli_rejects_invalid_values(tmp_path: Path, extra: list[str]) -> None:
    assert cli.main(["compose", "x", "--catalog", str(tmp_path / "catalog.json"), *extra]) == 2


def test_compose_cli_rejects_bad_constraints(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    assert cli.main(["compose", "x", "--constraints", str(missing)]) == 2

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{bad", encoding="utf-8")
    assert cli.main(["compose", "x", "--constraints", str(invalid)]) == 2

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    assert cli.main(["compose", "x", "--constraints", str(array)]) == 2


def test_compose_cli_requires_existing_library(tmp_path: Path) -> None:
    code = cli.main([
        "compose", "x",
        "--library", str(tmp_path / "missing"),
        "--catalog", str(tmp_path / "catalog.json"),
    ])
    assert code == 2

"""Tests for ``shapeforge asset`` catalog commands."""

from __future__ import annotations

import json
from pathlib import Path

from shapeforge.cli import main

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
    "pine": {
        "id": "pine_tree",
        "name": "Pine tree",
        "category": "nature",
        "style": "rustic",
        "tags": ["pine", "tree"],
        "dimensions": {"width": 1.0, "depth": 1.0, "height": 3.0},
    },
}


def write_library(root: Path) -> Path:
    library = root / "library"
    library.mkdir()
    for name, meta in SIDECARS.items():
        (library / f"{name}.glb").write_bytes(b"glb")
        (library / f"{name}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return library


def test_asset_scan_list_info_and_search(
    tmp_path: Path,
    capsys,
) -> None:
    library = write_library(tmp_path)
    catalog = tmp_path / "catalog.json"

    assert main(["asset", "scan", str(library), "--catalog", str(catalog)]) == 0
    assert catalog.is_file()
    assert "Indexed 3 asset(s)" in capsys.readouterr().out

    assert main(["asset", "list", "--catalog", str(catalog), "--json"]) == 0
    records = json.loads(capsys.readouterr().out)
    assert {record["id"] for record in records} == {"oak_table", "oak_chair", "pine_tree"}

    assert main([
        "asset", "list", "--catalog", str(catalog),
        "--category", "furniture", "--style", "rustic", "--json",
    ]) == 0
    records = json.loads(capsys.readouterr().out)
    assert {record["id"] for record in records} == {"oak_table", "oak_chair"}

    assert main(["asset", "info", "oak_table", "--catalog", str(catalog), "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["id"] == "oak_table"
    assert record["dimensions"]["width"] == 1.2

    assert main(["asset", "info", "oak_table", "--catalog", str(catalog)]) == 0
    info = capsys.readouterr().out
    assert "Rustic oak table" in info
    assert "1.20x0.70x0.75m" in info

    assert main(["asset", "search", "oak table", "--catalog", str(catalog), "--json"]) == 0
    matches = json.loads(capsys.readouterr().out)
    assert matches[0]["asset"]["id"] == "oak_table"
    assert matches[0]["score"] > 0

    assert main([
        "asset", "search", "oak table", "--catalog", str(catalog),
        "--style", "industrial", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out) == []

    assert main(["asset", "search", "oak table", "--catalog", str(catalog), "--style", "industrial"]) == 0
    assert "No matching assets." in capsys.readouterr().out


def test_asset_scan_missing_directory(tmp_path: Path) -> None:
    code = main([
        "asset", "scan", str(tmp_path / "missing"),
        "--catalog", str(tmp_path / "catalog.json"),
    ])
    assert code == 1


def test_asset_commands_require_catalog(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing.json")
    assert main(["asset", "list", "--catalog", missing]) == 1
    assert main(["asset", "info", "x", "--catalog", missing]) == 1
    assert main(["asset", "search", "x", "--catalog", missing]) == 1


def test_asset_info_unknown_id(tmp_path: Path, capsys) -> None:
    library = write_library(tmp_path)
    catalog = tmp_path / "catalog.json"
    assert main(["asset", "scan", str(library), "--catalog", str(catalog)]) == 0
    capsys.readouterr()
    assert main(["asset", "info", "missing", "--catalog", str(catalog)]) == 1
    assert "Unknown asset" in capsys.readouterr().err

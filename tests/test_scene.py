import json
from pathlib import Path

import pytest

from shapeforge import Scene, StructureError
from shapeforge.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.*")), ids=lambda p: p.name)
def test_examples_load_and_build(path):
    scene = Scene.load(path)
    assert scene.objects
    assert all(group.children for group in scene.build())


def test_scene_units(tmp_path):
    spec = tmp_path / "s.toml"
    spec.write_text('[scene]\nunits = "cm"\n[[object]]\ntype = "box"\nwidth = 50\nposition = [100, 0]\n')
    (box,) = Scene.load(spec).objects
    assert box.width == 0.5
    assert box.position == (1.0, 0.0, 0.0)


def test_scene_error_points_at_object(tmp_path):
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"objects": [{"type": "box"}, {"type": "table", "height": "-1m"}]}))
    with pytest.raises(StructureError, match=r"object #2: table: parameter 'height'"):
        Scene.load(spec)


def test_json_round_trip(tmp_path):
    scene = Scene.load(EXAMPLES / "living_room.toml")
    scene.save_json(tmp_path / "out.json")
    again = Scene.load(tmp_path / "out.json")
    assert again.to_dict() == scene.to_dict()


def test_cli_describe_and_check(capsys):
    assert main(["describe", "stairs"]) == 0
    assert "max_riser" in capsys.readouterr().out
    assert main(["describe", "table", "--toml"]) == 0
    assert 'width = "1.6m"' in capsys.readouterr().out
    assert main(["check", str(EXAMPLES / "living_room.toml")]) == 0
    assert "floor_area_m2: 27.0" in capsys.readouterr().out

"""Unit tests for procedural material specs and presets."""

from __future__ import annotations

import pytest

from shapeforge.procedural_materials import (
    MATERIAL_PRESETS,
    ProceduralMaterialError,
    ProceduralMaterialSpec,
    get_material_spec,
    list_materials,
)


def test_presets_validate_and_round_trip() -> None:
    assert list_materials() == ["bark", "grass", "stone", "wood"]
    for name in MATERIAL_PRESETS:
        spec = get_material_spec(name)
        assert spec.kind == name
        assert spec.roughness == pytest.approx(spec.to_dict()["roughness"])
        restored = ProceduralMaterialSpec.from_dict(spec.to_dict())
        assert restored.to_dict() == spec.to_dict()


def test_custom_material_merges_preset() -> None:
    spec = ProceduralMaterialSpec.from_value({
        "preset": "wood",
        "name": "OakPlanks",
        "scale": 7.5,
        "base_color": [0.2, 0.1, 0.05],
    })
    assert spec.name == "OakPlanks"
    assert spec.scale == pytest.approx(7.5)
    assert spec.base_color == [0.2, 0.1, 0.05, 1.0]
    assert spec.secondary_color == pytest.approx(
        ProceduralMaterialSpec.from_value("wood").secondary_color
    )


@pytest.mark.parametrize(
    "value, message",
    [
        ("unobtainium", "unknown procedural material preset"),
        ({"kind": "marble"}, "unknown material kind"),
        ({"kind": "wood", "roughness": 2.0}, "roughness"),
        ({"kind": "wood", "scale": 0.0}, "scale"),
        ({"kind": "wood", "base_color": [2.0, 0.0, 0.0]}, "base_color"),
        ({"kind": "wood", "detail": 99}, "detail"),
        ({"kind": "wood", "nonsense": 1}, "unknown material field"),
    ],
)
def test_invalid_materials_are_rejected(value, message: str) -> None:
    with pytest.raises(ProceduralMaterialError, match=message):
        ProceduralMaterialSpec.from_value(value)

"""Contract tests for independent per-part PBR materials."""

from __future__ import annotations

import json

import pytest

from shapeforge.part_materials import (
    Bands,
    Noise,
    PartMaterial,
    PartMaterialError,
    PartTexture,
    Weave,
    parse_part_material,
    srgb_to_linear,
)

MIN_LENGTH_M = 0.00005
MAX_LENGTH_M = 10.0
MAX_RELIEF_M = 0.01


def _material(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "base_color": "#AABBCC",
        "roughness": 0.5,
        "metallic": 0.0,
    }
    data.update(overrides)
    return data


def _noise(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {"op": "noise", "scale_m": [0.1, 0.2, 0.3]}
    data.update(overrides)
    return data


def _bands(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "op": "bands",
        "axis": "x",
        "spacing_m": 0.05,
        "distortion": 0.25,
    }
    data.update(overrides)
    return data


def _weave(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {"op": "weave", "axis": "z", "spacing_m": 0.02}
    data.update(overrides)
    return data


def _texture(pattern: dict[str, object] | None = None, **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "pattern": pattern if pattern is not None else _noise(),
        "color": "#FFFFFF",
        "roughness": 0.4,
        "relief_m": 0.002,
    }
    data.update(overrides)
    return data


def test_minimal_material_parses_and_serializes_canonically() -> None:
    material = parse_part_material({"base_color": "#A1B2C3", "roughness": 0, "metallic": 1})

    assert material.base_color == "#a1b2c3"
    assert (material.roughness, material.metallic) == (0.0, 1.0)
    assert all(isinstance(value, float) for value in (material.roughness, material.metallic))
    assert material.texture is None
    assert material.to_dict() == {
        "base_color": "#a1b2c3",
        "roughness": 0.0,
        "metallic": 1.0,
    }
    assert json.loads(json.dumps(material.to_dict())) == material.to_dict()


def test_parsed_material_is_passed_through() -> None:
    material = PartMaterial("#112233", 0.5, 1.0)

    assert parse_part_material(material) is material


@pytest.mark.parametrize("texture", [None])
def test_texture_may_be_absent_or_null(texture: None) -> None:
    assert parse_part_material(_material()).texture is None
    assert parse_part_material(_material(texture=texture)).texture is None


def test_full_material_serializes_every_texture_field_canonically() -> None:
    material = parse_part_material(
        _material(
            texture=_texture(
                pattern=_bands(axis="y", spacing_m=0.075, distortion=1),
                color="#F0E0D0",
                roughness=0.8,
                relief_m=MAX_RELIEF_M,
            )
        )
    )

    assert isinstance(material.texture, PartTexture)
    assert isinstance(material.texture.pattern, Bands)
    assert material.to_dict() == {
        "base_color": "#aabbcc",
        "roughness": 0.5,
        "metallic": 0.0,
        "texture": {
            "pattern": {
                "op": "bands",
                "axis": "y",
                "spacing_m": 0.075,
                "distortion": 1.0,
            },
            "color": "#f0e0d0",
            "roughness": 0.8,
            "relief_m": MAX_RELIEF_M,
        },
    }


@pytest.mark.parametrize(
    ("pattern", "pattern_type", "expected"),
    [
        (
            {"op": "noise", "scale_m": [MIN_LENGTH_M, 0.5, MAX_LENGTH_M]},
            Noise,
            {"op": "noise", "scale_m": [MIN_LENGTH_M, 0.5, MAX_LENGTH_M]},
        ),
        (
            {"op": "bands", "axis": "z", "spacing_m": MIN_LENGTH_M, "distortion": 0.0},
            Bands,
            {
                "op": "bands",
                "axis": "z",
                "spacing_m": MIN_LENGTH_M,
                "distortion": 0.0,
            },
        ),
        (
            {"op": "weave", "axis": "x", "spacing_m": MAX_LENGTH_M},
            Weave,
            {"op": "weave", "axis": "x", "spacing_m": MAX_LENGTH_M},
        ),
    ],
)
def test_each_pattern_variant_parses(
    pattern: dict[str, object],
    pattern_type: type[Noise] | type[Bands] | type[Weave],
    expected: dict[str, object],
) -> None:
    material = parse_part_material(_material(texture=_texture(pattern=pattern)))

    assert isinstance(material.texture, PartTexture)
    assert isinstance(material.texture.pattern, pattern_type)
    assert material.texture.pattern.to_dict() == expected


def test_canonical_serialization_returns_fresh_containers() -> None:
    material = parse_part_material(_material(texture=_texture()))

    first = material.to_dict()
    first["base_color"] = "#000000"
    first["texture"]["pattern"]["scale_m"][0] = 9.0  # type: ignore[index]

    assert material.to_dict()["base_color"] == "#aabbcc"
    assert material.to_dict()["texture"]["pattern"]["scale_m"] == [0.1, 0.2, 0.3]  # type: ignore[index]


def test_direct_constructors_validate_and_normalize() -> None:
    texture = PartTexture(
        pattern=Noise(scale_m=(0.1, 0.2, 0.3)),
        color="#AABBCC",
        roughness=0,
        relief_m=MAX_RELIEF_M,
    )
    material = PartMaterial("#112233", 0, 1, texture)

    assert material.to_dict()["texture"]["pattern"]["scale_m"] == [0.1, 0.2, 0.3]
    assert texture.color == "#aabbcc"
    assert material.base_color == "#112233"
    assert material.metallic == 1.0

    with pytest.raises(PartMaterialError, match="PartTexture"):
        PartMaterial("#112233", 0, 1, {})  # type: ignore[arg-type]
    with pytest.raises(PartMaterialError, match="Noise, Bands or Weave"):
        PartTexture(
            pattern={},  # type: ignore[arg-type]
            color="#112233",
            roughness=0,
            relief_m=0,
        )
    with pytest.raises(PartMaterialError, match="pattern.op"):
        Noise(scale_m=(1, 1, 1), op="bands")
    with pytest.raises(PartMaterialError, match="pattern.op"):
        Bands(axis="x", spacing_m=0.1, distortion=0, op="noise")
    with pytest.raises(PartMaterialError, match="pattern.op"):
        Weave(axis="z", spacing_m=0.1, op="bands")


@pytest.mark.parametrize("value", [None, "oak", 3, [], object()])
def test_material_must_be_an_object(value: object) -> None:
    with pytest.raises(PartMaterialError, match="JSON object"):
        parse_part_material(value)


@pytest.mark.parametrize("field", ["base_color", "roughness", "metallic"])
def test_material_requires_base_fields(field: str) -> None:
    data = _material()
    del data[field]

    with pytest.raises(PartMaterialError, match=f"missing required field\\(s\\): {field}"):
        parse_part_material(data)


@pytest.mark.parametrize("field", ["pattern", "color", "roughness", "relief_m"])
def test_texture_requires_all_documented_fields(field: str) -> None:
    texture = _texture()
    del texture[field]

    with pytest.raises(PartMaterialError, match=f"missing required field\\(s\\): {field}"):
        parse_part_material(_material(texture=texture))


@pytest.mark.parametrize("field", ["scale_m"])
def test_noise_requires_scale(field: str) -> None:
    pattern = _noise()
    del pattern[field]

    with pytest.raises(PartMaterialError, match=f"missing required field\\(s\\): {field}"):
        parse_part_material(_material(texture=_texture(pattern=pattern)))


@pytest.mark.parametrize("field", ["axis", "spacing_m", "distortion"])
def test_bands_require_all_documented_fields(field: str) -> None:
    pattern = _bands()
    del pattern[field]

    with pytest.raises(PartMaterialError, match=f"missing required field\\(s\\): {field}"):
        parse_part_material(_material(texture=_texture(pattern=pattern)))


@pytest.mark.parametrize("field", ["axis", "spacing_m"])
def test_weave_requires_axis_and_spacing(field: str) -> None:
    pattern = _weave()
    del pattern[field]

    with pytest.raises(PartMaterialError, match=f"missing required field\\(s\\): {field}"):
        parse_part_material(_material(texture=_texture(pattern=pattern)))


def test_unknown_keys_are_rejected_at_every_level() -> None:
    with pytest.raises(PartMaterialError, match="part material has unexpected field"):
        parse_part_material(_material(name="oak"))
    with pytest.raises(PartMaterialError, match="texture has unexpected field"):
        parse_part_material(_material(texture=_texture(bump=0.1)))
    with pytest.raises(PartMaterialError, match="pattern has unexpected field"):
        parse_part_material(_material(texture=_texture(pattern=_noise(detail=2))))
    with pytest.raises(PartMaterialError, match="pattern has unexpected field"):
        parse_part_material(_material(texture=_texture(pattern=_bands(wave=1))))
    with pytest.raises(PartMaterialError, match="pattern has unexpected field"):
        parse_part_material(_material(texture=_texture(pattern=_weave(threads=2))))


@pytest.mark.parametrize(
    "color",
    ["red", "#fff", "#11223344", "112233", "#11223g", "#11223", " #112233", "#112233 ", 123, None],
)
def test_base_color_requires_opaque_css_hex(color: object) -> None:
    with pytest.raises(PartMaterialError, match="#RRGGBB"):
        parse_part_material(_material(base_color=color))


def test_texture_color_requires_opaque_css_hex() -> None:
    with pytest.raises(PartMaterialError, match="texture.color"):
        parse_part_material(_material(texture=_texture(color="white")))


@pytest.mark.parametrize("field", ["roughness", "metallic"])
@pytest.mark.parametrize(
    "value",
    [True, False, "0.5", None, [0.5], float("nan"), float("inf"), float("-inf"), 10**400],
)
def test_material_numeric_fields_reject_non_numbers(field: str, value: object) -> None:
    with pytest.raises(PartMaterialError, match="finite number"):
        parse_part_material(_material(**{field: value}))


@pytest.mark.parametrize("field", ["roughness", "relief_m"])
@pytest.mark.parametrize(
    "value",
    [True, "0.5", None, [0.5], float("nan"), float("inf"), 10**400],
)
def test_texture_numeric_fields_reject_non_numbers(field: str, value: object) -> None:
    texture = _texture()
    texture[field] = value
    with pytest.raises(PartMaterialError, match="finite number"):
        parse_part_material(_material(texture=texture))


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("value", [True, "0.1", None, float("nan"), float("inf")])
def test_noise_scale_components_reject_non_numbers(index: int, value: object) -> None:
    scale = [0.1, 0.2, 0.3]
    scale[index] = value  # type: ignore[call-overload]

    with pytest.raises(PartMaterialError, match="finite number"):
        parse_part_material(_material(texture=_texture(pattern=_noise(scale_m=scale))))


@pytest.mark.parametrize(
    "scale_m",
    [0.1, "0.1 0.2 0.3", [0.1, 0.2], [0.1, 0.2, 0.3, 0.4], None, {"x": 0.1}],
)
def test_noise_scale_must_be_a_three_number_array(scale_m: object) -> None:
    with pytest.raises(PartMaterialError, match="three-number"):
        parse_part_material(_material(texture=_texture(pattern=_noise(scale_m=scale_m))))


@pytest.mark.parametrize("field", ["roughness", "metallic"])
@pytest.mark.parametrize("value", [-1e-9, 1.0 + 1e-9])
def test_material_unit_fields_enforce_boundaries(field: str, value: float) -> None:
    with pytest.raises(PartMaterialError, match="between 0 and 1"):
        parse_part_material(_material(**{field: value}))


def test_material_unit_boundaries_are_inclusive() -> None:
    low = parse_part_material(_material(roughness=0, metallic=0))
    high = parse_part_material(_material(roughness=1, metallic=1))

    assert (low.roughness, low.metallic) == (0.0, 0.0)
    assert (high.roughness, high.metallic) == (1.0, 1.0)


@pytest.mark.parametrize("value", [-1e-9, MAX_RELIEF_M + 1e-9])
def test_relief_enforces_physical_boundaries(value: float) -> None:
    with pytest.raises(PartMaterialError, match="between 0 and 0.01"):
        parse_part_material(_material(texture=_texture(relief_m=value)))


def test_relief_boundaries_are_inclusive() -> None:
    flat = parse_part_material(_material(texture=_texture(relief_m=0)))
    high = parse_part_material(_material(texture=_texture(relief_m=MAX_RELIEF_M)))

    assert flat.texture.relief_m == 0.0  # type: ignore[union-attr]
    assert high.texture.relief_m == MAX_RELIEF_M  # type: ignore[union-attr]


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("value", [MIN_LENGTH_M - 1e-9, MAX_LENGTH_M + 1e-9])
def test_each_scale_component_enforces_length_boundaries(index: int, value: float) -> None:
    scale = [0.1, 0.2, 0.3]
    scale[index] = value

    with pytest.raises(PartMaterialError, match="between 5e-05 and 10"):
        parse_part_material(_material(texture=_texture(pattern=_noise(scale_m=scale))))


@pytest.mark.parametrize("value", [MIN_LENGTH_M - 1e-9, MAX_LENGTH_M + 1e-9])
@pytest.mark.parametrize(
    "pattern",
    [
        {"op": "bands", "axis": "x", "spacing_m": 0.1, "distortion": 0.0},
        {"op": "weave", "axis": "y", "spacing_m": 0.1},
    ],
)
def test_spacing_enforces_length_boundaries(pattern: dict[str, object], value: float) -> None:
    pattern["spacing_m"] = value

    with pytest.raises(PartMaterialError, match="between 5e-05 and 10"):
        parse_part_material(_material(texture=_texture(pattern=pattern)))


def test_scale_and_spacing_lower_boundaries_are_inclusive() -> None:
    material = parse_part_material(
        _material(
            texture=_texture(
                pattern={
                    "op": "bands",
                    "axis": "x",
                    "spacing_m": MIN_LENGTH_M,
                    "distortion": 0,
                }
            )
        )
    )
    noise = parse_part_material(_material(texture=_texture(pattern=_noise(scale_m=[MIN_LENGTH_M] * 3))))

    assert material.texture.pattern.spacing_m == MIN_LENGTH_M  # type: ignore[union-attr]
    assert noise.texture.pattern.scale_m == (MIN_LENGTH_M,) * 3  # type: ignore[union-attr]


@pytest.mark.parametrize("value", [-1e-9, 1.0 + 1e-9])
def test_bands_distortion_enforces_unit_boundaries(value: float) -> None:
    with pytest.raises(PartMaterialError, match="between 0 and 1"):
        parse_part_material(_material(texture=_texture(pattern=_bands(distortion=value))))


def test_bands_distortion_boundaries_are_inclusive() -> None:
    low = parse_part_material(_material(texture=_texture(pattern=_bands(distortion=0))))
    high = parse_part_material(_material(texture=_texture(pattern=_bands(distortion=1))))

    assert low.texture.pattern.distortion == 0.0  # type: ignore[union-attr]
    assert high.texture.pattern.distortion == 1.0  # type: ignore[union-attr]


@pytest.mark.parametrize("axis", ["X", "Y", "-x", "", "xy", None, 1])
@pytest.mark.parametrize(
    "pattern",
    [
        {"op": "bands", "spacing_m": 0.1, "distortion": 0.0},
        {"op": "weave", "spacing_m": 0.1},
    ],
)
def test_axes_must_be_lower_case_x_y_z(pattern: dict[str, object], axis: object) -> None:
    pattern["axis"] = axis

    with pytest.raises(PartMaterialError, match="one of x, y, z"):
        parse_part_material(_material(texture=_texture(pattern=pattern)))


@pytest.mark.parametrize("op", ["tiles", "Noise", "", None, 1])
def test_pattern_op_must_be_one_of_the_discriminants(op: object) -> None:
    with pytest.raises(PartMaterialError, match="pattern.op must be one of"):
        parse_part_material(_material(texture=_texture(pattern={"op": op, "scale_m": [0.1, 0.1, 0.1]})))


def test_pattern_must_be_an_object() -> None:
    with pytest.raises(PartMaterialError, match="pattern must be a JSON object"):
        parse_part_material(_material(texture=_texture(pattern=[])))  # type: ignore[arg-type]


def test_texture_must_be_an_object_or_null() -> None:
    with pytest.raises(PartMaterialError, match="texture must be a JSON object"):
        parse_part_material(_material(texture="noise"))


def test_srgb_to_linear_matches_known_shades_and_threshold() -> None:
    assert srgb_to_linear("#000000") == (0.0, 0.0, 0.0, 1.0)
    assert srgb_to_linear("#FFFFFF") == pytest.approx((1.0, 1.0, 1.0, 1.0))
    assert srgb_to_linear("#FF0000") == pytest.approx((1.0, 0.0, 0.0, 1.0))
    assert srgb_to_linear("#808080") == pytest.approx((0.2158605, 0.2158605, 0.2158605, 1.0))
    assert srgb_to_linear("#0A0A0A")[0] == pytest.approx((10 / 255) / 12.92)
    assert srgb_to_linear("#0B0B0B")[0] == pytest.approx(((11 / 255 + 0.055) / 1.055) ** 2.4)


def test_srgb_to_linear_is_case_insensitive_and_always_opaque() -> None:
    assert srgb_to_linear("#A1B2C3") == srgb_to_linear("#a1b2c3")
    assert srgb_to_linear("#123456")[3] == 1.0


@pytest.mark.parametrize("color", ["red", "#fff", "#11223344", "112233", 123, None])
def test_srgb_to_linear_rejects_non_css_hex(color: object) -> None:
    with pytest.raises(PartMaterialError, match="#RRGGBB"):
        srgb_to_linear(color)  # type: ignore[arg-type]

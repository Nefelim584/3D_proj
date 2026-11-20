import math

import pytest

from shapeforge.units import UnitError, default_unit, parse_angle, parse_length


@pytest.mark.parametrize(
    ("text", "meters"),
    [
        (2, 2.0),
        ("80cm", 0.8),
        ("2.5 m", 2.5),
        ("1200mm", 1.2),
        ("6ft", 1.8288),
        ("5ft 11in", 1.8034),
        ("5' 11\"", 1.8034),
        (".5m", 0.5),
        ("1e3mm", 1.0),
    ],
)
def test_parse_length(text, meters):
    assert parse_length(text) == pytest.approx(meters)


def test_default_unit_applies_to_bare_numbers_only():
    with default_unit("cm"):
        assert parse_length(80) == pytest.approx(0.8)
        assert parse_length("80") == pytest.approx(0.8)
        assert parse_length("2m") == pytest.approx(2.0)
    assert parse_length(80) == 80.0


@pytest.mark.parametrize("bad", ["", "abc", "3 parsecs", True, None, "5cm!"])
def test_parse_length_rejects(bad):
    with pytest.raises(UnitError):
        parse_length(bad)


def test_parse_angle():
    assert parse_angle(90) == 90
    assert parse_angle("45deg") == 45
    assert parse_angle(f"{math.pi}rad") == pytest.approx(180)

"""Parsing of human-friendly measurements.

Every length inside ShapeForge is stored in meters (Blender's native unit).
Users may write lengths as plain numbers (interpreted in the current default
unit, meters unless changed) or as strings with a unit suffix: ``"80cm"``,
``"2.5 m"``, ``"1200mm"``, ``"6ft"``, ``"5' 11\""``, ``"30in"``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

LENGTH_UNITS: dict[str, float] = {
    "mm": 0.001,
    "cm": 0.01,
    "dm": 0.1,
    "m": 1.0,
    "km": 1000.0,
    "in": 0.0254,
    '"': 0.0254,
    "ft": 0.3048,
    "'": 0.3048,
    "yd": 0.9144,
}

ANGLE_UNITS: dict[str, float] = {
    "deg": 1.0,
    "°": 1.0,
    "rad": 180.0 / math.pi,
}

_default_length_unit: ContextVar[str] = ContextVar("default_length_unit", default="m")

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_TERM = re.compile(rf"\s*({_NUMBER})\s*([a-zA-Z°'\"]*)\s*")


class UnitError(ValueError):
    pass


@contextmanager
def default_unit(unit: str) -> Iterator[None]:
    """Interpret bare numbers as ``unit`` inside this block."""
    if unit not in LENGTH_UNITS:
        raise UnitError(f"Unknown length unit {unit!r}; known: {', '.join(LENGTH_UNITS)}")
    token = _default_length_unit.set(unit)
    try:
        yield
    finally:
        _default_length_unit.reset(token)


def _parse_compound(text: str, units: dict[str, float], default: str, kind: str) -> float:
    pos, total, matched = 0, 0.0, False
    while pos < len(text):
        m = _TERM.match(text, pos)
        if not m or m.end() == pos:
            raise UnitError(f"Cannot parse {kind} {text!r}")
        value, unit = float(m.group(1)), m.group(2).lower() or default
        if unit not in units:
            raise UnitError(f"Unknown {kind} unit {unit!r} in {text!r}; known: {', '.join(units)}")
        total += value * units[unit]
        pos, matched = m.end(), True
    if not matched:
        raise UnitError(f"Empty {kind} value")
    return total


def parse_length(value: float | int | str) -> float:
    """Convert a length to meters. Compound values like ``"5ft 11in"`` are summed."""
    if isinstance(value, bool):
        raise UnitError(f"Expected a length, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value) * LENGTH_UNITS[_default_length_unit.get()]
    if isinstance(value, str):
        return _parse_compound(value.strip(), LENGTH_UNITS, _default_length_unit.get(), "length")
    raise UnitError(f"Expected a length, got {type(value).__name__}: {value!r}")


def parse_angle(value: float | int | str) -> float:
    """Convert an angle to degrees. Bare numbers are degrees."""
    if isinstance(value, bool):
        raise UnitError(f"Expected an angle, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return _parse_compound(value.strip(), ANGLE_UNITS, "deg", "angle")
    raise UnitError(f"Expected an angle, got {type(value).__name__}: {value!r}")


def format_length(meters: float) -> str:
    if meters == 0:
        return "0m"
    if abs(meters) < 0.01:
        return f"{meters * 1000:g}mm"
    if abs(meters) < 1:
        return f"{meters * 100:g}cm"
    return f"{meters:g}m"

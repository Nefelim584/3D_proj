"""Validated procedural material templates for wood, bark, stone, and grass.

The spec is pure Python; the Blender node tree is built by
``shapeforge.blender.procedural_material``. Presets are versioned so cached
materials can be regenerated when the shader graph changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

RGBA = tuple[float, float, float, float]

MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "wood": {
        "name": "SF_ProceduralWood",
        "kind": "wood",
        "base_color": [0.24, 0.11, 0.045, 1.0],
        "secondary_color": [0.72, 0.43, 0.18, 1.0],
        "roughness": 0.55,
        "scale": 4.0,
        "detail": 6.0,
        "distortion": 1.8,
        "bump_strength": 0.22,
        "seed": 0,
        "version": 1,
    },
    "bark": {
        "name": "SF_ProceduralBark",
        "kind": "bark",
        "base_color": [0.09, 0.05, 0.03, 1.0],
        "secondary_color": [0.32, 0.20, 0.11, 1.0],
        "roughness": 0.9,
        "scale": 9.0,
        "detail": 8.0,
        "distortion": 0.9,
        "bump_strength": 0.5,
        "seed": 0,
        "version": 1,
    },
    "stone": {
        "name": "SF_ProceduralStone",
        "kind": "stone",
        "base_color": [0.22, 0.22, 0.21, 1.0],
        "secondary_color": [0.58, 0.57, 0.53, 1.0],
        "roughness": 0.85,
        "scale": 5.0,
        "detail": 6.0,
        "distortion": 0.4,
        "bump_strength": 0.35,
        "seed": 0,
        "version": 1,
    },
    "grass": {
        "name": "SF_ProceduralGrass",
        "kind": "grass",
        "base_color": [0.07, 0.20, 0.045, 1.0],
        "secondary_color": [0.35, 0.58, 0.15, 1.0],
        "roughness": 0.8,
        "scale": 12.0,
        "detail": 4.0,
        "distortion": 0.6,
        "bump_strength": 0.18,
        "seed": 0,
        "version": 1,
    },
}

MATERIAL_KINDS = frozenset(MATERIAL_PRESETS)


class ProceduralMaterialError(ValueError):
    """A procedural material spec is malformed."""


def _color(value: Any, what: str) -> RGBA:
    if not isinstance(value, (list, tuple)) or len(value) not in (3, 4):
        raise ProceduralMaterialError(f"{what} must have 3 or 4 components")
    try:
        components = [float(component) for component in value]
    except (TypeError, ValueError) as exc:
        raise ProceduralMaterialError(f"{what} must be numeric") from exc
    if len(components) == 3:
        components.append(1.0)
    if any(component < 0.0 or component > 1.0 for component in components):
        raise ProceduralMaterialError(f"{what} components must be between 0 and 1")
    return (components[0], components[1], components[2], components[3])


def _number(value: Any, what: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool):
        raise ProceduralMaterialError(f"{what} must be a number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ProceduralMaterialError(f"{what} must be a number") from exc
    if minimum is not None and result < minimum:
        raise ProceduralMaterialError(f"{what} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ProceduralMaterialError(f"{what} must be <= {maximum}")
    return result


@dataclass
class ProceduralMaterialSpec:
    name: str = "SF_ProceduralWood"
    kind: str = "wood"
    base_color: list[float] = field(default_factory=lambda: [0.24, 0.11, 0.045, 1.0])
    secondary_color: list[float] = field(default_factory=lambda: [0.72, 0.43, 0.18, 1.0])
    roughness: float = 0.55
    scale: float = 4.0
    detail: float = 6.0
    distortion: float = 1.8
    bump_strength: float = 0.22
    seed: int = 0
    version: int = 1

    def __post_init__(self) -> None:
        self.name = str(self.name or "").strip()
        if not self.name:
            raise ProceduralMaterialError("material name is required")
        self.kind = str(self.kind).strip().lower()
        if self.kind not in MATERIAL_KINDS:
            raise ProceduralMaterialError(
                f"unknown material kind {self.kind!r}; use {', '.join(sorted(MATERIAL_KINDS))}"
            )
        self.base_color = list(_color(self.base_color, "base_color"))
        self.secondary_color = list(_color(self.secondary_color, "secondary_color"))
        self.roughness = _number(self.roughness, "roughness", minimum=0.0, maximum=1.0)
        self.scale = _number(self.scale, "scale", minimum=0.001)
        self.detail = _number(self.detail, "detail", minimum=0.0, maximum=16.0)
        self.distortion = _number(self.distortion, "distortion", minimum=0.0, maximum=16.0)
        self.bump_strength = _number(self.bump_strength, "bump_strength", minimum=0.0, maximum=1.0)
        self.seed = int(self.seed)
        self.version = int(self.version)
        if self.version < 1:
            raise ProceduralMaterialError("version must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "base_color": list(self.base_color),
            "secondary_color": list(self.secondary_color),
            "roughness": self.roughness,
            "scale": self.scale,
            "detail": self.detail,
            "distortion": self.distortion,
            "bump_strength": self.bump_strength,
            "seed": self.seed,
            "version": self.version,
        }

    @classmethod
    def from_value(cls, value: str | dict[str, Any] | ProceduralMaterialSpec) -> ProceduralMaterialSpec:
        if isinstance(value, ProceduralMaterialSpec):
            return value
        if isinstance(value, str):
            preset = MATERIAL_PRESETS.get(value.lower())
            if preset is None:
                raise ProceduralMaterialError(
                    f"unknown procedural material preset {value!r}; "
                    f"use {', '.join(sorted(MATERIAL_PRESETS))}"
                )
            return cls.from_dict(preset)
        if not isinstance(value, dict):
            raise ProceduralMaterialError(
                f"material must be a preset name or object, got {type(value).__name__}"
            )
        return cls.from_dict(value)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProceduralMaterialSpec:
        payload = dict(data)
        preset_name = payload.pop("preset", None)
        if preset_name:
            preset = MATERIAL_PRESETS.get(str(preset_name).lower())
            if preset is None:
                raise ProceduralMaterialError(f"unknown procedural material preset {preset_name!r}")
            merged = dict(preset)
            merged.update(payload)
            payload = merged
        known = {
            "name", "kind", "base_color", "secondary_color", "roughness", "scale",
            "detail", "distortion", "bump_strength", "seed", "version",
        }
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ProceduralMaterialError(f"unknown material field(s): {', '.join(unknown)}")
        return cls(**payload)


def get_material_spec(name: str) -> ProceduralMaterialSpec:
    return ProceduralMaterialSpec.from_value(name)


def list_materials() -> list[str]:
    return sorted(MATERIAL_PRESETS)

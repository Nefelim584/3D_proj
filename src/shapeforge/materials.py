"""Material descriptions and a palette of ready-made presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .color import ColorConverter

RGBA = tuple[float, float, float, float]


@dataclass(frozen=True)
class Material:
    name: str
    color: RGBA = (0.8, 0.8, 0.8, 1.0)
    roughness: float = 0.5
    metallic: float = 0.0
    transmission: float = 0.0
    texture_set: str | None = None

    @property
    def is_transparent(self) -> bool:
        return self.transmission > 0 or self.color[3] < 1


def hex_to_rgba(value: str) -> RGBA:
    text = value.lstrip("#")
    if len(text) not in (6, 8):
        raise ValueError(f"Colour must be #RRGGBB or #RRGGBBAA, got {value!r}")
    channels = [int(text[i : i + 2], 16) / 255 for i in range(0, len(text), 2)]
    if len(channels) == 3:
        channels.append(1.0)
    return tuple(channels)  # type: ignore[return-value]


# Bundled texture-set IDs are immutable; use a new ID when their maps change.
OAK_TEXTURE_SET = "oak_veneer_01"


PRESETS: dict[str, Material] = {
    m.name: m
    for m in [
        Material("wood", hex_to_rgba("#a0703c"), roughness=0.6),
        Material("oak", hex_to_rgba("#c49a6c"), roughness=0.55),
        Material("oak_oiled_v1", hex_to_rgba("#c49a6c"), roughness=0.45, texture_set=OAK_TEXTURE_SET),
        Material("walnut", hex_to_rgba("#5a3a22"), roughness=0.5),
        Material("plaster", hex_to_rgba("#eeebe4"), roughness=0.9),
        Material("white", hex_to_rgba("#f5f5f5"), roughness=0.4),
        Material("black", hex_to_rgba("#1a1a1a"), roughness=0.4),
        Material("concrete", hex_to_rgba("#9a9a96"), roughness=0.95),
        Material("brick", hex_to_rgba("#9c4a32"), roughness=0.9),
        Material("tile", hex_to_rgba("#d8d4cc"), roughness=0.2),
        Material("metal", hex_to_rgba("#b8b8bc"), roughness=0.3, metallic=1.0),
        Material("steel", hex_to_rgba("#7d8085"), roughness=0.35, metallic=1.0),
        Material("black_powder_coat_v1", ColorConverter.hex_to_linear_rgba("#292929"), roughness=0.46),
        Material("glass", (0.85, 0.93, 1.0, 0.25), roughness=0.02, transmission=1.0),
        Material("fabric", hex_to_rgba("#566b8a"), roughness=1.0),
        Material("grass", hex_to_rgba("#4f7a35"), roughness=1.0),
        Material("stone", hex_to_rgba("#7a7a7a"), roughness=0.9),
        Material("terracotta", hex_to_rgba("#c04e2d"), roughness=0.8),
    ]
}


def resolve_material(value: Any) -> Material | None:
    """Accept a preset name, a hex colour, a mapping, a Material or ``None``."""
    if value is None or isinstance(value, Material):
        return value
    if isinstance(value, str):
        if value in PRESETS:
            return PRESETS[value]
        if value.startswith("#"):
            return Material(f"color_{value.lstrip('#').lower()}", hex_to_rgba(value))
        raise ValueError(f"Unknown material {value!r}; presets: {', '.join(PRESETS)}")
    if isinstance(value, dict):
        data = dict(value)
        base = PRESETS.get(data.pop("preset", ""))
        color = data.pop("color", None)
        if isinstance(color, str):
            color = hex_to_rgba(color)
        elif color is not None:
            color = tuple(color) + (1.0,) * (4 - len(color))
        fields = {
            "name": data.pop("name", None) or (base.name if base else "custom"),
            "color": color or (base.color if base else Material.color),
            "roughness": data.pop("roughness", base.roughness if base else Material.roughness),
            "metallic": data.pop("metallic", base.metallic if base else Material.metallic),
            "transmission": data.pop("transmission", base.transmission if base else 0.0),
            "texture_set": data.pop("texture_set", base.texture_set if base else None),
        }
        if data:
            raise ValueError(f"Unknown material keys: {', '.join(data)}")
        if fields["texture_set"] not in (None, OAK_TEXTURE_SET):
            raise ValueError(f"Unknown texture set {fields['texture_set']!r}")
        return Material(**fields)
    raise ValueError(f"Cannot interpret material {value!r}")

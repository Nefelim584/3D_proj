"""PBR material definition owned by ShapeForge."""

from dataclasses import dataclass

from .color import ColorConverter


@dataclass
class PBRMaterial:
    name: str
    base_color_hex: str = "#808080"
    roughness: float = 0.5
    metallic: float = 0.0
    transmission: float = 0.0
    ior: float = 1.45
    alpha: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PBR material name is required")
        if not 0.0 <= self.roughness <= 1.0:
            raise ValueError("roughness must be between 0 and 1")
        if not 0.0 <= self.metallic <= 1.0:
            raise ValueError("metallic must be between 0 and 1")
        self.base_color_hex = ColorConverter.srgb_to_hex(
            ColorConverter.hex_to_srgb(self.base_color_hex)
        )

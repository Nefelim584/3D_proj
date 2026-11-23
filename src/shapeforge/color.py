"""sRGB and linear color conversion helpers owned by ShapeForge."""

import re
from collections.abc import Sequence

HEX_PATTERN = re.compile(r"^#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")


class ColorConverter:
    @classmethod
    def hex_to_srgb(cls, hex_code: str) -> tuple[float, float, float]:
        match = HEX_PATTERN.match(hex_code.strip())
        if not match:
            raise ValueError("Invalid HEX color")
        digits = match.group(1)
        if len(digits) == 3:
            digits = "".join(character * 2 for character in digits)
        red, green, blue = (int(digits[index:index + 2], 16) / 255.0 for index in (0, 2, 4))
        return (red, green, blue)

    @classmethod
    def srgb_channel_to_linear(cls, value: float) -> float:
        value = max(0.0, min(1.0, value))
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    @classmethod
    def hex_to_linear_rgba(cls, hex_code: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
        red, green, blue = cls.hex_to_srgb(hex_code)
        return (
            round(cls.srgb_channel_to_linear(red), 6),
            round(cls.srgb_channel_to_linear(green), 6),
            round(cls.srgb_channel_to_linear(blue), 6),
            max(0.0, min(1.0, alpha)),
        )

    @classmethod
    def srgb_to_hex(cls, srgb: Sequence[float]) -> str:
        if len(srgb) < 3:
            raise ValueError("RGB sequence must contain 3 values")
        channels = [max(0, min(255, int(round(value * 255)))) for value in srgb[:3]]
        return "#" + "".join(f"{channel:02X}" for channel in channels)

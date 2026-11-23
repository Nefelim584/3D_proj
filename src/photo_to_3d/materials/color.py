"""Color space conversions and gamma corrections for physically-based rendering."""

import re
from collections.abc import Sequence

HEX_PATTERN = re.compile(r"^#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")


class ColorConverter:
    """Utilities for converting between hex, standard sRGB, and linear photometric color spaces."""

    @classmethod
    def hex_to_srgb(cls, hex_code: str) -> tuple[float, float, float]:
        """Converts a 3 or 6 digit hex string to normalized sRGB floats in range [0.0, 1.0]."""
        clean = hex_code.strip()
        match = HEX_PATTERN.match(clean)
        if not match:
            raise ValueError(f"Invalid HEX color '{hex_code}'. Must be 3 or 6 hexadecimal characters.")

        digits = match.group(1)
        if len(digits) == 3:
            # Expand shorthand #RGB -> #RRGGBB
            digits = "".join(c * 2 for c in digits)

        r = int(digits[0:2], 16) / 255.0
        g = int(digits[2:4], 16) / 255.0
        b = int(digits[4:6], 16) / 255.0
        return (round(r, 6), round(g, 6), round(b, 6))

    @classmethod
    def srgb_channel_to_linear(cls, c: float) -> float:
        """Converts an individual sRGB channel to Linear RGB using the standard IEC 61966-2-1 curve."""
        c = max(0.0, min(1.0, c))
        if c <= 0.04045:
            return c / 12.92
        return ((c + 0.055) / 1.055) ** 2.4

    @classmethod
    def linear_channel_to_srgb(cls, c: float) -> float:
        """Converts an individual Linear RGB channel back to sRGB."""
        c = max(0.0, min(1.0, c))
        if c <= 0.0031308:
            return c * 12.92
        return 1.055 * (c ** (1.0 / 2.4)) - 0.055

    @classmethod
    def hex_to_linear_rgba(
        cls, hex_code: str, alpha: float = 1.0
    ) -> tuple[float, float, float, float]:
        """Converts a HEX color directly to a 4-channel Linear RGBA tuple for Blender shaders."""
        srgb_r, srgb_g, srgb_b = cls.hex_to_srgb(hex_code)
        lin_r = cls.srgb_channel_to_linear(srgb_r)
        lin_g = cls.srgb_channel_to_linear(srgb_g)
        lin_b = cls.srgb_channel_to_linear(srgb_b)
        safe_alpha = max(0.0, min(1.0, alpha))
        return (round(lin_r, 6), round(lin_g, 6), round(lin_b, 6), round(safe_alpha, 6))

    @classmethod
    def srgb_to_hex(cls, srgb: Sequence[float]) -> str:
        """Converts a sequence of 3 floats [0.0, 1.0] to a standardized uppercase #RRGGBB hex code."""
        if len(srgb) < 3:
            raise ValueError("RGB sequence must contain at least 3 elements.")
        r = max(0, min(255, int(round(srgb[0] * 255))))
        g = max(0, min(255, int(round(srgb[1] * 255))))
        b = max(0, min(255, int(round(srgb[2] * 255))))
        return f"#{r:02X}{g:02X}{b:02X}"

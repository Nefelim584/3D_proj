"""Pixel accessors that narrow Pillow's loosely typed return values."""

from PIL import Image


def luminance(image: Image.Image, xy: tuple[int, int]) -> float:
    """Read one pixel of a single-band image as a float.

    Pillow types ``getpixel`` as ``float | tuple[int, ...] | None`` because it covers
    every band layout, while callers here always operate on images converted to 'L'.
    """
    value = image.getpixel(xy)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, tuple) and value:
        return float(value[0])
    return 0.0

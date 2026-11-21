"""Lightweight focal cropping and subject boundary estimation on CPU."""

from pathlib import Path
from typing import Optional, Union

from PIL import Image, ImageFilter, ImageOps
from pydantic import BaseModel, Field


class BoundingBox2D(BaseModel):
    """2D image-space bounding box normalized to [0.0, 1.0]."""

    min_x: float = Field(ge=0.0, le=1.0)
    min_y: float = Field(ge=0.0, le=1.0)
    max_x: float = Field(ge=0.0, le=1.0)
    max_y: float = Field(ge=0.0, le=1.0)

    @property
    def width(self) -> float:
        return max(0.0, self.max_x - self.min_x)

    @property
    def height(self) -> float:
        return max(0.0, self.max_y - self.min_y)

    def to_pixel_box(self, img_width: int, img_height: int) -> tuple[int, int, int, int]:
        """Converts normalized fractions to integer pixel coordinates (left, top, right, bottom)."""
        left = int(round(self.min_x * img_width))
        top = int(round(self.min_y * img_height))
        right = int(round(self.max_x * img_width))
        bottom = int(round(self.max_y * img_height))
        return (max(0, left), max(0, top), min(img_width, right), min(img_height, bottom))


class FocalCropper:
    """Estimates the central subject boundary and performs focal zooms without neural weights."""

    @classmethod
    def estimate_subject_bounds(
        cls, img: Image.Image, margin_factor: float = 0.05
    ) -> BoundingBox2D:
        """Estimates the salient subject bounding box using background difference on CPU."""
        gray = img.convert("L")
        w, h = gray.size

        # Sample background luminance from the 4 corners
        corners = [
            gray.getpixel((0, 0)),
            gray.getpixel((w - 1, 0)),
            gray.getpixel((0, h - 1)),
            gray.getpixel((w - 1, h - 1)),
        ]
        bg_val = sum(corners) / 4.0

        # Contrast mask where pixels differ significantly from background
        diff_mask = Image.eval(gray, lambda p: 255 if abs(p - bg_val) > 25 else 0)
        bbox = diff_mask.getbbox()

        if not bbox:
            # If no distinct difference found, return central 90% box
            return BoundingBox2D(min_x=0.05, min_y=0.05, max_x=0.95, max_y=0.95)

        left, top, right, bottom = bbox

        # Add slight margin
        pad_x = int(w * margin_factor)
        pad_y = int(h * margin_factor)

        norm_min_x = max(0.0, (left - pad_x) / w)
        norm_min_y = max(0.0, (top - pad_y) / h)
        norm_max_x = min(1.0, (right + pad_x) / w)
        norm_max_y = min(1.0, (bottom + pad_y) / h)

        return BoundingBox2D(
            min_x=round(norm_min_x, 4),
            min_y=round(norm_min_y, 4),
            max_x=round(norm_max_x, 4),
            max_y=round(norm_max_y, 4),
        )

    @classmethod
    def crop_to_focal_area(
        cls,
        img: Image.Image,
        bounds: Optional[BoundingBox2D] = None,
        output_path: Optional[Path] = None,
    ) -> Image.Image:
        """Crops image to the estimated or supplied subject bounding box."""
        box = bounds or cls.estimate_subject_bounds(img)
        w, h = img.size
        pixel_box = box.to_pixel_box(w, h)
        cropped = img.crop(pixel_box)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(output_path)

        return cropped

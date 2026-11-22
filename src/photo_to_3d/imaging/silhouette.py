"""CPU silhouette segmentation and objective render comparison metrics."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageOps

from photo_to_3d.imaging.focal_crop import BoundingBox2D, FocalCropper
from photo_to_3d.models.common import ViewType


VIEW_AZIMUTH_DEGREES: dict[ViewType, float] = {
    ViewType.FRONT: 0.0,
    ViewType.RIGHT: 90.0,
    ViewType.BACK: 180.0,
    ViewType.LEFT: -90.0,
    ViewType.ISOMETRIC: 45.0,
    ViewType.TOP: 0.0,
    ViewType.BOTTOM: 0.0,
    ViewType.UNKNOWN: 0.0,
    ViewType.TURNTABLE: 0.0,
}


def _pixel_data(image: Image.Image) -> list[int]:
    get_flattened_data = getattr(image, "get_flattened_data", None)
    if get_flattened_data is not None:
        return list(get_flattened_data())
    return list(image.getdata())


class SilhouetteMetrics:
    """Foreground masks and comparison metrics used by the objective critic."""

    @staticmethod
    def _mask_from_image(image: Image.Image) -> Image.Image:
        gray = image.convert("L")
        width, height = gray.size
        corners = [
            gray.getpixel((0, 0)),
            gray.getpixel((width - 1, 0)),
            gray.getpixel((0, height - 1)),
            gray.getpixel((width - 1, height - 1)),
        ]
        background = sum(corners) / len(corners)
        mask = gray.point(lambda value: 255 if abs(value - background) > 20 else 0)
        mask = ImageOps.autocontrast(mask)
        return mask

    @classmethod
    def segment(
        cls,
        image_path: Path,
        output_path: Path,
        bounds: BoundingBox2D | None = None,
    ) -> Path:
        """Create a binary foreground mask, using FocalCropper bounds as a safety envelope."""
        with Image.open(image_path).convert("RGB") as image:
            subject_bounds = bounds or FocalCropper.estimate_subject_bounds(image)
            mask = cls._mask_from_image(image)
            envelope = Image.new("L", image.size, 0)
            envelope.paste(255, subject_bounds.to_pixel_box(*image.size))
            mask = ImageChops.multiply(mask, envelope)
            if mask.getbbox() is None:
                # Uniform/low-contrast inputs still get a deterministic central subject mask.
                mask = Image.new("L", image.size, 0)
                mask.paste(255, subject_bounds.to_pixel_box(*image.size))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            mask.save(output_path)
        return output_path

    @classmethod
    def iou(cls, source_mask_path: Path, render_path: Path) -> float:
        """Compare a source silhouette mask with a rendered image foreground mask."""
        with Image.open(source_mask_path).convert("L") as source, Image.open(render_path).convert("RGB") as render:
            render_mask = cls._mask_from_image(render).resize(source.size, Image.Resampling.NEAREST)
            source_binary = source.point(lambda value: 1 if value > 0 else 0)
            render_binary = render_mask.point(lambda value: 1 if value > 0 else 0)
            source_values = _pixel_data(source_binary)
            render_values = _pixel_data(render_binary)
        intersection = sum(a and b for a, b in zip(source_values, render_values))
        union = sum(a or b for a, b in zip(source_values, render_values))
        return round(intersection / union, 6) if union else 1.0

    @staticmethod
    def estimate_azimuth(view: ViewType) -> float:
        """Return the canonical relative azimuth used for a paired render."""
        return VIEW_AZIMUTH_DEGREES.get(view, 0.0)

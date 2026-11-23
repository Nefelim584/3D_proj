"""CPU silhouette segmentation and objective render comparison metrics."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageOps

from photo_to_3d.imaging.focal_crop import BoundingBox2D, FocalCropper
from photo_to_3d.imaging.pixels import luminance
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
    return [int(value) for value in image.getdata()]  # type: ignore[attr-defined]


class SilhouetteMetrics:
    """Foreground masks and comparison metrics used by the objective critic."""

    @staticmethod
    def _mask_from_image(image: Image.Image) -> Image.Image:
        gray = image.convert("L")
        width, height = gray.size
        corners = [
            luminance(gray, (0, 0)),
            luminance(gray, (width - 1, 0)),
            luminance(gray, (0, height - 1)),
            luminance(gray, (width - 1, height - 1)),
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
            render_mask = cls._mask_from_image(render)
            source_bbox = source.getbbox()
            render_bbox = render_mask.getbbox()
            if not source_bbox or not render_bbox:
                return 1.0 if not source_bbox and not render_bbox else 0.0
            source_crop = source.crop(source_bbox)
            render_crop = render_mask.crop(render_bbox)
            canvas_size = 256
            # Fit each silhouette inside the canvas: scaling by the larger ratio would
            # push the longer axis past the canvas and silently crop it, which makes
            # every convex shape normalize to a full square and IoU collapse to 1.0.
            source_scale = min(canvas_size / source_crop.width, canvas_size / source_crop.height)
            render_scale = min(canvas_size / render_crop.width, canvas_size / render_crop.height)
            source_crop = source_crop.resize(
                (max(1, round(source_crop.width * source_scale)),
                 max(1, round(source_crop.height * source_scale))),
                Image.Resampling.NEAREST,
            )
            render_crop = render_crop.resize(
                (max(1, round(render_crop.width * render_scale)),
                 max(1, round(render_crop.height * render_scale))),
                Image.Resampling.NEAREST,
            )
            source_canvas = Image.new("L", (canvas_size, canvas_size), 0)
            render_canvas = Image.new("L", (canvas_size, canvas_size), 0)
            source_canvas.paste(
                source_crop,
                ((canvas_size - source_crop.width) // 2, (canvas_size - source_crop.height) // 2),
            )
            render_canvas.paste(
                render_crop,
                ((canvas_size - render_crop.width) // 2, (canvas_size - render_crop.height) // 2),
            )
            source_binary = source_canvas.point(lambda value: 1 if value > 0 else 0)
            render_binary = render_canvas.point(lambda value: 1 if value > 0 else 0)
            source_values = _pixel_data(source_binary)
            render_values = _pixel_data(render_binary)
        intersection = sum(a and b for a, b in zip(source_values, render_values))
        union = sum(a or b for a, b in zip(source_values, render_values))
        return round(intersection / union, 6) if union else 1.0

    @staticmethod
    def estimate_azimuth(view: ViewType) -> float:
        """Return the canonical relative azimuth used for a paired render."""
        return VIEW_AZIMUTH_DEGREES.get(view, 0.0)

    @staticmethod
    def confidence(mask_path: Path) -> float:
        """Estimate foreground-mask reliability from occupied area and edge contrast."""
        with Image.open(mask_path).convert("L") as mask:
            binary = mask.point(lambda value: 1 if value > 32 else 0)
            values = _pixel_data(binary)
            if not values:
                return 0.0
            occupied = sum(values) / len(values)
            bbox = binary.getbbox()
            if bbox is None:
                return 0.0
            width, height = binary.size
            box_width = bbox[2] - bbox[0]
            box_height = bbox[3] - bbox[1]
            framing = min(1.0, (box_width * box_height) / (width * height * 0.75))
            area_confidence = max(0.0, 1.0 - abs(occupied - 0.18) / 0.18)
            return round(max(0.0, min(1.0, 0.6 * framing + 0.4 * area_confidence)), 6)

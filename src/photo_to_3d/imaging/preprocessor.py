"""Image preprocessing, EXIF orientation correction, and resolution normalization."""

from pathlib import Path
from typing import Optional, Sequence

from PIL import Image, ImageEnhance, ImageOps
from pydantic import BaseModel, Field

from photo_to_3d.models.common import ViewType
from photo_to_3d.models.input import ImageInput


class ImageNormalizationConfig(BaseModel):
    """Configuration for input photo preprocessing."""

    max_dimension: int = Field(default=1024, ge=256, le=4096)
    auto_orient_exif: bool = True
    normalize_contrast: bool = True
    output_format: str = "PNG"


class NormalizedImage(BaseModel):
    """Metadata describing a preprocessed, standardized photograph."""

    source_path: Path
    normalized_path: Path
    original_size: tuple[int, int]
    normalized_size: tuple[int, int]
    view_hint: ViewType = ViewType.UNKNOWN
    color_reference_path: Optional[Path] = None
    contrast_applied: bool = False
    silhouette_path: Optional[Path] = None
    was_resized: bool = False
    was_reoriented: bool = False


class ImagePreprocessor:
    """Preprocesses casual smartphone photos for optimal consumption by Vision AI models."""

    @classmethod
    def load_and_orient(cls, image_path: Path) -> tuple[Image.Image, bool]:
        """Loads an image, corrects EXIF orientation, and standardizes color mode to RGB.

        Returns:
            tuple[Image.Image, bool]: (Oriented PIL Image, was_reoriented flag)
        """
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {image_path}")

        try:
            raw_img = Image.open(image_path)
            raw_img.verify()  # Fast structural sanity check
            # Reopen after verify() because verify() invalidates the file pointer
            img = Image.open(image_path)
        except Exception as exc:
            raise ValueError(f"Corrupted or invalid image file '{image_path}': {str(exc)}")

        orig_size = img.size
        # Apply EXIF rotation transpose if present
        oriented_img = ImageOps.exif_transpose(img)
        was_reoriented = oriented_img is not None and oriented_img.size != orig_size

        active_img = oriented_img if oriented_img is not None else img

        # Normalize palette / RGBA to RGB for consistent contrast handling
        if active_img.mode in ("RGBA", "LA", "P"):
            rgb_canvas = Image.new("RGB", active_img.size, (255, 255, 255))
            if active_img.mode == "P":
                active_img = active_img.convert("RGBA")
            rgb_canvas.paste(active_img, mask=active_img.split()[-1] if "A" in active_img.mode else None)
            return rgb_canvas, was_reoriented
        elif active_img.mode != "RGB":
            return active_img.convert("RGB"), was_reoriented

        return active_img, was_reoriented

    @classmethod
    def resize_max_dimension(
        cls, img: Image.Image, max_dim: int = 1024
    ) -> tuple[Image.Image, bool]:
        """Downscales the image using high-quality Lanczos resampling if max(w, h) > max_dim."""
        w, h = img.size
        if max(w, h) <= max_dim:
            return img, False

        if w >= h:
            new_w = max_dim
            new_h = int(round((h * max_dim) / w))
        else:
            new_h = max_dim
            new_w = int(round((w * max_dim) / h))

        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return resized, True

    @classmethod
    def enhance_contrast(cls, img: Image.Image) -> Image.Image:
        """Applies adaptive autocontrast to emphasize geometry edges without clipping."""
        # 0.5% cutoff on dark/bright outliers prevents blowouts from highlights
        return ImageOps.autocontrast(img, cutoff=0.5)

    @classmethod
    def process_image(
        cls,
        item: ImageInput,
        output_dir: Path,
        index: int,
        config: Optional[ImageNormalizationConfig] = None,
    ) -> NormalizedImage:
        """Executes full normalization pipeline on a single input image."""
        cfg = config or ImageNormalizationConfig()
        output_dir.mkdir(parents=True, exist_ok=True)

        img, was_reoriented = cls.load_and_orient(item.path)
        orig_size = img.size

        if cfg.auto_orient_exif:
            # exif_transpose was already executed in load_and_orient
            pass

        img, was_resized = cls.resize_max_dimension(img, max_dim=cfg.max_dimension)

        # Standardized filename: view_00_front.png or photo_00.png
        view_tag = item.view_hint.value if item.view_hint != ViewType.UNKNOWN else "photo"
        out_name = f"norm_{index:02d}_{view_tag}.{cfg.output_format.lower()}"
        out_path = output_dir / out_name

        color_reference_path: Optional[Path] = None
        if cfg.normalize_contrast:
            color_reference_path = output_dir / f"color_{index:02d}_{view_tag}.{cfg.output_format.lower()}"
            img.save(color_reference_path, format=cfg.output_format)
            img = cls.enhance_contrast(img)

        img.save(out_path, format=cfg.output_format)

        return NormalizedImage(
            source_path=item.path,
            normalized_path=out_path,
            original_size=orig_size,
            normalized_size=img.size,
            view_hint=item.view_hint,
            color_reference_path=color_reference_path,
            contrast_applied=cfg.normalize_contrast,
            was_resized=was_resized,
            was_reoriented=was_reoriented,
        )

    @classmethod
    def process_batch(
        cls,
        items: Sequence[ImageInput],
        output_dir: Path,
        config: Optional[ImageNormalizationConfig] = None,
    ) -> list[NormalizedImage]:
        """Preprocesses an entire collection of input photographs."""
        results: list[NormalizedImage] = []
        for idx, item in enumerate(items):
            norm = cls.process_image(item, output_dir, index=idx, config=config)
            results.append(norm)
        return results

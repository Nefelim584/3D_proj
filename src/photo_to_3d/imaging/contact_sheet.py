"""Composite contact sheet and grid builder for multi-view Vision LLM prompting."""

import math
from pathlib import Path
from typing import Optional, Sequence, Union

from PIL import Image, ImageDraw, ImageFont


class ContactSheetBuilder:
    """Combines multiple angle photographs into a labeled 2x2 or NxM contact sheet grid."""

    @classmethod
    def create_grid(
        cls,
        images: Sequence[Union[Path, Image.Image]],
        output_path: Path,
        labels: Optional[Sequence[str]] = None,
        tile_size: tuple[int, int] = (512, 512),
        columns: int = 2,
    ) -> Path:
        """Assembles a sequence of photos into a single composite contact sheet.

        Args:
            images: List of PIL Images or image file paths.
            output_path: Destination file path for the stitched composite image.
            labels: Optional titles displayed above each photograph tile.
            tile_size: Pixel dimensions (width, height) of each individual tile.
            columns: Number of grid columns (default 2 for standard 2x2 grid).

        Returns:
            Path: Verified path of the generated contact sheet.
        """
        if not images:
            raise ValueError("Cannot create a contact sheet from an empty image list.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        total_items = len(images)
        cols = max(1, min(columns, total_items))
        rows = math.ceil(total_items / cols)

        tile_w, tile_h = tile_size
        banner_h = 36  # Height of the label bar above each image

        canvas_w = cols * tile_w
        canvas_h = rows * tile_h
        sheet = Image.new("RGB", (canvas_w, canvas_h), color=(240, 240, 240))
        draw = ImageDraw.Draw(sheet)

        # Load default bitmap font
        font = ImageFont.load_default()

        for idx, item in enumerate(images):
            # Load PIL Image
            if isinstance(item, (str, Path)):
                img = Image.open(item).convert("RGB")
            else:
                img = item.convert("RGB")

            col = idx % cols
            row = idx // cols

            tile_x = col * tile_w
            tile_y = row * tile_h

            # Draw tile background & subtle border
            draw.rectangle(
                [tile_x, tile_y, tile_x + tile_w - 1, tile_y + tile_h - 1],
                fill=(250, 250, 250),
                outline=(210, 210, 210),
                width=1,
            )

            # Label banner
            label_text = (
                labels[idx]
                if labels and idx < len(labels)
                else f"Angle {idx + 1}"
            )
            # Banner strip
            draw.rectangle(
                [tile_x, tile_y, tile_x + tile_w - 1, tile_y + banner_h],
                fill=(40, 44, 52),
            )
            draw.text(
                (tile_x + 10, tile_y + 10),
                label_text,
                fill=(255, 255, 255),
                font=font,
            )

            # Fit image within the remaining tile area preserving aspect ratio
            avail_w = tile_w - 16
            avail_h = tile_h - banner_h - 16

            img_w, img_h = img.size
            scale = min(avail_w / max(1, img_w), avail_h / max(1, img_h))
            target_w = max(1, int(round(img_w * scale)))
            target_h = max(1, int(round(img_h * scale)))

            resized_img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

            # Center image in available space
            pos_x = tile_x + (tile_w - target_w) // 2
            pos_y = tile_y + banner_h + (avail_h - target_h) // 2 + 8
            sheet.paste(resized_img, (pos_x, pos_y))

        sheet.save(output_path, format="PNG")
        return output_path

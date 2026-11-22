"""Pairing logic matching rendered camera projections with source photographs."""

from pathlib import Path
from typing import Optional, Sequence, Union

from PIL import Image, ImageDraw, ImageFont

from photo_to_3d.agents.critic_protocol import ViewPair
from photo_to_3d.imaging.preprocessor import NormalizedImage
from photo_to_3d.models.common import ViewType
from photo_to_3d.models.input import ImageInput
from photo_to_3d.models.output import RenderArtifact


class ViewPairer:
    """Matches rendered 3D camera angles with original input photos for visual critique."""

    @classmethod
    def create_side_by_side(
        cls,
        source_path: Path,
        render_path: Path,
        output_path: Path,
        view_label: str = "",
        target_height: int = 512,
    ) -> Path:
        """Composes a side-by-side comparison image: [ Source Photo | Rendered View ]."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(source_path) as s_img, Image.open(render_path) as r_img:
            src_rgb = s_img.convert("RGB")
            rnd_rgb = r_img.convert("RGB")

            # Scale both images to equal height while preserving aspect ratios
            s_scale = target_height / max(1, src_rgb.height)
            src_w = max(1, int(round(src_rgb.width * s_scale)))
            scaled_src = src_rgb.resize((src_w, target_height), Image.Resampling.LANCZOS)

            r_scale = target_height / max(1, rnd_rgb.height)
            rnd_w = max(1, int(round(rnd_rgb.width * r_scale)))
            scaled_rnd = rnd_rgb.resize((rnd_w, target_height), Image.Resampling.LANCZOS)

        banner_h = 32
        total_w = src_w + rnd_w + 10  # 10px divider
        total_h = target_height + banner_h

        canvas = Image.new("RGB", (total_w, total_h), color=(245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        # Labels
        draw.text((10, 8), "SOURCE PHOTO", fill=(40, 40, 40), font=font)
        render_text = f"3D RENDER ({view_label.upper()})" if view_label else "3D RENDER"
        draw.text((src_w + 15, 8), render_text, fill=(40, 40, 40), font=font)

        # Paste images
        canvas.paste(scaled_src, (0, banner_h))
        # Divider line
        draw.line([(src_w + 5, 0), (src_w + 5, total_h)], fill=(200, 200, 200), width=2)
        canvas.paste(scaled_rnd, (src_w + 10, banner_h))

        canvas.save(output_path, format="PNG")
        return output_path

    @classmethod
    def pair_views(
        cls,
        source_images: Sequence[Union[ImageInput, NormalizedImage, Path]],
        renders: Sequence[RenderArtifact],
        output_dir: Optional[Path] = None,
        generate_comparison_images: bool = True,
    ) -> list[ViewPair]:
        """Pairs rendered views with source photos using view_hint matching and order fallbacks."""
        if not source_images or not renders:
            return []

        # Convert source_images into uniform representation: (Path, ViewType)
        src_entries: list[tuple[Path, ViewType]] = []
        for s in source_images:
            if isinstance(s, ImageInput):
                src_entries.append((s.path, s.view_hint))
            elif isinstance(s, NormalizedImage):
                src_entries.append((s.normalized_path, s.view_hint))
            elif isinstance(s, Path):
                src_entries.append((s, ViewType.UNKNOWN))

        # Filter out pure turntable animations from static pairing
        static_renders = [
            r for r in renders if not r.is_animation and r.path.is_file()
        ]
        if not static_renders:
            return []

        paired: list[ViewPair] = []
        used_sources: set[int] = set()

        # 1. Direct match on view_hint == render.view_name
        unmatched_renders: list[RenderArtifact] = []
        for r in static_renders:
            matched_idx: Optional[int] = None
            if r.view_name != ViewType.UNKNOWN:
                for idx, (path, hint) in enumerate(src_entries):
                    if idx not in used_sources and hint == r.view_name:
                        matched_idx = idx
                        break

            if matched_idx is not None:
                used_sources.add(matched_idx)
                src_path, _ = src_entries[matched_idx]
                comp_path = None
                if generate_comparison_images and output_dir:
                    comp_file = output_dir / f"compare_{r.view_name.value}.png"
                    comp_path = cls.create_side_by_side(
                        source_path=src_path,
                        render_path=r.path,
                        output_path=comp_file,
                        view_label=r.view_name.value,
                    )
                paired.append(
                    ViewPair(
                        view_name=r.view_name,
                        source_photo_path=src_path,
                        render_image_path=r.path,
                        comparison_image_path=comp_path,
                    )
                )
            else:
                unmatched_renders.append(r)

        # 2. Fallback matching for remaining renders
        for r in unmatched_renders:
            # Pick first unused source or default to primary front image
            candidate_idx: Optional[int] = None
            for idx in range(len(src_entries)):
                if idx not in used_sources:
                    candidate_idx = idx
                    break

            if candidate_idx is None and src_entries:
                candidate_idx = 0  # Re-use primary frontal view

            if candidate_idx is not None:
                used_sources.add(candidate_idx)
                src_path, _ = src_entries[candidate_idx]
                comp_path = None
                if generate_comparison_images and output_dir:
                    comp_file = output_dir / f"compare_{r.view_name.value}_{r.path.stem}.png"
                    comp_path = cls.create_side_by_side(
                        source_path=src_path,
                        render_path=r.path,
                        output_path=comp_file,
                        view_label=r.view_name.value,
                    )
                paired.append(
                    ViewPair(
                        view_name=r.view_name,
                        source_photo_path=src_path,
                        render_image_path=r.path,
                        comparison_image_path=comp_path,
                    )
                )

        return paired

"""Turntable compilation utilities converting rendered image sequences into animated GIF and WebP."""

from collections.abc import Sequence
from pathlib import Path

from PIL import Image


class TurntableCompiler:
    """Compiles a sequence of rendered frame images into animated GIF and WebP formats."""

    @classmethod
    def compile_gif(
        cls,
        frames: Sequence[Path],
        output_path: Path,
        fps: int = 12,
        loop: int = 0,
    ) -> Path:
        """Assembles image files into an animated GIF.

        Args:
            frames: Sequence of image file paths in chronological order.
            output_path: Destination path for the .gif file.
            fps: Playback frames per second (default 12).
            loop: Number of loops (0 = infinite).

        Returns:
            Path: Output GIF file path.
        """
        if not frames:
            raise ValueError("Cannot compile GIF from empty frames list.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        images = [Image.open(p).convert("RGBA") for p in frames]

        # Convert to P mode with palette for optimized GIF size
        first_frame = images[0]
        duration_ms = int(1000 / max(1, fps))

        first_frame.save(
            output_path,
            save_all=True,
            append_images=images[1:],
            optimize=True,
            duration=duration_ms,
            loop=loop,
            format="GIF",
        )
        return output_path

    @classmethod
    def compile_webp(
        cls,
        frames: Sequence[Path],
        output_path: Path,
        fps: int = 12,
        loop: int = 0,
    ) -> Path:
        """Assembles image files into an animated WebP file.

        Args:
            frames: Sequence of image file paths in chronological order.
            output_path: Destination path for the .webp file.
            fps: Playback frames per second (default 12).
            loop: Number of loops (0 = infinite).

        Returns:
            Path: Output WebP file path.
        """
        if not frames:
            raise ValueError("Cannot compile WebP from empty frames list.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        images = [Image.open(p).convert("RGBA") for p in frames]
        duration_ms = int(1000 / max(1, fps))

        images[0].save(
            output_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=loop,
            format="WEBP",
        )
        return output_path

    @classmethod
    def compile_all(
        cls,
        frames: Sequence[Path],
        output_dir: Path,
        base_name: str = "turntable",
        fps: int = 12,
    ) -> tuple[Path, Path]:
        """Convenience helper generating both GIF and WebP animated previews."""
        output_dir.mkdir(parents=True, exist_ok=True)
        gif_path = cls.compile_gif(frames, output_dir / f"{base_name}.gif", fps=fps)
        webp_path = cls.compile_webp(frames, output_dir / f"{base_name}.webp", fps=fps)
        return gif_path, webp_path

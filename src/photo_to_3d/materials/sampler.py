"""Image-derived material estimation for decomposition components."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from PIL import Image

from photo_to_3d.materials.color import ColorConverter
from photo_to_3d.models.decomposition import ColorSpec, ComponentSpec, ObjectDecomposition

CATEGORY_PRIORS: dict[str, tuple[float, float]] = {
    "wood": (0.65, 0.0),
    "furniture": (0.65, 0.0),
    "metal": (0.3, 0.8),
    "plastic": (0.5, 0.0),
    "fabric": (0.9, 0.0),
}


def _pixel_data(image: Image.Image) -> list[tuple[int, int, int]]:
    """Read RGB pixels across Pillow versions without deprecated APIs."""
    get_flattened_data = getattr(image, "get_flattened_data", None)
    if get_flattened_data is not None:
        return list(get_flattened_data())
    return list(image.getdata())


def _category_prior(category: str) -> tuple[float, float]:
    category_lower = category.lower()
    for key, prior in CATEGORY_PRIORS.items():
        if key in category_lower:
            return prior
    return 0.6, 0.0


def _patch_bounds(
    component: ComponentSpec,
    decomposition: ObjectDecomposition,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Project a component's normalized X/Z bounds onto a front-view image."""
    bbox = decomposition.bounding_box
    center_x = 0.5 + component.position[0] / max(bbox.width, 1e-6)
    center_y = 0.5 - (component.position[2] - bbox.height / 2) / max(bbox.height, 1e-6)
    patch_width = max(0.06, component.dimensions[0] / max(bbox.width, 1e-6))
    patch_height = max(0.06, component.dimensions[2] / max(bbox.height, 1e-6))
    x0 = max(0, min(width - 1, round((center_x - patch_width / 2) * width)))
    x1 = max(x0 + 1, min(width, round((center_x + patch_width / 2) * width)))
    y0 = max(0, min(height - 1, round((center_y - patch_height / 2) * height)))
    y1 = max(y0 + 1, min(height, round((center_y + patch_height / 2) * height)))
    return x0, y0, x1, y1


def _dominant_color(pixels: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    quantized = [
        (round(r / 16) * 16, round(g / 16) * 16, round(b / 16) * 16)
        for r, g, b in pixels
    ]
    return Counter(quantized).most_common(1)[0][0]


def _surface_statistics(pixels: list[tuple[int, int, int]]) -> tuple[float, float]:
    if not pixels:
        return 0.6, 0.0
    highlights = 0
    metallic_highlights = 0
    for r, g, b in pixels:
        peak = max(r, g, b) / 255.0
        saturation = (max(r, g, b) - min(r, g, b)) / max(max(r, g, b), 1)
        if peak >= 0.92 and saturation < 0.2:
            highlights += 1
            if saturation >= 0.05:
                metallic_highlights += 1
    highlight_ratio = highlights / len(pixels)
    roughness = max(0.05, min(1.0, 1.0 - highlight_ratio * 12.0))
    metallic = max(0.0, min(1.0, metallic_highlights / max(1, highlights) * 0.8))
    return round(roughness, 3), round(metallic, 3)


class MaterialSampler:
    """Samples original-color image patches and applies measured PBR values."""

    @classmethod
    def sample_component(
        cls,
        component: ComponentSpec,
        decomposition: ObjectDecomposition,
        image_paths: Iterable[Path],
    ) -> ColorSpec:
        pixels: list[tuple[int, int, int]] = []
        for image_path in image_paths:
            with Image.open(image_path).convert("RGB") as image:
                x0, y0, x1, y1 = _patch_bounds(
                    component, decomposition, image.width, image.height
                )
                pixels.extend(_pixel_data(image.crop((x0, y0, x1, y1))))

        if not pixels:
            roughness, metallic = _category_prior(decomposition.category)
            return ColorSpec(roughness=roughness, metallic=metallic)

        dominant = _dominant_color(pixels)
        roughness, metallic = _surface_statistics(pixels)
        return ColorSpec(
            hex_color=ColorConverter.srgb_to_hex(
                tuple(channel / 255.0 for channel in dominant)
            ),
            roughness=roughness,
            metallic=metallic,
        )

    @classmethod
    def apply_to_decomposition(
        cls,
        decomposition: ObjectDecomposition,
        image_paths: Iterable[Path],
    ) -> ObjectDecomposition:
        paths = [path for path in image_paths if path.is_file()]
        if not paths:
            roughness, metallic = _category_prior(decomposition.category)
            for component in decomposition.components:
                component.color = ColorSpec(
                    hex_color=component.color.hex_color,
                    roughness=roughness,
                    metallic=metallic,
                )
            return decomposition
        for component in decomposition.components:
            component.color = cls.sample_component(component, decomposition, paths)
        return decomposition

    @classmethod
    def validate_against_render(
        cls,
        sampled_color: ColorSpec,
        render_path: Path,
    ) -> float:
        """Return mean linear-RGB error between a sampled color and render center."""
        with Image.open(render_path).convert("RGB") as image:
            pixels = _pixel_data(image.crop((0, 0, image.width, image.height)))
        if not pixels:
            return 1.0
        mean = tuple(sum(pixel[index] for pixel in pixels) / len(pixels) / 255.0 for index in range(3))
        target = ColorConverter.hex_to_linear_rgba(sampled_color.hex_color)[:3]
        rendered = tuple(ColorConverter.srgb_channel_to_linear(value) for value in mean)
        return round(sum(abs(target[index] - rendered[index]) for index in range(3)) / 3.0, 6)

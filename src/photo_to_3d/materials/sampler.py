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
    for key, (rough, metal) in CATEGORY_PRIORS.items():
        if key in category_lower:
            return rough, metal
    return 0.6, 0.0


def _patch_bounds(
    component: ComponentSpec,
    decomposition: ObjectDecomposition,
    img_width: int,
    img_height: int,
) -> tuple[int, int, int, int]:
    """Project a component's normalized X/Z bounds onto a front-view image."""
    # Coordinate system: X centered (-width/2 to width/2), Z from 0 to depth
    bbox = decomposition.bounding_box
    if bbox is None:
        return 0, 0, img_width, img_height

    min_x = -bbox.width / 2.0
    max_x = bbox.width / 2.0
    min_z = 0.0
    max_z = bbox.depth

    # Normalize component center to image space
    cx = (component.position[0] - min_x) / max(1e-6, max_x - min_x)
    cz = (component.position[2] - min_z) / max(1e-6, max_z - min_z)

    # Map to image coordinates (Y is inverted in image space)
    img_x = cx * img_width
    img_y = (1.0 - cz) * img_height

    # Estimate patch size from component dimensions
    patch_w = int(max(4, (component.dimensions[0] / max(1e-6, max_x - min_x)) * img_width * 0.5))
    patch_h = int(max(4, (component.dimensions[2] / max(1e-6, max_z - min_z)) * img_height * 0.5))

    x0 = max(0, int(img_x - patch_w // 2))
    y0 = max(0, int(img_y - patch_h // 2))
    x1 = min(img_width, int(img_x + patch_w // 2))
    y1 = min(img_height, int(img_y + patch_h // 2))
    return x0, y0, x1, y1


def _dominant_color(pixels: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    # Use mean color for accuracy on uniform patches
    n = len(pixels)
    r = sum(p[0] for p in pixels) // n
    g = sum(p[1] for p in pixels) // n
    b = sum(p[2] for p in pixels) // n
    return (r, g, b)


def _surface_statistics(pixels: list[tuple[int, int, int]]) -> tuple[float, float]:
    """Estimate roughness and metallic from pixel statistics.
    
    Roughness: inverse of highlight concentration. Sharp highlights -> low roughness.
    Metallic: ratio of colored highlights to total highlights. Metallic surfaces have
    tinted highlights matching the base color; dielectrics have white highlights.
    """
    if not pixels:
        return 0.6, 0.0
    
    # Compute luminance and chromaticity for each pixel
    highlights = 0
    metallic_highlights = 0
    total_saturation = 0.0
    
    for r, g, b in pixels:
        # Normalize to 0-1
        rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
        peak = max(rf, gf, bf)
        trough = min(rf, gf, bf)
        saturation = (peak - trough) / max(peak, 1e-6)
        
        # Highlight detection: bright and relatively desaturated
        if peak >= 0.92 and saturation < 0.3:
            highlights += 1
            # Metallic highlights have non-zero saturation (tinted by base color)
            if saturation >= 0.05:
                metallic_highlights += 1
        
        total_saturation += saturation
    
    highlight_ratio = highlights / len(pixels)
    mean_saturation = total_saturation / len(pixels)
    
    # Roughness: fewer highlights = rougher surface
    # Map highlight_ratio [0, 0.5] to roughness [1.0, 0.05]
    roughness = max(0.05, min(1.0, 1.0 - highlight_ratio * 4.0))
    
    # Metallic: ratio of tinted highlights, weighted by mean saturation
    if highlights > 0:
        metallic_base = metallic_highlights / highlights
    else:
        metallic_base = 0.0
    # Blend with mean saturation as secondary signal
    metallic = max(0.0, min(1.0, metallic_base * 0.7 + mean_saturation * 0.3))
    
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
            return ColorSpec(
                hex_color=component.color.hex_color,
                roughness=roughness,
                metallic=metallic,
            )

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
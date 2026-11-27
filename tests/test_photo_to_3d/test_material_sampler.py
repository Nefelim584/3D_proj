from PIL import Image

from photo_to_3d.materials.sampler import MaterialSampler
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ComponentSpec,
    ObjectDecomposition,
)


def _decomposition() -> ObjectDecomposition:
    return ObjectDecomposition(
        category="furniture/table",
        description="table",
        bounding_box=BoundingBox(width=1, depth=1, height=1),
        components=[
            ComponentSpec(
                name="top",
                dimensions=(0.8, 0.4, 0.2),
                position=(0, 0, 0.5),
            )
        ],
    )


def test_sampler_measures_component_color_from_original_pixels(tmp_path):
    image_path = tmp_path / "source.png"
    image = Image.new("RGB", (100, 100), "#101010")
    for x in range(25, 75):
        for y in range(35, 65):
            image.putpixel((x, y), (190, 80, 30))
    image.save(image_path)

    decomposition = MaterialSampler.apply_to_decomposition(
        _decomposition(), [image_path]
    )

    assert decomposition.components[0].color.hex_color == "#BE501E"
    assert decomposition.components[0].color.roughness > 0.9


def test_sampler_uses_category_prior_without_sources():
    decomposition = MaterialSampler.apply_to_decomposition(_decomposition(), [])
    assert decomposition.components[0].color.roughness == 0.65
    assert decomposition.components[0].color.metallic == 0.0


def test_render_validation_uses_linear_color_space(tmp_path):
    render_path = tmp_path / "render.png"
    Image.new("RGB", (20, 20), "#808080").save(render_path)
    error = MaterialSampler.validate_against_render(
        _decomposition().components[0].color.model_copy(
            update={"hex_color": "#808080"}
        ),
        render_path,
    )
    assert error == 0.0

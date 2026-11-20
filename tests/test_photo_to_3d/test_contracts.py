"""Unit tests for Photo-to-3D Pydantic data schemas and contracts."""

from pathlib import Path
import pytest
from pydantic import ValidationError

from photo_to_3d.models.common import (
    PipelineStatus,
    PrimitiveShape,
    RenderEngine,
    ViewType,
)
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.input import (
    ImageInput,
    PipelineInput,
    RenderSettings,
)
from photo_to_3d.models.output import (
    PipelineOutput,
    RenderArtifact,
)


class TestInputContracts:
    def test_image_input_valid(self):
        img = ImageInput(path=Path("photo.jpg"), view_hint=ViewType.FRONT)
        assert img.path == Path("photo.jpg")
        assert img.view_hint == ViewType.FRONT
        assert img.weight == 1.0

    def test_image_input_invalid_extension(self):
        with pytest.raises(ValidationError) as exc:
            ImageInput(path=Path("photo.txt"))
        assert "Unsupported image extension" in str(exc.value)

    def test_pipeline_input_defaults(self):
        img = ImageInput(path=Path("input.png"))
        pipeline_input = PipelineInput(images=[img])
        assert len(pipeline_input.session_id) == 32  # hex uuid length
        assert pipeline_input.render_settings.engine == RenderEngine.WORKBENCH
        assert pipeline_input.render_settings.resolution == (1024, 1024)

    def test_pipeline_input_empty_images_raises(self):
        with pytest.raises(ValidationError):
            PipelineInput(images=[])


class TestDecompositionContracts:
    def test_color_spec_normalization(self):
        color1 = ColorSpec(hex_color="#ff5733", roughness=0.3, metallic=0.1)
        assert color1.hex_color == "#FF5733"

        color2 = ColorSpec(hex_color="00aa55")
        assert color2.hex_color == "#00AA55"

    def test_color_spec_invalid_hex(self):
        with pytest.raises(ValidationError):
            ColorSpec(hex_color="not_a_color")

        with pytest.raises(ValidationError):
            ColorSpec(hex_color="#12345")  # only 5 digits

    def test_component_spec_valid(self):
        comp = ComponentSpec(
            name="tabletop",
            shape=PrimitiveShape.BOX,
            dimensions=(1.2, 0.8, 0.05),
            position=(0.0, 0.0, 0.75),
            bevel_radius=0.01,
        )
        assert comp.name == "tabletop"
        assert comp.dimensions == (1.2, 0.8, 0.05)
        assert comp.bevel_radius == 0.01

    def test_component_spec_invalid_dimensions(self):
        with pytest.raises(ValidationError):
            ComponentSpec(
                name="bad_leg",
                shape=PrimitiveShape.CYLINDER,
                dimensions=(0.05, 0.05, -0.5),  # negative height
            )

    def test_bounding_box(self):
        bbox = BoundingBox(width=1.0, depth=0.8, height=0.75)
        assert bbox.dimensions == (1.0, 0.8, 0.75)

        with pytest.raises(ValidationError):
            BoundingBox(width=-1.0, depth=0.8, height=0.75)

    def test_object_decomposition_valid(self):
        decomp = ObjectDecomposition(
            category="furniture/table",
            description="Simple wooden coffee table with 4 legs",
            bounding_box=BoundingBox(width=1.2, depth=0.6, height=0.45),
            components=[
                ComponentSpec(
                    name="top",
                    shape=PrimitiveShape.BOX,
                    dimensions=(1.2, 0.6, 0.04),
                    position=(0, 0, 0.43),
                )
            ],
            estimated_symmetry="mirror_x",
        )
        assert decomp.category == "furniture/table"
        assert len(decomp.components) == 1


class TestOutputContracts:
    def test_pipeline_output_status_success(self, tmp_path):
        output = PipelineOutput(
            session_id="test1234",
            status=PipelineStatus.SUCCESS,
            model_path=tmp_path / "model.glb",
            renders=[
                RenderArtifact(
                    view_name=ViewType.FRONT,
                    path=tmp_path / "front.png",
                    width=512,
                    height=512,
                )
            ],
            execution_time_seconds=2.45,
        )
        assert output.is_success is True
        assert len(output.renders) == 1

    def test_pipeline_output_status_failure(self):
        output = PipelineOutput(
            session_id="test1234",
            status=PipelineStatus.FAILED,
            error_message="Blender execution timed out",
        )
        assert output.is_success is False
        assert output.error_message == "Blender execution timed out"

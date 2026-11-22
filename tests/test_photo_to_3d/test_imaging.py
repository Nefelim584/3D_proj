"""Unit tests for image normalization, EXIF rotation handling, and contact sheets."""

from pathlib import Path
import pytest
from PIL import Image, ImageDraw

from photo_to_3d.imaging.contact_sheet import ContactSheetBuilder
from photo_to_3d.imaging.focal_crop import BoundingBox2D, FocalCropper
from photo_to_3d.imaging.preprocessor import (
    ImageNormalizationConfig,
    ImagePreprocessor,
)
from photo_to_3d.models.common import ViewType
from photo_to_3d.models.input import ImageInput


class TestImagePreprocessor:
    def test_resize_max_dimension_downscales(self):
        img = Image.new("RGB", (2400, 1200), color="blue")
        resized, was_resized = ImagePreprocessor.resize_max_dimension(img, max_dim=1024)

        assert was_resized is True
        assert resized.size == (1024, 512)

    def test_resize_max_dimension_leaves_small_intact(self):
        img = Image.new("RGB", (800, 600), color="green")
        resized, was_resized = ImagePreprocessor.resize_max_dimension(img, max_dim=1024)

        assert was_resized is False
        assert resized.size == (800, 600)

    def test_enhance_contrast(self):
        # Image with narrow gray range
        img = Image.new("RGB", (100, 100), color=(120, 120, 120))
        enhanced = ImagePreprocessor.enhance_contrast(img)
        assert enhanced.size == (100, 100)

    def test_load_and_orient_valid(self, tmp_path):
        p = tmp_path / "valid.png"
        Image.new("RGB", (200, 200), color="red").save(p)

        img, was_reoriented = ImagePreprocessor.load_and_orient(p)
        assert img.size == (200, 200)

    def test_load_and_orient_corrupt_file_raises(self, tmp_path):
        fake = tmp_path / "corrupt.jpg"
        fake.write_text("NOT_A_REAL_JPEG_DATA")

        with pytest.raises(ValueError) as exc:
            ImagePreprocessor.load_and_orient(fake)
        assert "Corrupted or invalid image" in str(exc.value)

    def test_process_batch(self, tmp_path):
        in_dir = tmp_path / "inputs"
        out_dir = tmp_path / "normalized"
        in_dir.mkdir()

        inputs = []
        for i, view in enumerate([ViewType.FRONT, ViewType.RIGHT, ViewType.TOP]):
            p = in_dir / f"test_{i}.png"
            Image.new("RGB", (1600, 1200), color="gray").save(p)
            inputs.append(ImageInput(path=p, view_hint=view))

        config = ImageNormalizationConfig(max_dimension=800)
        results = ImagePreprocessor.process_batch(inputs, out_dir, config=config)

        assert len(results) == 3
        for item in results:
            assert item.normalized_path.is_file()
            assert item.color_reference_path is not None
            assert item.color_reference_path.is_file()
            assert item.contrast_applied is True
            assert max(item.normalized_size) == 800
            assert item.was_resized is True


class TestContactSheetBuilder:
    @pytest.fixture
    def four_images(self, tmp_path):
        imgs = []
        for i, color in enumerate(["red", "green", "blue", "yellow"]):
            p = tmp_path / f"angle_{i}.png"
            Image.new("RGB", (300, 200), color=color).save(p)
            imgs.append(p)
        return imgs

    def test_create_grid_2x2(self, four_images, tmp_path):
        out_sheet = tmp_path / "contact_sheet.png"
        res = ContactSheetBuilder.create_grid(
            images=four_images,
            output_path=out_sheet,
            labels=["Front View", "Right View", "Back View", "Top View"],
            tile_size=(400, 400),
            columns=2,
        )

        assert res.is_file()
        with Image.open(res) as img:
            assert img.size == (800, 800)  # 2 columns x 2 rows of 400x400

    def test_create_grid_odd_count(self, four_images, tmp_path):
        # 3 images in 2-column grid -> 2 rows
        out_sheet = tmp_path / "odd_sheet.png"
        res = ContactSheetBuilder.create_grid(
            images=four_images[:3],
            output_path=out_sheet,
            tile_size=(300, 300),
            columns=2,
        )

        assert res.is_file()
        with Image.open(res) as img:
            assert img.size == (600, 600)

    def test_create_grid_empty_raises(self, tmp_path):
        with pytest.raises(ValueError):
            ContactSheetBuilder.create_grid([], tmp_path / "empty.png")


class TestFocalCropper:
    def test_estimate_subject_bounds(self):
        # White background with black rectangle in center
        img = Image.new("RGB", (200, 200), color="white")
        draw = ImageDraw.Draw(img)
        # Draw central box from (50, 50) to (150, 150)
        draw.rectangle([50, 50, 150, 150], fill="black")

        bounds = FocalCropper.estimate_subject_bounds(img, margin_factor=0.0)
        # Should be approximately min_x ~ 0.25, max_x ~ 0.75
        assert pytest.approx(bounds.min_x, abs=0.05) == 0.25
        assert pytest.approx(bounds.max_x, abs=0.05) == 0.75
        assert pytest.approx(bounds.min_y, abs=0.05) == 0.25
        assert pytest.approx(bounds.max_y, abs=0.05) == 0.75

    def test_bounding_box_to_pixel_box(self):
        bbox = BoundingBox2D(min_x=0.1, min_y=0.2, max_x=0.9, max_y=0.8)
        left, top, right, bottom = bbox.to_pixel_box(img_width=1000, img_height=500)

        assert left == 100
        assert top == 100
        assert right == 900
        assert bottom == 400

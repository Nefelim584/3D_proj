import json

from PIL import Image, ImageDraw

from photo_to_3d.fitting import optimize_parameters
from photo_to_3d.imaging.silhouette import SilhouetteMetrics
from photo_to_3d.models.common import ViewType


def _shape(path, box):
    image = Image.new("RGB", (100, 100), "white")
    ImageDraw.Draw(image).rectangle(box, fill="black")
    image.save(path)


def test_segmentation_and_iou_are_deterministic(tmp_path):
    source = tmp_path / "source.png"
    render = tmp_path / "render.png"
    mask = tmp_path / "mask.png"
    _shape(source, (30, 20, 70, 80))
    _shape(render, (30, 20, 70, 80))

    SilhouetteMetrics.segment(source, mask)
    assert SilhouetteMetrics.iou(mask, render) == 1.0
    assert SilhouetteMetrics.estimate_azimuth(ViewType.RIGHT) == 90.0


def test_silhouette_benchmark_fixture_is_present():
    fixture = json.loads(
        (__import__("pathlib").Path(__file__).parents[1] / "fixtures" / "silhouette_benchmark.json").read_text()
    )
    assert fixture["cases"][0]["expected_iou"] == 1.0
    assert fixture["cases"][1]["expected_iou"] == 0.0


def test_bounded_family_optimizer_improves_scalar_objective():
    params, score = optimize_parameters(
        {"width": 0.2},
        {"width": (0.1, 1.0)},
        lambda values: 1.0 - abs(values["width"] - 0.7),
        steps=3,
    )
    assert params["width"] == 0.685
    assert score > 0.98


def test_silhouette_iou_normalizes_off_centre_and_non_square_framing(tmp_path):
    source_mask = tmp_path / "source_mask.png"
    render = tmp_path / "render.png"
    Image.new("L", (200, 120), 0).save(source_mask)
    source = Image.open(source_mask).convert("L")
    ImageDraw.Draw(source).rectangle((20, 30, 80, 90), fill=255)
    source.save(source_mask)
    Image.new("RGB", (320, 180), "white").save(render)
    rendered = Image.open(render).convert("RGB")
    draw = ImageDraw.Draw(rendered)
    draw.rectangle((180, 50, 260, 130), fill="black")
    rendered.save(render)

    assert SilhouetteMetrics.iou(source_mask, render) > 0.99

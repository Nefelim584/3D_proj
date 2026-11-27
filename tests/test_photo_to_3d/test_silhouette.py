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


def test_silhouette_iou_penalizes_rotated_proportions(tmp_path):
    """A 90-degree different subject must not score as a perfect match."""
    source = tmp_path / "tall.png"
    render = tmp_path / "wide.png"
    mask = tmp_path / "mask.png"
    _shape(source, (40, 10, 60, 90))
    _shape(render, (10, 40, 90, 60))

    SilhouetteMetrics.segment(source, mask)
    assert SilhouetteMetrics.iou(mask, render) < 0.25


def test_silhouette_iou_penalizes_wrong_aspect_ratio(tmp_path):
    """A subject twice as squat as the source must score well below a match."""
    source = tmp_path / "slender.png"
    render = tmp_path / "squat.png"
    mask = tmp_path / "mask.png"
    _shape(source, (40, 10, 60, 90))
    _shape(render, (40, 25, 60, 75))

    SilhouetteMetrics.segment(source, mask)
    score = SilhouetteMetrics.iou(mask, render)
    assert 0.5 < score < 0.75


def test_silhouette_iou_preserves_aspect_ratio_during_normalization(tmp_path):
    """Normalization must fit the silhouette inside the canvas, never crop it."""
    source = tmp_path / "source.png"
    render = tmp_path / "render.png"
    mask = tmp_path / "mask.png"
    _shape(source, (40, 10, 60, 90))
    _shape(render, (40, 10, 60, 90))

    SilhouetteMetrics.segment(source, mask)
    # Identical subjects still match perfectly once scaling is corrected.
    assert SilhouetteMetrics.iou(mask, render) == 1.0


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


def test_mask_confidence_and_reliability(tmp_path):
    """Test mask confidence scoring and reliability threshold."""
    # High confidence: subject occupying ~18% of image (formula's sweet spot)
    good_mask = tmp_path / "good_mask.png"
    Image.new("L", (100, 100), 0).save(good_mask)
    img = Image.open(good_mask).convert("L")
    # 42x42 box ≈ 18% of 100x100
    ImageDraw.Draw(img).rectangle((29, 29, 71, 71), fill=255)
    img.save(good_mask)
    
    conf = SilhouetteMetrics.confidence(good_mask)
    assert conf >= SilhouetteMetrics.MIN_MASK_CONFIDENCE, f"Expected high confidence, got {conf}"
    assert SilhouetteMetrics.is_reliable(good_mask) is True
    
    # Low confidence: tiny subject (1% of image)
    tiny_mask = tmp_path / "tiny_mask.png"
    Image.new("L", (100, 100), 0).save(tiny_mask)
    img = Image.open(tiny_mask).convert("L")
    ImageDraw.Draw(img).rectangle((45, 45, 55, 55), fill=255)
    img.save(tiny_mask)
    
    conf = SilhouetteMetrics.confidence(tiny_mask)
    assert conf < SilhouetteMetrics.MIN_MASK_CONFIDENCE
    assert SilhouetteMetrics.is_reliable(tiny_mask) is False


def test_silhouette_iou_invariant_to_framing_changes(tmp_path):
    """IoU should be invariant to pure framing/crop/padding changes."""
    # Create identical subject at different positions/scales in different sized images
    source_mask = tmp_path / "source_mask.png"
    Image.new("L", (200, 200), 0).save(source_mask)
    src = Image.open(source_mask).convert("L")
    ImageDraw.Draw(src).rectangle((50, 50, 150, 150), fill=255)
    src.save(source_mask)
    
    # Render: same subject, different position, larger canvas
    render = tmp_path / "render.png"
    Image.new("RGB", (400, 300), "white").save(render)
    rnd = Image.open(render).convert("RGB")
    ImageDraw.Draw(rnd).rectangle((200, 100, 300, 200), fill="black")
    rnd.save(render)
    
    score = SilhouetteMetrics.iou(source_mask, render)
    assert score > 0.99, f"Expected near-perfect IoU for same shape, got {score}"


def test_silhouette_iou_invariant_to_aspect_ratio_canvas(tmp_path):
    """IoU should be invariant to canvas aspect ratio changes."""
    # Same square subject in tall vs wide canvas
    source_mask = tmp_path / "source_mask.png"
    Image.new("L", (100, 200), 0).save(source_mask)  # Tall canvas
    src = Image.open(source_mask).convert("L")
    ImageDraw.Draw(src).rectangle((20, 70, 80, 130), fill=255)  # 60x60 square
    src.save(source_mask)
    
    # Render: same square subject, wide canvas
    render = tmp_path / "render.png"
    Image.new("RGB", (300, 100), "white").save(render)
    rnd = Image.open(render).convert("RGB")
    ImageDraw.Draw(rnd).rectangle((120, 20, 180, 80), fill="black")  # 60x60 square
    rnd.save(render)
    
    score = SilhouetteMetrics.iou(source_mask, render)
    assert score > 0.99, f"Expected near-perfect IoU for same shape on different aspect canvas, got {score}"

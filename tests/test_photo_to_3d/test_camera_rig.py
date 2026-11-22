"""Unit tests for camera auto-framing, bounding box mathematics, and turntable compilation."""

import math
from pathlib import Path
import pytest
from PIL import Image

from photo_to_3d.blender.camera_rig import BoundingBox3D
from photo_to_3d.blender.turntable import TurntableCompiler
from photo_to_3d.models.common import (
    BackgroundStyle,
    CameraProjection,
    RenderEngine,
    ViewType,
)
from photo_to_3d.models.input import RenderSettings


class TestBoundingBox3DMath:
    def test_center_and_dimensions(self):
        bbox = BoundingBox3D(
            min_x=-1.0, max_x=1.0, min_y=-0.5, max_y=0.5, min_z=0.0, max_z=2.0
        )
        assert bbox.center == (0.0, 0.0, 1.0)
        assert bbox.dimensions == (2.0, 1.0, 2.0)
        assert bbox.max_extent == 2.0

    def test_from_extents(self):
        bbox = BoundingBox3D.from_extents(center=(5.0, 10.0, 1.0), size=(2.0, 4.0, 6.0))
        assert bbox.min_x == 4.0 and bbox.max_x == 6.0
        assert bbox.min_y == 8.0 and bbox.max_y == 12.0
        assert bbox.min_z == -2.0 and bbox.max_z == 4.0
        assert bbox.center == (5.0, 10.0, 1.0)
        assert bbox.dimensions == (2.0, 4.0, 6.0)

    def test_perspective_camera_distance(self):
        bbox = BoundingBox3D(-1.0, 1.0, -1.0, 1.0, 0.0, 2.0)  # max_extent = 2.0
        # distance with 39.6 deg fov and 1.3 margin
        half_fov_rad = math.radians(39.6 / 2.0)
        expected_dist = (2.0 / 2.0) / math.tan(half_fov_rad) * 1.3
        dist = bbox.calculate_camera_distance(fov_degrees=39.6, margin=1.3)
        assert pytest.approx(dist, rel=1e-3) == expected_dist
        assert dist > 2.0

    def test_camera_distance_uses_lens_and_aspect_ratio(self):
        bbox = BoundingBox3D(-1.0, 1.0, -1.0, 1.0, 0.0, 2.0)
        wide = bbox.calculate_camera_distance(focal_length_mm=50.0, aspect_ratio=2.0)
        tall = bbox.calculate_camera_distance(focal_length_mm=50.0, aspect_ratio=0.5)
        assert wide > tall

    def test_ortho_scale(self):
        bbox = BoundingBox3D(-1.0, 1.0, -2.0, 2.0, 0.0, 1.0)  # max_extent = 4.0
        scale = bbox.calculate_ortho_scale(margin=1.5)
        assert scale == 4.0 * 1.5

    def test_canonical_view_positions(self):
        bbox = BoundingBox3D(-1.0, 1.0, -1.0, 1.0, 0.0, 2.0)
        dist = 5.0
        cx, cy, cz = bbox.center

        # Front is along -Y
        front_pos = bbox.get_view_position(ViewType.FRONT, distance=dist)
        assert front_pos == (cx, cy - dist, cz)

        # Back is along +Y
        back_pos = bbox.get_view_position(ViewType.BACK, distance=dist)
        assert back_pos == (cx, cy + dist, cz)

        # Left is along -X
        left_pos = bbox.get_view_position(ViewType.LEFT, distance=dist)
        assert left_pos == (cx - dist, cy, cz)

        # Right is along +X
        right_pos = bbox.get_view_position(ViewType.RIGHT, distance=dist)
        assert right_pos == (cx + dist, cy, cz)

        # Top is along +Z
        top_pos = bbox.get_view_position(ViewType.TOP, distance=dist)
        assert top_pos == (cx, cy, cz + dist)

        # Isometric is elevated and angled
        iso_pos = bbox.get_view_position(ViewType.ISOMETRIC, distance=dist, isometric_elevation_deg=30.0)
        assert iso_pos[2] > cz  # elevated above center
        assert iso_pos[0] > cx  # angled positive X
        assert iso_pos[1] < cy  # angled negative Y

    def test_turntable_orbital_positions(self):
        bbox = BoundingBox3D(-0.5, 0.5, -0.5, 0.5, 0.0, 1.0)
        positions = bbox.get_turntable_positions(num_frames=8, distance=4.0, elevation_deg=15.0)
        assert len(positions) == 8

        # All frames should share the exact same Z elevation
        elevations = {round(p[2], 4) for p in positions}
        assert len(elevations) == 1

        # All frames should have equal distance in XY from center
        cx, cy, _ = bbox.center
        radii = [math.hypot(p[0] - cx, p[1] - cy) for p in positions]
        for r in radii:
            assert pytest.approx(r, rel=1e-3) == radii[0]


class TestTurntableCompiler:
    @pytest.fixture
    def mock_frames(self, tmp_path):
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        frame_paths = []
        colors = ["red", "green", "blue", "yellow"]
        for i, color in enumerate(colors):
            p = frames_dir / f"frame_{i:03d}.png"
            img = Image.new("RGBA", (64, 64), color=color)
            img.save(p)
            frame_paths.append(p)
        return frame_paths

    def test_compile_gif(self, mock_frames, tmp_path):
        gif_out = tmp_path / "output.gif"
        res = TurntableCompiler.compile_gif(mock_frames, gif_out, fps=10)
        assert res.is_file()
        assert res.stat().st_size > 0

        # Verify GIF properties with Pillow
        with Image.open(res) as img:
            assert img.format == "GIF"
            assert img.is_animated
            assert img.n_frames == len(mock_frames)

    def test_compile_webp(self, mock_frames, tmp_path):
        webp_out = tmp_path / "output.webp"
        res = TurntableCompiler.compile_webp(mock_frames, webp_out, fps=10)
        assert res.is_file()
        assert res.stat().st_size > 0

        with Image.open(res) as img:
            assert img.format == "WEBP"
            assert img.is_animated
            assert img.n_frames == len(mock_frames)

    def test_compile_all(self, mock_frames, tmp_path):
        out_dir = tmp_path / "renders"
        gif_path, webp_path = TurntableCompiler.compile_all(mock_frames, out_dir, base_name="spin", fps=12)
        assert gif_path.name == "spin.gif"
        assert webp_path.name == "spin.webp"
        assert gif_path.is_file() and webp_path.is_file()

    def test_compile_empty_raises(self, tmp_path):
        with pytest.raises(ValueError):
            TurntableCompiler.compile_gif([], tmp_path / "bad.gif")


class TestRenderSettingsOptions:
    def test_render_settings_defaults(self):
        settings = RenderSettings()
        assert settings.camera_projection == CameraProjection.PERSPECTIVE
        assert settings.background_style == BackgroundStyle.STUDIO
        assert settings.engine == RenderEngine.WORKBENCH
        assert settings.focal_length_mm == 50.0

    def test_render_settings_custom_options(self):
        settings = RenderSettings(
            camera_projection=CameraProjection.ORTHOGRAPHIC,
            background_style=BackgroundStyle.TRANSPARENT,
            margin_factor=1.5,
        )
        assert settings.camera_projection == CameraProjection.ORTHOGRAPHIC
        assert settings.background_style == BackgroundStyle.TRANSPARENT
        assert settings.margin_factor == 1.5

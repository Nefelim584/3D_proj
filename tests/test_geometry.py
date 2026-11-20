import math

import pytest

from shapeforge import geometry


def test_box_volume_and_bounds():
    mesh = geometry.box(2, 3, 4)
    assert mesh.volume() == pytest.approx(24)
    assert mesh.bounds() == ((-1, -1.5, 0), (1, 1.5, 4))


@pytest.mark.parametrize("top", [1.0, 0.5, 0.0])
def test_frustum_is_closed_and_outward(top):
    mesh = geometry.frustum(1.0, top, 2.0, segments=256)
    expected = math.pi * 2.0 / 3 * (1 + top + top**2)
    assert mesh.volume() == pytest.approx(expected, rel=1e-3)


def test_sphere_volume():
    mesh = geometry.uv_sphere(1.0, segments=128, rings=64)
    assert mesh.volume() == pytest.approx(4 / 3 * math.pi, rel=2e-3)
    assert mesh.bounds()[0][2] == pytest.approx(0)


@pytest.mark.parametrize("reverse", [False, True])
def test_extrude_handles_winding_and_concave(reverse):
    l_shape = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    if reverse:
        l_shape.reverse()
    mesh = geometry.extrude(l_shape, 0.5)
    assert mesh.volume() == pytest.approx(3 * 0.5)

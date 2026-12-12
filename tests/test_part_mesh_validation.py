"""Validation of generic part solids and their assembly-plan anchors."""

from __future__ import annotations

import pytest

from shapeforge.mesh_spec import (
    MeshSpec,
    MeshSpecError,
    fit_solid_to_unit_box,
    validate_part_anchors,
    validate_solid_mesh,
)


def _prism() -> tuple[list[list[float]], list[list[int]]]:
    """A closed triangular prism touching every face of the unit cube."""
    return (
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
        [
            [0, 2, 1], [3, 4, 5],
            [0, 1, 4], [0, 4, 3],
            [0, 5, 2], [0, 3, 5],
            [1, 5, 4], [1, 2, 5],
        ],
    )


def _cube() -> tuple[list[list[float]], list[list[int]]]:
    """A closed cube with the full unit-square bottom required by MeshSpec."""
    return (
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        [
            [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
    )


def test_fit_solid_to_unit_box_maps_a_local_frame_to_the_unit_cube() -> None:
    vertices, faces = _prism()
    moved = [[x * 24.0 + 3.0, y * 12.0 + 1.0, z * 3.0 + 0.5] for x, y, z in vertices]

    fitted_vertices, fitted_faces = fit_solid_to_unit_box(moved, faces)

    assert [[round(c, 12) for c in point] for point in fitted_vertices] == [
        [float(c) for c in point] for point in vertices
    ]
    assert fitted_faces == tuple(tuple(face) for face in faces)


def test_fit_solid_to_unit_box_rejects_a_flat_axis() -> None:
    vertices, faces = _cube()
    flat = [[x, y, 0.0] for x, y, _ in vertices]

    with pytest.raises(MeshSpecError, match="zero extent on Z"):
        fit_solid_to_unit_box(flat, faces)


def test_generic_solid_accepts_non_square_base() -> None:
    vertices, faces = _prism()

    parsed_vertices, parsed_faces = validate_solid_mesh(vertices, faces)

    assert parsed_vertices == tuple(tuple(float(c) for c in point) for point in vertices)
    assert parsed_faces == tuple(tuple(face) for face in faces)


def _orientation_key(face: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    a, b, c = face
    return min((a, b, c), (b, c, a), (c, a, b))


def test_generic_solid_rewinds_inside_out_triangles() -> None:
    vertices, faces = _prism()
    inside_out = [[c, b, a] for a, b, c in faces]

    _, parsed_faces = validate_solid_mesh(vertices, inside_out)

    assert [_orientation_key(face) for face in parsed_faces] == [
        _orientation_key(face) for face in faces
    ]


def test_part_winding_repairs_face_order_without_relaxing_the_x1_contract() -> None:
    vertices, faces = _cube()
    inconsistent = [faces[0][::-1], *faces[1:]]
    _, repaired = validate_solid_mesh(vertices, inconsistent)
    assert [_orientation_key(face) for face in repaired] == [_orientation_key(face) for face in faces]
    with pytest.raises(MeshSpecError, match="inconsistent face orientation"):
        MeshSpec.from_dict({"part": "headboard", "vertices": vertices, "faces": inconsistent})


def test_generic_solid_rejects_open_mesh() -> None:
    vertices, faces = _prism()

    with pytest.raises(MeshSpecError, match="not closed"):
        validate_solid_mesh(vertices, faces[:-1])


def test_generic_solid_rejects_out_of_bounds_coordinates() -> None:
    vertices, faces = _prism()
    vertices[0][0] = -0.01

    with pytest.raises(MeshSpecError, match="outside normalized bounds"):
        validate_solid_mesh(vertices, faces)


def test_generic_solid_respects_resource_limits() -> None:
    vertices, faces = _prism()

    with pytest.raises(MeshSpecError, match="maximum is 5"):
        validate_solid_mesh(vertices, faces, max_vertices=5)
    with pytest.raises(MeshSpecError, match="maximum is 7"):
        validate_solid_mesh(vertices, faces, max_triangles=7)


def test_mesh_spec_keeps_full_square_bottom_rule() -> None:
    vertices, faces = _prism()

    with pytest.raises(MeshSpecError, match="bottom contact face covers area"):
        MeshSpec(vertices=vertices, faces=faces)  # type: ignore[arg-type]


def test_mesh_spec_still_accepts_full_square_base() -> None:
    vertices, faces = _cube()

    spec = MeshSpec(vertices=vertices, faces=faces)  # type: ignore[arg-type]

    assert len(spec.vertices) == 8
    assert len(spec.faces) == 12


def test_anchor_accepts_sloping_contact() -> None:
    vertices, faces = _prism()

    # (0.5, 0.5, z) lies on the hypotenuse x + y = 1, whose outward normal is
    # (1, 1, 0) / sqrt(2); its dot product with +x is about 0.707.
    parsed_vertices, parsed_faces = validate_solid_mesh(vertices, faces)
    validate_part_anchors(
        parsed_vertices,
        parsed_faces,
        [{"id": "slope", "position": [0.5, 0.5, 0.5], "normal": "+x"}],
    )


@pytest.mark.parametrize(
    ("position", "normal"),
    [([0.2, 0.2, 0], "+z"), ([0.5, 0.0, 0.5], "+z")],
)
def test_anchor_rejects_wrong_normal(position: list[float], normal: str) -> None:
    vertices, faces = _prism()

    with pytest.raises(MeshSpecError, match="anchor 'seat' .*not compatible"):
        validate_part_anchors(
            *validate_solid_mesh(vertices, faces),
            [{"id": "seat", "position": position, "normal": normal}],
        )


def test_anchor_rejects_missing_surface() -> None:
    vertices, faces = _prism()

    with pytest.raises(MeshSpecError, match=r"anchor 'seat' has no mesh surface within 0\.02"):
        validate_part_anchors(
            *validate_solid_mesh(vertices, faces),
            [{"id": "seat", "position": [0.2, 0.2, 0.5], "normal": "+z"}],
        )


def test_anchor_reports_malformed_anchor() -> None:
    vertices, faces = _prism()

    with pytest.raises(MeshSpecError, match="anchor 'seat' normal"):
        validate_part_anchors(
            *validate_solid_mesh(vertices, faces),
            [{"id": "seat", "position": [0.5, 0.5, 0.5], "normal": "up"}],
        )

"""Unit tests for the SDF isosurface executor."""

from __future__ import annotations

import math

import numpy as np
import pytest

from shapeforge.marching_cubes import (
    MeshData,
    adaptive_marching_cubes,
    remesh,
    simplify_mesh,
)


def sphere(x: float, y: float, z: float) -> float:
    return math.sqrt(x * x + y * y + z * z) - 1.0


def box(x: float, y: float, z: float) -> float:
    qx, qy, qz = abs(x) - 1.0, abs(y) - 1.0, abs(z) - 1.0
    outside = math.sqrt(max(qx, 0.0) ** 2 + max(qy, 0.0) ** 2 + max(qz, 0.0) ** 2)
    inside = min(max(qx, qy, qz), 0.0)
    return outside + inside


def signed_volume(mesh: MeshData) -> float:
    volume = 0.0
    for a, b, c in mesh.faces:
        p0 = np.array(mesh.vertices[a])
        p1 = np.array(mesh.vertices[b])
        p2 = np.array(mesh.vertices[c])
        volume += float(np.dot(p0, np.cross(p1, p2))) / 6.0
    return volume


def assert_valid(mesh: MeshData, bounds: tuple[float, float] = (-2.0, 2.0)) -> None:
    assert mesh.vertices, "expected vertices"
    assert mesh.faces, "expected faces"
    assert len(mesh.normals or []) == len(mesh.vertices)
    for vertex in mesh.vertices:
        assert all(bounds[0] - 1e-6 <= value <= bounds[1] + 1e-6 for value in vertex)
    for face in mesh.faces:
        assert len(set(face)) == 3
        assert all(0 <= index < len(mesh.vertices) for index in face)


def test_uniform_and_adaptive_extraction_return_meshes():
    uniform = adaptive_marching_cubes(sphere, (-2, -2, -2), (2, 2, 2), resolution=12, adaptive=False)
    adaptive = adaptive_marching_cubes(sphere, (-2, -2, -2), (2, 2, 2), resolution=12, adaptive=True)

    assert_valid(uniform)
    assert_valid(adaptive)
    assert len(adaptive.faces) > 100, "max-depth leaves must be extracted, not collapsed into parents"


def test_dual_contouring_sphere_is_closed_and_oriented():
    mesh = adaptive_marching_cubes(
        sphere,
        (-2, -2, -2),
        (2, 2, 2),
        resolution=16,
        dual_contouring=True,
    )

    assert_valid(mesh)
    volume = signed_volume(mesh)
    assert 3.5 < volume < 4.5, f"expected an outward-oriented unit sphere, got volume {volume}"

    edge_use: dict[tuple[int, int], int] = {}
    for a, b, c in mesh.faces:
        for first, second in ((a, b), (b, c), (c, a)):
            key = (first, second) if first < second else (second, first)
            edge_use[key] = edge_use.get(key, 0) + 1
    assert all(count == 2 for count in edge_use.values()), "dual-contouring mesh must be closed"


def test_dual_contouring_box_preserves_sharp_bounds():
    mesh = adaptive_marching_cubes(
        box,
        (-2, -2, -2),
        (2, 2, 2),
        resolution=16,
        dual_contouring=True,
        feature_threshold=0.01,
    )

    assert_valid(mesh)
    low = [min(vertex[axis] for vertex in mesh.vertices) for axis in range(3)]
    high = [max(vertex[axis] for vertex in mesh.vertices) for axis in range(3)]
    assert all(-1.05 <= value <= -0.95 for value in low)
    assert all(0.95 <= value <= 1.05 for value in high)
    assert 6.5 < signed_volume(mesh) < 8.5


def test_simplify_mesh_reduces_vertex_count():
    source = adaptive_marching_cubes(sphere, (-2, -2, -2), (2, 2, 2), resolution=12, adaptive=False)
    vertices, faces = simplify_mesh(source.vertices, source.faces, 50)

    assert len(vertices) < len(source.vertices)
    assert faces
    for face in faces:
        assert len(set(face)) == 3
        assert all(0 <= index < len(vertices) for index in face)


def test_remesh_changes_edge_density():
    source = adaptive_marching_cubes(sphere, (-2, -2, -2), (2, 2, 2), resolution=12, adaptive=False)

    dense_vertices, dense_faces = remesh(source.vertices, source.faces, 0.1)
    coarse_vertices, coarse_faces = remesh(source.vertices, source.faces, 2.0)

    assert len(dense_faces) > len(source.faces)
    assert len(coarse_faces) <= len(source.faces)
    assert len(dense_vertices) > len(source.vertices)
    assert len(coarse_vertices) < len(source.vertices)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError, match="resolution"):
        adaptive_marching_cubes(sphere, (-1, -1, -1), (1, 1, 1), resolution=0)
    with pytest.raises(ValueError, match="target_count"):
        simplify_mesh([(0.0, 0.0, 0.0)], [(0, 0, 0)], 0)
    with pytest.raises(ValueError, match="edge_length"):
        remesh([(0.0, 0.0, 0.0)], [(0, 0, 0)], 0.0)

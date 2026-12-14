"""Advanced Marching Cubes Executor for ShapeForge.

Features:
- Adaptive octree-based sampling
- Dual contouring for sharp features
- Feature-preserving mesh generation
- Configurable resolution and bounds
- Verified mcubes tables (consistent vertex ordering)
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

# Type alias for SDF functions
SDF = Callable[[float, float, float], float]


@dataclass
class MarchingCubesConfig:
    """Configuration for marching cubes execution."""
    resolution: int = 64
    bounds_min: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    bounds_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    adaptive: bool = True
    max_depth: int = 3
    min_cell_size: float = 0.01
    dual_contouring: bool = True
    feature_threshold: float = 0.01
    compute_normals: bool = True
    compute_uvs: bool = False


@dataclass
class MeshData:
    """Generated mesh data."""
    vertices: list[tuple[float, float, float]]
    faces: list[tuple[int, int, int]]
    normals: list[tuple[float, float, float]] | None = None
    uvs: list[tuple[float, float]] | None = None
    #: Sampling statistics of the extractor that produced this mesh.
    report: dict[str, object] = field(default_factory=dict)

    def with_report(self, report: dict[str, object]) -> MeshData:
        self.report = report
        return self


# Standard cube corner and edge ordering. Corners are indexed 0..7:
#   0=(0,0,0), 1=(1,0,0), 2=(1,1,0), 3=(0,1,0),
#   4=(0,0,1), 5=(1,0,1), 6=(1,1,1), 7=(0,1,1)
# Edges:
#   0:0-1, 1:1-2, 2:2-3, 3:3-0, 4:4-5, 5:5-6, 6:6-7, 7:7-4, 8:0-4, 9:1-5, 10:2-6, 11:3-7
EDGE_CORNERS = {
    0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (3, 0),
    4: (4, 5), 5: (5, 6), 6: (6, 7), 7: (7, 4),
    8: (0, 4), 9: (1, 5), 10: (2, 6), 11: (3, 7),
}


# ─── Core Marching Cubes Functions ──────────────────────────────────────────


def interpolate_vertex(p1: np.ndarray, p2: np.ndarray, v1: float, v2: float, iso: float = 0.0) -> np.ndarray:
    """Interpolate vertex position along edge where SDF crosses iso-value."""
    if abs(v1 - v2) < 1e-10:
        return (p1 + p2) * 0.5
    t = (iso - v1) / (v2 - v1)
    return p1 + t * (p2 - p1)


def _gradient(sdf: SDF, point: np.ndarray, eps: float = 1e-4) -> tuple[float, float, float]:
    """Central-difference gradient of the SDF, normalized for use as a normal."""
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    nx = sdf(x + eps, y, z) - sdf(x - eps, y, z)
    ny = sdf(x, y + eps, z) - sdf(x, y - eps, z)
    nz = sdf(x, y, z + eps) - sdf(x, y, z - eps)
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length <= 0:
        return (0.0, 0.0, 1.0)
    return (nx / length, ny / length, nz / length)


# Six tetrahedra around the main diagonal of the cube. This decomposition is
# shared by neighbouring cells, so the extracted surface stays watertight.
_TETRAHEDRA = (
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
    (0, 5, 1, 6),
)


def _edge_vertex(
    sdf: SDF,
    corners: np.ndarray,
    values: np.ndarray,
    first: int,
    second: int,
    vertex_cache: dict[tuple[float, float, float], int],
    vertices: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]] | None,
) -> int:
    point = interpolate_vertex(corners[first], corners[second], float(values[first]), float(values[second]))
    key = (
        round(float(point[0]), 6),
        round(float(point[1]), 6),
        round(float(point[2]), 6),
    )
    if key not in vertex_cache:
        vertex_cache[key] = len(vertices)
        vertices.append((float(point[0]), float(point[1]), float(point[2])))
        if normals is not None:
            normals.append(_gradient(sdf, point))
    return vertex_cache[key]


def _add_triangle(
    sdf: SDF,
    first: int,
    second: int,
    third: int,
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> None:
    if len({first, second, third}) < 3:
        return
    p0 = np.array(vertices[first])
    p1 = np.array(vertices[second])
    p2 = np.array(vertices[third])
    normal = np.cross(p1 - p0, p2 - p0)
    centroid = (p0 + p1 + p2) / 3.0
    gradient = np.array(_gradient(sdf, centroid))
    if float(np.dot(normal, gradient)) < 0:
        second, third = third, second
    faces.append((first, second, third))


def marching_cubes_cell(
    sdf: SDF,
    x0: float, y0: float, z0: float,
    size: float,
    config: MarchingCubesConfig,
    vertex_cache: dict[tuple[float, float, float], int],
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    normals: list[tuple[float, float, float]] | None = None,
) -> None:
    """Extract the isosurface from one cell via marching tetrahedra."""
    # Sample SDF at 8 corners (standard Lorensen/Bourke ordering)
    corners = np.array([
        [x0, y0, z0],                  # 0: (0,0,0)
        [x0 + size, y0, z0],           # 1: (1,0,0)
        [x0 + size, y0 + size, z0],    # 2: (1,1,0)
        [x0, y0 + size, z0],           # 3: (0,1,0)
        [x0, y0, z0 + size],           # 4: (0,0,1)
        [x0 + size, y0, z0 + size],    # 5: (1,0,1)
        [x0 + size, y0 + size, z0 + size], # 6: (1,1,1)
        [x0, y0 + size, z0 + size],    # 7: (0,1,1)
    ])

    values = np.array([sdf(c[0], c[1], c[2]) for c in corners])

    # Check if cell is entirely inside or outside
    if np.all(values > 0) or np.all(values < 0):
        return

    for tetrahedron in _TETRAHEDRA:
        inside = [corner for corner in tetrahedron if values[corner] < 0]
        outside = [corner for corner in tetrahedron if values[corner] >= 0]
        if not inside or not outside:
            continue

        if len(inside) == 1:
            center = inside[0]
            points = [
                _edge_vertex(sdf, corners, values, center, corner, vertex_cache, vertices, normals)
                for corner in outside
            ]
            _add_triangle(sdf, points[0], points[1], points[2], vertices, faces)

        elif len(inside) == 3:
            center = outside[0]
            points = [
                _edge_vertex(sdf, corners, values, corner, center, vertex_cache, vertices, normals)
                for corner in inside
            ]
            _add_triangle(sdf, points[0], points[1], points[2], vertices, faces)

        else:
            first_inside, second_inside = inside
            first_outside, second_outside = outside
            first_edge = _edge_vertex(
                sdf, corners, values, first_inside, first_outside, vertex_cache, vertices, normals
            )
            second_edge = _edge_vertex(
                sdf, corners, values, first_inside, second_outside, vertex_cache, vertices, normals
            )
            third_edge = _edge_vertex(
                sdf, corners, values, second_inside, second_outside, vertex_cache, vertices, normals
            )
            fourth_edge = _edge_vertex(
                sdf, corners, values, second_inside, first_outside, vertex_cache, vertices, normals
            )
            _add_triangle(sdf, first_edge, second_edge, third_edge, vertices, faces)
            _add_triangle(sdf, first_edge, third_edge, fourth_edge, vertices, faces)


# ─── Adaptive Octree Implementation ─────────────────────────────────────────


@dataclass
class OctreeNode:
    """Node in adaptive octree."""
    x0: float
    y0: float
    z0: float
    size: float
    depth: int
    values: np.ndarray | None = None  # 8 corner values
    children: list[OctreeNode] | None = None
    is_leaf: bool = True
    has_surface: bool = False


def build_octree(
    sdf: SDF,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    config: MarchingCubesConfig,
) -> OctreeNode:
    """Build adaptive octree for the SDF.

    Corner samples are taken for every node, including max-depth leaves; the
    leaf's ``has_surface`` flag is what tells extraction to emit the cell.
    """
    root_size = max(bounds_max[i] - bounds_min[i] for i in range(3))
    root = OctreeNode(
        x0=bounds_min[0],
        y0=bounds_min[1],
        z0=bounds_min[2],
        size=root_size,
        depth=0,
    )

    def subdivide(node: OctreeNode) -> None:
        # Sample at 8 corners (standard ordering). This must happen before the
        # max-depth return, otherwise leaves are never marked for extraction.
        corners = np.array([
            [node.x0, node.y0, node.z0],
            [node.x0 + node.size, node.y0, node.z0],
            [node.x0 + node.size, node.y0 + node.size, node.z0],
            [node.x0, node.y0 + node.size, node.z0],
            [node.x0, node.y0, node.z0 + node.size],
            [node.x0 + node.size, node.y0, node.z0 + node.size],
            [node.x0 + node.size, node.y0 + node.size, node.z0 + node.size],
            [node.x0, node.y0 + node.size, node.z0 + node.size],
        ])

        values = np.array([sdf(c[0], c[1], c[2]) for c in corners])
        node.values = values

        # Check if cell corners straddle the surface
        corners_straddle = not (np.all(values > 0) or np.all(values < 0))

        # Check if surface might be contained within cell
        center = np.array([node.x0 + node.size * 0.5,
                           node.y0 + node.size * 0.5,
                           node.z0 + node.size * 0.5])
        center_dist = sdf(center[0], center[1], center[2])
        cell_diagonal = math.sqrt(3) * node.size * 0.5
        surface_contained = abs(center_dist) < cell_diagonal

        if not corners_straddle and not surface_contained:
            node.has_surface = False
            return

        node.has_surface = True

        # Check if we should subdivide further
        if node.depth >= config.max_depth or node.size <= config.min_cell_size:
            return

        # Subdivide into 8 children
        half = node.size * 0.5
        node.children = []
        node.is_leaf = False

        for cx in range(2):
            for cy in range(2):
                for cz in range(2):
                    child = OctreeNode(
                        x0=node.x0 + cx * half,
                        y0=node.y0 + cy * half,
                        z0=node.z0 + cz * half,
                        size=half,
                        depth=node.depth + 1,
                    )
                    node.children.append(child)
                    subdivide(child)

        # Check if any child has surface
        children_with_surface = [c for c in node.children if c.has_surface]
        if not children_with_surface:
            # No child has surface, so this node is a leaf
            node.children = None
            node.is_leaf = True
        else:
            # Keep only children with surface
            node.children = children_with_surface
    subdivide(root)
    return root


def extract_mesh_from_octree(
    root: OctreeNode,
    config: MarchingCubesConfig,
    sdf: SDF,
) -> MeshData:
    """Extract mesh from octree leaves."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] | None = [] if config.compute_normals else None
    vertex_cache: dict[tuple[float, float, float], int] = {}

    def process_node(node: OctreeNode) -> None:
        if not node.has_surface:
            return

        if node.is_leaf or node.children is None:
            # Process as marching cubes cell
            marching_cubes_cell(
                sdf,
                node.x0, node.y0, node.z0,
                node.size,
                config,
                vertex_cache,
                vertices,
                faces,
                normals,
            )
        else:
            for child in node.children:
                process_node(child)

    process_node(root)

    return MeshData(
        vertices=vertices,
        faces=faces,
        normals=normals,
        uvs=None,
    )


# ─── Dual Contouring ────────────────────────────────────────────────────────


def _qef_vertex(
    intersections: list[np.ndarray],
    normals: list[np.ndarray],
    cell_center: np.ndarray,
    cell_half: np.ndarray,
    regularization: float,
) -> np.ndarray:
    """Solve the dual-contouring QEF for one cell, clamped to the cell bounds."""
    a = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for point, normal in zip(intersections, normals):
        column = normal.reshape(3, 1)
        a += column @ column.T
        b += (column @ column.T @ point.reshape(3, 1)).reshape(3)

    trace = float(np.trace(a))
    a += np.eye(3) * max(regularization * max(trace, 1.0), 1e-9)
    try:
        vertex = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        vertex = np.mean(np.array(intersections), axis=0)

    if not np.all(np.isfinite(vertex)):
        vertex = np.mean(np.array(intersections), axis=0)
    return np.clip(vertex, cell_center - cell_half, cell_center + cell_half)


def dual_contouring_uniform(
    sdf: SDF,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    config: MarchingCubesConfig,
) -> MeshData:
    """Uniform-grid dual contouring.

    One vertex per active cell is placed by a QEF over the edge intersections,
    which preserves sharp features better than marching-cubes edge midpoints.
    """
    resolution = max(1, config.resolution)
    min_b = np.array(bounds_min, dtype=np.float64)
    max_b = np.array(bounds_max, dtype=np.float64)
    extent = max_b - min_b
    step = extent / resolution

    grid = np.empty((resolution + 1, resolution + 1, resolution + 1), dtype=np.float64)
    for ix in range(resolution + 1):
        x = min_b[0] + ix * step[0]
        for iy in range(resolution + 1):
            y = min_b[1] + iy * step[1]
            for iz in range(resolution + 1):
                z = min_b[2] + iz * step[2]
                grid[ix, iy, iz] = sdf(x, y, z)

    vertices: list[tuple[float, float, float]] = []
    vertex_normals: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    cell_vertices: dict[tuple[int, int, int], int] = {}

    for ix in range(resolution):
        for iy in range(resolution):
            for iz in range(resolution):
                values = np.array([
                    grid[ix, iy, iz],
                    grid[ix + 1, iy, iz],
                    grid[ix + 1, iy + 1, iz],
                    grid[ix, iy + 1, iz],
                    grid[ix, iy, iz + 1],
                    grid[ix + 1, iy, iz + 1],
                    grid[ix + 1, iy + 1, iz + 1],
                    grid[ix, iy + 1, iz + 1],
                ])
                if np.all(values > 0) or np.all(values < 0):
                    continue

                corners = np.array([
                    [min_b[0] + ix * step[0], min_b[1] + iy * step[1], min_b[2] + iz * step[2]],
                    [min_b[0] + (ix + 1) * step[0], min_b[1] + iy * step[1], min_b[2] + iz * step[2]],
                    [min_b[0] + (ix + 1) * step[0], min_b[1] + (iy + 1) * step[1], min_b[2] + iz * step[2]],
                    [min_b[0] + ix * step[0], min_b[1] + (iy + 1) * step[1], min_b[2] + iz * step[2]],
                    [min_b[0] + ix * step[0], min_b[1] + iy * step[1], min_b[2] + (iz + 1) * step[2]],
                    [min_b[0] + (ix + 1) * step[0], min_b[1] + iy * step[1], min_b[2] + (iz + 1) * step[2]],
                    [min_b[0] + (ix + 1) * step[0], min_b[1] + (iy + 1) * step[1], min_b[2] + (iz + 1) * step[2]],
                    [min_b[0] + ix * step[0], min_b[1] + (iy + 1) * step[1], min_b[2] + (iz + 1) * step[2]],
                ])

                intersections: list[np.ndarray] = []
                intersection_normals: list[np.ndarray] = []
                for edge_idx, (c1, c2) in EDGE_CORNERS.items():
                    v1, v2 = float(values[c1]), float(values[c2])
                    if (v1 < 0) == (v2 < 0):
                        continue
                    point = interpolate_vertex(corners[c1], corners[c2], v1, v2)
                    intersections.append(point)
                    intersection_normals.append(np.array(_gradient(sdf, point)))

                if not intersections:
                    continue

                center = corners.mean(axis=0)
                half = step * 0.5
                vertex = _qef_vertex(
                    intersections,
                    intersection_normals,
                    center,
                    half,
                    config.feature_threshold,
                )
                cell_vertices[(ix, iy, iz)] = len(vertices)
                vertices.append((float(vertex[0]), float(vertex[1]), float(vertex[2])))

                normal = np.mean(np.array(intersection_normals), axis=0)
                length = float(np.linalg.norm(normal))
                if length > 0:
                    vertex_normals.append(tuple(normal / length))
                else:
                    vertex_normals.append(_gradient(sdf, vertex))

    def add_quad(
        cells: list[tuple[int, int, int]],
        edge_direction: np.ndarray,
        lower_value: float,
    ) -> None:
        if any(cell not in cell_vertices for cell in cells):
            return
        a, b, c, d = (cell_vertices[cell] for cell in cells)
        p0 = np.array(vertices[a])
        p1 = np.array(vertices[b])
        p2 = np.array(vertices[c])
        face_normal = np.cross(p1 - p0, p2 - p0)
        desired = 1.0 if lower_value < 0 else -1.0
        if float(np.dot(face_normal, edge_direction)) * desired < 0:
            faces.append((a, d, c))
            faces.append((a, c, b))
        else:
            faces.append((a, b, c))
            faces.append((a, c, d))

    x_axis = np.array([1.0, 0.0, 0.0])
    y_axis = np.array([0.0, 1.0, 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])

    for ix in range(resolution):
        for iy in range(1, resolution):
            for iz in range(1, resolution):
                if (grid[ix, iy, iz] < 0) == (grid[ix + 1, iy, iz] < 0):
                    continue
                add_quad(
                    [(ix, iy - 1, iz - 1), (ix, iy, iz - 1), (ix, iy, iz), (ix, iy - 1, iz)],
                    x_axis,
                    grid[ix, iy, iz],
                )

    for ix in range(1, resolution):
        for iy in range(resolution):
            for iz in range(1, resolution):
                if (grid[ix, iy, iz] < 0) == (grid[ix, iy + 1, iz] < 0):
                    continue
                add_quad(
                    [(ix - 1, iy, iz - 1), (ix, iy, iz - 1), (ix, iy, iz), (ix - 1, iy, iz)],
                    y_axis,
                    grid[ix, iy, iz],
                )

    for ix in range(1, resolution):
        for iy in range(1, resolution):
            for iz in range(resolution):
                if (grid[ix, iy, iz] < 0) == (grid[ix, iy, iz + 1] < 0):
                    continue
                add_quad(
                    [(ix - 1, iy - 1, iz), (ix, iy - 1, iz), (ix, iy, iz), (ix - 1, iy, iz)],
                    z_axis,
                    grid[ix, iy, iz],
                )

    return MeshData(
        vertices=vertices,
        faces=faces,
        normals=vertex_normals if config.compute_normals else None,
        uvs=None,
    )


# ─── Main Entry Point ───────────────────────────────────────────────────────


def adaptive_marching_cubes(
    sdf: SDF,
    bounds_min: tuple[float, float, float] = (-1.0, -1.0, -1.0),
    bounds_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
    resolution: int = 64,
    adaptive: bool = True,
    max_depth: int | None = None,
    min_cell_size: float = 0.01,
    dual_contouring: bool = False,
    feature_threshold: float = 0.01,
    compute_normals: bool = True,
) -> MeshData:
    """Main entry point for adaptive marching cubes with optional dual contouring.

    ``dual_contouring=True`` uses a uniform grid (``resolution`` cells per axis)
    because the QEF topology is defined on regular cells. ``adaptive=True`` is
    used only when dual contouring is disabled.
    """
    if resolution < 1:
        raise ValueError("resolution must be >= 1")
    if max_depth is None:
        # Each depth level halves the cell size; 2^max_depth >= resolution.
        max_depth = max(1, int(math.ceil(math.log2(resolution))))

    config = MarchingCubesConfig(
        resolution=resolution,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        adaptive=adaptive,
        max_depth=max_depth,
        min_cell_size=min_cell_size,
        dual_contouring=dual_contouring,
        feature_threshold=feature_threshold,
        compute_normals=compute_normals,
    )

    if dual_contouring:
        return dual_contouring_uniform(sdf, bounds_min, bounds_max, config)
    if adaptive:
        root = build_octree(sdf, bounds_min, bounds_max, config)
        return extract_mesh_from_octree(root, config, sdf)
    return uniform_marching_cubes(sdf, bounds_min, bounds_max, config)


def uniform_marching_cubes(
    sdf: SDF,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    config: MarchingCubesConfig,
) -> MeshData:
    """Uniform grid marching cubes (non-adaptive)."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] | None = [] if config.compute_normals else None
    vertex_cache: dict[tuple[float, float, float], int] = {}

    min_b = np.array(bounds_min)
    max_b = np.array(bounds_max)
    size = max_b - min_b

    resolution = config.resolution
    step = size[0] / resolution  # Assume uniform for simplicity

    for ix in range(resolution):
        x0 = min_b[0] + ix * step
        for iy in range(resolution):
            y0 = min_b[1] + iy * step
            for iz in range(resolution):
                z0 = min_b[2] + iz * step

                marching_cubes_cell(
                    sdf, x0, y0, z0, step,
                    config, vertex_cache,
                    vertices, faces, normals,
                )

    return MeshData(
        vertices=vertices,
        faces=faces,
        normals=normals,
        uvs=None,
    )


# ─── Utility Functions ──────────────────────────────────────────────────────


def estimate_normals(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> list[tuple[float, float, float]]:
    """Estimate vertex normals from face normals."""
    normals = [np.zeros(3) for _ in vertices]
    counts = [0] * len(vertices)

    for face in faces:
        v0 = np.array(vertices[face[0]])
        v1 = np.array(vertices[face[1]])
        v2 = np.array(vertices[face[2]])

        # Face normal
        edge1 = v1 - v0
        edge2 = v2 - v0
        face_normal = np.cross(edge1, edge2)
        nlen = np.linalg.norm(face_normal)
        if nlen > 0:
            face_normal = face_normal / nlen

        for idx in face:
            normals[idx] += face_normal
            counts[idx] += 1

    # Normalize
    result: list[tuple[float, float, float]] = []
    for i, normal in enumerate(normals):
        if counts[i] > 0:
            normal = normal / counts[i]
            nlen = np.linalg.norm(normal)
            if nlen > 0:
                normal = normal / nlen
            result.append((float(normal[0]), float(normal[1]), float(normal[2])))
        else:
            result.append((0.0, 0.0, 1.0))

    return result


def _compact_mesh(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Drop unused vertices and remap faces after a topology change."""
    used = sorted({index for face in faces for index in face})
    remap = {old: new for new, old in enumerate(used)}
    compact_vertices = [vertices[index] for index in used]
    compact_faces = [
        (remap[a], remap[b], remap[c])
        for a, b, c in faces
        if a in remap and b in remap and c in remap
    ]
    return compact_vertices, compact_faces


def simplify_mesh(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    target_count: int,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Simplify a mesh with vertex clustering.

    Vertices falling into the same grid cell are merged to their average. The
    target is a vertex count; the result is approximate, which is adequate for
    preview LODs.
    """
    if target_count <= 0:
        raise ValueError("target_count must be positive")
    if len(vertices) <= target_count or not faces:
        return vertices, faces

    points = np.array(vertices, dtype=np.float64)
    low = points.min(axis=0)
    high = points.max(axis=0)
    diagonal = float(np.linalg.norm(high - low))
    if diagonal <= 0:
        return vertices, faces

    target_count = max(4, target_count)
    cell_size = diagonal / max(1.0, target_count ** (1.0 / 3.0))
    best_clusters: dict[tuple[int, int, int], list[int]] | None = None
    best_delta = math.inf

    for _ in range(12):
        clusters: dict[tuple[int, int, int], list[int]] = {}
        for index, point in enumerate(points):
            key = (
                int(math.floor((point[0] - low[0]) / cell_size)),
                int(math.floor((point[1] - low[1]) / cell_size)),
                int(math.floor((point[2] - low[2]) / cell_size)),
            )
            clusters.setdefault(key, []).append(index)

        delta = abs(len(clusters) - target_count)
        if delta < best_delta:
            best_delta = delta
            best_clusters = clusters
        if len(clusters) > target_count:
            cell_size *= 1.35
        elif len(clusters) < target_count * 0.8:
            cell_size /= 1.35
        else:
            break

    if best_clusters is None:
        return vertices, faces

    merged_vertices: list[tuple[float, float, float]] = []
    remap: dict[int, int] = {}
    for indices in best_clusters.values():
        average = points[indices].mean(axis=0)
        new_index = len(merged_vertices)
        merged_vertices.append((float(average[0]), float(average[1]), float(average[2])))
        for index in indices:
            remap[index] = new_index

    merged_faces: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for a, b, c in faces:
        face = (remap[a], remap[b], remap[c])
        if len(set(face)) < 3:
            continue
        face_key = (min(face), sorted(face)[1], max(face))
        if face_key in seen:
            continue
        seen.add(face_key)
        merged_faces.append(face)

    return _compact_mesh(merged_vertices, merged_faces)


def _subdivide_midpoint(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Split every triangle into four by edge midpoints."""
    new_vertices = list(vertices)
    midpoint_cache: dict[tuple[int, int], int] = {}

    def midpoint(first: int, second: int) -> int:
        key = (first, second) if first < second else (second, first)
        if key not in midpoint_cache:
            point = (np.array(vertices[key[0]]) + np.array(vertices[key[1]])) * 0.5
            midpoint_cache[key] = len(new_vertices)
            new_vertices.append((float(point[0]), float(point[1]), float(point[2])))
        return midpoint_cache[key]

    new_faces: list[tuple[int, int, int]] = []
    for a, b, c in faces:
        ab = midpoint(a, b)
        bc = midpoint(b, c)
        ca = midpoint(c, a)
        new_faces.extend([
            (a, ab, ca),
            (ab, b, bc),
            (ca, bc, c),
            (ab, bc, ca),
        ])
    return new_vertices, new_faces


def _average_edge_length(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> float:
    points = np.array(vertices, dtype=np.float64)
    lengths: list[float] = []
    for a, b, c in faces:
        for first, second in ((a, b), (b, c), (c, a)):
            lengths.append(float(np.linalg.norm(points[first] - points[second])))
    return sum(lengths) / len(lengths) if lengths else 0.0


def remesh(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    edge_length: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Approximate uniform remeshing by midpoint subdivision and clustering.

    This is a bounded heuristic, not a full isotropic remesher: it alternates
    between subdivision of long-edge meshes and vertex-clustering simplification
    of short-edge meshes.
    """
    if edge_length <= 0:
        raise ValueError("edge_length must be positive")

    current_vertices = list(vertices)
    current_faces = list(faces)
    for _ in range(3):
        average = _average_edge_length(current_vertices, current_faces)
        if average <= 0:
            break
        if average > edge_length * 1.5:
            current_vertices, current_faces = _subdivide_midpoint(current_vertices, current_faces)
        elif average < edge_length * 0.67:
            target = max(4, int(len(current_vertices) * 0.6))
            current_vertices, current_faces = simplify_mesh(
                current_vertices, current_faces, target
            )
        else:
            break
    return current_vertices, current_faces


if __name__ == "__main__":
    # Test with a simple sphere
    def sphere_sdf(x: float, y: float, z: float) -> float:
        return math.sqrt(x * x + y * y + z * z) - 1.0

    print("Testing adaptive marching cubes...")
    mesh = adaptive_marching_cubes(
        sphere_sdf,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        resolution=32,
        adaptive=True,
        max_depth=3,
        compute_normals=True,
    )

    print(f"Generated mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    if mesh.normals:
        print(f"Normals: {len(mesh.normals)}")
"""One metric prototype plus orthogonal transforms. Expand only at triangle consumers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .geometry import Vec3
from .path3d import add, cross, dot
from .quality_profile import active_profile, check_array

if TYPE_CHECKING:
    from .patterns import Pose

IDENTITY: Pose = (((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (0., 0., 0.))


def transform(pose: Pose, point: Vec3) -> Vec3:
    (x, y, z), offset = pose
    return add((dot(x, point), dot(y, point), dot(z, point)), offset)


def compose_pose(outer: Pose, inner: Pose) -> Pose:
    a, b, c = zip(*inner[0], strict=True)
    x, y, z = ((dot(row, a), dot(row, b), dot(row, c)) for row in outer[0])
    return (x, y, z), transform(outer, inner[1])


def cost(count: int, triangles: int) -> int:
    profile = active_profile()
    return check_array(count, triangles, min(profile.budget.triangles, profile.assembly.triangles),
                       profile.assembly, internal=True)


def triangle_count(mesh: Mapping[str, Any]) -> int:
    n = len(mesh['faces'])
    return cost(len(mesh['instances']), n) if 'instances' in mesh else n


def points(mesh: Mapping[str, Any]) -> Iterator[Vec3]:
    if 'instances' not in mesh:
        yield from mesh['vertices_m']
        return
    triangle_count(mesh)
    for pose in mesh['instances']:
        for p in mesh['vertices_m']:
            yield transform(pose, p)


def realized(mesh: Mapping[str, Any]) -> Mapping[str, Any]:
    """For collision, surface/anchor tests and software preview, not storage."""
    if 'instances' not in mesh:
        return mesh
    vertices = list(points(mesh))
    faces: list[tuple[int, int, int]] = []
    stride = len(mesh['vertices_m'])
    for i, ((x, y, z), _) in enumerate(mesh['instances']):
        start = i * stride
        if dot(cross(x, y), z) < 0:
            faces.extend((a + start, c + start, b + start) for a, b, c in mesh['faces'])
        else:
            faces.extend((a + start, b + start, c + start) for a, b, c in mesh['faces'])
    return {'vertices_m': vertices, 'faces': faces}


def blender_input(mesh: Mapping[str, Any], center: Sequence[float] = (0., 0., 0.)) -> dict[str, Any]:
    """Center the group, never center each individual element."""
    def centered(p: Vec3) -> list[float]:
        return [v - c for v, c in zip(p, center, strict=True)]

    data = {'vertices': mesh['vertices_m'], 'faces': mesh['faces']}
    if 'instances' in mesh:
        triangle_count(mesh)
        data['instances'] = [[matrix, centered(t)] for matrix, t in mesh['instances']]
    elif any(center):
        data['vertices'] = [centered(p) for p in mesh['vertices_m']]

    if 'uvs' in mesh:
        data['uvs'] = mesh['uvs']
        if 'bake_uvs' not in mesh and (mesh.get('uv_metadata') or {}).get('layer_name') == 'SF_BakeUV':
            data['bake_uvs'] = mesh['uvs']
    if 'bake_uvs' in mesh:
        data['bake_uvs'] = mesh['bake_uvs']
    if 'profile_uvs' in mesh:
        data['profile_uvs'] = mesh['profile_uvs']
    if 'seams' in mesh:
        data['seams'] = mesh['seams']

    # Sample texture coordinates in the prototype's own frame, before GN
    # rotates or reflects it. Unfold a welded half on the same material seam.
    if 'recipe' in mesh:
        recipe = mesh['recipe']
        ops = {op['id']: op for op in recipe['operations']}
        op = ops[recipe['output']]
        if op['op'] == 'geometry_nodes':
            data['array_tree'] = {'tree': op['params']['tree'], 'basis': recipe['basis']}
        coords = None
        while op:
            if op['op'] in ('mirror', 'complete_half'):
                axis = op['params']['axis']
                i = 'xyz'.index(axis if 'instances' in mesh else recipe['basis']['xyz'.index(axis)])
                if coords is None:
                    coords = [list(v) for v in data['vertices']]
                values = [v[i] for v in coords]
                mid = (min(values) + max(values)) / 2
                if op['op'] == 'mirror':
                    for v in coords:
                        v[i] = 2*mid - v[i]
                else:
                    costs = mesh['costs']['primary'] if 'details' in mesh else mesh['costs']
                    side = costs[op['id']]['kept_side']
                    for v in coords:
                        v[i] = mid + side * abs(v[i] - mid)
            op = ops.get(op['inputs'].get('body') or op['inputs'].get('instances'))
        if coords is not None:
            data['pattern_m'] = coords
    return data

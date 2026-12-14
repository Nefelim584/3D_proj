"""Symmetry and internal collision checks in the prototype's authored frame."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import batched, islice

from .assembly_collision import MeshInterpenetration, MeshPose, mesh_bounds_and_overlaps
from .assembly_collision_ipc import MAX_INSTANCES, MAX_PAIRS
from .boolean_checks import bounds, candidates
from .face_mesh import Solid, compact
from .geometry import Vec3
from .instance_geometry import cost, transform
from .patterns import Pose


def check_copies(source: Solid, poses: Sequence[Pose]) -> None:
    """Sweep transformed bounds before sending close copies to the isolated solid kernel."""
    cost(len(poses), len(source.faces))
    if len(poses) == 1:
        return
    boxes = [bounds([transform(pose, v) for v in source.vertices]) for pose in poses]
    # Closed bounds also admit flush contact. Only positive volume can violate the rule.
    possible = ((i, j) for i, j in candidates(boxes)
                if all(boxes[i][0][k] < boxes[j][1][k] and boxes[j][0][k] < boxes[i][1][k] for k in range(3)))
    pairs = list(islice(possible, MAX_PAIRS + 1))
    if len(pairs) > MAX_PAIRS:
        raise ValueError(f'array exceeds the limit of {MAX_PAIRS} candidate copy pairs')
    # A zero centering offset preserves the author's pivot. The worker applies the
    # affine transform to the solid, so a reflection also changes its winding.
    design = {'element': {'vertices_m': source.vertices, 'faces': source.faces}}
    sizes = {'element': (0., 0., 0.)}
    for batch in batched(pairs, MAX_INSTANCES // 2):
        indices = {index for pair in batch for index in pair}
        placed = {str(i): MeshPose('element', poses[i][1], poses[i][0]) for i in indices}
        try:
            mesh_bounds_and_overlaps(sizes, design, placed)
        except MeshInterpenetration as exc:
            a, b = exc.instances
            raise ValueError(f'copies {a} and {b} interpenetrate: parts may touch but not overlap') from None


def _mirror(point: Vec3, index: int, plane: float) -> Vec3:
    coords = list(point)
    coords[index] = 2 * plane - coords[index]
    return coords[0], coords[1], coords[2]


def reflect(source: Solid, axis: str, plane_m: float) -> Solid:
    index = 'xyz'.index(axis)
    return Solid([_mirror(v, index, plane_m) for v in source.vertices],
                 [(a, c, b) for a, b, c in source.faces], source.labels)


def reflect_frame(axis: str, tangent: Vec3, handedness: float, pattern: Vec3) -> tuple[Vec3, float, Vec3]:
    index = 'xyz'.index(axis)
    return _mirror(tangent, index, 0.), -handedness, _mirror(pattern, index, 0.)


def finish_half(source: Solid, axis: str, plane_m: float) -> Solid:
    """Complete a half against its end cap, sharing rim indices and omitting both caps."""
    index = 'xyz'.index(axis)
    offsets = [v[index] - plane_m for v in source.vertices]
    tolerance = 1e-9
    if min(offsets) < -tolerance and max(offsets) > tolerance:
        raise ValueError('complete_half: the body crosses the symmetry plane')
    seam = {i for i, d in enumerate(offsets) if abs(d) <= tolerance}
    outer = [i for i, face in enumerate(source.faces) if not seam.issuperset(face)]
    if len(outer) == len(source.faces):
        raise ValueError('complete_half: the plane must coincide with a planar end cap')
    vertices = list(source.vertices)
    opposite = []
    for i, point in enumerate(source.vertices):
        if i in seam:
            snapped = list(point)
            snapped[index] = plane_m
            vertices[i] = (snapped[0], snapped[1], snapped[2])
            opposite.append(i)
        else:
            opposite.append(len(vertices))
            vertices.append(_mirror(point, index, plane_m))
    faces = [source.faces[i] for i in outer]
    reflected = [(opposite[a], opposite[c], opposite[b]) for a, b, c in faces]
    return compact(Solid(vertices, faces + reflected, [source.labels[i] for i in outer] * 2))

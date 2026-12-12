"""Validated mesh payloads for generated parts.

The model returns data, never Blender nodes or Python. A :class:`MeshSpec` is
therefore the trust boundary between a language model and the scene builder:
it accepts only one part (``headboard``), requires vertices to be normalized to
the unit cube used by the replacement part, and checks that the triangle soup
is a closed, oriented, single-component manifold without self-intersections and with a full
1x1 bottom contact face on ``Z = 0``.

This module uses only the standard library so it also runs in Blender's Python.

Coordinates are normalized: X is width, Y is thickness, Z is height. Extents
must touch 0 and 1 on every axis. The full unit-square bottom sits flat on the
frame when mapped into the replacement part.

Generic part meshes use :func:`validate_solid_mesh`, which shares the topology,
orientation and self-intersection checks but accepts any solid touching every
face of the unit cube. An assembly part may be authored in any consistent local
frame: :func:`fit_solid_to_unit_box` maps it into that cube before validation.
:func:`validate_part_anchors` then verifies that the plan's attachment points
lie on an outward-compatible surface of that solid.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

__all__ = [
    "HEADBOARD_PART",
    "MAX_TRIANGLES",
    "MAX_VERTICES",
    "MeshSpec",
    "MeshSpecError",
    "fit_solid_to_unit_box",
    "validate_part_anchors",
    "validate_solid_mesh",
]

HEADBOARD_PART = "headboard"
MAX_VERTICES = 64
MAX_TRIANGLES = 124

# Coordinates are normalized to [0, 1]. A model can round a boundary coordinate
# to 1.0000004; keep that slack for coordinates and extents, but nothing larger.
_COORD_TOL = 1e-6
_EXTENT_TOL = 1e-6
# Bottom vertices are allowed to sit a hair off the floor plane.
_BASE_PLANE_TOL = 1e-6
# The bottom face must cover the unit square. This is looser than the coordinate
# tolerance because two slightly inset corners reduce the area quadratically.
_BASE_AREA_TOL = 1e-5
# Two vertices closer than this are a duplicate point (there is no reason for a
# valid 64-vertex low-poly headboard to contain such a sliver).
_DUPLICATE_DIST2 = (1e-9) ** 2
# Twice the area of a triangle; below this the face is degenerate.
_DEGENERATE_AREA2 = 1e-12
_VOLUME_TOL = 1e-12
# Signed distances are in the unit coordinate system.
_PLANE_SIDE_TOL = 1e-9
_CONTACT_TOL = 1e-8
# A plan anchor must sit on the mesh surface and face the same way as the
# triangle under it. Both checks apply to the same triangle.
_ANCHOR_DISTANCE = 0.02
_ANCHOR_DISTANCE2 = _ANCHOR_DISTANCE**2
_ANCHOR_NORMAL_DOT = 0.25

Vec3 = tuple[float, float, float]
Face = tuple[int, int, int]

_AXIS_NORMALS: dict[str, Vec3] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


class MeshSpecError(ValueError):
    """A mesh payload does not satisfy the part mesh contract."""


@dataclass(frozen=True)
class MeshSpec:
    """A closed, outward-oriented, unit-normalized replacement headboard mesh.

    ``vertices`` and ``faces`` are stored as tuples so a validated spec is
    immutable and can be persisted in a plan and reused by ``rebuild`` without
    asking a model again. Faces are triangles and are re-wound deterministically
    when the input is globally inside-out.
    """

    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]
    part: str = HEADBOARD_PART

    def __post_init__(self) -> None:
        if self.part != HEADBOARD_PART:
            raise MeshSpecError(f"part must be {HEADBOARD_PART!r}, got {self.part!r}")
        vertices = _coerce_vertices(self.vertices)
        faces = _coerce_faces(self.faces)
        faces = _validated_faces(vertices, faces)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)

    @classmethod
    def from_dict(cls, value: object) -> MeshSpec:
        """Validate a JSON-shaped mesh object, or pass through a validated spec.

        The accepted object has exactly the keys ``part``, ``vertices`` and
        ``faces``. The pass-through branch makes ``MeshSpec.from_dict`` safe to
        call from ``Bed`` construction even when the plan already contains a
        normalized instance.
        """
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise MeshSpecError("mesh must be a JSON object")

        expected = {"part", "vertices", "faces"}
        actual = set(value)
        missing = expected - actual
        if missing:
            names = ", ".join(sorted(missing))
            raise MeshSpecError(f"mesh is missing required field(s): {names}")
        unknown = actual - expected
        if unknown:
            names = ", ".join(sorted(repr(key) for key in unknown))
            raise MeshSpecError(f"mesh has unexpected field(s): {names}")

        part = value["part"]
        if part != HEADBOARD_PART:
            raise MeshSpecError(f"part must be {HEADBOARD_PART!r}, got {part!r}")
        return cls(vertices=value["vertices"], faces=value["faces"])  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible object in the model-facing wire format."""
        return {
            "part": self.part,
            "vertices": [[x, y, z] for x, y, z in self.vertices],
            "faces": [[a, b, c] for a, b, c in self.faces],
        }


# --------------------------------------------------------------------------- parsing


def _coerce_vertices(
    value: Any, *, max_vertices: int = MAX_VERTICES, bounded: bool = True,
) -> tuple[Vec3, ...]:
    if _is_text(value) or isinstance(value, Mapping) or not isinstance(value, Sequence):
        raise MeshSpecError("vertices must be a list of [x, y, z] points")
    if not value:
        raise MeshSpecError("mesh has no vertices")
    if len(value) > max_vertices:
        raise MeshSpecError(f"mesh has {len(value)} vertices; maximum is {max_vertices}")

    vertices: list[Vec3] = []
    for index, raw in enumerate(value):
        if _is_text(raw) or isinstance(raw, Mapping) or not isinstance(raw, Sequence):
            raise MeshSpecError(f"vertices[{index}] must be a 3-element [x, y, z] list")
        if len(raw) != 3:
            raise MeshSpecError(f"vertices[{index}] must have exactly 3 coordinates, got {len(raw)}")
        point: list[float] = []
        for axis, component in enumerate(raw):
            if isinstance(component, bool) or not isinstance(component, (int, float)):
                raise MeshSpecError(f"vertices[{index}][{axis}] must be a number")
            if isinstance(component, float) and not math.isfinite(component):
                raise MeshSpecError(f"vertices[{index}][{axis}] must be finite")
            if bounded:
                if not -_COORD_TOL <= component <= 1.0 + _COORD_TOL:
                    raise MeshSpecError(
                        f"vertices[{index}][{axis}] is outside normalized bounds [0, 1]"
                    )
                point.append(
                    0.0 if component <= _COORD_TOL else 1.0 if component >= 1 - _COORD_TOL else float(component)
                )
            else:
                point.append(float(component))
        vertices.append((point[0], point[1], point[2]))
    return tuple(vertices)


def _coerce_faces(value: Any, *, max_triangles: int = MAX_TRIANGLES) -> tuple[Face, ...]:
    if _is_text(value) or isinstance(value, Mapping) or not isinstance(value, Sequence):
        raise MeshSpecError("faces must be a list of [a, b, c] triangles")
    if not value:
        raise MeshSpecError("mesh has no faces")
    if len(value) > max_triangles:
        raise MeshSpecError(f"mesh has {len(value)} triangles; maximum is {max_triangles}")

    faces: list[Face] = []
    for index, raw in enumerate(value):
        if _is_text(raw) or isinstance(raw, Mapping) or not isinstance(raw, Sequence):
            raise MeshSpecError(f"faces[{index}] must be a 3-element triangle")
        if len(raw) != 3:
            raise MeshSpecError(f"faces[{index}] must have exactly 3 indices, got {len(raw)}")
        face: list[int] = []
        for corner, item in enumerate(raw):
            if isinstance(item, bool) or not isinstance(item, int):
                raise MeshSpecError(f"faces[{index}][{corner}] must be an integer vertex index")
            face.append(item)
        faces.append((face[0], face[1], face[2]))
    return tuple(faces)


def _is_text(value: Any) -> bool:
    return isinstance(value, (str, bytes, bytearray))


# --------------------------------------------------------------------------- mesh validation


def validate_solid_mesh(
    vertices: object,
    faces: object,
    *,
    max_vertices: int = MAX_VERTICES,
    max_triangles: int = MAX_TRIANGLES,
) -> tuple[tuple[Vec3, ...], tuple[Face, ...]]:
    """Validate a generic closed part solid in the normalized unit cube.

    Unlike :class:`MeshSpec` this has no headboard-specific bottom footprint:
    the solid may rest on a triangle, a point or any other shape as long as its
    extents reach 0 and 1 on every axis. Faces are returned wound outward.
    """
    if isinstance(max_vertices, bool) or not isinstance(max_vertices, int) or max_vertices < 4:
        raise MeshSpecError("max_vertices must be an integer of at least 4")
    if isinstance(max_triangles, bool) or not isinstance(max_triangles, int) or max_triangles < 4:
        raise MeshSpecError("max_triangles must be an integer of at least 4")

    parsed_vertices = _coerce_vertices(vertices, max_vertices=max_vertices)
    parsed_faces = _coerce_faces(faces, max_triangles=max_triangles)
    return parsed_vertices, _validated_solid(parsed_vertices, parsed_faces, repair_winding=True)


def fit_solid_to_unit_box(
    vertices: Any,
    faces: Any,
    *,
    max_vertices: int = MAX_VERTICES,
    max_triangles: int = MAX_TRIANGLES,
) -> tuple[tuple[Vec3, ...], tuple[Face, ...]]:
    """Map a model-authored solid onto the unit cube used by part scaling.

    A model may describe the part in any consistent local unit and origin; the
    assembly owns the conversion to real meters. Each axis is mapped linearly so
    the solid's own extent becomes exactly 0..1, preserving proportions. A flat
    axis is rejected because the declared part volume cannot be recovered from it.
    Topology is validated afterwards by :func:`validate_solid_mesh`.
    """
    parsed_vertices = _coerce_vertices(vertices, max_vertices=max_vertices, bounded=False)
    parsed_faces = _coerce_faces(faces, max_triangles=max_triangles)

    minimum = [min(point[axis] for point in parsed_vertices) for axis in range(3)]
    maximum = [max(point[axis] for point in parsed_vertices) for axis in range(3)]
    extents = [maximum[axis] - minimum[axis] for axis in range(3)]
    for axis, name in enumerate(("X", "Y", "Z")):
        if extents[axis] <= 0.0:
            raise MeshSpecError(f"mesh has zero extent on {name}, so it has no volume")

    fitted = tuple(
        (
            (point[0] - minimum[0]) / extents[0],
            (point[1] - minimum[1]) / extents[1],
            (point[2] - minimum[2]) / extents[2],
        )
        for point in parsed_vertices
    )
    return fitted, parsed_faces


@lru_cache(maxsize=64)
def _validated_solid(
    vertices: tuple[Vec3, ...], faces: tuple[Face, ...], *, repair_winding: bool = False,
) -> tuple[Face, ...]:
    """Return topology-validated, outward-wound faces.

    Plans are recreated from JSON between stages and again inside Blender, so
    the same immutable geometry may be validated several times in one process.
    ``lru_cache`` stores only successful results (exceptions are never cached)
    and the bound limits the lifetime of previously validated meshes.
    """
    return _validate_solid(vertices, faces, repair_winding=repair_winding)


@lru_cache(maxsize=64)
def _validated_faces(vertices: tuple[Vec3, ...], faces: tuple[Face, ...]) -> tuple[Face, ...]:
    """Return the headboard validation of a solid, including its bottom rule."""
    faces = _validated_solid(vertices, faces)
    _check_bottom_contact(vertices, faces)
    return faces


def _validate_solid(
    vertices: tuple[Vec3, ...], faces: tuple[Face, ...], *, repair_winding: bool,
) -> tuple[Face, ...]:
    vertex_count = len(vertices)
    if vertex_count < 4:
        raise MeshSpecError(f"a closed mesh needs at least 4 vertices, got {vertex_count}")
    if len(faces) < 4:
        raise MeshSpecError(f"a closed mesh needs at least 4 triangles, got {len(faces)}")

    for face_index, face in enumerate(faces):
        for vertex_index in face:
            if vertex_index < 0 or vertex_index >= vertex_count:
                raise MeshSpecError(
                    f"faces[{face_index}] references vertex {vertex_index}, "
                    f"but vertices has only {vertex_count} entries"
                )
        if len(set(face)) != 3:
            raise MeshSpecError(
                f"faces[{face_index}] is degenerate: it repeats a vertex index {list(face)}"
            )

    _check_duplicate_vertices(vertices)
    _check_unused_vertices(vertices, faces)
    _check_faces(vertices, faces)
    _check_extents(vertices)

    faces = _orient_connected_solid(vertices, faces, repair_winding=repair_winding)

    volume = _signed_volume(vertices, faces)
    if abs(volume) <= _VOLUME_TOL:
        raise MeshSpecError("mesh encloses no measurable volume")
    if volume < 0.0:
        faces = tuple((a, c, b) for a, b, c in faces)

    _check_self_intersections(vertices, faces)
    return faces


def _check_duplicate_vertices(vertices: tuple[Vec3, ...]) -> None:
    for index, (x, y, z) in enumerate(vertices):
        for previous in range(index):
            px, py, pz = vertices[previous]
            dx, dy, dz = x - px, y - py, z - pz
            if dx * dx + dy * dy + dz * dz <= _DUPLICATE_DIST2:
                raise MeshSpecError(f"vertices {previous} and {index} are duplicate points")


def _check_unused_vertices(vertices: tuple[Vec3, ...], faces: tuple[Face, ...]) -> None:
    used = {index for face in faces for index in face}
    for index in range(len(vertices)):
        if index not in used:
            raise MeshSpecError(f"vertex {index} is unused")


def _check_faces(vertices: tuple[Vec3, ...], faces: tuple[Face, ...]) -> None:
    seen: dict[Face, int] = {}
    for face_index, (a, b, c) in enumerate(faces):
        area2 = _triangle_area2(vertices[a], vertices[b], vertices[c])
        if area2 <= _DEGENERATE_AREA2:
            raise MeshSpecError(f"faces[{face_index}] is degenerate (zero area)")
        low, middle, high = sorted((a, b, c))
        key: Face = (low, middle, high)
        if key in seen:
            raise MeshSpecError(f"faces[{seen[key]}] and faces[{face_index}] are duplicate triangles")
        seen[key] = face_index


def _check_extents(vertices: tuple[Vec3, ...]) -> None:
    axis_names = ("X", "Y", "Z")
    for axis, name in enumerate(axis_names):
        minimum = min(point[axis] for point in vertices)
        maximum = max(point[axis] for point in vertices)
        if minimum > _EXTENT_TOL:
            raise MeshSpecError(
                f"mesh extents do not reach {name}=0 (minimum is {minimum:.9g})"
            )
        if maximum < 1.0 - _EXTENT_TOL:
            raise MeshSpecError(
                f"mesh extents do not reach {name}=1 (maximum is {maximum:.9g})"
            )


def _orient_connected_solid(
    vertices: tuple[Vec3, ...], faces: tuple[Face, ...], *, repair_winding: bool,
) -> tuple[Face, ...]:
    edge_uses: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face_index, (a, b, c) in enumerate(faces):
        for start, end in ((a, b), (b, c), (c, a)):
            key = (start, end) if start < end else (end, start)
            direction = 1 if start < end else -1
            edge_uses.setdefault(key, []).append((face_index, direction))

    neighbors: list[list[tuple[int, bool]]] = [[] for _ in faces]
    for key, uses in edge_uses.items():
        if len(uses) != 2:
            first, second = key
            if len(uses) == 1:
                raise MeshSpecError(
                    f"mesh is not closed (open boundary): edge ({first}, {second}) "
                    "belongs to only one triangle"
                )
            raise MeshSpecError(
                f"mesh is non-manifold: edge ({first}, {second}) belongs to {len(uses)} triangles"
            )
        (face_a, direction_a), (face_b, direction_b) = uses
        invert = direction_a == direction_b
        if invert and not repair_winding:
            first, second = key
            raise MeshSpecError(
                f"inconsistent face orientation at edge ({first}, {second}) "
                f"between faces {face_a} and {face_b}"
            )
        neighbors[face_a].append((face_b, invert))
        neighbors[face_b].append((face_a, invert))

    flips = _connected_face_flips(neighbors)
    _check_vertex_fans(vertices, faces, edge_uses)
    if any(flips):
        return tuple((a, c, b) if flip else (a, b, c) for (a, b, c), flip in zip(faces, flips, strict=True))
    return faces


def _connected_face_flips(neighbors: list[list[tuple[int, bool]]]) -> list[int]:
    # Each edge fixes the parity between its two incident face orientations.
    flips = [-1] * len(neighbors)
    components = 0
    for start in range(len(neighbors)):
        if flips[start] != -1:
            continue
        components += 1
        flips[start] = 0
        stack = [start]
        while stack:
            face = stack.pop()
            for other, invert in neighbors[face]:
                required = flips[face] ^ invert
                if flips[other] == -1:
                    flips[other] = required
                    stack.append(other)
                elif flips[other] != required:
                    raise MeshSpecError("mesh faces cannot be consistently oriented")
    if components != 1:
        raise MeshSpecError(f"mesh has {components} disconnected components; expected one")
    return flips


def _check_vertex_fans(
    vertices: tuple[Vec3, ...],
    faces: tuple[Face, ...],
    edge_uses: dict[tuple[int, int], list[tuple[int, int]]],
) -> None:
    incident: list[list[int]] = [[] for _ in vertices]
    for face_index, face in enumerate(faces):
        for vertex_index in face:
            incident[vertex_index].append(face_index)

    for vertex_index, face_indices in enumerate(incident):
        adjacency: dict[int, set[int]] = {face_index: set() for face_index in face_indices}
        for face_index in face_indices:
            a, b, c = faces[face_index]
            for start, end in ((a, b), (b, c), (c, a)):
                if vertex_index not in (start, end):
                    continue
                key = (start, end) if start < end else (end, start)
                (face_a, _), (face_b, _) = edge_uses[key]
                other = face_b if face_a == face_index else face_a
                adjacency[face_index].add(other)

        start = face_indices[0]
        seen = {start}
        stack = [start]
        while stack:
            for neighbor in adjacency[stack.pop()]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if len(seen) != len(face_indices):
            raise MeshSpecError(
                f"mesh is non-manifold at vertex {vertex_index}: "
                "its incident triangles form separate fans"
            )


def _signed_volume(vertices: tuple[Vec3, ...], faces: tuple[Face, ...]) -> float:
    terms = []
    for a, b, c in faces:
        ax, ay, az = vertices[a]
        bx, by, bz = vertices[b]
        cx, cy, cz = vertices[c]
        terms.append(
            ax * (by * cz - bz * cy)
            - ay * (bx * cz - bz * cx)
            + az * (bx * cy - by * cx)
        )
    return math.fsum(terms) / 6.0


def _check_bottom_contact(vertices: tuple[Vec3, ...], faces: tuple[Face, ...]) -> None:
    """Require the footprint to be the complete unit square on ``Z = 0``.

    Every triangle that lies in the floor plane contributes its signed projected
    area. Because all vertices are bounded by the unit square, a downward-facing
    total of exactly one can only be covered by the full square: any gap reduces
    the area and any overlap would produce more than one.
    """
    total2 = 0.0
    bottom_faces = 0
    for a, b, c in faces:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        if max(abs(pa[2]), abs(pb[2]), abs(pc[2])) > _BASE_PLANE_TOL:
            continue
        bottom_faces += 1
        total2 += (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])

    if bottom_faces == 0:
        raise MeshSpecError("mesh has no bottom contact face on Z=0")

    area = abs(total2) / 2.0
    if abs(area - 1.0) > _BASE_AREA_TOL:
        raise MeshSpecError(
            f"bottom contact face covers area {area:.9g}; expected the full 1x1 unit square"
        )
    if total2 >= 0.0:
        raise MeshSpecError("bottom contact face is not oriented outward (-Z)")


# --------------------------------------------------------------------------- anchors


def validate_part_anchors(
    vertices: tuple[Vec3, ...],
    faces: tuple[Face, ...],
    anchors: Sequence[Mapping[str, Any]],
) -> None:
    """Require every plan anchor to sit on an outward-compatible surface.

    ``vertices`` and ``faces`` must be the output of :func:`validate_solid_mesh`
    (or an equivalent outward-wound solid). Each anchor has an ``id``, a
    normalized ``position`` and a signed-axis ``normal`` from the assembly
    plan. An anchor is valid when the closest point on some triangle is at most
    ``0.02`` away and that same triangle's outward normal has a dot product of
    at least ``0.25`` with the requested axis.
    """
    triangles = [(vertices[a], vertices[b], vertices[c]) for a, b, c in faces]
    normals = [_unit(_cross(_sub(b, a), _sub(c, a))) for a, b, c in triangles]

    for index, anchor in enumerate(anchors):
        label, position, normal_name, requested = _anchor_contract(anchor, index)
        nearest2 = math.inf
        near_dot = -math.inf
        near_normal: Vec3 | None = None
        compatible = False
        for triangle, normal in zip(triangles, normals):
            closest = _closest_point_on_triangle(position, *triangle)
            distance2 = _distance2(position, closest)
            if distance2 < nearest2:
                nearest2 = distance2
            if distance2 > _ANCHOR_DISTANCE2:
                continue
            dot = _dot(normal, requested)
            if dot > near_dot:
                near_dot = dot
                near_normal = normal
            if dot >= _ANCHOR_NORMAL_DOT:
                compatible = True
                break
        if compatible:
            continue
        if nearest2 > _ANCHOR_DISTANCE2:
            raise MeshSpecError(
                f"anchor {label!r} has no mesh surface within {_ANCHOR_DISTANCE:g} "
                f"of {_format_point(position)}"
            )
        assert near_normal is not None
        raise MeshSpecError(
            f"anchor {label!r} lies on a surface whose outward normal "
            f"{_format_point(near_normal)} is not compatible with {normal_name!r} "
            f"(dot {near_dot:.3g} < {_ANCHOR_NORMAL_DOT:g})"
        )


def _anchor_contract(anchor: object, index: int) -> tuple[str, Vec3, str, Vec3]:
    raw_id = _anchor_value(anchor, "id")
    label = raw_id if isinstance(raw_id, str) and raw_id else f"#{index}"
    raw_position = _anchor_value(anchor, "position")
    if (
        _is_text(raw_position)
        or isinstance(raw_position, Mapping)
        or not isinstance(raw_position, Sequence)
    ):
        raise MeshSpecError(f"anchor {label!r} position must be an [x, y, z] point")
    if len(raw_position) != 3:
        raise MeshSpecError(
            f"anchor {label!r} position must have exactly 3 coordinates, got {len(raw_position)}"
        )
    point: list[float] = []
    for axis, component in enumerate(raw_position):
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise MeshSpecError(f"anchor {label!r} position[{axis}] must be a number")
        number = float(component)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise MeshSpecError(
                f"anchor {label!r} position[{axis}] is outside normalized bounds [0, 1]"
            )
        point.append(number)
    raw_normal = _anchor_value(anchor, "normal")
    if not isinstance(raw_normal, str) or raw_normal not in _AXIS_NORMALS:
        raise MeshSpecError(
            f"anchor {label!r} normal must be one of +x, -x, +y, -y, +z, -z"
        )
    return label, (point[0], point[1], point[2]), raw_normal, _AXIS_NORMALS[raw_normal]


def _anchor_value(anchor: object, key: str) -> object:
    if isinstance(anchor, Mapping):
        return anchor.get(key)
    return getattr(anchor, key, None)


def _format_point(point: Vec3) -> str:
    return f"({point[0]:.6g}, {point[1]:.6g}, {point[2]:.6g})"


def _closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    """Return the closest point on triangle ``abc`` (Ericson's region test)."""
    ab = _sub(b, a)
    ac = _sub(c, a)
    ap = _sub(point, a)
    d1 = _dot(ab, ap)
    d2 = _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a

    bp = _sub(point, b)
    d3 = _dot(ab, bp)
    d4 = _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return _add(a, _scale(ab, d1 / (d1 - d3)))

    cp = _sub(point, c)
    d5 = _dot(ab, cp)
    d6 = _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return _add(a, _scale(ac, d2 / (d2 - d6)))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return _add(b, _scale(_sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))))

    denominator = 1.0 / (va + vb + vc)
    v = vb * denominator
    w = vc * denominator
    return _add(a, _add(_scale(ab, v), _scale(ac, w)))


# --------------------------------------------------------------------------- self-intersection


def _check_self_intersections(vertices: tuple[Vec3, ...], faces: tuple[Face, ...]) -> None:
    triangles = [(vertices[a], vertices[b], vertices[c]) for a, b, c in faces]
    boxes = [(tuple(min(axis) for axis in zip(*tri)), tuple(max(axis) for axis in zip(*tri))) for tri in triangles]
    # Clip A to the three side planes of B's infinite triangular prism, then
    # intersect that convex polygon with B's own plane. This also handles two
    # coplanar triangles and contacts at a single edge or vertex.
    for i, triangle in enumerate(triangles):
        a, b, c = triangle
        normal = _unit(_cross(_sub(b, a), _sub(c, a)))
        side_planes = [(p, _unit(_cross(normal, _sub(q, p)))) for p, q in ((a, b), (b, c), (c, a))]
        low, high = boxes[i]
        for j in range(i):
            other_low, other_high = boxes[j]
            if any(high[k] < other_low[k] - _PLANE_SIDE_TOL or other_high[k] < low[k] - _PLANE_SIDE_TOL
                   for k in range(3)):
                continue
            other = triangles[j]
            distances = [_plane_distance(p, a, normal) for p in other]
            if min(distances) > 0 or max(distances) < 0:
                continue
            polygon = list(other)
            for origin, inward in side_planes:
                polygon = _clip_polygon(polygon, origin, inward)
                if not polygon:
                    break
            if not polygon:
                continue
            shared = tuple(vertices[k] for k in faces[i] if k in faces[j])
            if any(not _on_shared_simplex(point, shared) for point in _plane_intersections(polygon, a, normal)):
                raise MeshSpecError(f"mesh has a self-intersection between faces {j} and {i}")


def _plane_distance(point: Vec3, origin: Vec3, normal: Vec3) -> float:
    distance = _dot(_sub(point, origin), normal)
    return 0.0 if abs(distance) <= _PLANE_SIDE_TOL else distance


def _polygon_edges(
    polygon: list[Vec3], origin: Vec3, normal: Vec3,
) -> Iterator[tuple[Vec3, Vec3, float, float]]:
    previous = polygon[-1]
    before = _plane_distance(previous, origin, normal)
    for current in polygon:
        after = _plane_distance(current, origin, normal)
        yield previous, current, before, after
        previous, before = current, after


def _clip_polygon(polygon: list[Vec3], origin: Vec3, inward: Vec3) -> list[Vec3]:
    clipped = []
    for start, end, before, after in _polygon_edges(polygon, origin, inward):
        if before * after < 0:
            clipped.append(_lerp(start, end, before / (before - after)))
        if after >= 0:
            clipped.append(end)
    return clipped


def _plane_intersections(polygon: list[Vec3], origin: Vec3, normal: Vec3) -> Iterator[Vec3]:
    for start, end, before, after in _polygon_edges(polygon, origin, normal):
        if before * after < 0:
            yield _lerp(start, end, before / (before - after))
        elif after == 0:
            yield end


def _on_shared_simplex(point: Vec3, shared: tuple[Vec3, ...]) -> bool:
    if not shared:
        return False
    closest = shared[0]
    if len(shared) == 2:
        direction = _sub(shared[1], closest)
        t = _dot(_sub(point, closest), direction) / _dot(direction, direction)
        closest = _lerp(closest, shared[1], min(1.0, max(0.0, t)))
    return _distance2(point, closest) <= _CONTACT_TOL**2


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(vector: Vec3, factor: float) -> Vec3:
    return (vector[0] * factor, vector[1] * factor, vector[2] * factor)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _distance2(a: Vec3, b: Vec3) -> float:
    delta = _sub(a, b)
    return _dot(delta, delta)


def _lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))


def _unit(vector: Vec3) -> Vec3:
    scale = 1.0 / math.sqrt(_dot(vector, vector))
    return (vector[0] * scale, vector[1] * scale, vector[2] * scale)


def _triangle_area2(a: Vec3, b: Vec3, c: Vec3) -> float:
    normal = _cross(_sub(b, a), _sub(c, a))
    return math.sqrt(_dot(normal, normal))

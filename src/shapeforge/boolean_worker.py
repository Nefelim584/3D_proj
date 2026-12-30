"""CSG branch of the isolated collision worker. No scene objects cross this boundary."""

from __future__ import annotations

import math
from typing import Any

from .assembly_collision_ipc import _design, dumps_bounded
from .boolean_ipc import RESULT_BYTES, Request, checked_volume


def _evaluate(request: Request) -> dict[str, Any]:
    import manifold3d

    # Validate *all* operands before constructing even the first native solid.
    inputs = [request.body, *request.tools]
    for item in inputs:
        checked_volume(*item.unpack())
    solids = []
    offset = 0
    for i, item in enumerate(inputs):
        data = _design({"part": str(i), "vertices": item.vertices, "faces": item.faces}, f"operand {i}")
        solid = data.native_solid(first_face=offset)
        if solid.is_empty() or not solid.volume() > 0:
            raise ValueError(f"operand {i} has no volume")
        solids.append(solid)
        offset += len(item.faces)

    result = solids[0]
    overlaps = []
    contact = "overlap"
    for i, tool in enumerate(solids[1:]):
        if request.op == "difference":
            common, output = result.split(tool)
        else:
            common = result ^ tool
            output = common if request.op == "intersection" else result + tool
        overlap = max(float(common.volume()), 0.)
        if not math.isfinite(overlap):
            raise ValueError("invalid overlap volume")
        if overlap <= 1e-9 * min(result.volume(), tool.volume()):
            # Zero-volume intersection alone cannot distinguish a gap, a
            # point/edge contact and a common face which welds two solids.
            if result.min_gap(tool, 1e-7) > 1e-10:
                contact = "separate"
            else:
                joined = output if request.op == "union" else result + tool
                contact = "coplanar" if len(joined.decompose()) == 1 else "touch"
            if request.op == "difference":
                raise ValueError(f"tool[{i}]: {contact}, no volume removed")
            if request.op == "intersection":
                output = manifold3d.Manifold()
        overlaps.append(overlap)
        result = output
        if result.num_vert() > request.max_vertices or result.num_tri() > request.max_triangles:
            raise ValueError("boolean output exceeds mesh budget")

    pieces = sorted(result.decompose(), key=lambda piece: piece.volume(), reverse=True)
    volumes = [float(piece.volume()) for piece in pieces]
    if len(pieces) > 1:
        if request.components != "largest":
            raise ValueError(f"boolean produced {len(pieces)} components; unexpected fragments")
        if math.isclose(volumes[0], volumes[1], rel_tol=1e-9):
            raise ValueError("largest component is ambiguous")
        result = pieces[0]
    mesh = None
    origins = []
    if pieces:
        native = result.to_mesh64()
        mesh = {"vertices": native.vert_properties[:, :3].tolist(), "faces": native.tri_verts.tolist()}
        origins = native.face_id.tolist()
    return {"mesh": mesh, "origins": origins, "volumes": volumes, "overlap_m3": overlaps, "contact": contact}


def respond(payload: dict[str, object], limits: dict[str, bool]) -> bytes:
    import manifold3d

    try:
        result = _evaluate(Request.model_validate(payload))
        return dumps_bounded({"version": 1, "limits": limits, **result}, limit=RESULT_BYTES)
    except (ValueError, manifold3d.ManifoldError, OverflowError) as exc:
        return dumps_bounded({"version": 1, "error": " ".join(str(exc).split())[:400]}, limit=RESULT_BYTES)

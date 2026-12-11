"""LLM decomposition and isolated modeling briefs for the assembly DAG."""

from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .assembly import AssemblyDraft
from .generative import GenerativeError, _extract_json
from .llm_clients import LLMClient
from .mesh_spec import validate_part_anchors, validate_solid_mesh
from .part_operations import MAX_TRIANGLES as MAX_PROCEDURAL_TRIANGLES
from .part_operations import MAX_VERTICES as MAX_PROCEDURAL_VERTICES
from .part_operations import build_part_operations
from .tracing import trace_completion

_PLANNER = """Decompose the requested physical object into independently modelable parts.
Return only compact JSON with keys name, size_m, root, parts, instances, joints. No Markdown or pretty-printing.
Use the user's dimensions in meters; estimate only missing dimensions. size_m is [width, depth, height].
parts lists unique designs (1–12), each with id, purpose, size_m, up and front. No meshes, code, shader or catalog IDs.
In purpose, describe the part's function, shape and requested appearance in a sentence of up to 200 characters.
Reuse designs for identical pieces.
up and front are orthogonal signed axes: +x, -x, +y, -y, +z or -z. Use up +z and front -y when suitable.
A joint endpoint's position is normalized within its design's local bounding box, from [0,0,0] to [1,1,1].
normal is the outward signed axis at that point. Do not list or name any anchors separately.
Every physical piece is an instance {"id":"piece_id","part":"design_id"}. Pick one instance ID as root,
the reference part from which you can assemble all the other pieces.
A joint is {"a":{"instance":"piece_id","position":[0.5,0.5,1],"normal":"+z"},
"b":{"instance":"other_piece_id","position":[0.5,0.5,0],"normal":"-z"}}.
Either endpoint may come first. Describe the physical contacts, not an assembly order.
Every instance must be connected to the root through joints; use empty joints only for a one-instance object.
All fields are required even for one piece. Example of the format (do not copy the shape or sizes):
{"name":"block","size_m":[0.2,0.3,0.4],"root":"body",
"parts":[{"id":"block","purpose":"one solid rectangular block","size_m":[0.2,0.3,0.4],"up":"+z","front":"-y"}],
"instances":[{"id":"body","part":"block"}],"joints":[]}
Use lowercase ASCII IDs with digits, underscores or hyphens, starting with a letter. Do not copy generic object parts;
decompose the object described by the user. If impossible, return {"refusal":"reason"}."""

_PART = """Write a modeling brief for just the one supplied part design of the object.
Use the physical size, purpose, and interfaces as fixed requirements. Do not design any other part or change the joints.
Return only {"part":"supplied part ID","construction":"concrete shape and fabrication description",
"features":["key geometric feature"],"anchors":{"supplied anchor ID":"how this part exposes this attachment"}}.
Describe the shape in a few short sentences, not how the entire object is assembled. Copy every supplied anchor ID
as a key with a note, or return {} for no anchors. Do not return meshes, procedural code, materials or transformations.
If impossible, return {"refusal":"reason"}."""

_GEOMETRY = """Generate geometry for only the given part. The assembly and neighboring designs are read-only.
Choose mesh for independent facets or procedural for an outline or a profile of revolution. Return compact JSON.
Mesh: {"part":"given ID","method":"mesh","vertices":[[x,y,z]],"faces":[[a,b,c]]}.
Provide a closed single solid with consistent triangle winding, at most 64 vertices and 124 triangles.
Procedural: {"part":"given ID","method":"procedural","operations":[...]}.
Start with one of:
- {"op":"extrude","axis":"x|y|z","outline":[[u,v],...]} for a simple implicitly closed outline.
  For axis z the outline coordinates are X,Y; for x they are Y,Z; for y they are Z,X. Depth is the full unit axis.
- {"op":"revolve","axis":"x|y|z","profile":[[radius,height],...],"segments":8|12|16}.
  Use ratios: the largest radius and final height are fitted to the planned envelope. Start height at 0.
  Example of a capped taper: {"op":"revolve","axis":"z","profile":[[2,0],[1,1]],"segments":12}.
You may follow extrusion with {"op":"bevel","amount":0.02} to chamfer the cap perimeter of a convex extrusion.
You may finish with {"op":"mirror","axis":"x|y|z"} to reflect about the center of the part.
Use normalized coordinates inside [0,1]^3 with both extents 0 and 1 on every axis. These are then
scaled to the fixed size_m. Keep every anchor on a surface facing its signed normal, at its supplied position.
Do not add surfaces for other parts, materials, transforms, filenames or code.
If constraints cannot be met, return {"refusal":"specific reason"}."""


class _AssemblyRefusal(GenerativeError):
    """The model explicitly refused the requested design."""


_Text = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=400)]


class _PartDesign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part: _Text
    construction: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=1200)]
    features: list[_Text] = Field(max_length=8)
    anchors: dict[str, _Text] = Field(max_length=16)


async def _ask(
    client: LLMClient | None, name: str, prompt: str, request: dict[str, Any], max_bytes: int,
    *, correction: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if client is None:
        raise GenerativeError("assembly requires an LLM provider")
    response = await trace_completion(client, name, [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
        *(correction or ()),
    ])
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    if isinstance(choice, dict) and choice.get("finish_reason") == "length":
        raise GenerativeError(f"{name} reached the model's output token limit")
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise GenerativeError(f"{name} returned no JSON text")
    if len(content) > max_bytes or len(content.encode("utf-8")) > max_bytes:
        raise GenerativeError(f"{name} response exceeds {max_bytes} bytes")
    payload = _extract_json(content)
    if set(payload) == {"refusal"}:
        raise _AssemblyRefusal(f"{name} refused: {payload['refusal']}")
    return payload


def _describe_validation(error: ValidationError) -> str:
    messages = []
    for item in error.errors(include_url=False, include_context=False, include_input=False)[:3]:
        location = ".".join(map(str, item["loc"]))
        messages.append(f"{location}: {item['msg']}" if location else item["msg"])
    return "; ".join(messages)


async def plan_assembly(client: LLMClient | None, prompt: str) -> dict[str, Any]:
    payload = await _ask(client, "A1 Planner", _PLANNER, {"prompt": prompt}, 49_152)
    try:
        plan = AssemblyDraft.model_validate(payload).to_plan()
    except ValueError as exc:
        detail = _describe_validation(exc) if isinstance(exc, ValidationError) else str(exc)
        raise GenerativeError(f"invalid assembly plan: {detail}") from exc
    return plan.model_dump(mode="json")


def _part_input(plan: dict[str, Any], part_id: str) -> dict[str, Any]:
    parts = {p["id"]: p for p in plan["parts"]}
    instance_map = {i["id"]: i["part"] for i in plan["instances"]}
    own_instances = [i for i, p in instance_map.items() if p == part_id]
    interfaces = []
    for joint in plan["joints"]:
        for side, other in (("parent", "child"), ("child", "parent")):
            local, remote = joint[side], joint[other]
            if instance_map[local["instance"]] != part_id:
                continue
            neighbor = parts[instance_map[remote["instance"]]]
            target = next(anchor for anchor in neighbor["anchors"] if anchor["id"] == remote["anchor"])
            interfaces.append({
                "side": side, "instance": local["instance"], "anchor": local["anchor"],
                "neighbor": {"instance": remote["instance"], "part": neighbor["id"],
                             "size_m": neighbor["size_m"], "up": neighbor["up"], "front": neighbor["front"],
                             "anchor": target},
            })
    return {"object": {"name": plan["name"], "size_m": plan["size_m"]}, "part": parts[part_id],
            "instances": own_instances, "interfaces": interfaces}


async def design_assembly_part(client: LLMClient | None, plan: dict[str, Any], part_id: str) -> dict[str, Any]:
    request = _part_input(plan, part_id)
    payload = await _ask(client, f"A1 Part {part_id}", _PART, request, 8192)
    try:
        brief = _PartDesign.model_validate(payload)
    except ValidationError as exc:
        raise GenerativeError(f"invalid part brief for {part_id!r}: {_describe_validation(exc)}") from exc
    if brief.part != part_id:
        raise GenerativeError(f"part brief targets {brief.part!r}, expected {part_id!r}")
    expected = {anchor["id"] for anchor in request["part"]["anchors"]}
    if brief.anchors.keys() != expected:
        raise GenerativeError(f"part brief for {part_id!r} must describe exactly these anchors: {sorted(expected)}")
    return brief.model_dump(mode="json")


def _validate_geometry(payload: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    if payload.get("part") != part["id"]:
        raise ValueError(f"geometry must target part {part['id']!r}")
    method = payload.get("method")
    keys = set(payload)
    if method == "mesh" and keys == {"part", "method", "vertices", "faces"}:
        vertices, faces = validate_solid_mesh(payload["vertices"], payload["faces"])
    elif method == "procedural" and keys == {"part", "method", "operations"}:
        mesh_vertices, mesh_faces = build_part_operations(payload["operations"])
        vertices, faces = validate_solid_mesh(
            mesh_vertices, mesh_faces, max_vertices=MAX_PROCEDURAL_VERTICES, max_triangles=MAX_PROCEDURAL_TRIANGLES,
        )
    else:
        raise ValueError("expected part, method and exactly vertices/faces for mesh or operations for procedural")
    validate_part_anchors(vertices, faces, part["anchors"])
    width, depth, height = part["size_m"]
    result: dict[str, Any] = {
        "method": method,
        "vertices_m": [[x * width, y * depth, z * height] for x, y, z in vertices],
        "faces": [list(face) for face in faces],
    }
    if method == "procedural":
        result["operations"] = payload["operations"]
    return result


async def generate_assembly_part(
    client: LLMClient | None, plan: dict[str, Any], part_id: str, trace: dict[str, Any],
) -> dict[str, Any]:
    request = _part_input(plan, part_id)
    correction: list[dict[str, Any]] = []
    trace.update(attempts=0, validation_errors=[])
    if client is None:
        raise GenerativeError("assembly requires an LLM provider")
    attempt = 0
    while True:
        attempt += 1
        trace["attempts"] = attempt
        payload = None
        try:
            payload = await _ask(
                client, f"A2 Geometry {part_id} attempt {attempt}", _GEOMETRY, request, 16_384, correction=correction,
            )
            result = _validate_geometry(payload, request["part"])
        except _AssemblyRefusal:
            raise
        except (ValueError, GenerativeError) as exc:
            diagnostic = str(exc)
            trace["validation_errors"].append(diagnostic)
            if attempt == 3:
                raise GenerativeError(f"part {part_id!r} failed after {attempt} attempts: {diagnostic}") from exc
            correction = []
            if payload is not None:
                previous = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                if len(previous) <= 4096:
                    correction.append({"role": "assistant", "content": previous})
            correction.append({"role": "user", "content": f"Invalid geometry: {diagnostic}. Correct only this part."})
        else:
            trace["method"] = result["method"]
            return result

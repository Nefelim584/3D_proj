"""LLM decomposition and isolated modeling briefs for the assembly DAG."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .assembly import MAX_INSTANCES, AssemblyDraft, AssemblyPlan, Identifier
from .assembly_budget import (
    DIRECT_LIMIT,
    PROCEDURAL_LIMIT,
    REVOLVE_LIMIT,
    RING_SEGMENTS,
    check_triangle_budget,
    procedural_limit,
    revolve_profile_limit,
)
from .assembly_limits import check_prompt_budget
from .assembly_preview import preview_layout
from .assembly_schema import geometry_schema, with_refusal
from .composition import PlacementConflict, compose, joint_roll_frames, parse_joint_placements
from .generative import GenerativeError
from .llm_clients import LLMClient
from .mesh_spec import fit_solid_to_unit_box, validate_part_anchors, validate_solid_mesh
from .part_materials import parse_part_material, part_material_schema
from .part_operations import build_part_operations, prepare_assembly_operations
from .tracing import trace_completion
from .wire_json import decode_json_object

_PLANNER = """Decompose the requested physical object into independently modelable parts.
Return only compact JSON with keys name, size_m, root, parts, instances, joints.
size_m is [X,Y,Z] in meters. Object size_m is the full assembled envelope; every part gets its own extents.
Use a long extent only along the length axis. A vertical part 0.30m long and 0.03m in diameter is [0.03,0.03,0.30].
Design in the intended assembly pose: X width, Y depth, Z height. A crosswise length goes on a different axis.
parts lists unique designs (1–12), each with id, purpose, size_m, up and front. In purpose describe the silhouette,
function and length/thickness axis in up to 200 characters. Keep numerical dimensions in size_m.
up and front are orthogonal signed axes; use "+z" up and "-y" front for the root and for parts using the same frame.
If the user requests a finish for that design, add surface: {"description":"its finish","visible_pattern":false}.
Set visible_pattern true only for a requested visible pattern, not for plain color.
instances lists every physical piece as {"id":"piece_id","part":"design_id"}. Reuse designs for identical pieces.
root is one instance ID. Every other instance must connect to root through physical joints.
A joint is {"a":{"instance":"piece_id","uv":[0.5,0.5],"normal":"+z"},
"b":{"instance":"other_piece_id","uv":[0.5,0.5],"normal":"-z"}}. Either endpoint may come first.
Each normal is the outward normal of the actual contact face. Attach an end to a face across the other part's
length for crosswise joints. Use opposite normals for parts in the same frame, not matching signs.
The solver aligns the anchors with opposite normals and can only roll around that axis, not change either face.
uv is two fractions in [0,1] on that face: +/-x uses [y,z], +/-y uses [x,z], +/-z uses [x,y].
The normal supplies the third coordinate (0 for minus, 1 for plus). Space attachments by their full footprints.
Use lowercase ASCII IDs starting with a letter. For one instance use empty joints and the same output keys.
Do not return meshes, code, shader or catalog IDs. If impossible, return {"refusal":"reason"}."""

_PLAN_REPAIR = """
The request includes repair.previous_plan and repair.conflict. Use the diagnostic and affected instances to
correct their orientation, attachment positions, contact faces or part sizes. Do not duplicate designs or instances
to create more contact points. Preserve the user's explicit counts, orientation and finishes and leave unrelated
parts and joints unchanged. Return the complete corrected plan in the same format.
When the source is visual_review, reconcile the expected and observed layout, not just the prose.
If repair.conflict.geometry_only is true, the rendered mesh is wrong but the plan can still be correct.
Keep the plan unchanged if its shapes, dimensions, and attachments are already correct; geometry will be rebuilt.
After changing a part's length axis, check that anchors still meet on the intended end or side."""

_LAYOUT_INTENT = """Describe the expected spatial arrangement and shape from the user's object request.
Name the main components, their distinguishing profiles, proportions, and how they meet.
Identify any necessary long-axis relationships. Use ordinary object geometry when the request leaves it unstated,
but do not assume dimensions or a world orientation.
Ignore color and material. Return only {"expected_layout":"short spatial description","axis_relations":[
{"first":"component role","second":"component role","relation":"perpendicular"}]}.
Only describe relationships between distinct parts. A cross-section, profile, or texture is not a joint direction.
Use parallel or perpendicular for true long-axis requirements; use an empty list when neither applies."""

_LAYOUT_REVIEW = """Review a proposed part layout against the independent expected_layout supplied in the request.
Compare the render both to the original request and to the independent expected_layout. Describe what is actually
visible and why it passes or fails in observed_layout. Do not treat the plan's part descriptions as visual evidence.
The image renders the generated triangle meshes from front, side, top and three-quarter views at zero joint roll.
Numbers identify instances in mesh_instances. Each view is fitted independently; colors distinguish parts and
are not their final materials. Inspect silhouettes, cross-sections, relative proportions, and where parts touch.
Choose approve only if the visible shape and arrangement fit, or if the only discrepancy can be fixed by joint roll.
Roll cannot change a part's shape, dimensions, or contact faces. Otherwise choose revise.
Return JSON with verdict (approve or revise), observed_layout (brief visual evidence for your decision),
instances (affected IDs, empty on approval), and axis_pairs. For revise include diagnostic: the concrete
discrepancy and what needs to change. Set geometry_only to true only if the affected parts' generated meshes
have the wrong shape but their planned shapes, dimensions and attachments are correct. Otherwise omit it.
Map each axis_relations entry to {"first":"first_instance_id","second":"second_instance_id",
"relation":"perpendicular"} in order. Copy the relation unchanged. Use null for an ambiguous mapping.
Use [] only when no axis relations were requested."""

_PART = """Write a modeling brief for just the one supplied part design of the object.
Use the physical size, purpose, and interfaces as fixed requirements. Do not design any other part or change the joints.
Return only {"part":"supplied part ID","construction":"concrete shape and fabrication description",
"features":["key geometric feature"],"anchors":{"supplied anchor ID":"how this part exposes this attachment"}}.
Describe the shape in a few short sentences, not how the entire object is assembled. Copy every supplied anchor ID
as a key with a note, or return {} for no anchors. Do not return meshes, procedural code, materials or transformations.
If impossible, return {"refusal":"reason"}."""

_GEOMETRY = """Generate geometry for only the given part. The assembly and neighboring designs are read-only.
The part's extent_m names its fixed X/Y/Z extents; only model this part. Use its purpose as the shape brief,
the original request for missing details, and the interfaces for contact surfaces. Do not copy a neighboring silhouette.
When review_feedback is provided, correct the specific mesh discrepancy it describes.
Choose an operation by the intended shape, not by which JSON is shortest. For a round section along a length,
use revolve on that length axis; for changing elliptical sections or folds, use loft. An extrusion outline
describes the section perpendicular to the sweep axis, never the object's entire side silhouette by default.
Use a direct mesh only if operations cannot express the shape. Do not subdivide a flat area just to add triangles.
Return compact JSON. Mesh: {"part":"given ID","method":"mesh","vertices":[[x,y,z]],"faces":[[a,b,c]]}.
Provide one closed solid and obey mesh_budget. Procedural: {"part":"given ID","method":"procedural","base":{...}}.
Base is one operation object, never a list. A shape with multiple surface features still has only one base.
- {"op":"extrude","axis":"x|y|z","outline":[[u,v],...]} for a simple implicitly closed outline.
  For axis z the outline coordinates are X,Y; for x they are Y,Z; for y they are Z,X. Depth is the full unit axis.
  Draw a single simple perimeter in order. Don't repeat corners or retrace edges. A straight side needs one segment.
  Use the actual, possibly curved outline only in those two axes. The part cannot contain disconnected solids.
  Keep the outline's aspect ratio; units may be meters.
  Work in the design's local frame; use its own anchor positions and normals regardless of the eventual pose.
- {"op":"curve_extrude","axis":"x|y|z","start":[u,v],"curves":[[[u1,v1],[u2,v2],[end_u,end_v]]],"steps":6}.
  Each cubic segment gives two controls and its endpoint; the final endpoint must equal start. Use 2–16 segments,
  2–12 steps per segment and at most 128 total samples. Use straight spans only where the part is really straight.
- {"op":"revolve","axis":"x|y|z","profile":[[radius,height],...],"segments":24}.
  Radii must not be negative and heights must strictly increase. A radius of 0 is allowed only
  at the first or last point, where it closes that end in a sharp point, as a cone tip.
  Values may use any consistent local units and origin.
  Use the fewest points that describe the silhouette: a straight taper is two points. Never sample a smooth side
  into many points. Follow mesh_budget.revolve.max_profile_points_by_segments for the selected segment count.
  Example of a capped taper: {"op":"revolve","axis":"z","profile":[[2,0],[1,1]],"segments":12}.
- {"op":"loft","axis":"z","sections":[[0,0.65,0.65],[0.5,1,1],[1,0.65,0.65]],"power":4,"segments":32,
  "wave":{"count":4,"amount":0.08}}.
  Each section is [height,width,depth] in fractions, not meters. First height is 0, middle heights are between 0
  and 1, and last height is 1. End caps are flat. Power 2 is elliptical; up to 8 produces squarer rings.
  Omit wave unless shape needs radial folds. If specified, use at least 4 segments per wave and amount at most 0.2.
  Revolve and loft allow 8, 12, 16, 24, 32, 48, or 64 segments. Rings × segments + 2 is the vertex count.
For a convex extrusion only, a rounded cap example (format only, not a default shape):
{"part":"given ID","method":"procedural","base":{"op":"extrude","axis":"z","outline":[[0,0],[1,0],[1,1],[0,1]]},
"edge":{"op":"round","amount":0.06,"steps":4}}.
The edge field is a sibling of base, never inside it. Use 2–8 round steps, or use bevel with amount and no steps.
Amount is a fraction of part dimensions. Optional mirror is also top-level: "mirror":"x" (x, y or z).
Coordinates may use any consistent local unit and origin; give the part a nonzero size on every axis
and keep its proportions. The result is fitted to the part's own extent_m box, never the whole object.
Keep every anchor on a surface facing its signed normal, at its supplied position.
Do not add surfaces for other parts, materials, transforms, filenames or code.
If constraints cannot be met, return {"refusal":"specific reason"}."""

_COMPOSITION = """Place the already designed parts of one object.
The plan fixes parts, sizes, local frames, instances, anchors and joints. Do not add, remove or reconnect anything.
Return only {"joints":[{"child":"instance_id","roll_deg":0}]} with exactly one entry per non-root instance.
Use roll_frames: child_axes_at_zero_roll gives the directions of the child's local +X/+Y/+Z in its parent's
coordinates at roll 0. A positive angle follows the right-hand rule around positive_roll_axis in that same frame.
Use the part extents and actual construction to check the silhouette and orientation against the original request.
Use roll 0 when that pose already fits. Fractional angles in [-360,360] are allowed. A roll can turn projected
lengths in the joint plane, but cannot tilt the normal or change either anchor. Contact is allowed, overlap is not.
If the object cannot be assembled, return {"refusal":"specific reason"}."""

_MATERIAL = """Design the surface of ONLY the supplied part after geometry.
Use the part's surface field for the assigned finish. Read the original request only for details applying to this part.
Do not copy a finish from a different part. Keep a plain color uniform unless visible pattern or texture was requested;
if surface.visible_pattern is true, use a visible procedural pattern instead of texture:null.
Invent values; do not select a stock material, shader name or material preset. Return compact JSON:
{"part":"given ID","material":{"base_color":"#RRGGBB","roughness":0.5,"metallic":0,"texture":null}}.
Colors are sRGB hex; roughness and metallic are numbers in [0,1]. Use metallic=0 for wood and fabrics.
Use texture:null for a uniform surface, otherwise replace it with:
{"pattern":{...},"color":"#RRGGBB","roughness":0.6,"relief_m":0.0001}.
The second color and roughness are blended with the base values by the pattern. The second color
must differ clearly from base_color so the pattern is visible: for wood use a darker grain line
of the same family, for fabric a slightly different weave tone. Relief is optional in effect
(0 for none), in meters, at most 0.01. Choose one pattern in part-local coordinates:
- {"op":"noise","scale_m":[0.01,0.01,0.01]} irregular mottling; lengths along local X,Y,Z (longer is smoother).
- {"op":"bands","axis":"x","spacing_m":0.003,"distortion":0.4} directional veins or grain parallel
  to local x/y/z. Distortion is in [0,1].
- {"op":"weave","axis":"z","spacing_m":0.001} weave in the plane normal to local x/y/z.
Pattern lengths are in meters, between 0.00005 and 10. Shape, axes and dimensions are fixed.
Do not return code, image paths, preset names, geometry or parameters for other parts.
If impossible, return {"refusal":"specific reason"}."""


class _AssemblyRefusal(GenerativeError):
    """The model explicitly refused the requested design."""


_Text = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=400)]


class _PartDesign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part: _Text
    construction: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=1200)]
    features: list[_Text] = Field(max_length=8)
    anchors: dict[str, _Text] = Field(max_length=16)


class _AxisRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first: _Text
    second: _Text
    relation: Literal["parallel", "perpendicular"]


_LayoutNote = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2048)]


class _LayoutIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_layout: _LayoutNote
    axis_relations: list[_AxisRelation] = Field(default_factory=list, max_length=12)


class _LayoutReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observed_layout: _LayoutNote
    verdict: Literal["approve", "revise"]
    instances: list[_Text] = Field(max_length=48)
    diagnostic: _LayoutNote | None = None
    geometry_only: bool = Field(default=False, strict=True)
    axis_pairs: list[_AxisRelation | None] = Field(default_factory=list, max_length=12)


class _Placement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    child: Identifier
    roll_deg: Annotated[float, Field(strict=True, ge=-360, le=360, allow_inf_nan=False)]


class _Placements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    joints: list[_Placement] = Field(max_length=MAX_INSTANCES - 1)


_PLAN_SCHEMA = with_refusal(AssemblyDraft.model_json_schema())
_PART_SCHEMA = with_refusal(_PartDesign.model_json_schema())
_LAYOUT_INTENT_SCHEMA = with_refusal(_LayoutIntent.model_json_schema())
_LAYOUT_REVIEW_SCHEMA = with_refusal(_LayoutReview.model_json_schema())
_PLACEMENTS_SCHEMA = with_refusal(_Placements.model_json_schema())


async def _ask(
    client: LLMClient | None, name: str, prompt: str, request: dict[str, Any], max_bytes: int,
    *, correction: list[dict[str, Any]] | None = None, image: str | None = None,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if client is None:
        raise GenerativeError("assembly requires an LLM provider")
    if "prompt" in request:
        check_prompt_budget(request["prompt"])
    text = json.dumps(request, ensure_ascii=False, allow_nan=False)
    user_content = text if image is None else [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    ]
    response_format = None
    if schema is not None and getattr(client, "supports_json_schema", False):
        response_format = {"type": "json_schema", "json_schema": {"schema": schema}}
    response = await trace_completion(client, name, [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_content},
        *(correction or ()),
    ], response_format=response_format)
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    if isinstance(choice, dict) and choice.get("finish_reason") == "length":
        raise GenerativeError(f"{name} reached the model's output token limit")
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise GenerativeError(f"{name} returned no JSON text")
    try:
        payload = decode_json_object(content, max_bytes=max_bytes)
    except ValueError as exc:
        raise GenerativeError(f"{name} returned invalid JSON: {exc}") from None
    if set(payload) == {"refusal"}:
        refusal = payload["refusal"]
        if not isinstance(refusal, str) or not refusal.strip() or len(refusal) > 400:
            raise GenerativeError(f"{name} returned an invalid refusal")
        raise _AssemblyRefusal(f"{name} refused: {refusal}")
    return payload


def _describe_validation(error: ValidationError) -> str:
    messages = []
    for item in error.errors(include_url=False, include_context=False, include_input=False)[:3]:
        location = ".".join(map(str, item["loc"]))
        messages.append(f"{location}: {item['msg']}" if location else item["msg"])
    return "; ".join(messages)


def _conflict_signature(plan: dict[str, Any]) -> str:
    """The plan fields that can resolve a geometric conflict.

    Rewording ``purpose`` or the object name cannot move a face, so a repair
    that only rewords the plan has not addressed the conflict. Comparing the
    structural projection lets such a reply be rejected instead of spending
    another full round on unchanged geometry.
    """
    structural = {key: value for key, value in plan.items() if key != "name"}
    structural["parts"] = [
        {key: value for key, value in part.items() if key not in ("purpose", "surface")}
        for part in plan.get("parts", [])
    ]
    return json.dumps(structural, sort_keys=True, separators=(",", ":"))


async def plan_assembly(
    client: LLMClient | None, prompt: str, trace: dict[str, Any], *, repair: dict[str, Any] | None = None,
) -> dict[str, Any]:
    request: dict[str, Any] = {"prompt": prompt}
    instruction = _PLANNER if repair is None else _PLANNER + _PLAN_REPAIR
    if repair is not None:
        request["repair"] = {"previous_plan": _inline_plan(repair["plan"]), "conflict": repair["conflict"]}
    correction: list[dict[str, Any]] = []
    trace.update(attempts=0, validation_errors=[])
    for attempt in range(1, 4):
        trace["attempts"] = attempt
        payload = await _ask(
            client, "A1 Planner", instruction, request, 49_152, correction=correction, schema=_PLAN_SCHEMA,
        )
        try:
            plan = AssemblyDraft.model_validate(payload).to_plan().model_dump(mode="json")
            if repair is not None and not repair["conflict"].get("geometry_only") and (
                _conflict_signature(plan) == _conflict_signature(repair["plan"])
            ):
                raise ValueError(
                    "the repair left the conflicting geometry unchanged; change a size_m, up, front, "
                    "an anchor or a joint. Rewording purpose, surface or the object name cannot fix it"
                )
        except ValueError as exc:
            detail = _describe_validation(exc) if isinstance(exc, ValidationError) else str(exc)
            trace["validation_errors"].append(detail)
            if attempt == 3:
                raise GenerativeError(f"invalid assembly plan: {detail}") from exc
            correction = _correction(payload, detail)
            continue
        return plan
    raise GenerativeError("invalid assembly plan: no attempts were made")


async def review_assembly_layout(
    client: LLMClient | None, prompt: str, plan: dict[str, Any], geometries: Mapping[str, Mapping[str, Any]],
    trace: dict[str, Any],
) -> dict[str, Any]:
    validated = AssemblyPlan.model_validate(plan)
    try:
        png, layout = preview_layout(validated, geometries)
    except ValueError as exc:
        raise GenerativeError(f"cannot render assembly review: {exc}") from exc
    image = base64.b64encode(png).decode("ascii")
    trace.update(attempts=0, model_calls=0, validation_errors=[], preview_png=image,
                 zero_roll_size_m=layout["zero_roll_size_m"])
    if "layout_intent" not in trace:
        trace["model_calls"] += 1
        intent = await _ask(
            client, "A4 Layout Intent", _LAYOUT_INTENT, {"prompt": prompt}, 4096, schema=_LAYOUT_INTENT_SCHEMA,
        )
        try:
            trace["layout_intent"] = _LayoutIntent.model_validate(intent).model_dump(mode="json")
        except ValidationError as exc:
            detail = _describe_validation(exc)
            trace["validation_errors"].append(detail)
            raise GenerativeError(f"invalid layout intent: {detail}") from exc
    intent = trace["layout_intent"]
    frames = joint_roll_frames(validated)
    request = {
        "prompt": prompt,
        **intent,
        "parts": [{"id": part.id, "purpose": part.purpose} for part in validated.parts],
        "instances": [instance.model_dump() for instance in validated.instances],
        "roll_frames": frames,
        **layout,
    }
    known = {instance.id for instance in validated.instances}
    relations = intent["axis_relations"]

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        verdict = _LayoutReview.model_validate(payload)
        if len(verdict.axis_pairs) != len(relations):
            raise ValueError("axis_pairs must map every requested axis relation, or use null when unclear")
        for i, (pair, relation) in enumerate(zip(verdict.axis_pairs, relations, strict=True)):
            if pair is None:
                continue
            if pair.first == pair.second or {pair.first, pair.second} - known:
                raise ValueError(f"axis_pairs[{i}] must name two different known instances")
            expected = relation["relation"]
            if pair.relation != expected:
                raise ValueError(f"axis_pairs[{i}].relation must copy {expected!r} from axis_relations")
        if set(verdict.instances) - known:
            raise ValueError("review named an unknown instance")
        if verdict.verdict == "revise":
            if not verdict.instances:
                raise ValueError("layout revision must identify at least one affected instance")
            if verdict.diagnostic is None:
                raise ValueError("diagnostic: layout revision must explain the discrepancy")
        elif verdict.geometry_only:
            raise ValueError("geometry_only is only valid for a revision")
        result = verdict.model_dump(mode="json")
        if proof := _locked_axis_conflict(validated, frames, verdict.axis_pairs):
            pair_ids, diagnostic = proof
            trace["model_verdict"] = verdict.verdict
            result.update(verdict="revise", instances=list(pair_ids), diagnostic=diagnostic, geometry_only=False)
        return result

    try:
        result = await _generate_part_artifact(
            client, "A4 Visual Layout Review", _LAYOUT_REVIEW, request, 8192, "layout review", trace, validate,
            subject="layout review", image=image, schema=_LAYOUT_REVIEW_SCHEMA,
        )
    finally:
        trace["model_calls"] += trace["attempts"]
    trace.update(result)
    return result


def _locked_axis_conflict(
    plan: AssemblyPlan, frames: dict[str, dict[str, Any]], pairs: list[_AxisRelation | None],
) -> tuple[tuple[str, str], str] | None:
    """Prove a direct joint cannot reach a requested axis relation at any roll."""
    if not pairs:
        return None
    axes: dict[str, str] = {}
    for part in plan.parts:
        longest = max(part.size_m)
        major = [axis for axis, extent in zip("xyz", part.size_m) if math.isclose(extent, longest)]
        if len(major) == 1:
            axes[part.id] = major[0]
    by_instance = {instance.id: axes.get(instance.part) for instance in plan.instances}
    for pair in pairs:
        if pair is None:
            continue
        parent, child = pair.first, pair.second
        parent_frame = frames.get(parent)
        if parent_frame and parent_frame["parent"] == child:
            parent, child = child, parent
        frame = frames.get(child)
        parent_axis, child_axis = by_instance[parent], by_instance[child]
        if frame is None or frame["parent"] != parent or parent_axis is None or child_axis is None:
            continue
        roll_axis = frame["positive_roll_axis"][1]
        parent_locked = parent_axis == roll_axis
        child_locked = frame["child_axes_at_zero_roll"][child_axis][1] == roll_axis
        expected = pair.relation
        if (expected == "perpendicular" and parent_locked and child_locked) or (
            expected == "parallel" and parent_locked != child_locked
        ):
            return (parent, child), (
                f"The long axes of {parent} and {child} cannot be {expected} at any roll of this joint. "
                f"The {parent} long axis is {parent_axis} and the {child} long axis is {child_axis}; "
                f"this joint rolls about {roll_axis}. Change a part's size_m so its longest extent falls on "
                "another axis, move the contact face, or change the joint. Renaming purpose or finish cannot fix it."
            )
    return None


def _correction(payload: dict[str, Any], detail: str) -> list[dict[str, Any]]:
    return [
        {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        {"role": "user", "content": f"Invalid assembly plan: {detail}. Correct only the plan."},
    ]


def _inline_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Translate canonical anchor references back into the planner's draft format."""
    parts = {p["id"]: p for p in plan["parts"]}
    anchors = {p["id"]: {a["id"]: a for a in p["anchors"]} for p in parts.values()}
    instance_parts = {i["id"]: i["part"] for i in plan["instances"]}

    def endpoint(end: dict[str, Any]) -> dict[str, Any]:
        instance = end["instance"]
        anchor = anchors[instance_parts[instance]][end["anchor"]]
        normal = anchor["normal"]
        axis = "xyz".index(normal[1])
        position = anchor["position"]
        return {"instance": instance, "uv": position[:axis] + position[axis + 1:], "normal": normal}

    return {
        **plan,
        "parts": [{k: v for k, v in p.items() if k != "anchors"} for p in parts.values()],
        "joints": [{"a": endpoint(j["parent"]), "b": endpoint(j["child"])} for j in plan["joints"]],
    }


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
    payload = await _ask(client, f"A1 Part {part_id}", _PART, request, 8192, schema=_PART_SCHEMA)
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


def _reject_wrong_geometry_keys(keys: set[str]) -> None:
    """Name the actual key mismatch, so a retry can fix it instead of guessing."""
    missing = {"part", "method"} - keys
    if missing:
        raise ValueError("geometry is missing " + ", ".join(sorted(missing)))
    unexpected = keys - {"part", "method", "base", "edge", "mirror", "vertices", "faces"}
    if unexpected:
        listed = ", ".join(sorted(repr(key) for key in unexpected))
        raise ValueError(
            f"unexpected top-level key(s) {listed}; operation fields such as segments and profile "
            "belong inside base, mesh fields belong only with method 'mesh'"
        )
    raise ValueError("base is missing; procedural geometry needs one base operation with an op field")


def _validate_geometry(payload: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    if payload.get("part") != part["id"]:
        raise ValueError(f"geometry must target part {part['id']!r}")
    method = payload.get("method")
    keys = set(payload)
    if method == "mesh" and keys == {"part", "method", "vertices", "faces"}:
        raw_vertices, raw_faces = payload["vertices"], payload["faces"]
        max_vertices, max_triangles = DIRECT_LIMIT
    elif method == "procedural" and "base" in keys and keys <= {"part", "method", "base", "edge", "mirror"}:
        base = payload["base"]
        if not isinstance(base, dict):
            raise ValueError("base must be one operation object, not a list")
        misplaced = next((name for name in ("edge", "mirror") if name in base), None)
        if misplaced == "edge" and base.get("op") not in ("extrude", "curve_extrude"):
            raise ValueError(
                f"base.edge is allowed only as a top-level modifier of an extrusion, not {base.get('op')!r}"
            )
        if misplaced:
            raise ValueError(f"base.{misplaced} belongs at the top level next to base; move it, do not delete it")
        operations = [base]
        if "edge" in payload:
            edge = payload["edge"]
            if not isinstance(edge, dict) or edge.get("op") not in ("round", "bevel"):
                raise ValueError("edge must be a round or bevel operation object")
            operations.append(edge)
        if "mirror" in payload:
            operations.append({"op": "mirror", "axis": payload["mirror"]})
        raw_vertices, raw_faces = build_part_operations(prepare_assembly_operations(operations))
        max_vertices, max_triangles = procedural_limit(base.get("op"))
    elif method == "procedural":
        _reject_wrong_geometry_keys(keys)
        raise ValueError("procedural geometry needs base, one operation object with an op field")
    elif method == "mesh":
        _reject_wrong_geometry_keys(keys)
        raise ValueError("mesh geometry needs exactly vertices and faces")
    else:
        raise ValueError("method must be 'mesh' or 'procedural'")
    fitted_vertices, fitted_faces = fit_solid_to_unit_box(
        raw_vertices, raw_faces, max_vertices=max_vertices, max_triangles=max_triangles,
    )
    vertices, faces = validate_solid_mesh(
        fitted_vertices, fitted_faces, max_vertices=max_vertices, max_triangles=max_triangles,
    )
    validate_part_anchors(vertices, faces, part["anchors"])
    width, depth, height = part["size_m"]
    authored = tuple(
        max(vertex[axis] for vertex in vertices) - min(vertex[axis] for vertex in vertices)
        for axis in range(3)
    )
    scale = (width / authored[0], depth / authored[1], height / authored[2])
    result: dict[str, Any] = {
        "method": method,
        "vertices_m": [[x * scale[0], y * scale[1], z * scale[2]] for x, y, z in vertices],
        "faces": [list(face) for face in faces],
        # The mapping from the authored frame to metres is recorded, not
        # implied: a reader can reapply it and see the same vertices, and a
        # non-uniform factor is visible instead of silently distorting a section.
        "fit": {"mode": "per_axis", "authored_extent": list(authored), "scale": list(scale)},
    }
    if method == "procedural":
        result["operations"] = operations
        # The section lives in the two axes perpendicular to the sweep axis.
        if _circular_recipe(base):
            section = [axis for axis in ("x", "y", "z") if axis != base.get("axis")]
            sizes = {"x": width, "y": depth, "z": height}
            if abs(sizes[section[0]] - sizes[section[1]]) > 1e-9:
                result["fit"]["distorts_section"] = True
    return result


def _circular_recipe(base: dict[str, Any]) -> bool:
    """Whether a recipe's cross-section is a circle before scaling.

    ``revolve`` is circular by construction. ``loft`` is circular when every
    section is square and its power is 2, which is the ellipse case.
    """
    if base.get("op") == "revolve":
        return True
    if base.get("op") != "loft" or base.get("power") != 2:
        return False
    sections = base.get("sections")
    return isinstance(sections, list) and all(
        isinstance(section, list) and len(section) == 3 and abs(section[1] - section[2]) <= 1e-9
        for section in sections
    )


async def generate_assembly_part(
    client: LLMClient | None, plan: dict[str, Any], part_id: str, trace: dict[str, Any],
    *, prompt: str, review_feedback: str | None = None,
) -> dict[str, Any]:
    part_input = _part_input(plan, part_id)
    part = part_input["part"]
    request = {
        "prompt": prompt,
        **part_input,
        "part": {key: value for key, value in part.items() if key != "size_m"},
    }
    request["part"]["extent_m"] = dict(zip("xyz", part["size_m"], strict=True))
    if review_feedback is not None:
        request["review_feedback"] = review_feedback
    request["mesh_budget"] = {
        method: {"vertices": vertices, "triangles": triangles}
        for method, (vertices, triangles) in (("mesh", DIRECT_LIMIT), ("procedural", PROCEDURAL_LIMIT))
    }
    vertices, triangles = REVOLVE_LIMIT
    request["mesh_budget"]["revolve"] = {
        "vertices": vertices,
        "triangles": triangles,
        "max_profile_points_by_segments": {
            segments: revolve_profile_limit(segments) for segments in RING_SEGMENTS
        },
    }
    result = await _generate_part_artifact(
        client, f"A2 Geometry {part_id}", _GEOMETRY, request, 65_536, "geometry", trace,
        lambda payload: _validate_geometry(payload, part), schema=geometry_schema(part_id),
    )
    trace["method"] = result["method"]
    trace["triangles"] = len(result["faces"])
    trace["vertices"] = len(result["vertices_m"])
    return result


def material_inputs(part: dict[str, Any], geometry: dict[str, Any]) -> dict[str, Any]:
    """The same part-local inputs govern material generation and reuse."""
    return {
        "part": {key: part[key] for key in ("id", "purpose", "size_m", "up", "front", "surface") if key in part},
        "geometry": {"method": geometry["method"], "operations": [
            {key: step[key] for key in ("op", "axis", "amount") if key in step}
            for step in geometry.get("operations", [])
        ]},
    }


def geometry_still_fits(part: dict[str, Any], previous: dict[str, Any], mesh: dict[str, Any]) -> bool:
    """A placement edit can reuse a solid if its own active contacts still fit."""
    if any(part[key] != previous[key] for key in ("purpose", "size_m", "up", "front")):
        return False
    if part["anchors"] == previous["anchors"]:
        return True
    width, depth, height = part["size_m"]
    vertices = tuple((x / width, y / depth, z / height) for x, y, z in mesh["vertices_m"])
    try:
        validate_part_anchors(vertices, mesh["faces"], part["anchors"])
    except ValueError:
        return False
    return True


async def generate_assembly_material(
    client: LLMClient | None, prompt: str, plan: dict[str, Any], part_id: str, geometry: dict[str, Any],
    trace: dict[str, Any],
) -> dict[str, Any]:
    part = next(p for p in plan["parts"] if p["id"] == part_id)
    request = {
        "prompt": prompt,
        "object": plan["name"],
        **material_inputs(part, geometry),
    }

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        if set(payload) != {"part", "material"} or payload["part"] != part_id:
            raise ValueError(f"expected only material and part={part_id!r}")
        return parse_part_material(payload["material"]).to_dict()

    schema = with_refusal({
        "type": "object",
        "properties": {"part": {"const": part_id}, "material": part_material_schema()},
        "required": ["part", "material"],
        "additionalProperties": False,
    })
    result = await _generate_part_artifact(
        client, f"A3 Material {part_id}", _MATERIAL, request, 8192, "material", trace, validate, schema=schema,
    )
    texture = result.get("texture")
    trace["pattern"] = texture["pattern"]["op"] if texture is not None else "uniform"
    surface = part.get("surface")
    if surface and surface["visible_pattern"] and (
        texture is None or (
            texture["color"] == result["base_color"] and texture["roughness"] == result["roughness"]
            and texture["relief_m"] == 0
        )
    ):
        trace["warnings"] = ["requested visible surface pattern was not generated"]
    return result


async def compose_assembly(
    client: LLMClient | None,
    plan: dict[str, Any],
    geometries: Mapping[str, dict[str, Any]],
    trace: dict[str, Any],
    *, prompt: str,
) -> dict[str, Any]:
    """Ask the model for joint rolls, solve the scene and retry invalid placements."""
    validated = AssemblyPlan.model_validate(plan)
    _check_geometry_matches_plan(validated, geometries)
    check_triangle_budget({part: len(mesh["faces"]) for part, mesh in geometries.items()}, validated.instances)
    request = {
        "prompt": prompt,
        "object": {"name": validated.name, "size_m": list(validated.size_m)},
        "instances": [
            {"id": instance.id, "part": instance.part} for instance in validated.instances
        ],
        "parts": [
            {
                "id": part.id,
                "purpose": part.purpose,
                "size_m": list(part.size_m),
                "up": part.up,
                "front": part.front,
                "anchors": [
                    {"id": anchor.id, "position": list(anchor.position), "normal": anchor.normal}
                    for anchor in part.anchors
                ],
            }
            for part in validated.parts
        ],
        "joints": [
            {
                "parent": {"instance": joint.parent.instance, "anchor": joint.parent.anchor},
                "child": {"instance": joint.child.instance, "anchor": joint.child.anchor},
            }
            for joint in validated.joints
        ],
        "roll_frames": joint_roll_frames(validated),
        "part_geometry": {
            part_id: {"method": geometry["method"],
                      "operations": [{k: op[k] for k in ("op", "axis") if k in op}
                                     for op in geometry.get("operations", ())]}
            for part_id, geometry in geometries.items()
        },
    }

    conflict = None

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal conflict
        placements = parse_joint_placements(payload, validated)
        try:
            composition = compose(validated, placements, geometries)
        except PlacementConflict as exc:
            conflict = {
                "instances": list(exc.instances), "diagnostic": str(exc), "bounds_m": exc.bounds,
                "rolls": [{"child": placement.child, "roll_deg": placement.roll_deg} for placement in placements],
            }
            raise
        return {
            "settings": {
                "joints": [
                    {"child": placement.child, "roll_deg": placement.roll_deg}
                    for placement in placements
                ],
            },
            "composition": composition.to_dict(),
        }

    try:
        result = await _generate_part_artifact(
            client, "A4 Composition", _COMPOSITION, request, 8192, "placement", trace, validate,
            subject=f"composition of {validated.name!r}", schema=_PLACEMENTS_SCHEMA,
        )
    except GenerativeError:
        if conflict is not None:
            trace["plan_conflict"] = conflict
        raise
    trace["instances"] = len(result["composition"]["instances"])
    trace["warnings"] = list(result["composition"]["warnings"])
    return result


def _check_geometry_matches_plan(
    plan: AssemblyPlan, geometries: Mapping[str, dict[str, Any]],
) -> None:
    for part in plan.parts:
        geometry = geometries.get(part.id)
        if geometry is None:
            raise GenerativeError(f"geometry for part {part.id!r} is required for composition")
        vertices = geometry["vertices_m"]
        for axis, name in enumerate(("X", "Y", "Z")):
            extent = max(vertex[axis] for vertex in vertices) - min(vertex[axis] for vertex in vertices)
            if abs(extent - part.size_m[axis]) > 1e-6:
                raise GenerativeError(
                    f"geometry for part {part.id!r} spans {extent:.6f}m on {name}, "
                    f"but the plan declares {part.size_m[axis]:.6f}m"
                )


async def _generate_part_artifact(
    client: LLMClient | None, name: str, system_prompt: str, request: dict[str, Any], max_bytes: int,
    kind: str, trace: dict[str, Any], validate: Callable[[dict[str, Any]], dict[str, Any]],
    *, subject: str | None = None, image: str | None = None, schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    correction: list[dict[str, Any]] = []
    last_payload: dict[str, Any] | None = None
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
                client, f"{name} attempt {attempt}", system_prompt, request, max_bytes,
                correction=correction, image=image, schema=schema,
            )
            return validate(payload)
        except _AssemblyRefusal:
            raise
        except (ValueError, GenerativeError) as exc:
            diagnostic = _describe_validation(exc) if isinstance(exc, ValidationError) else str(exc)
            trace["validation_errors"].append(diagnostic)
            if payload is not None and len(trace.setdefault("rejected_payloads", [])) < 3:
                trace["rejected_payloads"].append(payload)
            if payload is not None and payload == last_payload:
                # An identical reply cannot be corrected by another identical
                # prompt, so stop immediately instead of retrying.
                label = subject or f"part {request['part']['id']!r}"
                raise GenerativeError(
                    f"{label} repeated the same rejected {kind} verbatim: {diagnostic}"
                ) from exc
            if attempt == 3:
                label = subject or f"part {request['part']['id']!r}"
                raise GenerativeError(f"{label} failed after {attempt} attempts: {diagnostic}") from exc
            last_payload = payload
            correction = []
            if payload is not None:
                previous = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                if len(previous) <= 4096:
                    correction.append({"role": "assistant", "content": previous})
            correction.append({"role": "user", "content": f"Invalid {kind}: {diagnostic}. Correct only the {kind}."})

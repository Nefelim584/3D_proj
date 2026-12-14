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
from .assembly_repair import structure_digest
from .assembly_schema import fragment_schema, geometry_schema, with_refusal
from .composition import Composition, PlacementConflict, compose, joint_roll_frames, parse_joint_placements
from .detail_mesh import Branch, Dimensions, Patch, edit, local_view, plan_patch
from .detail_plan import DetailLedger, apply_plan, order_plans
from .generative import GenerativeError
from .geometry_recipe import REGISTRY, FeaturePlan, Operation, build_recipe, check_graph, validate_fragment
from .instance_geometry import points, triangle_count
from .llm_clients import LLMClient
from .mesh_spec import fit_solid_to_unit_box, validate_part_anchors, validate_solid_mesh
from .part_materials import parse_part_material, part_material_schema
from .part_operations import (
    build_part_operations,
    densify_operations,
    prepare_assembly_operations,
    tessellation_provenance,
)
from .primary_acceptance import PrimaryLock, accept_primary, briefs_from_plan, placed_world
from .quality_profile import active_profile
from .tracing import trace_completion
from .wire_json import decode_json_object

_PLANNER = """Decompose the requested physical object into independently modelable parts.
Return only compact JSON with keys name, size_m, root, instances, axis_relations, parts, joints.
Before sizing parts, identify their long-axis relationships. Use instance IDs. Example for a T-shaped object:
"axis_relations":[{"first":"crossbar","second":"stem","relation":"perpendicular",
"first_contact":"side","second_contact":"end"}]. For aligned pieces use "parallel".
For each contact use "end" along the long axis, "side" across it or "any" if unspecified.
Do not invent relations for parts with no distinct long axis; use [] if none.
size_m is [X,Y,Z] in meters. Object size_m is the full assembled envelope; every part gets its own extents.
Use one shared frame: X width, Y depth, Z height. Design each part in its assembled orientation.
Decide how the pieces meet before sizing. In a T profile a horizontal member [0.20,0.04,0.04] meets
a vertical member [0.03,0.03,0.30] at its underside (-z to +z), giving [0.20,0.04,0.34] overall.
For an inline profile put both lengths along the same axis. For a cylinder use equal transverse dimensions.
For pieces below a support use -z on the support. For pieces on top use +z. Check the total spans on all axes.
parts lists unique designs (1–12). Use the singular English role noun from the request as the design ID,
not a shape, material or color. For a single piece use the object's noun. Reuse this exact ID in instances.part.
Number copies in instances.id only. For each design give:
purpose (shape, cross-section and length axis, up to 200 characters), size_m, up "+z", front "-y", and
surface: {"description":"this part's own color and material","visible_pattern":false}.
Write purpose and surface.description in the user's language. Copy every requested color word verbatim
into the corresponding surface.description, even on wood or metal. Keep other parts their natural color.
Set visible_pattern true only for a requested visible pattern. Do not copy another part's finish.
For secondary features add detail:[{"id":"channels","purpose":"three grooves 2 mm deep","face":"+z",
"kind":"groove","priority":"requested","depends_on":[]}]. Copy exact counts and dimensions into purpose.
Kinds: groove, ribs, bevel, pad, micro, color. face is the outward signed local axis.
Use requested first, necessary only for construction, optional only for expressly permitted decor.
Use visible planar faces without contacts. Reference a groove ID in depends_on for its bevel or a raised
pad inside it. Exterior bevel changes the silhouette. No invented decoration; [] for smooth parts.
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
Do not return meshes, code, shader or catalog IDs. If impossible, return {"refusal":"reason"}.

Also return "silhouette": a reading of the request, not of your plan.
{"description":"one sentence on the overall outline",
 "construction_groups":["the few groups a person would name"],
 "repetition":["what repeats and how many times"],
 "proportions":["the characteristic ratio worth keeping, e.g. 'seat four times longer than deep'"],
 "negative_space":["an opening the shape must keep, e.g. 'open under the seat'"]}.
Describe what is seen and asked for. Do not invent small construction details that the request
does not imply, and do not repeat coordinates or vertex counts."""

_PLAN_REPAIR = """
The request includes repair.previous_plan and repair.conflict. Use the diagnostic and affected instances to
correct their orientation, attachment positions, contact faces or part sizes. Do not duplicate designs or instances
to create more contact points. Preserve the user's explicit counts, orientation and finishes and leave unrelated
parts and joints unchanged. Return the complete corrected plan in the same format.
When the source is visual_review, reconcile the expected and observed layout, not just the prose.
If repair.conflict.geometry_only is true, the rendered mesh is wrong but the plan can still be correct.
Keep the plan unchanged if its shapes, dimensions, and attachments are already correct; geometry will be rebuilt.
Keep instance IDs stable. For each axis constraint, end means the contact face normal must be along the longest
dimension, side means it must be across it. Change size_m to put length on the correct axis. Changing up/front
does not move the long dimension. Preserve the required end or side when correcting an angle."""

_LAYOUT_INTENT = """Describe the expected spatial arrangement and shape from the user's object request.
Name the main components, their distinguishing profiles, proportions, and how they meet.
Identify any necessary long-axis relationships. Use ordinary object geometry when the request leaves it unstated,
but do not assume dimensions or a world orientation.
Ignore color and material. Return only {"expected_layout":"short spatial description","axis_relations":[
{"first":"component role","second":"component role","relation":"perpendicular",
"first_contact":"side","second_contact":"end"}]}.
For each role specify where it meets the other: "end" for a terminal face along its length, "side" for a
lateral face, "any" if not required or not directly connected. A stem ends at the side of a crosspiece.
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
For a profile with holes/arcs, a hollow, stepped or partial turn, a bent handle or multiple features, return ONLY
a feature graph. Use sweep for curved paths, advanced_loft for changing profiles, bend, taper, twist or curve_deform
to modify a body. For union, difference or intersection link inputs body and tool (earlier solids).
Use array with inputs.body for a repeated solid, result instances. Supply one layout: linear, radial, grid,
path, or scatter (extra inputs.surface). Use repeat with inputs.instances for nested layouts, never duplicate
source meshes. Use mirror to reflect, complete_half to weld at a plane, mirror_copy for a separate pair.
For circular holes use difference with only body; a series of holes is one feature. Example graph:
{"part":"given ID","method":"features","operations":[
{"id":"core","op":"extrude","inputs":{},"result":"body"},
{"id":"lip","op":"round","inputs":{"body":"core"},"result":"body"}],"output":"lip"}.
Use earlier ids only. You will supply parameters in meters separately. Use the available features in the request.
For a simple one-shot solid, use the following legacy format. Its coordinates are RELATIVE fractions. The builder scales
each axis to the exact supplied extent_m. Keep anchors on the surface with the required outward normal.
Return {"part":"given ID","method":"procedural","base":{...}} with ONE base chosen by cross-section.
Use the part's function to infer the section if omitted: surfaces meant for a hand to grip are usually oval
or circular, not sharp rectangles. Keep straight structural edges straight. Model changes of width and taper.
- Circular section: {"op":"revolve","axis":"z","segments":24,"radii":[1,1]}.
  Use ONLY an axis from part.revolve_axes. Give relative radii at evenly spaced levels from bottom to top.
  Use [1,1] for a cylinder, [1,0.8] for a taper. Caps are automatic.
  Only for uneven spacing replace radii with profile of [radius,height] pairs with strictly increasing heights.
  Use radius 0 only for a pointed tip at the first or last point. Do not sample rings by hand.
- Oval or varying section: {"op":"loft","axis":"z","segments":24,"sections":[[0,1,1],[1,0.85,0.85]],"power":2}.
  Each section is [height,width,depth] in fractions. Start at height 0, finish at 1. Power 2 is elliptical,
  up to 8 is squarer. For radial folds only add "wave":{"count":4,"amount":0.08} inside base.
  For both revolve and loft choose the length axis, use 8,12,16,24,32,48 or 64 segments and obey mesh_budget.
  Keep full width at a side attachment. Do not approximate round parts with boxes.
- Rectangular section: {"op":"extrude","axis":"x","outline":[[0,0],[1,0],[1,1],[0,1]]}.
  For other polygonal shapes draw their actual perimeter once, no repeated corners or crossing edges.
  The sweep axis is the direction of constant section. For x give [y,z], for y [z,x], for z [x,y].
  For convex outlines optionally round cap edges with "edge":{"op":"round","amount":0.04,"steps":4}
  NEXT TO base, or use bevel with amount and no steps. Amount is a fraction. Round steps: 2 to 8.
- Curves: {"op":"curve_extrude","axis":"y","start":[u,v],"curves":[[[u1,v1],[u2,v2],[end_u,end_v]]],"steps":6}.
  Use 2–16 cubic segments with two controls and an endpoint, ending at start. Use 2–12 steps, at most 128 samples.
Optional top-level "mirror":"x" reflects the finished shape. All axes can be x, y or z; choose for this part.
Only for other shapes use {"part":"given ID","method":"mesh","vertices":[[x,y,z]],"faces":[[a,b,c]]}.
Do not add materials, transforms, filenames or code.
If constraints cannot be met, return {"refusal":"specific reason"}."""

_COMPOSITION = """Place the already designed parts of one object.
The plan fixes parts, sizes, local frames, instances, anchors and joints. Do not add, remove or reconnect anything.
Return only {"joints":[{"child":"instance_id","roll_deg":0}]} with exactly one entry per non-root instance.
Use roll_frames: child_axes_at_zero_roll gives the directions of the child's local +X/+Y/+Z in its parent's
coordinates at roll 0. A positive angle follows the right-hand rule around positive_roll_axis in that same frame.
Use the part extents and actual construction to check the silhouette and orientation against the original request.
If axis_constraints are supplied, the final long axes must satisfy each relation after all joint rolls.
Use roll 0 when that pose already fits. Fractional angles in [-360,360] are allowed. A roll can turn projected
lengths in the joint plane, but cannot tilt the normal or change either anchor. Contact is allowed, overlap is not.
If the object cannot be assembled, return {"refusal":"specific reason"}."""

_MATERIAL = """Design the surface of ONLY the supplied part after geometry.
Use the assigned surface description. A painted or stained color overrides the natural substrate color.
Use high metallic for bare metal, zero for paint, wood or plastic. Use the request only if no surface was assigned.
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


class _AxisIntent(_AxisRelation):
    first_contact: Literal["end", "side", "any"] = "any"
    second_contact: Literal["end", "side", "any"] = "any"


_LayoutNote = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2048)]


class _LayoutIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_layout: _LayoutNote
    axis_relations: list[_AxisIntent] = Field(default_factory=list, max_length=12)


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


class _PlannerDraft(AssemblyDraft):
    # These are design constraints, not evidence that the final object meets the request.
    axis_relations: list[_AxisIntent] = Field(default_factory=list, max_length=12)


def _intent_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema["$defs"]["_AxisIntent"]["required"].extend(["first_contact", "second_contact"])
    schema["required"].append("axis_relations")
    if model is _PlannerDraft:
        # llama.cpp emits properties in schema order. Decide relationships before
        # committing to sizes, and bind finishes before the per-part calls.
        props = schema["properties"]
        schema["properties"] = {key: props[key] for key in (
            "name", "size_m", "root", "instances", "axis_relations", "parts", "joints",
        )}
        part = schema["$defs"]["_PartLayout"]
        part["properties"]["surface"] = {"$ref": "#/$defs/SurfaceIntent"}
        part["required"].append("surface")
        part["required"].append("detail")
    return with_refusal(schema)


_PLAN_SCHEMA = _intent_schema(_PlannerDraft)
_PART_SCHEMA = with_refusal(_PartDesign.model_json_schema())
_LAYOUT_INTENT_SCHEMA = _intent_schema(_LayoutIntent)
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


def _check_silhouette(payload: Mapping[str, Any], plan: AssemblyPlan) -> None:
    """Reject a silhouette reading that contradicts the decomposition it came with.

    The reading is cheap to validate and expensive to get wrong: a group the
    outline names but no design covers means the model described one object and
    sized another. Missing readings are allowed; false ones are not.
    """
    reading = payload.get("silhouette")
    if reading is None:
        return
    if not isinstance(reading, Mapping):
        raise ValueError("silhouette must be an object with description and construction_groups")
    groups = reading.get("construction_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("silhouette.construction_groups must list at least one group")
    purposes = " ".join(part.purpose.lower() for part in plan.parts)
    known = {part.id.lower() for part in plan.parts}
    uncovered: list[str] = []
    for group in groups:
        if not isinstance(group, str) or not group.strip():
            raise ValueError("every silhouette group must be a non-empty string")
        words = [word for word in group.lower().replace("-", " ").split() if len(word) > 3]
        if not words:
            continue
        if any(word in purposes or word in known for word in words):
            continue
        uncovered.append(group)
    if uncovered and len(uncovered) == len(groups):
        raise ValueError(
            f"silhouette names groups {uncovered} that no part purpose or design ID covers; "
            "either the reading or the decomposition is describing a different object"
        )


async def plan_assembly(
    client: LLMClient | None, prompt: str, trace: dict[str, Any], *, repair: dict[str, Any] | None = None,
) -> dict[str, Any]:
    request: dict[str, Any] = {"prompt": prompt}
    instruction = _PLANNER if repair is None else _PLANNER + _PLAN_REPAIR
    constraints: list[_AxisIntent] = []
    if repair is not None:
        constraints = [_AxisIntent.model_validate(item) for item in repair["conflict"].get("axis_constraints", [])]
        request["repair"] = {"previous_plan": _inline_plan(repair["plan"]), "conflict": repair["conflict"]}
    correction: list[dict[str, Any]] = []
    trace.update(attempts=0, validation_errors=[])
    for attempt in range(1, 4):
        trace["attempts"] = attempt
        payload = await _ask(
            client, "A1 Planner", instruction, request, 49_152, correction=correction, schema=_PLAN_SCHEMA,
        )
        try:
            draft = _PlannerDraft.model_validate(payload)
            candidate = draft.to_plan()
            if not constraints and draft.axis_relations:
                known = {item.id for item in candidate.instances}
                for pair in draft.axis_relations:
                    if pair.first == pair.second or {pair.first, pair.second} - known:
                        raise ValueError("axis_relations must name two different instance IDs")
                    # An end normal follows its long axis, a side normal is orthogonal.
                    # Never lock a contradictory first guess across retries.
                    contacts = {pair.first_contact, pair.second_contact}
                    if "end" in contacts and "any" not in contacts:
                        required = "parallel" if contacts == {"end"} else "perpendicular"
                        if pair.relation != required:
                            raise ValueError(
                                f"{pair.first} ({pair.first_contact}) to {pair.second} ({pair.second_contact}) "
                                f"requires relation={required}. Correct the relation and size the parts accordingly"
                            )
                constraints = draft.axis_relations
            if constraints:
                trace["axis_constraints"] = [pair.model_dump() for pair in constraints]
                if proof := _locked_axis_conflict(candidate, joint_roll_frames(candidate), constraints):
                    raise ValueError(proof[1])
            _check_silhouette(payload, candidate)
            plan = candidate.model_dump(mode="json")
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
        # The reviewer only binds roles to instances. It cannot change the
        # required contact faces inferred independently from the request.
        constraints = [
            _AxisIntent(**{**relation, "first": pair.first, "second": pair.second})
            for pair, relation in zip(verdict.axis_pairs, relations, strict=True) if pair is not None
        ]
        result["axis_constraints"] = [pair.model_dump() for pair in constraints]
        if proof := _locked_axis_conflict(validated, frames, constraints):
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


def _long_axes(plan: AssemblyPlan) -> dict[str, str | None]:
    axes: dict[str, str] = {}
    for part in plan.parts:
        longest = max(part.size_m)
        major = [axis for axis, extent in zip("xyz", part.size_m) if math.isclose(extent, longest)]
        if len(major) == 1:
            axes[part.id] = major[0]
    return {instance.id: axes.get(instance.part) for instance in plan.instances}


def _locked_axis_conflict(
    plan: AssemblyPlan, frames: dict[str, dict[str, Any]], pairs: list[_AxisIntent],
) -> tuple[tuple[str, str], str] | None:
    """Prove a direct joint cannot reach a requested axis or contact at any roll."""
    if not pairs:
        return None
    by_instance = _long_axes(plan)
    parts = {part.id: part for part in plan.parts}
    designs = {instance.id: parts[instance.part] for instance in plan.instances}
    for pair in pairs:
        parent, child = pair.first, pair.second
        if parent not in by_instance or child not in by_instance:
            return (parent, child), f"Keep both constrained instance IDs {parent} and {child} in the plan"
        parent_frame = frames.get(parent)
        if parent_frame and parent_frame["parent"] == child:
            parent, child = child, parent
        frame = frames.get(child)
        parent_axis, child_axis = by_instance[parent], by_instance[child]
        if frame is None or frame["parent"] != parent:
            continue
        roll_axis = frame["positive_roll_axis"][1]
        child_normal = next(axis for axis, world in frame["child_axes_at_zero_roll"].items() if world[1] == roll_axis)
        mismatches = []
        for instance, axis, normal in ((parent, parent_axis, roll_axis), (child, child_axis, child_normal)):
            contact = pair.first_contact if instance == pair.first else pair.second_contact
            if contact != "any" and axis is not None and (axis == normal) != (contact == "end"):
                size = list(designs[instance].size_m)
                source = "xyz".index(axis)
                target = "xyz".index(normal) if contact == "end" else max(
                    (i for i in range(3) if i != source), key=size.__getitem__,
                )
                size[source], size[target] = size[target], size[source]
                mismatches.append(
                    f"{instance} must meet the other piece at its {contact}. Its longest extent is {axis}, "
                    f"but the contact normal is along {normal}. With this face use size_m={size} "
                    f"for {designs[instance].id} (length along {'xyz'[target]})."
                )
        if mismatches:
            return (parent, child), (
                " ".join(mismatches) + f" Change size_m or the contact face; keep the two long axes {pair.relation}. "
                "Joint roll cannot move a contact face."
            )
        if parent_axis is None or child_axis is None:
            continue
        parent_locked = parent_axis == roll_axis
        child_locked = child_axis == child_normal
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


def _check_placed_axes(plan: AssemblyPlan, composition: Composition, constraints: list[_AxisIntent]) -> None:
    """Compare undirected long axes after all rotations, including those of ancestors."""
    axes = _long_axes(plan)
    directions = {
        item.id: tuple(row["xyz".index(axis)] for row in item.matrix)
        for item in composition.instances if (axis := axes[item.id]) is not None
    }
    for pair in constraints:
        if pair.first not in directions or pair.second not in directions:
            continue
        a, b = directions[pair.first], directions[pair.second]
        cosine = abs(sum(x * y for x, y in zip(a, b, strict=True)))
        target = 1.0 if pair.relation == "parallel" else 0.0
        if abs(cosine - target) > 1e-6:
            raise PlacementConflict(
                (pair.first, pair.second),
                f"Final long axes of {pair.first} and {pair.second} must be {pair.relation}; "
                f"measured {math.degrees(math.acos(min(1.0, cosine))):.3f} degrees. Correct the roll",
            )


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


class _ProfileContactError(ValueError):
    """The model needs a new cross-section, not a copy of the rejected samples."""


def _validate_geometry(payload: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    if payload.get("part") != part["id"]:
        raise ValueError(f"geometry must target part {part['id']!r}")
    method = payload.get("method")
    keys = set(payload)
    if method == "recipe" and keys == {"part", "method", "recipe"}:
        return build_recipe(payload["recipe"], part, require_solid=True)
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
        prepared = prepare_assembly_operations(operations)
        if base.get("op") == "revolve":
            axis = base.get("axis")
            section = [length for name, length in zip("xyz", part["size_m"], strict=True) if name != axis]
            if len(section) == 2 and abs(section[0] - section[1]) > 1e-9:
                raise ValueError(f"revolve about {axis} would stretch the circle to an ellipse. "
                                 "Use a permitted axis or loft for unequal section dimensions")
        # The policy adjusts ring counts on the real section radius; a fixed
        # ``segments`` value stays an authored request the policy may exceed.
        if base.get("op") in ("revolve", "loft"):
            prepared = densify_operations(prepared, part["size_m"], active_profile().tessellation)
        raw_vertices, raw_faces = build_part_operations(prepared)
        if base.get("op") in ("revolve", "loft"):
            # Persist the recipe actually tessellated, including the policy's ring count,
            # so the saved operations describe the mesh beside them.
            operations = prepared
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
    try:
        validate_part_anchors(vertices, faces, part["anchors"])
    except ValueError as exc:
        if method != "procedural" or base["op"] not in ("revolve", "loft"):
            raise
        axis = base["axis"]
        levels = [
            anchor["position"]["xyz".index(axis)] for anchor in part["anchors"]
            if anchor["normal"][1] != axis
        ]
        if not levels:
            raise
        raise _ProfileContactError(
            f"{exc}. The {base['op']} along {axis} needs full width at side contacts at {axis}={levels} "
            "in normalized coordinates. Do not taper through a joint. For a circular section use radii:[1,1]; "
            "for a flat contact use extrude with the intended perimeter. Redraw the profile from scratch"
        ) from exc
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
        # A profile too large for its tolerance records the miss instead of
        # letting the densest allowed ring count pass as the requested one.
        if (provenance := tessellation_provenance(operations, part["size_m"],
                                                  active_profile().tessellation)) is not None:
            result["tessellation"] = provenance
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


_FRAGMENT = """Generate geometry parameters in LOCAL METERS for only the named feature. Its wiring is fixed.
Return {"params":{...}} and, only if requested, "selector": "cap:start", "cap:end", "wall:outer" or "rim" (both).
A selector can also be {"tag":"name"}, {"created_by":"id"}, {"near_anchor":"id"} or {"axis":"z","range_m":[a,b]}.
Extrusions: outline is a closed perimeter without repeated endpoint; depth_m is distance from zero.
For axis x supply [y,z], y [z,x], z [x,y]. For holes/curves replace outline by profile2d:
{"plane":"xy","units":"m","outer":{"start":[0,0],"segments":[{"kind":"line","end":[1,0]},
{"kind":"arc","via":[0.5,0.5],"end":[0,0]}]},"holes":[]}. Close every ring. For quadratic use control, for cubic
control1 and control2. For two-sided extrusion set origin_m in XYZ on the profile plane and add reverse_m.
Revolve: supply radii (equally spaced over part height) OR profile pairs [radius_m,absolute_height_m], NOT diameter.
For a hollow vessel add inner_profile from the raised floor to the lip, for a tube use thickness_m. Full turns
require part.revolve_axes; partial turns have angle_deg < 360 and optional center_m in the plane.
Loft sections are [height_m,width_m,depth_m]. Extents must match exactly, starting at zero. No auto-fit.
Advanced_loft sections use increasing height_m and profile2d with identical hole order. Sweep takes a local xy
profile2d centered about [0,0] or a linked profile; path has nodes with point_m and optional tangent_m, and a
normal for local x perpendicular to the first tangent. Use join=corner for sharp corners; omit duplicate seam nodes.
Sweep sections use at=0..1 by length, scale=[x,y], roll_deg. Modifiers use axis, optional range_m, fixed=both,
start, end or none. Preserve attachment faces. All final coordinates are in meters, minimum zero on every axis.
Booleans: name the feature, place linked tool by offset_m in local XYZ. Difference without tool needs bore:
mode through or blind, surface +z/-z etc., centers_m in the extrusion plane, diameter_m, positive margin_m,
depth_m only when blind. Set min_wall_m for residual material. Touching without volume never cuts a hole.
Use numbers or {"fraction":0.1,"of":"x"} for dimensions.
Copy no sample dimensions unless they fit. No code, file paths or input changes. Or return {"refusal":"reason"}."""


async def _generate_features(
    client: LLMClient | None, plan: FeaturePlan, request: dict[str, Any], part: dict[str, Any],
    trace: dict[str, Any],
) -> dict[str, Any]:
    built: list[Operation] = []
    fragments: dict[str, Any] = {}
    trace["features"] = fragments
    trace["model_calls"] = trace["attempts"]
    axes = request["part"]["revolve_axes"]
    changing_span = {"bend", "twist", "taper", "curve_deform", "union", "difference", "intersection"}
    deforming = any(op.op in changing_span or op.result == "instances" or op.op == "complete_half"
                    for op in plan.operations)
    for feature in plan.operations:
        spec = REGISTRY[feature.op]
        example = spec.example
        if "profile" in feature.inputs:
            example = {k: v for k, v in example.items() if k not in {"outline", "profile2d"}}
        if "tool" in feature.inputs:
            example = {k: v for k, v in example.items() if k != "bore"}
        task = {"prompt": request["prompt"], "part": request["part"], "feature": feature.model_dump(),
                "example_params": example, "needs_selector": spec.selector and "mask" not in feature.inputs,
                "previous": [
                    {k: v for k, v in op.model_dump(mode="json", exclude_none=True).items() if k != "params"}
                    | {"params": op.params.model_dump(mode="json", exclude_none=True,
                                                      include={"axis", "depth_m", "amount_m", "tag"})}
                    for op in built
                ]}
        fragment: dict[str, Any] = {}
        fragments[feature.id] = fragment

        def validate(payload: dict[str, Any]) -> dict[str, Any]:
            if set(payload) - {"params", "selector"}:
                raise ValueError(f"{feature.id}: cannot change feature identity or inputs")
            node = Operation.model_validate({**feature.model_dump(), **payload})
            if feature.op in ("revolve", "loft"):
                params = node.params.model_dump(mode="json", exclude_none=True)
                if feature.op == "revolve" and params.get("angle_deg", 360) == 360 and params["axis"] not in axes:
                    raise ValueError(f"{feature.id}.params.axis: allowed revolve axes: {axes}")
                [adjusted] = densify_operations(
                    [{"op": feature.op, **params}], part["size_m"], active_profile().tessellation,
                )
                node = node.model_copy(update={"params": node.params.model_copy(
                    update={"segments": adjusted["segments"]},
                )})
            recipe = validate_fragment([*built, node], part, deforming=deforming)
            if feature.id == plan.output:
                if feature.result == "instances" or feature.op == "complete_half":
                    recipe = recipe.model_copy(update={"transform": "translate_to_origin"})
                return build_recipe(recipe, part, require_solid=True)
            built.append(node)
            return node.model_dump(mode="json", exclude_none=True)

        try:
            result = await _generate_part_artifact(
                client, f"A2 Geometry {part['id']}:{feature.id}", _FRAGMENT, task, 65_536,
                "feature", fragment, validate, subject=f"feature {feature.id!r}",
                schema=fragment_schema(feature, axes),
            )
        finally:
            # The first call per feature is planned work, not a retry.
            trace["model_calls"] += fragment["attempts"]
            trace["attempts"] += max(0, fragment["attempts"] - 1)
            trace["validation_errors"].extend(fragment["validation_errors"])
            fragment.pop("rejected_payloads", None)
    return result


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
    if part.get("detail"):
        request["secondary_pass"] = "Build the base only. Leave part.detail to the later local edits."
    sizes = request["part"]["extent_m"]
    revolve_axes = [axis for axis, u, v in ("xyz", "yzx", "zxy") if abs(sizes[u] - sizes[v]) <= 1e-9]
    request["part"]["revolve_axes"] = revolve_axes
    request["features"] = {
        op: {"inputs": spec.inputs, "optional": spec.optional, "result": spec.result}
        for op, spec in REGISTRY.items()
        if "build_primary" in spec.passes
    }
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

    feature_plan: FeaturePlan | None = None

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal feature_plan
        if payload.get("method") == "features":
            proposed = FeaturePlan.model_validate(payload)
            if proposed.part != part_id:
                raise ValueError(f"feature plan must target {part_id!r}")
            check_graph(proposed.operations, proposed.output)
            if any(node.op not in request["features"] for node in proposed.operations):
                raise ValueError("feature plan uses unavailable operations")
            feature_plan = proposed
            return payload
        if payload.get("method") == "recipe":
            raise ValueError("use method 'features' to plan the links before supplying parameters")
        return _validate_geometry(payload, part)

    result = await _generate_part_artifact(
        client, f"A2 Geometry {part_id}", _GEOMETRY, request, 65_536, "geometry", trace,
        validate, schema=geometry_schema(part_id, revolve_axes=revolve_axes),
    )
    if feature_plan is not None:
        result = await _generate_features(client, feature_plan, request, part, trace)
    trace["method"] = result["method"]
    trace["triangles"] = triangle_count(result)
    trace["vertices"] = len(result["vertices_m"]) * (len(result["instances"]) if "instances" in result else 1)
    return result


_DETAIL = """Size only this local feature in metres. Never replace the part or supply a mesh.
Return size_m (depth, pad height or bevel amount), width_m and length_m of ONE element in u and v,
center_uv_m:[u,v] of the group relative to origin_m, count and pitch_m along u (0 for a single groove).
Ribs stand in a recessed field; leave one gap all around. Keep the entire footprint inside the outline.
For bevel use count 1, pitch_m 0 and the region spans; it follows the perimeter or the specified groove.
keepout_m is the minimum material and seam clearance, at least 0.00001. Respect the brief exactly."""


async def refine_assembly_part(
    client: LLMClient | None, plan: dict[str, Any], part_id: str, meshes: dict[str, dict[str, Any]],
    primary: dict[str, Any], trace: dict[str, Any],
) -> dict[str, Any]:
    validated = AssemblyPlan.model_validate(plan)
    part = next(p for p in validated.parts if p.id == part_id)
    placements = parse_joint_placements(primary["settings"], validated)
    brief = briefs_from_plan(plan)[part_id]
    locks = {item.id: PrimaryLock.model_validate(primary["acceptance"]["locks"][item.id])
             for item in validated.instances if item.part == part_id}
    base = meshes[part_id]
    branch = Branch.primary(base)
    ledger = DetailLedger(planned=[item.id for item in part.detail])
    maps = []
    trace.update(plans=[], requests={}, model_calls=0)
    neighbours = _part_input(plan, part_id)["interfaces"]

    def verify(candidate: Branch) -> str | None:
        data: dict[str, Any] = {"vertices_m": candidate.solid.vertices, "faces": candidate.solid.faces}
        if candidate.placements:
            data["instances"] = candidate.placements
        scene = compose(validated, placements, {**meshes, part_id: data})
        for instance in scene.instances:
            if instance.part != part_id:
                continue
            lock = locks[instance.id]
            placed = placed_world(data, instance, instance.id)
            placed.labels[:] = (candidate.solid.labels * len(candidate.placements)
                                if candidate.placements else candidate.solid.labels)
            if any(abs(a-b) > lock.max_deviation_m for pair, ref in zip(placed.bounds(), lock.bounds_m)
                   for a, b in zip(pair, ref)):
                return f"{instance.id}: bounds moved"
            violations = accept_primary(placed, brief, lock)
            if violations:
                return "; ".join(v.detail for v in violations)
        return None

    for item in order_plans(list(part.detail)):
        missing = [key for key in item.depends_on if key not in ledger.geometry]
        if missing:
            ledger.refuse(item.id, item.priority, f"unbuilt dependencies: {missing}")
            continue
        attempt: dict[str, Any] = {}
        trace["requests"][item.id] = attempt
        try:
            view = local_view(branch.solid, item, part)
            if branch.placements:
                view["applies_to_copies"] = len(branch.placements)
            request = {"feature": item.model_dump(mode="json"), "region": view,
                       "adjacent_parts": neighbours[:8]}
            answer = await _generate_part_artifact(
                client, f"Detail {part_id}/{item.id}", _DETAIL, request, 2048, "detail", attempt,
                lambda value: Dimensions.model_validate(value).model_dump(), subject=f"detail {item.id}",
                schema=with_refusal(Dimensions.model_json_schema()),
            )
            patch: Patch = plan_patch(item, view, Dimensions.model_validate(answer))
        except (ValueError, GenerativeError) as exc:
            ledger.refuse(item.id, item.priority, str(exc))
            continue
        finally:
            trace["model_calls"] += attempt.get("attempts", 0)
        record = patch.model_dump(mode="json")
        trace["plans"].append(record)
        branch, ledger = apply_plan(branch, [patch], lambda b, p: edit(b, p, part), verify, ledger=ledger)
        if patch.id in ledger.deferred:
            maps.append(record)
    trace.update(ledger=ledger.model_dump(), measurements=branch.metrics)
    if ledger.required_failed:
        raise GenerativeError(f"{part_id}: required detail failed: {ledger.required_failed}")
    return {"part_id": part_id, "geometry": branch.geometry(base), "maps": maps, "ledger": trace["ledger"]}


def material_inputs(part: dict[str, Any], geometry: dict[str, Any]) -> dict[str, Any]:
    """The same part-local inputs govern material generation and reuse."""
    operations = geometry.get("operations", [])
    if "recipe" in geometry:
        operations = [{"op": step["op"], **step["params"]} for step in geometry["recipe"]["operations"]]
    detail = geometry.get("details", {}).get("plans", [])
    return {
        "part": {key: part[key] for key in ("id", "purpose", "size_m", "up", "front", "surface") if key in part},
        **({"built_relief": [p["id"] for p in detail]} if detail else {}),
        "geometry": {"method": geometry["method"], "operations": [
            {key: step[key] for key in ("op", "axis", "amount", "amount_m", "tag") if key in step}
            for step in operations
        ]},
    }


def geometry_still_fits(part: dict[str, Any], previous: dict[str, Any], mesh: dict[str, Any]) -> bool:
    """A placement edit can reuse a solid if its own active contacts still fit."""
    if any(part[key] != previous[key] for key in ("purpose", "size_m", "up", "front")):
        return False
    if part["anchors"] == previous["anchors"]:
        return True
    if "recipe" in mesh:
        # A near_anchor selector can change meaning even if the old solid still fits.
        return False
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
        "prompt": part["surface"]["description"] if part.get("surface") else prompt,
        "object": plan["name"],
        **material_inputs(part, geometry),
    }
    if maps := trace.get("maps"):
        request["maps"] = maps
    if "built_relief" in request:
        request["relief_rule"] = "Never duplicate built_relief in a texture or normal map."

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        if set(payload) != {"part", "material"} or payload["part"] != part_id:
            raise ValueError(f"expected only material and part={part_id!r}")
        material = parse_part_material(payload["material"])
        if material.texture and material.texture.relief_m and "built_relief" in request:
            micro = [p for p in request.get("maps", ()) if p["impact"] == "micro"]
            if not micro or material.texture.relief_m > max(p["size_m"] for p in micro):
                raise ValueError("relief already built in geometry; only deferred micro relief is allowed")
        return material.to_dict()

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
    *, prompt: str, axis_constraints: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Ask the model for joint rolls, solve the scene and retry invalid placements."""
    validated = AssemblyPlan.model_validate(plan)
    _check_geometry_matches_plan(validated, geometries)
    check_triangle_budget({part: triangle_count(mesh) for part, mesh in geometries.items()}, validated.instances)
    request: dict[str, Any] = {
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

    constraints = [_AxisIntent.model_validate(item) for item in axis_constraints or ()]
    if constraints:
        request["axis_constraints"] = axis_constraints
    conflict = None

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal conflict
        placements = parse_joint_placements(payload, validated)
        try:
            composition = compose(validated, placements, geometries)
            if constraints:
                _check_placed_axes(validated, composition, constraints)
        except PlacementConflict as exc:
            conflict = {
                "instances": list(exc.instances), "diagnostic": str(exc), "bounds_m": exc.bounds,
                **({"axis_constraints": axis_constraints} if constraints else {}),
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
        vertices = list(points(geometry)) if "instances" in geometry else geometry["vertices_m"]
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
            if payload is not None and last_payload is not None:
                # A reply that only rewords its prose or renames an anchor has not
                # changed the structure that failed, so another identical prompt
                # cannot help. Compare structure, not bytes.
                if structure_digest(payload, []) == structure_digest(last_payload, []):
                    label = subject or f"part {request['part']['id']!r}"
                    raise GenerativeError(
                        f"{label} repeated the same rejected {kind} without changing its "
                        f"structure: {diagnostic}"
                    ) from exc
                if payload == last_payload:
                    label = subject or f"part {request['part']['id']!r}"
                    raise GenerativeError(
                        f"{label} repeated the same rejected {kind} verbatim: {diagnostic}"
                    ) from exc
            if attempt == 3:
                label = subject or f"part {request['part']['id']!r}"
                raise GenerativeError(f"{label} failed after {attempt} attempts: {diagnostic}") from exc
            last_payload = payload
            correction = []
            if payload is not None and not isinstance(exc, _ProfileContactError):
                previous = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                if len(previous) <= 4096:
                    correction.append({"role": "assistant", "content": previous})
            correction.append({"role": "user", "content": f"Invalid {kind}: {diagnostic}. Correct only the {kind}."})

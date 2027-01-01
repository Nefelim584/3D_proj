"""LLM decomposition and isolated modeling briefs for the assembly DAG."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from .assembly import AssemblyPlan
from .assembly_budget import (
    DIRECT_LIMIT,
    PROCEDURAL_LIMIT,
    REVOLVE_LIMIT,
    RING_SEGMENTS,
    check_triangle_budget,
    procedural_limit,
    revolve_profile_limit,
)
from .assembly_form import check_primary_form, check_transverse_symmetry, failing, requires_asymmetry
from .assembly_limits import check_prompt_budget
from .assembly_measurements import MeasuredAssemblyClient
from .assembly_preview import preview_layout
from .assembly_repair import structure_digest
from .assembly_schema import fragment_schema, geometry_schema, placements_schema, with_refusal
from .composition import (
    Composition,
    PlacementConflict,
    compose,
    joint_roll_frames,
    parse_joint_placements,
    suggest_joint_rolls,
)
from .detail_mesh import Branch, Dimensions, Patch, edit, local_view, plan_patch
from .detail_plan import DetailLedger, apply_plan, order_plans
from .generative import GenerativeError
from .geometry_recipe import (
    REGISTRY,
    Feature,
    FeaturePlan,
    Operation,
    RecipeBuild,
    build_recipe,
    check_graph,
    finalize_recipe,
    validate_fragment,
)
from .instance_geometry import points, triangle_count
from .llm_clients import LLMClient, llm_max_tokens, llm_seed_offset, llm_thinking
from .mesh_spec import fit_solid_to_unit_box, validate_part_anchors, validate_solid_mesh
from .part_materials import (
    has_explicit_material,
    has_natural_surface_pattern,
    parse_part_material,
    part_material_schema,
)
from .part_operations import (
    build_part_operations,
    densify_operations,
    prepare_assembly_operations,
    tessellation_provenance,
)
from .primary_acceptance import PrimaryLock, accept_primary, briefs_from_plan, placed_world
from .quality_profile import BudgetExceeded, active_profile
from .tracing import trace_completion
from .wire_json import decode_json_object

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
as a key with a note, or return {} for no anchors. Do not return meshes, procedural code, materials or transforms."""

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
Inputs are earlier operation IDs, never part IDs or result types. First operation: inputs {}.
For extrude or sweep use {} unless you already declared a profile node. Supply the outline later in parameters.
Omit array.surface except for scatter on an earlier body. Apply booleans BEFORE array: instances cannot be
unioned with a body. Use the available features in the request. You will supply parameters in meters separately.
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
  Each section is [height,width,depth] as normalized fractions in (0,1] (NOT metres; 1.0 = full extent_m on
  that axis, so a straight cylinder/rod is [[0,1,1],[1,1,1]] and a smooth taper scales width and depth
  proportionally). Start at height 0, finish at 1. Power 2 is elliptical, up to 8 is squarer.
  Omit "wave" for smooth/straight bodies; add "wave" ONLY for explicitly pleated, fluted, or corrugated surfaces.
  For both revolve and loft choose the length axis, use 8,12,16,24,32,48 or 64 segments and obey mesh_budget.
  Keep full width at a side attachment. Do not approximate round parts with boxes.
- Rectangular or profiled section: {"op":"extrude","axis":"x","outline":[[0,0],[1,0],[1,1],[0,1]]}.
  Use normalized coordinates in [0,1] (NOT metres; a plain rectangle is [[0,0],[1,0],[1,1],[0,1]]).
  Choose axis as the direction of CONSTANT section; the 2D outline draws the silhouette in the OTHER two axes:
  * axis="x" (constant along X width): outline [u,v] = [Y_depth, Z_height] (side profile — use for shapes profiled
    front-to-back along Y and height Z, e.g. hammer head, backrest, side wedge).
  * axis="y" (constant along Y depth): outline [u,v] = [Z_height, X_width] (front profile — NOTE: u is Z height,
    v is X left-right width; do NOT use axis="y" for a front-to-back Y-Z profile; keep X symmetric unless needed).
  * axis="z" (constant along Z height): outline [u,v] = [X_width, Y_depth] (top-down plan profile).
  Draw a closed 2D perimeter of >=3 distinct non-collinear corners spanning BOTH u and v (never all points on one
  line such as v=0, never repeat the starting corner at the end, no crossing edges).
  For convex outlines optionally round cap edges with "edge":{"op":"round","amount":0.04,"steps":4}
  NEXT TO base, or use bevel with amount and no steps. Amount is a fraction. Round steps: 2 to 8.
- Curves: {"op":"curve_extrude","axis":"y","start":[u,v],"curves":[[[u1,v1],[u2,v2],[end_u,end_v]]],"steps":6}.
  Use 2–16 cubic segments with two controls and an endpoint, ending at start. Use 2–12 steps, at most 128 samples.
Optional top-level "mirror":"x" reflects the finished shape. All axes can be x, y or z; choose for this part.
Only for other shapes use {"part":"given ID","method":"mesh","vertices":[[x,y,z]],"faces":[[a,b,c]]}.
Do not add materials, transforms, filenames or code."""

_COMPOSITION = """Place the already designed parts of one object.
The plan fixes parts, sizes, local frames, instances, anchors and joints. Do not add, remove or reconnect anything.
Return only {"joints":[{"child":"instance_id","roll_deg":0}]} with exactly one entry per non-root instance.
Follow child_order exactly. Even a parent needs a placement unless it is the root.
If suggested_joints is supplied, prefer it: its estimated boxes do not overlap and it accounts for direct
axis constraints. Keep these angles together; changing one may cause an overlap elsewhere.
Use roll_frames: child_axes_at_zero_roll gives the directions of the child's local +X/+Y/+Z in its parent's
coordinates at roll 0. A positive angle follows the right-hand rule around positive_roll_axis in that same frame.
Use the part extents and actual construction to check the silhouette and orientation against the original request.
If axis_constraints are supplied, the final long axes must satisfy each relation after all joint rolls.
Use roll 0 when that pose already fits. Fractional angles in [-360,360] are allowed. A roll can turn projected
lengths in the joint plane, but cannot tilt the normal or change either anchor. Contact is allowed, overlap is not.
If the object cannot be assembled, return {"refusal":"specific reason"}."""

_MATERIAL = """Design the surface of ONLY the supplied part after geometry.
Use the assigned surface description. A painted or stained color overrides the natural substrate color.
When surface description gives only a color without a material (e.g. "blue" on a hammer head or metal frame),
infer the physical substrate from object and part_context (part_id, purpose, request_context): e.g. tool heads
and metal hardware are steel/metal — use anodized/blued/metallic finish (metallic 0.5-0.9, roughness 0.25-0.45)
or satin enamel (roughness 0.2-0.35), never chalky flat matte (metallic=0, roughness>=0.65).
Use high metallic for bare metal, zero for wood, fabric, stone, or matte paint/plastic.
Use request_context only to infer this part's physical role/substrate; never copy a finish from a different part.
If surface.visible_pattern is true OR the substrate is naturally textured (wood, stone, marble, brick, fabric,
leather — even when stained/tinted such as "red, wood"), ALWAYS generate a visible procedural texture instead
of texture:null (e.g. bands along the part's length axis for wood grain, weave for fabric, noise for stone).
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
Do not return code, image paths, preset names, geometry or parameters for other parts."""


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


class _SceneReading(BaseModel):
    """What the image shows, described without knowing what it was meant to be."""

    model_config = ConfigDict(extra="forbid")

    subject: _Text
    components: list[_Text] = Field(max_length=32)
    arrangement: _Text


class _SceneVerdict(BaseModel):
    """The second, independent check: does the reading match the intent?"""

    model_config = ConfigDict(extra="forbid")

    matches: bool = Field(strict=True)
    discrepancies: list[_Text] = Field(default_factory=list, max_length=12)
    unobservable: list[_Text] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _explains(self) -> _SceneVerdict:
        if not self.matches and not (self.discrepancies or self.unobservable):
            raise ValueError("a mismatch needs a concrete discrepancy or an unobservable property")
        if self.matches and (self.discrepancies or self.unobservable):
            raise ValueError("a matching verdict cannot also report a discrepancy")
        return self


class _LayoutReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observed_layout: _LayoutNote
    verdict: Literal["approve", "revise"]
    instances: list[_Text] = Field(max_length=48)
    diagnostic: _LayoutNote | None = None
    geometry_only: bool = Field(default=False, strict=True)
    axis_pairs: list[_AxisRelation | None] = Field(default_factory=list, max_length=12)


def _intent_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema["$defs"]["_AxisIntent"]["required"].extend(["first_contact", "second_contact"])
    schema["required"].append("axis_relations")
    return with_refusal(schema)


_PART_SCHEMA = _PartDesign.model_json_schema()
_REVOLVE_SECTION_REL_TOL = 0.05


def _section_circular(a: float, b: float) -> bool:
    """Whether two perpendicular extents are close enough for a circular revolve without oval distortion."""
    hi = max(a, b)
    return hi > 0 and abs(a - b) <= max(1e-9, _REVOLVE_SECTION_REL_TOL * hi)


def _revolve_axes_for(size_m: Sequence[float]) -> list[str]:
    sizes = dict(zip("xyz", size_m, strict=True))
    return [axis for axis, u, v in ("xyz", "yzx", "zxy") if _section_circular(sizes[u], sizes[v])]
_LAYOUT_INTENT_SCHEMA = _intent_schema(_LayoutIntent)
_LAYOUT_REVIEW_SCHEMA = with_refusal(_LayoutReview.model_json_schema())


async def _ask(
    client: LLMClient | None, name: str, prompt: str, request: dict[str, Any], max_bytes: int,
    *, correction: list[dict[str, Any]] | None = None, image: str | None = None,
    images: Sequence[str] | None = None,
    schema: dict[str, Any] | None = None, seed_offset: int = 0, thinking: bool | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    if client is None:
        raise GenerativeError("assembly requires an LLM provider")
    from .runtime_perf import (
        assert_no_dense_mesh_in_llm_payload,
        infer_llm_role,
        resolve_role_max_tokens,
    )

    if "prompt" in request:
        check_prompt_budget(request["prompt"])
    assert_no_dense_mesh_in_llm_payload(request)
    text = json.dumps(request, ensure_ascii=False, allow_nan=False)
    attached: list[str] = []
    if image is not None:
        attached.append(image)
    if images:
        attached.extend(images)
    user_content: Any = text if not attached else [
        {"type": "text", "text": text},
        *(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}}
            for img in attached
        ),
    ]
    response_format = None
    if schema is not None and getattr(client, "supports_json_schema", False):
        response_format = {"type": "json_schema", "json_schema": {"schema": schema}}
    retry = bool(correction or "repair" in request or "review_feedback" in request)
    effective_seed_offset = seed_offset if seed_offset > 0 else (1 if retry else 0)
    # Only escalate thinking=False -> True on an explicit in-call correction retry;
    # repair-round first attempts pass thinking=False deliberately and escalate on
    # attempt > 0 in the caller if their fast reply fails validation.
    effective_thinking = True if (correction and thinking is False) else thinking
    decision_scope = (
        client.decision(max_bytes, retry=retry) if isinstance(client, MeasuredAssemblyClient) else nullcontext()
    )
    resolved_role = role or infer_llm_role(name)
    role_token_cap = resolve_role_max_tokens(resolved_role, thinking=effective_thinking)
    with (
        decision_scope,
        llm_seed_offset(effective_seed_offset),
        llm_thinking(effective_thinking),
        llm_max_tokens(role_token_cap),
    ):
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
            role="critic",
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


_SCENE_READING = """Describe only what you can see in this image. Do not guess what the object was meant
to be, do not name materials you cannot see, and do not judge quality. Return only
{"subject":"what the object appears to be","components":["visible parts"],"arrangement":"how they sit"}."""

_SCENE_VERDICT = """You are given what the image was recognised as, and the intent it must satisfy.
Decide only whether the recognised scene is consistent with the intent. Use the reading as
the evidence; do not re-inspect the image, do not propose a redesign, and do not assume a
property the reading does not state. Return only {"matches":true,"discrepancies":[]} or
{"matches":false,"discrepancies":["concrete difference"],"unobservable":["property the view cannot show"]}.
A property you cannot observe is reported as unobservable, never as a pass."""


async def read_scene(
    client: LLMClient | None, image: str, trace: dict[str, Any],
) -> dict[str, Any]:
    """First independent pass: what is in the picture, with no intent supplied."""
    payload = await _ask(
        client, "A4 Scene Reading", _SCENE_READING, {}, 2048, image=image,
        schema=with_refusal(_SceneReading.model_json_schema()), role="critic",
    )
    try:
        reading = _SceneReading.model_validate(payload)
    except ValidationError as exc:
        raise GenerativeError(f"invalid scene reading: {_describe_validation(exc)}") from exc
    result = reading.model_dump(mode="json")
    trace["reading"] = result
    return result


async def verify_scene(
    client: LLMClient | None, intent: str, reading: dict[str, Any], trace: dict[str, Any],
) -> dict[str, Any]:
    """Second independent pass: does the recognised scene match the stated intent?

    The critic sees the reading and the intent, never the generator's own answers or a
    previous verdict, so agreement cannot be manufactured from the author's reasoning.
    """
    payload = await _ask(
        client, "A4 Scene Verdict", _SCENE_VERDICT,
        {"intent": intent, "recognised": reading}, 2048,
        schema=with_refusal(_SceneVerdict.model_json_schema()), role="critic",
    )
    try:
        verdict = _SceneVerdict.model_validate(payload)
    except ValidationError as exc:
        raise GenerativeError(f"invalid scene verdict: {_describe_validation(exc)}") from exc
    result = verdict.model_dump(mode="json")
    # Kept apart from the layout verdict this node already records.
    trace["scene_verdict"] = result
    return result


def _long_axes(plan: AssemblyPlan) -> dict[str, str | None]:
    axes: dict[str, str] = {}
    for part in plan.parts:
        longest = max(part.size_m)
        major = [axis for axis, extent in zip("xyz", part.size_m) if math.isclose(extent, longest)]
        if len(major) == 1:
            axes[part.id] = major[0]
    return {instance.id: axes.get(instance.part) for instance in plan.instances}


def _joint_axes(
    frames: dict[str, dict[str, Any]], first: str, second: str,
) -> tuple[str, str, str, str] | None:
    """Return each direct endpoint's normal axis in its own local frame, parent first."""
    if first in frames and frames[first]["parent"] == second:
        first, second = second, first
    frame = frames.get(second)
    if frame is None or frame["parent"] != first:
        return None
    normal = frame["positive_roll_axis"][1]
    other = next(axis for axis, world in frame["child_axes_at_zero_roll"].items() if world[1] == normal)
    return first, second, normal, other


def _resolve_inferred_contacts(
    plan: AssemblyPlan, frames: dict[str, dict[str, Any]], pairs: list[_AxisIntent],
) -> list[_AxisIntent]:
    """Disambiguate a planner's side/side guess when the joint already forms a T."""
    axes = _long_axes(plan)
    resolved = pairs
    for index, pair in enumerate(pairs):
        if pair.relation != "perpendicular" or pair.first_contact != "side" or pair.second_contact != "side":
            continue
        joint = _joint_axes(frames, pair.first, pair.second)
        if joint is None:
            continue
        parent, child, normal, other = joint
        if axes[parent] is None or axes[child] is None:
            continue
        # Exactly one long axis follows the joint normal: perpendicular at every roll.
        # If both follow it, the angle itself is wrong and needs a real plan repair.
        if (axes[parent] == normal) == (axes[child] == other):
            continue
        stem = parent if axes[parent] == normal else child
        field = "first_contact" if pair.first == stem else "second_contact"
        if resolved is pairs:
            resolved = pairs.copy()
        resolved[index] = pair.model_copy(update={field: "end"})
    return resolved


def _relations_hold(
    assignment: Mapping[str, str],
    resolved: list[tuple[_AxisIntent, str, str, str, str]],
    design_of: Mapping[str, str],
) -> bool:
    """Check the relations whose two designs already have an assigned axis."""
    for pair, parent, child, roll_axis, child_normal in resolved:
        parent_axis = assignment.get(design_of[parent])
        child_axis = assignment.get(design_of[child])
        if parent_axis is None or child_axis is None:
            continue
        parent_locked = parent_axis == roll_axis
        child_locked = child_axis == child_normal
        if pair.relation == "perpendicular" and parent_locked and child_locked:
            return False
        if pair.relation == "parallel" and parent_locked != child_locked:
            return False
    return True


def _solve_axes(
    order: list[str],
    options: Mapping[str, list[str]],
    resolved: list[tuple[_AxisIntent, str, str, str, str]],
    design_of: Mapping[str, str],
    current: Mapping[str, str | None],
) -> dict[str, str] | None:
    """One long axis per design satisfying every contact and every relation.

    A design's present axis is tried first: moving a face that was never wrong
    would send the model after a conflict the plan does not have.
    """
    # An already valid plan is returned untouched. Searching first let a sibling's
    # axis stand in for this design's and reported a move nobody needed.
    present: dict[str, str] = {}
    for design in order:
        chosen = current.get(design)
        if chosen is None or chosen not in options[design]:
            break
        present[design] = chosen
    else:
        if _relations_hold(present, resolved, design_of):
            return present

    assignment: dict[str, str] = {}

    def order_for(design: str) -> list[str]:
        preferred = current.get(design)
        candidates = options[design]
        if preferred in candidates:
            return [preferred, *(axis for axis in candidates if axis != preferred)]
        return list(candidates)

    def walk(index: int) -> dict[str, str] | None:
        if index == len(order):
            return dict(assignment)
        design = order[index]
        for axis in order_for(design):
            assignment[design] = axis
            if _relations_hold(assignment, resolved, design_of):
                found = walk(index + 1)
                if found is not None:
                    return found
        assignment.pop(design, None)
        return None

    return walk(0)


def _locked_axis_conflict(
    plan: AssemblyPlan, frames: dict[str, dict[str, Any]], pairs: list[_AxisIntent],
) -> tuple[tuple[str, str], str] | None:
    """Prove a direct joint cannot reach a requested axis or contact at any roll."""
    if not pairs:
        return None
    by_instance = _long_axes(plan)
    parts = {part.id: part for part in plan.parts}
    designs = {instance.id: parts[instance.part] for instance in plan.instances}
    design_of = {instance.id: designs[instance.id].id for instance in plan.instances}
    resolved: list[tuple[_AxisIntent, str, str, str, str]] = []
    # design id -> instance -> list of (normal, contact, neighbor instance, pair)
    demands: dict[str, dict[str, list[tuple[str, str, str, _AxisIntent]]]] = {}
    for pair in pairs:
        parent, child = pair.first, pair.second
        if parent not in by_instance or child not in by_instance:
            return (parent, child), f"Keep both constrained instance IDs {parent} and {child} in the plan"
        joint = _joint_axes(frames, parent, child)
        if joint is None:
            continue
        parent, child, roll_axis, child_normal = joint
        resolved.append((pair, parent, child, roll_axis, child_normal))
        for instance, normal in ((parent, roll_axis), (child, child_normal)):
            contact = pair.first_contact if instance == pair.first else pair.second_contact
            if contact == "any":
                continue
            neighbor = pair.second if instance == pair.first else pair.first
            entry = demands.setdefault(design_of[instance], {}).setdefault(instance, [])
            entry.append((normal, contact, neighbor, pair))

    # Every design in a resolved pair joins the solver, including one whose
    # contacts are all "any": its axis still has to honour the relation.
    order: list[str] = []
    for _, parent, child, _, _ in resolved:
        for instance in (parent, child):
            design_id = design_of[instance]
            if design_id not in order:
                order.append(design_id)
    options: dict[str, list[str]] = {}
    for design_id in order:
        required = [demand for entry in demands.get(design_id, {}).values() for demand in entry]
        options[design_id] = [
            candidate for candidate in "xyz"
            if all((candidate == normal) == (contact == "end") for normal, contact, _, _ in required)
        ]
    current_axes = {design_of[instance]: axis for instance, axis in by_instance.items() if axis is not None}
    instances_of: dict[str, list[str]] = {}
    for item in plan.instances:
        instances_of.setdefault(design_of[item.id], []).append(item.id)

    solution = _solve_axes(order, options, resolved, design_of, current_axes) if all(options.values()) else None
    if solution is not None:
        advice: list[tuple[_AxisIntent, str]] = []
        unrelated: list[str] = []
        for design_id in order:
            target = solution[design_id]
            axis = current_axes.get(design_id)
            if axis is None or axis == target:
                continue
            required = [demand for entry in demands.get(design_id, {}).values() for demand in entry]
            size = list(designs[instances_of[design_id][0]].size_m)
            source, destination = "xyz".index(axis), "xyz".index(target)
            size[source], size[destination] = size[destination], size[source]
            if required:
                named = " and ".join(
                    dict.fromkeys(
                        f"{neighbor} at its {contact} along {normal}"
                        for normal, contact, neighbor, _ in required
                    )
                )
                advice.append((required[0][3], (
                    f"{design_id} must meet its neighbors at {named}. Its longest extent is {axis}, and with "
                    f"this face use size_m={size} (length along {target})."
                )))
            else:
                # Only relations constrain this design. Its size must move too, or
                # the advice satisfies one part and breaks the relation.
                unrelated.append(f"{design_id} use size_m={size} (length along {target})")
        if unrelated:
            advice.append((resolved[0][0], " ".join(f"{text}." for text in unrelated)))
        if advice:
            pair = advice[0][0]
            relation = (
                f" keep the two long axes {pair.relation}."
                if len(advice) == 1 and not unrelated else ""
            )
            return (pair.first, pair.second), (
                " ".join(text for _, text in advice)
                + f" Change size_m or the contact face;{relation} Joint roll cannot move a contact face."
            )

    # Unsatisfiable: report every blocked design in one reply. Returning at the
    # first one made the model repair serially and exhaust its attempts before the
    # size advice was ever reached.
    infeasible = [design_id for design_id in order if not options[design_id]]
    if infeasible:
        # Pick the polarity the relations actually admit, not the majority vote.
        # Voting named "end" for an all-perpendicular cluster, where two "end"
        # contacts force both long axes onto the same normal and perpendicularity
        # then cannot hold: the advice was unsatisfiable, so retrying could not win.
        # A polarity is admissible only when some axis assignment satisfies the
        # whole set under it, which is exactly what the solver answers.
        agreed = "none"
        for candidate in ("side", "end"):
            probed = {
                design_id: [
                    (normal, candidate) for normal, _, _, _ in
                    (demand for entry in demands.get(design_id, {}).values() for demand in entry)
                ]
                for design_id in order
            }
            probe_options = {
                design_id: [
                    axis for axis in "xyz"
                    if all((axis == normal) == (contact == "end") for normal, contact in probed[design_id])
                ]
                for design_id in order
            }
            if all(probe_options.values()) and _solve_axes(
                order, probe_options, resolved, design_of, {},
            ) is not None:
                agreed = candidate
                break
        blocked: list[tuple[tuple[str, str], str]] = []
        for design_id in infeasible:
            required = [demand for entry in demands.get(design_id, {}).values() for demand in entry]
            named = " and ".join(
                dict.fromkeys(
                    f"{neighbor} at its {contact} along {normal}"
                    for normal, contact, neighbor, _ in required
                )
            )
            pair = required[0][3]
            normals = {normal for normal, _, _, _ in required}
            if len(normals) == 1 and len(required) > 1:
                neighbors = " and ".join(dict.fromkeys(neighbor for _, _, neighbor, _ in required))
                blocked.append(((pair.first, pair.second), (
                    f"{design_id} cannot meet its neighbors at {named}: every one of its contacts is on the "
                    f"same {normals.pop()} face, so its single longest extent cannot be both along and across "
                    f"it. Make all {len(required)} contacts {agreed} ({neighbors}), or attach one of those "
                    "joints to a different face. Joint roll cannot move a contact face."
                )))
            else:
                blocked.append(((pair.first, pair.second), (
                    f"{design_id} cannot meet its neighbors at {named}: no single size_m satisfies every "
                    f"contact at once. Make those contacts agree ({agreed}), or attach one of the joints to "
                    "a different face. Joint roll cannot move a contact face."
                )))
        if blocked:
            return blocked[0][0], " ".join(text for _, text in blocked)

    # No assignment exists, but every design has at least one feasible axis: the
    # relations alone make the set impossible. Falling through to the loop below
    # tested only the plan's *current* axes, so a set that the solver had already
    # proved unsatisfiable was accepted with None.
    if solution is None and all(options.values()):
        clauses = []
        for pair, parent, child, roll_axis, child_normal in resolved:
            parent_axis = current_axes.get(design_of[parent])
            child_axis = current_axes.get(design_of[child])
            if parent_axis is None or child_axis is None:
                continue
            clauses.append(
                f"{parent} and {child} must be {pair.relation}, but their contacts force both long axes "
                f"along {roll_axis}/{child_normal}"
            )
        detail = "; ".join(dict.fromkeys(clauses)) or "the requested contacts and relations disagree"
        return (resolved[0][1], resolved[0][2]), (
            f"No size_m assignment satisfies every contact and relation at once: {detail}. "
            "Change one contact face, make the contacts of a part agree, or change the relation. "
            "Joint roll cannot move a contact face."
        )

    for pair, parent, child, roll_axis, child_normal in resolved:
        parent_axis, child_axis = by_instance[parent], by_instance[child]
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
    return {"object": {"name": plan["name"], "size_m": plan["size_m"]},
            "part": {key: value for key, value in parts[part_id].items() if key != "surface"},
            "instances": own_instances, "interfaces": interfaces}


def _geometry_input(plan: dict[str, Any], part_id: str) -> dict[str, Any]:
    """The local subset a part's own mesh is built from.

    A neighbor's extents or anchor naming shape the pose and the joint roll, not
    this mesh, so a repair that resizes a neighbor alone must reuse this geometry.
    """
    parts = {p["id"]: p for p in plan["parts"]}
    instance_map = {i["id"]: i["part"] for i in plan["instances"]}
    contacts = []
    for joint in plan["joints"]:
        for side in ("parent", "child"):
            local = joint[side]
            if instance_map[local["instance"]] != part_id:
                continue
            # Only this side of the joint: the neighbor's anchor names a point on the
            # neighbor, so it moves poses, not this mesh.
            contacts.append({"side": side, "instance": local["instance"], "anchor": local["anchor"]})
    return {
        "part": {key: value for key, value in parts[part_id].items() if key != "surface"},
        "instances": [instance for instance, part in instance_map.items() if part == part_id],
        "contacts": contacts,
    }


async def design_assembly_part(client: LLMClient | None, plan: dict[str, Any], part_id: str) -> dict[str, Any]:
    request = _part_input(plan, part_id)
    payload = await _ask(
        client, f"A1 Part {part_id}", _PART, request, 8192, schema=_PART_SCHEMA, thinking=False, role="operation",
    )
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


#: The decision names an approach in its own vocabulary; the geometry payload names
#: the executor that realises it. Only listed pairs are interchangeable.
_METHOD_EXECUTORS: dict[str, frozenset[str]] = {
    # An extrusion is a constant cross-section, so a straight mesh realises the same
    # form; every other approach is a shape a box cannot stand in for.
    "extrude": frozenset({"procedural", "mesh"}),
    "revolve": frozenset({"procedural"}),
    "loft": frozenset({"procedural"}),
    "sweep": frozenset({"procedural", "features"}),
    "bend": frozenset({"procedural", "features"}),
    "sculpt": frozenset({"procedural", "features"}),
    "mesh": frozenset({"mesh"}),
}


def _method_mismatch(
    decided: str | None, payload: dict[str, Any], *, plan: FeaturePlan | None = None,
) -> str | None:
    """Why this payload does not realise the chosen approach, or ``None``.

    A chosen approach is a requirement, not a hint: a model that answers an
    ``extrude`` box for a body decided as ``revolve`` has not built the design, and
    accepting the mesh would silently replace the decided form. A feature graph is
    checked on its first operation, because that is the operation that creates the
    body the rest of the graph edits.
    """
    if decided is None:
        return None
    allowed = _METHOD_EXECUTORS.get(decided)
    if allowed is None:
        return None
    executor = "features" if plan is not None else payload.get("method")
    if executor == "features":
        # A feature graph realises whatever its opening operation builds. That
        # operation must be the decided one (or, for an extrusion, an equivalent
        # one), otherwise the graph makes a different body under the same name.
        first = plan.operations[0].op if plan is not None and plan.operations else None
        equivalent = {"extrude": {"extrude", "revolve"}, "revolve": {"revolve"},
                      "loft": {"loft"}, "sweep": {"sweep", "bend"}, "bend": {"bend", "sweep"},
                      "sculpt": {"sculpt", "displace"}, "mesh": {"extrude", "revolve", "loft", "sweep"}}
        if first not in equivalent.get(decided, {decided}):
            return (f"the design was decided as {decided!r}, but the feature graph opens with "
                    f"{first!r}; start from {decided} or change the approach")
        return None
    if executor not in allowed:
        return (f"the design was decided as {decided!r}, which needs {sorted(allowed)}, "
                f"but the geometry is {executor!r}")
    if decided in ("revolve", "loft", "sweep", "bend", "sculpt") and executor == "procedural":
        base = payload.get("base")
        operation = base.get("op") if isinstance(base, dict) else None
        if operation != decided:
            return (f"the design was decided as {decided!r}, but the base operation is {operation!r}; "
                    f"change the approach or return a {decided} operation")
    return None


def _validate_geometry(
    payload: dict[str, Any], part: dict[str, Any], *, decided_method: str | None = None,
) -> dict[str, Any]:
    if payload.get("part") != part["id"]:
        raise ValueError(f"geometry must target part {part['id']!r}")
    mismatch = _method_mismatch(decided_method, payload)
    if mismatch is not None:
        # Raised as a validation error, not a terminal failure: the retry prompt
        # carries it, so the next answer is a local change of approach.
        raise ValueError(mismatch)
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
            if len(section) == 2 and not _section_circular(section[0], section[1]):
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
            if not _section_circular(sizes[section[0]], sizes[section[1]]):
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
    fragments: dict[str, Any] = {}
    trace["features"] = fragments
    trace["model_calls"] = trace["attempts"]
    # One build for the whole graph: each accepted operation is executed once, and
    # the node whose parameters remove a contact plane is the node told about it.
    build = RecipeBuild(part)
    executed: dict[str, Any] = {}
    trace["interface_checks"] = executed
    try:
        return await _generate_feature_fragments(
            client, plan, request, part, trace, fragments, build, executed, request["part"]["revolve_axes"],
        )
    finally:
        # Recorded even when a fragment is refused: the graph's cost is the work
        # actually executed, not a claim about the whole plan.
        trace["feature_builds"] = build.executions


async def _generate_feature_fragments(
    client: LLMClient | None, plan: FeaturePlan, request: dict[str, Any], part: dict[str, Any],
    trace: dict[str, Any], fragments: dict[str, Any], build: RecipeBuild, executed: dict[str, Any],
    axes: list[str],
) -> dict[str, Any]:
    built: list[Operation] = []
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
            final = feature.id == plan.output
            try:
                recipe = validate_fragment([*built, node], part, deforming=deforming, build=build, final=final)
                if final:
                    if feature.result == "instances" or feature.op == "complete_half":
                        recipe = recipe.model_copy(update={"transform": "translate_to_origin"})
                    return finalize_recipe(build, recipe, part)
            except (ValueError, GenerativeError):
                # A refused fragment is rebuilt from the accepted prefix on its next
                # attempt; appending it first would duplicate its ID in that prefix.
                build.forget(feature.id)
                raise
            built.append(node)
            executed[feature.id] = build.interfaces.get(feature.id) or {"status": "not_a_body"}
            return node.model_dump(mode="json", exclude_none=True)

        try:
            result = await _generate_part_artifact(
                client, f"A2 Geometry {part['id']}:{feature.id}", _FRAGMENT, task, 65_536,
                "feature", fragment, validate, subject=f"feature {feature.id!r}",
                schema=fragment_schema(feature, axes, allow_refusal=False), thinking=False,
            )
        finally:
            # The first call per feature is planned work, not a retry.
            trace["model_calls"] += fragment["attempts"]
            trace["attempts"] += max(0, fragment["attempts"] - 1)
            trace["validation_errors"].extend(fragment["validation_errors"])
            fragment.pop("rejected_payloads", None)
    return result


class _InstanceUnionError(ValueError):
    """The graph tries to fuse independent copies with a solid."""


def _feature_wiring(proposed: FeaturePlan) -> FeaturePlan:
    """Resolve named sketches in A2 only. The model still has to draw and validate each one."""
    declared = {node.id for node in proposed.operations}
    sketches: dict[str, Feature] = {}
    # Which nodes produce copies is a property of the graph, not of the order it
    # was written in: a union that names "instances" is the same mistake whether the
    # array appears above or below it. Collect first, then judge every union.
    copies = {node.id for node in proposed.operations
              if REGISTRY.get(node.op) is not None and REGISTRY[node.op].result == "instances"}
    for node in proposed.operations:
        if node.op == "union":
            for ref in node.inputs.values():
                if ref in copies or (ref == "instances" and ref not in declared):
                    raise _InstanceUnionError(
                        f"{node.id}: union requires two bodies, not instances from {', '.join(sorted(copies))}. "
                        "Finish all booleans before making copies. For separate items the assembly planner "
                        "must split the design into individual pieces."
                    )
        spec = REGISTRY.get(node.op)
        if spec is None:
            continue
        profile = node.inputs.get("profile")
        if (profile and spec.optional == "profile" and profile not in declared
                and profile not in sketches and profile != proposed.part):
            sketches[profile] = Feature(id=profile, op="profile", inputs={}, result="profile")
    if sketches:
        # Keep shared sketches shared and enforce the node budget on the expanded graph.
        proposed = FeaturePlan(part=proposed.part, method=proposed.method, output=proposed.output,
                               operations=[*sketches.values(), *proposed.operations])
    check_graph(proposed.operations, proposed.output)
    return proposed


async def generate_assembly_part(
    client: LLMClient | None, plan: dict[str, Any], part_id: str, trace: dict[str, Any],
    *, prompt: str, review_feedback: str | None = None, repair: Mapping[str, Any] | None = None,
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
    revolve_axes = _revolve_axes_for(part["size_m"])
    request["part"]["revolve_axes"] = revolve_axes
    effective_method = part.get("shape_method")
    if effective_method == "revolve" and not revolve_axes:
        # When an oval/unequal cross-section prevents a circular revolve, use loft
        # (power=2) instead of deadlocking between decided_method='revolve' and empty revolve_axes.
        effective_method = "loft"
        request["decided_method"] = effective_method
        request["method_rule"] = (
            "This body has unequal transverse extents so a circular revolve cannot fit without distortion; "
            "build its smooth oval/turned section with 'loft' (power=2)."
        )
    elif effective_method:
        # The decided approach is a requirement: state it and say that a different
        # one is refused, so the first answer already tries to honour it.
        request["decided_method"] = effective_method
        request["method_rule"] = (
            f"This body was decided as {effective_method!r}. Build it with that approach; a different "
            "approach is rejected rather than accepted as a substitute."
        )
    request["features"] = {
        op: {"inputs": spec.inputs, "optional": spec.optional, "result": spec.result}
        for op, spec in REGISTRY.items()
        if "build_primary" in spec.passes
    }
    if review_feedback is not None:
        request["review_feedback"] = review_feedback
    if repair is not None:
        request["repair"] = dict(repair)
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
            # A feature graph is an executor, not an escape from the decided
            # approach: the graph itself has to realise the chosen form, so a
            # decided revolve cannot be satisfied by an array of extruded boxes.
            mismatch = _method_mismatch(effective_method, payload, plan=proposed)
            if mismatch is not None:
                raise ValueError(mismatch)
            proposed = _feature_wiring(proposed)
            if any(node.op not in request["features"] for node in proposed.operations):
                raise ValueError("feature plan uses unavailable operations")
            feature_plan = proposed
            return payload
        if payload.get("method") == "recipe":
            raise ValueError("use method 'features' to plan the links before supplying parameters")
        built = _validate_geometry(payload, part, decided_method=effective_method)
        # Catch unintended transverse X-asymmetry (e.g. a Y-Z side profile drawn inside
        # extrude(axis='y')) inside the in-node retry loop so the model corrects its axis immediately.
        sym = check_transverse_symmetry(
            part, built, brief=part.get("purpose"),
            asymmetry_needed=requires_asymmetry(None, part.get("purpose")),
        )
        if sym is not None and not sym.passed:
            raise ValueError(sym.detail)
        return built

    try:
        result = await _generate_part_artifact(
            client, f"A2 Geometry {part_id}", _GEOMETRY, request, 65_536, "geometry", trace,
            validate,
            schema=geometry_schema(
                part_id,
                revolve_axes=revolve_axes,
                decided_method=effective_method,
                allow_refusal=False,
            ),
            thinking=False,
        )
    except (GenerativeError, _InstanceUnionError) as exc:
        if isinstance(exc, _InstanceUnionError) or isinstance(exc.__cause__, _InstanceUnionError):
            cause = exc if isinstance(exc, _InstanceUnionError) else exc.__cause__
            trace["plan_conflict"] = {
                "source": "geometry", "instances": part_input["instances"],
                "diagnostic": f"Split {part_id} ({part['purpose']}). {cause}",
            }
            # Reraise as the agent error the executor reports, with the conflict as
            # its cause, so the orchestrator routes it to the planner.
            raise GenerativeError(f"split {part_id}: {cause}") from cause
        raise
    if feature_plan is not None:
        result = await _generate_features(client, feature_plan, request, part, trace)
    # FIX-10: the form is checked on the mesh that will be exported, not on the
    # brief. A box cannot pass as an asymmetric panel however it is described.
    form = check_primary_form(part, result, brief=part.get("purpose"),
                              asymmetry_needed=requires_asymmetry(None, part.get("purpose")))
    trace["form"] = [item.to_dict() for item in form]
    if failed := failing(form):
        trace["form_failure"] = failed[0].to_dict()
        trace["plan_conflict"] = {
            "source": "form",
            "geometry_only": True,
            "instances": part_input["instances"],
            "part_id": part_id,
            "diagnostic": f"{part_id}: {failed[0].name} failed: {failed[0].detail}",
            "expected": failed[0].name,
            "measured": {"detail": failed[0].detail, "form": trace["form"]},
            "tolerance": 0.001,
        }
        raise GenerativeError(f"{part_id}: {failed[0].name} failed: {failed[0].detail}")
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


_SURFACE_COLOR = """Choose only the colour for this one surface. Return {"color":"#rrggbb","reason":"..."}.
A colour stated in the requirement is given and must be copied exactly; do not reinterpret it
as a nearby shade. Do not choose roughness, metalness or a texture."""
_SURFACE_TEXTURE = """Choose only the surface character for this one surface, or none.
Return {"texture":null} or {"texture":{"pattern":PATTERN,"color":"#rrggbb","roughness":0.5,
"relief_m":0.0005}} where PATTERN is one of {"op":"noise","scale_m":[x,y,z]},
{"op":"bands","axis":"x","spacing_m":0.1,"distortion":0.0} or
{"op":"weave","axis":"z","spacing_m":0.1}. A pattern the request states is given; do not invent
one. Do not choose the base colour or the coating roughness."""
_SURFACE_FINISH = """Choose only the coating response for this one surface.
Return {"roughness":r,"metallic":m} as fractions 0..1. A stated finish such as matte, polished or
metal is given; do not substitute another. Do not choose colour or pattern."""


def _surface_texture(value: Any, base_color: str) -> dict[str, Any]:
    """Validate a texture answer in the wire form ``parse_part_material`` accepts.

    The decision may leave the tint or roughness implicit; both default to the base
    surface, so a pattern-only answer is still a complete typed texture rather than
    an arbitrary dict the material parser would refuse.
    """
    if value is None:
        return {"texture": None}
    if not isinstance(value, dict):
        raise ValueError("texture must be an object or null")
    pattern = value.get("pattern")
    if not isinstance(pattern, dict):
        raise ValueError("texture.pattern must be a pattern object such as {'op':'noise','scale_m':[...]}")
    candidate = {
        "pattern": pattern,
        "color": value.get("color", base_color),
        "roughness": value.get("roughness", 0.5),
        "relief_m": value.get("relief_m", 0.0),
    }
    # Validate through the same typed parser the material uses, so an out-of-range
    # value fails here instead of inside the assembled material later.
    parsed = parse_part_material({"base_color": base_color, "roughness": 0.5, "metallic": 0.0,
                                  "texture": candidate})
    return {"texture": parsed.to_dict()["texture"]}


async def _surface_decision(
    client: LLMClient | None, name: str, prompt: str, request: dict[str, Any], schema: dict[str, Any],
    validate: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    payload = await _ask(client, name, prompt, request, 1024, schema=schema, thinking=False, role="material")
    return validate(payload)


async def assign_surface(
    client: LLMClient | None, part: dict[str, Any], trace: dict[str, Any],
) -> dict[str, Any]:
    """Decide one surface's finish as three separate questions.

    Colour, pattern and coating are different artistic choices, so each gets its own
    call. A value the request already states is passed in as given and copied
    verbatim; the engine checks ranges and assembles the material.
    """
    stated = part.get("surface") or {}
    description = stated.get("description") or part.get("purpose") or ""
    base = {"surface": {"id": part["id"], "purpose": part.get("purpose")},
            "requirement": description}

    colour = await _surface_decision(
        client, "A3 Surface Colour", _SURFACE_COLOR, base,
        {"type": "object", "properties": {"color": {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"},
                                          "reason": {"type": "string"}},
         "required": ["color", "reason"], "additionalProperties": False},
        lambda value: {"color": str(value["color"]).lower()},
    )
    texture = await _surface_decision(
        client, "A3 Surface Texture", _SURFACE_TEXTURE, {**base, "color": colour["color"]},
        {"type": "object", "properties": {"texture": {"type": ["object", "null"]}},
         "required": ["texture"], "additionalProperties": False},
        lambda value: _surface_texture(value["texture"], colour["color"]),
    )
    finish = await _surface_decision(
        client, "A3 Surface Finish", _SURFACE_FINISH, {**base, "color": colour["color"]},
        {"type": "object", "properties": {"roughness": {"type": "number", "minimum": 0, "maximum": 1},
                                          "metallic": {"type": "number", "minimum": 0, "maximum": 1}},
         "required": ["roughness", "metallic"], "additionalProperties": False},
        lambda value: {"roughness": float(value["roughness"]), "metallic": float(value["metallic"])},
    )
    assembled = {"base_color": colour["color"], "roughness": finish["roughness"],
                 "metallic": finish["metallic"]}
    if texture["texture"] is not None:
        assembled["texture"] = texture["texture"]
    material = parse_part_material(assembled).to_dict()
    trace.update({"decisions": {"colour": colour, "texture": texture, "finish": finish},
                  "material": material})
    return material


def shared_material(part: dict[str, Any], others: list[dict[str, Any]]) -> str | None:
    """A design whose finish conditions match one already decided, or ``None``.

    Only the finish matters: two pillows in the same red fabric share a material,
    while a red duvet and a red pillow do not, because their finish conditions
    differ. Geometry never enters, so a shared material cannot leak a shape.
    """
    finish = part.get("surface")
    if not finish:
        return None
    for other in others:
        if other is part or other.get("surface") != finish:
            continue
        if other.get("id") == part.get("id"):
            continue
        return str(other["id"])
    return None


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
    finish = part.get("surface") or {}
    # A finish the request states is transferred verbatim by the single material
    # call. Only an explicit artistic request -- a surface the plan marks as needing
    # a choice, with no stated description -- takes the three separate questions, so
    # an ordinary part keeps its one call.
    if finish.get("artistic_choice") and not finish.get("description"):
        return await assign_surface(client, part, trace)
    description = str(finish.get("description") or "")
    needs_pattern = bool(finish.get("visible_pattern")) or has_natural_surface_pattern(description)
    part_context: dict[str, Any] = {
        "object": plan["name"],
        "part_id": part["id"],
        "purpose": part.get("purpose") or "",
    }
    if description:
        part_context["surface_description"] = description
    if prompt and prompt != description:
        part_context["request_context"] = prompt
    if description and not has_explicit_material(description):
        part_context["substrate_hint"] = (
            "Surface description states only a color/finish; infer realistic substrate metallic and roughness "
            "from object and part purpose (e.g. anodized/blued/coated metal for tool heads or hardware)."
        )
    request: dict[str, Any] = {
        "prompt": description or prompt,
        "object": plan["name"],
        "part_context": part_context,
        **material_inputs(part, geometry),
    }
    if needs_pattern:
        request["texture_hint"] = (
            "Generate a visible procedural texture (e.g. bands for wood grain, weave for fabric, "
            "noise for stone) with a contrasting secondary color rather than texture:null."
        )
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

    schema = {
        "type": "object",
        "properties": {"part": {"const": part_id}, "material": part_material_schema()},
        "required": ["part", "material"],
        "additionalProperties": False,
    }
    result = await _generate_part_artifact(
        client, f"A3 Material {part_id}", _MATERIAL, request, 8192, "material", trace, validate,
        schema=schema, thinking=False,
    )
    texture = result.get("texture")
    trace["pattern"] = texture["pattern"]["op"] if texture is not None else "uniform"
    if needs_pattern and (
        texture is None or (
            texture["color"] == result["base_color"] and texture["roughness"] == result["roughness"]
            and texture["relief_m"] == 0
        )
    ):
        trace["warnings"] = ["requested visible surface pattern was not generated"]
    return result


_LAYERED_MATERIAL = (
    "You specify layered physical PBR surfaces for one 3D assembly part. "
    "Name the physical substrate (wood, metal, fabric, stone, ceramic, plastic, rubber, leather) "
    "and any coatings (primer, paint, varnish, dirt, wear, chip) with realistic roughness, metallic, "
    "and physical metre scales. Never output shader node wiring or raw Blender socket names; "
    "the engine compiles your layers into a validated shader graph. Return JSON only."
)


async def generate_layered_material(
    client: LLMClient | None,
    prompt: str,
    plan: dict[str, Any],
    part_id: str,
    geometry: dict[str, Any],
    trace: dict[str, Any],
) -> dict[str, Any]:
    """F22: ask the LLM for physical material layers and compile via trusted macro operations."""
    from .material_graph import (
        MaterialGraphError,
        compile_material_recipe,
        layered_material_schema,
        recipe_from_llm_layers,
        validate_physical_consistency,
    )

    part = next(p for p in plan["parts"] if p["id"] == part_id)
    finish = part.get("surface") or {}
    description = str(finish.get("description") or "")
    needs_pattern = bool(finish.get("visible_pattern")) or has_natural_surface_pattern(description)
    request: dict[str, Any] = {
        "prompt": description or prompt,
        "object": plan["name"],
        "part_id": part_id,
        "purpose": part.get("purpose") or "",
        "require_visible_pattern": needs_pattern,
        **material_inputs(part, geometry),
    }
    if prompt and prompt != description:
        request["request_context"] = prompt

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        if set(payload) != {"part", "layers"} or payload["part"] != part_id:
            raise ValueError(f"expected only layers and part={part_id!r}")
        try:
            recipe = recipe_from_llm_layers(
                payload["layers"],
                material_id=f"mat_{part_id}",
                require_visible_pattern=needs_pattern,
            )
            graph = compile_material_recipe(recipe)
            audit = validate_physical_consistency(graph, require_visible_pattern=needs_pattern)
        except MaterialGraphError as exc:
            raise ValueError(str(exc)) from exc
        if not audit.passed:
            raise ValueError("; ".join(audit.violations))
        return {
            "recipe": recipe.to_dict(),
            "graph": graph.to_dict(),
            "audit": audit.to_dict(),
        }

    schema = {
        "type": "object",
        "properties": {"part": {"const": part_id}, "layers": layered_material_schema()},
        "required": ["part", "layers"],
        "additionalProperties": False,
    }
    result = await _generate_part_artifact(
        client, f"A3 LayeredMaterial {part_id}", _LAYERED_MATERIAL, request, 8192, "material_graph",
        trace, validate, schema=schema, thinking=False,
    )
    trace["substrate"] = result["recipe"]["substrate"]["kind"]
    trace["coatings"] = [c["kind"] for c in result["recipe"]["coatings"]]
    trace["needs_bake_textures"] = any(
        not ch["is_constant"]
        for k, ch in result["graph"]["outputs"].items()
        if k in ("base_color", "roughness", "metallic", "normal")
    )
    return result


def _roll_choices(
    plan: AssemblyPlan, frames: dict[str, dict[str, Any]], constraints: list[_AxisIntent],
) -> dict[str, tuple[int, int]]:
    """Two transverse axes can only satisfy the requested angle at two distinct rolls."""
    choices: dict[str, tuple[int, int]] = {}
    if not constraints:
        return choices
    axes = _long_axes(plan)
    for pair in constraints:
        joint = _joint_axes(frames, pair.first, pair.second)
        if joint is None:
            continue
        parent, child, normal, other = joint
        first, second = axes[parent], axes[child]
        if first is None or second is None or first == normal or second == other:
            continue
        parallel = frames[child]["child_axes_at_zero_roll"][second][1] == first
        choices[child] = (0, 180) if parallel == (pair.relation == "parallel") else (90, -90)
    return choices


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
    children = [item.id for item in validated.instances if item.id != validated.root]
    request["child_order"] = children
    choices = _roll_choices(validated, request["roll_frames"], constraints)
    suggested = suggest_joint_rolls(validated, choices)
    if suggested is not None:
        request["suggested_joints"] = [{"child": child, "roll_deg": suggested.get(child, 0)} for child in children]
    conflict = None

    def validate(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal conflict
        placements = parse_joint_placements(payload, validated)
        try:
            composition = compose(validated, placements, geometries)
            if constraints:
                _check_placed_axes(validated, composition, constraints)
        except PlacementConflict as exc:
            rolls = [{"child": placement.child, "roll_deg": placement.roll_deg} for placement in placements]
            conflict = {
                "source": "composition",
                "instances": list(exc.instances), "diagnostic": str(exc), "bounds_m": exc.bounds,
                "expected": "placed instances must not interpenetrate and must satisfy declared contacts",
                "measured": {"bounds_m": exc.bounds, "rolls": rolls},
                "tolerance": 0.001,
                **({"axis_constraints": axis_constraints} if constraints else {}),
                "rolls": rolls,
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
            subject=f"composition of {validated.name!r}", schema=placements_schema(children, choices),
            thinking=False,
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
    thinking: bool | None = None,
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
            kind_role = (
                "material" if kind == "material"
                else "critic" if kind in ("review", "layout review")
                else "operation"
            )
            payload = await _ask(
                client, f"{name} attempt {attempt}", system_prompt, request, max_bytes,
                correction=correction, image=image, schema=schema, thinking=thinking, role=kind_role,
            )
            return validate(payload)
        except (_AssemblyRefusal, BudgetExceeded):
            raise
        except _InstanceUnionError:
            # The graph asks for something the plan cannot express: fusing separate
            # copies into one solid. Retrying the same kind of graph cannot help, so
            # this reaches the planner as a plan conflict instead of a retry loop.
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

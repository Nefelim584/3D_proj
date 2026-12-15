"""Scoped A1 decisions. Only the engine joins their results into an AssemblyPlan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .assembly import (
    MAX_INSTANCES,
    MAX_JOINTS,
    MAX_PARTS,
    AssemblyDraft,
    DetailIntent,
    Identifier,
    Name,
    Purpose,
    SignedAxis,
    Size3,
    SoftIntent,
    UnitCoordinate,
)
from .assembly_agent import (
    _ask,
    _AssemblyRefusal,
    _AxisIntent,
    _conflict_signature,
    _describe_validation,
    _locked_axis_conflict,
    _resolve_inferred_contacts,
)
from .assembly_blockout import relation_checks
from .assembly_measurements import MeasuredAssemblyClient
from .assembly_passes import MAX_NODES, Executor, Pass, StepKey, digest_inputs, validate_steps
from .assembly_schema import with_refusal
from .composition import joint_roll_frames
from .generative import GenerativeError
from .quality_profile import active_profile
from .types import ExecutionContext, ExecutionPlan, PipelineStep, StepStatus


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _Requirement(_Reply):
    id: Identifier
    target: Name
    #: ``explicit`` is the user's own words; ``inferred`` follows from the role and
    #: may never override it. The engine never promotes an inference to explicit.
    source: Literal["explicit", "inferred"] = "explicit"
    count: int | None = Field(default=None, strict=True, gt=0)
    material: Name | None = None
    color: Name | None = None
    pattern: Name | None = None
    shape: Purpose | None = None
    dimensions: Purpose | None = None
    feature: Purpose | None = None
    fabric: Purpose | None = None
    constraint: Purpose | None = None

    @model_validator(mode="after")
    def _has_fact(self) -> _Requirement:
        if not self.model_dump(exclude_none=True, exclude={"target", "id"}):
            raise ValueError("a requirement needs an explicit fact")
        return self


class _Forbidden(_Reply):
    target: Name
    excludes: Name

    @model_validator(mode="after")
    def _distinct(self) -> _Forbidden:
        if self.target.casefold() == self.excludes.casefold():
            raise ValueError("a negated feature cannot be the object itself")
        return self


class _Conflict(_Reply):
    requirement_ids: list[Identifier] = Field(min_length=2, max_length=8)
    question: str = Field(min_length=1, max_length=400)


class _Intent(_Reply):
    object: Name
    requirements: list[_Requirement] = Field(max_length=64)
    forbidden: list[_Forbidden] = Field(default_factory=list, max_length=32)
    conflicts: list[_Conflict] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _unique(self) -> _Intent:
        if len({item.id for item in self.requirements}) != len(self.requirements):
            raise ValueError("requirement ids must be unique")
        known = {item.id for item in self.requirements}
        for conflict in self.conflicts:
            if len(set(conflict.requirement_ids)) != len(conflict.requirement_ids):
                raise ValueError("a conflict must name two different requirements")
            if set(conflict.requirement_ids) - known:
                raise ValueError(f"conflict names unknown requirements {sorted(set(conflict.requirement_ids) - known)}")
        return self


class _Construction(_Reply):
    construction: str = Field(min_length=1, max_length=1600)


class _Child(_Reply):
    role: Purpose
    kind: Literal["group", "part"]
    count: int = Field(strict=True, gt=0, le=MAX_INSTANCES)
    name: Identifier | None = None
    copies: list[Identifier] = Field(default_factory=list, max_length=MAX_INSTANCES)

    @model_validator(mode="after")
    def _copies(self) -> _Child:
        if self.copies and (len(self.copies) != self.count or len(set(self.copies)) != self.count):
            raise ValueError("give one distinct local name per copy or omit copies")
        return self


class _Children(_Reply):
    children: list[_Child] = Field(min_length=1, max_length=MAX_INSTANCES)


class _Size(_Reply):
    size_m: Size3


class _Link(_Reply):
    a: Identifier
    b: Identifier


class _Connections(_Reply):
    root: Identifier
    links: list[_Link] = Field(max_length=MAX_JOINTS)
    axis_relations: list[_AxisIntent] = Field(default_factory=list, max_length=12)


class _Face(_Reply):
    normal: SignedAxis
    uv: tuple[UnitCoordinate, UnitCoordinate]


class _Relation(_Reply):
    """One directed relation between two instances of a joint.

    ``a`` is the carrier: it supports, contains or aligns ``b``. The direction
    is part of the answer, so ``supported_by`` cannot be satisfied by its
    inverse, and a roll that agrees on axes while putting ``b`` overhead fails.
    """

    kind: Literal["supported_by", "inside", "above", "behind", "aligned_with", "parallel",
                  "perpendicular", "mirrored_about"]
    a: Identifier
    b: Identifier
    required: bool = True
    gap_m: float | None = Field(default=None, ge=0.0, le=10.0)
    overlap: float | None = Field(default=None, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _witnessed(self) -> _Relation:
        if self.a == self.b:
            raise ValueError("a relation needs two different instances")
        if self.required and self.kind in ("supported_by", "inside", "above") and self.overlap is None:
            raise ValueError(f"{self.kind} needs the minimum supported overlap fraction")
        return self


class _Relations(_Reply):
    relations: list[_Relation] = Field(min_length=1, max_length=8)


class _Contact(_Reply):
    a: _Face
    b: _Face


class _Binding(_Reply):
    designs: list[Identifier] = Field(min_length=1, max_length=MAX_PARTS)


class _Verdict(_Reply):
    passed: bool
    violated: list[Identifier] = Field(default_factory=list, max_length=16)
    discrepancy: str | None = Field(default=None, max_length=600)

    @model_validator(mode="after")
    def _explains_a_failure(self) -> _Verdict:
        if not self.passed and not (self.discrepancy and self.discrepancy.strip()):
            raise ValueError("a failed check needs a concrete discrepancy, not a preference")
        return self


class _Details(_Reply):
    detail: list[DetailIntent] = Field(min_length=1, max_length=8)


@dataclass(frozen=True)
class _Decision:
    question: str
    reply: type[BaseModel]
    max_bytes: int


_DECISIONS = {
    "intent": _Decision(
        'What exactly was requested? Return {"object":"short name","requirements":[{"id":"r1",'
        '"target":"singular role","count":2,"source":"explicit"}],"forbidden":[],"conflicts":[]}. '
        'Record only facts the text states: count, material, color, pattern, shape, dimensions, feature '
        '(secondary relief), fabric (drape or cushion), constraint. Mark source "explicit" only when the '
        'words state it; use "inferred" for what the named object implies. Put a negation in forbidden as '
        '{"target":"part or whole","excludes":"feature"}. Two explicit facts that cannot both hold go to '
        'conflicts as {"requirement_ids":["r1","r2"],"question":"what to ask the user"}, never resolved '
        'by guessing. Keep targets in singular English snake_case. Do not design anything.', _Intent, 12288),
    "construction": _Decision(
        'How does the object work? Return {"construction":"brief functional description"}. Preserve roles, '
        'counts, forbidden exclusions and shape differences, not finishes, dimensions or coordinates. '
        'A forbidden feature stays absent: never add it as an optional or assumed element.', _Construction, 4096),
    "children": _Decision(
        'What are the immediate components of this construction? Return {"children":[{"role":"shape and '
        'function","kind":"part","name":"singular_role","count":1}]}. Use kind group only for a separable '
        'subassembly; omit the parent itself. A solid object is one part. Use unique local English snake_case '
        'names, count identical copies, optionally give copies as a list of distinct placement names. '
        'Never bundle independent objects or divide a surface pattern into objects.', _Children, 8192),
    "envelope": _Decision('What is the overall envelope in metres? Return {"size_m":[width,depth,height]}.',
                          _Size, 256),
    "dimensions": _Decision(
        'What are the dimensions of ONE copy of this design in its assembled orientation? '
        'Return {"size_m":[width,depth,height]} in metres, X width, Y depth, +Z up.', _Size, 256),
    "connections": _Decision(
        'What is the physical connectivity graph? Return {"root":"instance","links":[{"a":"instance",'
        '"b":"instance"}],"axis_relations":[]}. Connect all instances to one root. Label long-axis links '
        'only where meaningful: {"first":"id","second":"id","relation":"parallel" or "perpendicular",'
        '"first_contact":"end" or "side" or "any","second_contact":"end" or "side" or "any"}. '
        'No sizes or anchor coordinates.', _Connections, 12288),
    "relations": _Decision(
        'Which directed spatial relation holds between these two joined pieces? Return {"relations":['
        '{"kind":"supported_by","a":"carrier instance","b":"carried instance","overlap":0.9}]}. '
        'a is the carrier: it supports, contains or aligns b. Use supported_by for weight transfer, '
        'inside for containment, above/behind for order along an axis, aligned_with/parallel/'
        'perpendicular for axes, mirrored_about for a symmetric pair. Include gap_m only when the '
        'distance matters. Return only relations the construction states, not decoration.', _Relations, 2048),
    "contact": _Decision(
        'Where do these two pieces meet? Return {"a":{"normal":"+z","uv":[0.5,0.5]},'
        '"b":{"normal":"-z","uv":[0.5,0.5]}}. Local outward faces in assembled XYZ, +Z up. '
        'UV fractions use yz for x, xz for y, xy for z. Space copies by their footprints and index.', _Contact, 512),
    "binding": _Decision('Which designs does this one explicit requirement concern? Return {"designs":["id"]}. '
                         'Do not transfer a finish to unrelated parts.', _Binding, 1024),
    "check_intent": _Decision(
        'Compare the request with the recorded intent. Return {"passed":true,"violated":[]} or '
        '{"passed":false,"violated":["r1"],"discrepancy":"the concrete loss or invention"}. Report only '
        'requirements the text states that are missing, invented facts, and negations turned into '
        'mandatory parts. A preference is not a violation.', _Verdict, 4096),
    "check_construction": _Decision(
        'Can this construction perform the requested function with these requirements? Return '
        '{"passed":true,"violated":[]} or {"passed":false,"violated":["r1"],"discrepancy":"why it cannot"}. '
        'Judge function only; do not design or add requirements.', _Verdict, 4096),
    "check_children": _Decision(
        'Does this component tree contain the construction\'s parts and no others? Return {"passed":true,'
        '"violated":[]} or {"passed":false,"violated":["role"],"discrepancy":"what is missing or invented"}. '
        'Ignore naming style and decoration.', _Verdict, 4096),
    "details": _Decision('Which secondary relief features are requested on this design? Return detail with id, '
                         'purpose, face, kind, priority and depends_on for each. '
                         'No optional decoration.', _Details, 4096),
    "soft": _Decision('What cloth simulation settings fit this fabric? Give kind, sim_edge_m, render_edge_m and '
                      'applicable cloth settings in metres.', SoftIntent, 2048),
}


def _id(session: str, node: str, scope: str = "root") -> str:
    return f"{session}_planner" if node == "plan" else f"{session}_a1_{node}_{scope}"


def planning_step(session: str, node: str = "intent", scope: str = "root", *,
                  parents: list[str] | None = None, **params: Any) -> PipelineStep:
    engine = node in ("inventory", "plan")
    return PipelineStep(
        id=_id(session, node, scope), name="Assembly Planning" if node == "plan" else f"A1 {node}: {scope}",
        agent="generative", function="assembly_plan" if node == "plan" else "assembly_decision",
        params={"node": node, "scope_id": scope, **params}, depends_on=parents or [],
        pass_name=Pass.PLAN.value, key=str(StepKey(Pass.PLAN, scope, node)),
        executor=(Executor.CPU if engine else Executor.LLM).value,
    )


def _local(child: dict[str, Any], index: int) -> str:
    return child.get("name") or f"{child['kind']}_{index + 1}"


def _scoped(parent: str, name: str) -> str:
    value = f"{parent}_{name}" if parent else name
    return value if len(value) <= 40 else f"{value[:27]}_{digest_inputs(value)[:12]}"


def _inventory(context: ExecutionContext) -> dict[str, Any]:
    designs: list[dict[str, Any]] = []
    instances: list[dict[str, str]] = []
    caps = active_profile().assembly

    def visit(group: str, prefixes: list[str]) -> None:
        children = context.get_artifact(_id(context.session_id, "children", group or "root"))["children"]
        for index, child in enumerate(children):
            name = _local(child, index)
            design = _scoped(group, name)
            count = child["count"]
            if len(prefixes) * count + len(instances) > caps.instances:
                raise GenerativeError(f"unfinished children:{design}: instance limit {caps.instances}")
            copies = child.get("copies") or ([name] if count == 1 else [f"{name}_{i + 1}" for i in range(count)])
            names = [_scoped(prefix, copy) for prefix in prefixes for copy in copies]
            if child["kind"] == "group":
                visit(design, names)
            else:
                if len(designs) >= caps.designs:
                    raise GenerativeError(f"unfinished children:{design}: design limit {caps.designs}")
                designs.append({"id": design, "role": child["role"], "count": len(names)})
                instances.extend({"id": copy, "part": design} for copy in names)

    visit("", [""])
    for items in (designs, instances):
        if len({item["id"] for item in items}) != len(items):
            raise GenerativeError("ambiguous expanded identifiers; give distinct local names")
    return {"designs": designs, "instances": instances}


def _targets(fact: dict[str, Any], inventory: dict[str, Any], context: ExecutionContext) -> list[str]:
    target = fact["target"].casefold()
    direct = [d["id"] for d in inventory["designs"] if target in (d["id"], d["role"].casefold())]
    if len(direct) == 1:
        return direct
    if len(inventory["designs"]) == 1:
        return [inventory["designs"][0]["id"]]
    bound = context.get_artifact(_id(context.session_id, "binding", fact["id"]))
    return bound["designs"] if bound else []


def _facts(context: ExecutionContext, design: str) -> list[dict[str, Any]]:
    inventory = context.get_artifact(_id(context.session_id, "inventory"))
    intent = context.get_artifact(_id(context.session_id, "intent"))
    return [r for r in intent["requirements"] if design in _targets(r, inventory, context)]


def _input(params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    """The only projection into each request. No transcript or revision IDs."""
    node, scope = params["node"], params["scope_id"]

    def get(kind: str, key: str = "root") -> Any:
        return context.get_artifact(_id(context.session_id, kind, key))

    if node == "intent":
        if not context.user_prompt.strip():
            raise GenerativeError("prompt is required")
        return {"prompt": context.user_prompt.strip()}
    if node == "check_intent":
        return {"prompt": context.user_prompt.strip(), "intent": get("intent")}
    if node == "check_construction":
        return {"intent": get("intent"), "construction": get("construction")["construction"]}
    if node == "check_children":
        intent = get("intent")
        return {"construction": get("construction")["construction"],
                "explicit": [r for r in intent["requirements"] if r.get("source", "explicit") == "explicit"],
                "children": get("children")["children"]}
    if node == "construction":
        # A conflict is a question for the user, never something to answer by design.
        intent = get("intent")
        if intent.get("conflicts"):
            raise GenerativeError("unresolved requirement conflict: " + "; ".join(
                f"{item['question']} ({', '.join(item['requirement_ids'])})" for item in intent["conflicts"]
            ))
        return intent
    if node == "children":
        if scope == "root":
            return get("construction")
        child = get("children", params["parent"])["children"][params["index"]]
        return {"construction": child["role"]}
    if node == "envelope":
        intent = get("intent")
        request = {"object": intent["object"], "dimensions": [
            {"target": r["target"], "dimensions": r["dimensions"]} for r in intent["requirements"] if "dimensions" in r
        ]}
        # When the envelope itself is being revised, the extents already accepted for
        # each design bound the answer: the object cannot be smaller than its parts.
        cache = context.variables.get("_assembly_cache")
        if cache and cache["conflict"].get("source") == "envelope":
            extents = {
                design["id"]: get("dimensions", design["id"])["size_m"]
                for design in get("inventory")["designs"]
                if context.artifacts.get(_id(context.session_id, "dimensions", design["id"]))
            }
            if extents:
                request["design_extents_m"] = extents
        return request
    inventory = get("inventory")
    designs = {d["id"]: d for d in inventory["designs"]}
    if node == "binding":
        fact = next(r for r in get("intent")["requirements"] if r["id"] == scope)
        return {"requirement": fact, "designs": inventory["designs"]}
    if node == "connections":
        return {**get("construction"), "instances": [
            {"id": item["id"], "role": designs[item["part"]]["role"]} for item in inventory["instances"]
        ]}
    if node == "contact":
        link = get("connections")["links"][params["index"]]
        endpoints = {}
        for end, instance in link.items():
            part = next(i["part"] for i in inventory["instances"] if i["id"] == instance)
            copies = [i["id"] for i in inventory["instances"] if i["part"] == part]
            endpoints[end] = {"instance": instance, "role": designs[part]["role"], "copy": copies.index(instance) + 1,
                              "count": len(copies), **get("dimensions", part)}
        return endpoints
    if node == "relations":
        link = get("connections")["links"][params["index"]]
        pieces = []
        for index, instance in enumerate(link.values()):
            part = next(i["part"] for i in inventory["instances"] if i["id"] == instance)
            pieces.append({"instance": instance, "role": designs[part]["role"], "side": ("parent", "child")[index],
                           **get("dimensions", part)})
        return {"construction": get("construction")["construction"], "joint": pieces}
    facts = _facts(context, scope)
    if node == "dimensions":
        # The envelope is an input to sizing, not a cap on it: a design may be the
        # widest part, and a repair may legitimately grow the object. The blockout
        # then proves the posed layout still fits what the plan declares.
        return {"design": designs[scope], "envelope_m": get("envelope")["size_m"],
                "dimensions": [r["dimensions"] for r in facts if "dimensions" in r]}
    key = "feature" if node == "details" else "fabric"
    return {"design": designs[scope], key: [r[key] for r in facts if key in r], **get("dimensions", scope)}


def _validate(node: str, value: dict[str, Any], request: dict[str, Any]) -> None:
    if node == "relations":
        known = {piece["instance"] for piece in request["joint"]}
        for relation in value["relations"]:
            if {relation["a"], relation["b"]} - known:
                raise ValueError(f"relation names instances outside this joint: {relation['a']}, {relation['b']}")
        if len({(r["kind"], r["a"], r["b"]) for r in value["relations"]}) != len(value["relations"]):
            raise ValueError("relation list repeats the same directed claim")
        return
    if node in ("check_intent", "check_construction", "check_children"):
        known = {item["id"] for item in request.get("intent", {}).get("requirements", [])}
        if node == "check_children":
            # A missing piece is named by the requirement it fails to satisfy, and an
            # invented one by the component name; both are recorded facts, so a critic
            # cannot add a new mandatory item of its own.
            known = {child.get("name") or str(index) for index, child in enumerate(request["children"])}
            known |= {item["id"] for item in request["explicit"]}
            known |= {item["target"] for item in request["explicit"]}
        if set(value["violated"]) - known:
            raise ValueError(f"verdict names unknown ids {sorted(set(value['violated']) - known)}")
        if not value["passed"] and value["violated"]:
            return
        if value["passed"] and value["violated"]:
            raise ValueError("a passing verdict cannot list violated items")
        return
    if node == "children":
        names = set()
        for index, child in enumerate(value["children"]):
            name = _local(child, index)
            if name in names or (name == "root" and child["kind"] == "group"):
                raise ValueError(f"duplicate or reserved child name {name}")
            if child["kind"] == "group" and child["role"].casefold() == request["construction"].casefold():
                raise ValueError("a group cannot contain itself")
            names.add(name)
    elif node == "binding":
        allowed = {d["id"] for d in request["designs"]}
        if len(set(value["designs"])) != len(value["designs"]) or set(value["designs"]) - allowed:
            raise ValueError("binding requires distinct known designs")
    elif node == "connections":
        known = {item["id"] for item in request["instances"]}
        if value["root"] not in known:
            raise ValueError(f"unknown root {value['root']}")
        neighbors: dict[str, set[str]] = {item: set() for item in known}
        for link in value["links"]:
            a, b = link["a"], link["b"]
            if a == b or {a, b} - known:
                raise ValueError(f"invalid link {a} -> {b}: use two different known instances")
            neighbors[a].add(b)
            neighbors[b].add(a)
        seen: set[str] = set()
        queue = {value["root"]}
        while queue:
            current = queue.pop()
            seen.add(current)
            queue.update(neighbors[current] - seen)
        if known - seen:
            raise ValueError(f"instances have no physical connection to root: {sorted(known - seen)}")
        for pair in value["axis_relations"]:
            if pair["first"] == pair["second"] or {pair["first"], pair["second"]} - known:
                raise ValueError("axis_relations must name two different instance IDs")
            contacts = {pair["first_contact"], pair["second_contact"]}
            if "end" in contacts and "any" not in contacts:
                required = "parallel" if contacts == {"end"} else "perpendicular"
                if pair["relation"] != required:
                    raise ValueError(f"{pair['first']} to {pair['second']} requires relation={required}")


def _repair(params: dict[str, Any], request: dict[str, Any], context: ExecutionContext) -> dict[str, Any] | None:
    cache = context.variables.get("_assembly_cache")
    if not cache or cache["conflict"].get("geometry_only"):
        return None
    conflict = cache["conflict"]
    node, scope = params["node"], params["scope_id"]
    affected = set(conflict["instances"])
    designs = {i["part"] for i in cache["plan"]["instances"] if i["id"] in affected}
    source = conflict.get("source", "composition")
    # An envelope overflow is owned by the sizing decisions: the object envelope and
    # the per-design extents that made it impossible. Every other node keeps its
    # accepted answer, so the repair stays local to the question that was wrong.
    if source == "envelope":
        if node == "envelope":
            pass
        elif node == "dimensions" and scope in designs:
            pass
        else:
            return None
    elif source == "geometry":
        if node != "children" or not any(name.startswith(scope + "_") or scope == "root" for name in designs):
            return None
    elif node == "dimensions":
        if scope not in designs:
            return None
    elif node == "contact":
        if not any(request[end]["instance"] in affected for end in ("a", "b")):
            return None
    elif not (node == "connections" and source == "axes"):
        return None
    previous = cache["decisions"].get(_id(context.session_id, node, scope))
    if previous is None:
        return None
    return {
        "scope_id": scope, "allowed_fields": list(_DECISIONS[node].reply.model_fields),
        "conflict": {key: conflict[key] for key in ("instances", "diagnostic", "source", "bounds_m",
                                                   "expected_layout", "zero_roll_size_m") if key in conflict},
        "previous": previous,
    }


def decision_input(params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    request = _input(params, context)
    if repair := _repair(params, request, context):
        return {**request, "repair": repair}
    return request


async def decide(client: MeasuredAssemblyClient, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    node, scope = params["node"], params["scope_id"]
    if node == "inventory":
        return _inventory(context)
    if node in ("check_intent", "check_construction", "check_children"):
        return await _critic(client, params, context)
    spec = _DECISIONS[node]
    request = params["input"]
    trace = context.metadata["assembly_planning"]
    step_id = _id(context.session_id, node, scope)
    record = context.metadata["decision_traces"][step_id]
    cache = context.variables.get("_assembly_cache")
    if cache and "repair" not in request:
        previous = cache["traces"]["decision_traces"].get(step_id)
        if previous and previous["input_digest"] == record["input_digest"]:
            record["reused_from_round"] = cache["round"]
            return cache["decisions"][step_id]
    schema = with_refusal(spec.reply.model_json_schema())
    question = f"A1 {node}: {spec.question} Return only JSON or {{\"refusal\":\"reason\"}}."
    for attempt in range(2):
        retry = bool(attempt or "repair" in request)
        before = client.model_calls
        try:
            payload = await _ask(client, f"A1 {node}", question, request, spec.max_bytes, schema=schema)
        except _AssemblyRefusal as exc:
            # A refusal can be a repairable format choice, but never a third attempt:
            # hand back the reason once, then let the node fail with it.
            detail = str(exc)
            record["validation_errors"].append(detail)
            trace["validation_errors"].append(detail)
            if attempt:
                raise
            request = {**request, "repair": {**request.get("repair", {}), "scope_id": scope, "violation": detail,
                                            "allowed_fields": list(spec.reply.model_fields)}}
            continue
        finally:
            calls = client.model_calls - before
            record["attempts"] += calls
            record["retries"] = record.get("retries", 0) + (calls if retry else 0)
            trace["attempts"] += calls
            trace["retries"] += calls if retry else 0
        try:
            value = spec.reply.model_validate(payload).model_dump(mode="json", exclude_none=True)
            _validate(node, value, request)
            if node == "connections" and cache and cache["conflict"].get("source") == "axes":
                if not value["axis_relations"] and cache["conflict"]["axis_constraints"]:
                    raise ValueError("cannot erase the axis relations that exposed the conflict")
            if node == "children" and "repair" in request and cache and cache["conflict"]["source"] == "geometry":
                old = cache["decisions"][step_id]["children"]
                if sum(c["count"] for c in value["children"]) <= sum(c["count"] for c in old):
                    raise ValueError("split the grouped items into more physical instances")
            return value
        except ValueError as exc:
            detail = _describe_validation(exc) if isinstance(exc, ValidationError) else str(exc)
            record["validation_errors"].append(detail)
            trace["validation_errors"].append(detail)
            if attempt:
                raise GenerativeError(f"invalid {node}:{scope}: {detail}") from exc
            fragment = {k: v for k, v in payload.items() if k in spec.reply.model_fields}
            if isinstance(exc, ValidationError):
                bad = {e["loc"][0] for e in exc.errors() if e["loc"]}
                fragment = {k: v for k, v in fragment.items() if k in bad}
            request = {**request, "repair": {**request.get("repair", {}), "scope_id": scope, "violation": detail,
                                            "allowed_fields": list(spec.reply.model_fields), "rejected": fragment}}
    raise AssertionError("unreachable")


async def _critic(client: MeasuredAssemblyClient, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
    """One independent check of one property, with no author's reasoning.

    A critic can only reject: its violated ids must name a recorded requirement or
    component, so a preference cannot become a new mandatory fact. A rejection
    fails the node, and the orchestrator routes it to the decision that owns the
    property instead of retrying the same critic.
    """
    node, scope = params["node"], params["scope_id"]
    request = params["input"]
    spec = _DECISIONS[node]
    step_id = _id(context.session_id, node, scope)
    record = context.metadata["decision_traces"][step_id]
    trace = context.metadata["assembly_planning"]
    cache = context.variables.get("_assembly_cache")
    if cache is not None:
        previous = cache["traces"]["decision_traces"].get(step_id)
        if previous and previous["input_digest"] == record["input_digest"]:
            # A repair that leaves this property untouched does not need the same
            # verdict again; re-asking would spend calls without new information.
            record["reused_from_round"] = cache["round"]
            reused = cache["decisions"][step_id]
            trace.setdefault("checks", {})[f"{node}:{scope}"] = reused
            if not reused["passed"]:
                raise GenerativeError(f"{node} rejected the plan: {reused['discrepancy']}")
            return reused
    schema = with_refusal(spec.reply.model_json_schema())
    question = f"A1 {node}: {spec.question} Return only JSON or {{\"refusal\":\"reason\"}}."
    before = client.model_calls
    try:
        payload = await _ask(client, f"A1 {node}", question, request, spec.max_bytes, schema=schema)
    finally:
        calls = client.model_calls - before
        record["attempts"] += calls
        trace["attempts"] += calls
    value = spec.reply.model_validate(payload).model_dump(mode="json", exclude_none=True)
    _validate(node, value, request)
    trace.setdefault("checks", {})[f"{node}:{scope}"] = value
    if not value["passed"]:
        raise GenerativeError(f"{node} rejected the plan: {value['discrepancy']}")
    return value


def _part(context: ExecutionContext, design: dict[str, Any]) -> dict[str, Any]:
    session, key = context.session_id, design["id"]
    result = {"id": key, "purpose": design["role"], "up": "+z", "front": "-y",
              **context.get_artifact(_id(session, "dimensions", key))}
    facts = _facts(context, key)
    finishes = [r[k] for r in facts for k in ("color", "material", "pattern") if k in r]
    if finishes:
        result["surface"] = {"description": ", ".join(finishes), "visible_pattern": any("pattern" in r for r in facts)}
    if detail := context.get_artifact(_id(session, "details", key)):
        result.update(detail)
    if soft := context.get_artifact(_id(session, "soft", key)):
        result["soft"] = soft
    return result


def compile_plan(context: ExecutionContext) -> dict[str, Any]:
    session = context.session_id
    inventory = context.get_artifact(_id(session, "inventory"))
    connections = context.get_artifact(_id(session, "connections"))
    joints = []
    for index, link in enumerate(connections["links"]):
        faces = context.get_artifact(_id(session, "contact", f"link_{index}"))
        joints.append({end: {"instance": instance, **faces[end]} for end, instance in link.items()})
    candidate = AssemblyDraft.model_validate({
        "name": context.get_artifact(_id(session, "intent"))["object"],
        **context.get_artifact(_id(session, "envelope")),
        "root": connections["root"], "instances": inventory["instances"],
        "parts": [_part(context, design) for design in inventory["designs"]], "joints": joints,
    }).to_plan()
    plan = candidate.model_dump(mode="json")
    cache = context.variables.get("_assembly_cache")
    conflict = cache["conflict"] if cache else {}
    fixed = conflict.get("axis_constraints") if conflict.get("source") != "axes" else None
    trace = context.metadata["assembly_planning"]
    pairs = [_AxisIntent.model_validate(item) for item in fixed or connections["axis_relations"]]
    if pairs:
        frames = joint_roll_frames(candidate)
        if not fixed:
            pairs = _resolve_inferred_contacts(candidate, frames, pairs)
        trace["axis_constraints"] = [pair.model_dump() for pair in pairs]
        if proof := _locked_axis_conflict(candidate, frames, pairs):
            trace["validation_errors"].append(proof[1])
            context.variables["_axis_failure"] = (plan, {
                "source": "axes" if not fixed else "visual_review", "instances": list(proof[0]),
                "diagnostic": proof[1], "axis_constraints": trace["axis_constraints"],
            })
            raise GenerativeError(proof[1])
    relations = [
        item for index in range(len(connections["links"]))
        for item in (context.get_artifact(_id(session, "relations", f"link_{index}")) or {}).get("relations", ())
    ]
    if relations:
        try:
            failures = relation_checks(candidate, relations)
        except (KeyError, TypeError, ValueError) as exc:
            raise GenerativeError(f"a claimed spatial relation cannot be checked: {exc}") from exc
        if failures:
            diagnostic = "; ".join(item.detail for item in failures)
            trace["validation_errors"].append(diagnostic)
            context.variables["_axis_failure"] = (plan, {
                "source": "relations", "instances": sorted({str(item.node) for item in failures} |
                                                           {str(item.other) for item in failures if item.other}),
                "diagnostic": diagnostic,
            })
            raise GenerativeError(diagnostic)
    if cache and not conflict.get("geometry_only") and conflict.get("source") not in ("axes", "envelope"):
        # An envelope round may legitimately republish the same plan once the
        # sizing decisions it depends on have been revised; the progress check
        # belongs to the geometry sources, where the plan itself must change.
        if _conflict_signature(plan) == _conflict_signature(cache["plan"]):
            raise GenerativeError("the repair left the conflicting geometry unchanged")
        if conflict.get("source") == "geometry":
            prior = cache["plan"]["instances"]
            unaffected = [i for i in prior if i["id"] not in conflict["instances"]]
            if len(plan["instances"]) <= len(prior) or any(i not in plan["instances"] for i in unaffected):
                raise GenerativeError("split the grouped items and preserve unrelated instances")
    return {"assembly_plan": plan}


def expand_planning(plan: ExecutionPlan, step: PipelineStep, context: ExecutionContext) -> None:
    """Derive only the newly ready work. Check the graph before checkpointing it."""
    session = plan.session_id
    node, scope = step.params["node"], step.params["scope_id"]
    added: list[PipelineStep] = []

    def add(kind: str, key: str = "root", parents: list[str] | None = None, **options: Any) -> None:
        derived = planning_step(session, kind, key, parents=parents or [step.id], **options)
        # A resume re-runs an upstream decision that already expanded this node.
        # Reusing the recorded step keeps one node per (question, scope); adding it
        # again would duplicate the deterministic id and break the graph.
        existing = next((item for item in plan.steps if item.id == derived.id), None)
        if existing is None:
            added.append(derived)
        elif existing.status in (StepStatus.FAILED, StepStatus.SKIPPED):
            existing.status, existing.result = StepStatus.PENDING, None
            existing.error, existing.outcome = None, None
            existing.started_at = existing.completed_at = None

    def ids(kind: str) -> list[str]:
        return [s.id for s in plan.steps if s.params.get("node") == kind]

    def done(kind: str) -> bool:
        return all(s.status == StepStatus.COMPLETED for s in plan.steps if s.params.get("node") == kind)

    if node == "intent":
        add("check_intent")
    elif node == "check_intent":
        add("construction")
    elif node == "construction":
        add("check_construction")
    elif node == "check_construction":
        add("children", depth=0)
    elif node == "children":
        for index, child in enumerate(step.result["children"]):
            if child["kind"] == "group":
                group = _scoped("" if scope == "root" else scope, _local(child, index))
                depth = step.params["depth"] + 1
                if depth > active_profile().planning_depth:
                    raise GenerativeError(f"unfinished children:{group}: depth limit {active_profile().planning_depth}")
                add("children", group, parent=scope, index=index, depth=depth)
        if not added and done("children"):
            add("check_children", parents=ids("children") + ids("construction"))
    elif node == "check_children":
        add("inventory", parents=ids("children") + [step.id])
    elif node in ("inventory", "binding"):
        inventory = context.get_artifact(_id(session, "inventory"))
        if node == "inventory":
            for fact in context.get_artifact(_id(session, "intent"))["requirements"]:
                if not _targets(fact, inventory, context) and any(
                    k in fact for k in ("color", "material", "pattern", "feature", "fabric", "dimensions")
                ):
                    add("binding", fact["id"], ids("intent") + ids("inventory"))
        if not added and done("binding"):
            add("envelope", parents=ids("intent"))
            add("connections", parents=ids("inventory") + ids("construction"))
            for design in inventory["designs"]:
                key = design["id"]
                facts = _facts(context, key)
                parents = ids("inventory") + ids("intent") + ids("binding")
                add("dimensions", key, [*parents, _id(session, "envelope")])
                for field, decision in (("feature", "details"), ("fabric", "soft")):
                    if any(field in r for r in facts):
                        add(decision, key, [*parents, _id(session, "dimensions", key)])
    elif node == "connections":
        inventory = context.get_artifact(_id(session, "inventory"))
        designs = {i["id"]: i["part"] for i in inventory["instances"]}
        for index, link in enumerate(step.result["links"]):
            sizes = list(dict.fromkeys(_id(session, "dimensions", designs[i]) for i in link.values()))
            add("contact", f"link_{index}", [step.id, _id(session, "inventory"), *sizes], index=index)
            # One directed-relation decision per joint, checked on the solved poses.
            add("relations", f"link_{index}", [step.id, _id(session, "inventory"), *sizes],
                index=index, contact=_id(session, "contact", f"link_{index}"))
        # Name every upstream planning node: a resume must never publish a plan whose
        # intent, construction, composition or inventory was invalidated.
        add("plan", parents=[s.id for s in (*plan.steps, *added) if s.params.get("node") not in
                             ("plan",)])
    if added:
        limit = min(MAX_NODES, active_profile().planning_nodes)
        if len(plan.steps) + len(added) > limit:
            raise GenerativeError(f"unfinished {added[limit - len(plan.steps)].name}: node limit {limit}")
        validate_steps([*plan.steps, *added], limit=limit)
        plan.steps.extend(added)

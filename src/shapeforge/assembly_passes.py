"""Pass-based execution nodes for the assembly DAG.

A node names one checkable piece of work, not one model call. The same object
can need a blockout, ten design geometries, four placements and an export; the
graph must express that without making the model re-answer the same question.

This module owns the vocabulary and the invariants:

* :class:`Pass` — the ordered stages of the pipeline.
* :class:`Executor` — what actually runs a node and what it may touch.
* :class:`StepKey` — a stable identity from pass, scope, role and operation.
  It deliberately excludes the attempt id, so two runs of the same work share a
  key and can be compared, cached or resumed.
* :class:`NodeRecord` — the local evidence: order, timing, input digests, cost,
  retry reason, artifacts and checks. Written even when tracing is unavailable.
* :func:`validate_dag` — uniqueness, dependencies, cycles and expansion limits.
* :func:`gate_blocks` — the pass boundary: a rejected silhouette or an open
  solid must stop UV, subdivision, simulation and baking before they start.

Nothing here imports the orchestrator, so the rules stay testable on their own.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

MAX_NODES = 512
MAX_KEY_LENGTH = 120


class Pass(StrEnum):
    """Ordered pipeline stages. A later pass may depend on the gates of an earlier one."""

    ANALYZE = "analyze"
    PLAN = "plan"
    BLOCKOUT = "blockout"
    BUILD_PRIMARY = "build_primary"
    DETAIL = "detail"
    SURFACE = "surface"
    BAKE = "bake"
    REVIEW = "review"
    EXPORT = "export"

    @property
    def order(self) -> int:
        return _PASS_ORDER.index(self)


_PASS_ORDER = (
    Pass.ANALYZE, Pass.PLAN, Pass.BLOCKOUT, Pass.BUILD_PRIMARY,
    Pass.DETAIL, Pass.SURFACE, Pass.BAKE, Pass.REVIEW, Pass.EXPORT,
)

#: Passes that cost real time, memory or GPU work: UV, expensive subdivision,
#: simulation and baking. A failed blockout must stop all of them before any
#: allocation; a rejected silhouette or an open solid must stop them too.
EXPENSIVE_PASSES = frozenset({Pass.DETAIL, Pass.SURFACE, Pass.BAKE, Pass.REVIEW, Pass.EXPORT})


class Executor(StrEnum):
    """Who runs a node, with the resource class that governs it."""

    LLM = "llm"
    CPU = "cpu"
    NATIVE = "native"
    BLENDER = "blender"
    VISION = "vision"
    OPTIONAL_MODEL = "optional_model"

    @property
    def resource(self) -> str:
        return _EXECUTOR_RESOURCE[self]

    @property
    def stops(self) -> str:
        return _EXECUTOR_STOP[self]

    @property
    def max_seconds(self) -> float:
        """A node may not run forever; the ceiling depends on the resource class.

        A model call is bounded by its request timeout, a CPU chunk by one
        divisible unit of work, and Blender by the render/export budget.
        """
        return _EXECUTOR_MAX_SECONDS[self]

    @property
    def inputs(self) -> str:
        """What this executor is allowed to receive."""
        return _EXECUTOR_INPUTS[self]

    @property
    def may_read_dense_mesh(self) -> bool:
        """Only local executors may see a dense mesh or the whole project."""
        return self in (Executor.CPU, Executor.NATIVE, Executor.BLENDER)


_EXECUTOR_RESOURCE = {
    Executor.LLM: "exclusive model slot",
    Executor.CPU: "cpu",
    Executor.NATIVE: "cpu+memory",
    Executor.BLENDER: "blender scene",
    Executor.VISION: "exclusive model slot",
    Executor.OPTIONAL_MODEL: "optional model slot",
}
_EXECUTOR_MAX_SECONDS = {
    Executor.LLM: 600.0,
    Executor.CPU: 300.0,
    Executor.NATIVE: 300.0,
    Executor.BLENDER: 1800.0,
    Executor.VISION: 600.0,
    Executor.OPTIONAL_MODEL: 120.0,
}
_EXECUTOR_INPUTS = {
    Executor.LLM: "brief, dimensions, interfaces, allowed operations, budget, last error",
    Executor.CPU: "validated artifacts and placements",
    Executor.NATIVE: "validated operations and metric envelope",
    Executor.BLENDER: "validated scene and materials",
    Executor.VISION: "rendered preview and expectations",
    Executor.OPTIONAL_MODEL: "brief and budget; absence must not fail the assembly",
}
_EXECUTOR_STOP = {
    Executor.LLM: "cancel request; release slot",
    Executor.CPU: "finish current chunk; no partial artifact",
    Executor.NATIVE: "signal worker; discard process",
    Executor.BLENDER: "stop daemon; discard scene",
    Executor.VISION: "cancel request; release slot",
    Executor.OPTIONAL_MODEL: "skip without failing the assembly",
}


class Outcome(StrEnum):
    """Why a node did not run, distinct from a technical failure."""

    NOT_NEEDED = "not_needed"
    CACHED = "cached"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True, order=True)
class StepKey:
    """Stable node identity: pass, scope, role and operation, never the attempt.

    ``scope`` is the assembly id, one design id, a shared group or one material;
    an instance never becomes a scope because its pose is a placement, not new
    geometry work.
    """

    pass_name: Pass
    scope: str
    role: str
    operation: str = ""

    def __post_init__(self) -> None:
        for name in ("scope", "role", "operation"):
            value = getattr(self, name)
            if not isinstance(value, str) or (name != "operation" and not value):
                raise ValueError(f"step key {name} must be a non-empty string")
            if any(char in value for char in "/\x00"):
                raise ValueError(f"step key {name} must not contain '/' or NUL")
        if len(str(self)) > MAX_KEY_LENGTH:
            raise ValueError(f"step key exceeds {MAX_KEY_LENGTH} characters")

    def __str__(self) -> str:
        parts = [self.pass_name.value, self.scope, self.role]
        if self.operation:
            parts.append(self.operation)
        return "/".join(parts)


def digest_inputs(value: Any) -> str:
    """Content digest of a node's inputs, so two runs can be compared."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(slots=True)
class NodeRecord:
    """Local evidence for one executed node; never holds keys or dense geometry."""

    key: str
    name: str
    pass_name: str
    executor: str
    scope: str
    status: str
    order: int
    started_s: float | None = None
    duration_s: float | None = None
    input_digest: str | None = None
    cost: dict[str, float] = field(default_factory=dict)
    retry_reason: str | None = None
    artifacts: list[str] = field(default_factory=list)
    checks: dict[str, str] = field(default_factory=dict)
    outcome: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "key": self.key, "name": self.name, "pass": self.pass_name, "executor": self.executor,
            "scope": self.scope, "status": self.status, "order": self.order,
        }
        if self.duration_s is not None:
            result["duration_s"] = round(self.duration_s, 6)
        if self.input_digest:
            result["input_digest"] = self.input_digest
        if self.cost:
            result["cost"] = {name: round(value, 6) for name, value in self.cost.items()}
        if self.retry_reason:
            result["retry_reason"] = self.retry_reason
        if self.artifacts:
            result["artifacts"] = list(self.artifacts)
        if self.checks:
            result["checks"] = dict(self.checks)
        if self.outcome:
            result["outcome"] = self.outcome
        if self.error:
            result["error"] = self.error
        return result


def _declared(value: object, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise DagError(f"{what} must be a list of step keys")
    return list(value)


class DagError(ValueError):
    """A graph is malformed: duplicate keys, missing dependencies or a cycle."""


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Declarative form used before a node becomes a ``PipelineStep``."""

    key: StepKey
    name: str
    executor: Executor
    depends_on: tuple[str, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return str(self.key)


def validate_dag(nodes: Iterable[NodeSpec], *, limit: int = MAX_NODES) -> list[NodeSpec]:
    """Reject an unusable graph before anything runs or is persisted.

    Checks uniqueness, dependency existence, every edge going forward in pass
    order, cycles and the expansion ceiling. An edge that points backwards
    would make a repair step part of the executable graph, which the design
    forbids: repairs create a new revision of the affected subgraph instead.
    """
    ordered = list(nodes)
    if not ordered:
        raise DagError("the graph must contain at least one node")
    if len(ordered) > limit:
        raise DagError(f"the graph has {len(ordered)} nodes; the limit is {limit}")
    seen: dict[str, NodeSpec] = {}
    for node in ordered:
        if node.id in seen:
            raise DagError(f"duplicate step key {node.id!r}")
        seen[node.id] = node
    for node in ordered:
        for dependency in node.depends_on:
            if dependency not in seen:
                raise DagError(f"step {node.id!r} depends on unknown {dependency!r}")
            if dependency == node.id:
                raise DagError(f"step {node.id!r} depends on itself")
            upstream = seen[dependency]
            if upstream.key.pass_name.order > node.key.pass_name.order:
                raise DagError(
                    f"step {node.id!r} in pass {node.key.pass_name.value!r} depends on later pass "
                    f"{dependency!r}; a repair must be a new revision, not a backward edge")
    _reject_cycles(seen)
    return ordered


def _reject_cycles(nodes: Mapping[str, NodeSpec]) -> None:
    state: dict[str, int] = {}

    def visit(key: str) -> None:
        mark = state.get(key, 0)
        if mark == 1:
            raise DagError(f"cycle through step {key!r}")
        if mark == 2:
            return
        state[key] = 1
        for dependency in nodes[key].depends_on:
            visit(dependency)
        state[key] = 2

    for key in nodes:
        visit(key)


#: Which verdicts gate each expensive pass. Subdivision and UV need an accepted
#: silhouette and a closed solid: refining a rejected outline or a mesh with a
#: boundary wastes the most expensive work in the pipeline.
#:
#: ``layout`` is deliberately absent from ``EXPORT``: placement is what
#: composition *produces*, so requiring it before composition would be circular.
#: The same holds for ``REVIEW``, which runs *before* composition and whose job
#: is to accept or reject the layout; only baking consumes a settled layout.
#: ``primary`` is the F16 shape acceptance. No decorative work starts before
#: the primary shape is accepted on its real meshes; refining a wrong draft is
#: the most expensive mistake in the pipeline.
GATE_REQUIREMENTS: dict[Pass, tuple[str, ...]] = {
    Pass.DETAIL: ("silhouette", "solid", "primary"),
    Pass.SURFACE: ("solid",),
    Pass.BAKE: ("silhouette", "solid", "layout"),
    Pass.REVIEW: ("silhouette", "solid"),
    Pass.EXPORT: ("silhouette", "solid"),
}


def gate_blocks(pass_name: Pass, *, checks: Mapping[str, str], strict: bool = False) -> str | None:
    """Return why a pass may not start, or ``None`` when its gates passed.

    A recorded verdict that is not ``ok`` always blocks its pass. A *missing*
    verdict only blocks when ``strict`` is set, which the orchestrator does as
    soon as the run declares any gate at all: an untracked legacy run keeps its
    historical order, while a tracked run cannot skip acceptance by omission.
    """
    required = GATE_REQUIREMENTS.get(pass_name)
    if required is None:
        return None
    for gate in required:
        verdict = checks.get(gate)
        if verdict is None:
            if strict and checks:
                return f"{gate} was not accepted"
            continue
        if verdict != "ok":
            return f"{gate} is {verdict}"
    return None


def require_pass_boundary(pass_name: Pass, *, checks: Mapping[str, str], strict: bool = False) -> None:
    if (reason := gate_blocks(pass_name, checks=checks, strict=strict)) is not None:
        raise GateBlocked(pass_name, reason)


class GateBlocked(RuntimeError):
    """A pass was asked to start without its required acceptance verdicts."""

    def __init__(self, pass_name: Pass, reason: str) -> None:
        super().__init__(f"pass {pass_name.value!r} is blocked: {reason}")
        self.pass_name = pass_name
        self.reason = reason


def instance_placements(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every placed instance, with the design it reuses and its pose.

    Four identical supports are four entries here and one design; the geometry
    node belongs to the design, the placement check belongs to the instance.
    """
    designs = {part["id"] for part in plan["parts"]}
    placements: list[dict[str, Any]] = []
    for instance in plan["instances"]:
        design = instance["part"]
        if design not in designs:
            raise DagError(f"instance {instance['id']!r} uses undeclared design {design!r}")
        placements.append({"instance": instance["id"], "design": design})
    return placements


def design_reuse(plan: Mapping[str, Any]) -> dict[str, int]:
    """How many instances each design carries. One design, many placements."""
    counts: dict[str, int] = {part["id"]: 0 for part in plan["parts"]}
    for instance in plan["instances"]:
        if instance["part"] in counts:
            counts[instance["part"]] += 1
    return counts


def nonzero(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def graph_from_steps(steps: Sequence[Any]) -> list[NodeSpec]:
    """Turn live ``PipelineStep`` objects into specs the validator can check.

    Dependency edges are expressed as stable keys, so the check is about the
    graph a reader sees and not about session-scoped identifiers.
    """
    by_id = {getattr(step, "id", None): step for step in steps}
    specs: list[NodeSpec] = []
    for step in steps:
        pass_name = getattr(step, "pass_name", None)
        if pass_name is None:
            continue
        key = getattr(step, "key", None) or str(StepKey(Pass(pass_name), step.id, "step"))
        parents: list[str] = []
        for dependency in getattr(step, "depends_on", ()):
            parent = by_id.get(dependency)
            if parent is None:
                raise DagError(f"step {step.id!r} depends on unknown {dependency!r}")
            parent_key = getattr(parent, "key", None)
            if parent_key:
                parents.append(parent_key)
        specs.append(NodeSpec(
            key=_parse_key(key), name=step.name,
            executor=Executor(getattr(step, "executor", None) or Executor.LLM.value),
            depends_on=tuple(parents),
        ))
    return specs


def _parse_key(value: str) -> StepKey:
    parts = value.split("/")
    if len(parts) < 3:
        raise DagError(f"step key {value!r} does not name pass/scope/role")
    try:
        pass_name = Pass(parts[0])
    except ValueError:
        raise DagError(f"step key {value!r} names an unknown pass") from None
    return StepKey(pass_name, parts[1], parts[2], "/".join(parts[3:]))


def validate_steps(steps: Sequence[Any], *, limit: int = MAX_NODES) -> None:
    """Enforce the graph invariants on the steps an orchestrator is about to run."""
    nodes = graph_from_steps(steps)
    if not nodes:
        return
    validate_dag(nodes, limit=limit)


def summarize(nodes: Sequence[NodeRecord]) -> dict[str, Any]:
    """Order-of-execution summary a reader can check against the real run."""
    ordered = sorted(nodes, key=lambda node: node.order)
    return {
        "count": len(ordered),
        "order": [node.key for node in ordered],
        "by_pass": {pass_name.value: sum(1 for node in ordered if node.pass_name == pass_name.value)
                    for pass_name in Pass if any(node.pass_name == pass_name.value for node in ordered)},
        "blocked": [node.key for node in ordered if node.outcome == Outcome.BLOCKED.value],
        "cached": [node.key for node in ordered if node.outcome == Outcome.CACHED.value],
        "not_needed": [node.key for node in ordered if node.outcome == Outcome.NOT_NEEDED.value],
        "failed": [node.key for node in ordered if node.status == "failed"],
    }


def _parent_keys(steps: Sequence[Any], depends_on: Sequence[str]) -> list[str]:
    """Stable keys of the causal parents, so the trace explains its own order."""
    by_id = {getattr(step, "id", None): step for step in steps}
    keys: list[str] = []
    for dependency in depends_on:
        parent = by_id.get(dependency)
        key = getattr(parent, "key", None) if parent is not None else None
        keys.append(key or dependency)
    return keys


def execution_summary(steps: Sequence[Any]) -> dict[str, Any]:
    """Real execution order and per-pass outcome from the steps that actually ran.

    ``steps`` is any sequence of objects exposing ``id``, ``status`` and the
    optional F05 fields; the orchestrator passes ``PipelineStep`` instances.
    Timestamps decide the order when present, so the report shows what happened
    rather than the declaration order.
    """
    ran = [step for step in steps if getattr(step, "started_at", None) is not None]
    ordered = sorted(ran, key=lambda step: step.started_at)
    passes_present = [getattr(step, "pass_name", None) for step in steps]
    summary = {
        "count": len(steps),
        "executed": [step.id for step in ordered],
        "order": [{"id": step.id, "key": getattr(step, "key", None), "pass": getattr(step, "pass_name", None),
                   "status": getattr(step.status, "value", step.status),
                   "outcome": getattr(step, "outcome", None),
                   # Causal parents, so the order is provable from the graph and
                   # not merely inferred from clock readings.
                   "depends_on": list(getattr(step, "depends_on", ())),
                   "parents": _parent_keys(steps, getattr(step, "depends_on", ())),
                   "started": step.started_at.isoformat() if step.started_at else None,
                   "duration_s": round((step.completed_at - step.started_at).total_seconds(), 6)
                   if getattr(step, "completed_at", None) and step.started_at else None}
                  for step in ordered],
        "by_pass": {name: sum(1 for item in passes_present if item == name)
                    for name in sorted({item for item in passes_present if item})},
        "blocked": [step.id for step in steps if getattr(step, "outcome", None) == Outcome.BLOCKED.value],
        "cached": [step.id for step in steps if getattr(step, "outcome", None) == Outcome.CACHED.value],
        "not_needed": [step.id for step in steps if getattr(step, "outcome", None) == Outcome.NOT_NEEDED.value],
        "skipped": [step.id for step in steps if getattr(step, "outcome", None) == Outcome.BLOCKED.value],
        "failed": [step.id for step in steps
                   if getattr(step.status, "value", step.status) == "failed"],
    }
    return summary

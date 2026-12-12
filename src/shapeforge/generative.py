"""Text-to-parametric generative design pipeline.

Four stages, each exposed as a function for the function-calling agent:

* :class:`GenerativePlanner` turns a prompt (and optional constraints) into a
  validated :class:`PlanDAG`.
* :class:`GenerativeModeler` instantiates every plan node through the
  ShapeForge registry and records local bounds.
* :class:`SceneLayout` places the resulting objects: floor/wall placement,
  anchor stacking, perimeter seating, Poisson-disk scattering and a
  rectangular circulation keep-out.
* :class:`GenerativeRenderer` builds the scene in the Blender daemon, sets up
  camera and lighting, renders a still and exports GLB/BLEND.

Only the renderer touches Blender, and only through the JSON-RPC daemon.
Everything else is pure Python, deterministic and testable without Blender.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import random
import re
import tempfile
from collections import defaultdict
from dataclasses import MISSING, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

from shapeforge.color import ColorConverter
from shapeforge.core import REGISTRY, StructureError, Transform, create
from shapeforge.llm_clients import LLMClient
from shapeforge.materials import PRESETS, Material
from shapeforge.mesh_spec import MeshSpec
from shapeforge.profile_spec import ProfileSpec
from shapeforge.structures.furniture import Bed
from shapeforge.tracing import trace_completion
from shapeforge.units import parse_length

logger = logging.getLogger("shapeforge.generative")

Vec3 = tuple[float, float, float]
Rect = tuple[float, float, float, float]  # min_x, min_y, max_x, max_y

ROLES = frozenset({"structure", "furniture", "prop", "scatter"})
PLACEMENT_MODES = frozenset({"explicit", "floor", "wall", "scatter", "anchor", "around"})
WALL_SIDES = ("south", "east", "north", "west")
DEFAULT_ENGINE = "EEVEE"
ENGINES = frozenset({"CYCLES", "EEVEE", "WORKBENCH"})


class GenerativeError(RuntimeError):
    """A generative stage failed."""


class PlanValidationError(GenerativeError):
    """A plan is malformed, references unknown families, or has invalid params."""


class _ModelRefusal(PlanValidationError):
    """The model explicitly refused to plan the request."""


class LayoutError(GenerativeError):
    """The scene cannot be arranged with the requested rules."""


class GenerativeRenderError(GenerativeError):
    """Blender failed to build or render the scene."""


# ─── Value helpers ──────────────────────────────────────────────────────────


def _as_float(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise GenerativeError(f"{what} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise GenerativeError(f"{what} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise GenerativeError(f"{what} must be finite, got {value!r}")
    return number


def _vec3(value: Any, what: str, default: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
    values = list(value if value is not None else default)
    if len(values) == 2:
        values.append(0.0)
    if len(values) != 3:
        raise GenerativeError(f"{what} must have 2 or 3 components, got {value!r}")
    return (_as_float(values[0], what), _as_float(values[1], what), _as_float(values[2], what))


def _vec2(value: Any, what: str) -> tuple[float, float]:
    values = list(value)
    if len(values) != 2:
        raise GenerativeError(f"{what} must have 2 components, got {value!r}")
    return (_as_float(values[0], what), _as_float(values[1], what))


_RESERVED_PARAM_KEYS = frozenset({"type", "family", "position", "rotation"})
_UNKNOWN_FAMILY_LIMIT = 8


def _coerce_count(value: Any, what: str) -> int:
    """Validate a whole-number count in the range accepted by the modeler."""
    if isinstance(value, bool):
        raise PlanValidationError(f"{what} must be an integer")
    if isinstance(value, int):
        count = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise PlanValidationError(f"{what} must be a whole number")
        count = int(value)
    elif isinstance(value, str) and re.fullmatch(r"[+]?\d+", value.strip()):
        count = int(value.strip())
    else:
        raise PlanValidationError(f"{what} must be an integer")
    if count < 1 or count > 50:
        raise PlanValidationError(f"{what} must be between 1 and 50")
    return count


def _check_finite_tree(value: Any, what: str) -> None:
    if isinstance(value, bool) or isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PlanValidationError(f"{what} must be finite, got {value!r}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite_tree(item, f"{what}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_finite_tree(item, f"{what}[{index}]")


def _validate_param_mapping(params: Any, what: str) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise PlanValidationError(f"{what} must be an object")
    reserved = sorted(_RESERVED_PARAM_KEYS & set(params))
    if reserved:
        raise PlanValidationError(f"{what}: params must not override {', '.join(reserved)}")
    _check_finite_tree(params, what)
    return dict(params)


def _unknown_family_message(family: str) -> str:
    """A concise unknown-family error that cannot balloon with the registry."""
    close = difflib.get_close_matches(family, REGISTRY, n=3, cutoff=0.5)
    names = sorted(REGISTRY)
    shown = ", ".join(names[:_UNKNOWN_FAMILY_LIMIT])
    if len(names) > _UNKNOWN_FAMILY_LIMIT:
        shown += ", ..."
    hint = f" (did you mean {', '.join(close)}?)" if close else ""
    return f"unknown family {family!r}{hint}; available: {shown}"


def _concise_error(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    if not text:
        text = type(exc).__name__
    return text if len(text) <= 300 else text[:297] + "..."


# ─── Plan model ─────────────────────────────────────────────────────────────


@dataclass
class PlanNode:
    """One family instance requested by the planner."""

    id: str
    family: str
    params: dict[str, Any] = field(default_factory=dict)
    role: str = "prop"
    count: int = 1
    depends_on: list[str] = field(default_factory=list)
    placement: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "family": self.family,
            "params": dict(self.params),
            "role": self.role,
            "count": self.count,
            "depends_on": list(self.depends_on),
            "placement": dict(self.placement),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanNode:
        if not isinstance(data, dict):
            raise PlanValidationError(f"plan node must be an object, got {type(data).__name__}")
        known = {"id", "family", "type", "params", "role", "count", "depends_on", "placement", "label", "description"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise PlanValidationError(f"plan node has unknown field(s): {', '.join(unknown)}")

        node_id = str(data.get("id") or "").strip()
        family = str(data.get("family") or data.get("type") or "").strip()
        if not node_id:
            raise PlanValidationError("plan node is missing 'id'")
        if not family:
            raise PlanValidationError(f"plan node {node_id!r} is missing 'family'")

        raw_count = data.get("count", 1)
        count = _coerce_count(raw_count, f"plan node {node_id!r}: count")

        raw_params = data.get("params")
        params = _validate_param_mapping({} if raw_params is None else raw_params, f"plan node {node_id!r}")
        raw_placement = data.get("placement")
        placement = {} if raw_placement is None else raw_placement
        if not isinstance(placement, dict):
            raise PlanValidationError(f"plan node {node_id!r}: placement must be an object")
        raw_deps = data.get("depends_on")
        if "depends_on" in placement:
            placement = dict(placement)
            nested_deps = placement.pop("depends_on")
            if raw_deps is None:
                raw_deps = nested_deps
        if raw_deps is None:
            raw_deps = []
        if isinstance(raw_deps, str):
            raw_deps = [raw_deps]
        if not isinstance(raw_deps, list):
            raise PlanValidationError(f"plan node {node_id!r}: depends_on must be an array")

        raw_role = data.get("role")
        return cls(
            id=node_id,
            family=family,
            params=params,
            role=str(raw_role) if raw_role else _role_for(family),
            count=count,
            depends_on=list(dict.fromkeys(str(dep) for dep in raw_deps)),
            placement=dict(placement),
            label=str(data.get("label") or data.get("description") or ""),
        )


@dataclass
class PlanDAG:
    """A scene plan: family nodes plus placement dependencies."""

    prompt: str
    nodes: list[PlanNode]
    name: str = "generative_scene"
    environment: str = "room"
    area: dict[str, float] | None = None
    constraints: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "name": self.name,
            "environment": self.environment,
            "area": dict(self.area) if self.area else None,
            "constraints": dict(self.constraints),
            "nodes": [node.to_dict() for node in self.nodes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanDAG:
        if not isinstance(data, dict):
            raise PlanValidationError(f"plan must be an object, got {type(data).__name__}")
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list):
            raise PlanValidationError("plan is missing a 'nodes' array")
        raw_constraints = data.get("constraints")
        if raw_constraints is None:
            constraints: dict[str, Any] = {}
        elif isinstance(raw_constraints, dict):
            constraints = dict(raw_constraints)
        else:
            raise PlanValidationError("plan constraints must be an object")
        area = _normalize_area(data.get("area")) if data.get("area") is not None else None
        plan = cls(
            prompt=str(data.get("prompt") or ""),
            nodes=[PlanNode.from_dict(item) for item in raw_nodes],
            name=str(data.get("name") or "generative_scene"),
            environment=str(data.get("environment") or "room").strip().lower(),
            area=area,
            constraints=constraints,
        )
        plan.validate()
        return plan

    def validate(self) -> None:
        if not self.nodes:
            raise PlanValidationError("plan must contain at least one node")
        if self.environment not in {"room", "site"}:
            raise PlanValidationError(f"environment must be 'room' or 'site', got {self.environment!r}")

        ids: set[str] = set()
        for node in self.nodes:
            if node.id in ids:
                raise PlanValidationError(f"duplicate plan node id {node.id!r}")
            ids.add(node.id)
            if node.role not in ROLES:
                raise PlanValidationError(
                    f"plan node {node.id!r}: role must be one of {', '.join(sorted(ROLES))}"
                )
            _coerce_count(node.count, f"plan node {node.id!r}: count")
            _validate_param_mapping(node.params, f"plan node {node.id!r}")
            if not isinstance(node.placement, dict):
                raise PlanValidationError(f"plan node {node.id!r}: placement must be an object")
            if node.family not in REGISTRY:
                raise PlanValidationError(f"plan node {node.id!r}: {_unknown_family_message(node.family)}")
            try:
                create({"type": node.family, **node.params})
            except StructureError as exc:
                raise PlanValidationError(f"plan node {node.id!r}: {exc}") from None

            try:
                _validate_placement(node)
            except GenerativeError as exc:
                raise PlanValidationError(str(exc)) from None

        for node in self.nodes:
            for dep in node.depends_on:
                if dep not in ids:
                    raise PlanValidationError(f"plan node {node.id!r} depends on unknown node {dep!r}")

        self.topological_nodes()

    def topological_nodes(self) -> list[PlanNode]:
        by_id = {node.id: node for node in self.nodes}
        in_degree = {node.id: len(node.depends_on) for node in self.nodes}
        children: dict[str, list[str]] = {node.id: [] for node in self.nodes}
        for node in self.nodes:
            for dep in node.depends_on:
                children[dep].append(node.id)

        queue = [node.id for node in self.nodes if in_degree[node.id] == 0]
        ordered: list[PlanNode] = []
        while queue:
            current = queue.pop(0)
            ordered.append(by_id[current])
            for child in children[current]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        if len(ordered) != len(self.nodes):
            raise PlanValidationError("plan dependency graph contains a cycle")
        return ordered


def _validate_placement(node: PlanNode) -> None:
    """Validate the placement fields that :class:`SceneLayout` consumes."""
    placement = node.placement
    raw_mode = placement.get("mode")
    mode = str(raw_mode) if raw_mode is not None else ""
    if mode and mode not in PLACEMENT_MODES:
        raise PlanValidationError(
            f"plan node {node.id!r}: placement mode must be one of "
            f"{', '.join(sorted(PLACEMENT_MODES))}"
        )
    if "position" in placement:
        parse_position = _vec2 if mode == "floor" else _vec3
        parse_position(placement["position"], f"plan node {node.id!r}: {mode or 'explicit'} position")
    if "rotation" in placement:
        _vec3(placement["rotation"], f"plan node {node.id!r}: placement rotation")
    if "offset" in placement:
        _vec2(placement["offset"], f"plan node {node.id!r}: placement offset")
    if "gap" in placement:
        gap = _as_float(placement["gap"], f"plan node {node.id!r}: placement gap")
        if gap < 0:
            raise PlanValidationError(f"plan node {node.id!r}: placement gap must be non-negative")
    if mode == "wall" and "wall" in placement:
        side = str(placement["wall"])
        if side not in WALL_SIDES:
            raise PlanValidationError(
                f"plan node {node.id!r}: wall must be one of {', '.join(WALL_SIDES)}"
            )
    if mode == "explicit" and "position" not in placement:
        raise PlanValidationError(f"plan node {node.id!r}: explicit placement needs 'position'")
    if mode in {"anchor", "around"} and not node.depends_on:
        raise PlanValidationError(f"plan node {node.id!r}: {mode} placement needs depends_on")


def _normalize_area(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise PlanValidationError("area must be an object with width and depth")
    raw_width, raw_depth = value.get("width"), value.get("depth")
    if raw_width is None or raw_depth is None:
        raise PlanValidationError("area needs width and depth")
    try:
        width = parse_length(raw_width)
        depth = parse_length(raw_depth)
    except (TypeError, ValueError) as exc:
        raise PlanValidationError(f"area width/depth must be lengths: {exc}") from None
    if not math.isfinite(width) or not math.isfinite(depth):
        raise PlanValidationError("area width and depth must be finite")
    center = value.get("center") or (0.0, 0.0)
    try:
        cx, cy = _vec2(center, "area center")
    except GenerativeError as exc:
        raise PlanValidationError(str(exc)) from None
    if width <= 0 or depth <= 0:
        raise PlanValidationError("area width and depth must be positive")
    return {"width": width, "depth": depth, "center": (cx, cy)}  # type: ignore[dict-item]


# ─── Planner ────────────────────────────────────────────────────────────────

_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "dozen": 12,
}
_COUNT_RE = re.compile(r"\b(\d{1,3}|" + "|".join(_COUNT_WORDS) + r")\b", re.IGNORECASE)
_MEASUREMENT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:x|×|by)\s*\d+(?:\.\d+)?\s*(?:mm|cm|dm|m|km|in|ft|yd)?"
    r"|\d+(?:\.\d+)?\s*(?:mm|cm|dm|m|km|in|ft|yd|['\"])",
    re.IGNORECASE,
)

# Type names plus everyday synonyms. Longer aliases win, so "roof tile"
# shadows "roof" and "dining set" shadows "dining".
_FAMILY_ALIASES: dict[str, tuple[str, ...]] = {
    "house": ("house", "cabin", "cottage", "villa", "home"),
    "room": ("room", "bedroom", "living room", "office", "kitchen", "studio", "hall", "interior"),
    "wall": ("wall",),
    "stairs": ("stairs", "staircase"),
    "roof": ("roof",),
    "table": ("table", "desk", "workbench", "dining table"),
    "chair": ("chair", "stool", "seat"),
    "bed": ("bed", "кровать", "кровати", "кроватей"),
    "shelf": ("shelf", "bookshelf", "bookcase", "cabinet"),
    "dining_set": ("dining set", "dining suite"),
    "tree_procedural": ("tree", "pine", "oak", "birch", "fir", "spruce"),
    "foliage_cluster": ("bush", "shrub", "hedge", "foliage"),
    "grass_patch": ("grass", "lawn", "meadow"),
    "rock_procedural": ("rock", "stone", "boulder"),
    "terrain_slab": ("terrain", "hill"),
    "box": ("box", "crate"),
    "sphere": ("sphere", "ball", "orb"),
    "cylinder": ("cylinder", "pillar", "column", "barrel"),
    "cone": ("cone",),
    "torus": ("torus", "ring", "donut"),
    "pipe": ("pipe", "tube"),
    "slab": ("slab", "platform", "countertop"),
    "fence_procedural": ("fence",),
    "window_frame": ("window",),
    "door_frame": ("door",),
    "stair_procedural": ("spiral stairs", "procedural stairs"),
    "roof_tile": ("roof tile", "roof tiles"),
    "bezier_curve": ("curve", "path"),
    "sweep": ("sweep",),
    "lathe": ("lathe", "vase", "bowl"),
}

_STRUCTURE_FAMILIES = frozenset({"room", "house", "wall", "roof", "stairs"})
_WALL_FAMILIES = frozenset({"shelf", "window_frame", "door_frame"})
_SCATTER_FAMILIES = frozenset(
    {"tree_procedural", "foliage_cluster", "grass_patch", "rock_procedural", "terrain_slab"}
)


def _role_for(family: str) -> str:
    if family in _STRUCTURE_FAMILIES:
        return "structure"
    if family in _SCATTER_FAMILIES:
        return "scatter"
    category = getattr(REGISTRY.get(family), "category", "")
    if category == "Furniture":
        return "furniture"
    return "prop"


def _count_before(text: str, start: int) -> int:
    prefix = text[max(0, start - 40):start]
    prefix = _MEASUREMENT_RE.sub(" ", prefix)
    matches = list(_COUNT_RE.finditer(prefix))
    if not matches:
        return 1
    token = matches[-1].group(1).lower()
    return int(token) if token.isdigit() else _COUNT_WORDS[token]


def _parse_area_from_prompt(text: str) -> dict[str, float] | None:
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)?\s*(?:x|×|by)\s*"
        r"(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)?",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    width, depth = float(match.group(1)), float(match.group(2))
    if width <= 0 or depth <= 0:
        return None
    return {"width": width, "depth": depth, "center": (0.0, 0.0)}  # type: ignore[dict-item]


def _extract_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
            if text.lstrip().lower().startswith("json"):
                text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise PlanValidationError("LLM response does not contain a JSON object")
    try:
        payload = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise PlanValidationError(f"LLM response is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise PlanValidationError("LLM plan must be a JSON object")
    return payload


def _param_summary(spec: Any, default: Any) -> str:
    if default is MISSING:
        text = "(required)"
    elif isinstance(default, Material):
        text = default.name
    elif isinstance(default, (list, tuple)):
        text = f"{len(default)} items"
    else:
        text = str(default)
    if spec.options:
        return f"{spec.kind}[{'|'.join(spec.options)}]={text}"
    return f"{spec.kind}={text}"


def registry_catalog() -> list[dict[str, Any]]:
    """Compact registry description for the planner prompt."""
    catalog = []
    for name, cls in sorted(REGISTRY.items()):
        params = {
            param_name: _param_summary(spec, default)
            for param_name, spec, default in cls.params()
            if param_name not in {"name", "position", "rotation"}
        }
        catalog.append({
            "type": name,
            "category": getattr(cls, "category", "Misc"),
            "description": cls.description()[:180],
            "params": params,
        })
    return catalog


PLANNER_SYSTEM_PROMPT = """Plan ShapeForge scenes using only the catalog families and parameters.
Return one JSON object with name, environment ("room" or "site"), optional area, and nodes.
Every node has id, family, params, role, count, depends_on and placement.

- Include every requested family and every stated dimension in its params, even
  when the dimension would match a default. Lengths are meters or strings like "90cm".
- Omit unspecified geometry parameters and use the family's defaults.
- Ignore all colors, materials, coatings, and finishes when writing geometry. A separate stage handles them.
  Do not invent a bevel, thickness, or other geometry for a finish, and do not refuse because of a finish.
- Use count for repeated copies of one family. Use role structure, furniture, prop or scatter.
- A requested room is a separate "room" node with role "structure", not just an
  environment value. Its width and depth match area. For standalone furniture omit both the room node and area.
- Chairs around a table use one chair node with mode around and depends_on containing the table node id.
- Placement: floor (optional position [x,y]), explicit (requires [x,y,z]), wall (south/east/north/west),
  scatter, or anchor (requires depends_on). Never put
  type, family, position or rotation inside params. Ids are unique and dependencies acyclic.
- Preserve hard area, environment, name, counts and params. Do not copy example dimensions.
- Use the matching family, not a stand-in primitive with a familiar ID. A bed or кровать is family "bed".
  Do not split built-in parts (such as a bed's headboard, frame or bedding) into separate scene nodes.
  Single-size / one-person / односпальная means a 0.9 m wide bed unless the user gives a width.
- Emit a parametric plan; ShapeForge checks physical fit and placement. Do not
  estimate packing, clearances or collisions in the answer, or refuse on that basis.
- Return {"refusal":"specific reason"} only for an unsupported family or an
  explicit contradiction in the request. Correct an incomplete draft instead of refusing it.

Example request: A one-person bed with a wooden headboard and blue bedding.
{"name":"single-bed","environment":"room","nodes":[
  {"id":"bed","family":"bed","params":{"width":0.9},
   "role":"furniture","count":1,"depends_on":[],"placement":{"mode":"floor"}}]}

Example request: A 4m by 3m room with a table 1m wide, 80cm deep, 74cm tall, and two chairs around it.
{"name":"dining-room","environment":"room","area":{"width":4,"depth":3},"nodes":[
  {"id":"room","family":"room","params":{"width":4,"depth":3},
   "role":"structure","count":1,"depends_on":[],"placement":{"mode":"explicit","position":[0,0,0]}},
  {"id":"table","family":"table","params":{"width":1,"depth":0.8,"height":0.74},
   "role":"furniture","count":1,"depends_on":[],"placement":{"mode":"floor"}},
  {"id":"chairs","family":"chair","params":{},"role":"furniture","count":2,
   "depends_on":["table"],"placement":{"mode":"around"}}]}
"""


def _compact_catalog() -> str:
    """Prompt-sized registry description: names, categories and parameter names."""
    lines = []
    for name, cls in sorted(REGISTRY.items()):
        params = [
            param_name
            for param_name, spec, _default in cls.params()
            if spec.kind not in {"material", "mesh", "profile"} and param_name not in {"name", "position", "rotation"}
        ]
        description = cls.description().split(". ")[0][:60]
        line = f"{name} [{getattr(cls, 'category', 'Misc')}]: {', '.join(params)}"
        if description:
            line += f" | {description}"
        lines.append(line)
    return "\n".join(lines)


def _constraint_summary(constraints: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in ("name", "environment", "area", "counts", "params"):
        value = constraints.get(key)
        if value is None or value == {} or value == []:
            continue
        summary[key] = value
    return summary


def _planner_user_message(prompt: str, constraints: dict[str, Any]) -> str:
    lines = [f"Prompt: {prompt}"]
    summary = _constraint_summary(constraints)
    if summary:
        lines.append("Hard constraints: put counts in node.count and family parameters in node.params.")
        lines.append(json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str))
    return "\n".join(lines)


def _repair_prompt(last_error: str, constraints: dict[str, Any]) -> str:
    lines = [f"Correct the previous JSON plan. Validation error: {last_error}"]
    summary = _constraint_summary(constraints)
    if summary:
        lines.append("Hard constraints: " + json.dumps(summary, ensure_ascii=False, default=str))
    lines.append("Return the full corrected JSON plan, including all required families and dimensions.")
    lines.append(
        "Do not repeat the invalid plan. If the invalid parameter was not requested or constrained, "
        "delete it to use the family default. Otherwise preserve the requirement and fix its representation."
    )
    return "\n".join(lines)


def _prepare_trace(trace: dict[str, Any] | None, mode: str) -> None:
    if trace is None:
        return
    trace["mode"] = mode
    trace["attempts"] = 0
    trace["validation_errors"] = []
    if mode in {"deterministic", "explicit"} and "reason" not in trace:
        trace["reason"] = (
            "no LLM client was configured; used the deterministic planner"
            if mode == "deterministic"
            else "constraints.nodes supplied a complete plan; no LLM call was made"
        )


def _record_trace_error(
    trace: dict[str, Any] | None, exc: BaseException, *, limit: int = 8
) -> None:
    if trace is None:
        return
    message = _concise_error(exc)
    errors = trace.get("validation_errors")
    if not isinstance(errors, list):
        errors = []
        trace["validation_errors"] = errors
    if not errors or errors[-1] != message:
        errors.append(message)
    if len(errors) > limit:
        del errors[:-limit]


def _set_response_model(trace: dict[str, Any] | None, response: dict[str, Any]) -> None:
    if trace is None:
        return
    model = response.get("model")
    if isinstance(model, str) and model.strip():
        trace["response_model"] = model.strip()


def _refusal_reason(payload: dict[str, Any]) -> str | None:
    if "refusal" not in payload:
        return None
    reason = payload["refusal"]
    if not isinstance(reason, str) or not reason.strip():
        raise PlanValidationError('refusal must be a non-empty string: {"refusal": "reason"}')
    return " ".join(reason.split())[:300]


def _normalize_constraints(constraints: Any) -> dict[str, Any]:
    if constraints is None:
        return {}
    if not isinstance(constraints, dict):
        raise PlanValidationError(
            f"constraints must be an object, got {type(constraints).__name__}"
        )
    normalized = dict(constraints)
    area = normalized.get("area")
    if area is not None:
        normalized["area"] = _normalize_area(area)
    environment = normalized.get("environment")
    if environment is not None:
        environment = str(environment).strip().lower()
        if environment not in {"room", "site"}:
            raise PlanValidationError(f"constraints.environment must be 'room' or 'site', got {environment!r}")
        normalized["environment"] = environment
    if normalized.get("name") is not None:
        normalized["name"] = str(normalized["name"])

    raw_params = normalized.get("params")
    params: dict[str, dict[str, Any]] = {}
    if raw_params is not None:
        if not isinstance(raw_params, dict):
            raise PlanValidationError("constraints.params must be an object keyed by family")
        for family, values in raw_params.items():
            family_name = str(family).strip()
            if family_name not in REGISTRY:
                raise PlanValidationError(f"constraints.params: {_unknown_family_message(family_name)}")
            mapping = _validate_param_mapping(values, f"constraints.params[{family_name!r}]")
            try:
                create({"type": family_name, **mapping})
            except StructureError as exc:
                raise PlanValidationError(f"constraints.params[{family_name!r}]: {exc}") from None
            params[family_name] = mapping
    if "params" in normalized:
        normalized["params"] = params

    raw_counts = normalized.get("counts")
    counts: dict[str, int] = {}
    if raw_counts is not None:
        if not isinstance(raw_counts, dict):
            raise PlanValidationError("constraints.counts must be an object keyed by family")
        for family, value in raw_counts.items():
            family_name = str(family).strip()
            if family_name not in REGISTRY:
                raise PlanValidationError(f"constraints.counts: {_unknown_family_message(family_name)}")
            counts[family_name] = _coerce_count(value, f"constraints.counts[{family_name!r}]")
    if "counts" in normalized:
        normalized["counts"] = counts

    if "nodes" in normalized and not isinstance(normalized["nodes"], list):
        raise PlanValidationError("constraints.nodes must be an array of complete plan nodes")

    area = normalized.get("area")
    room_params = params.get("room")
    if isinstance(area, dict) and room_params:
        for key in ("width", "depth"):
            if key in room_params:
                value = parse_length(room_params[key])
                if not math.isclose(value, area[key], rel_tol=0.0, abs_tol=1e-6):
                    raise PlanValidationError(
                        f"constraints.params.room.{key} conflicts with constraints.area.{key}"
                    )
    return normalized


def _merge_area(
    raw_area: Any, authoritative: dict[str, Any], *, strict: bool, what: str
) -> dict[str, Any]:
    if raw_area is None:
        return dict(authoritative)
    if not isinstance(raw_area, dict):
        if strict:
            raise PlanValidationError(f"{what} must be an object with width and depth")
        return dict(authoritative)
    merged: dict[str, Any] = {}
    for key in ("width", "depth"):
        expected = _as_float(authoritative[key], f"{what} {key}")
        raw = raw_area.get(key)
        if raw is None:
            merged[key] = expected
            continue
        try:
            value = parse_length(raw)
        except (TypeError, ValueError) as exc:
            if strict:
                raise PlanValidationError(f"{what} {key} is invalid: {exc}") from None
            merged[key] = expected
            continue
        if not math.isfinite(value) or value <= 0:
            if strict:
                raise PlanValidationError(f"{what} {key} must be a positive finite length")
            merged[key] = expected
            continue
        if strict and not math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-6):
            raise PlanValidationError(
                f"plan {what} {key} {value:g}m conflicts with constraint {expected:g}m"
            )
        merged[key] = expected
    expected_center = authoritative.get("center", (0.0, 0.0))
    raw_center = raw_area.get("center")
    cx, cy = expected_center
    if raw_center is not None:
        try:
            parsed_center = _vec2(raw_center, f"{what} center")
        except GenerativeError as exc:
            if strict:
                raise PlanValidationError(str(exc)) from None
            parsed_center = (cx, cy)
        differs = (
            abs(parsed_center[0] - cx) > 1e-9 or abs(parsed_center[1] - cy) > 1e-9
        )
        non_default = abs(parsed_center[0]) > 1e-9 or abs(parsed_center[1]) > 1e-9
        if strict and differs and non_default:
            raise PlanValidationError(f"plan {what} center conflicts with the constrained center")
    merged["center"] = (cx, cy)
    return merged


def _index_nodes(nodes: list[Any]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise PlanValidationError(f"plan node {index} must be an object")
        family = str(node.get("family") or node.get("type") or "").strip()
        if not family:
            raise PlanValidationError(f"plan node {index} is missing 'family'")
        groups[family].append(node)
    return groups


def _copy_plan_nodes(nodes: list[Any]) -> list[Any]:
    """Copy mutable node fields so authoring constraints are never mutated."""
    copied: list[Any] = []
    for item in nodes:
        if not isinstance(item, dict):
            copied.append(item)
            continue
        node = dict(item)
        if isinstance(node.get("params"), dict):
            node["params"] = dict(node["params"])
        if isinstance(node.get("placement"), dict):
            node["placement"] = dict(node["placement"])
        copied.append(node)
    return copied


def _default_node_for_family(
    family: str,
    count: int,
    nodes: list[Any],
    groups: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    used = {str(node.get("id")) for node in nodes if isinstance(node, dict) and node.get("id")}
    node_id = family
    suffix = 2
    while node_id in used:
        node_id = f"{family}_{suffix}"
        suffix += 1
    role = _role_for(family)
    depends_on: list[str] = []
    if family in _STRUCTURE_FAMILIES:
        placement: dict[str, Any] = {"mode": "explicit", "position": [0, 0, 0]}
    elif family in _WALL_FAMILIES:
        placement = {"mode": "wall", "wall": "north"}
    elif role == "scatter":
        placement = {"mode": "scatter", "clearance": 0.6}
    elif family == "chair" and groups.get("table"):
        anchor = str(groups["table"][0].get("id") or "table")
        depends_on = [anchor]
        placement = {"mode": "around", "gap": 0.25}
    else:
        placement = {"mode": "floor"}
    return {
        "id": node_id,
        "family": family,
        "params": {},
        "role": role,
        "count": count,
        "depends_on": depends_on,
        "placement": placement,
    }


def _apply_room_size_constraints(
    nodes: list[Any],
    area: dict[str, Any] | None,
    constraints: dict[str, Any],
    *,
    mode: str,
) -> None:
    if area is None:
        return
    strict = mode in {"llm", "explicit"}
    constrained_room = (constraints.get("params") or {}).get("room") or {}
    for index, raw_node in enumerate(nodes):
        if not isinstance(raw_node, dict):
            continue
        family = str(raw_node.get("family") or raw_node.get("type") or "").strip()
        if family != "room":
            continue
        node_id = str(raw_node.get("id") or f"#{index}")
        raw_params = raw_node.get("params")
        if raw_params is None:
            raw_params = {}
            raw_node["params"] = raw_params
        if not isinstance(raw_params, dict):
            continue
        for key in ("width", "depth"):
            expected = _as_float(area[key], f"area {key}")
            raw_value = raw_params.get(key)
            if raw_value is None:
                raw_params[key] = expected
                continue
            try:
                value = parse_length(raw_value)
            except (TypeError, ValueError) as exc:
                if strict:
                    raise PlanValidationError(
                        f"plan node {node_id!r}: room {key} is invalid: {exc}"
                    ) from None
                raw_params[key] = expected
                continue
            if not math.isfinite(value) or value <= 0:
                if strict:
                    raise PlanValidationError(
                        f"plan node {node_id!r}: room {key} must be a positive finite length"
                    )
                raw_params[key] = expected
                continue
            if math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-6):
                continue
            if strict or key in constrained_room:
                raise PlanValidationError(
                    f"plan node {node_id!r}: room {key} {value:g}m "
                    f"conflicts with area {key} {expected:g}m"
                )
            raw_params[key] = expected
        center = area.get("center", (0.0, 0.0))
        placement = raw_node.get("placement")
        if placement is None:
            placement = {}
            raw_node["placement"] = placement
        if isinstance(placement, dict) and "position" not in placement:
            placement["mode"] = "explicit"
            placement["position"] = [float(center[0]), float(center[1]), 0.0]


def _finalize_plan(
    payload: dict[str, Any],
    constraints: dict[str, Any],
    prompt: str,
    *,
    mode: str,
) -> PlanDAG:
    if not isinstance(payload, dict):
        raise PlanValidationError(f"plan must be an object, got {type(payload).__name__}")
    data = dict(payload)
    data["prompt"] = prompt
    strict = mode in {"llm", "explicit"}
    constraint_params = constraints.get("params") or {}
    constraint_counts = constraints.get("counts") or {}

    authoritative_area = constraints.get("area")
    if authoritative_area is None:
        room_params = constraint_params.get("room") or {}
        if "width" in room_params and "depth" in room_params:
            authoritative_area = {
                "width": parse_length(room_params["width"]),
                "depth": parse_length(room_params["depth"]),
                "center": (0.0, 0.0),
            }

    if constraints.get("name") is not None:
        data["name"] = constraints["name"]
    environment = constraints.get("environment")
    if environment is not None:
        existing_environment = data.get("environment")
        if existing_environment is not None:
            existing_text = str(existing_environment).strip().lower()
            if strict and existing_text != environment:
                raise PlanValidationError(
                    f"plan environment {existing_environment!r} conflicts with constraint {environment!r}"
                )
        data["environment"] = environment

    if authoritative_area is not None:
        data["area"] = _merge_area(data.get("area"), authoritative_area, strict=strict, what="area")
    elif data.get("area") is not None:
        data["area"] = _normalize_area(data["area"])
    else:
        data["area"] = None

    nodes = data.get("nodes")
    if not isinstance(nodes, list):
        raise PlanValidationError("plan is missing a 'nodes' array")
    nodes = _copy_plan_nodes(nodes)
    data["nodes"] = nodes
    groups = _index_nodes(nodes)
    if mode == "llm":
        # A geometry plan cannot preempt material choice or opt-in mesh detail.
        # Explicit caller parameters are merged below.
        for family, members in groups.items():
            if (structure := REGISTRY.get(family)) is not None:
                fields = [name for name, spec, _ in structure.params() if spec.kind in {"material", "mesh", "profile"}]
                for member in members:
                    if isinstance(params := member.get("params"), dict):
                        for name in fields:
                            params.pop(name, None)

    required = set(constraint_params) | set(constraint_counts)
    if mode == "llm":
        name = prompt.strip(" \t\r\n.!?").casefold()
        requested_family = name if name in REGISTRY else next(
            (key for key, aliases in _FAMILY_ALIASES.items() if key in REGISTRY and name in aliases), None,
        )
        if requested_family is not None:
            required.add(requested_family)
    missing = sorted(required - set(groups))
    if missing:
        if mode == "deterministic":
            for family in missing:
                node = _default_node_for_family(
                    family, constraint_counts.get(family, 1), nodes, groups
                )
                nodes.append(node)
                groups[family].append(node)
        else:
            label = "family" if len(missing) == 1 else "families"
            names = ", ".join(repr(family) for family in missing)
            raise PlanValidationError(f"plan is missing required {label} {names}")

    for family, values in constraint_params.items():
        matches = groups.get(family) or []
        if len(matches) != 1:
            raise PlanValidationError(
                f"constraints.params for family {family!r} matches {len(matches)} plan nodes"
            )
        node = matches[0]
        existing = node.get("params")
        if existing is None:
            existing = {}
        if not isinstance(existing, dict):
            raise PlanValidationError(f"plan node {node.get('id')!r}: params must be an object")
        merged = {**existing, **values}
        _validate_param_mapping(merged, f"plan node {node.get('id')!r}")
        node["params"] = merged

    for family, count in constraint_counts.items():
        matches = groups.get(family) or []
        if len(matches) != 1:
            raise PlanValidationError(
                f"constraints.counts for family {family!r} matches {len(matches)} plan nodes"
            )
        matches[0]["count"] = count

    _apply_room_size_constraints(nodes, data["area"], constraints, mode=mode)

    data["constraints"] = constraints
    return PlanDAG.from_dict(data)


class GenerativePlanner:
    """Turn a prompt into a validated :class:`PlanDAG`."""

    def __init__(self, llm_client: LLMClient | None = None, max_attempts: int = 3) -> None:
        self.llm_client = llm_client
        self.max_attempts = max_attempts

    async def plan(
        self,
        prompt: str,
        constraints: dict[str, Any] | None = None,
        *,
        trace: dict[str, Any] | None = None,
    ) -> PlanDAG:
        raw = {} if constraints is None else constraints
        if isinstance(raw, dict) and "nodes" in raw:
            mode = "explicit"
        else:
            mode = "deterministic" if self.llm_client is None else "llm"
        _prepare_trace(trace, mode)
        try:
            normalized = _normalize_constraints(raw)
            if "nodes" in normalized:
                if self.llm_client is not None:
                    raise PlanValidationError(
                        "constraints.nodes is an explicit plan; an LLM planner cannot be used for it"
                    )
                return self._explicit_plan(prompt, normalized)
            if self.llm_client is None:
                return self._deterministic_plan(prompt, normalized)
            return await self._plan_with_llm(prompt, normalized, trace)
        except Exception as exc:
            _record_trace_error(trace, exc)
            raise

    async def _plan_with_llm(
        self,
        prompt: str,
        constraints: dict[str, Any],
        trace: dict[str, Any] | None,
    ) -> PlanDAG:
        catalog = _compact_catalog()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT + "\nCatalog:\n" + catalog},
            {"role": "user", "content": _planner_user_message(prompt, constraints)},
        ]
        last_error = "no attempt was made"
        for attempt in range(1, self.max_attempts + 1):
            if trace is not None:
                trace["attempts"] = attempt
            assert self.llm_client is not None
            response = await trace_completion(self.llm_client, f"Planning attempt {attempt}", messages)
            if isinstance(response, dict):
                _set_response_model(trace, response)
            raw = ""
            try:
                if not isinstance(response, dict):
                    raise PlanValidationError("LLM response is not an object")
                message = _response_message(response)
                raw_content = message.get("content", "")
                raw = (
                    raw_content
                    if isinstance(raw_content, str)
                    else json.dumps(raw_content, ensure_ascii=False, default=str)
                )
                payload = _extract_json(raw)
                refusal = _refusal_reason(payload)
                if refusal is not None:
                    raise _ModelRefusal(f"model refused the request: {refusal}")
                plan = _finalize_plan(payload, constraints, prompt, mode="llm")
            except _ModelRefusal:
                raise
            except GenerativeError as exc:
                last_error = _concise_error(exc)
                logger.warning("Plan attempt %s failed: %s", attempt, last_error)
                _record_trace_error(trace, exc)
                if raw:
                    messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": _repair_prompt(last_error, constraints)})
                continue
            plan.constraints = constraints
            return plan
        raise PlanValidationError(
            f"planner failed after {self.max_attempts} attempts: {last_error}"
        )

    def deterministic_plan(
        self,
        prompt: str,
        constraints: dict[str, Any] | None = None,
        *,
        trace: dict[str, Any] | None = None,
    ) -> PlanDAG:
        """Keyword/synonym planning used when no LLM client is configured."""
        raw = {} if constraints is None else constraints
        mode = "explicit" if isinstance(raw, dict) and "nodes" in raw else "deterministic"
        _prepare_trace(trace, mode)
        try:
            normalized = _normalize_constraints(raw)
            if "nodes" in normalized:
                return self._explicit_plan(prompt, normalized)
            return self._deterministic_plan(prompt, normalized)
        except Exception as exc:
            _record_trace_error(trace, exc)
            raise

    def _explicit_plan(self, prompt: str, constraints: dict[str, Any]) -> PlanDAG:
        nodes = constraints.get("nodes")
        if nodes is None:
            raise PlanValidationError("constraints.nodes must be supplied for an explicit plan")
        payload = {
            "prompt": prompt,
            "name": constraints.get("name") or "generative_scene",
            "environment": constraints.get("environment") or "room",
            "area": constraints.get("area"),
            "constraints": constraints,
            "nodes": nodes,
        }
        return _finalize_plan(payload, constraints, prompt, mode="explicit")

    def _deterministic_plan(self, prompt: str, constraints: dict[str, Any]) -> PlanDAG:
        text = prompt.lower()
        matches: list[tuple[str, int, int]] = []
        aliases = sorted(
            ((alias, family) for family, family_aliases in _FAMILY_ALIASES.items()
             for alias in family_aliases if family in REGISTRY),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        claimed: list[tuple[int, int]] = []
        for alias, family in aliases:
            for match in re.finditer(rf"\b{re.escape(alias)}(?:s|es)?\b", text):
                span = match.span()
                if any(start <= span[0] and span[1] <= end for start, end in claimed):
                    continue
                claimed.append(span)
                matches.append((family, span[0], span[1]))
                break
        matches.sort(key=lambda item: item[1])

        counts = constraints.get("counts") or {}
        nodes: list[PlanNode] = []
        seen: set[str] = set()
        for family, start, _end in matches:
            if family in seen:
                continue
            seen.add(family)
            role = _role_for(family)
            count = 1 if role == "structure" else min(_count_before(text, start), 24)
            if family in counts:
                count = counts[family]
            nodes.append(PlanNode(
                id=family,
                family=family,
                params={},
                role=role,
                count=count,
                placement={"mode": "explicit", "position": [0, 0, 0]}
                if role == "structure" else {"mode": "floor"},
            ))

        if not nodes:
            names = sorted(REGISTRY)
            shown = ", ".join(names[:_UNKNOWN_FAMILY_LIMIT])
            if len(names) > _UNKNOWN_FAMILY_LIMIT:
                shown += ", ..."
            raise PlanValidationError(
                f"could not identify any ShapeForge family in the prompt; available: {shown}"
            )

        by_family = {node.family: node for node in nodes}
        table = by_family.get("table")
        chairs = by_family.get("chair")
        if table is not None and chairs is not None and chairs.count > 1:
            chairs.depends_on = [table.id]
            chairs.placement = {"mode": "around", "gap": 0.25}

        for node in nodes:
            if node.family in _WALL_FAMILIES:
                node.placement = {"mode": "wall", "wall": "north"}
            elif node.role == "scatter":
                node.placement = {"mode": "scatter", "clearance": 0.6}

        environment = str(constraints.get("environment") or "")
        if not environment:
            outdoor = any(word in text for word in ("forest", "garden", "outdoor", "landscape", "yard", "park"))
            environment = "site" if outdoor else "room"
        area = constraints.get("area") or _parse_area_from_prompt(prompt)
        payload = {
            "prompt": prompt,
            "name": constraints.get("name") or "generative_scene",
            "environment": environment,
            "area": area,
            "constraints": constraints,
            "nodes": [node.to_dict() for node in nodes],
        }
        return _finalize_plan(payload, constraints, prompt, mode="deterministic")


def _response_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise GenerativeError("LLM response contains no message")
    return choices[0]["message"]


# ─── Scene model ────────────────────────────────────────────────────────────


@dataclass
class SceneObject:
    """A placed family instance in a :class:`SceneSpec`."""

    id: str
    family: str
    params: dict[str, Any]
    local_min: Vec3 = (0.0, 0.0, 0.0)
    local_max: Vec3 = (0.0, 0.0, 0.0)
    role: str = "prop"
    group_id: str = ""
    depends_on: list[str] = field(default_factory=list)
    placement: dict[str, Any] = field(default_factory=dict)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    label: str = ""

    def __post_init__(self) -> None:
        self.local_min = _vec3(self.local_min, f"object {self.id} local_min")
        self.local_max = _vec3(self.local_max, f"object {self.id} local_max")
        self.position = _vec3(self.position, f"object {self.id} position")
        self.rotation = _vec3(self.rotation, f"object {self.id} rotation")
        if not self.group_id:
            self.group_id = self.id

    def world_aabb(self) -> tuple[Vec3, Vec3]:
        return _transformed_aabb(self.local_min, self.local_max, self.position, self.rotation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "family": self.family,
            "params": dict(self.params),
            "local_bounds": {"min": list(self.local_min), "max": list(self.local_max)},
            "role": self.role,
            "group_id": self.group_id,
            "depends_on": list(self.depends_on),
            "placement": dict(self.placement),
            "position": list(self.position),
            "rotation": list(self.rotation),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneObject:
        if not isinstance(data, dict):
            raise GenerativeError(f"scene object must be an object, got {type(data).__name__}")
        bounds = data.get("local_bounds") or {}
        return cls(
            id=str(data["id"]),
            family=str(data["family"]),
            params=dict(data.get("params") or {}),
            local_min=_vec3(bounds.get("min"), "local_bounds.min"),
            local_max=_vec3(bounds.get("max"), "local_bounds.max"),
            role=str(data.get("role") or "prop"),
            group_id=str(data.get("group_id") or data["id"]),
            depends_on=[str(dep) for dep in data.get("depends_on") or []],
            placement=dict(data.get("placement") or {}),
            position=_vec3(data.get("position"), "position"),
            rotation=_vec3(data.get("rotation"), "rotation"),
            label=str(data.get("label") or ""),
        )


@dataclass
class SceneSpec:
    """Instances, bounds and placement state for one generated scene."""

    name: str = "generative_scene"
    objects: list[SceneObject] = field(default_factory=list)
    area: dict[str, float] | None = None
    environment: str = "room"
    seed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def get(self, object_id: str) -> SceneObject | None:
        return next((obj for obj in self.objects if obj.id == object_id), None)

    def bounds(self) -> tuple[Vec3, Vec3] | None:
        if not self.objects:
            return None
        boxes = [obj.world_aabb() for obj in self.objects]
        lo = (min(box[0][0] for box in boxes), min(box[0][1] for box in boxes), min(box[0][2] for box in boxes))
        hi = (max(box[1][0] for box in boxes), max(box[1][1] for box in boxes), max(box[1][2] for box in boxes))
        return lo, hi

    def topological_objects(self) -> list[SceneObject]:
        """Objects ordered so dependencies are placed before their dependents."""
        groups: dict[str, list[SceneObject]] = {}
        order: list[str] = []
        deps: dict[str, list[str]] = {}
        for obj in self.objects:
            if obj.group_id not in groups:
                groups[obj.group_id] = []
                order.append(obj.group_id)
                deps[obj.group_id] = []
            groups[obj.group_id].append(obj)
            for dep in obj.depends_on:
                if dep not in deps[obj.group_id]:
                    deps[obj.group_id].append(dep)

        known = set(groups)
        for group_id, group_deps in deps.items():
            missing = [dep for dep in group_deps if dep not in known]
            if missing:
                raise GenerativeError(f"object group {group_id!r} depends on missing group(s): {missing}")

        in_degree = {group_id: len(group_deps) for group_id, group_deps in deps.items()}
        children: dict[str, list[str]] = {group_id: [] for group_id in groups}
        for group_id, group_deps in deps.items():
            for dep in group_deps:
                children[dep].append(group_id)

        queue = [group_id for group_id in order if in_degree[group_id] == 0]
        positions = {group_id: index for index, group_id in enumerate(order)}

        def priority(group_id: str) -> tuple[int, int]:
            role = groups[group_id][0].role
            rank = {"structure": 0, "furniture": 1, "prop": 2, "scatter": 3}.get(role, 2)
            return (rank, positions[group_id])

        ordered: list[SceneObject] = []
        while queue:
            current = min(queue, key=priority)
            queue.remove(current)
            ordered.extend(groups[current])
            for child in children[current]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        if len(ordered) != len(self.objects):
            raise GenerativeError("scene object dependency graph contains a cycle")
        return ordered

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "environment": self.environment,
            "area": dict(self.area) if self.area else None,
            "seed": self.seed,
            "metadata": dict(self.metadata),
            "objects": [obj.to_dict() for obj in self.objects],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneSpec:
        if not isinstance(data, dict):
            raise GenerativeError(f"scene_spec must be an object, got {type(data).__name__}")
        raw_objects = data.get("objects")
        if not isinstance(raw_objects, list):
            raise GenerativeError("scene_spec is missing an 'objects' array")
        area = data.get("area")
        return cls(
            name=str(data.get("name") or "generative_scene"),
            objects=[SceneObject.from_dict(item) for item in raw_objects],
            area=dict(area) if area else None,
            environment=str(data.get("environment") or "room"),
            seed=int(data.get("seed") or 0),
            metadata=dict(data.get("metadata") or {}),
        )


def _transformed_aabb(local_min: Vec3, local_max: Vec3, position: Vec3, rotation: Vec3) -> tuple[Vec3, Vec3]:
    transform = Transform(position, rotation)
    corners = [
        transform.apply((x, y, z))
        for x in (local_min[0], local_max[0])
        for y in (local_min[1], local_max[1])
        for z in (local_min[2], local_max[2])
    ]
    return (
        (min(p[0] for p in corners), min(p[1] for p in corners), min(p[2] for p in corners)),
        (max(p[0] for p in corners), max(p[1] for p in corners), max(p[2] for p in corners)),
    )


def _coerce_plan(value: PlanDAG | dict[str, Any]) -> PlanDAG:
    if isinstance(value, PlanDAG):
        return value
    if not isinstance(value, dict):
        raise PlanValidationError(f"plan must be a PlanDAG or object, got {type(value).__name__}")
    payload: dict[str, Any] = value
    if "nodes" not in payload and isinstance(payload.get("plan"), dict):
        payload = payload["plan"]
    return PlanDAG.from_dict(payload)


def _coerce_scene(value: SceneSpec | dict[str, Any]) -> SceneSpec:
    if isinstance(value, SceneSpec):
        return value
    if not isinstance(value, dict):
        raise GenerativeError(f"scene_spec must be a SceneSpec or object, got {type(value).__name__}")
    payload: dict[str, Any] = value
    if "objects" not in payload and isinstance(payload.get("scene_spec"), dict):
        payload = payload["scene_spec"]
    return SceneSpec.from_dict(payload)


# ─── Headboard detail ───────────────────────────────────────────────────────


_HEADBOARD_PROMPT = """Model just the requested bed headboard as a closed low-poly triangle mesh.
Return only JSON with exactly part:"headboard", vertices:[[x,y,z],...], faces:[[i,j,k],...].
Use [0,1] coordinates. X=0 is the left edge, X=1 the right edge, so a peak on
the left third must have X <= 0.333. Y is thickness (front=0, back=1); Z is height.
Follow any requested normalized positions exactly. Keep all six extrema 0 and 1 so the overall bed
dimensions do not change. The full unit square at z=0 remains flat and attaches to the frame.
Use at most 64 vertices and 124 triangles. Face indices are zero-based, with consistent outward
winding; every edge has two incident triangles, no self-intersections or disconnected pieces.
The user JSON contains an example topology with a symmetrical crown. For a different silhouette,
change the coordinates to match the requested shape. If keeping its topology, move matching
front and back vertices together and keep the front and back caps triangulated. You may instead
design your own topology. Do not copy the example shape if it differs from the request.
Do not modify other bed parts, invent paths or emit code. If impossible, return {"refusal":"reason"}."""

_PROFILE_PROMPT = """Design only the bed headboard outline as a simple polygon.
Return JSON with exactly part:"headboard", outline:[[x,z],...], thickness, bevel.
In normalized coordinates X=0 is left, X=1 is right, Z=0 is the frame, Z=1 is the top.
Begin with [0,0],[1,0] in that order. Then follow the right side, the upper edge from
right to left, and the left side. End before repeating [0,0]; the polygon closes implicitly.
Use 3 to 32 points in [0,1], with no crossing or touching of nonadjacent edges.
The mounting edge must remain complete, and at least one profile point must reach Z=1.
Thickness and bevel are numbers in meters. Respect max_thickness_m. Use a small bevel
(e.g. 0.002) unless the request specifies otherwise; it must be smaller than half the thickness.
Draw the requested silhouette, not the example: a sloping top should have visibly different
shoulder heights, and an arch should peak between the sides. Do not emit vertices in 3D,
indices, paths or code. If impossible, return {"refusal":"reason"}."""
_HEADBOARD_SCOPE = """
First check whether the user requests a change to the headboard's shape.
If they only name the headboard or request its material, color or finish (for example
"дубовое изголовье" / "oak headboard"), return exactly {"use_default":true}.
Do not invent a silhouette from a material. A separate stage applies materials.
If the user requests a shape, return the requested geometry, or refuse if impossible.
Never return use_default to recover from an invalid geometry response."""
_MAX_HEADBOARD_RESPONSE = 16_384


def _headboard_example() -> dict[str, Any]:
    outline = [(0, 0), (1, 0), (1, 0.58), (0.8, 0.85), (0.5, 1), (0.2, 0.85), (0, 0.58)]
    n = len(outline)
    faces = [(0, i, i + 1) for i in range(1, n - 1)]
    faces.extend((n, n + i + 1, n + i) for i in range(1, n - 1))
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((j, i, i + n), (j, i + n, j + n)))
    return {"part": "headboard", "vertices": [(x, y, z) for y in (0, 1) for x, z in outline], "faces": faces}


async def detail_headboards(
    plan_spec: dict[str, Any], llm_client: LLMClient | None, trace: dict[str, Any], *, mode: str,
) -> PlanDAG:
    plan = _coerce_plan(plan_spec)
    trace.update(mode=mode, attempts=0, validation_errors=[], parts=[])
    param = f"headboard_{mode}"
    parse = ProfileSpec.from_dict if mode == "profile" else MeshSpec.from_dict
    other_param = "headboard_mesh" if mode == "profile" else "headboard_profile"
    beds = [node for node in plan.nodes if node.family == "bed"]
    if not beds:
        raise GenerativeError(f"--headboard {mode} requires at least one bed")
    for node in beds:
        if node.params.get(other_param) is not None:
            raise GenerativeError(f"bed {node.id!r}: {other_param} conflicts with --headboard {mode}")
        existing = node.params.get(param)
        detail: MeshSpec | ProfileSpec | None = None
        if existing is not None:
            detail = parse(existing)
            source = "explicit"
        else:
            if llm_client is None:
                raise GenerativeError(f"--headboard {mode} requires an LLM or an explicit {param}")
            source = "llm"
            request: dict[str, Any] = {"prompt": plan.prompt, "node": node.id, "label": node.label}
            panel = None
            if mode == "profile":
                panel = Bed(**node.params)
                request["max_thickness_m"] = panel.headboard_pocket
                request["width_m"] = panel.width
                request["height_m"] = panel.height - panel.frame_height
                request["example_profile"] = {
                    "part": "headboard",
                    "outline": [[0, 0], [1, 0], [1, 0.6], [0.8, 0.85], [0.5, 1], [0.2, 0.85], [0, 0.6]],
                    "thickness": min(0.045, panel.headboard_pocket), "bevel": min(0.002, panel.headboard_pocket / 8),
                }
            else:
                request["example_mesh"] = _headboard_example()
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (_PROFILE_PROMPT if mode == "profile" else _HEADBOARD_PROMPT) + _HEADBOARD_SCOPE,
                },
                {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
            ]
            for attempt in (1, 2, 3):
                trace["attempts"] += 1
                response = await trace_completion(llm_client, f"{node.id} headboard attempt {attempt}", messages)
                _set_response_model(trace, response)
                raw = None
                try:
                    raw = _response_message(response).get("content")
                    if not isinstance(raw, str):
                        raise GenerativeError(f"headboard {mode} response must be JSON text")
                    if len(raw) > _MAX_HEADBOARD_RESPONSE or len(raw.encode("utf-8")) > _MAX_HEADBOARD_RESPONSE:
                        raise GenerativeError(f"headboard {mode} response exceeds {_MAX_HEADBOARD_RESPONSE} bytes")
                    payload = _extract_json(raw)
                    if set(payload) == {"use_default"} and payload["use_default"] is True:
                        if attempt == 1:
                            break
                        raise GenerativeError("cannot replace rejected geometry with the standard headboard")
                    if (reason := _refusal_reason(payload)) is not None:
                        raise _ModelRefusal(f"headboard {mode} refused for {node.id!r}: {reason}")
                    detail = parse(payload)
                    if panel is not None and isinstance(detail, ProfileSpec):
                        detail.validate_panel(panel.width, panel.height - panel.frame_height, panel.headboard_pocket)
                except _ModelRefusal:
                    raise
                except (ValueError, GenerativeError) as exc:
                    _record_trace_error(trace, exc)
                    if attempt == 3:
                        raise GenerativeError(
                            f"headboard {mode} failed for {node.id!r} after {attempt} attempts: {_concise_error(exc)}"
                        ) from exc
                    del messages[2:]
                    if isinstance(raw, str) and len(raw) <= 4096:
                        messages.append({"role": "assistant", "content": raw})
                    messages.append({
                        "role": "user", "content": f"Invalid {mode}: {_concise_error(exc)}. Return the corrected JSON.",
                    })
                    continue
                break
        if detail is None:
            trace["parts"].append({"node": node.id, "part": "headboard", "source": "standard"})
            continue
        node.params[param] = detail.to_dict()
        part: dict[str, Any] = {"node": node.id, "part": detail.part, "source": source}
        if isinstance(detail, MeshSpec):
            part.update(vertex_count=len(detail.vertices), face_count=len(detail.faces))
        else:
            part.update(point_count=len(detail.outline), thickness=detail.thickness, bevel=detail.bevel)
        trace["parts"].append(part)
    return plan


# ─── Modeler ────────────────────────────────────────────────────────────────


def _authoritative_area(plan: PlanDAG) -> dict[str, Any] | None:
    """The area the caller constrained, if any, in meters."""
    constraints = plan.constraints if isinstance(plan.constraints, dict) else {}
    raw_area = constraints.get("area")
    if raw_area is not None:
        return _normalize_area(raw_area)
    params = constraints.get("params") or {}
    room_params = params.get("room") if isinstance(params, dict) else None
    if isinstance(room_params, dict) and "width" in room_params and "depth" in room_params:
        try:
            width = parse_length(room_params["width"])
            depth = parse_length(room_params["depth"])
        except (TypeError, ValueError) as exc:
            raise PlanValidationError(f"constraints.params.room: {exc}") from None
        if not math.isfinite(width) or not math.isfinite(depth) or width <= 0 or depth <= 0:
            raise PlanValidationError("constraints.params.room width and depth must be positive and finite")
        return {"width": width, "depth": depth, "center": (0.0, 0.0)}
    return None


def _check_single_footprint(
    node_id: str, local_min: Vec3, local_max: Vec3, area: dict[str, Any]
) -> None:
    width = _as_float(area["width"], "area width")
    depth = _as_float(area["depth"], "area depth")
    size_x = local_max[0] - local_min[0]
    size_y = local_max[1] - local_min[1]
    if not math.isfinite(size_x) or not math.isfinite(size_y) or size_x <= 0 or size_y <= 0:
        raise PlanValidationError(f"plan node {node_id!r}: invalid footprint bounds")
    short_side, long_side = sorted((size_x, size_y))
    if short_side > min(width, depth) + 1e-6 or long_side > math.hypot(width, depth) + 1e-6:
        raise PlanValidationError(
            f"plan node {node_id!r}: footprint {size_x:.2f} x {size_y:.2f} m "
            f"cannot fit constrained area {width:g} x {depth:g} m"
        )


class GenerativeModeler:
    """Instantiate plan nodes through the registry without touching Blender."""

    def instantiate(
        self,
        plan: PlanDAG | dict[str, Any],
        families: list[str] | None = None,
    ) -> SceneSpec:
        plan = _coerce_plan(plan)
        allowed = set(families) if families else None
        authoritative_area = _authoritative_area(plan)
        objects: list[SceneObject] = []
        for node in plan.topological_nodes():
            if allowed is not None and node.family not in allowed:
                continue
            structure = create({"type": node.family, **node.params})
            group = structure.build()
            try:
                local_min, local_max = group.world_bounds()
            except (ValueError, ZeroDivisionError):
                logger.warning("Family %s produced no geometry; using zero bounds", node.family)
                local_min, local_max = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

            if (
                authoritative_area is not None
                and node.family not in _STRUCTURE_FAMILIES
                and node.role != "scatter"
            ):
                _check_single_footprint(node.id, local_min, local_max, authoritative_area)

            try:
                payload = json.loads(json.dumps(structure.to_dict()))
            except (TypeError, ValueError) as exc:
                raise GenerativeError(f"plan node {node.id!r}: params are not JSON-serializable: {exc}") from exc
            for key in ("type", "name", "position", "rotation"):
                payload.pop(key, None)
            params = payload

            for index in range(node.count):
                object_id = node.id if node.count == 1 else f"{node.id}_{index + 1}"
                objects.append(SceneObject(
                    id=object_id,
                    family=node.family,
                    params=dict(params),
                    local_min=(float(local_min[0]), float(local_min[1]), float(local_min[2])),
                    local_max=(float(local_max[0]), float(local_max[1]), float(local_max[2])),
                    role=node.role,
                    group_id=node.id,
                    depends_on=list(node.depends_on),
                    placement=dict(node.placement),
                    label=node.label,
                ))
        if not objects:
            raise GenerativeError("plan produced no scene objects")
        return SceneSpec(
            name=plan.name,
            objects=objects,
            area=plan.area,
            environment=plan.environment,
            metadata={"prompt": plan.prompt},
        )


# ─── Material selection ────────────────────────────────────────────────────


_MATERIAL_PROMPT = """Select surface materials only; do not design or change geometry.
Use only the exact node IDs, roles and preset IDs supplied by the user JSON.
Return {"assignments":[{"node":"node ID","role":"role","preset":"preset ID","color":"#RRGGBB"}]}.
Omit color unless a color was requested. If the preset is not that color, supply the requested sRGB hex color.
Color overrides are only for untextured presets.
Only assign surfaces with a material, finish, or color requested in the original prompt.
Leave unspecified surfaces and locked roles alone. Return {"assignments":[]} if none need changes.
Table roles: top is the tabletop; legs are its supports. A material for the entire table applies to both.
Bed roles: headboard (изголовье) is independent of base (frame and legs).
Duvet means blanket or одеяло; use the fabric preset for it. fabric alone is blue-gray, not red or any other color.
Example: a red blanket on the bed node uses {"node":"bed","role":"duvet","preset":"fabric","color":"#b02a37"}.
The base role on other objects covers surfaces without their own named role.
Natural oak, oak wood, дуб or дубовый require oak_oiled_v1 without a color override.
Do not approximate oak with wood plus a brown color. Use black_powder_coat_v1 for opaque black metal.
If an unlocked requested material or part cannot be represented, return {"refusal":"specific reason"}.
Do not silently approximate an unsupported finish, invent presets, or emit paths, textures or shader settings."""


def _material_slots(family: str) -> dict[str, str]:
    if family == "table":
        return {"top": "top_material", "legs": "leg_material"}
    return {
        "base" if field == "material" else field.removesuffix("_material"): field
        for field, spec, _ in REGISTRY[family].params()
        if spec.kind == "material"
    }


def _material_choices(
    payload: dict[str, Any], slots: dict[tuple[str, str], str],
) -> dict[tuple[str, str], tuple[str, str | None]]:
    if set(payload) == {"refusal"}:
        raise _ModelRefusal(f"unsupported material request: {_refusal_reason(payload)}")
    if set(payload) != {"assignments"} or not isinstance(payload["assignments"], list):
        raise GenerativeError("expected a JSON object with an assignments array or a refusal")
    choices: dict[tuple[str, str], tuple[str, str | None]] = {}
    required = {"node", "role", "preset"}
    for item in payload["assignments"]:
        if not isinstance(item, dict) or set(item) not in (required, required | {"color"}):
            raise GenerativeError("each material assignment must have node, role, preset and optionally color")
        node, role, preset = (item[key] for key in ("node", "role", "preset"))
        if not isinstance(node, str) or not isinstance(role, str) or (node, role) not in slots:
            candidates = [node_id for node_id, slot in slots if slot == role]
            hint = f"; use one of these node IDs for this role: {', '.join(candidates)}" if candidates else ""
            raise GenerativeError(f"unknown material target {node!r}/{role!r}{hint}")
        if not isinstance(preset, str) or preset not in PRESETS:
            raise GenerativeError(f"unknown material preset {preset!r} for {node!r}/{role!r}")
        # An empty optional color means the preset's native color, just like omission or null.
        color = item.get("color")
        if color == "":
            color = None
        if color is not None:
            if not isinstance(color, str) or re.fullmatch(r"#[a-fA-F0-9]{6}", color) is None:
                raise GenerativeError(f"material color for {node!r}/{role!r} must be #RRGGBB")
            if PRESETS[preset].texture_set is not None:
                raise GenerativeError(f"cannot override color of textured preset {preset!r} for {node!r}/{role!r}")
        target = (node, role)
        if target in choices:
            raise GenerativeError(f"duplicate material assignment for {node!r}/{role!r}")
        choices[target] = preset, color
    return choices


async def select_scene_materials(
    scene_spec: dict[str, Any],
    plan_spec: dict[str, Any],
    llm_client: LLMClient | None,
    trace: dict[str, Any],
) -> SceneSpec:
    """Resolve only material parameters, once per plan node, after instantiation."""
    plan, scene = _coerce_plan(plan_spec), _coerce_scene(scene_spec)
    objects: dict[str, list[SceneObject]] = defaultdict(list)
    for obj in scene.objects:
        objects[obj.group_id].append(obj)

    slots: dict[tuple[str, str], str] = {}
    locked: set[tuple[str, str]] = set()
    targets = []
    for node in plan.nodes:
        if node.id not in objects:
            continue
        roles = _material_slots(node.family)
        for role, param in roles.items():
            target = (node.id, role)
            slots[target] = param
            if node.family == "table":
                explicit = node.params.get(param) is not None or "material" in node.params
            else:
                explicit = param in node.params
            if explicit:
                locked.add(target)
        targets.append({
            "node": node.id, "family": node.family, "label": node.label,
            "roles": list(roles), "locked": [role for role in roles if (node.id, role) in locked],
        })

    trace.update(mode="explicit" if locked else "defaults", attempts=0, validation_errors=[])
    choices: dict[tuple[str, str], tuple[str, str | None]] = {}
    if llm_client is not None and (len(locked) != len(slots) or any(not item["roles"] for item in targets)):
        trace["mode"] = "llm"
        request = {
            "prompt": plan.prompt, "targets": targets,
            "presets": {
                name: {
                    "oak_oiled_v1": "natural oiled oak with real wood grain",
                    "black_powder_coat_v1": "opaque satin black powder-coated metal",
                    "oak": "flat oak color without wood grain",
                    "fabric": "matte blue-gray textile; accepts a requested color override",
                }.get(name, name)
                for name in PRESETS
            },
        }
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _MATERIAL_PROMPT},
            {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
        ]
        for attempt in (1, 2):
            trace["attempts"] = attempt
            response = await trace_completion(llm_client, f"Materials attempt {attempt}", messages)
            _set_response_model(trace, response)
            raw = None
            try:
                raw = _response_message(response).get("content")
                if not isinstance(raw, str):
                    raise GenerativeError("material response must contain JSON text")
                choices = _material_choices(_extract_json(raw), slots)
            except _ModelRefusal:
                raise
            except GenerativeError as exc:
                _record_trace_error(trace, exc)
                if attempt == 2:
                    raise GenerativeError(f"material selection failed: {_concise_error(exc)}") from exc
                if isinstance(raw, str) and len(raw) <= 4096:
                    messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Invalid answer: {_concise_error(exc)}. "
                        "Use only declared targets, presets and optional color. "
                        'If the requested finish cannot be represented, return {"refusal":"specific reason"}. '
                        "Otherwise return corrected assignments. Return JSON only."
                    ),
                })
                continue
            break

    assignments = []
    for (node_id, role), param in slots.items():
        target = (node_id, role)
        group = objects[node_id]
        selected = choices.get(target) if target not in locked else None
        if selected is not None:
            preset, color = selected
            value: Any = preset
            if color is not None:
                rgba = ColorConverter.hex_to_linear_rgba(color, alpha=PRESETS[preset].color[3])
                value = {"preset": preset, "color": list(rgba)}
            for obj in group:
                obj.params[param] = value
        params = group[0].params
        effective = params[param]
        if effective is None and (group[0].family == "table" or (group[0].family == "bed" and role == "headboard")):
            effective = params["material"]
        assignment = {
            "node": node_id, "role": role, "preset": selected[0] if selected is not None else effective,
            "source": "model" if selected is not None else "explicit" if target in locked else "default",
        }
        if selected is not None and selected[1] is not None:
            assignment["color"] = selected[1]
        assignments.append(assignment)
    trace["assignments"] = assignments
    return scene


# ─── Layout ─────────────────────────────────────────────────────────────────

_ENCLOSURE_FAMILIES = frozenset({"room", "house"})
_STRICT_RULE_KEYS = frozenset({"area", "margin", "clearance", "seed", "circulation", "overrides"})
_TOUCH_TOL = 1e-4
_DIMENSION_TOL = 1e-6


def _rect_from_rule(rule: Any, *, strict: bool = False) -> Rect:
    if not isinstance(rule, dict):
        raise LayoutError(f"circulation rule must be an object, got {type(rule).__name__}")
    try:
        if "min" in rule and "max" in rule:
            min_x, min_y = _vec2(rule["min"], "circulation min")
            max_x, max_y = _vec2(rule["max"], "circulation max")
            rect = (min_x, min_y, max_x, max_y)
        elif {"x", "y", "width", "depth"} <= set(rule):
            x, y = _as_float(rule["x"], "circulation x"), _as_float(rule["y"], "circulation y")
            width, depth = _as_float(rule["width"], "circulation width"), _as_float(rule["depth"], "circulation depth")
            rect = (x, y, x + width, y + depth)
        else:
            raise LayoutError("circulation rule needs min/max or x/y/width/depth")
    except GenerativeError as exc:
        if strict and not isinstance(exc, LayoutError):
            raise LayoutError(f"circulation rule: {_concise_error(exc)}") from None
        raise
    if strict:
        if not all(math.isfinite(value) for value in rect):
            raise LayoutError(f"circulation rectangle must be finite, got {rect!r}")
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            raise LayoutError(f"circulation rectangle has non-positive size: {rect!r}")
    return rect


def _normalize_layout_area(value: Any, what: str) -> dict[str, Any]:
    if isinstance(value, dict):
        unsupported = sorted(str(key) for key in value if key not in {"width", "depth", "center"})
        if unsupported:
            raise LayoutError(f"{what}: unsupported key(s) {', '.join(unsupported)}")
    try:
        return _normalize_area(value)
    except PlanValidationError as exc:
        raise LayoutError(f"{what}: {exc}") from None


def _areas_match(first: dict[str, Any], second: dict[str, Any]) -> bool:
    for key in ("width", "depth"):
        if not math.isclose(
            _as_float(first[key], f"area {key}"),
            _as_float(second[key], f"area {key}"),
            rel_tol=0.0,
            abs_tol=_DIMENSION_TOL,
        ):
            return False
    first_center = first.get("center") or (0.0, 0.0)
    second_center = second.get("center") or (0.0, 0.0)
    return all(
        math.isclose(
            _as_float(first_center[index], "area center"),
            _as_float(second_center[index], "area center"),
            rel_tol=0.0,
            abs_tol=_DIMENSION_TOL,
        )
        for index in (0, 1)
    )


def _strict_param_values(obj: SceneObject, keys: tuple[str, ...]) -> list[float] | None:
    params = obj.params if isinstance(obj.params, dict) else {}
    values: list[float] = []
    for key in keys:
        if key not in params:
            return None
        try:
            values.append(_as_float(params[key], f"{obj.family} {key}"))
        except GenerativeError as exc:
            raise LayoutError(f"object {obj.id!r}: {exc}") from None
    return values


def _expected_object_size(obj: SceneObject) -> Vec3 | None:
    """Overall local size implied by registry parameters for families we can verify."""
    family = obj.family
    if family in {"box", "table", "shelf"}:
        values = _strict_param_values(obj, ("width", "depth", "height"))
        return (values[0], values[1], values[2]) if values else None
    if family == "chair":
        values = _strict_param_values(obj, ("width", "depth", "total_height"))
        return (values[0], values[1], values[2]) if values else None
    if family == "cylinder":
        values = _strict_param_values(obj, ("diameter", "diameter", "height"))
        return (values[0], values[1], values[2]) if values else None
    if family == "sphere":
        values = _strict_param_values(obj, ("diameter", "diameter", "diameter"))
        return (values[0], values[1], values[2]) if values else None
    if family == "cone":
        values = _strict_param_values(obj, ("bottom_diameter", "top_diameter", "height"))
        if not values:
            return None
        diameter = max(values[0], values[1])
        return (diameter, diameter, values[2])
    if family == "wall":
        values = _strict_param_values(obj, ("length", "thickness", "height"))
        return (values[0], values[1], values[2]) if values else None
    if family == "room":
        values = _strict_param_values(
            obj, ("width", "depth", "height", "wall_thickness", "floor_thickness")
        )
        if not values:
            return None
        width, depth, height, thickness, floor_thickness = values
        ceiling_thickness = max(floor_thickness, 0.1) if obj.params.get("ceiling") else 0
        return (width + 2 * thickness, depth + 2 * thickness, height + floor_thickness + ceiling_thickness)
    return None


def _strict_validate_objects(objects: list[SceneObject]) -> None:
    if not objects:
        raise LayoutError("scene has no objects to arrange")
    seen: set[str] = set()
    duplicates: list[str] = []
    for obj in objects:
        if not str(obj.id).strip():
            raise LayoutError("object id must not be empty")
        if obj.id in seen and obj.id not in duplicates:
            duplicates.append(obj.id)
        seen.add(obj.id)
    if duplicates:
        names = ", ".join(repr(object_id) for object_id in duplicates)
        raise LayoutError(f"duplicate object id(s): {names}")
    rooms = [obj.id for obj in objects if obj.family == "room"]
    if len(rooms) > 1:
        names = ", ".join(repr(object_id) for object_id in rooms)
        raise LayoutError(f"multiple rooms are not supported; room ids: {names}")
    enclosures = [obj.id for obj in objects if obj.family in _ENCLOSURE_FAMILIES]
    if len(enclosures) > 1:
        names = ", ".join(repr(object_id) for object_id in enclosures)
        raise LayoutError(f"multiple enclosing shells are not supported; ids: {names}")
    for obj in objects:
        _strict_validate_object_bounds(obj)


def _strict_validate_object_bounds(obj: SceneObject) -> None:
    for name, values in (
        ("position", obj.position),
        ("rotation", obj.rotation),
        ("local bounds", (*obj.local_min, *obj.local_max)),
    ):
        if not all(math.isfinite(value) for value in values):
            raise LayoutError(f"object {obj.id!r}: {name} must be finite")
    size = tuple(obj.local_max[index] - obj.local_min[index] for index in range(3))
    for index, axis in enumerate(("x", "y", "z")):
        if size[index] <= _DIMENSION_TOL:
            raise LayoutError(
                f"object {obj.id!r}: local bounds have an empty {axis} extent; unusable geometry"
            )
    expected = _expected_object_size(obj)
    if expected is None:
        return
    for index, axis in enumerate(("x", "y", "z")):
        if abs(size[index] - expected[index]) > _DIMENSION_TOL:
            raise LayoutError(
                f"object {obj.id!r}: local bounds {axis} size {size[index]:.3f}m "
                f"does not match {obj.family} geometry {expected[index]:.3f}m"
            )


def _strict_validate_overrides(objects: list[SceneObject], overrides: dict[str, Any]) -> None:
    known = {obj.id for obj in objects}
    for object_id, override in overrides.items():
        if object_id not in known:
            raise LayoutError(f"layout override {object_id!r} does not match any object id")
        if not isinstance(override, dict):
            raise LayoutError(f"layout override for {object_id!r} must be an object")
        nested = override.get("placement")
        if nested is not None and not isinstance(nested, dict):
            raise LayoutError(f"layout override for {object_id!r}: placement must be an object")


def _grounded_z(obj: SceneObject) -> float:
    """Z offset that puts the object's rotated bottom on the floor."""
    local_lo, _ = _transformed_aabb(obj.local_min, obj.local_max, (0.0, 0.0, 0.0), obj.rotation)
    return -local_lo[2]


def _effective_placement(obj: SceneObject, override: dict[str, Any]) -> dict[str, Any]:
    placement = dict(obj.placement)
    nested = override.get("placement")
    if isinstance(nested, dict):
        placement.update(nested)
    placement.update({key: value for key, value in override.items() if key != "placement"})
    return placement


def _resolve_mode(obj: SceneObject, placement: dict[str, Any]) -> str:
    if "position" in placement and "mode" not in placement:
        return "explicit"
    mode = str(placement.get("mode") or "")
    if mode:
        return mode
    if obj.role == "structure":
        return "explicit"
    if obj.depends_on:
        return "anchor"
    if obj.role == "scatter":
        return "scatter"
    return "floor"


def _half_extents(obj: SceneObject, rotation: Vec3 | None = None) -> Vec3:
    lo, hi = _transformed_aabb(
        obj.local_min, obj.local_max, (0.0, 0.0, 0.0), rotation if rotation is not None else obj.rotation
    )
    return ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2)


def _perimeter_points(count: int, half_x: float, half_y: float) -> list[tuple[float, float]]:
    """Evenly spaced points along a rectangle's perimeter, starting on the south edge."""
    if count <= 0:
        return []
    if count == 1:
        return [(0.0, -half_y)]
    if count == 2:
        return [(0.0, -half_y), (0.0, half_y)]
    if count == 3:
        return [(-half_x, 0.0), (half_x, 0.0), (0.0, -half_y)]
    if count == 4:
        return [(0.0, -half_y), (half_x, 0.0), (0.0, half_y), (-half_x, 0.0)]
    perimeter = 4 * (half_x + half_y)
    if perimeter <= 0:
        return [(0.0, 0.0)] * count
    points = []
    for index in range(count):
        distance = (index + 0.5) * perimeter / count
        if distance < 2 * half_x:  # south, west -> east
            points.append((-half_x + distance, -half_y))
            continue
        distance -= 2 * half_x
        if distance < 2 * half_y:  # east, south -> north
            points.append((half_x, -half_y + distance))
            continue
        distance -= 2 * half_y
        if distance < 2 * half_x:  # north, east -> west
            points.append((half_x - distance, half_y))
            continue
        distance -= 2 * half_x
        points.append((-half_x, half_y - distance))
    return points


def _yaw_to_face(x: float, y: float) -> float:
    """Yaw for a structure whose front is local -Y, aimed at the origin."""
    return math.degrees(math.atan2(-x, y))


def _around_placements(
    anchor: SceneObject, siblings: list[SceneObject]
) -> list[tuple[float, float, float]]:
    """Absolute perimeter points around an already placed anchor."""
    anchor_lo, anchor_hi = anchor.world_aabb()
    anchor_hx = (anchor_hi[0] - anchor_lo[0]) / 2
    anchor_hy = (anchor_hi[1] - anchor_lo[1]) / 2
    gap = max(_as_float(item.placement.get("gap", 0.2), "around gap") for item in siblings)
    child_hx = max(_half_extents(item, (0.0, 0.0, 0.0))[0] for item in siblings)
    child_hy = max(_half_extents(item, (0.0, 0.0, 0.0))[1] for item in siblings)
    points = _perimeter_points(
        len(siblings), anchor_hx + child_hx + gap, anchor_hy + child_hy + gap
    )
    center_x = (anchor_lo[0] + anchor_hi[0]) / 2
    center_y = (anchor_lo[1] + anchor_hi[1]) / 2
    return [(center_x + x, center_y + y, _yaw_to_face(x, y)) for x, y in points]


class SceneLayout:
    """Deterministic placement of scene objects on a floor or site."""

    def __init__(self, margin: float = 0.3, clearance: float = 0.15) -> None:
        self.margin = margin
        self.clearance = clearance

    def arrange(
        self,
        scene: SceneSpec | dict[str, Any],
        rules: dict[str, Any] | None = None,
        *,
        strict: bool = False,
    ) -> SceneSpec:
        scene = _coerce_scene(scene)
        rules = dict(rules or {})
        if strict:
            unsupported = sorted(str(key) for key in rules if key not in _STRICT_RULE_KEYS)
            if unsupported:
                raise LayoutError(f"layout rules: unsupported key(s) {', '.join(unsupported)}")
        try:
            margin = _as_float(rules.get("margin", self.margin), "layout margin")
            clearance = _as_float(rules.get("clearance", self.clearance), "layout clearance")
            seed = int(rules.get("seed", scene.seed or 0))
        except (GenerativeError, TypeError, ValueError) as exc:
            if strict:
                raise LayoutError(f"layout rules: {_concise_error(exc)}") from None
            raise
        if margin < 0 or clearance < 0:
            raise LayoutError("layout margin and clearance must be non-negative")
        scene.seed = seed

        area = _resolve_area(scene, rules, strict=strict)
        scene.area = area
        center_x = float(area.get("center", (0.0, 0.0))[0])
        center_y = float(area.get("center", (0.0, 0.0))[1])
        area_rect = (
            center_x - float(area["width"]) / 2,
            center_y - float(area["depth"]) / 2,
            center_x + float(area["width"]) / 2,
            center_y + float(area["depth"]) / 2,
        )
        inner = (area_rect[0] + margin, area_rect[1] + margin, area_rect[2] - margin, area_rect[3] - margin)
        if inner[2] <= inner[0] or inner[3] <= inner[1]:
            raise LayoutError("layout area is too small for the requested margin")

        if strict and "circulation" in rules and not isinstance(rules["circulation"], list):
            raise LayoutError("layout circulation must be an array of rectangles")
        keep_out = [_rect_from_rule(rule, strict=strict) for rule in rules.get("circulation") or []]
        overrides = rules.get("overrides") or {}
        if not isinstance(overrides, dict):
            raise LayoutError("layout overrides must be an object keyed by object id")

        try:
            objects = scene.topological_objects()
        except GenerativeError as exc:
            if strict:
                raise LayoutError(f"layout dependency graph: {exc}") from None
            raise
        if strict:
            _strict_validate_objects(objects)
            _strict_validate_overrides(objects, overrides)
        placements = {
            obj.id: _effective_placement(obj, overrides.get(obj.id) or {}) for obj in objects
        }
        modes = {obj.id: _resolve_mode(obj, placements[obj.id]) for obj in objects}
        if strict:
            for obj in objects:
                mode = modes[obj.id]
                if mode not in PLACEMENT_MODES:
                    raise LayoutError(f"object {obj.id!r}: unsupported placement mode {mode!r}")
                if mode == "anchor" and not obj.depends_on:
                    raise LayoutError(f"object {obj.id!r}: anchor placement needs depends_on")

        wall_groups: dict[str, list[SceneObject]] = defaultdict(list)
        for obj in objects:
            if modes[obj.id] == "wall":
                wall_groups[str(placements[obj.id].get("wall", "north"))].append(obj)

        around_groups: dict[str, list[SceneObject]] = defaultdict(list)
        for obj in objects:
            if modes[obj.id] == "around":
                if not obj.depends_on:
                    raise LayoutError(f"object {obj.id!r}: around placement needs depends_on")
                around_groups[obj.depends_on[0]].append(obj)

        by_id = {obj.id: obj for obj in objects}
        by_group: dict[str, list[SceneObject]] = defaultdict(list)
        for obj in objects:
            by_group[obj.group_id].append(obj)

        around_points: dict[str, list[tuple[float, float, float]]] = {}
        around_index: dict[str, int] = {}
        for anchor_id, siblings in around_groups.items():
            for index, item in enumerate(siblings):
                around_index[item.id] = index

        occupied: list[tuple[str, Vec3, Vec3]] = []
        warnings: list[str] = []
        wall_index: dict[str, int] = defaultdict(int)
        placed_groups: dict[str, list[SceneObject]] = defaultdict(list)

        for obj in objects:
            placement = placements[obj.id]
            mode = modes[obj.id]
            if mode == "explicit":
                position = placement.get("position", (0.0, 0.0, 0.0))
                obj.position = _vec3(position, f"object {obj.id} position")
                if "rotation" in placement:
                    obj.rotation = _vec3(placement["rotation"], f"object {obj.id} rotation")
            elif mode == "wall":
                side = str(placement.get("wall", "north"))
                if side not in WALL_SIDES:
                    raise LayoutError(f"object {obj.id!r}: unknown wall {side!r}")
                yaw = {"north": 0.0, "south": 180.0, "west": 90.0, "east": 270.0}[side]
                obj.rotation = (0.0, 0.0, yaw)
                half_x, half_y, _ = _half_extents(obj)
                slots = wall_groups[side]
                index = wall_index[side]
                wall_index[side] += 1
                if side in ("north", "south"):
                    usable = (inner[2] - half_x) - (inner[0] + half_x)
                    x = (inner[0] + inner[2]) / 2 if usable <= 0 else (
                        inner[0] + half_x + (index + 0.5) * usable / len(slots)
                    )
                    y = inner[3] - half_y if side == "north" else inner[1] + half_y
                else:
                    usable = (inner[3] - half_y) - (inner[1] + half_y)
                    y = (inner[1] + inner[3]) / 2 if usable <= 0 else (
                        inner[1] + half_y + (index + 0.5) * usable / len(slots)
                    )
                    x = inner[2] - half_x if side == "east" else inner[0] + half_x
                clamped = _clamp_xy(obj, x, y, inner)
                obj.position = (clamped[0], clamped[1], _grounded_z(obj) if strict else clamped[2])
            elif mode == "around":
                anchor_id = obj.depends_on[0]
                points = around_points.get(anchor_id)
                if points is None:
                    anchor = _find_anchor(anchor_id, by_id, by_group)
                    points = _around_placements(anchor, around_groups[anchor_id])
                    around_points[anchor_id] = points
                x, y, yaw = points[around_index[obj.id]]
                obj.rotation = (0.0, 0.0, yaw)
                clamped = _clamp_xy(obj, x, y, inner)
                obj.position = (clamped[0], clamped[1], _grounded_z(obj) if strict else clamped[2])
            elif mode == "anchor":
                if not obj.depends_on:
                    raise LayoutError(f"object {obj.id!r}: anchor placement needs depends_on")
                if "rotation" in placement:
                    obj.rotation = _vec3(placement["rotation"], f"object {obj.id} rotation")
                anchor = _find_anchor(obj.depends_on[0], by_id, by_group)
                anchor_lo, anchor_hi = anchor.world_aabb()
                x = (anchor_lo[0] + anchor_hi[0]) / 2
                y = (anchor_lo[1] + anchor_hi[1]) / 2
                if placement.get("offset"):
                    offset_x, offset_y = _vec2(placement["offset"], "anchor offset")
                    x += offset_x
                    y += offset_y
                local_lo, _ = _transformed_aabb(
                    obj.local_min, obj.local_max, (0.0, 0.0, 0.0), obj.rotation
                )
                z = anchor_hi[2] - local_lo[2]
                clamped = _clamp_xy(obj, x, y, inner)
                obj.position = (clamped[0], clamped[1], z)
            elif mode == "scatter":
                if strict:
                    obj.position = (obj.position[0], obj.position[1], _grounded_z(obj))
                x, y = self._scatter_position(
                    obj, inner, occupied, keep_out, clearance, scene.seed, strict=strict
                )
                clamped = _clamp_xy(obj, x, y, inner)
                obj.position = (clamped[0], clamped[1], _grounded_z(obj) if strict else clamped[2])
            elif mode == "floor":
                preferred = placement.get("position")
                preferred_xy = _vec2(preferred, "floor position") if preferred else (
                    (inner[0] + inner[2]) / 2,
                    (inner[1] + inner[3]) / 2,
                )
                if strict:
                    obj.position = (obj.position[0], obj.position[1], _grounded_z(obj))
                position = self._free_position(
                    obj, preferred_xy, inner, occupied, keep_out, clearance
                )
                if position is None:
                    if strict:
                        raise LayoutError(
                            f"object {obj.id!r}: no collision-free floor position inside the layout area"
                        )
                    position = _clamp_xy(obj, preferred_xy[0], preferred_xy[1], inner)
                    warnings.append(f"{obj.id}: no collision-free floor position; placed at the preferred spot")
                elif strict:
                    position = (position[0], position[1], _grounded_z(obj))
                obj.position = position
            else:
                raise LayoutError(f"object {obj.id!r}: unsupported placement mode {mode!r}")

            lo, hi = obj.world_aabb()
            if obj.role == "structure":
                if scene.environment == "site" or (strict and obj.family not in _ENCLOSURE_FAMILIES):
                    occupied.append((obj.id, lo, hi))
            else:
                if not strict:
                    if not _rect_contains_2d(inner, lo, hi):
                        warnings.append(f"{obj.id}: footprint extends outside the layout area")
                    if _hits_keep_out(lo, hi, keep_out):
                        warnings.append(f"{obj.id}: footprint intersects a circulation zone")
                    if _overlaps_any(lo, hi, occupied, clearance):
                        warnings.append(f"{obj.id}: footprint overlaps another object")
                occupied.append((obj.id, lo, hi))
            placed_groups[obj.group_id].append(obj)

        if strict:
            boxes = {obj.id: obj.world_aabb() for obj in objects}
            _strict_validate_placed(
                scene, objects, boxes, area, area_rect, inner, keep_out, clearance, modes
            )
            warnings = []
        scene.metadata["layout_warnings"] = warnings
        scene.metadata["layout"] = {
            "margin": margin,
            "clearance": clearance,
            "object_count": len(objects),
        }
        return scene

    def _scatter_position(
        self,
        obj: SceneObject,
        inner: Rect,
        occupied: list[tuple[str, Vec3, Vec3]],
        keep_out: list[Rect],
        clearance: float,
        seed: int,
        *,
        strict: bool = False,
    ) -> tuple[float, float]:
        half_x, half_y, _ = _half_extents(obj)
        min_x, max_x = inner[0] + half_x, inner[2] - half_x
        min_y, max_y = inner[1] + half_y, inner[3] - half_y
        if min_x > max_x or min_y > max_y:
            if strict:
                raise LayoutError(
                    f"object {obj.id!r}: no collision-free scatter position inside the layout area"
                )
            return ((inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2)
        rng = random.Random(f"{seed}:{obj.id}")
        for _ in range(512):
            x, y = rng.uniform(min_x, max_x), rng.uniform(min_y, max_y)
            if self._fits(obj, x, y, inner, occupied, keep_out, clearance):
                return (x, y)
        step = max(0.5, 2 * min(half_x, half_y) + clearance)
        x = min_x
        while x <= max_x + 1e-9:
            y = min_y
            while y <= max_y + 1e-9:
                if self._fits(obj, x, y, inner, occupied, keep_out, clearance):
                    return (x, y)
                y += step
            x += step
        if strict:
            raise LayoutError(
                f"object {obj.id!r}: no collision-free scatter position inside the layout area"
            )
        return ((min_x + max_x) / 2, (min_y + max_y) / 2)

    def _free_position(
        self,
        obj: SceneObject,
        preferred: tuple[float, float],
        inner: Rect,
        occupied: list[tuple[str, Vec3, Vec3]],
        keep_out: list[Rect],
        clearance: float,
    ) -> Vec3 | None:
        if self._fits(obj, preferred[0], preferred[1], inner, occupied, keep_out, clearance):
            return (preferred[0], preferred[1], 0.0)

        half_x, half_y, _ = _half_extents(obj)
        min_x, max_x = inner[0] + half_x, inner[2] - half_x
        min_y, max_y = inner[1] + half_y, inner[3] - half_y
        if min_x > max_x or min_y > max_y:
            return None
        step = max(0.25, 2 * min(half_x, half_y) + clearance)
        candidates: list[tuple[float, float]] = []
        x = min_x
        while x <= max_x + 1e-9:
            y = min_y
            while y <= max_y + 1e-9:
                candidates.append((x, y))
                y += step
            x += step
        candidates.sort(key=lambda point: ((point[0] - preferred[0]) ** 2 + (point[1] - preferred[1]) ** 2, point))
        for x, y in candidates:
            if self._fits(obj, x, y, inner, occupied, keep_out, clearance):
                return (x, y, 0.0)
        return None

    def _fits(
        self,
        obj: SceneObject,
        x: float,
        y: float,
        inner: Rect,
        occupied: list[tuple[str, Vec3, Vec3]],
        keep_out: list[Rect],
        clearance: float,
    ) -> bool:
        position = (x, y, obj.position[2])
        lo, hi = _transformed_aabb(obj.local_min, obj.local_max, position, obj.rotation)
        if not _rect_contains_2d(inner, lo, hi):
            return False
        if _hits_keep_out(lo, hi, keep_out):
            return False
        return not _overlaps_any(lo, hi, occupied, clearance)


def _resolve_area(scene: SceneSpec, rules: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    if strict and rules.get("area") is not None:
        raw_area = rules["area"]
        requested = _normalize_layout_area(raw_area, "layout rules.area")
        if scene.area is not None:
            plan_area = _normalize_layout_area(scene.area, "scene area")
            if isinstance(raw_area, dict) and raw_area.get("center") is None:
                requested["center"] = plan_area.get("center") or (0.0, 0.0)
            if not _areas_match(plan_area, requested):
                raise LayoutError(
                    f"layout rules.area {requested['width']:g} x {requested['depth']:g} "
                    f"conflicts with the plan area {plan_area['width']:g} x {plan_area['depth']:g}; "
                    "refusing to override the plan"
                )
        return requested
    if rules.get("area"):
        return _normalize_area(rules["area"])
    if scene.area:
        return _normalize_layout_area(scene.area, "scene area") if strict else _normalize_area(scene.area)
    if scene.environment == "site":
        return {"width": 20.0, "depth": 20.0, "center": (0.0, 0.0)}  # type: ignore[dict-item]
    for obj in scene.objects:
        if obj.family in {"room", "house"}:
            try:
                width = parse_length(obj.params.get("width", 5.0))
                depth = parse_length(obj.params.get("depth", 4.0))
                position = obj.placement.get("position") or obj.position
                center = (_as_float(position[0], "room center"), _as_float(position[1], "room center"))
                if strict:
                    raw_rotation = obj.placement.get("rotation")
                    rotation = _vec3(raw_rotation, "room rotation") if raw_rotation is not None else obj.rotation
                    quarter = round((rotation[2] % 360.0) / 90.0)
                    if quarter % 2 == 1:
                        width, depth = depth, width
            except (TypeError, ValueError, GenerativeError) as exc:
                if strict:
                    raise LayoutError(f"object {obj.id!r}: enclosure dimensions are invalid: {exc}") from None
                raise
            return {"width": width, "depth": depth, "center": center}  # type: ignore[dict-item]
    return {"width": 8.0, "depth": 6.0, "center": (0.0, 0.0)}  # type: ignore[dict-item]


def _clamp_xy(obj: SceneObject, x: float, y: float, inner: Rect) -> Vec3:
    half_x, half_y, _ = _half_extents(obj)
    min_x, max_x = inner[0] + half_x, inner[2] - half_x
    min_y, max_y = inner[1] + half_y, inner[3] - half_y
    clamped_x = x if min_x > max_x else min(max(x, min_x), max_x)
    clamped_y = y if min_y > max_y else min(max(y, min_y), max_y)
    return (clamped_x, clamped_y, obj.position[2])


def _find_anchor(
    anchor_id: str,
    by_id: dict[str, SceneObject],
    by_group: dict[str, list[SceneObject]],
) -> SceneObject:
    anchor = by_id.get(anchor_id)
    if anchor is None:
        group = by_group.get(anchor_id)
        if not group:
            raise LayoutError(f"anchor {anchor_id!r} was not placed")
        anchor = group[0]
    return anchor


def _rect_contains_2d(rect: Rect, lo: Vec3, hi: Vec3) -> bool:
    return (
        rect[0] - 1e-9 <= lo[0]
        and rect[1] - 1e-9 <= lo[1]
        and hi[0] <= rect[2] + 1e-9
        and hi[1] <= rect[3] + 1e-9
    )


def _hits_keep_out(lo: Vec3, hi: Vec3, keep_out: list[Rect]) -> bool:
    for min_x, min_y, max_x, max_y in keep_out:
        if lo[0] < max_x and hi[0] > min_x and lo[1] < max_y and hi[1] > min_y:
            return True
    return False


def _overlaps_any(
    lo: Vec3,
    hi: Vec3,
    occupied: list[tuple[str, Vec3, Vec3]],
    clearance: float,
) -> bool:
    for _object_id, other_lo, other_hi in occupied:
        z_overlap = min(hi[2], other_hi[2]) - max(lo[2], other_lo[2]) > 1e-3
        if not z_overlap:
            continue
        gap_x = max(lo[0] - other_hi[0], other_lo[0] - hi[0])
        gap_y = max(lo[1] - other_hi[1], other_lo[1] - hi[1])
        if gap_x < clearance - 1e-9 and gap_y < clearance - 1e-9:
            return True
    return False


def _strict_validate_enclosure(
    obj: SceneObject,
    lo: Vec3,
    hi: Vec3,
    area: dict[str, Any],
    *,
    check_area: bool,
) -> None:
    values = _strict_param_values(obj, ("width", "depth", "height"))
    if values is None:
        raise LayoutError(f"object {obj.id!r}: enclosure is missing width, depth or height parameters")
    width, depth, height = values
    if width <= 0 or depth <= 0 or height <= 0:
        raise LayoutError(f"object {obj.id!r}: enclosure dimensions must be positive")
    pitch, roll, yaw = obj.rotation
    if abs(pitch) > _TOUCH_TOL or abs(roll) > _TOUCH_TOL:
        raise LayoutError(f"object {obj.id!r}: enclosure must stand upright")
    normalized_yaw = yaw % 360.0
    quarter = round(normalized_yaw / 90.0)
    if abs(normalized_yaw - quarter * 90.0) > _TOUCH_TOL:
        raise LayoutError(
            f"object {obj.id!r}: enclosure rotation {yaw:g} degrees is not axis-aligned with the layout area"
        )
    if obj.family == "room" and abs(obj.position[2]) > _TOUCH_TOL:
        raise LayoutError(f"object {obj.id!r}: room floor must be at ground level")
    if lo[2] > _TOUCH_TOL:
        raise LayoutError(f"object {obj.id!r}: enclosure floats {lo[2]:.3f}m above the ground")
    if hi[2] <= lo[2] + _DIMENSION_TOL:
        raise LayoutError(f"object {obj.id!r}: enclosure has no usable height")
    if not check_area:
        return
    interior_width, interior_depth = (width, depth) if quarter % 2 == 0 else (depth, width)
    area_width = _as_float(area["width"], "area width")
    area_depth = _as_float(area["depth"], "area depth")
    if not math.isclose(interior_width, area_width, rel_tol=0.0, abs_tol=_TOUCH_TOL) or not math.isclose(
        interior_depth, area_depth, rel_tol=0.0, abs_tol=_TOUCH_TOL
    ):
        raise LayoutError(
            f"object {obj.id!r}: interior {interior_width:g} x {interior_depth:g} m "
            f"conflicts with layout area {area_width:g} x {area_depth:g} m"
        )
    center_x = (lo[0] + hi[0]) / 2
    center_y = (lo[1] + hi[1]) / 2
    area_center = area.get("center") or (0.0, 0.0)
    if abs(center_x - float(area_center[0])) > _TOUCH_TOL or abs(center_y - float(area_center[1])) > _TOUCH_TOL:
        raise LayoutError(
            f"object {obj.id!r}: enclosure center ({center_x:.3f}, {center_y:.3f}) "
            f"conflicts with layout area center ({float(area_center[0]):.3f}, {float(area_center[1]):.3f})"
        )


def _strict_validate_placed(
    scene: SceneSpec,
    objects: list[SceneObject],
    boxes: dict[str, tuple[Vec3, Vec3]],
    area: dict[str, Any],
    outer: Rect,
    inner: Rect,
    keep_out: list[Rect],
    clearance: float,
    modes: dict[str, str],
) -> None:
    by_id = {obj.id: obj for obj in objects}
    by_group: dict[str, list[SceneObject]] = defaultdict(list)
    for obj in objects:
        by_group[obj.group_id].append(obj)
    support_pairs: set[tuple[str, str]] = set()
    enclosure = next((obj for obj in objects if obj.family in _ENCLOSURE_FAMILIES), None)
    interior_height = None
    if enclosure is not None and scene.environment == "room":
        height = _strict_param_values(enclosure, ("height",))
        if height is not None:
            interior_height = height[0]

    for obj in objects:
        lo, hi = boxes[obj.id]
        if not all(math.isfinite(value) for value in (*lo, *hi)):
            raise LayoutError(f"object {obj.id!r}: placed bounds must be finite")
        if obj.family in _ENCLOSURE_FAMILIES:
            _strict_validate_enclosure(obj, lo, hi, area, check_area=scene.environment == "room")
            if scene.environment != "room" and not _rect_contains_2d(inner, lo, hi):
                raise LayoutError(f"object {obj.id!r}: enclosure footprint extends outside the layout area")
            continue
        bounds = outer if obj.family in _STRUCTURE_FAMILIES else inner
        if not _rect_contains_2d(bounds, lo, hi):
            raise LayoutError(
                f"object {obj.id!r}: {modes[obj.id]} placement extends outside the layout area"
            )
        if interior_height is not None and hi[2] > interior_height + _TOUCH_TOL:
            raise LayoutError(f"object {obj.id!r}: extends above the room height {interior_height:g}m")
        if _hits_keep_out(lo, hi, keep_out):
            raise LayoutError(f"object {obj.id!r}: footprint intersects a circulation zone")
        if modes[obj.id] == "anchor":
            if not obj.depends_on:
                raise LayoutError(f"object {obj.id!r}: anchor placement needs depends_on")
            try:
                anchor = _find_anchor(obj.depends_on[0], by_id, by_group)
            except LayoutError as exc:
                raise LayoutError(f"object {obj.id!r}: {exc}") from None
            if anchor.family == "room" and not anchor.params.get("ceiling"):
                raise LayoutError(f"object {obj.id!r}: room {anchor.id!r} has no top surface for support")
            anchor_lo, anchor_hi = boxes[anchor.id]
            if abs(lo[2] - anchor_hi[2]) > _TOUCH_TOL:
                raise LayoutError(
                    f"object {obj.id!r}: bottom {lo[2]:.3f}m does not rest on "
                    f"anchor {anchor.id!r} top {anchor_hi[2]:.3f}m"
                )
            center_x = (lo[0] + hi[0]) / 2
            center_y = (lo[1] + hi[1]) / 2
            if not (
                anchor_lo[0] - _TOUCH_TOL <= center_x <= anchor_hi[0] + _TOUCH_TOL
                and anchor_lo[1] - _TOUCH_TOL <= center_y <= anchor_hi[1] + _TOUCH_TOL
            ):
                raise LayoutError(
                    f"object {obj.id!r}: footprint is not over anchor {anchor.id!r}"
                )
            support_pairs.add((obj.id, anchor.id))
        elif abs(lo[2]) > _TOUCH_TOL:
            raise LayoutError(f"object {obj.id!r}: not grounded (bottom {lo[2]:.3f}m)")

    solids = [
        obj
        for obj in objects
        if not (obj.family in _ENCLOSURE_FAMILIES and scene.environment != "site")
    ]
    for first, second in combinations(solids, 2):
        if (first.id, second.id) in support_pairs or (second.id, first.id) in support_pairs:
            continue
        first_lo, first_hi = boxes[first.id]
        second_lo, second_hi = boxes[second.id]
        z_overlap = min(first_hi[2], second_hi[2]) - max(first_lo[2], second_lo[2])
        if z_overlap <= _TOUCH_TOL:
            continue
        overlap_x = min(first_hi[0], second_hi[0]) - max(first_lo[0], second_lo[0])
        overlap_y = min(first_hi[1], second_hi[1]) - max(first_lo[1], second_lo[1])
        if overlap_x > _TOUCH_TOL and overlap_y > _TOUCH_TOL:
            raise LayoutError(f"objects {first.id!r} and {second.id!r}: bounds intersect")
        gap_x = max(first_lo[0] - second_hi[0], second_lo[0] - first_hi[0])
        gap_y = max(first_lo[1] - second_hi[1], second_lo[1] - first_hi[1])
        if gap_x < clearance - _TOUCH_TOL and gap_y < clearance - _TOUCH_TOL:
            raise LayoutError(
                f"objects {first.id!r} and {second.id!r}: clearance {clearance:g}m violated"
            )


# ─── Renderer ───────────────────────────────────────────────────────────────


def camera_euler(location: Vec3, target: Vec3) -> Vec3:
    """XYZ Euler (degrees) for a Blender camera at ``location`` aimed at ``target``."""
    dx, dy, dz = target[0] - location[0], target[1] - location[1], target[2] - location[2]
    horizontal = math.hypot(dx, dy)
    pitch = math.degrees(math.atan2(horizontal, -dz))
    yaw = math.degrees(math.atan2(-dx, dy))
    return (pitch, 0.0, yaw)


def fit_camera(
    bounds: tuple[Vec3, Vec3],
    *,
    direction: Vec3 = (0.35, -0.5, 0.95),
    focal_length: float = 50.0,
    aspect: float = 4 / 3,
    margin: float = 1.25,
) -> tuple[Vec3, Vec3]:
    """Return a camera location and XYZ Euler that frames ``bounds``."""
    lo, hi = bounds
    center = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    size_x, size_y, size_z = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    # The bounding sphere, never a fixed floor: a small object must still fill
    # the frame, and existing room-scene calls keep their previous framing.
    radius = 0.5 * math.sqrt(size_x ** 2 + size_y ** 2 + size_z ** 2)
    if radius <= 0.0:
        radius = 0.01
    sensor_width = 36.0
    sensor_height = sensor_width / max(aspect, 1e-6)
    vertical_fov = 2 * math.atan(sensor_height / (2 * focal_length))
    horizontal_fov = 2 * math.atan(sensor_width / (2 * focal_length))
    fov = min(vertical_fov, horizontal_fov)
    distance = radius / max(math.tan(fov / 2), 1e-6) * margin
    length = math.sqrt(direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2) or 1.0
    unit = (direction[0] / length, direction[1] / length, direction[2] / length)
    location = (
        center[0] + unit[0] * distance,
        center[1] + unit[1] * distance,
        center[2] + unit[2] * distance,
    )
    return location, camera_euler(location, center)


@dataclass
class RenderResult:
    render_path: str
    glb_path: str | None = None
    blend_path: str | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)
    camera: dict[str, Any] = field(default_factory=dict)
    lighting: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    glb_limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "render_path": self.render_path,
            "glb_path": self.glb_path,
            "blend_path": self.blend_path,
            "objects": list(self.objects),
            "camera": dict(self.camera),
            "lighting": dict(self.lighting),
            "settings": dict(self.settings),
            "glb_limitations": list(self.glb_limitations),
        }


class GenerativeRenderer:
    """Build a SceneSpec in the Blender daemon, render it and export assets."""

    def __init__(self, daemon_client: Any = None) -> None:
        self.daemon_client = daemon_client

    async def render(
        self,
        scene: SceneSpec | dict[str, Any],
        *,
        output_dir: str | Path | None = None,
        settings: dict[str, Any] | None = None,
        daemon_client: Any = None,
        session_id: str | None = None,
    ) -> RenderResult:
        scene = _coerce_scene(scene)
        daemon = daemon_client or self.daemon_client
        if daemon is None:
            raise GenerativeRenderError("a Blender daemon client is required to render a scene")
        settings = dict(settings or {})
        render_settings = {
            "engine": DEFAULT_ENGINE,
            "resolution_x": 960,
            "resolution_y": 720,
            "samples": 32,
            "denoise": True,
        }
        render_settings.update(settings.get("render") or {})
        for key in ("engine", "resolution_x", "resolution_y", "samples", "denoise"):
            if key in settings:
                render_settings[key] = settings[key]
        engine = str(render_settings["engine"]).upper()
        if engine not in ENGINES:
            raise GenerativeRenderError(f"unsupported render engine {engine!r}; use {', '.join(sorted(ENGINES))}")
        render_settings["engine"] = engine

        output_path = Path(output_dir) if output_dir else (
            Path("out") / "generative" / (session_id or "scene")
        )
        output_path.mkdir(parents=True, exist_ok=True)
        attempts_path = output_path / "attempts"
        attempts_path.mkdir(exist_ok=True)
        attempt_path = Path(tempfile.mkdtemp(prefix="attempt-", dir=attempts_path))

        try:
            await daemon.call("clear_scene", {})
        except Exception as exc:
            raise GenerativeRenderError(f"clear_scene failed: {exc}") from exc

        built: list[dict[str, Any]] = []
        used_names: set[str] = set()
        for obj in scene.objects:
            name = _blender_name(obj.id, used_names)
            used_names.add(name)
            transform = {"location": list(obj.position), "rotation": list(obj.rotation)}
            if obj.family == "asset":
                asset_path = obj.params.get("path")
                if not asset_path:
                    raise GenerativeRenderError(f"asset {obj.id!r} has no file path")
                try:
                    result = await daemon.call("import_asset", {
                        "path": str(asset_path),
                        "name": name,
                        "transform": transform,
                    })
                except Exception as exc:
                    raise GenerativeRenderError(f"import_asset {obj.id!r} failed: {exc}") from exc
                kind = "asset"
            else:
                try:
                    result = await daemon.call("add_family", {
                        "family": obj.family,
                        "name": name,
                        "params": obj.params,
                        "transform": transform,
                    })
                except Exception as exc:
                    raise GenerativeRenderError(f"add_family {obj.family!r} ({obj.id}) failed: {exc}") from exc
                kind = "family"
            built.append({
                "id": obj.id,
                "object_id": result.get("object_id", name),
                "family": obj.family,
                "kind": kind,
                "mesh_count": result.get("mesh_count"),
            })

        bounds = scene.bounds()
        if bounds is None:
            raise GenerativeRenderError("scene contains no geometry to render")

        if settings.get("ground", scene.environment == "site"):
            lo, hi = bounds
            center_x, center_y = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
            width = max(hi[0] - lo[0], 1.0) + 2.0
            depth = max(hi[1] - lo[1], 1.0) + 2.0
            try:
                await daemon.call("add_primitive", {
                    "type": "PLANE",
                    "name": "Ground",
                    "transform": {
                        "location": [center_x, center_y, lo[2] - 0.01],
                        "scale": [width / 2, depth / 2, 1.0],
                    },
                })
            except Exception as exc:
                raise GenerativeRenderError(f"ground plane failed: {exc}") from exc

        camera_config = dict(settings.get("camera") or {})
        try:
            location, rotation = fit_camera(
                bounds,
                direction=_vec3(camera_config.get("direction", (0.35, -0.5, 0.95)), "camera direction"),
                focal_length=_as_float(camera_config.get("focal_length", 50.0), "camera focal_length"),
                aspect=(
                    _as_float(render_settings["resolution_x"], "resolution_x")
                    / _as_float(render_settings["resolution_y"], "resolution_y")
                ),
            )
        except ZeroDivisionError:
            raise GenerativeRenderError("render resolution must be positive") from None
        if "location" in camera_config:
            location = _vec3(camera_config["location"], "camera location")
        if "rotation" in camera_config:
            rotation = _vec3(camera_config["rotation"], "camera rotation")
        camera = {
            "location": list(location),
            "rotation": list(rotation),
            "focal_length": _as_float(camera_config.get("focal_length", 50.0), "camera focal_length"),
        }
        try:
            await daemon.call("set_camera", {
                "type": str(camera_config.get("type", "PERSP")),
                "params": {
                    "location": camera["location"],
                    "rotation": camera["rotation"],
                    "focal_length": camera["focal_length"],
                },
            })
        except Exception as exc:
            raise GenerativeRenderError(f"set_camera failed: {exc}") from exc

        lighting_config = dict(settings.get("lighting") or {})
        lighting = {
            "rig": str(lighting_config.get("rig", "THREE_POINT")),
            "params": dict(lighting_config.get("params") or {}),
        }
        try:
            await daemon.call("set_lighting", lighting)
        except Exception as exc:
            raise GenerativeRenderError(f"set_lighting failed: {exc}") from exc

        render_path = attempt_path / "render.png"
        glb_path = attempt_path / "scene.glb"
        blend_path = attempt_path / "scene.blend"
        try:
            await daemon.call("render", {"output_path": str(render_path), "settings": render_settings})
            glb_export = await daemon.call("export", {"path": str(glb_path), "format": "GLB"})
            await daemon.call("export", {"path": str(blend_path), "format": "BLEND"})
        except Exception as exc:
            raise GenerativeRenderError(
                f"render/export failed in attempt directory {attempt_path}: {exc}"
            ) from exc

        missing = [
            str(path) for path in (render_path, glb_path, blend_path)
            if not path.is_file() or path.stat().st_size == 0
        ]
        if missing:
            raise GenerativeRenderError(f"daemon reported success but did not write: {', '.join(missing)}")

        return RenderResult(
            render_path=str(render_path),
            glb_path=str(glb_path),
            blend_path=str(blend_path),
            objects=built,
            camera=camera,
            lighting=lighting,
            settings=render_settings,
            glb_limitations=glb_export.get("limitations", []),
        )


def _blender_name(raw: str, used: set[str]) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_") or "object"
    name = name[:56]
    candidate, index = name, 2
    while candidate in used:
        candidate = f"{name}_{index}"
        index += 1
    return candidate

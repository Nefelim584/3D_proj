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

import json
import logging
import math
import random
import re
from collections import defaultdict
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any

from shapeforge.core import REGISTRY, StructureError, Transform, create
from shapeforge.llm_clients import LLMClient
from shapeforge.materials import Material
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


class LayoutError(GenerativeError):
    """The scene cannot be arranged with the requested rules."""


class GenerativeRenderError(GenerativeError):
    """Blender failed to build or render the scene."""


# ─── Value helpers ──────────────────────────────────────────────────────────


def _as_float(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise GenerativeError(f"{what} must be a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise GenerativeError(f"{what} must be a number, got {value!r}") from exc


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
        if isinstance(raw_count, bool):
            raise PlanValidationError(f"plan node {node_id!r}: count must be an integer")
        try:
            count = int(raw_count)
        except (TypeError, ValueError) as exc:
            raise PlanValidationError(f"plan node {node_id!r}: count must be an integer") from exc
        if count < 1 or count > 50:
            raise PlanValidationError(f"plan node {node_id!r}: count must be between 1 and 50")

        params = data.get("params") or {}
        if not isinstance(params, dict):
            raise PlanValidationError(f"plan node {node_id!r}: params must be an object")
        placement = data.get("placement") or {}
        if not isinstance(placement, dict):
            raise PlanValidationError(f"plan node {node_id!r}: placement must be an object")
        raw_deps = data.get("depends_on") or []
        if not isinstance(raw_deps, list):
            raise PlanValidationError(f"plan node {node_id!r}: depends_on must be an array")

        return cls(
            id=node_id,
            family=family,
            params=dict(params),
            role=str(data.get("role") or "prop"),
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
        area = _normalize_area(data.get("area")) if data.get("area") is not None else None
        plan = cls(
            prompt=str(data.get("prompt") or ""),
            nodes=[PlanNode.from_dict(item) for item in raw_nodes],
            name=str(data.get("name") or "generative_scene"),
            environment=str(data.get("environment") or "room"),
            area=area,
            constraints=dict(data.get("constraints") or {}),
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
            if node.family not in REGISTRY:
                raise PlanValidationError(
                    f"plan node {node.id!r}: unknown family {node.family!r}; "
                    f"available: {', '.join(sorted(REGISTRY))}"
                )
            try:
                create({"type": node.family, **node.params})
            except StructureError as exc:
                raise PlanValidationError(f"plan node {node.id!r}: {exc}") from None

            mode = node.placement.get("mode")
            if mode is not None and str(mode) not in PLACEMENT_MODES:
                raise PlanValidationError(
                    f"plan node {node.id!r}: placement mode must be one of "
                    f"{', '.join(sorted(PLACEMENT_MODES))}"
                )
            if str(mode) == "explicit" and "position" not in node.placement:
                raise PlanValidationError(f"plan node {node.id!r}: explicit placement needs 'position'")
            if str(mode) in {"anchor", "around"} and not node.depends_on:
                raise PlanValidationError(f"plan node {node.id!r}: {mode} placement needs depends_on")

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


def _normalize_area(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise PlanValidationError("area must be an object with width and depth")
    raw_width, raw_depth = value.get("width"), value.get("depth")
    if raw_width is None or raw_depth is None:
        raise PlanValidationError("area needs width and depth")
    try:
        width = parse_length(raw_width)
        depth = parse_length(raw_depth)
    except Exception as exc:
        raise PlanValidationError(f"area width/depth must be lengths: {exc}") from None
    center = value.get("center") or (0.0, 0.0)
    cx, cy = _vec2(center, "area center")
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


PLANNER_SYSTEM_PROMPT = """You plan ShapeForge parametric scenes.
Return ONLY a JSON object, no markdown and no explanations.

Schema:
{
  "name": "scene_name",
  "environment": "room" | "site",
  "area": {"width": 5, "depth": 4},
  "nodes": [
    {
      "id": "table",
      "family": "table",
      "params": {"width": "1.6m", "depth": "90cm"},
      "role": "furniture",
      "count": 1,
      "depends_on": [],
      "placement": {"mode": "floor"}
    }
  ]
}

Rules:
1. Use only family types from the catalog.
2. Lengths are meters as numbers or strings such as "90cm"; materials are preset names.
3. role is one of structure, furniture, prop, scatter.
4. placement.mode is explicit, floor, wall, scatter, anchor or around.
   wall also takes "wall": south|east|north|west; around and anchor require depends_on.
5. Chairs around a table: one node with count N, depends_on [table], mode "around".
6. Indoor scenes: include a room when the prompt asks for an interior; its width/depth define the area.
7. Outdoor scenes: environment "site", use tree/rock/grass/fence families with mode "scatter".
8. Keep node ids unique and dependencies acyclic.
"""


class GenerativePlanner:
    """Turn a prompt into a validated :class:`PlanDAG`."""

    def __init__(self, llm_client: LLMClient | None = None, max_attempts: int = 3) -> None:
        self.llm_client = llm_client
        self.max_attempts = max_attempts

    async def plan(self, prompt: str, constraints: dict[str, Any] | None = None) -> PlanDAG:
        constraints = dict(constraints or {})
        if constraints.get("nodes"):
            data = {
                "prompt": prompt,
                "environment": constraints.get("environment", "room"),
                "area": constraints.get("area"),
                "name": constraints.get("name", "generative_scene"),
                "constraints": constraints,
                "nodes": constraints["nodes"],
            }
            return PlanDAG.from_dict(data)
        if self.llm_client is None:
            return self.deterministic_plan(prompt, constraints)
        return await self._plan_with_llm(prompt, constraints)

    async def _plan_with_llm(self, prompt: str, constraints: dict[str, Any]) -> PlanDAG:
        catalog = json.dumps(registry_catalog(), ensure_ascii=False)
        user = f"Prompt: {prompt}\nConstraints: {json.dumps(constraints, default=str)}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT + "\nCatalog:\n" + catalog},
            {"role": "user", "content": user},
        ]
        last_error = "no attempt was made"
        for attempt in range(1, self.max_attempts + 1):
            assert self.llm_client is not None
            response = await self.llm_client.chat_with_functions(messages, [], None)
            message = _response_message(response)
            raw = str(message.get("content", ""))
            try:
                payload = _extract_json(raw)
                payload.setdefault("prompt", prompt)
                plan = PlanDAG.from_dict(payload)
                plan.constraints = constraints
                return plan
            except GenerativeError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Plan attempt %s failed: %s", attempt, last_error)
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": f"The plan failed validation: {last_error}\nReturn corrected JSON only.",
                })
        raise PlanValidationError(f"planner failed after {self.max_attempts} attempts: {last_error}")

    def deterministic_plan(
        self, prompt: str, constraints: dict[str, Any] | None = None
    ) -> PlanDAG:
        """Keyword/synonym planning used when no LLM client is configured."""
        constraints = dict(constraints or {})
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

        nodes: list[PlanNode] = []
        seen: set[str] = set()
        for family, start, _end in matches:
            if family in seen:
                continue
            seen.add(family)
            role = _role_for(family)
            count = 1 if role == "structure" else min(_count_before(text, start), 24)
            params = dict(constraints.get("params", {}).get(family, {}))
            nodes.append(PlanNode(
                id=family,
                family=family,
                params=params,
                role=role,
                count=count,
                placement={"mode": "explicit", "position": [0, 0, 0]}
                if role == "structure" else {"mode": "floor"},
            ))

        if not nodes:
            raise PlanValidationError(
                "could not identify any ShapeForge family in the prompt; "
                f"available: {', '.join(sorted(REGISTRY))}"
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
        area = _normalize_area(constraints["area"]) if constraints.get("area") else None
        if area is None:
            area = _parse_area_from_prompt(prompt)
        plan = PlanDAG(
            prompt=prompt,
            nodes=nodes,
            name=str(constraints.get("name") or "generative_scene"),
            environment=environment,
            area=area,
            constraints=constraints,
        )
        plan.validate()
        return plan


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


# ─── Modeler ────────────────────────────────────────────────────────────────


class GenerativeModeler:
    """Instantiate plan nodes through the registry without touching Blender."""

    def instantiate(
        self,
        plan: PlanDAG | dict[str, Any],
        families: list[str] | None = None,
    ) -> SceneSpec:
        plan = _coerce_plan(plan)
        allowed = set(families) if families else None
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


# ─── Layout ─────────────────────────────────────────────────────────────────


def _rect_from_rule(rule: Any) -> Rect:
    if not isinstance(rule, dict):
        raise LayoutError(f"circulation rule must be an object, got {type(rule).__name__}")
    if "min" in rule and "max" in rule:
        min_x, min_y = _vec2(rule["min"], "circulation min")
        max_x, max_y = _vec2(rule["max"], "circulation max")
        return (min_x, min_y, max_x, max_y)
    if {"x", "y", "width", "depth"} <= set(rule):
        x, y = _as_float(rule["x"], "circulation x"), _as_float(rule["y"], "circulation y")
        width, depth = _as_float(rule["width"], "circulation width"), _as_float(rule["depth"], "circulation depth")
        return (x, y, x + width, y + depth)
    raise LayoutError("circulation rule needs min/max or x/y/width/depth")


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

    def arrange(self, scene: SceneSpec | dict[str, Any], rules: dict[str, Any] | None = None) -> SceneSpec:
        scene = _coerce_scene(scene)
        rules = dict(rules or {})
        margin = _as_float(rules.get("margin", self.margin), "layout margin")
        clearance = _as_float(rules.get("clearance", self.clearance), "layout clearance")
        if margin < 0 or clearance < 0:
            raise LayoutError("layout margin and clearance must be non-negative")
        scene.seed = int(rules.get("seed", scene.seed or 0))

        area = _resolve_area(scene, rules)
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

        keep_out = [_rect_from_rule(rule) for rule in rules.get("circulation") or []]
        overrides = rules.get("overrides") or {}
        if not isinstance(overrides, dict):
            raise LayoutError("layout overrides must be an object keyed by object id")

        objects = scene.topological_objects()
        placements = {
            obj.id: _effective_placement(obj, overrides.get(obj.id) or {}) for obj in objects
        }
        modes = {obj.id: _resolve_mode(obj, placements[obj.id]) for obj in objects}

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
                obj.position = _clamp_xy(obj, x, y, inner)
            elif mode == "around":
                anchor_id = obj.depends_on[0]
                points = around_points.get(anchor_id)
                if points is None:
                    anchor = _find_anchor(anchor_id, by_id, by_group)
                    points = _around_placements(anchor, around_groups[anchor_id])
                    around_points[anchor_id] = points
                x, y, yaw = points[around_index[obj.id]]
                obj.rotation = (0.0, 0.0, yaw)
                obj.position = _clamp_xy(obj, x, y, inner)
            elif mode == "anchor":
                anchor = _find_anchor(obj.depends_on[0], by_id, by_group)
                anchor_lo, anchor_hi = anchor.world_aabb()
                x = (anchor_lo[0] + anchor_hi[0]) / 2
                y = (anchor_lo[1] + anchor_hi[1]) / 2
                if placement.get("offset"):
                    offset_x, offset_y = _vec2(placement["offset"], "anchor offset")
                    x += offset_x
                    y += offset_y
                z = anchor_hi[2] - obj.local_min[2]
                if "rotation" in placement:
                    obj.rotation = _vec3(placement["rotation"], f"object {obj.id} rotation")
                clamped = _clamp_xy(obj, x, y, inner)
                obj.position = (clamped[0], clamped[1], z)
            elif mode == "scatter":
                x, y = self._scatter_position(obj, inner, occupied, keep_out, clearance, scene.seed)
                obj.position = _clamp_xy(obj, x, y, inner)
            elif mode == "floor":
                preferred = placement.get("position")
                preferred_xy = _vec2(preferred, "floor position") if preferred else (
                    (inner[0] + inner[2]) / 2,
                    (inner[1] + inner[3]) / 2,
                )
                position = self._free_position(
                    obj, preferred_xy, inner, occupied, keep_out, clearance
                )
                if position is None:
                    position = _clamp_xy(obj, preferred_xy[0], preferred_xy[1], inner)
                    warnings.append(f"{obj.id}: no collision-free floor position; placed at the preferred spot")
                obj.position = position
            else:
                raise LayoutError(f"object {obj.id!r}: unsupported placement mode {mode!r}")

            if obj.role == "structure":
                if scene.environment == "site":
                    lo, hi = obj.world_aabb()
                    occupied.append((obj.id, lo, hi))
            else:
                lo, hi = obj.world_aabb()
                if not _rect_contains_2d(inner, lo, hi):
                    warnings.append(f"{obj.id}: footprint extends outside the layout area")
                if _hits_keep_out(lo, hi, keep_out):
                    warnings.append(f"{obj.id}: footprint intersects a circulation zone")
                if _overlaps_any(lo, hi, occupied, clearance):
                    warnings.append(f"{obj.id}: footprint overlaps another object")
                occupied.append((obj.id, lo, hi))
            placed_groups[obj.group_id].append(obj)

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
    ) -> tuple[float, float]:
        half_x, half_y, _ = _half_extents(obj)
        min_x, max_x = inner[0] + half_x, inner[2] - half_x
        min_y, max_y = inner[1] + half_y, inner[3] - half_y
        if min_x > max_x or min_y > max_y:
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


def _resolve_area(scene: SceneSpec, rules: dict[str, Any]) -> dict[str, Any]:
    if rules.get("area"):
        return _normalize_area(rules["area"])
    if scene.area:
        return _normalize_area(scene.area)
    if scene.environment == "site":
        return {"width": 20.0, "depth": 20.0, "center": (0.0, 0.0)}  # type: ignore[dict-item]
    for obj in scene.objects:
        if obj.family in {"room", "house"}:
            width = parse_length(obj.params.get("width", 5.0))
            depth = parse_length(obj.params.get("depth", 4.0))
            position = obj.placement.get("position") or obj.position
            center = (_as_float(position[0], "room center"), _as_float(position[1], "room center"))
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
    radius = max(0.5, 0.5 * math.sqrt(size_x ** 2 + size_y ** 2 + size_z ** 2))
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "render_path": self.render_path,
            "glb_path": self.glb_path,
            "blend_path": self.blend_path,
            "objects": list(self.objects),
            "camera": dict(self.camera),
            "lighting": dict(self.lighting),
            "settings": dict(self.settings),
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

        render_path = output_path / "render.png"
        glb_path = output_path / "scene.glb"
        blend_path = output_path / "scene.blend"
        try:
            await daemon.call("render", {"output_path": str(render_path), "settings": render_settings})
            await daemon.call("export", {"path": str(glb_path), "format": "GLB"})
            await daemon.call("export", {"path": str(blend_path), "format": "BLEND"})
        except Exception as exc:
            raise GenerativeRenderError(f"render/export failed: {exc}") from exc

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
        )


def _blender_name(raw: str, used: set[str]) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_") or "object"
    name = name[:56]
    candidate, index = name, 2
    while candidate in used:
        candidate = f"{name}_{index}"
        index += 1
    return candidate

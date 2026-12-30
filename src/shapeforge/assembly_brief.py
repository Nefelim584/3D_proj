"""A4 design inputs. This side of the planner boundary never receives an acceptance file."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .assembly import MAX_PARTS, Identifier, Length
from .assembly_constraints import Constraint, Description
from .assembly_inputs import prompt_constraints
from .assembly_limits import MAX_PROMPT_BYTES, check_prompt_budget
from .assembly_quality import AssemblyRequirements, bind_roles
from .units import default_unit, parse_length
from .wire_json import read_json_object

_LENGTHS = frozenset({"meters", "min_m", "max_m", "offset_m", "tolerance_m", "view_distance_m"})
_FRAMES = {
    "world": "m; X width, Y depth, +Z up; origin at XY bounds centre on ground Z=0",
    "part": "local XYZ in size_m order from box minimum; up and front are signed local axes",
    "planner": "size_m in m; anchor position and geometry inputs are relative fractions; roll_deg in degrees",
    "scene": "vertices_m local m; location world box centre in m; rotation XYZ Euler degrees",
    "blender": "m; XYZ Euler radians",
}
_METHODS = {
    "exact": "placed_mesh_span", "range": "placed_mesh_span", "relative": "placed_mesh_span_equation",
    "count": "placed_instances", "forbidden": "assigned_pattern", "preference": "advisory",
}


class Project(BaseModel):
    """Versioned user file; no expected verdicts, reference answers or model-generated fields."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    language: Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")] | None = None
    purpose: Description | None = None
    composition: list[Description] = Field(default_factory=list)
    relations: list[Description] = Field(default_factory=list)
    style: Description | None = None
    detail_priorities: list[Description] = Field(default_factory=list)
    surfaces: dict[Identifier, Description] = Field(default_factory=dict)
    view_distance_m: Length | None = None
    role_map: dict[Identifier, Identifier] = Field(default_factory=dict, max_length=MAX_PARTS)
    constraints: list[Constraint] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def _distinct_roles(self) -> Self:
        reverse: dict[str, str] = {}
        for role, design in self.role_map.items():
            if design in reverse or (role != design and design in self.role_map):
                raise ValueError(f"ambiguous role_map: {role} and {reverse.get(design, design)} -> {design}; "
                                 "use one unique design ID per role")
            reverse[design] = role
        return self


class Origin(BaseModel):
    source: Literal["user", "unit_parse", "engine", "llm_estimate", "scene_measurement"]
    original: Any = None


class DesignBrief(BaseModel):
    """Provenance paths inherit from the closest ancestor; the report retains the original prompt."""

    prompt: str
    language: str
    project: Project
    constraints: list[Constraint]
    provenance: dict[str, Origin]
    frames: dict[str, str] = Field(default_factory=lambda: _FRAMES.copy())

    def bindings(self) -> dict[str, str]:
        # A named surface is a user reference even if no numerical check targets that role.
        return {**{name: name for name in self.project.surfaces}, **self.project.role_map}

    def planner_prompt(self) -> str:
        # Inferred constraints are already present in the prompt. Preserving it verbatim also
        # makes plain runs and role-map-only rechecks compatible with recorded replies.
        fields = self.project.model_dump(mode="json", exclude_defaults=True, exclude={"schema_version"})
        if not fields or fields.keys() == {"role_map"}:
            return self.prompt
        data = json.dumps(fields, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        return (f"{self.prompt}\nUser design brief (lengths in metres; world XYZ). Preserve across repairs. "
                f"Use role_map values as exact part IDs. Relative = sum(factor * span) + offset_m "
                f"(default factor 1, offset and tolerance 0).\n{data}")

    def checks(self) -> AssemblyRequirements | None:
        if not self.constraints:
            return None
        return AssemblyRequirements.model_validate({"schema_version": 1, "checks": self.constraints})

    def report(self) -> dict[str, Any]:
        data = self.model_dump(mode="json", exclude={"project": {"constraints"}})
        data["methods"] = {item.id: _METHODS[item.kind] for item in self.constraints}
        return data


def read_project(path: Path | None) -> dict[str, Any]:
    return read_json_object(path, max_bytes=MAX_PROMPT_BYTES) if path else {"schema_version": 1}


def _normalize(fields: dict[str, Any], path: str, origins: dict[str, Origin]) -> dict[str, Any]:
    result = fields.copy()
    for key in fields.keys() & _LENGTHS:
        value = fields[key]
        if isinstance(value, str):
            text = re.sub(r"(?<=\d),(?=\d)", ".", value.lower()).replace("см", "cm").replace("м", "m")
            with default_unit("m"):
                result[key] = round(parse_length(text), 12)
            origins[f"{path}.{key}"] = Origin(source="unit_parse", original=value)
    return result


def build_design_brief(prompt: str, raw: dict[str, Any] | None = None) -> DesignBrief:
    check_prompt_budget(prompt)
    origins = {"prompt": Origin(source="user"), "project": Origin(source="user"),
               "frames": Origin(source="engine"), "methods": Origin(source="engine")}
    data = _normalize(raw if raw is not None else {"schema_version": 1}, "project", origins)
    if isinstance(data.get("constraints"), list):
        data["constraints"] = [
            _normalize(item, f"constraints.{index}", origins) if isinstance(item, dict) else item
            for index, item in enumerate(data["constraints"])
        ]
    project = Project.model_validate(data)
    language = project.language or ("ru" if re.search("[а-яё]", prompt, re.I) else
                                    "en" if re.search("[a-z]", prompt, re.I) else "und")
    origins["language"] = Origin(source="user" if project.language else "engine")
    constraints = list(project.constraints)
    for index, item in enumerate(constraints):
        origins[f"constraints.{index}"] = Origin(source="user")
        for key in type(item).model_fields.keys() - item.model_fields_set:
            origins[f"constraints.{index}.{key}"] = Origin(source="engine")
        if item.kind == "relative":
            for n, term in enumerate(item.terms):
                for key in type(term).model_fields.keys() - term.model_fields_set:
                    origins[f"constraints.{index}.terms.{n}.{key}"] = Origin(source="engine")
    for item, original in prompt_constraints(prompt):
        path = f"constraints.{len(constraints)}"
        origins[path] = Origin(source="user", original=original)
        origins[f"{path}.id"] = Origin(source="engine")
        if item.kind == "exact":
            origins[f"{path}.meters"] = Origin(source="unit_parse", original=original)
            origins[f"{path}.tolerance_m"] = Origin(source="engine")
        constraints.append(item)
    brief = DesignBrief(prompt=prompt, language=language, project=project, constraints=constraints, provenance=origins)
    if checks := brief.checks():
        bind_roles(checks, project.role_map)  # Detect contradictions even between an alias and a literal ID.
    for rule in project.constraints:
        if rule.kind == "count" and rule.count == 0:
            raise ValueError(f"{rule.id}: count requires a present design; specify a positive count or remove it")
    check_prompt_budget(brief.planner_prompt())
    return brief


def design_record(report: dict[str, Any], brief: DesignBrief) -> dict[str, Any]:
    """Link existing artifacts by identity, not primitive, material value or list position."""
    roles = {value: key for key, value in brief.project.role_map.items()}
    geometries = {item["part_id"]: item["geometry"] for item in report["part_geometries"]}
    materials = {item["part_id"] for item in report["part_materials"]}
    plan = report.get("plan") or {}
    designs = []
    for part in plan.get("parts", []):
        key = part["id"]
        features = []
        if key in geometries:
            geometry = geometries[key]
            operations = geometry.get("recipe", {}).get("operations") or geometry.get("operations") or [{"op": "mesh"}]
            for index, op in enumerate(operations):
                slot = op.get("id") or ("base" if index == 0 else "mirror" if op["op"] == "mirror" else "edge")
                features.append({"feature_id": f"{key}:{slot}", "operation": op["op"]})
        designs.append({"role_id": roles.get(key, key), "design_id": key, "features": features,
                        "material_id": f"{key}:surface" if key in materials else None})
    return {
        "designs": designs,
        "instances": [{"instance_id": item["id"], "design_id": item["part"]} for item in plan.get("instances", [])],
        "provenance": {"plan": "llm_estimate", "part_geometries.*.geometry.operations": "llm_estimate",
                       "part_geometries.*.geometry.vertices_m": "engine", "part_materials": "llm_estimate",
                       "identities": "engine", "conformance.measured_size_m": "scene_measurement",
                       "conformance.checks.*.measurement.measured_m": "scene_measurement",
                       "brief_validation.measured_size_m": "scene_measurement",
                       "brief_validation.checks.*.measurement.measured_m": "scene_measurement"},
    }

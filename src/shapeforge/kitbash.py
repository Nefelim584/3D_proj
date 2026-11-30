"""Kitbash pipeline: asset retrieval, composition, and validation.

The pipeline reuses the deterministic :class:`~shapeforge.generative.SceneSpec`
and :class:`~shapeforge.generative.SceneLayout` placement engine, so assets and
parametric families share collision, bounds, wall, anchor, and Poisson rules.

Asset meshes are imported by the Blender daemon (``import_asset``); composition
and validation are pure Python and run without Blender.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from shapeforge.assets import AssetDatabase, AssetError, AssetMatch, AssetRecord
from shapeforge.generative import SceneLayout, SceneObject, SceneSpec, Vec3

logger = logging.getLogger("shapeforge.kitbash")

DEFAULT_CHECKS = ("collision", "bounds", "floating", "anchor", "style", "geometry")
VALID_CHECKS = frozenset(DEFAULT_CHECKS)
_ROLE_RANK = {"hero": 0, "furniture": 1, "prop": 2, "wall": 2, "scatter": 3}


class KitbashError(RuntimeError):
    """Retrieval, composition, or validation failed."""


# ─── Retrieval ──────────────────────────────────────────────────────────────


def _record_tokens(record: AssetRecord) -> set[str]:
    text = " ".join([
        record.name,
        record.category,
        record.style or "",
        record.description,
        " ".join(record.tags),
    ])
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(first: set[str], second: set[str]) -> float:
    if not first or not second:
        return 0.0
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def mmr_select(
    matches: list[AssetMatch],
    limit: int,
    *,
    lambda_: float = 0.7,
) -> list[AssetMatch]:
    """Maximal marginal relevance over lexical scores; deterministic tie-breaks."""
    if limit <= 0 or not matches:
        return []
    if lambda_ < 0.0 or lambda_ > 1.0:
        raise KitbashError("MMR lambda must be between 0 and 1")
    best_score = max(match.score for match in matches) or 1.0
    selected: list[AssetMatch] = []
    remaining = list(matches)
    token_sets = {match.asset.id: _record_tokens(match.asset) for match in matches}
    while remaining and len(selected) < limit:
        if not selected:
            choice = max(remaining, key=lambda match: match.score)
        else:
            selected_tokens = [token_sets[match.asset.id] for match in selected]

            def value(candidate: AssetMatch) -> float:
                similarity = max(
                    _jaccard(token_sets[candidate.asset.id], tokens)
                    for tokens in selected_tokens
                )
                relevance = lambda_ * (candidate.score / best_score)
                return relevance - (1 - lambda_) * similarity

            choice = max(remaining, key=value)
        selected.append(choice)
        remaining.remove(choice)
    return selected


class AssetRetriever:
    """Semantic-ish metadata search with MMR diversification."""

    def __init__(self, database: AssetDatabase) -> None:
        self.database = database

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        limit: int = 20,
        *,
        diversify: bool = True,
    ) -> list[AssetRecord]:
        if isinstance(limit, bool):
            raise KitbashError("limit must be a positive integer")
        try:
            limit_value = int(limit)
        except (TypeError, ValueError) as exc:
            raise KitbashError("limit must be a positive integer") from exc
        if limit_value < 1:
            raise KitbashError("limit must be a positive integer")
        matches = self.database.search(query, filters or {})
        chosen = mmr_select(matches, limit_value) if diversify else matches[:limit_value]
        return [match.asset for match in chosen]


# ─── Composition ────────────────────────────────────────────────────────────


def _coerce_assets(value: Any) -> list[AssetRecord]:
    if isinstance(value, AssetDatabase):
        return value.all()
    if not isinstance(value, (list, tuple)):
        raise KitbashError(f"assets must be an array, got {type(value).__name__}")
    records = []
    for item in value:
        records.append(item if isinstance(item, AssetRecord) else AssetRecord.from_dict(item))
    return records


def _coerce_scene(value: Any) -> SceneSpec:
    if isinstance(value, SceneSpec):
        return value
    if isinstance(value, dict) and "objects" not in value and isinstance(value.get("scene_spec"), dict):
        value = value["scene_spec"]
    if not isinstance(value, dict):
        raise KitbashError(f"scene_spec must be an object, got {type(value).__name__}")
    return SceneSpec.from_dict(value)


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return cleaned or "asset"


def _role_for_asset(record: AssetRecord) -> str:
    surface = str(record.placement.get("surface", "floor")).lower()
    tags = {tag.lower() for tag in record.tags}
    if surface == "wall" or record.category in {"wall", "wall_art", "decor_wall"}:
        return "wall"
    if record.category in {"nature", "vegetation"} or tags & {
        "tree", "pine", "forest", "rock", "stone", "boulder", "grass", "bush", "shrub"
    }:
        return "scatter"
    if record.category == "furniture":
        return "furniture"
    return "prop"


def _overlap_2d(first: tuple[Vec3, Vec3], second: tuple[Vec3, Vec3]) -> float:
    width = min(first[1][0], second[1][0]) - max(first[0][0], second[0][0])
    depth = min(first[1][1], second[1][1]) - max(first[0][1], second[0][1])
    return min(width, depth)


def _overlap_z(first: tuple[Vec3, Vec3], second: tuple[Vec3, Vec3]) -> float:
    return min(first[1][2], second[1][2]) - max(first[0][2], second[0][2])


def _related(first: SceneObject, second: SceneObject) -> bool:
    if first.group_id == second.group_id:
        return True
    first_deps = set(first.depends_on) | {first.group_id}
    second_deps = set(second.depends_on) | {second.group_id}
    return second.group_id in first_deps or first.group_id in second_deps


@dataclass
class ValidationIssue:
    code: str
    severity: str
    object_id: str | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "object_id": self.object_id,
            "message": self.message,
        }


@dataclass
class ValidationReport:
    valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    object_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "object_count": self.object_count,
            "issues": [issue.to_dict() for issue in self.issues],
        }


class SceneComposer:
    """Turn retrieved assets and constraints into a placed :class:`SceneSpec`."""

    def __init__(self, layout: SceneLayout | None = None) -> None:
        self.layout = layout or SceneLayout()

    def compose(
        self,
        assets: Any,
        constraints: dict[str, Any] | None = None,
        area: dict[str, Any] | None = None,
    ) -> SceneSpec:
        records = _coerce_assets(assets)
        if not records:
            raise KitbashError("no assets were supplied to the composer")
        constraints = dict(constraints or {})
        elements = constraints.get("elements")
        if elements is None:
            elements = self._derive_elements(records)
        if not isinstance(elements, list) or not elements:
            raise KitbashError("constraints.elements must be a non-empty array")

        prepared = [dict(element) for element in elements]
        prepared.sort(key=lambda element: _ROLE_RANK.get(str(element.get("role", "prop")), 2))
        element_ids = [str(element.get("id") or "") for element in prepared]
        if any(not element_id for element_id in element_ids):
            raise KitbashError("every constraints.elements entry needs an id")
        if len({_safe_id(element_id) for element_id in element_ids}) != len(element_ids):
            raise KitbashError("constraints.elements ids must be unique after sanitizing")

        environment = str(
            constraints.get("environment")
            or ("site" if any(element.get("role") == "scatter" for element in prepared) else "room")
        )
        if environment not in {"room", "site"}:
            raise KitbashError("environment must be 'room' or 'site'")

        clearance = _positive_number(constraints.get("clearance", 0.15), "clearance")
        used_assets: set[str] = set()
        used_object_ids: set[str] = set()
        objects: list[SceneObject] = []
        metadata_assets: dict[str, dict[str, Any]] = {}

        for element in prepared:
            role = str(element.get("role") or "prop")
            if role not in {"hero", "furniture", "prop", "wall", "scatter"}:
                raise KitbashError(f"element {element.get('id')!r}: unsupported role {role!r}")
            record = self._choose_asset(element, records, used_assets)
            used_assets.add(record.id)
            count = _positive_int(element.get("count", 1), "count")
            if count > 24:
                raise KitbashError(f"element {element.get('id')!r}: count must be at most 24")
            try:
                local_min, local_max = record.local_bounds()
            except AssetError as exc:
                raise KitbashError(str(exc)) from None
            element_id = _safe_id(str(element["id"]))
            anchor_on = element.get("anchor_on")
            depends_on = [self._resolve_anchor(str(anchor_on), prepared)] if anchor_on else []
            placement = dict(element.get("placement") or {})
            if anchor_on:
                placement.setdefault("mode", "anchor")
            elif role == "wall":
                placement.setdefault("mode", "wall")
                placement.setdefault("wall", "north")
            elif role == "scatter":
                placement.setdefault("mode", "scatter")
                placement.setdefault(
                    "clearance",
                    _positive_number(record.placement.get("clearance", 0.4), "asset clearance"),
                )
            else:
                placement.setdefault("mode", "floor")
            scene_role = "scatter" if role == "scatter" else (
                "furniture" if role in {"hero", "furniture"} else "prop"
            )
            params = {
                "path": record.path,
                "asset_id": record.id,
                "category": record.category,
                "style": record.style,
                "tags": list(record.tags),
                "dimensions": dict(record.dimensions or {}),
            }
            for index in range(count):
                base_id = element_id if count == 1 else f"{element_id}_{index + 1}"
                object_id, duplicate = base_id, 2
                while object_id in used_object_ids:
                    object_id = f"{base_id}_{duplicate}"
                    duplicate += 1
                used_object_ids.add(object_id)
                object_placement = dict(placement)
                if anchor_on and count > 1 and object_placement.get("mode") == "anchor":
                    step = 0.0
                    if record.dimensions is not None:
                        step = record.dimensions["width"] + clearance
                    object_placement["offset"] = [
                        (index - (count - 1) / 2) * step,
                        0.0,
                    ]
                objects.append(SceneObject(
                    id=object_id,
                    family="asset",
                    params=dict(params),
                    local_min=local_min,
                    local_max=local_max,
                    role=scene_role,
                    group_id=element_id,
                    depends_on=list(depends_on),
                    placement=object_placement,
                    label=record.name,
                ))
                metadata_assets[object_id] = {"asset_id": record.id, "style": record.style}

        rules: dict[str, Any] = {
            "seed": int(constraints.get("seed", 0)),
            "clearance": clearance,
        }
        resolved_area = area or constraints.get("area")
        if resolved_area:
            rules["area"] = resolved_area
        if constraints.get("circulation"):
            rules["circulation"] = constraints["circulation"]
        if constraints.get("margin") is not None:
            rules["margin"] = constraints["margin"]
        scene = SceneSpec(
            name=str(constraints.get("name") or "kitbash_scene"),
            objects=objects,
            area=resolved_area,
            environment=environment,
            seed=int(constraints.get("seed", 0)),
            metadata={
                "assets": metadata_assets,
                "composition": {
                    "elements": prepared,
                    "clearance": clearance,
                    "environment": environment,
                },
                "expected_style": constraints.get("style"),
            },
        )
        self.layout.arrange(scene, rules)
        scene.metadata["composition"]["warnings"] = list(
            scene.metadata.get("layout_warnings", [])
        )
        return scene

    def _derive_elements(self, records: list[AssetRecord]) -> list[dict[str, Any]]:
        def hero_key(record: AssetRecord) -> tuple[int, float, str]:
            preferred = 0 if record.category in {"furniture", "architecture"} else 1
            return (preferred, -record.volume, record.id)

        ordered = sorted(records, key=hero_key)
        hero = ordered[0]
        elements: list[dict[str, Any]] = [{
            "id": _safe_id(hero.id),
            "asset_id": hero.id,
            "role": "hero",
            "count": 1,
        }]
        used_ids = {elements[0]["id"]}
        for record in ordered[1:]:
            role = _role_for_asset(record)
            base = _safe_id(record.id)
            element_id, index = base, 2
            while element_id in used_ids:
                element_id = f"{base}_{index}"
                index += 1
            used_ids.add(element_id)
            elements.append({
                "id": element_id,
                "asset_id": record.id,
                "role": role,
                "count": 1,
            })
        return elements

    def _choose_asset(
        self,
        element: dict[str, Any],
        records: list[AssetRecord],
        used_assets: set[str],
    ) -> AssetRecord:
        by_id = {record.id: record for record in records}
        asset_id = element.get("asset_id")
        if asset_id:
            record = by_id.get(str(asset_id))
            if record is None:
                raise KitbashError(
                    f"element {element.get('id')!r} references unknown asset {asset_id!r}"
                )
            return record
        role = str(element.get("role") or "prop")
        query = str(element.get("query") or "").strip().lower()
        candidates = [record for record in records if record.id not in used_assets]
        if query:
            candidates.sort(key=lambda record: (-self._query_score(query, record), record.id))
        if candidates:
            matching = [record for record in candidates if _role_for_asset(record) == role]
            return (matching or candidates)[0]
        return records[0]

    @staticmethod
    def _query_score(query: str, record: AssetRecord) -> int:
        tokens = set(re.findall(r"[a-z0-9]+", query))
        haystack = " ".join([
            record.name, record.category, record.style or "",
            record.description, " ".join(record.tags),
        ]).lower()
        return sum(1 for token in tokens if token in haystack)

    @staticmethod
    def _resolve_anchor(anchor_on: str, elements: list[dict[str, Any]]) -> str:
        for element in elements:
            if str(element.get("id")) == anchor_on:
                return anchor_on
        for element in elements:
            if str(element.get("asset_id")) == anchor_on:
                return str(element["id"])
        raise KitbashError(f"anchor_on references unknown element or asset {anchor_on!r}")


class SceneValidator:
    """Hard checks (collision/bounds/floating/anchor/geometry) and soft style checks."""

    def validate(
        self,
        scene: SceneSpec | dict[str, Any],
        checks: list[str] | None = None,
    ) -> ValidationReport:
        scene = _coerce_scene(scene)
        selected = set(checks) if checks else set(DEFAULT_CHECKS)
        unknown = selected - VALID_CHECKS
        if unknown:
            raise KitbashError(f"unknown validation check(s): {', '.join(sorted(unknown))}")
        issues: list[ValidationIssue] = []
        objects = scene.objects
        boxes = {obj.id: obj.world_aabb() for obj in objects}

        if "geometry" in selected:
            for obj in objects:
                if obj.local_max[0] <= obj.local_min[0] or obj.local_max[1] <= obj.local_min[1]:
                    issues.append(ValidationIssue(
                        "geometry", "error", obj.id,
                        f"asset {obj.id!r} has an empty footprint",
                    ))

        if "bounds" in selected and scene.area:
            area: dict[str, Any] = dict(scene.area)
            width = float(area["width"])
            depth = float(area["depth"])
            center = area.get("center") or (0.0, 0.0)
            rect = (
                float(center[0]) - width / 2,
                float(center[1]) - depth / 2,
                float(center[0]) + width / 2,
                float(center[1]) + depth / 2,
            )
            for obj in objects:
                low, high = boxes[obj.id]
                if (
                    low[0] < rect[0] - 0.05
                    or low[1] < rect[1] - 0.05
                    or high[0] > rect[2] + 0.05
                    or high[1] > rect[3] + 0.05
                ):
                    issues.append(ValidationIssue(
                        "bounds", "error", obj.id,
                        f"{obj.id!r} extends outside the composition area",
                    ))

        if "floating" in selected or "anchor" in selected:
            for obj in objects:
                low, high = boxes[obj.id]
                placement_mode = str(obj.placement.get("mode") or "")
                stacked = bool(obj.depends_on) and placement_mode in {"anchor", ""}
                if stacked:
                    if "anchor" not in selected:
                        continue
                    anchor = self._find_anchor(obj, objects)
                    if anchor is None:
                        issues.append(ValidationIssue(
                            "anchor", "error", obj.id,
                            f"{obj.id!r} depends on a missing anchor",
                        ))
                        continue
                    anchor_low, anchor_high = boxes[anchor.id]
                    if abs(low[2] - anchor_high[2]) > 0.03:
                        issues.append(ValidationIssue(
                            "anchor", "error", obj.id,
                            f"{obj.id!r} is not resting on {anchor.id!r} "
                            f"(bottom {low[2]:.3f}, anchor top {anchor_high[2]:.3f})",
                        ))
                    center_x = (low[0] + high[0]) / 2
                    center_y = (low[1] + high[1]) / 2
                    if not (
                        anchor_low[0] - 0.05 <= center_x <= anchor_high[0] + 0.05
                        and anchor_low[1] - 0.05 <= center_y <= anchor_high[1] + 0.05
                    ):
                        issues.append(ValidationIssue(
                            "anchor", "error", obj.id,
                            f"{obj.id!r} is not centred over {anchor.id!r}",
                        ))
                elif "floating" in selected and low[2] > 0.02:
                    issues.append(ValidationIssue(
                        "floating", "error", obj.id,
                        f"{obj.id!r} floats {low[2]:.3f}m above the floor without an anchor",
                    ))

        if "collision" in selected:
            def is_stacked(obj: SceneObject) -> bool:
                return bool(obj.depends_on) and str(obj.placement.get("mode") or "") in {"anchor", ""}

            for index, first in enumerate(objects):
                for second in objects[index + 1:]:
                    if _related(first, second) and (is_stacked(first) or is_stacked(second)):
                        continue
                    first_box, second_box = boxes[first.id], boxes[second.id]
                    if _overlap_z(first_box, second_box) <= 0.01:
                        continue
                    overlap = _overlap_2d(first_box, second_box)
                    if overlap > 0.01:
                        issues.append(ValidationIssue(
                            "collision", "error", first.id,
                            f"{first.id!r} and {second.id!r} overlap by {overlap:.3f}m",
                        ))

        if "style" in selected:
            styles = sorted({
                str(obj.params.get("style"))
                for obj in objects
                if obj.family == "asset" and obj.params.get("style")
            })
            if len(styles) > 1:
                issues.append(ValidationIssue(
                    "style_mixed", "warning", None,
                    f"mixed styles in one composition: {', '.join(styles)}",
                ))
            expected = scene.metadata.get("expected_style")
            if expected:
                mismatched = [
                    obj.id for obj in objects
                    if obj.family == "asset"
                    and obj.params.get("style")
                    and str(obj.params["style"]).lower() != str(expected).lower()
                ]
                if mismatched:
                    issues.append(ValidationIssue(
                        "style_mismatch", "warning", None,
                        f"expected style {str(expected)!r}; mismatched: {', '.join(mismatched)}",
                    ))

        valid = not any(issue.severity == "error" for issue in issues)
        return ValidationReport(valid=valid, issues=issues, object_count=len(objects))

    @staticmethod
    def _find_anchor(obj: SceneObject, objects: list[SceneObject]) -> SceneObject | None:
        for dependency in obj.depends_on:
            for candidate in objects:
                if candidate.group_id == dependency or candidate.id == dependency:
                    return candidate
        return None


def _positive_number(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise KitbashError(f"{what} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise KitbashError(f"{what} must be a number") from exc
    if number < 0:
        raise KitbashError(f"{what} must be non-negative")
    return number


def _positive_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise KitbashError(f"{what} must be an integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise KitbashError(f"{what} must be an integer") from exc
    if number < 1:
        raise KitbashError(f"{what} must be at least 1")
    return number

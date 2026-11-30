"""Asset catalog and metadata for the kitbash pipeline.

An asset is a mesh file (GLB/GLTF/OBJ/FBX/STL) plus optional JSON metadata.
Scanning never opens the mesh: dimensions, anchors, and placement constraints
must come from a sidecar, because automatic metadata extraction from mesh
files is still backlog Phase G. Search is lexical (field-weighted BM25-like
scoring) over metadata; a vector backend can replace ``search`` later without
changing the retriever or composer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shapeforge.units import parse_length

logger = logging.getLogger("shapeforge.assets")

ASSET_SUFFIXES = frozenset({".glb", ".gltf", ".obj", ".fbx", ".stl"})
FIELD_WEIGHTS = {
    "name": 3.0,
    "tags": 2.5,
    "category": 2.0,
    "style": 1.5,
    "description": 1.0,
    "path": 0.5,
}
_STOPWORDS = frozenset({
    "a", "an", "and", "the", "of", "for", "with", "in", "on", "at", "to",
    "asset", "assets", "model", "mesh", "low", "high", "poly", "glb", "obj",
    "fbx", "stl", "gltf",
})
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_CATEGORY_HINTS: tuple[tuple[str, str], ...] = (
    ("chair", "furniture"), ("table", "furniture"), ("sofa", "furniture"),
    ("couch", "furniture"), ("shelf", "furniture"), ("cabinet", "furniture"),
    ("desk", "furniture"), ("bed", "furniture"), ("bench", "furniture"),
    ("tree", "nature"), ("pine", "nature"), ("oak", "nature"), ("birch", "nature"),
    ("rock", "nature"), ("stone", "nature"), ("boulder", "nature"),
    ("grass", "nature"), ("bush", "nature"), ("shrub", "nature"),
    ("lamp", "lighting"), ("light", "lighting"), ("lantern", "lighting"),
    ("rug", "decor"), ("vase", "decor"), ("painting", "decor"), ("plant", "decor"),
    ("door", "architecture"), ("window", "architecture"), ("wall", "architecture"),
)
_STYLE_WORDS = frozenset({
    "modern", "minimal", "minimalist", "contemporary", "scandinavian", "nordic",
    "industrial", "rustic", "vintage", "victorian", "classic", "cozy", "cabin",
    "autumn", "forest", "gothic", "japanese", "mediterranean",
})
_CATEGORY_NAMES = frozenset({
    "furniture", "nature", "lighting", "decor", "architecture", "vegetation",
    "props", "misc",
})


class AssetError(ValueError):
    """An asset record or metadata sidecar is malformed."""


@dataclass
class AssetRecord:
    """One catalog entry. Dimensions are meters unless a sidecar overrides bounds."""

    id: str
    path: str | None = None
    name: str = ""
    category: str = "misc"
    style: str | None = None
    tags: list[str] = field(default_factory=list)
    description: str = ""
    dimensions: dict[str, float] | None = None
    bounds: dict[str, list[float]] | None = None
    anchors: list[dict[str, Any]] = field(default_factory=list)
    placement: dict[str, Any] = field(default_factory=dict)
    version: str = ""

    def __post_init__(self) -> None:
        self.id = str(self.id).strip()
        if not self.id:
            raise AssetError("asset id is required")
        self.path = str(self.path) if self.path else None
        self.name = str(self.name or self.id.replace("_", " ").title())
        self.category = str(self.category or "misc").strip().lower()
        self.style = str(self.style).strip().lower() if self.style else None
        if isinstance(self.tags, str) or not isinstance(self.tags, (list, tuple)):
            raise AssetError("tags must be an array")
        self.tags = sorted({str(tag).strip().lower() for tag in self.tags if str(tag).strip()})
        self.description = str(self.description or "")
        self.dimensions = _normalize_dimensions(self.dimensions)
        self.bounds = _normalize_bounds(self.bounds)
        if self.dimensions is None and self.bounds is not None:
            low, high = self.bounds["min"], self.bounds["max"]
            self.dimensions = {
                "width": high[0] - low[0],
                "depth": high[1] - low[1],
                "height": high[2] - low[2],
            }
        self.anchors = _normalize_anchors(self.anchors)
        if not self.anchors and self.dimensions is not None:
            height = self.dimensions["height"]
            self.anchors = [
                {"name": "bottom_center", "position": [0.0, 0.0, 0.0], "kind": "surface"},
                {"name": "top_center", "position": [0.0, 0.0, height], "kind": "surface"},
            ]
        placement = dict(self.placement)
        placement.setdefault("surface", "floor")
        placement.setdefault("clearance", 0.3)
        placement.setdefault("allow_rotation", True)
        self.placement = placement
        self.version = str(self.version or "")

    @property
    def volume(self) -> float:
        if self.dimensions is None:
            return 0.0
        return (
            self.dimensions["width"]
            * self.dimensions["depth"]
            * self.dimensions["height"]
        )

    def local_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Local AABB; assets are assumed bottom-center unless bounds say otherwise."""
        if self.bounds is not None:
            return tuple(self.bounds["min"]), tuple(self.bounds["max"])  # type: ignore[return-value]
        if self.dimensions is None:
            raise AssetError(
                f"asset {self.id!r} has no dimensions or bounds; add them to the sidecar"
            )
        width, depth, height = (
            self.dimensions["width"],
            self.dimensions["depth"],
            self.dimensions["height"],
        )
        return (-width / 2, -depth / 2, 0.0), (width / 2, depth / 2, height)

    def anchor(self, name: str) -> dict[str, Any] | None:
        return next((anchor for anchor in self.anchors if anchor["name"] == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "name": self.name,
            "category": self.category,
            "style": self.style,
            "tags": list(self.tags),
            "description": self.description,
            "dimensions": dict(self.dimensions) if self.dimensions else None,
            "bounds": self.bounds,
            "anchors": [dict(anchor) for anchor in self.anchors],
            "placement": dict(self.placement),
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AssetRecord:
        if not isinstance(data, dict):
            raise AssetError(f"asset must be an object, got {type(data).__name__}")
        if "id" not in data:
            raise AssetError("asset metadata is missing 'id'")
        return cls(
            id=data["id"],
            path=data.get("path"),
            name=data.get("name", ""),
            category=data.get("category", "misc"),
            style=data.get("style"),
            tags=list(data.get("tags") or []),
            description=data.get("description", ""),
            dimensions=data.get("dimensions"),
            bounds=data.get("bounds"),
            anchors=list(data.get("anchors") or []),
            placement=dict(data.get("placement") or {}),
            version=data.get("version", ""),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> AssetRecord:
        """Load a sidecar next to ``path``; metadata keys such as path are preserved."""
        return _record_from_path(Path(path))


@dataclass(frozen=True)
class AssetMatch:
    """Search result with its lexical score."""

    asset: AssetRecord
    score: float


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    ]


def _normalize_dimensions(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise AssetError("dimensions must be an object with width/depth/height")
    result: dict[str, float] = {}
    for key in ("width", "depth", "height"):
        if key not in value:
            raise AssetError(f"dimensions is missing {key!r}")
        try:
            result[key] = parse_length(value[key])
        except Exception as exc:
            raise AssetError(f"dimension {key!r}: {exc}") from None
        if result[key] <= 0:
            raise AssetError(f"dimension {key!r} must be positive")
    return result


def _normalize_bounds(value: Any) -> dict[str, list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or "min" not in value or "max" not in value:
        raise AssetError("bounds must be {\"min\": [x,y,z], \"max\": [x,y,z]}")
    result: dict[str, list[float]] = {}
    for key in ("min", "max"):
        vector = list(value[key])
        if len(vector) != 3:
            raise AssetError(f"bounds.{key} must have 3 components")
        try:
            result[key] = [parse_length(component) for component in vector]
        except Exception as exc:
            raise AssetError(f"bounds.{key}: {exc}") from None
    if any(high <= low for low, high in zip(result["min"], result["max"])):
        raise AssetError("bounds.max must be greater than bounds.min on every axis")
    return result


def _normalize_anchors(value: Any) -> list[dict[str, Any]]:
    if not value:
        return []
    if not isinstance(value, list):
        raise AssetError("anchors must be an array")
    anchors = []
    for index, item in enumerate(value, 1):
        if not isinstance(item, dict):
            raise AssetError(f"anchor #{index} must be an object")
        name = str(item.get("name") or f"anchor_{index}")
        position = list(item.get("position") or [0.0, 0.0, 0.0])
        if len(position) != 3:
            raise AssetError(f"anchor {name!r}: position must have 3 components")
        try:
            position = [parse_length(component) for component in position]
        except Exception as exc:
            raise AssetError(f"anchor {name!r}: {exc}") from None
        anchors.append({
            "name": name,
            "position": position,
            "kind": str(item.get("kind") or "point"),
        })
    return anchors


def _sidecar_path(path: Path) -> Path | None:
    for candidate in (
        path.with_suffix(path.suffix + ".meta.json"),
        path.with_suffix(".meta.json"),
    ):
        if candidate.is_file():
            return candidate
    return None


def _file_hash(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _infer_metadata(path: Path) -> dict[str, Any]:
    tokens = _tokens(" ".join([*path.parts[:-1], path.stem]))
    category = next(
        (inferred for hint, inferred in _CATEGORY_HINTS if hint in tokens),
        next((part for part in reversed(path.parts[:-1]) if part.lower() in _CATEGORY_NAMES), "misc"),
    )
    style = next((token for token in tokens if token in _STYLE_WORDS), None)
    tags = sorted({token for token in tokens if token not in _CATEGORY_NAMES})
    if style and style not in tags:
        tags.append(style)
    name = path.stem.replace("_", " ").replace("-", " ").title()
    return {
        "name": name,
        "category": category,
        "style": style,
        "tags": tags,
        "description": f"{name} ({category}{', ' + style if style else ''})",
    }


def _record_from_path(path: Path) -> AssetRecord:
    if path.suffix.lower() not in ASSET_SUFFIXES:
        raise AssetError(f"unsupported asset type {path.suffix!r}")
    inferred = _infer_metadata(path)
    data: dict[str, Any] = {"id": path.stem, "path": str(path.resolve()), **inferred}
    sidecar = _sidecar_path(path)
    if sidecar is not None:
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise AssetError(f"{sidecar}: invalid JSON: {exc}") from exc
        if not isinstance(metadata, dict):
            raise AssetError(f"{sidecar}: metadata must be an object")
        data.update(metadata)
        data["path"] = str(path.resolve())
        # Inference fills gaps, explicit sidecar values win.
        for key in ("name", "category", "style", "tags", "description"):
            if metadata.get(key) in (None, "", []):
                data[key] = inferred[key]
    data["version"] = _file_hash(path)
    return AssetRecord.from_dict(data)


class AssetDatabase:
    """In-memory catalog with optional JSON persistence."""

    def __init__(self, store_path: str | Path | None = None) -> None:
        self.store_path = Path(store_path) if store_path else None
        self._records: dict[str, AssetRecord] = {}
        if self.store_path is not None and self.store_path.is_file():
            self.load()

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records.values())

    def get(self, asset_id: str) -> AssetRecord | None:
        return self._records.get(asset_id)

    def all(self) -> list[AssetRecord]:
        return sorted(self._records.values(), key=lambda record: record.id)

    def upsert(self, record: AssetRecord) -> AssetRecord:
        existing = self._records.get(record.id)
        if existing is not None and existing.path != record.path:
            suffix = record.version or hashlib.sha1(
                (record.path or record.id).encode("utf-8")
            ).hexdigest()[:6]
            record.id = f"{record.id}_{suffix}"
        self._records[record.id] = record
        return record

    def remove(self, asset_id: str) -> bool:
        return self._records.pop(asset_id, None) is not None

    def scan(
        self,
        directory: str | Path,
        *,
        recursive: bool = True,
        save: bool = False,
    ) -> list[AssetRecord]:
        """Index every supported mesh under ``directory``; sidecars supply metadata."""
        root = Path(directory)
        if not root.is_dir():
            raise AssetError(f"asset directory does not exist: {root}")
        paths = root.rglob("*") if recursive else root.iterdir()
        records = []
        for path in sorted(item for item in paths if item.is_file()):
            if path.suffix.lower() not in ASSET_SUFFIXES:
                continue
            try:
                records.append(self.upsert(_record_from_path(path)))
            except AssetError as exc:
                logger.warning("Skipping asset %s: %s", path, exc)
        if save:
            self.save()
        return records

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.store_path
        if target is None:
            raise AssetError("no catalog path configured")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "assets": [record.to_dict() for record in self.all()],
        }
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(target)
        return target

    def load(self, path: str | Path | None = None) -> int:
        target = Path(path) if path is not None else self.store_path
        if target is None or not target.is_file():
            return 0
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse asset catalog %s: %s", target, exc)
            return 0
        records = payload.get("assets") if isinstance(payload, dict) else None
        if not isinstance(records, list):
            return 0
        loaded = 0
        for item in records:
            try:
                self.upsert(AssetRecord.from_dict(item))
                loaded += 1
            except AssetError as exc:
                logger.warning("Skipping malformed asset record: %s", exc)
        return loaded

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[AssetMatch]:
        """Field-weighted lexical search; deterministic tie-break by id."""
        records = [
            record for record in self._records.values()
            if _matches_filters(record, filters or {})
        ]
        if not records:
            return []
        query_tokens = _tokens(query)
        documents: dict[str, dict[str, list[str]]] = {}
        document_frequency: dict[str, int] = {}
        for record in records:
            fields = {
                "name": _tokens(record.name),
                "tags": [token for tag in record.tags for token in _tokens(tag)],
                "category": _tokens(record.category),
                "style": _tokens(record.style or ""),
                "description": _tokens(record.description),
                "path": _tokens(record.path or ""),
            }
            documents[record.id] = fields
            for token in set(query_tokens):
                if any(token in tokens for tokens in fields.values()):
                    document_frequency[token] = document_frequency.get(token, 0) + 1
        total = len(records)
        idf = {
            token: math.log((total + 1) / (document_frequency.get(token, 0) + 1)) + 1.0
            for token in set(query_tokens)
        }
        matches = []
        for record in records:
            fields = documents[record.id]
            score = 0.0
            for token in query_tokens:
                for field_name, weight in FIELD_WEIGHTS.items():
                    if token in fields[field_name]:
                        score += weight * idf[token]
            if query_tokens and query.lower() in record.name.lower():
                score += 2.0
            matches.append(AssetMatch(asset=record, score=score))
        matches.sort(key=lambda match: (-match.score, match.asset.id))
        return matches[:limit] if limit is not None else matches


def _matches_filters(record: AssetRecord, filters: dict[str, Any]) -> bool:
    category = filters.get("category")
    if category and record.category != str(category).lower():
        return False
    style = filters.get("style")
    if style and (record.style or "") != str(style).lower():
        return False
    surface = filters.get("surface")
    if surface and str(record.placement.get("surface", "floor")).lower() != str(surface).lower():
        return False
    tags = {tag.lower() for tag in record.tags}
    tags_any = {str(tag).lower() for tag in filters.get("tags_any") or []}
    if tags_any and not tags & tags_any:
        return False
    tags_all = {str(tag).lower() for tag in filters.get("tags_all") or []}
    if tags_all and not tags_all <= tags:
        return False
    max_dimensions = filters.get("max_dimensions") or {}
    if max_dimensions:
        if record.dimensions is None:
            return False
        for key in ("width", "depth", "height"):
            if key in max_dimensions and record.dimensions[key] > parse_length(max_dimensions[key]):
                return False
    if record.dimensions is not None:
        min_height = filters.get("min_height")
        max_height = filters.get("max_height")
        if min_height is not None and record.dimensions["height"] < parse_length(min_height):
            return False
        if max_height is not None and record.dimensions["height"] > parse_length(max_height):
            return False
    return True


def default_asset_database() -> AssetDatabase:
    """Load the catalog, or build it from ``SHAPEFORGE_ASSET_LIBRARY`` once."""
    catalog = Path(os.environ.get("SHAPEFORGE_ASSET_CATALOG", "assets/.shapeforge_catalog.json"))
    library = Path(os.environ.get("SHAPEFORGE_ASSET_LIBRARY", "assets/library"))
    database = AssetDatabase(catalog)
    if library.is_dir():
        try:
            database.scan(library, save=True)
        except (AssetError, OSError) as exc:
            logger.error("Failed to scan asset library %s: %s", library, exc)
    return database

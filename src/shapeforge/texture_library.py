"""F23: local PBR texture library, channel normalization, indexing, safe selection, cache and portable bundles.

Design invariants:

* Every :class:`TextureSet` records stable ID, bilingual RU/EN tags, source,
  license, author, physical tile size in metres, available resolutions,
  normalized channels, per-file SHA-256 hashes and normal-map convention.
* Channel normalization explicitly distinguishes ``roughness`` vs
  ``glossiness`` (inverted), ``opengl`` vs ``directx`` normals, and individual
  maps vs packed ``ORM``/``ARM``/``RMA``/``MRA`` maps. Ambiguous files are
  explicitly flagged and never silently guessed.
* Images are validated for path confinement, format, dimensions, channel count
  and decompression-bomb pixel/byte budgets before decoding. Missing maps and
  unproven redistribution rights are tracked explicitly.
* Search returns ONLY non-zero matches (empty list instead of a random surface).
* LLMs pick only from a vetted ID shortlist and may never specify filesystem paths.
* Network downloads from Poly Haven / ambientCG are strictly explicit actions,
  never triggered implicitly by generation or indexing.
* Portable bundles verify every file hash and block non-redistributable or
  unproven-license sets BEFORE publishing rather than shipping an incomplete
  bundle claimed to be self-contained.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from PIL import Image

__all__ = [
    "ALLOWED_IMAGE_FORMATS",
    "ALLOWED_IMAGE_SUFFIXES",
    "MAX_FILE_BYTES",
    "MAX_IMAGE_PIXELS",
    "MAX_IMAGE_SIDE",
    "MAX_UNPACKED_BYTES",
    "NORMAL_CONVENTIONS",
    "OPEN_REDISTRIBUTABLE_SPDX",
    "TEXTURE_BUNDLE_VERSION",
    "TEXTURE_INDEX_VERSION",
    "TEXTURE_SET_VERSION",
    "ChannelMap",
    "InvalidationReport",
    "LicenseInfo",
    "PortableBundleManifest",
    "RedistributionBlockedError",
    "TextureCache",
    "TextureIndex",
    "TextureLibraryError",
    "TextureSearchHit",
    "TextureSelection",
    "TextureSet",
    "build_llm_texture_shortlist",
    "download_ambientcg_set",
    "download_polyhaven_set",
    "import_ambientcg_dir",
    "import_polyhaven_dir",
    "import_texture_dir",
    "inspect_image_file",
    "load_portable_bundle",
    "normalize_channel_filename",
    "package_portable_bundle",
    "parse_texture_selection",
    "resolve_texture_paths",
    "texture_image_id",
    "texture_selection_schema",
]

TEXTURE_SET_VERSION = 1
TEXTURE_INDEX_VERSION = 1
TEXTURE_BUNDLE_VERSION = 1

ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "TIFF", "WEBP"})
ALLOWED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"})
NORMAL_CONVENTIONS = frozenset({"opengl", "directx", "ambiguous", "none"})

MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 67_108_864  # 8192 * 8192
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_UNPACKED_BYTES = 256 * 1024 * 1024

OPEN_REDISTRIBUTABLE_SPDX = frozenset({
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
})
NON_REDISTRIBUTABLE_SPDX = frozenset({"PROPRIETARY", "NO_REDISTRIBUTION", "COMMERCIAL_RESTRICTED"})

CORE_PBR_CHANNELS = ("base_color", "roughness", "normal", "metallic", "ao", "height")

_SET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}")
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_PATH_FORBIDDEN_RE = re.compile(r"[/\\:]|\.\.")

# Bilingual category/material keyword enrichment for RU + EN search parity.
_BILINGUAL_TAGS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "wood": (("wood", "timber", "grain"), ("дерево", "древесина", "текстура дерева")),
    "oak": (("oak", "wood", "hardwood", "veneer"), ("дуб", "дубовый", "дерево", "шпон")),
    "walnut": (("walnut", "wood", "dark wood"), ("орех", "дерево")),
    "pine": (("pine", "wood", "softwood"), ("сосна", "дерево")),
    "metal": (("metal", "metallic"), ("металл", "металлический")),
    "steel": (("steel", "metal", "iron"), ("сталь", "металл", "железо")),
    "brass": (("brass", "bronze", "metal", "gold"), ("латунь", "бронза", "металл")),
    "stone": (("stone", "rock"), ("камень", "каменный")),
    "marble": (("marble", "stone"), ("мрамор", "камень")),
    "concrete": (("concrete", "cement", "stone"), ("бетон", "цемент")),
    "brick": (("brick", "masonry", "wall"), ("кирпич", "кладка")),
    "fabric": (("fabric", "cloth", "textile", "woven"), ("ткань", "текстиль", "материя")),
    "linen": (("linen", "fabric", "cloth"), ("лён", "лен", "льняной", "ткань")),
    "leather": (("leather", "hide"), ("кожа", "кожаный")),
    "ceramic": (("ceramic", "porcelain", "tile"), ("керамика", "фарфор", "плитка")),
    "plaster": (("plaster", "stucco", "wall"), ("штукатурка", "стена")),
}

_MODE_CHANNELS = {"1": 1, "L": 1, "LA": 2, "P": 3, "RGB": 3, "RGBA": 4, "I": 1, "I;16": 1, "F": 1}


class TextureLibraryError(ValueError):
    """A texture set, channel, image file, selection or bundle failed validation."""


class RedistributionBlockedError(TextureLibraryError):
    """One or more texture sets cannot legally be bundled into a portable package."""

    def __init__(self, blocked: Sequence[dict[str, str]]) -> None:
        self.blocked = tuple(blocked)
        summary = "; ".join(f"{item['id']} ({item['license']}: {item['reason']})" for item in blocked)
        super().__init__(f"portable packaging blocked by redistribution/license checks: {summary}")


# --------------------------------------------------------------------------- Data contracts


@dataclass(frozen=True, slots=True)
class LicenseInfo:
    """Provenance and redistribution rights for a texture set."""

    spdx: str = "UNKNOWN"
    author: str = "unknown"
    source: str = "local"
    proven: bool = False
    redistributable: bool | None = None
    attribution_required: bool = False
    source_url: str | None = None

    def __post_init__(self) -> None:
        spdx = str(self.spdx or "UNKNOWN").strip()
        object.__setattr__(self, "spdx", spdx)
        object.__setattr__(self, "author", str(self.author or "unknown").strip() or "unknown")
        object.__setattr__(self, "source", str(self.source or "local").strip().lower() or "local")
        if not isinstance(self.proven, bool):
            raise TextureLibraryError("license.proven must be a boolean")
        if self.redistributable is not None and not isinstance(self.redistributable, bool):
            raise TextureLibraryError("license.redistributable must be boolean or None")
        if self.redistributable is None and self.proven:
            if spdx in OPEN_REDISTRIBUTABLE_SPDX:
                object.__setattr__(self, "redistributable", True)
            elif spdx in NON_REDISTRIBUTABLE_SPDX:
                object.__setattr__(self, "redistributable", False)
        if spdx.startswith("CC-BY") and not self.attribution_required:
            object.__setattr__(self, "attribution_required", True)

    @property
    def can_redistribute(self) -> bool:
        return bool(self.proven and self.redistributable is True)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "spdx": self.spdx,
            "author": self.author,
            "source": self.source,
            "proven": self.proven,
            "redistributable": self.redistributable,
            "attribution_required": self.attribution_required,
        }
        if self.source_url:
            out["source_url"] = self.source_url
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LicenseInfo:
        return cls(
            spdx=str(data.get("spdx", "UNKNOWN")),
            author=str(data.get("author", "unknown")),
            source=str(data.get("source", "local")),
            proven=bool(data.get("proven", False)),
            redistributable=data.get("redistributable"),
            attribution_required=bool(data.get("attribution_required", False)),
            source_url=str(data["source_url"]) if data.get("source_url") else None,
        )


@dataclass(frozen=True, slots=True)
class ChannelMap:
    """One verified image file mapped to a normalized PBR channel role."""

    role: str
    path: str
    resolution: tuple[int, int]
    format: str
    channels: int
    colorspace: str
    sha256: str
    file_bytes: int
    normal_convention: str | None = None
    invert_to_roughness: bool = False
    packed_channels: tuple[str, str, str] | None = None
    ambiguous: bool = False
    ambiguity_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.role or not isinstance(self.role, str):
            raise TextureLibraryError("channel role must be non-empty")
        _validate_relpath(self.path)
        w, h = self.resolution
        if not (1 <= w <= MAX_IMAGE_SIDE and 1 <= h <= MAX_IMAGE_SIDE):
            raise TextureLibraryError(f"channel {self.role!r} resolution {self.resolution} out of bounds")
        if self.format not in ALLOWED_IMAGE_FORMATS:
            raise TextureLibraryError(f"unsupported image format {self.format!r}")
        if self.channels not in (1, 2, 3, 4):
            raise TextureLibraryError(f"unsupported channel count {self.channels}")
        if self.colorspace not in ("sRGB", "Non-Color"):
            raise TextureLibraryError(f"colorspace must be 'sRGB' or 'Non-Color'; got {self.colorspace!r}")
        if self.normal_convention is not None and self.normal_convention not in NORMAL_CONVENTIONS:
            raise TextureLibraryError(f"invalid normal_convention {self.normal_convention!r}")
        if self.packed_channels is not None and len(self.packed_channels) != 3:
            raise TextureLibraryError("packed_channels must specify 3 channels (R, G, B)")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "role": self.role,
            "path": self.path,
            "resolution": [self.resolution[0], self.resolution[1]],
            "format": self.format,
            "channels": self.channels,
            "colorspace": self.colorspace,
            "sha256": self.sha256,
            "file_bytes": self.file_bytes,
            "invert_to_roughness": self.invert_to_roughness,
            "ambiguous": self.ambiguous,
        }
        if self.normal_convention is not None:
            out["normal_convention"] = self.normal_convention
        if self.packed_channels is not None:
            out["packed_channels"] = list(self.packed_channels)
        if self.ambiguity_reason is not None:
            out["ambiguity_reason"] = self.ambiguity_reason
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChannelMap:
        res = data["resolution"]
        packed = data.get("packed_channels")
        return cls(
            role=str(data["role"]),
            path=str(data["path"]),
            resolution=(int(res[0]), int(res[1])),
            format=str(data["format"]),
            channels=int(data["channels"]),
            colorspace=str(data["colorspace"]),
            sha256=str(data["sha256"]),
            file_bytes=int(data["file_bytes"]),
            normal_convention=data.get("normal_convention"),
            invert_to_roughness=bool(data.get("invert_to_roughness", False)),
            packed_channels=(str(packed[0]), str(packed[1]), str(packed[2])) if packed is not None else None,
            ambiguous=bool(data.get("ambiguous", False)),
            ambiguity_reason=data.get("ambiguity_reason"),
        )


@dataclass(frozen=True, slots=True)
class TextureSet:
    """One verified PBR texture set with provenance, physical scale, channels and hashes."""

    id: str
    category: str
    tags_en: tuple[str, ...]
    tags_ru: tuple[str, ...]
    license: LicenseInfo
    tile_size_m: tuple[float, float]
    resolutions: tuple[int, ...]
    normal_convention: str
    maps: dict[str, ChannelMap]
    tone: str = "neutral"
    sample_hex: str = "#808080"
    direction: str = "isotropic"
    missing_maps: tuple[str, ...] = ()
    ambiguous_files: tuple[dict[str, str], ...] = ()
    provenance_warnings: tuple[str, ...] = ()
    root_dir: str | None = None
    version: int = TEXTURE_SET_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or _SET_ID_RE.fullmatch(self.id) is None:
            raise TextureLibraryError(f"invalid texture set id {self.id!r}")
        if self.version != TEXTURE_SET_VERSION:
            raise TextureLibraryError(f"unsupported TextureSet version {self.version!r}")
        tw, th = self.tile_size_m
        if not (math.isfinite(tw) and math.isfinite(th) and 0.001 <= tw <= 100.0 and 0.001 <= th <= 100.0):
            raise TextureLibraryError(f"tile_size_m {self.tile_size_m} must be positive metres in [0.001, 100]")
        if self.normal_convention not in NORMAL_CONVENTIONS:
            raise TextureLibraryError(f"invalid normal_convention {self.normal_convention!r}")
        if _HEX_RE.fullmatch(self.sample_hex) is None:
            raise TextureLibraryError(f"sample_hex must be #RRGGBB; got {self.sample_hex!r}")

    @property
    def max_resolution(self) -> int:
        return max(self.resolutions) if self.resolutions else 0

    @property
    def has_ambiguity(self) -> bool:
        return bool(self.ambiguous_files) or any(ch.ambiguous for ch in self.maps.values())

    def digest(self) -> str:
        payload = {
            "id": self.id,
            "version": self.version,
            "tile_size_m": list(self.tile_size_m),
            "normal_convention": self.normal_convention,
            "maps": {role: self.maps[role].sha256 for role in sorted(self.maps)},
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def resolve_path(self, role: str) -> Path:
        """Resolve and verify an existing channel file inside ``root_dir``."""
        if role not in self.maps:
            raise TextureLibraryError(f"texture set {self.id!r} has no {role!r} map")
        if not self.root_dir:
            raise TextureLibraryError(f"texture set {self.id!r} has no root_dir configured")
        root = Path(self.root_dir).resolve()
        candidate = _resolve_confined(root, self.maps[role].path)
        if not candidate.is_file():
            raise TextureLibraryError(
                f"texture set {self.id!r} map {role!r} is missing on disk: {self.maps[role].path}"
            )
        return candidate

    def verify_files(self) -> None:
        """Verify every declared map still exists inside ``root_dir`` and matches its SHA-256."""
        if not self.root_dir:
            raise TextureLibraryError(f"texture set {self.id!r} has no root_dir")
        root = Path(self.root_dir).resolve()
        for role, cmap in sorted(self.maps.items()):
            target = _resolve_confined(root, cmap.path)
            if not target.is_file():
                raise TextureLibraryError(
                    f"texture set {self.id!r} map {role!r} was deleted or moved: {cmap.path}"
                )
            actual_hash = _sha256_file(target)
            if actual_hash != cmap.sha256:
                raise TextureLibraryError(
                    f"texture set {self.id!r} map {role!r} digest changed on disk (refresh index)"
                )

    def to_dict(self, *, portable: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": self.version,
            "id": self.id,
            "category": self.category,
            "tags_en": list(self.tags_en),
            "tags_ru": list(self.tags_ru),
            "tone": self.tone,
            "sample_hex": self.sample_hex,
            "direction": self.direction,
            "tile_size_m": [self.tile_size_m[0], self.tile_size_m[1]],
            "resolutions": list(self.resolutions),
            "normal_convention": self.normal_convention,
            "license": self.license.to_dict(),
            "maps": {role: self.maps[role].to_dict() for role in sorted(self.maps)},
            "missing_maps": list(self.missing_maps),
            "ambiguous_files": list(self.ambiguous_files),
            "provenance_warnings": list(self.provenance_warnings),
            "digest": self.digest(),
        }
        if not portable and self.root_dir is not None:
            out["root_dir"] = self.root_dir
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, root_dir: str | None = None) -> TextureSet:
        tile = data["tile_size_m"]
        maps = {str(k): ChannelMap.from_dict(v) for k, v in data["maps"].items()}
        return cls(
            version=int(data.get("version", TEXTURE_SET_VERSION)),
            id=str(data["id"]),
            category=str(data["category"]),
            tags_en=tuple(str(t) for t in data.get("tags_en", ())),
            tags_ru=tuple(str(t) for t in data.get("tags_ru", ())),
            tone=str(data.get("tone", "neutral")),
            sample_hex=str(data.get("sample_hex", "#808080")),
            direction=str(data.get("direction", "isotropic")),
            tile_size_m=(float(tile[0]), float(tile[1])),
            resolutions=tuple(int(r) for r in data.get("resolutions", ())),
            normal_convention=str(data.get("normal_convention", "none")),
            license=LicenseInfo.from_dict(data["license"]),
            maps=maps,
            missing_maps=tuple(str(m) for m in data.get("missing_maps", ())),
            ambiguous_files=tuple(dict(item) for item in data.get("ambiguous_files", ())),
            provenance_warnings=tuple(str(w) for w in data.get("provenance_warnings", ())),
            root_dir=root_dir if root_dir is not None else data.get("root_dir"),
        )


@dataclass(frozen=True, slots=True)
class TextureSearchHit:
    """One non-zero ranked search match."""

    texture_set: TextureSet
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TextureSelection:
    """Safe model/user selection referencing a texture set strictly by vetted ID."""

    texture_set_id: str
    tint_color: str | None = None
    scale_multiplier: float = 1.0
    rotation_deg: float = 0.0
    normal_strength: float = 1.0
    roughness_offset: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.texture_set_id, str) or not self.texture_set_id:
            raise TextureLibraryError("texture_set_id must be a non-empty string")
        if _PATH_FORBIDDEN_RE.search(self.texture_set_id) or _SET_ID_RE.fullmatch(self.texture_set_id) is None:
            raise TextureLibraryError(
                f"texture_set_id {self.texture_set_id!r} must be a library ID, never a filesystem path"
            )
        if self.tint_color is not None:
            if not isinstance(self.tint_color, str) or _HEX_RE.fullmatch(self.tint_color) is None:
                raise TextureLibraryError("tint_color must be a #RRGGBB hex color")
            object.__setattr__(self, "tint_color", self.tint_color.lower())
        for name, val, lo, hi in (
            ("scale_multiplier", self.scale_multiplier, 0.1, 10.0),
            ("rotation_deg", self.rotation_deg, -360.0, 360.0),
            ("normal_strength", self.normal_strength, 0.0, 2.0),
            ("roughness_offset", self.roughness_offset, -0.5, 0.5),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not lo <= val <= hi
            ):
                raise TextureLibraryError(f"{name} must be between {lo:g} and {hi:g}")
            object.__setattr__(self, name, float(val))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "texture_set_id": self.texture_set_id,
            "scale_multiplier": self.scale_multiplier,
            "rotation_deg": self.rotation_deg,
            "normal_strength": self.normal_strength,
            "roughness_offset": self.roughness_offset,
        }
        if self.tint_color is not None:
            out["tint_color"] = self.tint_color
        return out


@dataclass(frozen=True, slots=True)
class InvalidationReport:
    """Selective invalidation triggered by texture source edits or deletions."""

    changed_sets: tuple[str, ...]
    deleted_sets: tuple[str, ...]
    invalidated_shaders: tuple[str, ...]
    untouched_shaders: tuple[str, ...]
    purged_cache_files: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed_sets": list(self.changed_sets),
            "deleted_sets": list(self.deleted_sets),
            "invalidated_shaders": list(self.invalidated_shaders),
            "untouched_shaders": list(self.untouched_shaders),
            "purged_cache_files": self.purged_cache_files,
        }


@dataclass(frozen=True, slots=True)
class PortableBundleManifest:
    """Self-contained offline texture bundle metadata with full provenance & license records."""

    version: int
    self_contained: bool
    sets: dict[str, TextureSet]
    materials: dict[str, dict[str, Any]]
    manifest_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "self_contained": self.self_contained,
            "sets": {sid: self.sets[sid].to_dict(portable=True) for sid in sorted(self.sets)},
            "materials": dict(sorted(self.materials.items())),
        }


# --------------------------------------------------------------------------- Path & image inspection


def _validate_relpath(relpath: str) -> None:
    if not isinstance(relpath, str) or not relpath or relpath.startswith(("/", "\\")):
        raise TextureLibraryError(f"path {relpath!r} must be a non-empty relative path")
    parts = Path(relpath).parts
    if any(part in ("..", "") or ":" in part for part in parts):
        raise TextureLibraryError(f"unsafe relative path {relpath!r}")


def _resolve_confined(root: Path, relpath: str) -> Path:
    _validate_relpath(relpath)
    root_resolved = root.resolve()
    target = (root_resolved / relpath).resolve()
    if not target.is_relative_to(root_resolved):
        raise TextureLibraryError(f"path {relpath!r} escapes texture root {root_resolved}")
    return target


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(65536):
            h.update(chunk)
    return h.hexdigest()


def inspect_image_file(path: Path, root: Path) -> dict[str, Any]:
    """Validate confinement, format, dimensions, channels, unpack budget and SHA-256 of one image."""
    root_resolved = root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise TextureLibraryError(f"image path {path} escapes texture root {root_resolved}")
    if not resolved.is_file():
        raise TextureLibraryError(f"image file does not exist: {path}")
    if resolved.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        raise TextureLibraryError(f"unsupported image suffix {resolved.suffix!r} for {path.name}")
    file_bytes = resolved.stat().st_size
    if file_bytes <= 0:
        raise TextureLibraryError(f"image file is empty: {path.name}")
    if file_bytes > MAX_FILE_BYTES:
        raise TextureLibraryError(f"image {path.name} ({file_bytes} B) exceeds {MAX_FILE_BYTES} B limit")

    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        try:
            with Image.open(resolved) as img:
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_IMAGE_FORMATS:
                    raise TextureLibraryError(f"unsupported image format {fmt!r} for {path.name}")
                w, h = img.size
                if w <= 0 or h <= 0 or w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE:
                    raise TextureLibraryError(
                        f"image {path.name} resolution {w}x{h} exceeds {MAX_IMAGE_SIDE}px ceiling"
                    )
                if w * h > MAX_IMAGE_PIXELS:
                    raise TextureLibraryError(
                        f"image {path.name} ({w * h} px) exceeds decompression limit ({MAX_IMAGE_PIXELS} px)"
                    )
                channels = _MODE_CHANNELS.get(img.mode)
                if channels is None:
                    raise TextureLibraryError(f"unsupported image mode {img.mode!r} for {path.name}")
                unpacked_bytes = w * h * max(channels, 4)
                if unpacked_bytes > MAX_UNPACKED_BYTES:
                    raise TextureLibraryError(
                        f"image {path.name} unpacks to {unpacked_bytes} B; limit is {MAX_UNPACKED_BYTES} B"
                    )
                # Verify stream integrity and sample a tiny thumbnail for tone / normal sanity checks.
                sample_rgb: tuple[float, float, float] | None = None
                thumb = img.copy()
                thumb.thumbnail((32, 32))
                rgb = thumb.convert("RGB")
                pixels = list(rgb.getdata())
                if pixels:
                    n = len(pixels)
                    sample_rgb = (
                        sum(p[0] for p in pixels) / n,
                        sum(p[1] for p in pixels) / n,
                        sum(p[2] for p in pixels) / n,
                    )
        except Image.DecompressionBombError as exc:
            raise TextureLibraryError(f"image {path.name} tripped decompression bomb limit: {exc}") from exc
        except OSError as exc:
            raise TextureLibraryError(f"corrupt or unreadable image {path.name}: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    return {
        "relpath": os.path.relpath(resolved, root_resolved).replace("\\", "/"),
        "resolution": (w, h),
        "format": fmt,
        "channels": channels,
        "file_bytes": file_bytes,
        "sha256": _sha256_file(resolved),
        "mean_rgb": sample_rgb,
    }


# --------------------------------------------------------------------------- Channel normalization


def normalize_channel_filename(filename: str) -> dict[str, Any]:
    """Normalize PBR filename tokens into canonical channel metadata without guessing ambiguous maps."""
    stem = Path(filename).stem
    # Split camelCase (ambientCG: NormalGL, AmbientOcclusion) and separators into lowercase tokens.
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stem)
    tokens = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", spaced) if t]
    joined = "_".join(tokens)

    # Check multi-token packed ORM / ARM / RMA / MRA maps first.
    if any(tok in ("orm", "arm") for tok in tokens) or "occlusion_roughness_metallic" in joined:
        return {
            "role": "orm",
            "colorspace": "Non-Color",
            "packed_channels": ("ao", "roughness", "metallic"),
            "normal_convention": None,
            "invert_to_roughness": False,
            "ambiguous": False,
            "ambiguity_reason": None,
        }
    if "rma" in tokens:
        return {
            "role": "orm",
            "colorspace": "Non-Color",
            "packed_channels": ("roughness", "metallic", "ao"),
            "normal_convention": None,
            "invert_to_roughness": False,
            "ambiguous": False,
            "ambiguity_reason": None,
        }
    if "mra" in tokens:
        return {
            "role": "orm",
            "colorspace": "Non-Color",
            "packed_channels": ("metallic", "roughness", "ao"),
            "normal_convention": None,
            "invert_to_roughness": False,
            "ambiguous": False,
            "ambiguity_reason": None,
        }

    # Normal maps: strictly distinguish OpenGL vs DirectX; mark bare normal as ambiguous!
    if (
        "nor_gl" in joined
        or "normal_gl" in joined
        or "nrm_gl" in joined
        or "normalgl" in joined
        or ("normal" in tokens and "gl" in tokens)
        or ("nor" in tokens and "gl" in tokens)
    ):
        return {
            "role": "normal",
            "colorspace": "Non-Color",
            "packed_channels": None,
            "normal_convention": "opengl",
            "invert_to_roughness": False,
            "ambiguous": False,
            "ambiguity_reason": None,
        }
    if (
        "nor_dx" in joined
        or "normal_dx" in joined
        or "nrm_dx" in joined
        or "normaldx" in joined
        or ("normal" in tokens and "dx" in tokens)
        or ("nor" in tokens and "dx" in tokens)
    ):
        return {
            "role": "normal",
            "colorspace": "Non-Color",
            "packed_channels": None,
            "normal_convention": "directx",
            "invert_to_roughness": False,
            "ambiguous": False,
            "ambiguity_reason": None,
        }
    if any(tok in ("nor", "normal", "norm", "nrm") for tok in tokens):
        return {
            "role": "normal",
            "colorspace": "Non-Color",
            "packed_channels": None,
            "normal_convention": "ambiguous",
            "invert_to_roughness": False,
            "ambiguous": True,
            "ambiguity_reason": "normal map filename does not specify OpenGL (gl) or DirectX (dx) convention",
        }

    # Match multi-token compound names first, then single tokens right-to-left
    # so channel suffixes win over leading material words (e.g. metal_ao_1k.png -> ao).
    if "ambient_occlusion" in joined:
        return {
            "role": "ao",
            "colorspace": "Non-Color",
            "packed_channels": None,
            "normal_convention": None,
            "invert_to_roughness": False,
            "ambiguous": False,
            "ambiguity_reason": None,
        }
    if "base_color" in joined:
        return {
            "role": "base_color",
            "colorspace": "sRGB",
            "packed_channels": None,
            "normal_convention": None,
            "invert_to_roughness": False,
            "ambiguous": False,
            "ambiguity_reason": None,
        }

    token_roles: dict[str, tuple[str, str, bool]] = {
        "rough": ("roughness", "Non-Color", False),
        "roughness": ("roughness", "Non-Color", False),
        "rgh": ("roughness", "Non-Color", False),
        "gloss": ("glossiness", "Non-Color", True),
        "glossiness": ("glossiness", "Non-Color", True),
        "gls": ("glossiness", "Non-Color", True),
        "metal": ("metallic", "Non-Color", False),
        "metallic": ("metallic", "Non-Color", False),
        "metalness": ("metallic", "Non-Color", False),
        "met": ("metallic", "Non-Color", False),
        "diff": ("base_color", "sRGB", False),
        "diffuse": ("base_color", "sRGB", False),
        "albedo": ("base_color", "sRGB", False),
        "col": ("base_color", "sRGB", False),
        "color": ("base_color", "sRGB", False),
        "basecolor": ("base_color", "sRGB", False),
        "ao": ("ao", "Non-Color", False),
        "occ": ("ao", "Non-Color", False),
        "occlusion": ("ao", "Non-Color", False),
        "disp": ("height", "Non-Color", False),
        "displacement": ("height", "Non-Color", False),
        "height": ("height", "Non-Color", False),
        "hgt": ("height", "Non-Color", False),
        "bump": ("height", "Non-Color", False),
        "alpha": ("opacity", "Non-Color", False),
        "opacity": ("opacity", "Non-Color", False),
        "mask": ("opacity", "Non-Color", False),
    }
    for tok in reversed(tokens):
        if tok in token_roles:
            role_name, cs, inv = token_roles[tok]
            return {
                "role": role_name,
                "colorspace": cs,
                "packed_channels": None,
                "normal_convention": None,
                "invert_to_roughness": inv,
                "ambiguous": False,
                "ambiguity_reason": None,
            }

    return {
        "role": "ambiguous",
        "colorspace": "Non-Color",
        "packed_channels": None,
        "normal_convention": None,
        "invert_to_roughness": False,
        "ambiguous": True,
        "ambiguity_reason": f"filename {filename!r} does not identify a known PBR channel role",
    }


def _infer_tone_and_hex(mean_rgb: tuple[float, float, float] | None) -> tuple[str, str]:
    if mean_rgb is None:
        return "neutral", "#808080"
    r, g, b = (max(0, min(255, round(c))) for c in mean_rgb)
    sample_hex = f"#{r:02x}{g:02x}{b:02x}"
    luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    spread = max(r, g, b) - min(r, g, b)
    if luma < 0.25:
        return "dark", sample_hex
    if luma > 0.82 and spread < 28:
        return "light", sample_hex
    if spread < 18:
        return "neutral", sample_hex
    if r >= g and r > b + 15:
        return "warm", sample_hex
    if b > r + 12:
        return "cool", sample_hex
    return "neutral", sample_hex


def _infer_category_and_tags(set_id: str, meta: Mapping[str, Any]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    tokens = set(_TOKEN_RE.findall(set_id.lower()))
    en_tags = {str(t).strip().lower() for t in meta.get("tags_en", ()) if str(t).strip()}
    ru_tags = {str(t).strip().lower() for t in meta.get("tags_ru", ()) if str(t).strip()}
    category = str(meta.get("category") or "").strip().lower()
    for key, (en_words, ru_words) in _BILINGUAL_TAGS.items():
        if key in tokens or key == category or key in en_tags:
            en_tags.update(en_words)
            ru_tags.update(ru_words)
            if not category:
                if key in ("oak", "walnut", "pine", "wood"):
                    category = "wood"
                elif key in ("steel", "brass", "metal"):
                    category = "metal"
                elif key in ("marble", "stone"):
                    category = "stone"
                elif key in ("linen", "fabric"):
                    category = "fabric"
                else:
                    category = key
    if not category:
        category = "generic"
    en_tags.add(category)
    return category, tuple(sorted(en_tags)), tuple(sorted(ru_tags))


# ---------------------------------------------------------- Local importers (custom / Poly Haven / ambientCG)


def import_texture_dir(
    source_dir: str | Path,
    *,
    set_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    provider: str = "local",
    strict_channels: bool = True,
) -> TextureSet:
    """Import and validate a local directory of PBR texture maps into a :class:`TextureSet`.

    Never downloads from the network. Detects missing channels, swapped/invalid
    channel counts (e.g., 1-channel normal or ORM), ambiguous filenames and
    unproven redistribution rights.
    """
    root = Path(source_dir).resolve()
    if not root.is_dir():
        raise TextureLibraryError(f"texture directory does not exist: {root}")

    meta: dict[str, Any] = {}
    sidecar_path = root / "texture_set.json"
    if sidecar_path.is_file():
        loaded = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise TextureLibraryError(f"sidecar {sidecar_path} must be a JSON object")
        meta.update(loaded)
    if metadata:
        meta.update(metadata)

    resolved_id = str(set_id or meta.get("id") or root.name).strip()
    if _SET_ID_RE.fullmatch(resolved_id) is None:
        raise TextureLibraryError(f"invalid texture set id {resolved_id!r}")

    # License provenance: Poly Haven and ambientCG official sets are CC0-1.0 when proven by metadata/provider.
    raw_lic = meta.get("license")
    if isinstance(raw_lic, LicenseInfo):
        lic = raw_lic
    elif isinstance(raw_lic, Mapping):
        lic = LicenseInfo.from_dict(raw_lic)
    elif provider in ("polyhaven", "ambientcg"):
        lic = LicenseInfo(
            spdx="CC0-1.0",
            author=str(meta.get("author") or provider),
            source=provider,
            proven=True,
            redistributable=True,
            source_url=meta.get("source_url"),
        )
    else:
        lic = LicenseInfo(
            spdx=str(meta.get("license_spdx") or "UNKNOWN"),
            author=str(meta.get("author") or "unknown"),
            source=provider,
            proven=False,
            redistributable=None,
        )

    channel_overrides: Mapping[str, Any] = meta.get("channel_overrides") or {}
    maps: dict[str, ChannelMap] = {}
    ambiguous_files: list[dict[str, str]] = []
    warnings: list[str] = []
    resolutions: set[int] = set()
    base_mean_rgb: tuple[float, float, float] | None = None

    image_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_SUFFIXES
    )
    if not image_files:
        raise TextureLibraryError(f"no supported texture images found in {root}")

    for img_path in image_files:
        info = inspect_image_file(img_path, root)
        rel = info["relpath"]
        override = channel_overrides.get(img_path.name) or channel_overrides.get(rel)
        norm: dict[str, Any]
        if isinstance(override, Mapping):
            norm = {
                "role": str(override["role"]),
                "colorspace": "sRGB" if override["role"] == "base_color" else "Non-Color",
                "packed_channels": tuple(override["packed_channels"]) if override.get("packed_channels") else None,
                "normal_convention": override.get("normal_convention"),
                "invert_to_roughness": bool(override.get("invert_to_roughness", override["role"] == "glossiness")),
                "ambiguous": False,
                "ambiguity_reason": None,
            }
        else:
            norm = normalize_channel_filename(img_path.name)

        role = str(norm["role"])
        if role == "ambiguous":
            ambiguous_files.append({"path": rel, "reason": str(norm["ambiguity_reason"])})
            continue

        # Channel sanity checks to catch swapped/misnamed maps!
        if role == "normal":
            if info["channels"] < 3:
                raise TextureLibraryError(
                    f"normal map {rel!r} has only {info['channels']} channel(s); expected RGB tangent normal"
                )
            mean_rgb = info["mean_rgb"]
            if strict_channels and mean_rgb is not None and mean_rgb[2] < 110.0:
                raise TextureLibraryError(
                    f"normal map {rel!r} has low blue channel mean ({mean_rgb[2]:.1f} < 110); "
                    "possible swapped albedo/roughness map"
                )
        elif role == "orm" and info["channels"] < 3:
            raise TextureLibraryError(f"packed ORM map {rel!r} needs 3+ channels, got {info['channels']}")

        if role == "base_color":
            base_mean_rgb = info["mean_rgb"]

        resolutions.add(max(info["resolution"]))
        cmap = ChannelMap(
            role=role,
            path=rel,
            resolution=info["resolution"],
            format=info["format"],
            channels=info["channels"],
            colorspace=norm["colorspace"],
            sha256=info["sha256"],
            file_bytes=info["file_bytes"],
            normal_convention=norm["normal_convention"],
            invert_to_roughness=bool(norm["invert_to_roughness"]),
            packed_channels=norm["packed_channels"],
            ambiguous=bool(norm["ambiguous"]),
            ambiguity_reason=norm["ambiguity_reason"],
        )
        # Prefer OpenGL over DirectX if both exist; prefer higher resolution for the same role.
        existing = maps.get(role)
        if existing is None or (
            role == "normal" and existing.normal_convention == "directx" and cmap.normal_convention == "opengl"
        ) or max(cmap.resolution) > max(existing.resolution):
            maps[role] = cmap

    if not maps:
        raise TextureLibraryError(
            f"texture directory {root} contained no unambiguously classified PBR channels "
            f"(ambiguous: {[a['path'] for a in ambiguous_files]})"
        )

    # Determine effective normal convention & missing core maps explicitly.
    if "normal" in maps:
        normal_conv = maps["normal"].normal_convention or "ambiguous"
        if normal_conv == "ambiguous":
            warnings.append("normal map convention (OpenGL vs DirectX) is ambiguous")
    else:
        normal_conv = "none"

    covered_roles = set(maps)
    if "glossiness" in covered_roles:
        covered_roles.add("roughness")
    if "orm" in maps and maps["orm"].packed_channels is not None:
        covered_roles.update(maps["orm"].packed_channels)
    missing_maps = tuple(ch for ch in CORE_PBR_CHANNELS if ch not in covered_roles)

    if not lic.proven:
        warnings.append("unproven redistribution rights: add license provenance before portable bundling")
    elif lic.redistributable is False:
        warnings.append(f"redistribution prohibited by license {lic.spdx}")
    if ambiguous_files:
        warnings.append(f"{len(ambiguous_files)} file(s) had ambiguous channel names and were not guessed")

    category, tags_en, tags_ru = _infer_category_and_tags(resolved_id, meta)
    inferred_tone, sample_hex = _infer_tone_and_hex(base_mean_rgb)
    tone = str(meta.get("tone") or inferred_tone).lower()
    default_dir = "horizontal" if category == "wood" else "woven" if category == "fabric" else "isotropic"
    direction = str(meta.get("direction") or default_dir).lower()
    raw_tile = meta.get("tile_size_m") or [1.0, 1.0]
    tile_size_m = (
        (float(raw_tile[0]), float(raw_tile[1]))
        if isinstance(raw_tile, Sequence)
        else (float(raw_tile), float(raw_tile))
    )

    return TextureSet(
        id=resolved_id,
        category=category,
        tags_en=tags_en,
        tags_ru=tags_ru,
        license=lic,
        tile_size_m=tile_size_m,
        resolutions=tuple(sorted(resolutions)),
        normal_convention=normal_conv,
        maps=maps,
        tone=tone,
        sample_hex=sample_hex,
        direction=direction,
        missing_maps=missing_maps,
        ambiguous_files=tuple(ambiguous_files),
        provenance_warnings=tuple(warnings),
        root_dir=str(root),
    )


def import_polyhaven_dir(
    source_dir: str | Path,
    *,
    set_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> TextureSet:
    """Import a locally downloaded Poly Haven texture directory (CC0-1.0 provenance)."""
    meta = dict(metadata or {})
    meta.setdefault("source_url", f"https://polyhaven.com/a/{set_id or Path(source_dir).name}")
    return import_texture_dir(source_dir, set_id=set_id, metadata=meta, provider="polyhaven")


def import_ambientcg_dir(
    source_dir: str | Path,
    *,
    set_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> TextureSet:
    """Import a locally downloaded ambientCG texture directory (CC0-1.0 provenance)."""
    meta = dict(metadata or {})
    meta.setdefault("source_url", f"https://ambientcg.com/view?id={set_id or Path(source_dir).name}")
    return import_texture_dir(source_dir, set_id=set_id, metadata=meta, provider="ambientcg")


# ---------------------------------------------------------- Explicit opt-in downloaders (never implicit!)


def _default_fetch(url: str) -> bytes:
    if not url.startswith("https://"):
        raise TextureLibraryError(f"refusing non-HTTPS texture download URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "ShapeForge-TextureLibrary/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise TextureLibraryError(f"remote asset {url} exceeds {MAX_FILE_BYTES} B limit")
    return data


def download_polyhaven_set(
    asset_id: str,
    target_dir: str | Path,
    *,
    resolution: str = "2k",
    explicit_download: bool = False,
    fetcher: Callable[[str], bytes] | None = None,
) -> TextureSet:
    """Explicitly download one Poly Haven texture set and import it locally."""
    if not explicit_download:
        raise TextureLibraryError("Poly Haven download must be invoked explicitly (explicit_download=True)")
    if _SET_ID_RE.fullmatch(asset_id) is None:
        raise TextureLibraryError(f"invalid Poly Haven asset_id {asset_id!r}")
    if resolution not in ("1k", "2k", "4k"):
        raise TextureLibraryError("resolution must be '1k', '2k' or '4k'")

    fetch = fetcher or _default_fetch
    files_meta = json.loads(fetch(f"https://api.polyhaven.com/files/{asset_id}").decode("utf-8"))
    dest = Path(target_dir).resolve() / asset_id
    dest.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for channel_key in ("Diffuse", "Rough", "nor_gl", "arm", "AO", "Displacement", "Metal"):
        entry = files_meta.get(channel_key)
        if not isinstance(entry, Mapping):
            continue
        res_entry = entry.get(resolution)
        if not isinstance(res_entry, Mapping):
            continue
        fmt_entry = res_entry.get("png") or res_entry.get("jpg")
        if not isinstance(fmt_entry, Mapping) or "url" not in fmt_entry:
            continue
        url = str(fmt_entry["url"])
        filename = Path(url.split("?")[0]).name
        _validate_relpath(filename)
        (dest / filename).write_bytes(fetch(url))
        downloaded += 1

    if downloaded == 0:
        raise TextureLibraryError(f"Poly Haven asset {asset_id!r} yielded no {resolution} maps")
    return import_polyhaven_dir(dest, set_id=asset_id)


def download_ambientcg_set(
    asset_id: str,
    target_dir: str | Path,
    *,
    resolution: str = "2K-PNG",
    explicit_download: bool = False,
    fetcher: Callable[[str], bytes] | None = None,
) -> TextureSet:
    """Explicitly download one ambientCG ZIP texture set and import it locally."""
    import io
    import zipfile

    if not explicit_download:
        raise TextureLibraryError("ambientCG download must be invoked explicitly (explicit_download=True)")
    if _SET_ID_RE.fullmatch(asset_id) is None:
        raise TextureLibraryError(f"invalid ambientCG asset_id {asset_id!r}")
    fetch = fetcher or _default_fetch
    url = f"https://ambientcg.com/get?file={asset_id}_{resolution}.zip"
    archive_bytes = fetch(url)
    dest = Path(target_dir).resolve() / asset_id
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        total_out = 0
        for member in zf.infolist():
            if member.is_dir():
                continue
            try:
                _validate_relpath(member.filename)
            except TextureLibraryError as exc:
                raise TextureLibraryError(f"unsafe archive member {member.filename!r}") from exc
            name = Path(member.filename).name
            if Path(name).suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
                continue
            total_out += member.file_size
            if total_out > MAX_UNPACKED_BYTES:
                raise TextureLibraryError("ambientCG archive exceeds unpacked byte budget")
            (dest / name).write_bytes(zf.read(member))
    return import_ambientcg_dir(dest, set_id=asset_id)


# --------------------------------------------------------------------------- Index & Search (non-zero matches only!)


class TextureIndex:
    """Local searchable index of verified PBR :class:`TextureSet` entries."""

    def __init__(self, sets: Mapping[str, TextureSet] | Sequence[TextureSet] | None = None) -> None:
        if sets is None:
            self._sets: dict[str, TextureSet] = {}
        elif isinstance(sets, Mapping):
            self._sets = dict(sets)
        else:
            self._sets = {item.id: item for item in sets}

    def __len__(self) -> int:
        return len(self._sets)

    def __contains__(self, set_id: object) -> bool:
        return set_id in self._sets

    def add(self, texture_set: TextureSet) -> None:
        self._sets[texture_set.id] = texture_set

    def all_sets(self) -> list[TextureSet]:
        return [self._sets[sid] for sid in sorted(self._sets)]

    def get(self, set_id: str, *, verify_files: bool = True) -> TextureSet:
        """Retrieve a set by ID, verifying files on disk so a deleted set never substitutes silently."""
        if set_id not in self._sets:
            raise TextureLibraryError(f"texture set {set_id!r} not found in index")
        entry = self._sets[set_id]
        if verify_files:
            entry.verify_files()
        return entry

    def scan_directory(self, root_dir: str | Path, *, provider: str = "local") -> list[TextureSet]:
        """Scan child directories of ``root_dir`` and index every valid texture set."""
        root = Path(root_dir).resolve()
        if not root.is_dir():
            raise TextureLibraryError(f"scan root does not exist: {root}")
        imported: list[TextureSet] = []
        has_root_images = any(
            p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_SUFFIXES for p in root.iterdir()
        )
        candidates = [root] if has_root_images else [child for child in sorted(root.iterdir()) if child.is_dir()]
        for child in candidates:
            if not any(p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_SUFFIXES for p in child.rglob("*")):
                continue
            tset = import_texture_dir(child, provider=provider)
            self.add(tset)
            imported.append(tset)
        return imported

    def search(
        self,
        query: str = "",
        *,
        category: str | None = None,
        tone: str | None = None,
        tile_scale_range_m: tuple[float, float] | None = None,
        direction: str | None = None,
        min_resolution: int | None = None,
        license_filter: str | None = None,
        require_redistributable: bool = False,
        exclude_ambiguous: bool = True,
        limit: int = 10,
    ) -> list[TextureSearchHit]:
        """Filter and rank ONLY non-zero matches; return ``[]`` instead of a random surface."""
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        has_filters = any(
            v is not None
            for v in (category, tone, tile_scale_range_m, direction, min_resolution, license_filter)
        ) or require_redistributable
        if not q_tokens and not has_filters:
            return []

        hits: list[TextureSearchHit] = []
        for tset in self.all_sets():
            if exclude_ambiguous and tset.has_ambiguity:
                continue
            if category is not None and tset.category != category.strip().lower():
                continue
            if tone is not None and tset.tone != tone.strip().lower():
                continue
            if direction is not None and tset.direction != direction.strip().lower():
                continue
            if min_resolution is not None and tset.max_resolution < min_resolution:
                continue
            if tile_scale_range_m is not None:
                lo_m, hi_m = tile_scale_range_m
                mean_tile = 0.5 * (tset.tile_size_m[0] + tset.tile_size_m[1])
                if not (lo_m <= mean_tile <= hi_m):
                    continue
            if require_redistributable and not tset.license.can_redistribute:
                continue
            if license_filter is not None:
                lf = license_filter.strip()
                if lf.lower() == "redistributable":
                    if not tset.license.can_redistribute:
                        continue
                elif tset.license.spdx.lower() != lf.lower():
                    continue

            if q_tokens:
                id_toks = set(_TOKEN_RE.findall(tset.id.lower()))
                en_toks = {t for tag in tset.tags_en for t in _TOKEN_RE.findall(tag.lower())}
                ru_toks = {t for tag in tset.tags_ru for t in _TOKEN_RE.findall(tag.lower())}
                cat_toks = set(_TOKEN_RE.findall(tset.category.lower()))
                tone_toks = set(_TOKEN_RE.findall(tset.tone.lower()))
                dir_toks = set(_TOKEN_RE.findall(tset.direction.lower()))
                score = 0.0
                matched: set[str] = set()
                for tok in q_tokens:
                    if tok in id_toks:
                        score += 4.0
                        matched.add(tok)
                    if tok in cat_toks:
                        score += 3.0
                        matched.add(tok)
                    if tok in en_toks or tok in ru_toks:
                        score += 2.5
                        matched.add(tok)
                    if tok in tone_toks or tok in dir_toks:
                        score += 1.5
                        matched.add(tok)
                if score <= 0.0:
                    continue
                hits.append(TextureSearchHit(tset, round(score, 4), tuple(sorted(matched))))
            else:
                hits.append(TextureSearchHit(tset, 1.0, ()))

        hits.sort(key=lambda h: (-h.score, -h.texture_set.max_resolution, h.texture_set.id))
        return hits[: max(0, limit)]

    def refresh(
        self,
        *,
        shader_dependencies: Mapping[str, Sequence[str]] | None = None,
        cache: TextureCache | None = None,
    ) -> InvalidationReport:
        """Re-check source files on disk, update changed sets and invalidate ONLY affected shaders/maps."""
        changed: list[str] = []
        deleted: list[str] = []
        purged = 0
        for sid in sorted(list(self._sets)):
            entry = self._sets[sid]
            if not entry.root_dir:
                continue
            root = Path(entry.root_dir)
            if not root.is_dir():
                deleted.append(sid)
                del self._sets[sid]
                if cache is not None:
                    purged += cache.invalidate_set(sid)
                continue
            # Check if any file changed or disappeared.
            needs_reimport = False
            for cmap in entry.maps.values():
                p = root / cmap.path
                if not p.is_file() or _sha256_file(p) != cmap.sha256:
                    needs_reimport = True
                    break
            if needs_reimport:
                try:
                    updated = import_texture_dir(
                        root,
                        set_id=entry.id,
                        metadata={
                            "license": entry.license,
                            "tile_size_m": list(entry.tile_size_m),
                            "category": entry.category,
                            "tags_en": list(entry.tags_en),
                            "tags_ru": list(entry.tags_ru),
                            "direction": entry.direction,
                        },
                        provider=entry.license.source,
                    )
                    self._sets[sid] = updated
                    changed.append(sid)
                except TextureLibraryError:
                    deleted.append(sid)
                    del self._sets[sid]
                if cache is not None:
                    purged += cache.invalidate_set(sid)

        affected_set_ids = set(changed) | set(deleted)
        invalidated_shaders: list[str] = []
        untouched_shaders: list[str] = []
        for shader_id, deps in sorted((shader_dependencies or {}).items()):
            if set(deps) & affected_set_ids:
                invalidated_shaders.append(shader_id)
            else:
                untouched_shaders.append(shader_id)

        return InvalidationReport(
            changed_sets=tuple(sorted(changed)),
            deleted_sets=tuple(sorted(deleted)),
            invalidated_shaders=tuple(invalidated_shaders),
            untouched_shaders=tuple(untouched_shaders),
            purged_cache_files=purged,
        )

    def save(self, path: str | Path) -> Path:
        payload = {
            "version": TEXTURE_INDEX_VERSION,
            "sets": {sid: self._sets[sid].to_dict(portable=False) for sid in sorted(self._sets)},
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> TextureIndex:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, Mapping) or data.get("version") != TEXTURE_INDEX_VERSION:
            raise TextureLibraryError("unsupported or malformed texture index")
        sets = {str(sid): TextureSet.from_dict(raw) for sid, raw in data.get("sets", {}).items()}
        return cls(sets)


# ---------------------------------------------------------- Safe LLM selection (IDs only, never paths!)


def build_llm_texture_shortlist(hits: Sequence[TextureSearchHit], *, limit: int = 5) -> list[dict[str, Any]]:
    """Expose a compact shortlist of IDs and visual samples to the LLM (zero local paths!)."""
    out: list[dict[str, Any]] = []
    for hit in hits[:limit]:
        tset = hit.texture_set
        out.append({
            "id": tset.id,
            "category": tset.category,
            "tags_en": list(tset.tags_en[:6]),
            "tags_ru": list(tset.tags_ru[:6]),
            "tone": tset.tone,
            "sample_hex": tset.sample_hex,
            "direction": tset.direction,
            "tile_size_m": list(tset.tile_size_m),
            "max_resolution": tset.max_resolution,
            "available_maps": sorted(tset.maps),
        })
    return out


def texture_selection_schema(allowed_ids: Sequence[str]) -> dict[str, Any]:
    """Strict JSON Schema restricting the LLM to vetted library IDs only."""
    if not allowed_ids:
        raise TextureLibraryError("allowed_ids must be non-empty to build a selection schema")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["texture_set_id"],
        "properties": {
            "texture_set_id": {"enum": list(allowed_ids)},
            "tint_color": {"anyOf": [{"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}, {"type": "null"}]},
            "scale_multiplier": {"type": "number", "minimum": 0.1, "maximum": 10.0},
            "rotation_deg": {"type": "number", "minimum": -360.0, "maximum": 360.0},
            "normal_strength": {"type": "number", "minimum": 0.0, "maximum": 2.0},
            "roughness_offset": {"type": "number", "minimum": -0.5, "maximum": 0.5},
        },
    }


def parse_texture_selection(
    payload: Mapping[str, Any],
    *,
    allowed_ids: Sequence[str] | set[str],
) -> TextureSelection:
    """Validate an LLM/user texture selection against the vetted ID shortlist (forbidding arbitrary paths)."""
    if not isinstance(payload, Mapping):
        raise TextureLibraryError("texture selection must be an object")
    allowed_fields = {
        "texture_set_id",
        "tint_color",
        "scale_multiplier",
        "rotation_deg",
        "normal_strength",
        "roughness_offset",
    }
    extra = set(payload) - allowed_fields
    if extra:
        raise TextureLibraryError(f"unexpected texture selection field(s): {', '.join(sorted(extra))}")
    sel = TextureSelection(
        texture_set_id=payload.get("texture_set_id", ""),  # type: ignore[arg-type]
        tint_color=payload.get("tint_color"),
        scale_multiplier=payload.get("scale_multiplier", 1.0),
        rotation_deg=payload.get("rotation_deg", 0.0),
        normal_strength=payload.get("normal_strength", 1.0),
        roughness_offset=payload.get("roughness_offset", 0.0),
    )
    if sel.texture_set_id not in set(allowed_ids):
        raise TextureLibraryError(
            f"texture_set_id {sel.texture_set_id!r} is not in the vetted candidate shortlist"
        )
    return sel


# --------------------------------------------------------------------------- Downscaled resolution cache


class TextureCache:
    """Disk cache for filtered downscaled maps derived strictly from hash-verified sources."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def get_or_build(self, texture_set: TextureSet, role: str, *, max_side: int) -> Path:
        """Return a verified original or cached downscaled image path for ``(texture_set, role, max_side)``."""
        if isinstance(max_side, bool) or not isinstance(max_side, int) or not 32 <= max_side <= MAX_IMAGE_SIDE:
            raise TextureLibraryError(f"max_side must be between 32 and {MAX_IMAGE_SIDE}")
        source_path = texture_set.resolve_path(role)
        cmap = texture_set.maps[role]
        # Verify source digest BEFORE reading or serving from cache!
        actual_hash = _sha256_file(source_path)
        if actual_hash != cmap.sha256:
            raise TextureLibraryError(
                f"source file for {texture_set.id}.{role} changed on disk; refresh index before caching"
            )
        w, h = cmap.resolution
        if max(w, h) <= max_side:
            return source_path

        out_dir = self.root / texture_set.id
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".png" if cmap.colorspace == "Non-Color" else ".jpg"
        cached_path = out_dir / f"{role}_{max_side}_{cmap.sha256[:12]}{ext}"
        if cached_path.is_file():
            return cached_path

        scale = max_side / max(w, h)
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        tmp_path = out_dir / f".tmp_{cached_path.name}"
        with Image.open(source_path) as img:
            resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            if ext == ".jpg" and resized.mode not in ("RGB", "L"):
                resized = resized.convert("RGB")
            resized.save(tmp_path)
        tmp_path.replace(cached_path)
        return cached_path

    def invalidate_set(self, set_id: str) -> int:
        """Remove cached downscales for one changed/deleted set without touching others."""
        set_dir = self.root / set_id
        if not set_dir.is_dir():
            return 0
        removed = sum(1 for p in set_dir.rglob("*") if p.is_file())
        shutil.rmtree(set_dir)
        return removed


# --------------------------------------------------------------------------- Portable bundle packaging


def package_portable_bundle(
    output_dir: str | Path,
    texture_sets: Sequence[TextureSet],
    *,
    target_resolution: int | None = None,
    materials: Mapping[str, dict[str, Any]] | None = None,
    cache: TextureCache | None = None,
) -> PortableBundleManifest:
    """Package permitted texture sets into a self-contained offline bundle with provenance & license.

    Refuses to publish BEFORE copying any files if any set lacks proven
    redistribution rights or has missing/altered source maps.
    """
    if not texture_sets:
        raise TextureLibraryError("package_portable_bundle requires at least one TextureSet")

    # 1. Pre-flight license, provenance and file-integrity gate BEFORE publishing.
    blocked: list[dict[str, str]] = []
    for tset in texture_sets:
        if not tset.license.proven:
            blocked.append({
                "id": tset.id,
                "license": tset.license.spdx,
                "reason": "redistribution rights are unproven (missing license provenance)",
            })
        elif tset.license.redistributable is not True:
            blocked.append({
                "id": tset.id,
                "license": tset.license.spdx,
                "reason": "redistribution is prohibited by license",
            })
        if tset.has_ambiguity:
            blocked.append({
                "id": tset.id,
                "license": tset.license.spdx,
                "reason": "texture set contains unresolved ambiguous channels",
            })
    if blocked:
        raise RedistributionBlockedError(blocked)

    for tset in texture_sets:
        tset.verify_files()

    # 2. Copy verified (or filtered downscaled) assets into clean portable directory layout.
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    packaged_sets: dict[str, TextureSet] = {}

    for tset in sorted(texture_sets, key=lambda item: item.id):
        set_out = out_root / "textures" / tset.id
        set_out.mkdir(parents=True, exist_ok=True)
        new_maps: dict[str, ChannelMap] = {}
        new_res: set[int] = set()
        for role, cmap in sorted(tset.maps.items()):
            src = (
                cache.get_or_build(tset, role, max_side=target_resolution)
                if (target_resolution is not None and cache is not None)
                else tset.resolve_path(role)
            )
            dst_name = f"{role}{src.suffix.lower()}"
            dst = set_out / dst_name
            if target_resolution is not None and cache is None and max(cmap.resolution) > target_resolution:
                scale = target_resolution / max(cmap.resolution)
                nw = max(1, round(cmap.resolution[0] * scale))
                nh = max(1, round(cmap.resolution[1] * scale))
                with Image.open(src) as img:
                    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
                    if dst.suffix == ".jpg" and resized.mode not in ("RGB", "L"):
                        resized = resized.convert("RGB")
                    resized.save(dst)
            else:
                shutil.copy2(src, dst)
            info = inspect_image_file(dst, out_root)
            new_res.add(max(info["resolution"]))
            new_maps[role] = replace(
                cmap,
                path=info["relpath"],
                resolution=info["resolution"],
                format=info["format"],
                channels=info["channels"],
                sha256=info["sha256"],
                file_bytes=info["file_bytes"],
            )
        packaged_sets[tset.id] = replace(
            tset,
            maps=new_maps,
            resolutions=tuple(sorted(new_res)),
            root_dir=str(out_root),
        )

    manifest_path = out_root / "texture_manifest.json"
    manifest = PortableBundleManifest(
        version=TEXTURE_BUNDLE_VERSION,
        self_contained=True,
        sets=packaged_sets,
        materials=dict(materials or {}),
        manifest_path=str(manifest_path),
    )
    manifest_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_portable_bundle(bundle_dir: str | Path) -> tuple[TextureIndex, dict[str, dict[str, Any]]]:
    """Load and hash-verify an offline portable texture bundle on any machine or relocated path."""
    root = Path(bundle_dir).resolve()
    manifest_path = root / "texture_manifest.json"
    if not manifest_path.is_file():
        raise TextureLibraryError(f"portable bundle missing texture_manifest.json in {root}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or data.get("version") != TEXTURE_BUNDLE_VERSION:
        raise TextureLibraryError("unsupported portable bundle manifest version")
    if data.get("self_contained") is not True:
        raise TextureLibraryError("bundle is not marked self_contained")

    index = TextureIndex()
    for sid, raw in data.get("sets", {}).items():
        tset = TextureSet.from_dict(raw, root_dir=str(root))
        tset.verify_files()
        index.add(tset)
    materials = {str(k): dict(v) for k, v in data.get("materials", {}).items()}
    return index, materials


def texture_image_id(set_id: str, role: str) -> str:
    """Return a canonical F22 ImageTexture ``image_id`` (1..64 chars starting with a letter)."""
    safe_set = re.sub(r"[^A-Za-z0-9_.-]", "_", set_id)
    safe_role = re.sub(r"[^A-Za-z0-9_.-]", "_", role)
    candidate = f"tex_{safe_set}:{safe_role}"
    if len(candidate) <= 64:
        return candidate
    digest = hashlib.sha256(f"{set_id}:{role}".encode()).hexdigest()[:10]
    keep = max(4, 64 - len(f"tex__{digest}:{safe_role}"))
    return f"tex_{safe_set[:keep]}_{digest}:{safe_role}"


def resolve_texture_paths(
    texture_set: TextureSet,
    *,
    cache: TextureCache | None = None,
    max_side: int | None = None,
) -> dict[str, str]:
    """Verify every map in ``texture_set`` and return ``{image_id: absolute_path}`` for Blender.

    Fails loudly if any map is missing or altered on disk; never silently
    substitutes another file or texture set.
    """
    texture_set.verify_files()
    resolved: dict[str, str] = {}
    for role in sorted(texture_set.maps):
        if cache is not None and max_side is not None:
            path = cache.get_or_build(texture_set, role, max_side=max_side)
        else:
            path = texture_set.resolve_path(role)
        resolved[texture_image_id(texture_set.id, role)] = str(path)
    return resolved

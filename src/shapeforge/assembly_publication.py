"""One private A4 staging directory; a directory rename is the only commit point."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
from uuid import uuid4

from PIL import Image

from .assembly_export import ASSEMBLY_BLEND_FILENAME, ASSEMBLY_GLB_FILENAME, ASSEMBLY_RENDER_FILENAME
from .assembly_glb import GlbError, inspect_glb
from .assembly_limits import MAX_SCENE_BYTES, check_artifact_size, check_render_budget
from .assembly_measurements import REPLAY_NAME, code_identity
from .assembly_scene_file import CONTAINER_SCENE_FILENAME, SceneContainerError, unpack_scene
from .tracing import redact_content
from .wire_json import decode_json_object

REPORT_NAME = "assembly_report.json"
MANIFEST_NAME = "assembly_manifest.json"
COMPAT_REPORT_NAME = "format_compatibility_report.json"
LICENSES_NAME = "licenses.json"
USER_REPORT_NAME = "user_report.html"
MANIFEST_SCHEMA_VERSION = 2
OUTPUT_NAMES = {
    "plan": "assembly_plan.json",
    "geometry": "assembly_geometry.json",
    "materials": "assembly_materials.json",
    "scene": "assembly_scene.json",
    "render": ASSEMBLY_RENDER_FILENAME,
    "blend": ASSEMBLY_BLEND_FILENAME,
    "glb": ASSEMBLY_GLB_FILENAME,
}
_SUBDIR_CATEGORIES = {
    "buffers": "buffers",
    "lod": "lod",
    "maps": "maps",
    "bakes": "maps",
    "textures": "maps",
    "renders": "renders",
    "review_bundle": "renders",
}
PublicationStatus = Literal["accepted", "rejected", "unverified", "failed"]
_GLB_HEADER = struct.Struct("<4sII")
_GLB_CHUNK = struct.Struct("<I4s")


def _check_glb(path: Path) -> None:
    with path.open("rb") as stream:
        header = stream.read(_GLB_HEADER.size)
        if len(header) != _GLB_HEADER.size:
            raise ValueError("GLB header is truncated")
        magic, version, size = _GLB_HEADER.unpack(header)
        if magic != b"glTF" or version != 2 or size != path.stat().st_size:
            raise ValueError("invalid GLB version or length")
        chunk = stream.read(_GLB_CHUNK.size)
        if len(chunk) != _GLB_CHUNK.size:
            raise ValueError("GLB JSON header is truncated")
        length, kind = _GLB_CHUNK.unpack(chunk)
        if kind != b"JSON" or length > min(MAX_SCENE_BYTES, size - stream.tell()) or length % 4:
            raise ValueError("invalid GLB JSON chunk")
        document = decode_json_object(stream.read(length), max_bytes=MAX_SCENE_BYTES)
        if not document.get("meshes") or not document.get("nodes"):
            raise ValueError("GLB contains no exported geometry")
        while stream.tell() < size:
            chunk = stream.read(_GLB_CHUNK.size)
            if len(chunk) != _GLB_CHUNK.size:
                raise ValueError("GLB chunk header is truncated")
            length, _ = _GLB_CHUNK.unpack(chunk)
            if length % 4 or length > size - stream.tell():
                raise ValueError("invalid GLB chunk length")
            stream.seek(length, os.SEEK_CUR)
    # F30 deep GLB container check: buffer ranges, accessors, indices, embedded images & zero external URIs.
    try:
        inspection = inspect_glb(path)
    except GlbError as exc:
        raise ValueError(str(exc)) from None
    if not inspection.buffer_audit.passed:
        raise ValueError("GLB buffer audit failed: " + "; ".join(inspection.buffer_audit.errors))
    if not inspection.self_contained:
        deps = [d.uri_or_name for d in inspection.external_dependencies if d.kind in ("buffer_uri", "image_uri")]
        raise ValueError(f"GLB has external dependency: {', '.join(deps)}")
    if inspection.attribute_errors:
        raise ValueError("GLB attribute check failed: " + "; ".join(inspection.attribute_errors))


def _check_exports(staging: Path, outputs: dict[str, Any]) -> None:
    for key, name in OUTPUT_NAMES.items():
        path = staging / name
        if key == "scene":
            # A scene that outgrew the readable JSON form is published as a container.
            candidate = Path(outputs.get(key) or "")
            if candidate.name == CONTAINER_SCENE_FILENAME:
                path = staging / CONTAINER_SCENE_FILENAME
            if outputs.get(key) != str(path):
                raise ValueError(f"missing current-attempt {key} output")
            check_artifact_size(path, path.name)
            _check_scene(path)
            continue
        if outputs.get(key) != str(path):
            raise ValueError(f"missing current-attempt {key} output")
        check_artifact_size(path, name)
    with (staging / ASSEMBLY_BLEND_FILENAME).open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or not header.startswith(b"BLENDER"):
            raise ValueError("invalid BLEND header")
    _check_glb(staging / ASSEMBLY_GLB_FILENAME)
    with Image.open(staging / ASSEMBLY_RENDER_FILENAME, formats=("PNG",)) as preview:
        check_render_budget(*preview.size, 1)
        preview.verify()


def _check_scene(path: Path) -> None:
    """A published scene must parse with its own reader before anyone relies on it."""
    from .assembly_export import parse_scene_document

    data = path.read_bytes()
    try:
        if data.startswith(b"SFSC"):
            document = unpack_scene(data, root=path.parent)
        else:
            document = decode_json_object(data, max_bytes=MAX_SCENE_BYTES)
        parse_scene_document(document, dense=data.startswith(b"SFSC"))
    except SceneContainerError as exc:
        raise ValueError(f"published scene is invalid: {exc}") from None


def _publication_status(report: dict[str, Any]) -> PublicationStatus:
    if report["status"] != "ok" or report["acceptance"]["status"] != "ok":
        return "failed"
    conformance = report["conformance"]["status"]
    brief = report.get("brief_validation", {})
    if conformance == "failed" or brief.get("status") == "failed":
        return "rejected"
    if brief.get("mandatory") and brief["status"] != "ok":
        return "unverified"
    if conformance != "ok" or report["export"]["status"] != "ok":
        return "unverified"
    # A technically perfect bundle with a rejected scene is not an accepted result:
    # the independent verdict is a gate, not a note. An unverified scene is likewise
    # not accepted, because an unrun check is not evidence of correctness. A run that
    # never asked for a scene verdict carries no claim to make, so it keeps the
    # technical outcome.
    scene_block = report.get("scene") or {}
    scene = scene_block.get("status")
    scene_diag = scene_block.get("diagnostic") or {}
    if scene == "rejected":
        return "rejected"
    if scene_block.get("requested") and (scene == "unverified" or scene_diag.get("status") == "unavailable"):
        return "unverified"
    combined = report.get("combined_review") or {}
    if combined.get("overall_status") == "fail":
        return "rejected"
    if combined.get("overall_status") == "unverified":
        return "unverified"
    # F28: never transfer an older accepted model's status onto an unresolved
    # or failed local-repair attempt.
    local_repair = report.get("local_repair") or {}
    lr_status = local_repair.get("status")
    unresolved_mand = local_repair.get("unresolved_mandatory") or ()
    if lr_status == "failed":
        return "failed"
    if lr_status == "rejected" or any(
        isinstance(item, dict) and item.get("status") == "fail" for item in unresolved_mand
    ):
        return "rejected"
    if lr_status == "unverified" or unresolved_mand:
        return "unverified"
    # F29: reject publication if attached LOD verification failed mandatory
    # geometry/contact/opening checks or substituted a collision proxy.
    lod_block = report.get("lod") or {}
    lod_status = lod_block.get("status")
    if lod_status == "failed":
        return "failed"
    if lod_status == "rejected":
        return "rejected"
    if lod_status == "unverified":
        return "unverified"
    # F30: block strict publication when any mandatory property was lost across formats,
    # or when deep GLB / round-trip verification failed.
    export_block = report.get("export") or {}
    for gate_block in (
        report.get("format_compatibility"),
        export_block.get("format_compatibility"),
        export_block.get("glb_verification"),
        export_block.get("round_trip"),
        report.get("round_trip"),
    ):
        if not isinstance(gate_block, dict):
            continue
        g_status = gate_block.get("status")
        if g_status == "failed":
            return "failed"
        if g_status == "rejected" or gate_block.get("mandatory_losses"):
            return "rejected"
        if g_status == "unverified":
            return "unverified"
    return "accepted"


def _rebase(value: Any, before: Path, after: Path) -> Any:
    if isinstance(value, dict):
        return {key: _rebase(item, before, after) for key, item in value.items()}
    if isinstance(value, list):
        return [_rebase(item, before, after) for item in value]
    if isinstance(value, str) and value.startswith(f"{before}{os.sep}"):
        return str(after / Path(value).relative_to(before))
    return value


def _fsync_dir(directory: Path) -> None:
    """Flush directory metadata so atomic renames survive power loss/interruption."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    # No pre-existing path can be attributed to this attempt.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, default=str, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _classify_artifact(rel_posix: str) -> str:
    parts = rel_posix.split("/")
    if len(parts) > 1 and parts[0] in _SUBDIR_CATEGORIES:
        return _SUBDIR_CATEGORIES[parts[0]]
    name = parts[-1]
    if name in ("assembly_scene.json", CONTAINER_SCENE_FILENAME):
        return "scene"
    if name.endswith(".bin"):
        return "buffers"
    if name == ASSEMBLY_BLEND_FILENAME:
        return "blend"
    if name == ASSEMBLY_GLB_FILENAME:
        return "glb"
    if name == "assembly_materials.json" or name.endswith(
        ("_basecolor.png", "_roughness.png", "_normal.png", "_orm.png", "_ao.png")
    ):
        return "maps"
    if name == ASSEMBLY_RENDER_FILENAME or name.startswith("layout_review_"):
        return "renders"
    if name == LICENSES_NAME:
        return "licenses"
    if name in (
        "assembly_plan.json", "assembly_geometry.json", REPLAY_NAME,
        REPORT_NAME, COMPAT_REPORT_NAME, USER_REPORT_NAME,
    ):
        return "reports"
    return "other"


def _collect_revision_files(staging: Path, status: PublicationStatus) -> list[tuple[str, Path]]:
    """Collect all valid revision files inside ``staging`` (top-level + known artifact subdirectories)."""
    allowed_top = {
        *OUTPUT_NAMES.values(),
        CONTAINER_SCENE_FILENAME,
        REPLAY_NAME,
        REPORT_NAME,
        COMPAT_REPORT_NAME,
        LICENSES_NAME,
        USER_REPORT_NAME,
    }
    found: list[tuple[str, Path]] = []
    for entry in sorted(staging.iterdir()):
        if entry.name == MANIFEST_NAME:
            continue
        if entry.is_symlink():
            if status == "accepted":
                raise ValueError(f"staging artifact {entry.name!r} must not be a symlink")
            continue
        if entry.is_dir():
            if entry.name not in _SUBDIR_CATEGORIES:
                continue
            for sub in sorted(entry.rglob("*")):
                if sub.is_dir():
                    continue
                if sub.is_symlink():
                    if status == "accepted":
                        raise ValueError(f"staging artifact {sub.relative_to(staging)} must not be a symlink")
                    continue
                if sub.is_file():
                    found.append((sub.relative_to(staging).as_posix(), sub))
            continue
        if not entry.is_file():
            continue
        if (
            entry.name in allowed_top
            or entry.name.startswith("layout_review_")
            or entry.name.endswith(".bin")
        ):
            found.append((entry.name, entry))
    found.sort(key=lambda item: item[0])
    return found


def _extract_licenses(staging: Path, report: dict[str, Any] | None) -> list[dict[str, Any]]:
    licenses: list[dict[str, Any]] = []
    seen: set[str] = set()
    if isinstance(report, dict):
        raw = report.get("licenses")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    key = json.dumps(item, sort_keys=True, default=str)
                    if key not in seen:
                        seen.add(key)
                        licenses.append(dict(item))
    lic_file = staging / LICENSES_NAME
    if lic_file.is_file() and not lic_file.is_symlink():
        try:
            loaded = json.loads(lic_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                items = loaded
            elif isinstance(loaded, dict):
                items = loaded.get("licenses", [])
            else:
                items = []
            for item in items:
                if isinstance(item, dict):
                    key = json.dumps(item, sort_keys=True, default=str)
                    if key not in seen:
                        seen.add(key)
                        licenses.append(dict(item))
        except (OSError, ValueError):
            pass
    return licenses


def _extract_revision_metrics(
    entries: list[dict[str, Any]], report: dict[str, Any] | None,
) -> dict[str, Any]:
    total_bytes = sum(int(item["bytes"]) for item in entries)
    by_path = {item["path"]: int(item["bytes"]) for item in entries}
    metrics: dict[str, Any] = {
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "blend_bytes": by_path.get(ASSEMBLY_BLEND_FILENAME),
        "glb_bytes": by_path.get(ASSEMBLY_GLB_FILENAME),
    }
    if isinstance(report, dict):
        export = report.get("export") or {}
        exported_glb = export.get("exported_glb") or {}
        if isinstance(exported_glb, dict):
            if "triangles" in exported_glb:
                metrics["triangles"] = exported_glb["triangles"]
            if "texels" in exported_glb:
                metrics["texels"] = exported_glb["texels"]
            if isinstance(exported_glb.get("parts"), dict):
                metrics["instance_count"] = len(exported_glb["parts"])
        if isinstance(report.get("metrics"), dict):
            for k in ("elapsed_s", "model_s", "model_calls", "cli_peak_rss_bytes"):
                if k in report["metrics"]:
                    metrics[k] = report["metrics"][k]
        if isinstance(report.get("lod"), dict):
            metrics["lod_status"] = report["lod"].get("status")
        if isinstance(report.get("quality"), dict):
            metrics["quality_profile"] = report["quality"].get("profile")
    return metrics


def _compute_revision_sha256(
    entries: list[dict[str, Any]],
    licenses: list[dict[str, Any]],
    status: PublicationStatus,
) -> str:
    payload = json.dumps(
        {
            "status": status,
            "files": [{"path": e["path"], "bytes": e["bytes"], "sha256": e["sha256"]} for e in entries],
            "licenses": licenses,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _manifest(
    staging: Path,
    status: PublicationStatus,
    attempt_id: str,
    *,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    categories: dict[str, list[str]] = {
        "scene": [],
        "buffers": [],
        "blend": [],
        "glb": [],
        "lod": [],
        "maps": [],
        "renders": [],
        "reports": [],
        "licenses": [],
    }
    for rel_path, full_path in _collect_revision_files(staging, status):
        check_artifact_size(full_path, rel_path)
        with full_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        cat = _classify_artifact(rel_path)
        size = full_path.stat().st_size
        entries.append({"path": rel_path, "category": cat, "bytes": size, "sha256": digest})
        categories.setdefault(cat, []).append(rel_path)

    licenses = _extract_licenses(staging, report)
    metrics = _extract_revision_metrics(entries, report)
    executors: dict[str, Any] = {
        **code_identity(),
        "blender_version": (report.get("export") or {}).get("blender_version") if isinstance(report, dict) else None,
    }
    revision_sha256 = _compute_revision_sha256(entries, licenses, status)
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "attempt_id": attempt_id,
        "status": status,
        "revision_sha256": revision_sha256,
        "files": entries,
        "categories": categories,
        "licenses": licenses,
        "metrics": metrics,
        "executors": executors,
    }


@dataclass(frozen=True, slots=True)
class ManifestVerificationResult:
    valid: bool
    attempt_dir: str
    attempt_id: str | None
    status: str | None
    revision_sha256: str | None
    checked_files: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "attempt_dir": self.attempt_dir,
            "attempt_id": self.attempt_id,
            "status": self.status,
            "revision_sha256": self.revision_sha256,
            "checked_files": self.checked_files,
            "errors": list(self.errors),
        }


def verify_published_attempt(attempt_dir: Path) -> ManifestVerificationResult:
    """Verify every file hash, size, and revision digest of a published attempt directory."""
    root = Path(attempt_dir).resolve()
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return ManifestVerificationResult(
            valid=False,
            attempt_dir=str(root),
            attempt_id=None,
            status=None,
            revision_sha256=None,
            checked_files=0,
            errors=(f"missing or invalid {MANIFEST_NAME}",),
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return ManifestVerificationResult(
            valid=False,
            attempt_dir=str(root),
            attempt_id=None,
            status=None,
            revision_sha256=None,
            checked_files=0,
            errors=(f"unreadable {MANIFEST_NAME}: {exc}",),
        )
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        return ManifestVerificationResult(
            valid=False,
            attempt_dir=str(root),
            attempt_id=None,
            status=None,
            revision_sha256=None,
            checked_files=0,
            errors=("manifest is malformed",),
        )

    errors: list[str] = []
    checked = 0
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            errors.append("manifest contains malformed file entry")
            continue
        rel = entry["path"]
        target = root / rel
        if target.is_symlink():
            errors.append(f"{rel}: must not be a symlink")
            continue
        try:
            resolved = target.resolve(strict=True)
        except OSError:
            errors.append(f"{rel}: missing file")
            continue
        if not resolved.is_relative_to(root) or not resolved.is_file():
            errors.append(f"{rel}: escapes attempt directory or is not a regular file")
            continue
        actual_size = resolved.stat().st_size
        if actual_size != entry.get("bytes"):
            errors.append(f"{rel}: size mismatch (expected {entry.get('bytes')}, got {actual_size})")
        with resolved.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != entry.get("sha256"):
            errors.append(f"{rel}: sha256 mismatch (corrupted or modified asset)")
        checked += 1

    recorded_rev = manifest.get("revision_sha256")
    if recorded_rev is not None:
        expected_rev = _compute_revision_sha256(
            manifest["files"],
            manifest.get("licenses") or [],
            manifest.get("status", "failed"),
        )
        if recorded_rev != expected_rev:
            errors.append("revision_sha256 mismatch: manifest table was tampered with")

    return ManifestVerificationResult(
        valid=not errors,
        attempt_dir=str(root),
        attempt_id=manifest.get("attempt_id"),
        status=manifest.get("status"),
        revision_sha256=recorded_rev,
        checked_files=checked,
        errors=tuple(errors),
    )


def list_published_attempts(root: Path) -> dict[str, list[Path]]:
    """List published attempt directories cleanly separated into ``accepted`` vs ``diagnostics``."""
    base = Path(root).resolve()
    result: dict[str, list[Path]] = {"accepted": [], "diagnostics": []}
    for bucket in ("accepted", "diagnostics"):
        bdir = base / bucket
        if bdir.is_dir() and not bdir.is_symlink():
            dirs = [
                p for p in bdir.iterdir()
                if p.is_dir() and not p.is_symlink() and (p / MANIFEST_NAME).is_file()
            ]
            dirs.sort(key=lambda p: (p.stat().st_mtime_ns, p.name))
            result[bucket] = dirs
    return result


@dataclass(frozen=True, slots=True)
class AssemblyAttempt:
    root: Path
    staging: Path
    attempt_id: str

    def publish(
        self, report: dict[str, Any], *, strict: bool, secrets: tuple[str, ...],
    ) -> tuple[dict[str, Any], Path]:
        if report["export"]["status"] == "ok":
            try:
                _check_exports(self.staging, report["outputs"])
            except (OSError, ValueError, SyntaxError, struct.error) as exc:
                error = f"Invalid export bundle: {exc}"
                report.update(status="failed", failed_step="Assembly export validation", error=error)
                report["export"].update(status="failed", error=error)
        status = _publication_status(report)
        # A strict CLI exit is not a technical failure, and a zero-roll layout is not the final render.
        technical = "ok" if report["export"]["status"] == "ok" else "unverified"
        report["verdicts"] = {
            "technical": "failed" if status == "failed" else technical,
            "independent": (report["conformance"]["status"]
                            if report["conformance"].get("source") == "file" else "unverified"),
            # A scene verdict exists only when the two independent passes ran; the
            # absence of one is "unverified", never a silent approval.
            "visual": (report.get("scene") or {}).get("status", "unverified"),
        }
        if (diag := (report.get("scene") or {}).get("diagnostic")) is not None:
            report["verdicts"]["visual_diagnostic"] = diag
        if strict and status != "accepted" and report["status"] == "ok":
            detail_parts = [
                f"{key}={report[key]['status']}"
                for key in ("export", "acceptance", "conformance", "brief_validation", "format_compatibility")
                if key in report and isinstance(report[key], dict) and report[key].get("status") != "ok"
            ]
            compat = (report.get("export") or {}).get("format_compatibility")
            if isinstance(compat, dict) and compat.get("status") != "ok":
                detail_parts.append(f"format_compatibility={compat.get('status')}")
            detail = ", ".join(dict.fromkeys(detail_parts)) or f"publication={status}"
            report.update(status="failed", failed_step="Assembly acceptance", error=detail)
        bucket = self.root / ("accepted" if status == "accepted" else "diagnostics")
        bucket.mkdir(mode=0o700, exist_ok=True)
        if bucket.is_symlink():
            raise ValueError("assembly publication directory must not be a symlink")
        destination = bucket / self.attempt_id
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        report = _rebase(report, self.staging, destination)
        report["publication"] = {
            "attempt_id": self.attempt_id,
            "status": status,
            "manifest": str(destination / MANIFEST_NAME),
        }
        report = redact_content(report, secrets=secrets)
        _write_json(self.staging / REPORT_NAME, report)
        manifest_data = _manifest(self.staging, status, self.attempt_id, report=report)
        _write_json(self.staging / MANIFEST_NAME, manifest_data)
        _fsync_dir(self.staging)
        # Single atomic commit point: directory rename only after every check and fsync succeeded.
        self.staging.rename(destination)
        _fsync_dir(bucket)
        return report, destination / REPORT_NAME


@contextmanager
def stage_assembly_attempt(root: Path) -> Iterator[AssemblyAttempt]:
    root = root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempt_id = uuid4().hex
    with TemporaryDirectory(dir=root, prefix=f".attempt-{attempt_id}-") as temporary:
        yield AssemblyAttempt(root, Path(temporary), attempt_id)

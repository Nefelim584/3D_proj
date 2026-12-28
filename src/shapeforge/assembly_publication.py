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
from .assembly_limits import MAX_SCENE_BYTES, check_artifact_size, check_render_budget
from .assembly_measurements import REPLAY_NAME
from .assembly_scene_file import CONTAINER_SCENE_FILENAME, SceneContainerError, unpack_scene
from .tracing import redact_content
from .wire_json import decode_json_object

REPORT_NAME = "assembly_report.json"
MANIFEST_NAME = "assembly_manifest.json"
OUTPUT_NAMES = {
    "plan": "assembly_plan.json",
    "geometry": "assembly_geometry.json",
    "materials": "assembly_materials.json",
    "scene": "assembly_scene.json",
    "render": ASSEMBLY_RENDER_FILENAME,
    "blend": ASSEMBLY_BLEND_FILENAME,
    "glb": ASSEMBLY_GLB_FILENAME,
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
    return "accepted"


def _rebase(value: Any, before: Path, after: Path) -> Any:
    if isinstance(value, dict):
        return {key: _rebase(item, before, after) for key, item in value.items()}
    if isinstance(value, list):
        return [_rebase(item, before, after) for item in value]
    if isinstance(value, str) and value.startswith(f"{before}{os.sep}"):
        return str(after / Path(value).relative_to(before))
    return value


def _write_json(path: Path, data: dict[str, Any]) -> None:
    # No pre-existing path can be attributed to this attempt.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, default=str, allow_nan=False)
        stream.write("\n")


def _manifest(staging: Path, status: PublicationStatus, attempt_id: str) -> dict[str, Any]:
    entries = []
    for path in sorted(staging.iterdir()):
        if path.name not in (*OUTPUT_NAMES.values(), REPLAY_NAME, REPORT_NAME) and not path.name.startswith(
            "layout_review_",
        ):
            continue
        if status != "accepted" and (path.is_symlink() or not path.is_file()):
            continue
        check_artifact_size(path, path.name)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entries.append({"path": path.name, "bytes": path.stat().st_size, "sha256": digest})
    return {"schema_version": 1, "attempt_id": attempt_id, "status": status, "files": entries}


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
            detail = ", ".join(
                f"{key}={report[key]['status']}"
                for key in ("export", "acceptance", "conformance", "brief_validation")
                if key in report and report[key]["status"] != "ok"
            )
            report.update(status="failed", failed_step="Assembly acceptance", error=detail)
        bucket = self.root / ("accepted" if status == "accepted" else "diagnostics")
        bucket.mkdir(mode=0o700, exist_ok=True)
        if bucket.is_symlink():
            raise ValueError("assembly publication directory must not be a symlink")
        destination = bucket / self.attempt_id
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        report = _rebase(report, self.staging, destination)
        report["publication"] = {"attempt_id": self.attempt_id, "status": status,
                                 "manifest": str(destination / MANIFEST_NAME)}
        report = redact_content(report, secrets=secrets)
        _write_json(self.staging / REPORT_NAME, report)
        _write_json(self.staging / MANIFEST_NAME, _manifest(self.staging, status, self.attempt_id))
        self.staging.rename(destination)
        return report, destination / REPORT_NAME


@contextmanager
def stage_assembly_attempt(root: Path) -> Iterator[AssemblyAttempt]:
    root = root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempt_id = uuid4().hex
    with TemporaryDirectory(dir=root, prefix=f".attempt-{attempt_id}-") as temporary:
        yield AssemblyAttempt(root, Path(temporary), attempt_id)

"""Pure-Python structural validator for binary glTF 2.0 (.glb) asset files."""

import json
import struct
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

GLB_MAGIC = 0x46546C67  # 'glTF' in ASCII (little-endian uint32)
GLB_CHUNK_JSON = 0x4E4F534A  # 'JSON' in ASCII
GLB_CHUNK_BIN = 0x004E4942   # 'BIN\0' in ASCII


class GLBValidationResult(BaseModel):
    """Result of structural binary verification of a .glb file."""

    valid: bool
    file_size_bytes: int = 0
    version: int = 0
    node_count: int = 0
    mesh_count: int = 0
    material_count: int = 0
    generator: Optional[str] = None
    error_message: Optional[str] = None
    json_meta: dict = Field(default_factory=dict)


class GLBVerifier:
    """Verifies binary structure, headers, chunks, and metadata of GLB assets."""

    @classmethod
    def verify(cls, file_path: Path) -> GLBValidationResult:
        """Inspects and validates a binary GLB file."""
        if not file_path.is_file():
            return GLBValidationResult(
                valid=False,
                error_message=f"File does not exist or is not a file: {file_path}",
            )

        file_size = file_path.stat().st_size
        if file_size < 12:
            return GLBValidationResult(
                valid=False,
                file_size_bytes=file_size,
                error_message=f"File is too small to be a valid GLB container ({file_size} bytes, min 12).",
            )

        try:
            with open(file_path, "rb") as f:
                header_bytes = f.read(12)
                magic, version, total_length = struct.unpack("<III", header_bytes)

                if magic != GLB_MAGIC:
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        error_message=f"Invalid GLB magic header: {hex(magic)}, expected {hex(GLB_MAGIC)} ('glTF').",
                    )

                if version != 2:
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        version=version,
                        error_message=f"Unsupported GLB version: {version}. Expected version 2.",
                    )

                if total_length != file_size:
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        version=version,
                        error_message=f"GLB header reports length {total_length} bytes, but file is {file_size} bytes.",
                    )

                # Chunk 0: Structured JSON metadata
                chunk0_header = f.read(8)
                if len(chunk0_header) < 8:
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        version=version,
                        error_message="Truncated GLB: cannot read chunk 0 header.",
                    )

                chunk0_len, chunk0_type = struct.unpack("<II", chunk0_header)
                if chunk0_type != GLB_CHUNK_JSON:
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        version=version,
                        error_message=f"First chunk must be JSON ({hex(GLB_CHUNK_JSON)}), got {hex(chunk0_type)}.",
                    )

                json_bytes = f.read(chunk0_len)
                if len(json_bytes) < chunk0_len:
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        version=version,
                        error_message=f"Truncated JSON chunk: expected {chunk0_len} bytes, got {len(json_bytes)}.",
                    )

                # Parse JSON payload
                try:
                    payload = json.loads(json_bytes.decode("utf-8"))
                except Exception as exc:
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        version=version,
                        error_message=f"Corrupt JSON payload in GLB chunk 0: {str(exc)}",
                    )

                # Validate glTF asset schema
                asset_info = payload.get("asset", {})
                if asset_info.get("version") != "2.0":
                    return GLBValidationResult(
                        valid=False,
                        file_size_bytes=file_size,
                        version=version,
                        error_message=f"glTF asset version is not '2.0': {asset_info.get('version')}",
                    )

                node_count = len(payload.get("nodes", []))
                mesh_count = len(payload.get("meshes", []))
                material_count = len(payload.get("materials", []))
                generator = asset_info.get("generator")

                return GLBValidationResult(
                    valid=True,
                    file_size_bytes=file_size,
                    version=version,
                    node_count=node_count,
                    mesh_count=mesh_count,
                    material_count=material_count,
                    generator=generator,
                    json_meta=payload,
                )

        except Exception as exc:
            return GLBValidationResult(
                valid=False,
                file_size_bytes=file_size,
                error_message=f"Unexpected error validating GLB: {str(exc)}",
            )

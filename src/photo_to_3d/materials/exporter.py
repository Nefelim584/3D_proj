"""Scene packaging and glTF/GLB asset exporter."""

from enum import Enum
from pathlib import Path
from typing import Optional

from photo_to_3d.materials.verifier import GLBValidationResult, GLBVerifier

try:
    import bpy

    BPY_AVAILABLE = True
except ImportError:
    BPY_AVAILABLE = False


class ExportFormat(str, Enum):
    """Supported 3D asset packaging formats."""
    GLB = "glb"    # Single binary container (default)
    GLTF = "gltf"  # Separate JSON + .bin + textures


class SceneExporter:
    """Manages scene optimization and glTF/GLB packaging inside Blender."""

    @classmethod
    def export(
        cls,
        output_path: Path,
        format_type: ExportFormat = ExportFormat.GLB,
        apply_modifiers: bool = True,
        export_materials: bool = True,
    ) -> Path:
        """Exports the active Blender scene to a .glb or .gltf asset file.

        Args:
            output_path: Destination path for the output file.
            format_type: ExportFormat.GLB (binary, default) or ExportFormat.GLTF (separate).
            apply_modifiers: Whether to bake modifiers (bevels, booleans) into geometry.
            export_materials: Whether to export Principled BSDF PBR material definitions.

        Returns:
            Path: Verified path of the written file.
        """
        if not BPY_AVAILABLE:
            raise RuntimeError("Blender (bpy) is required to execute SceneExporter.export.")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Select all non-studio objects
        for obj in bpy.context.scene.objects:
            if obj.name.startswith("_studio_"):
                obj.select_set(False)
            else:
                obj.select_set(True)

        gltf_format = "GLB" if format_type == ExportFormat.GLB else "GLTF_SEPARATE"

        bpy.ops.export_scene.gltf(
            filepath=str(output_path),
            export_format=gltf_format,
            use_selection=True,
            export_apply=apply_modifiers,
            export_materials="EXPORT" if export_materials else "NONE",
            export_yup=True,
        )

        if not output_path.is_file():
            raise RuntimeError(f"Export completed but output file not found at {output_path}")

        return output_path

    @classmethod
    def verify_exported_glb(cls, file_path: Path) -> GLBValidationResult:
        """Runs binary inspection on an exported .glb container."""
        return GLBVerifier.verify(file_path)

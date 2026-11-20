"""Runtime helper functions executed inside the Blender Python environment."""

import argparse
import sys
from pathlib import Path
from typing import Optional

from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult


def parse_job_cli_args() -> tuple[Path, Path]:
    """Parses custom CLI arguments passed after the '--' separator to Blender.

    Returns:
        tuple[Path, Path]: (input_json_path, result_json_path)
    """
    raw_args = sys.argv
    if "--" in raw_args:
        cli_args = raw_args[raw_args.index("--") + 1 :]
    else:
        cli_args = []

    parser = argparse.ArgumentParser(description="Photo-to-3D Blender Runner Helper")
    parser.add_argument("--input-json", required=True, type=Path, help="Path to input job JSON")
    parser.add_argument("--result-json", required=True, type=Path, help="Path to output result JSON")

    parsed, _ = parser.parse_known_args(cli_args)
    return parsed.input_json, parsed.result_json


def load_job_input() -> BlenderJobInput:
    """Loads the active BlenderJobInput from the CLI arguments."""
    input_path, _ = parse_job_cli_args()
    return BlenderJobInput.load_from_json(input_path)


def write_job_result(
    success: bool,
    model_path: Optional[Path] = None,
    blend_path: Optional[Path] = None,
    renders: Optional[list[Path]] = None,
    error_message: Optional[str] = None,
) -> Path:
    """Serializes execution result to the path specified in --result-json."""
    _, result_path = parse_job_cli_args()
    result = BlenderJobResult(
        success=success,
        exit_code=0 if success else 1,
        model_path=model_path,
        blend_path=blend_path,
        renders=renders or [],
        error_message=error_message,
    )
    return result.save_to_json(result_path)

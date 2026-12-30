"""Assembly limits shared with Blender's bundled Python (stdlib only)."""

import stat
from pathlib import Path

ASSEMBLY_RENDER_ENGINES = frozenset({"CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"})
MAX_ASSEMBLY_TRIANGLES = 8192  # Includes every placed instance.
MAX_RENDER_SIDE = 4096
MAX_RENDER_PIXELS = 8_388_608
MAX_RENDER_SAMPLES = 512
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
MAX_SCENE_BYTES = 4 * 1024 * 1024
MAX_PROMPT_BYTES = 16 * 1024

MAX_PART_LENGTH_M = 1000
MAX_ASSEMBLY_COORDINATE_M = 100_000


def check_prompt_budget(prompt: str) -> None:
    try:
        if len(prompt) <= MAX_PROMPT_BYTES and len(prompt.encode("utf-8")) <= MAX_PROMPT_BYTES:
            return
    except UnicodeEncodeError:
        raise ValueError("assembly prompt must be UTF-8") from None
    raise ValueError(f"assembly prompt exceeds {MAX_PROMPT_BYTES} bytes")


def check_render_budget(width: object, height: object, samples: object) -> None:
    if type(width) is not int or type(height) is not int or not (
        1 <= width <= MAX_RENDER_SIDE and 1 <= height <= MAX_RENDER_SIDE
    ):
        raise ValueError(f"render resolution must have integer sides between 1 and {MAX_RENDER_SIDE}")
    if width * height > MAX_RENDER_PIXELS:
        raise ValueError(f"render resolution exceeds {MAX_RENDER_PIXELS} pixels")
    if type(samples) is not int or not 1 <= samples <= MAX_RENDER_SAMPLES:
        raise ValueError(f"render.samples must be an integer between 1 and {MAX_RENDER_SAMPLES}")


def check_lighting_budget(rig: object, params: object) -> None:
    if rig == "THREE_POINT":
        if not isinstance(params, dict) or set(params) - {"key_energy", "fill_energy", "rim_energy"}:
            raise ValueError("assembly lighting accepts only key_energy, fill_energy and rim_energy")
        if any(type(value) not in (int, float) or not 0 <= value <= 1_000_000 for value in params.values()):
            raise ValueError("assembly light energy must be a finite number between 0 and 1000000")
        return
    if rig == "GRAZING":
        allowed = {"surface_point", "surface_normal", "elevation_deg", "azimuth_deg", "key_energy", "fill_energy"}
        if not isinstance(params, dict) or set(params) - allowed:
            raise ValueError(f"GRAZING lighting accepts only {', '.join(sorted(allowed))}")
        for key in ("key_energy", "fill_energy"):
            if key in params:
                val = params[key]
                if type(val) not in (int, float) or not 0 <= val <= 1_000_000:
                    raise ValueError("assembly light energy must be a finite number between 0 and 1000000")
        if "elevation_deg" in params:
            el = params["elevation_deg"]
            if type(el) not in (int, float) or not 1.0 <= el <= 60.0:
                raise ValueError("GRAZING elevation_deg must be between 1 and 60")
        if "azimuth_deg" in params:
            az = params["azimuth_deg"]
            if type(az) not in (int, float) or not -360.0 <= az <= 360.0:
                raise ValueError("GRAZING azimuth_deg must be between -360 and 360")
        for key in ("surface_point", "surface_normal"):
            if key in params:
                vec = params[key]
                if not isinstance(vec, list) or len(vec) != 3 or any(type(v) not in (int, float) for v in vec):
                    raise ValueError(f"GRAZING {key} must be a 3-number list")
        return
    raise ValueError("assembly lighting requires THREE_POINT (or GRAZING), without external assets")


def check_artifact_size(path: Path, label: str) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise ValueError(f"Blender did not write the {label} file") from None
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise ValueError(f"Blender did not write a regular {label} file")
    if info.st_size > MAX_ARTIFACT_BYTES:
        raise ValueError(f"{label} exceeds {MAX_ARTIFACT_BYTES} bytes")

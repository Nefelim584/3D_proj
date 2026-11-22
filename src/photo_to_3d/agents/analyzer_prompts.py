"""Vision geometry analyzer prompts and granularity specifications."""

from enum import Enum

from photo_to_3d.models.families import family_schema, supported_families


class DecompositionGranularity(str, Enum):
    """Level of structural detail extracted during VLM decomposition."""
    MACRO = "macro"        # 4-10 major constructive solids (default)
    DETAILED = "detailed"  # Includes secondary trim, bevels, handles, slats


def build_analyzer_prompt(
    granularity: DecompositionGranularity = DecompositionGranularity.MACRO,
    user_hint: str = "",
) -> str:
    """Constructs a strict spatial decomposition prompt for Vision AI models."""
    granularity_instruction = (
        "- Focus on 4 to 10 major constructive solids (e.g., tabletop, 4 legs, backrest, seat).\n"
        "- Do NOT decompose tiny sub-millimeter screws, seams, or micro-brackets."
        if granularity == DecompositionGranularity.MACRO
        else "- Decompose major bodies AND secondary visible trim, handles, slats, and crossbars."
    )

    user_hint_clause = f"\nUSER CONTEXT / OBJECT DESCRIPTION: '{user_hint}'" if user_hint else ""

    return f"""You are a master 3D CAD Vision Analyst. Decompose the physical object in the photographs into a structured constructive solid geometry specification.

{user_hint_clause}

COORDINATE & SCALE SYSTEM (MANDATORY):
- UNIT SCALE: The overall object must be normalized so that its MAXIMUM bounding box dimension is exactly 1.0 (width, depth, or height = 1.0).
- ORIGIN & GROUND: The floor/base is at Z = 0.0. The object is centered around X = 0.0 and Y = 0.0.
- POSITIONS: Specify the center coordinate (X, Y, Z) in normalized units.
- SHAPES ALLOWED: "box", "cylinder", "sphere", "cone".

GRANULARITY DIRECTIVE:
{granularity_instruction}

COLOR & MATERIAL RULES:
- Identify dominant surface finishes from the photos.
- Provide a valid 6-character hex code (e.g. "#8B4513" for brown wood, "#222222" for matte plastic, "#D4AF37" for gold/brass).
- Set roughness between 0.0 (mirror/glossy) and 1.0 (chalk/rough).
- Set metallic between 0.0 (wood/plastic/fabric) and 1.0 (steel/aluminum).

OUTPUT FORMAT:
Respond with ONLY a raw JSON object matching this schema:
{{
  "category": "furniture/table",
  "description": "Rectangular wooden coffee table with four square legs",
  "bounding_box": {{
    "width": 1.0,
    "depth": 0.6,
    "height": 0.45
  }},
  "estimated_symmetry": "mirror_x",
  "components": [
    {{
      "name": "tabletop",
      "shape": "box",
      "dimensions": [1.0, 0.6, 0.04],
      "position": [0.0, 0.0, 0.43],
      "rotation": [0.0, 0.0, 0.0],
      "color": {{
        "hex_color": "#8B4513",
        "roughness": 0.4,
        "metallic": 0.0
      }},
      "bevel_radius": 0.01,
      "parent": null
    }},
    {{
      "name": "leg_front_left",
      "shape": "box",
      "dimensions": [0.04, 0.04, 0.41],
      "position": [-0.45, -0.25, 0.205],
      "rotation": [0.0, 0.0, 0.0],
      "color": {{
        "hex_color": "#2A2A2A",
        "roughness": 0.6,
        "metallic": 0.1
      }},
      "bevel_radius": null,
      "parent": "tabletop"
    }}
  ],
  "notes": ["Legs inset 5cm from tabletop edge"]
}}
"""


def build_family_classifier_prompt(user_hint: str = "") -> str:
    """Ask the vision model only for a supported family and symmetry decision."""
    hint = f"\nUSER CONTEXT: '{user_hint}'" if user_hint else ""
    families = ", ".join(supported_families())
    return f"""Classify the photographed object into one supported parametric family.
{hint}
Supported families: {families}.
Return ONLY JSON with this shape:
{{"family": "table", "confidence": 0.0, "symmetry": "mirror_x"}}
Use family null when no supported family fits. Do not invent dimensions or components.
"""


def build_family_parameters_prompt(family: str, user_hint: str = "") -> str:
    """Ask the vision model to fill only the selected family's typed parameters."""
    hint = f"\nUSER CONTEXT: '{user_hint}'" if user_hint else ""
    return f"""Fill the typed parameters for the parametric family '{family}' from the photographs.
{hint}
Return ONLY a JSON object matching this schema:
{family_schema(family)}
Use metric values in meters, except integer, boolean, choice, and material fields.
"""

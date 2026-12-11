"""Prompts and few-shot examples for text-to-scene generation."""

from __future__ import annotations

from pathlib import Path

# Default few-shot examples (fallback if assets not available)
DEFAULT_EXAMPLES: list[dict[str, str]] = [
    {
        "prompt": "A simple glass bottle with liquid inside",
        "toml": """[scene]
name = "Glass Bottle"
units = "m"
ground = true

[[object]]
type = "cylinder"
name = "bottle_body"
position = ["0m", "0m", "0.11m"]
diameter = "0.07m"
height = "0.22m"
material = { preset = "glass" }

[[object]]
type = "cone"
name = "bottle_neck"
position = ["0m", "0m", "0.22m"]
bottom_diameter = "0.07m"
top_diameter = "0.025m"
height = "0.05m"
material = { preset = "glass" }

[[object]]
type = "cylinder"
name = "bottle_cap"
position = ["0m", "0m", "0.265m"]
diameter = "0.03m"
height = "0.02m"
material = { color = "#222222", roughness = 0.3, metallic = 0.8 }

[[object]]
type = "cylinder"
name = "liquid"
position = ["0m", "0m", "0.005m"]
diameter = "0.066m"
height = "0.18m"
material = { color = "#8b4513", roughness = 0.1, metallic = 0.0, transmission = 0.9 }""",
    },
    {
        "prompt": "A wooden cabin in a forest clearing",
        "toml": """[scene]
name = "Wooden Cabin"
units = "m"
ground = true

[[object]]
type = "house"
name = "main_cabin"
position = ["0m", "0m", "0m"]
width = "6m"
depth = "8m"
height = "3m"
roof_pitch = 35
wall_thickness = "20cm"
openings = [
  { kind = "door", wall = "south" },
  { kind = "window", wall = "east", width = "1m" },
  { kind = "window", wall = "west", width = "1m" },
  { kind = "window", wall = "north", width = "1m" }
]
rotation = 0
material = "oak"

[[object]]
type = "slab"
name = "ground"
position = ["0m", "0m", "0m"]
outline = [
  { x = "-30m", y = "-30m" },
  { x = "30m", y = "-30m" },
  { x = "30m", y = "30m" },
  { x = "-30m", y = "30m" }
]
thickness = "0.5m"
material = "grass"

[[object]]
type = "cylinder"
name = "tree_1_trunk"
position = ["5m", "-8m", "0m"]
diameter = "0.4m"
height = "5m"
material = "wood"

[[object]]
type = "cone"
name = "tree_1_foliage"
position = ["5m", "-8m", "5m"]
bottom_diameter = "2.5m"
top_diameter = "0.5m"
height = "3m"
material = { color = "#2d5a27", roughness = 0.9, metallic = 0.0 }""",
    },
    {
        "prompt": "A modern glass house with furniture",
        "toml": """[scene]
name = "Glass House"
units = "m"
ground = true

[[object]]
type = "house"
name = "glass_house"
position = ["0m", "0m", "0m"]
width = "10m"
depth = "12m"
height = "4m"
roof_pitch = 5
wall_thickness = "10cm"
openings = [
  { kind = "door", wall = "south", width = "2m", height = "2.5m", glass = true },
  { kind = "window", wall = "east", width = "3m", height = "2.5m" },
  { kind = "window", wall = "west", width = "3m", height = "2.5m" },
  { kind = "window", wall = "north", width = "4m", height = "2.5m" }
]
material = "glass"

[[object]]
type = "slab"
name = "floor"
position = ["0m", "0m", "0m"]
outline = [
  { x = "-5m", y = "-6m" },
  { x = "5m", y = "-6m" },
  { x = "5m", y = "6m" },
  { x = "-5m", y = "6m" }
]
thickness = "0.2m"
material = "concrete"

[[object]]
type = "table"
name = "dining_table"
position = ["0m", "0m", "0.2m"]
width = "2m"
depth = "1m"
height = "0.75m"
material = "walnut"

[[object]]
type = "chair"
name = "chair_1"
position = ["-1.2m", "0m", "0.2m"]
material = "black"

[[object]]
type = "chair"
name = "chair_2"
position = ["1.2m", "0m", "0.2m"]
material = "black" """,
    },
]


def load_few_shot_examples(assets_dir: Path | None = None) -> list[dict[str, str]]:
    """Load few-shot examples from assets directory or return defaults."""
    if assets_dir and assets_dir.exists():
        examples = []
        for file in sorted(assets_dir.glob("*.toml")):
            prompt_file = file.with_suffix(".txt")
            if prompt_file.exists():
                prompt = prompt_file.read_text(encoding="utf-8").strip()
            else:
                prompt = file.stem.replace("_", " ")
            toml = file.read_text(encoding="utf-8")
            examples.append({"prompt": prompt, "toml": toml})
        if examples:
            return examples
    return DEFAULT_EXAMPLES


SYSTEM_PROMPT = """You are a ShapeForge scene generator. Output ONLY valid TOML matching the exact schema below. No markdown, no explanations, no extra keys.

SHAPEFORGE TOML SCHEMA:
[scene]
name = "..."
units = "m"
ground = true

[[object]]
type = "house" | "room" | "wall" | "roof" | "stairs" | "opening" | "table" | "chair" | "bed" | "shelf" | "dining_set" | "box" | "cylinder" | "cone" | "sphere" | "slab"
name = "..."
position = ["x", "y", "z"]          # strings with units: "1.5m"

# house parameters:
width = "..."
depth = "..."
height = "..."
roof_pitch = 30               # degrees
wall_thickness = "20cm"
openings = [{ kind = "door", wall = "south" }, { kind = "window", wall = "east", width = "1m" }]
rotation = 0                  # degrees around Z
material = "wood" | "oak" | "walnut" | "concrete" | "grass" | "glass" | "metal" | { color = "#hex", roughness = 0.0, metallic = 0.0, transmission = 0.0 }

# cylinder/cone/sphere:
diameter = "..."
height = "..."
top_diameter = "..."         # ONLY for cone

# box:
width = "..."
depth = "..."
height = "..."

# slab:
outline = [{ x = "...", y = "..." }, ...]
thickness = "..."

AVAILABLE MATERIALS (presets):
wood, oak, walnut, concrete, grass, glass, metal, steel, white, black, plaster, brick, tile, fabric

MATERIAL INLINE FORMAT:
material = { preset = "glass" }
material = { color = "#hex", roughness = 0.0, metallic = 0.0, transmission = 1.0 }
material = "oak"  # preset name

RULES:
1. All measurements in meters as strings: "1.5m", "0.3m", "20cm"
2. Position array: ["x", "y", "z"] with units
3. Cone uses bottom_diameter + top_diameter (NOT diameter)
4. Slab outline is array of {x, y} objects
4. House openings: kind = "door" | "window", wall = "north" | "south" | "east" | "west"
5. Output ONLY the TOML, nothing else"""


def build_user_prompt(prompt: str, examples: list[dict[str, str]]) -> str:
    """Build the user prompt with few-shot examples."""
    example_str = ""
    for i, ex in enumerate(examples, 1):
        example_str += f"\n--- Example {i} ---\n"
        example_str += f"Prompt: {ex['prompt']}\n"
        example_str += f"TOML:\n{ex['toml']}\n"

    return f"""Generate a ShapeForge TOML scene for: {prompt}

{example_str}

--- Your Task ---
Prompt: {prompt}
TOML:"""


def build_messages(prompt: str, examples: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    """Build messages array for LLM API."""
    ex = examples or DEFAULT_EXAMPLES
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(prompt, ex)},
    ]
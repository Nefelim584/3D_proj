"""Unified Function Calling Schema for all ShapeForge tool-agents.

This module defines the JSON Schema (OpenAPI compatible) for all function calls
that tool-agents can invoke on the Blender daemon.
"""

from __future__ import annotations

import json
from typing import Any

# ─── Base Schema Components ────────────────────────────────────────────────

JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

# Common parameter schemas
TRANSFORM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "location": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "rotation": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "scale": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
    },
    "additionalProperties": False,
}

MATERIAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "base_color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 4},
        "roughness": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "metallic": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "emission_color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 4},
        "emission_strength": {"type": "number", "minimum": 0.0},
    },
    "additionalProperties": False,
}

RENDER_SETTINGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resolution_x": {"type": "integer", "minimum": 1, "maximum": 8000},
        "resolution_y": {"type": "integer", "minimum": 1, "maximum": 8000},
        "samples": {"type": "integer", "minimum": 1, "maximum": 4096},
        "engine": {"type": "string", "enum": ["CYCLES", "EEVEE", "WORKBENCH"]},
        "denoise": {"type": "boolean"},
    },
    "additionalProperties": False,
}

BOUNDS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "min": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "max": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
    },
    "required": ["min", "max"],
    "additionalProperties": False,
}


# ─── Blender Daemon Function Schemas ────────────────────────────────────────

BLENDER_FUNCTIONS: dict[str, dict[str, Any]] = {
    "add_primitive": {
        "name": "add_primitive",
        "description": "Add a primitive mesh object (cube, sphere, cylinder, etc.)",
        "parameters": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": [
                        "CUBE",
                        "SPHERE",
                        "CYLINDER",
                        "CONE",
                        "TORUS",
                        "PLANE",
                        "ICOSPHERE",
                    ],
                },
                "name": {"type": "string"},
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["type"],
            "additionalProperties": False,
        },
    },
    "add_family": {
        "name": "add_family",
        "description": "Add a typed ShapeForge structure (table, chair, house, stairs, etc.)",
        "parameters": {
            "type": "object",
            "properties": {
                "family": {
                    "type": "string",
                    "description": "ShapeForge registry type, e.g. table, chair, house, stairs, wall",
                },
                "name": {"type": "string"},
                "params": {
                    "type": "object",
                    "description": "Family parameters such as width, depth, height, material",
                },
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["family"],
            "additionalProperties": False,
        },
    },
    "import_asset": {
        "name": "import_asset",
        "description": "Import a GLB/GLTF/OBJ/FBX/STL asset under a named root empty",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "name": {"type": "string"},
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    "add_custom_mesh": {
        "name": "add_custom_mesh",
        "description": "Add a custom mesh from explicit vertices and faces",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "vertices": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
                "faces": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 3,
                    },
                },
                "uvs": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
                "normals": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["vertices", "faces"],
            "additionalProperties": False,
        },
    },
    "get_mesh": {
        "name": "get_mesh",
        "description": "Read vertices, faces, UVs, normals, materials, and transform from a mesh object",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "world_space": {"type": "boolean"},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    "add_sdf_mesh": {
        "name": "add_sdf_mesh",
        "description": "Generate mesh from Signed Distance Function using marching cubes",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "sdf_code": {
                    "type": "string",
                    "description": "Python code defining function sdf(x, y, z) -> float",
                },
                "bounds": BOUNDS_SCHEMA,
                "resolution": {"type": "integer", "minimum": 1, "maximum": 512, "default": 64},
                "adaptive": {"type": "boolean", "default": True},
                "dual_contouring": {"type": "boolean", "default": False},
                "compute_normals": {"type": "boolean", "default": True},
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["sdf_code"],
            "additionalProperties": False,
        },
    },
    "add_geometry_nodes": {
        "name": "add_geometry_nodes",
        "description": "Add object with a validated Geometry Nodes tree",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "node_tree": {
                    "type": "object",
                    "description": "GNTreeSpec: name, version, interface, nodes, links, output_node",
                },
                "version": {"type": "integer", "minimum": 1},
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["node_tree"],
            "additionalProperties": False,
        },
    },
    "reload_geometry_nodes": {
        "name": "reload_geometry_nodes",
        "description": "Replace an existing object's Geometry Nodes tree with a new version",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "node_tree": {
                    "type": "object",
                    "description": "GNTreeSpec: name, version, interface, nodes, links, output_node",
                },
                "version": {"type": "integer", "minimum": 1},
            },
            "required": ["name", "node_tree"],
            "additionalProperties": False,
        },
    },
    "add_code_mesh": {
        "name": "add_code_mesh",
        "description": "Execute safe Python code to generate mesh via bmesh",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "python_code": {
                    "type": "string",
                    "description": "Python code that creates a 'mesh' variable (bpy.types.Mesh)",
                },
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["python_code"],
            "additionalProperties": False,
        },
    },
    "boolean": {
        "name": "boolean",
        "description": "Apply boolean operation between two objects",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Target object name"},
                "tool": {"type": "string", "description": "Tool object name"},
                "operation": {"type": "string", "enum": ["UNION", "DIFFERENCE", "INTERSECT"]},
                "keep_tool": {"type": "boolean", "default": False},
            },
            "required": ["target", "tool"],
            "additionalProperties": False,
        },
    },
    "bevel": {
        "name": "bevel",
        "description": "Apply bevel modifier to object",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Object name"},
                "radius": {"type": "number", "minimum": 0.0, "default": 0.1},
                "segments": {"type": "integer", "minimum": 1, "maximum": 16, "default": 4},
                "profile": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    "transform": {
        "name": "transform",
        "description": "Transform an object (location, rotation, scale)",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Object name"},
                "transform": TRANSFORM_SCHEMA,
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    "add_procedural_material": {
        "name": "add_procedural_material",
        "description": "Create a procedural wood/bark/stone/grass material and optionally assign it",
        "parameters": {
            "type": "object",
            "properties": {
                "material": {"oneOf": [{"type": "string"}, {"type": "object"}]},
                "object_name": {"type": "string"},
            },
            "required": ["material"],
            "additionalProperties": False,
        },
    },
    "set_material": {
        "name": "set_material",
        "description": "Set material on object",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Object name"},
                "material": {"oneOf": [{"type": "string"}, MATERIAL_SCHEMA]},
            },
            "required": ["name", "material"],
            "additionalProperties": False,
        },
    },
    "set_camera": {
        "name": "set_camera",
        "description": "Set up camera",
        "parameters": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["PERSP", "ORTHO", "PANO"]},
                "params": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "rotation": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "focal_length": {"type": "number"},
                        "ortho_scale": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
            },
            "additionalProperties": False,
        },
    },
    "set_lighting": {
        "name": "set_lighting",
        "description": "Set up lighting rig",
        "parameters": {
            "type": "object",
            "properties": {
                "rig": {"type": "string", "enum": ["THREE_POINT", "HDRI"]},
                "params": {
                    "type": "object",
                    "properties": {
                        "key_energy": {"type": "number"},
                        "fill_energy": {"type": "number"},
                        "rim_energy": {"type": "number"},
                        "hdri_path": {"type": "string"},
                        "strength": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
            },
            "additionalProperties": False,
        },
    },
    "render": {
        "name": "render",
        "description": "Render current scene to image",
        "parameters": {
            "type": "object",
            "properties": {
                "output_path": {"type": "string"},
                "settings": RENDER_SETTINGS_SCHEMA,
            },
            "required": ["output_path"],
            "additionalProperties": False,
        },
    },
    "export": {
        "name": "export",
        "description": "Export scene to file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "format": {"type": "string", "enum": ["GLB", "GLTF", "OBJ", "FBX", "STL", "BLEND"]},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    "health_check": {
        "name": "health_check",
        "description": "Health check endpoint",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "clear_scene": {
        "name": "clear_scene",
        "description": "Clear all objects from scene",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


# ─── Agent-Specific Function Schemas ────────────────────────────────────────

# These are higher-level functions that agents expose to the Orchestrator

RECONSTRUCTION_FUNCTIONS: dict[str, dict[str, Any]] = {
    "gatekeeper_analyze": {
        "name": "gatekeeper_analyze",
        "description": "Run preprocessing and two-stage gatekeeper screening on input images",
        "parameters": {
            "type": "object",
            "properties": {
                "image_paths": {"type": "array", "items": {"type": "string"}},
                "prompt": {"type": "string"},
                "output_dir": {"type": "string"},
                "reference_dimension_m": {"type": "number"},
                "reference_axis": {"type": "string", "enum": ["width", "depth", "height"]},
            },
            "required": ["image_paths"],
            "additionalProperties": False,
        },
    },
    "analyzer_decompose": {
        "name": "analyzer_decompose",
        "description": "Decompose images into a typed parametric ObjectDecomposition",
        "parameters": {
            "type": "object",
            "properties": {
                "image_paths": {"type": "array", "items": {"type": "string"}},
                "contact_sheet_path": {"type": "string"},
                "hint": {"type": "string"},
                "output_dir": {"type": "string"},
                "reference_dimension_m": {"type": "number"},
                "reference_axis": {"type": "string", "enum": ["width", "depth", "height"]},
                "focal_length_mm": {"type": "number"},
                "subject_distance_m": {"type": "number"},
            },
            "required": ["image_paths"],
            "additionalProperties": False,
        },
    },
    "modeler_build_scene": {
        "name": "modeler_build_scene",
        "description": "Compile a decomposition deterministically and build it in Blender",
        "parameters": {
            "type": "object",
            "properties": {
                "decomposition": {"type": "object"},
                "output_dir": {"type": "string"},
            },
            "required": ["decomposition"],
            "additionalProperties": False,
        },
    },
    "critic_critique": {
        "name": "critic_critique",
        "description": "Critique rendered output against reference photos and optionally refine",
        "parameters": {
            "type": "object",
            "properties": {
                "render_paths": {"type": "array", "items": {"type": "string"}},
                "reference_paths": {"type": "array", "items": {"type": "string"}},
                "decomposition": {"type": "object"},
                "output_dir": {"type": "string"},
            },
            "required": ["render_paths", "reference_paths"],
            "additionalProperties": False,
        },
    },
}

GENERATIVE_FUNCTIONS: dict[str, dict[str, Any]] = {
    "planner_plan": {
        "name": "planner_plan",
        "description": "Create execution plan from text prompt and constraints",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "constraints": {"type": "object"},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    "headboard_detail": {
        "name": "headboard_detail",
        "description": "Detail bed headboards from validated meshes or profiles",
        "parameters": {
            "type": "object",
            "properties": {"plan": {"type": "object"}, "mode": {"type": "string", "enum": ["mesh", "profile"]}},
            "required": ["plan", "mode"],
            "additionalProperties": False,
        },
    },
    "parametric_modeler_instantiate": {
        "name": "parametric_modeler_instantiate",
        "description": "Instantiate parametric families from plan",
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {"type": "object"},
                "families": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["plan"],
            "additionalProperties": False,
        },
    },
    "materials_select": {
        "name": "materials_select",
        "description": "Assign validated material presets to instantiated surfaces",
        "parameters": {
            "type": "object",
            "properties": {"plan": {"type": "object"}, "scene_spec": {"type": "object"}},
            "required": ["plan", "scene_spec"],
            "additionalProperties": False,
        },
    },
    "layout_arrange": {
        "name": "layout_arrange",
        "description": "Arrange objects in scene using layout algorithms",
        "parameters": {
            "type": "object",
            "properties": {
                "scene_spec": {"type": "object"},
                "rules": {"type": "object"},
            },
            "required": ["scene_spec"],
            "additionalProperties": False,
        },
    },
    "render_scene": {
        "name": "render_scene",
        "description": "Build a scene spec in Blender, set up camera/lighting, render and export GLB/BLEND",
        "parameters": {
            "type": "object",
            "properties": {
                "scene_spec": {"type": "object"},
                "settings": {"type": "object"},
                "output_dir": {"type": "string"},
            },
            "required": ["scene_spec"],
            "additionalProperties": False,
        },
    },
}

KITBASH_FUNCTIONS: dict[str, dict[str, Any]] = {
    "retriever_search": {
        "name": "retriever_search",
        "description": "Search asset library for relevant assets",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filters": {"type": "object"},
                "limit": {"type": "integer", "default": 20},
                "diversify": {"type": "boolean", "default": True},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    "composer_compose": {
        "name": "composer_compose",
        "description": "Compose assets into scene layout",
        "parameters": {
            "type": "object",
            "properties": {
                "assets": {"type": "array", "items": {"type": "object"}},
                "constraints": {"type": "object"},
                "area": {"type": "object"},
            },
            "required": ["assets"],
            "additionalProperties": False,
        },
    },
    "validator_validate": {
        "name": "validator_validate",
        "description": "Validate composed scene for collisions, bounds, style",
        "parameters": {
            "type": "object",
            "properties": {
                "scene_spec": {"type": "object"},
                "checks": {"type": "array", "items": {"type": "string"}},
                "strict": {"type": "boolean", "default": True},
            },
            "required": ["scene_spec"],
            "additionalProperties": False,
        },
    },
}

ARBITRARY_GEOMETRY_FUNCTIONS: dict[str, dict[str, Any]] = {
    "sdf_agent_generate": {
        "name": "sdf_agent_generate",
        "description": "Generate, validate, compile, and build SDF geometry",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "sdf_code": {"type": "string"},
                "primitives": {"type": "array", "items": {"type": "string"}},
                "operations": {"type": "array", "items": {"type": "string"}},
                "name": {"type": "string"},
                "bounds": BOUNDS_SCHEMA,
                "resolution": {"type": "integer", "minimum": 1, "maximum": 256, "default": 64},
                "transform": TRANSFORM_SCHEMA,
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "gn_agent_generate": {
        "name": "gn_agent_generate",
        "description": "Generate, validate, and compile a Geometry Nodes tree",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "node_tree": {"type": "object"},
                "name": {"type": "string"},
                "version": {"type": "integer", "minimum": 1},
                "material": {"oneOf": [{"type": "string"}, {"type": "object"}]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "code_agent_generate": {
        "name": "code_agent_generate",
        "description": "Generate bmesh Python code for arbitrary geometry",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "python_code": {"type": "string"},
                "output_dir": {"type": "string"},
                "name": {"type": "string"},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
}


# ─── All Functions Combined ────────────────────────────────────────────────

ALL_FUNCTIONS: dict[str, dict[str, Any]] = {}
ALL_FUNCTIONS.update(BLENDER_FUNCTIONS)
ALL_FUNCTIONS.update(RECONSTRUCTION_FUNCTIONS)
ALL_FUNCTIONS.update(GENERATIVE_FUNCTIONS)
ALL_FUNCTIONS.update(KITBASH_FUNCTIONS)
ALL_FUNCTIONS.update(ARBITRARY_GEOMETRY_FUNCTIONS)


def get_function_schema(name: str) -> dict[str, Any] | None:
    """Get function schema by name."""
    return ALL_FUNCTIONS.get(name)


def get_all_schemas() -> list[dict[str, Any]]:
    """Get all function schemas as list for LLM function calling."""
    return list(ALL_FUNCTIONS.values())


def get_schemas_by_category(category: str) -> list[dict[str, Any]]:
    """Get function schemas for a specific category."""
    category_map = {
        "blender": BLENDER_FUNCTIONS,
        "reconstruction": RECONSTRUCTION_FUNCTIONS,
        "generative": GENERATIVE_FUNCTIONS,
        "kitbash": KITBASH_FUNCTIONS,
        "arbitrary_geometry": ARBITRARY_GEOMETRY_FUNCTIONS,
    }
    funcs = category_map.get(category, {})
    return list(funcs.values())


def export_openapi(output_path: str) -> None:
    """Export all schemas as OpenAPI 3.1 compatible JSON."""
    openapi: dict[str, Any] = {
        "openapi": "3.1.0",
        "info": {
            "title": "ShapeForge Function Calling API",
            "version": "0.1.0",
            "description": "Unified function calling schema for ShapeForge tool-agents",
        },
        "components": {
            "schemas": {
                "Transform": TRANSFORM_SCHEMA,
                "Material": MATERIAL_SCHEMA,
                "RenderSettings": RENDER_SETTINGS_SCHEMA,
                "Bounds": BOUNDS_SCHEMA,
            }
        },
        "paths": {},
    }

    # Add each function as a path
    for name, schema in ALL_FUNCTIONS.items():
        openapi["paths"][f"/functions/{name}"] = {
            "post": {
                "operationId": name,
                "summary": schema.get("description", ""),
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": schema["parameters"],
                        }
                    },
                    "required": True,
                },
                "responses": {
                    "200": {
                        "description": "Successful response",
                        "content": {"application/json": {"schema": {"type": "object"}}},
                    }
                },
            }
        }

    with open(output_path, "w") as f:
        json.dump(openapi, f, indent=2)


if __name__ == "__main__":
    # Export schemas for inspection
    export_openapi("function_schemas_openapi.json")
    print(f"Exported {len(ALL_FUNCTIONS)} function schemas")
    for cat in ["blender", "reconstruction", "generative", "kitbash", "arbitrary_geometry"]:
        print(f"  {cat}: {len(get_schemas_by_category(cat))} functions")
"""SDF Agent for ShapeForge.

Generates SDF code from natural language prompts, validates the code,
and compiles it for execution in the Blender daemon.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field
from typing import Any

from shapeforge.function_schemas import get_schemas_by_category
from shapeforge.orchestrator import ExecutionContext, ToolAgent
from shapeforge.sdf import get_operations, get_primitives, get_transforms

logger = logging.getLogger("shapeforge.sdf_agent")


# ─── SDF Agent ──────────────────────────────────────────────────────────────


class SDFAgent(ToolAgent):
    """Agent for generating and validating SDF functions."""

    def __init__(self, daemon_client=None):
        super().__init__("sdf_agent", "SDF function generation and validation")
        self.daemon_client = daemon_client

        # Register functions
        self.register_function("generate_sdf", self._generate_sdf)
        self.register_function("validate_sdf", self._validate_sdf)
        self.register_function("compile_sdf", self._compile_sdf)
        self.register_function("list_primitives", self._list_primitives)
        self.register_function("list_operations", self._list_operations)
        self.register_function("list_transforms", self._list_transforms)

    def get_system_prompt(self) -> str:
        primitives = get_primitives()
        operations = get_operations()
        transforms = get_transforms()

        prim_names = ", ".join(primitives.keys())
        op_names = ", ".join(operations.keys())
        trans_names = ", ".join(transforms.keys())

        return f"""You are the SDF Agent. You generate Signed Distance Functions (SDFs) for 3D geometry.

Available primitives: {prim_names}
Available operations: {op_names}
Available transforms: {trans_names}

Your task: Given a natural language description, generate Python code that defines an SDF function with signature:
    def sdf(x: float, y: float, z: float) -> float:

The SDF should return the signed distance to the surface (negative inside, positive outside, zero on surface).

Rules:
1. Only use whitelisted math functions: sin, cos, tan, sqrt, floor, ceil, fmod, pi, tau, min, max, abs, pow, round
2. Use the provided primitives, operations, and transforms by importing from shapeforge.sdf
3. Compose complex shapes by combining primitives with operations and transforms
4. The final code must define a variable named 'sdf' that is callable as sdf(x, y, z)
5. Do not use loops, conditionals, or complex control flow - keep it as a pure distance function
6. Do not import modules other than math and shapeforge.sdf

Example output:
```python
from shapeforge.sdf import sphere, box, union, translate, rotate_z
import math

# A twisted union of sphere and box
sdf = union(
    sphere(1.0),
    translate(rotate_z(box((0.5, 0.5, 0.5)), math.pi/4), 1.5, 0, 0)
)
```"""

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return get_schemas_by_category("arbitrary_geometry")

    # ─── Function Implementations ──────────────────────────────────────────

    async def _generate_sdf(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Generate SDF code from description."""
        description = params.get("description", "")
        primitives = params.get("primitives", [])
        operations = params.get("operations", [])

        # This would typically call an LLM to generate the code
        # For now, we provide a template-based generation
        code = self._generate_sdf_from_description(description, primitives, operations)

        # Validate the generated code
        validation = self._validate_sdf_code(code)

        return {
            "sdf_code": code,
            "validation": validation,
            "description": description,
        }

    async def _validate_sdf(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Validate SDF code."""
        code = params.get("sdf_code", "")
        return self._validate_sdf_code(code)

    async def _compile_sdf(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Compile SDF code for execution."""
        code = params.get("sdf_code", "")
        validation = self._validate_sdf_code(code)

        if not validation["valid"]:
            return {"success": False, "error": validation["error"], "details": validation["details"]}

        # Compile and test
        try:
            compiled = self._compile_sdf_code(code)
            # Test evaluation at a few points
            test_points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0.5)]
            results = {}
            for pt in test_points:
                try:
                    results[str(pt)] = compiled(*pt)
                except Exception as e:
                    results[str(pt)] = f"Error: {e}"

            return {
                "success": True,
                "compiled": True,
                "test_results": results,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _list_primitives(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """List available SDF primitives."""
        return {"primitives": get_primitives()}

    async def _list_operations(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """List available SDF operations."""
        return {"operations": get_operations()}

    async def _list_transforms(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """List available SDF transforms."""
        return {"transforms": get_transforms()}

    # ─── Code Generation Helpers ────────────────────────────────────────────

    def _generate_sdf_from_description(
        self, description: str, primitives: list[str], operations: list[str]
    ) -> str:
        """Generate SDF code from description (template-based fallback)."""
        desc_lower = description.lower()

        # Template-based generation for common patterns
        if "screw" in desc_lower or "thread" in desc_lower:
            return self._generate_screw_thread_sdf()
        elif "gyroid" in desc_lower:
            return self._generate_gyroid_sdf()
        elif "lattice" in desc_lower:
            return self._generate_lattice_sdf()
        elif "spiral" in desc_lower or "helix" in desc_lower:
            return self._generate_spiral_sdf()
        elif "organic" in desc_lower or "blob" in desc_lower:
            return self._generate_organic_sdf()
        else:
            # Default: simple sphere
            return self._generate_default_sdf()

    def _generate_default_sdf(self) -> str:
        return """from shapeforge.sdf import sphere
import math

# Default: unit sphere
sdf = sphere(1.0)"""

    def _generate_screw_thread_sdf(self) -> str:
        return """from shapeforge.sdf import screw_thread
import math

# Screw thread: pitch=1.0, radius=1.0, height=5.0
sdf = screw_thread(pitch=1.0, radius=1.0, height=5.0, threads=5)"""

    def _generate_gyroid_sdf(self) -> str:
        return """from shapeforge.sdf import gyroid
import math

# Gyroid minimal surface
sdf = gyroid(thickness=0.1)"""

    def _generate_lattice_sdf(self) -> str:
        return """from shapeforge.sdf import lattice
import math

# Cubic lattice
sdf = lattice(spacing=1.0, radius=0.1)"""

    def _generate_spiral_sdf(self) -> str:
        return """from shapeforge.sdf import spiral
import math

# Spiral tube
sdf = spiral(turns=3.0, radius=1.0, tube_radius=0.1)"""

    def _generate_organic_sdf(self) -> str:
        return """from shapeforge.sdf import sphere, smooth_union, translate
import math

# Organic blob: smooth union of spheres
s1 = sphere(1.0)
s2 = translate(sphere(0.7), 0.8, 0, 0)
s3 = translate(sphere(0.5), -0.5, 0.6, 0)
sdf = smooth_union(smooth_union(s1, s2, 0.3), s3, 0.3)"""

    # ─── Validation ──────────────────────────────────────────────────────────

    # Whitelisted names for SDF code
    WHITELISTED_NAMES = {
        # math module
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "sqrt", "floor", "ceil", "fmod", "fabs",
        "pi", "e", "tau", "inf", "nan",
        "pow", "exp", "log", "log10", "log2",
        "degrees", "radians",
        "hypot", "dist",
        # Built-ins
        "min", "max", "abs", "round", "pow",
        # shapeforge.sdf functions
        "sphere", "box", "cylinder", "cone", "torus", "plane",
        "hex_prism", "capsule", "ellipsoid",
        "gyroid", "schwarz_p", "schwarz_d",
        "lattice", "diamond_lattice", "screw_thread", "spiral",
        "union", "difference", "intersection",
        "smooth_union", "smooth_difference", "smooth_intersection",
        "translate", "scale", "uniform_scale",
        "rotate_x", "rotate_y", "rotate_z",
        "twist", "bend",
        "repeat", "mirror", "shell", "offset", "onion",
        "displace", "noise_distort",
        "blend", "morph",
    }

    FORBIDDEN_NODES = (
        ast.Import, ast.ImportFrom,  # imports (only allowed at top level)
        ast.For, ast.While, ast.AsyncFor, ast.AsyncWith,  # loops
        ast.If, ast.IfExp,  # conditionals (except ternary in expressions)
        ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,  # function definitions
        ast.ClassDef,  # class definitions
        ast.Try, ast.ExceptHandler, ast.Raise,  # exception handling
        ast.With, ast.AsyncWith,  # context managers
        ast.Match,  # pattern matching
        ast.Global, ast.Nonlocal,  # variable scope
        ast.Delete,  # del statements
        ast.Assert,  # assert
        ast.Yield, ast.YieldFrom,  # generators
        ast.Await,  # await
    )

    def _validate_sdf_code(self, code: str) -> dict[str, Any]:
        """Validate SDF Python code for safety and correctness."""
        errors = []
        warnings = []

        if not code or not code.strip():
            return {"valid": False, "error": "Empty code", "details": [], "warnings": []}

        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {"valid": False, "error": f"Syntax error: {e}", "details": [], "warnings": []}

        # Check for forbidden constructs
        for node in ast.walk(tree):
            if isinstance(node, self.FORBIDDEN_NODES):
                # Allow imports only at module level (first statements)
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    # Check if it's at module level
                    if node in tree.body[:5]:  # Allow first 5 statements to be imports
                        continue
                errors.append(f"Forbidden construct: {type(node).__name__}")

        # Check for sdf function definition or assignment
        has_sdf = False
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "sdf":
                        has_sdf = True
            elif isinstance(node, ast.FunctionDef) and node.name == "sdf":
                has_sdf = True

        if not has_sdf:
            errors.append("Code must define an 'sdf' variable or function")

        # Check name usage
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id not in self.WHITELISTED_NAMES and not node.id.startswith("_"):
                    # Allow common variable names
                    if node.id not in {"x", "y", "z", "sdf", "math", "shapeforge"}:
                        warnings.append(f"Potentially unsafe name: {node.id}")

            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id not in self.WHITELISTED_NAMES:
                        warnings.append(f"Call to unrecognized function: {node.func.id}")
                elif isinstance(node.func, ast.Attribute):
                    # Method calls like math.sin
                    if isinstance(node.func.value, ast.Name):
                        if node.func.value.id == "math" and node.func.attr not in self.WHITELISTED_NAMES:
                            warnings.append(f"Unrecognized math function: math.{node.func.attr}")

        valid = len(errors) == 0
        return {
            "valid": valid,
            "error": "; ".join(errors) if errors else None,
            "details": errors,
            "warnings": warnings,
        }

    def _compile_sdf_code(self, code: str) -> callable:
        """Compile SDF code into a callable function."""
        # Create restricted namespace
        namespace = {
            "math": __import__("math"),
            "shapeforge": __import__("shapeforge.sdf", fromlist=["sdf"]),
        }

        # Add all shapeforge.sdf functions to namespace
        import shapeforge.sdf as sdf_module
        for name in dir(sdf_module):
            if not name.startswith("_"):
                namespace[name] = getattr(sdf_module, name)

        # Execute code
        exec(code, namespace)

        # Get sdf callable
        if "sdf" not in namespace:
            raise ValueError("Code did not define 'sdf'")

        sdf_obj = namespace["sdf"]
        if not callable(sdf_obj):
            raise ValueError("'sdf' is not callable")

        return sdf_obj


# ─── Validation Dataclass ───────────────────────────────────────────────────


@dataclass
class SDFValidationResult:
    """Result of SDF validation."""
    valid: bool
    error: str | None = None
    details: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ─── SDF Code Generator (for LLM integration) ───────────────────────────────


class SDFCodeGenerator:
    """Generates SDF code from structured specifications."""

    def __init__(self):
        self.primitives = get_primitives()
        self.operations = get_operations()
        self.transforms = get_transforms()

    def generate_from_spec(self, spec: dict[str, Any]) -> str:
        """Generate SDF code from a structured specification."""
        # This would be used by the LLM-based agent
        # For now, return a simple template
        pass


if __name__ == "__main__":
    # Test the agent
    import asyncio

    async def test():
        agent = SDFAgent()

        # Test listing
        prims = await agent._list_primitives({}, None)
        print(f"Primitives: {list(prims['primitives'].keys())}")

        ops = await agent._list_operations({}, None)
        print(f"Operations: {list(ops['operations'].keys())}")

        trans = await agent._list_transforms({}, None)
        print(f"Transforms: {list(trans['transforms'].keys())}")

        # Test generation
        result = await agent._generate_sdf({"description": "screw thread"}, None)
        print("Generated SDF for screw thread:")
        print(result["sdf_code"])
        print(f"Validation: {result['validation']}")

        # Test validation
        code = result["sdf_code"]
        validation = await agent._validate_sdf({"sdf_code": code}, None)
        print(f"\nValidation result: {validation}")

        # Test compilation
        compile_result = await agent._compile_sdf({"sdf_code": code}, None)
        print(f"\nCompilation result: {compile_result}")

    asyncio.run(test())
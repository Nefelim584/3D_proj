"""SDF Agent for ShapeForge.

Generates SDF source from natural language, validates it against the capability
sandbox, compiles it, and optionally builds a mesh through the Blender daemon.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from shapeforge.function_schemas import get_schemas_by_category
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import ExecutionContext, ToolAgent
from shapeforge.sdf import (
    generate_sdf_code,
    get_operations,
    get_primitives,
    get_transforms,
)
from shapeforge.sdf_safety import (
    SDFSecurityError,
    SDFValidation,
    compile_sdf_code,
    evaluate_sdf,
    validate_sdf_code,
)

logger = logging.getLogger("shapeforge.sdf_agent")

SDFValidationResult = SDFValidation
TEST_POINTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]


class SDFAgentError(RuntimeError):
    """The agent could not produce a valid SDF."""


SYSTEM_PROMPT = """You write Signed Distance Functions (SDFs) for ShapeForge.
Return ONLY Python source, no markdown and no explanations.

Preferred output: module-level composition ending in a callable named sdf.

    sdf = union(sphere(1.0), translate(box((0.5, 0.5, 0.5)), 1.5, 0, 0))

A function is also accepted:

    def sdf(x, y, z):
        return sqrt(x * x + y * y + z * z) - 1.0

Rules:
1. Only whitelisted names are callable: SDF primitives/operations/transforms and
   min, max, abs, round, pow, float, int, plus math functions through the math facade.
2. Attribute access is limited to math.sin/cos/... and math.pi/e/tau.
3. Imports are optional and ignored at runtime; only "import math" and
   "from shapeforge.sdf import ..." are accepted.
4. No loops, comprehensions, lambdas, classes, try/except, with, global, del, or
   attribute access other than the math facade.
5. if-statements and conditional expressions are allowed.
6. Pow exponents must be constant with |value| <= 32.
7. The source must define a callable named sdf and stay under 20 KB / 1000 AST nodes.
8. Use metric units; the caller supplies marching-cubes bounds.
"""


class SDFAgent(ToolAgent):
    """Agent for generating, validating, compiling, and building SDF geometry."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        daemon_client: Any = None,
        max_attempts: int = 3,
    ) -> None:
        super().__init__("sdf_agent", "SDF function generation, validation, and compilation")
        self.llm_client = llm_client
        self.daemon_client = daemon_client
        self.max_attempts = max_attempts
        self.register_function("generate_sdf", self._generate_sdf)
        self.register_function("validate_sdf", self._validate_sdf)
        self.register_function("compile_sdf", self._compile_sdf)
        self.register_function("list_primitives", self._list_primitives)
        self.register_function("list_operations", self._list_operations)
        self.register_function("list_transforms", self._list_transforms)

    def get_system_prompt(self) -> str:
        primitives = ", ".join(get_primitives())
        operations = ", ".join(get_operations())
        transforms = ", ".join(get_transforms())
        return (
            SYSTEM_PROMPT
            + f"\nPrimitives: {primitives}\nOperations: {operations}\nTransforms: {transforms}"
        )

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return get_schemas_by_category("arbitrary_geometry")

    # ─── Public generation API ─────────────────────────────────────────

    async def generate(
        self,
        description: str,
        *,
        sdf_code: str | None = None,
        primitives: list[str] | None = None,
        operations: list[str] | None = None,
        name: str = "sdf_object",
        bounds: dict[str, Any] | None = None,
        resolution: int = 64,
        transform: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate/validate/compile/build an SDF and return a JSON-ready result."""
        description = str(description or "").strip()
        if sdf_code:
            return await self._finalize(
                sdf_code,
                name=name,
                bounds=bounds or self._default_bounds(description),
                resolution=resolution,
                transform=transform,
                attempts=1,
            )
        if self.llm_client is not None:
            return await self._generate_with_llm(
                description,
                primitives=primitives or [],
                operations=operations or [],
                name=name,
                bounds=bounds,
                resolution=resolution,
                transform=transform,
            )
        code, suggested_bounds = self._template(description)
        return await self._finalize(
            code,
            name=name,
            bounds=bounds or suggested_bounds,
            resolution=resolution,
            transform=transform,
            attempts=1,
        )

    async def _generate_with_llm(
        self,
        description: str,
        *,
        primitives: list[str],
        operations: list[str],
        name: str,
        bounds: dict[str, Any] | None,
        resolution: int,
        transform: dict[str, Any] | None,
    ) -> dict[str, Any]:
        request = description or "a simple signed distance shape"
        hints = []
        if primitives:
            hints.append("Prefer primitives: " + ", ".join(primitives))
        if operations:
            hints.append("Prefer operations: " + ", ".join(operations))
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.get_system_prompt()},
            {"role": "user", "content": request + ("\n" + "\n".join(hints) if hints else "")},
        ]
        last_error = "no attempt was made"
        code = ""
        for attempt in range(1, self.max_attempts + 1):
            assert self.llm_client is not None
            response = await self.llm_client.chat_with_functions(messages, [], None)
            message = _response_message(response)
            raw = str(message.get("content", ""))
            code = _extract_code(raw)
            result = await self._finalize(
                code,
                name=name,
                bounds=bounds or self._default_bounds(description),
                resolution=resolution,
                transform=transform,
                attempts=attempt,
            )
            if result["success"]:
                return result
            last_error = str(result.get("error") or "invalid SDF")
            logger.warning("SDF attempt %s failed: %s", attempt, last_error)
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"The SDF failed validation: {last_error}\nReturn corrected Python source only.",
            })
        return {
            "success": False,
            "sdf_code": code,
            "error": f"SDF generation failed after {self.max_attempts} attempts: {last_error}",
            "attempts": self.max_attempts,
            "validation": validate_sdf_code(code).to_dict(),
        }

    async def _finalize(
        self,
        code: str,
        *,
        name: str,
        bounds: dict[str, Any] | None,
        resolution: int,
        transform: dict[str, Any] | None,
        attempts: int,
    ) -> dict[str, Any]:
        validation = validate_sdf_code(code)
        if not validation.valid:
            return {
                "success": False,
                "sdf_code": code,
                "error": validation.error,
                "attempts": attempts,
                "validation": validation.to_dict(),
                "object_id": None,
            }
        try:
            compiled = compile_sdf_code(code)
        except SDFSecurityError as exc:
            return {
                "success": False,
                "sdf_code": code,
                "error": str(exc),
                "attempts": attempts,
                "validation": validation.to_dict(),
                "object_id": None,
            }

        test_results = evaluate_sdf(compiled, TEST_POINTS)
        numeric = sum(1 for value in test_results.values() if isinstance(value, float))
        result: dict[str, Any] = {
            "success": True,
            "sdf_code": code,
            "attempts": attempts,
            "validation": validation.to_dict(),
            "test_results": test_results,
            "evaluated_points": numeric,
            "object_id": None,
            "vertex_count": None,
            "face_count": None,
        }
        if self.daemon_client is not None:
            normalized_bounds = self._normalize_bounds(bounds)
            try:
                resolution_value = int(resolution)
            except (TypeError, ValueError) as exc:
                return {
                    **result,
                    "success": False,
                    "error": f"resolution must be an integer: {exc}",
                }
            if resolution_value < 1 or resolution_value > 256:
                return {
                    **result,
                    "success": False,
                    "error": "resolution must be between 1 and 256",
                }
            params: dict[str, Any] = {
                "name": _safe_name(name),
                "sdf_code": code,
                "bounds": normalized_bounds,
                "resolution": resolution_value,
                "adaptive": True,
                "compute_normals": True,
            }
            if transform:
                params["transform"] = transform
            try:
                built = await self.daemon_client.call("add_sdf_mesh", params)
            except Exception as exc:
                return {**result, "success": False, "error": f"add_sdf_mesh failed: {exc}"}
            result.update({
                "object_id": built.get("object_id"),
                "vertex_count": built.get("vertex_count"),
                "face_count": built.get("face_count"),
                "bounds": normalized_bounds,
            })
        return result

    # ─── Tool functions ────────────────────────────────────────────────

    async def _generate_sdf(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        description = str(params.get("description") or context.user_prompt or "").strip()
        if not description and not params.get("sdf_code"):
            raise SDFAgentError("description or sdf_code is required")
        return await self.generate(
            description,
            sdf_code=params.get("sdf_code"),
            primitives=params.get("primitives") or [],
            operations=params.get("operations") or [],
            name=str(params.get("name") or "sdf_object"),
            bounds=params.get("bounds"),
            resolution=params.get("resolution", 64),
            transform=params.get("transform"),
        )

    async def _validate_sdf(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        code = str(params.get("sdf_code") or "")
        return validate_sdf_code(code).to_dict()

    async def _compile_sdf(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        code = str(params.get("sdf_code") or "")
        validation = validate_sdf_code(code)
        if not validation.valid:
            return {
                "success": False,
                "compiled": False,
                "error": validation.error,
                "validation": validation.to_dict(),
            }
        try:
            compiled = compile_sdf_code(code)
        except SDFSecurityError as exc:
            return {
                "success": False,
                "compiled": False,
                "error": str(exc),
                "validation": validation.to_dict(),
            }
        return {
            "success": True,
            "compiled": True,
            "test_results": evaluate_sdf(compiled, TEST_POINTS),
            "validation": validation.to_dict(),
        }

    async def _list_primitives(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        return {
            "primitives": {
                name: {"description": info.description, "parameters": info.parameters}
                for name, info in get_primitives().items()
            }
        }

    async def _list_operations(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        return {
            "operations": {
                name: {"description": info.description, "parameters": info.parameters}
                for name, info in get_operations().items()
            }
        }

    async def _list_transforms(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        return {
            "transforms": {
                name: {"description": info.description, "parameters": info.parameters}
                for name, info in get_transforms().items()
            }
        }

    # ─── Templates and bounds ──────────────────────────────────────────

    def _template(self, description: str) -> tuple[str, dict[str, Any]]:
        text = description.lower()
        if "screw" in text or "thread" in text:
            return (
                "sdf = screw_thread(pitch=1.0, radius=1.0, height=5.0, threads=5)",
                _bounds_xyz(-2, 2, -2, 2, -3, 3),
            )
        if "gyroid" in text:
            return (
                "sdf = gyroid(thickness=0.1)",
                _bounds_xyz(-2, 2, -2, 2, -2, 2),
            )
        if "lattice" in text:
            return (
                "sdf = lattice(spacing=1.0, radius=0.1)",
                _bounds_xyz(-2, 2, -2, 2, -2, 2),
            )
        if "spiral" in text or "helix" in text:
            return (
                "sdf = spiral(turns=3.0, radius=1.0, tube_radius=0.1)",
                _bounds_xyz(-2, 2, -2, 2, -1, 1),
            )
        if "organic" in text or "blob" in text:
            code = (
                "s1 = sphere(1.0)\n"
                "s2 = translate(sphere(0.7), 0.8, 0, 0)\n"
                "s3 = translate(sphere(0.5), -0.5, 0.6, 0)\n"
                "sdf = smooth_union(smooth_union(s1, s2, 0.3), s3, 0.3)"
            )
            return code, _bounds_xyz(-2, 2, -2, 2, -2, 2)
        return "sdf = sphere(1.0)", _bounds_xyz(-1.5, 1.5, -1.5, 1.5, -1.5, 1.5)

    def _default_bounds(self, description: str) -> dict[str, Any]:
        return self._template(description)[1]

    @staticmethod
    def _normalize_bounds(bounds: dict[str, Any] | None) -> dict[str, list[float]]:
        if not isinstance(bounds, dict) or "min" not in bounds or "max" not in bounds:
            raise SDFAgentError("bounds must contain min and max arrays")
        normalized: dict[str, list[float]] = {}
        for key in ("min", "max"):
            values = list(bounds[key])
            if len(values) != 3:
                raise SDFAgentError(f"bounds.{key} must have three numbers")
            try:
                normalized[key] = [float(value) for value in values]
            except (TypeError, ValueError) as exc:
                raise SDFAgentError(f"bounds.{key} must be numeric") from exc
        if any(high <= low for low, high in zip(normalized["min"], normalized["max"])):
            raise SDFAgentError("bounds.max must be greater than bounds.min on every axis")
        return normalized


class SDFCodeGenerator:
    """Generate SDF source from a structured primitive specification."""

    def generate_from_spec(self, spec: dict[str, Any]) -> str:
        name = str(spec.get("name") or spec.get("primitive") or "sphere")
        params = {
            key: value for key, value in spec.items()
            if key not in {"name", "primitive", "operations"}
        }
        return generate_sdf_code(name, **params)


def _response_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise SDFAgentError("LLM response contains no message")
    return choices[0]["message"]


def _extract_code(content: str) -> str:
    text = content.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
            if text.lstrip().lower().startswith("python"):
                text = text.lstrip()[6:]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            payload = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            for key in ("sdf_code", "code", "python"):
                if isinstance(payload.get(key), str):
                    return payload[key]
    return text.strip() + "\n"


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return name[:60] or "sdf_object"


def _bounds_xyz(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> dict[str, list[float]]:
    return {"min": [x0, y0, z0], "max": [x1, y1, z1]}

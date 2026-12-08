"""LLM code agent with validate/execute/repair loop for bmesh geometry."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

from shapeforge.code_sandbox import CodeSandbox, CodeSandboxResult, SafeCodeValidator
from shapeforge.llm_clients import LLMClient

logger = logging.getLogger("shapeforge.code_agent")


class CodeRunner(Protocol):
    """Minimal sandbox interface accepted by ``CodeAgent``."""

    def run(
        self,
        code: str,
        output_dir: str | Path,
        *,
        name: str = "sandbox_mesh",
        timeout_seconds: float | None = None,
    ) -> CodeSandboxResult: ...


class CodeGenerationError(RuntimeError):
    """The agent could not generate or execute valid geometry code."""


SYSTEM_PROMPT = """You write short Python geometry scripts for a sandboxed Blender process.
Return ONLY Python code, no markdown and no explanations.

Available globals:
- bmesh, bpy, math, random, mathutils, Vector, Matrix, Euler, Color
- create_primitive(kind, **params) -> BMesh
  kinds: cube/box (size), sphere (radius, segments, rings), icosphere (radius, subdivisions),
  cylinder (radius, height, segments), cone (radius1, radius2, height, segments)
- extrude(bm, offset=(x,y,z), faces=None) -> BMesh
- bevel(bm, offset=0.05, segments=2, edges=None) -> BMesh
- array(bm, count=2, offset=(x,y,z)) -> BMesh
- boolean_ops(first_bm, second_bm, operation="UNION"|"DIFFERENCE"|"INTERSECT") -> BMesh
- curve_to_mesh(points, radius=0.05, segments=8) -> BMesh

Rules:
1. Assign the final geometry to `mesh` (BMesh or bpy.types.Mesh) or `bm` (BMesh).
2. Do not import anything.
3. Do not use open, eval, exec, compile, getattr, or dunder attributes.
4. Keep dimensions in meters and keep the code concise.
"""


class CodeAgent:
    """Generate bmesh code with an LLM, validate it, execute it, and repair errors."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        sandbox: CodeRunner | None = None,
        max_attempts: int = 3,
    ) -> None:
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.max_attempts = max_attempts

    async def generate(
        self,
        description: str,
        output_dir: str | Path,
        *,
        python_code: str | None = None,
        name: str = "generated_mesh",
    ) -> CodeSandboxResult:
        """Generate/validate/execute code and repair syntax or runtime errors."""
        output_path = Path(output_dir)
        if python_code:
            sandbox = self.sandbox or CodeSandbox()
            return sandbox.run(python_code, output_path / "attempt_1", name=name)
        if self.llm_client is None:
            raise CodeGenerationError("python_code is required when no LLM client is configured")
        sandbox = self.sandbox or CodeSandbox()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": description},
        ]
        last_result: CodeSandboxResult | None = None

        for attempt in range(1, self.max_attempts + 1):
            response = await self.llm_client.chat_with_functions(messages, [], None)
            message = self._extract_message(response)
            code = self._extract_code(str(message.get("content", "")))
            try:
                SafeCodeValidator.validate(code)
                result = sandbox.run(
                    code,
                    output_path / f"attempt_{attempt}",
                    name=name,
                )
            except Exception as exc:
                result = CodeSandboxResult(
                    success=False,
                    code=code,
                    attempts=attempt,
                    error=f"{type(exc).__name__}: {exc}",
                )
            last_result = result
            if result.success:
                result.attempts = attempt
                return result

            logger.warning("Code attempt %s failed: %s", attempt, result.error)
            messages.append({"role": "assistant", "content": code})
            messages.append({
                "role": "user",
                "content": (
                    f"The code failed: {result.error}\n"
                    "Return a corrected complete Python script only."
                ),
            })

        if last_result is None:
            raise CodeGenerationError("no code generation attempt was made")
        last_result.attempts = self.max_attempts
        return last_result

    @staticmethod
    def _extract_message(response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices") or []
        if not choices or not isinstance(choices[0].get("message"), dict):
            raise CodeGenerationError("LLM response contains no message")
        return choices[0]["message"]

    @staticmethod
    def _extract_code(content: str) -> str:
        text = content.strip()
        if "```" in text:
            parts = text.split("```")
            if len(parts) >= 3:
                text = parts[1]
                if text.lstrip().lower().startswith("python"):
                    text = text.lstrip()[6:]
        return text.strip()

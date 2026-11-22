"""Coder Agent translating decompositions into SceneBuilder Python scripts."""

import re
import logging
from typing import Optional

from photo_to_3d.agents.critic_protocol import VisualCriticEvaluation
from photo_to_3d.coding.ast_validator import CodeSecurityValidator
from photo_to_3d.coding.compiler import SCRIPT_EPILOGUE, SCRIPT_HEADER, DecompositionCompiler
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.protocol import ChatMessage, ModelRequest
from photo_to_3d.models.decomposition import ObjectDecomposition

PYTHON_FENCE_REGEX = re.compile(r"```(?:python)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
logger = logging.getLogger(__name__)

CODER_SYSTEM_PROMPT = """You are an expert 3D Python Engineer specializing in parametric Blender modeling.

TASK:
Write a clean Python script using the `photo_to_3d.dsl.SceneBuilder` library based on the provided object decomposition JSON.

AVAILABLE DSL METHODS:
- builder.add_box(name: str, size: (w, d, h), position: (x, y, z), rotation: (rx, ry, rz), origin='center'|'bottom')
- builder.add_cylinder(name: str, radius: float, height: float, position: (x, y, z), rotation: (rx, ry, rz), origin='center'|'bottom')
- builder.add_sphere(name: str, radius: float, position: (x, y, z))
- builder.add_cone(name: str, radius: float, height: float, position: (x, y, z))
- builder.set_material(name: str, color_hex: '#RRGGBB', roughness: float, metallic: float)
- builder.apply_bevel(name: str, radius: float) -> safe auto-clamped chamfer
- builder.boolean_cut(target: str, cutter: str, operation='difference', delete_cutter=True)
- builder.boolean_union(target: str, second: str, delete_second=True)
- builder.replicate_quad(template_name: str, offsets=(dx, dy), base_name='leg') -> creates 4 legs
- builder.replicate_mirror(name: str, axis='x'|'y'|'z', new_name: str)
- builder.snap_to_ground(name: str)
- builder.align_on_top_of(top_name: str, bottom_name: str)
- builder.set_parent(child: str, parent: str)

CONSTRAINTS (MANDATORY FOR SECURITY & STABILITY):
1. Import ONLY:
   `from photo_to_3d.dsl import SceneBuilder, OriginMode`
   `import math`
2. Do NOT import os, sys, subprocess, open, or external packages.
3. Every component must have a UNIQUE name.
4. Wrap your building logic in `def build_scene():` and return `builder`.
5. Output ONLY Python code enclosed within ```python ... ``` fences.
"""


class CoderAgent:
    """Generates and validates Python scripts for constructing 3D scenes."""

    def __init__(
        self,
        provider: Optional[BaseModelProvider] = None,
        coder_model: str = "qwen2.5-coder:7b",
        use_llm: bool = True,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.provider = provider
        self.coder_model = coder_model
        self.use_llm = use_llm and (provider is not None)
        self.timeout_seconds = timeout_seconds

    @classmethod
    def extract_python_code(cls, response_text: str) -> Optional[str]:
        """Extracts python code from markdown fences."""
        matches = PYTHON_FENCE_REGEX.findall(response_text)
        if matches:
            return matches[-1].strip()
        if "builder = SceneBuilder" in response_text:
            return response_text.strip()
        return None

    @classmethod
    def ensure_epilogue(cls, code_str: str) -> str:
        """Injects mandatory execution and export epilogue if missing from generated code."""
        if "__main__" in code_str and "load_job_input" in code_str:
            return code_str

        # Ensure necessary runner imports exist in header
        runner_imports = (
            "from photo_to_3d.blender import "
            "load_job_input, write_job_result, render_canonical_views, "
            "render_turntable_sequence, TurntableCompiler\n"
            "from photo_to_3d.models.input import RenderSettings\n"
            "from photo_to_3d.models.common import CameraProjection, BackgroundStyle, ViewType\n"
        )
        if "load_job_input" not in code_str:
            code_str = runner_imports + code_str

        main_block_index = SCRIPT_EPILOGUE.find('if __name__ == "__main__":')
        main_block = SCRIPT_EPILOGUE[main_block_index:]

        # If code defines build_scene, ensure return builder and append main block
        if "def build_scene" in code_str:
            if "return " in code_str:
                code_str = code_str.rstrip() + "\n\n" + main_block
            else:
                code_str = code_str.rstrip() + SCRIPT_EPILOGUE
        else:
            # Wrap standalone statements inside def build_scene()
            module_lines: list[str] = []
            func_lines: list[str] = []
            for line in code_str.splitlines():
                stripped = line.strip()
                if stripped.startswith("import ") or stripped.startswith("from "):
                    module_lines.append(line)
                else:
                    func_lines.append("    " + line if stripped else "")

            mod_header = "\n".join(module_lines) + "\n\n" if module_lines else ""
            body = "\n".join(func_lines)
            code_str = mod_header + "def build_scene():\n" + body + SCRIPT_EPILOGUE

        return code_str

    async def generate_script(
        self,
        decomposition: ObjectDecomposition,
        user_instructions: Optional[str] = None,
    ) -> tuple[str, str]:
        """Generates validated Python scene script.

        Returns:
            tuple[str, str]: (valid_python_code, generator_type: 'llm' or 'compiler')
        """
        # If LLM generation is enabled, attempt generation with Coder AI
        if self.use_llm and self.provider:
            prompt_content = (
                f"OBJECT DECOMPOSITION JSON:\n"
                f"{decomposition.model_dump_json(indent=2)}\n\n"
            )
            if user_instructions:
                prompt_content += f"ADDITIONAL INSTRUCTIONS: {user_instructions}\n"

            req = ModelRequest(
                messages=[
                    ChatMessage(role="system", content=CODER_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=prompt_content),
                ],
                model=self.coder_model,
                temperature=0.2,
                timeout_seconds=self.timeout_seconds,
            )

            try:
                res = await self.provider.generate(req)
                extracted_code = self.extract_python_code(res.content)
                if extracted_code:
                    code_with_epilogue = self.ensure_epilogue(extracted_code)
                    is_safe, violations = CodeSecurityValidator.validate(code_with_epilogue)
                    if is_safe:
                        return code_with_epilogue, "llm"
                    logger.warning(
                        "Coder LLM output rejected by validation; falling back to compiler: %s",
                        ", ".join(violations),
                    )
                else:
                    logger.warning("Coder LLM returned no Python code; falling back to compiler.")
            except Exception as exc:
                logger.exception("Coder LLM generation failed; falling back to compiler: %s", exc)

        # Deterministic Compiler Fallback (100% bug-free guarantee)
        compiled_code = DecompositionCompiler.compile(decomposition, include_epilogue=True)
        return compiled_code, "compiler"

    @classmethod
    def apply_critic_updates_to_decomposition(
        cls,
        decomposition: ObjectDecomposition,
        evaluation: VisualCriticEvaluation,
    ) -> ObjectDecomposition:
        """Applies structured parameter updates from critic issues directly to decomposition."""
        updated = decomposition.model_copy(deep=True)
        comp_map = {c.name: c for c in updated.components}

        for issue in evaluation.issues:
            target_name = issue.component_name
            params = issue.parameter_updates or {}
            if not target_name and "component" in params:
                target_name = params["component"]

            if target_name and target_name in comp_map:
                comp = comp_map[target_name]
                if "dimensions" in params and isinstance(params["dimensions"], (list, tuple)):
                    comp.dimensions = (
                        float(params["dimensions"][0]),
                        float(params["dimensions"][1]),
                        float(params["dimensions"][2]),
                    )
                if "hex_color" in params:
                    comp.color.hex_color = str(params["hex_color"])
                if "roughness" in params:
                    comp.color.roughness = float(params["roughness"])
                if "metallic" in params:
                    comp.color.metallic = float(params["metallic"])
                if "position" in params and isinstance(params["position"], (list, tuple)):
                    comp.position = (
                        float(params["position"][0]),
                        float(params["position"][1]),
                        float(params["position"][2]),
                    )
                if "bevel_radius" in params:
                    comp.bevel_radius = float(params["bevel_radius"])

        return updated

    async def refine_script(
        self,
        current_code: str,
        evaluation: VisualCriticEvaluation,
        decomposition: Optional[ObjectDecomposition] = None,
    ) -> tuple[str, str, Optional[ObjectDecomposition]]:
        """Applies visual critic feedback to refine the 3D model script (hybrid LLM/Compiler).

        Returns:
            tuple[str, str, Optional[ObjectDecomposition]]: (refined_code, generator_type, updated_decomposition)
        """
        # 1. If LLM mode is enabled, attempt intelligent code editing with Coder LLM
        if self.use_llm and self.provider:
            prompt_content = (
                f"CURRENT PYTHON SCRIPT:\n```python\n{current_code}\n```\n\n"
                f"VISUAL CRITIC EVALUATION (Score: {evaluation.overall_score}):\n"
                f"Summary: {evaluation.summary}\n\n"
                f"INSTRUCTIONS FOR REFINEMENT:\n{evaluation.coder_instructions}\n\n"
                "Refine the Python script to address the issues identified by the critic. "
                "Keep all existing geometry that was correct, and modify only the requested parameters."
            )

            req = ModelRequest(
                messages=[
                    ChatMessage(role="system", content=CODER_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=prompt_content),
                ],
                model=self.coder_model,
                temperature=0.2,
                timeout_seconds=self.timeout_seconds,
            )

            try:
                res = await self.provider.generate(req)
                extracted = self.extract_python_code(res.content)
                if extracted:
                    code_with_epilogue = self.ensure_epilogue(extracted)
                    is_safe, violations = CodeSecurityValidator.validate(code_with_epilogue)
                    if is_safe:
                        return code_with_epilogue, "llm_refinement", decomposition
                    logger.warning(
                        "Coder refinement output rejected by validation; using decomposition fallback: %s",
                        ", ".join(violations),
                    )
                else:
                    logger.warning(
                        "Coder refinement returned no Python code; using decomposition fallback."
                    )
            except Exception as exc:
                logger.exception(
                    "Coder refinement failed; using decomposition fallback: %s", exc
                )

        # 2. Deterministic Fallback: update decomposition parameters and recompile
        if decomposition:
            updated_decomp = self.apply_critic_updates_to_decomposition(decomposition, evaluation)
            compiled = DecompositionCompiler.compile(updated_decomp, include_epilogue=True)
            return compiled, "compiler_refinement", updated_decomp

        return current_code, "unchanged", decomposition

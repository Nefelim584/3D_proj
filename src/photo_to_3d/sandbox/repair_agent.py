"""Repair Agent for analyzing Blender runtime stack traces and generating fixes."""

from typing import Optional

from photo_to_3d.coding.ast_validator import CodeSecurityValidator
from photo_to_3d.coding.coder_agent import CoderAgent
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.protocol import ChatMessage, ModelRequest
from photo_to_3d.models.decomposition import ObjectDecomposition

REPAIR_SYSTEM_PROMPT = """You are an automated Python 3D Repair Specialist fixing runtime errors in Blender scripts.

TASK:
Analyze the faulty Python script and the provided execution error / traceback.
Fix the bug so the script runs without errors, while preserving the overall geometry.

COMMON ISSUES & FIXES:
1. AttributeError / NameError on SceneBuilder methods:
   - Valid primitive methods: add_box, add_cylinder, add_sphere, add_cone.
   - Valid modifier methods: apply_bevel, boolean_cut, boolean_union, set_material.
   - Valid alignment methods: snap_to_ground, align_on_top_of, set_parent.
   - Valid replication methods: replicate_mirror, replicate_quad, replicate_linear.
2. Dimensions & Coordinates:
   - Box sizes and cylinder radii must be strictly positive floats.
3. Hierarchy cycles:
   - Do not parent an object to itself or create circular links.

SECURITY CONSTRAINTS:
- Do NOT import os, sys, subprocess, or call eval/exec/open.
- Output ONLY the complete corrected Python code enclosed in ```python ... ``` fences.
"""


class RepairAgent:
    """Diagnoses runtime execution failures and attempts to repair the script."""

    def __init__(
        self,
        provider: BaseModelProvider,
        coder_model: str = "qwen2.5-coder:7b",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.provider = provider
        self.coder_model = coder_model
        self.timeout_seconds = timeout_seconds

    async def repair_code(
        self,
        faulty_code: str,
        error_traceback: str,
        decomposition: Optional[ObjectDecomposition] = None,
    ) -> Optional[str]:
        """Queries Coder model to repair script based on the error trace.

        Returns:
            Optional[str]: Corrected Python code if repair succeeded AST validation, else None.
        """
        decomp_hint = (
            f"\nOBJECT SPECIFICATION:\n{decomposition.model_dump_json(indent=2)}\n"
            if decomposition
            else ""
        )

        user_content = (
            f"FAULTY SCRIPT:\n```python\n{faulty_code}\n```\n\n"
            f"RUNTIME ERROR / TRACEBACK:\n```\n{error_traceback}\n```\n"
            f"{decomp_hint}\n"
            f"Please output the complete corrected script."
        )

        req = ModelRequest(
            messages=[
                ChatMessage(role="system", content=REPAIR_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_content),
            ],
            model=self.coder_model,
            temperature=0.1,
            timeout_seconds=self.timeout_seconds,
        )

        try:
            res = await self.provider.generate(req)
            extracted = CoderAgent.extract_python_code(res.content)
            if not extracted:
                return None

            fixed_code = CoderAgent.ensure_epilogue(extracted)
            is_safe, _ = CodeSecurityValidator.validate(fixed_code)
            if is_safe:
                return fixed_code
        except Exception:
            return None

        return None

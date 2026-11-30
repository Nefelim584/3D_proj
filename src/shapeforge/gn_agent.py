"""LLM-driven Geometry Nodes agent with validate/compile/repair loop."""

from __future__ import annotations

import json
import logging
from typing import Any

from shapeforge.llm_clients import LLMClient
from shapeforge.procedural_materials import ProceduralMaterialError, ProceduralMaterialSpec

logger = logging.getLogger("shapeforge.gn_agent")


class GNGenerationError(RuntimeError):
    """The agent could not produce a valid Geometry Nodes tree."""


SYSTEM_PROMPT = """You write Blender Geometry Nodes trees as JSON.
Return ONLY a JSON object, no markdown and no explanations.

Top-level schema:
{
  "name": "gn_name",
  "version": 1,
  "interface": {
    "inputs": [{"name": "Geometry", "type": "NodeSocketGeometry"}],
    "outputs": [{"name": "Geometry", "type": "NodeSocketGeometry"}]
  },
  "nodes": [
    {"id": "group_input", "type": "NodeGroupInput"},
    {"id": "group_output", "type": "NodeGroupOutput"},
    {"id": "cube", "type": "GeometryNodeMeshCube", "inputs": {"Size": [1, 1, 1]}}
  ],
  "links": [
    {"from_node": "cube", "from_socket": "Mesh", "to_node": "group_output", "to_socket": "Geometry"}
  ],
  "output_node": "group_output"
}

Rules:
1. Every node needs a unique "id" and a valid Blender node "type".
2. Interface inputs are exposed by NodeGroupInput; interface outputs are consumed by NodeGroupOutput.
3. Links must reference existing node ids and socket names.
4. The graph must be acyclic.
5. Prefer these node types: GeometryNodeMeshCube, GeometryNodeMeshGrid, GeometryNodeMeshIcoSphere,
   GeometryNodeTransform, GeometryNodeSetPosition, GeometryNodeDistributePointsOnFaces,
   GeometryNodeInstanceOnPoints, GeometryNodeSetShadeSmooth, GeometryNodeSubdivisionSurface,
   GeometryNodeExtrudeMesh, GeometryNodeRealizeInstances, GeometryNodeJoinGeometry,
   ShaderNodeTexNoise, ShaderNodeCombineXYZ, ShaderNodeVectorMath.
"""


class GNAgent:
    """Generate, validate, compile, and repair a Geometry Nodes tree."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        daemon_client: Any = None,
        max_attempts: int = 3,
    ) -> None:
        self.llm_client = llm_client
        self.daemon_client = daemon_client
        self.max_attempts = max_attempts

    async def generate(
        self,
        description: str,
        *,
        node_tree: dict[str, Any] | None = None,
        name: str = "gn_object",
        version: int = 1,
        material: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from shapeforge.gn import GNTreeSpec, GNValidationError

        if node_tree is not None:
            try:
                tree = GNTreeSpec.from_dict(node_tree)
                tree.version = version
                return await self._compile(tree, name, material=material)
            except (GNValidationError, ProceduralMaterialError) as exc:
                return {"success": False, "error": str(exc), "attempts": 1}

        if self.llm_client is None:
            raise GNGenerationError("node_tree is required when no LLM client is configured")
        if self.daemon_client is None:
            raise GNGenerationError("daemon_client is required to compile Geometry Nodes")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": description},
        ]
        last_error = "no attempt was made"
        for attempt in range(1, self.max_attempts + 1):
            response = await self.llm_client.chat_with_functions(messages, [], None)
            message = self._extract_message(response)
            raw = str(message.get("content", ""))
            try:
                payload = self._extract_json(raw)
                tree = GNTreeSpec.from_dict(payload)
                tree.version = version
                result = await self._compile(tree, name, material=material)
                result["attempts"] = attempt
                return result
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("GN attempt %s failed: %s", attempt, last_error)
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": f"The tree failed validation/compilation: {last_error}\nReturn corrected JSON only.",
                })

        return {"success": False, "error": last_error, "attempts": self.max_attempts}

    async def _compile(
        self,
        tree,
        name: str,
        material: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.daemon_client is None:
            raise GNGenerationError("daemon_client is required to compile Geometry Nodes")
        result = await self.daemon_client.call(
            "add_geometry_nodes",
            {
                "name": name,
                "node_tree": tree.to_dict(),
                "version": tree.version,
            },
        )
        object_id = result.get("object_id", name)
        payload = {
            "success": True,
            "object_id": object_id,
            "node_group": result.get("node_group"),
            "version": result.get("version", tree.version),
            "node_tree": tree.to_dict(),
        }
        if material is not None:
            spec = ProceduralMaterialSpec.from_value(material)
            material_result = await self.daemon_client.call(
                "add_procedural_material",
                {"material": spec.to_dict(), "object_name": object_id},
            )
            payload["material"] = material_result
            payload["material_spec"] = spec.to_dict()
        return payload

    @staticmethod
    def _extract_message(response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices") or []
        if not choices or not isinstance(choices[0].get("message"), dict):
            raise GNGenerationError("LLM response contains no message")
        return choices[0]["message"]

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any]:
        text = content.strip()
        if "```" in text:
            parts = text.split("```")
            if len(parts) >= 3:
                text = parts[1]
                if text.lstrip().lower().startswith("json"):
                    text = text.lstrip()[4:]
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise GNGenerationError("LLM response does not contain a JSON object")
        payload = json.loads(text[start : end + 1])
        if not isinstance(payload, dict):
            raise GNGenerationError("Geometry Nodes tree must be a JSON object")
        return payload

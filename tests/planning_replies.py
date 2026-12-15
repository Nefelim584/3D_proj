"""Project a flat test scene onto the independent model decisions that describe it."""

import asyncio
import json
from tempfile import TemporaryDirectory
from typing import Any

from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.session import SessionStore
from shapeforge.types import ExecutionContext, PipelineBranch


def run_planning(client: LLMClient, prompt: str) -> ExecutionContext:
    with TemporaryDirectory() as directory:
        orch = Orchestrator(llm_client=client, session_store=SessionStore(directory))
        return asyncio.run(orch.run(prompt, branch=PipelineBranch.ASSEMBLY, context={"stop_after": "plan"}))


def planning_reply(draft: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    node = messages[0]["content"].split(":", 1)[0].split()[1]
    request = json.loads(messages[1]["content"])
    if node.startswith("check_"):
        # The flat scene below is complete by construction, so its critics pass.
        return {"passed": True, "violated": []}
    if node == "intent":
        facts = []
        for part in draft["parts"]:
            if surface := part.get("surface"):
                key = "pattern" if surface["visible_pattern"] else "material"
                facts.append({"target": part["id"], key: surface["description"]})
            if part.get("detail"):
                facts.append({"target": part["id"], "feature": "requested relief"})
            if part.get("soft"):
                facts.append({"target": part["id"], "fabric": part["soft"]["kind"]})
        return {"object": draft["name"], "requirements": [{"id": f"r{i}", **r} for i, r in enumerate(facts)]}
    if node == "construction":
        return {"construction": "; ".join(p["purpose"] for p in draft["parts"])}
    if node == "children":
        # Preserve the scene's instance order: renderer labels follow it, and drafts
        # deliberately reverse instances to prove depth, not order, decides visibility.
        order = list(dict.fromkeys(item["part"] for item in draft["instances"]))
        by_id = {part["id"]: part for part in draft["parts"]}
        return {"children": [
            {"name": part_id, "role": by_id[part_id]["purpose"], "kind": "part",
             "count": sum(i["part"] == part_id for i in draft["instances"]),
             "copies": [i["id"] for i in draft["instances"] if i["part"] == part_id]}
            for part_id in order
        ]}
    if node == "envelope":
        return {"size_m": draft["size_m"]}
    if node == "connections":
        return {"root": draft["root"], "axis_relations": draft.get("axis_relations", []),
                "links": [{k: endpoint["instance"] for k, endpoint in j.items()} for j in draft["joints"]]}
    if node == "relations":
        # A flat scene says nothing about load transfer, and support is proven on
        # the solved poses, not asserted by the stand-in. Claim only that the two
        # pieces stay aligned; the dedicated blockout tests cover real support.
        parent, child = request["joint"]
        return {"relations": [{"kind": "aligned_with", "a": child["instance"],
                               "b": parent["instance"]}]}
    if node == "contact":
        joint = next(j for j in draft["joints"] if all(j[k]["instance"] == request[k]["instance"] for k in j))
        return {k: {"normal": v["normal"], "uv": v["uv"]} for k, v in joint.items()}
    design = next(p for p in draft["parts"] if p["id"] == request["design"]["id"])
    if node == "dimensions":
        return {"size_m": design["size_m"]}
    if node == "details":
        return {"detail": design["detail"]}
    if node == "soft":
        return design["soft"]
    raise AssertionError(node)

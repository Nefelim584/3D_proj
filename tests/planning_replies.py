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


def _share(draft: dict[str, Any], name: str, extent: list[float], total: int) -> list[float]:
    """The fraction of the parent's extent this scene's part actually occupies."""
    part = next((p for p in draft["parts"] if p["id"] == name), None)
    if part is None:
        return [round(1 / total, 6)] * 3
    return [round(min(size / limit, 1.0), 6) for size, limit in zip(part["size_m"], extent)]


def planning_reply(draft: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    system = messages[0]["content"]
    if system.startswith("Describe only what you can see"):
        # The independent reading: the scene is what the draft describes.
        return {"subject": draft["name"], "components": [p["purpose"] for p in draft["parts"]],
                "arrangement": "parts meet along their joints"}
    if system.startswith("You are given what the image was recognised as"):
        return {"matches": True, "discrepancies": [], "unobservable": []}
    node = system.split(":", 1)[0].split()[1]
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
    if node == "interface":
        # The scene already states which face each joint uses: read it back so the
        # interface and the contact cannot disagree, then check the engine enforces it.
        mine = request["design"]["id"]
        # A design's copies may meet the same neighbour on different faces (two pads
        # on opposite sides of a body), so collect every distinct face.
        faces: dict[str, set[str]] = {}
        for joint in draft["joints"]:
            for end, other in ((joint["a"], joint["b"]), (joint["b"], joint["a"])):
                part = next((i["part"] for i in draft["instances"] if i["id"] == end["instance"]), None)
                if part != mine:
                    continue
                other_part = next((i["part"] for i in draft["instances"]
                                   if i["id"] == other["instance"]), None)
                faces.setdefault(other_part or other["instance"], set()).add(end["normal"])
        size = request["design"]["size_m"]
        interfaces = []
        for other, normals in faces.items():
            # Mirrored copies of one design meet a neighbour on opposite faces, and
            # both anchors exist on the same part, so both faces are legal here.
            for normal in sorted(normals):
                index = "xyz".index(normal[1])
                area = [size[other_axis] for other_axis in range(3) if other_axis != index]
                interfaces.append({"node": other, "kind": "free_contact", "normal": normal,
                                   "area_m2": min(0.01, round(area[0] * area[1], 6))})
        return {"interfaces": interfaces}
    if node in ("shape_class", "shape_method"):
        # The flat scene's pieces are slabs and posts: rigid bodies built by
        # extrusion, whichever copy is asked. No numeric parameter here.
        if node == "shape_class":
            return {"kind": "rigid", "reason": "a machined solid with flat faces"}
        return {"method": "extrude", "reason": "the form is a constant cross-section"}
    if node == "proportions":
        # A child fills its parent when it is the only one, and identical copies
        # split it when several share the group. The engine turns shares into the
        # metres the scene already states, so the draft's sizes are reproduced.
        children = [child for child in request["children"] if child["name"] not in request["fixed"]]
        extent = request["group"]["size_m"]
        return {"proportions": [
            {"name": child["name"], "share": _share(draft, child["name"], extent, len(children))}
            for child in children
        ]}
    if node == "connections":
        return {"root": draft["root"], "axis_relations": draft.get("axis_relations", []),
                "links": [{k: endpoint["instance"] for k, endpoint in j.items()} for j in draft["joints"]]}
    if node == "relations":
        # A flat scene says nothing about load transfer, and support is proven on
        # the solved poses, not asserted by the stand-in. Claim only a shared
        # direction: these scenes stack pieces off one another's centre line (a
        # panel on a wider plank), so the stricter aligned_with would be false here.
        parent, child = request["joint"]
        return {"relations": [{"kind": "parallel", "a": child["instance"],
                               "b": parent["instance"]}]}
    if node == "contact":
        joint = next(j for j in draft["joints"] if all(j[k]["instance"] == request[k]["instance"] for k in j))
        return {k: {"normal": v["normal"], "uv": v["uv"]} for k, v in joint.items()}
    design = next(p for p in draft["parts"] if p["id"] == request["design"]["id"])
    if node == "dimensions":
        return {"size_m": design["size_m"]}
    if node == "details":
        # The need names what must become visible; the kind is a separate decision.
        return {"detail": [{key: item[key] for key in ("id", "purpose", "face", "priority", "depends_on")}
                           | {"effect": item.get("effect", item["purpose"])}
                           for item in design.get("detail", ())]}
    if node == "detail_method":
        return {"method": [{"id": item["id"], "kind": item["kind"], "reason": "the requested effect"}
                           for item in design.get("detail", ())]}
    if node == "soft":
        return design["soft"]
    raise AssertionError(node)

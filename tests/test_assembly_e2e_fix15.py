"""FIX-15: end-to-end verification across diverse objects, regressions, telemetry, and defect routing.

Separates three kinds of proof:
1. Fixed-scene checks (conformance + anonymized failure regressions from ``run-lc1i149s``).
2. End-to-end DAG execution and provider-free replay across six distinct object archetypes
   (bed, solid vase, table with repeated legs, lamp with angled joint, nested subassembly,
   and explicit-negation variant without a normally expected component).
3. Negative defect injection (missing component, inverted support, envelope overflow,
   color bleed to a neighbour) verifying each fault is detected by the right check and
   routed back to the exact owning node.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from shapeforge import cli
from shapeforge.assembly import AssemblyDraft
from shapeforge.assembly_acceptance import verify_assembly_acceptance
from shapeforge.assembly_agent import shared_material
from shapeforge.assembly_blockout import build_blockout, relation_checks
from shapeforge.assembly_export import build_scene_document, parse_scene_document
from shapeforge.assembly_form import check_primary_form, failing
from shapeforge.assembly_measurements import MeasuredAssemblyClient, ReplayAssemblyClient
from shapeforge.assembly_quality import AssemblyRequirements, evaluate_requirements
from shapeforge.assembly_repair import FailureKind
from shapeforge.composition import JointPlacement, compose
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.session import SessionStore
from shapeforge.types import PipelineBranch
from tests.planning_replies import planning_reply

_BENCH_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "run_assembly.py"
_BENCH_SPEC = importlib.util.spec_from_file_location("assembly_benchmark_fix15", _BENCH_PATH)
assert _BENCH_SPEC is not None and _BENCH_SPEC.loader is not None
_bench = importlib.util.module_from_spec(_BENCH_SPEC)
sys.modules[_BENCH_SPEC.name] = _bench
_BENCH_SPEC.loader.exec_module(_bench)

_UNIT_BOX_VERTS = [
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
]
_BOX_FACES = [
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
]
_ASYM_WEDGE_VERTS = [
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 0.35, 1], [0, 0.35, 1],
]


def _box_mesh(size: list[float]) -> dict[str, Any]:
    sx, sy, sz = size
    return {
        "method": "mesh",
        "vertices_m": [[vx * sx, vy * sy, vz * sz] for vx, vy, vz in _UNIT_BOX_VERTS],
        "faces": _BOX_FACES,
    }


def _revolve_vase() -> dict[str, Any]:
    return {
        "method": "procedural",
        "base": {
            "op": "revolve",
            "axis": "z",
            "segments": 24,
            "profile": [[0.28, 0.0], [0.5, 0.45], [0.22, 0.85], [0.3, 1.0]],
        },
    }


class ScenarioModel(LLMClient):
    """Scoped per-node stand-in recording every decision, token count, and call sequence."""

    model = "fix15-fixture"
    supports_json_schema = True

    def __init__(
        self,
        draft: dict[str, Any],
        materials: dict[str, dict[str, Any]],
        *,
        rolls: dict[str, float] | None = None,
        geometries: dict[str, dict[str, Any]] | None = None,
        forbidden: list[dict[str, str]] | None = None,
        nested_children: dict[str, list[dict[str, Any]]] | None = None,
        proportions_override: dict[str, list[dict[str, Any]]] | None = None,
        relations_override: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.draft = draft
        self.materials = materials
        self.rolls = rolls or {}
        self.geometries = geometries or {}
        self.forbidden = forbidden or []
        self.nested_children = nested_children or {}
        self.proportions_override = proportions_override or {}
        self.relations_override = relations_override or {}
        self.calls: list[str] = []

    def _reply(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [{"message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 18, "completion_tokens": 9},
        }

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
        *,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        system = messages[0]["content"]
        request = json.loads(messages[1]["content"])
        if system.startswith("A1 "):
            node = system.split(":", 1)[0].split()[1]
            self.calls.append(f"A1 {node}")
            if node == "intent":
                payload = planning_reply(self.draft, messages)
                if self.forbidden:
                    payload["forbidden"] = list(self.forbidden)
                return self._reply(payload)
            if node == "children" and self.nested_children:
                key = request.get("construction", "")
                if key in self.nested_children:
                    return self._reply({"children": self.nested_children[key]})
            if node == "proportions" and self.proportions_override:
                group_id = request.get("group", {}).get("id", "root")
                if group_id in self.proportions_override:
                    return self._reply({"proportions": self.proportions_override[group_id]})
            if node == "relations" and self.relations_override:
                first, second = request["joint"]
                pair = (first["instance"], second["instance"])
                if pair in self.relations_override:
                    return self._reply({"relations": self.relations_override[pair]})
            if node == "shape_class":
                part_id = request["design"]["id"]
                if part_id in self.geometries and self.geometries[part_id].get("method") == "procedural":
                    return self._reply({"kind": "revolved", "reason": "turned axisymmetric vessel"})
                return self._reply({"kind": "rigid", "reason": "flat solid body"})
            if node == "shape_method":
                part_id = request["design"]["id"]
                if part_id in self.geometries and self.geometries[part_id].get("method") == "procedural":
                    return self._reply({"method": "revolve", "reason": "turned profile around Z"})
                return self._reply({"method": "mesh", "reason": "direct box or carved polygon solid"})
            return self._reply(planning_reply(self.draft, messages))
        if system.startswith("Generate geometry"):
            part_id = request["part"]["id"]
            self.calls.append(f"geometry:{part_id}")
            geom = self.geometries.get(part_id) or {
                "method": "mesh", "vertices": _UNIT_BOX_VERTS, "faces": _BOX_FACES,
            }
            return self._reply({"part": part_id, **geom})
        if system.startswith("Place the already designed parts"):
            self.calls.append("composition")
            children = [
                item["child"]["instance"] if isinstance(item["child"], dict) else item["child"]
                for item in request.get("joints", ())
            ]
            return self._reply({
                "joints": [{"child": child, "roll_deg": self.rolls.get(child, 0.0)} for child in children],
            })
        part_id = request["part"]["id"]
        self.calls.append(f"material:{part_id}")
        return self._reply({"part": part_id, "material": self.materials[part_id]})


# ─── 1. Anonymized regression from run-lc1i149s ────────────────────────────


def test_anonymized_bed_regression_run_lc1i149s_is_caught_before_geometry() -> None:
    """Every defect from run-lc1i149s (oversize envelope, inverted legs, flat headboard) fails P0/P1."""
    # Anonymized recreation of the broken bed from run-lc1i149s:
    # planned 1.60 x 2.00 x 0.65 m, actual layout explodes to ~2.60 x 2.47 x 0.71 m,
    # legs sit above the beam, pillows near the floor, and the "asymmetric" headboard is a plain box.
    broken_draft = {
        "name": "double_bed",
        "size_m": [1.60, 2.00, 0.65],
        "root": "frame",
        "parts": [
            {"id": "frame", "purpose": "oak support frame", "size_m": [1.60, 2.00, 0.20], "up": "+z", "front": "-y"},
            {"id": "leg", "purpose": "support leg", "size_m": [0.06, 0.06, 0.25], "up": "+z", "front": "-y"},
            {"id": "headboard", "purpose": "asymmetric headboard panel", "size_m": [2.60, 0.10, 0.65],
             "up": "+z", "front": "-y"},
            {"id": "pillow", "purpose": "sleeping pillow", "size_m": [0.55, 0.35, 0.14], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "frame", "part": "frame"},
            {"id": "leg_1", "part": "leg"},
            {"id": "headboard", "part": "headboard"},
            {"id": "pillow_1", "part": "pillow"},
        ],
        "joints": [
            # Inverted leg: placed ON TOP (+z) of the frame instead of under it.
            {"a": {"instance": "frame", "normal": "+z", "uv": [0.1, 0.1]},
             "b": {"instance": "leg_1", "normal": "-z", "uv": [0.5, 0.5]}},
            # Oversized headboard extends well past 1.60 m width and 2.00 m depth.
            {"a": {"instance": "frame", "normal": "+y", "uv": [0.5, 0.5]},
             "b": {"instance": "headboard", "normal": "-y", "uv": [0.5, 0.5]}},
            # Pillow placed underneath (-z) the frame near the floor.
            {"a": {"instance": "frame", "normal": "-z", "uv": [0.5, 0.8]},
             "b": {"instance": "pillow_1", "normal": "+z", "uv": [0.5, 0.5]}},
        ],
    }
    plan = AssemblyDraft.model_validate(broken_draft).to_plan()

    # 1) Blockout proves the envelope overflow (2.60m vs 1.60m) before any geometry call.
    blockout = build_blockout(plan, envelope_tolerance_m=0.02)
    assert not blockout.verdict.accepted
    assert any("envelope" in item.check for item in blockout.conflicts if item.severity == "proven")

    # 2) Directed spatial relations catch both the inverted leg (frame must be supported_by leg)
    #    and the floor-level pillow (pillow must be supported_by frame).
    rel_failures = relation_checks(plan, [
        {"kind": "supported_by", "a": "frame", "b": "leg_1"},
        {"kind": "supported_by", "a": "pillow_1", "b": "frame"},
    ])
    failed_nodes = {(item.node, item.other) for item in rel_failures}
    assert ("frame", "leg_1") in failed_nodes
    assert ("pillow_1", "frame") in failed_nodes

    # 3) FIX-10 primary form check catches two plain rectangular bars masquerading as an asymmetric headboard.
    headboard_spec = broken_draft["parts"][2]
    form_checks = check_primary_form(headboard_spec, _box_mesh(headboard_spec["size_m"]), asymmetry_needed=True)
    assert [item.name for item in failing(form_checks)] == ["asymmetry"]


# ─── 2. Six-archetype end-to-end matrix + replay proof ─────────────────────


def _archetypes() -> list[tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
    bed_draft = {
        "name": "double_bed",
        "size_m": [1.60, 2.00, 0.90],
        "root": "frame",
        "parts": [
            {"id": "frame", "purpose": "oak bed frame", "size_m": [1.60, 1.90, 0.30], "up": "+z", "front": "-y",
             "surface": {"description": "oak wood", "visible_pattern": False}},
            {"id": "headboard", "purpose": "asymmetric oak headboard", "size_m": [1.60, 0.08, 0.85],
             "up": "+z", "front": "-y", "surface": {"description": "oak wood", "visible_pattern": False}},
            {"id": "duvet", "purpose": "red duvet blanket", "size_m": [1.50, 1.30, 0.08], "up": "+z", "front": "-y",
             "surface": {"description": "red fabric", "visible_pattern": False}},
            {"id": "pillow", "purpose": "sleeping pillow", "size_m": [0.55, 0.35, 0.12], "up": "+z", "front": "-y",
             "surface": {"description": "white cotton", "visible_pattern": False}},
        ],
        "instances": [
            {"id": "frame", "part": "frame"},
            {"id": "headboard", "part": "headboard"},
            {"id": "duvet", "part": "duvet"},
            {"id": "pillow_1", "part": "pillow"},
            {"id": "pillow_2", "part": "pillow"},
        ],
        "joints": [
            {"a": {"instance": "frame", "normal": "+y", "uv": [0.5, 0.5]},
             "b": {"instance": "headboard", "normal": "-y", "uv": [0.5, 0.3]}},
            {"a": {"instance": "frame", "normal": "+z", "uv": [0.5, 0.35]},
             "b": {"instance": "duvet", "normal": "-z", "uv": [0.5, 0.5]}},
            {"a": {"instance": "frame", "normal": "+z", "uv": [0.28, 0.85]},
             "b": {"instance": "pillow_1", "normal": "-z", "uv": [0.5, 0.5]}},
            {"a": {"instance": "frame", "normal": "+z", "uv": [0.72, 0.85]},
             "b": {"instance": "pillow_2", "normal": "-z", "uv": [0.5, 0.5]}},
        ],
    }
    vase_draft = {
        "name": "vase",
        "size_m": [0.18, 0.18, 0.32],
        "root": "vase",
        "parts": [{"id": "vase", "purpose": "solid ceramic vase", "size_m": [0.18, 0.18, 0.32],
                   "up": "+z", "front": "-y"}],
        "instances": [{"id": "vase", "part": "vase"}],
        "joints": [],
    }
    table_draft = {
        "name": "table",
        "size_m": [1.20, 0.70, 0.75],
        "root": "top",
        "parts": [
            {"id": "top", "purpose": "tabletop slab", "size_m": [1.20, 0.70, 0.05], "up": "+z", "front": "-y"},
            {"id": "leg", "purpose": "vertical table leg", "size_m": [0.05, 0.05, 0.70], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "top", "part": "top"},
            *({"id": f"leg_{i}", "part": "leg"} for i in range(1, 5)),
        ],
        "joints": [
            {"a": {"instance": "top", "normal": "-z", "uv": [u, v]},
             "b": {"instance": f"leg_{i}", "normal": "+z", "uv": [0.5, 0.5]}}
            for i, (u, v) in enumerate([(0.08, 0.12), (0.92, 0.12), (0.08, 0.88), (0.92, 0.88)], start=1)
        ],
    }
    lamp_draft = {
        "name": "desk_lamp",
        "size_m": [0.35, 0.35, 0.55],
        "root": "base",
        "parts": [
            {"id": "base", "purpose": "weighted lamp base", "size_m": [0.16, 0.16, 0.03], "up": "+z", "front": "-y"},
            {"id": "arm", "purpose": "tilted hinged arm", "size_m": [0.03, 0.03, 0.32], "up": "+z", "front": "-y"},
            {"id": "shade", "purpose": "lamp shade", "size_m": [0.14, 0.14, 0.12], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "base", "part": "base"},
            {"id": "arm", "part": "arm"},
            {"id": "shade", "part": "shade"},
        ],
        "joints": [
            {"a": {"instance": "base", "normal": "+z", "uv": [0.5, 0.5]},
             "b": {"instance": "arm", "normal": "-z", "uv": [0.5, 0.5]}},
            {"a": {"instance": "arm", "normal": "+z", "uv": [0.5, 0.5]},
             "b": {"instance": "shade", "normal": "-z", "uv": [0.5, 0.5]}},
        ],
    }
    nested_draft = {
        "name": "cabinet",
        "size_m": [0.80, 0.90, 0.90],
        "root": "body",
        "parts": [
            {"id": "body", "purpose": "outer wooden cabinet", "size_m": [0.80, 0.45, 0.85], "up": "+z", "front": "-y"},
            {"id": "storage_drawer", "purpose": "pull drawer", "size_m": [0.72, 0.40, 0.20], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "body", "part": "body"},
            {"id": "storage_drawer_1", "part": "storage_drawer"},
            {"id": "storage_drawer_2", "part": "storage_drawer"},
        ],
        "joints": [
            {"a": {"instance": "body", "normal": "-y", "uv": [0.5, z]},
             "b": {"instance": f"storage_drawer_{i}", "normal": "+y", "uv": [0.5, 0.5]}}
            for i, z in enumerate((0.25, 0.75), start=1)
        ],
    }
    negation_draft = {
        "name": "bed_frame",
        "size_m": [1.60, 2.00, 0.45],
        "root": "frame",
        "parts": [
            {"id": "frame", "purpose": "wooden bed frame without mattress", "size_m": [1.60, 2.00, 0.20],
             "up": "+z", "front": "-y"},
            {"id": "leg", "purpose": "corner support leg", "size_m": [0.06, 0.06, 0.25], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "frame", "part": "frame"},
            {"id": "leg_1", "part": "leg"},
            {"id": "leg_2", "part": "leg"},
        ],
        "joints": [
            {"a": {"instance": "frame", "normal": "-z", "uv": [u, 0.5]},
             "b": {"instance": f"leg_{i}", "normal": "+z", "uv": [0.5, 0.5]}}
            for i, u in enumerate((0.1, 0.9), start=1)
        ],
    }
    return [
        (
            "bed",
            "Double bed in oak, red duvet, two pillows, asymmetric headboard",
            bed_draft,
            {
                "frame": {"base_color": "#8a623c", "roughness": 0.6, "metallic": 0.0},
                "headboard": {"base_color": "#8a623c", "roughness": 0.6, "metallic": 0.0},
                "duvet": {"base_color": "#b02030", "roughness": 0.85, "metallic": 0.0},
                "pillow": {"base_color": "#f2efe9", "roughness": 0.9, "metallic": 0.0},
            },
            {
                "geometries": {"headboard": {"method": "mesh", "vertices": _ASYM_WEDGE_VERTS, "faces": _BOX_FACES}},
                "expect_design_reuse": ("pillow", 2, 1),
            },
        ),
        (
            "solid_vase",
            "A single solid ceramic vase",
            vase_draft,
            {"vase": {"base_color": "#d6cfc2", "roughness": 0.35, "metallic": 0.0}},
            {"geometries": {"vase": _revolve_vase()}, "expect_single_part": True},
        ),
        (
            "table_four_legs",
            "A wooden dining table with four identical legs",
            table_draft,
            {
                "top": {"base_color": "#7b5636", "roughness": 0.55, "metallic": 0.0},
                "leg": {"base_color": "#7b5636", "roughness": 0.55, "metallic": 0.0},
            },
            {"expect_design_reuse": ("leg", 4, 1)},
        ),
        (
            "angled_lamp",
            "A desk lamp with an angled hinged arm and shade",
            lamp_draft,
            {
                "base": {"base_color": "#26282b", "roughness": 0.4, "metallic": 0.7},
                "arm": {"base_color": "#26282b", "roughness": 0.4, "metallic": 0.7},
                "shade": {"base_color": "#e9e3d5", "roughness": 0.6, "metallic": 0.0},
            },
            {"rolls": {"arm": 30.0, "shade": -15.0}},
        ),
        (
            "nested_cabinet",
            "A wooden cabinet with a nested drawer group",
            nested_draft,
            {
                "body": {"base_color": "#845b38", "roughness": 0.55, "metallic": 0.0},
                "storage_drawer": {"base_color": "#966b43", "roughness": 0.55, "metallic": 0.0},
            },
            {
                "nested_children": {
                    "; ".join(p["purpose"] for p in nested_draft["parts"]): [
                        {"name": "body", "role": "outer wooden cabinet", "kind": "part", "count": 1},
                        {"name": "storage", "role": "nested drawer unit", "kind": "group", "count": 1},
                    ],
                    "nested drawer unit": [
                        {"name": "drawer", "role": "pull drawer", "kind": "part", "count": 2},
                    ],
                },
                "proportions_override": {
                    "root": [
                        {"name": "body", "share": [1.0, 0.5, 0.944444]},
                        {"name": "storage", "share": [0.9, 0.444444, 0.444444]},
                    ],
                    "storage": [
                        {"name": "drawer", "share": [1.0, 1.0, 0.5]},
                    ],
                },
                "expect_design_reuse": ("storage_drawer", 2, 1),
            },
        ),
        (
            "bed_without_mattress",
            "A wooden bed frame without mattress",
            negation_draft,
            {
                "frame": {"base_color": "#8a623c", "roughness": 0.6, "metallic": 0.0},
                "leg": {"base_color": "#8a623c", "roughness": 0.6, "metallic": 0.0},
            },
            {
                "forbidden": [{"target": "bed_frame", "excludes": "mattress"}],
                "expect_absent": "mattress",
            },
        ),
    ]


@pytest.mark.parametrize("name,prompt,draft,materials,opts", _archetypes(), ids=[a[0] for a in _archetypes()])
def test_diverse_object_matrix_records_chain_and_replays_without_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    prompt: str,
    draft: dict[str, Any],
    materials: dict[str, dict[str, Any]],
    opts: dict[str, Any],
) -> None:
    """FIX-15 items 1-3 & completion criterion: 6 archetypes + exact replay + traceability chain."""
    monkeypatch.chdir(tmp_path)
    model = ScenarioModel(
        draft,
        materials,
        rolls=opts.get("rolls"),
        geometries=opts.get("geometries"),
        forbidden=opts.get("forbidden"),
        nested_children=opts.get("nested_children"),
        proportions_override=opts.get("proportions_override"),
    )
    meter = MeasuredAssemblyClient(model, capture=True)
    result = asyncio.run(Orchestrator(
        llm_client=meter, session_store=SessionStore(tmp_path / "sessions"),
    ).run(prompt, branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"}))
    assert "error" not in result.metadata, f"{name}: {result.metadata.get('error')}"

    report = cli._build_assembly_report(prompt, result, tmp_path, stage="compose")
    # Completion criterion: every accepted plan shows requirement -> decision -> measurement.
    assert verify_assembly_acceptance(report)["status"] == "ok"
    assert report["plan"]["parts"]
    assert report["nodes"]
    # No monolithic planning prompt redesigned the whole object in one call.
    a1_calls = [call for call in model.calls if call.startswith("A1 ")]
    assert {"A1 intent", "A1 construction", "A1 children", "A1 envelope"} <= set(a1_calls)

    # Archetype-specific invariants:
    if opts.get("expect_single_part"):
        assert len(report["plan"]["parts"]) == 1 and len(report["plan"]["instances"]) == 1
    if reuse := opts.get("expect_design_reuse"):
        design_id, inst_count, geom_calls = reuse
        assert sum(i["part"] == design_id for i in report["plan"]["instances"]) == inst_count
        assert model.calls.count(f"geometry:{design_id}") == geom_calls
    if absent := opts.get("expect_absent"):
        assert all(absent not in p["id"] for p in report["plan"]["parts"])
        assert all(absent not in i["id"] for i in report["plan"]["instances"])
        intent = result.get_artifact(f"{result.session_id}_a1_intent_root")
        assert any(item["excludes"] == absent for item in intent["forbidden"])
    if rolls := opts.get("rolls"):
        placed = {j["child"]: j["roll_deg"] for j in report["composition"]["settings"]["joints"]}
        for child, deg in rolls.items():
            assert placed[child] == pytest.approx(deg)

    # Per-scenario evidence & telemetry capture (Item 3).
    evidence = _bench._scenario_evidence(report)
    assert evidence["observed_features"]["parts"] == [p["id"] for p in report["plan"]["parts"]]
    assert evidence["return_reasons"] == []

    # Exact replay without a live provider (Item 1: separate replay evidence).
    replay_path = tmp_path / f"{name}_replay.json"
    meter.save_replay(replay_path)
    replay_client = ReplayAssemblyClient(replay_path)
    replayed = asyncio.run(Orchestrator(
        llm_client=replay_client, session_store=SessionStore(tmp_path / "replay_sessions"),
    ).run(prompt, branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"}))
    replay_client.require_complete()
    assert replayed.get_artifact(f"{replayed.session_id}_planner")["assembly_plan"] == report["plan"]


# ─── 3. Negative defect injection & owner routing (Item 4) ─────────────────


def test_defect_missing_component_detected_by_critic_and_routed_to_children(tmp_path: Path) -> None:
    """Removing a required component is caught by check_children before sizing and routed to children."""
    from tests.test_assembly_planning import (
        _DESCRIPTION,
        _GROUP,
        _LINKS,
        _REPLY_INTENT,
        _ROOT,
        _SIZE,
        Decisions,
        _contact,
    )

    missing_frame = {"children": [{"name": "plate", "role": "plate", "kind": "part", "count": 1}]}

    class MissingComponentModel(Decisions):
        def __init__(self) -> None:
            super().__init__(
                _REPLY_INTENT, _DESCRIPTION, missing_frame, _GROUP, _SIZE, _LINKS,
                {"size_m": [.1, .2, .9]}, {"size_m": [1, .2, .1]}, _contact(.1), _contact(.9),
            )

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 check_children:"):
                has_frame = any(c.get("name") == "frame" for c in payload.get("children", ()))
                return {"choices": [{"message": {"content": json.dumps(
                    {"passed": True, "violated": []} if has_frame
                    else {"passed": False, "violated": ["r1"], "discrepancy": "support frame removed"},
                )}}]}
            if system.startswith("A1 children:") and "repair" in payload:
                return {"choices": [{"message": {"content": json.dumps(_ROOT)}}]}
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    result = asyncio.run(Orchestrator(
        llm_client=MissingComponentModel(), session_store=SessionStore(tmp_path),
    ).run("Stand", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose", "stop_after": "plan"}))
    assert "error" not in result.metadata, result.metadata.get("error")
    rounds = result.metadata["assembly_repair"]["rounds"]
    assert rounds[0]["route"]["source"] == "check_children"
    assert rounds[0]["route"]["target"] == "children"
    assert rounds[0]["route"]["failure_kind"] == FailureKind.REQUIREMENT_CONFLICT.value
    assert rounds[1]["route"]["verified_previous_source"] == "check_children"


def test_defect_inverted_support_detected_by_relations_and_routed_to_relations_contact(tmp_path: Path) -> None:
    """Inverting a support (leg above top) is caught by relation_checks and routed to relations/contact."""
    inverted = {
        "name": "stand",
        "size_m": [0.6, 0.4, 0.5],
        "root": "top",
        "parts": [
            {"id": "top", "purpose": "top slab", "size_m": [0.6, 0.4, 0.05], "up": "+z", "front": "-y"},
            {"id": "leg", "purpose": "support pedestal", "size_m": [0.45, 0.30, 0.40], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "top", "part": "top"}, {"id": "leg", "part": "leg"}],
        "joints": [
            # Inverted: leg attached to +z (above top) instead of -z (below top).
            {"a": {"instance": "top", "normal": "+z", "uv": [0.5, 0.5]},
             "b": {"instance": "leg", "normal": "-z", "uv": [0.5, 0.5]}},
        ],
    }
    fixed = deepcopy(inverted)
    fixed["joints"][0] = {
        "a": {"instance": "top", "normal": "-z", "uv": [0.5, 0.5]},
        "b": {"instance": "leg", "normal": "+z", "uv": [0.5, 0.5]},
    }

    class InvertedSupportModel(ScenarioModel):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith(("A1 interface:", "A1 contact:")) and "repair" in payload:
                self.draft = fixed
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    model = InvertedSupportModel(
        inverted,
        {"top": {"base_color": "#806040", "roughness": 0.6, "metallic": 0.0},
         "leg": {"base_color": "#806040", "roughness": 0.6, "metallic": 0.0}},
        relations_override={("top", "leg"): [{"kind": "supported_by", "a": "top", "b": "leg", "overlap": 0.5}]},
    )
    result = asyncio.run(Orchestrator(
        llm_client=model, session_store=SessionStore(tmp_path),
    ).run("Stand", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"}))
    assert "error" not in result.metadata, result.metadata.get("error")
    rounds = result.metadata["assembly_repair"]["rounds"]
    assert rounds[0]["route"]["source"] == "relations"
    assert rounds[0]["route"]["target"] == "relations/contact"
    assert rounds[0]["route"]["failure_kind"] == FailureKind.UNPLACEABLE.value
    # No geometry was built in the rejected round 1.
    assert rounds[0]["geometry"] == {}


def test_defect_envelope_overflow_detected_by_blockout_and_routed_to_envelope_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Violating the declared envelope stops at blockout (0 geometry calls) and routes to envelope/dimensions."""
    monkeypatch.chdir(tmp_path)
    # Two stacked parts (0.08m + 0.08m = 0.16m) exceed the planned 0.10m Z envelope.
    overflow = {
        "name": "plaque",
        "size_m": [0.40, 0.30, 0.10],
        "root": "base",
        "parts": [
            {"id": "base", "purpose": "supporting base", "size_m": [0.40, 0.30, 0.08], "up": "+z", "front": "-y"},
            {"id": "top", "purpose": "top panel", "size_m": [0.35, 0.25, 0.08], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "base", "part": "base"}, {"id": "top", "part": "top"}],
        "joints": [
            {"a": {"instance": "base", "normal": "+z", "uv": [0.5, 0.5]},
             "b": {"instance": "top", "normal": "-z", "uv": [0.5, 0.5]}},
        ],
    }
    fixed = deepcopy(overflow)
    fixed["size_m"] = [0.40, 0.30, 0.18]

    class OverflowModel(ScenarioModel):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 envelope:") and "repair" in payload:
                self.draft = fixed
                return self._reply({"size_m": [0.40, 0.30, 0.18]})
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    model = OverflowModel(
        overflow,
        {"base": {"base_color": "#776655", "roughness": 0.6, "metallic": 0.0},
         "top": {"base_color": "#445566", "roughness": 0.5, "metallic": 0.0}},
    )
    result = asyncio.run(Orchestrator(
        llm_client=model, session_store=SessionStore(tmp_path),
    ).run("Plaque", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"}))
    assert "error" not in result.metadata, result.metadata.get("error")
    rounds = result.metadata["assembly_repair"]["rounds"]
    assert rounds[0]["route"]["source"] == "envelope"
    assert rounds[0]["route"]["target"] == "envelope/dimensions"
    assert rounds[0]["geometry"] == {} and rounds[0]["materials"] == {}
    assert rounds[1]["route"]["verified_previous_source"] == "envelope"


def test_defect_composed_envelope_overflow_after_possible_blockout_routes_to_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An overflow deferred by blockout as roll-movable must still fail after A4 compose if rolls don't fix it."""
    monkeypatch.chdir(tmp_path)
    # Off-center side joint along +x: rolling about X can swing arm in Z, so blockout marks
    # Z overflow (0.178m vs 0.14m) as possible, but even after roll the composed scene overflows Z.
    overflow = {
        "name": "bracket",
        "size_m": [0.18, 0.10, 0.14],
        "root": "body",
        "parts": [
            {"id": "body", "purpose": "main block", "size_m": [0.10, 0.10, 0.10], "up": "+z", "front": "-y"},
            {"id": "arm", "purpose": "offset arm", "size_m": [0.08, 0.04, 0.16], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "body", "part": "body"}, {"id": "arm", "part": "arm"}],
        "joints": [
            {"a": {"instance": "body", "normal": "+x", "uv": [0.5, 0.5]},
             "b": {"instance": "arm", "normal": "-x", "uv": [0.5, 0.2]}},
        ],
    }
    fixed = deepcopy(overflow)
    fixed["size_m"] = [0.18, 0.10, 0.20]

    class PostRollOverflowModel(ScenarioModel):
        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            if system.startswith("A1 envelope:") and "repair" in payload:
                self.draft = fixed
                return self._reply({"size_m": [0.18, 0.10, 0.20]})
            if system.startswith("Place the already designed parts"):
                return self._reply({"joints": [{"child": "arm", "roll_deg": 0}]})
            return await super().chat_with_functions(
                messages, functions, function_call, response_format=response_format,
            )

    model = PostRollOverflowModel(
        overflow,
        {"body": {"base_color": "#776655", "roughness": 0.6, "metallic": 0.0},
         "arm": {"base_color": "#445566", "roughness": 0.5, "metallic": 0.0}},
    )
    result = asyncio.run(Orchestrator(
        llm_client=model, session_store=SessionStore(tmp_path),
    ).run("Bracket", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"}))
    assert "error" not in result.metadata, result.metadata.get("error")
    rounds = result.metadata["assembly_repair"]["rounds"]
    assert rounds[0]["route"]["source"] == "envelope"
    assert rounds[0]["route"]["target"] == "envelope/dimensions"
    assert "composition exceeded the planned envelope" in rounds[0]["route"]["reason"] or (
        "composed scene on z spans" in rounds[0]["route"]["reason"]
    )
    assert rounds[1]["route"]["verified_previous_source"] == "envelope"


def test_defect_color_bleed_to_neighbour_is_rejected_and_blender_file_cannot_bypass_acceptance() -> None:
    """Transferring red duvet color onto a neighbour pillow fails surface conformance and cannot be accepted."""
    draft = {
        "name": "bed_pair",
        "size_m": [1.5, 1.5, 0.4],
        "root": "duvet",
        "parts": [
            {"id": "duvet", "purpose": "red duvet", "size_m": [1.4, 1.0, 0.1], "up": "+z", "front": "-y",
             "surface": {"description": "red fabric", "visible_pattern": False}},
            {"id": "pillow", "purpose": "white pillow", "size_m": [0.5, 0.3, 0.12], "up": "+z", "front": "-y",
             "surface": {"description": "white cotton", "visible_pattern": False}},
        ],
        "instances": [{"id": "duvet", "part": "duvet"}, {"id": "pillow", "part": "pillow"}],
        "joints": [
            {"a": {"instance": "duvet", "normal": "+y", "uv": [0.5, 0.5]},
             "b": {"instance": "pillow", "normal": "-y", "uv": [0.5, 0.5]}},
        ],
    }
    # Surface isolation: pillow never shares the red duvet's material.
    assert shared_material(draft["parts"][1], draft["parts"]) is None

    # Inject color bleed: paint pillow red (#c02020) instead of white (#f0f0f0).
    plan = AssemblyDraft.model_validate(draft).to_plan()
    plan_doc = plan.model_dump(mode="json")
    geoms = {p["id"]: _box_mesh(p["size_m"]) for p in draft["parts"]}
    scene = parse_scene_document(build_scene_document(
        "Red duvet and white pillow",
        plan_doc,
        [{"part_id": pid, "geometry": mesh} for pid, mesh in geoms.items()],
        [
            {"part_id": "duvet", "material": {"base_color": "#c02020", "roughness": 0.8, "metallic": 0.0}},
            {"part_id": "pillow", "material": {"base_color": "#c02020", "roughness": 0.8, "metallic": 0.0}},
        ],
        compose(plan, (JointPlacement("pillow", 0.0),), geoms).to_dict(),
    ))
    reqs = AssemblyRequirements.model_validate({
        "schema_version": 1,
        "checks": [
            {"id": "duvet-red", "kind": "surface", "part": "duvet", "base_color": "#c02020", "rgb_tolerance": 25},
            {"id": "pillow-white", "kind": "surface", "part": "pillow", "base_color": "#f2f2f2", "rgb_tolerance": 25},
        ],
    })
    verdict = evaluate_requirements(scene, reqs)
    assert verdict["status"] == "failed"
    failed_checks = [item["id"] for item in verdict["checks"] if item["status"] == "failed"]
    assert failed_checks == ["pillow-white"]

    # Completion criterion: a written GLB file never overrides failed conformance or unverified visuals.
    from shapeforge.assembly_publication import _publication_status

    base_report = {
        "status": "ok",
        "acceptance": {"status": "ok"},
        "export": {"status": "ok"},
        "brief_validation": {"status": "unverified", "mandatory": False},
        "conformance": {"status": verdict["status"]},
        "scene": {"status": "unverified", "requested": True},
    }
    assert _publication_status(base_report) == "rejected"
    assert _publication_status({**base_report, "conformance": {"status": "ok"}}) == "unverified"
    assert _publication_status({
        **base_report, "conformance": {"status": "ok"}, "scene": {"status": "approved", "requested": True},
    }) == "accepted"


# ─── 4. Telemetry & baseline comparison under identical settings (Item 3) ──


def test_baseline_comparison_checks_identical_settings_and_catches_regressions() -> None:
    base_row = {
        "id": "table-four-legs",
        "seed": 42,
        "status": "verified_offline",
        "configuration": {"replay_sha256": "abc123"},
        "metrics": {
            "elapsed_s": 1.0, "model_calls": 18, "retry_calls": 0, "decisions": 14,
            "reused_nodes": 2, "prompt_tokens": 1200, "completion_tokens": 300,
        },
        "observed_features": {"parts": ["top", "leg"], "instances": ["top", "leg_1", "leg_2", "leg_3", "leg_4"]},
        "violations": [],
        "return_reasons": [],
    }
    baseline = {
        "schema_version": 2, "mode": "replay", "corpus_sha256": "c1", "seeds": [42],
        "split": "development", "export": False,
        "summary": _bench._aggregate([base_row]),
        "rows": [base_row],
    }
    improved_row = {**base_row, "metrics": {**base_row["metrics"], "model_calls": 16, "elapsed_s": 0.9}}
    improved = {**baseline, "summary": _bench._aggregate([improved_row]), "rows": [improved_row]}
    assert _bench._compare(improved, baseline) == []

    regressed_row = {**base_row, "metrics": {**base_row["metrics"], "model_calls": 30}}
    regressed = {**baseline, "summary": _bench._aggregate([regressed_row]), "rows": [regressed_row]}
    assert any("median_model_calls" in issue for issue in _bench._compare(regressed, baseline))

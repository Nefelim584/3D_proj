"""F22 unit, contract, budget, physical-audit, LLM-layer and rebuild tests."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from shapeforge.assembly_agent import generate_layered_material
from shapeforge.assembly_export import parse_scene_document
from shapeforge.assembly_scene_file import pack_scene, unpack_scene
from shapeforge.llm_clients import LLMClient
from shapeforge.material_graph import (
    BAKE_OUTPUT_SPECS,
    MAX_COATINGS,
    MAX_GRAPH_NODES,
    MAX_PROCEDURAL_SAMPLES,
    CoatingLayer,
    GraphLink,
    GraphNode,
    MaskSpec,
    MaterialGraphError,
    MaterialRecipe,
    RegionAssignment,
    SubstrateLayer,
    VariationSpec,
    compile_material_recipe,
    layered_material_schema,
    load_material_sidecar,
    parse_material_graph,
    parse_material_recipe,
    part_material_to_graph,
    recipe_from_llm_layers,
    save_material_sidecar,
    validate_material_graph,
    validate_physical_consistency,
)
from shapeforge.part_materials import Bands, MaterialCoordinates, Noise, PartMaterial, PartTexture, Weave
from tests.test_assembly_compose import _document


def _painted_wood_recipe() -> MaterialRecipe:
    return MaterialRecipe(
        id="painted_oak",
        substrate=SubstrateLayer(
            kind="wood",
            base_color="#8a5a32",
            secondary_color="#5c381a",
            roughness=0.6,
            secondary_roughness=0.72,
            metallic=0.0,
            pattern="wood_grain",
            scale_m=(0.04, 0.04, 0.25),
            axis="z",
            distortion=0.35,
            relief_m=0.0015,
        ),
        coatings=(
            CoatingLayer(
                id="primer",
                kind="primer",
                color="#d8d4cc",
                roughness=0.65,
                metallic=0.0,
                opacity=0.85,
            ),
            CoatingLayer(
                id="paint",
                kind="paint",
                color="#b02828",
                roughness=0.45,
                metallic=0.0,
                opacity=0.85,
                mask=MaskSpec(kind="noise", scale_m=(0.12, 0.12, 0.12), threshold=0.35, strength=0.9),
            ),
            CoatingLayer(
                id="varnish",
                kind="varnish",
                roughness=0.18,
                coat_weight=0.8,
                ior=1.52,
            ),
        ),
        require_visible_pattern=True,
    )


def _bare_metal_recipe() -> MaterialRecipe:
    return MaterialRecipe(
        id="brushed_steel",
        substrate=SubstrateLayer(
            kind="metal",
            base_color="#b8bcc2",
            secondary_color="#949aa3",
            roughness=0.22,
            secondary_roughness=0.34,
            metallic=0.95,
            pattern="brushed_metal",
            scale_m=(0.03, 0.03, 0.03),
            axis="x",
            relief_m=0.0005,
        ),
        require_visible_pattern=True,
    )


def _woven_fabric_recipe() -> MaterialRecipe:
    return MaterialRecipe(
        id="linen_weave",
        substrate=SubstrateLayer(
            kind="fabric",
            base_color="#c8bfa8",
            secondary_color="#9e947d",
            roughness=0.86,
            secondary_roughness=0.94,
            metallic=0.0,
            pattern="weave",
            scale_m=(0.006, 0.006, 0.006),
            axis="z",
            relief_m=0.001,
        ),
        require_visible_pattern=True,
    )


# ─── 1. Acceptance: painted wood, bare metal & fabric have distinct structures ─


def test_painted_wood_bare_metal_and_fabric_compile_to_distinct_graph_structures() -> None:
    wood_g = compile_material_recipe(_painted_wood_recipe())
    metal_g = compile_material_recipe(_bare_metal_recipe())
    fabric_g = compile_material_recipe(_woven_fabric_recipe())

    for graph in (wood_g, metal_g, fabric_g):
        audit = validate_physical_consistency(graph, require_visible_pattern=True)
        assert audit.passed is True, audit.violations
        assert graph.needs_bake_textures is True

    wood_types = {n.type for n in wood_g.nodes_in_layer("substrate")}
    metal_types = {n.type for n in metal_g.nodes_in_layer("substrate")}
    fabric_node_ids = {n.id for n in fabric_g.nodes_in_layer("substrate")}

    assert "Wave" in wood_types
    assert "Noise" in metal_types and "Wave" not in metal_types
    assert {"sub_weave_warp", "sub_weave_weft", "sub_weave_interlace"} <= fabric_node_ids
    # Painted wood carries clearcoat links to PrincipledBSDF; bare metal and fabric do not.
    assert any(lnk.to_socket == "Coat Weight" for lnk in wood_g.links)
    assert not any(lnk.to_socket == "Coat Weight" for lnk in metal_g.links)
    assert not any(lnk.to_socket == "Coat Weight" for lnk in fabric_g.links)


# ─── 2. Acceptance: editing varnish never regenerates or alters substrate ───


def test_updating_varnish_does_not_regenerate_or_alter_substrate_layer() -> None:
    base_recipe = _painted_wood_recipe()
    updated_recipe = base_recipe.with_coating_updated("varnish", roughness=0.08, coat_weight=1.0)

    g1 = compile_material_recipe(base_recipe)
    g2 = compile_material_recipe(updated_recipe)

    assert base_recipe.substrate.digest() == updated_recipe.substrate.digest()
    assert g1.layer_digests["substrate"] == g2.layer_digests["substrate"]
    assert g1.layer_digests["coating:paint"] == g2.layer_digests["coating:paint"]
    assert g1.layer_digests["coating:varnish"] != g2.layer_digests["coating:varnish"]
    assert [n.to_dict() for n in g1.nodes_in_layer("substrate")] == [
        n.to_dict() for n in g2.nodes_in_layer("substrate")
    ]
    assert [n.to_dict() for n in g1.nodes_in_layer("coating:paint")] == [
        n.to_dict() for n in g2.nodes_in_layer("coating:paint")
    ]
    varnish_inp_1 = next(i for i in g1.inputs if i.name == "varnish Coat Roughness")
    varnish_inp_2 = next(i for i in g2.inputs if i.name == "varnish Coat Roughness")
    assert varnish_inp_1.default == pytest.approx(0.18)
    assert varnish_inp_2.default == pytest.approx(0.08)


# ─── 3. Acceptance: disconnected pattern node does not count as visible ─────


def test_disconnected_pattern_and_dead_mask_fail_physical_consistency_audit() -> None:
    uniform_recipe = MaterialRecipe(
        id="plain_box",
        substrate=SubstrateLayer(
            kind="wood", base_color="#8a5a32", roughness=0.6, metallic=0.0, pattern="uniform",
        ),
        require_visible_pattern=True,
    )
    uniform_graph = compile_material_recipe(uniform_recipe)
    # Inject a disconnected Noise node that never connects to PrincipledBSDF.
    bogus_graph = replace(
        uniform_graph,
        nodes=(
            *uniform_graph.nodes,
            GraphNode("dead_noise", "Noise", {"Scale": 5.0, "Detail": 4.0}, layer="substrate"),
        ),
    )
    audit = validate_physical_consistency(bogus_graph, require_visible_pattern=True)
    assert audit.passed is False
    assert audit.active_samplers == 0
    assert audit.disconnected_pattern_nodes == ("dead_noise",)
    assert any("disconnected pattern nodes do not count" in v for v in audit.violations)

    # Disconnected mask node also fails physical audit.
    dead_mask_graph = replace(
        uniform_graph,
        nodes=(
            *uniform_graph.nodes,
            GraphNode(
                "orphan_mask",
                "Math",
                {"operation": "MULTIPLY", "Value": 0.5, "Value_001": 1.0},
                layer="coating:x:mask",
            ),
        ),
    )
    mask_audit = validate_physical_consistency(dead_mask_graph, require_visible_pattern=False)
    assert mask_audit.passed is False
    assert any("no active path" in v for v in mask_audit.violations)

    # Active pattern with zero contrast (identical base/secondary colors, roughness and relief=0) fails too.
    flat_pattern = compile_material_recipe(
        MaterialRecipe(
            id="flat_oak",
            substrate=SubstrateLayer(
                kind="wood",
                base_color="#8a5a32",
                secondary_color="#8a5a32",
                roughness=0.5,
                secondary_roughness=0.5,
                metallic=0.0,
                pattern="wood_grain",
                relief_m=0.0,
            ),
            require_visible_pattern=True,
        )
    )
    flat_audit = validate_physical_consistency(flat_pattern, require_visible_pattern=True)
    assert flat_audit.passed is False
    assert any("zero contrast" in v for v in flat_audit.violations)


# ─── 4. Legacy PartMaterial conversion & constant-folding (no constant maps) ─


def test_part_material_converts_losslessly_and_skips_textures_for_constants() -> None:
    uniform = PartMaterial(base_color="#336699", roughness=0.25, metallic=0.8)
    ug = part_material_to_graph(uniform, material_id="steel_plain")
    assert ug.needs_bake_textures is False
    assert all(n.type not in ("Noise", "Voronoi", "Wave", "ImageTexture") for n in ug.nodes)
    assert ug.outputs["base_color"].is_constant is True
    assert ug.outputs["roughness"].is_constant is True
    assert ug.outputs["metallic"].is_constant is True
    assert ug.outputs["roughness"].constant_value == pytest.approx(0.25)
    assert ug.outputs["metallic"].constant_value == pytest.approx(0.8)

    for label, pattern in (
        ("noise", Noise(scale_m=(0.05, 0.05, 0.05))),
        ("bands", Bands(axis="z", spacing_m=0.04, distortion=0.2)),
        ("weave", Weave(axis="z", spacing_m=0.015)),
    ):
        pm = PartMaterial(
            base_color="#774422",
            roughness=0.5,
            metallic=0.0,
            texture=PartTexture(
                pattern=pattern,
                color="#ccaa77",
                roughness=0.7,
                relief_m=0.001,
                coordinates=MaterialCoordinates(source="profile"),
            ),
        )
        g = part_material_to_graph(pm, material_id=f"legacy_{label}", require_visible_pattern=True)
        assert g.coordinates == MaterialCoordinates(source="profile")
        assert g.needs_bake_textures is True
        assert validate_physical_consistency(g).passed is True


# ─── 5. Outputs color space & units + coating chip/normal blending ──────────


def test_outputs_carry_explicit_colorspace_and_units_and_chip_exposes_lower_layer() -> None:
    chipped_steel = MaterialRecipe(
        id="chipped_enamel_steel",
        substrate=SubstrateLayer(
            kind="metal",
            base_color="#cfd4da",
            secondary_color="#adb4bd",
            roughness=0.2,
            secondary_roughness=0.28,
            metallic=0.95,
            pattern="brushed_metal",
            relief_m=0.0005,
        ),
        coatings=(
            CoatingLayer(
                id="enamel",
                kind="paint",
                color="#1f4d7a",
                roughness=0.35,
                metallic=0.0,
                opacity=1.0,
                relief_m=0.0003,
            ),
            CoatingLayer(
                id="edge_chips",
                kind="chip",
                roughness=0.2,
                expose_layer="substrate",
                relief_m=0.001,
                mask=MaskSpec(kind="curvature", threshold=0.55, softness=0.1, strength=0.9),
            ),
            CoatingLayer(
                id="base_dirt",
                kind="dirt",
                color="#3b3126",
                roughness=0.88,
                metallic=0.0,
                opacity=0.6,
                mask=MaskSpec(kind="ao", threshold=0.4, invert=True, strength=0.8),
            ),
        ),
    )
    graph = compile_material_recipe(chipped_steel)
    audit = validate_physical_consistency(graph)
    assert audit.passed is True, audit.violations

    # All 8 bake channels present with exact colorspace & linear_data flags.
    assert set(graph.outputs) == set(BAKE_OUTPUT_SPECS)
    assert graph.outputs["base_color"].colorspace == "sRGB"
    assert graph.outputs["base_color"].linear_data is False
    for linear_ch in ("roughness", "metallic", "normal", "height", "ao", "curvature", "mask"):
        assert graph.outputs[linear_ch].colorspace == "Non-Color"
        assert graph.outputs[linear_ch].linear_data is True

    # Chip layer mixes color, roughness, metallic AND normal directionally (Mix(VECTOR) + NORMALIZE).
    chip_nodes = {n.id: n for n in graph.nodes_in_layer("coating:edge_chips")}
    assert "c_edge_chips_expose_col" in chip_nodes
    assert "c_edge_chips_expose_rough" in chip_nodes
    assert "c_edge_chips_expose_metal" in chip_nodes
    assert chip_nodes["c_edge_chips_norm_mix"].params["data_type"] == "VECTOR"
    assert chip_nodes["c_edge_chips_norm_unit"].type == "VectorMath"
    assert chip_nodes["c_edge_chips_norm_unit"].params["operation"] == "NORMALIZE"
    assert graph.outputs["metallic"].is_constant is False


def test_rgba_normal_mixing_is_rejected_by_validator() -> None:
    base_g = compile_material_recipe(_bare_metal_recipe())
    # Construct a graph that illegitimately mixes RGBA into PrincipledBSDF.Normal.
    bad_mix = GraphNode("rgb_norm_mix", "Mix", {"data_type": "RGBA", "Factor": 0.5}, layer="bad")
    bad_graph = replace(
        base_g,
        nodes=(*base_g.nodes, bad_mix),
        links=(
            *[lnk for lnk in base_g.links if not (lnk.to_node == "principled" and lnk.to_socket == "Normal")],
            GraphLink("rgb_norm_mix", "Result", "principled", "Normal"),
        ),
    )
    with pytest.raises(MaterialGraphError, match="incompatible socket types"):
        validate_material_graph(bad_graph)


# ─── 6. Strict graph validation: bad nodes, sockets, cycles, ranges, budgets ─


def test_graph_validator_rejects_disallowed_nodes_cycles_bad_sockets_and_budgets() -> None:
    with pytest.raises(MaterialGraphError, match="disallowed type"):
        GraphNode("evil", "ShaderNodeScript", {})

    base_g = compile_material_recipe(_bare_metal_recipe())

    # Cycle detection: n1 -> n2 -> n1
    cyclic = replace(
        base_g,
        nodes=(
            *base_g.nodes,
            GraphNode("cyc_a", "Math", {"operation": "ADD"}, layer="x"),
            GraphNode("cyc_b", "Math", {"operation": "ADD"}, layer="x"),
        ),
        links=(
            *base_g.links,
            GraphLink("cyc_a", "Value", "cyc_b", "Value"),
            GraphLink("cyc_b", "Value", "cyc_a", "Value"),
        ),
    )
    with pytest.raises(MaterialGraphError, match="cycle"):
        validate_material_graph(cyclic)

    # Incompatible socket type (SHADER -> FLOAT).
    bad_sock = replace(
        base_g,
        nodes=(*base_g.nodes, GraphNode("sink", "Math", {"operation": "ADD"}, layer="x")),
        links=(*base_g.links, GraphLink("principled", "BSDF", "sink", "Value")),
    )
    with pytest.raises(MaterialGraphError, match="incompatible socket types"):
        validate_material_graph(bad_sock)

    # Out-of-range relief > 0.01m.
    bad_relief = replace(
        base_g,
        nodes=(*base_g.nodes, GraphNode("huge_bump", "Bump", {"Distance": 0.05}, layer="x")),
    )
    with pytest.raises(MaterialGraphError, match="Distance"):
        validate_material_graph(bad_relief)

    # Sampler budget ceiling.
    too_many_samplers = replace(
        base_g,
        nodes=(
            *base_g.nodes,
            *(GraphNode(f"n_{i}", "Noise", {"Scale": 1.0}, layer="x") for i in range(MAX_PROCEDURAL_SAMPLES + 1)),
        ),
    )
    with pytest.raises(MaterialGraphError, match="samplers"):
        validate_material_graph(too_many_samplers)

    # Node budget ceiling.
    too_many_nodes = replace(
        base_g,
        nodes=(
            *base_g.nodes,
            *(GraphNode(f"m_{i}", "Math", {"operation": "ADD"}, layer="x") for i in range(MAX_GRAPH_NODES + 1)),
        ),
    )
    with pytest.raises(MaterialGraphError, match="limit is"):
        validate_material_graph(too_many_nodes)

    # Coating count ceiling.
    with pytest.raises(MaterialGraphError, match="coating layers"):
        MaterialRecipe(
            id="too_many_coats",
            substrate=SubstrateLayer(kind="wood", base_color="#885522", roughness=0.5, metallic=0.0),
            coatings=tuple(
                CoatingLayer(id=f"c{i}", kind="varnish", roughness=0.2) for i in range(MAX_COATINGS + 1)
            ),
        )


# ─── 7. LLM layered-material generation (layer intent -> trusted macros) ───


def test_generate_layered_material_compiles_llm_layers_and_retries_invalid_flat_wood() -> None:
    schema_text = json.dumps(layered_material_schema())
    # Small LLM never sees Blender shader node/socket internals.
    assert "ShaderNode" not in schema_text
    assert "PrincipledBSDF" not in schema_text

    plan = {
        "name": "oak chair",
        "parts": [
            {
                "id": "seat",
                "purpose": "wooden seat",
                "size_m": [0.45, 0.45, 0.04],
                "up": "+z",
                "front": "-y",
                "anchors": [],
                "surface": {"description": "varnished red oak wood", "visible_pattern": True},
            }
        ],
    }
    geometry = {"vertices_m": [[0, 0, 0]], "faces": [[0, 0, 0]], "method": "mesh"}

    class LayeredSpy(LLMClient):
        supports_json_schema = True

        def __init__(self) -> None:
            self.calls = 0

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            self.calls += 1
            if self.calls == 1:
                # Attempt 1: flat uniform wood -> must fail physical visibility audit and retry!
                payload = {
                    "part": "seat",
                    "layers": {
                        "substrate": {
                            "kind": "wood",
                            "base_color": "#8a5a32",
                            "roughness": 0.6,
                            "metallic": 0.0,
                            "pattern": "uniform",
                        }
                    },
                }
            else:
                # Attempt 2: proper wood grain + clear varnish.
                payload = {
                    "part": "seat",
                    "layers": {
                        "substrate": {
                            "kind": "wood",
                            "base_color": "#8a5a32",
                            "secondary_color": "#5c3618",
                            "roughness": 0.6,
                            "secondary_roughness": 0.72,
                            "metallic": 0.0,
                            "pattern": "wood_grain",
                            "scale_m": 0.04,
                            "axis": "x",
                            "relief_m": 0.001,
                        },
                        "coatings": [
                            {"id": "varnish", "kind": "varnish", "roughness": 0.18, "coat_weight": 0.85}
                        ],
                    },
                }
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    spy = LayeredSpy()
    trace: dict = {}
    result = asyncio.run(generate_layered_material(spy, "oak chair", plan, "seat", geometry, trace))
    assert spy.calls == 2
    assert trace["attempts"] == 2
    assert trace["substrate"] == "wood"
    assert trace["coatings"] == ["varnish"]
    assert result["audit"]["passed"] is True
    assert parse_material_graph(result["graph"]).needs_bake_textures is True

    # Direct recipe_from_llm_layers rejects unexpected fields.
    with pytest.raises(MaterialGraphError, match="unexpected"):
        recipe_from_llm_layers({"substrate": {}, "raw_blender_nodes": []}, material_id="bad")


# ─── 8. Multi-region bindings, shared variation & sidecar/SFSC rebuild ──────


def test_variation_regions_sidecar_and_sfsc_rebuild_round_trip(tmp_path: Path) -> None:
    recipe = MaterialRecipe(
        id="shared_oak",
        substrate=_painted_wood_recipe().substrate,
        variation=VariationSpec(enabled=True, offset_range_m=(0.25, 0.25, 0.0), scale_jitter=0.1, seed=7),
        regions=(
            RegionAssignment(region="wall:outer", material_id="shared_oak"),
            RegionAssignment(region="cap:end", material_id="brushed_steel"),
        ),
    )
    assert parse_material_recipe(recipe.to_dict()) == recipe
    graph = compile_material_recipe(recipe)
    assert any(n.layer == "variation" for n in graph.nodes)
    assert any(inp.name == "Variation Offset" for inp in graph.inputs)

    # Canonical sidecar save / load round-trip.
    sidecar = save_material_sidecar(tmp_path / "assembly_materials.json", {"shared_oak": graph})
    loaded = load_material_sidecar(sidecar)
    assert loaded["shared_oak"].digest() == graph.digest()

    # Scene document with material_graph survives SFSC v2 pack/unpack and parse_scene_document offline.
    doc = _document()
    doc["parts"][0]["material_graph"] = graph.to_dict()
    packed, _ = pack_scene(doc)
    unpacked = unpack_scene(packed)
    scene = parse_scene_document(unpacked, dense=True)
    assert scene.parts["base"].material_graph is not None
    assert parse_material_graph(scene.parts["base"].material_graph).digest() == graph.digest()

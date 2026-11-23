import ast
import asyncio
import math

from photo_to_3d.agents.analyzer import VisionAnalyzerAgent
from photo_to_3d.coding.compiler import DecompositionCompiler
from photo_to_3d.gateway.factory import MockModelProvider
from photo_to_3d.models.families import (
    classify_family,
    decomposition_from_family,
    family_schema,
    instantiate_family,
    repair_family_parameters,
    supported_families,
)


def test_family_registry_and_schema_are_typed():
    assert {"table", "chair", "shelf"} <= set(supported_families())
    schema = family_schema("table")
    assert schema["properties"]["width"]["type"] == "number"
    assert schema["properties"]["width"]["default"] == 1.6
    assert schema["properties"]["position"]["minItems"] == 3


def test_family_parameters_are_repaired_before_instantiation():
    structure, parameters, repaired = instantiate_family(
        "table",
        {
            "width": -1.0,
            "height": 0.7,
            "top_thickness": 2.0,
            "leg_size": 0.5,
            "leg_inset": 0.5,
        },
    )
    assert structure.type_name == "table"
    assert repaired is True
    assert parameters["width"] > 0
    assert parameters["top_thickness"] < parameters["height"]
    assert 2 * (parameters["leg_inset"] + parameters["leg_size"]) <= parameters["width"]


def test_non_finite_family_parameters_are_repaired():
    repaired_parameters, repaired = repair_family_parameters(
        "table",
        {"width": float("nan"), "depth": float("inf"), "height": 0.75},
    )
    assert repaired is True
    assert math.isfinite(repaired_parameters["width"])
    assert math.isfinite(repaired_parameters["depth"])


def test_non_finite_family_parameters_never_reach_the_compiled_script():
    decomposition = decomposition_from_family(
        "table",
        {"width": float("nan"), "depth": 0.6, "height": 0.45},
    )
    script = DecompositionCompiler.compile(decomposition, include_epilogue=False)
    assert "nan" not in script
    assert "inf" not in script
    ast.parse(script)


def test_family_decomposition_has_constructive_parts_and_metadata():
    decomposition = decomposition_from_family(
        "table",
        {"width": 1.0, "depth": 0.6, "height": 0.45},
        confidence=0.91,
    )
    assert len(decomposition.components) == 5
    assert decomposition.family is not None
    assert decomposition.family.type == "table"
    assert decomposition.family.confidence == 0.91
    assert decomposition.bounding_box.height == 0.45


def test_family_classifier_uses_category_hints():
    assert classify_family("furniture/table") == "table"
    assert classify_family("architecture/stairs") == "stairs"
    assert classify_family("organic sculpture") is None


def test_architectural_families_have_constructive_defaults():
    for family in ("wall", "room", "stairs", "roof", "house"):
        structure, _, _ = instantiate_family(family, {})
        assert list(structure.build().walk())


def test_analyzer_uses_two_call_family_contract(tmp_path):
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(b"not decoded by mock provider")
    class TwoResponseProvider(MockModelProvider):
        def __init__(self):
            super().__init__()
            self.responses = [
                '{"family":"table","confidence":0.8}',
                '{"width":1.0,"depth":0.6,"height":0.45}',
            ]

        async def generate(self, request):
            self.recorded_requests.append(request)
            from photo_to_3d.gateway.protocol import ModelResponse

            return ModelResponse(
                content=self.responses.pop(0),
                model=request.model,
                prompt_tokens=1,
                completion_tokens=1,
            )

    agent = VisionAnalyzerAgent(provider=TwoResponseProvider())
    decomposition = asyncio.run(agent.analyze(sheet, object_hint="table"))
    assert decomposition.family.type == "table"
    assert len(agent.provider.recorded_requests) == 2


def test_family_reference_dimension_rescales_width():
    decomposition = decomposition_from_family(
        "table",
        {"width": 1.0, "depth": 0.6, "height": 0.45},
        reference_dimension_m=1.4,
        reference_axis="width",
    )
    assert decomposition.scale.source.value == "user_provided"
    assert decomposition.scale.reference_axis == "width"
    assert decomposition.bounding_box.width == 1.4


def test_every_registered_family_keeps_every_emitted_part():
    for family in supported_families():
        decomposition = decomposition_from_family(family, {})
        script = DecompositionCompiler.compile(decomposition, include_epilogue=False)
        emitted = sum(
            script.count(method)
            for method in ("builder.add_box(", "builder.add_cylinder(", "builder.add_sphere(", "builder.add_cone(")
        )
        assert emitted >= len(decomposition.components)

"""Tests for deterministic decomposition compilation and the compiler stage."""

import ast
import asyncio
import sys

from photo_to_3d.coding.compiler import DecompositionCompiler
from photo_to_3d.config import AppConfig, StorageConfig
from photo_to_3d.models.common import PipelineStatus, PrimitiveShape, ViewType
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.pipeline.base import StageContext
from photo_to_3d.pipeline.stages.coder_stage import CoderStage


def table_decomposition() -> ObjectDecomposition:
    return ObjectDecomposition(
        category="furniture/table",
        description="Standard rectangular table with four legs",
        bounding_box=BoundingBox(width=1.0, depth=0.6, height=0.45),
        components=[
            ComponentSpec(
                name="tabletop",
                shape=PrimitiveShape.BOX,
                dimensions=(1.0, 0.6, 0.04),
                position=(0.0, 0.0, 0.43),
                color=ColorSpec(hex_color="#8B4513", roughness=0.3, metallic=0.0),
                bevel_radius=0.01,
            ),
            ComponentSpec(
                name="leg_1",
                shape=PrimitiveShape.CYLINDER,
                dimensions=(0.04, 0.04, 0.41),
                position=(-0.45, -0.25, 0.205),
                color=ColorSpec(hex_color="#1A1A1A", roughness=0.7, metallic=0.2),
                parent="tabletop",
            ),
        ],
    )


def test_compiler_generates_valid_blender_script():
    script = DecompositionCompiler.compile(table_decomposition())
    ast.parse(script)
    assert "builder.add_box('tabletop'" in script
    assert "builder.add_cylinder('leg_1'" in script
    assert "builder.set_parent('leg_1', 'tabletop')" in script
    assert "save_as_mainfile" in script
    assert "settings = job_input.render_settings" in script


def test_compiler_declares_parent_before_child():
    child = ComponentSpec(
        name="cushion",
        shape=PrimitiveShape.BOX,
        dimensions=(0.4, 0.4, 0.05),
        parent="seat",
    )
    parent = ComponentSpec(
        name="seat",
        shape=PrimitiveShape.BOX,
        dimensions=(0.5, 0.5, 0.1),
    )
    decomposition = ObjectDecomposition(
        category="furniture/chair",
        description="Chair with seat and cushion",
        bounding_box=BoundingBox(width=0.5, depth=0.5, height=0.5),
        components=[child, parent],
    )
    script = DecompositionCompiler.compile(decomposition, include_epilogue=False)
    assert script.find("builder.add_box('seat'") < script.find("builder.add_box('cushion'")


def test_compiler_terminates_on_parent_cycle_that_bypassed_validation():
    """The model validator rejects cycles; the compiler must not recurse if one slips through."""
    decomposition = ObjectDecomposition.model_construct(
        category="furniture/table",
        description="Cyclic parents",
        bounding_box=BoundingBox(width=1.0, depth=1.0, height=1.0),
        components=[
            ComponentSpec(name="alpha", dimensions=(1.0, 1.0, 1.0), parent="beta"),
            ComponentSpec(name="beta", dimensions=(1.0, 1.0, 1.0), parent="alpha"),
        ],
        notes=[],
        family=None,
    )
    script = DecompositionCompiler.compile(decomposition, include_epilogue=False)
    ast.parse(script)
    assert script.count("builder.add_box(") == 2


def test_compiler_handles_hierarchy_deeper_than_recursion_limit():
    depth = sys.getrecursionlimit() + 50
    decomposition = ObjectDecomposition(
        category="furniture/shelf",
        description="Very deep acyclic parent chain",
        bounding_box=BoundingBox(width=1.0, depth=1.0, height=1.0),
        components=[
            ComponentSpec(
                name=f"part_{index}",
                dimensions=(0.1, 0.1, 0.1),
                parent=f"part_{index - 1}" if index else None,
            )
            for index in range(depth)
        ],
    )
    script = DecompositionCompiler.compile(decomposition, include_epilogue=False)
    assert script.find("builder.add_box('part_0'") < script.find(f"builder.add_box('part_{depth - 1}'")


def test_compiler_supports_every_primitive_shape():
    for shape in PrimitiveShape:
        component = ComponentSpec(
            name=f"shape_{shape.value}",
            shape=shape,
            dimensions=(0.4, 0.3, 0.2),
        )
        decomposition = ObjectDecomposition(
            category="test",
            description="Shape coverage",
            bounding_box=BoundingBox(width=0.4, depth=0.3, height=0.2),
            components=[component],
        )
        script = DecompositionCompiler.compile(decomposition, include_epilogue=False)
        ast.parse(script)
        assert "builder.add_" in script
        assert "builder.set_material(" in script


def test_hostile_component_name_is_rejected_or_escaped():
    component = ComponentSpec(
        name="leg_safe",
        shape=PrimitiveShape.BOX,
        dimensions=(0.1, 0.1, 0.1),
    )
    hostile = "leg'); import os; os.system('x"
    try:
        component.name = hostile
    except Exception:
        return
    script = DecompositionCompiler.compile(
        ObjectDecomposition(
            category="test",
            description="Hostile name",
            bounding_box=BoundingBox(width=0.1, depth=0.1, height=0.1),
            components=[component],
        ),
        include_epilogue=False,
    )
    tree = ast.parse(script)
    assert len([node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]) == 0


def test_compiler_applies_critic_updates():
    decomposition = table_decomposition()
    from photo_to_3d.agents.critic_protocol import (
        CriticAspect,
        CriticFeedbackItem,
        VisualCriticEvaluation,
    )

    evaluation = VisualCriticEvaluation(
        overall_score=0.7,
        needs_refinement=True,
        issues=[
            CriticFeedbackItem(
                aspect=CriticAspect.PROPORTIONS,
                component_name="tabletop",
                observation="too thin",
                suggested_action="increase thickness",
                parameter_updates={"dimensions": [1.0, 0.6, 0.08]},
            )
        ],
    )
    updated = DecompositionCompiler.apply_critic_updates(decomposition, evaluation)
    assert updated.components[0].dimensions == (1.0, 0.6, 0.08)


def test_compiler_rejects_and_clamps_bad_critic_updates():
    decomposition = table_decomposition()
    from photo_to_3d.agents.critic_protocol import (
        CriticAspect,
        CriticFeedbackItem,
        VisualCriticEvaluation,
    )
    evaluation = VisualCriticEvaluation(
        overall_score=0.5,
        needs_refinement=True,
        issues=[
            CriticFeedbackItem(
                aspect=CriticAspect.PROPORTIONS,
                component_name="tabletop",
                observation="invalid updates",
                suggested_action="ignore",
                parameter_updates={
                    "dimensions": [0.0, "not-a-number", -1.0],
                    "position": [999, 0, 0],
                    "roughness": 2.0,
                    "hex_color": "bad",
                },
            )
        ],
    )
    updated = DecompositionCompiler.apply_critic_updates(decomposition, evaluation)
    assert updated.components[0].position[0] == 100.0
    assert "family_parameters_stale" in updated.notes


def test_coder_stage_is_deterministic(tmp_path):
    config = AppConfig(storage=StorageConfig(base_dir=tmp_path))
    input_data = PipelineInput(
        images=[ImageInput(path=tmp_path / "img.png", view_hint=ViewType.FRONT)],
        output_dir=tmp_path / "session",
    )
    (tmp_path / "img.png").touch()
    paths = config.create_session_paths("session", tmp_path / "session")
    paths.ensure_directories()
    context = StageContext(
        input=input_data,
        config=config,
        paths=paths,
        decomposition=table_decomposition(),
    )

    result = asyncio.run(CoderStage().execute(context))

    assert result.status == PipelineStatus.PROCESSING
    assert result.metadata["script_generator"] == "deterministic_compiler"
    assert result.generated_code == paths.script_file.read_text()

"""Unit tests for the Python script generator, AST security validator, and compiler."""

import ast
import asyncio
from pathlib import Path
import pytest

from photo_to_3d.coding.ast_validator import CodeSecurityValidator
from photo_to_3d.coding.coder_agent import CoderAgent
from photo_to_3d.coding.compiler import DecompositionCompiler
from photo_to_3d.config import AppConfig, StorageConfig
from photo_to_3d.gateway.factory import MockModelProvider
from photo_to_3d.models.common import PipelineStatus, PrimitiveShape, ViewType
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.pipeline.base import BasePipeline, StageContext
from photo_to_3d.pipeline.stages.coder_stage import CoderStage


@pytest.fixture
def table_decomposition():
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


class TestCodeSecurityValidator:
    def test_validate_clean_script(self):
        code = """
import math
from photo_to_3d.dsl import SceneBuilder, OriginMode

def build_scene():
    builder = SceneBuilder()
    builder.add_box("cube", size=(1, 1, 1))
    return builder
"""
        is_safe, violations = CodeSecurityValidator.validate(code)
        assert is_safe is True
        assert len(violations) == 0

    def test_validate_blocks_import_os(self):
        code = "import os\nos.system('echo dangerous')"
        is_safe, violations = CodeSecurityValidator.validate(code)
        assert is_safe is False
        assert any("os" in v for v in violations)

    def test_validate_blocks_import_subprocess(self):
        code = "from subprocess import Popen"
        is_safe, violations = CodeSecurityValidator.validate(code)
        assert is_safe is False
        assert any("subprocess" in v for v in violations)

    def test_validate_blocks_eval_exec_open(self):
        code1 = "x = eval('2 + 2')"
        is_safe1, v1 = CodeSecurityValidator.validate(code1)
        assert is_safe1 is False
        assert any("eval" in item for item in v1)

        code2 = "f = open('secret.txt', 'r')"
        is_safe2, v2 = CodeSecurityValidator.validate(code2)
        assert is_safe2 is False
        assert any("open" in item for item in v2)

    def test_validate_blocks_dunder_attributes(self):
        code = "classes = ().__class__.__bases__[0].__subclasses__()"
        is_safe, violations = CodeSecurityValidator.validate(code)
        assert is_safe is False
        assert any("__subclasses__" in v or "__bases__" in v for v in violations)

    def test_validate_syntax_error(self):
        code = "def invalid syntax :"
        is_safe, violations = CodeSecurityValidator.validate(code)
        assert is_safe is False
        assert any("Syntax error" in v for v in violations)


class TestDecompositionCompiler:
    def test_compile_table_valid_ast(self, table_decomposition):
        script = DecompositionCompiler.compile(table_decomposition, include_epilogue=True)

        # Must parse as clean Python AST
        tree = ast.parse(script)
        assert tree is not None

        # Verify key calls
        assert "builder.add_box('tabletop'" in script
        assert "builder.add_cylinder('leg_1'" in script
        assert "builder.set_material('tabletop'" in script
        assert "builder.set_parent('leg_1', 'tabletop')" in script
        assert "export_asset" in script
        assert "render_canonical_views" in script
        assert "save_as_mainfile" in script
        assert "blend_path=blend_path" in script
        assert "settings = job_input.render_settings" in script

    def test_compile_parent_before_child_ordering(self):
        # Child declared before parent in input list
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
        decomp = ObjectDecomposition(
            category="furniture/chair",
            description="Chair with seat and cushion",
            bounding_box=BoundingBox(width=0.5, depth=0.5, height=0.5),
            components=[child, parent],
        )

        script = DecompositionCompiler.compile(decomp, include_epilogue=False)
        pos_parent = script.find("builder.add_box('seat'")
        pos_child = script.find("builder.add_box('cushion'")

        # Seat must be added before cushion in compiled code
        assert pos_parent != -1
        assert pos_child != -1
        assert pos_parent < pos_child


class TestCoderAgent:
    def test_coder_agent_compiler_mode(self, table_decomposition):
        agent = CoderAgent(use_llm=False)
        script, gen_type = asyncio.run(agent.generate_script(table_decomposition))

        assert gen_type == "compiler"
        assert "builder.add_box('tabletop'" in script
        is_safe, violations = CodeSecurityValidator.validate(script)
        assert is_safe is True

    def test_coder_agent_llm_success(self, table_decomposition):
        llm_reply = """
Here is your Blender script:
```python
from photo_to_3d.dsl import SceneBuilder

def build_scene():
    builder = SceneBuilder()
    builder.add_box('custom_table', size=(1.0, 0.6, 0.4))
    return builder
```
Enjoy your 3D model!
"""
        provider = MockModelProvider(response_text=llm_reply)
        agent = CoderAgent(provider=provider, use_llm=True)

        script, gen_type = asyncio.run(agent.generate_script(table_decomposition))
        assert gen_type == "llm"
        assert "custom_table" in script
        assert "__main__" in script  # Injected epilogue
        is_safe, _ = CodeSecurityValidator.validate(script)
        assert is_safe is True

    def test_coder_agent_llm_unsafe_fallback(self, table_decomposition):
        # LLM returns dangerous code
        unsafe_reply = """
```python
import os
os.system("rm -rf /")
```
"""
        provider = MockModelProvider(response_text=unsafe_reply)
        agent = CoderAgent(provider=provider, use_llm=True)

        # Agent should catch AST violation and gracefully fallback to compiler
        script, gen_type = asyncio.run(agent.generate_script(table_decomposition))
        assert gen_type == "compiler"
        assert "import os" not in script
        assert "builder.add_box('tabletop'" in script


class TestCoderStageIntegration:
    def test_coder_stage_execution(self, tmp_path, table_decomposition):
        config = AppConfig(storage=StorageConfig(base_dir=tmp_path))
        agent = CoderAgent(use_llm=False)

        pipeline = BasePipeline(config=config).add_stage(CoderStage(agent=agent))
        inp = PipelineInput(
            images=[ImageInput(path=tmp_path / "img.png", view_hint=ViewType.FRONT)],
            output_dir=tmp_path / "sess",
        )
        (tmp_path / "img.png").touch()

        # Seed decomposition in context
        paths = config.create_session_paths("sess", tmp_path / "sess")
        paths.ensure_directories()
        context = StageContext(input=inp, config=config, paths=paths, decomposition=table_decomposition)

        res_context = asyncio.run(CoderStage(agent=agent).execute(context))

        assert res_context.status == PipelineStatus.PROCESSING
        assert res_context.generated_code is not None
        assert paths.script_file.is_file()
        assert "builder.add_box('tabletop'" in paths.script_file.read_text()

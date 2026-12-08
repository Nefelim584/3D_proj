"""Unit and integration tests for Visual Critic Agent and Iterative Feedback Loop (Phase 14)."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image, ImageDraw

from photo_to_3d.agents.critic import VisualCriticAgent
from photo_to_3d.agents.critic_protocol import (
    CriticAspect,
    CriticFeedbackItem,
    CriticSeverity,
    VisualCriticEvaluation,
)
from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.coding.compiler import DecompositionCompiler
from photo_to_3d.config import AppConfig, BlenderConfig, StorageConfig
from photo_to_3d.gateway.factory import MockModelProvider
from photo_to_3d.imaging.critic_pairing import ViewPairer
from photo_to_3d.models.common import PipelineStatus, PrimitiveShape, ViewType
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.models.output import RenderArtifact
from photo_to_3d.pipeline.base import StageContext
from photo_to_3d.pipeline.orchestrator import PhotoTo3DPipeline
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage
from photo_to_3d.pipeline.stages.coder_stage import CoderStage
from photo_to_3d.pipeline.stages.critic_stage import CriticStage
from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage
from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage


@pytest.fixture
def sample_table_decomposition():
    return ObjectDecomposition(
        category="furniture/table",
        description="Rectangular wooden coffee table",
        bounding_box=BoundingBox(width=1.0, depth=0.6, height=0.45),
        components=[
            ComponentSpec(
                name="tabletop",
                shape=PrimitiveShape.BOX,
                dimensions=(1.0, 0.6, 0.04),
                position=(0.0, 0.0, 0.43),
                color=ColorSpec(hex_color="#8B4513", roughness=0.3),
            ),
            ComponentSpec(
                name="leg_1",
                shape=PrimitiveShape.CYLINDER,
                dimensions=(0.04, 0.04, 0.41),
                position=(-0.45, -0.25, 0.205),
                color=ColorSpec(hex_color="#1A1A1A", roughness=0.7),
            ),
        ],
    )


@pytest.fixture
def mock_render_artifacts(tmp_path):
    renders_dir = tmp_path / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    front_img = renders_dir / "render_front.png"
    Image.new("RGB", (256, 256), color=(200, 200, 200)).save(front_img)

    side_img = renders_dir / "render_right.png"
    Image.new("RGB", (256, 256), color=(180, 180, 180)).save(side_img)

    iso_img = renders_dir / "render_isometric.png"
    Image.new("RGB", (256, 256), color=(160, 160, 160)).save(iso_img)

    turntable_gif = renders_dir / "turntable.gif"
    turntable_gif.write_bytes(b"GIF89a_DUMMY")

    return [
        RenderArtifact(view_name=ViewType.FRONT, path=front_img, width=256, height=256),
        RenderArtifact(view_name=ViewType.RIGHT, path=side_img, width=256, height=256),
        RenderArtifact(view_name=ViewType.ISOMETRIC, path=iso_img, width=256, height=256),
        RenderArtifact(view_name=ViewType.TURNTABLE, path=turntable_gif, width=256, height=256, is_animation=True),
    ]


@pytest.fixture
def sample_source_photos(tmp_path):
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)

    p1 = photos_dir / "photo_front.png"
    Image.new("RGB", (600, 400), color=(100, 150, 200)).save(p1)

    p2 = photos_dir / "photo_right.png"
    Image.new("RGB", (600, 400), color=(120, 160, 210)).save(p2)

    return [
        ImageInput(path=p1, view_hint=ViewType.FRONT),
        ImageInput(path=p2, view_hint=ViewType.RIGHT),
    ]


# ---------------------------------------------------------------------------
# 14.1. View Pairing Tests
# ---------------------------------------------------------------------------

class TestViewPairer:
    def test_pair_views_by_hint_without_arbitrary_fallback(self, sample_source_photos, mock_render_artifacts, tmp_path):
        out_comp_dir = tmp_path / "critic_comparisons"
        pairs = ViewPairer.pair_views(
            source_images=sample_source_photos,
            renders=mock_render_artifacts,
            output_dir=out_comp_dir,
            generate_comparison_images=True,
        )

        # Only explicitly matching FRONT and RIGHT renders are paired.
        assert len(pairs) == 2
        view_names = [p.view_name for p in pairs]
        assert ViewType.FRONT in view_names
        assert ViewType.RIGHT in view_names
        assert ViewType.ISOMETRIC not in view_names

        # Verify side-by-side comparison images were generated on disk
        for p in pairs:
            assert p.comparison_image_path is not None
            assert p.comparison_image_path.is_file()

            # Verify image readable and correct dimensions
            with Image.open(p.comparison_image_path) as comp:
                assert comp.height > 512  # 512 + banner
                assert comp.width > 200

    def test_pair_views_empty_or_no_static_renders(self, sample_source_photos):
        # Empty renders
        assert ViewPairer.pair_views(sample_source_photos, []) == []
        # Empty sources
        assert ViewPairer.pair_views([], []) == []

    def test_unknown_views_use_silhouette_inference_not_input_order(self, tmp_path):
        source_front = tmp_path / "source_front.png"
        source_top = tmp_path / "source_top.png"
        render_front = tmp_path / "render_front.png"
        render_top = tmp_path / "render_top.png"

        for path, rectangle in (
            (source_front, (26, 8, 38, 56)),
            (render_front, (25, 8, 39, 56)),
            (source_top, (8, 26, 56, 38)),
            (render_top, (8, 25, 56, 39)),
        ):
            image = Image.new("RGB", (64, 64), "white")
            ImageDraw.Draw(image).rectangle(rectangle, fill="black")
            image.save(path)

        sources = [
            ImageInput(path=source_front),
            ImageInput(path=source_top),
        ]
        renders = [
            RenderArtifact(view_name=ViewType.TOP, path=render_top, width=64, height=64),
            RenderArtifact(view_name=ViewType.FRONT, path=render_front, width=64, height=64),
        ]

        pairs = ViewPairer.pair_views(sources, renders, generate_comparison_images=False)
        pair_by_view = {pair.view_name: pair for pair in pairs}
        assert pair_by_view[ViewType.TOP].source_photo_path == source_top
        assert pair_by_view[ViewType.FRONT].source_photo_path == source_front
        assert all(pair.similarity_score >= 0.55 for pair in pairs)


# ---------------------------------------------------------------------------
# 14.2 & 14.3. Visual Critic Agent & Protocols
# ---------------------------------------------------------------------------

class TestVisualCriticAgent:
    def test_critic_evaluation_schema_validation(self):
        eval_dict = {
            "overall_score": 0.88,
            "proportions_score": 0.85,
            "color_fidelity_score": 0.90,
            "detail_score": 0.90,
            "needs_refinement": False,
            "summary": "Solid reconstruction",
            "issues": [
                {
                    "aspect": "proportions",
                    "component_name": "tabletop",
                    "severity": "minor",
                    "observation": "Tabletop slightly too thin",
                    "suggested_action": "Increase thickness from 0.04 to 0.06",
                    "parameter_updates": {"dimensions": [1.0, 0.6, 0.06]},
                }
            ],
            "coder_instructions": "Make tabletop thicker",
        }
        ev = VisualCriticEvaluation.model_validate(eval_dict)
        assert ev.overall_score == 0.88
        assert ev.needs_refinement is False
        assert len(ev.issues) == 1
        assert ev.issues[0].aspect == CriticAspect.PROPORTIONS
        assert ev.issues[0].severity == CriticSeverity.MINOR

    def test_critic_agent_approves_high_fidelity(
        self, tmp_path, sample_source_photos, mock_render_artifacts, sample_table_decomposition
    ):
        pairs = ViewPairer.pair_views(sample_source_photos, mock_render_artifacts)

        mock_vlm_json = json.dumps({
            "overall_score": 0.94,
            "proportions_score": 0.95,
            "color_fidelity_score": 0.92,
            "detail_score": 0.95,
            "needs_refinement": False,
            "summary": "Excellent 3D reproduction matching the photo faithfully.",
            "issues": [],
            "coder_instructions": "",
        })
        provider = MockModelProvider(response_text=mock_vlm_json)
        agent = VisualCriticAgent(provider=provider)

        evaluation = asyncio.run(agent.critique(pairs, decomposition=sample_table_decomposition))

        assert evaluation.overall_score == 0.94
        assert evaluation.needs_refinement is False
        assert len(evaluation.issues) == 0

    def test_critic_agent_flags_refinement_needed(
        self, sample_source_photos, mock_render_artifacts, sample_table_decomposition
    ):
        pairs = ViewPairer.pair_views(sample_source_photos, mock_render_artifacts)

        mock_vlm_json = json.dumps({
            "overall_score": 0.72,
            "proportions_score": 0.68,
            "color_fidelity_score": 0.85,
            "detail_score": 0.70,
            "needs_refinement": True,
            "summary": "Tabletop is too thin compared to the solid timber plank in the photo.",
            "issues": [
                {
                    "aspect": "proportions",
                    "component_name": "tabletop",
                    "severity": "moderate",
                    "observation": "Thickness appears to be 4cm instead of around 8cm in photo",
                    "suggested_action": "Increase tabletop height dimension to 0.08m",
                    "parameter_updates": {
                        "component": "tabletop",
                        "dimensions": [1.0, 0.6, 0.08]
                    }
                }
            ],
            "coder_instructions": "",  # Empty -> agent should auto-synthesize
        })
        provider = MockModelProvider(response_text=mock_vlm_json)
        agent = VisualCriticAgent(provider=provider)

        evaluation = asyncio.run(agent.critique(pairs, decomposition=sample_table_decomposition))

        assert evaluation.overall_score == 0.72
        assert evaluation.needs_refinement is True
        assert len(evaluation.issues) == 1
        assert "tabletop" in evaluation.coder_instructions.lower()
        assert "PROPORTIONS" in evaluation.coder_instructions

    def test_critic_agent_fallback_on_vlm_failure(self, sample_source_photos, mock_render_artifacts):
        pairs = ViewPairer.pair_views(sample_source_photos, mock_render_artifacts)

        # Provider returns malformed text (no JSON)
        provider = MockModelProvider(response_text="I am not able to output JSON right now.")
        agent = VisualCriticAgent(provider=provider)

        evaluation = asyncio.run(agent.critique(pairs))

        assert evaluation.critic_unavailable is True
        assert evaluation.overall_score == 0.0
        assert evaluation.needs_refinement is False
        assert "unavailable" in evaluation.summary.lower()


# ---------------------------------------------------------------------------
# 14.3. Deterministic compiler refinement
# ---------------------------------------------------------------------------

class TestCompilerRefinement:
    def test_compiler_applies_critic_updates(self, sample_table_decomposition):
        evaluation = VisualCriticEvaluation(
            overall_score=0.75,
            needs_refinement=True,
            summary="Tabletop too thin and wood too bright.",
            issues=[
                CriticFeedbackItem(
                    aspect=CriticAspect.PROPORTIONS,
                    component_name="tabletop",
                    observation="Tabletop is 4cm, should be 8cm",
                    suggested_action="Increase to 0.08m",
                    parameter_updates={"dimensions": [1.0, 0.6, 0.08]},
                ),
                CriticFeedbackItem(
                    aspect=CriticAspect.COLOR_MATERIAL,
                    component_name="tabletop",
                    observation="Color too bright",
                    suggested_action="Darken to #5C2C16",
                    parameter_updates={"hex_color": "#5C2C16"},
                ),
            ],
            coder_instructions="Update tabletop dimensions and color",
        )

        updated_decomp = DecompositionCompiler.apply_critic_updates(
            sample_table_decomposition, evaluation
        )
        refined_code = DecompositionCompiler.compile(updated_decomp)
        # Verify updated decomposition parameters
        tabletop_comp = next(c for c in updated_decomp.components if c.name == "tabletop")
        assert tabletop_comp.dimensions == (1.0, 0.6, 0.08)
        assert tabletop_comp.color.hex_color == "#5C2C16"

        # Verify compiled code contains updated values
        assert "0.08" in refined_code
        assert "#5C2C16" in refined_code


# ---------------------------------------------------------------------------
# 14.4. CriticStage Refinement Lifecycle
# ---------------------------------------------------------------------------

class TestCriticStageLifecycle:
    @pytest.fixture
    def stage_context(self, tmp_path, sample_source_photos, mock_render_artifacts, sample_table_decomposition):
        session_dir = tmp_path / "critic_session"
        paths = AppConfig().create_session_paths(
            session_id="test_critic_session",
            custom_output_dir=session_dir,
        )
        paths.ensure_directories()

        return StageContext(
            input=PipelineInput(images=sample_source_photos),
            config=AppConfig(),
            paths=paths,
            decomposition=sample_table_decomposition,
            generated_code="builder = SceneBuilder()",
            renders=mock_render_artifacts,
            model_path=paths.model_file,
            blend_path=paths.blend_file,
        )

    def test_critic_stage_approves_and_skips_rerender(self, stage_context):
        """When critic approves with score >= min_acceptable_score, no refinement loop executes."""
        mock_critic = MagicMock(spec=VisualCriticAgent)
        mock_critic.critique = AsyncMock(
            return_value=VisualCriticEvaluation(
                overall_score=0.92,
                needs_refinement=False,
                summary="Approved on first pass",
            )
        )

        mock_runner = MagicMock(spec=BlenderRunner)
        stage = CriticStage(
            critic_agent=mock_critic,
            runner=mock_runner,
            min_acceptable_score=0.85,
        )

        updated_ctx = asyncio.run(stage.execute(stage_context))

        assert updated_ctx.metadata["critic_score"] == 0.92
        assert updated_ctx.metadata["refinement_applied"] is False
        mock_runner.run.assert_not_called()
        assert (stage_context.paths.artifacts_dir / "critic_evaluation.json").is_file()

    def test_critic_stage_triggers_refinement_cycle(self, stage_context, monkeypatch):
        """When critic flags needs_refinement, script is refined and sandbox is re-executed."""
        monkeypatch.setattr(BlenderConfig, "resolve_executable", lambda _: None)
        mock_critic = MagicMock(spec=VisualCriticAgent)
        mock_critic.critique = AsyncMock(
            return_value=VisualCriticEvaluation(
                overall_score=0.72,
                needs_refinement=True,
                summary="Tabletop thickness needs increase to 0.08m",
                issues=[
                    CriticFeedbackItem(
                        aspect=CriticAspect.PROPORTIONS,
                        component_name="tabletop",
                        observation="Too thin",
                        suggested_action="Make 0.08m thick",
                        parameter_updates={"dimensions": [1.0, 0.6, 0.08]},
                    )
                ],
                coder_instructions="Increase tabletop thickness",
            )
        )

        mock_runner = MagicMock(spec=BlenderRunner)

        def refined_run(job: BlenderJobInput, timeout=None):
            if job.output_glb_path:
                job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
                job.output_glb_path.write_bytes(b"REFINED_GLB_BYTES")
            if job.render_output_dir:
                job.render_output_dir.mkdir(parents=True, exist_ok=True)
                ref_front = job.render_output_dir / "render_front.png"
                Image.new("RGB", (256, 256), color=(220, 220, 220)).save(ref_front)

            return BlenderJobResult(
                success=True,
                exit_code=0,
                model_path=job.output_glb_path,
                renders=[job.render_output_dir / "render_front.png"],
            )

        mock_runner.run.side_effect = refined_run

        stage = CriticStage(
            critic_agent=mock_critic,
            runner=mock_runner,
            min_acceptable_score=0.85,
            max_refinements=1,
        )

        updated_ctx = asyncio.run(stage.execute(stage_context))

        assert updated_ctx.metadata["refinement_applied"] is True
        assert updated_ctx.metadata["refinement_success"] is True
        assert (stage_context.paths.artifacts_dir / "scene_refined.py").is_file()
        assert stage_context.paths.model_file.read_bytes() == b"REFINED_GLB_BYTES"
        mock_runner.run.assert_called_once()

    def test_critic_stage_graceful_fallback_on_refinement_crash(self, stage_context):
        """If re-running the refined script fails, context retains the original model/renders."""
        orig_model = stage_context.paths.model_file
        orig_model.parent.mkdir(parents=True, exist_ok=True)
        orig_model.write_bytes(b"ORIGINAL_VALID_GLB")

        mock_critic = MagicMock(spec=VisualCriticAgent)
        mock_critic.critique = AsyncMock(
            return_value=VisualCriticEvaluation(
                overall_score=0.70,
                needs_refinement=True,
                summary="Refinement needed",
            )
        )

        mock_runner = MagicMock(spec=BlenderRunner)
        # Sandbox execution of refined code fails
        mock_runner.run.return_value = BlenderJobResult(
            success=False,
            exit_code=1,
            error_message="Blender memory crash during refinement",
        )

        stage = CriticStage(
            critic_agent=mock_critic,
            runner=mock_runner,
            min_acceptable_score=0.85,
        )

        updated_ctx = asyncio.run(stage.execute(stage_context))

        assert updated_ctx.metadata["refinement_applied"] is True
        assert updated_ctx.metadata["refinement_success"] is False
        # Status remains PROCESSING (not crashed) and retains valid original GLB
        assert updated_ctx.status == PipelineStatus.PROCESSING
        assert updated_ctx.model_path.is_file()

    def test_failed_refinement_does_not_overwrite_published_artifacts(self, stage_context):
        """A refinement that dies after writing a partial GLB must not replace the good one."""
        paths = stage_context.paths
        paths.model_file.parent.mkdir(parents=True, exist_ok=True)
        paths.model_file.write_bytes(b"ORIGINAL_VALID_GLB")
        paths.script_file.parent.mkdir(parents=True, exist_ok=True)
        paths.script_file.write_text("# original script", encoding="utf-8")
        original_decomposition = stage_context.decomposition.model_copy(deep=True)

        mock_critic = MagicMock(spec=VisualCriticAgent)
        mock_critic.critique = AsyncMock(
            return_value=VisualCriticEvaluation(
                overall_score=0.40,
                needs_refinement=True,
                summary="Tabletop proportions are wrong",
                issues=[
                    CriticFeedbackItem(
                        aspect=CriticAspect.PROPORTIONS,
                        component_name="tabletop",
                        observation="Too thin",
                        suggested_action="Thicken the tabletop",
                        parameter_updates={"dimensions": [1.0, 0.6, 0.08]},
                    )
                ],
            )
        )

        mock_runner = MagicMock(spec=BlenderRunner)

        def crashing_run(job: BlenderJobInput, timeout=None):
            # Blender flushed a truncated GLB before dying, which the sandbox salvages.
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(b"TRUNCATED_GLB")
            return BlenderJobResult(
                success=False,
                exit_code=1,
                error_message="Blender crashed mid-export",
                salvaged_partial_results=True,
                model_path=job.output_glb_path,
            )

        mock_runner.run.side_effect = crashing_run

        stage = CriticStage(
            critic_agent=mock_critic,
            runner=mock_runner,
            min_acceptable_score=0.85,
        )

        updated_ctx = asyncio.run(stage.execute(stage_context))

        assert updated_ctx.metadata["refinement_success"] is False
        assert "CriticStage:refinement_failed" in updated_ctx.degradations
        assert paths.model_file.read_bytes() == b"ORIGINAL_VALID_GLB"
        assert paths.script_file.read_text(encoding="utf-8") == "# original script"
        assert updated_ctx.decomposition == original_decomposition

    def test_refinement_scratch_is_isolated_from_the_session(self, stage_context):
        """Refinement must not reuse the first pass's scratch directory."""
        paths = stage_context.paths
        first_pass_scratch = paths.session_dir / "scratch" / "attempt_1"
        first_pass_scratch.mkdir(parents=True, exist_ok=True)
        (first_pass_scratch / "model.glb").write_bytes(b"FIRST_PASS_GLB")

        mock_critic = MagicMock(spec=VisualCriticAgent)
        mock_critic.critique = AsyncMock(
            return_value=VisualCriticEvaluation(
                overall_score=0.40,
                needs_refinement=True,
                summary="Needs refinement",
            )
        )

        mock_runner = MagicMock(spec=BlenderRunner)
        observed_scratch: list[Path] = []

        def recording_run(job: BlenderJobInput, timeout=None):
            observed_scratch.append(job.script_path.parent)
            return BlenderJobResult(success=False, exit_code=1, error_message="failed")

        mock_runner.run.side_effect = recording_run

        stage = CriticStage(
            critic_agent=mock_critic,
            runner=mock_runner,
            min_acceptable_score=0.85,
        )
        asyncio.run(stage.execute(stage_context))

        assert observed_scratch and observed_scratch[0] != first_pass_scratch
        assert (first_pass_scratch / "model.glb").read_bytes() == b"FIRST_PASS_GLB"

    def test_refinement_is_skipped_without_a_decomposition(self, stage_context):
        """Refinement recompiles structured parameters, so it needs a decomposition."""
        stage_context.decomposition = None

        mock_critic = MagicMock(spec=VisualCriticAgent)
        mock_critic.critique = AsyncMock(
            return_value=VisualCriticEvaluation(
                overall_score=0.40,
                needs_refinement=True,
                summary="Needs refinement",
            )
        )
        mock_runner = MagicMock(spec=BlenderRunner)

        stage = CriticStage(
            critic_agent=mock_critic,
            runner=mock_runner,
            min_acceptable_score=0.85,
        )
        updated_ctx = asyncio.run(stage.execute(stage_context))

        assert updated_ctx.metadata["refinement_applied"] is False
        assert "CriticStage:no_decomposition_to_refine" in updated_ctx.degradations
        mock_runner.run.assert_not_called()


# ---------------------------------------------------------------------------
# 14.5. Full E2E Pipeline with Visual Critic Enabled
# ---------------------------------------------------------------------------

def test_pipeline_e2e_with_critic_refinement(tmp_path, sample_source_photos, sample_table_decomposition):
    """Full pipeline execution integrating Preprocessing -> Gatekeeper -> Analyzer -> Coder -> Sandbox -> Critic."""
    session_dir = tmp_path / "e2e_critic_session"
    config = AppConfig(storage=StorageConfig(base_dir=tmp_path))

    # Mock Gatekeeper: approve
    mock_gatekeeper = MagicMock()
    mock_gatekeeper.assess = AsyncMock(
        return_value=MagicMock(
            passed=True,
            suitability=MagicMock(is_supported=True, detected_category="furniture/table"),
            viewpoints=MagicMock(angles_sufficient=True),
        )
    )

    # Mock Analyzer
    mock_analyzer = MagicMock()
    mock_analyzer.analyze = AsyncMock(return_value=sample_table_decomposition)

    # Runner simulating initial render + refined render
    call_idx = 0
    mock_runner = MagicMock(spec=BlenderRunner)

    def pipeline_run(job: BlenderJobInput, timeout=None):
        nonlocal call_idx
        call_idx += 1
        if job.output_glb_path:
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(f"GLB_ATTEMPT_{call_idx}".encode())
        if job.render_output_dir:
            job.render_output_dir.mkdir(parents=True, exist_ok=True)
            p = job.render_output_dir / "render_front.png"
            Image.new("RGB", (256, 256), color=(200, 200, 200)).save(p)

        return BlenderJobResult(
            success=True,
            exit_code=0,
            model_path=job.output_glb_path,
            renders=[job.render_output_dir / "render_front.png"] if job.render_output_dir else [],
        )

    mock_runner.run.side_effect = pipeline_run

    # Critic requesting refinement on tabletop
    mock_critic = MagicMock(spec=VisualCriticAgent)
    mock_critic.critique = AsyncMock(
        return_value=VisualCriticEvaluation(
            overall_score=0.74,
            needs_refinement=True,
            summary="Tabletop should be thicker",
            issues=[
                CriticFeedbackItem(
                    aspect=CriticAspect.PROPORTIONS,
                    component_name="tabletop",
                    observation="Tabletop is 4cm thick",
                    suggested_action="Increase tabletop thickness to 0.08m",
                    parameter_updates={"dimensions": [1.0, 0.6, 0.08]},
                )
            ],
            coder_instructions="Update tabletop dimensions to (1.0, 0.6, 0.08)",
        )
    )

    critic_stage = CriticStage(
        critic_agent=mock_critic,
        runner=mock_runner,
        min_acceptable_score=0.85,
    )

    pipeline = PhotoTo3DPipeline(
        config=config,
        gatekeeper_stage=GatekeeperStage(agent=mock_gatekeeper),
        analyzer_stage=AnalyzerStage(agent=mock_analyzer),
        coder_stage=CoderStage(),
        sandbox_stage=SandboxStage(runner=mock_runner),
        critic_stage=critic_stage,
        enable_critic=True,
    )

    input_data = PipelineInput(
        session_id="critic_e2e_01",
        images=sample_source_photos,
        output_dir=session_dir,
    )

    output = asyncio.run(pipeline.run(input_data))

    assert output.is_success is True
    assert output.status == PipelineStatus.SUCCESS
    assert output.model_path.is_file()
    # Runner was called twice (initial sandbox run + critic refinement run)
    assert call_idx == 2
    assert output.model_path.read_bytes() == b"GLB_ATTEMPT_2"

    # Manifest and metadata validation
    assert output.manifest_path.is_file()
    manifest_data = json.loads(output.manifest_path.read_text())
    assert "CriticStage" in manifest_data["stages_executed"]
    assert output.metadata["refinement_applied"] is True
    assert output.metadata["refinement_success"] is True
    assert (session_dir / "artifacts" / "scene_refined.py").is_file()
    assert (session_dir / "artifacts" / "critic_evaluation.json").is_file()

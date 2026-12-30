"""F27 tests: unified measurements, blind two-phase visual critic, precedence, reference diff, F01 calibration."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly_acceptance import verify_combined_acceptance
from shapeforge.assembly_export import parse_scene_document
from shapeforge.assembly_publication import _publication_status
from shapeforge.assembly_quality import AssemblyRequirements, evaluate_requirements
from shapeforge.llm_clients import LLMClient, LLMError
from shapeforge.review_bundle import (
    DiagnosticColorMisuseError,
    FeatureCoverageSummary,
    VlmProfile,
    render_blockout_bundle,
)
from shapeforge.visual_critic import (
    BlindObservationReport,
    BoundRequirement,
    DiscrepancyKind,
    ImageRegionRef,
    InvalidReferenceError,
    ManualVerdict,
    MethodSubstitutionError,
    ObserverLeakError,
    ReferenceBundleSpec,
    ReferenceView,
    VerificationMethod,
    VisualObservation,
    VisualReviewUnavailableReason,
    assert_blind_observer_payload,
    build_blind_observer_request,
    build_expected_observables,
    calibrate_on_f01_pairs,
    check_visual_review_availability,
    compare_with_reference,
    map_combined_to_publication_status,
    method_for_requirement,
    reconcile_measurements_and_observations,
    repair_stage_for_requirement,
    run_combined_review,
    to_scene_report_block,
    validate_blind_observations,
    validate_method_match,
)

_ROOT = Path(__file__).resolve().parents[1]
_CORPUS = _ROOT / "benchmarks" / "assembly_v1" / "corpus.json"
_CANDIDATES = _ROOT / "benchmarks" / "assembly_v1" / "candidates"
_REQS = _ROOT / "benchmarks" / "assembly_v1" / "requirements"


def _box_mesh(sx: float, sy: float, sz: float) -> dict[str, Any]:
    verts = [
        [0.0, 0.0, 0.0], [sx, 0.0, 0.0], [sx, sy, 0.0], [0.0, sy, 0.0],
        [0.0, 0.0, sz], [sx, 0.0, sz], [sx, sy, sz], [0.0, sy, sz],
    ]
    faces = [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ]
    return {"method": "mesh", "vertices_m": verts, "faces": faces}


def _square_handle_scene(color: str = "#8b5a2b") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "prompt": "A round wooden handle, 6 cm diameter and 50 cm long.",
        "plan": {
            "name": "handle",
            "size_m": [0.06, 0.06, 0.5],
            "root": "handle1",
            "parts": [
                {
                    "id": "handle",
                    "purpose": "round handle",
                    "size_m": [0.06, 0.06, 0.5],
                    "up": "+z",
                    "front": "-y",
                    "anchors": [{"id": "base", "position": [0.5, 0.5, 0.0], "normal": "-z"}],
                },
            ],
            "instances": [{"id": "handle1", "part": "handle"}],
            "joints": [],
        },
        "parts": [
            {
                "part_id": "handle",
                "geometry": _box_mesh(0.06, 0.06, 0.5),
                "material": {"base_color": color, "roughness": 0.5, "metallic": 0.0},
            },
        ],
        "instances": [{"id": "handle1", "part": "handle", "location": [0.0, 0.0, 0.25], "rotation": [0, 0, 0]}],
        "bounds": {"min": [-0.03, -0.03, 0.0], "max": [0.03, 0.03, 0.5]},
        "size_m": [0.06, 0.06, 0.5],
        "warnings": [],
    }


def _load_candidate(name: str, kind: str) -> tuple[dict[str, Any], AssemblyRequirements]:
    cand = json.loads((_CANDIDATES / f"{name}.{kind}.json").read_text(encoding="utf-8"))
    reqs = AssemblyRequirements.model_validate(json.loads((_REQS / f"{name}.json").read_text(encoding="utf-8")))
    return cand["scene"], reqs


# ---------------------------------------------------------------------------
# 1. Explicit Method Binding & Non-Substitutability
# ---------------------------------------------------------------------------


def test_every_requirement_binds_explicit_method_and_rejects_substitution() -> None:
    assert method_for_requirement("size") == VerificationMethod.MESH_MEASUREMENT
    assert method_for_requirement("round") == VerificationMethod.MESH_MEASUREMENT
    assert method_for_requirement("clearance") == VerificationMethod.MESH_MEASUREMENT
    assert method_for_requirement("count") == VerificationMethod.ANALYTIC
    assert method_for_requirement("surface") == VerificationMethod.ANALYTIC
    assert method_for_requirement("texture") == VerificationMethod.MAP_ANALYSIS
    assert method_for_requirement("unverified") == VerificationMethod.VLM_OBSERVATION
    assert repair_stage_for_requirement("round") == "primary"
    assert repair_stage_for_requirement("section_span") == "secondary"
    assert repair_stage_for_requirement("surface") == "micro"

    validate_method_match(VerificationMethod.MESH_MEASUREMENT, VerificationMethod.MESH_MEASUREMENT)
    for req_m, sup_m in (
        (VerificationMethod.MESH_MEASUREMENT, VerificationMethod.VLM_OBSERVATION),
        (VerificationMethod.ANALYTIC, VerificationMethod.VLM_OBSERVATION),
        (VerificationMethod.MANUAL, VerificationMethod.VLM_OBSERVATION),
        (VerificationMethod.MANUAL, VerificationMethod.MESH_MEASUREMENT),
        (VerificationMethod.IMAGE_COMPARISON, VerificationMethod.VLM_OBSERVATION),
        (VerificationMethod.MESH_MEASUREMENT, VerificationMethod.ANALYTIC),
    ):
        with pytest.raises(MethodSubstitutionError):
            validate_method_match(req_m, sup_m, check_id="chk")

    scene_doc = _square_handle_scene()
    reqs = AssemblyRequirements.model_validate({
        "schema_version": 1,
        "checks": [
            {"id": "len", "kind": "size", "axis": "z", "meters": 0.5},
            {"id": "one", "kind": "count", "count": 1},
            {"id": "roundness", "kind": "round", "part": "handle", "axis": "z"},
        ],
    })
    verdict = evaluate_requirements(parse_scene_document(scene_doc), reqs)
    methods_by_id = {c["id"]: c["method"] for c in verdict["checks"]}
    assert methods_by_id == {
        "len": "mesh_measurement",
        "one": "analytic",
        "roundness": "mesh_measurement",
    }


def test_manual_requirement_is_never_auto_satisfied_by_vlm() -> None:
    manual_req = BoundRequirement(
        check_id="ergonomic-grip-signoff",
        description="Human sign-off on grip ergonomics",
        method=VerificationMethod.MANUAL,
        required=True,
        affected_ids=("handle",),
        repair_stage="primary",
    )
    vlm_obs = BlindObservationReport(
        bundle_digest=None,
        views_inspected=("front",),
        observations=(
            VisualObservation(
                observation_id="obs1",
                target_id="handle",
                view_id="front",
                pass_kind="color",
                aspect="silhouette",
                visibility="clearly_visible",
                region=ImageRegionRef("front", (0.2, 0.1, 0.8, 0.9)),
                finding="clean ergonomic grip silhouette",
            ),
        ),
    )
    pending = reconcile_measurements_and_observations(
        prompt="A wooden handle",
        observations=vlm_obs,
        extra_requirements=(manual_req,),
    )
    m_res = next(r for r in pending.results if r.check_id == "ergonomic-grip-signoff")
    assert m_res.status == "unverified"
    assert m_res.method == VerificationMethod.MANUAL
    assert pending.publication_status == "unverified"

    signed = reconcile_measurements_and_observations(
        prompt="A wooden handle",
        observations=vlm_obs,
        extra_requirements=(manual_req,),
        manual_verdicts=(
            ManualVerdict(
                check_id="ergonomic-grip-signoff",
                status="pass",
                reviewer="qa_engineer",
                detail="approved on physical turntable inspection",
            ),
        ),
    )
    m_signed = next(r for r in signed.results if r.check_id == "ergonomic-grip-signoff")
    assert m_signed.status == "pass"
    assert m_signed.source == "manual:qa_engineer"


# ---------------------------------------------------------------------------
# 2. Pre-Scene Independent Expectations & Strict Blindness Guard
# ---------------------------------------------------------------------------


def test_pre_scene_expectations_and_blind_observer_leak_guard(tmp_path: Path) -> None:
    prompt = "A round wooden handle with a centered vertical through hole and recessed seam."
    exps = build_expected_observables(prompt)
    cats = {e.category for e in exps.items}
    assert {"through_hole", "roundness", "seam"} <= cats

    bundle = render_blockout_bundle(_square_handle_scene(), tmp_path / "b1", resolution=(96, 96))
    blind_req = build_blind_observer_request(bundle)
    # Blind payload carries ONLY view IDs, camera kinds, passes, and opaque target IDs.
    assert "prompt" not in blind_req
    assert "plan" not in blind_req
    assert "method" not in blind_req
    assert "handle1" in blind_req["target_ids"]
    assert_blind_observer_payload(blind_req, forbidden_substrings=(prompt, "round wooden handle"))

    # Any leaked prompt, construction method, or generator self-assessment is rejected!
    for bad_payload in (
        {**blind_req, "prompt": prompt},
        {**blind_req, "nested": {"construction_method": "revolve"}},
        {**blind_req, "items": [{"self_assessment": "looks round and passes"}]},
        {**blind_req, "generator_verdict": "approve"},
        {**blind_req, "notes": "Build a round wooden handle using revolve"},
    ):
        with pytest.raises(ObserverLeakError):
            assert_blind_observer_payload(bad_payload, forbidden_substrings=(prompt, "round wooden handle"))


# ---------------------------------------------------------------------------
# 3. Phase-1 Mandatory Region Refs, Mask Grounding & Diagnostic ID-Color Ban
# ---------------------------------------------------------------------------


def test_phase1_requires_valid_image_region_and_bans_diagnostic_id_color(tmp_path: Path) -> None:
    bundle = render_blockout_bundle(_square_handle_scene(), tmp_path / "b2", resolution=(96, 96))

    # Missing region fails validation.
    with pytest.raises(ValueError, match="invalid blind observation"):
        validate_blind_observations(
            {
                "observations": [
                    {
                        "observation_id": "o1",
                        "target_id": "handle1",
                        "view_id": "front",
                        "pass_kind": "neutral_geometry",
                        "aspect": "silhouette",
                        "visibility": "clearly_visible",
                        "finding": "tall bar",
                    },
                ],
            },
            allowed_view_ids=["front"],
            bundle=bundle,
        )

    # Extra verdict/approve fields forbidden in Phase 1.
    with pytest.raises(ValueError, match="invalid blind observation"):
        validate_blind_observations(
            {
                "approve": True,
                "observations": [
                    {
                        "observation_id": "o1",
                        "target_id": "handle1",
                        "view_id": "front",
                        "pass_kind": "neutral_geometry",
                        "aspect": "silhouette",
                        "visibility": "clearly_visible",
                        "region": {"view_id": "front", "bbox_norm": [0.2, 0.1, 0.8, 0.9]},
                        "finding": "tall bar",
                    },
                ],
            },
            allowed_view_ids=["front"],
            bundle=bundle,
        )

    # Diagnostic ID pass CANNOT be cited for real surface color or pattern!
    with pytest.raises(DiagnosticColorMisuseError):
        validate_blind_observations(
            {
                "observations": [
                    {
                        "observation_id": "o_id",
                        "target_id": "handle1",
                        "view_id": "front",
                        "pass_kind": "instance_id",
                        "aspect": "surface_color_appearance",
                        "visibility": "clearly_visible",
                        "region": {"view_id": "front", "bbox_norm": [0.3, 0.1, 0.7, 0.9]},
                        "finding": "red painted surface",
                        "observed_color_desc": "red",
                    },
                ],
            },
            allowed_view_ids=["front"],
            bundle=bundle,
        )

    with pytest.raises(DiagnosticColorMisuseError):
        build_blind_observer_request(views=[{"view_id": "front", "pass_kind": "instance_id"}])

    # Spatial mask grounding: bbox in empty background corner is flagged ungrounded,
    # while bbox over the centered handle has positive mask overlap!
    report = validate_blind_observations(
        {
            "observations": [
                {
                    "observation_id": "o_hit",
                    "target_id": "handle1",
                    "view_id": "front",
                    "pass_kind": "neutral_geometry",
                    "aspect": "silhouette",
                    "visibility": "clearly_visible",
                    "region": {"view_id": "front", "bbox_norm": [0.35, 0.10, 0.65, 0.90]},
                    "finding": "vertical rectangular prism",
                },
                {
                    "observation_id": "o_miss",
                    "target_id": "handle1",
                    "view_id": "front",
                    "pass_kind": "neutral_geometry",
                    "aspect": "silhouette",
                    "visibility": "clearly_visible",
                    "region": {"view_id": "front", "bbox_norm": [0.0, 0.0, 0.05, 0.05]},
                    "finding": "claims handle is in empty corner",
                },
            ],
        },
        allowed_view_ids=["front"],
        bundle=bundle,
    )
    hit = next(o for o in report.observations if o.observation_id == "o_hit")
    miss = next(o for o in report.observations if o.observation_id == "o_miss")
    assert hit.region.mask_overlap_ratio is not None and hit.region.mask_overlap_ratio > 0.0
    assert miss.region.mask_overlap_ratio == 0.0
    assert report.ungrounded_observations == ("o_miss",)


# ---------------------------------------------------------------------------
# 4. Acceptance: Measurement Precedence (Square != Round, Line != Hole, ID != Color)
# ---------------------------------------------------------------------------


def test_acceptance_square_part_never_becomes_round_because_of_vlm() -> None:
    """F27 Acceptance: square mesh fails roundness even when VLM enthusiastically calls it circular."""
    scene_doc = _square_handle_scene()
    reqs = AssemblyRequirements.model_validate({
        "schema_version": 1,
        "checks": [
            {"id": "handle-length", "kind": "size", "axis": "z", "meters": 0.5},
            {"id": "diameter-x", "kind": "size", "axis": "x", "meters": 0.06, "tolerance_m": 0.001},
            {"id": "diameter-y", "kind": "size", "axis": "y", "meters": 0.06, "tolerance_m": 0.001},
            {"id": "round-section", "kind": "round", "part": "handle", "axis": "z"},
        ],
    })
    flattering_vlm = BlindObservationReport(
        bundle_digest=None,
        views_inspected=("front", "top"),
        observations=(
            VisualObservation(
                observation_id="obs_round",
                target_id="handle",
                view_id="top",
                pass_kind="color",
                aspect="cross_section",
                visibility="clearly_visible",
                region=ImageRegionRef("top", (0.3, 0.3, 0.7, 0.7)),
                finding="clearly round circular cross-section",
                observed_section_type="circular",
            ),
        ),
    )
    report = reconcile_measurements_and_observations(
        prompt="A round wooden handle, 6 cm diameter and 50 cm long.",
        scene=parse_scene_document(scene_doc),
        requirements=reqs,
        observations=flattering_vlm,
    )
    round_res = next(r for r in report.results if r.check_id == "round-section")
    assert round_res.status == "fail"
    assert round_res.method == VerificationMethod.MESH_MEASUREMENT
    assert round_res.vlm_overridden is True
    assert "measurement_precedence" in (round_res.override_reason or "")
    assert round_res.measured["ratios"][0] < 0.80
    assert round_res.repair_stage == "primary"
    assert report.overall_status == "fail"
    assert report.publication_status == "rejected"
    assert report.vlm_overrides == 1


def test_acceptance_decorative_line_never_passes_as_through_hole() -> None:
    """F27 Acceptance: solid mesh with a painted dark circle/line cannot pass through-hole via VLM."""
    neg_scene_doc, reqs = _load_candidate("open-bore", "known_negative")
    fooled_vlm = BlindObservationReport(
        bundle_digest=None,
        views_inspected=("top",),
        observations=(
            VisualObservation(
                observation_id="obs_hole",
                target_id="sleeve",
                view_id="top",
                pass_kind="color",
                aspect="openings",
                visibility="clearly_visible",
                region=ImageRegionRef("top", (0.3, 0.3, 0.7, 0.7)),
                finding="dark circular through-hole centered on top",
                observed_opening_type="through_hole",
            ),
        ),
    )
    report = reconcile_measurements_and_observations(
        prompt="A single sleeve with a centered vertical through hole of at least 40 mm diameter.",
        scene=parse_scene_document(neg_scene_doc),
        requirements=reqs,
        observations=fooled_vlm,
    )
    bore_res = next(r for r in report.results if r.check_id == "passage")
    assert bore_res.status == "fail"
    assert bore_res.vlm_overridden is True
    assert report.publication_status == "rejected"

    # Even without explicit requirements: a surface_line_only observation explicitly fails through-hole,
    # and a VLM claiming through_hole WITHOUT mesh clearance measurement stays unverified (never pass!).
    line_obs = BlindObservationReport(
        bundle_digest=None,
        views_inspected=("top",),
        observations=(
            VisualObservation(
                observation_id="obs_line",
                target_id="assembly",
                view_id="top",
                pass_kind="color",
                aspect="openings",
                visibility="clearly_visible",
                region=ImageRegionRef("top", (0.3, 0.3, 0.7, 0.7)),
                finding="decorative dark ring painted on solid face, no background visible",
                observed_opening_type="surface_line_only",
            ),
        ),
    )
    r_line = reconcile_measurements_and_observations(
        prompt="A block with a centered through hole",
        observations=line_obs,
    )
    hole_r = next(r for r in r_line.results if r.check_id == "prompt:through_hole")
    assert hole_r.status == "fail"
    assert r_line.publication_status == "rejected"

    r_unmeasured = reconcile_measurements_and_observations(
        prompt="A block with a centered through hole",
        observations=fooled_vlm,
    )
    hole_u = next(r for r in r_unmeasured.results if r.check_id == "prompt:through_hole")
    assert hole_u.status == "unverified"
    assert hole_u.vlm_overridden is True
    assert r_unmeasured.publication_status == "unverified"


# ---------------------------------------------------------------------------
# 5. Acceptance: Invisible Seam Stays Unverified Until Suitable View Arrives
# ---------------------------------------------------------------------------


def test_acceptance_invisible_seam_stays_unverified_until_suitable_view(tmp_path: Path) -> None:
    """F27 Acceptance: occluded / unseen seam stays unverified (NOT_VISIBLE), then resolves with closeup."""
    scene_doc = _square_handle_scene()
    bundle = render_blockout_bundle(scene_doc, tmp_path / "seam_bundle", resolution=(96, 96))

    # Simulate an occluded seam focus target in coverage (no suitable view yet).
    occluded_cov = FeatureCoverageSummary(
        subject_id="seam:mid",
        subject_kind="focus_target",
        part_ids=("handle",),
        best_view_id=None,
        max_visible_pixels=0,
        min_occlusion_ratio=1.0,
        max_feature_size_px=0.0,
        coverage_status="occluded",
        missing_evidence_reason="rear seam occluded from front camera",
    )
    bundle_occluded = replace(bundle, coverage=(*bundle.coverage, occluded_cov))
    seam_req = BoundRequirement(
        check_id="cushion-mid-seam",
        description="Visible recessed seam around the middle",
        method=VerificationMethod.VLM_OBSERVATION,
        required=True,
        category="seam",
        affected_ids=("handle",),
        repair_stage="secondary",
        required_views=("side", "closeup"),
    )

    r_unseen = reconcile_measurements_and_observations(
        prompt="A handle with a recessed seam",
        bundle=bundle_occluded,
        extra_requirements=(seam_req,),
    )
    seam_r = next(r for r in r_unseen.results if r.check_id == "cushion-mid-seam")
    assert seam_r.status == "unverified"
    assert seam_r.discrepancy_kind == DiscrepancyKind.NOT_VISIBLE
    assert r_unseen.publication_status == "unverified"

    # Now add a visible closeup view and observe the seam clearly -> resolves to PASS or FAIL!
    visible_cov = replace(
        occluded_cov,
        best_view_id="closeup_seam",
        max_visible_pixels=420,
        min_occlusion_ratio=0.0,
        max_feature_size_px=24.0,
        coverage_status="sufficient",
        missing_evidence_reason=None,
    )
    bundle_visible = replace(bundle, coverage=(*bundle.coverage, visible_cov))

    # Case A: seam clearly absent on visible closeup -> MISSING_REQUIRED_PROPERTY (fail)
    obs_missing_seam = BlindObservationReport(
        bundle_digest=bundle_visible.bundle_digest,
        views_inspected=("closeup_seam",),
        observations=(
            VisualObservation(
                observation_id="obs_smooth",
                target_id="handle",
                view_id="closeup_seam",
                pass_kind="color",
                aspect="seam_or_joint",
                visibility="clearly_visible",
                region=ImageRegionRef("closeup_seam", (0.2, 0.3, 0.8, 0.7)),
                finding="smooth uninterrupted continuous surface with no seam",
            ),
        ),
    )
    r_absent = reconcile_measurements_and_observations(
        prompt="A handle with a recessed seam",
        bundle=bundle_visible,
        observations=obs_missing_seam,
        extra_requirements=(seam_req,),
    )
    absent_r = next(r for r in r_absent.results if r.check_id == "cushion-mid-seam")
    assert absent_r.status == "fail"
    assert absent_r.discrepancy_kind == DiscrepancyKind.MISSING_REQUIRED_PROPERTY
    assert r_absent.publication_status == "rejected"

    # Case B: seam clearly visible on closeup -> PASS!
    obs_present_seam = BlindObservationReport(
        bundle_digest=bundle_visible.bundle_digest,
        views_inspected=("closeup_seam",),
        observations=(
            VisualObservation(
                observation_id="obs_seam",
                target_id="handle",
                view_id="closeup_seam",
                pass_kind="color",
                aspect="seam_or_joint",
                visibility="clearly_visible",
                region=ImageRegionRef("closeup_seam", (0.2, 0.4, 0.8, 0.6)),
                finding="distinct recessed horizontal seam running cleanly around midpoint",
            ),
        ),
    )
    r_present = reconcile_measurements_and_observations(
        prompt="A handle with a recessed seam",
        bundle=bundle_visible,
        observations=obs_present_seam,
        extra_requirements=(seam_req,),
    )
    present_r = next(r for r in r_present.results if r.check_id == "cushion-mid-seam")
    assert present_r.status == "pass"
    assert present_r.discrepancy_kind is None
    assert r_present.publication_status == "accepted"


# ---------------------------------------------------------------------------
# 6. External Reference vs Draft Plan on Matched Cameras
# ---------------------------------------------------------------------------


def test_reference_comparison_matched_cameras_and_draft_plan_rejection(tmp_path: Path) -> None:
    base_doc = _square_handle_scene()
    ref_bundle = render_blockout_bundle(base_doc, tmp_path / "ref", resolution=(96, 96))
    same_bundle = render_blockout_bundle(base_doc, tmp_path / "cand_same", resolution=(96, 96))

    # No reference -> unverified, never proof of conformance.
    no_ref = compare_with_reference(same_bundle, None)
    assert no_ref.valid_reference is False
    assert no_ref.overall_status == "unverified"
    assert "draft plan" in no_ref.detail

    # Draft plan / blockout proxy passed as reference -> rejected!
    ref_front = next(v for v in ref_bundle.views if v.view_id == "front")
    ref_sil_path = tmp_path / "ref" / ref_front.passes["silhouette"].path
    draft_spec = ReferenceBundleSpec(
        source="draft_plan",
        views=(
            ReferenceView(
                view_id="front",
                camera=ref_front.camera,
                silhouette_path=ref_sil_path,
            ),
        ),
    )
    with pytest.raises(InvalidReferenceError):
        compare_with_reference(same_bundle, draft_spec, strict_source=True)
    soft_draft = compare_with_reference(same_bundle, draft_spec, strict_source=False)
    assert soft_draft.valid_reference is False
    assert soft_draft.overall_status == "unverified"

    # External reference on matched camera -> identical geometry passes with IoU=1.0, landmark err=0.
    ext_spec = ReferenceBundleSpec(
        source="external_reference",
        label="canonical_front_ref",
        views=(
            ReferenceView(
                view_id="front",
                camera=ref_front.camera,
                silhouette_path=ref_sil_path,
            ),
        ),
    )
    same_res = compare_with_reference(same_bundle, ext_spec)
    assert same_res.valid_reference is True
    assert same_res.overall_status == "pass"
    assert same_res.views[0].cameras_matched is True
    assert same_res.views[0].silhouette_iou == pytest.approx(1.0)
    assert same_res.views[0].landmark_max_error_norm == pytest.approx(0.0)
    assert same_res.views[0].visible_region_iou == pytest.approx(1.0)

    # Shifted & reshaped candidate on SAME locked camera -> fails silhouette, landmark, and region diff!
    moved_doc = _square_handle_scene()
    moved_doc["instances"][0]["location"] = [0.18, 0.0, 0.25]
    moved_bundle = render_blockout_bundle(
        moved_doc, tmp_path / "cand_moved", camera_lock=ref_bundle.camera_lock, resolution=(96, 96),
    )
    diff_res = compare_with_reference(moved_bundle, ext_spec)
    assert diff_res.overall_status == "fail"
    assert diff_res.views[0].cameras_matched is True
    assert diff_res.views[0].silhouette_iou is not None and diff_res.views[0].silhouette_iou < 0.5
    assert diff_res.views[0].landmark_max_error_norm is not None and diff_res.views[0].landmark_max_error_norm > 0.1
    assert diff_res.views[0].worst_region is not None

    # Unmatched camera (shifted camera location) -> unverified, never falsely compared!
    moved_cam = replace(
        ref_front.camera,
        location=(ref_front.camera.location[0] + 0.5, ref_front.camera.location[1], ref_front.camera.location[2]),
    )
    unmatched_spec = ReferenceBundleSpec(
        source="external_reference",
        views=(
            ReferenceView(
                view_id="front",
                camera=moved_cam,
                silhouette_path=ref_sil_path,
            ),
        ),
    )
    unmatched_res = compare_with_reference(same_bundle, unmatched_spec)
    assert unmatched_res.views[0].cameras_matched is False
    assert unmatched_res.overall_status == "unverified"


# ---------------------------------------------------------------------------
# 7. F01 Negative-Pair Calibration & Same-Budget Framing Strategy Comparison
# ---------------------------------------------------------------------------


def test_f01_negative_pair_calibration_and_same_budget_framing_comparison() -> None:
    """Calibrate FP and FN separately across all 19 F01 pairs under one identical VLM token budget."""
    shared_budget = VlmProfile(
        name="shared_576_tokens",
        max_image_edge_px=672,
        tile_size_px=336,
        tokens_per_tile=144,
        max_images_per_call=4,
        max_vision_tokens_per_call=576,
    )
    # 1. Combined Measurement + VLM calibration across all 3 framing strategies.
    combined = calibrate_on_f01_pairs(_CORPUS, vlm_budget=shared_budget, use_measurements=True)
    assert set(combined) == {"single_overview", "multi_view", "multi_view_with_closeups"}

    s_single = combined["single_overview"]
    s_multi = combined["multi_view"]
    s_close = combined["multi_view_with_closeups"]

    # Every strategy strictly respects the exact same shared token budget!
    for summary in (s_single, s_multi, s_close):
        assert summary.within_budget is True
        assert summary.max_tokens_per_case <= shared_budget.max_vision_tokens_per_call
        # Combined measurement + VLM achieves ZERO false approvals and ZERO false rejections on F01!
        assert summary.false_positives == 0
        assert summary.false_approval_rate == 0.0
        assert summary.false_negatives == 0
        assert summary.false_rejection_rate == 0.0

    # Under the exact same VLM budget, close-ups give dramatically higher feature resolution (px)
    # AND fewer VLM-only false approvals than single_overview and multi_view!
    assert s_close.mean_min_feature_px > s_multi.mean_min_feature_px
    assert s_close.mean_min_feature_px > s_single.mean_min_feature_px
    assert s_single.vlm_only_false_approvals > s_multi.vlm_only_false_approvals
    assert s_multi.vlm_only_false_approvals > s_close.vlm_only_false_approvals
    assert s_single.measurement_rescues > 0

    # 2. VLM-only ablation proves why separate FP/FN calibration matters without measurements.
    vlm_only = calibrate_on_f01_pairs(_CORPUS, vlm_budget=shared_budget, use_measurements=False)
    assert vlm_only["single_overview"].false_positives > 0
    assert vlm_only["multi_view_with_closeups"].false_positives < vlm_only["single_overview"].false_positives


# ---------------------------------------------------------------------------
# 8. Explicit Unavailability Diagnostics & Publication / Acceptance Gating
# ---------------------------------------------------------------------------


def test_unavailable_projector_model_or_frame_never_approves_requested_review(tmp_path: Path) -> None:
    bundle = render_blockout_bundle(_square_handle_scene(), tmp_path / "diag_b", resolution=(96, 96))

    # A. Projector unavailable
    d_proj = check_visual_review_availability(
        requested=True, client=object(), projector_available=False, bundle=bundle,
    )
    assert d_proj.available is False
    assert d_proj.status == "unavailable"
    assert d_proj.reason == VisualReviewUnavailableReason.PROJECTOR_UNAVAILABLE

    # B. Model unavailable
    d_mod = check_visual_review_availability(requested=True, client=None, bundle=bundle)
    assert d_mod.available is False
    assert d_mod.reason == VisualReviewUnavailableReason.MODEL_UNAVAILABLE

    # C. Required closeup frame missing
    d_frame = check_visual_review_availability(
        requested=True, client=object(), projector_available=True, bundle=bundle, required_views=("closeup",),
    )
    assert d_frame.available is False
    assert d_frame.reason == VisualReviewUnavailableReason.MISSING_REQUIRED_FRAME
    assert "closeup" in d_frame.missing_views

    # Reconciling with an unavailable requested visual review MUST yield unverified, NEVER accepted!
    report = reconcile_measurements_and_observations(
        prompt="A wooden handle",
        bundle=bundle,
        visual_diagnostic=d_proj,
    )
    assert report.overall_status == "unverified"
    assert report.publication_status == "unverified"
    scene_block = to_scene_report_block(report)
    assert scene_block["status"] == "unverified"
    assert scene_block["diagnostic"]["reason"] == "projector_unavailable"

    pub_input = {
        "status": "ok",
        "acceptance": {"status": "ok"},
        "conformance": {"status": "ok"},
        "export": {"status": "ok"},
        "brief_validation": {"status": "ok"},
        "scene": scene_block,
        "combined_review": report.to_dict(),
    }
    assert _publication_status(pub_input) == "unverified"

    # Even if a buggy caller tried to force scene.status="approved" while diagnostic is unavailable,
    # _publication_status still blocks acceptance!
    tampered = {**pub_input, "scene": {**scene_block, "status": "approved"}}
    assert _publication_status(tampered) == "unverified"

    # verify_combined_acceptance also rejects an unavailable requested visual review!
    acc = verify_combined_acceptance({
        "status": "ok",
        "plan": {"parts": [{"id": "p"}], "instances": [{"id": "i", "part": "p"}], "root": "i"},
        "steps": [
            {"name": "Assembly Planning", "status": "completed"},
            {"name": "Part Geometry: p", "status": "completed"},
            {"name": "Part Material: p", "status": "completed"},
            {"name": "Assembly Composition", "status": "completed"},
        ],
        "part_geometries": [{"part_id": "p", "geometry": {"method": "mesh"}}],
        "part_materials": [{"part_id": "p", "material": {}}],
        "geometry": {"p": {"attempts": 1, "validation_errors": []}},
        "materials": {"p": {"attempts": 1, "validation_errors": []}},
        "composition_trace": {"attempts": 1, "validation_errors": []},
        "composition": {
            "settings": {"joints": []},
            "composition": {
                "instances": [{"id": "i"}],
                "bounds": {"min": [0, 0, 0], "max": [1, 1, 1]},
                "size_m": [1, 1, 1],
            },
        },
        "scene": scene_block,
        "combined_review": report.to_dict(),
    })
    assert acc["status"] == "failed"
    assert "visual_review_executed" in acc["failed"]
    assert "combined_review_verdict" in acc["failed"]


def test_async_two_phase_blind_vlm_and_projector_error_handling(tmp_path: Path) -> None:
    """Verify real async Phase 1 (blind multi-image) -> Phase 2 (reconcile) and projector failure capture."""
    bundle = render_blockout_bundle(_square_handle_scene(), tmp_path / "async_b", resolution=(96, 96))
    captured_calls: list[dict[str, Any]] = []

    class TwoPhaseFakeVLM(LLMClient):
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", response_format=None):
            system = messages[0]["content"]
            user = messages[1]["content"]
            captured_calls.append({"system": system, "user": user})
            if "factual visual observations" in system.lower():
                # Verify Phase 1 receives image_url parts AND never leaks the user prompt!
                assert isinstance(user, list)
                text_part = json.loads(user[0]["text"])
                assert "prompt" not in text_part
                assert "plan" not in text_part
                assert len(user) >= 2  # text + rendered PNG images
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({
                                    "observations": [
                                        {
                                            "observation_id": "obs_1",
                                            "target_id": "handle1",
                                            "view_id": "front",
                                            "pass_kind": "neutral_geometry",
                                            "aspect": "transitions",
                                            "visibility": "clearly_visible",
                                            "region": {"view_id": "front", "bbox_norm": [0.35, 0.1, 0.65, 0.9]},
                                            "finding": "sharp 90-degree flat edges, boxy corners",
                                            "observed_transitions": "sharp",
                                        },
                                    ],
                                }),
                            },
                        },
                    ],
                }
            # Phase 2 reconciliation: receives expectations + blind observations ONLY!
            req = json.loads(user)
            assert "expected_observables" in req
            assert "blind_observations" in req
            assert "plan" not in req
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({
                                "decisions": [
                                    {
                                        "expectation_id": "prompt:smooth_transitions",
                                        "status": "fail",
                                        "discrepancy_kind": "mismatch",
                                        "detail": "sharp boxy edges contradict smooth organic transitions",
                                        "observation_id": "obs_1",
                                    },
                                ],
                            }),
                        },
                    },
                ],
            }

    trace: dict[str, Any] = {}
    report = asyncio.run(
        run_combined_review(
            prompt="An organic handle with smooth transitions",
            bundle=bundle,
            client=TwoPhaseFakeVLM(),
            visual_review_requested=True,
            projector_available=True,
            trace=trace,
        ),
    )
    assert len(captured_calls) == 2
    assert report.visual_diagnostic.status == "ran"
    assert report.overall_status == "fail"
    assert report.publication_status == "rejected"
    assert "blind_observations" in trace
    assert "visual_reconciliation" in trace

    # Now simulate a missing vision projector error from the VLM endpoint!
    class BrokenProjectorVLM(LLMClient):
        async def chat_with_functions(self, messages, functions, function_call="auto", response_format=None):
            raise LLMError("llama.cpp server error: mmproj projector not loaded; image_url is not supported")

    broken_report = asyncio.run(
        run_combined_review(
            prompt="An organic handle with smooth transitions",
            bundle=bundle,
            client=BrokenProjectorVLM(),
            visual_review_requested=True,
            projector_available=True,
        ),
    )
    assert broken_report.visual_diagnostic.status == "unavailable"
    assert broken_report.visual_diagnostic.reason == VisualReviewUnavailableReason.PROJECTOR_UNAVAILABLE
    assert broken_report.overall_status == "unverified"
    assert broken_report.publication_status == "unverified"
    assert map_combined_to_publication_status(
        broken_report.results, visual_diagnostic=broken_report.visual_diagnostic,
    ) == "unverified"

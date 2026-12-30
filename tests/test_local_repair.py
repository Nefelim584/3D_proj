"""F28 tests: cross-pass local repair patches, routing, subgraph invalidation, tiered checks, and user edits."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from shapeforge.assembly_publication import _publication_status
from shapeforge.assembly_repair import BlockoutLock, Owner, Violation
from shapeforge.local_repair import (
    AffectedSubgraph,
    CandidateEvaluation,
    IncomparableCandidateError,
    LocalRepairEngine,
    LoopStopReason,
    PatchCost,
    PatchScopeViolationError,
    ProtectedProperty,
    RepairBudget,
    RepairPatch,
    RepairRevision,
    RepairTarget,
    RollbackReason,
    StageExecutors,
    StaleBaseRevisionError,
    TieredVerifiers,
    VerificationTier,
    build_add_region_detail_patch,
    build_change_finish_only_patch,
    build_preserve_shape_patch,
    build_rollback_patch,
    build_user_edit_patch,
    compare_candidates,
    compute_affected_subgraph,
    create_initial_revision,
    derive_revision_publication_status,
    fork_instance_design,
    plan_repair_strategy,
    route_root_cause,
    shape_digest,
    to_publication_local_repair_block,
    validate_patch_against_base,
)
from shapeforge.visual_critic import RepairStage, VerificationMethod, VerificationResult

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _vr(
    check_id: str,
    status: str = "pass",
    *,
    required: bool = True,
    stage: RepairStage = "secondary",
    method: VerificationMethod = VerificationMethod.MESH_MEASUREMENT,
    source: str | None = None,
    measured: Any = None,
    expected_range: dict[str, Any] | None = None,
    affected_ids: tuple[str, ...] = ("housing",),
    detail: str = "check detail",
) -> VerificationResult:
    return VerificationResult(
        check_id=check_id,
        status=status,  # type: ignore[arg-type]
        method=method,
        source=source or check_id,
        measured=measured,
        expected_range=expected_range,
        affected_ids=affected_ids,
        region=None,
        repair_stage=stage,
        detail=detail,
        required=required,
    )


def _sample_assembly_scene() -> dict[str, Any]:
    """Rich multi-part assembly with a shared design (4 legs), cavity wall, adjacent & far contacts, maps, cameras."""
    return {
        "plan": {
            "root": "housing_1",
            "size_m": [0.6, 0.4, 0.5],
            "instances": [
                {"id": "housing_1", "part": "housing"},
                {"id": "bracket_1", "part": "bracket"},
                {"id": "knob_1", "part": "knob"},
                {"id": "leg_fl", "part": "leg"},
                {"id": "leg_fr", "part": "leg"},
                {"id": "leg_bl", "part": "leg"},
                {"id": "leg_br", "part": "leg"},
            ],
            "joints": [
                {
                    "id": "contact_housing_bracket",
                    "parent": {"instance": "housing_1", "surface": "back_wall"},
                    "child": {"instance": "bracket_1", "surface": "mount_face"},
                },
                {
                    "id": "contact_housing_knob",
                    "parent": {"instance": "housing_1", "surface": "front_wall"},
                    "child": {"instance": "knob_1", "surface": "base"},
                },
                {
                    "id": "contact_housing_leg_fl",
                    "parent": {"instance": "housing_1", "surface": "bottom"},
                    "child": {"instance": "leg_fl", "surface": "top"},
                },
            ],
        },
        "parts": {
            "housing": {
                "part_id": "housing",
                "size_m": [0.6, 0.4, 0.3],
                "geometry": {"profile": "rounded_box", "wall_thickness_m": 0.012},
                "operations": [
                    {
                        "id": "cavity_back",
                        "op": "cavity_recess",
                        "wall": "back_wall",
                        "surface": "back_wall",
                        "cavity_depth_m": 0.003,
                    },
                    {
                        "id": "cavity_rim_bevel",
                        "op": "edge_bevel",
                        "depends_on": ["cavity_back"],
                        "surface": "back_wall",
                        "bevel_width_m": 0.001,
                    },
                ],
                "selectors": [
                    {"id": "sel_back_wall", "surface": "back_wall", "operation": "cavity_back"},
                    {"id": "sel_front_wall", "surface": "front_wall"},
                ],
                "material": {
                    "color": "#c8a97e",
                    "pattern": "oak_grain",
                    "grain_scale": 0.04,
                    "roughness": 0.45,
                },
            },
            "bracket": {
                "part_id": "bracket",
                "size_m": [0.15, 0.04, 0.12],
                "geometry": {"profile": "l_plate"},
                "material": {"color": "#333333", "metallic": 0.85, "roughness": 0.3},
            },
            "knob": {
                "part_id": "knob",
                "size_m": [0.04, 0.04, 0.03],
                "geometry": {"profile": "cylinder"},
                "material": {"color": "#b8860b", "metallic": 0.9, "roughness": 0.25},
            },
            "leg": {
                "part_id": "leg",
                "size_m": [0.04, 0.04, 0.2],
                "geometry": {"profile": "tapered_cylinder"},
                "material": {"color": "#5c4033", "pattern": "walnut", "roughness": 0.5},
            },
        },
        "maps": {
            "housing:base_color": {"id": "housing:base_color", "part": "housing", "channel": "base_color"},
            "housing:normal": {"id": "housing:normal", "part": "housing", "channel": "normal"},
            "housing:ao": {"id": "housing:ao", "part": "housing", "channel": "ao"},
            "bracket:ao": {"id": "bracket:ao", "part": "bracket", "channel": "ao"},
            "bracket:base_color": {"id": "bracket:base_color", "part": "bracket", "channel": "base_color"},
            "knob:base_color": {"id": "knob:base_color", "part": "knob", "channel": "base_color"},
            "leg:base_color": {"id": "leg:base_color", "part": "leg", "channel": "base_color"},
        },
        "cameras": [
            {"view_id": "cam_back_closeup", "target_ids": ["housing_1", "back_wall", "bracket_1"]},
            {"view_id": "cam_front", "target_ids": ["housing_1", "front_wall", "knob_1"]},
            {"view_id": "cam_legs", "target_ids": ["leg_fl", "leg_fr", "leg_bl", "leg_br"]},
            {"view_id": "cam_knob_macro", "target_ids": ["knob_1"]},
        ],
        "exports": {
            "glb": {"bound_maps": ["housing:base_color", "housing:normal", "housing:ao"]},
        },
    }


# ---------------------------------------------------------------------------
# 1. RepairPatch Contract & Stale-Base Rejection
# ---------------------------------------------------------------------------


def test_repair_patch_rejects_stale_base_revision() -> None:
    scene = _sample_assembly_scene()
    rev0 = create_initial_revision(
        scene,
        verification_results=[_vr("check:pattern", "pass", stage="micro")],
        views_evaluated=("cam_front",),
    )
    engine = LocalRepairEngine(rev0)

    # Apply a valid finish change to advance HEAD to rev1.
    patch_valid = build_change_finish_only_patch(
        rev0,
        target_parts=("housing",),
        finish_updates={"pattern": "herringbone"},
    )
    outcome = engine.apply_patch(patch_valid)
    assert outcome.accepted is True
    assert engine.current_revision.revision_hash != rev0.revision_hash

    # Now try applying a stale patch targeting rev0's outdated hash.
    stale_patch = build_change_finish_only_patch(
        rev0,
        target_parts=("housing",),
        finish_updates={"color": "#224466"},
        patch_id="stale_color_patch",
    )
    with pytest.raises(StaleBaseRevisionError, match="stale base revision"):
        validate_patch_against_base(stale_patch, engine.current_revision)

    with pytest.raises(StaleBaseRevisionError):
        engine.apply_patch(stale_patch)

    # Stale attempt must be logged with STALE_BASE rollback reason.
    assert engine.attempt_log[-1].patch_id == "stale_color_patch"
    assert engine.attempt_log[-1].rollback_reason is RollbackReason.STALE_BASE


def test_repair_patch_rejects_disallowed_params_ops_and_protected_properties() -> None:
    rev0 = create_initial_revision(_sample_assembly_scene())

    # Out-of-range parameter rejected.
    bad_range = RepairPatch(
        patch_id="bad_range",
        base_revision_hash=rev0.revision_hash,
        violation_source="cavity_depth",
        target=RepairTarget(stage="secondary", part_ids=("housing",)),
        allowed_parameters={"cavity_depth_m": (0.001, 0.008)},
        allowed_operations=("adjust_cavity",),
        protected_properties=(),
        expected_change="deepen cavity",
        cost=PatchCost(cost_units=1.0),
        parameter_updates={"cavity_depth_m": 0.05},
    )
    with pytest.raises(PatchScopeViolationError, match="outside allowed bounds"):
        validate_patch_against_base(bad_range, rev0)

    # Disallowed operation rejected.
    bad_op = RepairPatch(
        patch_id="bad_op",
        base_revision_hash=rev0.revision_hash,
        violation_source="bevel",
        target=RepairTarget(stage="secondary", part_ids=("housing",)),
        allowed_parameters={"bevel_width_m": (0.0005, 0.005)},
        allowed_operations=("adjust_bevel",),
        protected_properties=(),
        expected_change="adjust bevel",
        cost=PatchCost(cost_units=1.0),
        operation_edits=({"op": "rebuild_primary_mesh"},),
    )
    with pytest.raises(PatchScopeViolationError, match="disallowed op"):
        validate_patch_against_base(bad_op, rev0)

    # Protected identity field rejected.
    bad_id = RepairPatch(
        patch_id="bad_id",
        base_revision_hash=rev0.revision_hash,
        violation_source="proportions",
        target=RepairTarget(stage="blockout", part_ids=("housing",)),
        allowed_parameters={"id": "any"},
        allowed_operations=("adjust_proportion",),
        protected_properties=(),
        expected_change="rename part",
        cost=PatchCost(cost_units=1.0),
        parameter_updates={"id": "renamed_housing"},
    )
    with pytest.raises(PatchScopeViolationError, match="protected identity field"):
        validate_patch_against_base(bad_id, rev0)

    # Protected shape blocks shape-stage patch.
    shape_locked = RepairPatch(
        patch_id="violates_shape_lock",
        base_revision_hash=rev0.revision_hash,
        violation_source="profile",
        target=RepairTarget(stage="primary", part_ids=("housing",)),
        allowed_parameters={"roundness": (0.8, 1.0)},
        allowed_operations=("adjust_profile",),
        protected_properties=(ProtectedProperty(property_id="lock_shape", kind="shape"),),
        expected_change="alter profile",
        cost=PatchCost(cost_units=1.0),
        parameter_updates={"roundness": 0.95},
    )
    with pytest.raises(PatchScopeViolationError, match="shape is protected"):
        validate_patch_against_base(shape_locked, rev0)


# ---------------------------------------------------------------------------
# 2. Root-Cause Routing Across All Six Stages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "expected_stage", "req_planner", "req_geom"),
    [
        ("composition", "blockout", True, True),
        ("proportions", "blockout", True, True),
        ("состав и пропорции", "blockout", True, True),
        ("profile", "primary", False, True),
        ("through_hole", "primary", False, True),
        ("open_bore", "primary", False, True),
        ("recessed_seam", "secondary", False, True),
        ("edge_bevel", "secondary", False, True),
        ("cavity_recess", "secondary", False, True),
        ("швы и фаски", "secondary", False, True),
        ("recipe_color", "micro", False, False),
        ("grain_scale", "micro", False, False),
        ("pattern_swap", "micro", False, False),
        ("цвет и масштаб зерна", "micro", False, False),
        ("bake_artifact", "bake", False, False),
        ("ray_miss", "bake", False, False),
        ("island_bleed", "bake", False, False),
        ("normal_polarity", "bake", False, False),
        ("bake_seam", "bake", False, False),
        ("missing_map", "export", False, False),
        ("lost_map", "export", False, False),
        ("glb_missing_channel", "export", False, False),
        ("потерянная карта", "export", False, False),
    ],
)
def test_root_cause_routing_all_six_stages(
    source: str,
    expected_stage: RepairStage,
    req_planner: bool,
    req_geom: bool,
) -> None:
    route = route_root_cause(source)
    assert route.stage == expected_stage
    assert route.requires_planner is req_planner
    assert route.requires_geometry is req_geom
    assert route.default_allowed_operations


def test_root_cause_routing_accepts_verification_result_and_violation() -> None:
    vr_bore = _vr("check:open_bore", "fail", stage="primary", source="open_bore", detail="bore blocked")
    assert route_root_cause(vr_bore).stage == "primary"

    vr_export = _vr("check:glb_maps", "fail", stage="export", source="missing_map", detail="normal missing in GLB")
    assert route_root_cause(vr_export).stage == "export"

    v_material = Violation(
        code="wrong_color",
        stage="material",
        elements=("housing",),
        frame="local",
        measured={"color": "#ffffff"},
        expected="dark walnut color",
        owned_by=Owner.MATERIAL,
        fields=frozenset({"shade_color"}),
    )
    assert route_root_cause(v_material).stage == "micro"


# ---------------------------------------------------------------------------
# 3. Deterministic-First Strategy vs Selective LLM Escalation
# ---------------------------------------------------------------------------


def test_deterministic_first_solves_in_range_without_llm() -> None:
    rev0 = create_initial_revision(_sample_assembly_scene())

    # 1. Grain scale in allowed range -> deterministic, 0 LLM calls.
    defect_grain = _vr(
        "check:grain_scale",
        "fail",
        stage="micro",
        method=VerificationMethod.MAP_ANALYSIS,
        source="grain_scale",
        measured={"value": 0.04},
        expected_range={"min": 0.008, "max": 0.015},
        affected_ids=("housing",),
    )
    dec_grain = plan_repair_strategy(rev0, defect_grain)
    assert dec_grain.strategy == "deterministic"
    assert dec_grain.deterministic_possible is True
    assert dec_grain.needs_llm is False
    assert dec_grain.proposed_patch is not None
    assert dec_grain.proposed_patch.cost.estimated_llm_calls == 0
    assert 0.008 <= dec_grain.proposed_patch.parameter_updates["grain_scale"] <= 0.015

    # 2. Normal polarity flip in Bake -> deterministic, 0 LLM calls.
    defect_bake = _vr(
        "check:normal_polarity",
        "fail",
        stage="bake",
        method=VerificationMethod.MAP_ANALYSIS,
        source="normal_polarity",
        measured={"green_polarity": "directx"},
        expected_range={"green_polarity": "opengl"},
        affected_ids=("housing",),
    )
    dec_bake = plan_repair_strategy(rev0, defect_bake)
    assert dec_bake.strategy == "deterministic"
    assert dec_bake.needs_llm is False
    assert dec_bake.proposed_patch is not None
    assert dec_bake.proposed_patch.parameter_updates["flip_normal_g"] is True

    # 3. Missing export map -> deterministic rebind, 0 LLM calls.
    defect_export = _vr(
        "check:missing_map",
        "fail",
        stage="export",
        method=VerificationMethod.ANALYTIC,
        source="missing_map",
        measured={"missing_channel": "roughness"},
        expected_range={"missing_channel": "roughness"},
        affected_ids=("housing",),
    )
    dec_export = plan_repair_strategy(rev0, defect_export)
    assert dec_export.strategy == "deterministic"
    assert dec_export.needs_llm is False
    assert dec_export.proposed_patch is not None
    assert dec_export.proposed_patch.target.stage == "export"
    assert dec_export.proposed_patch.parameter_updates["rebind_maps"] == ["roughness"]


def test_llm_escalation_only_for_substantive_design_choice_never_for_bake_export() -> None:
    rev0 = create_initial_revision(_sample_assembly_scene())

    # Substantive silhouette form choice -> escalates to LLM with bounded local packet (never full plan!).
    defect_silhouette = _vr(
        "prompt:asymmetric_silhouette",
        "fail",
        stage="primary",
        method=VerificationMethod.VLM_OBSERVATION,
        source="asymmetric_silhouette",
        measured={"silhouette": "symmetric_box"},
        expected_range=None,
        affected_ids=("housing",),
        detail="silhouette should taper asymmetrically on the left side",
    )
    dec_llm = plan_repair_strategy(rev0, defect_silhouette)
    assert dec_llm.strategy == "llm_design"
    assert dec_llm.needs_llm is True
    assert dec_llm.bounded_llm_packet is not None
    assert dec_llm.bounded_llm_packet["stage"] == "primary"
    assert "previous_plan" not in dec_llm.bounded_llm_packet
    assert "plan" not in dec_llm.bounded_llm_packet

    # Out-of-allowed-range bake parameter -> NEVER escalates to LLM; reports unresolvable & upstream stage.
    defect_unsolvable_bake = _vr(
        "check:cage_bleed",
        "fail",
        stage="bake",
        method=VerificationMethod.MAP_ANALYSIS,
        source="cage_bleed",
        measured={"value": 0.08},
        expected_range={"min": 0.2, "max": 0.3},  # outside allowed cage_extrusion_m [0.0002, 0.05]
        affected_ids=("housing",),
    )
    dec_no_llm = plan_repair_strategy(rev0, defect_unsolvable_bake)
    assert dec_no_llm.strategy == "unresolvable"
    assert dec_no_llm.needs_llm is False
    assert dec_no_llm.recommended_upstream_stage == "secondary"

    # Physically unreachable F09 Violation (roll along joint axis) -> unresolvable, 0 LLM calls.
    unreach = Violation(
        code="joint_slide",
        stage="composition",
        elements=("leg_fl",),
        frame="world",
        measured={"along": "+z", "axis": "+z"},
        expected="move joint along +z",
        owned_by=Owner.COMPOSITION,
        fields=frozenset({"roll"}),
    )
    dec_unreach = plan_repair_strategy(rev0, unreach)
    assert dec_unreach.strategy == "unresolvable"
    assert dec_unreach.needs_llm is False


# ---------------------------------------------------------------------------
# 4. Acceptance #1 & #2 + Shared Design Impact & Single-Copy Fork
# ---------------------------------------------------------------------------


def test_acceptance_pattern_swap_never_calls_planner_or_geometry() -> None:
    """Acceptance #1: замена рисунка не вызывает планировщика и геометрию."""
    scene = _sample_assembly_scene()
    rev0 = create_initial_revision(
        scene,
        verification_results=[
            _vr("check:wall_thickness", "pass", stage="secondary"),
            _vr("check:pattern", "fail", stage="micro", method=VerificationMethod.MAP_ANALYSIS),
        ],
        views_evaluated=("cam_front",),
    )
    called_stages: list[str] = []

    def forbid_stage(name: str):
        def _fn(sc: dict[str, Any], patch: RepairPatch, sub: AffectedSubgraph) -> dict[str, Any]:
            called_stages.append(name)
            raise AssertionError(f"forbidden stage {name!r} was called during pattern swap!")
        return _fn

    def micro_exec(sc: dict[str, Any], patch: RepairPatch, sub: AffectedSubgraph) -> dict[str, Any]:
        called_stages.append("micro")
        sc["parts"]["housing"]["material"]["pattern"] = patch.parameter_updates["pattern"]
        return sc

    def bake_exec(sc: dict[str, Any], patch: RepairPatch, sub: AffectedSubgraph) -> dict[str, Any]:
        called_stages.append("bake")
        # Only housing:base_color should be in affected_maps (NOT normal, NOT ao, NOT other parts).
        assert sub.affected_maps == ("housing:base_color",)
        sc["maps"]["housing:base_color"]["pattern"] = sc["parts"]["housing"]["material"]["pattern"]
        return sc

    def export_exec(sc: dict[str, Any], patch: RepairPatch, sub: AffectedSubgraph) -> dict[str, Any]:
        called_stages.append("export")
        sc["exports"]["glb"]["updated_pattern"] = sc["parts"]["housing"]["material"]["pattern"]
        return sc

    def tier3_check(
        base: RepairRevision, cand: RepairRevision, patch: RepairPatch, sub: AffectedSubgraph,
    ):
        pat = cand.scene["parts"]["housing"]["material"]["pattern"]
        return (
            [_vr("check:pattern", "pass" if pat == "stripes" else "fail", stage="micro")],
            ("cam_front",),
            0.8,
        )

    engine = LocalRepairEngine(
        rev0,
        executors=StageExecutors(
            blockout=forbid_stage("blockout"),
            primary=forbid_stage("primary"),
            secondary=forbid_stage("secondary"),
            micro=micro_exec,
            bake=bake_exec,
            export=export_exec,
        ),
        verifiers=TieredVerifiers(tier3_expensive=tier3_check),
    )

    patch = build_change_finish_only_patch(
        rev0,
        target_parts=("housing",),
        finish_updates={"pattern": "stripes"},
    )
    outcome = engine.apply_patch(patch)
    assert outcome.accepted is True
    assert called_stages == ["micro", "bake", "export"]
    assert "blockout" in outcome.subgraph.skipped_stages
    assert "primary" in outcome.subgraph.skipped_stages
    assert "secondary" in outcome.subgraph.skipped_stages
    assert outcome.subgraph.affected_contacts == ()
    assert outcome.subgraph.neighbor_instances == ()
    assert "cam_knob_macro" not in outcome.subgraph.affected_cameras
    assert shape_digest(rev0.scene) == shape_digest(engine.current_revision.scene)
    assert engine.current_revision.scene["parts"]["housing"]["material"]["pattern"] == "stripes"


def test_acceptance_cavity_fix_rechecks_its_wall_and_adjacent_contact() -> None:
    """Acceptance #2: исправление одной выемки повторно проверяет её стенку и соседний контакт."""
    scene = _sample_assembly_scene()
    rev0 = create_initial_revision(
        scene,
        verification_results=[
            _vr(
                "check:cavity_depth",
                "fail",
                stage="secondary",
                measured={"cavity_depth_m": 0.003, "operation_id": "cavity_back", "wall": "back_wall"},
                expected_range={"min": 0.005, "max": 0.007},
                affected_ids=("housing",),
            ),
            _vr("check:back_wall_thickness", "pass", stage="secondary", affected_ids=("housing",)),
            _vr(
                "check:contact_housing_bracket",
                "pass",
                stage="secondary",
                affected_ids=("housing_1", "bracket_1"),
            ),
        ],
        views_evaluated=("cam_back_closeup",),
    )

    rechecked_walls: list[str] = []
    rechecked_contacts: list[str] = []
    called_stages: list[str] = []

    def forbid_early(name: str):
        def _fn(sc: dict[str, Any], patch: RepairPatch, sub: AffectedSubgraph) -> dict[str, Any]:
            raise AssertionError(f"stage {name!r} must not run for secondary cavity repair")
        return _fn

    def secondary_exec(sc: dict[str, Any], patch: RepairPatch, sub: AffectedSubgraph) -> dict[str, Any]:
        called_stages.append("secondary")
        new_depth = patch.parameter_updates["cavity_depth_m"]
        sc["parts"]["housing"]["operations"][0]["cavity_depth_m"] = new_depth
        return sc

    def tier1_local(base: RepairRevision, cand: RepairRevision, patch: RepairPatch, sub: AffectedSubgraph):
        rechecked_walls.extend(sub.affected_surfaces)
        depth = cand.scene["parts"]["housing"]["operations"][0]["cavity_depth_m"]
        wall_t = cand.scene["parts"]["housing"]["geometry"]["wall_thickness_m"]
        remaining_wall = wall_t - depth
        return [
            _vr(
                "check:cavity_depth",
                "pass" if 0.005 <= depth <= 0.007 else "fail",
                stage="secondary",
                measured={"cavity_depth_m": depth},
            ),
            _vr(
                "check:back_wall_thickness",
                "pass" if remaining_wall >= 0.004 else "fail",
                stage="secondary",
                measured={"remaining_wall_m": remaining_wall},
            ),
        ]

    def tier2_neighbor(base: RepairRevision, cand: RepairRevision, patch: RepairPatch, sub: AffectedSubgraph):
        rechecked_contacts.extend(sub.affected_contacts)
        # Adjacent contact must be checked; unrelated front_wall knob contact must NOT be pulled in.
        return [
            _vr(
                "check:contact_housing_bracket",
                "pass",
                stage="secondary",
                affected_ids=("housing_1", "bracket_1"),
            )
        ]

    engine = LocalRepairEngine(
        rev0,
        executors=StageExecutors(
            blockout=forbid_early("blockout"),
            primary=forbid_early("primary"),
            secondary=secondary_exec,
        ),
        verifiers=TieredVerifiers(tier1_local=tier1_local, tier2_neighbor=tier2_neighbor),
    )

    decision = plan_repair_strategy(rev0, rev0.verification_results[0])
    assert decision.strategy == "deterministic"
    assert decision.proposed_patch is not None

    outcome = engine.apply_patch(decision.proposed_patch)
    assert outcome.accepted is True
    assert called_stages == ["secondary"]
    # Subgraph traced the cavity, dependent rim bevel, back wall, selector, adjacent contact, and neighbor.
    assert "cavity_back" in outcome.subgraph.affected_operations
    assert "cavity_rim_bevel" in outcome.subgraph.affected_operations
    assert "back_wall" in outcome.subgraph.affected_surfaces
    assert "housing:sel_back_wall" in outcome.subgraph.affected_selectors
    assert outcome.subgraph.affected_contacts == ("contact_housing_bracket",)
    assert outcome.subgraph.neighbor_instances == ("bracket_1",)
    # Unrelated front_wall contact to knob was NOT invalidated.
    assert "contact_housing_knob" not in outcome.subgraph.affected_contacts
    assert "knob_1" not in outcome.subgraph.neighbor_instances
    # Both the cavity wall (Tier 1) and adjacent contact (Tier 2) were explicitly re-checked.
    assert "back_wall" in rechecked_walls
    assert "contact_housing_bracket" in rechecked_contacts
    assert outcome.tiers_executed[0].tier is VerificationTier.LOCAL_CHEAP
    assert outcome.tiers_executed[0].ran is True
    assert outcome.tiers_executed[1].tier is VerificationTier.NEIGHBOR
    assert outcome.tiers_executed[1].ran is True


def test_shared_design_shows_all_copies_and_single_copy_fork_isolates_siblings() -> None:
    scene = _sample_assembly_scene()
    rev0 = create_initial_revision(scene)

    # 1. Editing shared design `leg` shows all 4 affected copies explicitly.
    shared_target = RepairTarget(stage="micro", part_ids=("leg",))
    sub_shared = compute_affected_subgraph(scene, shared_target)
    assert sub_shared.requires_fork is False
    assert sub_shared.shared_design_impacts == {"leg": ("leg_bl", "leg_br", "leg_fl", "leg_fr")}
    assert sub_shared.affected_instances == ("leg_bl", "leg_br", "leg_fl", "leg_fr")

    # 2. Editing a single copy `leg_fl` with isolate_instance=True explicitly forks it away from shared `leg`.
    engine = LocalRepairEngine(rev0)
    isolated_patch = build_change_finish_only_patch(
        rev0,
        target_instances=("leg_fl",),
        isolate_instance=True,
        finish_updates={"color": "#aa1122"},
    )
    sub_iso = engine.preview_impact(isolated_patch)
    assert sub_iso.requires_fork is True
    assert sub_iso.fork_plan == {"leg_fl": "leg__fork_leg_fl"}
    assert sub_iso.untouched_sibling_copies == {"leg": ("leg_bl", "leg_br", "leg_fr")}

    outcome = engine.apply_patch(isolated_patch)
    assert outcome.accepted is True
    new_scene = engine.current_revision.scene
    # leg_fl now points to the forked design with new color; sibling copies keep original shared design untouched.
    insts = {item["id"]: item["part"] for item in new_scene["plan"]["instances"]}
    assert insts["leg_fl"] == "leg__fork_leg_fl"
    assert insts["leg_fr"] == "leg"
    assert insts["leg_bl"] == "leg"
    assert insts["leg_br"] == "leg"
    assert new_scene["parts"]["leg__fork_leg_fl"]["material"]["color"] == "#aa1122"
    assert new_scene["parts"]["leg__fork_leg_fl"]["forked_from"] == "leg"
    assert new_scene["parts"]["leg"]["material"]["color"] == "#5c4033"

    # Direct helper smoke test.
    forked_scene, orig, forked = fork_instance_design(scene, "leg_br")
    assert orig == "leg" and forked == "leg__fork_leg_br"
    assert forked_scene["parts"]["leg__fork_leg_br"]["forked_for_instance"] == "leg_br"


# ---------------------------------------------------------------------------
# 5. Isolated Revision Execution & Tiered Verification Short-Circuit
# ---------------------------------------------------------------------------


def test_tiered_verification_short_circuits_on_tier1_and_tier2_failures() -> None:
    scene = _sample_assembly_scene()
    snapshot_before = copy.deepcopy(scene)
    rev0 = create_initial_revision(
        scene,
        verification_results=[
            _vr("check:cavity_depth", "fail", stage="secondary"),
            _vr("check:back_wall_thickness", "pass", stage="secondary"),
            _vr("check:contact_housing_bracket", "pass", stage="secondary"),
        ],
        views_evaluated=("cam_back_closeup",),
    )

    calls: list[str] = []

    # Case A: Tier 1 fails (wall too thin) -> Tier 2 and Tier 3 MUST NOT RUN.
    engine_t1 = LocalRepairEngine(
        rev0,
        verifiers=TieredVerifiers(
            tier1_local=lambda b, c, p, s: (
                calls.append("tier1") or [_vr("check:back_wall_thickness", "fail", stage="secondary")]
            ),
            tier2_neighbor=lambda b, c, p, s: calls.append("tier2") or [],
            tier3_expensive=lambda b, c, p, s: (calls.append("tier3") or [], ("cam_back_closeup",), 0.9),
        ),
    )
    patch = RepairPatch(
        patch_id="too_deep_cavity",
        base_revision_hash=rev0.revision_hash,
        violation_source="cavity_depth",
        target=RepairTarget(
            stage="secondary",
            part_ids=("housing",),
            operation_ids=("cavity_back",),
            surface_regions=("back_wall",),
        ),
        allowed_parameters={"cavity_depth_m": (0.001, 0.02)},
        allowed_operations=("adjust_cavity",),
        protected_properties=(),
        expected_change="deepen cavity",
        cost=PatchCost(cost_units=1.0),
        parameter_updates={"cavity_depth_m": 0.011},
    )
    out1 = engine_t1.apply_patch(patch)
    assert out1.accepted is False
    assert out1.rollback_reason is RollbackReason.TIER1_LOCAL_FAILED
    assert calls == ["tier1"]
    assert out1.tiers_executed[1].ran is False
    assert out1.tiers_executed[1].skipped_reason == "short_circuited_by_tier1_failure"
    assert out1.tiers_executed[2].ran is False
    assert out1.tiers_executed[2].skipped_reason == "short_circuited_by_tier1_failure"
    # Base revision scene was never mutated.
    assert rev0.scene == snapshot_before
    assert engine_t1.current_revision.revision_hash == rev0.revision_hash

    # Case B: Tier 1 passes, Tier 2 neighbor contact fails -> Tier 3 MUST NOT RUN.
    calls.clear()
    engine_t2 = LocalRepairEngine(
        rev0,
        verifiers=TieredVerifiers(
            tier1_local=lambda b, c, p, s: (
                calls.append("tier1") or [_vr("check:cavity_depth", "pass", stage="secondary")]
            ),
            tier2_neighbor=lambda b, c, p, s: (
                calls.append("tier2") or [_vr("check:contact_housing_bracket", "fail", stage="secondary")]
            ),
            tier3_expensive=lambda b, c, p, s: (calls.append("tier3") or [], ("cam_back_closeup",), 0.99),
        ),
    )
    out2 = engine_t2.apply_patch(patch)
    assert out2.accepted is False
    assert out2.rollback_reason is RollbackReason.TIER2_NEIGHBOR_FAILED
    assert calls == ["tier1", "tier2"]
    assert out2.tiers_executed[2].ran is False
    assert out2.tiers_executed[2].skipped_reason == "short_circuited_by_tier2_failure"
    assert engine_t2.current_revision.revision_hash == rev0.revision_hash


# ---------------------------------------------------------------------------
# 6. Candidate Comparison, Mandatory Non-Compensation & Acceptance #3
# ---------------------------------------------------------------------------


def test_acceptance_patch_fixing_one_defect_at_cost_of_another_mandatory_is_rejected() -> None:
    """Acceptance #3: патч, устранивший один дефект ценой другого обязательного, не становится текущей ревизией."""
    rev0 = create_initial_revision(
        _sample_assembly_scene(),
        verification_results=[
            _vr("check:cavity_depth", "fail", stage="secondary"),
            _vr("check:through_hole_open", "pass", stage="primary"),
        ],
        views_evaluated=("cam_back_closeup", "cam_front"),
        aesthetic_score=0.5,
    )

    # Candidate fixes cavity_depth AND boosts aesthetic score to 0.99, but breaks mandatory through_hole_open.
    def tier3_regression(base: RepairRevision, cand: RepairRevision, patch: RepairPatch, sub: AffectedSubgraph):
        return (
            [
                _vr("check:cavity_depth", "pass", stage="secondary"),
                _vr("check:through_hole_open", "fail", stage="primary"),
            ],
            ("cam_back_closeup", "cam_front"),
            0.99,
        )

    engine = LocalRepairEngine(rev0, verifiers=TieredVerifiers(tier3_expensive=tier3_regression))
    patch = RepairPatch(
        patch_id="regressive_cavity_fix",
        base_revision_hash=rev0.revision_hash,
        violation_source="cavity_depth",
        target=RepairTarget(stage="secondary", part_ids=("housing",), operation_ids=("cavity_back",)),
        allowed_parameters={"cavity_depth_m": (0.001, 0.01)},
        allowed_operations=("adjust_cavity",),
        protected_properties=(),
        expected_change="deepen cavity",
        cost=PatchCost(cost_units=1.0),
        parameter_updates={"cavity_depth_m": 0.006},
        source_check_ids=("check:cavity_depth",),
    )
    outcome = engine.apply_patch(patch)
    assert outcome.accepted is False
    assert outcome.rollback_reason is RollbackReason.MANDATORY_REGRESSION
    assert outcome.comparison is not None
    assert outcome.comparison.mandatory_regressions["regressive_cavity_fix"] == ("check:through_hole_open",)
    # Current revision MUST remain rev0!
    assert engine.current_revision.revision_hash == rev0.revision_hash


def test_compare_candidates_same_checks_views_non_compensation_and_preference_threshold() -> None:
    baseline = CandidateEvaluation(
        candidate_id="baseline",
        revision_hash="h0",
        results=(
            _vr("m1", "fail"),
            _vr("m2", "pass"),
            _vr("pref1", "fail", required=False),
        ),
        views_evaluated=("front", "side"),
        aesthetic_score=0.4,
    )

    # Mismatched views raises IncomparableCandidateError in strict mode.
    wrong_views = CandidateEvaluation(
        candidate_id="wrong_views",
        revision_hash="h1",
        results=(_vr("m1", "pass"), _vr("m2", "pass"), _vr("pref1", "pass", required=False)),
        views_evaluated=("front",),
        aesthetic_score=0.95,
    )
    with pytest.raises(IncomparableCandidateError):
        compare_candidates(baseline, [wrong_views])

    # High aesthetics CANNOT compensate for keeping mandatory failure vs fixing mandatory failure.
    pretty_but_failing = CandidateEvaluation(
        candidate_id="pretty_fail",
        revision_hash="h2",
        results=(_vr("m1", "fail"), _vr("m2", "pass"), _vr("pref1", "pass", required=False)),
        views_evaluated=("front", "side"),
        aesthetic_score=1.0,
    )
    plain_but_passing = CandidateEvaluation(
        candidate_id="plain_pass",
        revision_hash="h3",
        results=(_vr("m1", "pass"), _vr("m2", "pass"), _vr("pref1", "fail", required=False)),
        views_evaluated=("front", "side"),
        aesthetic_score=0.1,
    )
    comp = compare_candidates(baseline, [pretty_but_failing, plain_but_passing])
    assert comp.selected_over_baseline is True
    assert comp.winner_id == "plain_pass"

    # Preference-only improvement below threshold (0.02 < 0.05) rejected; >= 0.05 accepted.
    clean_base = CandidateEvaluation(
        candidate_id="clean_base",
        revision_hash="hb",
        results=(_vr("m1", "pass"), _vr("m2", "pass")),
        views_evaluated=("front",),
        aesthetic_score=0.70,
    )
    tiny_gain = CandidateEvaluation(
        candidate_id="tiny_gain",
        revision_hash="ht",
        results=(_vr("m1", "pass"), _vr("m2", "pass")),
        views_evaluated=("front",),
        aesthetic_score=0.72,
    )
    real_gain = CandidateEvaluation(
        candidate_id="real_gain",
        revision_hash="hr",
        results=(_vr("m1", "pass"), _vr("m2", "pass")),
        views_evaluated=("front",),
        aesthetic_score=0.80,
    )
    c_tiny = compare_candidates(clean_base, [tiny_gain], min_preference_improvement=0.05)
    assert c_tiny.selected_over_baseline is False
    assert c_tiny.rejected_reasons["tiny_gain"] is RollbackReason.BELOW_IMPROVEMENT_THRESHOLD

    c_real = compare_candidates(clean_base, [tiny_gain, real_gain], min_preference_improvement=0.05)
    assert c_real.selected_over_baseline is True
    assert c_real.winner_id == "real_gain"


# ---------------------------------------------------------------------------
# 7 & 8. Bounded Repair Loop, Caps, Cycle/No-Progress, Budget Preservation & Status Non-Transfer
# ---------------------------------------------------------------------------


def test_repair_loop_caps_candidates_repeats_cost_time_and_detects_no_progress_and_cycles() -> None:
    scene = _sample_assembly_scene()
    rev0 = create_initial_revision(
        scene,
        verification_results=[_vr("check:grain_scale", "fail", stage="micro")],
        views_evaluated=("cam_front",),
    )

    # 1. Candidate cap per round + no-progress stop.
    seen_patches: list[str] = []

    def gen_five(rev: RepairRevision, defect: Any, dec: Any):
        return [
            RepairPatch(
                patch_id=f"cand_{i}",
                base_revision_hash=rev.revision_hash,
                violation_source="grain_scale",
                target=RepairTarget(stage="micro", part_ids=("housing",)),
                allowed_parameters={"grain_scale": (0.001, 0.2)},
                allowed_operations=("set_grain_scale",),
                protected_properties=(),
                expected_change=f"try grain {i}",
                cost=PatchCost(cost_units=1.0),
                parameter_updates={"grain_scale": 0.04 + 0.001 * i},
            )
            for i in range(5)
        ]

    def always_fail_t3(base: RepairRevision, cand: RepairRevision, patch: RepairPatch, sub: AffectedSubgraph):
        seen_patches.append(patch.patch_id)
        return ([_vr("check:grain_scale", "fail", stage="micro")], ("cam_front",), 0.5)

    engine = LocalRepairEngine(
        rev0,
        verifiers=TieredVerifiers(tier3_expensive=always_fail_t3),
        budget=RepairBudget(
            max_candidates_per_round=2,
            max_repeats_per_defect=3,
            max_no_progress_steps=1,
            max_total_attempts=10,
        ),
    )
    out = engine.run_repair_loop(
        lambda r: [x for x in r.verification_results if x.status != "pass"],
        candidate_generator=gen_five,
    )
    assert out.stop_reason is LoopStopReason.NO_PROGRESS
    assert len(seen_patches) == 2  # strictly capped by max_candidates_per_round=2
    assert len(out.attempt_log) == 2

    # 2. Cost budget stop.
    engine_cost = LocalRepairEngine(
        rev0,
        verifiers=TieredVerifiers(tier3_expensive=always_fail_t3),
        budget=RepairBudget(max_candidates_per_round=3, max_total_cost_units=2.0, max_no_progress_steps=5),
    )
    out_cost = engine_cost.run_repair_loop(
        lambda r: [x for x in r.verification_results if x.status != "pass"],
        candidate_generator=gen_five,
    )
    assert out_cost.stop_reason is LoopStopReason.COST_BUDGET_EXHAUSTED

    # 3. Time budget stop via deterministic clock.
    now = [0.0]

    def fake_clock() -> float:
        now[0] += 5.0
        return now[0]

    engine_time = LocalRepairEngine(
        rev0,
        verifiers=TieredVerifiers(tier3_expensive=always_fail_t3),
        budget=RepairBudget(max_total_seconds=8.0, max_no_progress_steps=5),
    )
    out_time = engine_time.run_repair_loop(
        lambda r: [x for x in r.verification_results if x.status != "pass"],
        candidate_generator=gen_five,
        clock=fake_clock,
    )
    assert out_time.stop_reason is LoopStopReason.TIME_BUDGET_EXHAUSTED

    # 4. Cycle detection (A -> B -> A).
    rev_a = create_initial_revision(
        scene,
        verification_results=[_vr("check:step", "fail", stage="micro"), _vr("check:step2", "fail", stage="micro")],
        views_evaluated=("cam_front",),
    )
    round_num = [0]

    def gen_cycle(rev: RepairRevision, defect: Any, dec: Any):
        round_num[0] += 1
        # Round 1 fixes check:step (#111111); Round 2 toggles back to state A (#c8a97e).
        color = "#111111" if round_num[0] == 1 else "#c8a97e"
        return [
            RepairPatch(
                patch_id=f"cycle_{round_num[0]}",
                base_revision_hash=rev.revision_hash,
                violation_source="color",
                target=RepairTarget(stage="micro", part_ids=("housing",)),
                allowed_parameters={"color": "any"},
                allowed_operations=("set_color",),
                protected_properties=(),
                expected_change="toggle color",
                cost=PatchCost(cost_units=1.0),
                parameter_updates={"color": color},
            )
        ]

    def eval_cycle(base: RepairRevision, cand: RepairRevision, patch: RepairPatch, sub: AffectedSubgraph):
        c = cand.scene["parts"]["housing"]["material"]["color"]
        step1 = _vr("check:step", "pass" if c == "#111111" else "fail", stage="micro")
        step2 = _vr("check:step2", "fail", stage="micro")
        return ([step1, step2], ("cam_front",), 0.5)

    engine_cyc = LocalRepairEngine(
        rev_a,
        verifiers=TieredVerifiers(tier3_expensive=eval_cycle),
        budget=RepairBudget(max_repeats_per_defect=4, max_no_progress_steps=4, max_total_attempts=6),
    )
    out_cyc = engine_cyc.run_repair_loop(
        lambda r: [x for x in r.verification_results if x.status != "pass"],
        candidate_generator=gen_cycle,
    )
    assert out_cyc.stop_reason is LoopStopReason.CYCLE
    assert any(e.rollback_reason is RollbackReason.CYCLE_DETECTED for e in out_cyc.attempt_log)

    # 5. Per-defect repeat cap stops with DEFECT_REPEAT_LIMIT.
    engine_rep = LocalRepairEngine(
        rev0,
        verifiers=TieredVerifiers(tier3_expensive=always_fail_t3),
        budget=RepairBudget(
            max_candidates_per_round=1,
            max_repeats_per_defect=2,
            max_no_progress_steps=5,
            max_total_attempts=10,
        ),
    )
    out_rep = engine_rep.run_repair_loop(
        lambda r: [x for x in r.verification_results if x.status != "pass"],
        candidate_generator=gen_five,
    )
    assert out_rep.stop_reason is LoopStopReason.DEFECT_REPEAT_LIMIT

    # 6. LLM escalation path in run_repair_loop invokes llm_proposer with bounded packet when needed.
    sil_defect = _vr(
        "prompt:asymmetric_silhouette",
        "fail",
        stage="primary",
        method=VerificationMethod.VLM_OBSERVATION,
        source="asymmetric_silhouette",
        affected_ids=("housing",),
    )
    rev_sil = create_initial_revision(scene, verification_results=[sil_defect], views_evaluated=("cam_front",))
    llm_packets: list[dict[str, Any]] = []

    def llm_propose(packet: dict[str, Any], rev: RepairRevision):
        llm_packets.append(packet)
        return [
            RepairPatch(
                patch_id="llm_taper_fix",
                base_revision_hash=rev.revision_hash,
                violation_source="asymmetric_silhouette",
                target=RepairTarget(stage="primary", part_ids=("housing",)),
                allowed_parameters={"taper_ratio": (0.2, 1.0)},
                allowed_operations=("adjust_taper",),
                protected_properties=(),
                expected_change="introduce left-side taper",
                cost=PatchCost(estimated_llm_calls=1, cost_units=3.0),
                parameter_updates={"taper_ratio": 0.65},
                strategy="llm_design",
                source_check_ids=("prompt:asymmetric_silhouette",),
            )
        ]

    engine_llm = LocalRepairEngine(
        rev_sil,
        verifiers=TieredVerifiers(
            tier3_expensive=lambda b, c, p, s: (
                [_vr("prompt:asymmetric_silhouette", "pass", stage="primary")],
                ("cam_front",),
                0.85,
            ),
        ),
    )
    out_llm = engine_llm.run_repair_loop(
        lambda r: [x for x in r.verification_results if x.status != "pass"],
        llm_proposer=llm_propose,
    )
    assert out_llm.stop_reason is LoopStopReason.FIXED
    assert len(llm_packets) == 1
    assert llm_packets[0]["stage"] == "primary"
    assert "plan" not in llm_packets[0]
    assert out_llm.publication_status == "accepted"


def test_budget_exhaustion_preserves_last_valid_and_never_transfers_accepted_status() -> None:
    """Item 8: preserve last valid intermediate result & unresolved requirements separately; no status transfer."""
    scene = _sample_assembly_scene()
    rev0 = create_initial_revision(
        scene,
        publication_status="accepted",
        verification_results=[
            _vr("check:wall", "pass", stage="secondary"),
            _vr("check:finish", "pass", stage="micro"),
        ],
        views_evaluated=("cam_front",),
    )
    assert rev0.publication_status == "accepted"

    # Simulate a new requirement check:new_req failing while old rev0 was accepted.
    new_req = _vr(
        "check:new_req",
        "fail",
        stage="micro",
        source="grain_scale",
        measured={"value": 0.04},
        expected_range={"min": 0.005, "max": 0.01},
        affected_ids=("housing",),
    )

    def failing_tier3(base: RepairRevision, cand: RepairRevision, patch: RepairPatch, sub: AffectedSubgraph):
        return (
            [
                _vr("check:wall", "pass", stage="secondary"),
                _vr("check:finish", "pass", stage="micro"),
                new_req,
            ],
            ("cam_front",),
            0.5,
        )

    engine = LocalRepairEngine(
        rev0,
        verifiers=TieredVerifiers(tier3_expensive=failing_tier3),
        budget=RepairBudget(max_total_attempts=2, max_repeats_per_defect=2, max_no_progress_steps=5),
    )
    outcome = engine.run_repair_loop(lambda r: [new_req])

    assert outcome.stop_reason is LoopStopReason.ATTEMPT_BUDGET_EXHAUSTED
    # Last accepted revision preserved untouched and distinct.
    assert outcome.last_accepted_revision is not None
    assert outcome.last_accepted_revision.revision_hash == rev0.revision_hash
    assert outcome.last_accepted_revision.publication_status == "accepted"
    # Current valid intermediate revision is still rev0 (uncorrupted by failed attempt).
    assert outcome.current_revision.revision_hash == rev0.revision_hash
    # Failed attempt revision is stored separately and NEVER has status "accepted".
    assert outcome.failed_attempt_revision is not None
    assert outcome.failed_attempt_revision.publication_status != "accepted"
    # Unresolved requirements are stored separately and block acceptance on the new attempt!
    assert len(outcome.unresolved_requirements) == 1
    assert outcome.unresolved_requirements[0].check_id == "check:new_req"
    assert outcome.publication_status == "rejected"
    assert derive_revision_publication_status(
        rev0.verification_results, unresolved_requirements=outcome.unresolved_requirements,
    ) == "rejected"

    # Publication gate in assembly_publication._publication_status enforces non-transfer!
    clean_report = {
        "status": "ok",
        "acceptance": {"status": "ok"},
        "conformance": {"status": "ok"},
        "export": {"status": "ok"},
        "local_repair": to_publication_local_repair_block(outcome),
    }
    assert _publication_status(clean_report) == "rejected"


# ---------------------------------------------------------------------------
# 9. All Four User Operations Through the Exact Same RepairPatch Contract
# ---------------------------------------------------------------------------


def test_user_operations_all_use_single_repair_patch_contract() -> None:
    scene = _sample_assembly_scene()
    rev0 = create_initial_revision(
        scene,
        publication_status="accepted",
        verification_results=[
            _vr("check:wall", "pass", stage="secondary"),
            _vr("check:contact", "pass", stage="secondary"),
        ],
        views_evaluated=("cam_back_closeup", "cam_front"),
    )
    engine = LocalRepairEngine(rev0)

    # 1. «сохранить форму» (preserve_shape): forbids shape mutation; allows non-shape finish update.
    with pytest.raises(PatchScopeViolationError):
        build_preserve_shape_patch(rev0, parameter_updates={"size_m": [1.0, 1.0, 1.0]})

    p_preserve = build_user_edit_patch(
        "preserve_shape",
        rev0,
        target_parts=("housing",),
        parameter_updates={"roughness": 0.25},
    )
    assert isinstance(p_preserve, RepairPatch)
    out_preserve = engine.apply_patch(p_preserve)
    assert out_preserve.accepted is True
    assert shape_digest(rev0.scene) == shape_digest(engine.current_revision.scene)
    assert engine.current_revision.scene["parts"]["housing"]["material"]["roughness"] == 0.25

    # 2. «изменить только отделку» (change_finish_only): rejects shape fields, skips planner/geometry.
    rev1 = engine.current_revision
    with pytest.raises(PatchScopeViolationError):
        build_change_finish_only_patch(rev1, target_parts=("housing",), finish_updates={"cavity_depth_m": 0.005})

    p_finish = build_user_edit_patch(
        "change_finish_only",
        rev1,
        target_parts=("housing",),
        finish_updates={"color": "#2f4f4f", "pattern": "brushed_slate"},
    )
    assert isinstance(p_finish, RepairPatch)
    out_finish = engine.apply_patch(p_finish)
    assert out_finish.accepted is True
    assert "blockout" in out_finish.subgraph.skipped_stages
    assert "primary" in out_finish.subgraph.skipped_stages
    assert "secondary" in out_finish.subgraph.skipped_stages
    assert shape_digest(rev0.scene) == shape_digest(engine.current_revision.scene)
    assert engine.current_revision.scene["parts"]["housing"]["material"]["pattern"] == "brushed_slate"

    # 3. «добавить детали в выбранную область» (add_region_detail): secondary detail scoped to region.
    rev2 = engine.current_revision
    p_detail = build_user_edit_patch(
        "add_region_detail",
        rev2,
        part_id="housing",
        surface_region="front_wall",
        detail_spec={"id": "front_ribs", "method": "inset", "size_m": 0.003, "count": 4},
    )
    assert isinstance(p_detail, RepairPatch)
    out_detail = engine.apply_patch(p_detail)
    assert out_detail.accepted is True
    assert out_detail.subgraph.stage == "secondary"
    assert "front_wall" in out_detail.subgraph.affected_surfaces
    assert "contact_housing_knob" in out_detail.subgraph.affected_contacts
    assert "contact_housing_bracket" not in out_detail.subgraph.affected_contacts
    details = engine.current_revision.scene["parts"]["housing"]["details"]
    assert any(d.get("id") == "front_ribs" for d in details)

    # 4. «откатить правку» (rollback): goes through exact same apply_patch contract!
    rev3 = engine.current_revision
    p_rollback = build_user_edit_patch(
        "rollback",
        rev3,
        target_revision_hash=rev0.revision_hash,
    )
    assert isinstance(p_rollback, RepairPatch)
    assert p_rollback.strategy == "rollback"
    out_rb = engine.apply_patch(p_rollback)
    assert out_rb.accepted is True
    assert out_rb.rollback_reason is RollbackReason.USER_ROLLBACK
    assert engine.current_revision.revision_hash == rev0.revision_hash
    assert engine.current_revision.scene == rev0.scene
    # Patch targeting pre-rollback rev3 is now stale and rejected!
    stale_after_rb = build_rollback_patch(rev3, target_revision_hash=rev1.revision_hash)
    with pytest.raises(StaleBaseRevisionError):
        engine.apply_patch(stale_after_rb)


def test_blockout_lock_violation_caught_in_tier1_for_non_blockout_patch() -> None:
    """BlockoutLock stored on scene['locks']['blockout'] catches illegal joint mutations in Tier 1."""
    scene = _sample_assembly_scene()
    scene["locks"] = {"blockout": BlockoutLock(joints=("contact_housing_bracket",), tolerance_m=0.001)}
    rev0 = create_initial_revision(scene)

    def rogue_secondary(sc: dict[str, Any], patch: RepairPatch, sub: AffectedSubgraph) -> dict[str, Any]:
        # Illegally delete a locked joint during a secondary detail edit.
        sc["plan"]["joints"] = [j for j in sc["plan"]["joints"] if j["id"] != "contact_housing_bracket"]
        return sc

    engine = LocalRepairEngine(rev0, executors=StageExecutors(secondary=rogue_secondary))
    patch = build_add_region_detail_patch(
        rev0,
        part_id="housing",
        surface_region="back_wall",
        detail_spec={"id": "bad_cut", "method": "inset"},
    )
    outcome = engine.apply_patch(patch)
    assert outcome.accepted is False
    assert outcome.rollback_reason is RollbackReason.TIER1_LOCAL_FAILED
    assert "invariant:blockout_lock" in outcome.tiers_executed[0].mandatory_failures
    assert engine.current_revision.revision_hash == rev0.revision_hash

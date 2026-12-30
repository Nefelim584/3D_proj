"""Secondary geometry must survive the real DAG, report and offline scene reader."""

import asyncio
import json
from copy import deepcopy

import pytest

from shapeforge.assembly import AssemblyDraft, PartSpec
from shapeforge.assembly_agent import generate_assembly_material
from shapeforge.assembly_export import AssemblySceneError, build_scene_document, parse_scene_document
from shapeforge.assembly_scene_file import pack_scene, unpack_scene
from shapeforge.cli import _build_assembly_report
from shapeforge.detail_mesh import Branch, Dimensions, edit, local_view, plan_patch, rebuild
from shapeforge.generative import GenerativeError
from shapeforge.geometry_recipe import build_recipe
from shapeforge.orchestrator import Orchestrator
from shapeforge.session import SessionStore
from shapeforge.soft_body import Physics, SoftSpec
from shapeforge.types import PipelineBranch
from tests.test_assembly_compose import DRAFT, ComposeModel, _document
from tests.test_assembly_recipe_scene import _plate_recipe
from tests.test_recipe_profiles import _triangles, panel_recipe


def intent(name, kind, *, priority='requested', face='+z', parents=()):
    return {'id': name, 'purpose': name, 'kind': kind, 'priority': priority, 'face': face,
            'depends_on': list(parents)}


def tool(x=.1, y=.05, *, count=1, width=.01, depth=.004, length=.04):
    return {'size_m': depth, 'width_m': width, 'length_m': length, 'center_uv_m': [x, y],
            'count': count, 'pitch_m': .025 if count > 1 else 0., 'keepout_m': .0002}


class Model(ComposeModel):
    def __init__(self, features, tools, purpose='panel on top', soft=None):
        draft = deepcopy(DRAFT)
        draft['parts'][1].update(detail=features, purpose=purpose)
        if soft is not None:
            draft['parts'][1]['soft'] = soft
        elif 'soft' in draft['parts'][1]:
            del draft['parts'][1]['soft']
        super().__init__(draft=draft)
        self.tools = tools
        self.views = []
        self.material = None

    async def chat_with_functions(self, messages, functions, function_call='auto'):
        request = json.loads(messages[1]['content'])
        if 'region' in request:
            self.views.append(request)
            name = request['feature']['id']
            self.calls.append(f'detail:{name}')
            return {'choices': [{'message': {'content': json.dumps(self.tools[name])}}]}
        if 'geometry' in request and request['part']['id'] == 'panel':
            self.material = request
        return await super().chat_with_functions(messages, functions, function_call)


def run(tmp_path, model):
    orch = Orchestrator(llm_client=model, session_store=SessionStore(tmp_path / 'sessions'))
    result = asyncio.run(orch.run('plaque', branch=PipelineBranch.ASSEMBLY, context={'assembly_stage': 'compose'}))
    return _build_assembly_report('plaque', result, tmp_path, stage='compose')


def test_accepted_primary_drives_real_detail_and_offline_mesh(tmp_path):
    features = [intent('lip', 'bevel', parents=['channel']), intent('channel', 'groove'),
                intent('grain', 'micro'), intent('bad', 'groove', priority='optional')]
    model = Model(features, {'channel': tool(), 'lip': tool(depth=.001), 'grain': tool(.3), 'bad': tool(.101)})
    report = run(tmp_path, model)
    assert report['status'] == 'ok', report.get('error')
    assert report['primary_acceptance']['checked'] == 2
    assert model.calls.index('composition') < model.calls.index('detail:channel') < model.calls.index('material:panel')
    assert model.composition_attempts == 1
    view = model.views[0]
    assert view['region']['bounds_uv_m'] == [[0, 0], [.5, .1]]
    assert view['adjacent_parts'][0]['neighbor']['part'] == 'base'
    assert 'vertices_m' not in json.dumps(view)
    ledger = report['details']['panel']['ledger']
    assert ledger['geometry'] == ['channel', 'lip']
    assert list(ledger['deferred']) == ['grain'] and ledger['required_failed'] == {}
    assert 'conflicts' in ledger['skipped']['bad']
    assert model.material['built_relief'] == ['channel', 'lip']
    assert [item['id'] for item in model.material['maps']] == ['grain']
    assert [p['part_id'] for p in report['part_geometries']] == ['base', 'panel']
    doc = build_scene_document('plaque', report['plan'], report['part_geometries'], report['part_materials'],
                               report['composition']['composition'])
    mesh = parse_scene_document(json.loads(json.dumps(doc))).parts['panel'].geometry
    assert {round(p[2], 6) for p in mesh['vertices_m']} == {0., .096, .099, .1}
    packed, _ = pack_scene(doc)
    assert parse_scene_document(unpack_scene(packed), dense=True).parts['panel'].geometry == mesh
    doc['parts'][1]['geometry']['vertices_m'][-1][2] -= .001
    with pytest.raises(AssemblySceneError, match='stale'):
        parse_scene_document(doc)


def test_wrong_shape_blocks_the_model_and_export(tmp_path):
    model = Model([intent('slot', 'groove')], {'slot': tool()}, purpose='round cylinder along X')
    report = run(tmp_path, model)
    assert report['primary_acceptance']['verdict'] == 'rejected'
    assert report['status'] == 'failed' and 'primary' in report['error']
    assert not model.views and not report['composition']


def test_seat_failure_skips_dependents_but_not_independent_edits(tmp_path):
    model = Model([intent('seat', 'groove', face='-z'), intent('rim', 'bevel', parents=['seat']),
                   intent('slot', 'groove')], {'seat': tool(y=-.05), 'slot': tool()})
    report = run(tmp_path, model)
    assert report['status'] == 'failed' and not report['composition']
    ledger = report['details']['panel']['ledger']
    assert ledger['geometry'] == ['slot']
    assert 'seating plane' in ledger['required_failed']['seat']
    assert 'dependencies' in ledger['required_failed']['rim'] and 'detail:rim' not in model.calls


def test_smooth_design_never_requests_or_synthesizes_relief(tmp_path):
    model = Model([], {})
    report = run(tmp_path, model)
    assert report['status'] == 'ok' and not model.views and 'details' not in report
    assert len(report['part_geometries'][1]['geometry']['faces']) == 12


@pytest.mark.parametrize(('count', 'width', 'bevel'), [
    (2, .01, .001), (4, .01, .001), (2, .02, .001), (2, .01, .002),
])
def test_same_recipe_independent_ribs_slot_and_bevel(count, width, bevel):
    doc = deepcopy(_document())
    part = doc['plan']['parts'][1]
    part['detail'] = [intent('rack', 'ribs'), intent('cut', 'groove'), intent('rim', 'bevel', parents=['cut'])]
    spec = PartSpec.model_validate(part)
    base = build_recipe(_plate_recipe(*part['size_m']), part)
    branch = Branch.primary(base)
    tools = [tool(count=count), tool(.35, width=width), tool(.35, depth=bevel)]
    for item, params in zip(spec.detail, tools, strict=True):
        patch = plan_patch(item, local_view(branch.solid, item, spec), Dimensions.model_validate(params))
        branch = edit(branch, patch, spec)
    mesh = branch.geometry(base)
    doc['parts'][1]['geometry'] = mesh
    assert parse_scene_document(doc).parts['panel'].geometry == mesh
    assert mesh['costs']['detail_count:rack'] == count
    assert mesh['costs']['detail_area:cut'] == pytest.approx(width * .04)
    assert mesh['costs']['detail_profile:rim'] == pytest.approx(bevel)
    # Removing the groove and its bevel leaves the same rib islands and no extra cuts.
    remaining = rebuild(base, spec, mesh['details']['plans'], remove='cut')
    assert remaining['costs']['detail_count:rack'] == count
    assert set(remaining['surfaces']) == {*base['surfaces'], 'detail:rack', 'detail:rack:floor', 'detail:rack:wall'}


def test_overhanging_tool_and_excess_bevel_are_rolled_back(tmp_path):
    model = Model([intent('valid', 'groove'), intent('edge', 'groove', priority='optional'),
                   intent('deep', 'bevel', priority='optional', parents=['valid'])],
                  {'valid': tool(), 'edge': tool(.499), 'deep': tool(depth=.005)})
    report = run(tmp_path, model)
    ledger = report['details']['panel']['ledger']
    assert ledger['geometry'] == ['valid'] and set(ledger['skipped']) == {'edge', 'deep'}
    assert 'entire wall' in ledger['skipped']['deep']
    assert len(report['part_geometries'][1]['geometry']['faces']) == 28


def test_a_whole_opening_under_the_tool_is_not_filled_and_thin_walls_are_rejected():
    part = deepcopy(_document()['plan']['parts'][0])
    part['detail'] = [intent('cut', 'groove', face='-z')]
    spec = PartSpec.model_validate(part)
    base = build_recipe(panel_recipe(), part)
    item = spec.detail[0]

    def cut(params):
        branch = Branch.primary(base)
        view = local_view(branch.solid, item, spec)
        patch = plan_patch(item, view, Dimensions.model_validate(params))
        return edit(branch, patch, spec).geometry(base)

    with pytest.raises(ValueError, match='opening'):
        cut(tool(.13, -.2, width=.2, length=.25))
    with pytest.raises(ValueError, match='wall thinner'):
        cut(tool(.4, -.2, depth=.0499))
    accepted = cut(tool(.4, -.2))
    assert list(_triangles(accepted, 'hole:0')) == list(_triangles(base, 'hole:0'))
    assert accepted['surfaces']['hole:0']['tags'] == ['inside']


def test_material_cannot_repeat_geometry_as_bump():
    class Duplicate(Model):
        async def chat_with_functions(self, messages, functions, function_call='auto'):
            texture = {'color': '#aabbcc', 'roughness': .2, 'relief_m': .001,
                       'pattern': {'op': 'noise', 'scale_m': [.01, .01, .01]}}
            material = {'base_color': '#aabbcc', 'roughness': .2, 'metallic': 0, 'texture': texture}
            payload = {'part': 'panel', 'material': material}
            return {'choices': [{'message': {'content': json.dumps(payload)}}]}

    geometry = {'method': 'mesh', 'details': {'plans': [{'id': 'channel'}]}}
    with pytest.raises(GenerativeError, match='already built'):
        asyncio.run(generate_assembly_material(Duplicate([], {}), 'plaque', _document()['plan'], 'panel', geometry, {}))


def test_pad_measures_actual_area_inside_a_recess(tmp_path):
    model = Model([intent('tray', 'groove'), intent('boss', 'pad', parents=['tray'])],
                  {'tray': tool(width=.05, depth=.01), 'boss': tool(length=.02)})
    report = run(tmp_path, model)
    assert report['status'] == 'ok', report.get('error')
    assert report['details']['panel']['measurements']['detail_area:boss'] == pytest.approx(.0002)


# ─── Soft body reaches the DAG, the export and the report ───────────────────


def _soft_plan(soft=True):
    draft = deepcopy(DRAFT)
    panel = draft['parts'][1]
    panel['purpose'] = 'loose fabric cover'
    if soft:
        panel['soft'] = {'kind': 'drape', 'sim_edge_m': .1, 'render_edge_m': .05, 'hem_m': .001}
    return AssemblyDraft.model_validate(draft).to_plan(), draft


def test_a_soft_part_gets_a_simulated_render_mesh_in_the_report(monkeypatch, tmp_path):
    import json

    from shapeforge.assembly_export import build_scene_document, parse_scene_document

    seen = []

    def fake_isolated(blender, payload, *, deadline=None):
        """Stands in for the isolated Blender process, which needs a real binary.

        Synchronous on purpose: ``run`` dispatches it through ``asyncio.to_thread``.
        """
        import shapeforge.soft_body as soft

        seen.append(blender)
        spec_ = SoftSpec.model_validate({k: v for k, v in payload['spec'].items() if k != 'cells'})
        sx, sy, _ = spec_.sim_mesh_size()
        # A cover lies lowest where it is pinned and rises to its rim, so the
        # sheet is a bowl with its minimum at the centre. The plan's bottom
        # anchor is at the middle of the underside, and that is exactly where
        # the finished shell must touch z=0 after being fitted to the envelope.
        sheet = tuple((i * spec_.bounds_m[0] / sx, j * spec_.bounds_m[1] / sy,
                       spec_.thickness_m + 2 * spec_.bounds_m[2]
                       * ((i / sx - .5) ** 2 + (j / sy - .5) ** 2))
                      for j in range(sy + 1) for i in range(sx + 1))
        return {"frames": [[list(p) for p in sheet] for _ in range(spec_.physics.frames)],
                "vertices": len(sheet), "solver": soft.SOLVER_VERSION}

    # ``run`` imports the worker inside the call, so the module attribute is what
    # the real path resolves.
    import shapeforge.soft_worker as worker

    monkeypatch.setattr(worker, 'simulate_isolated', fake_isolated)

    model = Model([], {}, purpose='loose fabric cover',
                  soft={'kind': 'drape', 'sim_edge_m': .1, 'render_edge_m': .05, 'hem_m': .001})
    orch = Orchestrator(llm_client=model, session_store=SessionStore(tmp_path / 's'))
    result = asyncio.run(orch.run('plaque', branch=PipelineBranch.ASSEMBLY,
                                 context={'assembly_stage': 'compose', 'blender_executable': '/opt/blender'}))
    report = _build_assembly_report('plaque', result, tmp_path, stage='compose')
    assert report['status'] == 'ok', report.get('error')
    panel = next(p for p in report['part_geometries'] if p['part_id'] == 'panel')
    assert panel['geometry']['soft']['snapshot']['converged'] is True
    assert 'panel' in report['soft']
    assert seen == ['/opt/blender'], 'the simulation must use the configured executable'
    doc = build_scene_document('plaque', report['plan'], report['part_geometries'],
                               report['part_materials'], report['composition']['composition'])
    mesh = parse_scene_document(json.loads(json.dumps(doc))).parts['panel'].geometry
    # Thickness doubles the sheet, so the export carries more than the sim grid.
    sx, sy, _ = SoftSpec(kind='drape', bounds_m=[.1, .1, .02], sim_edge_m=.1,
                         physics=Physics(frames=6, substeps=2)).sim_mesh_size()
    assert len(mesh['vertices_m']) >= 2 * (sx + 1) * (sy + 1)


def test_a_rigid_part_never_creates_a_simulation_step(monkeypatch, tmp_path):

    plan, draft = _soft_plan(soft=False)
    calls = []

    async def refuse(*args, **kwargs):
        calls.append(args)
        raise AssertionError("a rigid part must not simulate")

    monkeypatch.setattr('shapeforge.soft_body.run', refuse)
    orch = Orchestrator(llm_client=Model([], {}), session_store=SessionStore(tmp_path / 's'))
    result = asyncio.run(orch.run('plaque', branch=PipelineBranch.ASSEMBLY, context={'assembly_stage': 'compose'}))
    report = _build_assembly_report('plaque', result, tmp_path, stage='compose')
    assert report['status'] == 'ok'
    assert not calls and 'soft' not in report
    panel = next(p for p in report['part_geometries'] if p['part_id'] == 'panel')
    assert 'soft' not in panel['geometry']


# ─── FIX-13: refine only accepted forms; a refusal stays local ──────────────


def _built(features, tools):
    """Build a branch through the real executor, exactly as the detail pass does."""
    part = deepcopy(_document()['plan']['parts'][1])
    part['detail'] = features
    spec = PartSpec.model_validate(part)
    base = build_recipe(_plate_recipe(*part['size_m']), part)
    branch = Branch.primary(base)
    for item, params in zip(spec.detail, tools, strict=True):
        patch = plan_patch(item, local_view(branch.solid, item, spec), Dimensions.model_validate(params))
        branch = edit(branch, patch, spec)
    return spec, base, branch


def test_a_later_refinement_cannot_take_over_an_unrelated_accepted_area():
    """A patch must fit beside an accepted feature, not rebuild over it.

    Every accepted detail leaves a minimum clearance on its face, and the next tool
    is measured against it. A later groove that would cut through the accepted rim
    is refused before the branch changes, so the accepted feature keeps its region.
    """
    features = [intent('rack', 'ribs'), intent('rim', 'groove')]
    spec, base, branch = _built(features, [tool(count=3), tool(.35, width=.01)])
    accepted = dict(branch.metrics)
    before_faces = len(branch.solid.faces)
    grown = PartSpec.model_validate({**spec.model_dump(mode='json'),
                                     'detail': [*spec.model_dump(mode='json')['detail'],
                                                intent('trim', 'groove')]})
    trim = grown.detail[-1]
    over = plan_patch(trim, local_view(branch.solid, trim, grown),
                      Dimensions.model_validate(tool(.35, width=.01)))
    with pytest.raises(ValueError, match='seam, opening or earlier patch'):
        edit(branch, over, grown)
    assert branch.metrics == accepted and len(branch.solid.faces) == before_faces


def test_an_accepted_parent_is_remeasured_rather_than_rejected():
    """A pad inside a tray legitimately takes floor area from it.

    The tray is a declared parent, so its numbers are refreshed instead of being
    held to their old value; an independent feature would have to stay identical.
    """
    features = [intent('tray', 'groove'), intent('boss', 'pad', parents=['tray'])]
    spec, base, branch = _built(features, [tool(width=.05, depth=.01), tool(length=.02)])
    # The tray keeps its depth and both features survive; only its floor area shrank
    # where the boss was seated, and the reported number is the measured one.
    assert branch.metrics['detail_area:tray'] < .002
    assert branch.metrics['detail_area:boss'] == pytest.approx(.0002)
    # The parent's own numbers are still honest and its label still exists.
    assert branch.metrics['detail_profile:tray'] == pytest.approx(.01)
    assert 'detail:tray' in set(branch.solid.labels)


def test_a_refused_optional_refinement_leaves_the_accepted_branch_intact(tmp_path):
    """A refused decorative edit must not destroy the accepted primary form."""
    model = Model([intent('valid', 'groove'), intent('edge', 'groove', priority='optional')],
                  {'valid': tool(), 'edge': tool(.499)})
    report = run(tmp_path, model)
    assert report['status'] == 'ok', report.get('error')
    ledger = report['details']['panel']['ledger']
    assert ledger['geometry'] == ['valid'] and 'edge' in ledger['skipped']
    faces = len(report['part_geometries'][1]['geometry']['faces'])
    assert faces == 28, 'the accepted groove must survive a refused later one'


def test_remeasure_refuses_a_candidate_that_lost_an_independent_feature():
    """The survival check fires even where no clearance test can see the loss.

    A pad inside a tray legitimately reshapes its parent, so only declared parents
    may change. An accepted feature whose label is gone is a lost decision, and the
    candidate is refused with the feature named — not with a generic fit error.
    """
    from shapeforge.detail_mesh import _remeasure
    from shapeforge.face_mesh import Solid as Mesh

    features = [intent('rack', 'ribs'), intent('rim', 'groove')]
    spec, base, branch = _built(features, [tool(count=3), tool(.35, width=.01)])
    absent = Mesh(branch.solid.vertices, branch.solid.faces,
                  ['wall:outer' if name.startswith('detail:rack') else name for name in branch.solid.labels])
    # The patch itself was planned against the intact branch; the candidate is what
    # lost the feature, which is the situation the check has to catch.
    later = plan_patch(spec.detail[1], local_view(branch.solid, spec.detail[1], spec),
                       Dimensions.model_validate(tool(.35, width=.01)))
    with pytest.raises(ValueError, match='removed the accepted feature rack'):
        _remeasure(absent, branch.plans, later, spec)
    # With every accepted feature present the same re-measurement succeeds and
    # reports the rim's own numbers.
    kept = _remeasure(branch.solid, branch.plans, branch.plans[1], spec)
    assert kept['detail_count:rim'] == 1 and kept['detail_area:rack'] == pytest.approx(.0012)

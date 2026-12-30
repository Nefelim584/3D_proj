"""F18: prototype storage, replay, preflight and evaluated export."""

import asyncio
import json
import shutil
import subprocess
from copy import deepcopy

import pytest

from shapeforge.assembly import AssemblyDraft
from shapeforge.assembly_agent import generate_assembly_part
from shapeforge.assembly_export import AssemblySceneError, build_scene_document, export_scene, parse_scene_document
from shapeforge.assembly_glb import GlbError, measure_glb
from shapeforge.assembly_scene_file import pack_scene, unpack_scene
from shapeforge.blender.profile import AssemblyProfile, ProfileError, validate_request
from shapeforge.composition import compose
from shapeforge.detail_mesh import Branch, Dimensions, edit, local_view, plan_patch
from shapeforge.geometry_recipe import build_recipe, compile_recipe
from shapeforge.gn_instances import line_tree
from shapeforge.instance_geometry import blender_input, realized, triangle_count
from tests.test_assembly_local_regressions import Replies
from tests.test_assembly_shape_checks import _glb
from tests.test_geometry_recipe import node, recipe


def element():
    return node('tooth', 'extrude', {'axis': 'z', 'depth_m': .02,
                                     'outline': [[0, 0], [.01, 0], [.01, .01], [0, .01]]})


def belt(count):
    layout = {'kind': 'radial', 'origin_m': [.25, 0, 0], 'center_m': [0, 0, 0], 'count': count}
    return recipe(element(), node('belt', 'array', {'layout': layout}, body='tooth'), transform='translate_to_origin')


def part(size):
    return {'id': 'belt', 'purpose': 'drive belt', 'size_m': size, 'up': '+z', 'front': '-y', 'anchors': []}


def document(graph, size, detail=None):
    design = part(size)
    del design['anchors']
    if detail:
        design['detail'] = [detail]
    plan = AssemblyDraft.model_validate({'name': 'belt', 'root': 'belt', 'size_m': size, 'parts': [design],
                                         'instances': [{'id': 'belt', 'part': 'belt'}], 'joints': []}).to_plan()
    spec = plan.parts[0]
    mesh = build_recipe(graph, spec.model_dump(mode='json'))
    if detail:
        branch = Branch.primary(mesh)
        item = spec.detail[0]
        d = Dimensions(size_m=.002, width_m=.003, length_m=.005, center_uv_m=[.005, .005], count=1,
                       pitch_m=0., keepout_m=.0001)
        branch = edit(branch, plan_patch(item, local_view(branch.solid, item, spec), d), spec)
        mesh = branch.geometry(mesh)
    scene = compose(plan, (), {'belt': mesh})
    return build_scene_document('belt', plan.model_dump(mode='json'), [{'part_id': 'belt', 'geometry': mesh}],
                                [{'part_id': 'belt', 'material': {'base_color': '#22aabb', 'roughness': .6,
                                                                  'metallic': .1}}], scene.to_dict(),
                                {'render': {'engine': 'CYCLES', 'resolution_x': 160, 'resolution_y': 160,
                                            'samples': 1, 'denoise': False}})


def test_change_only_count_and_replay_compact_belt_offline():
    doc = document(belt(12), [.52, .52, .02])
    mesh = doc['parts'][0]['geometry']
    assert len(mesh['instances']) == 12 and len(mesh['faces']) == 12
    graph = deepcopy(mesh['recipe'])
    graph['operations'][-1]['params']['layout']['count'] = 32
    doc['parts'][0]['geometry'] = {'method': 'recipe', 'recipe': graph}
    updated = parse_scene_document(doc)
    result = updated.parts['belt'].geometry
    assert result['vertices_m'] == mesh['vertices_m'] and result['faces'] == mesh['faces']
    assert triangle_count(result) == 384
    assert len({tuple(t) for _, t in result['instances']}) == 32
    assert len(realized(result)['vertices_m']) == 256
    packed = pack_scene(updated.to_document())[0]
    restored = unpack_scene(packed)
    assert parse_scene_document(restored, dense=True).parts['belt'].geometry == result
    restored['parts'][0]['geometry']['instances'][3][1][0] += .001
    with pytest.raises(AssemblySceneError, match='stale'):
        parse_scene_document(restored, dense=True)


def test_nested_count_blocked_before_either_kernel_runs():
    graph = belt(32)
    graph['operations'].append({'op': 'repeat', 'id': 'tower', 'inputs': {'instances': 'belt'},
                                'result': 'instances', 'params': {'layout': {'kind': 'linear', 'count': 32,
                                                                            'pitch_m': 1.}}})
    graph['output'] = 'tower'
    with pytest.raises(ValueError, match='tower.*12288 triangles'):
        compile_recipe(graph, part([1, 1, 1]))
    graph['operations'][-1]['params']['layout']['count'] = 2
    built = build_recipe(graph, part([1.52, .52, .02]))
    assert len(built['instances']) == 64 and len(built['vertices_m']) == 8
    assert max(x for x, _, _ in realized(built)['vertices_m']) == pytest.approx(1.52)


def test_single_prototype_patch_is_replayed_on_every_instance():
    doc = document(belt(12), [.52, .52, .02], {'id': 'notch', 'face': '+z', 'kind': 'groove',
                                              'purpose': 'notch', 'priority': 'requested'})
    rebuilt = parse_scene_document(json.loads(json.dumps(doc)))
    mesh = rebuilt.parts['belt'].geometry
    packed = pack_scene(rebuilt.to_document())[0]
    assert parse_scene_document(unpack_scene(packed), dense=True).parts['belt'].geometry == mesh
    assert len(mesh['faces']) == 28 and triangle_count(mesh) == 12 * 28
    assert sum(abs(z-.018) < 1e-10 for _, _, z in realized(mesh)['vertices_m']) == 4 * 12


def test_feature_generation_needs_two_nodes_not_a_call_per_tooth():
    graph = belt(32)
    nodes = deepcopy(graph['operations'])
    fragments = [{'params': n.pop('params')} for n in nodes]
    model = Replies({'part': 'belt', 'method': 'features', 'operations': nodes, 'output': 'belt'}, *fragments)
    plan = {'name': 'belt', 'size_m': [.52, .52, .02], 'parts': [part([.52, .52, .02])],
            'instances': [{'id': 'belt', 'part': 'belt'}], 'joints': []}
    trace = {}
    result = asyncio.run(generate_assembly_part(model, plan, 'belt', trace, prompt='32 teeth'))
    assert trace['model_calls'] == 3 and trace['triangles'] == 384 and len(result['instances']) == 32


def test_gn_preflight_and_rpc_charge_evaluated_geometry(tmp_path):
    graph = recipe(element(), node('row', 'geometry_nodes', {'tree': line_tree(200, .02).to_dict()}, body='tooth'))
    mesh = build_recipe(graph, part([3.99, .01, .02]))
    request = blender_input(mesh)
    profile = AssemblyProfile(tmp_path)
    assert validate_request('add_custom_mesh', request, assembly=profile) == 2400
    request['instances'] *= 4
    with pytest.raises(ProfileError, match='9600 triangles'):
        validate_request('add_custom_mesh', request, assembly=profile)
    request['instances'] = [[[[1., 0, 0]] * 3, [0, 0, 0]]]
    with pytest.raises(ProfileError, match='orthogonal'):
        validate_request('add_custom_mesh', request, assembly=profile)


def test_symmetry_welds_or_makes_an_independent_oriented_copy():
    graph = recipe(element(), node('sym', 'complete_half', {'axis': 'x', 'plane_m': 0.}, body='tooth'),
                   transform='translate_to_origin')
    whole = build_recipe(graph, part([.02, .01, .02]))
    assert len(whole['vertices_m']) == 12 and len(whole['faces']) == 20
    graph['operations'][1] = node('sym', 'mirror_copy', {'axis': 'x', 'plane_m': -.01}, body='tooth')
    pair = build_recipe(graph, part([.04, .01, .02]))
    assert len(pair['vertices_m']) == 8 and len(pair['instances']) == 2
    a, b, c = pair['faces'][0]
    assert realized(pair)['faces'][12] == (a+8, c+8, b+8)


@pytest.mark.parametrize('plane, side', [(0., 1), (.01, -1)])
def test_joined_halves_sample_the_original_material_side(plane, side):
    graph = recipe(element(), node('sym', 'complete_half', {'axis': 'x', 'plane_m': plane}, body='tooth'),
                   transform='translate_to_origin')
    mesh = build_recipe(graph, part([.02, .01, .02]))
    payload = blender_input(mesh, [.01, .005, .01])
    for (x, y, z), uvw in zip(payload['vertices'], payload['pattern_m'], strict=True):
        assert uvw == pytest.approx((side * abs(x), y, z))


def test_internal_collisions_include_mirror_copies_and_late_pairs():
    graph = recipe(element(), node('sym', 'mirror_copy', {'axis': 'x', 'plane_m': .003}, body='tooth'),
                   transform='translate_to_origin')
    with pytest.raises(ValueError, match='interpenetrate'):
        build_recipe(graph, part([.014, .01, .02]))
    graph['operations'][1] = node('sym', 'complete_half', {'axis': 'x', 'plane_m': .003}, body='tooth')
    with pytest.raises(ValueError, match='crosses'):
        build_recipe(graph, part([.014, .01, .02]))
    graph['operations'][1] = node('sym', 'array', {'layout': {
        'kind': 'linear', 'count': 130, 'pitch_m': .02,
    }}, body='tooth')
    mesh = build_recipe(graph, part([2.59, .01, .02]))
    assert triangle_count(mesh) == 1560
    graph['operations'][1]['params']['layout']['pitch_m'] = .009
    with pytest.raises(ValueError, match='interpenetrate'):
        build_recipe(graph, part([1.171, .01, .02]))


def test_overlapping_boxes_are_not_enough_to_reject_a_pair():
    triangle = element()
    triangle['params']['outline'].pop(2)
    graph = recipe(triangle, node('sym', 'array', {'layout': {
        'kind': 'grid', 'count_u': 2, 'count_v': 2, 'pitch_u_m': .006, 'pitch_v_m': .006,
        'exclude': [1, 2],
    }}, body='tooth'), transform='translate_to_origin')
    assert triangle_count(build_recipe(graph, part([.016, .016, .02]))) == 16


def test_equal_bounds_and_count_do_not_hide_a_displaced_triangle(tmp_path):
    path = tmp_path / 'array.glb'
    path.write_bytes(_glb([('row', [[0., 0., 0.], [1., 0., 0.], [.5, 1., 0.]], {})]))
    with pytest.raises(GlbError, match='triangles differ'):
        measure_glb(path, arrays={'row': ([(0., 0., 0.), (1., 0., 0.), (.6, 0., 1.)], [(0, 1, 2)])})


@pytest.mark.blender
@pytest.mark.skipif(not shutil.which('blender'), reason='Blender unavailable')
def test_blender_evaluates_the_authored_node_group(tmp_path):
    graph = recipe(element(), node('row', 'geometry_nodes', {'tree': line_tree(5, .03).to_dict()}, body='tooth'))
    scene = parse_scene_document(document(graph, [.13, .01, .02]))
    report = asyncio.run(export_scene(scene, tmp_path, shutil.which('blender')))
    assert report['exported_glb']['triangles'] == 60


@pytest.mark.blender
@pytest.mark.skipif(not shutil.which('blender'), reason='Blender unavailable')
def test_blender_keeps_mirrored_face_orientation(tmp_path):
    pair = recipe(element(), node('mirror', 'mirror_copy', {'axis': 'x', 'plane_m': -.01}, body='tooth'),
                  transform='translate_to_origin')
    scene = parse_scene_document(document(pair, [.04, .01, .02]))
    report = asyncio.run(export_scene(scene, tmp_path, shutil.which('blender')))
    assert report['exported_glb']['triangles'] == 24


@pytest.mark.blender
@pytest.mark.skipif(not shutil.which('blender'), reason='Blender unavailable')
def test_editable_blend_and_evaluated_glb(tmp_path):
    blender = shutil.which('blender')
    scene = parse_scene_document(document(belt(12), [.52, .52, .02]))
    report = asyncio.run(export_scene(scene, tmp_path, blender))
    assert report['exported_glb']['triangles'] == 144
    # Open the saved file, not the exporter's transient realized mesh.
    script = '''import bpy
obj = bpy.data.objects['inst_belt']
mod = obj.modifiers['ShapeForge Array']
group = mod.node_group
assert len(obj.data.polygons) == 12
count = group.interface.items_tree['Count']
assert sum(i.is_instance for i in bpy.context.evaluated_depsgraph_get().object_instances) == 12
if hasattr(mod, 'properties'):
    getattr(mod.properties.inputs, count.identifier).value = 32
else:
    mod[count.identifier] = 32
obj.update_tag()
graph = bpy.context.evaluated_depsgraph_get()
points = {tuple(round(x, 5) for x in i.matrix_world.translation) for i in graph.object_instances if i.is_instance}
assert len(points) == 32, len(points)
'''
    subprocess.run([blender, '-b', report['blend'], '--python-exit-code', '1', '--python-expr', script],
                   check=True, timeout=30)

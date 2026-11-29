"""Synthetic portable exports only: initialized weights, fixed native tree text."""
import ast
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import export_search_model as e
from structure_models import make_model
from predict_search_full import predict_input
from verify_supervision_full import decision_digest

ROOT = Path(__file__).resolve().parents[1]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def fixed_tree(path, left, right):
    tree = ('Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain=1\nthreshold=0.5\n'
            'decision_type=2\nleft_child=-1\nright_child=-2\n'
            f'leaf_value={left} {right}\nleaf_weight=1 1\nleaf_count=1 1\n'
            'internal_value=0\ninternal_weight=2\ninternal_count=2\nis_linear=0\nshrinkage=1\n\n')
    header = ('tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=4\n'
              'objective=binary sigmoid:1\nfeature_names=f0 f1 f2 f3 f4\nfeature_infos=[0:1] [0:1] [0:1] [0:1] [0:1]\n'
              f'tree_sizes={len(tree.encode())}\n\n')
    path.write_text(header+tree+'end of trees\n')


def fixture(root):
    (root/'tools').mkdir()
    for name in ('predict_search_full.py', 'structure_models.py', 'benchmark_core.py', 'verify_supervision_full.py',
                 'verify_search_full.py', 'evaluate_supervision_full.py', 'search_selection.py', 'predict_supervision_full.py'):
        shutil.copyfile(ROOT/'tools'/name, root/'tools'/name)
    binding = dict(parent_protocol_sha256='parent-p', parent_manifest_sha256='parent-m',
                   followup_protocol_sha256='follow-p', followup_manifest_sha256='follow-m')
    specs = {}
    cfg = dict(id='nn-synthetic', architecture='pixel_mlp_wide', seeds=[11, 12, 13], checkpoints=[8])
    files, deps = [], {}
    for seed in cfg['seeds']:
        path = root/f'checkpoint-{seed}.pt'
        model = make_model(cfg['architecture'], seed)
        torch.save(dict(model=model.state_dict(), configuration=cfg, epoch=8, seed=seed,
                        binding={'protocol_sha256': binding['parent_protocol_sha256'], 'manifest_sha256': binding['parent_manifest_sha256'],
                                 'script_hashes': {'structure_models.py': e.sha(root/'tools/structure_models.py')}},
                        optimizer={'must_not_be_exported': torch.ones(4)}), path)
        files.append((seed, path))
        deps[str(path.relative_to(root))] = e.sha(path)
    specs['nn-synthetic@8'] = dict(kind='neural', config=cfg, epoch=8, files=files, dependencies=deps, supervision=False)
    for name, left, right in (('tree-a@1', -1., 1.), ('tree-b@1', -.4, .8)):
        path = root/(name+'.txt')
        fixed_tree(path, left, right)
        specs[name] = dict(kind='tree', config={'id': name.split('@')[0], 'features': 'raw', 'domain': 'pooled'}, epoch=1,
                           files={'pooled': path}, dependencies={str(path.relative_to(root)): e.sha(path)}, supervision=False)
    specs['ensemble-synthetic'] = dict(kind='ensemble', components=[{'model_id': name, 'weight': weight} for name, weight in
        [('tree-a@1', .2), ('tree-b@1', .3), ('nn-synthetic@8', .5)]], dependencies={})
    # An unused model must never appear in the portable closure.
    specs['unused-tree@1'] = specs['tree-a@1']
    p = {'thresholds': {'grid': [.5, .7]}, 'data': {'feature_columns': {'raw': list(range(5)), 'local': list(range(25)), 'multiscale': list(range(45))}, 'context_windows': [3, 7, 15, 31]}}
    context = dict(root=root, specs=specs, binding=binding, p=p, selection={'branches': {}}, union={})
    return context


def evidence(context, name='ensemble-synthetic', final=True):
    root = context['root']
    candidate = name+'/global'
    choice = {'candidate_id': candidate, 'model_id': name, 'policy': 'global', 'feasible': True, 'refit_inner_thresholds': {'east': .7, 'west': .7}}
    branch = 'final' if final else '0'
    context['selection'] = {'branches': {branch: {'admission_proposals': {'full_pixel_finalists': [candidate]}}}}
    context['union'] = {name: {'dependency_only': False, 'branch_admissions': {branch: [candidate]}}}
    context['bank_path'], context['selection_path'] = root/'bank.json', root/'selection.json'
    dump(context['bank_path'], {'synthetic': True})
    dump(context['selection_path'], context['selection'])
    context['bank_sha256'], context['selection_sha256'] = e.sha(context['bank_path']), e.sha(context['selection_path'])
    ip, ep, vp = root/'index.json', root/'evaluation.json', root/'verification.json'
    dump(ip, {'bank_path': 'bank.json', 'selection_path': 'selection.json'})
    decisions = {branch: {'choice': choice}}
    freeze = root/'evaluation-decisions-before-outer.json'
    evaluator_hash = e.sha(root/'tools/evaluate_supervision_full.py')
    snapshot = dict(status='frozen-before-outer-evaluation', stage='supervision-unified', **context['binding'], index_sha256=e.sha(ip),
        index_path='index.json', bank_sha256=context['bank_sha256'], selection_sha256=context['selection_sha256'],
        decisions_sha256=decision_digest(decisions), decisions=decisions, script_sha256=evaluator_hash)
    dump(freeze, snapshot)
    result = dict(status='complete', stage='supervision-unified', independent_test=False, final_branch_is_all_development_selection=True,
        **context['binding'], index_path='index.json', index_sha256=e.sha(ip), bank_sha256=context['bank_sha256'], selection_sha256=context['selection_sha256'],
        decisions=decisions, script_sha256=evaluator_hash, selection_helper_sha256=e.sha(root/'tools/search_selection.py'),
        full_predictor_sha256=e.sha(root/'tools/predict_supervision_full.py'), decisions_freeze_path=freeze.name,
        decisions_freeze_sha256=e.sha(freeze), decisions_sha256_before_outer_evaluation=decision_digest(decisions))
    dump(ep, result)
    verification = dict(status='passed', scope='independent-supervision-full-domain-OOF-boolean-recomputation', evaluation_path=ep.name,
        evaluation_sha256=e.sha(ep), verifier_sha256=e.sha(root/'tools/verify_supervision_full.py'),
        independent_metric_helper_sha256=e.sha(root/'tools/verify_search_full.py'), verified_tiles=146, verified_outer_folds=3,
        final_all_development_model_evaluated=False, binding=context['binding'], index_sha256=e.sha(ip),
        bank_sha256=context['bank_sha256'], selection_sha256=context['selection_sha256'], decisions_freeze_sha256=e.sha(freeze),
        files={str(path.relative_to(root)): e.sha(path) for path in (ep, ip, freeze, context['bank_path'], context['selection_path'])})
    for spec in context['specs'].values():
        verification['files'].update(spec.get('dependencies', {}))
    for path in (root/'tools').glob('*.py'):
        verification['files'][str(path.relative_to(root))] = e.sha(path)
    dump(vp, verification)
    return ep, vp, choice


def portable_run(bundle, directory):
    x = np.zeros((5, 256, 256), dtype=np.float32)
    mask = np.zeros((256, 256), dtype=bool)
    mask[2, 3] = mask[20, 30] = True
    x[:, 2, 3] = .25
    x[:, 20, 30] = .75
    np.savez_compressed(directory/'input.npz', x=x, input_mask=mask)
    output = directory/'output.npz'
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    completed = subprocess.run([sys.executable, '-I', str(bundle/'infer.py'), '--input', str(directory/'input.npz'),
                                '--region', 'east', '--output', str(output)], cwd=directory, env=env, capture_output=True, text=True)
    if completed.returncode:
        raise AssertionError(completed.stdout+'\n'+completed.stderr)
    with np.load(output) as z:
        probability, binary = z['probability'], z['binary']
    return x, mask, probability, binary


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic-portable-export-')
        self.root = Path(self.temp.name)/'source'
        self.root.mkdir()
        self.context = fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_native_tree_nn_ensemble_relocated_isolated_runtime(self):
        ep, vp, choice = evidence(self.context)
        bundle = Path(self.temp.name)/'package'
        with patch.object(e.full, 'load_context', return_value=self.context):
            result = e.export(ep, vp, bundle, root=self.root)
        self.assertEqual(set(result['models']), {'tree-a@1', 'tree-b@1', 'nn-synthetic@8', 'ensemble-synthetic'})
        manifest = json.loads((bundle/'manifest.json').read_text())
        self.assertEqual(manifest['selection_branch'], 'final')
        self.assertFalse(manifest['input_contract']['requires_ground_truth'])
        self.assertEqual(len(manifest['source_weights']), 5)
        # Compute an independent orchestration reference from the frozen source.
        x = np.zeros((5, 256, 256), dtype=np.float32)
        mask = np.zeros((256, 256), dtype=bool)
        mask[2, 3] = mask[20, 30] = True
        x[:, 2, 3], x[:, 20, 30] = .25, .75
        expected = np.zeros(2, dtype=np.float64)
        for component in self.context['specs']['ensemble-synthetic']['components']:
            spec = self.context['specs'][component['model_id']]
            engines = e.full.load_engines(spec, self.context['binding'], self.root)
            expected += predict_input(spec, engines, x, mask, 'east', self.context['p'])[mask].astype(np.float64)*component['weight']
        moved = Path(self.temp.name)/'relocated'
        shutil.move(bundle, moved)
        shutil.rmtree(self.root)  # Remove all source weights, code and evidence.
        run = Path(self.temp.name)/'run'
        run.mkdir()
        _, input_mask, actual, binary = portable_run(moved, run)
        np.testing.assert_array_equal(actual[input_mask], expected.astype(np.float32))
        np.testing.assert_array_equal(binary[input_mask], actual[input_mask].astype(np.float64) >= .7)
        self.assertTrue(np.isnan(actual[~input_mask]).all())
        self.assertFalse(binary[~input_mask].any())
        for name in manifest['source_weights']:
            if name.endswith('.pt'):
                saved = torch.load(moved/name, weights_only=True)
                self.assertNotIn('optimizer', saved)
                self.assertTrue(all(isinstance(value, torch.Tensor) for value in saved.values()))

    def test_nn_only_uses_three_seeds_and_refuses_overwrite(self):
        ep, vp, choice = evidence(self.context, 'nn-synthetic@8')
        _, verified = e.validate_evidence(self.root, ep, vp, self.context)
        bundle = Path(self.temp.name)/'nn-only'
        manifest = e.write_bundle(self.context, choice, verified, bundle)
        self.assertEqual(list(manifest['models']), ['nn-synthetic@8'])
        self.assertFalse((bundle/'benchmark_core.py').exists())
        self.assertNotIn('lightgbm', manifest['versions'])
        run = Path(self.temp.name)/'run'
        run.mkdir()
        _, mask, scores, binary = portable_run(bundle, run)
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(binary.dtype, np.bool_)
        self.assertTrue(np.isfinite(scores[mask]).all())
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            e.write_bundle(self.context, choice, verified, bundle)

    def test_supervision_checkpoint_binding_and_arm_are_exported(self):
        spec = self.context['specs']['nn-synthetic@8']
        spec.update(supervision=True, arm='dense_fixed', originating_branches=['final'], admission_sha256='admitted-synthetic')
        for seed, path in spec['files']:
            saved = torch.load(path, weights_only=True)
            saved['binding'] = {**self.context['binding'], 'script_hashes': saved['binding']['script_hashes'], 'admission_sha256': spec['admission_sha256']}
            saved.update(arm=spec['arm'], originating_branches=['final'])
            torch.save(saved, path)
            spec['dependencies'][str(path.relative_to(self.root))] = e.sha(path)
        ep, vp, choice = evidence(self.context, 'nn-synthetic@8')
        _, verified = e.validate_evidence(self.root, ep, vp, self.context)
        bundle = Path(self.temp.name)/'supervision'
        manifest = e.write_bundle(self.context, choice, verified, bundle)
        node = manifest['models']['nn-synthetic@8']
        self.assertTrue(node['supervision'])
        self.assertEqual(node['training_identity']['arm'], 'dense_fixed')
        for (seed, source), (_, exported) in zip(spec['files'], node['files']):
            before = torch.load(source, weights_only=True)['model']
            after = torch.load(bundle/exported, weights_only=True)
            self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))

    def test_float64_threshold_boundary_and_tree_math_interface(self):
        tree = ast.parse(e.RUNTIME)
        selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('require', 'threshold_probability')]
        namespace = {'np': np}
        exec(compile(ast.Module(body=selected, type_ignores=[]), '<portable-threshold>', 'exec'), namespace)
        scores = np.array([[np.float32(.7), np.nextafter(np.float32(.7), np.float32(1)), np.nan]], dtype=np.float32)
        mask = np.array([[True, True, False]])
        binary = namespace['threshold_probability'](scores, mask, .7)
        np.testing.assert_array_equal(binary, [[False, True, False]])
        class FakeTree:
            def predict(self, x, num_iteration, num_threads):
                self.call = (x.copy(), num_iteration, num_threads)
                return x[:, 0]*.5+.25
        spec = dict(kind='tree', epoch=17, config={'features': 'raw', 'domain': 'pooled'})
        model = FakeTree()
        x = np.zeros((5, 256, 256), dtype=np.float32)
        mask = np.zeros((256, 256), dtype=bool)
        mask[0, 0] = True
        x[:, 0, 0] = .4
        output = predict_input(spec, {'pooled': model}, x, mask, 'west', self.context['p'])
        self.assertEqual(model.call[0].shape, (1, 5))
        self.assertEqual(model.call[1:], (17, 4))
        self.assertEqual(output[0, 0], np.float32(.45))

    def test_missing_final_and_wrong_verification_hash_rejected(self):
        ep, vp, _ = evidence(self.context, final=False)
        with self.assertRaisesRegex(ValueError, 'missing final'):
            e.validate_evidence(self.root, ep, vp, self.context)
        ep, vp, _ = evidence(self.context)
        verified = json.loads(vp.read_text())
        verified['evaluation_sha256'] = 'changed'
        dump(vp, verified)
        with self.assertRaisesRegex(ValueError, 'hash/path mismatch'):
            e.validate_evidence(self.root, ep, vp, self.context)

    def test_dependency_closure_and_changed_weight_rejected(self):
        specs = copy.deepcopy(self.context['specs'])
        specs['ensemble-synthetic']['components'][0]['model_id'] = 'ensemble-synthetic'
        with self.assertRaises(ValueError):
            e.closure(specs, 'ensemble-synthetic')
        ep, vp, choice = evidence(self.context, 'nn-synthetic@8')
        _, verified = e.validate_evidence(self.root, ep, vp, self.context)
        self.context['specs']['nn-synthetic@8']['files'][0][1].write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'model source changed'):
            e.write_bundle(self.context, choice, verified, Path(self.temp.name)/'tampered')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)

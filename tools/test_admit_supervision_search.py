"""Synthetic-only admission tests; never generate real supervision admissions."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from admit_supervision_search import (validate_complete, validate_verifications, choose_rankings,
                                      validate_extension_source, path_in, base_candidates, verify_model_sources)


def fixture():
    trees = [dict(id='tree-l15-raw-pooled-n1' if i == 0 else f'tree-native-{i}',
                  leaves=15, features='raw', domain='pooled', negative_weight=1,
                  checkpoints=[100, 400, 1600]) for i in range(36)]
    arches = ('pixel_mlp_wide', 'local_cnn', 'unet_early')
    neural = [dict(id=f'nn-{arches[i%3]}-recipe{i}', architecture=arches[i%3],
                   seeds=[1, 2, 3], checkpoints=[8, 32, 64]) for i in range(15)]
    p = {'tree': {'configurations': trees}, 'neural': {'configurations': neural},
         'extensions': {'tree': {'leaves': 511, 'checkpoints': [1600, 3200]}},
         'data': {'feature_columns': {'raw': [0, 1, 2, 3, 4]}},
         'thresholds': {'policies': ['global', 'regional']}}
    binding = {key: key for key in ('parent_protocol_sha256', 'followup_protocol_sha256', 'parent_manifest_sha256', 'followup_manifest_sha256')}
    scores = {}
    for family, configs in (('tree', trees), ('neural_ensemble', neural)):
        for cfg in configs:
            for epoch in cfg['checkpoints']:
                info = {'config_id': cfg['id'], 'checkpoint': epoch, 'family': family}
                if family == 'neural_ensemble':
                    info['components'] = [{'seed': seed} for seed in cfg['seeds']]
                scores[cfg['id']+'@'+str(epoch)] = info
    extension = dict(id='tree-ext-l511-raw-pooled-n1', leaves=511, features='raw', domain='pooled', negative_weight=1,
                     checkpoints=[1600, 3200], originating_branches=['0', '1', '2'])
    tree_ids = [extension['id']+'@'+str(n) for n in extension['checkpoints']]
    for epoch, ident in zip(extension['checkpoints'], tree_ids):
        scores[ident] = dict(family='tree_extension', config_id=extension['id'], checkpoint=epoch)
    neural_id = neural[0]['id']+'@128'
    scores[neural_id] = dict(family='neural_ensemble', config_id=neural[0]['id'], checkpoint=128, components=[{'seed': k} for k in (1, 2, 3)])
    common = {'status': 'admitted', 'outer_scores_read': False, 'protocol_sha256': binding['parent_protocol_sha256'], 'manifest_sha256': binding['parent_manifest_sha256']}
    ta = {**common, 'configurations': [extension], 'admitted_by_branch': {b: list(tree_ids) for b in ('0', '1', '2')}}
    na = {**common, 'allowed': True, 'configurations': [neural[0]['id']],
          'originating_branches': {neural[0]['id']: ['0', '1', '2']}, 'admitted_by_branch': {b: [neural_id] for b in ('0', '1', '2')}}
    bank = {'status': 'sealed', 'scope': 'complete_base_bank', 'protocol_sha256': binding['parent_protocol_sha256'],
            'manifest_sha256': binding['parent_manifest_sha256'], 'scores': scores,
            'expected_candidate_ids': list(scores), 'admissions': {b: tree_ids+[neural_id] for b in ('0', '1', '2')}}
    branches = {}
    for branch in ('0', '1', '2'):
        preferred = [trees[int(branch)]['id']+'@100', neural[int(branch)]['id']+'@64']
        order = preferred + [ident for ident in scores if ident not in preferred]
        branches[branch] = {'branch': branch, 'ranking': [{'candidate_id': ident+'/global', 'model_id': ident, 'policy': 'global',
            'feasible': not (branch == '1' and scores[ident]['family'] == 'neural_ensemble')} for ident in order]}
    selection = {'status': 'complete', 'scope': 'inner-selection-only', 'outer_metrics_emitted': False,
                 'protocol_sha256': binding['parent_protocol_sha256'], 'manifest_sha256': binding['parent_manifest_sha256'],
                 'bank_scope': 'complete_base_bank', 'sealed_bank': bank, 'branches': branches}
    return p, binding, bank, selection, ta, na


class AdmissionTests(unittest.TestCase):
    def test_complete_153_plus_extensions(self):
        p, binding, bank, selection, ta, na = fixture()
        self.assertEqual(len(base_candidates(p)), 153)
        self.assertEqual(len(validate_complete(selection, bank, p, ta, na, binding)), 156)

    def test_nn_fallback_is_exploration_only_and_branches_do_not_mix(self):
        p, binding, bank, selection, ta, na = fixture()
        validate_complete(selection, bank, p, ta, na, binding)
        (trees, tc), (neural, nc) = choose_rankings(selection, bank, p)
        self.assertEqual(len(trees), 3)
        self.assertEqual(len(neural), 3)
        for config in trees+neural:
            self.assertEqual(len(config['originating_branches']), 1)
        self.assertTrue(nc['1']['exploration_fallback'])
        self.assertFalse(nc['1']['selected_parent_feasible'])
        self.assertFalse(nc['1']['deployment_guard_relaxed'])
        self.assertFalse(nc['0']['exploration_fallback'])
        self.assertNotEqual(tc['0']['parent_config_id'], tc['1']['parent_config_id'])
        self.assertNotEqual(nc['0']['parent_config_id'], nc['1']['parent_config_id'])
        self.assertTrue(all(c['seeds'] == [1, 2, 3] and len(c['arms']) == 3 for c in neural))

    def test_physical_union_preserves_origins_and_excludes_ensemble(self):
        p, _, bank, selection, _, _ = fixture()
        same = copy.deepcopy(selection['branches']['0']['ranking'])
        selection['branches']['2']['ranking'] = same
        ensemble = 'tree-ensemble-not-native@1'
        bank['scores'][ensemble] = {'family': 'cross_model_ensemble'}
        selection['branches']['0']['ranking'].insert(0, {'candidate_id': ensemble+'/global', 'model_id': ensemble, 'policy': 'global', 'feasible': True})
        (trees, _), (neural, _) = choose_rankings(selection, bank, p)
        self.assertEqual(len(trees), 2)
        self.assertEqual(len(neural), 2)
        self.assertEqual(trees[0]['originating_branches'], ['0', '2'])
        self.assertEqual(neural[0]['originating_branches'], ['0', '2'])
        self.assertNotIn('ensemble', trees[0]['parent_config_id'])

    def test_missing_128_seed_base_or_branch_rejected(self):
        for mode in ('128', 'seed', 'base', 'branch', 'ranking', 'admission'):
            with self.subTest(mode=mode):
                p, binding, bank, selection, ta, na = fixture()
                neural_id = na['configurations'][0]+'@128'
                if mode in ('128', 'base'):
                    ident = neural_id if mode == '128' else next(iter(base_candidates(p)))
                    bank['scores'].pop(ident)
                    bank['expected_candidate_ids'].remove(ident)
                elif mode == 'seed':
                    bank['scores'][neural_id]['components'].pop()
                elif mode == 'branch':
                    bank['admissions']['0'].remove(neural_id)
                elif mode == 'ranking':
                    selection['branches']['0']['ranking'] = [r for r in selection['branches']['0']['ranking'] if r['model_id'] != neural_id]
                else:
                    na['admitted_by_branch']['0'] = []
                with self.assertRaises(ValueError):
                    validate_complete(selection, bank, p, ta, na, binding)

    def test_source_receipts_required_and_current(self):
        _, binding, _, _, _, _ = fixture()
        hashes = {'verify_supervision_cache.py': 'v', 'verify_search_context.py': 'c',
                  'run_supervision_tree.py': 't', 'run_supervision_neural.py': 'n', 'prepare_supervision_cache.py': 'p'}
        records = {'data': dict(status='passed', cache_manifest_sha256=binding['followup_manifest_sha256'],
            followup_sha256=binding['followup_protocol_sha256'], parent_manifest_sha256=binding['parent_manifest_sha256'],
            source_files_verified=1713, training_tiles=571, parent_prefix_points_verified=292352,
            verifier_sha256='v', context_verifier_sha256='c')}
        for kind, key in (('tree', 't'), ('neural', 'n')):
            records[kind] = dict(status='passed', training_performed=False, training_tiles=571,
                binding={**binding, 'cache_verification_sha256': 'receipt', 'script_hashes': {'run_supervision_'+kind+'.py': key, 'prepare_supervision_cache.py': 'p'}})
        records['tree'].update(parent_prefix_points=292352, development_arrays_read=False)
        records['neural'].update(parent_patches_exact=1142, parent_points_exact=292352, development_arrays_opened=False)
        validate_verifications(records, binding, hashes, 'receipt')
        mutations = [lambda r: r.pop('data'), lambda r: r.pop('tree'), lambda r: r.pop('neural'),
                     lambda r: r['data'].update(source_files_verified=0), lambda r: r['data'].update(verifier_sha256='changed'),
                     lambda r: r['data'].update(cache_manifest_sha256='stale'),
                     lambda r: r['tree']['binding'].update(cache_verification_sha256='different'),
                     lambda r: r['neural']['binding']['script_hashes'].update(run_supervision_neural_py='wrong'),
                     lambda r: r['neural']['binding'].update(followup_manifest_sha256='stale')]
        for mutation in mutations:
            changed = copy.deepcopy(records)
            mutation(changed)
            with self.assertRaises(ValueError):
                validate_verifications(changed, binding, hashes, 'receipt')

    def test_128_checkpoint_sources_are_verified_without_loading_labels(self):
        with tempfile.TemporaryDirectory(prefix='admission-models-') as directory:
            root = Path(directory)
            (root/'tools').mkdir()
            helper = root/'tools/run_search_neural.py'
            helper.write_text('frozen neural helper')
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            cfg = {'id': 'nn-pixel_mlp_wide-test', 'architecture': 'pixel_mlp_wide', 'seeds': [1, 2, 3], 'checkpoints': [8, 32, 64]}
            p = {'output_dir': 'results', 'neural': {'configurations': [cfg]}, 'tree': {'configurations': []}}
            binding = {'parent_protocol_sha256': 'p', 'parent_manifest_sha256': 'm'}
            info = {'config_id': cfg['id'], 'checkpoint': 128, 'components': []}
            bank = {'sources': {}, 'scores': {cfg['id']+'@128': info}}
            hashes = {'run_search_neural.py': digest(helper)}
            for seed in cfg['seeds']:
                folder = root/'results/neural'/f'{cfg["id"]}-s{seed}'
                folder.mkdir(parents=True)
                checkpoint = folder/'checkpoint-128.pt'
                sample = folder/'sample_probs-128.npy'
                checkpoint.write_bytes(b'synthetic checkpoint bytes; never deserialized')
                sample.write_bytes(b'synthetic sample bytes; never interpreted as labels')
                run = {'status': 'complete', 'final_epoch': 128, 'configuration': cfg, 'seed': seed,
                       'binding': {'protocol_sha256': 'p', 'manifest_sha256': 'm', 'extension_admission_sha256': 'a', 'script_hashes': hashes}}
                (folder/'run-extension.json').write_text(json.dumps(run))
                receipt = {'protocol_sha256': 'p', 'probabilities_sha256': digest(sample), 'checkpoint_sha256': digest(checkpoint), 'script_hashes': hashes}
                rp = folder/'prediction-128.json'
                rp.write_text(json.dumps(receipt))
                bank['sources'][str(rp.relative_to(root))] = digest(rp)
                info['components'].append({'seed': seed, 'path': str(sample.relative_to(root)), 'sha256': digest(sample)})
            ensemble = root/'results/ensemble.npy'
            ensemble.write_bytes(b'synthetic ensemble bytes')
            info.update(path=str(ensemble.relative_to(root)), sha256=digest(ensemble))
            verify_model_sources(root, bank, p, set(bank['scores']), binding, 'a', 'tree')
            with self.assertRaisesRegex(ValueError, '128 trajectory admission mismatch'):
                verify_model_sources(root, bank, p, set(bank['scores']), binding, 'wrong', 'tree')
            checkpoint.write_bytes(b'changed checkpoint')
            with self.assertRaisesRegex(ValueError, 'checkpoint missing/changed'):
                verify_model_sources(root, bank, p, set(bank['scores']), binding, 'a', 'tree')

    def test_extension_selection_source_hash_and_scope(self):
        with tempfile.TemporaryDirectory(prefix='admission-source-') as directory:
            root = Path(directory)
            (root/'tools').mkdir()
            (root/'tools/generator.py').write_text('frozen generator')
            (root/'tools/search_selection.py').write_text('frozen selector')
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            binding = {'parent_protocol_sha256': 'p', 'parent_manifest_sha256': 'm'}
            source = root/'selection.json'
            record = dict(status='complete', scope='inner-selection-only', outer_metrics_emitted=False,
                          protocol_sha256='p', manifest_sha256='m', script_sha256=digest(root/'tools/search_selection.py'))
            source.write_text(json.dumps(record))
            admission = dict(script_sha256=digest(root/'tools/generator.py'), selection_path='selection.json', selection_sha256=digest(source))
            validate_extension_source(root, admission, 'generator.py', binding)
            source.write_text(json.dumps({**record, 'outer_metrics_emitted': True}))
            with self.assertRaises(ValueError):
                validate_extension_source(root, admission, 'generator.py', binding)
            admission['selection_sha256'] = digest(source)
            with self.assertRaises(ValueError):
                validate_extension_source(root, admission, 'generator.py', binding)
            with self.assertRaises(ValueError):
                path_in(root, '../escape.json')


if __name__ == '__main__':
    unittest.main(verbosity=2)

"""Synthetic complete artifacts and fail-closed supervision sealing tests; no fit."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import seal_supervision_bank as s


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root):
    p = json.loads((s.ROOT/'search_protocol.json').read_text())
    f = {'output_dir': 'supervision'}
    old = {'dev_tiles': [{'id': i} for i in range(146)], 'files': {'dev_features.npy': 'dev-input-hash'}}
    new = {'files': {n: n+'-hash' for n in ('train_features.npy', 'train_y.npy', 'train_regions.npy')},
           'tiles': [{'count': 9000, 'region': 'east'}, {'count': 9000, 'region': 'west'}]}
    binding = {k: str(i)*64 for i, k in enumerate(('parent_protocol_sha256', 'followup_protocol_sha256', 'parent_manifest_sha256', 'followup_manifest_sha256'))}
    for name in set.union(*s.HELPERS.values()):
        path = root/'tools'/name
        path.parent.mkdir(exist_ok=True)
        path.write_text('synthetic helper '+name)
    helper_hash = {kind: {name: s.sha(root/'tools'/name) for name in names} for kind, names in s.HELPERS.items()}
    array = np.full((146, 2048), .25, dtype=np.float32)
    np.save(root/'parent-probs.npy', array)
    dump(root/'parent-source.json', {'fixture': True})
    parent = dict(status='sealed', scope='complete_base_bank', protocol_sha256=binding['parent_protocol_sha256'],
        manifest_sha256=binding['parent_manifest_sha256'], expected_candidate_ids=['parent@64'],
        scores={'parent@64': dict(family='tree', path='parent-probs.npy', sha256=s.sha(root/'parent-probs.npy'), complexity=1)},
        sources={'parent-source.json': s.sha(root/'parent-source.json')}, admissions={b: ['parent@64'] for b in ('0', '1', '2', 'final')})
    dump(root/'parent.json', parent)
    base_cfg = p['tree']['configurations'][0]
    cfg = dict(base_cfg, id='supervised-tree', parent_config_id=base_cfg['id'], budgets=s.BUDGETS,
               checkpoints=s.TREE_EPOCHS, originating_branches=['0'])
    neural_cfg = p['neural']['configurations'][0]
    selection = dict(status='complete', scope='inner-selection-only', outer_metrics_emitted=False,
        protocol_sha256=binding['parent_protocol_sha256'], manifest_sha256=binding['parent_manifest_sha256'],
        branches={'0': {'branch': '0', 'ranking': [{'model_id': base_cfg['id']+'@100', 'feasible': True},
                                                 {'model_id': neural_cfg['id']+'@64', 'feasible': True}]}})
    dump(root/'selection.json', selection)
    common = dict(binding, status='admitted', outer_scores_read=False, selection_path='selection.json', selection_sha256=s.sha(root/'selection.json'))
    ta = dict(common, configurations=[cfg])
    na = dict(common, configurations=[dict(parent_config_id=neural_cfg['id'], architecture=neural_cfg['architecture'],
        arms=s.ARMS, seeds=neural_cfg['seeds'], originating_branches=['0'])])
    dump(root/'tree-admission.json', ta)
    dump(root/'neural-admission.json', na)
    for budget in s.BUDGETS:
        folder = root/'supervision/tree'/f'{cfg["id"]}-b{budget}'
        folder.mkdir(parents=True)
        (folder/'pooled.txt').write_text('synthetic pinned model')
        bind = dict(binding, script_hashes=helper_hash['tree'], admission_sha256=s.sha(root/'tree-admission.json'),
                    selection_path='selection.json', selection_sha256=common['selection_sha256'])
        points = 2*min(9000, budget)
        train = dict(status='trained', config=cfg, budget=budget, checkpoints=s.TREE_EPOCHS, binding=bind,
            originating_branches=['0'], training_arrays=new['files'], models={'pooled': dict(file='pooled.txt',
            sha256=s.sha(folder/'pooled.txt'), actual_rounds=3200, checkpoint_iterations=s.TREE_EPOCHS, train_pixels=points)},
            domain_statistics={'pooled': dict(budget=budget, domain='pooled', tile_count=2, train_pixels=points)})
        dump(folder/'training.json', train)
        scores = {}
        for epoch in s.TREE_EPOCHS:
            path = folder/f'sample_probs-{epoch}.npy'
            np.save(path, array)
            scores[str(epoch)] = dict(file=path.name, sha256=s.sha(path))
        dump(folder/'predictions.json', dict(status='complete', config_id=cfg['id'], budget=budget, binding=bind,
            originating_branches=['0'], training_sha256=s.sha(folder/'training.json'), scores=scores,
            labels_read=False, area_read=False, tile_ids=list(range(146)), prediction_input_sha256='dev-input-hash'))
    for arm in s.ARMS:
        for i, seed in enumerate(neural_cfg['seeds']):
            folder = root/'supervision/neural'/f'{neural_cfg["id"]}-{arm}-s{seed}'
            folder.mkdir(parents=True)
            core = dict(binding, script_hashes=helper_hash['neural'])
            bind = dict(core, admission_sha256=s.sha(root/'neural-admission.json'), selection_sha256=common['selection_sha256'], selection_path='selection.json')
            dump(folder/'run.json', dict(status='complete', final_epoch=64, configuration=neural_cfg, arm=arm, seed=seed,
                training_only=True, from_scratch=True, binding=bind, originating_branches=['0']))
            for epoch in s.NEURAL_EPOCHS:
                cp = folder/f'checkpoint-{epoch}.pt'
                torch.save(dict(model={}, configuration=neural_cfg, epoch=epoch, arm=arm, seed=seed, binding=bind,
                    originating_branches=['0'], scheduler=dict(cycle_length=64, cycle_start=0, completed_cycle_epoch=epoch, recipe=neural_cfg['recipe'])), cp)
                path = folder/f'sample_probs-{epoch}.npy'
                np.save(path, np.full((146, 2048), .1+i*.2, dtype=np.float32))
                # Actual producer deliberately emits only core binding here.
                dump(folder/f'prediction-{epoch}.json', dict(status='complete', checkpoint_sha256=s.sha(cp),
                    probabilities_sha256=s.sha(path), binding=core, originating_branches=['0'], tile_ids=list(range(146)), labels_read=False, metrics_computed=False))
    return p, f, old, new, binding, neural_cfg


class SealSupervisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic-supervision-seal-')
        self.root = Path(self.temp.name)
        self.p, self.f, self.old, self.new, self.binding, self.nn = fixture(self.root)
        self.output = self.root/'banks/supervision.json'

    def tearDown(self):
        self.temp.cleanup()

    def engine(self):
        return s.Sealer(self.root, self.p, self.f, self.old, self.new, self.binding,
                        self.root/'parent.json', self.root/'tree-admission.json', self.root/'neural-admission.json')

    def assert_rejected(self):
        with self.assertRaises((ValueError, FileNotFoundError, KeyError)):
            self.engine().seal(self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.output.parent/'supervision-scores').exists())

    def test_complete_artifacts_preserve_parent_and_bind_every_model(self):
        result = self.engine().seal(self.output)
        self.assertEqual(result['added_candidates'], 21)
        bank = json.loads(self.output.read_text())
        parent = json.loads((self.root/'parent.json').read_text())
        self.assertEqual(bank['scope'], 'complete_base_bank')
        self.assertEqual(bank['scores']['parent@64'], parent['scores']['parent@64'])
        self.assertEqual(bank['sources']['parent-source.json'], parent['sources']['parent-source.json'])
        self.assertEqual(bank['admissions']['1'], ['parent@64'])
        self.assertEqual(len(bank['admissions']['0']), 22)
        self.assertEqual(len(bank['model_files']), 30)
        self.assertEqual(bank['parent_bank_sha256'], s.sha(self.root/'parent.json'))
        for arm in s.ARMS:
            for epoch in s.NEURAL_EPOCHS:
                entry = bank['scores'][s.neural_id(self.nn['id'], arm, epoch)]
                pieces = [np.load(self.root/c['path']).astype(np.float64) for c in entry['components']]
                np.testing.assert_array_equal(np.load(self.root/entry['path']), np.mean(pieces, axis=0).astype(np.float32))
                self.assertEqual(entry['binding'], self.binding)
                self.assertEqual(entry['family'], 'neural_supervision_ensemble')
        trees = [e for e in bank['scores'].values() if e['family'] == 'tree_supervision']
        self.assertEqual({e['budget'] for e in trees}, set(s.BUDGETS))
        self.assertEqual(len(trees), 12)

    def test_missing_third_seed_rejected_before_output(self):
        folder = self.root/'supervision/neural'/f'{self.nn["id"]}-dense_cycle-s{self.nn["seeds"][-1]}'
        (folder/'checkpoint-64.pt').unlink()
        self.assert_rejected()

    def test_cross_branch_prediction_rejected(self):
        path = self.root/'supervision/neural'/f'{self.nn["id"]}-dense_fixed-s{self.nn["seeds"][0]}'/'prediction-8.json'
        value = json.loads(path.read_text())
        value['originating_branches'] = ['1']
        dump(path, value)
        self.assert_rejected()

    def test_probability_hash_change_rejected(self):
        path = self.root/'supervision/tree/supervised-tree-b2048/sample_probs-100.npy'
        np.save(path, np.full((146, 2048), .9, dtype=np.float32))
        self.assert_rejected()

    def test_budget_confusion_rejected(self):
        path = self.root/'supervision/tree/supervised-tree-b2048/training.json'
        value = json.loads(path.read_text())
        value['budget'] = 8192
        dump(path, value)
        self.assert_rejected()

    def test_missing_large_budget_rejected(self):
        (self.root/'supervision/tree/supervised-tree-b32768/predictions.json').unlink()
        self.assert_rejected()

    def test_checkpoint_identity_change_with_updated_hash_rejected(self):
        folder = self.root/'supervision/neural'/f'{self.nn["id"]}-dense_fixed-s{self.nn["seeds"][0]}'
        cp = folder/'checkpoint-8.pt'
        value = torch.load(cp, weights_only=True)
        value['epoch'] = 32
        torch.save(value, cp)
        path = folder/'prediction-8.json'
        record = json.loads(path.read_text())
        record['checkpoint_sha256'] = s.sha(cp)
        dump(path, record)
        self.assert_rejected()


if __name__ == '__main__':
    unittest.main()

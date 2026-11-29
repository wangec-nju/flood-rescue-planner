"""Synthetic unified full-prediction gates; no real prediction or fitting."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from test_seal_supervision_bank import fixture as artifact_fixture, dump
from seal_supervision_bank import Sealer, tree_id, neural_id
from structure_models import make_model
from predict_supervision_full import (plan, resources, load_engines, predict_input,
    validate_parent_preservation, sha, BASELINE, expected_base)

torch.set_num_threads(2)


def fixture(root):
    p, f, old, new, binding, nn = artifact_fixture(root)
    parent = json.loads((root/'parent.json').read_text())
    parent['scores'] = {}
    for family, configs in (('tree', p['tree']['configurations']), ('neural_ensemble', p['neural']['configurations'])):
        for cfg in configs:
            for epoch in cfg['checkpoints']:
                info = dict(family=family, config_id=cfg['id'], checkpoint=epoch, path='parent-probs.npy', sha256=sha(root/'parent-probs.npy'), complexity=1)
                if family == 'neural_ensemble':
                    info['components'] = [{'seed': seed} for seed in cfg['seeds']]
                parent['scores'][cfg['id']+'@'+str(epoch)] = info
    members = [cfg['id']+'@100' for cfg in p['tree']['configurations'][:3]]
    ensemble = 'ensemble-parent'
    parent['scores'][ensemble] = dict(family='cross_model_ensemble', components=[dict(model_id=m, weight=1/3) for m in members],
                                     path='parent-probs.npy', sha256=sha(root/'parent-probs.npy'), complexity=3)
    parent['expected_candidate_ids'] = list(parent['scores'])
    parent['admissions'] = {b: [ensemble] for b in ('0', '1', '2', 'final')}
    for cfg in p['tree']['configurations'][:3]:
        folder = root/p['output_dir']/'tree'/cfg['id']
        folder.mkdir(parents=True)
        models = {}
        for domain in (('pooled',) if cfg['domain'] == 'pooled' else ('east', 'west')):
            path = folder/(domain+'.txt')
            path.write_text('pinned synthetic tree model')
            models[domain] = dict(file=path.name, sha256=sha(path))
        training = folder/'training.json'
        dump(training, dict(status='trained', config=cfg, protocol_sha256=binding['parent_protocol_sha256'],
                            manifest_sha256=binding['parent_manifest_sha256'], models=models))
        parent['sources'][str(training.relative_to(root))] = sha(training)
    dump(root/'parent.json', parent)
    # Replace fixture empty state_dicts with actual initialized (never fit) weights.
    for arm in ('dense_fixed', 'sparse_cycle', 'dense_cycle'):
        for seed in nn['seeds']:
            model = make_model(nn['architecture'], seed)
            folder = root/'supervision/neural'/f'{nn["id"]}-{arm}-s{seed}'
            for epoch in (8, 32, 64):
                cp = folder/f'checkpoint-{epoch}.pt'
                payload = torch.load(cp, weights_only=True)
                payload['model'] = model.state_dict()
                torch.save(payload, cp)
                receipt_path = folder/f'prediction-{epoch}.json'
                receipt = json.loads(receipt_path.read_text())
                receipt['checkpoint_sha256'] = sha(cp)
                dump(receipt_path, receipt)
    output = root/'banks/unified.json'
    engine = Sealer(root, p, f, old, new, binding, root/'parent.json', root/'tree-admission.json', root/'neural-admission.json')
    engine.seal(output)
    bank = json.loads(output.read_text())
    ta, na = json.loads((root/'tree-admission.json').read_text()), json.loads((root/'neural-admission.json').read_text())
    tid = tree_id(ta['configurations'][0]['id'], 2048, 100)
    nid = neural_id(nn['id'], 'dense_fixed', 8)
    branches = {}
    for branch in ('0', '1', '2'):
        ids = [BASELINE+'/global'] + ([tid+'/global', nid+'/global'] if branch == '0' else [ensemble+'/global'] if branch == '2' else [])
        branches[branch] = {'branch': branch, 'admission_proposals': {'full_pixel_finalists': ids},
            'ranking': [{'candidate_id': candidate, 'model_id': candidate.split('/')[0], 'policy': candidate.split('/')[1], 'feasible': True} for candidate in ids]}
    selection = dict(status='complete', scope='inner-selection-only', outer_metrics_emitted=False, bank_scope='complete_base_bank',
                     sealed_bank=bank, sealed_bank_sha256=sha(output), protocol_sha256=binding['parent_protocol_sha256'],
                     manifest_sha256=binding['parent_manifest_sha256'], branches=branches)
    return dict(p=p, f=f, bank=bank, parent=parent, selection=selection, binding=binding, ta=ta, na=na,
                bank_hash=sha(output), tree_id=tid, neural_id=nid, root=root, members=members)


class SupervisionFullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='synthetic-supervision-full-')
        cls.data = fixture(Path(cls.temporary.name))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def planning(self, data=None):
        d = self.data if data is None else data
        return plan(d['bank'], d['selection'], d['p'], d['bank_hash'], d['binding'], d['ta'], d['na'])

    def resource(self, entry, data=None):
        d = self.data if data is None else data
        return resources(entry, d['bank'], d['p'], d['f'], d['binding'], d['ta'], d['na'], d['root'])

    def test_complete_mixed_bank_plan_resources_and_dependency_only(self):
        d = self.data
        self.assertEqual(len(expected_base(d['p'])), 153)
        validate_parent_preservation(d['bank'], d['parent'])
        union = self.planning()
        self.assertEqual(len(union), 6)
        for member in d['members'][1:]:
            self.assertTrue(union[member]['dependency_only'])
            self.assertEqual(union[member]['branch_admissions'], {})
            self.assertEqual(union[member]['dependency_branches'], ['2'])
        self.assertEqual(set(union[d['neural_id']]['branch_admissions']), {'0'})
        for entry in union.values():
            spec = self.resource(entry)
            self.assertIn(spec['kind'], ('tree', 'neural', 'ensemble'))
        self.assertTrue(self.resource(union[d['tree_id']])['supervision'])
        self.assertFalse(self.resource(union[BASELINE])['supervision'])

    def test_supervision_neural_real_graph_forward_only_and_mask(self):
        d = self.data
        spec = self.resource(self.planning()[d['neural_id']])
        models = load_engines(spec, d['binding'], d['root'])
        x = np.zeros((5, 256, 256), dtype=np.float32)
        mask = np.zeros((256, 256), dtype=bool)
        mask[17, 23] = mask[200, 199] = True
        actual = predict_input(spec, models, x, mask, 'east', d['p'])
        with torch.inference_mode():
            values = [float(model(torch.zeros(1, 5, 1, 1))[0, 0, 0, 0].sigmoid()) for model in models]
        np.testing.assert_array_equal(actual[mask], np.full(2, np.float32(np.mean(values))))
        self.assertTrue(np.isnan(actual[~mask]).all())

    def test_wrong_branch_rejected_even_if_bank_admission_forged(self):
        for forge in (False, True):
            d = copy.deepcopy(self.data)
            ident = d['neural_id']
            d['selection']['branches']['1']['admission_proposals']['full_pixel_finalists'].append(ident+'/global')
            d['selection']['branches']['1']['ranking'].append(dict(candidate_id=ident+'/global', model_id=ident, policy='global', feasible=True))
            if forge:
                d['bank']['admissions']['1'].append(ident)
            with self.assertRaises(ValueError):
                self.planning(d)

    def test_missing_seed_illegal_family_missing_checkpoint_and_branch(self):
        mutations = [lambda d: d['bank']['scores'][d['neural_id']]['components'].pop(),
                     lambda d: d['bank']['scores'][d['tree_id']].update(family='illegal_model'),
                     lambda d: d['bank']['scores'].pop(d['tree_id']),
                     lambda d: d['selection']['branches'].pop('2')]
        for mutation in mutations:
            d = copy.deepcopy(self.data)
            mutation(d)
            with self.assertRaises(ValueError):
                self.planning(d)

    def test_parent_provenance_must_be_preserved(self):
        d = self.data
        bank = copy.deepcopy(d['bank'])
        bank['scores'][BASELINE]['sha256'] = 'changed'
        with self.assertRaises(ValueError):
            validate_parent_preservation(bank, d['parent'])
        bank = copy.deepcopy(d['bank'])
        bank['admissions']['2'] = []
        with self.assertRaises(ValueError):
            validate_parent_preservation(bank, d['parent'])

    def test_source_and_checkpoint_tampering_rejected(self):
        d = self.data
        union = self.planning()
        info = d['bank']['scores'][d['tree_id']]
        path = d['root']/info['training_path']
        original = path.read_bytes()
        try:
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'JSON source changed'):
                self.resource(union[d['tree_id']])
        finally:
            path.write_bytes(original)
        cp = d['root']/d['bank']['scores'][d['neural_id']]['components'][0]['checkpoint_path']
        original = cp.read_bytes()
        try:
            cp.write_bytes(b'changed checkpoint')
            with self.assertRaisesRegex(ValueError, 'model/checkpoint source changed'):
                self.resource(union[d['neural_id']])
        finally:
            cp.write_bytes(original)

    def test_checkpoint_arm_identity_is_checked_after_deserialization(self):
        d = self.data
        spec = self.resource(self.planning()[d['neural_id']])
        seed, path = spec['files'][0]
        saved = torch.load(path, weights_only=True)
        saved['arm'] = 'dense_cycle'
        changed = d['root']/'wrong-arm.pt'
        torch.save(saved, changed)
        spec['files'][0] = (seed, changed)
        with self.assertRaisesRegex(ValueError, 'supervision checkpoint provenance mismatch'):
            load_engines(spec, d['binding'], d['root'])


if __name__ == '__main__':
    unittest.main(verbosity=2)

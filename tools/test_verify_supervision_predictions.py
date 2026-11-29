"""Synthetic metadata/resource/numeric checks. No real bank or model fit is used."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import verify_supervision_predictions as v
from test_seal_supervision_bank import fixture
from seal_supervision_bank import Sealer


class SupervisionPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='supervision-prediction-check-')
        cls.root = Path(cls.temp.name)
        cls.p, cls.f, cls.old, cls.new, cls.binding, cls.nn = fixture(cls.root)
        cls.ta = json.loads((cls.root/'tree-admission.json').read_text())
        cls.na = json.loads((cls.root/'neural-admission.json').read_text())
        output = cls.root/'banks/supervision.json'
        Sealer(cls.root, cls.p, cls.f, cls.old, cls.new, cls.binding, cls.root/'parent.json', cls.root/'tree-admission.json', cls.root/'neural-admission.json').seal(output)
        cls.bank = json.loads(output.read_text())
        cls.parent = json.loads((cls.root/'parent.json').read_text())
        cls.expected = v.supervision_configurations(cls.p, cls.ta, cls.na, cls.binding)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def checker(self, bank=None):
        checker = object.__new__(v.SupervisionVerifier)
        checker.root, checker.protocol, checker.followup = self.root, self.p, self.f
        checker.context_binding, checker.tree_admission, checker.neural_admission = self.binding, self.ta, self.na
        checker.bank, checker.files = bank or copy.deepcopy(self.bank), {}
        return checker

    def test_complete_inventory_and_all_resources_without_selection(self):
        v.inventory(self.bank, self.parent, self.expected, self.binding)
        checker = self.checker()
        with patch('predict_supervision_full.plan', side_effect=AssertionError('future selection planner called')):
            for ident, expected in self.expected.items():
                spec = checker.resource(ident)
                self.assertEqual(spec['kind'], expected['kind'])
                self.assertEqual(spec['epoch'], expected['epoch'])
        self.assertEqual(len(self.expected), 21)

    def test_cross_budget_fingerprint_rejected(self):
        bank = copy.deepcopy(self.bank)
        name = next(k for k,vv in self.expected.items() if vv['kind'] == 'tree' and vv['budget'] == 2048)
        bank['scores'][name]['budget'] = 8192
        with self.assertRaisesRegex(ValueError, 'budget fingerprint'):
            v.inventory(bank, self.parent, self.expected, self.binding)

    def test_cross_arm_fingerprint_rejected(self):
        bank = copy.deepcopy(self.bank)
        name = next(k for k,vv in self.expected.items() if vv['kind'] == 'neural' and vv['arm'] == 'dense_fixed')
        bank['scores'][name]['arm'] = 'dense_cycle'
        with self.assertRaisesRegex(ValueError, 'arm fingerprint'):
            v.inventory(bank, self.parent, self.expected, self.binding)

    def test_missing_seed_and_unknown_family_rejected(self):
        name = next(k for k,vv in self.expected.items() if vv['kind'] == 'neural')
        for mutation in ('seed', 'family'):
            bank = copy.deepcopy(self.bank)
            if mutation == 'seed':
                bank['scores'][name]['components'].pop()
            else:
                bank['scores'][name]['family'] = 'unknown_supervision'
            with self.assertRaises(ValueError):
                v.inventory(bank, self.parent, self.expected, self.binding)

    def test_cross_branch_and_changed_parent_rejected(self):
        name = next(iter(self.expected))
        bank = copy.deepcopy(self.bank)
        bank['admissions']['1'].append(name)
        with self.assertRaisesRegex(ValueError, 'cross-branch'):
            v.inventory(bank, self.parent, self.expected, self.binding)
        bank = copy.deepcopy(self.bank)
        bank['scores']['parent@64']['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'parent score'):
            v.inventory(bank, self.parent, self.expected, self.binding)

    def test_model_fingerprint_rejected_by_pure_resource_checker(self):
        bank = copy.deepcopy(self.bank)
        name = next(k for k,vv in self.expected.items() if vv['kind'] == 'neural')
        path = bank['scores'][name]['components'][0]['checkpoint_path']
        bank['model_files'][path] = '0'*64
        with self.assertRaisesRegex(ValueError, 'model_files'):
            self.checker(bank).resource(name)

    def test_correct_and_wrong_three_seed_mean(self):
        stored = [np.array([.1,.8],dtype=np.float32), np.array([.3,.2],dtype=np.float32), np.array([.9,.4],dtype=np.float32)]
        correct = np.mean([a.astype(np.float64) for a in stored],axis=0).astype(np.float32)
        self.assertEqual(v.check_mean(correct, stored, stored), 0.)
        with self.assertRaisesRegex(ValueError, 'stored three-seed mean'):
            v.check_mean(stored[0], stored, stored)
        with self.assertRaises(ValueError):
            v.check_mean(correct, stored, [np.roll(a,1) for a in stored])
        with self.assertRaisesRegex(ValueError, 'three seeds'):
            v.check_mean(correct, stored[:2], stored[:2])

    def test_all_architectures_coordinate_sentinel_and_shift(self):
        class CoordinateModel(torch.nn.Module):
            def forward(self, x):
                return x[:, :1]
        x = np.broadcast_to(np.linspace(-2,2,65536,dtype=np.float32).reshape(1,256,256),(5,256,256)).copy()
        flat = np.array([0,63,64,255,16000,65535],dtype=np.int64)
        expected = torch.sigmoid(torch.from_numpy(x[0].ravel()[flat])).numpy()
        for architecture in ('pixel_mlp_wide','local_cnn','unet_early'):
            direct = v.directly_forward_points(CoordinateModel(), architecture, x, flat)
            self.assertLessEqual(v.compare_probabilities(direct, expected, 'clean'), 1e-6)
            with self.assertRaises(ValueError):
                v.compare_probabilities(np.roll(direct,1), expected, 'coordinate shift')

    def test_tree_numeric_path_clean_and_shifted_samples_without_fit(self):
        checker = self.checker()
        ident = next(k for k,sp in self.expected.items() if sp['kind'] == 'tree' and sp['epoch'] == 100)
        spec = checker.resource(ident)
        checker.new_manifest = self.new
        checker.entries = [{'id':i,'region':'east' if i<2 else 'west'} for i in range(4)]
        checker.indices = np.tile(np.arange(2048,dtype=np.int64),(4,1))
        x = np.broadcast_to(np.linspace(0,1,65536,dtype=np.float32).reshape(1,256,256),(5,256,256)).copy()
        checker.features = np.zeros((4,2048,45),dtype=np.float32)
        checker.features[:,:,:5] = x.reshape(5,-1)[:,:2048].T
        checker.tree_plan = v.fixed_plan(checker.entries,2,32)
        checker.input_x = lambda i: x
        original_bound = checker.bound_json
        def bound(relative):
            record = original_bound(relative)
            if 'tile_ids' in record:
                record = dict(record, tile_ids=list(range(4)))
            return record
        checker.bound_json = bound
        scores = (.2+.6*checker.features[:,:,0]).astype(np.float32)
        checker.scores = lambda *args: scores
        parent_seed = self.p['tree']['seed']
        class FakeBooster:
            def __init__(self, **kwargs):
                self.params = {'seed': parent_seed, 'num_leaves': spec['config']['leaves']}
            def current_iteration(self):
                return 3200
            def num_feature(self):
                return 5
            def predict(self, values, num_iteration, num_threads):
                if num_iteration != 100:
                    raise AssertionError('checkpoint confused')
                return .2+.6*values[:,0]
        with patch('lightgbm.Booster', FakeBooster):
            result = checker.tree_added(ident)
            self.assertEqual(result['checked_points'],128)
            self.assertEqual(result['max_error'],0.)
            checker.scores = lambda *args: np.roll(scores,1,axis=1)
            with self.assertRaises(ValueError):
                checker.tree_added(ident)


if __name__ == '__main__':
    unittest.main()

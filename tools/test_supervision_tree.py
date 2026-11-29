"""No-fit tests for admission, nested tile loading and train/predict read allowlists."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import run_supervision_tree as runner
from search_protocol_checker import ROOT as ACTUAL_ROOT, sha


def fixture():
    count = 9000
    tiles = []
    for i, region in enumerate(('east', 'west', 'east')):
        tiles.append(dict(id=100+i, original_split='train', region=region, offset=i*count,
            count=count, valid_pixels=count, orig512coords=list(range(512)),
            budget_counts={str(b): min(b, count) for b in runner.BUDGETS}))
    features = np.empty((3*count, 45), dtype=np.float32)
    features[:] = np.arange(45, dtype=np.float32)
    features[:, 0] = np.arange(len(features), dtype=np.float32)
    y = (np.arange(len(features)) % 2).astype(np.uint8)
    regions = np.repeat(np.array([0, 1, 0], dtype=np.int8), count)
    return {'tiles': tiles}, (features, y, regions)


class SupervisionTreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((ACTUAL_ROOT/'search_protocol.json').read_text())

    def setUp(self):
        self.manifest, self.arrays = fixture()
        self.binding = {key: str(i)*64 for i, key in enumerate((
            'parent_protocol_sha256', 'followup_protocol_sha256', 'parent_manifest_sha256', 'followup_manifest_sha256'))}
        self.config = dict(id='supervision-tree-baseline', parent_config_id='tree-l15-raw-pooled-n1', features='raw',
            domain='pooled', leaves=15, negative_weight=1, checkpoints=list(runner.CHECKPOINTS), budgets=list(runner.BUDGETS), originating_branches=['0'])
        self.admission = dict(self.binding, status='admitted', selection_sha256='a'*64,
                              outer_scores_read=False, configurations=[self.config])
        self.selection = dict(status='complete', scope='inner-selection-only', outer_metrics_emitted=False,
            protocol_sha256=self.binding['parent_protocol_sha256'], manifest_sha256=self.binding['parent_manifest_sha256'],
            branches={'0': {'ranking': [{'model_id': self.config['parent_config_id']+'@100', 'feasible': True}]}})

    def validate(self, admission=None, budget=2048):
        return runner.validate_admission(admission or self.admission, self.protocol, self.binding,
                                          self.config['id'], budget, self.selection)

    def test_clean_admission_and_tile_prefix_loaders(self):
        self.assertEqual(self.validate(), self.config)
        for budget in runner.BUDGETS:
            x, y, weights, stats = runner.domain_matrix(self.arrays, self.manifest, budget, 'pooled', list(range(5)), 2)
            n = min(budget, 9000)
            self.assertEqual(x.shape, (3*n, 5))
            self.assertTrue(x.flags.c_contiguous)
            self.assertEqual(stats['original_prefix_points'], 1536)
            for i in range(3):
                np.testing.assert_array_equal(x[i*n:(i+1)*n], self.arrays[0][i*9000:i*9000+n, :5])
                np.testing.assert_array_equal(y[i*n:i*n+512], self.arrays[1][i*9000:i*9000+512])
            np.testing.assert_array_equal(weights, np.where(y == 1, 1., 2.))
            self.assertFalse(np.shares_memory(x, self.arrays[0]))

    def test_experts_use_only_their_region(self):
        for domain, expected_tiles in [('east', [0, 2]), ('west', [1])]:
            x, _, _, stats = runner.domain_matrix(self.arrays, self.manifest, 2048, domain, list(range(25)), 1)
            self.assertEqual(stats['tile_count'], len(expected_tiles))
            expected = np.concatenate([self.arrays[0][i*9000:i*9000+2048, :25] for i in expected_tiles])
            np.testing.assert_array_equal(x, expected)
            self.assertEqual(stats['region_point_counts']['west' if domain == 'east' else 'east'], 0)

    def test_no_silent_all_valid_budget(self):
        with self.assertRaisesRegex(ValueError, 'undeclared budget'):
            self.validate(budget=65536)
        with self.assertRaisesRegex(ValueError, 'undeclared budget'):
            runner.tile_slices(self.manifest, 65536, 'pooled')

    def test_changed_budget_ladder_rejected(self):
        self.config['budgets'] = [2048, 8192, 65536]
        with self.assertRaisesRegex(ValueError, 'budget ladder'):
            self.validate()

    def test_changed_parent_domain_rejected(self):
        self.config['domain'] = 'experts'
        with self.assertRaisesRegex(ValueError, 'parent domain'):
            self.validate()
        with self.assertRaisesRegex(ValueError, 'invalid training domain'):
            runner.tile_slices(self.manifest, 2048, 'north')

    def test_unadmitted_and_fingerprint_change_rejected(self):
        for mutation in ('status', 'outer_scores_read', 'followup_manifest_sha256'):
            admission = copy.deepcopy(self.admission)
            admission[mutation] = {'status': 'proposed', 'outer_scores_read': True, 'followup_manifest_sha256': 'f'*64}[mutation]
            with self.assertRaises(ValueError):
                self.validate(admission)

    def test_wrong_originating_branch_rejected(self):
        self.config['originating_branches'] = ['1']
        with self.assertRaisesRegex(ValueError, 'branch missing'):
            self.validate()

    def test_not_highest_feasible_native_tree_rejected(self):
        self.selection['branches']['0']['ranking'].insert(0, {'model_id': 'tree-l63-raw-pooled-n1@1600', 'feasible': True})
        with self.assertRaisesRegex(ValueError, 'highest-ranked'):
            self.validate()

    def test_neural_or_ensemble_cannot_be_native_parent(self):
        self.config['parent_config_id'] = 'nn-local_cnn-cosine'
        with self.assertRaisesRegex(ValueError, 'native tree'):
            self.validate()

    def test_region_array_corruption_rejected(self):
        self.arrays[2][9000] = 0
        with self.assertRaisesRegex(ValueError, 'region/domain mismatch'):
            runner.domain_matrix(self.arrays, self.manifest, 2048, 'west', list(range(5)), 1)

    def test_broken_tile_offset_and_parent_prefix_rejected(self):
        self.manifest['tiles'][1]['offset'] += 1
        with self.assertRaisesRegex(ValueError, 'offset/count'):
            runner.tile_slices(self.manifest, 2048, 'pooled')
        self.manifest['tiles'][1]['offset'] -= 1
        self.manifest['tiles'][1]['orig512coords'][1] = 0
        with self.assertRaisesRegex(ValueError, '512 prefix'):
            runner.tile_slices(self.manifest, 2048, 'pooled')

    def test_nonprefix_columns_rejected(self):
        with self.assertRaisesRegex(ValueError, 'feature columns'):
            runner.domain_matrix(self.arrays, self.manifest, 2048, 'pooled', [0, 2, 3, 4, 5], 1)

    def test_nan_and_nonbinary_training_values_rejected(self):
        self.arrays[0][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'invalid training values'):
            runner.domain_matrix(self.arrays, self.manifest, 2048, 'pooled', list(range(5)), 1)
        self.arrays[0][0, 0] = 0
        self.arrays[1][0] = 255
        with self.assertRaisesRegex(ValueError, 'invalid training values'):
            runner.domain_matrix(self.arrays, self.manifest, 2048, 'pooled', list(range(5)), 1)

    def test_train_array_allowlist_excludes_development(self):
        with tempfile.TemporaryDirectory(prefix='supervision-tree-loader-') as directory:
            root = Path(directory)
            manifest = copy.deepcopy(self.manifest)
            manifest['files'] = {}
            for name, array in zip(('train_features.npy', 'train_y.npy', 'train_regions.npy'), self.arrays):
                np.save(root/name, array)
                manifest['files'][name] = sha(root/name)
            loaded = []
            real_load = np.load
            def monitored_load(path, *args, **kwargs):
                self.assertNotIn('dev', Path(path).name)
                loaded.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            with patch.object(runner.np, 'load', side_effect=monitored_load):
                arrays = runner.load_arrays(root, manifest)
            self.assertEqual(loaded, ['train_features.npy', 'train_y.npy', 'train_regions.npy'])
            self.assertEqual(arrays[0].shape, (27000, 45))
            with self.assertRaisesRegex(ValueError, 'read allow-list'):
                runner.checked_array(root, manifest, 'dev_features.npy', ('train_features.npy', 'train_y.npy', 'train_regions.npy'))
            with self.assertRaisesRegex(ValueError, 'read allow-list'):
                runner.checked_array(root, manifest, 'dev_targets.npy', ('dev_features.npy',))

    def test_selection_file_binding_checked_before_training(self):
        with tempfile.TemporaryDirectory(prefix='supervision-tree-admission-') as directory:
            root = Path(directory)
            selected = root/'inner.json'
            selected.write_text(json.dumps(self.selection))
            self.admission.update(selection_path='inner.json', selection_sha256=sha(selected))
            admission_path = root/'admitted.json'
            admission_path.write_text(json.dumps(self.admission))
            with patch.object(runner, 'ROOT', root):
                cfg, binding = runner.admission_for(admission_path, self.protocol, self.binding, self.config['id'], 2048)
                self.assertEqual(cfg, self.config)
                self.assertEqual(binding['selection_sha256'], sha(selected))
                selected.write_text(json.dumps({**self.selection, 'outer_metrics_emitted': True}))
                with self.assertRaisesRegex(ValueError, 'selection hash changed'):
                    runner.admission_for(admission_path, self.protocol, self.binding, self.config['id'], 2048)


if __name__ == '__main__':
    unittest.main()

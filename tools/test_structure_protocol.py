"""Executable counterexamples: small in-memory fixtures, no imagery copies."""
import copy
import unittest
import numpy as np
from check_structure_protocol import validate_partition, validate_samples, validate_eval, validate_hashes


def fixture():
    source = {'tiles': []}
    split = {'tiles': [], 'buffer_degrees': .011, 'cuts_latitude': {'east': 1.0}}
    descriptions = [(1, 'train', 'fit', .1), (2, 'train', 'internal_calibration', 1.2),
                    (3, 'val', 'seen_outer_benchmark', 2.), (4, 'test', 'excluded_original_test', 3.),
                    (5, 'train', 'internal_buffer', .995)]
    for ident, old, role, latitude in descriptions:
        row = dict(id=ident, split=old, region='east', bounds=[0, latitude, .01, latitude+.01],
                   center=[.005, latitude+.005], block='east')
        source['tiles'].append(row)
        new = {k: v for k, v in row.items() if k != 'split'}
        new.update(original_split=old, role=role)
        split['tiles'].append(new)
    indices = np.tile(np.arange(256, dtype='int64'), (2, 1))
    targets = np.zeros((2, 256), dtype='float32')
    patches = [dict(id=1, region='east', core_row=0, core_col=col, indices=indices[i].tolist()) for i, col in enumerate((0, 64))]
    meta = dict(core=64, halo=32, patch=128, points_per_patch=256, patches_per_fit_tile=2,
                total_supervised_points=512, patches=patches)
    return source, split, meta, targets, indices

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.source, self.split, self.meta, self.targets, self.indices = fixture()

    def samples(self):
        return validate_samples(self.split, self.meta, self.targets, self.indices, (2, 5, 128, 128))

    def test_clean_fixture_passes(self):
        validate_partition(self.source, self.split)
        self.assertEqual(self.samples(), 512)

    def test_partition_overlap_rejected(self):
        self.split['tiles'].append(copy.deepcopy(self.split['tiles'][0]))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_partition(self.source, self.split)

    def test_original_test_into_fit_rejected(self):
        self.split['tiles'][3]['role'] = 'fit'
        with self.assertRaisesRegex(ValueError, 'original-test'):
            validate_partition(self.source, self.split)

    def test_original_test_into_benchmark_rejected(self):
        self.split['tiles'][3]['role'] = 'seen_outer_benchmark'
        with self.assertRaisesRegex(ValueError, 'original-test'):
            validate_partition(self.source, self.split)

    def test_cut_buffer_rejected(self):
        self.split['tiles'][4]['role'] = 'fit'
        with self.assertRaisesRegex(ValueError, 'buffer'):
            validate_partition(self.source, self.split)

    def test_duplicate_supervision_across_patches_rejected(self):
        self.meta['patches'][1]['core_col'] = 0
        with self.assertRaisesRegex(ValueError, 'duplicate supervised'):
            self.samples()

    def test_fewer_points_rejected(self):
        self.targets = self.targets[:, :-1]
        with self.assertRaisesRegex(ValueError, 'missing supervised'):
            self.samples()

    def test_changed_indices_rejected(self):
        self.indices[0, 0] = 300
        with self.assertRaisesRegex(ValueError, 'indices changed'):
            self.samples()

    def test_eval_domain_change_rejected(self):
        arrays = dict(x=np.zeros((5, 256, 256)), y=np.zeros((256, 256)),
                      valid=np.ones((256, 256), dtype=bool), area=np.ones((256, 256)))
        entry = dict(valid_pixels=65536, positive_pixels=0, evaluated_km2=.065536)
        validate_eval(entry, arrays)
        arrays['valid'][0, 0] = False
        with self.assertRaisesRegex(ValueError, 'domain changed'):
            validate_eval(entry, arrays)

    def test_source_hash_change_rejected(self):
        validate_hashes({'input': 'abc'}, {'input': 'abc'}, 'original source')
        with self.assertRaisesRegex(ValueError, 'original source hash changed'):
            validate_hashes({'input': 'abc'}, {'input': 'def'}, 'original source')

    def test_source_population_change_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unexpected file'):
            validate_hashes({'input': 'abc'}, {'input': 'abc', 'old-test': 'def'}, 'original source')

class IndependentMetricTests(unittest.TestCase):
    def test_confusion_and_weighted_metrics(self):
        from verify_structure_experiment import independent_counts, aggregate
        score = np.array([[.5, .75], [.25, .9]], dtype=np.float32)
        labels = np.array([[1, 0], [1, 0]])
        valid = np.ones((2, 2), dtype=bool)
        areas = np.array([[1., 2.], [3., 4.]])
        counts = independent_counts(score, labels, valid, areas)
        np.testing.assert_array_equal(counts[0, 9], [1, 2, 1, 0])
        np.testing.assert_array_equal(counts[1, 9], [1, 6, 3, 0])
        result = aggregate([counts], 9)
        self.assertAlmostEqual(result['area_f1'], 2/11)
        self.assertAlmostEqual(result['tile_mae_km2'], 3e-6)

    def test_outside_domain_score_rejected(self):
        from verify_structure_experiment import independent_counts
        valid = np.array([[True, False]])
        with self.assertRaisesRegex(ValueError, 'domain changed'):
            independent_counts(np.array([[.5, 0]], dtype=np.float32), np.array([[1, 0]]), valid, np.ones((1, 2)))

    def test_lowest_threshold_ties(self):
        from verify_structure_experiment import independent_counts, select
        counts = independent_counts(np.array([[1., 0]], dtype=np.float32), np.array([[1, 0]]),
                                    np.ones((1, 2), dtype=bool), np.ones((1, 2)))
        chosen, _, _ = select([counts])
        self.assertEqual(chosen, {'fixed_0.5': 9, 'f1': 0, 'area_mae': 0})

    def test_metric_fabrication_rejected(self):
        from verify_structure_experiment import numeric_equal
        with self.assertRaisesRegex(ValueError, 'metric mismatch'):
            numeric_equal('0.9', .2, 'area_f1')

if __name__ == '__main__':
    unittest.main()

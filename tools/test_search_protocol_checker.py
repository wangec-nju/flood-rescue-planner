"""Executable counterexamples for the persistent search boundary and cache checks."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from search_protocol_checker import (ROOT, FROZEN_PROTOCOL_SHA256, check, sha,
    validate_protocol, validate_digest, geometry_folds, validate_development,
    validate_label_access, validate_branch_admission, validate_source_manifest,
    validate_train_samples, validate_sample_weights, validate_geodesic_area, checked_path)


def fixture():
    rows = [dict(id=1, split='train', region='east', block='fit', center=[0., 0.], files={}),
            dict(id=2, split='test', region='east', block='test', center=[0., 1.], files={})]
    for region_index, region in enumerate(('east', 'west')):
        for fold in range(3):
            rows.append(dict(id=10+region_index*3+fold, split='val', region=region,
                             block=f'{region}-{fold}', center=[float(region_index), float(fold)], files={}))
    source = dict(tiles=rows)
    assignment = geometry_folds(source)
    dev = [dict(id=r['id'], region=r['region'], block=r['block'], fold=assignment[r['id']])
           for r in rows if r['split'] == 'val']
    return source, dev


def training_fixture():
    source, _ = fixture()
    indices = np.tile(np.arange(256, dtype=np.int64), (2, 1))
    targets = np.zeros((2, 256), dtype=np.float32)
    x = np.zeros((2, 5, 128, 128), dtype=np.float32)
    features = np.zeros((512, 45), dtype=np.float32)
    regions = np.zeros(512, dtype=np.int8)
    patches = [dict(id=1, region='east', core_row=0, core_col=64*i, indices=indices[i].tolist()) for i in range(2)]
    return [source, patches, indices, targets, x, features, regions]


class SearchProtocolTests(unittest.TestCase):
    def setUp(self):
        self.source, self.dev = fixture()

    def test_real_frozen_protocol_and_schema_pass(self):
        self.assertEqual(sha(ROOT/'search_protocol.json'), FROZEN_PROTOCOL_SHA256)
        result = check(schema_only=True)
        self.assertEqual(result['tree_checkpoints'], 108)
        self.assertEqual(result['neural_seed_fits'], 45)

    def test_candidate_library_mutation_rejected(self):
        p = json.loads((ROOT/'search_protocol.json').read_text())
        p['tree']['configurations'][0]['leaves'] = 31
        with self.assertRaisesRegex(ValueError, 'candidate library'):
            validate_protocol(p)

    def test_candidate_omission_rejected(self):
        p = json.loads((ROOT/'search_protocol.json').read_text())
        p['neural']['configurations'].pop()
        with self.assertRaisesRegex(ValueError, 'candidate library'):
            validate_protocol(p)

    def test_changed_protocol_digest_rejected(self):
        with self.assertRaisesRegex(ValueError, 'protocol hash changed'):
            validate_digest('0'*64, FROZEN_PROTOCOL_SHA256)

    def test_clean_geometry_passes(self):
        self.assertEqual(len(validate_development(self.source, self.dev)), 6)

    def test_geometry_ignores_labels(self):
        before = geometry_folds(self.source)
        for r in self.source['tiles']:
            r['positive_pixels'] = 999999
        self.assertEqual(before, geometry_folds(self.source))

    def test_original_test_in_development_rejected(self):
        self.dev[0]['id'] = 2
        with self.assertRaisesRegex(ValueError, 'original-test'):
            validate_development(self.source, self.dev)

    def test_old_training_calibration_in_development_rejected(self):
        self.dev[0]['id'] = 1
        with self.assertRaisesRegex(ValueError, 'old calibration'):
            validate_development(self.source, self.dev)

    def test_duplicate_tile_crossfold_rejected(self):
        row = copy.deepcopy(self.dev[0])
        row['fold'] = 1
        self.dev.append(row)
        with self.assertRaisesRegex(ValueError, 'crossfold overlap'):
            validate_development(self.source, self.dev)

    def test_wrong_block_fold_rejected(self):
        self.dev[0]['fold'] = 1
        with self.assertRaisesRegex(ValueError, 'fold assignment'):
            validate_development(self.source, self.dev)

    def test_clean_inner_access_passes(self):
        ids = [r['id'] for r in self.dev if r['fold'] != 0]
        self.assertEqual(set(validate_label_access(self.dev, 0, ids)), set(ids))
        a = [r['id'] for r in self.dev if r['fold'] == 1]
        validate_label_access(self.dev, 0, a, calibration_fold=1)

    def test_outer_labels_and_whole_development_prior_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outer labels'):
            validate_label_access(self.dev, 0, [r['id'] for r in self.dev])

    def test_inner_evaluation_labels_in_threshold_fit_rejected(self):
        ids = [r['id'] for r in self.dev if r['fold'] != 0]
        with self.assertRaisesRegex(ValueError, 'wrong inner fold'):
            validate_label_access(self.dev, 0, ids, calibration_fold=1)

    def test_old_calibration_label_access_rejected(self):
        with self.assertRaisesRegex(ValueError, 'old calibration'):
            validate_label_access(self.dev, 0, [1])

    def test_cross_branch_extension_admission_rejected(self):
        admitted = {'0': ['extension-a'], '1': ['extension-b'], '2': []}
        self.assertTrue(validate_branch_admission(0, 'extension-a', admitted))
        self.assertTrue(validate_branch_admission(2, 'base', admitted, ['base']))
        with self.assertRaisesRegex(ValueError, 'cross-branch'):
            validate_branch_admission(0, 'extension-b', admitted)

    def test_final_branch_does_not_authorize_outer_branch(self):
        admitted = {'final': ['final-only']}
        with self.assertRaisesRegex(ValueError, 'cross-branch'):
            validate_branch_admission(0, 'final-only', admitted)

    def test_forbidden_source_file_rejected_before_read(self):
        with self.assertRaisesRegex(ValueError, 'forbidden original-test'):
            validate_source_manifest(self.source, {'test.tif': 'abcdef'})

    def test_manifest_path_escape_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsafe manifest path'):
            checked_path(ROOT, '../outside')

    def test_clean_training_fixture_passes(self):
        self.assertEqual(validate_train_samples(*training_fixture()), 512)

    def test_original_test_supervision_rejected(self):
        args = training_fixture()
        args[1][0]['id'] = 2
        with self.assertRaisesRegex(ValueError, 'original-test'):
            validate_train_samples(*args)

    def test_duplicate_supervised_point_rejected(self):
        args = training_fixture()
        args[2][0, 1] = 0
        args[1][0]['indices'][1] = 0
        with self.assertRaisesRegex(ValueError, 'duplicate supervised point'):
            validate_train_samples(*args)

    def test_duplicate_supervised_core_rejected(self):
        args = training_fixture()
        args[1][1]['core_col'] = 0
        with self.assertRaisesRegex(ValueError, 'duplicate supervised core'):
            validate_train_samples(*args)

    def test_model_supervision_mismatch_rejected(self):
        args = training_fixture()
        args[5][0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'tree/neural supervised inputs differ'):
            validate_train_samples(*args)

    def test_wrong_sampling_weight_rejected(self):
        valid = np.ones((4, 4), dtype=bool)
        area = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
        ids = np.array([0, 2, 4, 6], dtype=np.int64)
        weights = area.ravel()[ids] * 4
        validate_sample_weights(ids, weights, area, valid, expected_count=4)
        with self.assertRaisesRegex(ValueError, 'sample area weight'):
            validate_sample_weights(ids, weights/4, area, valid, expected_count=4)

    def test_invalid_domain_sample_rejected(self):
        valid = np.ones((4, 4), dtype=bool)
        valid[0, 0] = False
        with self.assertRaisesRegex(ValueError, 'valid domain'):
            validate_sample_weights(np.array([0, 1], dtype=np.int64), np.ones(2),
                                    np.ones((4, 4)), valid, expected_count=2)

    def test_invented_geodesic_area_rejected(self):
        entry = dict(transform=[.01, 0, 113, 0, -.01, 29], crs='EPSG:4326')
        with self.assertRaisesRegex(ValueError, 'geodesic pixel area incorrect'):
            validate_geodesic_area(entry, np.ones((2, 2)))


if __name__ == '__main__':
    unittest.main()

"""Toy-only full-valid ladder tests; never construct the real cache or fit."""
import copy
import hashlib
import unittest
import numpy as np
from benchmark_core import local_stats
from prepare_supervision_cache import ordered_ladder
from verify_supervision_cache import independent_order
from prepare_all_valid_cache import (WINDOWS, full_order, validate_order, extend_tile,
                                     validate_extended_tile, validate_population)


def old_feature_map(x, mask):
    channels = list(x)
    for window in WINDOWS:
        for channel in x:
            mean, variance, _ = local_stats(channel, mask, window)
            channels.extend((mean, np.sqrt(np.maximum(variance, 0))))
    return np.stack(channels, axis=-1).astype(np.float32)


def toy():
    rng = np.random.default_rng(41)
    x = rng.random((5, 8, 9), dtype=np.float32)
    mask = np.ones((8, 9), dtype=bool)
    mask[0, 0] = False
    valid = mask.copy()
    valid[2, 4] = valid[5, 3] = False  # Input pixels exist but their labels do not.
    y = rng.integers(0, 2, (8, 9), dtype=np.uint8)
    y[~valid] = 255
    original = np.array([8, 2, 13, 60], dtype=np.int64)
    order = full_order(valid, original, 19, original_count=4)
    prefix = order[:12].copy()
    feature_map = old_feature_map(x, mask)
    features = feature_map.reshape(-1, 45)[prefix].copy()
    targets = y.ravel()[prefix].copy()
    return x, y, valid, mask, original, prefix, features, targets


class AllValidCacheTests(unittest.TestCase):
    def test_real_algorithm_namespace_extends_exact_32768_prefix(self):
        valid = np.ones((200, 200), dtype=bool)
        valid[170:180, 80:90] = False
        original = np.arange(512, dtype=np.int64)[::-1].copy()
        order = full_order(valid, original, 1047)
        self.assertEqual(len(order), int(valid.sum()))
        np.testing.assert_array_equal(order[:32768], ordered_ladder(valid, original, 1047))
        np.testing.assert_array_equal(order[:32768], independent_order(valid, original, 1047))
        validate_order(order, valid, original, 1047)
        self.assertEqual(len(np.unique(order)), len(order))

    def test_toy_exact_features_labels_domain_and_original_prefix(self):
        x, y, valid, mask, original, prefix, features, targets = toy()
        ids, output, labels = extend_tile(x, y, valid, mask, original, 19, prefix, features, targets, 12, 4)
        np.testing.assert_array_equal(ids[:12], prefix)
        np.testing.assert_array_equal(output[:12], features)
        np.testing.assert_array_equal(labels[:12], targets)
        np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(valid))
        np.testing.assert_array_equal(labels, y.ravel()[ids])
        np.testing.assert_array_equal(output[:, :5], x.reshape(5, -1).T[ids])
        # Original producer's full-map implementation yields the same f32 bits.
        np.testing.assert_array_equal(output, old_feature_map(x, mask).reshape(-1, 45)[ids])

    def test_context_uses_input_mask_not_label_valid_mask(self):
        x, y, valid, mask, original, prefix, features, targets = toy()
        ids, output, _ = extend_tile(x, y, valid, mask, original, 19, prefix, features, targets, 12, 4)
        wrong = old_feature_map(x, valid).reshape(-1, 45)[ids]
        self.assertGreater(float(np.max(np.abs(output[:, 5:]-wrong[:, 5:]))), .001)
        # Independent direct neighborhoods, symmetric padding = scipy reflect.
        for point_index in (0, 12, len(ids)-1):
            row, col = divmod(int(ids[point_index]), x.shape[2])
            expected = list(x[:, row, col])
            for window in WINDOWS:
                radius = window//2
                padded_mask = np.pad(mask, radius, mode='symmetric')
                take = padded_mask[row:row+window, col:col+window]
                for channel in x:
                    patch = np.pad(channel, radius, mode='symmetric')[row:row+window, col:col+window]
                    values = patch[take].astype(np.float64)
                    expected.extend((values.mean(), np.sqrt(max(0., np.mean(values*values)-values.mean()**2))))
            np.testing.assert_allclose(output[point_index], np.asarray(expected), atol=1e-6, rtol=0)

    def test_class_labels_never_affect_coordinate_order(self):
        x, y, valid, mask, original, prefix, features, targets = toy()
        ids, output, _ = extend_tile(x, y, valid, mask, original, 19, prefix, features, targets, 12, 4)
        swapped = y.copy()
        swapped[valid] = 1-swapped[valid]
        other, other_features, labels = extend_tile(x, swapped, valid, mask, original, 19, prefix, features, swapped.ravel()[prefix], 12, 4)
        np.testing.assert_array_equal(ids, other)
        np.testing.assert_array_equal(output, other_features)
        np.testing.assert_array_equal(labels, swapped.ravel()[ids])

    def test_duplicate_prefix_misalignment_and_illegal_labels_rejected(self):
        x, y, valid, mask, original, prefix, features, targets = toy()
        mutations = []
        duplicate = prefix.copy()
        duplicate[-1] = duplicate[0]
        mutations.append((y, mask, original, duplicate, features, targets))
        shifted = prefix.copy()
        shifted[[4, 5]] = shifted[[5, 4]]
        mutations.append((y, mask, original, shifted, features, targets))
        swapped_features = features.copy()
        swapped_features[[1, 2]] = swapped_features[[2, 1]]
        mutations.append((y, mask, original, prefix, swapped_features, targets))
        corrupt_y = y.copy()
        corrupt_y.ravel()[prefix[0]] = 255
        mutations.append((corrupt_y, mask, original, prefix, features, targets))
        bad_mask = mask.copy()
        bad_mask.ravel()[prefix[0]] = False
        mutations.append((y, bad_mask, original, prefix, features, targets))
        wrong_original = original.copy()
        wrong_original[0] = 0  # This input/label pixel is invalid.
        mutations.append((y, mask, wrong_original, prefix, features, targets))
        for target, input_mask, first, idx, feat, yy in mutations:
            with self.assertRaises(ValueError):
                extend_tile(x, target, valid, input_mask, first, 19, idx, feat, yy, 12, 4)

    def test_output_tail_duplicate_leak_feature_or_label_changed_rejected(self):
        x, y, valid, mask, original, prefix, features, targets = toy()
        ids, output, labels = extend_tile(x, y, valid, mask, original, 19, prefix, features, targets, 12, 4)
        for mode in ('duplicate', 'invalid-domain', 'wrong-tail-order', 'prefix-context', 'raw5', 'target'):
            a, b, c = ids.copy(), output.copy(), labels.copy()
            if mode == 'duplicate':
                a[-1] = a[0]
            elif mode == 'invalid-domain':
                a[-1] = 0
            elif mode == 'wrong-tail-order':
                a[[-1, -2]] = a[[-2, -1]]
            elif mode == 'prefix-context':
                b[0, 5] += 1
            elif mode == 'raw5':
                b[-1, 2] += 1
            else:
                c[-1] = 1-c[-1]
            with self.assertRaises(ValueError):
                validate_extended_tile(x, y, valid, mask, original, 19, a, b, c, prefix, features, targets, 12, 4)

    def test_small_population_below_budget_has_no_extra_points(self):
        x, y, valid, mask, original, _, _, _ = toy()
        prefix = full_order(valid, original, 19, original_count=4)
        features = old_feature_map(x, mask).reshape(-1, 45)[prefix]
        ids, output, labels = extend_tile(x, y, valid, mask, original, 19, prefix, features, y.ravel()[prefix], 128, 4)
        np.testing.assert_array_equal(ids, prefix)
        np.testing.assert_array_equal(output, features)
        self.assertEqual(len(labels), int(valid.sum()))

    def test_nontraining_population_and_original_prefix_mismatch_rejected(self):
        ids = list(range(571))
        local = list(range(256))
        first = np.asarray(local)
        original = np.concatenate(((first//64)*256+first%64, (64+first//64)*256+first%64)).tolist()
        old = {'train_ids': ids, 'train_patches': [dict(id=i, core_row=r, core_col=0, indices=local) for i in ids for r in (0, 64)]}
        columns = {'raw': list(range(5)), 'local': list(range(25)), 'multiscale': list(range(45))}
        p = {'data': {'feature_columns': columns}}
        manifest = {'training_ids': ids, 'tiles': [dict(id=i, original_split='train', full_tile_index=i,
            offset=i*512, count=512, valid_pixels=512, region='east', orig512coords=original) for i in ids],
            'context_windows': list(WINDOWS), 'feature_columns': columns, 'sampling': {'seed_key': '20261128:supervision:{tile_id}'}}
        self.assertEqual(validate_population(p, old, manifest), 571*512)
        mutations = [lambda m: m['tiles'][0].update(original_split='val'),
                     lambda m: m['tiles'][0].update(original_split='test'),
                     lambda m: m['tiles'][0].update(orig512coords=list(reversed(original))),
                     lambda m: m['tiles'][0].update(offset=1),
                     lambda m: m['sampling'].update(seed_key='new-random-order')]
        for mutation in mutations:
            changed = copy.deepcopy(manifest)
            mutation(changed)
            with self.assertRaises(ValueError):
                validate_population(p, old, changed)


if __name__ == '__main__':
    unittest.main(verbosity=2)

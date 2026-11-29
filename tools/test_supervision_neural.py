"""Synthetic-only follow-up correctness gates: no study arrays or fitting runs."""
import copy
import io
import json
import hashlib
import random
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from run_supervision_neural import (ARMS, CORE_GRID, core_arrays, core_schedule,
    sparse_core_indices, epoch_slots, make_batch, selected_logits, step_batch,
    validate_admission, checkpoint, restore_rng, rng_state, make_model,
    learning_rate, active_loss)

torch.set_num_threads(2)


def equal_nested(case, left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        case.assertEqual(left.keys(), right.keys())
        for key in left:
            equal_nested(case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        case.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            equal_nested(case, a, b)
    else:
        case.assertEqual(left, right)


class SupervisionNeuralTests(unittest.TestCase):
    def test_core_coordinates_and_halo(self):
        x = np.arange(5*256*256, dtype=np.float32).reshape(5, 256, 256)
        y = np.arange(256*256).reshape(256, 256)
        valid = np.ones((256, 256), dtype=bool)
        padded = np.pad(x, ((0, 0), (32, 32), (32, 32)), mode='reflect')
        for core, (r, c) in enumerate(CORE_GRID):
            patch, labels, mask = core_arrays(x, y, valid, core)
            np.testing.assert_array_equal(patch, padded[:, r:r+128, c:c+128])
            np.testing.assert_array_equal(patch[:, 32:96, 32:96], x[:, r:r+64, c:c+64])
            np.testing.assert_array_equal(labels, y[r:r+64, c:c+64])
            self.assertTrue(mask.all())
        # Actually execute a shifted core and show it fails the true mapping.
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(core_arrays(x, y, valid, 1)[1], y[:64, :64])

    def test_eight_epoch_coverage_and_fixed_order(self):
        ids = [17, 31, 101]
        fixed = [(2, 15), (0, 7), (1, 9), (0, 11), (2, 2), (1, 3)]
        for seed in (20261129, 20261130, 20261131):
            for tile in ids:
                visited = np.concatenate([core_schedule(tile, seed, epoch) for epoch in range(1, 9)])
                self.assertEqual(sorted(visited.tolist()), list(range(16)))
                np.testing.assert_array_equal(core_schedule(tile, seed, 1), core_schedule(tile, seed, 9))
            for epoch in range(1, 9):
                dense = epoch_slots(ids, fixed, 'dense_cycle', seed, epoch)
                sparse = epoch_slots(ids, fixed, 'sparse_cycle', seed, epoch)
                self.assertEqual(dense, sparse)
                self.assertEqual(len(dense), 6)
                self.assertEqual(epoch_slots(ids, fixed, 'dense_fixed', seed, epoch), fixed)

    def test_sparse_draw_no_duplicates_and_empty_core(self):
        rng = np.random.default_rng(2026)
        for count in (0, 1, 201, 256, 1024, 4096):
            mask = np.zeros(4096, dtype=bool)
            mask[rng.choice(4096, count, replace=False)] = True
            mask = mask.reshape(64, 64)
            draw = sparse_core_indices(mask, 17, 20261129, 1, 0)
            self.assertEqual(len(draw), min(256, count))
            self.assertEqual(len(np.unique(draw)), len(draw))
            self.assertTrue(mask.ravel()[draw].all())
            np.testing.assert_array_equal(draw, sparse_core_indices(mask, 17, 20261129, 1, 0))
        full = np.ones((64, 64), dtype=bool)
        self.assertFalse(np.array_equal(sparse_core_indices(full, 17, 1, 1, 0), sparse_core_indices(full, 17, 1, 2, 0)))

    def test_sampling_does_not_depend_on_label_class(self):
        rng = np.random.default_rng(11)
        data = {'x': rng.random((1, 5, 256, 256), dtype=np.float32),
                'y': np.zeros((1, 256, 256), dtype=np.uint8),
                'valid': rng.random((1, 256, 256)) > .2, 'tile_ids': [17]}
        for arm in ARMS:
            a = make_batch(data, [(0, 1), (0, 4)], arm, 20261129, 3)
            data['y'][:] = 1
            b = make_batch(data, [(0, 1), (0, 4)], arm, 20261129, 3)
            torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
            self.assertTrue(torch.equal(a[2], b[2]))
            data['y'][:] = 0

    def tensors(self):
        torch.manual_seed(27)
        x = torch.rand(2, 5, 128, 128)
        y = torch.randint(0, 2, (2, 64, 64)).float()
        selected = torch.rand(2, 64, 64) > .95
        return x, y, selected

    def test_invalid_labels_never_change_loss_or_gradients(self):
        x, y, selected = self.tensors()
        corrupted = y.clone()
        corrupted[~selected] = float('nan')
        for arch in ('pixel_mlp_wide', 'local_cnn', 'unet_early'):
            for recipe in ({'loss': 'bce'}, {'loss': 'focal', 'gamma': 2}, {'loss': 'weighted_bce', 'negative_weight': 2}):
                with self.subTest(arch=arch, loss=recipe['loss']):
                    a = make_model(arch, 27)
                    b = copy.deepcopy(a)
                    oa = torch.optim.AdamW(a.parameters(), lr=.001)
                    ob = torch.optim.AdamW(b.parameters(), lr=.001)
                    ra = step_batch(a, oa, arch, recipe, (x, y, selected))
                    rb = step_batch(b, ob, arch, recipe, (x, corrupted, selected))
                    self.assertEqual(ra, rb)
                    for pa, pb in zip(a.parameters(), b.parameters()):
                        torch.testing.assert_close(pa.grad, pb.grad, atol=0, rtol=0)
                        torch.testing.assert_close(pa, pb, atol=0, rtol=0)
        # A selected sentinel must be rejected, not silently treated as valid.
        bad = y.clone()
        bad[selected] = 255
        model = make_model('pixel_mlp_wide', 27)
        with self.assertRaisesRegex(ValueError, 'binary domain'):
            step_batch(model, torch.optim.AdamW(model.parameters()), 'pixel_mlp_wide', {'loss': 'bce'}, (x, bad, selected))

    def test_empty_batch_skips_optimizer_including_weight_decay(self):
        x, y, selected = self.tensors()
        model = make_model('local_cnn', 37)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.5)
        step_batch(model, optimizer, 'local_cnn', {'loss': 'bce'}, (x, y, selected))
        before, state = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
        class NoForward(torch.nn.Module):
            def forward(self, x):
                raise AssertionError('empty batch must not invoke model')
        result = step_batch(NoForward(), optimizer, 'local_cnn', {'loss': 'bce'}, (x, torch.full_like(y, float('nan')), torch.zeros_like(selected)))
        self.assertEqual(result, {'stepped': False, 'points': 0, 'active_loss': None, 'bce': None})
        equal_nested(self, model.state_dict(), before)
        equal_nested(self, optimizer.state_dict(), state)

    def test_rf1_selected_dense_logits_loss_gradients(self):
        x, y, selected = self.tensors()
        dense = make_model('pixel_mlp_wide', 31)
        sparse = copy.deepcopy(dense)
        dl = dense(x)[:, 0, 32:96, 32:96][selected]
        sl = selected_logits(sparse, 'pixel_mlp_wide', x, selected)
        torch.testing.assert_close(dl, sl, atol=1e-6, rtol=0)
        a, b = F.binary_cross_entropy_with_logits(dl, y[selected]), F.binary_cross_entropy_with_logits(sl, y[selected])
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
        a.backward()
        b.backward()
        for pa, pb in zip(dense.parameters(), sparse.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad, atol=1e-6, rtol=0)

    def test_checkpoint_rng_and_next_step_exact(self):
        x, y, selected = self.tensors()
        model = make_model('pixel_mlp_wide', 47)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        recipe = {'loss': 'bce', 'peak_lr': .003, 'schedule': 'warmup_cosine'}
        cfg = {'architecture': 'pixel_mlp_wide', 'recipe': recipe}
        step_batch(model, optimizer, cfg['architecture'], recipe, (x, y, selected))
        with tempfile.TemporaryDirectory(prefix='supervision-rng-') as directory:
            path = Path(directory) / 'checkpoint.pt'
            checkpoint(path, model, optimizer, 8, cfg, 'dense_cycle', 47, {'test': True}, ['0'])
            saved = torch.load(path, weights_only=True)
        clone = make_model(cfg['architecture'], 48)
        clone.load_state_dict(saved['model'])
        other = torch.optim.AdamW(clone.parameters(), lr=.003)
        other.load_state_dict(saved['optimizer'])
        draws = []
        for net, opt in ((model, optimizer), (clone, other)):
            restore_rng(saved['rng'])
            draws.append((random.random(), np.random.random(), torch.rand(3)))
            step_batch(net, opt, cfg['architecture'], recipe, (x, y, selected))
        self.assertEqual(draws[0][:2], draws[1][:2])
        torch.testing.assert_close(draws[0][2], draws[1][2], atol=0, rtol=0)
        equal_nested(self, model.state_dict(), clone.state_dict())
        equal_nested(self, optimizer.state_dict(), other.state_dict())
        self.assertEqual(saved['scheduler']['completed_cycle_epoch'], 8)
        self.assertEqual(saved['arm'], 'dense_cycle')
        settings = {'epochs': 64, 'warmup_epochs': 2, 'min_lr': 1e-5}
        self.assertEqual(learning_rate(recipe, 1, settings), .0015)
        self.assertEqual(learning_rate(recipe, 2, settings), .003)
        self.assertEqual(learning_rate(recipe, 64, settings), 1e-5)

    def admission_fixture(self, root):
        binding = {k: k for k in ('parent_protocol_sha256', 'followup_protocol_sha256', 'parent_manifest_sha256', 'followup_manifest_sha256')}
        cfg = {'id': 'nn-pixel_mlp_wide-test', 'architecture': 'pixel_mlp_wide', 'seeds': [1, 2, 3]}
        p = {'neural': {'configurations': [cfg]}}
        selection = {'status': 'complete', 'scope': 'inner-selection-only', 'outer_metrics_emitted': False,
                     'protocol_sha256': binding['parent_protocol_sha256'], 'manifest_sha256': binding['parent_manifest_sha256'],
                     'branches': {'0': {'branch': 0, 'ranking': [{'model_id': cfg['id']+'@64'}]}}}
        source = root / 'selection.json'
        source.write_text(json.dumps(selection))
        admission = {'status': 'admitted', 'outer_scores_read': False, **binding,
                     'selection_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'selection_path': 'selection.json',
                     'configurations': [{'parent_config_id': cfg['id'], 'arms': list(ARMS), 'seeds': [1, 2, 3], 'originating_branches': ['0']}]}
        return p, binding, cfg, admission, selection, source

    def test_admission_rejects_missing_branch_seed_arm_or_binding(self):
        with tempfile.TemporaryDirectory(prefix='supervision-admission-') as directory:
            root = Path(directory)
            p, binding, cfg, admission, _, _ = self.admission_fixture(root)
            self.assertEqual(validate_admission(admission, p, binding, cfg['id'], 'dense_fixed', 1, root), (cfg, ['0']))
            mutations = [lambda a: a.update(status='proposed'), lambda a: a.update(outer_scores_read=True),
                         lambda a: a.update(parent_manifest_sha256='wrong'),
                         lambda a: a['configurations'][0].update(originating_branches=[]),
                         lambda a: a['configurations'][0].update(originating_branches=['1']),
                         lambda a: a['configurations'][0].update(originating_branches=['4']),
                         lambda a: a['configurations'][0].update(seeds=[1, 2]),
                         lambda a: a['configurations'][0].update(seeds=[1, 2, 4]),
                         lambda a: a['configurations'][0].update(architecture='local_cnn'),
                         lambda a: a['configurations'][0].update(arms=['dense_fixed'])]
            for mutation in mutations:
                changed = copy.deepcopy(admission)
                mutation(changed)
                with self.assertRaises(ValueError):
                    validate_admission(changed, p, binding, cfg['id'], 'dense_fixed', 1, root)
            for config, seed in [('not-admitted', 1), (cfg['id'], 9), ('tree-test', 1)]:
                with self.assertRaises(ValueError):
                    validate_admission(admission, p, binding, config, 'dense_fixed', seed, root)
            mismatched = copy.deepcopy(p)
            mismatched['neural']['configurations'][0]['architecture'] = 'unet_early'
            with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
                validate_admission(admission, mismatched, binding, cfg['id'], 'dense_fixed', 1, root)

    def test_selection_source_gates(self):
        with tempfile.TemporaryDirectory(prefix='supervision-selection-') as directory:
            root = Path(directory) / 'workspace'
            root.mkdir()
            p, binding, cfg, admission, selection, source = self.admission_fixture(root)
            changed = copy.deepcopy(admission)
            changed['selection_sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                validate_admission(changed, p, binding, cfg['id'], 'dense_fixed', 1, root)
            outside = Path(directory) / 'outside.json'
            outside.write_text(source.read_text())
            (root / 'escape.json').symlink_to(outside)
            for path in ('../outside.json', str(outside), 'escape.json', 'missing.json', ''):
                changed = {**admission, 'selection_path': path}
                with self.assertRaises(ValueError):
                    validate_admission(changed, p, binding, cfg['id'], 'dense_fixed', 1, root)
            mutations = [lambda s: s.update(status='running'), lambda s: s.update(scope='outer-evaluation'),
                         lambda s: s.update(outer_metrics_emitted=True), lambda s: s.pop('outer_metrics_emitted'),
                         lambda s: s.update(protocol_sha256='wrong'), lambda s: s.update(manifest_sha256='wrong'),
                         lambda s: s.update(branches={}),
                         lambda s: s['branches']['0'].update(branch=1),
                         lambda s: s['branches']['0'].update(ranking=[{'model_id': 'tree-other@100'}])]
            for mutation in mutations:
                bad = copy.deepcopy(selection)
                mutation(bad)
                source.write_text(json.dumps(bad))
                changed = {**admission, 'selection_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
                with self.assertRaises(ValueError):
                    validate_admission(changed, p, binding, cfg['id'], 'dense_fixed', 1, root)


if __name__ == '__main__':
    unittest.main(verbosity=2)

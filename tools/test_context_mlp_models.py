"""Pure synthetic context-MLP controls: initialization/data/order, never fit."""
import copy
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from structure_models import make_model
from search_neural_models import active_loss, learning_rate
from context_mlp_models import make_context_mlp, packed_batch, epoch_batches, validate_train_arrays, validate_inheritance, ARMS


def arrays():
    rng = np.random.default_rng(9)
    x = rng.random((4, 5, 128, 128), dtype=np.float32)
    y = rng.integers(0, 2, (4, 256)).astype(np.float32)
    indices = np.stack([np.sort(rng.choice(4096, 256, replace=False)) for _ in range(4)]).astype(np.int64)
    raw = np.take_along_axis(x[:, :, 32:96, 32:96].reshape(4, 5, 4096), np.repeat(indices[:, None], 5, axis=1), axis=2).transpose(0, 2, 1)
    features = rng.random((4, 256, 45), dtype=np.float32)
    features[:, :, :5] = raw
    patches = [dict(id=i//2, region='east' if i < 2 else 'west', core_row=64*(i%2), core_col=0, indices=indices[i].tolist()) for i in range(4)]
    return x, y, indices, features.reshape(-1, 45), np.repeat(np.array([0, 0, 1, 1], dtype=np.int8), 256), patches


def inheritance_fixture():
    parent = 'nn-pixel_mlp_wide-fast'
    branches = ['0', '1', '2', 'final']
    recipe, seeds = {'id': 'fast', 'loss': 'bce', 'peak_lr': .003}, [1, 2, 3]
    cfg = dict(id=parent, architecture='pixel_mlp_wide', recipe=recipe, seeds=seeds, checkpoints=[8, 32, 64])
    protocol = {'neural': {'configurations': [cfg, dict(cfg, id='nn-local_cnn-fast', architecture='local_cnn')]}}
    candidate = parent+'@32/regional'
    selection = {'branches': {b: {'ranking': [dict(candidate_id=candidate, model_id=parent+'@32', policy='regional', feasible=True)]} for b in branches}}
    draft = {'evidence': {'base_inner_selection': {'sha256': 'source-sha'}},
        'branch_recipe_inheritance': {b: dict(parent_config_id=parent, source_candidate_id=candidate, recipe=recipe, selection_sha256='source-sha') for b in branches},
        'training': dict(recipe=recipe, seeds=seeds, checkpoints=[8, 32, 64]),
        'base_reference': dict(parent_config_id=parent, arm='raw5-pooled', refit=False, seeds=seeds, checkpoints=[8, 32, 64],
            frozen_base_scores={f'{parent}@{epoch}': dict(config_id=parent, checkpoint=epoch, family='neural_ensemble', components=[{'seed': seed} for seed in seeds]) for epoch in (8, 32, 64)}),
        'new_arms': [dict(id=name, channels=channels, domain=domain, parent_config_id=parent, originating_branches=list(branches)) for name, (channels, domain) in ARMS.items()]}
    return draft, selection, protocol


class ContextMLPTests(unittest.TestCase):
    def test_own_parent_inheritance_positive(self):
        draft, selection, protocol = inheritance_fixture()
        self.assertEqual(validate_inheritance(draft, selection, protocol), {b: 'nn-pixel_mlp_wide-fast' for b in ('0', '1', '2', 'final')})

    def test_same_recipe_wrong_parent_rejected(self):
        draft, selection, protocol = inheritance_fixture()
        self.assertEqual(protocol['neural']['configurations'][0]['recipe'], protocol['neural']['configurations'][1]['recipe'])
        draft['branch_recipe_inheritance']['0']['parent_config_id'] = 'nn-local_cnn-fast'
        with self.assertRaisesRegex(ValueError, 'different parent configuration'):
            validate_inheritance(draft, selection, protocol)

    def test_missing_or_extra_branch_rejected(self):
        for container, branch, add in [('draft', 'final', False), ('selection', '0', False), ('draft', '3', True)]:
            draft, selection, protocol = inheritance_fixture()
            target = draft['branch_recipe_inheritance'] if container == 'draft' else selection['branches']
            if add:
                target[branch] = copy.deepcopy(target['0'])
            else:
                target.pop(branch)
            with self.assertRaisesRegex(ValueError, 'four-branch population'):
                validate_inheritance(draft, selection, protocol)

    def test_reference_arm_architecture_and_reference_scores_must_match_parent(self):
        for mode in ('reference', 'arm', 'architecture', 'scores', 'source-sha'):
            draft, selection, protocol = inheritance_fixture()
            if mode == 'reference':
                draft['base_reference']['parent_config_id'] = 'nn-local_cnn-fast'
            elif mode == 'arm':
                draft['new_arms'][0]['parent_config_id'] = 'nn-local_cnn-fast'
            elif mode == 'architecture':
                protocol['neural']['configurations'][0]['architecture'] = 'local_cnn'
            elif mode == 'scores':
                next(iter(draft['base_reference']['frozen_base_scores'].values()))['config_id'] = 'nn-local_cnn-fast'
            else:
                draft['branch_recipe_inheritance']['1']['selection_sha256'] = 'another-source'
            with self.assertRaises(ValueError):
                validate_inheritance(draft, selection, protocol)

    def test_expansion_preserves_all_base_weights_biases_rng_and_zero_extra_inputs(self):
        for seed in (20261129, 20261130, 20261131):
            base = make_model('pixel_mlp_wide', seed)
            rng = torch.get_rng_state().clone()
            wide = make_context_mlp(seed, 45)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(torch.equal(wide[0].weight[:, :5], base[0].weight))
            self.assertTrue(torch.equal(wide[0].bias, base[0].bias))
            self.assertEqual(torch.count_nonzero(wide[0].weight[:, 5:]).item(), 0)
            for key, value in base.state_dict().items():
                if key != '0.weight':
                    self.assertTrue(torch.equal(value, wide.state_dict()[key]))
            self.assertEqual(sum(p.numel() for p in base.parameters()), 32385)
            self.assertEqual(sum(p.numel() for p in wide.parameters()), 39425)
            points = torch.linspace(0, 1, 2*45*256).reshape(2, 45, 1, 256).contiguous()
            with torch.inference_mode():
                a = base(points[:, :5].contiguous())
                b = wide(points)
            # Same mathematical initial function; different Conv2d input widths
            # may choose different floating-point kernels, so do not assert bits.
            torch.testing.assert_close(a, b, rtol=1e-6, atol=2e-7)

    def test_raw_reference_and_both_experts_start_identically(self):
        for channels in (5, 45):
            east, west = make_context_mlp(20261129, channels), make_context_mlp(20261129, channels)
            self.assertTrue(all(torch.equal(v, west.state_dict()[k]) for k, v in east.state_dict().items()))
        raw, base = make_context_mlp(20261129, 5), make_model('pixel_mlp_wide', 20261129)
        self.assertTrue(all(torch.equal(v, base.state_dict()[k]) for k, v in raw.state_dict().items()))
        with self.assertRaises(ValueError):
            make_context_mlp(20261129, 25)

    def test_packed_raw5_data_and_labels_bitwise_equal_and_contiguous(self):
        data = arrays()
        features, _, hashes = validate_train_arrays(*data)
        self.assertEqual(hashes['raw5_packed'], hashes['raw5_original_gather'])
        points, targets = packed_batch(features, data[1], np.array([3, 1]), 45)
        self.assertEqual(points.shape, (2, 45, 1, 256))
        self.assertTrue(points.is_contiguous())
        np.testing.assert_array_equal(points.numpy()[:, :, 0].transpose(0, 2, 1), features[[3, 1]])
        np.testing.assert_array_equal(targets.numpy(), data[1][[3, 1]])

    def test_global_permutation_then_filter_has_explicit_update_count_difference(self):
        regions = np.array([0]*17+[1]*17, dtype=np.int8)
        for seed in (20261129, 20261130, 20261131):
            for epoch in (1, 8, 32, 64):
                reference = torch.randperm(34, generator=torch.Generator().manual_seed(seed+epoch)).numpy()
                pooled = epoch_batches(regions, seed, epoch)
                self.assertEqual(len(pooled), 3)
                np.testing.assert_array_equal(np.concatenate(pooled), reference)
                counts = []
                for domain, code in (('east', 0), ('west', 1)):
                    batches = epoch_batches(regions, seed, epoch, domain)
                    counts.append(len(batches))
                    self.assertEqual([len(b) for b in batches], [16, 1])
                    np.testing.assert_array_equal(np.concatenate(batches), reference[regions[reference] == code])
                self.assertEqual(sum(counts), 4)  # Same epochs does not equal steps.

    def test_misalignment_label_domain_duplicates_and_nontrain_rejected(self):
        mutations = [lambda d: d[3].__setitem__((0, 0), d[3][0, 0]+.1),
            lambda d: d[1].__setitem__((0, 0), 255), lambda d: d[4].__setitem__(0, 1),
            lambda d: d[2].__setitem__((0, 1), d[2][0, 0]), lambda d: d[5][0].update(original_split='val')]
        for mutate in mutations:
            data = list(arrays())
            mutate(data)
            with self.assertRaises(ValueError):
                validate_train_arrays(*data)
        x, y, idx, features, regions, patches = arrays()
        with self.assertRaises(ValueError):
            packed_batch(features.reshape(4, 256, 45), y, np.array([0, 0]), 5)

    def test_original_fast_loss_and_lr_are_reused_without_update(self):
        recipe = dict(id='fast', loss='bce', peak_lr=.003, schedule='warmup_cosine', negative_weight=1)
        settings = dict(epochs=64, warmup_epochs=2, min_lr=1e-5)
        logits, labels = torch.zeros(2, 256), torch.ones(2, 256)
        self.assertTrue(torch.equal(active_loss(logits, labels, recipe), F.binary_cross_entropy_with_logits(logits, labels)))
        self.assertEqual([learning_rate(recipe, epoch, settings) for epoch in (1, 2, 3, 64)], [.0015, .003, .003, 1e-5])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

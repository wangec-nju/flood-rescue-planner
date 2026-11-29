"""Small synthetic regression checks for the frozen structure experiment.

Uses two Torch threads, no study imagery, no training artifacts, and no source edits.
Floating point equivalence concerns logits, loss and gradients, not bitwise Adam states.
"""
import unittest
import numpy as np
import torch
from torch import nn
from structure_models import make_model
from run_structure_experiment import counts_grid, predict_tile
from verify_structure_experiment import independent_counts

torch.set_num_threads(2)

class StructureModelTests(unittest.TestCase):
    def test_paired_unet_backends_identical(self):
        for seed in (20261128, 20261129):
            with self.subTest(seed=seed):
                early = make_model('unet_early', seed)
                split = make_model('unet_splitstem', seed)
                for name in ('down1', 'down2', 'up1', 'up0', 'head'):
                    left = getattr(early, name).state_dict()
                    right = getattr(split, name).state_dict()
                    self.assertEqual(set(left), set(right))
                    for key in left:
                        self.assertTrue(torch.equal(left[key], right[key]), name+'.'+key)

    def test_dense_sparse_mlp_logits_loss_gradients(self):
        rng = np.random.default_rng(1907)
        x = torch.from_numpy(rng.random((2, 5, 128, 128), dtype=np.float32))
        indices = torch.from_numpy(np.stack([rng.choice(4096, 256, replace=False) for _ in range(2)]))
        targets = torch.from_numpy(rng.integers(0, 2, (2, 256)).astype('float32'))
        points = x[:, :, 32:96, 32:96].flatten(2).gather(2, indices[:, None, :].expand(-1, 5, -1))
        for name in ('pixel_mlp_small', 'pixel_mlp_wide'):
            for seed in (20261128, 20261129):
                with self.subTest(model=name, seed=seed):
                    dense, sparse = make_model(name, seed), make_model(name, seed)
                    left = dense(x)[:, 0, 32:96, 32:96].flatten(1).gather(1, indices)
                    right = sparse(points.unsqueeze(2))[:, 0, 0, :]
                    torch.testing.assert_close(left, right, atol=1e-6, rtol=0)
                    lhs = nn.functional.binary_cross_entropy_with_logits(left, targets)
                    rhs = nn.functional.binary_cross_entropy_with_logits(right, targets)
                    torch.testing.assert_close(lhs, rhs, atol=1e-6, rtol=0)
                    lhs.backward(); rhs.backward()
                    for p, q in zip(dense.parameters(), sparse.parameters()):
                        self.assertIsNotNone(p.grad)
                        self.assertIsNotNone(q.grad)
                        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=0)

    def test_halo_stitch_matches_whole_tile_pointwise(self):
        rng = np.random.default_rng(1908)
        x = rng.random((5, 256, 256), dtype=np.float32)
        model = make_model('pixel_mlp_small', 20261128).eval()
        class SmallBatches(nn.Module):
            def forward(self, patches):
                return torch.cat([model(part) for part in patches.split(2)], dim=0)
        # Exercise the actual frozen runner's padding/core locations/stitch logic,
        # but cap its model-forward batch at two to avoid competing with real fits.
        tiled = predict_tile(SmallBatches(), 'pixel_mlp_small', x, 2)
        with torch.inference_mode():
            full = model(torch.from_numpy(x[None]))[0, 0].sigmoid().numpy()
        np.testing.assert_allclose(tiled, full, atol=1e-6, rtol=0)

    def test_tree_and_neural_gather_identical_supervision(self):
        # Distinct coordinates and channels expose transpose/flatten/index errors.
        x = np.arange(2*5*128*128, dtype=np.float32).reshape(2, 5, 128, 128)
        rng = np.random.default_rng(1909)
        indices = np.stack([rng.choice(4096, 256, replace=False) for _ in range(2)])
        tree = np.take_along_axis(x[:, :, 32:96, 32:96].reshape(2, 5, 4096), indices[:, None, :], axis=2).transpose(0, 2, 1).reshape(-1, 5)
        neural = torch.from_numpy(x)[:, :, 32:96, 32:96].flatten(2).gather(2, torch.from_numpy(indices)[:, None, :].expand(-1, 5, -1))
        np.testing.assert_array_equal(tree, neural.transpose(1, 2).reshape(-1, 5).numpy())
        for batch in range(2):
            for j, index in enumerate(indices[batch]):
                np.testing.assert_array_equal(tree[batch*256+j], x[batch, :, 32+index//64, 32+index%64])
        labels = np.arange(512).reshape(2, 256)
        np.testing.assert_array_equal(labels.reshape(-1), torch.from_numpy(labels).reshape(-1).numpy())

    def test_float32_threshold_boundary_promoted_consistently(self):
        rounded = np.float32(.65)  # Stored value is just BELOW mathematical 0.65.
        above = np.nextafter(rounded, np.float32(np.inf))
        score = np.array([[rounded, above, .5, .8]], dtype=np.float32)
        y = np.array([[1, 1, 0, 0]])
        valid = np.ones_like(y, dtype=bool)
        area = np.array([[1., 2., 3., 4.]])
        runner32 = counts_grid(score, y, valid, area)
        runner64 = counts_grid(score.astype(np.float64), y, valid, area)
        independent = independent_counts(score, y, valid, area)
        np.testing.assert_array_equal(runner32, runner64)
        np.testing.assert_array_equal(runner32, independent)
        np.testing.assert_array_equal(runner32[0, 12], [1, 1, 1, 1])
        np.testing.assert_array_equal(runner32[1, 12], [2, 4, 1, 3])
        exact = counts_grid(np.array([[.65]], dtype=np.float64), np.array([[1]]), np.array([[True]]), np.array([[1.]]))
        self.assertEqual(exact[0, 12, 0], 1)
        self.assertLess(float(rounded), .65)

if __name__ == '__main__':
    unittest.main(verbosity=2)

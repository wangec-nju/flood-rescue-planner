"""Grid mapping and raster sampling used by the exposure join."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('expo', ROOT / 'tools/q45_exposure.py')
expo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(expo)


class GridMapping(unittest.TestCase):
    def test_cell_of_is_floor_not_round(self):
        r, c, ok = expo.cell_of([expo.GRID_X0 + 0.1, expo.GRID_X0 + 999.9],
                                [expo.GRID_Y0 + 0.1, expo.GRID_Y0 + 999.9])
        self.assertTrue(ok.all())
        self.assertEqual(list(c), [0, 0])
        self.assertEqual(list(r), [0, 0])

    def test_points_outside_the_grid_are_flagged(self):
        _, _, ok = expo.cell_of([expo.GRID_X0 - 1], [expo.GRID_Y0 - 1])
        self.assertFalse(bool(ok[0]))

    def test_sampling_respects_the_transform_and_bounds(self):
        from affine import Affine
        arr = np.zeros((4, 4), dtype=bool)
        arr[1, 1] = True
        raster = dict(arr=arr, transform=Affine(10, 0, 0, 0, -10, 40), shape=arr.shape)
        # pixel (1,1) covers x in [10,20), y in (20,30]
        self.assertTrue(bool(expo.sample(raster, [15.0], [25.0])[0]))
        self.assertFalse(bool(expo.sample(raster, [35.0], [25.0])[0]))
        self.assertFalse(bool(expo.sample(raster, [-5.0], [25.0])[0]))


if __name__ == '__main__':
    unittest.main()

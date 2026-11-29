"""Counterexamples for categorical cover reprojection and metadata validation."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
from affine import Affine

spec = importlib.util.spec_from_file_location('cover', Path(__file__).resolve().parents[1] / 'tools/fetch_attachment1_worldcover.py')
cover = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cover)


class WorldCoverTests(unittest.TestCase):
    def test_wrong_crs_and_illegal_interpolated_class_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'EPSG:4326'):
            cover.validate(np.array([[40]], np.uint8), 'EPSG:3857')
        with self.assertRaisesRegex(ValueError, 'Illegal WorldCover'):
            cover.validate(np.array([[45]], np.uint8), 'EPSG:4326')

    def test_nearest_preserves_classes_missing_and_outside_coverage(self):
        source = np.array([[0, 40], [80, 50]], np.uint8)
        src = Affine(0.01, 0, 113, 0, -0.01, 29)
        target = src @ Affine.scale(0.5, 0.5)
        got = cover.warp(source, src, 'EPSG:4326', (4, 4), target, 'EPSG:4326')
        np.testing.assert_array_equal(got, np.repeat(np.repeat(source, 2, 0), 2, 1))
        outside = cover.warp(source, src, 'EPSG:4326', (2, 2), src @ Affine.translation(5, 0), 'EPSG:4326')
        self.assertTrue(np.all(outside == 0))
        self.assertNotIn(60, got)


if __name__ == '__main__':
    unittest.main()

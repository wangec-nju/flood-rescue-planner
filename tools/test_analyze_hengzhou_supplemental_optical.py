import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from analyze_hengzhou_supplemental_optical import classify_indices, transition, counts, verify_index


class SupplementalOpticalTests(unittest.TestCase):
    def test_cloud_is_unknown_never_dry(self):
        values = np.array([[[.7, -.2, .5, np.nan, -9999, 1.2]], [[.8, -.1, .5, .2, -9999, .3]]])
        mask = np.ones(values.shape, bool)
        valid, water = classify_indices(values, mask, np.array([[True, True, False, True, True, True]]))
        np.testing.assert_array_equal(valid, [[True, True, False, False, False, False]])
        np.testing.assert_array_equal(water, [[True, False, False, False, False, False]])
        result = transition(np.ones((1, 6), bool), water, np.ones((1, 6), bool), valid)
        np.testing.assert_array_equal(result, [[1, 3, 255, 255, 255, 255]])

    def test_complete_transition_and_net_on_common_domain(self):
        before = np.array([[0, 0, 1, 1, 1]], bool)
        after = np.array([[0, 1, 0, 1, 0]], bool)
        valid = np.array([[1, 1, 1, 1, 0]], bool)
        result = transition(before, after, valid, np.ones_like(valid))
        np.testing.assert_array_equal(result, [[0, 2, 3, 1, 255]])
        self.assertEqual(counts(result)['net'], 0)
        self.assertEqual(counts(result)['common_valid'], 4)
        with self.assertRaises(ValueError):
            counts(np.array([4], np.uint8))

    def test_mask_and_zero_threshold(self):
        values = np.array([[[0, .1, .3]], [[.2, .2, .4]]])
        masks = np.ones_like(values, bool); masks[0, 0, 2] = False
        valid, water = classify_indices(values, masks, np.ones((1, 3), bool))
        np.testing.assert_array_equal(valid, [[True, True, False]])
        np.testing.assert_array_equal(water, [[False, True, False]])

    def test_band_swap_or_wrong_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'indices.tif'
            grid = dict(W=4, H=3, crs='EPSG:32649', x0=0, y1=40)
            with rasterio.open(path, 'w', driver='GTiff', width=2, height=2, count=2, dtype='float32',
                               crs=grid['crs'], transform=from_origin(0, 40, 20, 20), nodata=-9999) as ds:
                ds.set_band_description(1, 'MNDWI'); ds.set_band_description(2, 'NDWI')
                ds.update_tags(DAY='2026-07-03', CLEAR_SCL='4,5,6', SCENES='scene', SOURCE='test')
            with rasterio.open(path) as ds:
                with self.assertRaisesRegex(ValueError, 'ordering'):
                    verify_index(ds, '2026-07-03', grid)

    def test_odd_height_nearest_expansion_conserves_clipped_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'grid.tif'
            with rasterio.open(path, 'w', driver='GTiff', width=2, height=2, count=1, dtype='uint8',
                               crs='EPSG:32649', transform=from_origin(0, 40, 20, 20), nodata=255) as ds:
                ds.write(np.array([[0, 255], [2, 3]], np.uint8), 1)
            with rasterio.open(path) as ds, WarpedVRT(ds, crs=ds.crs, transform=from_origin(0, 40, 10, 10),
                                                    width=4, height=3, resampling=Resampling.nearest) as vrt:
                codes = vrt.read(1)
            np.testing.assert_array_equal(codes, [[0, 0, 255, 255], [0, 0, 255, 255], [2, 2, 3, 3]])
            self.assertEqual(np.count_nonzero(codes == 2)*100, 20*10)
            self.assertEqual(codes.size*100, 40*30)


if __name__ == '__main__':
    unittest.main()

"""Hand-calculated candidate-hit tests; no real candidate imagery is used."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analyze_hengzhou_road_samples import (analyze_raster, edge_rows, load_geotiff,
                                         main, sample_scenario, sha256)


class RoadSampleTests(unittest.TestCase):
    def setUp(self):
        self.raster = np.array([[1, 255, 0], [2, 3, 0], [255, 1, 0]], dtype=np.uint8)
        self.offsets = np.array([0, 0, 2, 4, 5, 6, 8, 9])
        self.rows = np.array([0, 0, 0, 1, 2, 1, 1, 2, -1])
        self.cols = np.array([0, 1, 2, 2, 0, 1, 0, 1, 0])

    def test_hand_calculated_coverage_and_post_hits(self):
        s, d = sample_scenario(self.raster, self.offsets, self.rows, self.cols, (1, 2))
        expected = {'total_edges': 7, 'edges_without_samples': 1,
                    'edges_no_observations_nonempty': 2, 'edges_partial_coverage': 1,
                    'edges_complete_coverage': 3, 'edges_with_candidate_hit': 2,
                    'edges_fully_observed_without_hit': 2, 'edges_without_hit_with_missing_coverage': 2,
                    'sample_records': 9, 'observed_sample_records': 6, 'missing_sample_records': 3,
                    'out_of_bounds_sample_records': 1, 'candidate_hit_sample_records': 3}
        self.assertEqual(s, expected)
        per = list(edge_rows(d, 'post', 0, 0))
        self.assertIsNone(per[0]['candidate_sample_count'])
        self.assertIsNone(per[0]['candidate_hit_decision'])
        self.assertTrue(per[1]['candidate_hit_decision'])
        self.assertEqual(per[2]['candidate_sample_count'], 0)
        self.assertFalse(per[2]['candidate_hit_decision'])
        self.assertIsNone(per[3]['candidate_sample_count'])
        self.assertIsNone(per[6]['candidate_hit_decision'])

    def test_new_dark_excludes_persistent_and_retreat(self):
        s, _ = sample_scenario(self.raster, self.offsets, self.rows, self.cols, (2,))
        self.assertEqual(s['edges_with_candidate_hit'], 1)
        self.assertEqual(s['candidate_hit_sample_records'], 1)
        self.assertEqual(s['edges_without_hit_with_missing_coverage'], 3)

    def test_partial_observed_zero_is_unknown_not_negative(self):
        raster = np.array([[0, 255]], dtype=np.uint8)
        _, d = sample_scenario(raster, np.array([0, 2]), np.array([0, 0]), np.array([0, 1]), (1,))
        row = next(edge_rows(d, 'water', 0, 0))
        self.assertEqual(row['candidate_sample_count'], 0)
        self.assertEqual(row['observed_candidate_fraction'], 0)
        self.assertIsNone(row['candidate_hit_decision'])
        self.assertEqual(row['status'], 'unknown_without_hit')

    def test_nine_shifts_do_not_clip_boundary(self):
        raster = np.array([[1, 0], [255, 0]], dtype=np.uint8)
        m = analyze_raster(raster, np.array([0, 1]), np.array([0]), np.array([0]), 's2')['water_candidate']
        self.assertEqual(len(m['scenarios']), 9)
        self.assertEqual(sum(s['counts']['edges_with_candidate_hit'] for s in m['scenarios']), 1)
        self.assertEqual(sum(s['counts']['out_of_bounds_sample_records'] for s in m['scenarios']), 5)
        self.assertEqual(sum(s['counts']['edges_fully_observed_without_hit'] for s in m['scenarios']), 2)
        self.assertEqual(m['nine_shift_count_ranges']['edges_with_candidate_hit'], {'min': 0, 'max': 1})
        self.assertEqual(m['baseline_counts']['edges_with_candidate_hit'], 1)

    def test_duplicate_records_preserved(self):
        s, _ = sample_scenario(np.array([[1]], dtype=np.uint8), np.array([0, 2]),
                               np.array([0, 0]), np.array([0, 0]), (1,))
        self.assertEqual(s['candidate_hit_sample_records'], 2)
        self.assertEqual(s['edges_with_candidate_hit'], 1)

    def test_masked_candidate_is_missing(self):
        s, _ = sample_scenario(np.array([[1]], dtype=np.uint8), np.array([0, 1]),
                               np.array([0]), np.array([0]), (1,), valid_mask=np.array([[False]]))
        self.assertEqual(s['edges_with_candidate_hit'], 0)
        self.assertEqual(s['edges_without_hit_with_missing_coverage'], 1)
        self.assertEqual(s['edges_fully_observed_without_hit'], 0)

    def test_bad_offsets_and_codes_rejected(self):
        with self.assertRaises(ValueError):
            sample_scenario(self.raster, np.array([0, 10]), self.rows, self.cols, (1,))
        with self.assertRaises(ValueError):
            sample_scenario(self.raster, np.array([0, 3, 2, 9]), self.rows, self.cols, (1,))
        with self.assertRaises(ValueError):
            analyze_raster(np.array([[2]], dtype=np.uint8), np.array([0, 1]), np.array([0]), np.array([0]), 's2')
        with self.assertRaises(ValueError):
            sample_scenario(self.raster, self.offsets, self.rows, self.cols, (255,))

    def test_empty_samples_do_not_become_complete_coverage(self):
        s, _ = sample_scenario(np.array([[0]], dtype=np.uint8), np.array([0, 0, 0]),
                               np.array([], dtype=np.int64), np.array([], dtype=np.int64), (1,))
        self.assertEqual(s['edges_without_samples'], 2)
        self.assertEqual(s['edges_complete_coverage'], 0)
        self.assertEqual(s['edges_fully_observed_without_hit'], 0)

    def test_small_geotiff_cli_hashes_csv_and_geometry(self):
        import rasterio
        from rasterio.transform import from_origin
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grid = {'crs': 'EPSG:32649', 'x0': 272290, 'x1': 272310, 'y0': 2560750,
                    'y1': 2560770, 'W': 2, 'H': 2}
            gp, rp, tp = root / 'grid.json', root / 'roads.npz', root / 'candidate.tif'
            gp.write_text(json.dumps(grid))
            np.savez(rp, sample_offsets=np.array([0, 0, 1, 2]), sample_rows=np.array([0, 1]),
                     sample_cols=np.array([0, 0]), edges_uv=np.array([[0, 1], [1, 2], [2, 3]]))
            with rasterio.open(tp, 'w', driver='GTiff', width=2, height=2, count=1, dtype='uint8',
                               crs=grid['crs'], transform=from_origin(grid['x0'], grid['y1'], 10, 10), nodata=255) as dst:
                dst.write(np.array([[1, 0], [255, 0]], dtype=np.uint8), 1)
            args = ['program', '--roads', str(rp), '--grid', str(gp), '--s2', str(tp),
                    '--output', str(root / 'out'), '--edge-csv']
            with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
                main()
            result = json.loads((root / 'out' / 'road_sample_candidates.json').read_text())
            self.assertEqual(result['roads']['sha256'], sha256(rp))
            self.assertEqual(result['rasters'][0]['sha256'], sha256(tp))
            self.assertEqual(result['rasters'][0]['metrics']['water_candidate']['baseline_counts']['edges_without_samples'], 1)
            with (root / 'out' / '00_s2_edges.csv').open() as f:
                records = [r for r in csv.DictReader(f) if r['dr'] == '0' and r['dc'] == '0']
            self.assertEqual(records[0]['candidate_sample_count'], '')
            self.assertEqual(records[1]['candidate_sample_count'], '1')
            self.assertEqual(records[2]['candidate_hit_decision'], '')
            bad = dict(grid, x0=grid['x0'] + 1, x1=grid['x1'] + 1)
            with self.assertRaisesRegex(ValueError, 'affine'):
                load_geotiff(tp, bad)


if __name__ == '__main__':
    unittest.main()

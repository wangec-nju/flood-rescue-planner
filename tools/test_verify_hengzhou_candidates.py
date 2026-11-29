"""Synthetic verifier tests. Never import or invoke the production candidate code."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from verify_hengzhou_candidates import (COMMIT, DB_LIMITS, OPT_DATES, STORED_LIMITS,
                                       histogram_and_anchors, main, recompute_sar, recompute_optical,
                                       sha256, verify, windows_for)


def write_tif(path, data, grid, nodata=0):
    if data.ndim == 2:
        data = data[None]
    with rasterio.open(path, 'w', driver='GTiff', width=grid['W'], height=grid['H'],
                       count=len(data), dtype='uint8', nodata=nodata, crs=grid['crs'],
                       transform=from_origin(grid['x0'], grid['y1'], 10, 10)) as ds:
        ds.write(data)


def area(counts):
    return {k: {'pixels': int(v), 'projected_grid_km2': int(v) / 10000.} for k, v in counts.items()}


class CandidateVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'; self.data.mkdir()
        self.out = self.root / 'candidates'; self.out.mkdir()
        self.grid = {'crs': 'EPSG:32649', 'x0': 272290., 'x1': 273090.,
                     'y0': 2559970., 'y1': 2560770., 'W': 80, 'H': 80}
        (self.data / 'grid.json').write_text(json.dumps(self.grid))
        pattern = np.broadcast_to(np.arange(80) % 5, (80, 80))
        pre = np.full((80, 80), 200, dtype=np.uint8)
        post = pre.copy()
        pre[(pattern == 1) | (pattern == 3)] = 10
        post[(pattern == 1) | (pattern == 2)] = 10
        pre[pattern == 4] = 0
        for date, raw in [('2026-07-04', pre), ('2026-07-16', post)]:
            for pol in ('vv', 'vh'):
                write_tif(self.data / f's1_{date}_{pol}.tif', raw, self.grid)
        expected_sar = pattern.astype(np.uint8).copy()
        expected_sar[pattern == 4] = 255
        counts = {name: int((expected_sar == code).sum()) for name, code in
                  [('dry', 0), ('persistent', 1), ('new_dark', 2), ('retreat', 3)]}
        counts.update(valid=5120, before=2560, after=2560, net=0)
        for key in STORED_LIMITS:
            write_tif(self.out / f'sar_2026-07-04_to_2026-07-16_{key}.tif', expected_sar, self.grid, 255)
        optical_names = {}
        opt_stats = {}
        for date, count in zip(OPT_DATES, (2, 6, 6)):
            optical_names[date] = []
            for index in range(count):
                tile = np.zeros((3, 80, 80), dtype=np.uint8)
                if index < 2:
                    tile[:2] = 102
                    tile[2] = 4 if index == 0 else 6
                    if index == 0:
                        tile[0, pattern == 0] = 101  # first valid dry wins over later water
                        tile[2, pattern == 1] = 9    # cloudy first -> clear second
                        tile[0, pattern == 2] = 0    # invalid index -> second dry
                    else:
                        tile[0, pattern == 2] = 101
                    tile[2, pattern == 3] = 9        # all sources invalid here
                name = f's2_{date}_{index:02d}.tif'
                optical_names[date].append(name)
                write_tif(self.data / name, tile, self.grid)
            expected = np.ones((80, 80), dtype=np.uint8)
            expected[(pattern == 0) | (pattern == 2)] = 0
            expected[pattern == 3] = 255
            write_tif(self.out / f's2_{date}_candidate.tif', expected, self.grid, 255)
            opt_stats[date] = area({'valid': 5120, 'candidate': 2560, 'unknown': 1280,
                                    'covered': 6400, 'overlap': 2560})
        self.manifest = self.root / 'audit.json'
        self.diag_path = self.out / 'diagnostics.json'
        self.diag = {'status': 'completed_unvalidated', 'unvalidated': True, 'source_commit': COMMIT,
                     'verified_source_commit': COMMIT, 'provenance_rechecked_after_processing': True,
                     'grid': self.grid, 'grid_pixels': 6400, 'grid_projected_km2': .64,
                     'thresholds_db': DB_LIMITS, 'audit_manifest_path': str(self.manifest),
                     'sources': {'optical': optical_names},
                     'sar_transition': {k: area(counts) for k in STORED_LIMITS},
                     'optical_per_date': opt_stats}
        self.rebind_sources()

    def tearDown(self):
        self.tmp.cleanup()

    def rebind_sources(self):
        # Deliberately rebind changed synthetic bytes so semantic/header tests
        # cannot pass merely because a stale provenance hash was noticed.
        paths = sorted(self.data.glob('*.tif'))
        manifest = {'status': 'complete', 'all_git_objects_match': True, 'source_commit': COMMIT,
                    'grid': self.grid, 'rasters': [{'file': p.name, 'sha256': sha256(p)} for p in paths]}
        self.manifest.write_text(json.dumps(manifest))
        self.diag['audit_manifest_sha256'] = sha256(self.manifest)
        self.diag['input_sha256'] = {p.name: sha256(p) for p in [self.data / 'grid.json'] + paths}
        self.diag_path.write_text(json.dumps(self.diag))

    def test_clean_six_outputs_histograms_source_windows_and_bindings(self):
        result = verify(self.data, self.out)
        self.assertEqual(result['status'], 'passed_numerical_spatial_consistency')
        self.assertEqual(len(result['outputs']), 6)
        self.assertEqual(result['diagnostics']['sha256'], sha256(self.diag_path))
        self.assertEqual(result['audit_manifest']['sha256'], sha256(self.manifest))
        self.assertEqual(len(result['output_sha256']), 6)
        for output in result['outputs']:
            self.assertEqual(output['classes_present'], output['classes_verified_in_windows'])
            self.assertTrue(any(w['positive_pixels'] > 0 for w in output['windows']))
            self.assertTrue(any(w['unknown_pixels'] > 0 for w in output['windows']))
            self.assertTrue(all(w['mismatches'] == 0 for w in output['windows']))

    def test_corrupted_single_output_pixel_rejected_by_histogram(self):
        path = self.out / 'sar_2026-07-04_to_2026-07-16_C1.tif'
        with rasterio.open(path, 'r+') as ds:
            raw = ds.read(1); raw[0, 0] = 1; ds.write(raw, 1)
        with self.assertRaisesRegex(ValueError, 'pixel count mismatch'):
            verify(self.data, self.out)

    def test_histogram_preserving_output_swap_rejected_by_recomputation(self):
        path = self.out / 'sar_2026-07-04_to_2026-07-16_C1.tif'
        with rasterio.open(path, 'r+') as ds:
            raw = ds.read(1); raw[0, 0], raw[0, 1] = raw[0, 1], raw[0, 0]; ds.write(raw, 1)
        with self.assertRaisesRegex(ValueError, 'source-window pixel mismatch'):
            verify(self.data, self.out)

    def test_shifted_source_values_rejected_even_after_rebinding(self):
        path = self.data / 's1_2026-07-04_vv.tif'
        with rasterio.open(path, 'r+') as ds:
            ds.write(np.roll(ds.read(1), 1, axis=1), 1)
        self.rebind_sources()
        with self.assertRaisesRegex(ValueError, 'source-window pixel mismatch'):
            verify(self.data, self.out)

    def test_shifted_source_header_rejected_even_after_rebinding(self):
        path = self.data / 's1_2026-07-04_vv.tif'
        with rasterio.open(path, 'r+') as ds:
            ds.transform = from_origin(self.grid['x0'] + 10, self.grid['y1'], 10, 10)
        self.rebind_sources()
        with self.assertRaisesRegex(ValueError, 'affine/header shift'):
            verify(self.data, self.out)

    def test_shifted_output_header_rejected(self):
        path = self.out / 's2_2026-07-13_candidate.tif'
        with rasterio.open(path, 'r+') as ds:
            ds.transform = from_origin(self.grid['x0'], self.grid['y1'] + 10, 10, 10)
        with self.assertRaisesRegex(ValueError, 'affine/header shift'):
            verify(self.data, self.out)

    def test_s2_wrong_first_clear_selection_rejected(self):
        # At column zero first source is valid dry, second is valid water.
        path = self.out / 's2_2026-07-12_candidate.tif'
        with rasterio.open(path, 'r+') as ds:
            raw = ds.read(1)
            raw[0, 0], raw[0, 1] = raw[0, 1], raw[0, 0]  # preserves global counts
            ds.write(raw, 1)
        with self.assertRaisesRegex(ValueError, 'source-window pixel mismatch'):
            verify(self.data, self.out)

    def test_area_and_net_diagnostics_corruption_rejected(self):
        self.diag['sar_transition']['C1']['net']['pixels'] = 1
        self.diag['sar_transition']['C1']['net']['projected_grid_km2'] = .0001
        self.diag_path.write_text(json.dumps(self.diag))
        with self.assertRaisesRegex(ValueError, 'pixel count mismatch'):
            verify(self.data, self.out)
        self.diag['sar_transition']['C1']['net'] = {'pixels': 0, 'projected_grid_km2': .3}
        self.diag_path.write_text(json.dumps(self.diag))
        with self.assertRaisesRegex(ValueError, 'area arithmetic mismatch'):
            verify(self.data, self.out)

    def test_source_hash_change_rejected_without_rebinding(self):
        path = self.data / 's1_2026-07-04_vv.tif'
        with rasterio.open(path, 'r+') as ds:
            raw = ds.read(1); raw[0, 0] = 9; ds.write(raw, 1)
        with self.assertRaisesRegex(ValueError, 'source input hash mismatch'):
            verify(self.data, self.out)

    def test_first_class_scan_reaches_rare_class_outside_fixed_windows(self):
        grid = dict(self.grid, W=200, H=200, x1=self.grid['x0'] + 2000, y0=self.grid['y1'] - 2000)
        raw = np.zeros((200, 200), dtype=np.uint8); raw[100, 10] = 1; raw[170, 100] = 255
        path = self.root / 'rare.tif'; write_tif(path, raw, grid, 255)
        with rasterio.open(path) as ds:
            hist, anchors = histogram_and_anchors(ds, [0, 1, 255])
        self.assertEqual(hist['1'], 1)
        first = next(a for a in anchors if a['reason'] == 'first_class_1')
        self.assertEqual((first['row'], first['col']), (100, 10))
        windows = windows_for(anchors, 200, 200)
        self.assertTrue(any(w.row_off <= 100 < w.row_off + w.height and
                            w.col_off <= 10 < w.col_off + w.width for w, _ in windows))

    def test_stored_threshold_boundary_is_inclusive(self):
        from contextlib import ExitStack
        from rasterio.windows import Window
        for key, (vv, vh) in STORED_LIMITS.items():
            paths = []
            for index, values in enumerate(([vv, vv + 1], [vh, vh], [vv, vv], [vh, vh])):
                raw = np.full((80, 80), 200, dtype=np.uint8)
                raw[0, :2] = values
                path = self.root / f'boundary_{key}_{index}.tif'; paths.append(path)
                write_tif(path, raw, self.grid)
            with ExitStack() as stack:
                src = [stack.enter_context(rasterio.open(p)) for p in paths]
                result = recompute_sar(src, Window(0, 0, 2, 1), (vv, vh))
            self.assertEqual(result.tolist(), [[1, 2]])

    def test_optical_index_bounds_scl_and_gdal_mask(self):
        from rasterio.windows import Window
        raw = np.zeros((3, 80, 80), dtype=np.uint8)
        raw[0, 0, :6] = [1, 201, 202, 102, 102, 102]
        raw[1, 0, :6] = [102, 201, 102, 102, 102, 102]
        raw[2, 0, :6] = [4, 5, 6, 3, 6, 4]
        path = self.root / 'optical_bounds.tif'
        write_tif(path, raw, self.grid)
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(path, 'r+') as ds:
            mask = np.full((80, 80), 255, dtype=np.uint8); mask[0, 5] = 0
            ds.write_mask(mask)
        with rasterio.open(path) as ds:
            actual = recompute_optical([ds], Window(0, 0, 6, 1))
        self.assertEqual(actual.tolist(), [[0, 1, 255, 255, 1, 255]])

    def test_cli_writes_new_receipt_and_refuses_existing_output(self):
        output = self.root / 'verification.json'
        args = ['program', '--data-dir', str(self.data), '--candidate-dir', str(self.out), '--output', str(output)]
        with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)
        self.assertEqual(json.loads(output.read_text())['status'], 'passed_numerical_spatial_consistency')
        with patch('sys.argv', args), self.assertRaisesRegex(ValueError, 'new file'):
            main()


if __name__ == '__main__':
    unittest.main()

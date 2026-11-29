"""Synthetic offline tests for provided-baseline differences; no real labels/data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'analyze_hengzhou_optical_baseline.py'
import sys
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location('optical_baseline', SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class BaselineTests(unittest.TestCase):
    def test_zero_reflectance_valid_and_zero_denominator_invalid(self):
        raw = np.full((6, 1, 4), 100., np.float32)
        raw[1, 0] = [200, 0, 0, 100]
        raw[3, 0] = [0, 100, 0, 100]
        raw[4, 0] = [0, 100, 0, 100]
        valid, water, counts = m.baseline_candidates(raw, np.ones(raw.shape, bool),
                                                    np.full((1, 4), 100, np.uint16), np.ones((1, 4), bool))
        np.testing.assert_array_equal(valid, [[True, True, False, True]])
        np.testing.assert_array_equal(water, [[True, False, False, False]])
        self.assertEqual(counts['valid_with_any_zero_reflectance'], 2)
        self.assertEqual(counts['eligible_invalid_denominator'], 1)
        self.assertEqual(counts['either_index_outside_physical_range'], 0)

    def test_missing_doy_gdal_nonfinite_negative_are_unknown(self):
        raw = np.full((6, 1, 6), 100., np.float32)
        raw[1] = 200
        raw[0, 0, 2] = np.nan
        raw[5, 0, 3] = -1
        raw[4, 0, 4] = np.inf
        mask = np.ones(raw.shape, bool)
        mask[2, 0, 1] = False
        days = np.array([[0, 100, 100, 100, 100, 90]], np.uint16)
        valid, water, counts = m.baseline_candidates(raw, mask, days, np.ones(days.shape, bool))
        np.testing.assert_array_equal(valid, [[False, False, False, False, False, True]])
        self.assertEqual(counts['valid_doy_outside_91_184_if_calendar_2026'], 1)
        self.assertEqual(int(water.sum()), 1)  # calendar conflict is reported, not silently removed

    def test_uint16_arithmetic_does_not_overflow(self):
        raw = np.full((6, 1, 2), 60000, np.uint16)
        raw[1] = np.array([[1000, 60000]], np.uint16)
        raw[3, 0, 1] = 1000
        raw[4, 0, 1] = 1000
        valid, water, _ = m.baseline_candidates(raw, np.ones(raw.shape, bool),
                                               np.full((1, 2), 100, np.uint16), np.ones((1, 2), bool))
        np.testing.assert_array_equal(valid, [[True, True]])
        np.testing.assert_array_equal(water, [[False, True]])

    def test_compare_negative_net_unknown_not_dry(self):
        before = np.array([[True, True, True, False, False]])
        later = np.array([[0, 0, 1, 1, 255]], np.uint8)
        codes, counts = m.compare(before, later, np.ones(before.shape, bool), later != 255)
        np.testing.assert_array_equal(codes, [[3, 3, 1, 2, 255]])
        self.assertEqual(counts['net'], -1)
        self.assertEqual(counts['common_valid'], 4)
        with self.assertRaisesRegex(ValueError, 'mask disagrees'):
            m.compare(before, later, np.ones(before.shape, bool), np.ones(before.shape, bool))

    def write_raster(self, path, raw, grid, nodata=None, shift=0):
        if raw.ndim == 2:
            raw = raw[None]
        with rasterio.open(path, 'w', driver='GTiff', width=grid['W'], height=grid['H'], count=len(raw),
                           dtype=raw.dtype, nodata=nodata, crs=grid['crs'],
                           transform=from_origin(grid['x0'] + shift, grid['y1'], 10, 10)) as ds:
            ds.write(raw)

    def asset_receipt(self, release, name, asset_id=100):
        path = release / 'files' / name
        sha, size = m.digest(path), path.stat().st_size
        doc = {'name': name, 'status': 'success', 'asset_id': asset_id,
               'expected_sha256': sha, 'independent_final_sha256': sha,
               'expected_size': size, 'independent_final_size': size,
               'url': 'https://example.invalid/test-only/' + name}
        receipt = release / (name + '.receipt.json')
        receipt.write_text(json.dumps(doc))
        return receipt

    def fixture(self, root, dtype='float32', terrain=False):
        data, release, candidates = root / 'data', root / 'release', root / 'candidates'
        data.mkdir()
        (release / 'files').mkdir(parents=True)
        candidates.mkdir()
        grid = dict(W=8, H=130, x0=272290., x1=272370., y0=2486780., y1=2488080., crs='EPSG:32649')
        grid_path = data / 'grid.json'
        grid_path.write_text(json.dumps(grid))
        days = np.full((130, 8), 100, np.uint16)
        days[:, 5] = 0
        days[:, 7] = 90
        self.write_raster(data / 's2_pre_doy.tif', days, grid)
        raw = np.full((6, 130, 8), 100, dtype=dtype)
        raw[1] = 200
        raw[1, :, 1], raw[3, :, 1], raw[4, :, 1] = 100, 200, 200
        raw[1, :, 2], raw[3, :, 2], raw[4, :, 2] = 0, 100, 100
        raw[3, :, 3], raw[4, :, 3] = 0, 0
        raw[:, :, 4] = 0
        raw[:, :, 6] = np.nan if dtype == 'float32' else 0
        self.write_raster(release / 'files' / 's2_pre_mosaic.tif', raw, grid)
        self.asset_receipt(release, 's2_pre_mosaic.tif')
        if terrain:
            for i, name in enumerate(('dem', 'slope', 'hand')):
                layer = np.full((130, 8), 1, np.float32)
                layer[65:] = 30 if name != 'dem' else 300
                layer[0, 1] = np.nan
                self.write_raster(release / 'files' / f'static_{name}.tif', layer, grid)
                self.asset_receipt(release, f'static_{name}.tif', asset_id=200+i)
        audit = {'status': 'complete', 'source_commit': m.COMMIT, 'all_git_objects_match': True,
                 'grid': grid, 'rasters': [{'file': 's2_pre_doy.tif', 'sha256': m.digest(data / 's2_pre_doy.tif')}]}
        audit_path = root / 'audit.json'
        audit_path.write_text(json.dumps(audit))
        diag = {'status': 'completed_unvalidated', 'verified_source_commit': m.COMMIT,
                'grid': grid, 'audit_manifest_sha256': m.digest(audit_path),
                'noGT': True, 'noeventfloodattribution': True,
                'input_sha256': {'grid.json': m.digest(grid_path)}}
        (candidates / 'diagnostics.json').write_text(json.dumps(diag))
        patterns = ([0, 1, 1, 1, 1, 1, 0, 1], [0, 0, 0, 0, 1, 1, 0, 0])
        outputs = {}
        for date, pattern in zip(m.DATES, patterns):
            values = np.tile(np.array(pattern, np.uint8), (130, 1))
            path = candidates / f's2_{date}_candidate.tif'
            self.write_raster(path, values, grid, nodata=255)
            outputs[path.name] = m.digest(path)
        verified = {'status': 'passed_numerical_spatial_consistency', 'source_commit': m.COMMIT,
                    'scope': 'synthetic test receipt only', 'audit_manifest': {'sha256': m.digest(audit_path)},
                    'diagnostics': {'sha256': m.digest(candidates / 'diagnostics.json')},
                    'input_sha256': {'grid.json': m.digest(grid_path)}, 'output_sha256': outputs}
        verification_path = root / 'verification.json'
        verification_path.write_text(json.dumps(verified))
        return data, release, candidates, verification_path, audit_path, grid

    def test_end_to_end_float_header_dates_changes_terrain_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, release, candidates, receipt, audit, grid = self.fixture(root, terrain=True)
            output = root / 'new-output'
            report = m.analyze(data, release, candidates, receipt, audit, output, True)
            self.assertFalse(report['actual_baseline_header']['dtype_matches_documented_uint16'])
            self.assertTrue(report['noeventfloodattribution'])
            self.assertTrue(report['noGT'])
            self.assertTrue(report['source_hashes_rechecked_after_processing'])
            self.assertTrue(report['doy']['conditional_window_conflict'])
            self.assertEqual(report['doy']['observed_positive_min'], 90)
            self.assertEqual(report['baseline_native_domain']['valid']['pixels'], 650)
            self.assertEqual(report['transitions'][m.DATES[0]]['gain']['pixels'], 260)
            self.assertEqual(report['transitions'][m.DATES[1]]['net']['pixels'], -390)
            self.assertAlmostEqual(report['transitions'][m.DATES[1]]['net']['projected_grid_km2'], -.039)
            self.assertEqual(len(list(output.glob('*.tif'))), 2)
            self.assertEqual(report['provenance']['release_assets']['s2_pre_mosaic.tif']['asset_id'], 100)
            for d in m.DATES:
                for counts in report['terrain_gain_strata'][d].values():
                    self.assertEqual(sum(v['pixels'] for v in counts.values()), report['transitions'][d]['gain']['pixels'])
            with rasterio.open(output / report['outputs'][m.DATES[0]]['file']) as ds:
                np.testing.assert_array_equal(ds.read(1)[129], [3, 2, 2, 1, 255, 255, 255, 1])
                self.assertEqual(ds.nodata, 255)
                self.assertEqual(ds.tags()['noeventfloodattribution'], 'true')
            with self.assertRaisesRegex(ValueError, 'no overwrite'):
                m.analyze(data, release, candidates, receipt, audit, output)

    def test_uint16_asset_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp), dtype='uint16')
            report = m.analyze(*args[:5], Path(tmp) / 'output')
            self.assertTrue(report['actual_baseline_header']['dtype_matches_documented_uint16'])
            self.assertEqual(report['transitions'][m.DATES[0]]['gain']['pixels'], 260)

    def test_asset_pixel_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            with rasterio.open(args[1] / 'files' / 's2_pre_mosaic.tif', 'r+') as ds:
                a = ds.read(1)
                a[0, 0] += 1
                ds.write(a, 1)
            with self.assertRaisesRegex(ValueError, 'Asset SHA256 mismatch'):
                m.analyze(*args[:5], root / 'no-output')
            self.assertFalse((root / 'no-output').exists())

    def test_doy_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            with rasterio.open(args[0] / 's2_pre_doy.tif', 'r+') as ds:
                a = ds.read(1)
                a[0, 0] = 150
                ds.write(a, 1)
            with self.assertRaisesRegex(ValueError, 'DOY differs'):
                m.analyze(*args[:5], root / 'no-output')

    def test_later_candidate_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            with rasterio.open(args[2] / f's2_{m.DATES[0]}_candidate.tif', 'r+') as ds:
                a = ds.read(1)
                a[0, 0] = 1
                ds.write(a, 1)
            with self.assertRaisesRegex(ValueError, 'Later candidate hash mismatch'):
                m.analyze(*args[:5], root / 'no-output')

    def test_receipt_not_success_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            receipt = args[1] / 's2_pre_mosaic.tif.receipt.json'
            doc = json.loads(receipt.read_text())
            doc['status'] = 'started'
            receipt.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'must be successful'):
                m.analyze(*args[:5], root / 'no-output')

    def test_half_pixel_affine_rejected_even_when_receipt_matches_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            asset = args[1] / 'files' / 's2_pre_mosaic.tif'
            with rasterio.open(asset) as ds:
                raw = ds.read()
            self.write_raster(asset, raw, args[5], shift=5)
            self.asset_receipt(args[1], asset.name)
            with self.assertRaisesRegex(ValueError, 'Affine/grid mismatch'):
                m.analyze(*args[:5], root / 'no-output')
            self.assertFalse((root / 'no-output').exists())

    def test_changed_receipt_after_processing_refuses_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            original = m.baseline_candidates
            mutated = False
            def wrapped(*values):
                nonlocal mutated
                result = original(*values)
                if not mutated:
                    asset_receipt = args[1] / 's2_pre_mosaic.tif.receipt.json'
                    doc = json.loads(asset_receipt.read_text())
                    doc['extra'] = 'changed while running'
                    asset_receipt.write_text(json.dumps(doc))
                    mutated = True
                return result
            out = root / 'incomplete'
            with patch.object(m, 'baseline_candidates', side_effect=wrapped):
                with self.assertRaisesRegex(ValueError, 'changed during processing'):
                    m.analyze(*args[:5], out)
            self.assertFalse((out / 'report.json').exists())
            with rasterio.open(out / f'provided_baseline_to_s2_{m.DATES[0]}_candidate_change.tif') as ds:
                self.assertEqual(ds.tags()['status'], 'pending_completion')


if __name__ == '__main__':
    unittest.main()

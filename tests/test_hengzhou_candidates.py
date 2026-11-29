"""Synthetic tests only: no upstream data, old test labels, or trained models."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'analyze_hengzhou_candidates.py'
import sys
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location('hengzhou_candidates', SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def tile(index1, index2, scl=6, mask=True):
    a = np.array(index1, dtype=np.uint8).reshape(1, -1)
    b = np.broadcast_to(np.asarray(index2, dtype=np.uint8), a.shape)
    s = np.broadcast_to(np.asarray(scl, dtype=np.uint8), a.shape)
    bands = np.stack([a, b, s])
    return bands, np.broadcast_to(mask, bands.shape).copy()


class CandidateTests(unittest.TestCase):
    def test_decode_and_uint8_underflow(self):
        values = m.decode_index(np.array([1, 101, 201], dtype=np.uint8))
        np.testing.assert_allclose(values, [-1., 0., 1.])

    def test_missing_never_dry_and_sar_nested(self):
        vv = np.array([[0, 85, 95, 105, 120]], dtype=np.uint8)
        vh = np.array([[0, 45, 55, 65, 100]], dtype=np.uint8)
        masks = np.ones(vv.shape, dtype=bool)
        valid, c = m.sar_candidates(vv, vh, masks, masks)
        np.testing.assert_array_equal(valid, [[False, True, True, True, True]])
        self.assertEqual([int(c[k].sum()) for k in ('C1', 'C2', 'C3')], [1, 2, 3])
        codes, stats = m.transition(c['C2'], c['C2'], valid)
        self.assertEqual(int(codes[0, 0]), 255)
        self.assertEqual(stats['valid'], 4)
        masked = masks.copy()
        masked[0, 1] = False
        v, _ = m.sar_candidates(vv, vh, masks, masked)
        self.assertFalse(v[0, 1])

    def test_negative_net_and_pair_unknown(self):
        before = np.array([[True, True, True, False, False]])
        after = np.array([[False, False, True, True, False]])
        valid = np.array([[True, True, True, True, False]])
        codes, stats = m.transition(before, after, valid)
        np.testing.assert_array_equal(codes, [[3, 3, 1, 2, 255]])
        self.assertEqual(stats['net'], -1)
        self.assertEqual(stats['net'], stats['after'] - stats['before'])
        self.assertEqual(stats['dry'], 0)

    def test_mosaic_first_valid_overlap_unique_disagreement(self):
        # A chooses water at pixel0; B/C disagree there. Pixel1 only B/C valid.
        a = tile([151, 0, 0], [151, 0, 0])
        b = tile([51, 151, 0], [151, 151, 0])
        c = tile([51, 51, 0], [151, 151, 0])
        result = m.optical_mosaic(iter([a, b, c]), (1, 3))
        np.testing.assert_array_equal(result['candidate'], [[True, True, False]])
        np.testing.assert_array_equal(result['valid'], [[True, True, False]])
        self.assertEqual(int(result['overlap'].sum()), 2)
        self.assertEqual(int(result['disagreement'].sum()), 2)
        self.assertEqual(result['selected_counts'], [1, 1, 0])
        # Three overlapping sources on pixel0 still yield one disagreement pixel.
        reverse = m.optical_mosaic(iter([c, b, a]), (1, 3))
        self.assertFalse(reverse['candidate'][0, 0])
        self.assertEqual(int(reverse['overlap'].sum()), 2)

    def test_cloud_invalid_storage_and_gdal_masks(self):
        bands, masks = tile([151, 151, 202, 151, 101], [151]*5,
                            scl=np.array([[8, 6, 6, 6, 6]]))
        masks[2, 0, 1] = False
        result = m.optical_mosaic([(bands, masks)], (1, 5))
        np.testing.assert_array_equal(result['valid'], [[False, False, False, True, True]])
        np.testing.assert_array_equal(result['candidate'], [[False, False, False, True, False]])
        self.assertTrue(result['covered'][0, 0])  # cloud covered but not usable

    def test_sensitivity_uses_selected_source(self):
        a = tile([96, 106, 116], [151]*3)
        b = tile([151]*3, [151]*3)
        result = m.optical_mosaic([a, b], (1, 3))
        self.assertEqual(int(result['candidate'].sum()), 2)
        self.assertEqual(int(result['mndwi_gt_minus_0_1'].sum()), 3)
        self.assertEqual(int(result['mndwi_gt_plus_0_1'].sum()), 1)

    def write_tif(self, root, name, bands, grid, dtype='uint8', shift=0):
        arr = np.asarray(bands, dtype=dtype)
        if arr.ndim == 2:
            arr = arr[None]
        with rasterio.open(root / name, 'w', driver='GTiff', width=grid['W'], height=grid['H'],
                           count=len(arr), dtype=dtype, crs=grid['crs'],
                           transform=from_origin(grid['x0']+shift, grid['y1'], 10, 10)) as ds:
            ds.write(arr)

    def fixture(self, root):
        grid = {'crs': 'EPSG:32649', 'x0': 272290., 'x1': 272330.,
                'y0': 2486780., 'y1': 2488080., 'W': 4, 'H': 130}
        (root / 'grid.json').write_text(json.dumps(grid))
        shape = (grid['H'], grid['W'])
        for d in m.DATES:
            vv = np.full(shape, 120, np.uint8)
            vh = np.full(shape, 100, np.uint8)
            vv[:, 0], vh[:, 0] = 0, 0
            if d == '2026-07-04':
                vv[:, 1:3], vh[:, 1:3] = 85, 45
            elif d == '2026-07-16':
                vv[:, 2], vh[:, 2] = 85, 45
            if d == m.DATES[0]:
                vv[:, 3], vh[:, 3] = 0, 0
            for pol, arr in [('vv', vv), ('vh', vh)]:
                self.write_tif(root, f's1_{d}_{pol}.tif', arr, grid)
        for d, count in zip(m.OPT_DATES, (2, 6, 6)):
            # Create reverse order to verify filenames, not glob/create order, choose sources.
            for idx in reversed(range(count)):
                bands = np.full((3, *shape), 151, np.uint8)
                bands[2] = 6
                bands[:, :, 0] = 0
                if idx > 0:
                    bands[0, :, 1] = 51
                self.write_tif(root, f's2_{d}_{idx:02}.tif', bands, grid)
        wc = np.full(shape, 40, np.float32)
        occ = np.zeros(shape, np.float32)
        self.write_tif(root, 'static_wc.tif', wc, grid, dtype='float32')
        self.write_tif(root, 'static_occ.tif', occ, grid, dtype='float32')
        return grid

    def test_end_to_end_windows_metadata_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = self.fixture(root)
            out = root / 'new-output'
            report = m.analyze(root, out)
            self.assertTrue(report['noGT'])
            self.assertTrue(report['unvalidated'])
            self.assertTrue(report['noeventfloodattribution'])
            self.assertIsNone(report['verified_source_commit'])
            self.assertEqual(report['source_commit_status'], 'declared_unverified')
            self.assertIsNone(report['audit_manifest_sha256'])
            self.assertEqual(len(report['input_sha256']), 33)
            self.assertTrue(report['provenance_rechecked_after_processing'])
            self.assertEqual(report['grid_pixels'], 520)
            s = report['sar_transition']['C2']
            self.assertEqual(s['valid']['pixels'], 390)
            self.assertEqual(s['net']['pixels'], -130)
            self.assertAlmostEqual(s['net']['projected_grid_km2'], -0.013)
            self.assertEqual(report['sar_per_date']['2026-07-16']['C2']['eight_date_common_valid']['pixels'], 260)
            opt = report['optical_per_date']['2026-07-13']
            self.assertEqual(opt['overlap']['pixels'], 390)
            self.assertEqual(opt['disagreement']['pixels'], 130)
            self.assertEqual(opt['candidate']['pixels'], 390)
            self.assertEqual(report['optical_selected_sources_pixels']['2026-07-13']['s2_2026-07-13_00.tif'], 390)
            self.assertEqual(len(list(out.glob('*.tif'))), 6)
            with rasterio.open(out / 'sar_2026-07-04_to_2026-07-16_C2.tif') as ds:
                np.testing.assert_array_equal(ds.read(1)[129], [255, 3, 1, 0])
                self.assertEqual(ds.nodata, 255)
                self.assertEqual(ds.crs.to_epsg(), 32649)
                self.assertEqual(ds.tags()['noGT'], 'true')
                self.assertEqual(int(ds.read_masks(1)[129, 0]), 0)
            with self.assertRaises(FileExistsError):
                m.analyze(root, out)
            self.assertEqual(json.loads((out / 'diagnostics.json').read_text())['status'], 'completed_unvalidated')

    def test_static_strata_keep_all_new_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = self.fixture(root)
            for pol, dry, wet in [('vv', 120, 85), ('vh', 100, 45)]:
                arr = np.full((130, 4), dry, np.uint8)
                arr[:, 0] = 0
                arr[:, 2:] = wet
                self.write_tif(root, f's1_2026-07-16_{pol}.tif', arr, grid)
            wc = np.full((130, 4), 40, np.float32)
            wc[:65, 3] = 10
            wc[0, 3] = np.nan
            occ = np.zeros((130, 4), np.float32)
            occ[:65, 3] = 75
            self.write_tif(root, 'static_wc.tif', wc, grid, dtype='float32')
            self.write_tif(root, 'static_occ.tif', occ, grid, dtype='float32')
            report = m.analyze(root, root / 'output')
            self.assertEqual(report['sar_transition']['C2']['new_dark']['pixels'], 130)
            strata = report['sar_C2_new_dark_historic_strata']
            self.assertEqual(strata['wc']['forest']['pixels'], 64)
            self.assertEqual(strata['wc']['cropland']['pixels'], 65)
            self.assertEqual(strata['wc']['unknown_or_invalid']['pixels'], 1)
            self.assertEqual(strata['occ']['historic_water_occ_gt50']['pixels'], 65)
            self.assertEqual(strata['occ']['occ_zero']['pixels'], 65)
            with rasterio.open(root / 'output' / 'sar_2026-07-04_to_2026-07-16_C2.tif') as ds:
                self.assertTrue(np.all(ds.read(1)[:, 3] == 2))

    def make_manifest(self, root, grid):
        manifest = {'status': 'complete', 'all_git_objects_match': True,
                    'source_commit': m.COMMIT, 'grid': grid,
                    'rasters': [{'file': p.name, 'sha256': m.sha256_file(p)}
                                for p in sorted(root.glob('*.tif'))]}
        path = root / 'synthetic-audit.json'
        path.write_text(json.dumps(manifest))
        return path

    def test_verified_manifest_binds_actual_inputs_and_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = self.fixture(root)
            receipt = self.make_manifest(root, grid)
            out = root / 'verified'
            report = m.analyze(root, out, receipt)
            self.assertEqual(report['verified_source_commit'], m.COMMIT)
            self.assertEqual(report['source_commit_status'], 'verified_against_audit_manifest')
            self.assertEqual(report['audit_manifest_sha256'], m.sha256_file(receipt))
            self.assertEqual(report['tool_sha256'], m.sha256_file(SCRIPT))
            self.assertEqual(report['input_sha256']['grid.json'], m.sha256_file(root / 'grid.json'))
            with rasterio.open(out / 's2_2026-07-13_candidate.tif') as ds:
                self.assertEqual(ds.tags()['verified_source_commit'], m.COMMIT)

    def test_one_source_pixel_tamper_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = self.fixture(root)
            receipt = self.make_manifest(root, grid)
            source = root / 's1_2026-07-04_vv.tif'
            with rasterio.open(source, 'r+') as ds:
                values = ds.read(1)
                values[0, 1] += 1
                ds.write(values, 1)
            out = root / 'must-not-exist'
            with self.assertRaisesRegex(ValueError, 'SHA256 differs'):
                m.analyze(root, out, receipt)
            self.assertFalse(out.exists())

    def test_manifest_claims_and_grid_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = self.fixture(root)
            receipt = self.make_manifest(root, grid)
            base = json.loads(receipt.read_text())
            mutations = [('status', 'running'), ('all_git_objects_match', False),
                         ('all_git_objects_match', 'true'), ('source_commit', 'other'),
                         ('grid', {**grid, 'x0': grid['x0'] + 5})]
            for key, value in mutations:
                with self.subTest(key=key, value=value):
                    changed = {**base, key: value}
                    receipt.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        m.analyze(root, root / 'refused', receipt)
                    self.assertFalse((root / 'refused').exists())

    def test_post_run_manifest_change_prevents_success_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = self.fixture(root)
            receipt = self.make_manifest(root, grid)
            original = m.optical_mosaic
            changed = False
            def mutate_after_start(*args):
                nonlocal changed
                result = original(*args)
                if not changed:
                    doc = json.loads(receipt.read_text())
                    doc['unexpected_change_during_run'] = True
                    receipt.write_text(json.dumps(doc))
                    changed = True
                return result
            out = root / 'incomplete'
            with patch.object(m, 'optical_mosaic', side_effect=mutate_after_start):
                with self.assertRaisesRegex(ValueError, 'changed during analysis'):
                    m.analyze(root, out, receipt)
            self.assertFalse((out / 'diagnostics.json').exists())
            with rasterio.open(out / 's2_2026-07-13_candidate.tif') as ds:
                self.assertEqual(ds.tags()['source_commit_status'], 'declared_unverified_pending_completion')

    def test_grid_mismatch_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = self.fixture(root)
            self.write_tif(root, f's1_{m.DATES[0]}_vv.tif', np.ones((130, 4)), grid, shift=5)
            out = root / 'should-not-exist'
            with self.assertRaisesRegex(ValueError, 'transform mismatch'):
                m.analyze(root, out)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()

"""Synthetic tests for Q23 aggregation/fusion/H1, without real labels or training."""
import csv
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'assess_hengzhou_q23.py'
spec = importlib.util.spec_from_file_location('q23', SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Q23Tests(unittest.TestCase):
    def test_h1_default_cutoffs_equalities_go_to_lower_level(self):
        self.assertEqual(m.CORE.H1['cutoffs'], [.01, .05, .15])
        for level, cutoff in enumerate((.01, .05, .15), start=1):
            a = .2
            s = a * math.log1p(a) / cutoff
            exact = m.CORE.intensity(a, s)
            self.assertEqual(exact['index'], cutoff)
            self.assertEqual(exact['level'], level)
            above = m.CORE.intensity(a, s * (1 - 1e-10))
            self.assertEqual(above['level'], level + 1)
        self.assertEqual(m.h1_bounds(0, 0, 10000)['h1_conditional_level'], 0)

    def test_unknown_cannot_be_assigned_zero_level(self):
        all_missing = m.h1_bounds(0, 10000, 10000)
        self.assertEqual(all_missing['h1_possible_levels'], [0, 1, 2, 3, 4])
        self.assertIsNone(all_missing['h1_conditional_level'])
        small = m.h1_bounds(0, 1, 1)
        self.assertEqual(small['h1_possible_levels'], [0, 1])
        self.assertIsNone(small['h1_conditional_level'])
        with self.assertRaises(ValueError):
            m.h1_bounds(1, 1, 1)

    def test_negative_net_and_partial_cell(self):
        row = m.transition_counts([1, 2, 1, 3, 4])
        self.assertEqual(row['net_pixels'], -2)
        self.assertEqual(row['total_pixels'], 11)
        rich = m.enrich(row)
        self.assertEqual(rich['new_upper_km2'], .0005)
        self.assertAlmostEqual(rich['net_area_km2'], -.0002)
        grid = dict(W=3, H=3, x0=100, x1=130, y0=170, y1=200)
        units = m.regions(grid, 2)
        self.assertEqual([u['total_pixels'] for u in units], [4, 2, 2, 1])
        self.assertEqual(units[-1]['region_id'], 'R001C001')
        self.assertEqual(units[-1]['total_area_km2'], .0001)
        self.assertEqual((units[-1]['x_min'], units[-1]['y_min']), (120, 170))

    def test_fusion_unknown_does_not_expand_union(self):
        sar = np.array([[2, 255, 2, 0, 0, 2]], np.uint8)
        optical = np.array([[255, 2, 2, 2, 0, 0]], np.uint8)
        intersection, union, agreement = m.fuse_new(sar, optical)
        np.testing.assert_array_equal(intersection, [[255, 255, 1, 0, 0, 0]])
        np.testing.assert_array_equal(union, [[255, 255, 1, 1, 0, 1]])
        np.testing.assert_array_equal(agreement, [[4, 4, 3, 2, 0, 1]])

    def write_tif(self, path, codes, grid, shift=0):
        with rasterio.open(path, 'w', driver='GTiff', width=grid['W'], height=grid['H'], count=1,
                           dtype='uint8', nodata=255, crs=grid['crs'],
                           transform=from_origin(grid['x0']+shift, grid['y1'], 10, 10)) as ds:
            ds.write(codes, 1)

    def producer_counts(self, array, family):
        bins = [int(np.count_nonzero(array == c)) for c in (0, 1, 2, 3, 255)]
        counts = m.transition_counts(bins)
        mapping = {'persistent': 'persistent_pixels', 'new_dark' if family == 'sar' else 'gain': 'new_pixels',
                   'retreat': 'retreat_pixels', 'net': 'net_pixels',
                   'valid' if family == 'sar' else 'common_valid': 'observed_pixels'}
        return {k: {'pixels': counts[v], 'projected_grid_km2': counts[v] / 10000.} for k, v in mapping.items()}

    def fixture(self, root, h=3, w=3, shift=0):
        grid = dict(crs='EPSG:32649', W=w, H=h, x0=272290., x1=272290.+w*10,
                    y1=2560770., y0=2560770.-h*10)
        gp = root / 'grid.json'
        gp.write_text(json.dumps(grid))
        patterns = {'C1': [[3, 255, 2], [3, 2, 0], [0, 1, 255]],
                    'C2': [[3, 255, 2], [3, 2, 0], [3, 1, 255]],
                    'C3': [[3, 255, 2], [3, 2, 2], [3, 1, 255]],
                    'O13': [[2, 2, 2], [0, 2, 0], [0, 1, 255]],
                    'O25': [[0, 255, 0], [3, 2, 0], [3, 1, 255]]}
        specs, arrays = {}, {}
        for label, rows in patterns.items():
            arr = np.resize(np.array(rows, np.uint8), (h, w))
            arrays[label] = arr
            name = (f'sar_2026-07-04_to_2026-07-16_{label}.tif' if label.startswith('C')
                    else f'provided_baseline_to_s2_2026-07-{label[1:]}_candidate_change.tif')
            specs[label] = root / name
            self.write_tif(specs[label], arr, grid, shift=shift if label == 'C2' else 0)
        sar = {'status': 'completed_unvalidated', 'unvalidated': True, 'noGT': True,
               'noeventfloodattribution': True, 'grid': grid, 'verified_source_commit': m.COMMIT,
               'provenance_rechecked_after_processing': True, 'audit_manifest_sha256': 'a'*64,
               'input_sha256': {'grid.json': m.sha256(gp)},
               'sar_transition': {k: self.producer_counts(arrays[k], 'sar') for k in ('C1', 'C2', 'C3')}}
        sd = root / 'sar-diagnostics.json'
        sd.write_text(json.dumps(sar))
        checked = {'status': 'passed_numerical_spatial_consistency', 'source_commit': m.COMMIT,
                   'diagnostics': {'sha256': m.sha256(sd)}, 'audit_manifest': {'sha256': 'a'*64},
                   'input_sha256': {'grid.json': m.sha256(gp)},
                   'output_sha256': {specs[k].name: m.sha256(specs[k]) for k in ('C1', 'C2', 'C3')}}
        receipt = root / 'verification.json'
        receipt.write_text(json.dumps(checked))
        baseline = {'status': 'completed_unvalidated', 'unvalidated': True, 'noGT': True,
                    'noeventfloodattribution': True, 'grid': grid,
                    'source_hashes_rechecked_after_processing': True,
                    'provenance': {'candidate_verification_receipt_sha256': m.sha256(receipt),
                                   'candidate_diagnostics_sha256': m.sha256(sd), 'audit_manifest_sha256': 'a'*64,
                                   'input_sha256': {'grid.json': m.sha256(gp)}},
                    'outputs': {date: {'file': specs[label].name, 'sha256': m.sha256(specs[label])}
                                for date, label in zip(m.DATES, ('O13', 'O25'))},
                    'transitions': {date: self.producer_counts(arrays[label], 'optical')
                                    for date, label in zip(m.DATES, ('O13', 'O25'))},
                    'doy': {'positive_histogram': {'93': 1, '94': 20, '99': 1, '151': 1}}}
        bp = root / 'baseline-report.json'
        bp.write_text(json.dumps(baseline))
        return gp, sd, receipt, bp, specs, specs['C2'], specs['O13']

    def test_end_to_end_edge_cells_scenario_keys_and_conservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            out = root / 'output'
            report = m.analyze(*args, out, cell_pixels=2)
            self.assertEqual(report['region_definition']['region_count'], 4)
            self.assertEqual(report['regional_scenario_rows'], 28)
            self.assertEqual(report['scenarios']['C2']['counts']['net_pixels'], -1)
            self.assertTrue(report['noeventfloodattribution'])
            self.assertFalse(report['validated_business_disaster_levels'])
            self.assertEqual(report['baseline_temporal_context']['dominant_positive_doy'], 94)
            self.assertEqual(report['baseline_temporal_context']['conditional_days_before_2026_July13'], 100)
            with (out / 'region_scenarios.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            edge = next(r for r in rows if r['region_id'] == 'R001C001' and r['scenario'] == 'C2')
            self.assertEqual(edge['total_pixels'], '1')
            self.assertEqual(edge['coverage'], '0.0')
            self.assertEqual(edge['h1_conditional_level'], '')
            self.assertEqual(json.loads(edge['h1_possible_levels']), [0, 1])
            for scenario, metadata in report['scenarios'].items():
                self.assertEqual(sum(int(r['new_pixels']) for r in rows if r['scenario'] == scenario), metadata['counts']['new_pixels'])
                self.assertEqual(sum(int(r['total_pixels']) for r in rows if r['scenario'] == scenario), 9)
            fusion_row = next(r for r in rows if r['scenario'] == 'fusion_union')
            self.assertEqual(fusion_row['net_pixels'], '')
            self.assertEqual(fusion_row['scenario_metric'], 'new_candidate_evidence_union')
            with rasterio.open(out / 'fusion_new_union.tif') as ds:
                self.assertEqual(int(ds.read(1)[0, 1]), 255)
                self.assertEqual(ds.nodata, 255)
                self.assertEqual(ds.tags()['status'], 'completed_unvalidated')
            with self.assertRaisesRegex(ValueError, 'must be new'):
                m.analyze(*args, out, cell_pixels=2)

    def test_processing_splits_large_cells_at128_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root, h=259, w=3)
            report = m.analyze(*args, root / 'output', cell_pixels=200)
            self.assertEqual(report['region_definition']['region_count'], 2)
            self.assertEqual(report['grid_pixels'], 777)
            for scenario in report['scenarios'].values():
                self.assertEqual(scenario['counts']['total_pixels'], 777)

    def test_input_pixel_tamper_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            with rasterio.open(args[4]['C2'], 'r+') as ds:
                values = ds.read(1)
                values[0, 0] = 0
                ds.write(values, 1)
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                m.analyze(*args, root / 'no-output')
            self.assertFalse((root / 'no-output').exists())

    def test_affine_rejected_even_if_receipts_match_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root, shift=5)
            with self.assertRaisesRegex(ValueError, 'affine mismatch'):
                m.analyze(*args, root / 'no-output')
            self.assertFalse((root / 'no-output').exists())

    def test_failed_candidate_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            receipt = json.loads(args[2].read_text())
            receipt['status'] = 'failed'
            args[2].write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'verification must have passed'):
                m.analyze(*args, root / 'no-output')
            self.assertFalse((root / 'no-output').exists())

    def test_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.json'
            for text in ('{"v": NaN}', '{"v": Infinity}', '{"v": 1e309}'):
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                    m.load_json(path)

    def test_run_time_receipt_change_no_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            original = m.fuse_new
            changed = False
            def wrapped(*values):
                nonlocal changed
                result = original(*values)
                if not changed:
                    baseline = json.loads(args[3].read_text())
                    baseline['unrelated_changed_during_processing'] = True
                    args[3].write_text(json.dumps(baseline))
                    changed = True
                return result
            with patch.object(m, 'fuse_new', side_effect=wrapped):
                with self.assertRaisesRegex(ValueError, 'changed during aggregation'):
                    m.analyze(*args, root / 'incomplete')
            self.assertFalse((root / 'incomplete' / 'report.json').exists())


if __name__ == '__main__':
    unittest.main()

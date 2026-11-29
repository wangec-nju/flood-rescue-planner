"""Supplemental adapter tests use temporary synthetic rasters and source receipts."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('supp_q23', ROOT / 'tools/assess_hengzhou_supplemental_q23.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class SupplementalTests(unittest.TestCase):
    def fixture(self, root, shift=0, bad_code=False, wrong_count=False):
        grid = {'crs': 'EPSG:32649', 'W': 101, 'H': 101, 'x0': 272290., 'x1': 273300.,
                'y1': 2560770., 'y0': 2559760.}
        grid_path = root / 'grid.json'
        grid_path.write_text(json.dumps(grid))
        origin = root / 'synthetic-origin.dat'
        origin.write_bytes(b'original synthetic image evidence')
        paths, outputs = {}, {}
        for label, base in [('J03_J10', 'jul03'), ('PROVIDED_J10', 'provided')]:
            path = root / f'change_{base}_to_2026-07-10.tif'
            values = np.zeros((101, 101), np.uint8)
            values[0, :3] = [3, 3, 2]
            values[100, 0] = 1
            values[100, 100] = 255
            if bad_code:
                values[1, 1] = 4
            with rasterio.open(path, 'w', driver='GTiff', width=101, height=101, count=1,
                               dtype='uint8', nodata=255, crs=grid['crs'],
                               transform=from_origin(grid['x0'] + shift, grid['y1'], 10, 10)) as ds:
                ds.write(values, 1)
            dry, persist, gain, retreat, unknown = [int((values == c).sum()) for c in (0, 1, 2, 3, 255)]
            counts = dict(dry=dry, persistent=persist, gain=gain, retreat=retreat, unknown=unknown,
                          common_valid=dry + persist + gain + retreat, net=gain-retreat)
            if wrong_count:
                counts['gain'] += 1
            paths[label] = path
            outputs[path.name] = {'path': str(path.resolve()), 'sha256': m.Q23.sha256(path), 'counts': counts,
                                  'baseline': '2026-07-03' if base == 'jul03' else 'provided_composite',
                                  'later': '2026-07-10'}
        report = {'status': 'completed_unvalidated', 'noGT': True, 'noeventfloodattribution': True,
                  'grid': grid, 'provenance': {'inputs': [{'path': str(origin.resolve()), 'sha256': m.Q23.sha256(origin)}],
                                            'tool_sha256': 'producer-test-only'}, 'outputs': outputs,
                  'baseline_sensitivity': {'scope': 'shared-domain synthetic example'}}
        report_path = root / 'source-report.json'
        report_path.write_text(json.dumps(report))
        return grid_path, report_path, paths, origin

    def test_standard_interface_true_edges_negative_net_and_q4_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid, source, paths, _ = self.fixture(root)
            out = root / 'q23'
            report = m.analyze(grid, source, paths, out)
            self.assertEqual(report['region_definition']['region_count'], 4)
            self.assertEqual(report['regional_scenario_rows'], 8)
            self.assertEqual(report['scenarios']['J03_J10']['counts']['net_pixels'], -1)
            self.assertEqual(report['scenarios']['J03_J10']['family'], 'supplemental_optical')
            self.assertNotIn('source_commit', report['provenance'])
            self.assertEqual(report['scenarios']['J03_J10']['baseline'], '2026-07-03')
            with (out / 'region_scenarios.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            last = next(r for r in rows if r['region_id'] == 'R001C001' and r['scenario'] == 'J03_J10')
            self.assertEqual(last['total_pixels'], '1')
            self.assertEqual(last['coverage'], '0.0')
            self.assertEqual(last['h1_conditional_level'], '')
            self.assertEqual(json.loads(last['h1_possible_levels']), [0, 1])
            self.assertEqual(sum(int(r['total_pixels']) for r in rows if r['scenario'] == 'J03_J10'), 10201)
            # Import unchanged Q4 solely to prove the standard consumer accepts the adapter.
            qspec = importlib.util.spec_from_file_location('q4_consumer_test', ROOT / 'tools/assess_hengzhou_q4.py')
            q4 = importlib.util.module_from_spec(qspec)
            with patch.dict(sys.modules, {'flood_assessment_core': m.Q23.CORE}):
                qspec.loader.exec_module(q4)
            records, units, _ = q4.load_q23(out)
            self.assertEqual(len(records), 8)
            self.assertEqual(len(units), 4)
            self.assertTrue(any(r['net_observed_area_m2'] < 0 for r in records))
            with self.assertRaisesRegex(ValueError, 'no overwrite'):
                m.analyze(grid, source, paths, out)

    def test_transition_tamper_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid, source, paths, _ = self.fixture(root)
            with rasterio.open(paths['J03_J10'], 'r+') as ds:
                a = ds.read(1)
                a[0, 0] = 0
                ds.write(a, 1)
            with self.assertRaisesRegex(ValueError, 'transition SHA mismatch'):
                m.analyze(grid, source, paths, root / 'no-output')
            self.assertFalse((root / 'no-output').exists())

    def test_original_source_tamper_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid, source, paths, origin = self.fixture(root)
            origin.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Original supplemental input hash mismatch'):
                m.analyze(grid, source, paths, root / 'no-output')

    def test_wrong_geometry_counts_or_codes_fail_before_output(self):
        for kwargs, pattern in [({'shift': 5}, 'affine mismatch'), ({'bad_code': True}, 'Invalid transition code'),
                                ({'wrong_count': True}, 'producer count mismatch')]:
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                grid, source, paths, _ = self.fixture(root, **kwargs)
                with self.assertRaisesRegex(ValueError, pattern):
                    m.analyze(grid, source, paths, root / 'no-output')
                self.assertFalse((root / 'no-output').exists())

    def test_incomplete_status_and_reserved_legacy_identity_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid, source, paths, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'reserved legacy identity'):
                m.analyze(grid, source, {'C2': paths['J03_J10']}, root / 'no-output')
            doc = json.loads(source.read_text())
            doc['status'] = 'running'
            source.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'must be complete'):
                m.analyze(grid, source, paths, root / 'no-output')

    def test_run_time_change_fails_before_writing_deliverables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid, source, paths, _ = self.fixture(root)
            original = m.Q23.stripe_hist
            changed = False
            def wrapped(*args):
                nonlocal changed
                result = original(*args)
                if not changed:
                    doc = json.loads(source.read_text())
                    doc['changed'] = True
                    source.write_text(json.dumps(doc))
                    changed = True
                return result
            with patch.object(m.Q23, 'stripe_hist', side_effect=wrapped):
                with self.assertRaisesRegex(ValueError, 'changed during aggregation'):
                    m.analyze(grid, source, paths, root / 'no-output')
            self.assertFalse((root / 'no-output').exists())


if __name__ == '__main__':
    unittest.main()

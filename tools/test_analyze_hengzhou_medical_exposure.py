"""Medical-point known-only overlap counterexamples on synthetic rasters."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin

from analyze_hengzhou_medical_exposure import (analyze, gcj_forward, gcj_inverse,
    locate_facilities, medical_group, read_csv, region_id, sample_points, summarize, write_csv)


class MedicalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.grid = {'crs': 'EPSG:32649', 'x0': 500000., 'x1': 502000.,
                     'y0': 2498000., 'y1': 2500000., 'W': 200, 'H': 200}
        self.path = self.root / 'map.tif'
        with rasterio.open(self.path, 'w', driver='GTiff', width=2, height=2, count=1, dtype='uint8',
                           crs='EPSG:32649', transform=from_origin(500000, 2500000, 10, 10), nodata=255) as ds:
            ds.write(np.array([[2, 0], [255, 1]], dtype=np.uint8), 1)
        self.point = {'facility_id': 'h1', 'name': 'synthetic hospital', 'type': '综合医院',
                      'medical_group': 'explicit_hospital', 'x': 500005., 'y': 2499995.,
                      'geometry_status': 'synthetic_verified', 'coordinate_verified': True}

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, point=None, kind='transition', scope='new_extent'):
        with rasterio.open(self.path) as ds:
            return sample_points(ds, [point or self.point], self.grid, 'test', kind, scope)

    def test_gcj_never_silently_treated_as_wgs84(self):
        row = {'facility_id': 'gcj', 'type': '综合医院', 'longitude_source': '109.276320',
               'latitude_source': '22.684334', 'coordinate_system': 'GCJ-02', 'coordinate_source_url': 'test source'}
        strict = locate_facilities([row], self.grid)[0]
        self.assertIsNone(strict['x'])
        self.assertIn('not_enabled', strict['location_reason'])
        approximate = locate_facilities([row], self.grid, allow_gcj=True)[0]
        self.assertIsNotNone(approximate['x'])
        self.assertFalse(approximate['coordinate_verified'])
        self.assertEqual(approximate['geometry_status'], 'approximate_GCJ02_inverse_not_verified')
        x, y = gcj_inverse(109.276320, 22.684334)
        xx, yy = gcj_forward(x, y)
        self.assertAlmostEqual(xx, 109.276320, places=9)
        self.assertAlmostEqual(yy, 22.684334, places=9)

    def test_missing_crs_source_coordinates_and_duplicate_ids(self):
        base = {'facility_id': 'u', 'longitude_source': '109', 'latitude_source': '22', 'coordinate_source_url': 'test'}
        self.assertIsNone(locate_facilities([base], self.grid)[0]['x'])
        base['coordinate_system'] = 'EPSG:4326'; del base['coordinate_source_url']
        self.assertEqual(locate_facilities([base], self.grid)[0]['location_reason'], 'coordinate_source_missing')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            locate_facilities([base, base], self.grid)

    def test_declared_types_do_not_turn_health_centers_into_hospitals(self):
        self.assertEqual(medical_group('综合医院'), 'explicit_hospital')
        for label in ('乡镇卫生院', '妇幼保健院', '卫生院医疗点', '诊所', 'unknown'):
            self.assertNotEqual(medical_group(label), 'explicit_hospital')

    def test_boundary_offsets_missing_and_unknown_not_negative(self):
        rows = self.rows()
        base = next(r for r in rows if r['dr'] == r['dc'] == 0)
        self.assertTrue(base['candidate_hit'])
        self.assertEqual(sum(r['candidate_hit'] is not None for r in rows), 3)
        self.assertEqual(sum(r['candidate_hit'] is True for r in rows), 1)
        self.assertEqual(sum(r['observation_status'] == 'outside_study_grid' for r in rows), 5)
        self.assertEqual(sum(r['observation_status'] == 'no_observation' for r in rows), 1)
        _, q4, _, sensitivity = summarize(rows, 'test', 'new_extent', 'synthetic source')
        self.assertEqual(q4[0]['value'], 1)
        self.assertEqual(q4[0]['complete'], 'false')
        self.assertEqual(sensitivity[0]['unknown_shift_count'], 6)
        self.assertFalse(sensitivity[0]['all_nine_observed_no_hit'])

    def test_persistent_water_not_new_candidate(self):
        point = dict(self.point, x=500015., y=2499985.)
        row = next(r for r in self.rows(point) if r['dr'] == r['dc'] == 0)
        self.assertEqual(row['class_code'], 1)
        self.assertFalse(row['candidate_hit'])
        row = next(r for r in self.rows(point, scope='post_water_candidate') if r['dr'] == r['dc'] == 0)
        self.assertTrue(row['candidate_hit'])

    def test_no_observation_hospital_count_is_blank_not_zero(self):
        rows = self.rows(dict(self.point, x=500005., y=2499985.))
        _, q4, _, _ = summarize(rows, 'test', 'new_extent', 'test')
        self.assertIsNone(q4[0]['value'])
        self.assertEqual(q4[0]['coverage'], 0)

    def test_single_date_water_never_written_as_q4_new_exposure(self):
        _, q4, _, _ = summarize(self.rows(scope='post_water_candidate'), 'post', 'post_water_candidate', 'test')
        self.assertEqual(q4, [])

    def test_shifted_region_membership_changes_at_one_km_boundary(self):
        point = dict(self.point, x=500995.)
        rows = self.rows(point)
        shifted = next(r for r in rows if r['dr'] == 0 and r['dc'] == 1)
        self.assertEqual(shifted['region_id_baseline'], 'R000C000')
        self.assertEqual(shifted['region_id_shifted'], 'R000C001')
        self.assertIsNone(shifted['candidate_hit'])
        self.assertEqual(shifted['observation_status'], 'outside_candidate_raster')

    def test_native_twenty_metre_pixel_offsets_recorded(self):
        with rasterio.open(self.path, 'r+') as ds:
            ds.transform = from_origin(500000, 2500000, 20, 20)
        row = next(r for r in self.rows() if r['dr'] == r['dc'] == 1)
        self.assertEqual(row['shift_x_m'], 20)
        self.assertEqual(row['shift_y_m'], -20)

    def test_fixed_ten_metre_sensitivity_on_twenty_metre_raster(self):
        with rasterio.open(self.path, 'r+') as ds:
            ds.transform = from_origin(500000, 2500000, 20, 20)
        with rasterio.open(self.path) as ds:
            rows = sample_points(ds, [self.point], self.grid, 'test', 'transition', 'new_extent', 10.)
        row = next(r for r in rows if r['dr'] == r['dc'] == 1)
        self.assertEqual((row['shift_x_m'], row['shift_y_m']), (10., -10.))
        self.assertEqual((row['sample_row'], row['sample_col']), (0, 0))
        self.assertTrue(row['candidate_hit'])

    def test_actual_cli_core_exports_incomplete_known_only(self):
        lon, lat = Transformer.from_crs('EPSG:32649', 'EPSG:4326', always_xy=True).transform(self.point['x'], self.point['y'])
        csv_path = self.root / 'medical.csv'
        write_csv(csv_path, [{'facility_id': 'h1', 'name': 'synthetic', 'type': '综合医院',
                             'longitude_source': lon, 'latitude_source': lat, 'coordinate_system': 'EPSG:4326',
                             'coordinate_source_url': 'synthetic_source', 'directory_source_urls': 'test', 'accessed_on': '2026-11-29'},
                            {'facility_id': 'clinic', 'name': 'unlocated clinic', 'type': '诊所'}])
        grid_path = self.root / 'grid.json'; grid_path.write_text(json.dumps(self.grid))
        maps = self.root / 'maps.json'; maps.write_text(json.dumps([{'scenario': 'test', 'path': str(self.path),
                                                                   'kind': 'transition', 'exposure_scope': 'new_extent'}]))
        output = self.root / 'out'
        result = analyze(csv_path, grid_path, output, maps_path=maps)
        self.assertEqual(result['inventory']['listed_entities'], 2)
        self.assertEqual(result['inventory']['located_entities'], 1)
        self.assertFalse(result['inventory']['directory_complete'])
        self.assertFalse(result['inventory']['capacity_available'])
        rows = read_csv(output / 'q4_hospital_exposures.csv')
        self.assertEqual(rows[0]['value'], '1')
        self.assertEqual(rows[0]['complete'], 'false')
        inventory = read_csv(output / 'facility_inventory.csv')
        self.assertEqual(inventory[0]['capacity_beds'], '')
        with self.assertRaisesRegex(ValueError, 'new'):
            analyze(csv_path, grid_path, output, maps_path=maps)


if __name__ == '__main__':
    unittest.main()

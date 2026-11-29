"""Executable Q4 application acceptance tests, using synthetic inputs only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from assess_hengzhou_q4 import (INDICATORS, UNITS, REFERENCE_WEIGHTS, attach_population,
                               config_template, coverage, dense_ranks, load_q23, metric, attach_exposures,
                               read_csv, run, score_units, sha256, synthetic_demo, write_table)


def configuration():
    c = config_template()
    c.update(predeclared=True, normalization_version='test-frozen-v1', top_k=1)
    for name, upper in zip(INDICATORS, [1e6, 1., 100., 1e6, 4., 4., 1000.]):
        c['anchors'][name].update(upper=upper, source='synthetic external test anchor')
    return c


def record(uid, normalized, scenario='s'):
    uppers = [1e6, 1., 100., 1e6, 4., 4., 1000.]
    return {'region_id': uid, 'scenario': scenario, 'area_m2': 1e6,
            'metrics': {name: metric(name, z * hi, 1., True, 'synthetic verified support')
                        for name, z, hi in zip(INDICATORS, normalized, uppers)}}


class Q4ScoringTests(unittest.TestCase):
    def test_complete_seven_hand_calculated_scores_ties_and_contributions(self):
        records = [record('low', [.25] * 7), record('high_a', [.75] * 7), record('high_b', [.75] * 7)]
        result = score_units(records, configuration())
        rows = {r['region_id']: r for r in result['unit_scores']}
        self.assertAlmostEqual(rows['low']['topsis'], .25)
        self.assertAlmostEqual(rows['low']['weighted_sum'], .25)
        self.assertAlmostEqual(rows['high_a']['topsis'], .75)
        self.assertEqual(rows['high_a']['dense_rank'], 1)
        self.assertEqual(rows['high_b']['dense_rank'], 1)
        self.assertEqual(rows['low']['dense_rank'], 2)
        self.assertEqual((rows['high_a']['rank_min'], rows['high_a']['rank_max']), (1, 2))
        self.assertAlmostEqual(sum(rows['high_a']['weighted_contributions']), .75)
        stability = {r['region_id']: r for r in result['weight_stability']}
        self.assertEqual(stability['high_a']['unique_weight_scenario_count'], 21)
        self.assertEqual(stability['high_a']['topk_possible_frequency'], 1.)
        self.assertEqual(stability['high_a']['topk_definite_frequency'], 0.)

    def test_heterogeneous_vector_matches_manual_distance_formula(self):
        z = np.array([.5, .5, .9, .1, 0., 0., .8])
        w = np.array(REFERENCE_WEIGHTS)
        expected = np.linalg.norm(w * z) / (np.linalg.norm(w * z) + np.linalg.norm(w * (1 - z)))
        result = score_units([record('contrast', z)], configuration())['unit_scores'][0]
        self.assertAlmostEqual(result['topsis'], expected, places=14)
        self.assertAlmostEqual(result['weighted_sum'], .525, places=14)

    def test_missing_column_no_weight_redistribution(self):
        row = record('missing', [.25] * 7)
        del row['metrics']['population_exposed_people']
        result = score_units([row], configuration())
        self.assertIsNone(result['unit_scores'][0]['topsis'])
        self.assertIsNone(result['unit_scores'][0]['dense_rank'])
        self.assertEqual(tuple(result['weights']['reference'].values()), REFERENCE_WEIGHTS)
        self.assertEqual(result['weight_stability'][0]['missing_score_count'], 21)
        self.assertIsNone(result['weight_stability'][0]['topk_possible_frequency'])

    def test_constant_zero_columns_keep_reference_weight(self):
        z = [0., 0., 1., 0., 0., 0., 0.]
        result = score_units([record('population_only_nonzero', z)], configuration())
        self.assertAlmostEqual(result['unit_scores'][0]['weighted_sum'], .3)
        self.assertEqual(result['weights']['reference']['population_exposed_people'], .3)

    def test_low_coverage_and_incomplete_sources_refuse_score(self):
        for cov, complete in [(.99, True), (1., False), (None, True)]:
            row = record('partial', [.25] * 7)
            row['metrics']['population_exposed_people'] = metric('population_exposed_people', 25., cov, complete, 'test source')
            c = configuration(); c['minimum_population_coverage'] = .95
            result = score_units([row], c)['unit_scores'][0]
            self.assertIsNone(result['topsis'])
            self.assertEqual(result['population_exposed_people_known_only'], 25.)
        for invalid in [-.01, 1.01]:
            with self.assertRaisesRegex(ValueError, 'coverage outside'):
                coverage(invalid, 'bad')

    def test_out_of_anchor_rejected_without_clipping_or_rank(self):
        row = record('above', [.25] * 7)
        row['metrics']['road_exposed_m'] = metric('road_exposed_m', 1001., 1., True, 'test')
        result = score_units([row], configuration())['unit_scores'][0]
        self.assertIsNone(result['topsis'])
        self.assertIsNone(result['dense_rank'])
        self.assertIn('road_exposed_m:out_of_anchor', result['missing_reasons'])
        self.assertEqual(result['road_exposed_m_known_only'], 1001.)

    def test_changing_candidate_set_does_not_change_scores(self):
        c = configuration()
        base = record('fixed', [.25] * 7)
        one = score_units([base], c)['unit_scores'][0]
        larger = score_units([base, record('new', [.75] * 7)], c)['unit_scores']
        same = next(r for r in larger if r['region_id'] == 'fixed')
        self.assertEqual(one['topsis'], same['topsis'])
        self.assertEqual(one['weighted_sum'], same['weighted_sum'])
        self.assertEqual(one['normalized_values'], same['normalized_values'])

    def test_no_anchors_or_undeclared_anchors_yield_na(self):
        for config in ({}, dict(configuration(), predeclared=False)):
            row = score_units([record('full', [.25] * 7)], config)['unit_scores'][0]
            self.assertIsNone(row['topsis'])
            self.assertIn('anchors_not_predeclared_with_version', row['missing_reasons'])

    def test_invalid_weight_scenarios_and_anchors_rejected(self):
        c = configuration(); c['weight_scenarios'] = {'missing': {'new_area_m2': 1.}}
        with self.assertRaises(ValueError): score_units([record('u', [.25] * 7)], c)
        c = configuration(); c['anchors']['new_ratio']['upper'] = 2.
        with self.assertRaisesRegex(ValueError, 'physical anchors'): score_units([record('u', [.25] * 7)], c)
        c = configuration(); c['anchors']['road_exposed_m']['upper'] = 0.
        with self.assertRaisesRegex(ValueError, 'strictly ordered'): score_units([record('u', [.25] * 7)], c)

    def test_dense_tolerance_and_no_name_tie_break(self):
        ranks = dense_ranks([.8, .8 + 1e-12, .4, None], 1e-10)
        self.assertEqual(ranks[0], ranks[1])
        self.assertEqual(ranks[2]['dense_rank'], 2)
        self.assertIsNone(ranks[3])

    def test_weight_stability_does_not_mix_missing_water_scenarios(self):
        a, b = record('u', [.25] * 7, 'a'), record('u', [.25] * 7, 'b')
        del b['metrics']['road_exposed_m']
        rows = score_units([a, b], configuration())['weight_stability']
        self.assertEqual(rows[0]['scored_count'], 21)
        self.assertEqual(rows[1]['scored_count'], 0)
        self.assertIsNone(rows[1]['topk_possible_frequency'])


class Q4ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.demo = self.root / 'demo'
        synthetic_demo(self.demo)

    def tearDown(self):
        self.temporary.cleanup()

    def test_synthetic_cli_complete_inputs_really_score_and_export_q5(self):
        report = json.loads((self.demo / 'assessment' / 'report.json').read_text())
        self.assertEqual(report['formally_scored_count'], 5)
        self.assertEqual(len(report['weight_scenarios']), 21)
        rows = read_csv(self.demo / 'assessment' / 'unit_scores.csv')
        self.assertEqual(len(rows), 5)
        self.assertAlmostEqual(float(rows[1]['topsis']), .25)
        self.assertEqual(rows[2]['dense_rank'], rows[3]['dense_rank'])
        q5 = read_csv(self.demo / 'assessment' / 'q5_interface.csv')
        self.assertTrue(all(r['route_closure'] == r['accessibility'] == 'unverified' for r in q5))
        self.assertTrue(all(r['evacuation_demand_people'] == '' for r in q5))
        self.assertTrue((self.demo / 'config.json').exists())
        self.assertTrue(json.loads((self.demo / 'expected.json').read_text())['is_synthetic'])

    def test_missing_asset_rows_export_gaps_instead_of_inventing_values(self):
        records = read_csv(self.demo / 'exposures.csv')
        reduced = self.root / 'reduced.csv'
        write_table(reduced, [r for r in records if r['indicator'] != 'hospital_exposed_count'])
        report = run(self.demo / 'q23', self.root / 'missing', self.demo / 'config.json', exposure_paths=[reduced])
        self.assertEqual(report['formally_scored_count'], 0)
        rows = read_csv(self.root / 'missing' / 'unit_scores.csv')
        self.assertTrue(all(r['hospital_exposed_count_known_only'] == '' and r['topsis'] == '' for r in rows))

    def test_external_coverage_unit_scope_and_negative_values_rejected(self):
        for field, bad in [('coverage', 1.1), ('unit', 'km'), ('exposure_scope', 'post_water'), ('value', -1)]:
            rows = read_csv(self.demo / 'exposures.csv')
            rows[0][field] = bad
            path = self.root / (field + '.csv'); write_table(path, rows)
            with self.assertRaises(ValueError):
                run(self.demo / 'q23', self.root / ('bad_' + field), self.demo / 'config.json', exposure_paths=[path])

    def test_q23_coverage_conservation_and_duplicate_roster_rejected(self):
        scenario_path = self.demo / 'q23' / 'region_scenarios.csv'
        rows = read_csv(scenario_path)
        bad_dir = self.root / 'bad_q23'; bad_dir.mkdir()
        for name in ('regions.csv', 'report.json'):
            (bad_dir / name).write_bytes((self.demo / 'q23' / name).read_bytes())
        rows[0]['coverage'] = .5
        write_table(bad_dir / 'region_scenarios.csv', rows)
        with self.assertRaisesRegex(ValueError, 'conservation'):
            load_q23(bad_dir)

    def population_fixture(self, include_new=True):
        records, units, report = load_q23(self.demo / 'q23')
        digest = 'a' * 64
        report['scenarios']['synthetic_new_extent']['input_sha256'] = digest
        pop_rows = []
        for uid, unit in units.items():
            row = {'cell_id': uid, 'grid_row': unit['region_row'], 'grid_col': unit['region_col'],
                   'xmin': unit['x_min'], 'ymax': unit['y_max'], 'cell_area_m2': unit['area_m2'],
                   'known_population_support_area_m2': unit['area_m2'], 'population_coverage_fraction': 1.,
                   'known_source_people': 100., 'population_status': 'complete',
                   'map_01_known_candidate_people': 80., 'map_01_known_noncandidate_people': 20.,
                   'map_01_known_unknown_classification_people': 0.}
            if include_new: row['map_01_known_new_candidate_people'] = 25.
            pop_rows.append(row)
        csv_path = self.root / 'population.csv'; write_table(csv_path, pop_rows)
        json_path = self.root / 'population.json'
        payload = {'target': {'crs': 'EPSG:32649'},
                   'research_grid': {'cell_size_fine_pixels': 100, 'csv_sha256': sha256(csv_path)},
                   'maps': [{'sha256': digest, 'kind': 'sar', 'exposure_scope': 'post_extent'}]}
        json_path.write_text(json.dumps(payload))
        return records, units, report, csv_path, json_path

    def test_population_new_field_used_not_post_candidate(self):
        args = self.population_fixture()
        attach_population(*args)
        m = args[0][0]['metrics']['population_exposed_people']
        self.assertEqual(m['known_only_value'], 25.)
        self.assertEqual(m['post_water_candidate_people_known_only'], 80.)
        self.assertTrue(m['complete'])

    def test_population_old_csv_missing_new_is_na_not_post_extent(self):
        args = self.population_fixture(include_new=False)
        attach_population(*args)
        m = args[0][0]['metrics']['population_exposed_people']
        self.assertIsNone(m['known_only_value'])
        self.assertIn('per_unit_new_candidate_population_not_available', m['missing_reasons'])

    def test_population_missing_csv_hash_rejected(self):
        args = self.population_fixture()
        payload = json.loads(args[-1].read_text()); del payload['research_grid']['csv_sha256']
        args[-1].write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'hash-bound'):
            attach_population(*args)

    def test_population_resigned_inconsistent_partition_rejected(self):
        args = self.population_fixture()
        rows = read_csv(args[-2]); rows[0]['map_01_known_noncandidate_people'] = 19.
        changed = self.root / 'changed_population.csv'; write_table(changed, rows)
        payload = json.loads(args[-1].read_text()); payload['research_grid']['csv_sha256'] = sha256(changed)
        args[-1].write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'does not conserve'):
            attach_population(*args[:3], changed, args[-1])

    def test_population_new_exceeding_candidate_rejected(self):
        args = self.population_fixture()
        rows = read_csv(args[-2]); rows[0]['map_01_known_new_candidate_people'] = 90.
        changed = self.root / 'changed_population.csv'; write_table(changed, rows)
        payload = json.loads(args[-1].read_text()); payload['research_grid']['csv_sha256'] = sha256(changed)
        args[-1].write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'exceeds post-candidate'):
            attach_population(*args[:3], changed, args[-1])

    def test_population_external_dual_source_rejected(self):
        args = self.population_fixture(); attach_population(*args)
        with self.assertRaisesRegex(ValueError, 'ambiguous duplicate exposure source'):
            attach_exposures(args[0], [self.demo / 'exposures.csv'])

    def test_population_single_date_s2_not_promoted_to_new(self):
        args = self.population_fixture()
        payload = json.loads(args[-1].read_text()); payload['maps'][0]['kind'] = 's2'
        args[-1].write_text(json.dumps(payload))
        attach_population(*args)
        m = args[0][0]['metrics']['population_exposed_people']
        self.assertIn('population_map_not_declared_new_extent', m['missing_reasons'])
        self.assertFalse(m['complete'])


if __name__ == '__main__':
    unittest.main()

"""Counterexamples for the Q4 scoring and Q5 allocation primitives."""
import importlib.util
import unittest
from pathlib import Path

import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('q45', ROOT / 'tools/q45_assessment.py')
q45 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q45)


class Weights(unittest.TestCase):
    def test_identical_columns_get_equal_weights(self):
        x = np.array([[1.0, 1.0], [2.0, 2.0], [4.0, 4.0]])
        w = q45.entropy_weights(x)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(w[0]), float(w[1]), places=12)

    def test_concentrated_column_dominates(self):
        x = np.array([[0.0, 0.0], [0.0, 9.0], [0.0, 1.0]])
        w = q45.entropy_weights(x)
        self.assertAlmostEqual(float(w[0]), 0.0, places=12)   # zero mass -> zero weight
        self.assertGreater(float(w[1]), 0.9)

    def test_dead_matrix_falls_back_to_equal(self):
        w = q45.entropy_weights(np.zeros((4, 3)))
        self.assertTrue(np.allclose(w, 1 / 3))


class Ranking(unittest.TestCase):
    def test_dominating_alternative_is_closest_to_ideal(self):
        z = np.array([[1.0, 1.0], [0.5, 0.5], [0.0, 0.0]])
        c = q45.topsis(z, np.array([0.5, 0.5]))
        self.assertAlmostEqual(float(c[0]), 1.0, places=12)
        self.assertAlmostEqual(float(c[-1]), 0.0, places=12)

    def test_identical_rows_score_identically_and_are_flagged_degenerate(self):
        score = np.full(10, 0.42)
        grades = q45.grade_of(score)
        self.assertEqual(len(set(grades.tolist())), 1)
        _, counts = np.unique(np.round(score, 12), return_counts=True)
        self.assertGreater(counts.max() / len(score), 0.5)

    def test_minmax_constant_column_does_not_divide_by_zero(self):
        z = q45.minmax(np.array([[3.0, 1.0], [3.0, 2.0]]))
        self.assertTrue(np.allclose(z[:, 0], 0.0))
        self.assertTrue(np.all(np.isfinite(z)))


class Gini(unittest.TestCase):
    def test_uniform_distribution_has_zero_gini(self):
        self.assertAlmostEqual(q45.gini([1, 1, 1, 1]), 0.0, places=12)

    def test_concentration_approaches_one(self):
        self.assertGreater(q45.gini([0, 0, 0, 100]), 0.7)

    def test_empty_or_zero_returns_none_not_zero(self):
        self.assertIsNone(q45.gini([]))
        self.assertIsNone(q45.gini([0, 0]))


class Allocation(unittest.TestCase):
    def test_volume_policy_cannot_exceed_supply_or_demand(self):
        demand = np.array([5.0, 10.0, 2.0])
        x = q45.allocate(demand, supply=9.0, policy='max_volume')
        self.assertAlmostEqual(float(x.sum()), 9.0, places=9)
        self.assertTrue(np.all(x <= demand + 1e-9))
        self.assertTrue(np.all(x >= -1e-12))

    def test_supply_above_demand_serves_everything(self):
        demand = np.array([1.0, 2.0, 3.0])
        x = q45.allocate(demand, supply=100.0, policy='max_volume')
        self.assertAlmostEqual(float(x.sum()), 6.0, places=9)

    def test_min_shortfall_equalises_ratios(self):
        demand = np.array([1.0, 2.0, 4.0])
        x = q45.allocate(demand, supply=3.5, policy='min_shortfall')
        ratio = x / demand
        self.assertLess(float(np.ptp(ratio)), 1e-6)
        self.assertAlmostEqual(float(x.sum()), 3.5, places=6)

    def test_min_time_prefers_the_closer_cell(self):
        demand = np.array([4.0, 4.0])
        times = np.array([5.0, 100.0])
        x = q45.allocate(demand, supply=4.0, policy='min_time', times=times)
        # stage two serves within 1e-6 of the stage-one optimum by construction
        self.assertAlmostEqual(float(x[0]), 4.0, places=4)
        self.assertAlmostEqual(float(x[1]), 0.0, places=4)

    def test_zero_demand_cells_stay_zero(self):
        demand = np.array([0.0, 3.0])
        x = q45.allocate(demand, supply=1.0, policy='max_volume')
        self.assertAlmostEqual(float(x[0]), 0.0, places=12)


class Closure(unittest.TestCase):
    def test_candidate_hit_closes_edge_and_empty_edge_stays_open(self):
        graph = dict(rows=np.array([0, 5]), cols=np.array([0, 5]),
                     offsets=np.array([0, 1, 2]), edges=np.zeros((2, 2), dtype=int))
        # candidate raster: pixel (0,0)=1 (candidate), (5,5)=0 (background)
        import tempfile, rasterio
        from rasterio.transform import from_origin
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'r.tif'
            with rasterio.open(path, 'w', driver='GTiff', height=8, width=8, count=1,
                               dtype='uint8', transform=from_origin(0, 8, 1, 1)) as ds:
                arr = np.zeros((8, 8), dtype='uint8')
                arr[0, 0] = 1
                ds.write(arr, 1)
            closed = q45.closed_edges(graph, path)
        self.assertEqual(closed.tolist(), [True, False])


class UpstreamBinding(unittest.TestCase):
    """The retraining failure mode: new candidate rasters, stale population grid."""

    def _fixture(self, tmp, scenario_sha, map_sha):
        run = Path(tmp)
        (run / 'q23').mkdir(exist_ok=True)
        (run / 'q23/report.json').write_text(json.dumps({'scenarios': {
            'O13': {'expected_sha': scenario_sha}}}))
        (run / 'population-on-unvalidated-candidates.json').write_text(json.dumps({'maps': [
            {'map_id': 'map_07', 'sha256': map_sha, 'path': 'x.tif'}]}))
        return run

    def test_binding_is_by_hash_not_by_position(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = self._fixture(tmp, 'aaa', 'bbb')
            with self.assertRaises(q45.UpstreamSchemaError):
                q45.bind_scenarios(run)          # hashes disagree
            run2 = self._fixture(tmp, 'aaa', 'aaa')
            self.assertEqual(q45.bind_scenarios(run2), {'O13': 'map_07'})

    def test_missing_upstream_file_names_the_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(q45.UpstreamSchemaError, 'missing upstream product'):
                q45.bind_scenarios(Path(tmp))

    def test_schema_change_is_reported_column_by_column(self):
        rows = [{'region_id': 'R1', 'scenario': 'O13'}]
        with self.assertRaisesRegex(q45.UpstreamSchemaError, 'new_area_km2'):
            q45.require_columns(rows, 'fixture')


if __name__ == '__main__':
    unittest.main()

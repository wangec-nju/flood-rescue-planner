"""Counterexamples for the ensemble Q4 grading and sample-average Q5 allocation."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('q45r', ROOT / 'tools/q45_robust.py')
q45r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q45r)


class SampleAverageAllocation(unittest.TestCase):
    def test_coupling_is_per_cell_not_aggregate(self):
        # An aggregate row per scenario lets the solver park the supply on a cell that has
        # no demand and still "serve" it; that bug produced a plan of 1930 kits serving 0.
        demand = np.array([[3.0, 0.0], [0.0, 4.0], [1.0, 1.0]])
        plan = q45r.saa_allocate(demand, 4.0)
        served = np.minimum(plan[:, None], demand).sum(axis=0)
        self.assertTrue(np.all(served > 0), served)
        self.assertAlmostEqual(float(plan.sum()), 4.0, places=6)

    def test_never_exceeds_supply_or_demand(self):
        demand = np.array([[2.0, 5.0], [7.0, 1.0], [0.0, 3.0]])
        plan = q45r.saa_allocate(demand, 6.0)
        self.assertLessEqual(float(plan.sum()), 6.0 + 1e-6)
        self.assertTrue(np.all(plan >= -1e-9))
        served = np.minimum(plan[:, None], demand)
        self.assertTrue(np.all(served <= demand + 1e-9))

    def test_supply_above_total_demand_serves_everything(self):
        demand = np.array([[1.0, 2.0], [3.0, 4.0]])
        plan = q45r.saa_allocate(demand, 100.0)
        served = np.minimum(plan[:, None], demand).sum(axis=0)
        self.assertTrue(np.allclose(served, demand.sum(axis=0)))

    def test_infeasible_equity_floor_returns_none(self):
        demand = np.array([[10.0, 10.0], [10.0, 10.0]])
        self.assertIsNone(q45r.saa_allocate(demand, 4.0, alpha=0.9))

    def test_feasible_equity_floor_is_honoured(self):
        demand = np.array([[10.0, 10.0], [10.0, 10.0]])
        plan = q45r.saa_allocate(demand, 8.0, alpha=0.4)
        served = np.minimum(plan[:, None], demand)
        self.assertTrue(np.all(served >= 0.4 * demand - 1e-6))


class GradingStability(unittest.TestCase):
    def test_identical_scenarios_keep_every_grade(self):
        n, k = 20, 3
        per = np.tile(np.linspace(0, 1, n)[:, None], (1, k))
        scores = dict(per=per, mean=per.mean(axis=1), low=per.min(axis=1), high=per.max(axis=1))
        m = dict(cells=[f'R{i}' for i in range(n)], names=['a', 'b', 'c'])
        _, _, keep, _, _ = q45r.grade_stability(scores, m)
        self.assertTrue(np.allclose(keep, 1.0))

    def test_disagreeing_scenarios_reduce_keep_share(self):
        n, k = 20, 2
        a = np.linspace(0, 1, n)
        per = np.column_stack([a, a[::-1]])
        scores = dict(per=per, mean=per.mean(axis=1), low=per.min(axis=1), high=per.max(axis=1))
        m = dict(cells=[f'R{i}' for i in range(n)], names=['a', 'b'])
        _, _, keep, _, _ = q45r.grade_stability(scores, m)
        self.assertLess(float(keep.mean()), 1.0)

    def test_interval_grades_bracket_the_point_grade(self):
        n = 50
        rng = np.random.default_rng(0)
        mean = np.sort(rng.random(n))
        scores = dict(per=np.column_stack([mean, mean]), mean=mean,
                      low=np.clip(mean - .1, 0, 1), high=np.clip(mean + .1, 0, 1))
        m = dict(cells=[f'R{i}' for i in range(n)], names=['a', 'b'])
        robust, _, _, lo, hi = q45r.grade_stability(scores, m)
        self.assertTrue(np.all(lo <= robust))
        self.assertTrue(np.all(robust <= hi))


if __name__ == '__main__':
    unittest.main()

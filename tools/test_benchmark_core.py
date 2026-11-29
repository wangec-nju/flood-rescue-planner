"""Numerical evaluator tests; these tiny arrays are not experimental data."""
import copy
import unittest

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import from_origin

import benchmark_core as core


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"chips": [
            {"chip": f"chip-{index}", "event": f"event-{index}",
             "split": split, "files": {"S1Hand": {}, "LabelHand": {}}}
            for index, split in enumerate(("train", "val", "test"))
        ]}

    def test_accepts_disjoint_events(self):
        core.validate_manifest(self.manifest)

    def test_rejects_event_leakage(self):
        bad = copy.deepcopy(self.manifest)
        bad["chips"][2]["event"] = bad["chips"][0]["event"]
        with self.assertRaisesRegex(AssertionError, "event leakage"):
            core.validate_manifest(bad)

    def test_rejects_duplicate_chip(self):
        bad = copy.deepcopy(self.manifest)
        bad["chips"][2]["chip"] = bad["chips"][0]["chip"]
        with self.assertRaisesRegex(AssertionError, "duplicate chip"):
            core.validate_manifest(bad)

    def test_rejects_each_empty_split(self):
        for split in ("train", "val", "test"):
            with self.subTest(split=split):
                bad = {"chips": [row for row in self.manifest["chips"]
                                 if row["split"] != split]}
                with self.assertRaisesRegex(AssertionError, "empty split"):
                    core.validate_manifest(bad)

    def test_rejects_empty_population(self):
        with self.assertRaisesRegex(AssertionError, "empty population"):
            core.validate_manifest({"chips": []})


class EvaluationTests(unittest.TestCase):
    def test_confusion_excludes_invalid_and_decomposes_area(self):
        y = np.array([[1, 0, 1], [0, -1, 1]])
        pred = np.array([[True, True, False], [False, True, False]])
        valid = np.array([[True, True, True], [True, True, False]])
        area = np.array([[2., 3., 5.], [7., 1000., 2000.]])
        counts = core.confusion(y, pred, valid, area)
        np.testing.assert_array_equal(counts, [2., 3., 5., 7.])
        result = core.metrics(counts)
        self.assertAlmostEqual(result["f1"], 1 / 3)
        self.assertAlmostEqual(result["iou"], 1 / 5)
        self.assertAlmostEqual(result["bias_km2"], -2e-6)
        self.assertAlmostEqual(result["quantity_km2"], 2e-6)
        self.assertAlmostEqual(result["allocation_km2"], 6e-6)
        self.assertAlmostEqual(result["quantity_km2"] + result["allocation_km2"],
                               (counts[1] + counts[2]) / 1e6)
        self.assertAlmostEqual(result["evaluated_km2"], 17e-6)

    def test_empty_water_metrics_are_undefined(self):
        result = core.metrics(np.array([0., 0., 0., 10.]))
        self.assertIsNone(result["f1"])
        self.assertIsNone(result["iou"])

    def test_threshold_counts_match_direct_inclusive_predictions(self):
        # Equality, repeated thresholds, extremes, -1 labels, and masked scores.
        scores = np.array([[-3., -2., -1., 0.], [0., 1., 2., 3.]])
        y = np.array([[0, 1, 0, 1], [0, 1, -1, 1]])
        valid = np.array([[True, True, True, True], [True, True, False, False]])
        area = np.array([[1., 2., 3., 4.], [5., 6., 700., 800.]])
        thresholds = np.array([-4., -2., 0., 0., 1., 4.])
        expected = np.stack([core.confusion(y, scores >= t, valid, area)
                             for t in thresholds])
        actual = core.threshold_counts(scores, y, valid, area, thresholds)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        # At t=0, both water values 0 and 1 must count as positive.
        self.assertEqual(actual[2, 0], 10.)

    def test_threshold_counts_reject_nonfinite_valid_scores(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(score=bad):
                with self.assertRaisesRegex(ValueError, "nonfinite score"):
                    core.threshold_counts(np.array([bad, 0.]), np.array([1, 0]),
                                          np.ones(2, dtype=bool), np.ones(2), np.array([0.]))

    def test_threshold_counts_reject_bad_threshold_grids(self):
        for thresholds in ([1., -1.], [0., np.nan], [0., np.inf], [], [[0.]]):
            with self.subTest(thresholds=thresholds):
                with self.assertRaisesRegex(ValueError, "thresholds must be finite and sorted"):
                    core.threshold_counts(np.array([0., 1.]), np.array([0, 1]),
                                          np.ones(2, dtype=bool), np.ones(2), np.array(thresholds))

    def test_threshold_counts_reject_invalid_labels_in_domain(self):
        for bad in (-1, 2):
            with self.subTest(label=bad):
                with self.assertRaisesRegex(ValueError, "invalid label"):
                    core.threshold_counts(np.array([0., 1.]), np.array([0, bad]),
                                          np.ones(2, dtype=bool), np.ones(2), np.array([0.]))

    def test_threshold_counts_ignore_invalid_scores_outside_domain(self):
        result = core.threshold_counts(np.array([np.nan, 1.]), np.array([-1, 1]),
                                       np.array([False, True]), np.array([999., 2.]),
                                       np.array([1.]))
        np.testing.assert_array_equal(result, [[2., 0., 0., 0.]])


class SarFeatureTests(unittest.TestCase):
    def test_lee_keeps_constant_negative_db_and_nodata(self):
        image = np.stack([np.full((5, 5), -10.), np.full((5, 5), -20.)])
        mask = np.ones((5, 5), dtype=bool)
        mask[0, 0] = False
        mask[2, 2] = False
        image[:, ~mask] = np.nan
        np.testing.assert_array_equal(core.input_valid(image), mask)
        filtered = core.lee(image, mask, size=3)
        np.testing.assert_allclose(filtered[:, mask], image[:, mask], atol=1e-10)
        self.assertTrue(np.isnan(filtered[:, ~mask]).all())
        self.assertTrue(np.isfinite(filtered[:, mask]).all())

    def test_lee_averages_power_not_db(self):
        image = np.full((1, 3, 3), -20.)
        image[0, 1, 1] = -10.
        # Very low ENL makes estimated signal variance zero in this patch.
        filtered = core.lee(image, np.ones((3, 3), dtype=bool), size=3, enl=.01)
        expected = 10 * np.log10((8 * .01 + .1) / 9)
        self.assertAlmostEqual(filtered[0, 1, 1], expected, places=10)
        self.assertGreater(abs(filtered[0, 1, 1] - image.mean()), 1.)

    def test_local_stats_ignore_invalid_values(self):
        mask = np.ones((3, 3), dtype=bool)
        mask[1, 1] = False
        for invalid in (np.nan, np.inf, -1e12):
            with self.subTest(invalid=invalid):
                x = np.arange(1., 10.).reshape(3, 3)
                x[1, 1] = invalid
                mean, variance, support = core.local_stats(x, mask, size=3)
                expected = np.array([1., 2., 3., 4., 6., 7., 8., 9.])
                self.assertAlmostEqual(mean[1, 1], expected.mean())
                self.assertAlmostEqual(variance[1, 1], expected.var())
                self.assertAlmostEqual(support[1, 1], 8 / 9)
                self.assertTrue(np.isfinite(mean).all())
                self.assertTrue(np.isfinite(variance).all())

    def test_no_support_and_all_nodata_remain_identifiable(self):
        image = np.full((2, 3, 3), np.nan)
        mask = np.zeros((3, 3), dtype=bool)
        _, _, support = core.local_stats(image[0], mask, 3)
        np.testing.assert_array_equal(support, np.zeros((3, 3)))
        self.assertTrue(np.isnan(core.lee(image, mask, size=3)).all())


class PixelAreaTests(unittest.TestCase):
    def test_geographic_area_varies_with_latitude(self):
        crs = CRS.from_epsg(4326)
        equator = core.pixel_areas(from_origin(10, .01, .01, .01), crs, 2, 3)
        north = core.pixel_areas(from_origin(10, 60.01, .01, .01), crs, 2, 3)
        self.assertEqual(equator.shape, (2, 3))
        self.assertTrue(np.all(equator > 0))
        self.assertTrue(np.all(north > 0))
        # A .01-degree equatorial cell is about 1.23 km2, not .0001 m2.
        self.assertGreater(equator[0, 0], 1.2e6)
        self.assertLess(equator[0, 0], 1.3e6)
        ratio = north[0, 0] / equator[0, 0]
        self.assertGreater(ratio, .49)
        self.assertLess(ratio, .52)
        self.assertLess(north[0, 0], north[1, 0])
        np.testing.assert_array_equal(north[:, 0], north[:, 2])
        self.assertAlmostEqual(equator[0, 0], equator[1, 0], places=5)


if __name__ == "__main__":
    unittest.main()

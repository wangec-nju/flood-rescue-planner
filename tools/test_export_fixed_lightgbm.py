"""Fixed-choice evidence and threshold tests. No training or label-array reads."""
import copy
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import export_fixed_lightgbm as pack

ROOT = Path(__file__).resolve().parents[1]
BANK = 'results/attachment1-search/banks/complete-base.json'
VERIFIED = 'results/attachment1-search/complete-base-verification.json'
SELECTION = 'results/attachment1-search/base-inner-selection.json'


class FixedTreeTests(unittest.TestCase):
    def context(self):
        return pack.validate_evidence(BANK, VERIFIED, SELECTION, ROOT)

    def test_actual_source_evidence_is_input_array_free(self):
        with patch.object(np, 'load', side_effect=AssertionError('array load forbidden during evidence validation')):
            ctx = self.context()
        self.assertEqual(set(ctx['weights']), {'east', 'west'})
        self.assertEqual(ctx['choice']['refit_inner_thresholds'], {'east': .72, 'west': .72})
        self.assertEqual(ctx['config']['features'], 'multiscale')

    def test_wrong_scope_threshold_missing_expert_or_model_sha_rejected(self):
        original = pack.metadata
        cases = ('scope', 'threshold', 'missing-expert', 'wrong-weight', 'wrong-config', 'selection-bank')
        for case in cases:
            def altered(path):
                value = original(path)
                if case == 'scope' and path.name == 'complete-base-verification.json':
                    value['scope'] = 'independent-supervision-full-domain-OOF-boolean-recomputation'
                if case == 'threshold' and path.name == 'base-inner-selection.json':
                    next(r for r in value['branches']['final']['ranking'] if r['candidate_id'] == pack.CANDIDATE)['refit_inner_thresholds']['east'] = .71
                if path.name == 'training.json':
                    if case == 'missing-expert': value['models'].pop('west')
                    if case == 'wrong-weight': value['models']['east']['sha256'] = '0'*64
                    if case == 'wrong-config': value['config']['negative_weight'] = 1
                if case == 'selection-bank' and path.name == 'base-inner-selection.json':
                    value['sealed_bank_sha256'] = '0'*64
                return value
            with self.subTest(case=case), patch.object(pack, 'metadata', side_effect=altered), self.assertRaises(ValueError):
                self.context()

    def test_float64_threshold_and_invalid_contract(self):
        module = types.ModuleType('isolated_runtime_test')
        module.__file__ = str(ROOT/'tools'/'infer.py')
        old = sys.path[:]
        try:
            exec(pack.RUNTIME, module.__dict__)
        finally:
            sys.path[:] = old
        score = np.array([np.float32(.7), np.float32(.72), np.nan], dtype=np.float32)
        mask = np.array([True, True, False])
        # .7 rounds downward in float32: this falsifies float32 threshold casting.
        np.testing.assert_array_equal(module.threshold_probability(score, mask, .7), [False, True, False])
        np.testing.assert_array_equal(module.threshold_probability(score, mask, .72), [False, True, False])
        with self.assertRaises(ValueError):
            module.threshold_probability(score, np.ones(3, dtype=bool), .72)
        with patch.dict(sys.modules, {'numeric': types.SimpleNamespace(predict_input=None)}), self.assertRaises(ValueError):
            module.predict({}, np.zeros((5, 256, 256), dtype=np.float32), np.ones((256, 256), dtype=bool), 'Hengzhou')

    def test_existing_output_refused_and_evidence_not_outer_certification(self):
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            pack.write_package({'root': ROOT}, ROOT/'results')
        self.assertIn('NOT an independently validated outer-fold', pack.README)
        self.assertIn('UNCALIBRATED', pack.README)
        self.assertIn('横州', pack.README)
        self.assertIn('user-fixed-lightgbm-portable-v1', pack.RUNTIME)


if __name__ == '__main__':
    unittest.main(verbosity=2)

"""Synthetic evaluator-output integration and independent full-metric mutations."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import evaluate_supervision_full as evaluator
import predict_supervision_full as full
import verify_supervision_full as verifier
from test_evaluate_supervision_full import index_fixture, write_json
from search_protocol_checker import ROOT, sha


class IndependentSupervisionFullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='independent-supervision-full-')
        cls.root = Path(cls.temp.name)
        ctx, ip, index = index_fixture(cls.root)
        cls.context, cls.index_path = ctx, ip
        # Include a real final branch in the synthetic evaluator output; it must
        # stay separate from the three OOF folds, even when the same model wins.
        final = copy.deepcopy(ctx['selection']['branches']['1'])
        final['branch'] = 'final'
        ctx['selection']['branches']['final'] = final
        write_json(ctx['selection_path'], ctx['selection'])
        ctx['selection_sha256'] = sha(ctx['selection_path'])
        ta = json.loads((cls.root/'tree-admission.json').read_text())
        na = json.loads((cls.root/'neural-admission.json').read_text())
        ctx['union'] = full.plan(ctx['bank'],ctx['selection'],ctx['p'],ctx['bank_sha256'],ctx['binding'],ta,na)
        ctx['specs'] = {name:full.resources(entry,ctx['bank'],ctx['p'],ctx['f'],ctx['binding'],ta,na,cls.root) for name,entry in ctx['union'].items()}
        index['selection_sha256'] = ctx['selection_sha256']
        index['branch_admissions']['final'] = sorted(final['admission_proposals']['full_pixel_finalists'])
        for model in full.topological_models(ctx['union']):
            info = index['models'][model]
            rp = cls.root/info['receipt_path']
            receipt = json.loads(rp.read_text())
            receipt['binding']['selection_sha256'] = ctx['selection_sha256']
            receipt['binding'].update({k:ctx['union'][model][k] for k in ('branch_admissions','dependency_branches','dependency_only')})
            dependencies = dict(ctx['specs'][model]['dependencies'])
            if ctx['specs'][model]['kind'] == 'ensemble':
                for member in ctx['specs'][model]['components']:
                    other = index['models'][member['model_id']]
                    dependencies[other['scores_path']] = other['scores_sha256']
                    dependencies[other['receipt_path']] = other['receipt_sha256']
            receipt['binding']['model_dependencies'] = dependencies
            write_json(rp,receipt)
            info['receipt_sha256'] = sha(rp)
        write_json(ip,index)
        cls.index = index
        for name in ('evaluate_supervision_full.py','search_selection.py','predict_supervision_full.py'):
            (cls.root/'tools'/name).write_bytes((ROOT/'tools'/name).read_bytes())
        cls.result_path = cls.root/ctx['f']['output_dir']/'synthetic-evaluation.json'
        cls.freeze_path = cls.result_path.with_name('synthetic-evaluation-decisions-before-outer.json')
        def freeze(decisions,digest):
            snapshot = dict(status='frozen-before-outer-evaluation',stage='supervision-unified',**ctx['binding'],
                index_sha256=sha(ip),index_path=str(ip.relative_to(cls.root)),bank_sha256=ctx['bank_sha256'],
                selection_sha256=ctx['selection_sha256'],decisions_sha256=digest,decisions=decisions,
                script_sha256=sha(cls.root/'tools/evaluate_supervision_full.py'))
            write_json(cls.freeze_path,snapshot)
        checked, arrays = evaluator.validate_index(ip,ctx)
        result = evaluator.evaluate_nested(ctx['parent_manifest']['dev_tiles'],ctx['p']['thresholds']['grid'],
            checked['branch_admissions'],ctx['bank'],evaluator.DiskTileReader(ctx,arrays),freeze)
        result.update(**ctx['binding'],protocol_sha256=ctx['binding']['parent_protocol_sha256'],
            manifest_sha256=ctx['binding']['parent_manifest_sha256'],index_sha256=sha(ip),index_path=str(ip.relative_to(cls.root)),
            script_sha256=sha(cls.root/'tools/evaluate_supervision_full.py'),selection_helper_sha256=sha(cls.root/'tools/search_selection.py'),
            full_predictor_sha256=sha(cls.root/'tools/predict_supervision_full.py'),bank_sha256=ctx['bank_sha256'],selection_sha256=ctx['selection_sha256'],
            decisions_freeze_path=str(cls.freeze_path.relative_to(cls.root)),decisions_freeze_sha256=sha(cls.freeze_path))
        write_json(cls.result_path,result)
        cls.result = result
        cls.freeze_bytes = cls.freeze_path.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        write_json(self.result_path,self.result)
        write_json(self.index_path,self.index)
        self.freeze_path.write_bytes(self.freeze_bytes)

    def run_verifier(self):
        # Only the frozen-protocol context loader is substituted for this small
        # synthetic fixture. The entire independent index/freeze/metric path runs.
        with patch.object(verifier.full,'load_context',return_value=self.context), \
             patch.object(evaluator,'metrics',side_effect=AssertionError('evaluator metric reused')), \
             patch.object(evaluator,'tile_threshold_counts',side_effect=AssertionError('evaluator counting reused')):
            return verifier.verify(self.root,self.result_path)

    def test_actual_evaluator_output_independently_recomputed(self):
        result = self.run_verifier()
        self.assertEqual(result['status'],'passed')
        self.assertEqual(result['verified_tiles'],146)
        self.assertEqual(result['verified_outer_folds'],3)
        self.assertEqual(result['max_confusion_absolute_error_m2'],0.)
        self.assertFalse(result['final_all_development_model_evaluated'])
        self.assertTrue(self.result['final_branch_is_all_development_selection'])
        self.assertEqual(set(self.result['decisions']),{'0','1','2','final'})

    def test_float64_threshold_comparison_and_nonuniform_area(self):
        scores = np.array([[.7,.9],[.1,np.nan]],dtype=np.float32)
        labels = np.array([[1,0],[1,0]],dtype=np.uint8)
        valid = np.array([[True,True],[True,False]])
        area = np.array([[2.,3.],[5.,7.]],dtype=np.float64)
        counts = verifier.direct_confusion(scores,labels,valid,area,.7,valid)
        # float32(.7) is below float64(.7); silently downcasting the threshold
        # would incorrectly count the first pixel as TP rather than FN.
        np.testing.assert_array_equal(counts,[0.,3.,7.,0.])
        metrics = verifier.independent_metrics(np.array([[2.,3.,5.,7.],[11.,13.,17.,19.]]),
            [{'region':'east','block':'a'},{'region':'west','block':'b'}])
        self.assertEqual(metrics['all']['area_f1'],26/64)
        self.assertEqual(metrics['all']['recall'],13/35)
        self.assertEqual(metrics['all']['fpr'],16/42)
        self.assertEqual(metrics['all']['tile_area_mae_km2'],3e-6)
        self.assertEqual(metrics['all']['block_count'],2)

    def test_fabricated_metric_rejected(self):
        result = copy.deepcopy(self.result)
        result['pooled_oof_selected']['west']['area_f1'] -= .1
        write_json(self.result_path,result)
        with self.assertRaisesRegex(ValueError,'metric mismatch'):
            self.run_verifier()

    def test_changed_threshold_rejected_by_real_freeze(self):
        result = copy.deepcopy(self.result)
        old = result['decisions']['0']['choice']['refit_inner_thresholds']['east']
        result['decisions']['0']['choice']['refit_inner_thresholds']['east'] = next(t for t in self.context['p']['thresholds']['grid'] if t != old)
        write_json(self.result_path,result)
        with self.assertRaisesRegex(ValueError,'frozen decisions'):
            self.run_verifier()

    def test_wrong_fold_access_ownership_rejected(self):
        result = copy.deepcopy(self.result)
        result['per_tile'][0]['fold'] = (result['per_tile'][0]['fold']+1)%3
        write_json(self.result_path,result)
        with self.assertRaisesRegex(ValueError,'access ownership'):
            self.run_verifier()

    def test_final_branch_cannot_appear_as_oof_fold(self):
        result = copy.deepcopy(self.result)
        result['outer_folds'][0]['fold'] = 'final'
        write_json(self.result_path,result)
        with self.assertRaisesRegex(ValueError,'fold/final role'):
            self.run_verifier()

    def test_missing_freeze_and_changed_freeze_content_rejected(self):
        self.freeze_path.unlink()
        with self.assertRaisesRegex(ValueError,'freeze artifact'):
            self.run_verifier()
        record = json.loads(self.freeze_bytes)
        record['status'] = 'written-after-outer'
        write_json(self.freeze_path,record)
        result = copy.deepcopy(self.result)
        result['decisions_freeze_sha256'] = sha(self.freeze_path)
        write_json(self.result_path,result)
        with self.assertRaisesRegex(ValueError,'frozen decisions'):
            self.run_verifier()

    def test_full_score_bytes_changed_rejected(self):
        path = self.root/next(iter(self.index['models'].values()))['scores_path']
        with path.open('r+b') as stream:
            stream.seek(-4,2)
            old = stream.read(4)
            stream.seek(-4,2)
            stream.write(b'\0'*4)
        try:
            with self.assertRaisesRegex(ValueError,'hash changed'):
                self.run_verifier()
        finally:
            with path.open('r+b') as stream:
                stream.seek(-4,2)
                stream.write(old)

    def test_model_source_changed_rejected(self):
        relative = next(iter(self.context['bank']['model_files']))
        path = self.root/relative
        original = path.read_bytes()
        path.write_bytes(original+b'changed')
        try:
            with self.assertRaisesRegex(ValueError,'hash changed'):
                self.run_verifier()
        finally:
            path.write_bytes(original)

    def test_dependency_only_receipt_promotion_rejected(self):
        name = next(n for n,r in self.context['union'].items() if r['dependency_only'])
        rp = self.root/self.index['models'][name]['receipt_path']
        original = rp.read_bytes()
        receipt = json.loads(original)
        receipt['binding']['dependency_only'] = False
        write_json(rp,receipt)
        index = copy.deepcopy(self.index)
        index['models'][name]['receipt_sha256'] = sha(rp)
        write_json(self.index_path,index)
        result = copy.deepcopy(self.result)
        result['index_sha256'] = sha(self.index_path)
        write_json(self.result_path,result)
        try:
            with self.assertRaisesRegex(ValueError,'branch/dependency'):
                self.run_verifier()
        finally:
            rp.write_bytes(original)


if __name__=='__main__':
    unittest.main()

"""Synthetic paired-block uncertainty and artifact-binding tests; no real evaluation."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import report_search_spatial_uncertainty as r


def tiles(kind='same'):
    rows=[]
    for i in range(146):
        block=i%14
        baseline=[5.,1.,5.,9.]
        selected=list(baseline)
        if kind=='improved':
            baseline=[5.,0.,5.,10.];selected=[10.,0.,0.,10.]
        elif kind=='opposite':
            baseline=[5.,5.,5.,5.]
            selected=[10.,0.,0.,10.] if block%2==0 else [0.,10.,10.,0.]
        elif kind=='area':
            selected,baseline=([1000.,0.,0.,1000.],[0.,1000.,1000.,0.]) if i%2==0 else ([0.,1.,1.,0.],[1.,0.,0.,1.])
        rows.append(dict(id=i,fold=block%3,region='east' if block<6 else 'west',block=f'block-{block:02}',
            selected_area_confusion=selected,baseline_area_confusion=baseline))
    return rows


def bound_fixture(root):
    for name in ('verify_supervision_full.py','verify_search_full.py'):
        path=root/'tools'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(r.ROOT/'tools'/name,path)
    rows=tiles('improved')
    selected,baseline,_=r.arrays_from_tiles(rows)
    sm,bm=r.independent_metrics(selected,rows),r.independent_metrics(baseline,rows)
    binding=dict(parent_protocol_sha256=r.FROZEN_PROTOCOL_SHA256,followup_protocol_sha256=r.FOLLOWUP_SHA256,
        parent_manifest_sha256=r.PARENT_MANIFEST_SHA256,followup_manifest_sha256='f'*64)
    freeze=root/'evaluation-decisions-before-outer.json'
    freeze.write_text(json.dumps({'status':'frozen-before-outer-evaluation','synthetic':True}))
    hashes=dict(bank_sha256='a'*64,selection_sha256='b'*64,index_sha256='c'*64,decisions_freeze_sha256=r.sha(freeze))
    folds=[]
    for fold in range(3):
        ids=[i for i,row in enumerate(rows) if row['fold']==fold]
        subset=[rows[i] for i in ids]
        folds.append(dict(fold=fold,selected=r.independent_metrics(selected[ids],subset),baseline=r.independent_metrics(baseline[ids],subset),
            candidate='synthetic/global',thresholds={'east':.5,'west':.5}))
    evaluation=dict(status='complete',stage='supervision-unified',scope='seen-development nested full-pixel policy evaluation',
        independent_test=False,oof_tile_count=146,oof_each_tile_once=True,per_tile=rows,outer_folds=folds,
        pooled_oof_selected=sm,pooled_oof_baseline=bm,decisions_freeze_path=freeze.name,**binding,**hashes)
    ep=root/'evaluation.json';ep.write_text(json.dumps(evaluation))
    receipt=dict(status='passed',scope='independent-supervision-full-domain-OOF-boolean-recomputation',verified_tiles=146,
        verified_outer_folds=3,verified_regions=['all','east','west'],independent_test=False,final_all_development_model_evaluated=False,
        evaluation_path=ep.name,evaluation_sha256=r.sha(ep),files={ep.name:r.sha(ep),freeze.name:r.sha(freeze)},binding=binding,
        verifier_sha256=r.sha(root/'tools/verify_supervision_full.py'),independent_metric_helper_sha256=r.sha(root/'tools/verify_search_full.py'),
        pooled_oof_selected=sm,pooled_oof_baseline=bm,**hashes)
    vp=root/'verification.json';vp.write_text(json.dumps(receipt))
    return ep,vp,r.sha(vp)


class SpatialUncertaintyTests(unittest.TestCase):
    def test_identical_models_have_zero_paired_delta_and_interval(self):
        result=r.paired_bootstrap(tiles())
        for row in result['regions'].values():
            for key in ('area_f1_delta','tile_area_mae_delta_km2'):
                self.assertEqual(row[key]['estimate'],0.)
                self.assertEqual(row[key]['percentile_95_interval'],[0.,0.])
        self.assertEqual(result['resampling']['replicates'],2000)

    def test_uniform_improvement_has_positive_f1_and_negative_mae_delta(self):
        result=r.paired_bootstrap(tiles('improved'))
        for row in result['regions'].values():
            self.assertGreater(row['area_f1_delta']['estimate'],0.)
            self.assertGreater(row['area_f1_delta']['percentile_95_interval'][0],0.)
            self.assertLess(row['tile_area_mae_delta_km2']['estimate'],0.)
            self.assertLess(row['tile_area_mae_delta_km2']['percentile_95_interval'][1],0.)

    def test_opposite_spatial_blocks_give_wide_interval_across_zero(self):
        result=r.paired_bootstrap(tiles('opposite'))
        lo,hi=result['regions']['all']['area_f1_delta']['percentile_95_interval']
        self.assertLess(lo,0.)
        self.assertGreater(hi,0.)
        self.assertGreater(hi-lo,.3)
        self.assertEqual(result['resampling']['east_blocks_per_replicate'],6)
        self.assertEqual(result['resampling']['west_blocks_per_replicate'],8)
        self.assertEqual(result,r.paired_bootstrap(tiles('opposite')))

    def test_area_weighted_f1_is_not_equal_tile_or_pixel_vote(self):
        result=r.paired_bootstrap(tiles('area'))
        value=result['regions']['all']['area_f1_delta']['estimate']
        self.assertAlmostEqual(value,999/1001)
        self.assertGreater(value,.99)  # equal tile votes would instead give delta zero
        pixel_rows=tiles()
        for row in pixel_rows:
            row['selected_pixel_confusion']=row.pop('selected_area_confusion')
        with self.assertRaises(KeyError):
            r.paired_bootstrap(pixel_rows)

    def test_area_scaling_preserves_f1_but_scales_mae_units(self):
        original=tiles('improved');scaled=copy.deepcopy(original)
        for row in scaled:
            for key in ('selected_area_confusion','baseline_area_confusion'):
                row[key]=[100*x for x in row[key]]
        a,b=r.paired_bootstrap(original),r.paired_bootstrap(scaled)
        for region in ('all','east','west'):
            self.assertEqual(a['regions'][region]['area_f1_delta'],b['regions'][region]['area_f1_delta'])
            self.assertAlmostEqual(100*a['regions'][region]['tile_area_mae_delta_km2']['estimate'],b['regions'][region]['tile_area_mae_delta_km2']['estimate'])

    def test_unequal_blocks_keep_tile_weighting(self):
        rows=tiles('improved')
        row=next(x for x in rows if x['block']=='block-13')
        row.update(block='block-06',fold=0)
        for row in rows:
            missing=int(row['block'].split('-')[-1])%9+1
            row['baseline_area_confusion']=[10.-missing,0.,float(missing),10.]
        result=r.paired_bootstrap(rows)
        expected=-np.mean([row['baseline_area_confusion'][2] for row in rows])/1e6
        self.assertAlmostEqual(result['regions']['all']['tile_area_mae_delta_km2']['estimate'],expected)
        self.assertLess(result['regions']['all']['bootstrap_tile_count_min'],146)
        self.assertGreater(result['regions']['all']['bootstrap_tile_count_max'],146)

    def test_changed_reference_domain_rejected(self):
        rows=tiles();rows[0]['selected_area_confusion'][0]+=1
        with self.assertRaisesRegex(ValueError,'different reference area'):
            r.paired_bootstrap(rows)

    def test_pinned_artifacts_generate_json_and_markdown(self):
        with tempfile.TemporaryDirectory(prefix='spatial-report-artifacts-') as directory:
            root=Path(directory);ep,vp,digest=bound_fixture(root)
            result=r.report(root,ep,vp,digest)
            self.assertEqual(result['status'],'complete')
            self.assertEqual(len(result['outer_folds']),3)
            self.assertEqual(result['provenance']['verification_sha256'],digest)
            text=r.markdown(result)
            self.assertIn('配对',text)
            self.assertIn('没有重新训练',text)
            self.assertIn('百分点',text)

    def test_changed_evaluation_rejected(self):
        with tempfile.TemporaryDirectory(prefix='spatial-report-eval-mutation-') as directory:
            root=Path(directory);ep,vp,digest=bound_fixture(root)
            value=json.loads(ep.read_text());value['per_tile'][0]['selected_area_confusion'][0]+=10
            ep.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'evaluation hash changed'):
                r.report(root,ep,vp,digest)

    def test_changed_receipt_even_unused_field_rejected(self):
        with tempfile.TemporaryDirectory(prefix='spatial-report-receipt-mutation-') as directory:
            root=Path(directory);ep,vp,digest=bound_fixture(root)
            value=json.loads(vp.read_text());value['unreviewed_note']='changed'
            vp.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'verification receipt hash changed'):
                r.report(root,ep,vp,digest)


if __name__=='__main__':
    unittest.main()

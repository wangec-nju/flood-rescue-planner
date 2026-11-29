"""Synthetic case-selection, original-fold provenance and small PNG tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import plot_search_oof_cases as p
from test_report_search_spatial_uncertainty import tiles


def fixture(root,prefix='full'):
    shape=(8,8)
    mask=np.ones(shape,dtype=bool);mask[-1,:]=False
    y=np.zeros(shape,dtype=np.uint8);y[:4]=1
    x=np.full((5,*shape),.4,dtype=np.float32)
    cache=root/'cache';(cache/'devtiles').mkdir(parents=True)
    archive=cache/'devtiles/10.npz'
    np.savez(archive,x=x,y=y,valid=mask,input_mask=mask)
    entries=[dict(id=10,fold=0,region='east',block='a')]
    manifest=dict(dev_tiles=entries,files={'devtiles/10.npz':p.sha(archive)})
    case=dict(entries[0],candidate='selected/global',threshold=.7,selected_area_confusion=[1.,2.,3.,4.],baseline_area_confusion=[1.,2.,3.,4.],selection_reasons=['maximum_selected_fp_area'])
    def choice(name,threshold):
        return dict(model_id=name,candidate_id=name+'/global',policy='global',refit_inner_thresholds={'east':threshold,'west':threshold})
    evaluation=dict(decisions={'0':dict(choice=choice('selected',.7),baseline=choice('baseline',.5)),
        'final':dict(choice=choice('final-only',.1),baseline=choice('final-baseline',.1))},index_path=prefix+'/index.json',bank_sha256='a'*64,selection_sha256='b'*64,
        **{k:'c'*64 for k in p.BINDINGS})
    verification=dict(files={str(archive.relative_to(root)):p.sha(archive)})
    index=dict(models={})
    model_source=root/'model.txt';model_source.write_text('synthetic model dependency')
    verification['files']['model.txt']=p.sha(model_source)
    for model in ('selected','baseline'):
        folder=root/prefix/model;folder.mkdir(parents=True)
        scores=np.full((1,*shape),.7 if model=='selected' else .8,dtype=np.float32)
        scores[:,~mask]=np.nan
        sp=folder/'scores.npy';np.save(sp,scores)
        binding=dict(model_id=model,tile_ids=[10],domain='input_mask',dependency_only=False,
            branch_admissions={'0':[model+'/global']},model_dependencies={'model.txt':p.sha(model_source)},
            bank_sha256=evaluation['bank_sha256'],selection_sha256=evaluation['selection_sha256'],**{k:evaluation[k] for k in p.BINDINGS})
        record=dict(status='complete',scores_sha256=p.sha(sp),labels_read=False,area_read=False,metrics_computed=False,
            binding=binding,shape=list(scores.shape),dtype='float32',outside_input_mask='NaN')
        rp=folder/'receipt.json';rp.write_text(json.dumps(record))
        index['models'][model]=dict(scores_path=str(sp.relative_to(root)),scores_sha256=p.sha(sp),receipt_path=str(rp.relative_to(root)),receipt_sha256=p.sha(rp),dependency_only=False)
        for path in (sp,rp):verification['files'][str(path.relative_to(root))]=p.sha(path)
    return evaluation,verification,manifest,index,cache,case


class OOFCaseTests(unittest.TestCase):
    def test_failure_cases_and_stable_lower_median_are_preserved(self):
        rows=tiles()
        # Make distinct failure maxima in each region, preserving reference marginals.
        for region in ('east','west'):
            rr=[r for r in rows if r['region']==region]
            rr[0]['selected_area_confusion']=[5.,8.,5.,2.]
            rr[1]['selected_area_confusion']=[1.,1.,9.,9.]
        chosen,rules=p.choose_cases(list(reversed(rows)))
        for region in ('east','west'):
            rr=[r for r in rows if r['region']==region]
            expected={rr[0]['id'],rr[1]['id'],sorted(r['id'] for r in rr)[(len(rr)-1)//2]}
            self.assertEqual({r['id'] for r in chosen if r['region']==region},expected)
        self.assertEqual(len(rules),3)

    def test_ties_use_smallest_id_and_deduplicate_reasons(self):
        rows=tiles()
        chosen,_=p.choose_cases(rows)
        self.assertLessEqual(len(chosen),6)
        self.assertEqual(len(chosen),len({r['id'] for r in chosen}))
        for region in ('east','west'):
            minimum=min(r['id'] for r in rows if r['region']==region)
            case=next(r for r in chosen if r['id']==minimum)
            self.assertIn('maximum_selected_fp_area',case['selection_reasons'])
            self.assertIn('maximum_selected_fn_area',case['selection_reasons'])

    def test_original_fold_wins_over_final_choice(self):
        with tempfile.TemporaryDirectory(prefix='case-fold-') as d:
            e,v,m,i,c,case=fixture(Path(d))
            result=p.oof_parameters(e,case)
            self.assertEqual(result['choice']['model_id'],'selected')
            self.assertEqual(result['choice']['threshold'],.7)
            case['fold']='final'
            with self.assertRaisesRegex(ValueError,'final deployment'):
                p.oof_parameters(e,case)

    def test_float64_boundary_and_invalid_error_colors(self):
        scores=np.array([[.7,.9],[.1,np.nan]],dtype=np.float32)
        y=np.array([[1,0],[1,0]],dtype=np.uint8)
        valid=np.array([[True,True],[True,False]])
        predicted,errors=p.prediction_and_errors(scores,y,valid,.7)
        np.testing.assert_array_equal(predicted,[[False,True],[False,False]])
        np.testing.assert_array_equal(errors,[[3,2],[3,-1]])

    def test_small_synthetic_case_loads_and_renders_png(self):
        with tempfile.TemporaryDirectory(prefix='case-render-') as d:
            root=Path(d);e,v,m,i,c,case=fixture(root)
            data,record=p.load_case(root,e,v,m,i,c,case)
            self.assertFalse(data['selected'].any())  # float32 .7 is below float64 .7
            path=root/'synthetic.png'
            with patch.dict('os.environ',{'MPLCONFIGDIR':str(root/'mpl-config')}):
                p.render_case(data,record,path)
            self.assertEqual(path.read_bytes()[:8],b'\x89PNG\r\n\x1a\n')
            self.assertGreater(path.stat().st_size,1000)
            self.assertIn('model.txt',record['sources'])
            self.assertEqual(record['selected']['model_id'],'selected')

    def test_synthetic_generate_publishes_manifest_and_image(self):
        with tempfile.TemporaryDirectory(prefix='case-generate-') as d:
            root=Path(d);e,v,m,index,cache,case=fixture(root,'out/full-predictions')
            pp,fp=root/'search_protocol.json',root/'search_supervision_followup.json'
            pp.write_text(json.dumps({'cache_dir':'cache'}));fp.write_text(json.dumps({'output_dir':'out'}))
            mp=cache/'manifest.json';mp.write_text(json.dumps(m))
            e['parent_manifest_sha256']=p.sha(mp)
            v['files']['cache/manifest.json']=p.sha(mp)
            for info in index['models'].values():
                rp=root/info['receipt_path'];value=json.loads(rp.read_text())
                value['binding']['parent_manifest_sha256']=p.sha(mp)
                rp.write_text(json.dumps(value));info['receipt_sha256']=p.sha(rp)
                v['files'][info['receipt_path']]=p.sha(rp)
            index.update(status='complete',bank_sha256=e['bank_sha256'],selection_sha256=e['selection_sha256'],**{k:e[k] for k in p.BINDINGS})
            ip=root/e['index_path'];ip.write_text(json.dumps(index));e['index_sha256']=p.sha(ip)
            v['files'][e['index_path']]=p.sha(ip)
            freeze=root/'freeze.json';freeze.write_text(json.dumps(dict(status='frozen-before-outer-evaluation',decisions=e['decisions'])))
            e['decisions_freeze_path']=freeze.name
            e['per_tile']=[case]
            ep,vp=root/'evaluation.json',root/'verification.json'
            ep.write_text(json.dumps(e));vp.write_text(json.dumps(v))
            provenance=dict(evaluation_sha256=p.sha(ep),verification_sha256=p.sha(vp),decisions_freeze_sha256=p.sha(freeze))
            # Tiny fixture substitutes only prior validation/population admission;
            # real generate source/path checks, image rendering and publication run.
            with patch.object(p,'load_verified',return_value=(e,provenance)), \
                 patch.object(p,'choose_cases',return_value=([case],{'synthetic':'one case'})), \
                 patch.object(p,'FROZEN_PROTOCOL_SHA256',p.sha(pp)),patch.object(p,'FOLLOWUP_SHA256',p.sha(fp)), \
                 patch.dict('os.environ',{'MPLCONFIGDIR':str(root/'mpl-config')}):
                result=p.generate(root,ep,vp,p.sha(vp),root/'cases')
            self.assertEqual(len(result['cases']),1)
            record=result['cases'][0]
            self.assertEqual(p.sha(root/record['image_path']),record['image_sha256'])
            self.assertFalse(result['final_deployment_choice_used'])
            self.assertEqual(json.loads((root/'cases/manifest.json').read_text())['status'],'complete')

    def test_changed_score_file_rejected(self):
        with tempfile.TemporaryDirectory(prefix='case-score-') as d:
            root=Path(d);e,v,m,i,c,case=fixture(root)
            sp=root/i['models']['selected']['scores_path']
            sp.write_bytes(sp.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'case source hash changed'):
                p.load_case(root,e,v,m,i,c,case)

    def test_wrong_cache_tile_and_model_source_rejected(self):
        with tempfile.TemporaryDirectory(prefix='case-source-') as d:
            root=Path(d);e,v,m,i,c,case=fixture(root)
            other=copy.deepcopy(case);other['fold']=1
            e['decisions']['1']=e['decisions']['0']
            with self.assertRaisesRegex(ValueError,'ownership'):
                p.load_case(root,e,v,m,i,c,other)
            (root/'model.txt').write_text('altered dependency')
            with self.assertRaisesRegex(ValueError,'case source hash changed'):
                p.load_case(root,e,v,m,i,c,case)

    def test_wrong_receipt_branch_rejected_even_if_rehashed(self):
        with tempfile.TemporaryDirectory(prefix='case-branch-') as d:
            root=Path(d);e,v,m,i,c,case=fixture(root)
            info=i['models']['selected'];rp=root/info['receipt_path']
            record=json.loads(rp.read_text());record['binding']['branch_admissions']={'final':['selected/global']}
            rp.write_text(json.dumps(record));info['receipt_sha256']=p.sha(rp);v['files'][info['receipt_path']]=p.sha(rp)
            with self.assertRaisesRegex(ValueError,'wrong-branch'):
                p.load_case(root,e,v,m,i,c,case)


if __name__=='__main__':
    unittest.main()

"""Illustrative OOF cases from an externally pinned independent verification.

Select failures and a stable median reference-area tile per region. Never use
final all-development choices or select models from the rendered cases. Label 1
is shown as a numeric reference class; flood semantics are not asserted.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from report_search_spatial_uncertainty import load_verified, arrays_from_tiles, inside, BINDINGS
from search_protocol_checker import ROOT, require, sha, checked_path, validate_digest, FROZEN_PROTOCOL_SHA256
from prepare_supervision_cache import FOLLOWUP_SHA256


def choose_cases(tiles):
    arrays_from_tiles(tiles)  # Same verified 146-tile / 14-block population.
    chosen=[]
    rules={
        'maximum_selected_fp_area': 'maximum selected OOF FP area; ties use smallest numeric tile id',
        'maximum_selected_fn_area': 'maximum selected OOF FN area; ties use smallest numeric tile id',
        'median_reference_label1_area': 'sort by reference TP+FN area then numeric tile id; choose lower median at (n-1)//2'}
    for region in ('east','west'):
        rows=[r for r in tiles if r['region']==region]
        fp=min(rows,key=lambda r:(-float(r['selected_area_confusion'][1]),r['id']))
        fn=min(rows,key=lambda r:(-float(r['selected_area_confusion'][2]),r['id']))
        by_area=sorted(rows,key=lambda r:(float(r['selected_area_confusion'][0])+float(r['selected_area_confusion'][2]),r['id']))
        median=by_area[(len(by_area)-1)//2]
        for row,reason in ((fp,'maximum_selected_fp_area'),(fn,'maximum_selected_fn_area'),(median,'median_reference_label1_area')):
            prior=next((c for c in chosen if c['id']==row['id']),None)
            if prior is not None:
                prior['selection_reasons'].append(reason)
            else:
                chosen.append(dict(row,selection_reasons=[reason]))
    return chosen,rules


def oof_parameters(evaluation,case):
    require(case['fold'] in (0,1,2),'final deployment branch cannot own a case')
    decision=evaluation['decisions'][str(case['fold'])]
    result={}
    for role in ('baseline','choice'):
        picked=decision[role]
        model,policy=picked['candidate_id'].rsplit('/',1)
        require(model==picked['model_id'] and policy==picked['policy'],'frozen candidate identity mismatch')
        threshold=picked['refit_inner_thresholds'][case['region']]
        require(np.isfinite(threshold) and 0<=threshold<=1,'invalid frozen threshold')
        result[role]=dict(model_id=model,candidate_id=picked['candidate_id'],policy=policy,threshold=threshold)
    require(case['candidate']==result['choice']['candidate_id'] and case['threshold']==result['choice']['threshold'],
            'case differs from its original OOF choice/threshold')
    return result


def prediction_and_errors(scores,labels,valid,threshold):
    require(scores.shape==labels.shape==valid.shape and valid.dtype==np.bool_,'case geometry mismatch')
    require(np.isfinite(scores[valid]).all() and ((scores[valid]>=0)&(scores[valid]<=1)).all() and
            np.isin(labels[valid],[0,1]).all(),'invalid case score/reference')
    predicted=(scores.astype(np.float64)>=float(threshold)) & valid
    positive=labels==1
    errors=np.full(valid.shape,-1,dtype=np.int8)
    errors[valid & ~predicted & ~positive]=0
    errors[valid & predicted & positive]=1
    errors[valid & predicted & ~positive]=2
    errors[valid & ~predicted & positive]=3
    return predicted,errors


def verified_file(root,path,expected,receipt,sources):
    path=inside(root,path)
    relative=str(path.relative_to(root))
    require(receipt['files'].get(relative)==expected,'case source not covered by independent verification')
    validate_digest(sha(path),expected,'case source')
    sources[relative]=expected
    return path


def load_case(root,evaluation,verification,manifest,index,cache,case):
    root=Path(root).resolve()
    parameters=oof_parameters(evaluation,case)
    ids={r['id']:i for i,r in enumerate(manifest['dev_tiles'])}
    require(case['id'] in ids,'case tile absent from verified development population')
    position=ids[case['id']]
    row=manifest['dev_tiles'][position]
    require(all(case[k]==row[k] for k in ('fold','region','block')),'case fold/region/source ownership mismatch')
    sources={}
    relative=f'devtiles/{case["id"]}.npz'
    path=verified_file(root,Path(cache)/relative,manifest['files'][relative],verification,sources)
    with np.load(path,allow_pickle=False) as archive:
        x,y,valid,mask=archive['x'],archive['y'],archive['valid'],archive['input_mask']
    require(y.ndim==2 and x.shape==(5,*y.shape) and valid.shape==mask.shape==y.shape and
            valid.dtype==mask.dtype==np.bool_ and valid.any() and (~valid|mask).all(),'case input/reference geometry mismatch')
    require(np.isfinite(x[:,mask]).all() and ((x[:,mask]>=0)&(x[:,mask]<=1)).all(),'normalized case inputs invalid')
    predictions={}
    for role,parameter in parameters.items():
        model=parameter['model_id']
        info=index['models'][model]
        folder=inside(root,evaluation['index_path']).parent/model
        sp=verified_file(root,info['scores_path'],info['scores_sha256'],verification,sources)
        rp=verified_file(root,info['receipt_path'],info['receipt_sha256'],verification,sources)
        require(sp==folder/'scores.npy' and rp==folder/'receipt.json','case model/output path mismatch')
        record=json.loads(rp.read_text());binding=record['binding']
        require(record['status']=='complete' and record['scores_sha256']==info['scores_sha256'] and
                record['labels_read'] is False and record['area_read'] is False and record['metrics_computed'] is False,
                'case prediction receipt invalid')
        require(all(binding[k]==evaluation[k] for k in BINDINGS) and binding['model_id']==model and
                binding['bank_sha256']==evaluation['bank_sha256'] and binding['selection_sha256']==evaluation['selection_sha256'] and
                binding['tile_ids']==[r['id'] for r in manifest['dev_tiles']] and binding['domain']=='input_mask',
                'case prediction source binding mismatch')
        require(binding['dependency_only'] is False and info['dependency_only'] is False and
                parameter['candidate_id'] in binding['branch_admissions'].get(str(case['fold']),[]),
                'case uses dependency-only or wrong-branch prediction')
        for dependency,digest in binding['model_dependencies'].items():
            verified_file(root,dependency,digest,verification,sources)
        array=np.load(sp,mmap_mode='r',allow_pickle=False)
        require(array.shape==(len(manifest['dev_tiles']),*y.shape) and array.dtype==np.float32 and
                record['shape']==list(array.shape) and record['dtype']=='float32' and record['outside_input_mask']=='NaN',
                'case full score geometry mismatch')
        score=np.array(array[position],copy=True)
        require(np.isnan(score[~mask]).all() and np.isfinite(score[mask]).all() and
                ((score[mask]>=0)&(score[mask]<=1)).all(),'case full score input domain mismatch')
        predictions[role]=prediction_and_errors(score,y,valid,parameter['threshold'])
    return dict(x=x,y=y,valid=valid,input_mask=mask,baseline=predictions['baseline'][0],selected=predictions['choice'][0],
        errors=predictions['choice'][1]),dict(tile_id=case['id'],region=case['region'],fold=case['fold'],block=case['block'],
        selection_reasons=case['selection_reasons'],baseline=parameters['baseline'],selected=parameters['choice'],
        reference_label1_area_m2=float(case['selected_area_confusion'][0]+case['selected_area_confusion'][2]),
        selected_area_fp_m2=float(case['selected_area_confusion'][1]),selected_area_fn_m2=float(case['selected_area_confusion'][2]),
        baseline_area_fp_m2=float(case['baseline_area_confusion'][1]),baseline_area_fn_m2=float(case['baseline_area_confusion'][2]),
        selected_area_confusion_m2=case['selected_area_confusion'],baseline_area_confusion_m2=case['baseline_area_confusion'],
        confusion_order=['TP','FP','FN','TN'],sources=sources,render_mask='verified evaluation valid mask on every panel',
        label1_semantics='Numeric reference class 1; flood semantics are not asserted.')


def render_case(data,case,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    import textwrap
    path=Path(path)
    require(not path.exists(),'refuse to overwrite case image')
    gray='#9ca3af'
    binary=ListedColormap(['#f8fafc','#2563eb']).with_extremes(bad=gray)
    optical=plt.get_cmap('gray').with_extremes(bad=gray)
    errors=ListedColormap(['#f1f5f9','#16a34a','#f59e0b','#d946ef']).with_extremes(bad=gray)
    valid=data['valid']
    panels=[(data['x'][0],'Input channel 1',optical),(data['x'][4],'SAR channel 5',optical),
        ((data['y']==1).astype(np.uint8),'Reference label 1',binary),
        (data['baseline'],f'OOF baseline (threshold {case["baseline"]["threshold"]:g})',binary),
        (data['selected'],f'OOF selected (threshold {case["selected"]["threshold"]:g})',binary),
        (data['errors'],'Selected: TP / FP / FN',errors)]
    fig,axes=plt.subplots(1,6,figsize=(21,5.5))
    try:
        for ax,(array,title,cmap) in zip(axes,panels):
            image=np.ma.array(array,mask=~valid)
            if title.startswith('Selected:'):
                ax.imshow(image,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),interpolation='nearest')
            else:
                ax.imshow(image,cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
            ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle(f'Tile {case["tile_id"]} | {case["region"]} | original OOF fold {case["fold"]} | '+', '.join(case['selection_reasons']),fontsize=12,y=.98)
        fig.legend(handles=[Patch(color=c,label=n) for c,n in [('#16a34a','TP'),('#f59e0b','FP'),('#d946ef','FN'),('#f1f5f9','TN'),(gray,'Outside evaluated valid domain')]],loc='lower center',bbox_to_anchor=(.5,.17),ncol=5,frameon=False)
        footer=f'Baseline: {case["baseline"]["candidate_id"]}\nSelected: {case["selected"]["candidate_id"]}\nSelected FP={case["selected_area_fp_m2"]/1e6:.6g} km2; FN={case["selected_area_fn_m2"]/1e6:.6g} km2. Reference class 1 semantics unconfirmed. Illustration only; no new model selection.'
        fig.text(.02,.02,'\n'.join(textwrap.fill(line,180) for line in footer.splitlines()),fontsize=9,va='bottom')
        fig.subplots_adjust(left=.015,right=.99,top=.86,bottom=.28,wspace=.12)
        path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,dpi=150,facecolor='white')
    finally:
        plt.close(fig)


def generate(root,evaluation_path,verification_path,verification_sha256,output):
    root=Path(root).resolve();output=inside(root,output)
    require(not output.exists(),'refuse to overwrite case output directory')
    evaluation,provenance=load_verified(root,evaluation_path,verification_path,verification_sha256)
    verification=json.loads(inside(root,verification_path).read_text())
    pp,fp=root/'search_protocol.json',root/'search_supervision_followup.json'
    validate_digest(sha(pp),FROZEN_PROTOCOL_SHA256,'parent protocol')
    validate_digest(sha(fp),FOLLOWUP_SHA256,'followup protocol')
    p,f=json.loads(pp.read_text()),json.loads(fp.read_text())
    cache=checked_path(root,p['cache_dir']);sources={}
    mp=verified_file(root,cache/'manifest.json',evaluation['parent_manifest_sha256'],verification,sources)
    manifest=json.loads(mp.read_text())
    ip=verified_file(root,evaluation['index_path'],evaluation['index_sha256'],verification,sources)
    require(ip==checked_path(root,f['output_dir'])/'full-predictions/index.json','wrong full prediction index location')
    index=json.loads(ip.read_text())
    require(index['status']=='complete' and all(index[k]==evaluation[k] for k in BINDINGS) and
            index['bank_sha256']==evaluation['bank_sha256'] and index['selection_sha256']==evaluation['selection_sha256'], 'full index provenance mismatch')
    freeze=json.loads(checked_path(root,evaluation['decisions_freeze_path']).read_text())
    require(freeze['status']=='frozen-before-outer-evaluation' and freeze['decisions']==evaluation['decisions'],'case decisions differ from real freeze')
    chosen,rules=choose_cases(evaluation['per_tile'])
    prepared=[load_case(root,evaluation,verification,manifest,index,cache,case) for case in chosen]
    # Validate all case sources before creating any figure artifact.
    output.mkdir(parents=True)
    records=[]
    for data,case in prepared:
        path=output/f'tile-{case["tile_id"]}.png'
        render_case(data,case,path)
        case.update(image_path=str(path.relative_to(root)),image_sha256=sha(path))
        records.append(case)
    validate_digest(sha(inside(root,evaluation_path)),provenance['evaluation_sha256'],'evaluation changed during case rendering')
    validate_digest(sha(inside(root,verification_path)),verification_sha256,'verification changed during case rendering')
    for source_map in [sources]+[case['sources'] for case in records]:
        for relative,digest in source_map.items():
            validate_digest(sha(checked_path(root,relative)),digest,'case source changed during rendering')
    validate_digest(sha(checked_path(root,evaluation['decisions_freeze_path'])),provenance['decisions_freeze_sha256'],'freeze changed during rendering')
    result=dict(status='complete',scope='illustration-of-verified-original-fold-OOF-cases',provenance=provenance,script_sha256=sha(Path(__file__)),
        provenance_helper_sha256=sha(Path(__file__).with_name('report_search_spatial_uncertainty.py')),
        case_selection_rules=rules,region_order=['east','west'],deduplication='one image per tile; preserve all selection reasons',
        cases=records,shared_sources=sources,final_deployment_choice_used=False,new_model_selection_performed=False,
        panels=['input channel 1 grayscale','SAR channel 5 grayscale','reference numeric label 1','original-fold baseline','original-fold selected','selected TP/FP/FN/TN'],
        invalid_domain_color='#9ca3af',label1_semantics_confirmed=False,
        interpretation='Failure-oriented and median-reference cases illustrate existing verified OOF decisions; not a new selection or independent evaluation.')
    with (output/'manifest.json').open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--verification',type=Path,required=True)
    parser.add_argument('--verification-sha256',required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    try:
        result=generate(ROOT,args.evaluation,args.verification,args.verification_sha256,args.output_dir)
        print(json.dumps(dict(status='complete',cases=len(result['cases']),output_dir=str(args.output_dir))))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed',error=str(exc))))
        return 1


if __name__=='__main__':
    raise SystemExit(main())

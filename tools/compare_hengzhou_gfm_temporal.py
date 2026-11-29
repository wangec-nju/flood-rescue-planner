#!/usr/bin/env python3
"""Temporal GFM-product changes on common observation domains, not flood truth."""
import argparse,json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from compare_hengzhou_gfm import require,sha,contingency,summarize


def transition(pre,post):
    require(np.isin(pre,[0,1,255]).all() and np.isin(post,[0,1,255]).all(),'binary GFM maps required')
    valid=(pre!=255)&(post!=255)
    out=np.full(pre.shape,255,np.uint8)
    out[valid&(pre==0)&(post==0)]=0
    out[valid&(pre==1)&(post==1)]=1
    out[valid&(pre==0)&(post==1)]=2
    out[valid&(pre==1)&(post==0)]=3
    return out


def run(pre_dir,post_dir,output):
    pre_dir,post_dir,output=map(Path,(pre_dir,post_dir,output));require(not output.exists(),'new output required')
    reports=[json.loads((p/'report.json').read_bytes()) for p in (pre_dir,post_dir)]
    require([r['gfm_date'] for r in reports]==['2026-07-04','2026-07-16'],'expected Jul04/16')
    require(all(r['layer']=='ensemble_flood_extent' for r in reports),'flood-product layers required')
    paths=[p/'report.json' for p in (pre_dir,post_dir)]+[Path(__file__),Path(__file__).with_name('compare_hengzhou_gfm.py')]
    specs=reports[1]['candidates'];paths += [Path(v['path']) for v in specs.values()]
    for folder,report in zip((pre_dir,post_dir),reports):
        for name,digest in report['outputs'].items():
            require(sha(folder/name)==digest,'derived GFM hash');paths.append(folder/name)
    bindings={str(p):sha(p) for p in paths};result=dict(status='completed_temporal_product_agreement_not_ground_truth',source_reports=[str(p/'report.json') for p in (pre_dir,post_dir)],dates=['2026-07-04','2026-07-16'],domains={},limitations=['GFM product new flood = flood-extent code0 on Jul04 to code1 on Jul16, on both-date valid domain','GFM itself excludes reference water using its own historical baseline; these changes are not identical to SAR backscatter changes','Sentinel-1 inputs may be shared; no independent ground-truth accuracy inferred','strict QA means zero-only at both dates; official bit semantics not authenticated'])
    output.mkdir(parents=True)
    for domain,name in [('raw','gfm_raw_union.tif'),('strict_qa_clear','gfm_strict_qa_union.tif')]:
        with ExitStack() as stack:
            pre=stack.enter_context(rasterio.open(pre_dir/name));post=stack.enter_context(rasterio.open(post_dir/name))
            require(pre.shape==post.shape and pre.transform==post.transform and pre.crs==post.crs,'GFM grids differ')
            profile=pre.profile.copy();writer=stack.enter_context(rasterio.open(output/(domain+'_transition.tif'),'w',**profile))
            candidates={k:stack.enter_context(rasterio.open(v['path'])) for k,v in specs.items()}
            for ds in candidates.values():require(ds.shape==pre.shape and ds.transform==pre.transform and ds.crs==pre.crs,'candidate grid')
            hist=np.zeros(256,np.int64);counts={k:np.zeros(4,np.int64) for k in candidates}
            for top in range(0,pre.height,128):
                win=Window(0,top,pre.width,min(128,pre.height-top));a=pre.read(1,window=win);b=post.read(1,window=win)
                require(np.array_equal(pre.read_masks(1,window=win)>0,a!=255) and np.array_equal(post.read_masks(1,window=win)>0,b!=255),'GFM mask mismatch')
                change=transition(a,b);hist+=np.bincount(change.ravel(),minlength=256);writer.write(change,1,window=win)
                for key,ds in candidates.items():
                    codes=ds.read(1,window=win);valid=(ds.read_masks(1,window=win)>0)&(codes!=255)
                    require(np.isin(codes,[0,1,2,3,255]).all(),'SAR transition codes')
                    counts[key]+=contingency(codes==2,valid,change==2,change!=255)
            result['domains'][domain]=dict(gfm_transition_counts={str(i):int(hist[i]) for i in (0,1,2,3,255)},gfm_net_pixels=int(hist[2]-hist[3]),candidate_comparisons={k:summarize(v,pre.height*pre.width) for k,v in counts.items()})
    require(all(sha(p)==v for p,v in bindings.items()),'input changed')
    result['bound_sha256']=bindings;result['outputs']={p.name:sha(p) for p in output.glob('*.tif')}
    with (output/'report.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(result['status'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pre',required=True);p.add_argument('--post',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.pre,a.post,a.output)

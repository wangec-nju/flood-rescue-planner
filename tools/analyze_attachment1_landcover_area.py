#!/usr/bin/env python3
"""Frozen-model posthoc development-only land-cover area error accounting."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys, shutil
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import reproject, Resampling
from rasterio.windows import Window
ROOT = Path(__file__).resolve().parents[1]
CODES = (0,10,20,30,40,50,60,70,80,90,95,100)
NAMES = ('Unknown','Tree cover','Shrubland','Grassland','Cropland','Built-up','Bare / sparse vegetation','Snow and ice','Permanent water bodies','Herbaceous wetland','Mangroves','Moss and lichen')

def require(ok, text):
    if not ok: raise ValueError(text)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def inside(root, name):
    p=(root/name).resolve()
    require(p.is_relative_to(root.resolve()), 'path escape')
    return p

def dump(path, obj):
    with Path(path).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')

def load(path): return json.loads(Path(path).read_text())

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def threshold(scores, mask, t=.72):
    require(scores.shape==mask.shape and mask.dtype==np.bool_, 'threshold geometry/type')
    require(np.isfinite(scores[mask]).all(), 'nonfinite score')
    out=np.zeros(mask.shape,bool); out[mask]=scores[mask].astype(np.float64)>=float(t); return out

def confusion(pred,y,valid,area,classes):
    require(pred.shape==y.shape==valid.shape==area.shape==classes.shape, 'shape mismatch')
    require(pred.dtype==np.bool_ and valid.dtype==np.bool_, 'binary/valid type')
    require(np.isfinite(area).all() and (area>0).all(), 'nonfinite/nonpositive area')
    require(np.isin(classes,CODES).all(), 'invalid land-cover code')
    require(np.isin(y[valid],[0,1]).all(), 'invalid evaluated label')
    masks=(valid & pred & (y==1),valid & pred & (y==0),valid & ~pred & (y==1),valid & ~pred & (y==0))
    out=np.array([[area[m & (classes==code)].sum(dtype=np.float64) for m in masks] for code in CODES])
    pooled=np.array([area[m].sum(dtype=np.float64) for m in masks])
    require(np.allclose(out.sum(axis=0),pooled,rtol=2e-14,atol=1e-7),'class accounting conservation')
    counts=np.array([np.count_nonzero(valid & (classes==code)) for code in CODES])
    return out,pooled,counts

def ratio(n,d): return float(n/d) if d>0 else None

def metrics(v):
    tp,fp,fn,tn=map(float,v); total=tp+fp+fn+tn; ref=tp+fn; predicted=tp+fp
    return dict(tp_m2=tp,fp_m2=fp,fn_m2=fn,tn_m2=tn,evaluated_m2=total,reference_m2=ref,predicted_m2=predicted,signed_bias_m2=fp-fn,gross_error_m2=fp+fn,bias_percent=None if ref==0 else 100*(fp-fn)/ref,fpr=ratio(fp,fp+tn),fnr=ratio(fn,tp+fn),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),bias_km2_per_100km2=None if total==0 else (fp-fn)/total*100)

def csvwrite(path,rows):
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def bindings(paths): return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))}
def unchanged(before):
    for name,digest in before.items(): require(sha(inside(ROOT,name))==digest,'input changed: '+name)

ENGINE_STATE = None

def worker_init():
    global ENGINE_STATE
    pkg=ROOT/'results/selected-lightgbm/package-v2'
    core=module('q1_worker_core',ROOT/'tools/benchmark_core.py')
    portable=module('q1_worker_portable',pkg/'infer.py'); model=portable.load_bundle()
    import lightgbm as lgb
    import numeric
    spec=model['models'][model['model_id']]
    engines={domain:lgb.Booster(model_file=str(inside(pkg,path))) for domain,path in spec['files'].items()}
    ENGINE_STATE=(core,portable,model,numeric,spec,engines)

def infer_tile(task):
    row,output,resume=task
    core,portable,model,numeric,spec,engines=ENGINE_STATE
    src=ROOT/'results/attachment1-search/cache/devtiles'/f'{row["id"]}.npz'
    with np.load(src,allow_pickle=False) as z: x,mask,y,valid,area=(z[k] for k in ('x','input_mask','y','valid','area'))
    require(valid.dtype==np.bool_ and not (valid & ~mask).any(),'evaluation outside input mask')
    require(x.shape==(5,256,256) and x.dtype==np.float32 and mask.shape==(256,256) and mask.dtype==np.bool_,'input shape/type')
    require(np.isfinite(x).all() and (x>=0).all() and (x<=1).all() and (x[:,~mask]==0).all(),'input normalization/mask contract')
    expected=core.pixel_areas(Affine(*row['transform'][:6]),rasterio.crs.CRS.from_user_input(row['crs']),*valid.shape)
    require(np.array_equal(expected,area),'independent geodesic area mismatch')
    resumed=None
    if resume:
        previous=inside(ROOT,resume)/'predictions'/f'{row["id"]}.npz'
        receipt=load(inside(ROOT,resume)/'interruption-receipt.json')
        if str(previous.relative_to(ROOT)) in receipt['completed_files']:
            require(previous.exists(),'bound resume file missing')
            require(receipt['completed_files'].get(str(previous.relative_to(ROOT)))==sha(previous),'resume checksum mismatch')
            with np.load(previous,allow_pickle=False) as z:
                require(set(z.files)=={'binary','probability','input_mask','valid','y','area'},'resume NPZ fields')
                for key,a in [('input_mask',mask),('valid',valid),('y',y),('area',area)]: require(np.array_equal(z[key],a),'resume/cache mismatch: '+key)
                scores,pred=z['probability'],z['binary']
            require(np.array_equal(pred,portable.threshold_probability(scores,mask,.72)),'resume threshold mismatch')
            resumed=dict(path=str(previous.relative_to(ROOT)),sha256=sha(previous),original_script_sha256=receipt['original_script_sha256'])
    if resumed is None:
        scores=numeric.predict_input(spec,engines,x,mask,row['region'],model['numeric_protocol'],tile_position=0)
        pred=portable.threshold_probability(scores,mask,model['thresholds'][row['region']])
    require(np.array_equal(pred,threshold(scores,mask)),'float64 threshold mismatch')
    confusion(pred,y,valid,area,np.zeros(valid.shape,np.uint8))
    dest=Path(output)/'predictions'/f'{row["id"]}.npz'
    with dest.open('xb') as f: np.savez_compressed(f,binary=pred,probability=scores,input_mask=mask,valid=valid,y=y,area=area)
    print(f'inferred tile {row["id"]}'+(' (validated resume)' if resumed else ''),flush=True)
    return dict(id=row['id'],region=row['region'],block=row['block'],path=str(dest.relative_to(ROOT)),sha256=sha(dest),source_path=str(src.relative_to(ROOT)),source_sha256=sha(src),shape=list(valid.shape),transform=row['transform'][:6],crs=row['crs'],bounds=row['bounds'],area_check='bitwise equal benchmark_core.pixel_areas',evaluated_m2=float(area[valid].sum()),resumed_from=resumed)

def infer(output, resume=False):
    require(not output.exists(),'refuse output overwrite')
    cache=ROOT/'results/attachment1-search/cache'; pkg=ROOT/'results/selected-lightgbm/package-v2'
    manifest=load(cache/'manifest.json'); protocol=load(ROOT/'search_protocol.json'); splitpath=inside(ROOT,protocol['source_split']); split=load(splitpath)
    require(sha(splitpath)==manifest['source_split_sha256'],'split SHA mismatch')
    require(sha(ROOT/'search_protocol.json')==manifest['protocol_sha256'],'protocol SHA mismatch')
    rows=manifest['dev_tiles']; val={r['id']:r for r in split['tiles'] if r['split']=='val'}
    require(len(rows)==len(val)==146 and {r['id'] for r in rows}==set(val),'146 val identity mismatch')
    inputs=[Path(__file__),ROOT/'tools/benchmark_core.py',cache/'manifest.json',ROOT/'search_protocol.json',splitpath,pkg/'SHA256SUMS.json']
    for name,digest in manifest['files'].items():
        path=inside(cache,name); require(sha(path)==digest,'cache SHA mismatch: '+name); inputs.append(path)
    # Import the original area function before portable infer adds its own numeric module directory.
    core=module('q1_real_core',ROOT/'tools/benchmark_core.py')
    portable=module('q1_portable',pkg/'infer.py'); model=portable.load_bundle()
    require(model['binding']['parent_manifest_sha256']==sha(cache/'manifest.json'),'parent manifest binding')
    require(model['thresholds']=={'east':.72,'west':.72},'threshold changed')
    spec=model['models'][model['model_id']]
    require(spec['epoch']==1600 and spec['config']['leaves']==255 and spec['config']['domain']=='experts','frozen model differs')
    require(len(model['numeric_protocol']['data']['feature_columns']['multiscale'])==45,'feature count differs')
    inputs += [inside(pkg,n) for n in load(pkg/'SHA256SUMS.json')]
    if resume:
        old=inside(ROOT,resume); receipt=load(old/'interruption-receipt.json')
        snapshot=inside(old,receipt.get('source_snapshot','inference-source-v1.py'))
        require(receipt['original_script_sha256']==sha(snapshot),'original source snapshot mismatch')
        require(receipt['model_manifest_sha256']==sha(pkg/'manifest.json') and receipt['model_checksum_sha256']==sha(pkg/'SHA256SUMS.json') and receipt['parent_manifest_sha256']==sha(cache/'manifest.json'),'resume model/cache binding mismatch')
        eq=load(old/'engine-cache-comparison.json'); require(eq['score_bitwise_equal_including_nan'] and eq['binary_equal'],'engine caching equivalence unproven')
        inputs += [old/'interruption-receipt.json',snapshot,old/'engine-cache-comparison.json']+[inside(ROOT,n) for n in receipt['completed_files']]
        if (old/'resume-validation.json').exists(): inputs.append(old/'resume-validation.json')
    before=bindings(inputs)
    output.mkdir(parents=True); (output/'predictions').mkdir()
    for row in rows: require(row['region']==val[row['id']]['region'] and row['block']==val[row['id']]['block'],'region/block mismatch')
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn'),initializer=worker_init) as pool:
        records=list(pool.map(infer_tile,[(r,str(output),resume) for r in rows]))
    unchanged(before)
    dump(output/'predictions-manifest.json',dict(status='complete',script_sha256=sha(Path(__file__)),inputs_before=before,inputs_after=before,model_unchanged=True,threshold=.72,comparison_dtype='float64 (portable score float32 promoted before comparison)',execution='3 spawned workers, 4 LightGBM threads per worker, cached original Boosters, original numeric.predict_input and threshold_probability; identical input validation',resume_count=sum(r['resumed_from'] is not None for r in records),independent_test=False,tiles=records))

def bootstrap(values, rows, repetitions=2000):
    rng=np.random.default_rng(20261129); blocks={r:sorted({t['block'] for t in rows if t['region']==r}) for r in ('east','west')}
    require([len(blocks[r]) for r in ('east','west')]==[6,8],'block counts differ')
    agg={r:np.array([values[[i for i,t in enumerate(rows) if t['region']==r and t['block']==b]].sum(axis=0) for b in blocks[r]]) for r in blocks}
    draws={r:agg[r][rng.integers(0,len(blocks[r]),size=(repetitions,len(blocks[r])))].sum(axis=1) for r in blocks}
    draws['all']=draws['east']+draws['west']; result=[]
    for region,v in draws.items():
        for j,code in enumerate(CODES):
            tp,fp,fn,tn=v[:,j,:].T; total=tp+fp+fn+tn
            for label,n,d in [('fpr',fp,fp+tn),('fnr',fn,tp+fn),('bias_km2_per_100km2',100*(fp-fn),total)]:
                a=np.divide(n,d,out=np.full_like(n,np.nan),where=d>0); good=a[np.isfinite(a)]
                result.append(dict(region=region,class_code=code,metric=label,lower_2_5=None if not len(good) else float(np.quantile(good,.025)),upper_97_5=None if not len(good) else float(np.quantile(good,.975)),defined_replicates=len(good),replicates=repetitions))
    return result

def analyze(output,lcpath):
    require(output.exists() and not (output/'analysis').exists(),'missing inference or refuse analysis overwrite')
    pm=load(output/'predictions-manifest.json'); lc=load(lcpath)
    require(pm['script_sha256']==sha(Path(__file__)),'script changed since inference')
    unchanged(pm['inputs_before']); rows=pm['tiles']; cover={t['tile_id']:t for t in lc['tiles']}
    require(set(cover)=={r['id'] for r in rows},'LC population mismatch')
    require(lc['split_sha256']==load(ROOT/'results/attachment1-search/cache/manifest.json')['source_split_sha256'],'LC split binding')
    paths=[Path(__file__),lcpath,output/'predictions-manifest.json']
    for t in lc['tiles']+lc['sources']:
        p=inside(ROOT,t['path']); require(sha(p)==t['sha256'],'LC SHA mismatch'); paths.append(p)
    for t in rows:
        p=inside(ROOT,t['path']); require(sha(p)==t['sha256'],'prediction SHA mismatch'); paths.append(p)
    before=bindings(paths); scenarios=[(dx,dy) for dy in (-1,0,1) for dx in (-1,0,1)]
    values=np.zeros((9,len(rows),len(CODES),4)); counts=np.zeros((9,len(rows),len(CODES)),int); pooled=np.zeros((len(rows),4))
    for i,t in enumerate(rows):
        c=cover[t['id']]; require(c['region']==t['region'] and c['shape']==t['shape'] and np.array_equal(c['transform'],t['transform']) and c['crs']==t['crs'],'LC grid mismatch')
        with np.load(inside(ROOT,t['path']),allow_pickle=False) as z: pred,y,valid,area=(z[k] for k in ('binary','y','valid','area'))
        with rasterio.open(inside(ROOT,c['sourcegrid']['path'])) as ds:
            w=Window(*c['local_source_window']); native=ds.read(1,window=w); tr=ds.window_transform(w); crs=ds.crs
        with rasterio.open(inside(ROOT,c['path'])) as ds: aligned=ds.read(1)
        for k,(dx,dy) in enumerate(scenarios):
            classes=np.zeros(valid.shape,np.uint8)
            reproject(native,classes,src_transform=tr*Affine.translation(dx,dy),src_crs=crs,src_nodata=0,dst_transform=Affine(*t['transform']),dst_crs=t['crs'],dst_nodata=0,resampling=Resampling.nearest)
            if dx==dy==0: require(np.array_equal(classes,aligned),'native zero shift differs from aligned')
            values[k,i],p,counts[k,i]=confusion(pred,y,valid,area,classes)
            if k==0: pooled[i]=p
            else: require(np.array_equal(pooled[i],p),'global confusion changed by LC shift')
        if (i+1)%20==0: print(f'classified {i+1}/146',flush=True)
    dest=output/'analysis'; dest.mkdir(); classrows=[]; tilerows=[]; summary={}
    for region in ('all','east','west'):
        ix=[i for i,t in enumerate(rows) if region=='all' or t['region']==region]; globalv=pooled[ix].sum(axis=0)
        base=values[4,ix].sum(axis=0); total=metrics(globalv)
        total.update(tile_count=len(ix),block_count=len({rows[i]['block'] for i in ix}),tile_area_mae_m2=float(np.abs(pooled[ix,1]-pooled[ix,2]).mean()),sum_abs_class_bias_m2=float(np.abs(base[:,1]-base[:,2]).sum()),sum_abs_tile_bias_m2=float(np.abs(pooled[ix,1]-pooled[ix,2]).sum()))
        summary[region]=total
        for k,(dx,dy) in enumerate(scenarios):
            current=values[k,ix].sum(axis=0)
            require(np.allclose(current.sum(axis=0),globalv,rtol=3e-14,atol=1e-6),'pooled class conservation')
            for j,code in enumerate(CODES):
                m=metrics(current[j]); support=[i for i in ix if counts[k,i,j]>0]
                classrows.append(dict(region=region,dx=dx,dy=dy,class_code=code,class_name=NAMES[j],**m,fp_share_of_region=ratio(m['fp_m2'],total['fp_m2']),fn_share_of_region=ratio(m['fn_m2'],total['fn_m2']),valid_pixels=int(counts[k,ix,j].sum()),tile_support=len(support),block_support=len({rows[i]['block'] for i in support})))
    for i,t in enumerate(rows):
        for j,code in enumerate(CODES): tilerows.append(dict(tile_id=t['id'],region=t['region'],block=t['block'],class_code=code,class_name=NAMES[j],valid_pixels=int(counts[4,i,j]),**metrics(values[4,i,j])))
    tiles=[dict(tile_id=t['id'],region=t['region'],block=t['block'],**metrics(pooled[i]),absolute_bias_m2=float(abs(pooled[i,1]-pooled[i,2]))) for i,t in enumerate(rows)]
    ranges=[]
    for region in ('all','east','west'):
        for code in CODES:
            group=[r for r in classrows if r['region']==region and r['class_code']==code]; d=dict(region=region,class_code=code)
            for key in ('fp_m2','fn_m2','signed_bias_m2','gross_error_m2','fp_share_of_region','fn_share_of_region'):
                v=[r[key] for r in group if r[key] is not None]; d[key+'_min']=min(v) if v else None; d[key+'_max']=max(v) if v else None
            ranges.append(d)
    overlaps=[]
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            x0=max(a['bounds'][0],b['bounds'][0]); y0=max(a['bounds'][1],b['bounds'][1]); x1=min(a['bounds'][2],b['bounds'][2]); y1=min(a['bounds'][3],b['bounds'][3])
            if x1-x0>1e-12 and y1-y0>1e-12: overlaps.append(dict(tile_a=a['id'],tile_b=b['id'],intersection_bounds=[x0,y0,x1,y1]))
    csvwrite(dest/'class-scenarios.csv',classrows); csvwrite(dest/'tile-class.csv',tilerows); csvwrite(dest/'tiles.csv',tiles); csvwrite(dest/'shift-ranges.csv',ranges); csvwrite(dest/'bootstrap.csv',bootstrap(values[4],rows))
    unchanged(before); unchanged(pm['inputs_before'])
    report=dict(status='complete',summary=summary,threshold=.72,scenarios=[dict(dx=x,dy=y) for x,y in scenarios],overlap_pairs=overlaps,geometry_overlap_test='Strict positive-area axis-aligned bounds intersection; tolerance 1e-12 degrees. Adjacent edges are not overlaps.',conservation='Every scenario retains all valid pixels including class 0. Class sums equal pooled confusion within float64 summation tolerance; direct pooled arrays bitwise identical in all 9 scenarios.',units='m2 except explicitly km2/percent columns; area is cached WGS84 geodesic pixel area independently recomputed exactly, never fixed 100m2',denominators=dict(bias_percent='100*(FP-FN)/(TP+FN)',fpr='FP/(FP+TN)',fnr='FN/(TP+FN)',precision='TP/(TP+FP)',recall='TP/(TP+FN)',fp_share_of_region='class FP / all-class FP in stated region',fn_share_of_region='class FN / all-class FN in stated region',bias_km2_per_100km2='100*(FP-FN)/(TP+FP+FN+TN)',undefined='null in JSON and blank in CSV when denominator zero'),interpretation=['Label 1 semantics remain unverified: estimates are attachment label-1 areas, not confirmed new inundation.','All 146 tiles were seen development/validation data, never independent test; no fitting or threshold selection.','WorldCover 2021 v200 is an annual external land-cover proxy, not pixel truth nor confirmed same-event land cover.','Associations are posthoc and do not establish causal effects of land cover.','sum(abs(class FP-class FN)) >= abs(sum(class FP-class FN)); FP and FN can cancel within and between classes.','Gross pixel error area FP+FN differs from per-tile absolute net area error; tile area MAE is mean(abs(tile FP-tile FN)).','Adjacent sampled tiles and any listed overlaps do not constitute an independently sampled complete municipal area.','Nine fixed source-grid shifts of -1/0/+1 WorldCover native pixel, nearest resampling, leave predictions, labels, and areas unchanged.','Bootstrap: 2000 resamples of 6 east and 8 west blocks independently with replacement, seed 20261129; percentile intervals describe conditional spatial variability, exclude model retraining, land-cover product errors, and event-external generalization.'],bootstrap_repetitions=2000,inputs_before=before,inputs_after=before,model_unchanged=True,outputs={str(p.relative_to(ROOT)):sha(p) for p in dest.iterdir() if p.is_file()})
    dump(dest/'report.json',report); print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['infer','analyze']); p.add_argument('--output',default='results/attachment1-landcover-area-v1'); p.add_argument('--resume-v1',action='store_true'); p.add_argument('--resume-from',default=''); p.add_argument('--landcover',default='results/attachment1-landcover-source-v1/manifest.json'); a=p.parse_args()
    output=inside(ROOT,a.output); require(output!=ROOT and output.is_relative_to(ROOT/'results'),'output outside results')
    if a.stage=='infer':
        require(not (a.resume_v1 and a.resume_from),'choose only one resume source')
        infer(output,'results/attachment1-landcover-area-v1' if a.resume_v1 else a.resume_from)
    else: analyze(output,inside(ROOT,a.landcover))
if __name__=='__main__': main()

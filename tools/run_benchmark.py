"""Reproducible event-held-out comparison. Run only after downloader and tests."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import json, hashlib, time, csv, platform, resource
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
from lightgbm import LGBMClassifier
import lightgbm, scipy, sklearn
from benchmark_core import *
ROOT=Path(__file__).resolve().parents[1]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    protocol=json.loads((ROOT/'benchmark_protocol.json').read_text())
    manifest=json.loads((ROOT/'data/sen1floods11/manifest.json').read_text())
    validate_manifest(manifest)
    frozen_path=ROOT/'data/sen1floods11/frozen_selection.json'
    frozen=json.loads(frozen_path.read_text())
    assert [(r['chip'],r['event'],r['split']) for r in frozen['chips']]==[(r['chip'],r['event'],r['split']) for r in manifest['chips']]
    tracked=['benchmark_protocol.json','data/sen1floods11/manifest.json','data/sen1floods11/frozen_selection.json','tools/benchmark_core.py','tools/run_benchmark.py','tools/download_benchmark.py','tools/test_benchmark_core.py']
    start_hashes={p:sha(ROOT/p) for p in tracked}
    assert protocol['lee']=={'window':5,'enl':4.0,'domain':'linear_power'} and protocol['context_windows']==[3,7], 'unsupported feature configuration'
    out=ROOT/'results/sen1floods11-pilot'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists(): raise RuntimeError('Existing completed run: preserve it; choose a new run directory explicitly')
    started=time.time(); data=[]; metadata=[]
    for row in manifest['chips']:
        for f in row['files'].values(): assert sha(ROOT/f['path'])==f['sha256'],'data hash changed'
        image,y,valid,area,bounds=read_tile(ROOT,row)
        sar_valid=input_valid(image)
        common=valid & (uniform_filter(sar_valid.astype(float),size=7,mode='reflect')>=0.5)
        assert common.any(),row['chip']
        data.append((row,image,y,common,area,sar_valid))
        metadata.append({'chip':row['chip'],'event':row['event'],'split':row['split'],'bounds':bounds,
                         'pixels':int(y.size),'label_valid_pixels':int(np.isin(y,[0,1]).sum()),
                         'evaluated_pixels':int(common.sum()),'water_pixels':int(((y==1)&common).sum()),
                         'evaluated_km2':float(area[common].sum()/1e6)})
    # Avoid geographic duplicate accounting; no selected chips may overlap in area.
    for i,a in enumerate(metadata):
        for b in metadata[i+1:]:
            x=max(a['bounds'][0],b['bounds'][0]); X=min(a['bounds'][2],b['bounds'][2])
            y=max(a['bounds'][1],b['bounds'][1]); Y=min(a['bounds'][3],b['bounds'][3])
            assert X-x<=1e-9 or Y-y<=1e-9,('geographic overlap',a['chip'],b['chip'])
    (out/'data_audit.json').write_text(json.dumps(metadata,indent=2))
    train=[d for d in data if d[0]['split']=='train']; val=[d for d in data if d[0]['split']=='val']; test=[d for d in data if d[0]['split']=='test']
    # Same pixel indices for every tree; sampling is uniform, never class balanced.
    indices={}
    for row,im,y,v,a,sv in train:
        rng=np.random.default_rng(int(hashlib.sha256((str(protocol['seed'])+row['chip']).encode()).hexdigest()[:16],16))
        ii=np.flatnonzero(v); indices[row['chip']]=rng.choice(ii,min(len(ii),protocol['samples_per_train_chip']),replace=False)
    results=[]; per_chip=[]; per_event=[]; selected=[]
    for name in protocol['models']:
        t0=time.perf_counter(); model=None
        if name.startswith('lgb_'):
            mode=name.removeprefix('lgb_'); xs=[]; ys=[]; ws=[]
            for row,im,y,v,a,sv in train:
                ii=indices[row['chip']]; f=feature_stack(im,sv,mode)
                xs.append(f.reshape(-1,f.shape[-1])[ii]); ys.append(y.ravel()[ii]); ws.append(a.ravel()[ii])
            X=np.concatenate(xs); Y=np.concatenate(ys); W=np.concatenate(ws); W/=W.mean()
            model=LGBMClassifier(**protocol['tree'],random_state=protocol['seed'],n_jobs=protocol['threads'],verbosity=-1,deterministic=True,force_col_wise=True)
            model.fit(X,Y,sample_weight=W)
            model.booster_.save_model(str(out/(name+'.txt')))
            def predict(im,sv):
                f=feature_stack(im,sv,mode); flat=f.reshape(-1,f.shape[-1])
                return model.booster_.predict(flat,num_threads=protocol['threads']).reshape(im.shape[1:])
            thresholds=np.array(protocol['probability_thresholds'])
        else:
            band=0 if name.endswith('vv') else 1
            def predict(im,sv):
                filtered=lee(im,sv) if name.startswith('lee_') else im
                return -filtered[band]
            thresholds=np.arange(5.,30.01,.5)
        train_seconds=time.perf_counter()-t0
        counts=np.zeros((len(thresholds),4)); t1=time.perf_counter()
        for row,im,y,v,a,sv in val: counts+=threshold_counts(predict(im,sv),y,v,a,thresholds)
        scores=np.divide(2*counts[:,0],2*counts[:,0]+counts[:,1]+counts[:,2],out=np.zeros(len(thresholds)),where=(2*counts[:,0]+counts[:,1]+counts[:,2])>0)
        best=int(np.argmax(scores)); threshold=float(thresholds[best])
        val_seconds=time.perf_counter()-t1
        selected.append({'method':name,'threshold':threshold,'val_f1':float(scores[best]),'threshold_grid':thresholds.tolist(),'validation_counts':counts.tolist()})
        # Selected thresholds persisted BEFORE test scoring; test is never used in selection.
        (out/'validation_selection.json').write_text(json.dumps(selected,indent=2))
        total=np.zeros(4); event_counts={}; elapsed=0.
        for row,im,y,v,a,sv in test:
            t2=time.perf_counter(); score=predict(im,sv); pred=score>=threshold; elapsed+=time.perf_counter()-t2
            assert np.isfinite(score[v]).all(),name
            c=confusion(y,pred,v,a); total+=c; event_counts.setdefault(row['event'],np.zeros(4)); event_counts[row['event']]+=c
            per_chip.append({'method':name,'chip':row['chip'],'event':row['event'],**metrics(c),'tp_m2':float(c[0]),'fp_m2':float(c[1]),'fn_m2':float(c[2]),'tn_m2':float(c[3])})
            # Persist georeferenced predictions; 255 is NoData, never a dry prediction.
            with rasterio.open(ROOT/row['files']['LabelHand']['path']) as src: profile=src.profile.copy()
            profile.update(dtype='uint8',nodata=255,count=1,compress='deflate')
            dest=out/'predictions'/name; dest.mkdir(parents=True,exist_ok=True)
            with rasterio.open(dest/(row['chip']+'.tif'),'w',**profile) as dst: dst.write(np.where(v,pred.astype('uint8'),255).astype('uint8'),1)
        events=[]
        for event,c in event_counts.items():
            m=metrics(c); events.append(m); per_event.append({'method':name,'event':event,**m})
        result={'method':name,'threshold':threshold,'val_f1':float(scores[best]),**metrics(total),
                'macro_event_f1':float(np.mean([m['f1'] for m in events if m['f1'] is not None])) if any(m['f1'] is not None for m in events) else None,
                'macro_event_f1_valid_count':sum(m['f1'] is not None for m in events),
                'train_seconds':train_seconds,'validation_seconds':val_seconds,'test_feature_and_predict_seconds':elapsed,
                'test_seconds_per_Mpix':elapsed/(sum(d[1].shape[1]*d[1].shape[2] for d in test)/1e6),
                'train_samples':sum(len(i) for i in indices.values()) if model else 0}
        results.append(result); print(json.dumps(result),flush=True)
    assert all(sha(ROOT/p)==h for p,h in start_hashes.items()),'inputs or code changed during run'
    record={'start_hashes':start_hashes,'protocol_sha256':sha(ROOT/'benchmark_protocol.json'),'manifest_sha256':sha(ROOT/'data/sen1floods11/manifest.json'),
            'code_sha256':{f:sha(ROOT/'tools'/f) for f in ['benchmark_core.py','run_benchmark.py','download_benchmark.py']},
            'versions':{'python':platform.python_version(),'numpy':np.__version__,'rasterio':rasterio.__version__,'lightgbm':lightgbm.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},
            'elapsed_seconds':time.time()-started,'peak_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            'rows':results,'protocol':protocol}
    (out/'metrics.json').write_text(json.dumps(record,indent=2))
    for filename,rows in [('metrics.csv',results),('per_chip.csv',per_chip),('per_event.csv',per_event)]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('DONE',out,flush=True)
if __name__=='__main__': main()

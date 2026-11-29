"""Post-hoc error geometry and descriptive rate decomposition, no refitting."""
from pathlib import Path
import json,csv,hashlib,itertools,math,os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/.mplconfig'))
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from run_attachment1 import read_tile
OUT=ROOT/'results/attachment1-error-geometry'
RUN=ROOT/'results/attachment1-spatial'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def f1_rates(pi,tpr,fpr):return 2*pi*tpr/(pi*(1+tpr)+(1-pi)*fpr)
def decompose():
    rows=list(csv.DictReader((RUN/'summary.csv').open()))
    d={}
    for region in ('east','west'):
        r=next(r for r in rows if r['population']=='primary_'+region and r['model']=='lgb_fusion' and r['op']=='f1')
        tp,fp,fn,tn=[float(r[k]) for k in ('tp_m2','fp_m2','fn_m2','tn_m2')]
        d[region]=dict(pi=(tp+fn)/(tp+fp+fn+tn),tpr=tp/(tp+fn),fpr=fp/(fp+tn),f1=float(r['f1']))
    e,w=d['east'],d['west']; contrib={k:0.0 for k in ('pi','tpr','fpr')}
    for perm in itertools.permutations(contrib):
        state={k:e[k] for k in contrib};before=f1_rates(**state)
        for k in perm:
            state[k]=w[k];after=f1_rates(**state);contrib[k]+=(after-before)/6;before=after
    assert math.isclose(sum(contrib.values()),w['f1']-e['f1'],abs_tol=1e-12)
    return dict(regions=d,west_prevalence_east_rates_f1=f1_rates(w['pi'],e['tpr'],e['fpr']),shapley_f1_change=contrib,note='Exact descriptive decomposition of F1 differences using class prevalence, recall and false-positive rate; NOT causal attribution or independent intervention.')
def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'geometry.json').exists(),'refuse overwrite'
    split=json.loads((ROOT/'problem/data/attachment1/split.json').read_text());p=json.loads((ROOT/'attachment1_protocol.json').read_text())
    rows=[r for r in split['tiles'] if r['split']=='test' and r['id'] not in p['primary_test_exclude_ids']]
    details=[];pred_hash={};meta=list(csv.DictReader((ROOT/'problem/data/attachment1/metadata-v2.csv').open()));meta={int(r['id']):r for r in meta}
    for row in rows:
        image,mask,y,valid,area,profile,_=read_tile(ROOT,row)
        preds={}
        for method in ('sar_threshold','lgb_fusion','lgb_fusion_context'):
            path=RUN/'predictions'/f'{method}_f1'/f'{row["id"]}.tif';pred_hash[str(path.relative_to(ROOT))]=sha(path)
            with rasterio.open(path) as src:preds[method]=src.read(1)==1
        pos=y==1;neg=~pos
        topos=distance_transform_edt(neg) if pos.any() else np.full(y.shape,np.inf)
        toneg=distance_transform_edt(pos) if neg.any() else np.full(y.shape,np.inf)
        rr,cc=np.indices(y.shape);edge=np.minimum.reduce([rr+1,cc+1,y.shape[0]-rr,y.shape[1]-cc])
        pad=(image[:4]==0).all(0)&(image[4]>=254.5)
        def km(m):return float(area[valid&m].sum()/1e6)
        fused=preds['lgb_fusion'];base=preds['sar_threshold'];ctx=preds['lgb_fusion_context']
        fp=neg&fused;fn=pos&~fused
        rec=dict(id=row['id'],region=row['region'],block=row['block'],fp_km2=km(fp),fn_km2=km(fn),tp_km2=km(pos&fused),tn_km2=km(neg&~fused),
                 fp_near2_km2=km(fp&(topos<=2)),fp_far5_interior_km2=km(fp&(topos>5)&(edge>5)),fn_near2_km2=km(fn&(toneg<=2)),fn_far5_interior_km2=km(fn&(toneg>5)&(edge>5)),
                 fp_on_dark_sar_km2=km(fp&(image[4]<=38.25)),fn_on_bright_sar_km2=km(fn&(image[4]>38.25)),fp_padding_km2=km(fp&pad),fn_padding_km2=km(fn&pad),
                 base_fp_removed_km2=km(neg&base&~fused),base_fp_added_km2=km(neg&~base&fused),base_fn_fixed_km2=km(pos&~base&fused),base_tp_lost_km2=km(pos&base&~fused),
                 fusion_fp_removed_by_context_km2=km(neg&fused&~ctx),fusion_fp_added_by_context_km2=km(neg&~fused&ctx),fusion_tp_lost_by_context_km2=km(pos&fused&~ctx),fusion_fn_fixed_by_context_km2=km(pos&~fused&ctx),
                 max_input_corner_offset_pixels=max(float(meta[row['id']]['max_sar_corner_offset_pixels']),float(meta[row['id']]['max_optical_corner_offset_pixels'])))
        details.append(rec)
    summary={}
    for region in ('east','west'):
        group=[r for r in details if r['region']==region]
        s={k:sum(r[k] for r in group) for k in group[0] if k.endswith('_km2')}
        s.update(tiles=len(group),max_input_corner_offset_pixels=max(r['max_input_corner_offset_pixels'] for r in group))
        for name,den in [('fp_near2_km2','fp_km2'),('fp_far5_interior_km2','fp_km2'),('fn_near2_km2','fn_km2'),('fn_far5_interior_km2','fn_km2'),('fp_on_dark_sar_km2','fp_km2')]:s[name.replace('_km2','_fraction')]=s[name]/s[den]
        summary[region]=s
    west=sorted([r for r in details if r['region']=='west'],key=lambda r:r['fp_km2'],reverse=True)
    selected=[r['id'] for r in west[:2]]
    fnworst=sorted([r for r in details if r['region']=='west'],key=lambda r:r['fn_km2'],reverse=True)
    selected.append(next(r['id'] for r in fnworst if r['id'] not in selected))
    fig,axes=plt.subplots(3,5,figsize=(15,9),constrained_layout=True)
    cmap=ListedColormap(['#f3f4f6','#2563eb','#ef4444','#f59e0b'])
    for j,i in enumerate(selected):
        row=next(r for r in rows if r['id']==i);im,mask,y,v,a,profile,_=read_tile(ROOT,row)
        with rasterio.open(RUN/'predictions/lgb_fusion_f1'/f'{i}.tif') as s:pr=s.read(1)
        err=np.zeros(y.shape);err[(y==1)&(pr==1)]=1;err[(y==0)&(pr==1)]=2;err[(y==1)&(pr==0)]=3
        axes[j,0].imshow(np.dstack([np.nan_to_num(np.moveaxis(im[:3],0,-1)/255),mask]))
        axes[j,1].imshow(im[4],cmap='gray',vmin=0,vmax=255)
        axes[j,2].imshow(y,cmap='Blues',vmin=0,vmax=1)
        axes[j,3].imshow(np.ma.array(pr,mask=~v),cmap='Blues',vmin=0,vmax=1)
        axes[j,4].imshow(np.ma.array(err,mask=~v),cmap=cmap,vmin=0,vmax=3)
        for k in range(5):axes[j,k].set_xticks([]);axes[j,k].set_yticks([])
        axes[j,0].set_ylabel(f'Tile {i}: '+('high FP' if j<2 else 'high FN'))
    for ax,title in zip(axes[0],['Optical DN 1/2/3\n(unconfirmed RGB)','SAR HH DN','Provided label','Raw fusion prediction','Errors: red FP, orange FN']):ax.set_title(title)
    fig.suptitle('West error diagnosis: top two FP tiles and largest remaining FN tile\nPurposefully selected failure cases, not representative samples')
    fig.savefig(OUT/'failure_examples.png',dpi=160);plt.close(fig)
    result=dict(status='complete',posthoc=True,methods='Frozen f1 operating point, raw fusion error masks; no model refitting or parameter selection',boundary_note='Distance measured in each tile to nearest opposite label. Far>5px counts also exclude a 5px tile edge so unobserved neighboring labels cannot invalidate the lower bound. This diagnoses extent of boundary error, not independent map registration.',summary=summary,rate_decomposition=decompose(),failure_example_ids=selected,tiles=details,provenance=dict(script_sha256=sha(Path(__file__)),split_sha256=sha(ROOT/'problem/data/attachment1/split.json'),run_sha256=sha(RUN/'run.json'),prediction_sha256=pred_hash))
    (OUT/'geometry.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('summary','rate_decomposition','failure_example_ids')},indent=2))
if __name__=='__main__':main()

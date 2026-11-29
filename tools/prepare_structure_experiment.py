"""Prepare a new spatial calibration split and identical sparse supervision.
Never reads original-test rasters, never changes the original experiment.
"""
from pathlib import Path
import hashlib,json
from collections import Counter
import numpy as np
from run_attachment1 import read_tile,paths
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/attachment1-structure'
SEED=20261128
CORE=64;HALO=32;PATCH=128;POINTS=256;PATCHES=2

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    source_path=ROOT/'problem/data/attachment1/split.json'
    source=json.loads(source_path.read_text())
    split_path=ROOT/'structure_split.json'
    cache=OUT/'data-cache'
    assert not split_path.exists(),'split already frozen'
    assert not cache.exists(),'cache already exists'
    cache.mkdir(parents=True);(cache/'tiles').mkdir()
    cuts={region:float(np.quantile([r['center'][1] for r in source['tiles'] if r['split']=='train' and r['region']==region],.70)) for region in ('east','west')}
    rows=[]
    for r in source['tiles']:
        rr={k:r[k] for k in ('id','region','block','bounds','center')};rr['original_split']=r['split']
        if r['split']=='train':
            cut=cuts[r['region']]
            role='fit' if r['bounds'][3]<cut-.011 else 'internal_calibration' if r['bounds'][1]>cut+.011 else 'internal_buffer'
        elif r['split']=='val':role='seen_outer_benchmark'
        else:role='excluded_original_'+r['split']
        rr['role']=role;rows.append(rr)
    split=dict(schema=1,source_split_sha256=sha(source_path),cut_quantile=.70,cuts_latitude=cuts,buffer_degrees=.011,
               interpretation='Exploratory architecture comparison; internal calibration is carved geometrically from original training; original validation is a previously seen outer benchmark, not a pristine test; original test is never loaded.',tiles=rows)
    split_path.write_text(json.dumps(split,indent=2)+'\n')
    fit=[r for r in rows if r['role']=='fit'];n=len(fit)*PATCHES
    xx=np.lib.format.open_memmap(cache/'train_x.npy',mode='w+',dtype='float32',shape=(n,5,PATCH,PATCH))
    yy=np.lib.format.open_memmap(cache/'train_targets.npy',mode='w+',dtype='float32',shape=(n,POINTS))
    ii=np.lib.format.open_memmap(cache/'train_indices.npy',mode='w+',dtype='int64',shape=(n,POINTS))
    srcmap={r['id']:r for r in source['tiles']};patchmeta=[];source_hashes={};evalmeta=[];j=0
    for number,row in enumerate(rows):
        role=row['role']
        if role not in ('fit','internal_calibration','seen_outer_benchmark'):continue
        assert row['original_split']!='test'
        for layer,rel in paths(row['id']).items():
            value=sha(ROOT/rel);assert value==srcmap[row['id']]['files'][layer]['sha256']
            source_hashes[str(rel)]=value
        im,mask,y,valid,area,profile,_=read_tile(ROOT,srcmap[row['id']])
        x=np.nan_to_num(im,nan=0.).astype('float32')/255.
        assert x.shape==(5,256,256)
        if role=='fit':
            rng=np.random.default_rng(int(hashlib.sha256(f'{SEED}:structure:{row["id"]}'.encode()).hexdigest()[:16],16))
            cells=[(r,c) for r in range(0,256,CORE) for c in range(0,256,CORE) if valid[r:r+CORE,c:c+CORE].sum()>=POINTS]
            selected=rng.choice(len(cells),PATCHES,replace=False)
            padded=np.pad(x,((0,0),(HALO,HALO),(HALO,HALO)),mode='reflect')
            for k in selected:
                r,c=cells[k];choices=np.flatnonzero(valid[r:r+CORE,c:c+CORE]);indices=np.sort(rng.choice(choices,POINTS,replace=False))
                xx[j]=padded[:,r:r+PATCH,c:c+PATCH];ii[j]=indices;yy[j]=y[r:r+CORE,c:c+CORE].ravel()[indices]
                patchmeta.append(dict(id=row['id'],region=row['region'],core_row=r,core_col=c,indices=indices.tolist()))
                j+=1
        else:
            np.savez_compressed(cache/'tiles'/f'{row["id"]}.npz',x=x,y=y,valid=valid,area=area)
            evalmeta.append(dict(id=row['id'],role=role,region=row['region'],valid_pixels=int(valid.sum()),evaluated_km2=float(area[valid].sum()/1e6),positive_pixels=int((valid&(y==1)).sum()),label_transform=list(profile['transform']),label_crs=str(profile['crs'])))
        if len(source_hashes)%150==0:print('prepared source files',len(source_hashes),flush=True)
    assert j==n
    xx.flush();yy.flush();ii.flush()
    manifest=dict(source_split_sha256=sha(source_path),structure_split_sha256=sha(split_path),source_files=source_hashes,
                  preparation_script_sha256=sha(Path(__file__)),core=CORE,halo=HALO,patch=PATCH,points_per_patch=POINTS,patches_per_fit_tile=PATCHES,seed=SEED,
                  total_supervised_points=int(n*POINTS),fit_tiles=len(fit),patches=patchmeta,evaluation_tiles=evalmeta,
                  note='Only listed sparse target labels are available to the training dataset. No augmented or extra supervised labels. Artificial reflect context never reads neighboring tiles.')
    manifest['cache_hashes']={str(p.relative_to(cache)):sha(p) for p in sorted(cache.rglob('*')) if p.is_file()}
    (cache/'train_meta.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(counts=dict(Counter(r['role'] for r in rows)),n_patches=n,supervised_points=n*POINTS,source_files=len(source_hashes),split_sha256=sha(split_path),manifest_sha256=sha(cache/'train_meta.json')),indent=2))
if __name__=='__main__':main()

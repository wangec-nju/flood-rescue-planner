"""Freeze geometry-only splits and input hashes before model fitting."""
from pathlib import Path
import collections, hashlib, json, tarfile
import numpy as np
import rasterio
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'problem/data/attachment1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    out=BASE/'split.json'
    assert not out.exists(), 'frozen split already exists; do not overwrite'
    rows=[]
    for i in range(1001,2001):
        files={'label':BASE/f'tiles/labels/label_{i}.tif','sar':BASE/f'tiles/sar/after_gf3_hh_{i}.TIF','optical':BASE/f'tiles/optical/before_s2_{i}.TIF'}
        with rasterio.open(files['label']) as s:
            assert s.count==1 and (s.width,s.height)==(256,256) and s.crs.to_epsg()==4326
            bbox=list(s.bounds)
        x=(bbox[0]+bbox[2])/2;y=(bbox[1]+bbox[3])/2
        rows.append({'id':i,'bounds':bbox,'center':[x,y],'region':'west' if x<114 else 'east','block':f'{int(x*10)}_{int(y*10)}','files':{k:{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for k,p in files.items()}})
    cuts={}
    for region in ('west','east'):
        group=[r for r in rows if r['region']==region]
        c1,c2=np.quantile([r['center'][0] for r in group],[.6,.8]).tolist();cuts[region]=[c1,c2]
        for r in group:
            left,_,right,_=r['bounds'];g=.011
            r['split']='train' if right<c1-g else ('val' if left>c1+g and right<c2-g else ('test' if left>c2+g else 'buffer'))
    # Exact file equality must not bridge retained partitions.
    for layer in ('sar','optical'):
        seen={}
        for r in rows:
            if r['split']=='buffer':continue
            h=r['files'][layer]['sha256'];prev=seen.setdefault(h,r['split'])
            assert prev==r['split'],f'duplicate {layer} crosses split'
    # Verify every extracted byte against the archived original.
    archive=BASE/'raw/Attachment1_Model_Training_Dataset.tar';n=0
    lookup={Path(v['path']).name:v['sha256'] for r in rows for v in r['files'].values()}
    with tarfile.open(archive) as t:
        for m in t:
            if not m.isfile():continue
            assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==lookup[Path(m.name).name]
            n+=1
    assert n==3000
    result={'schema':1,'seed':20261128,'method':'within each longitude region, geometry-only 60/80 percentiles; entire label footprint must clear each boundary by 0.011 degrees; no label stratification','cuts':cuts,'buffer_degrees':.011,'archive_sha256':sha(archive),'archive_members_verified':n,'counts':dict(collections.Counter(r['split'] for r in rows)),'tiles':rows}
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='tiles'},indent=2))
if __name__=='__main__':main()

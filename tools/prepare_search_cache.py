"""Prepare immutable full-training and seen-development caches for persistent search."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json
import numpy as np
from run_attachment1 import read_tile,paths
from benchmark_core import local_stats
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def rng_for(text):return np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:16],16))
def main():
 pp=ROOT/'search_protocol.json';p=json.loads(pp.read_text());sp=ROOT/p['source_split'];assert sha(sp)==p['source_split_sha256']
 source=json.loads(sp.read_text());fit=sorted([r for r in source['tiles'] if r['split']=='train'],key=lambda r:r['id']);dev=sorted([r for r in source['tiles'] if r['split']=='val'],key=lambda r:r['id']);assert(len(fit),len(dev))==(571,146)
 cache=ROOT/p['cache_dir'];assert not cache.exists();cache.mkdir(parents=True);(cache/'devtiles').mkdir()
 foldmap={};foldblocks={}
 for region in ('east','west'):
  groups=defaultdict(list)
  for r in dev:
   if r['region']==region:groups[r['block']].append(r)
  ordered=sorted(groups,key=lambda b:(np.mean([r['center'][1] for r in groups[b]]),np.mean([r['center'][0] for r in groups[b]]),b))
  foldblocks[region]=[a.tolist() for a in np.array_split(np.array(ordered),3)]
  for k,blocks in enumerate(foldblocks[region]):
   for block in blocks:foldmap[block]=k
 def mm(name,dtype,shape):return np.lib.format.open_memmap(cache/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
 tx=mm('train_x','float32',(1142,5,128,128));ty=mm('train_targets','float32',(1142,256));ti=mm('train_indices','int64',(1142,256))
 tf=mm('tree_train_features','float32',(292352,45));tr=mm('train_regions','int8',(292352,))
 dx=mm('dev_features','float32',(146,2048,45));dy=mm('dev_targets','uint8',(146,2048));dw=mm('dev_weights','float64',(146,2048));di=mm('dev_indices','int64',(146,2048))
 train_patches=[];devtiles=[];source_files={};j=0;d=0
 for k,row in enumerate(fit+dev):
  assert row['split'] in ('train','val')
  for layer,rel in paths(row['id']).items():
   h=sha(ROOT/rel);assert h==row['files'][layer]['sha256'];source_files[str(rel)]=h
  im,mask,y,valid,area,profile,_=read_tile(ROOT,row)
  x=np.nan_to_num(im,nan=0.).astype('float32')/255.
  features=list(x)
  for window in p['data']['context_windows']:
   for channel in x:
    mean,var,_=local_stats(channel,mask,window);features.extend([mean,np.sqrt(np.maximum(var,0))])
  features=np.stack(features,axis=-1).astype('float32');assert features.shape==(256,256,45) and np.isfinite(features[mask]).all()
  if row['split']=='train':
   rng=rng_for(f'20261128:structure:{row["id"]}')
   cells=[(r,c) for r in range(0,256,64) for c in range(0,256,64) if valid[r:r+64,c:c+64].sum()>=256]
   chosen=rng.choice(len(cells),2,replace=False);padded=np.pad(x,((0,0),(32,32),(32,32)),mode='reflect')
   for z in chosen:
    r,c=cells[z];indices=np.sort(rng.choice(np.flatnonzero(valid[r:r+64,c:c+64]),256,replace=False));rr=r+indices//64;cc=c+indices%64
    tx[j]=padded[:,r:r+128,c:c+128];ty[j]=y[rr,cc];ti[j]=indices;tf[j*256:(j+1)*256]=features[rr,cc];tr[j*256:(j+1)*256]=0 if row['region']=='east' else 1
    train_patches.append(dict(id=row['id'],region=row['region'],core_row=r,core_col=c,indices=indices.tolist()));j+=1
  else:
   indices=np.sort(rng_for(f'20261128:search-dev:{row["id"]}').choice(np.flatnonzero(valid),2048,replace=False))
   dx[d]=features.reshape(-1,45)[indices];dy[d]=y.ravel()[indices];dw[d]=area.ravel()[indices]*int(valid.sum())/2048;di[d]=indices
   np.savez_compressed(cache/'devtiles'/f'{row["id"]}.npz',x=x,y=y,valid=valid,input_mask=mask,area=area)
   devtiles.append(dict(id=row['id'],region=row['region'],block=row['block'],fold=foldmap[row['block']],bounds=row['bounds'],center=row['center'],valid_pixels=int(valid.sum()),positive_pixels=int((valid&(y==1)).sum()),positive_m2=float(area[valid&(y==1)].sum()),evaluated_m2=float(area[valid].sum()),transform=list(profile['transform']),crs=str(profile['crs'])));d+=1
  if (k+1)%50==0:print(f'prepared {k+1}/{len(fit)+len(dev)} tiles',flush=True)
 assert j==1142 and d==146
 for arr in (tx,ty,ti,tf,tr,dx,dy,dw,di):arr.flush()
 manifest=dict(schema=1,protocol_sha256=sha(pp),source_split_sha256=sha(sp),preparation_script_sha256=sha(Path(__file__)),train_ids=[r['id'] for r in fit],train_patches=train_patches,dev_tiles=devtiles,fold_blocks=foldblocks,source_files=source_files,
  sampling=dict(train_unique_supervised_pixels=292352,development_pixels=146*2048,development_weights='pixel area * valid population / 2048'),files={str(f.relative_to(cache)):sha(f) for f in sorted(cache.rglob('*')) if f.is_file()})
 (cache/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 summary=[]
 for fold in range(3):
  for region in ('east','west'):
   rs=[r for r in devtiles if r['fold']==fold and r['region']==region]
   assert rs and sum(r['positive_pixels'] for r in rs)>0
   summary.append(dict(fold=fold,region=region,tiles=len(rs),blocks=len({r['block'] for r in rs}),positive_km2=sum(r['positive_m2'] for r in rs)/1e6,total_km2=sum(r['evaluated_m2'] for r in rs)/1e6))
 (cache.parent/'data-summary.json').write_text(json.dumps(dict(fit_tiles=571,development_tiles=146,supervised_pixels=292352,source_files=len(source_files),folds=summary,manifest_sha256=sha(cache/'manifest.json')),indent=2)+'\n')
 print(json.dumps({'status':'complete','source_files':len(source_files),'folds':summary,'manifest_sha256':sha(cache/'manifest.json')},indent=2))
if __name__=='__main__':main()

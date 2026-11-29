"""Independent full-pixel area/land-cover accounting; no producer aggregation import."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from pyproj import Geod
ROOT=Path(__file__).resolve().parents[1]
CODES=(0,10,20,30,40,50,60,70,80,90,95,100)
KEYS=('tp_m2','fp_m2','fn_m2','tn_m2')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def safe(name):
 p=(ROOT/name).resolve();assert p.is_relative_to(ROOT);return p

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True);ap.add_argument('--landcover',default='results/attachment1-landcover-source-v1/manifest.json');ap.add_argument('--output',required=True);a=ap.parse_args()
 run=safe(a.run);out=safe(a.output);assert not out.exists()
 pm=load(run/'predictions-manifest.json');lcpath=safe(a.landcover);lc=load(lcpath);report=load(run/'analysis/report.json')
 assert pm['status']=='complete' and report['status']=='complete' and pm['threshold']==.72
 covers={t['tile_id']:t for t in lc['tiles']};assert len(covers)==len(pm['tiles'])==146
 split=load(ROOT/'problem/data/attachment1/split.json');assert set(covers)=={r['id'] for r in split['tiles'] if r['split']=='val'}
 allrows=list(csv.DictReader((run/'analysis/class-scenarios.csv').open()));lookup={(r['region'],int(r['dx']),int(r['dy']),int(r['class_code'])):r for r in allrows}
 assert len(lookup)==len(allrows)==3*9*12
 totals={};count_totals={};supports={};baseline=[];tile_errors=[];max_area=0.;max_class_difference=0.;align_mismatch=0;native={};geo=Geod(ellps='WGS84');tracked={}
 def bind(p,expected=None):
  p=Path(p);v=sha(p)
  if expected is not None:assert v==expected,str(p)
  tracked[str(p.relative_to(ROOT))]=v
  return p
 assert pm['model_unchanged'] and pm['inputs_before']==pm['inputs_after']
 assert pm['script_sha256']==sha(ROOT/'tools/analyze_attachment1_landcover_area.py')
 for name,expected in pm['inputs_before'].items():bind(safe(name),expected)
 bind(lcpath);bind(run/'predictions-manifest.json');bind(run/'analysis/report.json');bind(run/'analysis/class-scenarios.csv');bind(Path(__file__))
 for source in lc['sources']:
  p=bind(safe(source['path']),source['sha256'])
  with rasterio.open(p) as ds:
   assert ds.crs.to_epsg()==4326;native[source['path']]=(ds.read(1),ds.transform)
 for t in pm['tiles']:
  c=covers[t['id']];p=bind(safe(t['path']),t['sha256']);src=bind(safe(t['source_path']),t['source_sha256'])
  with np.load(p,allow_pickle=False) as z:pred=z['binary'];prob=z['probability'];mask=z['input_mask'];valid=z['valid'];y=z['y'];area=z['area']
  with np.load(src,allow_pickle=False) as z:
   for k,v in [('input_mask',mask),('valid',valid),('y',y),('area',area)]:assert np.array_equal(z[k],v)
  assert np.array_equal(pred,mask & (prob.astype(np.float64)>=.72)) and not (valid & ~mask).any()
  assert np.isin(y[valid],[0,1]).all() and np.isfinite(area).all() and (area>0).all()
  tr=Affine(*t['transform']);h,w=area.shape;assert tr.b==tr.d==0 and tr.a>0 and tr.e<0 and t['crs']=='EPSG:4326'
  # Independent ellipsoid polygon area for every row at three columns.
  for col in (0,w//2,w-1):
   x0=tr.c+tr.a*col;x1=x0+tr.a
   computed=[]
   for row in range(h):
    y0=tr.f+tr.e*row;y1=y0+tr.e;computed.append(abs(geo.polygon_area_perimeter([x0,x1,x1,x0],[y0,y0,y1,y1])[0]))
   delta=float(np.max(np.abs(np.asarray(computed)-area[:,col])));max_area=max(max_area,delta);assert np.allclose(computed,area[:,col],rtol=1e-8,atol=1e-6)
  code=(2*y[valid].astype(np.int64)+pred[valid].astype(np.int64))
  pooled=np.bincount(code,weights=area[valid],minlength=4)[[3,1,2,0]]
  tile_errors.append((t['region'],pooled[1]-pooled[2]))
  data,st=native[c['sourcegrid']['path']]
  xs=tr.c+tr.a*(np.arange(w)+.5);ys=tr.f+tr.e*(np.arange(h)+.5)
  for dy in (-1,0,1):
   for dx in (-1,0,1):
    # Direct cell lookup, independent of GDAL warp/nearest implementation.
    cols=np.floor((xs-st.c)/st.a-dx).astype(int);rows=np.floor((ys-st.f)/st.e-dy).astype(int)
    inside=(rows[:,None]>=0)&(rows[:,None]<data.shape[0])&(cols[None,:]>=0)&(cols[None,:]<data.shape[1])
    cl=data[np.clip(rows,0,data.shape[0]-1)[:,None],np.clip(cols,0,data.shape[1]-1)[None,:]].copy();cl[~inside]=0
    assert np.isin(cl,CODES).all()
    if dx==dy==0:
     with rasterio.open(bind(safe(c['path']),c['sha256'])) as ds:stored=ds.read(1)
     mismatch=int(np.count_nonzero(cl!=stored));align_mismatch+=mismatch;assert mismatch==0,t['id']
    # Encode class and truth/prediction jointly, then sum in one bincount.
    joint=cl[valid].astype(np.int64)*4+code
    table=np.bincount(joint,weights=area[valid],minlength=404).reshape(101,4)[list(CODES)][:,[3,1,2,0]]
    assert np.allclose(table.sum(0),pooled,rtol=1e-11,atol=1e-5)
    pixelcounts=np.bincount(cl[valid].astype(np.int64),minlength=101)[list(CODES)]
    if dx==dy==0:baseline.append((t,table.copy()))
    for region in ('all',t['region']):
     totals.setdefault((region,dx,dy),np.zeros((12,4)))[:]+=table
     count_totals.setdefault((region,dx,dy),np.zeros(12,np.int64))[:]+=pixelcounts
     for j,cc in enumerate(CODES):
      entry=supports.setdefault((region,dx,dy,cc),(set(),set()))
      if pixelcounts[j]>0:entry[0].add(t['id']);entry[1].add(t['block'])
 def derived(v,globalv):
  tp,fp,fn,tn=v;total=sum(v);ref=tp+fn;pred=tp+fp
  ratio=lambda n,d:float(n/d) if d>0 else None
  return dict(evaluated_m2=total,reference_m2=ref,predicted_m2=pred,signed_bias_m2=fp-fn,gross_error_m2=fp+fn,bias_percent=ratio(100*(fp-fn),ref),fpr=ratio(fp,fp+tn),fnr=ratio(fn,ref),precision=ratio(tp,pred),recall=ratio(tp,ref),bias_km2_per_100km2=ratio(100*(fp-fn),total),fp_share_of_region=ratio(fp,globalv[1]),fn_share_of_region=ratio(fn,globalv[2]))
 def equal(actual,expected,atol=1e-9):
  if expected is None:assert actual in ('',None)
  else:assert actual not in ('',None) and np.isclose(float(actual),expected,rtol=1e-10,atol=atol),(actual,expected)
 for (region,dx,dy),table in totals.items():
  for j,code in enumerate(CODES):
   r=lookup[(region,dx,dy,code)];claimed=np.array([float(r[k]) for k in KEYS]);delta=float(np.max(np.abs(claimed-table[j])));max_class_difference=max(max_class_difference,delta)
   assert np.allclose(claimed,table[j],rtol=1e-10,atol=2e-5),(region,dx,dy,code,delta)
   assert abs(float(r['signed_bias_m2'])-(claimed[1]-claimed[2]))<1e-7
   assert abs(float(r['gross_error_m2'])-(claimed[1]+claimed[2]))<1e-7
   for name,expected in derived(table[j],totals[(region,0,0)].sum(0)).items():equal(r[name],expected,atol=2e-5 if name.endswith('_m2') else 1e-9)
   assert int(r['valid_pixels'])==count_totals[(region,dx,dy)][j]
   support=supports[(region,dx,dy,code)];assert int(r['tile_support'])==len(support[0]) and int(r['block_support'])==len(support[1])
 # Independently derive each nine-shift range from recomputed joint counts.
 range_path=bind(run/'analysis/shift-ranges.csv');range_rows=list(csv.DictReader(range_path.open()));assert len(range_rows)==36
 for row in range_rows:
  region=row['region'];j=CODES.index(int(row['class_code']));samples=[]
  for dy in (-1,0,1):
   for dx in (-1,0,1):
    vv=totals[(region,dx,dy)][j];samples.append(dict(zip(KEYS,vv))|derived(vv,totals[(region,0,0)].sum(0)))
  for k in ('fp_m2','fn_m2','signed_bias_m2','gross_error_m2','fp_share_of_region','fn_share_of_region'):
   values=[s[k] for s in samples if s[k] is not None];tol=2e-5 if k.endswith('_m2') else 1e-9;equal(row[k+'_min'],min(values) if values else None,atol=tol);equal(row[k+'_max'],max(values) if values else None,atol=tol)
 # Same declared seeded resamples, independent multiplicity-matrix aggregation.
 rng=np.random.default_rng(20261129);draws={}
 for region,nblocks in (('east',6),('west',8)):
  blocknames=sorted({t['block'] for t,_ in baseline if t['region']==region});assert len(blocknames)==nblocks
  bv=np.zeros((nblocks,12,4))
  for t,vv in baseline:
   if t['region']==region:bv[blocknames.index(t['block'])]+=vv
  indexes=rng.integers(0,nblocks,size=(2000,nblocks));weights=np.array([np.bincount(x,minlength=nblocks) for x in indexes]);draws[region]=np.einsum('rb,bjk->rjk',weights,bv)
 draws['all']=draws['east']+draws['west'];boot_path=bind(run/'analysis/bootstrap.csv');boot_rows=list(csv.DictReader(boot_path.open()));assert len(boot_rows)==108
 for row in boot_rows:
  vv=draws[row['region']][:,CODES.index(int(row['class_code'])),:];tp,fp,fn,tn=vv.T
  numerator,denominator={'fpr':(fp,fp+tn),'fnr':(fn,tp+fn),'bias_km2_per_100km2':(100*(fp-fn),tp+fp+fn+tn)}[row['metric']]
  values=numerator[denominator>0]/denominator[denominator>0];assert int(row['replicates'])==2000 and int(row['defined_replicates'])==len(values)
  equal(row['lower_2_5'],float(np.quantile(values,.025)) if len(values) else None);equal(row['upper_97_5'],float(np.quantile(values,.975)) if len(values) else None)
 for region in ('all','east','west'):
  sums=totals[(region,0,0)].sum(0);s=report['summary'][region];assert np.allclose(sums,[s[k] for k in KEYS],rtol=1e-10,atol=2e-5)
  errors=np.array([v for r,v in tile_errors if region=='all' or r==region]);assert abs(float(np.abs(errors).mean())-s['tile_area_mae_m2'])<2e-5
  for dy in (-1,0,1):
   for dx in (-1,0,1):assert np.allclose(totals[(region,dx,dy)].sum(0),sums,rtol=1e-10,atol=2e-5)
 for name,v in tracked.items():assert sha(safe(name))==v
 result=dict(status='passed',scope='All 146 cached reference/prediction masks; independent direct-coordinate WorldCover sampling on nine shifts; joint-bincount full-pixel confusion and derived rates/shares/support; nine-shift ranges; seeded block bootstrap via multiplicity matrices; three-column per-row ellipsoid areas; class/global/tile-MAE conservation. Does not establish independent test or true event water/land cover.',tiles=146,scenarios=9,aggregate_class_rows_verified=len(lookup),alignment_mismatch_pixels=align_mismatch,max_area_difference_m2=max_area,max_class_sum_difference_m2=max_class_difference,source_sha256=tracked)
 with out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False))
if __name__=='__main__':main()

"""Read-only audit of downloaded Hengzhou rasters; source README is not executable.
Reports projected-grid support, raw encodings and masks without claiming flood accuracy.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
import rasterio
from rasterio.windows import Window
from affine import Affine

from hengzhou_data_paths import legacy_raster_files, legacy_raster_path

COMMIT='316f5c36bf80300108fcefc9bcec7ad6bd6691ad'

def decode_index(raw):
 a=np.asarray(raw);return np.where(a>0,(a.astype(np.float64)-101.)/100.,np.nan)

def decode_sar(raw):
 a=np.asarray(raw);return np.where(a>0,a.astype(np.float64)/5.-35.,np.nan)

def clear_s2(raw):
 if raw.ndim!=3 or raw.shape[0]!=3:raise ValueError('S2 index product must have three bands')
 return (raw[0]>0)&(raw[0]<=201)&(raw[1]>0)&(raw[1]<=201)&np.isin(raw[2],[4,5,6])

def windows(height,width,rows=128):
 for row in range(0,height,rows):yield Window(0,row,width,min(rows,height-row))

def digest(path):
 s=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):s.update(block)
 return s.hexdigest()

def audit_raster(path,grid):
 before=path.stat();expected=Affine(10,0,grid['x0'],0,-10,grid['y1'])
 with rasterio.open(path) as ds:
  matching=(ds.width==grid['W'] and ds.height==grid['H'] and ds.crs==rasterio.crs.CRS.from_string(grid['crs']) and ds.transform.almost_equals(expected))
  rows=[dict(band=b+1,dtype=ds.dtypes[b],zero=0,finite=0,mask_valid=0,min=None,max=None,noninteger=0) for b in range(ds.count)]
  hist=[np.zeros(256 if d=='uint8' else 65536,dtype=np.int64) if d in ('uint8','uint16') else None for d in ds.dtypes]
  valid_all=0;quality=0;optical_water=0;out_of_index_domain=0;calendar_doy_outside_window=0
  for win in windows(ds.height,ds.width):
   a=ds.read(window=win);mask=ds.read_masks(window=win)>0;valid_all+=int(np.all(mask&np.isfinite(a),axis=0).sum())
   for b,x in enumerate(a):
    finite=np.isfinite(x);v=finite&mask[b];r=rows[b];r['zero']+=int((x==0).sum());r['finite']+=int(finite.sum());r['mask_valid']+=int(v.sum())
    if v.any():
     lo=float(x[v].min());hi=float(x[v].max());r['min']=lo if r['min'] is None else min(r['min'],lo);r['max']=hi if r['max'] is None else max(r['max'],hi)
     if np.issubdtype(x.dtype,np.floating):r['noninteger']+=int((np.abs(x[v]-np.rint(x[v]))>1e-5).sum())
    if hist[b] is not None:hist[b]+=np.bincount(x.ravel(),minlength=len(hist[b]))
   if path.name.startswith('s2_2026'):
    v=clear_s2(a)&np.all(mask,axis=0);quality+=int(v.sum());optical_water+=int((v&(a[0]>101)&(a[1]>101)).sum());out_of_index_domain+=int(((a[:2]>201)&mask[:2]).sum())
   elif path.name.startswith('ls_'):
    if ds.count!=3:raise ValueError('Landsat product band count')
    v=(a[0]>0)&(a[0]<=201)&(a[1]>0)&(a[1]<=201)&np.isin(a[2],[1,2])&np.all(mask,axis=0);quality+=int(v.sum());optical_water+=int((v&(a[0]>101)&(a[1]>101)).sum());out_of_index_domain+=int(((a[:2]>201)&mask[:2]).sum())
   elif path.name=='s2_pre_doy.tif':calendar_doy_outside_window+=int(((a[0]>0)&((a[0]<91)|(a[0]>184))).sum())
  for r,h in zip(rows,hist):
   if h is not None:r['histogram_nonzero_bins']={str(int(k)):int(h[k]) for k in np.flatnonzero(h)}
  result=dict(file=path.name,bytes=before.st_size,width=ds.width,height=ds.height,count=ds.count,crs=str(ds.crs),transform=list(ds.transform)[:6],nodata=ds.nodata if ds.nodata is None or math.isfinite(ds.nodata) else None,nodata_repr=str(ds.nodata),descriptions=list(ds.descriptions),scales=list(ds.scales),offsets=list(ds.offsets),tags=ds.tags(),matches_declared_grid=matching,bands=rows,gdal_all_band_valid_pixels=valid_all)
  if path.name.startswith(('s2_2026','ls_')):result.update(clear_quality_pixels=quality,optical_water_candidate_pixels=optical_water,index_code_outside_1_201=out_of_index_domain,water_rule='both MNDWI>0 and NDWI>0; conservative quality; not validated flood labels')
  if path.name=='s2_pre_doy.tif':result['nonzero_doy_outside_91_184_if_calendar_2026']=calendar_doy_outside_window
 result['sha256']=digest(path);after=path.stat()
 if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('input changed during audit')
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():raise ValueError('refuse overwrite')
 g=json.loads((a.data/'grid.json').read_text());files=legacy_raster_files(a.data);results=[]
 if not files:raise ValueError('no raster files downloaded')
 for p in files:
  row=audit_raster(p,g);results.append(row);print(json.dumps({'file':p.name,'grid_ok':row['matches_declared_grid'],'clear':row.get('clear_quality_pixels')},ensure_ascii=False),flush=True)
 missing=[n for n in ('s2_pre_mosaic.tif','static_dem.tif','static_slope.tif','static_hand.tif') if not legacy_raster_path(a.data,n).exists()]
 result=dict(status='complete',source_commit=COMMIT,data_path=str(a.data.resolve()),grid=g,projected_grid_area_km2=g['W']*g['H']*.0001,area_is_administrative_boundary=False,rasters=results,missing_expected_release_files=missing,source_model_directly_compatible=False,reason='Sentinel index/reflectance/backscatter products do not establish original optical4/GF3 DN semantics or source-expert routing.',index_inverse='(stored-101)/100 for stored>0',upstream_readme_inverse_is_wrong=True,interpretation='quality/encoding audit and threshold diagnostics; not independently validated water/flood mapping')
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Check supplied daily union on its native grid, isolating resampling differences."""
import argparse,json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from compare_hengzhou_gfm import sha,require


def check(config_path):
    config=json.loads(Path(config_path).read_bytes());paths=[Path(config_path),Path(config['daily']),Path(__file__)]+[Path(s['extent']) for s in config['scenes']]
    bindings={str(p):sha(p) for p in paths};hist=np.zeros(256,np.int64);dv=dm=0
    with ExitStack() as stack:
        daily=stack.enter_context(rasterio.open(config['daily']));views=[]
        for s in config['scenes']:
            ds=stack.enter_context(rasterio.open(s['extent']));views.append(stack.enter_context(WarpedVRT(ds,crs=daily.crs,transform=daily.transform,width=daily.width,height=daily.height,resampling=Resampling.nearest,src_nodata=255,nodata=255)))
        for top in range(0,daily.height,128):
            win=Window(0,top,daily.width,min(128,daily.height-top));observed=np.zeros((int(win.height),daily.width),bool);positive=observed.copy()
            for ds in views:
                a=ds.read(1,window=win);valid=(ds.read_masks(1,window=win)>0)&(a!=255);observed|=valid;positive|=valid&(a==1)
            a=daily.read(1,window=win);valid=(daily.read_masks(1,window=win)>0)&(a!=255)
            dm+=int(np.count_nonzero(valid!=observed));dv+=int(np.count_nonzero(valid&observed&((a==1)!=positive)))
            hist+=np.bincount(a.ravel(),minlength=256)
        summary=dict(gfm_date=config['gfm_date'],native_shape=list(daily.shape),pixel_area_m2=abs(daily.transform.a*daily.transform.e),mask_disagreements=dm,value_disagreements=dv,daily_histogram={str(i):int(hist[i]) for i in np.flatnonzero(hist)},daily_flood_projected_km2=float(hist[1]*abs(daily.transform.a*daily.transform.e)/1e6),daily_observed_fraction=float((hist[0]+hist[1])/hist.sum()))
    require(all(sha(p)==v for p,v in bindings.items()),'input mutation')
    summary['bound_sha256']=bindings;summary['status']='exact_native_grid_reconstruction' if dm==dv==0 else 'native_grid_discrepancy_retained'
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args();dest=Path(a.output);require(not dest.exists(),'refuse overwrite')
    result={'checks':[check(c) for c in a.config],'interpretation':'When native20m reconstruction is exact, differences from direct scene→10m versus scene→20m→10m are resampling-path effects, not changed source pixels.'}
    with dest.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print([(r['gfm_date'],r['status']) for r in result['checks']])

#!/usr/bin/env python3
"""Fractional valid-domain overlap audit; deterministic first-valid tile-id owner."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import shapes, rasterize
from affine import Affine
from pyproj import Geod
from shapely.geometry import shape, box, Polygon, GeometryCollection
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely import segmentize

ROOT = Path(__file__).resolve().parents[1]
GEO = Geod(ellps='WGS84')
CODES = (0,10,20,30,40,50,60,70,80,90,95,100)
KEYS = ('tp_m2','fp_m2','fn_m2','tn_m2')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def geod_area(g):
    if g.is_empty:
        return 0.0
    if g.geom_type == 'Polygon':
        # Outer CCW and holes CW ensure subtraction rather than adding hole areas.
        return abs(GEO.geometry_area_perimeter(orient(g, sign=1.0))[0])
    if hasattr(g, 'geoms'):
        return sum(geod_area(x) for x in g.geoms)
    return 0.0

def measure(v):
    tp,fp,fn,tn = map(float,v)
    ref = tp+fn
    return dict(zip(KEYS,(tp,fp,fn,tn))) | dict(evaluated_m2=tp+fp+fn+tn,
        reference_m2=ref,predicted_m2=tp+fp,signed_bias_m2=fp-fn,gross_error_m2=fp+fn,
        bias_percent=100*(fp-fn)/ref if ref else None)

def table(cl,pred,y,valid,area):
    code = 2*y[valid].astype(np.int64)+pred[valid].astype(np.int64)
    joint = cl[valid].astype(np.int64)*4+code
    return np.bincount(joint,weights=area[valid],minlength=404).reshape(101,4)[list(CODES)][:,[3,1,2,0]]

def counterexamples():
    outer = box(113,28,113.01,28.01)
    hole = box(113.002,28.002,113.004,28.004)
    donut = Polygon(outer.exterior.coords,[hole.exterior.coords])
    assert abs(geod_area(donut)-(geod_area(outer)-geod_area(hole))) < 1e-5
    pixel = box(113,28,113+1/12000,28+1/12000)
    strip = box(113,28,113+1/48000,28+1/12000)
    ratio = geod_area(pixel.intersection(strip))/geod_area(pixel)
    assert abs(ratio-.25) < 1e-5 and ratio < 1
    return dict(hole_orientation='passed',quarter_pixel_not_whole_pixel='passed',quarter_fraction=ratio)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',default='results/attachment1-landcover-area-v3')
    ap.add_argument('--landcover',default='results/attachment1-landcover-source-v1/manifest.json')
    ap.add_argument('--output',default='results/attachment1-landcover-overlap-v1')
    args=ap.parse_args()
    run=ROOT/args.run;out=ROOT/args.output
    if out.exists():
        raise ValueError('Output directory already exists; audit refuses overwrite')
    sourcepaths=[run/'predictions-manifest.json',ROOT/args.landcover,run/'analysis/report.json',ROOT/'problem/data/attachment1/split.json',Path(__file__)]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sourcepaths}
    pm=json.loads(sourcepaths[0].read_text());lc=json.loads(sourcepaths[1].read_text());report=json.loads(sourcepaths[2].read_text());split=json.loads(sourcepaths[3].read_text())
    rows=sorted(pm['tiles'],key=lambda t:t['id']);cover={t['tile_id']:t for t in lc['tiles']}
    assert {t['id'] for t in rows}=={t['id'] for t in split['tiles'] if t['split']=='val'}==set(cover)
    assert len(rows)==146 and pm['threshold']==.72
    tests=counterexamples()
    prior=GeometryCollection();before={r:np.zeros((12,4)) for r in ('all','east','west')};removed={r:np.zeros((12,4)) for r in before}
    receipts=[];clamp_total=0.;union_overlap_sum=0.;candidate_total=0
    for n,t in enumerate(rows):
        pp=ROOT/t['path'];cp=ROOT/cover[t['id']]['path']
        assert sha(pp)==t['sha256'] and sha(cp)==cover[t['id']]['sha256']
        hashes[str(pp.relative_to(ROOT))]=t['sha256'];hashes[str(cp.relative_to(ROOT))]=cover[t['id']]['sha256']
        with np.load(pp,allow_pickle=False) as z:
            pred,y,valid,area=(z[k] for k in ('binary','y','valid','area'))
        tr=Affine(*t['transform']);assert tr.b==tr.d==0 and tr.a>0 and tr.e<0 and t['crs']=='EPSG:4326'
        with rasterio.open(cp) as ds:
            cl=ds.read(1);assert ds.transform==tr and ds.shape==valid.shape
        assert np.isin(cl,CODES).all() and valid.dtype==bool and pred.dtype==bool
        domain=unary_union([shape(g) for g,v in shapes(valid.astype('uint8'),mask=valid,transform=tr) if v==1])
        assert domain.is_valid
        overlap=domain.intersection(prior)
        delta=np.zeros_like(area,dtype=np.float64);candidate_count=0;clamp=0.;rawsum=0.
        if not overlap.is_empty and overlap.area>0:
            candidates=rasterize([(overlap,1)],out_shape=valid.shape,transform=tr,all_touched=True,dtype='uint8').astype(bool)&valid
            rr,cc=np.nonzero(candidates);candidate_count=len(rr)
            for r,c in zip(rr,cc):
                x0,y0=tr @ (int(c),int(r));x1,y1=tr @ (int(c)+1,int(r)+1)
                piece=box(x0,y1,x1,y0).intersection(overlap)
                raw=geod_area(piece);bounded=float(np.clip(raw,0,area[r,c]))
                delta[r,c]=bounded;rawsum+=raw;clamp+=abs(raw-bounded)
        poly_overlap_area=geod_area(segmentize(overlap,1/12000))
        assert abs(float(delta.sum())-poly_overlap_area) < .1, (t['id'],float(delta.sum()),poly_overlap_area)
        b=table(cl,pred,y,valid,area);d=table(cl,pred,y,valid,delta)
        assert (d>=0).all() and (d<=b+1e-6).all()
        for reg in ('all',t['region']):before[reg]+=b;removed[reg]+=d
        prior=prior.union(domain)
        clamp_total+=clamp;union_overlap_sum+=poly_overlap_area;candidate_total+=candidate_count
        receipts.append(dict(tile_id=t['id'],region=t['region'],candidate_pixels=candidate_count,
            positive_removed_pixels=int(np.count_nonzero(delta)),raw_intersection_m2=rawsum,
            removed_m2=float(delta.sum()),clamp_absolute_m2=clamp,
            independent_overlap_polygon_m2=poly_overlap_area,removed_confusion=measure(d.sum(0))))
        if (n+1)%25==0:print(f'{n+1}/146 processed',flush=True)
    union_area=geod_area(segmentize(prior,1/12000))
    summaries={r:dict(before=measure(before[r].sum(0)),removed=measure(removed[r].sum(0)),after=measure((before[r]-removed[r]).sum(0))) for r in before}
    for reg in before:
        assert np.allclose(before[reg].sum(0),[report['summary'][reg][k] for k in KEYS],rtol=1e-10,atol=2e-5)
    residual=summaries['all']['after']['evaluated_m2']-union_area
    assert abs(residual)<1.0, ('union reconciliation failed',residual)
    for p,v in hashes.items():assert sha(ROOT/p)==v,p
    out.mkdir(parents=True)
    csvrows=[]
    for reg in before:
        for state,values in [('before',before[reg]),('removed',removed[reg]),('after',before[reg]-removed[reg])]:
            for j,c in enumerate(CODES):
                csvrows.append(dict(region=reg,state=state,class_code=c,**measure(values[j])))
            csvrows.append(dict(region=reg,state=state,class_code='all',**measure(values.sum(0))))
    with (out/'before-after.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
    result=dict(status='passed',rule='Ascending numeric tile ID, first valid owner. Prior domain is union of prior valid masks, not full tile footprints. Deterministic predeclared ownership; no selection by accuracy.',
        scope='Baseline WorldCover only; unchanged binary predictions/reference/valid masks/threshold .72; seen development sensitivity, not independent test.',
        method='Polygonize valid masks; intersect current domain with cumulative prior union; all_touched rasterization only selects candidate pixels; each candidate contributes exact polygon-intersection WGS84 geodesic area, clipped to [0, original cached pixel area]. No full-row/column deletion.',
        geodesic_convention='Exterior CCW, holes CW; geometry unions segmentized at <=1/12000 degree before independent geodesic area accounting.',
        tests=tests,tiles=146,tiles_with_removed_area=sum(t['removed_m2']>1e-6 for t in receipts),candidate_pixels=candidate_total,
        clamp_absolute_m2=clamp_total,summary=summaries,independent_union_m2=union_area,union_reconciliation_residual_m2=residual,
        union_reconciliation_tolerance_m2=1.0,independent_removed_polygon_sum_m2=union_overlap_sum,
        removed_fraction=summaries['all']['removed']['evaluated_m2']/summaries['all']['before']['evaluated_m2'],
        source_sha256=hashes,tile_receipts=receipts)
    (out/'removed-area.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','tile_receipts')},indent=2))

if __name__=='__main__':main()

"""Independent read-only acceptance of dataset_v2; writes only a separate review JSON.
Does not import the builder, loader, or the supplied validator.
"""
from pathlib import Path
import csv, json, hashlib
import numpy as np
import tifffile

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'paired_dataset'
DATA=ROOT/'dataset_v2'

def read(p):
    with tifffile.TiffFile(p) as t:
        return t.asarray(),dict(t.geotiff_metadata)

def origin(m):
    s=m['ModelPixelScale']; t=m['ModelTiepoint']
    return t[3]-t[0]*s[0],t[4]+t[1]*s[1],s[0],s[1]

def coords(ref,src):
    x,y,sx,sy=origin(ref); a,b,ax,ay=origin(src)
    return np.meshgrid((x+(np.arange(256)+.5)*sx-a)/ax-.5,
                       (b-y+(np.arange(256)+.5)*sy)/ay-.5)

def manual_bilinear(a,ok,x,y):
    # Independent direct weighted sum, not scipy.map_coordinates.
    x=np.clip(x,0,255); y=np.clip(y,0,255)
    i=np.floor(x).astype(int);j=np.floor(y).astype(int)
    ii=np.minimum(i+1,255);jj=np.minimum(j+1,255)
    u=x-i;v=y-j
    num=np.zeros(x.shape);den=np.zeros(x.shape)
    for r,c,w in [(j,i,(1-u)*(1-v)),(j,ii,u*(1-v)),(jj,i,(1-u)*v),(jj,ii,u*v)]:
        den+=w*ok[r,c]; num+=w*ok[r,c]*a[r,c]
    return num/np.maximum(den,1e-6),den>1-1e-4

def main():
    paths=sorted((DATA/'tiles').glob('*.npz'))
    index={r['id']:r for r in csv.DictReader((DATA/'index.csv').open(encoding='utf-8'))}
    split=json.loads((DATA/'splits.json').read_text())
    owner={i:s for s,ids in split['ids'].items() for i in ids}
    fail={k:[] for k in ['optical','shape_dtype','grid_metadata','sar_values','valid_mask','labels','nan','index','source_crs']}
    rows=[];bounds=[];maxerr=0.;areaerr=[];outside_valid=0;unexplained=0;label_changes=0
    hashes={}; repaired=[]
    for p in paths:
        sid=p.stem; d=SRC/sid
        o,om=read(next(d.glob('before*')));s,sm=read(next(d.glob('after*')));l,lm=read(next(d.glob('label*')))
        with np.load(p,allow_pickle=False) as z:
            opt,sar,lab,valid=z['opt'],z['sar'],z['label'],z['valid'];meta=json.loads(str(z['meta']))
        if not np.array_equal(o,opt):fail['optical'].append(sid)
        if not (opt.shape==(256,256,4) and opt.dtype==np.uint8 and sar.shape==lab.shape==valid.shape==(256,256)
                and sar.dtype==np.float32 and lab.dtype==np.uint8 and valid.dtype==bool):fail['shape_dtype'].append(sid)
        if meta['optical_pixel_scale']!=om['ModelPixelScale'] or meta['optical_tiepoint']!=om['ModelTiepoint']:fail['grid_metadata'].append(sid)
        for m in [om,sm,lm]:
            if not (int(m['GTRasterTypeGeoKey'])==1 and int(m['GTModelTypeGeoKey'])==2
                    and int(m['GeogAngularUnitsGeoKey'])==9102 and abs(m['GeogSemiMajorAxisGeoKey']-6378137)<.001
                    and abs(m['GeogInvFlatteningGeoKey']-298.257223563)<1e-8
                    and abs(m.get('GeogPrimeMeridianLongGeoKey',0))<1e-12):fail['source_crs'].append(sid)
        fc=(s==0).all(0);fr=(s==0).all(1)
        cols=np.flatnonzero(~fc);rs=np.flatnonzero(~fr)
        ok=np.zeros((256,256),bool);ok[rs[0]:rs[-1]+1,cols[0]:cols[-1]+1]=True
        x,y=coords(om,sm);expected_s,sv=manual_bilinear(s,ok,x,y)
        footprint=(x>=-.5)&(x<=255.5)&(y>=-.5)&(y<=255.5)
        outside_valid+=int((valid&~footprint).sum())
        lx,ly=coords(om,lm)
        repair=meta['label_mapping']['repair']
        if repair:
            # Verify reproducibility of the claimed hypothesis, NOT its truth.
            lx=np.broadcast_to((np.arange(256)-cols[0])*255/(cols[-1]-cols[0]),(256,256))
            repaired.append(sid)
        lv=(lx>=-.5)&(lx<=255.5)&(ly>=-.5)&(ly<=255.5)
        expected_v=sv&lv
        expected_l=l[np.clip(np.floor(ly+.5).astype(int),0,255),np.clip(np.floor(lx+.5).astype(int),0,255)]
        expected_l=np.where(expected_v,expected_l,0)
        if not np.array_equal(valid,expected_v):fail['valid_mask'].append(sid)
        label_mismatch=(lab!=expected_l)
        # Nearest-neighbour is ambiguous exactly at half-integer source indices.
        # Small floating-point changes in the two independent implementations can
        # choose either adjacent class there; record these separately.
        tie=np.isclose(np.abs(lx-np.round(lx)),.5,atol=1e-9) | np.isclose(np.abs(ly-np.round(ly)),.5,atol=1e-9)
        if np.any(label_mismatch & ~tie):fail['labels'].append(sid)
        if np.any(label_mismatch & tie):unexplained+=int(np.sum(label_mismatch & tie))
        err=float(np.max(np.abs(sar[valid]-expected_s[valid]))) if valid.any() else 0
        maxerr=max(maxerr,err)
        if err>1e-4:fail['sar_values'].append(sid)
        if not np.array_equal(np.isnan(sar),~valid) or not np.isfinite(sar[valid]).all():fail['nan'].append(sid)
        if set(np.unique(lab))-{0,1} or lab[~valid].any():fail['labels'].append(sid)
        x0,y0,sx,sy=origin(om);phi=np.deg2rad(y0-128*sy)
        # Ellipsoidal meridional and prime-vertical radii, independent area estimate.
        a=6378137.;f=1/298.257223563;e2=f*(2-f);den=1-e2*np.sin(phi)**2
        M=a*(1-e2)/den**1.5;N=a/np.sqrt(den)
        area=M*N*np.cos(phi)*np.deg2rad(sx)*np.deg2rad(sy)
        areaerr.append(abs(meta['pixel_area_m2']/area-1))
        r=index[sid]
        if abs(float(r['valid_fraction'])-valid.mean())>1e-6 or abs(float(r['label_frac'])-lab.mean())>1e-6 or r['split']!=owner.get(sid,'buffer'):fail['index'].append(sid)
        label_changes+=int((l!=lab).sum())
        hashes.setdefault(hashlib.sha256(o.tobytes()).hexdigest(),[]).append(sid)
        rows.append({'id':sid,'split':owner.get(sid,'buffer'),'repair':bool(repair),'valid_pixels':int(valid.sum()),'positives':int(lab.sum()),'label_changed_pixels':int((l!=lab).sum()),'sar_max_error':err,'pixel_area_m2':area})
        bounds.append((x0,y0-256*sy,x0+256*sx,y0))
    bb=np.array(bounds);names=[p.stem for p in paths];cross_diag=[];overlap=[];near=[];mind=float('inf');closest=None
    for i in range(len(paths)):
        if names[i] not in owner:continue
        for j in range(i+1,len(paths)):
            if names[j] not in owner or owner[names[i]]==owner[names[j]]:continue
            dx=max(bb[i,0]-bb[j,2],bb[j,0]-bb[i,2],0)
            dy=max(bb[i,1]-bb[j,3],bb[j,1]-bb[i,3],0)
            dist=float(np.hypot(dx*98000,dy*111000))
            if dist<mind:mind=dist;closest=[names[i],names[j],owner[names[i]],owner[names[j]]]
            if dx<1e-6 and dy<1e-6:cross_diag.append([names[i],names[j]])
            if min(bb[i,2],bb[j,2])-max(bb[i,0],bb[j,0])>1e-7 and min(bb[i,3],bb[j,3])-max(bb[i,1],bb[j,1])>1e-7:overlap.append([names[i],names[j]])
            if dist<100:near.append([names[i],names[j],dist])
    allids=[v for ids in split['ids'].values() for v in ids]
    report={'tiles':len(paths),'source_ids_match':set(names)=={p.name for p in SRC.iterdir() if p.is_dir()},
            'failures':fail,'max_sar_interpolation_error':maxerr,'valid_outside_source_footprint':outside_valid,
            'max_area_relative_error_vs_ellipsoid_midpoint':max(areaerr),'repaired_ids':repaired,
            'repair_status':'reproducible hypothesis; independent truth not established',
            'label_changed_pixels_total':label_changes,'nearest_half_pixel_tie_disagreements':unexplained,
            'split_sizes':{k:len(v) for k,v in split['ids'].items()},
            'split_disjoint':len(allids)==len(set(allids)),
            'split_and_buffer_cover_all':set(allids)|set(split['buffer_excluded'])==set(names),
            'buffer_disjoint':not bool(set(allids)&set(split['buffer_excluded'])),
            'cross_split_overlaps':overlap,'cross_split_touching_including_corners':cross_diag,
            'cross_split_under_100m':near,'minimum_cross_split_gap_m_approx':mind,'closest_pair':closest,
            'duplicate_optical_cross_split':[v for v in hashes.values() if len({owner[i] for i in v if i in owner})>1],
            'rows':rows}
    (ROOT/'acceptance_review_v2.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    compact={k:v for k,v in report.items() if k not in ('rows','cross_split_touching_including_corners','cross_split_under_100m','cross_split_corner_pairs','cross_split_shared_edge_pairs')}
    compact['cross_split_touching_count']=len(cross_diag)
    print(json.dumps(compact,indent=2))

if __name__=='__main__':main()

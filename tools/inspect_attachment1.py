"""Second independent audit: full affine geometry, masks, paired statistics."""
from pathlib import Path
import json,collections,csv
import numpy as np
import rasterio
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'problem/data/attachment1'
def main():
    rows=[];nodata=collections.Counter();colors=collections.Counter();pair=0;both=0;inside_sum=outside_sum=inside_n=outside_n=0;fourth_zero=fourth_255=0
    for i in range(1001,2001):
        with rasterio.open(BASE/f'tiles/labels/label_{i}.tif') as s:
            y=s.read(1);t=s.transform;nodata[str(s.nodata)]+=1
            assert set(np.unique(y))<={0,1}
        with rasterio.open(BASE/f'tiles/sar/after_gf3_hh_{i}.TIF') as s:
            a=s.read(1);st=s.transform
        with rasterio.open(BASE/f'tiles/optical/before_s2_{i}.TIF') as s:
            o=s.read();ot=s.transform;colors[str(tuple(c.name for c in s.colorinterp))]+=1
        inside=y==1;outside=~inside
        mi=float(a[inside].mean()) if inside.any() else None;mo=float(a[outside].mean()) if outside.any() else None
        if mi is not None and mo is not None:both+=1;pair+=int(mi<mo)
        inside_sum+=int(a[inside].sum());outside_sum+=int(a[outside].sum());inside_n+=int(inside.sum());outside_n+=int(outside.sum())
        fourth_zero+=int((o[3]==0).sum());fourth_255+=int((o[3]==255).sum())
        # Geolocation discrepancy at all four corners expressed in source pixels.
        max_s=max(np.hypot(*((~st)*(t*(x,z))-np.array([x,z]))) for x,z in ((0,0),(256,0),(0,256),(256,256)))
        max_o=max(np.hypot(*((~ot)*(t*(x,z))-np.array([x,z]))) for x,z in ((0,0),(256,0),(0,256),(256,256)))
        rows.append({'id':i,'positive_pixels':inside.sum().item(),'sar_mean_inside':mi,'sar_mean_outside':mo,'label_xstep':t.a,'sar_xstep':st.a,'max_sar_corner_offset_pixels':float(max_s),'max_optical_corner_offset_pixels':float(max_o),'scale_anomaly':abs(t.a/st.a-1)>.01})
    result={'supersedes':'audit.json for paired comparison, affine geometry, nodata and label semantics','paired_inside_darker':pair,'paired_tiles':both,'pixel_weighted_sar_mean_inside':inside_sum/inside_n,'pixel_weighted_sar_mean_outside':outside_sum/outside_n,'label_nodata_metadata':dict(nodata),'actual_label_values':[0,1],'optical_colorinterp':dict(colors),'fourth_channel_zero_pixels':fourth_zero,'fourth_channel_255_pixels':fourth_255,'total_pixels':65536000,'scale_anomaly_ids':[r['id'] for r in rows if r['scale_anomaly']],'max_sar_corner_offset_pixels':max(r['max_sar_corner_offset_pixels'] for r in rows),'label_semantics':'Unknown: corresponding binary labels per official statement; neither newly inundated nor all post-event water established','capture_dates':'Not stored; event independence not established','sar_units':'uint8 encoded DN; no recoverable physical calibration or dB mapping supplied'}
    (BASE/'audit-v2.json').write_text(json.dumps(result,indent=2)+'\n')
    with (BASE/'metadata-v2.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

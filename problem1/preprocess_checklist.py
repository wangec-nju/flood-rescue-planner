"""Apply the supplied PDF checklist to stored image values, preserving source files."""
from pathlib import Path
import json
import shutil
import numpy as np
import tifffile as tf
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'preprocessed_dataset'

def read(p):
    with tf.TiffFile(p) as t:
        page = t.pages[0]
        nd = float(page.tags[42113].value) if 42113 in page.tags else None
        tags = [(k, page.tags[k].dtype, page.tags[k].count, page.tags[k].value, False)
                for k in [33550,33922,34264,34735,34736,34737] if k in page.tags]
        return t.asarray(), t.geotiff_metadata, nd, tags

def floating(a, nd):
    b = a.astype(np.float32)
    if nd is not None: b[a == nd] = np.nan
    return b

def lee(a):
    valid = np.isfinite(a)
    weights = uniform_filter(valid.astype(np.float32), size=5)
    x = np.where(valid, a, 0)
    mean = uniform_filter(x, size=5) / np.maximum(weights, 1e-8)
    mean_sq = uniform_filter(x*x, size=5) / np.maximum(weights, 1e-8)
    var = np.maximum(mean_sq - mean*mean, 0)
    k = var / (var + np.nanvar(a) + 1e-6)
    result = mean + k*(a-mean)
    result[~valid] = np.nan
    return result.astype(np.float32)

def crs_ok(m):
    return (int(m.get('GTModelTypeGeoKey',0)) == 2
            and int(m.get('GeogAngularUnitsGeoKey',0)) == 9102
            and np.isclose(m.get('GeogSemiMajorAxisGeoKey',0),6378137,rtol=0,atol=.001)
            and np.isclose(m.get('GeogInvFlatteningGeoKey',0),298.257223563,rtol=0,atol=1e-8)
            and abs(m.get('GeogPrimeMeridianLongGeoKey',0)) < 1e-10)

def main():
    if OUT.exists(): raise RuntimeError('Output exists; refusing to overwrite')
    folders = sorted(p for p in (ROOT.parent/'paired_dataset').iterdir() if p.is_dir())
    rows=[]
    # Complete read-only CRS and resolution checks before creating processed data.
    for d in folders:
        records=[read(next(d.glob(p))) for p in ['before*','after*','label*']]
        scales=np.array([r[1]['ModelPixelScale'][:2] for r in records])
        relative=float(np.max((scales.max(axis=0)-scales.min(axis=0))/scales.min(axis=0)))
        rows.append({'sample':d.name,'crs_equivalent_wgs84':all(crs_ok(r[1]) for r in records),
                     'resolution_relative_difference':relative,
                     'resolution_pass':relative<.2,
                     'nodata_values':[r[2] for r in records],
                     'nodata_pixel_counts':[int(np.count_nonzero(r[0]==r[2])) if r[2] is not None else 0 for r in records]})
    if not all(r['crs_equivalent_wgs84'] and r['resolution_pass'] for r in rows):
        raise RuntimeError('CRS/resolution failures: inspect before resampling')
    OUT.mkdir()
    examples=[]
    for d in folders:
        dest=OUT/d.name;dest.mkdir()
        for pattern in ['before*','after*']:
            src=next(d.glob(pattern)); a,m,nd,tags=read(src)
            b=floating(a,nd)
            if pattern=='after*':
                b=lee(b)
                if d.name in ['0001','0200','0400','0600','0800','1000']: examples.append((d.name,a,b))
            tf.imwrite(dest/src.name,b,photometric='minisblack',
                       planarconfig='contig' if b.ndim==3 else None,
                       metadata=None,extratags=tags+[(42113,'s',4,'nan',False)])
            with tf.TiffFile(dest/src.name) as t:
                assert t.asarray().shape==a.shape
                assert t.geotiff_metadata==m
                assert np.allclose(t.asarray(),b,equal_nan=True)
        label=next(d.glob('label*'));shutil.copy2(label,dest/label.name)
        assert (dest/label.name).read_bytes()==label.read_bytes()
        if int(d.name)%200==0: print('Processed',d.name,flush=True)
    fig,axs=plt.subplots(len(examples),2,figsize=(8,3.5*len(examples)))
    for row,(name,a,b) in zip(axs,examples):
        lo,hi=np.percentile(a,[2,98])
        for ax,img,title in zip(row,[a,b],[f'{name}: original SAR',f'{name}: PDF simplified Lee, 5x5']):
            ax.imshow(img,cmap='gray',vmin=lo,vmax=hi);ax.set_title(title);ax.axis('off')
    fig.tight_layout();fig.savefig(OUT/'sar_filter_comparison.png',dpi=130);plt.close(fig)
    summary={'groups':len(rows),'crs_pass':sum(r['crs_equivalent_wgs84'] for r in rows),
             'resolution_pass':sum(r['resolution_pass'] for r in rows),
             'max_resolution_difference_percent':100*max(r['resolution_relative_difference'] for r in rows),
             'cloud_check':'UNVERIFIED: no SCL/QA or cloud percentage metadata supplied',
             'speckle':'PDF simplified Lee 5x5 applied to stored intensity values, not calibrated dB',
             'nodata':'Declared image NoData converted to NaN; unmarked zeros preserved; categorical labels copied unchanged',
             'grid':'Original georeferencing preserved. Checklist resolution tolerance does not establish pixel-level alignment.',
             'details':rows}
    (OUT/'checklist.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='details'},indent=2))

if __name__=='__main__':main()

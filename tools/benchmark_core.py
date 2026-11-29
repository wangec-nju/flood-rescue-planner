"""Frozen numerical evaluator and SAR features for the real-data pilot."""
import numpy as np
from scipy.ndimage import uniform_filter
from pyproj import Geod
import rasterio

def validate_manifest(manifest):
    rows=manifest['chips']; assert rows,'empty population'
    ids=[r['chip'] for r in rows]; assert len(ids)==len(set(ids)),'duplicate chip'
    events={}
    for r in rows:
        assert r['split'] in ('train','val','test')
        assert events.setdefault(r['event'],r['split'])==r['split'],'event leakage'
        assert set(r['files'])=={'S1Hand','LabelHand'},'missing layer'
    assert set(events.values())=={'train','val','test'},'empty split'

def pixel_areas(transform,crs,height,width):
    assert crs.to_epsg()==4326,'expected published geographic grid'
    assert transform.b==0 and transform.d==0,'rotated grid unsupported'
    geod=Geod(ellps='WGS84'); result=np.empty(height)
    for r in range(height):
        x0,y0=transform*(0,r); x1,y1=transform*(1,r+1)
        result[r]=abs(geod.polygon_area_perimeter([x0,x1,x1,x0],[y0,y0,y1,y1])[0])
    return np.broadcast_to(result[:,None],(height,width))

def read_tile(root,row):
    with rasterio.open(root/row['files']['S1Hand']['path']) as src:
        image=src.read().astype('float32'); masks=src.read_masks()>0
        transform,crs=src.transform,src.crs
        assert image.shape[0]==2
        valid=np.all(masks & np.isfinite(image),axis=0)
        image[:,~valid]=np.nan
        area=pixel_areas(transform,crs,src.height,src.width)
        bounds=list(src.bounds)
    with rasterio.open(root/row['files']['LabelHand']['path']) as src:
        y=src.read(1)
        assert src.crs==crs and src.transform.almost_equals(transform),'grid mismatch'
        assert y.shape==valid.shape
        assert set(np.unique(y)).issubset({-1,0,1}),'unexpected label'
        valid &= (src.read_masks(1)>0)&np.isin(y,[0,1])
    return image,y,valid,area,bounds

def local_stats(x,mask,size):
    support=uniform_filter(mask.astype('float64'),size=size,mode='reflect')
    clean=np.where(mask,x,0).astype('float64')
    mean=uniform_filter(clean,size=size,mode='reflect')/np.maximum(support,1e-12)
    var=np.maximum(uniform_filter(clean*clean,size=size,mode='reflect')/np.maximum(support,1e-12)-mean*mean,0)
    return mean,var,support

def lee(image,mask,size=5,enl=4.0):
    """Multiplicative-noise Lee in power units; fixed ENL, no label use."""
    out=np.empty_like(image)
    for b in range(image.shape[0]):
        p=10.0**(image[b].astype('float64')/10.0)
        mean,var,_=local_stats(p,mask,size)
        signal_var=np.maximum((var-mean*mean/enl)/(1+1/enl),0)
        weight=signal_var/np.maximum(var,1e-20)
        filtered=mean+weight*(p-mean)
        out[b]=10*np.log10(np.maximum(filtered,1e-20))
        out[b,~mask]=np.nan
    return out

def feature_stack(image,input_mask,mode):
    x=image
    if mode=='vv': return x[:1].transpose(1,2,0)
    if mode=='dual': return x.transpose(1,2,0)
    if mode=='lee_context': x=lee(image,input_mask)
    assert mode in ('context','lee_context')
    features=[x[0],x[1],x[0]-x[1]]
    for size in (3,7):
        for b in (0,1):
            mean,var,_=local_stats(x[b],input_mask,size)
            features.extend([mean,np.sqrt(var)])
    return np.stack(features,axis=-1).astype('float32')

def input_valid(image):
    # Caller additionally supplies original raster mask; no label-driven filtering.
    return np.all(np.isfinite(image),axis=0)

def confusion(y,pred,valid,area):
    assert y.shape==pred.shape==valid.shape==area.shape
    mask=valid & np.isin(y,[0,1]); assert mask.any(),'no valid labeled pixels'
    yy=y[mask]==1; pp=pred[mask].astype(bool); w=area[mask]
    return np.array([w[yy&pp].sum(),w[~yy&pp].sum(),w[yy&~pp].sum(),w[~yy&~pp].sum()],dtype='float64')

def metrics(c):
    tp,fp,fn,tn=map(float,c)
    def ratio(a,b): return a/b if b else None
    return {'f1':ratio(2*tp,2*tp+fp+fn),'iou':ratio(tp,tp+fp+fn),
            'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),
            'bias_km2':(fp-fn)/1e6,'quantity_km2':abs(fp-fn)/1e6,
            'allocation_km2':2*min(fp,fn)/1e6,'true_water_km2':(tp+fn)/1e6,
            'pred_water_km2':(tp+fp)/1e6,'evaluated_km2':sum(c)/1e6}

def threshold_counts(scores,y,valid,area,thresholds):
    thresholds=np.asarray(thresholds)
    if thresholds.ndim!=1 or len(thresholds)==0 or not np.isfinite(thresholds).all() or np.any(np.diff(thresholds)<0):
        raise ValueError('thresholds must be finite and sorted')
    if not np.isfinite(scores[valid]).all():
        raise ValueError('nonfinite score in fixed evaluation domain')
    if not np.isin(y[valid],[0,1]).all():
        raise ValueError('invalid label in evaluation domain')
    ss=scores[valid]; yy=y[valid]; ww=area[valid]
    idx=np.searchsorted(thresholds,ss,side='right')
    pos=np.bincount(idx[yy==1],weights=ww[yy==1],minlength=len(thresholds)+1)
    neg=np.bincount(idx[yy==0],weights=ww[yy==0],minlength=len(thresholds)+1)
    tp=np.cumsum(pos[::-1])[::-1][1:]; fp=np.cumsum(neg[::-1])[::-1][1:]
    return np.stack([tp,fp,pos.sum()-tp,neg.sum()-fp],axis=1)

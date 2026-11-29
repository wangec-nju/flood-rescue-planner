#!/usr/bin/env python3
"""GFM/candidate product agreement; never independent ground-truth accuracy.
Config JSON: catalog, gfm_date, layer (ensemble_flood_extent/ensemble_water_extent),
scenes [{id, extent, exclusion, advisory}], optional daily, candidates
[{label,path,positive_codes,allowed_codes,nodata,date,semantics}], grid_candidate.
Every scene requires both QA layers. All outputs go into a new directory.
"""
import argparse
from contextlib import ExitStack
from datetime import date
import hashlib
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def merge_scenes(extents, exclusions, advisories, masks):
    """Keep conservative all-overlap QA and raw union as separate domains."""
    shape=extents[0].shape
    observed=np.zeros(shape,bool);positive=observed.copy();negative=observed.copy()
    excluded=observed.copy();advised=observed.copy();missing=observed.copy()
    for flood,ex,ad,(fm,em,am) in zip(extents,exclusions,advisories,masks):
        require(np.isin(flood,[0,1,255]).all(),'GFM extent encoding must be 0/1/255')
        valid=fm&(flood!=255);observed|=valid;positive|=valid&(flood==1);negative|=valid&(flood==0)
        missing|=valid&(~em|~am|(ex==255)|(ad==255))
        excluded|=valid&em&(ex!=255)&(ex!=0)
        advised|=valid&am&(ad!=255)&(ad!=0)
    strict=observed&~excluded&~advised&~missing
    return dict(observed=observed,positive=positive,strict=strict,excluded=excluded,advised=advised,qa_missing=missing,scene_disagreement=positive&negative)


def contingency(candidate,cv,gfm,gv):
    common=cv&gv
    return [int(np.count_nonzero(common&~candidate&~gfm)),int(np.count_nonzero(common&~candidate&gfm)),int(np.count_nonzero(common&candidate&~gfm)),int(np.count_nonzero(common&candidate&gfm))]


def summarize(counts,total):
    neither,gfm_only,candidate_only,both=map(int,counts);common=neither+gfm_only+candidate_only+both;union=gfm_only+candidate_only+both
    return dict(neither=neither,gfm_only=gfm_only,candidate_only=candidate_only,both=both,common_valid=common,common_fraction=common/total,disagreement_pixels=gfm_only+candidate_only,disagreement_fraction=(gfm_only+candidate_only)/common if common else None,iou=both/union if union else None,dice_agreement=2*both/(2*both+gfm_only+candidate_only) if union else None,area_basis='100m2 comparison grid cells, nearest-neighbor replication of 20m GFM; not independent 10m observations',both_projected_km2=both/10000,gfm_only_projected_km2=gfm_only/10000,candidate_only_projected_km2=candidate_only/10000)


def compare(config_path,output):
    config_path=Path(config_path);config=json.loads(config_path.read_bytes());output=Path(output)
    require(not output.exists(),'new output directory required')
    layer=config['layer'];require(layer in ('ensemble_flood_extent','ensemble_water_extent'),'invalid GFM layer')
    catalog=json.loads(Path(config['catalog']).read_bytes());catalog={x['id']:x for x in catalog}
    day=date.fromisoformat(config['gfm_date']);scenes=config['scenes'];require(scenes,'no scenes')
    bindings={str(config_path.resolve()):sha(config_path),str(Path(__file__).resolve()):sha(__file__)}
    paths=[config['catalog'],config['grid_candidate']]+[c['path'] for c in config['candidates']]+[s[k] for s in scenes for k in ('extent','exclusion','advisory')]
    if config.get('daily'):paths.append(config['daily'])
    for p in paths:bindings[str(Path(p).resolve())]=sha(p)
    source_objects={}
    if config.get('upstream_tree'):
        treepath=Path(config['upstream_tree']);tree=json.loads(treepath.read_bytes())
        require(tree['sha']==config['upstream_commit'],'upstream tree commit mismatch')
        records={r['path']:r for r in tree['tree'] if r['type']=='blob'}
        bindings[str(treepath.resolve())]=sha(treepath)
        for p in paths:
            path=Path(p);rel=str(path.resolve().relative_to(Path.cwd()))
            if not rel.startswith('data/'):
                continue
            require(rel in records,'source absent from pinned tree: '+rel)
            expected=records[rel];size=path.stat().st_size
            require(size==expected['size'],'Git blob size mismatch: '+rel)
            digest=hashlib.sha1(('blob '+str(size)+'\0').encode())
            with path.open('rb') as f:
                for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
            require(digest.hexdigest()==expected['sha'],'Git blob hash mismatch: '+rel)
            source_objects[rel]=dict(git_blob_sha1=digest.hexdigest(),bytes=size)
    require(len({s['id'] for s in scenes})==len(scenes),'duplicate scene id')
    require(len({c['label'] for c in config['candidates']})==len(config['candidates']),'duplicate candidate label')
    expected_ids={k for k,x in catalog.items() if x['properties']['datetime'][:10]==str(day)}
    require({s['id'] for s in scenes}==expected_ids,'must include all catalog scenes for GFM day')
    provenance=[]
    for s in scenes:
        item=catalog[s['id']];props=item['properties']
        require(props['datetime'][:10]==str(day),'scene date mismatch')
        require(props.get('constellation')=='sentinel-1','unexpected GFM sensor')
        for role,key in ((layer,'extent'),('exclusion_mask','exclusion'),('advisory_flags','advisory')):
            require(role in item['assets'],'missing STAC asset')
            require(Path(s[key]).name==s['id']+'_'+role+'.tif','scene filename/asset mismatch')
            require(item['assets'][role]['raster:bands'][0]['nodata']==255,'STAC nodata')
        provenance.append(dict(id=s['id'],datetime=props['datetime'],parent=props.get('parent'),processing_version=props.get('processing:version'),assets={r:item['assets'][r]['href'] for r in (layer,'exclusion_mask','advisory_flags')}))
    result=dict(status='completed_product_agreement_not_ground_truth',no_ground_truth_accuracy=True,shared_sentinel1_inputs_possible=True,gfm_date=str(day),layer=layer,qa_policy='Conservative sensitivity policy: any nonzero exclusion/advisory in any observed overlapping scene removes that pixel from strict domain; unknown QA also removes it. Bit meanings not independently authenticated; raw domains retained.',scene_provenance=provenance,headers={},candidates={},limitations=['GFM is Sentinel-1-derived and may share input scenes with SAR candidates; agreement is not independent ground-truth F1','SAR new-dark, GFM flood extent and optical candidate changes have different baselines and semantics','Different acquisition dates are explicitly temporal sensitivity comparisons, not synchronous validation','20m product projected by nearest neighbor to exact 10m candidate grid; pixel observations are spatially dependent'])
    result['source_git_objects']=source_objects
    result['upstream_commit']=config.get('upstream_commit')
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64*1024*1024))
        grid=stack.enter_context(rasterio.open(config['grid_candidate']))
        require(str(grid.crs)=='EPSG:32649' and grid.transform.a==10 and grid.transform.e==-10 and grid.transform.b==grid.transform.d==0,'comparison grid must north-up UTM49N10m')
        shape=grid.shape;total=grid.height*grid.width
        result['grid']=dict(shape=list(shape),transform=list(grid.transform),crs=str(grid.crs),pixels=total)
        def open_source(path,warp=False,nodata=255):
            ds=stack.enter_context(rasterio.open(path));require(ds.count==1 and ds.dtypes==('uint8',),'uint8 one band required')
            require(ds.nodata==nodata,'nodata mismatch '+str(path));require(all(Path(x).resolve()==Path(path).resolve() for x in ds.files),'unbound raster sidecar')
            result['headers'][str(path)]=dict(shape=list(ds.shape),transform=list(ds.transform),crs=str(ds.crs),nodata=ds.nodata,tags=ds.tags())
            if warp:return stack.enter_context(WarpedVRT(ds,crs=grid.crs,transform=grid.transform,width=grid.width,height=grid.height,resampling=Resampling.nearest,src_nodata=nodata,nodata=255))
            require(ds.shape==shape and ds.crs==grid.crs and ds.transform==grid.transform,'candidate alignment')
            return ds
        views=[{k:open_source(s[k],True) for k in ('extent','exclusion','advisory')} for s in scenes]
        candidates=[open_source(c['path'],False,c.get('nodata',255)) for c in config['candidates']]
        daily=open_source(config['daily'],True) if config.get('daily') else None
        output.mkdir(parents=True,exist_ok=False)
        profile=dict(driver='GTiff',height=grid.height,width=grid.width,count=1,dtype='uint8',crs=grid.crs,transform=grid.transform,nodata=255,compress='deflate',tiled=True)
        writers={name:stack.enter_context(rasterio.open(output/(name+'.tif'),'w',**profile)) for name in ('gfm_raw_union','gfm_strict_qa_union')}
        stats={k:0 for k in ('observed','positive','strict','excluded','advised','qa_missing','scene_disagreement')}
        tallies={c['label']:{'raw':np.zeros(4,np.int64),'strict':np.zeros(4,np.int64),'candidate_valid':0} for c in config['candidates']}
        scene_hist={s['id']:{k:np.zeros(256,np.int64) for k in ('extent','exclusion','advisory')} for s in scenes}
        daily_difference=0;daily_mask_difference=0
        for top in range(0,grid.height,128):
            win=Window(0,top,grid.width,min(128,grid.height-top));ext=[];ex=[];ad=[];masks=[]
            for scene,view in zip(scenes,views):
                arrays={k:d.read(1,window=win) for k,d in view.items()};mask={k:d.read_masks(1,window=win)>0 for k,d in view.items()}
                ext.append(arrays['extent']);ex.append(arrays['exclusion']);ad.append(arrays['advisory']);masks.append(tuple(mask[k] for k in ('extent','exclusion','advisory')))
                for k,a in arrays.items():scene_hist[scene['id']][k]+=np.bincount(a.ravel(),minlength=256)
            merged=merge_scenes(ext,ex,ad,masks)
            for name,domain in (('gfm_raw_union','observed'),('gfm_strict_qa_union','strict')):
                writers[name].write(np.where(merged[domain],merged['positive'],255).astype(np.uint8),1,window=win)
            for k in stats:stats[k]+=int(np.count_nonzero(merged[k]))
            if daily is not None:
                a=daily.read(1,window=win);valid=(daily.read_masks(1,window=win)>0)&(a!=255)
                require(np.isin(a,[0,1,255]).all(),'daily codes')
                daily_mask_difference+=int(np.count_nonzero(valid!=merged['observed']))
                daily_difference+=int(np.count_nonzero(valid&merged['observed']&((a==1)!=merged['positive'])))
            for spec,ds in zip(config['candidates'],candidates):
                a=ds.read(1,window=win);valid=(ds.read_masks(1,window=win)>0)&(a!=spec.get('nodata',255))
                require(np.isin(a,spec['allowed_codes']).all(),'unexpected candidate code')
                require(set(spec['positive_codes']).issubset(set(spec['allowed_codes'])-{spec.get('nodata',255)}),'invalid positive code configuration')
                positive=np.isin(a,spec['positive_codes']);t=tallies[spec['label']];t['candidate_valid']+=int(valid.sum())
                t['raw']+=contingency(positive,valid,merged['positive'],merged['observed']);t['strict']+=contingency(positive,valid,merged['positive'],merged['strict'])
        result['gfm_domain_counts']=stats
        result['scene_histograms_on_comparison_grid']={s:{k:{str(i):int(a[i]) for i in np.flatnonzero(a)} for k,a in v.items()} for s,v in scene_hist.items()}
        result['daily_reconstruction']=dict(compared=daily is not None,value_disagreements=daily_difference,mask_disagreements=daily_mask_difference,note='Scene-based union with explicit QA is authoritative for this comparison; supplied daily discrepancies are reported, not silently repaired.')
        for spec in config['candidates']:
            delta=(date.fromisoformat(spec['date'])-day).days;t=tallies[spec['label']]
            result['candidates'][spec['label']]=dict(path=spec['path'],positive_codes=spec['positive_codes'],semantics=spec['semantics'],candidate_date=spec['date'],date_offset_days=delta,same_calendar_day=delta==0,candidate_valid=t['candidate_valid'],raw=summarize(t['raw'],total),strict_qa_clear=summarize(t['strict'],total))
    require(all(sha(p)==digest for p,digest in bindings.items()),'input changed during comparison')
    result['bound_sha256']=bindings
    result['outputs']={name+'.tif':sha(output/(name+'.tif')) for name in ('gfm_raw_union','gfm_strict_qa_union')}
    with (output/'report.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=compare(a.config,a.output);print(r['status'])

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Recompute an explicit BOA-flag/zero-additional-offset scenario, not ground truth.

Require earthsearch:boa_offset_applied=true for each scene. This resolves the
known conflicting -0.1 asset metadata in favor of the item flag, explicitly as a
scenario. Never overwrite the supplied products. Pair all bands and SCL within
the same scene; first lexicographic valid scene wins overlaps.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from analyze_hengzhou_supplemental_optical import DAYS, require, sha256

POLICY = 'boa_flag_zero_additional_offset_scenario'
REFERENCES = [
 'https://github.com/Element84/earth-search/issues/9#issuecomment-1663252010',
 'https://github.com/Element84/earth-search/issues/71#issuecomment-6455363718',
 'https://raw.githubusercontent.com/Element84/earth-search/main/docs/collections/sentinel-2-l2a.md']


def raw_indices(raw, masks, scl, scl_mask):
    require(raw.shape[0] == 3 and masks.shape == raw.shape, 'Require green/nir/swir16 paired bands')
    valid = np.all(masks & np.isfinite(raw) & (raw > 0), axis=0) & scl_mask & np.isin(scl, (4, 5, 6))
    g, n, s = raw.astype(np.float64)
    out = np.full((2, *scl.shape), -9999., np.float32)
    np.divide(g-n, g+n, out=out[0], where=valid)
    np.divide(g-s, g+s, out=out[1], where=valid)
    return out, valid


def metadata_policy(item, scene):
    require(item['id'] == scene and item['properties'].get('earthsearch:boa_offset_applied') is True,
            'BOA applied flag must explicitly be true; unknown/false never guessed')
    for band in ('green', 'nir', 'swir16'):
        meta = item['assets'][band]['raster:bands'][0]
        require(meta.get('scale') == .0001 and meta.get('nodata') == 0, 'Unsupported source radiometry')
    return {'id': scene, 'datetime': item['properties']['datetime'],
            'processing_baseline': item['properties'].get('s2:processing_baseline'),
            'boa_offset_applied': True, 'advertised_offset': {b:item['assets'][b]['raster:bands'][0].get('offset') for b in ('green','nir','swir16')},
            'scenario_additional_offset': 0.0}


def run(args):
    root, out = Path(args.data_root), Path(args.output_dir)
    require(args.radiometry == 'raw-dn-ratio', 'Only explicit raw-dn-ratio sensitivity is supported')
    require(not out.exists(), 'Output must be new')
    catalog_path = root/'catalogs/2026-06_to_08/es_s2_grid.json'
    catalog = {v['id']:v for v in json.loads(catalog_path.read_text())}
    grid = json.loads((root/'grid.json').read_text())
    inputs = []
    def bind(p):
        inputs.append({'path':str(p.resolve()),'sha256':sha256(p)})
    bind(catalog_path); bind(root/'grid.json')
    out.mkdir(parents=True)
    dest = out/'observations/sentinel2/water_indices_20m'; dest.mkdir(parents=True)
    # Dataset-shaped scenario view. Links preserve original SCL/DOY without copying.
    (out/'grid.json').symlink_to((root/'grid.json').resolve())
    for folder in ('scl', 'support_package'):
        (out/'observations/sentinel2'/folder).symlink_to((root/'observations/sentinel2'/folder).resolve(), target_is_directory=True)
    report = {'status':'completed_unvalidated','noGT':True,'noeventfloodattribution':True,'policy':POLICY,
              'claim':'Explicit scenario supported by item BOA flag and provider issue explanation; contradictory asset-offset documentation remains. Not an independent JP2 pixel calibration verification.',
              'references':REFERENCES,'grid':grid,'inputs':inputs,'days':{},'tool_sha256':sha256(__file__)}
    profile = dict(driver='GTiff',width=(grid['W']+1)//2,height=(grid['H']+1)//2,count=2,dtype='float32',
                   crs=grid['crs'],transform=from_origin(grid['x0'],grid['y1'],20,20),nodata=-9999.,compress='deflate',tiled=True)
    for day in DAYS:
        with ExitStack() as stack:
            stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64<<20))
            supplied_path=root/'observations/sentinel2/water_indices_20m'/f's2_water_indices_{day}.tif'
            bind(supplied_path)
            supplied=stack.enter_context(rasterio.open(supplied_path));ids=sorted(supplied.tags()['SCENES'].split(','))
            scenes=[]; sources=[]
            for sid in ids:
                sources.append(metadata_policy(catalog[sid],sid)); bands=[]
                require(sources[-1]['datetime'].startswith(day), 'Scene date mismatch')
                for band in ('green','nir','swir16','scl'):
                    p=root/'observations/sentinel2'/('scl' if band=='scl' else 'reflectance_20m')/day/f'{sid}_{band}.tif'
                    bind(p); ds=stack.enter_context(rasterio.open(p))
                    require(ds.count==1 and ds.nodata==0, 'Source nodata/bands not confirmed')
                    if band!='scl':
                        require(ds.tags().get('STAC_ID')==sid and ds.tags().get('ASSET')==band and ds.tags().get('SOURCE_URL')==catalog[sid]['assets'][band]['href'], 'Source metadata binding mismatch')
                        require(ds.scales==(0.0001,) and ds.offsets==(-0.1,), 'Unexpected crop metadata')
                    bands.append(stack.enter_context(WarpedVRT(ds,crs=profile['crs'],transform=profile['transform'],width=profile['width'],height=profile['height'],resampling=Resampling.nearest)))
                scenes.append(bands)
            path=dest/f's2_water_indices_{day}.tif'
            writer=stack.enter_context(rasterio.open(path,'w',**profile))
            writer.set_band_description(1,'NDWI');writer.set_band_description(2,'MNDWI')
            writer.update_tags(DAY=day,CLEAR_SCL='4,5,6',SCENES=','.join(ids),SOURCE='Earth Search source DN; explicit '+POLICY,
                               POLICY=POLICY,OVERLAP='first lexicographic valid same-scene tuple',SCALE='0.0001',ADDITIONAL_OFFSET='0')
            stats={'sources':sources,'valid_20m_pixels':0,'water_20m_pixels':0,'offset_formula_negative_any_band':0,'clear_source_tuple_pixels_including_overlap':0,'dn_examples':[]}
            for row in range(0,profile['height'],128):
                win=Window(0,row,profile['width'],min(128,profile['height']-row)); shape=(int(win.height),profile['width'])
                mosaic=np.full((2,*shape),-9999.,np.float32);taken=np.zeros(shape,bool)
                for bands in scenes:
                    raw=np.stack([d.read(1,window=win) for d in bands[:3]])
                    mask=np.stack([d.read_masks(1,window=win)>0 for d in bands[:3]])
                    scl=bands[3].read(1,window=win); scl_mask=bands[3].read_masks(1,window=win)>0
                    values,valid=raw_indices(raw,mask,scl,scl_mask)
                    stats['clear_source_tuple_pixels_including_overlap']+=int(valid.sum())
                    stats['offset_formula_negative_any_band']+=int(np.count_nonzero(valid&np.any(raw.astype(float)*.0001-.1<0,axis=0)))
                    if len(stats['dn_examples'])<12 and np.any(valid):
                        r,c=np.argwhere(valid)[0];g,n,s=raw[:,r,c].astype(float);shift=np.array([g,n,s])*.0001-.1
                        denominators=[shift[0]+shift[1],shift[0]+shift[2]]
                        shifted=[None if abs(d)<1e-12 else float((shift[0]-shift[i+1])/d) for i,d in enumerate(denominators)]
                        stats['dn_examples'].append({'row20':int(row+r),'col20':int(c),'green_nir_swir_dn':[g,n,s],'raw_ratio':values[:,r,c].tolist(),'minus_point1_ratio':shifted})
                    take=valid&~taken;mosaic[:,take]=values[:,take];taken|=take
                stats['valid_20m_pixels']+=int(taken.sum());stats['water_20m_pixels']+=int(np.count_nonzero(taken&np.all(mosaic>0,axis=0)))
                writer.write(mosaic,window=win)
            report['days'][day]=stats
        report['days'][day]['output']={'path':str(path.resolve()),'sha256':sha256(path)}
    for item in inputs:require(sha256(item['path'])==item['sha256'],'Source changed during recomputation')
    report['sources_unchanged_after_run']=True
    (out/'recompute-report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'report':str(out/'recompute-report.json'),'days':{d:{k:v for k,v in s.items() if k in ('valid_20m_pixels','water_20m_pixels')} for d,s in report['days'].items()}}))
    if args.analysis_output_dir:
        from analyze_hengzhou_supplemental_optical import run as analyze
        require(args.legacy_pre is not None, '--legacy-pre is required for transitions')
        analyze(argparse.Namespace(data_root=str(out), output_dir=args.analysis_output_dir,
                                   legacy_pre=args.legacy_pre, candidate_dir=args.candidate_dir))
        analysis_path=Path(args.analysis_output_dir)/'report.json'
        analysis=json.loads(analysis_path.read_text())
        analysis['radiometry_policy']=POLICY
        analysis['calibration_sensitivity']=True
        analysis['certified_water']=False
        for filename, entry in analysis['outputs'].items():
            with rasterio.open(entry['path'], 'r+') as ds:
                ds.update_tags(CALIBRATION_SENSITIVITY='raw-dn-ratio', CERTIFIED_WATER='false')
            entry['sha256']=sha256(entry['path'])
        if args.supplied_analysis_report:
            from analyze_hengzhou_supplemental_optical import counts, add
            source_report_path=Path(args.supplied_analysis_report)
            source_report=json.loads(source_report_path.read_text())
            inputs.append({'path':str(source_report_path.resolve()),'sha256':sha256(source_report_path)})
            comparison={}
            for filename, entry in analysis['outputs'].items():
                old=source_report['outputs'][filename]
                require(sha256(old['path'])==old['sha256'],'Supplied transition binding mismatch')
                inputs.append({'path':str(Path(old['path']).resolve()),'sha256':old['sha256']})
                stats={'supplied_index_strict':{},'raw_dn_ratio':{},'code_disagreement_pixels':0}
                with rasterio.open(old['path']) as a,rasterio.open(entry['path']) as b:
                    require(a.shape==b.shape and a.crs==b.crs and a.transform==b.transform,'Calibration comparison grid mismatch')
                    for row in range(0,a.height,128):
                        win=Window(0,row,a.width,min(128,a.height-row))
                        x,y=a.read(1,window=win),b.read(1,window=win)
                        joint=(x!=255)&(y!=255)
                        stats['code_disagreement_pixels']+=int(np.count_nonzero(joint&(x!=y)))
                        x[~joint]=255;y[~joint]=255
                        add(stats['supplied_index_strict'],counts(x));add(stats['raw_dn_ratio'],counts(y))
                comparison[filename]=stats
            analysis['calibration_common_domain_comparison']=comparison
        analysis['radiometry_limitation']=report['claim']
        analysis['provenance']['recompute_tool_sha256']=sha256(__file__)
        analysis['provenance']['inputs'].extend(inputs)
        analysis['provenance']['inputs'].append({'path':str((out/'recompute-report.json').resolve()),'sha256':sha256(out/'recompute-report.json')})
        for source in analysis['provenance']['inputs']:
            require(sha256(source['path'])==source['sha256'],'Source changed during transition analysis')
        analysis_path.write_text(json.dumps(analysis,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',default='data/hengzhou');p.add_argument('--output-dir',required=True)
    p.add_argument('--radiometry',required=True,choices=['raw-dn-ratio'])
    p.add_argument('--supplied-analysis-report')
    p.add_argument('--analysis-output-dir');p.add_argument('--legacy-pre')
    p.add_argument('--candidate-dir',default='results/hengzhou-q234-v2/candidates')
    run(p.parse_args())

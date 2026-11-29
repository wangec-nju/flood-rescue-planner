#!/usr/bin/env python3
"""Audit real population artifacts with independent rectangular clipping."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from hengzhou_population_independent_geometry import area, clip_rect, projected_cell, allocate_cell
from verify_hengzhou_optical_baseline import sha, require


def close(actual, expected, label, atol=1e-6, rtol=1e-9):
    require(math.isfinite(actual) and math.isfinite(expected) and math.isclose(actual,expected,abs_tol=atol,rel_tol=rtol), f'{label}: {actual} != {expected}')


def audit(path):
    path=Path(path); report=json.loads(path.read_bytes()); grid_info=report['research_grid']
    csvpath=Path(grid_info['csv_path'])
    bindings={str(path.resolve()):sha(path),str(csvpath.resolve()):sha(csvpath)}
    for name in (__file__, Path(__file__).with_name('hengzhou_population_independent_geometry.py'),Path(__file__).with_name('verify_hengzhou_optical_baseline.py')):
        bindings[str(Path(name).resolve())]=sha(name)
    require(sha(csvpath)==grid_info['csv_sha256'],'CSV hash')
    for name,digest in report['provenance']['input_sha256_before_and_after'].items():
        require(sha(name)==digest,'source/tool hash '+name); bindings[str(Path(name).resolve())]=digest
    with csvpath.open() as f: rows=list(csv.DictReader(f))
    h,w=report['target']['shape']; transform=Affine(*report['target']['affine']); gh,gw=(h+99)//100,(w+99)//100
    require(len(rows)==gh*gw==grid_info['cell_count'],'CSV roster count')
    seen=set(); mass_total=0.; support_total=0.; classes=np.zeros((len(report['maps']),4)); status_counts={}
    zero_supported=0; blank_unknown=0
    for row in rows:
        rr,cc=int(row['grid_row']),int(row['grid_col']); require((rr,cc) not in seen and 0<=rr<gh and 0<=cc<gw,'CSV indices');seen.add((rr,cc))
        require(row['cell_id']==f'R{rr:03d}C{cc:03d}','CSV unit id')
        cellarea=min(100,h-100*rr)*min(100,w-100*cc)*100
        close(float(row['cell_area_m2']),cellarea,'unit area');close(float(row['xmin']),transform.c+cc*1000,'xmin');close(float(row['ymax']),transform.f-rr*1000,'ymax')
        support=float(row['known_population_support_area_m2']); missing=float(row['unknown_population_area_m2']); cov=float(row['population_coverage_fraction'])
        require(support>=0 and missing>=0,'negative support');close(support+missing,cellarea,'support partition',.01);close(cov,support/cellarea,'coverage')
        supported=support>1e-6; expected_status='unknown' if not supported else 'partial' if missing>.01 else 'complete'
        require(row['population_status']==expected_status,'status');status_counts[expected_status]=status_counts.get(expected_status,0)+1
        value=row['known_source_people']; require((value!='')==supported,'blank versus known zero')
        people=float(value) if supported else 0.;require(people>=0,'negative population')
        zero_supported+=int(supported and people==0);blank_unknown+=int(not supported)
        mass_total+=people;support_total+=support
        for k,item in enumerate(report['maps']):
            prefix=item['map_id']+'_'; values=[row[prefix+n] for n in ('known_candidate_people','known_noncandidate_people','known_unknown_classification_people','known_new_candidate_people')]
            require(all((v!='')==supported for v in values[:3]),'class missingness')
            nums=[float(v) if v!='' else 0. for v in values]
            require(min(nums)>=0,'negative class mass');close(sum(nums[:3]),people,'per-unit class partition')
            defined=item['new_candidate_code'] is not None
            require((values[3]!='')==(supported and defined),'new null semantics')
            require(nums[3]<=nums[0]+1e-6,'new not subset');classes[k]+=nums
    close(support_total,report['target']['known_population_support_area_m2'],'global support',.01)
    for k,item in enumerate(report['maps']):
        expected=[item[n] for n in ('known_observed_candidate_people','known_observed_noncandidate_people','known_unknown_classification_people','known_new_candidate_people')]
        for j,n in enumerate(expected):
            if n is not None:close(classes[k,j],n,'global class sum')
        close(mass_total+item['outside_roi_known_people'],report['population']['all_source_known_people'],'inside/outside conservation')
        close(sum(v['known_source_people'] for v in item['by_class'].values()),mass_total,'by-class mass')
        close(sum(v['known_population_support_area_m2'] for v in item['by_class'].values()),support_total,'by-class support',.01)
    maps=[]
    for item in report['maps']:
        with rasterio.open(item['path']) as ds:
            require(ds.shape==(h,w) and ds.transform==transform and str(ds.crs)=='EPSG:32649','map geometry')
            image=ds.read(1); require(np.isin(image,[int(x) for x in item['class_meanings']]).all(),'map codes')
            require(not np.any((ds.read_masks(1)==0)&(image!=255)),'map mask')
            hist=np.bincount(image.ravel(),minlength=256)
            for code,values in item['by_class'].items():close(values['known_population_support_area_m2']+values['unknown_population_area_m2'],int(hist[int(code)])*100,'class support+missing',.02)
            maps.append(image)
    with rasterio.open(report['population']['path']) as ds:
        raw=ds.read(1); valid=(ds.read_masks(1)>0)&np.isfinite(raw)&(raw>=0)
        pt=ds.transform; pshape=ds.shape
        require(str(ds.crs)=='EPSG:4326' and ds.tags()['UNITS']=='people per cell','population units/CRS')
        require(ds.nodata==-99999 and ds.tags()['YEAR']=='2026','population nodata/year')
        require(int(valid.sum())==report['population']['valid_source_cells'],'valid source cells')
        close(float(raw[valid].sum(dtype=np.float64)),report['population']['all_source_known_people'],'raw population sum')
        forward=Transformer.from_crs(ds.crs,32649,always_xy=True);backward=Transformer.from_crs(32649,ds.crs,always_xy=True)
        pr,pc=np.indices(raw.shape);lon=pt.c+(pc+.5)*pt.a;lat=pt.f+(pr+.5)*pt.e
        xx,yy=forward.transform(lon,lat);tr=np.floor((transform.f-yy)/10).astype(int);tc=np.floor((xx-transform.c)/10).astype(int)
        inside=(tr>=0)&(tr<h)&(tc>=0)&(tc<w)
        chosen={}; strata={}
        def choose(mask,n,label):
            indices=np.flatnonzero(mask)
            picks=indices[np.unique(np.linspace(0,len(indices)-1,min(n,len(indices)),dtype=int))] if len(indices) else []
            strata[label]=dict(available=int(len(indices)),selected=int(len(picks)))
            for idx in picks:chosen.setdefault(int(idx),[]).append(label)
        for k,(image,item) in enumerate(zip(maps,report['maps'])):
            code=np.full(raw.shape,255,np.uint8);code[inside]=image[tr[inside],tc[inside]]
            choose(valid&inside&np.isin(code,item['candidate_codes']),6,'candidate_'+item['map_id'])
        choose(valid&inside&((tr<12)|(tr>h-13)|(tc<12)|(tc>w-13)),16,'ROI_boundary')
        choose(valid&(raw==0),8,'valid_zero')
        choose(~valid&inside,16,'invalid_population')
        choose(valid&~inside,8,'outside_ROI')
        remaining=128-len(chosen)
        pool=np.flatnonzero(valid&inside); pool=np.array([i for i in pool if int(i) not in chosen])
        for idx in pool[np.unique(np.linspace(0,len(pool)-1,remaining,dtype=int))]:chosen[int(idx)]=['spread_valid']
        require(len(chosen)==128,'128 source samples')
        # Compare only this small sample to frozen producer kernel. Independent geometry above never imports it.
        spec=importlib.util.spec_from_file_location('frozen_pop',report['provenance']['tool_path']);producer=importlib.util.module_from_spec(spec);spec.loader.exec_module(producer)
        import shapely
        source_samples=[]; maxmass=0.;maxarea=0.
        for idx,labels in chosen.items():
            r,c=divmod(idx,raw.shape[1]);poly=projected_cell(r,c,pt,forward)
            record=dict(row=r,col=c,strata=labels,valid=bool(valid[r,c]),raw_value=float(raw[r,c]))
            if valid[r,c]:
                m,a=allocate_cell(poly,float(raw[r,c]),maps,transform,(h,w))
                pm,pa,out,err,supp=producer.overlap_batch(shapely.polygons([poly]),[float(raw[r,c])],maps,(h,w),transform)
                dm=float(np.max(np.abs(m-np.asarray(pm))));da=float(np.max(np.abs(a-np.asarray(pa))))
                require(dm<1e-6 and da<1e-5,'source kernel mismatch')
                maxmass=max(maxmass,dm);maxarea=max(maxarea,da)
                clipped=area(clip_rect(poly,transform.c,transform.f-h*10,transform.c+w*10,transform.f))
                close(float(m[0].sum()),float(raw[r,c])*clipped/area(poly),'source independent partition')
                record.update(max_mass_error_people=dm,max_area_error_m2=da,candidate_people=[float(m[k,item['candidate_codes']].sum()) for k,item in enumerate(report['maps'])])
            else: record['expected_contribution']='excluded, not zero population'
            source_samples.append(record)
        # Recompute complete real units directly from source; no producer calls.
        lookup={(int(x['grid_row']),int(x['grid_col'])):x for x in rows}
        selected={(0,0),(gh-1,gw-1),(gh//2,gw//2)}
        for k in (0,1,6,8,9):
            column=report['maps'][k]['map_id']+'_known_candidate_people'
            best=max(rows,key=lambda row:float(row[column] or 0));selected.add((int(best['grid_row']),int(best['grid_col'])))
        absent=next((x for x in rows if x['population_status']=='unknown'),None)
        if absent:selected.add((int(absent['grid_row']),int(absent['grid_col'])))
        units=[]
        for rr,cc in sorted(selected):
            top,bottom,left,right=rr*100,min(h,(rr+1)*100),cc*100,min(w,(cc+1)*100)
            xmin,xmax=transform.c+left*10,transform.c+right*10;ymax,ymin=transform.f-top*10,transform.f-bottom*10
            corners=[backward.transform(x,y) for x in (xmin,xmax) for y in (ymin,ymax)]
            sourcexy=[~pt*p for p in corners]
            c0=max(0,math.floor(min(v[0] for v in sourcexy))-2);c1=min(pshape[1],math.ceil(max(v[0] for v in sourcexy))+2)
            r0=max(0,math.floor(min(v[1] for v in sourcexy))-2);r1=min(pshape[0],math.ceil(max(v[1] for v in sourcexy))+2)
            mass=np.zeros((len(maps),256));support=np.zeros_like(mass);nsource=0
            for r in range(r0,r1):
                for c in range(c0,c1):
                    if not valid[r,c]:continue
                    poly=projected_cell(r,c,pt,forward)
                    m,a=allocate_cell(poly,float(raw[r,c]),maps,transform,(h,w),(top,bottom,left,right));mass+=m;support+=a;nsource+=1
            row=lookup[rr,cc]; sm=float(support[0].sum());people=float(mass[0].sum())
            close(sm,float(row['known_population_support_area_m2']),'independent unit support',1e-4)
            close(people,float(row['known_source_people'] or 0),'independent unit people')
            for k,item in enumerate(report['maps']):
                expected=[mass[k,item['candidate_codes']].sum(),mass[k,item['noncandidate_codes']].sum(),mass[k,255],mass[k,item['new_candidate_code']] if item['new_candidate_code'] is not None else 0]
                for suffix,value in zip(('known_candidate_people','known_noncandidate_people','known_unknown_classification_people','known_new_candidate_people'),expected):
                    close(float(value),float(row[item['map_id']+'_'+suffix] or 0),'independent unit class')
            units.append(dict(cell_id=row['cell_id'],source_cells_examined=nsource,known_people=people,support_area_m2=sm,all_map_classes_match=True))
            print('independent unit checked',row['cell_id'],flush=True)
    require(all(sha(p)==v for p,v in bindings.items()),'input changed during audit')
    return dict(status='passed_independent_sampled_geometry_and_full_table_consistency',bound_sha256=bindings,full_table=dict(unit_count=len(rows),map_count=len(maps),status_counts=status_counts,blank_unknown_units=blank_unknown,supported_zero_people_units=zero_supported,known_people=mass_total,support_area_m2=support_total,all_partitions_and_new_subsets_pass=True),source_sampling=dict(sample_count=len(source_samples),strata=strata,max_mass_error_people=maxmass,max_area_error_m2=maxarea,samples=source_samples,scope='independent Python clipping versus frozen Shapely kernel on stratified actual cells; invalid source samples excluded by mask'),independent_units=units,limitations=['Not a full independent geometrical recomputation of all source cells','WorldPop2026 estimates allocated uniformly within each source cell; not observed victims','No flood accuracy or event attribution','Missing population remains unknown; valid zero stratum may be absent in real source'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--output',required=True);a=p.parse_args();dest=Path(a.output)
    require(not dest.exists(),'refuse overwrite')
    try:result=audit(a.report)
    except Exception as e:
        with dest.open('x') as f:json.dump(dict(status='failed',error=str(e),tool_sha256=sha(__file__)),f,indent=2)
        raise
    with dest.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(result['status'])

if __name__=='__main__':main()

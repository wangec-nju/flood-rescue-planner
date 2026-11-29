#!/usr/bin/env python3
"""Conservative estimated population on unvalidated candidate classes, never victims."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
import shapely

TARGET_SHAPE = (7399, 8676)
TARGET_TRANSFORM = Affine(10, 0, 272290, 0, -10, 2560770)


def polygons_for_cells(rows, cols, transform, transformer, segments=4):
    """Each edge has segments straight pieces; 1/2/4 => 4/8/16 vertices."""
    if segments < 1:
        raise ValueError('segments must be positive')
    t = np.arange(segments, dtype=float) / segments
    dx = np.concatenate([t, np.ones_like(t), 1-t, np.zeros_like(t)])
    dy = np.concatenate([np.zeros_like(t), t, np.ones_like(t), 1-t])
    c = np.asarray(cols)[:, None] + dx
    r = np.asarray(rows)[:, None] + dy
    x = transform.a*c + transform.b*r + transform.c
    y = transform.d*c + transform.e*r + transform.f
    x, y = transformer.transform(x, y)
    return shapely.polygons(np.stack([x, y], axis=-1))


def grid_bounds(shape, transform):
    h, w = shape
    if transform.a <= 0 or transform.e >= 0 or transform.b != 0 or transform.d != 0:
        raise ValueError('target must be north-up, positive x, negative y')
    return (transform.c, transform.f+h*transform.e, transform.c+w*transform.a, transform.f)


def overlap_batch(polygons, counts, maps, shape, transform, grid_accumulator=None):
    """Return class mass/area, outside mass, per-cell conservation error."""
    counts = np.asarray(counts, dtype=np.float64)
    if np.any(~np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError('population counts must be finite and nonnegative')
    areas = shapely.area(polygons)
    if np.any(~np.isfinite(areas)) or np.any(areas <= 0) or not np.all(shapely.is_valid(polygons)):
        raise ValueError('invalid source polygons')
    roi = shapely.box(*grid_bounds(shape, transform))
    inside = shapely.area(shapely.intersection(polygons, roi))
    bounds = shapely.bounds(polygons)
    h, w = shape
    rowparts, fineparts = [], []
    for i, (x0, y0, x1, y1) in enumerate(bounds):
        c0 = max(0, int(np.floor((x0-transform.c)/transform.a)))
        c1 = min(w, int(np.ceil((x1-transform.c)/transform.a)))
        r0 = max(0, int(np.floor((transform.f-y1)/(-transform.e))))
        r1 = min(h, int(np.ceil((transform.f-y0)/(-transform.e))))
        if c1 <= c0 or r1 <= r0:
            continue
        if (c1-c0)*(r1-r0) > 10000:
            raise ValueError('source cell spans >10000 target cells; unexpected grid')
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing='ij')
        fineparts.append((rr*w+cc).ravel())
        rowparts.append(np.full(rr.size, i, dtype=np.int32))
    allocated = np.zeros(len(counts), dtype=float)
    masses = [np.zeros(256) for _ in maps]
    coverage = [np.zeros(256) for _ in maps]
    if fineparts:
        fine = np.concatenate(fineparts)
        src = np.concatenate(rowparts)
        rr, cc = fine//w, fine%w
        x0 = transform.c+cc*transform.a
        y1 = transform.f+rr*transform.e
        boxes = shapely.box(x0, y1+transform.e, x0+transform.a, y1)
        cross = shapely.area(shapely.intersection(polygons[src], boxes))
        if np.any(cross < 0) or np.any(~np.isfinite(cross)):
            raise ValueError('invalid intersection areas')
        allocated = np.bincount(src, weights=cross, minlength=len(counts))
        weight_mass = cross/areas[src]*counts[src]
        if grid_accumulator is not None:
            g = grid_accumulator
            grid_id = (rr//100)*g['width']+cc//100
            g['people'] += np.bincount(grid_id, weights=weight_mass, minlength=g['size'])
            g['support'] += np.bincount(grid_id, weights=cross, minlength=g['size'])
        for k, image in enumerate(maps):
            labels = image.reshape(-1)[fine]
            if grid_accumulator is not None:
                candidate = np.isin(labels, [1,2] if g['kinds'][k]=='sar' else [1])
                group = np.where(labels==255, 2, np.where(candidate, 0, 1))
                g['classes'][k] += np.bincount(group*g['size']+grid_id, weights=weight_mass, minlength=3*g['size']).reshape(3,g['size'])
            masses[k] = np.bincount(labels, weights=weight_mass, minlength=256)
            coverage[k] = np.bincount(labels, weights=cross, minlength=256)
    error = np.abs(allocated-inside)
    if np.any(error > np.maximum(1e-6, areas*1e-9)):
        raise ValueError(f'per-source intersection conservation failed: {error.max()} m2')
    outside_fraction = (areas-inside)/areas
    if np.any(outside_fraction < -1e-9) or np.any(outside_fraction > 1+1e-9):
        raise ValueError('invalid outside fraction')
    return masses, coverage, float(np.dot(counts, outside_fraction)), float(error.max(initial=0)), float(inside.sum())


def validate_map(image, kind):
    if kind not in ('sar', 's2'):
        raise ValueError('kind must be sar or s2')
    allowed = [0, 1, 2, 3, 255] if kind == 'sar' else [0, 1, 255]
    if image.dtype != np.uint8 or not np.all(np.isin(image, allowed)):
        raise ValueError(f'invalid {kind} dtype or class codes')


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def analyze(population, candidates, output, batch_size=256, grid_csv=None):
    output = Path(output)
    grid_csv = Path(grid_csv) if grid_csv else output.with_suffix('.grid-1km.csv')
    if output.resolve() == grid_csv.resolve():
        raise ValueError('JSON and CSV outputs must be different paths')
    for destination in (output, grid_csv):
        if destination.exists():
            raise FileExistsError(f'refusing overwrite: {destination}')
    if not 1 <= batch_size <= 512:
        raise ValueError('batch-size must be 1..512')
    started = time.monotonic()
    maps, details = [], []
    pixel_area = abs(TARGET_TRANSFORM.a*TARGET_TRANSFORM.e)
    for kind, path in candidates:
        with rasterio.open(path) as ds:
            if ds.count != 1 or ds.crs != rasterio.crs.CRS.from_epsg(32649) or ds.shape != TARGET_SHAPE or ds.transform != TARGET_TRANSFORM:
                raise ValueError(f'candidate grid/count mismatch: {path}')
            if ds.nodata not in (None, 255):
                raise ValueError(f'candidate nodata must be absent or 255: {path}')
            image = ds.read(1)
            if np.any((ds.read_masks(1) == 0) & (image != 255)):
                raise ValueError(f'masked candidate pixels are not encoded 255: {path}')
        validate_map(image, kind)
        maps.append(image)
        details.append({'kind': kind, 'path': str(path), 'sha256': file_sha256(path), 'class_total_area_m2': np.bincount(image.ravel(), minlength=256).astype(float)*pixel_area})
    if not maps:
        raise ValueError('at least one candidate required')
    gh, gw = ((TARGET_SHAPE[0]+99)//100, (TARGET_SHAPE[1]+99)//100)
    grid = {'width':gw, 'size':gh*gw, 'kinds':[d['kind'] for d in details], 'people':np.zeros(gh*gw), 'support':np.zeros(gh*gw), 'classes':np.zeros((len(maps),3,gh*gw))}
    with rasterio.open(population) as ds:
        tags = ds.tags()
        if ds.count != 1 or ds.crs is None or ds.scales != (1.0,) or ds.offsets != (0.0,):
            raise ValueError('unsupported population band/crs/scale/offset')
        units = tags.get('UNITS', '').lower()
        if units != 'people per cell':
            raise ValueError('population must explicitly declare UNITS=people per cell')
        data = ds.read(1, masked=True)
        rows, cols = np.nonzero(~np.ma.getmaskarray(data))
        counts = np.asarray(data.data[rows, cols], dtype=float)
        if not counts.size or np.any(counts < 0) or np.any(~np.isfinite(counts)):
            raise ValueError('empty or invalid population')
        transformer = Transformer.from_crs(ds.crs, 'EPSG:32649', always_xy=True)
        roi = shapely.box(*grid_bounds(TARGET_SHAPE, TARGET_TRANSFORM))
        sample = np.unique(np.linspace(0, len(rows)-1, min(512, len(rows)), dtype=int))
        samples = [polygons_for_cells(rows[sample], cols[sample], ds.transform, transformer, n) for n in (1, 2, 4)]
        a4, a8, a16 = [shapely.area(p) for p in samples]
        convergence = {'sample_cells': len(sample), 'vertices': [4,8,16], 'max_relative_area_4_vs_16': float(np.max(np.abs(a4-a16)/a16)), 'max_relative_area_8_vs_16': float(np.max(np.abs(a8-a16)/a16)), 'max_symmetric_difference_4_vs_16_m2': float(np.max(shapely.area(shapely.symmetric_difference(samples[0], samples[2])))), 'max_symmetric_difference_8_vs_16_m2': float(np.max(shapely.area(shapely.symmetric_difference(samples[1], samples[2])))), 'production_vertices_per_cell': 16, 'scope': 'deterministic sample; numerical approximation evidence, not rigorous global curved-boundary error bound'}
        if convergence['max_relative_area_8_vs_16'] > 1e-6:
            raise ValueError('densification sample did not converge')
        # Densify entire source outer boundary independently, to check real footprint.
        footprint_transform = ds.transform*Affine.scale(ds.width, ds.height)
        footprint = polygons_for_cells(np.array([0]), np.array([0]), footprint_transform, transformer, 256)[0]
        roi_area = float(shapely.area(roi))
        footprint_overlap = float(shapely.area(shapely.intersection(footprint, roi)))
        mass = [np.zeros(256) for _ in maps]
        area = [np.zeros(256) for _ in maps]
        outside = 0.; support = 0.; max_error = 0.
        for start in range(0, len(rows), batch_size):
            stop = start+batch_size
            polys = polygons_for_cells(rows[start:stop], cols[start:stop], ds.transform, transformer, 4)
            m, a, o, e, supp = overlap_batch(polys, counts[start:stop], maps, TARGET_SHAPE, TARGET_TRANSFORM, grid)
            for k in range(len(maps)):
                mass[k] += m[k]; area[k] += a[k]
            outside += o; support += supp; max_error = max(max_error, e)
            if start % (batch_size*100) == 0:
                print(f'population cells {min(stop,len(rows))}/{len(rows)}', file=sys.stderr, flush=True)
        total = float(counts.sum())
        result_maps = []
        for k, detail in enumerate(details):
            kind = detail['kind']; codes = (0,1,2,3,255) if kind == 'sar' else (0,1,255)
            candidate_codes = (1,2) if kind == 'sar' else (1,)
            noncandidate_codes = (0,3) if kind == 'sar' else (0,)
            missing = detail.pop('class_total_area_m2')-area[k]
            if np.min(missing) < -0.01:
                raise ValueError('known population area exceeds class area')
            residual = total-(float(mass[k].sum())+outside)
            if abs(residual) > max(1e-6, total*1e-9):
                raise ValueError(f'global conservation failed {residual}')
            result_maps.append({**detail, 'known_observed_candidate_people': float(mass[k][list(candidate_codes)].sum()), 'known_observed_noncandidate_people': float(mass[k][list(noncandidate_codes)].sum()), 'known_unknown_classification_people': float(mass[k][255]), 'sar_new_dark_code2_people': float(mass[k][2]) if kind=='sar' else None, 'outside_roi_known_people': outside, 'conservation_residual_people': residual, 'by_class': {str(c): {'known_source_people': float(mass[k][c]), 'known_population_support_area_m2': float(area[k][c]), 'unknown_population_area_m2': float(max(0., missing[c]))} for c in codes}})
        result = {'label': 'population-on-unvalidated-candidates', 'not_observed_disaster_victims': True, 'assumptions': ['estimated people per source cell', 'uniform population within each source cell in EPSG:32649 projected area', '16-vertex projected cell approximation', 'no zero filling of missing population', 'candidate dates/sensors are separate; do not sum as unique people'], 'population': {'path': str(population), 'sha256': file_sha256(population), 'tags': tags, 'valid_source_cells': len(counts), 'all_source_known_people': total}, 'target': {'crs':'EPSG:32649','shape':list(TARGET_SHAPE),'affine':list(TARGET_TRANSFORM)[:6], 'roi_area_m2': roi_area, 'known_population_support_area_m2':support, 'unknown_population_area_m2':max(0.,roi_area-support), 'outside_source_footprint_area_m2': max(0.,roi_area-footprint_overlap), 'footprint_approximation_segments_per_edge':256}, 'convergence':convergence, 'max_per_cell_intersection_area_residual_m2':max_error, 'maps': result_maps, 'versions': {'numpy':np.__version__, 'rasterio':rasterio.__version__, 'shapely':shapely.__version__}, 'elapsed_seconds':time.monotonic()-started}
    # Group all 100x100 fine cells; edge cells keep their actual clipped area.
    import csv
    gr, gc = np.divmod(np.arange(grid['size']), gw)
    grid_area = np.minimum(100,TARGET_SHAPE[0]-gr*100)*np.minimum(100,TARGET_SHAPE[1]-gc*100)*pixel_area
    unknown_area = grid_area-grid['support']
    if np.min(unknown_area) < -0.01:
        raise ValueError('grid support exceeds area')
    tolerance = max(1e-6,total*1e-9)
    grid_residual = total-outside-float(grid['people'].sum())
    per_grid_error = np.max(np.abs(grid['classes'].sum(axis=1)-grid['people'][None,:]))
    if abs(grid_residual)>tolerance or per_grid_error>tolerance or abs(grid['support'].sum()-support)>0.01:
        raise ValueError('1km grid conservation failed')
    for k, item in enumerate(result_maps):
        expected = [item['known_observed_candidate_people'],item['known_observed_noncandidate_people'],item['known_unknown_classification_people']]
        if np.max(np.abs(grid['classes'][k].sum(axis=1)-expected))>tolerance:
            raise ValueError('grid class totals disagree with global totals')
    base_fields=['cell_id','grid_row','grid_col','xmin','ymax','cell_area_m2','known_population_support_area_m2','population_coverage_fraction','unknown_population_area_m2','known_source_people','population_status']
    map_fields=[f'map_{k+1:02d}_{name}' for k in range(len(maps)) for name in ('known_candidate_people','known_noncandidate_people','known_unknown_classification_people')]
    grid_csv.parent.mkdir(parents=True,exist_ok=True)
    with grid_csv.open('x',newline='') as f:
        writer=csv.writer(f);writer.writerow(base_fields+map_fields)
        for i in range(grid['size']):
            # Empty numeric population means no known source support, not zero people.
            supported=grid['support'][i]>1e-6
            status='unknown' if not supported else ('partial' if unknown_area[i]>0.01 else 'complete')
            row=[f'R{gr[i]:03d}C{gc[i]:03d}',int(gr[i]),int(gc[i]),TARGET_TRANSFORM.c+gc[i]*100*TARGET_TRANSFORM.a,TARGET_TRANSFORM.f+gr[i]*100*TARGET_TRANSFORM.e,float(grid_area[i]),float(grid['support'][i]),float(grid['support'][i]/grid_area[i]),float(max(0.,unknown_area[i])),float(grid['people'][i]) if supported else '',status]
            row += [float(grid['classes'][k,j,i]) if supported else '' for k in range(len(maps)) for j in range(3)]
            writer.writerow(row)
    result['research_grid']={'csv_path':str(grid_csv),'cell_size_fine_pixels':100,'shape':[gh,gw],'cell_count':grid['size'],'population_blank_means':'no known population support; not zero population','partial_population_means':'known-source conditional estimate only; unknown population not filled','map_columns':{f'map_{k+1:02d}':details[k]['path'] for k in range(len(maps))},'global_conservation_residual_people':grid_residual,'max_per_grid_class_partition_residual_people':float(per_grid_error),'known_support_area_sum_m2':float(grid['support'].sum())}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--population', required=True)
    p.add_argument('--candidate', action='append', required=True, metavar='sar:PATH|s2:PATH')
    p.add_argument('--output', required=True)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--grid-csv', help='default: OUTPUT with .grid-1km.csv suffix')
    args = p.parse_args()
    candidates = []
    for value in args.candidate:
        kind, sep, path = value.partition(':')
        if not sep or kind not in ('sar','s2') or not path:
            p.error('--candidate must be sar:PATH or s2:PATH')
        candidates.append((kind, Path(path)))
    analyze(Path(args.population), candidates, Path(args.output), args.batch_size, args.grid_csv)


if __name__ == '__main__':
    main()

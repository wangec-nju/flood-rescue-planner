#!/usr/bin/env python3
"""Supplemental optical candidate changes, never event flood ground truth.

20m indices are nearest-neighbour expanded onto the exact 10m AOI; this adds
no spatial information. Only joint valid/clear observations enter transitions.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from analyze_hengzhou_optical_baseline import baseline_candidates

DAYS = ('2026-07-03', '2026-07-10', '2026-08-09', '2026-08-12')
LATER = ('2026-07-10', '2026-07-13', '2026-07-25', '2026-08-09', '2026-08-12')
CODES = {'dry': 0, 'persistent': 1, 'gain': 2, 'retreat': 3, 'unknown': 255}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def classify_indices(values, masks, clear):
    require(values.shape[0] == 2 and masks.shape == values.shape, 'Expected NDWI/MNDWI pair')
    valid = np.all(masks & np.isfinite(values) & (values >= -1) & (values <= 1), axis=0) & clear
    return valid, valid & np.all(values > 0, axis=0)


def transition(before, after, before_valid, after_valid):
    require(before.shape == after.shape == before_valid.shape == after_valid.shape, 'Shape mismatch')
    common = before_valid & after_valid
    out = np.array([0, 2, 3, 1], np.uint8)[before.astype(np.uint8) * 2 + after.astype(np.uint8)]
    out[~common] = 255
    return out


def counts(codes):
    require(np.all(np.isin(codes, list(CODES.values()))), 'Unexpected transition code')
    c = {k: int(np.count_nonzero(codes == v)) for k, v in CODES.items()}
    c.update(common_valid=codes.size-c['unknown'], net=c['gain']-c['retreat'])
    require(c['net'] == (c['persistent']+c['gain'])-(c['persistent']+c['retreat']), 'Net balance failure')
    return c


def add(target, values):
    for k, v in values.items():
        target[k] = target.get(k, 0) + int(v)


def verify_index(ds, day, grid):
    require(ds.count == 2 and ds.descriptions == ('NDWI', 'MNDWI'), 'Unverified index band ordering')
    require(ds.nodata == -9999 and all(x in ('float32', 'float64') for x in ds.dtypes), 'Unexpected index encoding')
    require(ds.crs == rasterio.crs.CRS.from_string(grid['crs']), 'Index CRS mismatch')
    require(ds.transform == from_origin(grid['x0'], grid['y1'], 20, 20), 'Index grid mismatch')
    require(ds.shape == ((grid['H']+1)//2, (grid['W']+1)//2), 'Index extent mismatch')
    tags = ds.tags()
    require(tags.get('DAY') == day and tags.get('CLEAR_SCL') == '4,5,6', 'Missing date/quality metadata')
    require(tags.get('SCENES') and tags.get('SOURCE'), 'Missing scene source IDs')
    return tags


def exact_grid(ds, grid):
    require(ds.shape == (grid['H'], grid['W']) and ds.crs == rasterio.crs.CRS.from_string(grid['crs'])
            and ds.transform == from_origin(grid['x0'], grid['y1'], 10, 10), 'Legacy grid mismatch: '+ds.name)


def run(args):
    root, out = Path(args.data_root), Path(args.output_dir)
    require(not out.exists(), 'Output directory must be new')
    grid_path = root/'grid.json'
    grid = json.loads(grid_path.read_text())
    require(grid['x1']-grid['x0'] == grid['W']*10 and grid['y1']-grid['y0'] == grid['H']*10, 'Invalid grid extent')
    inputs = []
    def bind(p):
        p = Path(p)
        entry = {'path': str(p.resolve()), 'sha256': sha256(p), 'bytes': p.stat().st_size}
        inputs.append(entry)
        return entry
    bind(grid_path)
    report = {'status': 'running', 'noGT': True, 'noeventfloodattribution': True, 'grid': grid,
              'threshold': 'NDWI > 0 AND MNDWI > 0, fixed; no fitting', 'transition_codes': CODES,
              'resolution_rule': '20m nearest-neighbour expansion to exact original 10m grid; no added information; crop last row to AOI. Each output pixel is 100 m2.',
              'baseline_limitation': 'Provided composite DOY94 means April4 only if calendar2026 convention is correct; source scene IDs/date authenticity remain unverified for that legacy composite.',
              'provenance': {'inputs': inputs, 'tool_sha256': sha256(__file__), 'baseline_function_sha256': sha256(Path(__file__).with_name('analyze_hengzhou_optical_baseline.py'))},
              'clear_coverage': {}, 'outputs': {}, 'baseline_sensitivity': {}}
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64<<20))
        def open_bound(p):
            entry = bind(p)
            ds = stack.enter_context(rasterio.open(p))
            require(all(Path(x).resolve() == Path(p).resolve() for x in ds.files), 'Unbound external sidecar')
            entry.update(shape=list(ds.shape), descriptions=list(ds.descriptions), nodata=ds.nodata, tags=ds.tags())
            return ds
        def warp(ds):
            return stack.enter_context(WarpedVRT(ds, crs=grid['crs'], transform=from_origin(grid['x0'], grid['y1'], 10, 10),
                width=grid['W'], height=grid['H'], resampling=Resampling.nearest))
        indices = {}
        scenes = {}
        for day in DAYS:
            ds = open_bound(root/'observations/sentinel2/water_indices_20m'/f's2_water_indices_{day}.tif')
            tags = verify_index(ds, day, grid)
            indices[day] = warp(ds)
            scenes[day] = set(tags['SCENES'].split(','))
        scls = {}
        for day in (*DAYS, '2026-07-05', '2026-07-08'):
            paths = sorted((root/'observations/sentinel2/scl'/day).glob('*_scl.tif'))
            require(paths, 'Missing SCL day '+day)
            if day in scenes:
                require({p.name.removesuffix('_scl.tif') for p in paths} == scenes[day], 'Index/SCL scene IDs disagree')
            scls[day] = []
            for p in paths:
                ds = open_bound(p)
                require(ds.count == 1 and ds.nodata == 0 and ds.res == (20, 20), 'Unverified SCL contract')
                scls[day].append(warp(ds))
            report['clear_coverage'][day] = {'clear_pixels': 0, 'observed_pixels': 0, 'index_valid_pixels': 0}
        old = {}
        for day in ('2026-07-13', '2026-07-25'):
            ds = open_bound(Path(args.candidate_dir)/f's2_{day}_candidate.tif')
            exact_grid(ds, grid)
            require(ds.count == 1 and ds.nodata == 255, 'Legacy candidate encoding mismatch')
            old[day] = ds
        base = open_bound(args.legacy_pre)
        doy = open_bound(root/'observations/sentinel2/support_package/s2_pre_doy.tif')
        exact_grid(base, grid); exact_grid(doy, grid)
        require(base.count == 6 and doy.count == 1, 'Legacy baseline band contract mismatch')
        out.mkdir(parents=True)
        profile = dict(driver='GTiff', width=grid['W'], height=grid['H'], count=1, dtype='uint8', crs=grid['crs'],
                       transform=from_origin(grid['x0'], grid['y1'], 10, 10), nodata=255, compress='deflate', tiled=True)
        writers = {}
        for baseline in ('jul03', 'provided'):
            for day in LATER:
                name = f'change_{baseline}_to_{day}.tif'
                writers[(baseline, day)] = stack.enter_context(rasterio.open(out/name, 'w', **profile))
                writers[(baseline, day)].update_tags(SEMANTICS=json.dumps(CODES), NO_GROUND_TRUTH='true', BASELINE=baseline, LATER=day)
                report['outputs'][name] = {'path': str((out/name).resolve()), 'baseline': baseline, 'later': day, 'counts': {}}
        for row in range(0, grid['H'], 128):
            win = Window(0, row, grid['W'], min(128, grid['H']-row))
            shape = (int(win.height), grid['W'])
            states = {}
            for day, datasets in scls.items():
                clear, observed = np.zeros(shape, bool), np.zeros(shape, bool)
                for ds in datasets:
                    values = ds.read(1, window=win)
                    mask = ds.read_masks(1, window=win) > 0
                    require(np.all(np.isin(values[mask], np.arange(12))), 'Invalid SCL class')
                    clear |= mask & np.isin(values, (4, 5, 6))
                    observed |= mask
                add(report['clear_coverage'][day], {'clear_pixels': np.count_nonzero(clear), 'observed_pixels': np.count_nonzero(observed)})
                if day in indices:
                    ds = indices[day]
                    states[day] = classify_indices(ds.read(window=win), ds.read_masks(window=win)>0, clear)
                    add(report['clear_coverage'][day], {'index_valid_pixels': np.count_nonzero(states[day][0])})
            for day, ds in old.items():
                values = ds.read(1, window=win)
                require(np.all(np.isin(values, (0, 1, 255))), 'Invalid legacy candidate code')
                require(np.array_equal(ds.read_masks(1, window=win)>0, values != 255), 'Legacy mask mismatch')
                states[day] = values != 255, values == 1
            bv, bw, _ = baseline_candidates(base.read(window=win), base.read_masks(window=win)>0, doy.read(1, window=win), doy.read_masks(1, window=win)>0)
            baselines = {'provided': (bv, bw), 'jul03': states['2026-07-03']}
            for day in LATER:
                av, aw = states[day]
                for baseline, (valid, water) in baselines.items():
                    codes = transition(water, aw, valid, av)
                    writers[(baseline, day)].write(codes, 1, window=win)
                    add(report['outputs'][f'change_{baseline}_to_{day}.tif']['counts'], counts(codes))
                joint = bv & states['2026-07-03'][0] & av
                sensitivity = report['baseline_sensitivity'].setdefault(day, {'provided': {}, 'jul03': {}})
                for baseline, (valid, water) in baselines.items():
                    add(sensitivity[baseline], counts(transition(water, aw, joint, joint)))
    total = grid['W']*grid['H']
    for day, item in report['clear_coverage'].items():
        item.update(clear_fraction=item['clear_pixels']/total, clear_km2=item['clear_pixels']/10000,
                    index_valid_fraction=item['index_valid_pixels']/total,
                    eligible_near_baseline=day == '2026-07-03' and item['index_valid_pixels'] > 0)
        if day in ('2026-07-05', '2026-07-08'):
            item['baseline_decision'] = 'rejected_zero_clear' if item['clear_pixels'] == 0 else 'requires_reflectance_validation_not_used'
    for name, item in report['outputs'].items():
        item['sha256'] = sha256(out/name)
        item['area_km2'] = {k: v/10000 for k, v in item['counts'].items()}
    for source in inputs:
        require(sha256(source['path']) == source['sha256'], 'Source changed during analysis: '+source['path'])
    report['provenance']['sources_unchanged_after_run'] = True
    report['status'] = 'completed_unvalidated'
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'report': str(out/'report.json'), 'outputs': len(report['outputs']), 'clear_coverage': report['clear_coverage']}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default='data/hengzhou')
    p.add_argument('--legacy-pre', required=True)
    p.add_argument('--candidate-dir', default='results/hengzhou-q234-v2/candidates')
    p.add_argument('--output-dir', required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()

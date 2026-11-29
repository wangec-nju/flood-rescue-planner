#!/usr/bin/env python3
"""Fetch independent ESA WorldCover 2021 classes for the frozen validation split.
Only validation label raster headers are opened; label pixel arrays are never read.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request
from datetime import datetime, timezone

import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window, from_bounds
from rasterio.transform import array_bounds
from rasterio.warp import reproject, Resampling

CLASSES = {0: 'missing', 10: 'Tree cover', 20: 'Shrubland', 30: 'Grassland',
           40: 'Cropland', 50: 'Built-up', 60: 'Bare / sparse vegetation',
           70: 'Snow and ice', 80: 'Permanent water bodies',
           90: 'Herbaceous wetland', 95: 'Mangroves', 100: 'Moss and lichen'}
URL = ('https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/'
       'ESA_WorldCover_10m_2021_v200_{}_Map.tif')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(array, crs):
    if rasterio.crs.CRS.from_user_input(crs) != rasterio.crs.CRS.from_epsg(4326):
        raise ValueError('Expected WorldCover EPSG:4326 grid')
    if not set(np.unique(array)).issubset(CLASSES):
        raise ValueError('Illegal WorldCover class; interpolation or corrupt source')


def warp(source, transform, crs, shape, target_transform, target_crs, dx=0, dy=0):
    validate(source, crs)
    out = np.zeros(shape, np.uint8)
    shifted = transform @ Affine.translation(dx, dy)
    reproject(source, out, src_transform=shifted, src_crs=crs,
              src_nodata=0, dst_transform=target_transform, dst_crs=target_crs,
              dst_nodata=0, resampling=Resampling.nearest)
    validate(out, target_crs)
    return out


def counts(a):
    return {str(k): int(np.count_nonzero(a == k)) for k in CLASSES}


def write_tif(path, a, transform, crs):
    with rasterio.open(path, 'w', driver='GTiff', height=a.shape[0], width=a.shape[1],
                       count=1, dtype='uint8', crs=crs, transform=transform,
                       nodata=0, compress='deflate') as ds:
        ds.write(a, 1)
        ds.update_tags(source='ESA WorldCover 2021 v200', resampling='nearest',
                       caveat='Independent annual land-cover proxy, not pixel-level ground truth')


def run(root, output):
    splitpath = root / 'problem/data/attachment1/split.json'
    auditpath = root / 'problem/data/attachment1/audit-v2.json'
    metapath = root / 'problem/data/attachment1/metadata-v2.csv'
    split = json.loads(splitpath.read_text())
    anomalies = set(json.loads(auditpath.read_text())['scale_anomaly_ids'])
    selected = [(i, t) for i, t in enumerate(split['tiles']) if t['split'] == 'val']
    if len(selected) != 146 or len({t['id'] for _, t in selected}) != 146:
        raise ValueError('Frozen validation split must contain exactly 146 unique IDs')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'native').mkdir(exist_ok=True)
    (output / 'tiles').mkdir(exist_ok=True)
    manifest = dict(schema=1, created_utc=datetime.now(timezone.utc).isoformat(),
                    split_sha256=sha(splitpath), metadata_sha256=sha(metapath),
                    audit_sha256=sha(auditpath), classes=CLASSES,
                    source_year=2021, source_version='v200',
                    sample='All 146 previously seen validation/development tiles; not independent test',
                    caveat='Annual independent land-cover product, not pixel-level ground truth; attachment event date unknown. Class 0 is missing, never bare land.',
                    resampling='nearest', label_pixels_read=False,
                    shift_definition='Translate native source grid by dx/dy in {-1,0,1} pixels; compare on unchanged target grid. Positive dx east; positive dy south.',
                    native_padding_degrees=0.001, native_padding_minimum_m_approx=95,
                    source_info_url='https://esa-worldcover.org/en/data-access',
                    scale_anomaly_val_ids=[t['id'] for _, t in selected if t['id'] in anomalies],
                    sources=[], tiles=[])
    for region, tile in [('west', 'N27E111'), ('east', 'N27E114')]:
        group = [(i, t) for i, t in selected if t['region'] == region]
        url = URL.format(tile)
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as r:
            obj = {k: r.headers.get(k) for k in ['ETag', 'Last-Modified', 'Content-Length', 'x-amz-version-id', 'Accept-Ranges']}
            obj['http_status'] = r.status
        native = output / 'native' / f'{tile}_val_pad.tif'
        sidecar = native.with_suffix('.json')
        if native.exists() and sidecar.exists():
            info = json.loads(sidecar.read_text())
            if info['sha256'] != sha(native) or info['http']['ETag'] != obj['ETag'] or info['split_sha256'] != manifest['split_sha256']:
                raise ValueError('Native cache hash, split or remote ETag changed')
        else:
            b = [min(t['bounds'][0] for _, t in group)-0.001,
                 min(t['bounds'][1] for _, t in group)-0.001,
                 max(t['bounds'][2] for _, t in group)+0.001,
                 max(t['bounds'][3] for _, t in group)+0.001]
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', GDAL_HTTP_TIMEOUT='30'):
                with rasterio.open(url) as ds:
                    w = from_bounds(*b, ds.transform)
                    c0, r0 = math.floor(w.col_off), math.floor(w.row_off)
                    w = Window(c0, r0, math.ceil(w.col_off+w.width)-c0, math.ceil(w.row_off+w.height)-r0)
                    a = ds.read(1, window=w)
                    validate(a, ds.crs)
                    tr = ds.window_transform(w)
                    info = dict(url=url, http=obj, native_window=list(w.flatten()),
                                full_source_transform=list(ds.transform)[:6],
                                full_source_shape=list(ds.shape), crs=str(ds.crs),
                                transform=list(tr)[:6], shape=list(a.shape),
                                split_sha256=manifest['split_sha256'], classes_counts=counts(a))
            write_tif(native, a, tr, 'EPSG:4326')
            info.update(path=str(native.relative_to(root)), sha256=sha(native))
            sidecar.write_text(json.dumps(info, indent=2)+'\n')
        manifest['sources'].append(info)
        with rasterio.open(native) as ds:
            a, tr, crs = ds.read(1), ds.transform, ds.crs
        for index, t in group:
            # Selected validation metadata only: never call read() on a label dataset.
            lp = root / t['files']['label']['path']
            with rasterio.open(lp) as label:
                target_tr, target_crs, shape = label.transform, label.crs, label.shape
                if target_crs != rasterio.crs.CRS.from_epsg(4326):
                    raise ValueError(f'Unexpected target CRS for {t["id"]}')
            target_bounds = array_bounds(*shape, target_tr)
            if not np.allclose(target_bounds, t['bounds'], atol=1e-10, rtol=0):
                raise ValueError(f'Frozen split bounds mismatch for {t["id"]}')
            local_w = from_bounds(*target_bounds, tr)
            c0 = max(0, math.floor(local_w.col_off)-3)
            r0 = max(0, math.floor(local_w.row_off)-3)
            c1 = min(a.shape[1], math.ceil(local_w.col_off+local_w.width)+3)
            r1 = min(a.shape[0], math.ceil(local_w.row_off+local_w.height)+3)
            local = a[r0:r1, c0:c1]
            local_tr = tr @ Affine.translation(c0, r0)
            grid = dict(shape=list(shape), transform=list(target_tr)[:6], crs=str(target_crs))
            grid_sha = hashlib.sha256(json.dumps(grid, sort_keys=True).encode()).hexdigest()
            out = warp(local, local_tr, crs, shape, target_tr, target_crs)
            path = output / 'tiles' / f'wc_{t["id"]}.tif'
            write_tif(path, out, target_tr, target_crs)
            sensitivity = []
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dx == dy == 0:
                        continue
                    shifted = warp(local, local_tr, crs, shape, target_tr, target_crs, dx, dy)
                    valid = (out != 0) & (shifted != 0)
                    sensitivity.append(dict(dx=dx, dy=dy, changed_pixels=int(np.count_nonzero(out != shifted)),
                                            jointly_valid_pixels=int(valid.sum()),
                                            jointly_valid_changed_pixels=int(np.count_nonzero((out != shifted) & valid)),
                                            missing_pixels=int(np.count_nonzero(shifted == 0))))
            manifest['tiles'].append(dict(tile_id=t['id'], region=region, split='val',
                split_array_index=index, inputindex=dict(source='split.json tiles array', index=index, original_id=t['id']),
                label_path=t['files']['label']['path'], label_sha256_declared=t['files']['label']['sha256'],
                label_hash_note='Declared input hash from frozen split; label pixel bytes not read or rehashed',
                scale_anomaly=t['id'] in anomalies, path=str(path.relative_to(root)), sha256=sha(path),
                label_metadata_sha256=grid_sha,
                local_source_window=[c0, r0, c1-c0, r1-r0],
                shape=list(shape), transform=list(target_tr)[:6], crs=str(target_crs),
                sourcegrid=dict(path=info['path'], sha256=info['sha256'], transform=info['transform'], crs=info['crs']),
                classes_counts=counts(out), shift_sensitivity=sensitivity))
        print(f'{region}: {len(group)} validation tiles completed', flush=True)
    manifest['tiles'].sort(key=lambda t: t['split_array_index'])
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Manifest: {output / "manifest.json"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, default=Path('results/attachment1-landcover-source-v1'))
    args = parser.parse_args()
    run(args.root.resolve(), (args.root/args.output).resolve())

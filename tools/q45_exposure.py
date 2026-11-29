"""Q4/Q5 v3: add building, road and facility exposure to the ensemble assessment.

New inputs from the Problem 4 data pack: Overture building footprints (model outlines,
published 2026-11), OSM road segments (Geofabrik 2026-11-27), 21 map-marker medical points
and 2 geolocated shelters of 5 reported. Each is joined to the fixed 1-km grid by centroid
or by densified segment sampling against the seven candidate rasters.

Nothing here is damage, victims or verified facility status; see the limitations written
into the receipt.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/hengzhou-q234-v2'
Q4 = ROOT / '第四问_横州数据/processed'
GRID_X0, GRID_Y0, CELL = 272290.0, 2486780.0, 1000.0
NCOL, NROW = 87, 74
TO_PROJ = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cell_of(x, y):
    c = np.floor((np.asarray(x) - GRID_X0) / CELL).astype(int)
    r = np.floor((np.asarray(y) - GRID_Y0) / CELL).astype(int)
    ok = (c >= 0) & (c < NCOL) & (r >= 0) & (r < NROW)
    return r, c, ok


def load_candidates():
    meta = json.loads((RUN / 'population-on-unvalidated-candidates.json').read_text())
    out = {}
    for m in meta['maps']:
        if m['map_id'] in ('map_01', 'map_02', 'map_03', 'map_07', 'map_08', 'map_09', 'map_10'):
            out[m['map_id']] = Path(m['path'])
    return out


def load_rasters(cands):
    """Read each candidate raster once; sampling then costs nothing per feature."""
    out = {}
    for map_id, tif in cands.items():
        with rasterio.open(tif) as ds:
            arr = ds.read(1)
            out[map_id] = dict(arr=arr.astype(bool) if arr.dtype == bool else (arr == 1) | (arr == 2),
                               transform=ds.transform, shape=arr.shape)
    return out


def sample(raster, xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    inv = ~raster['transform']
    cols, rows = inv * (xs, ys)
    cols = np.floor(cols).astype(int)
    rows = np.floor(rows).astype(int)
    h, w = raster['shape']
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    vals = np.zeros(len(xs), dtype=bool)
    vals[inside] = raster['arr'][rows[inside], cols[inside]]
    return vals


def buildings_exposure(rasters):
    path = Q4 / 'buildings_overture_INTERSECTS_2015county_REFERENCE.geojson'
    data = json.loads(path.read_text())
    cx, cy = [], []
    for f in data['features']:
        g = f['geometry']
        if not g or g['type'] not in ('Polygon', 'MultiPolygon'):
            continue
        ring = g['coordinates'][0] if g['type'] == 'Polygon' else g['coordinates'][0][0]
        arr = np.asarray(ring, dtype=float)
        lon, lat = arr[:, 0].mean(), arr[:, 1].mean()
        x, y = TO_PROJ.transform(lon, lat)
        cx.append(x); cy.append(y)
    cx, cy = np.asarray(cx), np.asarray(cy)
    rows, cols, ok = cell_of(cx, cy)
    per = {}
    for map_id, ras in rasters.items():
        hit = sample(ras, cx, cy) & ok
        counts = np.zeros((NROW, NCOL), dtype=np.int32)
        np.add.at(counts, (rows[hit], cols[hit]), 1)
        per[map_id] = counts
    return dict(n=len(cx), per=per, source_features=len(data['features']), sha256=sha(path))


def road_exposure(rasters, step=25.0):
    path = Q4 / 'roads_osm_INTERSECTS_2015county_REFERENCE.geojson'
    data = json.loads(path.read_text())
    segs = []
    for f in data['features']:
        g = f['geometry']
        if not g:
            continue
        lines = [g['coordinates']] if g['type'] == 'LineString' else g['coordinates']
        for line in lines:
            segs.append(np.asarray(line, dtype=float))
    per = {m: np.zeros((NROW, NCOL)) for m in rasters}
    total_len = 0.0
    px, py, pw = [], [], []
    for line in segs:
        x, y = TO_PROJ.transform(line[:, 0], line[:, 1])
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        d = np.hypot(np.diff(x), np.diff(y))
        total_len += float(d.sum())
        for k in range(len(d)):
            n = max(1, int(np.ceil(d[k] / step)))
            t = np.arange(n + 1) / n
            px.append(x[k] + (x[k + 1] - x[k]) * t)
            py.append(y[k] + (y[k + 1] - y[k]) * t)
            pw.append(np.full(n + 1, d[k] / n))
    xs = np.concatenate(px); ys = np.concatenate(py); wts = np.concatenate(pw)
    rows, cols, ok = cell_of(xs, ys)
    for map_id, ras in rasters.items():
        hit = sample(ras, xs, ys) & ok
        np.add.at(per[map_id], (rows[hit], cols[hit]), wts[hit])
    return dict(per=per, segments=len(segs), total_km=total_len / 1000.0, sha256=sha(path))


def facilities():
    out = {}
    for name, file in (('medical', 'medical_facilities_government_map_WGS84_APPROX.geojson'),
                       ('shelter', 'shelter_school_markers_2_APPROX.geojson')):
        d = json.loads((Q4 / file).read_text())
        pts = []
        for f in d['features']:
            lon, lat = f['geometry']['coordinates'][:2]
            x, y = TO_PROJ.transform(lon, lat)
            pts.append((x, y))
        out[name] = np.asarray(pts)
    return out


def distance_grid(points):
    """Distance in km from every cell centre to the nearest facility."""
    xs = GRID_X0 + CELL * (np.arange(NCOL) + .5)
    ys = GRID_Y0 + CELL * (np.arange(NROW) + .5)
    gx, gy = np.meshgrid(xs, ys)
    dist = np.full((NROW, NCOL), np.inf)
    for x, y in points:
        dist = np.minimum(dist, np.hypot(gx - x, gy - y) / 1000.0)
    return dist


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', default='results/q45-exposure-v1')
    args = ap.parse_args()
    out = ROOT / args.output
    if out.exists():
        raise ValueError('refuse to overwrite')
    cands = load_candidates()
    rasters = load_rasters(cands)
    print('candidates:', len(cands), flush=True)
    b = buildings_exposure(rasters)
    print(f'buildings {b["n"]} (features {b["source_features"]})', flush=True)
    r = road_exposure(rasters)
    print(f'roads {r["segments"]} segments {r["total_km"]:.0f} km', flush=True)
    fac = facilities()
    dmed = distance_grid(fac['medical'])
    dshel = distance_grid(fac['shelter'])
    out.mkdir(parents=True)
    np.savez_compressed(out / 'exposure_grids.npz',
                        buildings={m: b['per'][m] for m in cands},
                        roads={m: r['per'][m] for m in cands},
                        medical_km=dmed, shelter_km=dshel)
    receipt = dict(status='complete',
                   claim_status='provisional_dry_run',
                   model_id='legacy-frozen-lightgbm ensemble',
                   inputs={k: sha(ROOT / v) for k, v in
                           [('population_meta', RUN / 'population-on-unvalidated-candidates.json'),
                            ('buildings', Q4 / 'buildings_overture_INTERSECTS_2015county_REFERENCE.geojson'),
                            ('roads', Q4 / 'roads_osm_INTERSECTS_2015county_REFERENCE.geojson'),
                            ('medical', Q4 / 'medical_facilities_government_map_WGS84_APPROX.geojson'),
                            ('shelters', Q4 / 'shelter_school_markers_2_APPROX.geojson')]},
                   totals=dict(buildings_used=b['n'], buildings_source_features=b['source_features'],
                               road_segments=r['segments'], road_km=r['total_km'],
                               medical_points=len(fac['medical']), shelter_points=len(fac['shelter'])),
                   limitations=['buildings are model outlines published 2026-11, not a flood-day inventory',
                                'roads are a post-event OSM snapshot; no passability',
                                'medical points are map markers, not surveyed entrances',
                                'only 2 of 5 reported shelters have coordinates'])
    (out / 'summary.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(receipt['totals'], ensure_ascii=False))


if __name__ == '__main__':
    main()

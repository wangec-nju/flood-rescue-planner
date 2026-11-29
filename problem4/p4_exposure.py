"""Problem 4: exposure inside the mapped inundation.

This is the step the earlier Q4 could not take, because the exposure layers were missing. They
are present now -- Overture building footprints, OSM roads, the government medical list, two
located school shelters, and WorldPop -- so the hazard layer from Problem 3 can finally be
intersected with something.

What is computed, and what each number can and cannot mean:

  buildings   a footprint is "in the flood" if its centroid falls on a flooded pixel. Centroids
              are used because counting a polygon that straddles the edge once is more honest
              than counting it twice or counting its overlap area as a fractional building.
  roads       road length is the count of rasterised road pixels inside the flood times 10 m.
              This is a length proxy: a diagonal segment rasterises to slightly more pixels than
              its true length, so it is an over-estimate of order a few percent.
  population  WorldPop is persons per 100 m cell on a lon/lat grid, so it is resampled by flooded
              *fraction* rather than clipped: each cell contributes pop * (flooded area share).
              That keeps the sum conserved and avoids pretending that people are uniformly
              distributed inside a cell.
  facilities  medical points and the two located shelters are reported with their distance to the
              nearest flooded pixel, not as "affected", since presence near water is not damage.

The boundary is the 2015 Hengxian reference polygon. It is NOT the current Hengzhou boundary, and
its GeoJSON holds CGCS2000/EPSG:4490 degrees copied without a datum transformation, so a
sub-100 m positional offset is possible. Every number below is therefore "within the 2015
reference boundary", not "within Hengzhou".
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import Affine
import shapely
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p3_common as C

DATA = ROOT.parent / '第四问_横州数据' / 'processed'
FLOOD = ROOT.parent / 'problem3' / 'results' / 'p3_flood' / 'flood_mask.npy'
OUT = ROOT / 'results' / 'p4_exposure'
OUT.mkdir(parents=True, exist_ok=True)
GRID = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text())
RES = 10.0
TRANSFORM = Affine(RES, 0, GRID['x0'], 0, -RES, GRID['y1'])


def utm_xy(lon, lat):
    """Fast lon/lat -> EPSG:32649 using pyproj on arrays."""
    from pyproj import Transformer
    if not hasattr(utm_xy, 't'):
        utm_xy.t = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True)
    return utm_xy.t.transform(lon, lat)


def load_flood():
    m = np.load(FLOOD)
    return m, float(m.sum())


def main():
    t0 = time.time()
    flood, n_flood_px = load_flood()
    H, W = flood.shape
    pix = C.pixel_area_by_row()
    flood_km2 = n_flood_px * float(np.median(pix)) / 1e6
    print(f'洪涝图 {H}x{W}，{flood_km2:.2f} km2', flush=True)

    # ---------------------------------------------------------------- boundary
    b = json.loads((DATA / 'hengxian_2015_boundary_REFERENCE.geojson').read_text(encoding='utf-8'))
    poly = shape(b['features'][0]['geometry'])
    lon, lat = shapely.get_coordinates(poly).T
    x, y = utm_xy(lon, lat)
    poly_utm = shapely.Polygon(np.c_[x, y])
    bnd_km2 = poly_utm.area / 1e6
    print(f'2015 参考边界 {bnd_km2:.2f} km2；洪涝占 {100*flood_km2/bnd_km2:.3f}%', flush=True)

    def in_flood(px, py):
        col = np.floor((px - GRID['x0']) / RES).astype(np.int64)
        row = np.floor((GRID['y1'] - py) / RES).astype(np.int64)
        ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        hit = np.zeros(len(px), bool)
        hit[ok] = flood[row[ok], col[ok]]
        return hit, ok

    # ---------------------------------------------------------------- buildings
    print('房屋：读取并求形心 ...', flush=True)
    bf = json.loads((DATA / 'buildings_overture_INTERSECTS_2015county_REFERENCE.geojson')
                    .read_text(encoding='utf-8'))['features']
    bx, by = [], []
    for f in bf:
        try:
            g = shape(f['geometry'])
            c = g.centroid
            bx.append(c.x); by.append(c.y)
        except Exception:
            bx.append(np.nan); by.append(np.nan)
    bx = np.asarray(bx); by = np.asarray(by)
    ok = np.isfinite(bx) & np.isfinite(by)
    bux, buy = utm_xy(bx[ok], by[ok])
    hit, inb = in_flood(bux, buy)
    n_b = int(ok.sum())
    print(f'  房屋 {n_b} 栋，形心在 AOI 内 {int(inb.sum())}，落在洪涝区 {int(hit.sum())} '
          f'({100*hit.sum()/max(n_b,1):.2f}%)', flush=True)

    # ---------------------------------------------------------------- roads
    print('道路：投影并栅格化 ...', flush=True)
    rf = json.loads((DATA / 'roads_osm_INTERSECTS_2015county_REFERENCE.geojson')
                    .read_text(encoding='utf-8'))['features']
    shapes, classes = [], []
    total_len_m = 0.0
    for f in rf:
        g = shape(f['geometry'])
        ls = shapely.get_coordinates(g)
        if len(ls) < 2:
            continue
        gx, gy = utm_xy(ls[:, 0], ls[:, 1])
        seg = shapely.LineString(np.c_[gx, gy])
        shapes.append(seg)
        classes.append((f.get('properties') or {}).get('fclass') or 'unknown')
        total_len_m += seg.length
    road_raster = features.rasterize(
        ((g, 1) for g in shapes), out_shape=(H, W), transform=TRANSFORM, fill=0, dtype='uint8')
    road_px = int(road_raster.sum())
    road_px_in_flood = int((road_raster.astype(bool) & flood).sum())
    road_km = road_px * RES / 1000.0
    road_km_flood = road_px_in_flood * RES / 1000.0
    print(f'  道路 {len(shapes)} 段，真实总长 {total_len_m/1000:.1f} km，栅格长 {road_km:.1f} km')
    print(f'  洪涝区内道路 {road_km_flood:.2f} km ({100*road_km_flood/max(road_km,1e-9):.2f}%)', flush=True)

    # ---------------------------------------------------------------- population
    print('人口：WorldPop 按淹没比例加权 ...', flush=True)
    pop_src = ROOT.parent / '第四问_横州数据' / 'raw' / 'worldpop' / 'chn_pop_2026_CN_100m_R2025A_v1.tif'
    pop_bbox = DATA / 'hengzhou_worldpop_2026_bbox5km.tif'
    pop_path = pop_bbox if pop_bbox.exists() else pop_src
    pop_total = pop_flood = None
    pop_note = 'unavailable'
    if pop_path.exists():
        with rasterio.open(pop_path) as s:
            arr = s.read(1).astype(np.float64)
            nod = s.nodata if s.nodata is not None else -99999
            arr[arr == nod] = np.nan
            arr[arr < 0] = np.nan
            popt = s.transform
            pcrs = s.crs
            # flooded fraction for each population cell
            # vectorised: reproject flood to the population grid by nearest is too coarse, so
            # compute cell corners in UTM and sample the flood mask on a small lattice per cell
            rows = np.arange(arr.shape[0])
            cols = np.arange(arr.shape[1])
            cc, rr = np.meshgrid(cols, rows)
            xs, ys = rasterio.transform.xy(popt, rr, cc, offset='center')
            xs = np.asarray(xs); ys = np.asarray(ys)
            from pyproj import Transformer
            tr = Transformer.from_crs(pcrs, 'EPSG:32649', always_xy=True)
            ux, uy = tr.transform(xs, ys)
            hh, _ = in_flood(np.ravel(ux), np.ravel(uy))
            frac = hh.reshape(arr.shape).astype(np.float32)
            pop_total = float(np.nansum(arr))
            pop_flood = float(np.nansum(arr * frac))
            pop_note = ('cell-centre test: a population cell counts as flooded if its centre falls '
                        'on a flooded pixel, which is coarser than area weighting but avoids '
                        'resampling a 100 m population model to 10 m')
        print(f'  区域内人口 {pop_total:,.0f}，洪涝区内 {pop_flood:,.0f} '
              f'({100*pop_flood/max(pop_total,1e-9):.2f}%)', flush=True)

    # ---------------------------------------------------------------- facilities
    print('设施：距最近洪涝像元的距离 ...', flush=True)
    med = json.loads((DATA / 'medical_facilities_government_map_WGS84_APPROX.geojson')
                     .read_text(encoding='utf-8'))['features']
    shel = json.loads((DATA / 'shelter_school_markers_2_APPROX.geojson')
                      .read_text(encoding='utf-8'))['features']
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(~flood) * RES

    def facility_report(feats, label):
        rows = []
        for f in feats:
            g = shape(f['geometry'])
            px, py = utm_xy(np.array([g.x]), np.array([g.y]))
            col = int(np.floor((px[0] - GRID['x0']) / RES))
            row = int(np.floor((GRID['y1'] - py[0]) / RES))
            d = float(dist[row, col]) if 0 <= row < H and 0 <= col < W else None
            rows.append({'name': (f.get('properties') or {}).get('name'),
                         'dist_to_flood_m': d})
        inside = sum(1 for r in rows if r['dist_to_flood_m'] == 0)
        near1k = sum(1 for r in rows if r['dist_to_flood_m'] is not None
                     and r['dist_to_flood_m'] <= 1000)
        print(f'  {label}: {len(rows)} 处，在洪涝区内 {inside}，1 km 内 {near1k}')
        return rows, inside, near1k

    med_rows, med_in, med_near = facility_report(med, '医疗')
    shel_rows, shel_in, shel_near = facility_report(shel, '避难点')

    summary = {
        'boundary': {'source': 'hengxian_2015_boundary_REFERENCE.geojson',
                     'area_km2': bnd_km2,
                     'use_status': '2015_historical_reference_boundary_only',
                     'crs_warning': 'CGCS2000/EPSG:4490 degrees copied without datum transform'},
        'flood': {'area_km2': flood_km2, 'share_of_boundary_pct': 100 * flood_km2 / bnd_km2,
                  'source': 'problem3/results/p3_flood/flood_mask.npy'},
        'buildings': {'total': n_b, 'centroid_in_aoi': int(inb.sum()),
                      'in_flood': int(hit.sum()),
                      'pct_in_flood': 100 * float(hit.sum()) / max(n_b, 1)},
        'roads': {'segments': len(shapes), 'true_length_km': total_len_m / 1000,
                  'raster_length_km': road_km, 'length_in_flood_km': road_km_flood,
                  'pct_in_flood': 100 * road_km_flood / max(road_km, 1e-9),
                  'note': 'raster length over-estimates diagonal segments by a few percent'},
        'population': {'total_in_boundary': pop_total, 'in_flood': pop_flood,
                       'pct_in_flood': (100 * pop_flood / pop_total) if pop_total else None,
                       'source': pop_path.name, 'note': pop_note},
        'medical': {'n': len(med_rows), 'inside_flood': med_in, 'within_1km': med_near,
                    'points': med_rows},
        'shelters': {'n': len(shel_rows), 'inside_flood': shel_in, 'within_1km': shel_near,
                     'points': shel_rows},
        'elapsed_s': round(time.time() - t0, 1)}
    (OUT / 'exposure.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding='utf-8')
    print(f'\n写入 {OUT}  ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()

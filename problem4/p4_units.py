"""Problem 4: build the assessment units and their indicators.

Units are 1 km cells clipped to the county. The notes ask for weighted Voronoi around the 17
township seats, with weights tuned so each cell's area approaches the official township area.
That step cannot be done: the township seats and their official areas are not in the data pack.
What the pack does contain is the 2015 county reference polygon, so the unit is the 1 km cell,
declared as an approximation and not as an administrative boundary.

Indicators follow the notes' three layers:

    H  hazard      new inundated area, its share of the unit, and the size-aware intensity
                   composite I = R*ln(1 + A/A0) from Problem 2
    E  exposure    population, buildings, road length and cropland inside the unit, plus counts
                   of those lying inside the flood
    V  vulnerability  mean HAND of the flooded part, distance to the nearest medical facility,
                   distance to the county edge, and island population from the road graph

Everything is aggregated on the 10 m grid by block index, so no layer is ever resampled: each
raster contributes its own pixels to the block that contains them.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape, Point
from pyproj import Transformer
import tifffile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p3_common as C

DATA = ROOT.parent / '第四问_横州数据' / 'processed'
P3 = ROOT.parent / 'problem3' / 'results'
import p4_cfg
OUT = p4_cfg.base('p4_units')
OUT.mkdir(parents=True, exist_ok=True)
GRID = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text())
RES = 10.0
A0 = 5.0                    # reference area for the intensity composite, as in Problem 2
H, W = 7399, 8676
BC = 100                    # block size in pixels (1 km at 10 m)
NBR, NBC = int(np.ceil(H / BC)), int(np.ceil(W / BC))


def block_ids():
    r = np.arange(H)[:, None] // BC
    c = np.arange(W)[None, :] // BC
    return (r * NBC + c), r + 0, c + 0


def main():
    t0 = time.time()
    pix = C.pixel_area_by_row()
    flood = p4_cfg.flood_mask()
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    bid, _, _ = block_ids()
    nb = NBR * NBC
    flat = bid.ravel()

    def bsum(a):
        return np.bincount(flat, weights=np.asarray(a, np.float64).ravel(), minlength=nb)

    print('汇总栅格层到 1 km 块 ...', flush=True)
    px_block = bsum(np.ones((H, W), np.float32)) * RES * RES / 1e6      # km2 of block inside AOI
    county_block = bsum(county) * RES * RES / 1e6
    flood_block = bsum(flood) * RES * RES / 1e6
    flood_county_block = bsum(flood & county) * RES * RES / 1e6

    hand = C.read_static('hand').astype(np.float32)
    flood_hand = np.where(flood & county, hand, 0.0)
    hand_block = bsum(flood_hand)
    # HAND is in metres per pixel, so the mean over the flooded part needs the pixel COUNT,
    # not the flooded area in km2; dividing by km2 inflates the value by 10,000
    floodpx_block = bsum(flood & county)
    wc = C.read_static('wc').astype(np.int16)
    crop_block = bsum((wc == 40) & county) * RES * RES / 1e6
    crop_flood_block = bsum((wc == 40) & county & flood) * RES * RES / 1e6
    wet_block = bsum((wc == 90) & county) * RES * RES / 1e6

    print('房屋形心 ...', flush=True)
    bf = json.loads((DATA / 'buildings_overture_INTERSECTS_2015county_REFERENCE.geojson')
                    .read_text(encoding='utf-8'))['features']
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True)
    lons, lats = [], []
    for f in bf:
        try:
            c = shape(f['geometry']).centroid
            lons.append(c.x); lats.append(c.y)
        except Exception:
            lons.append(np.nan); lats.append(np.nan)
    bx, by = tr.transform(np.asarray(lons), np.asarray(lats))
    ok = np.isfinite(bx) & np.isfinite(by)
    bx, by = bx[ok], by[ok]
    col = np.floor((bx - GRID['x0']) / RES).astype(np.int64)
    row = np.floor((GRID['y1'] - by) / RES).astype(np.int64)
    inb = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    bld_block = np.bincount((row[inb] * W + col[inb]) // 1 * 0 + (row[inb] // BC) * NBC + (col[inb] // BC),
                            minlength=nb).astype(np.float64)
    bld_in_flood = np.bincount(
        ((row[inb] // BC) * NBC + (col[inb] // BC))[flood[row[inb], col[inb]]], minlength=nb
    ).astype(np.float64)
    print(f'  房屋 {int(ok.sum())} 栋，界内洪涝 {int(bld_in_flood.sum())} 栋', flush=True)

    print('道路 ...', flush=True)
    from rasterio import features as rfeatures
    from rasterio.transform import Affine
    rf = json.loads((DATA / 'roads_osm_INTERSECTS_2015county_REFERENCE.geojson')
                    .read_text(encoding='utf-8'))['features']
    shapes = []
    for f in rf:
        g = shape(f['geometry'])
        ls = shapely.get_coordinates(g)
        if len(ls) < 2:
            continue
        gx, gy = tr.transform(ls[:, 0], ls[:, 1])
        shapes.append(shapely.LineString(np.c_[gx, gy]))
    road = rfeatures.rasterize(((g, 1) for g in shapes), out_shape=(H, W),
                               transform=Affine(RES, 0, GRID['x0'], 0, -RES, GRID['y1']),
                               fill=0, dtype='uint8').astype(bool)
    road_block = bsum(road) * RES / 1000.0
    road_flood_block = bsum(road & flood & county) * RES / 1000.0
    print(f'  道路 {len(shapes)} 段，栅格长 {road_block.sum():.1f} km', flush=True)

    print('人口 ...', flush=True)
    pop_src = DATA / 'hengzhou_worldpop_2026_bbox5km.tif'
    pop_block = np.zeros(nb)
    pop_total = pop_flood = 0.0
    # Use the GeoTIFF's own affine. It is 3 arc-second (0.0008333 deg, ~92 m) with origin
    # 108.7433/23.1875; an earlier version invented a linspace over the bbox instead, which put the
    # west edge about 390 m off and the south edge about 320 m off -- enough to move ~43% of the
    # population weight into a different 1 km cell.
    import rasterio
    with rasterio.open(pop_src) as s:
        aff = s.transform                      # 'tr' is already the pyproj Transformer
        arr = s.read(1).astype(np.float64)
    arr[arr == -99999] = np.nan
    arr[arr < 0] = np.nan
    pr, pc = arr.shape
    ri, ci = np.mgrid[0:pr, 0:pc]
    LO = aff.c + (ci + 0.5) * aff.a        # cell centre, per the file's own affine
    LA = aff.f + (ri + 0.5) * aff.e
    UX, UY = tr.transform(LO, LA)
    pcol = np.floor((UX - GRID['x0']) / RES).astype(np.int64)
    prow = np.floor((GRID['y1'] - UY) / RES).astype(np.int64)
    pin = (pcol >= 0) & (pcol < W) & (prow >= 0) & (prow < H) & np.isfinite(arr)
    pid = (prow[pin] // BC) * NBC + (pcol[pin] // BC)
    w = arr[pin]
    pop_block = np.bincount(pid, weights=w, minlength=nb)
    fl = flood[prow[pin], pcol[pin]]
    pop_total = float(w.sum())
    pop_flood = float(w[fl].sum())
    print(f'  人口合计 {pop_total:,.0f}，洪涝区内 {pop_flood:,.0f} '
          f'({100*pop_flood/max(pop_total,1e-9):.2f}%)', flush=True)

    # ---------------------------------------------------------------- facilities
    med = json.loads((DATA / 'medical_facilities_government_map_WGS84_APPROX.geojson')
                     .read_text(encoding='utf-8'))['features']
    mxy = []
    for f in med:
        g = shape(f['geometry'])
        mx, my = tr.transform(np.array([g.x]), np.array([g.y]))
        mxy.append((mx[0], my[0]))
    mxy = np.array(mxy)

    # ---------------------------------------------------------------- boundary distance
    b = json.loads((DATA / 'hengxian_2015_boundary_REFERENCE.geojson').read_text(encoding='utf-8'))
    ring = np.asarray(b['features'][0]['geometry']['coordinates'][0])
    rx, ry = tr.transform(ring[:, 0], ring[:, 1])
    poly = shapely.Polygon(np.c_[rx, ry])

    # ---------------------------------------------------------------- assemble units
    br = np.repeat(np.arange(NBR), NBC)[:nb]
    bc_ = np.tile(np.arange(NBC), NBR)[:nb]
    keep = county_block > 0.5          # units at least half inside the county
    idx = np.flatnonzero(keep)
    cx = GRID['x0'] + (bc_ * BC + BC / 2) * RES
    cy = GRID['y1'] - (br * BC + BC / 2) * RES

    d_med = shapely.distance(shapely.points(cx[idx], cy[idx]), shapely.MultiPoint(mxy))
    d_edge = shapely.distance(shapely.points(cx[idx], cy[idx]), poly.boundary)

    with np.errstate(invalid='ignore', divide='ignore'):
        share = np.where(county_block[idx] > 0, flood_county_block[idx] / county_block[idx], 0.0)
    intensity = share * np.log1p(flood_county_block[idx] / A0)

    df = pd.DataFrame({
        'unit_id': [f'u{r:02d}{c:03d}' for r, c in zip(br[idx], bc_[idx])],
        'row': br[idx], 'col': bc_[idx], 'cx': cx[idx], 'cy': cy[idx],
        'unit_km2': county_block[idx],
        'flood_km2': flood_county_block[idx],
        'flood_share': share,
        'intensity': intensity,
        'hand_mean_flood': np.where(floodpx_block[idx] > 0,
                                    hand_block[idx] / np.maximum(floodpx_block[idx], 1.0), np.nan),
        'cropland_km2': crop_block[idx],
        'cropland_in_flood_km2': crop_flood_block[idx],
        'wetland_km2': wet_block[idx],
        'pop': pop_block[idx],
        'buildings': bld_block[idx],
        'buildings_in_flood': bld_in_flood[idx],
        'road_km': road_block[idx],
        'road_km_in_flood': road_flood_block[idx],
        'dist_medical_km': d_med / 1000.0,
        'dist_edge_km': d_edge / 1000.0,
    })
    df['pop_in_flood_proxy'] = df['pop'] * df['flood_share']
    df['bld_share_in_flood'] = df['buildings_in_flood'] / df['buildings'].replace(0, np.nan)
    df.to_csv(OUT / 'units.csv', index=False, encoding='utf-8')
    print(f'\n单元 {len(df)} 个（{keep.sum()} 个 ≥50% 在县内）')
    print(f'  有淹没的单元 {int((df.flood_km2 > 0).sum())}')
    print(f'  淹没面积合计 {df.flood_km2.sum():.2f} km2')
    print(f"  暴露人口 {df['pop'].sum():,.0f}，洪涝区人口代理 {df.pop_in_flood_proxy.sum():,.0f}")
    print(f'  建筑 {df.buildings.sum():,.0f}，洪涝内 {df.buildings_in_flood.sum():,.0f}')
    print(f'  道路 {df.road_km.sum():.1f} km，洪涝内 {df.road_km_in_flood.sum():.2f} km')
    print(f'用时 {time.time()-t0:.0f}s')

    summary = {'n_units': int(len(df)), 'n_units_with_flood': int((df.flood_km2 > 0).sum()),
               'flood_km2': float(df.flood_km2.sum()),
               'pop_total': float(df['pop'].sum()),
               'pop_in_flood_proxy': float(df['pop_in_flood_proxy'].sum()),
               'buildings_total': float(df.buildings.sum()),
               'buildings_in_flood': float(df.buildings_in_flood.sum()),
               'road_km_total': float(df.road_km.sum()),
               'road_km_in_flood': float(df.road_km_in_flood.sum()),
               'intensity_max': float(df.intensity.max()),
               'caveat': ('1 km cells, not the notes weighted Voronoi: township seats and official '
                          'areas are absent from the data pack'),
               'elapsed_s': round(time.time() - t0, 1)}
    (OUT / 'units_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                            encoding='utf-8')
    print(f'写入 {OUT}')


if __name__ == '__main__':
    main()

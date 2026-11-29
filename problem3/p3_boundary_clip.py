"""Restate Problem 3 inside the county boundary.

Why this exists. The Hengzhou AOI is a 6,419 km2 rectangle drawn around the county, while the
2015 reference boundary encloses 3,454.6 km2 -- the rectangle is nearly twice the county, with
about 46% of its area falling in neighbouring territory. The Problem 3 pipeline never clipped to
the county, so the headline 57.4 km2 is a rectangle-wide figure. Clipping shows that 44.65 km2 of
it (77.8%) lies outside Hengzhou and that every large connected body is outside: the biggest,
22.14 km2, sits 16.7 km beyond the boundary. In-county there is 12.74 km2, fragmented into 2,706
pieces, with the largest single body only 0.58 km2.

That is not a small correction. It changes the headline number, the shape discussion, and the
exposure arithmetic in Problem 4, which previously produced the suspiciously low counts of 49
buildings and 0.78 km of road in the flood.

The boundary is the only one available: the 2015 Hengxian reference polygon. It is not the
current Hengzhou boundary (administrative code 450181), and its GeoJSON holds CGCS2000/EPSG:4490
degrees copied without a datum transformation, so a sub-100 m offset is possible. Its area does
agree with the contested county area to 0.05% (3,454.60 vs 3,452.81 km2), which is why it is used
and why the disagreement is stated rather than hidden.
"""
from pathlib import Path
import json
import sys

import numpy as np
import shapely
from shapely.geometry import shape, Point
from pyproj import Transformer
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem1'))
import p3_common as C

DATA = ROOT.parent / '第四问_横州数据' / 'processed'
FLOOD = ROOT / 'results' / 'p3_flood' / 'flood_mask.npy'
OUT = ROOT / 'results' / 'p3_boundary'
OUT.mkdir(parents=True, exist_ok=True)
GRID = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text())
TRANSFORM = Affine(10, 0, GRID['x0'], 0, -10, GRID['y1'])
NAMES = {10: '树', 20: '灌木', 30: '草', 40: '农田', 50: '建成区', 60: '裸地',
         70: '雪', 80: '水体', 90: '湿地'}
DECLARED_KM2 = 3452.81          # county area as stated in the problem notes


def boundary_polygon():
    b = json.loads((DATA / 'hengxian_2015_boundary_REFERENCE.geojson').read_text(encoding='utf-8'))
    ring = np.asarray(b['features'][0]['geometry']['coordinates'][0])
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True)
    x, y = tr.transform(ring[:, 0], ring[:, 1])
    return shapely.Polygon(np.c_[x, y])


def main():
    poly = boundary_polygon()
    flood = np.load(FLOOD)
    H, W = flood.shape
    pix = C.pixel_area_by_row()
    px = float(np.median(pix))

    county = features.rasterize([(poly, 1)], out_shape=(H, W), transform=TRANSFORM,
                                fill=0, dtype='uint8').astype(bool)
    np.save(OUT / 'county_mask.npy', county)
    inb = flood & county

    km2 = lambda n: n * px / 1e6
    a_flood, a_in = km2(flood.sum()), km2(inb.sum())
    a_county = km2(county.sum())
    print(f'县界栅格 {a_county:.2f} km2（题意 {DECLARED_KM2}，差 {100*(a_county-DECLARED_KM2)/DECLARED_KM2:+.2f}%）')
    print(f'洪涝全 AOI {a_flood:.2f} km2 -> 界内 {a_in:.2f} km2 ({100*a_in/a_flood:.1f}%)，'
          f'界外 {a_flood-a_in:.2f} km2')

    # ---------------------------------------------------------------- connected bodies
    lab_all, n_all = ndimage.label(flood)
    sizes_all = ndimage.sum(flood, lab_all, range(1, n_all + 1)) * px / 1e6
    order = np.argsort(-sizes_all)
    to_lonlat = Transformer.from_crs('EPSG:32649', 'EPSG:4326', always_xy=True)
    bodies = []
    for k in order[:8]:
        comp = lab_all == (k + 1)
        rr, cc = ndimage.center_of_mass(comp)
        X, Y = GRID['x0'] + cc * 10, GRID['y1'] - rr * 10
        lon, lat = to_lonlat.transform(X, Y)
        inside_pct = 100 * float((comp & county).sum()) / max(float(comp.sum()), 1)
        bodies.append({'rank': int(len(bodies) + 1), 'area_km2': float(sizes_all[k]),
                       'lon': float(lon), 'lat': float(lat),
                       'dist_to_boundary_km': float(poly.distance(Point(X, Y)) / 1000),
                       'inside_boundary_pct': inside_pct})
        print(f'  块{len(bodies)}: {sizes_all[k]:6.2f} km2  界内 {inside_pct:5.1f}%  '
              f'距界 {poly.distance(Point(X, Y))/1000:5.1f} km')

    lab_in, n_in = ndimage.label(inb)
    sizes_in = ndimage.sum(inb, lab_in, range(1, n_in + 1)) * px / 1e6 if n_in else np.array([0])
    print(f'  界内连通块 {n_in} 个，最大 {sizes_in.max():.2f} km2，中位 {np.median(sizes_in):.4f} km2')

    # ---------------------------------------------------------------- terrain and land cover
    hand = C.read_static('hand')
    wc = C.read_static('wc').astype(int)
    h_in = hand[inb]
    hand_bins = {'<2m': float((h_in < 2).mean() * 100), '2-5m': float(((h_in >= 2) & (h_in < 5)).mean() * 100),
                 '5-10m': float(((h_in >= 5) & (h_in < 10)).mean() * 100),
                 '>=10m': float((h_in >= 10).mean() * 100)}
    u, c = np.unique(wc[inb], return_counts=True)
    lc = {NAMES.get(int(v), str(v)): round(100 * n / max(int(inb.sum()), 1), 1)
          for v, n in sorted(zip(u, c), key=lambda z: -z[1])}
    print(f'  界内 HAND<2m {hand_bins["<2m"]:.1f}%；地类 {list(lc.items())[:3]}')

    # ---------------------------------------------------------------- distance to permanent water
    occ = C.read_static('occ')
    seed = occ > 30
    dist = ndimage.distance_transform_edt(~seed) * 10.0
    d_in = dist[inb]
    print(f'  界内距常年水体中位 {np.median(d_in):.0f} m，p90 {np.percentile(d_in,90):.0f} m')

    # ---------------------------------------------------------------- upstream comparison
    comparison = {}
    gfm_dir = ROOT.parent / 'hengzhou1' / 'catalog_search_2026' / 'gfm_daily'
    for d in ('2026-07-04', '2026-07-16', '2026-07-28'):
        p = gfm_dir / f'gfm_flood_{d}.tif'
        if not p.exists():
            continue
        import tifffile as tif
        a = tif.imread(p)
        g = a == 1                                  # GFM is on the 20 m grid, ours on 10 m
        c20 = county[::2, ::2][:g.shape[0], :g.shape[1]]
        f20 = inb[::2, ::2][:g.shape[0], :g.shape[1]]
        pm = 400.0 / 1e6                            # 20 m pixel area in km2
        g_aoi = float(g.sum()) * pm
        g_in = float((g & c20).sum()) * pm
        ov = float((g & f20).sum()) * pm
        ours20 = float(f20.sum()) * pm
        comparison[d] = {'gfm_all_aoi_km2': round(g_aoi, 2),
                         'gfm_inside_county_km2': round(g_in, 2),
                         'overlap_km2': round(ov, 2),
                         'ours_on_20m_grid_km2': round(ours20, 2),
                         'ours_confirmed_pct': round(100 * ov / max(ours20, 1e-9), 2)}
        print(f"  GFM {d}: AOI {g_aoi:.2f} km2 -> 界内 {g_in:.2f} km2；"
              f"与我们界内重叠 {ov:.2f} km2（我们 {ours20:.2f}，被确认 {100*ov/max(ours20,1e-9):.1f}%）")

    summary = {
        'boundary': {
            'source': 'hengxian_2015_boundary_REFERENCE.geojson',
            'rasterised_km2': round(a_county, 2), 'declared_km2': DECLARED_KM2,
            'difference_pct': round(100 * (a_county - DECLARED_KM2) / DECLARED_KM2, 2),
            'caveat': '2015 historical reference only; current Hengzhou (450181) not obtained; '
                      'CGCS2000 degrees copied without datum transform, sub-100 m offset possible'},
        'flood_all_aoi_km2': round(a_flood, 2),
        'flood_inside_km2': round(a_in, 2),
        'flood_outside_km2': round(a_flood - a_in, 2),
        'inside_share_pct': round(100 * a_in / a_flood, 2),
        'inside_share_of_county_pct': round(100 * a_in / a_county, 3),
        'largest_bodies_all_aoi': bodies,
        'inside_components': int(n_in),
        'inside_largest_km2': round(float(sizes_in.max()), 2),
        'inside_median_km2': round(float(np.median(sizes_in)), 4) if n_in else 0.0,
        'hand_bins_pct': hand_bins,
        'landcover_pct': lc,
        'dist_to_water_median_m': round(float(np.median(d_in)), 0),
        'gfm_comparison': comparison,
        'headline': (f'横县界内新增淹没 {a_in:.2f} km2（占全县 {100*a_in/a_county:.3f}%），'
                     f'AOI 矩形口径的 {a_flood:.2f} km2 中 {a_flood-a_in:.2f} km2 在县外；'
                     f'界内最大连通块仅 {float(sizes_in.max()):.2f} km2')
    }
    (OUT / 'county_stats.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

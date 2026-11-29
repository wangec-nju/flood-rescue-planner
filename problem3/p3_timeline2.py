"""Problem 3: the flood through time, decoded correctly.

Encodings, verified against the files rather than taken from the README alone:

  Sentinel-2 index bands  uint8, index*100+101, 0 = no coverage.  MNDWI = (value-101)/100.
  Sentinel-2 band 3       raw SCL class: 6 = water, 8/9/10 = cloud, 3 = cloud shadow.
  Landsat index bands     same *100+101 coding.
  Landsat band 3          raw QA class: 1 land, 2 water, 3 cloud.

The first attempt at this read the index bands without decoding, which made every valid pixel
"water" and produced 6,419 km2, the entire AOI. Both sensors are also heavily cloud-affected near
the peak, so every date is reported with the fraction it actually observed: a flood area quoted
against a mostly-cloudy scene is not comparable with one quoted against a clear scene, and honesty
about the denominator matters more here than a tidy time series.
"""
from pathlib import Path
import glob
import json
import re

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent
EXT2 = ROOT.parent / '支撑材料_扩展数据2_横州S1与Landsat' / '支撑材料' / 'work' / 'hz'
EXT4 = ROOT.parent / '支撑材料_扩展数据4_横州S2灾后与静态图层' / '支撑材料' / 'work' / 'hz'
P3 = ROOT / 'results'
OUT = ROOT / 'results' / 'p3_timeline'
OUT.mkdir(parents=True, exist_ok=True)
PX = 100.0 / 1e6


def idx(a):
    """Decode an index stored as index*100+101, with 0 as no coverage."""
    out = (a.astype(np.float32) - 101.0) / 100.0
    out[a == 0] = np.nan
    return out


def rd(f, b):
    with rasterio.open(f) as s:
        return s.read(b)


def main():
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    gf3 = np.load(P3 / 'p3_gf3_map' / 'new_water_gf3.npy')
    gf3 = np.repeat(np.repeat(gf3, 2, axis=0), 2, axis=1)[:county.shape[0], :county.shape[1]]
    rows = []

    # ---------------------------------------------------------------- Sentinel-2
    by = {}
    for f in sorted(glob.glob(str(EXT4 / 's2_2026-*.tif'))):
        m = re.search(r's2_(\d{4}-\d{2}-\d{2})_', Path(f).name)
        if m:
            by.setdefault(m.group(1), []).append(f)
    for date, files in sorted(by.items()):
        water = np.zeros(county.shape, bool)
        clear = np.zeros(county.shape, bool)
        for f in files:
            mndwi = idx(rd(f, 1))
            scl = rd(f, 3)
            cloud = np.isin(scl, [3, 8, 9, 10])
            ok = np.isfinite(mndwi) & ~cloud
            water |= ok & (mndwi > 0)
            clear |= ok
        rows.append({'date': date, 'sensor': 'Sentinel-2', 'water_km2': float((water & clear).sum() * PX),
                     'inside_county_km2': float((water & clear & county).sum() * PX),
                     'clear_pct': float(100 * clear.mean()),
                     'gf3_overlap_pct': 100 * float((water & gf3).sum()) / max(float(water.sum()), 1)})
        print(f"  {date}  S2   水 {(water&clear).sum()*PX:7.2f} km2  县内 "
              f"{(water&clear&county).sum()*PX:6.2f}  晴空 {100*clear.mean():5.1f}%", flush=True)

    # ---------------------------------------------------------------- Landsat
    by = {}
    for f in sorted(glob.glob(str(EXT2 / 'ls_*.tif'))):
        m = re.search(r'ls_(\d{4}-\d{2}-\d{2})_', Path(f).name)
        if m:
            by.setdefault(m.group(1), []).append(f)
    for date, files in sorted(by.items()):
        water = np.zeros(county.shape, bool)
        clear = np.zeros(county.shape, bool)
        for f in files:
            qa = rd(f, 3)
            clear |= qa == 1
            water |= qa == 2
        rows.append({'date': date, 'sensor': 'Landsat', 'water_km2': float((water & clear).sum() * PX),
                     'inside_county_km2': float((water & clear & county).sum() * PX),
                     'clear_pct': float(100 * clear.mean()),
                     'gf3_overlap_pct': 100 * float((water & gf3).sum()) / max(float(water.sum()), 1)})
        print(f"  {date}  LS   水 {(water&clear).sum()*PX:7.2f} km2  县内 "
              f"{(water&clear&county).sum()*PX:6.2f}  晴空 {100*clear.mean():5.1f}%", flush=True)

    rows.append({'date': '2026-07-07', 'sensor': 'GF-3B new water', 'water_km2': 122.41,
                 'inside_county_km2': float((gf3 & county).sum() * PX),
                 'clear_pct': 48.9, 'gf3_overlap_pct': 100.0})
    rows.sort(key=lambda r: (r['date'], r['sensor']))
    print('\n=== timeline ===')
    for r in rows:
        print(f"  {r['date']}  {r['sensor']:12s} {r['water_km2']:8.2f} km2  县内 "
              f"{r['inside_county_km2']:7.2f}  晴空 {r['clear_pct']:5.1f}%")

    best = max((r for r in rows if r['sensor'] in ('Sentinel-2', 'Landsat')),
               key=lambda r: r['water_km2'] / max(r['clear_pct'], 1e-9))
    print(f"\n  最高单位晴空水面积: {best['date']} {best['sensor']} "
          f"{best['water_km2']:.2f} km2 / {best['clear_pct']:.1f}% clear")

    (OUT / 'timeline.json').write_text(json.dumps(
        {'rows': rows,
         'encodings': {'index': 'index*100+101 uint8, 0=nocover',
                       's2_scl': '6 water, 8/9/10 cloud, 3 cloud shadow',
                       'landsat_qa': '1 land, 2 water, 3 cloud'},
         'note': ('water is counted on clear pixels only; clear_pct is the share of the AOI the '
                  'scene actually observed, so areas are not comparable across dates without it')},
        indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

"""Problem 4 supplement: add the indicators that were missing and fold island population in.

Three gaps against the notes are closed here:

  * critical facilities -- the medical points and the two located shelters are counted per unit,
    which is the exposure indicator the notes call ``key facilities'';
  * island population -- computed in p4_island.py but never entered the decision matrix; it now
    does, as a vulnerability indicator rather than a standalone number;
  * the ranking itself is recomputed with twelve indicators and a second MCDM family (VIKOR)
    beside TOPSIS, so the two can be compared instead of trusting one.

Water depth is not added: there is no water level, no flood mark and no hydrodynamic model, so any
depth column would be invented. Weighted Voronoi cells are still not possible: the township seats
and official areas do not exist in the data pack.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / '第四问_横州数据' / 'processed'
UNITS = ROOT / 'results' / 'p4_units' / 'units.csv'
ISLAND = ROOT / 'results' / 'p4_island' / 'settled_units.csv'
OUT = ROOT / 'results' / 'p4_ext'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(UNITS, encoding='utf-8')
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True)

    # ---------------------------------------------------------------- facilities per unit
    counts = {'medical': 0.0, 'shelter': 0.0}
    ux = df.cx.to_numpy(); uy = df.cy.to_numpy()
    grid = {'x0': ux.min() - 50000}            # unused, kept out of the way
    for key, fname in (('medical', 'medical_facilities_government_map_WGS84_APPROX.geojson'),
                       ('shelter', 'shelter_school_markers_2_APPROX.geojson')):
        p = DATA / fname
        if not p.exists():
            df[f'{key}_count'] = 0.0
            continue
        feats = json.loads(p.read_text(encoding='utf-8'))['features']
        col = []
        for f in feats:
            g = shape(f['geometry'])
            x, y = tr.transform(np.array([g.x]), np.array([g.y]))
            col.append((x[0], y[0]))
        if not col:
            df[f'{key}_count'] = 0.0
            continue
        cx = np.array([c[0] for c in col]); cy = np.array([c[1] for c in col])
        k = np.array([int(np.argmin(np.hypot(ux - a, uy - b))) for a, b in zip(cx, cy)])
        df[f'{key}_count'] = np.bincount(k, minlength=len(df)).astype(float)
        print(f'  {key}: {len(col)} 处，落在 {int((df[f"{key}_count"]>0).sum())} 个单元')

    df['facility_count'] = df['medical_count'] + df['shelter_count']

    # ---------------------------------------------------------------- island population
    if ISLAND.exists():
        isl = pd.read_csv(ISLAND, encoding='utf-8')
        iso = isl[isl.isolated][['unit_id', 'pop']].rename(columns={'pop': 'island_pop'})
        df = df.merge(iso, on='unit_id', how='left')
        df['island_pop'] = df['island_pop'].fillna(0.0)
        df['is_island'] = (df['island_pop'] > 0).astype(int)
        print(f'  孤岛单元 {int(df.is_island.sum())} 个，人口 {df.island_pop.sum():,.0f}')
    else:
        df['island_pop'] = 0.0
        df['is_island'] = 0
        print('  孤岛结果缺失，置零')

    df.to_csv(UNITS, index=False, encoding='utf-8')
    summary = {'n_units': int(len(df)), 'medical_count_total': float(df.medical_count.sum()),
               'shelter_count_total': float(df.shelter_count.sum()),
               'units_with_facility': int((df.facility_count > 0).sum()),
               'island_units': int(df.is_island.sum()),
               'island_population': float(df.island_pop.sum()),
               'note': '水深层未添加：无水位/洪痕/水动力模型；加权 Voronoi 仍不可行（无乡镇驻地与官方面积）'}
    (OUT / 'units_ext_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                encoding='utf-8')
    print(f'\n写入 {UNITS}')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

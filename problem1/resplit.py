"""Recompute the spatial split from index.csv only, then refresh the split artefacts.

Tiles are not rebuilt; only index.csv (split column), splits.json and the split figure
change. Run after editing the split rule in pipeline_v2.make_splits.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_v2 as P

rows = []
with (P.OUT / 'index.csv').open(encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        for k in ('lon_center', 'lat_center', 'label_frac_of_valid', 'tile_area_km2',
                  'valid_fraction', 'pixel_area_m2', 'lon_min', 'lon_max',
                  'lat_min', 'lat_max'):
            r[k] = float(r[k])
        rows.append(dict(r))

split = P.make_splits(rows)
for r in rows:
    r['split'] = split['assign'].get(r['id'], 'buffer')

cols = list(rows[0].keys())
with (P.OUT / 'index.csv').open('w', encoding='utf-8', newline='') as f:
    f.write(','.join(cols) + '\n')
    for r in rows:
        f.write(','.join(str(r[c]) for c in cols) + '\n')
(P.OUT / 'splits.json').write_text(json.dumps(split, indent=2, ensure_ascii=False),
                                   encoding='utf-8')

summ = P.split_summary(rows, split)
(P.OUT / 'qc' / 'split_summary.json').write_text(
    json.dumps(summ, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(summ, indent=2, ensure_ascii=False))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cmap = {'train': '#0a84ff', 'val': '#ff9f0a', 'test': '#ff375f', 'buffer': '#8e8e93'}
fig, ax = plt.subplots(figsize=(11, 3.4))
for r in rows:
    ax.scatter(float(r['lon_center']), float(r['lat_center']), s=8,
               c=cmap[r['split']], marker='s')
for k, v in cmap.items():
    ax.scatter([], [], c=v, marker='s',
               label=f'{k} ({sum(1 for r in rows if r["split"] == k)})')
ax.legend(fontsize=7, loc='upper right')
ax.set_xlabel('longitude (deg)'); ax.set_ylabel('latitude (deg)')
ax.set_title('spatial split: whole tile components, cut lines dropped as buffer')
fig.tight_layout()
fig.savefig(P.OUT / 'qc' / 'qc_splits.png', dpi=130)
print('updated splits.json, index.csv, qc/qc_splits.png')

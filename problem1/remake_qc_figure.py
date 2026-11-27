"""Regenerate only the geometry QC figure (no dataset rebuild)."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_v2 as P

IDS = ('0038', '0200', '0001', '0900')     # two repaired, two clean

examples = []
for sid in IDS:
    d = P.SRC / sid
    opt_m, opt = P.georef(next(d.glob('before*')))
    sar_m, raw = P.georef(next(d.glob('after*')))
    lab_m, lab_raw = P.georef(next(d.glob('label*')))
    h, w = raw.shape
    fs = P.fill_strips(raw)
    r0, r1, c0, c1 = fs
    sv = np.zeros_like(raw, bool)
    if r1 >= r0 and c1 >= c0:
        sv[r0:r1 + 1, c0:c1 + 1] = True
    ixl, iyl, mp = P.label_mapping(opt_m, lab_m, fs, w, h)
    ixs = P.axis_index(opt_m, sar_m, w, 'x')
    iys = P.axis_index(opt_m, sar_m, h, 'y')
    sar, sar_ok = P.masked_bilinear(raw, sv, *P.grid((h, w), ixs, iys))
    lab, lab_ok = P.nearest(lab_raw, *P.grid((h, w), ixl, iyl))
    valid = sar_ok & lab_ok
    sar = np.where(valid, sar, np.nan).astype(np.float32)
    label = np.where(valid & (lab > 0.5), 1, 0).astype(np.uint8)
    examples.append((sid, raw, sar, lab_raw, label, valid, mp))

rows = list(__import__('csv').DictReader(
    (P.OUT / 'index.csv').open(encoding='utf-8', newline='')))
split = json.loads((P.OUT / 'splits.json').read_text(encoding='utf-8'))
P.draw_figures(examples, rows, split)
print('regenerated', P.FIGS / 'qc_geometry.png')

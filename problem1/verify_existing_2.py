"""Second-stage audit: no-data zeros, grid offsets, Lee-filter effect, TIFF tags."""
from pathlib import Path
import json
import numpy as np
import tifffile as tf

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'paired_dataset'
PRE = ROOT / 'preprocessed_dataset'
ALI = ROOT / 'alignment_check'

groups = sorted(p for p in SRC.iterdir() if p.is_dir())

# ---- 1. classify the zero pixels ----
zero_rows = []
for d in groups:
    s = tf.imread(next(d.glob('after*')))
    z = s == 0
    if not z.any():
        continue
    col_full = np.where(z.all(0))[0]
    row_full = np.where(z.all(1))[0]
    lab = tf.imread(next(d.glob('label*')))
    zero_rows.append({
        'id': d.name, 'zeros': int(z.sum()),
        'full_zero_cols': col_full.tolist(), 'full_zero_rows': row_full.tolist(),
        'explained_by_full_cols_rows': int(z.all(0).sum() * 256 + z.all(1).sum() * 256),
        'label_value_in_zeros': float(lab[z].mean()) if z.any() else None,
        'label_positives_in_zeros': int(lab[z].sum()),
    })
n_fill = sum(1 for r in zero_rows if r['zeros'] == r['explained_by_full_cols_rows'])
report = {
    'images_with_zeros': len(zero_rows),
    'images_where_zeros_are_exactly_full_cols_or_rows': n_fill,
    'total_zero_pixels': int(sum(r['zeros'] for r in zero_rows)),
    'label_positives_inside_any_zero_pixel': int(sum(r['label_positives_in_zeros'] for r in zero_rows)),
    'example': zero_rows[:2],
}

# ---- 2. grid offset distribution over all samples ----
def gp(path):
    with tf.TiffFile(path) as t:
        return dict(t.geotiff_metadata)


def offset_to(src_path, ref_path, px=(0, 0), n=255):
    sm, rm = gp(src_path), gp(ref_path)
    ss, st = sm['ModelPixelScale'], sm['ModelTiepoint']
    rs, rt = rm['ModelPixelScale'], rm['ModelTiepoint']
    out = []
    for c, r in ((0, 0), (n, n)):
        x = rt[3] + (c + .5 - rt[0]) * rs[0]
        y = rt[4] - (r + .5 - rt[1]) * rs[1]
        out.append(((x - st[3]) / ss[0] + st[0] - .5, (st[4] - y) / ss[1] + st[1] - .5))
    return out


dx_b, dy_b, dx_a, dy_a = [], [], [], []
for d in groups:
    l = next(d.glob('label*'))
    o = offset_to(next(d.glob('before*')), l)
    dx_b.append(o[0][0]); dy_b.append(o[0][1])
    o = offset_to(next(d.glob('after*')), l)
    dx_a.append(o[0][0]); dy_a.append(o[0][1])


def stat(v):
    v = np.array(v)
    return {'min': round(float(v.min()), 3), 'p50': round(float(np.median(v)), 3),
            'max': round(float(v.max()), 3), 'std': round(float(v.std()), 3)}


report['offset_optical_to_label_px'] = {'x': stat(dx_b), 'y': stat(dy_b)}
report['offset_sar_to_label_px'] = {'x': stat(dx_a), 'y': stat(dy_a)}

# ---- 3. what happens if you resample a 'bad batch' tile to the label grid ----
bad = [n for n in ('0250', '0455')]
det = {}
for sid in bad:
    d = SRC / sid
    l = gp(next(d.glob('label*')))
    s = gp(next(d.glob('after*')))
    scales = (l['ModelPixelScale'], s['ModelPixelScale'])
    ix = [(l['ModelTiepoint'][3] + (c + .5 - l['ModelTiepoint'][0]) * l['ModelPixelScale'][0]
           - s['ModelTiepoint'][3]) / s['ModelPixelScale'][0] + s['ModelTiepoint'][0] - .5
          for c in (0, 255)]
    det[sid] = {'label_scale': l['ModelPixelScale'], 'image_scale': s['ModelPixelScale'],
                'source_index_at_col0_col255': [round(v, 2) for v in ix],
                'columns_outside_image': int(max(0, -min(ix)) + max(0, max(ix) - 255))}
report['bad_batch_geometry'] = det

# ---- 4. Lee filter effect on the water/land contrast that the model needs ----
rows = []
for sid in ('0001', '0100', '0500', '0900', '1000'):
    d = SRC / sid
    raw = tf.imread(next(d.glob('after*'))).astype(np.float32)
    fil = tf.imread(PRE / sid / next(d.glob('after*')).name)
    lab = tf.imread(next(d.glob('label*'))).astype(bool)
    if lab.sum() == 0 or (~lab).sum() == 0:
        continue
    rows.append({'id': sid,
                 'raw_mean_water': round(float(raw[lab].mean()), 1),
                 'raw_mean_land': round(float(raw[~lab].mean()), 1),
                 'fil_mean_water': round(float(fil[lab].mean()), 1),
                 'fil_mean_land': round(float(fil[~lab].mean()), 1),
                 'raw_contrast': round(float(raw[~lab].mean() - raw[lab].mean()), 1),
                 'fil_contrast': round(float(fil[~lab].mean() - fil[lab].mean()), 1),
                 'raw_sep_dprime': round(float((raw[~lab].mean() - raw[lab].mean()) /
                                               np.sqrt(0.5 * (raw[~lab].var() + raw[lab].var()))), 2),
                 'fil_sep_dprime': round(float((fil[~lab].mean() - fil[lab].mean()) /
                                               np.sqrt(0.5 * (fil[~lab].var() + fil[lab].var()))), 2)})
report['lee_effect_on_class_contrast'] = rows

# ---- 5. tags of a rewritten file ----
p = PRE / '0001' / next((SRC / '0001').glob('before*')).name
with tf.TiffFile(p) as t:
    pg = t.pages[0]
    report['rewritten_optical_tags'] = {
        str(k): (pg.tags[k].name, pg.tags[k].dtype, pg.tags[k].count)
        for k in (256, 257, 258, 259, 262, 277, 284, 338, 339, 42113) if k in pg.tags}

(ROOT / 'verify_report2.json').write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
print(json.dumps(report, indent=2, ensure_ascii=False))

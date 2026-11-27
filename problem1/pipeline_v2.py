"""Corrected preprocessing for the APMCM problem-1 paired tiles.

Fixes relative to problem1/preprocess_checklist.py:
  1. one common grid -- the pre-disaster optical grid, stored bit-exact -- instead of
     assuming the three rasters already share a grid;
  2. the nine tiles whose label raster carries a label that is shifted relative to
     the imagery are repaired by anchoring the label to the SAR valid strip, and the
     repair is measured against the SAR water mask;
  3. zero-filled SAR border strips become NoData, other zeros are kept as data;
  4. speckle filtering is no longer baked into the dataset (dataset.py offers the
     ENL-based Lee filter as an ablation);
  5. every tile gets its true ground pixel area from its own latitude;
  6. a leakage-free spatial split: whole connected tile components, large components
     bisected with the cut line dropped as a buffer.

Usage:  python pipeline_v2.py build [--force]
"""
from pathlib import Path
import json
import sys
import numpy as np
import tifffile as tf
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'paired_dataset'
OUT = ROOT / 'dataset_v2'
TILES = OUT / 'tiles'
FIGS = OUT / 'qc'

FILL_VALUE = 0
SCALE_TOL = 0.01
WATER_THRESHOLD = 50          # stored value below which the SAR is dark, for QC only
SPLIT_TARGET = (0.70, 0.15, 0.15)
MAX_GROUP = 150


# ------------------------------------------------------------------ georeference
def georef(path):
    with tf.TiffFile(path) as t:
        return dict(t.geotiff_metadata), t.asarray()


def xy(m):
    sx, sy = float(m['ModelPixelScale'][0]), float(m['ModelPixelScale'][1])
    i0, j0, x0, y0 = (float(v) for v in m['ModelTiepoint'][:2] + m['ModelTiepoint'][3:5])
    return x0, y0, sx, sy, i0, j0


def axis_index(dst_meta, src_meta, n, axis):
    """Source index for every destination index along one axis (pixel-is-area)."""
    dx0, dy0, dsx, dsy, di0, dj0 = xy(dst_meta)
    sx0, sy0, ssx, ssy, si0, sj0 = xy(src_meta)
    d = np.arange(n, dtype=np.float64)
    if axis == 'x':
        coord = dx0 + (d + 0.5 - di0) * dsx
        return (coord - sx0) / ssx + si0 - 0.5
    coord = dy0 - (d + 0.5 - dj0) * dsy
    return (sy0 - coord) / ssy + sj0 - 0.5


def georef_problems(m, tag):
    """Everything the tiepoint/scale resampler silently assumes, checked explicitly."""
    out = []
    if int(m.get('GTRasterTypeGeoKey', 0)) != 1:
        out.append(f'{tag}: GTRasterTypeGeoKey={m.get("GTRasterTypeGeoKey")}, expected 1 (PixelIsArea)')
    if int(m.get('GTModelTypeGeoKey', 0)) != 2:
        out.append(f'{tag}: GTModelTypeGeoKey={m.get("GTModelTypeGeoKey")}, expected 2 (geographic)')
    if m.get('ProjectedCSTypeGeoKey'):
        out.append(f'{tag}: projected CRS {m["ProjectedCSTypeGeoKey"]}; north-up affine assumed')
    if 'ModelTransformation' in m or 34264 in m:
        out.append(f'{tag}: ModelTransformation present; the tiepoint/scale path does not apply')
    for key in ('ModelPixelScale', 'ModelTiepoint'):
        if key not in m:
            out.append(f'{tag}: missing {key}')
    ps = m.get('ModelPixelScale')
    if ps is not None:
        if ps[0] <= 0 or ps[1] <= 0:
            out.append(f'{tag}: non-positive pixel scale {list(ps)[:2]}')
        if abs(float(ps[2])) > 0:
            out.append(f'{tag}: non-zero z pixel scale {ps[2]}')
    if not (np.isclose(m.get('GeogSemiMajorAxisGeoKey', 0), 6378137, rtol=0, atol=1e-3)
            and np.isclose(m.get('GeogInvFlatteningGeoKey', 0), 298.257223563, rtol=0, atol=1e-8)):
        out.append(f'{tag}: geodetic datum is not WGS84')
    return out


# -------------------------------------------------------------------- fill strip
def fill_strips(img):
    """Inclusive (r0, r1, c0, c1) of the data area inside all-fill border strips."""
    h, w = img.shape
    z = img == FILL_VALUE
    fc, fr = z.all(0), z.all(1)
    if fc.all() or fr.all():
        return 0, -1, 0, -1
    c0 = int(np.argmin(fc))
    c1 = w - 1 - int(np.argmin(fc[::-1]))
    r0 = int(np.argmin(fr))
    r1 = h - 1 - int(np.argmin(fr[::-1]))
    return r0, r1, c0, c1


# -------------------------------------------------------------------- resampling
def nearest(src, ix, iy):
    out = map_coordinates(src.astype(np.float32), [iy, ix], order=0,
                          mode='nearest', prefilter=False)
    inside = ((ix >= -0.5) & (ix <= src.shape[1] - 0.5) &
              (iy >= -0.5) & (iy <= src.shape[0] - 0.5))
    return out, inside


def masked_bilinear(src, valid, ix, iy):
    """Normalised convolution: never averages across NoData, never invents an edge."""
    v = valid.astype(np.float32)
    s = np.where(valid, src.astype(np.float32), 0.0)
    num = map_coordinates(s, [iy, ix], order=1, mode='nearest', prefilter=False)
    den = map_coordinates(v, [iy, ix], order=1, mode='nearest', prefilter=False)
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    return out, den > 1.0 - 1e-4


def grid(shape, ix, iy):
    r, c = np.indices(shape, dtype=np.float64)
    return np.asarray(ix)[np.newaxis, :] * np.ones((shape[0], 1)), \
        np.asarray(iy)[:, np.newaxis] * np.ones((1, shape[1]))


# ------------------------------------------------------------------ label repair
def label_mapping(opt_m, lab_m, sar_fill, w, h):
    """Optical-grid -> label-raster mapping, with a data-driven repair if needed."""
    ix = axis_index(opt_m, lab_m, w, 'x')     # label column for each optical column
    iy = axis_index(opt_m, lab_m, h, 'y')
    lsx = xy(lab_m)[2] / xy(opt_m)[2]
    lsy = xy(lab_m)[3] / xy(opt_m)[3]
    info = {'scale_ratio_x': float(lsx), 'scale_ratio_y': float(lsy), 'repair': None}
    r0, r1, c0, c1 = sar_fill
    out_of_range = ix.min() < -0.5 or ix.max() > w - 0.5 or \
        iy.min() < -0.5 or iy.max() > h - 0.5

    if (out_of_range or abs(lsx - 1) > SCALE_TOL or abs(lsy - 1) > SCALE_TOL) \
            and c0 > 0 and c1 < w - 1 and (c1 - c0) > 1:
        # The label was digitised on the padded batch's valid strip but its tiepoint
        # was written at column 0. Re-anchor it to [c0, c1].
        ax = (w - 1) / (c1 - c0)
        ix = ax * (np.arange(w) - c0)
        info['repair'] = {'rule': 'anchor label to SAR valid strip',
                          'valid_cols': [int(c0), int(c1)],
                          'shift_columns': int(c0), 'scale': float(ax)}
    if abs(lsy - 1) > SCALE_TOL and r0 > 0 and r1 < h - 1 and (r1 - r0) > 1:
        ay = (h - 1) / (r1 - r0)
        iy = ay * (np.arange(h) - r0)
        info['repair'] = {**(info['repair'] or {}), 'row_valid': [int(r0), int(r1)],
                          'row_scale': float(ay)}

    # Out-of-raster positions are only acceptable where the SAR is fill anyway: there
    # the pixel is invalid, so nearest() clamping cannot fabricate a label. Anything
    # outside the raster *and* inside the data area must surface as a problem.
    fill_col = np.zeros(w, bool)
    fill_col[:max(c0, 0)] = True
    fill_col[c1 + 1:] = True
    fill_row = np.zeros(h, bool)
    fill_row[:max(r0, 0)] = True
    fill_row[r1 + 1:] = True
    bad_col = (ix < -0.5) | (ix > w - 0.5)
    bad_row = (iy < -0.5) | (iy > h - 0.5)
    info['label_cols'] = [float(ix.min()), float(ix.max())]
    info['label_rows'] = [float(iy.min()), float(iy.max())]
    info['out_of_raster_cols'] = int(bad_col.sum())
    info['out_of_raster_rows'] = int(bad_row.sum())
    info['unresolved'] = bool(np.any(bad_col & ~fill_col) or np.any(bad_row & ~fill_row))
    return ix, iy, info


# ---------------------------------------------------------------------- geometry
def ground_pixel_area(m, h, w):
    _, y0, sx, sy, _, j0 = xy(m)
    lat = y0 - (h / 2.0 - j0) * sy
    phi = np.radians(lat)
    m_lat = (111132.92 - 559.82 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
             - 0.0023 * np.cos(6 * phi))
    m_lon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi) + 0.118 * np.cos(5 * phi)
    return float(abs(sx) * m_lon * abs(sy) * m_lat), float(lat)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float('nan')


def _num(x):
    """JSON-safe number: non-finite values become null."""
    return round(float(x), 4) if np.isfinite(x) else None


# ------------------------------------------------------------------------- build
def build(force=False):
    if OUT.exists():
        if not force:
            raise SystemExit(f'{OUT} exists; pass --force to rebuild')
        import shutil
        shutil.rmtree(OUT)
    TILES.mkdir(parents=True)
    FIGS.mkdir(parents=True)

    groups = sorted(p for p in SRC.iterdir() if p.is_dir())
    rows, problems, examples, evidence, unresolved = [], [], [], [], []
    for k, d in enumerate(groups):
        opt_m, opt = georef(next(d.glob('before*')))
        sar_m, sar_raw = georef(next(d.glob('after*')))
        lab_m, lab_raw = georef(next(d.glob('label*')))
        h, w = sar_raw.shape
        for m, tag in ((opt_m, 'optical'), (sar_m, 'sar'), (lab_m, 'label')):
            problems.extend(georef_problems(m, f'{d.name}/{tag}'))

        r0, r1, c0, c1 = fill_strips(sar_raw)
        sar_valid = np.zeros_like(sar_raw, bool)
        if r1 >= r0 and c1 >= c0:
            sar_valid[r0:r1 + 1, c0:c1 + 1] = True

        ix_lab, iy_lab, mp = label_mapping(opt_m, lab_m, (r0, r1, c0, c1), w, h)
        if mp['unresolved']:
            unresolved.append(d.name)

        # SAR -> common grid, label -> common grid
        ix_s = axis_index(opt_m, sar_m, w, 'x')
        iy_s = axis_index(opt_m, sar_m, h, 'y')
        ixs, iys = grid((h, w), ix_s, iy_s)
        sar, sar_ok = masked_bilinear(sar_raw, sar_valid, ixs, iys)

        ixl, iyl = grid((h, w), ix_lab, iy_lab)
        lab, lab_ok = nearest(lab_raw, ixl, iyl)

        valid = sar_ok & lab_ok
        sar = np.where(valid, sar, np.nan).astype(np.float32)   # strict: NaN iff invalid
        label = np.where(valid & (lab > 0.5), 1, 0).astype(np.uint8)
        sar_w = np.where(valid, sar < WATER_THRESHOLD, False)

        area_m2, lat = ground_pixel_area(opt_m, h, w)
        _x0, _y0, _sx, _sy, _i0, _j0 = xy(opt_m)
        _west, _north = _x0 - _i0 * _sx, _y0 + _j0 * _sy
        row = {
            'id': d.name, 'source_id': int(d.name) + 1000, 'height': h, 'width': w,
            'lat_center': round(lat, 6),
            'lon_center': round(float(_west + w / 2 * _sx), 6),
            'lon_min': round(float(_west), 9), 'lon_max': round(float(_west + w * _sx), 9),
            'lat_min': round(float(_north - h * _sy), 9), 'lat_max': round(float(_north), 9),
            'pixel_area_m2': round(area_m2, 3),
            'tile_area_km2': round(area_m2 * h * w / 1e6, 4),
            'fill_pixels': int((~sar_valid).sum()),
            'fill_cols': f'{c0}-{c1}', 'fill_rows': f'{r0}-{r1}',
            'label_scale_ratio_x': round(mp['scale_ratio_x'], 6),
            'label_scale_ratio_y': round(mp['scale_ratio_y'], 6),
            'label_repaired': int(mp['repair'] is not None),
            'valid_fraction': round(float(valid.mean()), 6),
            'label_frac': round(float(label.mean()), 6),
            'label_frac_of_valid': round(float(label.sum() / max(valid.sum(), 1)), 6),
            'empty_label': int(label.sum() == 0),
            'sar_dark_frac_of_valid': round(float(sar_w.sum() / max(valid.sum(), 1)), 6),
        }
        rows.append(row)

        if mp['repair'] is not None:
            meta_lab, meta_ok = nearest(lab_raw, *grid((h, w),
                                                       axis_index(opt_m, lab_m, w, 'x'),
                                                       axis_index(opt_m, lab_m, h, 'y')))
            ev = {'id': d.name,
                  'label_pixels': int(label.sum()),
                  'iou_label_vs_dark_sar_repaired': _num(iou(label > 0, sar_w)),
                  'iou_label_vs_dark_sar_as_shipped': _num(
                      iou((meta_lab > 0.5) & meta_ok, sar_w))}
            evidence.append(ev)

        meta = {'id': d.name, 'common_grid': 'pre-disaster optical (stored bit-exact)',
                'label_mapping': mp, 'pixel_area_m2': area_m2,
                'optical_pixel_scale': list(opt_m['ModelPixelScale']),
                'optical_tiepoint': list(opt_m['ModelTiepoint']),
                'crs_keys': {kk: opt_m.get(kk) for kk in
                             ('GTModelTypeGeoKey', 'GTRasterTypeGeoKey',
                              'GeographicTypeGeoKey')}}
        np.savez_compressed(TILES / f'{d.name}.npz', opt=opt,
                            sar=sar.astype(np.float32), label=label,
                            valid=valid, meta=np.array(json.dumps(meta)))

        if d.name in ('0001', '0200', '0455', '0900'):
            examples.append((d.name, sar_raw, sar, lab_raw, label, valid, mp))
        if k % 200 == 0:
            print(f'  {k}/{len(groups)}', flush=True)

    # ---- index + split -------------------------------------------------------
    split = make_splits(rows)
    for r in rows:
        r['split'] = split['assign'].get(r['id'], 'buffer')
    cols = list(rows[0].keys())
    with (OUT / 'index.csv').open('w', encoding='utf-8', newline='') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r[c]) for c in cols) + '\n')

    report = summarise(rows, problems, evidence, split, unresolved)
    (OUT / 'qc_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (OUT / 'splits.json').write_text(
        json.dumps(split, indent=2, ensure_ascii=False), encoding='utf-8')
    (FIGS / 'split_summary.json').write_text(
        json.dumps(split_summary(rows, split), indent=2, ensure_ascii=False),
        encoding='utf-8')
    draw_figures(examples, rows, split)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


# ------------------------------------------------------------------------ split
MAX_EMPTY_PER_GROUP = 4      # keep the all-zero-label tiles spread over the splits
MAX_REPAIRED_PER_GROUP = 3   # so the 'exclude the repaired tiles' check has held-out data
MAX_LABELLED_REPAIRED_PER_GROUP = 2   # only 5 repaired tiles carry any label; don't bury them
SPLIT_WEIGHTS = {'tiles': 3.0, 'empty': 2.0, 'repaired': 2.0,
                 'repaired_label': 3.0, 'label_frac': 1.0}
CONTACT_TOL = 1e-9           # degrees; below this two footprints are treated as touching


def _flag(value):
    """Accept either 0/1 ints (build) or '0'/'1' strings (resplit from CSV)."""
    return str(value).strip() in ('1', 'True', 'true')


def footprint(r):
    return (float(r['lon_min']), float(r['lat_min']),
            float(r['lon_max']), float(r['lat_max']))


def make_splits(rows, max_group=MAX_GROUP, target=SPLIT_TARGET):
    """Leakage-free spatial split built from real footprints.

    Three things have to hold at once:
      * no two tiles in different splits may share an edge (spatial leakage);
      * each split needs empty-label tiles to measure false alarms on bare ground, and
        repaired tiles so the 'exclude the repaired tiles' comparison has held-out data;
      * the splits should carry a comparable labelled fraction, otherwise the area-error
        metric depends on which region happened to land where.
    Components are formed from footprint adjacency, cut along their longer axis with the
    boundary band dropped as a buffer, and the assignment is then refined by local
    search over the tile, empty, repaired and labelled-fraction targets.
    """
    ids = [r['id'] for r in rows]
    box = {r['id']: footprint(r) for r in rows}
    cx = {r['id']: 0.5 * (box[r['id']][0] + box[r['id']][2]) for r in rows}
    cy = {r['id']: 0.5 * (box[r['id']][1] + box[r['id']][3]) for r in rows}
    lab_frac = {r['id']: float(r['label_frac_of_valid']) for r in rows}
    is_empty = {r['id']: _flag(r['empty_label']) for r in rows}
    is_rep = {r['id']: _flag(r['label_repaired']) for r in rows}
    # Of the nine repaired tiles only five carry any label; those five are the only ones
    # that can show whether the repair assumption matters, so they get their own cap.
    is_lab_rep = {r['id']: (is_rep[r['id']] and not _flag(r['empty_label'])) for r in rows}
    # Target ratios apply to the tiles that survive the buffer, not to all 1000: with
    # 12% dropped, using the full count would cap train at ~0.6 and look unbalanced.
    _assignable = None  # filled after the groups are known
    n_tot = n_e = n_r = 0
    mean_f = 0.0

    # ---- components over footprint adjacency --------------------------------
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    boxes = [box[i] for i in ids]
    arr = np.array(boxes, dtype=np.float64)
    dx = np.maximum(arr[:, None, 0] - arr[None, :, 2], arr[None, :, 0] - arr[:, None, 2])
    dz = np.maximum(arr[:, None, 1] - arr[None, :, 3], arr[None, :, 1] - arr[:, None, 3])
    adj = ((dx <= CONTACT_TOL) & (dz < -CONTACT_TOL)) | \
          ((dz <= CONTACT_TOL) & (dx < -CONTACT_TOL))
    iu, ju = np.where(np.triu(adj, 1))
    for i, j in zip(iu, ju):
        union(ids[i], ids[j])
    comps = {}
    for i in ids:
        comps.setdefault(find(i), []).append(i)

    # ---- bisect until the group is small and poor in specials ----------------
    dropped = set()
    groups = []
    for cells in comps.values():
        groups.extend(bisect_cells(cells, dropped, box, cx, cy,
                                   is_empty, is_rep, max_group, is_lab_rep))

    # ---- assignment ---------------------------------------------------------
    assignable = [c for g in groups for c in g]
    n_tot = len(assignable)
    n_e = sum(1 for c in assignable if is_empty[c])
    n_r = sum(1 for c in assignable if is_rep[c])
    n_lr = sum(1 for c in assignable if is_lab_rep[c])
    mean_f = float(np.mean([lab_frac[c] for c in assignable])) if assignable else 0.0

    def tally(assign):
        st = {}
        for s in ('train', 'val', 'test'):
            sel = [i for i, v in assign.items() if v == s]
            st[s] = {'n': len(sel), 'e': sum(is_empty[i] for i in sel),
                     'r': sum(is_rep[i] for i in sel),
                     'lr': sum(is_lab_rep[i] for i in sel),
                     'f': float(np.mean([lab_frac[i] for i in sel])) if sel else 0.0}
        return st

    def cost(st):
        c = 0.0
        for k, s in enumerate(('train', 'val', 'test')):
            c += SPLIT_WEIGHTS['tiles'] * abs(st[s]['n'] - target[k] * n_tot) / max(target[k] * n_tot, 1)
            c += SPLIT_WEIGHTS['empty'] * abs(st[s]['e'] - target[k] * n_e) / max(target[k] * n_e, 1)
            c += SPLIT_WEIGHTS['repaired'] * abs(st[s]['r'] - target[k] * n_r) / max(target[k] * n_r, 1)
            c += SPLIT_WEIGHTS['repaired_label'] * abs(st[s]['lr'] - desired_lr[k])
            c += SPLIT_WEIGHTS['label_frac'] * abs(st[s]['f'] - mean_f) / max(mean_f, 1e-9)
        return c

    want = [t * n_tot for t in target]
    # At least one labelled repaired tile in each held-out split: that is the only
    # way the 'exclude the repaired tiles' comparison can be judged out of sample.
    _per = max(1, int(round(target[1] * n_lr))) if n_lr >= 2 else 0
    desired_lr = [max(0, n_lr - 2 * _per), _per, _per]
    cnt = [0, 0, 0]
    emp = [0, 0, 0]
    rpr = [0, 0, 0]
    g_lr = [0, 0, 0]
    assign = {}
    for g in sorted(groups, key=len, reverse=True):
        ge = sum(is_empty[c] for c in g)
        gr = sum(is_rep[c] for c in g)
        glr = sum(is_lab_rep[c] for c in g)
        best, bestdev = 0, None
        for s in range(3):
            dev = (abs(cnt[s] + len(g) - want[s]) / max(want[s], 1.0)
                   + 2 * abs(emp[s] + ge - target[s] * n_e) / max(target[s] * n_e, 1)
                   + 2 * abs(rpr[s] + gr - target[s] * n_r) / max(target[s] * n_r, 1)
                   + 3 * abs(g_lr[s] + glr - desired_lr[s]))
            if bestdev is None or dev < bestdev:
                best, bestdev = s, dev
        cnt[best] += len(g)
        emp[best] += ge
        rpr[best] += gr
        g_lr[best] += glr
        for c in g:
            assign[c] = ('train', 'val', 'test')[best]

    best, best_cost = dict(assign), cost(tally(assign))
    improved = True
    while improved:
        improved = False
        for g in groups:
            cur = best[g[0]]
            for s in ('train', 'val', 'test'):
                if s == cur:
                    continue
                trial = dict(best)
                for c in g:
                    trial[c] = s
                v = cost(tally(trial))
                if v < best_cost - 1e-9:
                    best, best_cost, improved = trial, v, True
                    break
            if improved:
                break
        if improved:
            continue
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                si, sj = best[groups[i][0]], best[groups[j][0]]
                if si == sj:
                    continue
                trial = dict(best)
                for c in groups[i]:
                    trial[c] = sj
                for c in groups[j]:
                    trial[c] = si
                v = cost(tally(trial))
                if v < best_cost - 1e-9:
                    best, best_cost, improved = trial, v, True

    assign = best
    ids_by_split = {s: sorted(i for i, v in assign.items() if v == s)
                    for s in ('train', 'val', 'test')}
    st = tally(assign)
    return {'assign': assign, 'sizes': {s: len(v) for s, v in ids_by_split.items()},
            'ids': ids_by_split, 'buffer_excluded': sorted(dropped),
            'n_groups': len(groups), 'max_group': max_group,
            'per_split_specials': {s: {'empty_label': st[s]['e'],
                                       'repaired': st[s]['r'],
                                       'repaired_with_label': sum(
                                           is_lab_rep[i] for i in ids_by_split[s]),
                                       'label_frac_mean': round(st[s]['f'], 4)}
                                   for s in ('train', 'val', 'test')},
            'objective': round(best_cost, 4),
            'rule': 'connected components of the real tile footprints (edge contact, not '
                    'lattice index); a component is bisected along its longer axis and the '
                    f'boundary band is dropped as a buffer while it is larger than {max_group} '
                    f'or holds more than {MAX_EMPTY_PER_GROUP} empty-label or '
                    f'{MAX_REPAIRED_PER_GROUP} repaired tiles; the assignment is then '
                    'improved by local search over the tile, empty, repaired and '
                    'labelled-fraction targets'}


def bisect_cells(cells, dropped, box, cx, cy, is_empty, is_rep, max_group, is_lab_rep=None):
    """Recursive geometric bisection that guarantees a positive gap between children.

    Which side of the boundary band gets dropped is decided by rarity-weighted cost, not
    by tile count: an all-zero-label tile costs 2 and a repaired tile costs 5, so the
    buffer preferentially eats ordinary tiles instead of the handful of tiles the
    evaluation depends on. An earlier version compared counts and swallowed the two
    repaired tiles that carried the most labels.
    """
    is_lab_rep = is_lab_rep or {}
    n_e = sum(is_empty[c] for c in cells)
    n_r = sum(is_rep[c] for c in cells)
    n_lr = sum(is_lab_rep.get(c, False) for c in cells)
    if (len(cells) <= max_group and n_e <= MAX_EMPTY_PER_GROUP
            and n_r <= MAX_REPAIRED_PER_GROUP
            and n_lr <= MAX_LABELLED_REPAIRED_PER_GROUP):
        return [cells]

    def cost(c):
        # A labelled repaired tile is nearly priceless: only five exist and they are the
        # only ones that can show whether the repair assumption matters. Weight 5 still
        # let the two most-labelled ones be dropped, so this re-routes the cut instead.
        if is_lab_rep.get(c):
            return 200.0
        return 1.0 + (5.0 if is_rep[c] else 0.0) + (2.0 if is_empty[c] else 0.0)

    ext_x = max(box[c][2] for c in cells) - min(box[c][0] for c in cells)
    ext_y = max(box[c][3] for c in cells) - min(box[c][1] for c in cells)
    axis = 0 if ext_x >= ext_y else 1
    key = cx if axis == 0 else cy
    order = sorted(cells, key=lambda c: key[c])
    mid = len(order) // 2
    left, right = list(order[:mid]), list(order[mid:])

    for _ in range(len(cells) + 5):
        if not left or not right:
            break
        if axis == 0:
            max_l = max(box[c][2] for c in left)
            min_r = min(box[c][0] for c in right)
            if max_l < min_r - CONTACT_TOL:
                break
            cand_l = [c for c in left if box[c][2] > min_r - CONTACT_TOL]
            cand_r = [c for c in right if box[c][0] < max_l + CONTACT_TOL]
        else:
            max_l = max(box[c][3] for c in left)
            min_r = min(box[c][1] for c in right)
            if max_l < min_r - CONTACT_TOL:
                break
            cand_l = [c for c in left if box[c][3] > min_r - CONTACT_TOL]
            cand_r = [c for c in right if box[c][1] < max_l + CONTACT_TOL]
        # Drop the cheaper side only: dropping both leaves a two-tile-wide hole.
        cl = sum(cost(c) for c in cand_l)
        cr = sum(cost(c) for c in cand_r)
        move = cand_l if (cand_l and (not cand_r or cl <= cr)) else cand_r
        if not move:
            break
        for c in move:
            dropped.add(c)
        left = [c for c in left if c not in dropped]
        right = [c for c in right if c not in dropped]

    out = []
    if left:
        out.extend(bisect_cells(left, dropped, box, cx, cy, is_empty, is_rep,
                                max_group, is_lab_rep))
    if right:
        out.extend(bisect_cells(right, dropped, box, cx, cy, is_empty, is_rep,
                                max_group, is_lab_rep))
    return out


def split_summary(rows, split):
    """Per-split tile counts and label statistics, written next to the split itself."""
    out = {}
    for s in ('train', 'val', 'test', 'buffer'):
        sub = [r for r in rows if split['assign'].get(r['id'], 'buffer') == s]
        if not sub:
            continue
        frac = [float(r['label_frac_of_valid']) for r in sub]
        out[s] = {'tiles': len(sub),
                  'label_frac_mean': round(float(np.mean(frac)), 4),
                  'empty': int(sum(1 for v in frac if v == 0)),
                  'area_km2': round(float(sum(float(r['tile_area_km2']) for r in sub)), 1)}
    return out


# ---------------------------------------------------------------------- summary
def summarise(rows, problems, evidence, split, unresolved):
    rep = [e for e in evidence if e['label_pixels'] > 0
           and e['iou_label_vs_dark_sar_repaired'] is not None
           and e['iou_label_vs_dark_sar_as_shipped'] is not None]
    return {
        'n_tiles': len(rows),
        'common_grid': 'pre-disaster optical grid; optical stored bit-exact as uint8',
        'sar': 'float32 raw stored-value resample, NoData = NaN, no speckle filter',
        'label': 'uint8 0/1 on the common grid, nearest-neighbour resample',
        'georef_checks': {
            'per_raster': 3 * len(rows),
            'n_problems': len(problems),
            'problems': problems[:40],
        },
        'label_mapping_unresolved': unresolved,
        'pixel_area_m2': {'min': round(min(r['pixel_area_m2'] for r in rows), 2),
                          'mean': round(float(np.mean([r['pixel_area_m2'] for r in rows])), 2),
                          'max': round(max(r['pixel_area_m2'] for r in rows), 2)},
        'tile_area_km2_mean': round(float(np.mean([r['tile_area_km2'] for r in rows])), 4),
        'valid_fraction': {'min': round(min(r['valid_fraction'] for r in rows), 4),
                           'mean': round(float(np.mean([r['valid_fraction'] for r in rows])), 4)},
        'label_frac_of_valid_mean': round(float(np.mean([r['label_frac_of_valid'] for r in rows])), 4),
        'empty_label_tiles': int(sum(r['empty_label'] for r in rows)),
        'tiles_with_fill': int(sum(1 for r in rows if r['fill_pixels'] > 0)),
        'fill_pixels_total': int(sum(r['fill_pixels'] for r in rows)),
        'label_repaired_tiles': int(sum(r['label_repaired'] for r in rows)),
        'repair_evidence': {'tiles_with_labels': len(rep),
                            'mean_iou_as_shipped': round(float(np.mean(
                                [e['iou_label_vs_dark_sar_as_shipped'] for e in rep])), 4)
                            if rep else None,
                            'mean_iou_repaired': round(float(np.mean(
                                [e['iou_label_vs_dark_sar_repaired'] for e in rep])), 4)
                            if rep else None,
                            'per_tile': evidence},
        'split': split['sizes'],
        'split_buffer_excluded': len(split['buffer_excluded']),
    }


# ---------------------------------------------------------------------- figures
def draw_figures(examples, rows, split):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(len(examples), 3, figsize=(11.5, 3.5 * len(examples)))
    for row, (sid, raw, res, lab_raw, label, valid, mp) in zip(np.atleast_2d(axs), examples):
        lo, hi = np.nanpercentile(raw, [2, 98])
        row[0].imshow(raw, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        row[0].contour(lab_raw == 1, levels=[.5], colors=['#ff3b30'], linewidths=.7)
        row[0].set_title(f'{sid}  SAR + label as shipped', fontsize=9)
        row[1].imshow(raw, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        row[1].contour(label == 1, levels=[.5], colors=['#32d74b'], linewidths=.7)
        row[1].set_title(f'{sid}  label on common grid, repaired={mp["repair"] is not None}',
                         fontsize=9)
        row[2].imshow(np.where(valid, res, np.nan), cmap='gray', vmin=lo, vmax=hi,
                      interpolation='nearest')
        row[2].set_title(f'{sid}  SAR resampled, valid={valid.mean():.3f}', fontsize=9)
        for a in row:
            a.axis('off')
    fig.suptitle('red = label as shipped, green = label on the common grid', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / 'qc_geometry.png', dpi=130)
    plt.close(fig)

    f = np.array([float(r['label_frac_of_valid']) for r in rows]) * 100
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    ax[0].hist(f, bins=50, color='#0a84ff')
    ax[0].set_xlabel('labelled % of valid pixels'); ax[0].set_ylabel('tiles')
    ax[0].set_title(f'median {np.median(f):.2f}%, {int((f == 0).sum())} empty')
    ax[1].hist([float(r['valid_fraction']) for r in rows], bins=30, color='#30d158')
    ax[1].set_xlabel('valid fraction'); ax[1].set_title('valid pixels per tile')
    ax[2].hist([float(r['pixel_area_m2']) for r in rows], bins=30, color='#ff9f0a')
    ax[2].set_xlabel('ground area per pixel (m2)'); ax[2].set_title('true pixel area')
    fig.tight_layout()
    fig.savefig(FIGS / 'qc_stats.png', dpi=130)
    plt.close(fig)

    cmap = {'train': '#0a84ff', 'val': '#ff9f0a', 'test': '#ff375f', 'buffer': '#8e8e93'}
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for r in rows:
        ax.scatter(float(r['lon_center']), float(r['lat_center']), s=8,
                   c=cmap[split['assign'].get(r['id'], 'buffer')], marker='s')
    for k, v in cmap.items():
        ax.scatter([], [], c=v, label=f'{k} ({sum(1 for r in rows if split["assign"].get(r["id"], "buffer") == k)})',
                   marker='s')
    ax.legend(fontsize=7, loc='upper right')
    ax.set_xlabel('longitude (deg)'); ax.set_ylabel('latitude (deg)')
    ax.set_title('spatial split: whole tile components, cut lines dropped')
    fig.tight_layout()
    fig.savefig(FIGS / 'qc_splits.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    build(force='--force' in sys.argv)

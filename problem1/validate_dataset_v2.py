"""Independent verification of problem1/dataset_v2. Read-only; nothing is rewritten.

Checks the corrected dataset against the original rasters, re-derives the geometry
claims, re-measures the label semantics on the now-aligned grid, and tests the split
for spatial leakage.
"""
from pathlib import Path
import json
import numpy as np
import tifffile as tf

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'paired_dataset'
DATA = ROOT / 'dataset_v2'
OUT = DATA / 'qc' / 'validate_v2.json'

checks = []


def check(name, ok, detail=''):
    checks.append({'check': name, 'pass': bool(ok), 'detail': detail})
    print(('PASS  ' if ok else 'FAIL  ') + name + (f'   [{detail}]' if detail else ''))
    return ok


def georef(p):
    """GeoTIFF metadata only -- no pixel read, so 3000 rasters stay cheap."""
    with tf.TiffFile(p) as t:
        return dict(t.geotiff_metadata)


def georef_defects(m, tag):
    """Re-derive, independently of the builder, what the resampler assumes."""
    out = []
    if int(m.get('GTRasterTypeGeoKey', 0)) != 1:
        out.append(f'{tag}: raster type {m.get("GTRasterTypeGeoKey")} != 1')
    if int(m.get('GTModelTypeGeoKey', 0)) != 2:
        out.append(f'{tag}: model type {m.get("GTModelTypeGeoKey")} != 2')
    if 'ModelTransformation' in m:
        out.append(f'{tag}: ModelTransformation present')
    ps = m.get('ModelPixelScale')
    if ps is None:
        out.append(f'{tag}: missing ModelPixelScale')
    elif ps[0] <= 0 or ps[1] <= 0:
        out.append(f'{tag}: non-positive pixel scale')
    if 'ModelTiepoint' not in m:
        out.append(f'{tag}: missing ModelTiepoint')
    if not (np.isclose(m.get('GeogSemiMajorAxisGeoKey', 0), 6378137, atol=1e-3)
            and np.isclose(m.get('GeogInvFlatteningGeoKey', 0), 298.257223563, atol=1e-8)):
        out.append(f'{tag}: not WGS84')
    return out


def main():
    groups = sorted(p for p in SRC.iterdir() if p.is_dir())
    tiles = sorted((DATA / 'tiles').glob('*.npz'))
    check('one npz per source tile', len(tiles) == len(groups),
          f'{len(tiles)} tiles vs {len(groups)} sources')

    import csv
    with (DATA / 'index.csv').open(encoding='utf-8', newline='') as f:
        index = {r['id']: r for r in csv.DictReader(f)}
    check('index covers every tile', set(index) == {p.stem for p in tiles},
          f'{len(index)} rows')

    bad = {'opt': [], 'label_values': [], 'label_on_invalid': [], 'nan': [], 'shape': [],
           'area': [], 'valid_low': []}
    n_nan_outside = 0
    sem = {'label': 0, 'pre': 0, 'both': 0}     # label semantics, all tiles
    for p in tiles:
        tid = p.stem
        z = np.load(p, allow_pickle=False)
        opt, sar, lab, val = z['opt'], z['sar'], z['label'], z['valid']
        if opt.shape != (256, 256, 4) or sar.shape != (256, 256) or lab.shape != (256, 256):
            bad['shape'].append(tid)
            continue
        if opt.dtype != np.uint8 or sar.dtype != np.float32 or lab.dtype != np.uint8:
            bad['shape'].append(tid)
        src_opt = tf.imread(next((SRC / tid).glob('before*')))
        if not np.array_equal(opt, src_opt):
            bad['opt'].append(tid)
        if not set(np.unique(lab)).issubset({0, 1}):
            bad['label_values'].append(tid)
        if lab[~val].any():
            bad['label_on_invalid'].append(tid)
        if not np.isnan(sar[~val]).all():
            bad['nan'].append(tid)
        n_nan_outside += int(np.isnan(sar[val]).sum())
        if val.mean() < 0.9:
            bad['valid_low'].append(tid)
        g = opt[..., 1].astype(np.float32)
        nir = opt[..., 3].astype(np.float32)
        pre = (((g - nir) / (g + nir + 1e-6)) > 0.1) & val
        lb = lab.astype(bool)
        sem['label'] += int(lb.sum())
        sem['pre'] += int(pre.sum())
        sem['both'] += int((lb & pre).sum())
        rec = index.get(tid, {})
        m = json.loads(str(z['meta']))
        try:
            if abs(float(rec['pixel_area_m2']) - m['pixel_area_m2']) > 1e-2:
                bad['area'].append(tid)
        except (KeyError, ValueError):
            bad['area'].append(tid)

    check('optical is bit-exact against the source', not bad['opt'], str(bad['opt'][:5]))
    check('label is strictly 0/1', not bad['label_values'], str(bad['label_values'][:5]))
    check('no label value outside the valid mask', not bad['label_on_invalid'],
          str(bad['label_on_invalid'][:5]))
    check('SAR is NaN exactly where invalid', not bad['nan'], str(bad['nan'][:5]))
    check('no NaN inside the valid mask', n_nan_outside == 0, f'{n_nan_outside} pixels')
    check('valid fraction >= 0.90 in every tile', not bad['valid_low'],
          f'{len(bad["valid_low"])} tiles below')
    check('pixel area in index matches the tile metadata', not bad['area'],
          str(bad['area'][:5]))
    check('all shapes/dtypes as documented', not bad['shape'], str(bad['shape'][:5]))

    # ---- split integrity ---------------------------------------------------
    splits = json.loads((DATA / 'splits.json').read_text(encoding='utf-8'))
    ids = splits['ids']
    allids = ids['train'] + ids['val'] + ids['test']
    check('splits are disjoint', len(allids) == len(set(allids)),
          f'{len(allids)} assigned, {len(set(allids))} unique')
    check('buffer tiles are excluded from every split',
          not (set(splits['buffer_excluded']) & set(allids)),
          f'{len(splits["buffer_excluded"])} buffer tiles')

    # Legacy lattice-index diagnostic; it does not establish geographic separation.
    xs = sorted({round(float(r['lon_center']), 6) for r in index.values()})
    ys = sorted({round(float(r['lat_center']), 6) for r in index.values()})
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}

    def cellidx(tid):
        r = index[tid]
        return (xi[round(float(r['lon_center']), 6)], yi[round(float(r['lat_center']), 6)])

    owner = {}
    for s in ('train', 'val', 'test'):
        for t in ids[s]:
            owner[cellidx(t)] = s
    leaks, adjacent = 0, 0
    for (cx, cy), s in owner.items():
        for dx, dy in ((1, 0), (0, 1)):
            other = owner.get((cx + dx, cy + dy))
            if other is None:
                continue
            adjacent += 1
            if other != s:
                leaks += 1
    check('lattice-index adjacency diagnostic only', leaks == 0,
          f'{leaks} of {adjacent} index-adjacent pairs; geographic contacts checked separately')

    # Read actual optical footprints to disclose contacts across split boundaries.
    bounds = {}
    for tid in allids:
        m = georef(next((SRC / tid).glob('before*')))
        scale, tie = m['ModelPixelScale'], m['ModelTiepoint']
        x0 = tie[3] - tie[0] * scale[0]
        y0 = tie[4] + tie[1] * scale[1]
        bounds[tid] = (x0, y0 - 256 * scale[1], x0 + 256 * scale[0], y0)
    shared_edge = corner = overlap = 0
    for n, a in enumerate(allids):
        ax0, ay0, ax1, ay1 = bounds[a]
        for b in allids[n + 1:]:
            if owner.get(cellidx(a)) == owner.get(cellidx(b)):
                continue
            bx0, by0, bx1, by1 = bounds[b]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox > 1e-7 and oy > 1e-7:
                overlap += 1
            elif ox >= -1e-6 and oy >= -1e-6:
                if max(ox, oy) > 1e-5:
                    shared_edge += 1
                else:
                    corner += 1
    check('no area overlap between splits', overlap == 0,
          f'{overlap} overlapping pairs; {shared_edge} shared edges and {corner} corner contacts retained')
    print(f'DISCLOSURE  cross-split contacts: {shared_edge} shared edges, {corner} corners')

    # ---- label semantics, re-measured on the common grid (all tiles) --------
    p_pre_given_lab = sem['both'] / max(sem['label'], 1)
    p_lab_given_pre = sem['both'] / max(sem['pre'], 1)
    pre_share = sem['pre'] / (256 * 256 * len(tiles))
    check('optical water proxy overlaps few labelled pixels (semantic clue only)',
          0.0 < p_pre_given_lab < 0.10 and p_lab_given_pre < 0.30,
          f'band order and proxy threshold unverified; P(proxy|label)={p_pre_given_lab:.4f}, '
          f'P(label|pre-water)={p_lab_given_pre:.4f}, pre-water share={pre_share:.4f}')

    # ---- repair evidence ---------------------------------------------------
    qc = json.loads((DATA / 'qc_report.json').read_text(encoding='utf-8'))
    geo = qc['georef_checks']
    check('the builder reports georeference checks on every raster',
          geo['per_raster'] == 3 * len(tiles),
          f'{geo["per_raster"]} rasters, {geo["n_problems"]} problems')

    # Independent re-derivation from the source rasters, without trusting the builder.
    defects = []
    for d in groups:
        for pat in ('before*', 'after*', 'label*'):
            f = next(d.glob(pat))
            defects.extend(georef_defects(georef(f), f'{d.name}/{f.name}'))
    check('source rasters really are pixel-is-area WGS84 north-up (re-read here)',
          not defects, f'{len(defects)} defects, e.g. {defects[:3]}')
    check('every label mapping resolved inside the raster or inside a fill strip',
          not qc['label_mapping_unresolved'], str(qc['label_mapping_unresolved'][:5]))
    ev = [e for e in qc['repair_evidence']['per_tile']
          if e['label_pixels'] > 0 and e['iou_label_vs_dark_sar_repaired'] is not None]
    check('the repaired tiles overlap the SAR water better after repair',
          all(e['iou_label_vs_dark_sar_repaired'] > e['iou_label_vs_dark_sar_as_shipped']
              for e in ev),
          str([(e['id'], round(e['iou_label_vs_dark_sar_as_shipped'], 3),
                round(e['iou_label_vs_dark_sar_repaired'], 3)) for e in ev]))

    failed = [c['check'] for c in checks if not c['pass']]
    semantics = {'P_prewater_given_label': p_pre_given_lab,
                 'P_label_given_prewater': p_lab_given_pre,
                 'preexisting_water_share': pre_share,
                 'computed_over': f'all {len(tiles)} tiles',
                 'definition': 'pre-existing water = (green-nir)/(green+nir) > 0.1 on the '
                               'pre-disaster optical, masked by valid'}
    (DATA / 'qc' / 'label_semantics.json').write_text(
        json.dumps(semantics, indent=2, ensure_ascii=False), encoding='utf-8')
    OUT.write_text(json.dumps({'checks': checks, 'label_semantics': semantics,
                               'split_sizes': splits['sizes'],
                               'failed': failed}, indent=2, ensure_ascii=False),
                   encoding='utf-8')
    print(f'\n{len(checks) - len(failed)}/{len(checks)} checks passed')
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())

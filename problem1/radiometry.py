"""Radiometry and channel assembly for Problem 1 (the foundation the models share).

Three things happen here, in this order:

1. **Speckle level is measured, not assumed.** ENL is estimated on the most homogeneous
   31x31 windows of each tile; the value that goes into the Lee filter is the median of
   those estimates, written down once and reused. Selecting the quietest windows biases
   ENL high, which is stated rather than hidden.

2. **Two-anchor radiometric normalisation.** Every tile is its own scene with its own
   8-bit stretch, so a global rule such as "value < 36 is water" cannot transfer. Each
   tile's own 10th and 90th percentile of the valid SAR value are used as a dark and a
   bright anchor, and are mapped onto the median anchors of the training tiles. The
   transform is linear and per tile, so it removes the scene offset/scale without
   touching the internal contrast.

3. **Eight channels**: B2, B3, B4, B8, NDVI, NDWI, normalised SAR, Lee-filtered SAR.
   NDMI is not among them: it needs SWIR (B11) and the attachment has no SWIR band --
   the fourth band is NIR (water 68 vs land 108 in stored values, correlation with the
   other three only 0.34). NDWI here is (B3 - B8)/(B3 + B8), i.e. green against NIR.

Order matters: normalise first (it is a calibration), filter second (it is a local
non-linear operator that would otherwise destroy the linear relation the anchors rely on).

Usage:
    python radiometry.py            # measure ENL, fit anchors, report diagnostics
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import uniform_filter

from dataset import FloodTiles, lee_filter_enl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'preprocess_v3'
CHANNELS = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI', 'SAR_norm', 'SAR_Lee']
ANCHOR_LO, ANCHOR_HI = 10.0, 90.0
MIN_ANCHOR_SPAN = 8.0          # stored-value units; below this the anchors are meaningless
ENL_WINDOW = 31
LEE_SIZE = 5


# ------------------------------------------------------------------- anchors
def anchor_pair(sar, valid, lo=ANCHOR_LO, hi=ANCHOR_HI):
    v = sar[valid & np.isfinite(sar)]
    if v.size < 100:
        return None, None
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def fit_reference(ds, ids):
    """Median dark/bright anchors over the training tiles."""
    darks, brights, spans = [], [], []
    for tid in ids:
        t = ds.load(tid)
        d, b = anchor_pair(t['sar'], t['valid'])
        if d is None:
            continue
        darks.append(d)
        brights.append(b)
        spans.append(b - d)
    medians = []
    for tid in ids:
        t = ds.load(tid)
        v = t['sar'][t['valid'] & np.isfinite(t['sar'])]
        if v.size:
            medians.append(float(np.median(v)))
    return {'D_ref': float(np.median(darks)), 'B_ref': float(np.median(brights)),
            'M_ref': float(np.median(medians)),
            'n_tiles': len(darks),
            'anchor_spread_before': {'dark_std': float(np.std(darks)),
                                     'bright_std': float(np.std(brights)),
                                     'span_median': float(np.median(spans)),
                                     'span_min': float(np.min(spans))},
            'dark_values': darks, 'bright_values': brights}


def normalize(sar, valid, d, b, D_ref, B_ref, M_ref=None):
    """Per-tile radiometric alignment. Three modes, because one size does not fit all.

    'linear'   anchor span is usable: map (p10, p90) onto the reference pair;
    'offset'   low-contrast scene: only shift the median, never stretch the span, since
               stretching a dozen grey levels would amplify quantisation noise;
    'constant' the tile carries no contrast at all (a blank product); leave it alone and
               flag it, because any transform would fabricate structure.
    """
    v = sar[valid & np.isfinite(sar)]
    if d is None or v.size == 0:
        return sar.astype(np.float32), 'constant'
    if (b - d) >= MIN_ANCHOR_SPAN:
        out = (sar.astype(np.float32) - d) * (B_ref - D_ref) / (b - d) + D_ref
        return np.clip(out, 0.0, 255.0).astype(np.float32), 'linear'
    if float(np.percentile(v, 99) - np.percentile(v, 1)) < 1.0:
        return sar.astype(np.float32), 'constant'
    if M_ref is None:
        return sar.astype(np.float32), 'constant'
    out = sar.astype(np.float32) - float(np.median(v)) + M_ref
    return np.clip(out, 0.0, 255.0).astype(np.float32), 'offset'


# ------------------------------------------------------------------- ENL
def measure_enl(ds, ids, window=ENL_WINDOW, per_tile=3):
    """Median ENL of the quietest windows per tile, then the median across tiles."""
    per = []
    for tid in ids:
        t = ds.load(tid)
        sar, valid = t['sar'], t['valid']
        ok = valid & np.isfinite(sar)
        w = uniform_filter(ok.astype(np.float32), size=window, mode='nearest')
        x = np.where(ok, sar, 0.0)
        m = uniform_filter(x, size=window, mode='nearest') / np.maximum(w, 1e-8)
        v = (uniform_filter(x * x, size=window, mode='nearest') / np.maximum(w, 1e-8)
             - m * m)
        cv = np.sqrt(np.maximum(v, 0.0)) / np.maximum(m, 1e-6)
        cv = np.where((w > 0.999) & (m > 1.0), cv, np.inf)
        flat = np.argsort(cv, axis=None)[:per_tile * 4]
        vals, seen = [], set()
        for idx in flat:
            r, c = np.unravel_index(idx, cv.shape)
            key = (int(r) // window, int(c) // window)
            if key in seen or not np.isfinite(cv[r, c]):
                continue
            seen.add(key)
            vals.append(1.0 / max(float(cv[r, c]) ** 2, 1e-9))
            if len(vals) >= per_tile:
                break
        if vals:
            per.append({'tile': tid, 'enl': float(np.median(vals)),
                        'mean': float(m[r, c]), 'cv': float(cv[r, c])
                        if np.isfinite(cv[r, c]) else None})
    values = np.array([p['enl'] for p in per])
    return {'window': window, 'tiles_measured': len(values),
            'per_tile_enl': per,
            'enl_median': float(np.median(values)) if values.size else None,
            'enl_p25': float(np.percentile(values, 25)) if values.size else None,
            'enl_p75': float(np.percentile(values, 75)) if values.size else None,
            'caveat': 'estimated on 8-bit display values, not calibrated intensity, and '
                      'biased high by selecting the quietest windows; fix the value and '
                      'state both facts'}


# ------------------------------------------------------------------- channels
def build_channels(tile, params):
    """(8, H, W) float32 stack: B2,B3,B4,B8,NDVI,NDWI,SAR_norm,SAR_Lee."""
    opt = tile['opt'].astype(np.float32) / 255.0
    sar, valid = tile['sar'], tile['valid']
    d, b = anchor_pair(sar, valid)
    sar_n, _ = normalize(sar, valid, d, b, params['D_ref'], params['B_ref'],
                        params.get('M_ref'))
    sar_lee = lee_filter_enl(sar_n, valid, size=params.get('lee_size', LEE_SIZE),
                             enl=params['enl'])
    b2, b3, b4, b8 = opt[..., 0], opt[..., 1], opt[..., 2], opt[..., 3]
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
    sar_n = np.where(valid, sar_n, np.nan) / 255.0
    sar_lee = np.where(valid, sar_lee, np.nan) / 255.0
    return np.stack([b2, b3, b4, b8, ndvi, ndwi, sar_n, sar_lee], axis=0).astype(np.float32)


def fill_nan(channels, valid):
    """Replace NaN with 0 for the models that cannot take NaN, and keep the mask."""
    return np.where(np.isfinite(channels), channels, 0.0).astype(np.float32)


# ------------------------------------------------------------------- report
def separability(x, y, valid):
    """land minus water, so a positive value means the water is darker."""
    a = x[valid & y]
    b = x[valid & ~y]
    if a.size < 10 or b.size < 10:
        return None
    return float((b.mean() - a.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-12))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = FloodTiles('train'), FloodTiles('val'), FloodTiles('test')

    enl = measure_enl(train, train.ids[::4])          # every 4th training tile
    ref = fit_reference(train, train.ids[::4])

    # diagnostics: what normalisation actually does
    rows = []
    for tid in val.ids:
        t = val.load(tid)
        d, b = anchor_pair(t['sar'], t['valid'])
        sar_n, mode = normalize(t['sar'], t['valid'], d, b, ref['D_ref'],
                                ref['B_ref'], ref['M_ref'])
        p = np.percentile(t['sar'][t['valid']], [10, 25, 75, 90])
        pn = np.percentile(sar_n[t['valid']], [10, 25, 75, 90])
        rows.append({'id': tid, 'mode': mode, 'applied': mode == 'linear',
                     'before': p.tolist(), 'after': pn.tolist(),
                     'd_prime_before': separability(t['sar'], t['label'] > 0, t['valid']),
                     'd_prime_after': separability(sar_n, t['label'] > 0, t['valid'])})

    lin = [r for r in rows if r['mode'] == 'linear']
    before = np.array([r['before'] for r in lin])
    after = np.array([r['after'] for r in lin])
    modes = {m: sum(1 for r in rows if r['mode'] == m)
             for m in ('linear', 'offset', 'constant')}
    dp_b = np.array([r['d_prime_before'] for r in rows if r['d_prime_before'] is not None])
    dp_a = np.array([r['d_prime_after'] for r in rows if r['d_prime_after'] is not None])

    # NDVI / NDWI usefulness, measured on the class contrast
    nd = []
    for tid in val.ids[:60]:
        t = val.load(tid)
        opt = t['opt'].astype(np.float32) / 255.0
        b2, b3, b4, b8 = opt[..., 0], opt[..., 1], opt[..., 2], opt[..., 3]
        y = t['label'] > 0
        ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
        ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
        if int((t['valid'] & y).sum()) < 100:
            continue
        nd.append({'ndvi_water': float(np.median(ndvi[t['valid'] & y])),
                   'ndvi_land': float(np.median(ndvi[t['valid'] & ~y])),
                   'ndwi_water': float(np.median(ndwi[t['valid'] & y])),
                   'ndwi_land': float(np.median(ndwi[t['valid'] & ~y]))})

    census = []
    for tid in train.ids + val.ids + test.ids:
        t = train.load(tid) if tid in set(train.ids) else (
            val.load(tid) if tid in set(val.ids) else test.load(tid))
        v = t['sar'][t['valid'] & np.isfinite(t['sar'])]
        if v.size == 0:
            census.append({'id': tid, 'span': 0.0, 'mode': 'empty'})
            continue
        span = float(np.percentile(v, 90) - np.percentile(v, 10))
        mode = 'linear' if span >= MIN_ANCHOR_SPAN else (
            'constant' if float(np.percentile(v, 99) - np.percentile(v, 1)) < 1.0 else 'offset')
        census.append({'id': tid, 'span': span, 'mode': mode})

    summary = {
        'channels': CHANNELS,
        'contrast_census': {
            'n_tiles': len(census),
            'modes': {m: sum(1 for c in census if c['mode'] == m)
                      for m in ('linear', 'offset', 'constant', 'empty')},
            'span_median': float(np.median([c['span'] for c in census])),
            'span_p05': float(np.percentile([c['span'] for c in census], 5)),
            'offset_tiles': [c['id'] for c in census if c['mode'] != 'linear'][:40],
            'note': 'a tile whose p90-p10 span is below 8 stored values carries too little '
                    'contrast for the linear anchor map; those tiles are shifted only. '
                    'A global threshold applied to them will fire on the whole tile.'},
        'ndmi_note': 'NDMI needs SWIR (B11); the attachment has B2/B3/B4/B8 only, so the '
                     'six-band optical part is B2,B3,B4,B8,NDVI,NDWI with NDWI=(B3-B8)/(B3+B8)',
        'order': 'normalise -> Lee filter',
        'enl': {k: v for k, v in enl.items() if k != 'per_tile_enl'},
        'anchors': {k: v for k, v in ref.items()
                    if k not in ('dark_values', 'bright_values')},
        'normalisation_effect': {
            'n_tiles': len(rows),
            'modes': modes,
            'p10_spread_before': float(before[:, 0].std()),
            'p10_spread_after': float(after[:, 0].std()),
            'p90_spread_before': float(before[:, 3].std()),
            'p90_spread_after': float(after[:, 3].std()),
            'p75_spread_before': float(before[:, 2].std()),
            'p75_spread_after': float(after[:, 2].std()),
            'note': 'p10 and p90 collapse by construction; the residual spread of p25/p75 '
                    'is the evidence that only offset and scale were removed',
            'd_prime_before_mean': float(dp_b.mean()) if dp_b.size else None,
            'd_prime_after_mean': float(dp_a.mean()) if dp_a.size else None},
        'optical_indices': {
            'n_tiles': len(nd),
            'ndvi_median_water': float(np.median([r['ndvi_water'] for r in nd])),
            'ndvi_median_land': float(np.median([r['ndvi_land'] for r in nd])),
            'ndwi_median_water': float(np.median([r['ndwi_water'] for r in nd])),
            'ndwi_median_land': float(np.median([r['ndwi_land'] for r in nd]))},
        'params_for_models': {'D_ref': ref['D_ref'], 'B_ref': ref['B_ref'],
                              'enl': enl['enl_median'], 'lee_size': LEE_SIZE},
    }
    (OUT / 'report.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    (OUT / 'params.json').write_text(json.dumps(summary['params_for_models'], indent=2),
                                     encoding='utf-8')
    draw(train, ref, enl, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def draw(train, ref, enl, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    picks = train.ids[::len(train.ids) // 6][:6]
    for tid in picks:
        t = train.load(tid)
        d, b = anchor_pair(t['sar'], t['valid'])
        sar_n, _ = normalize(t['sar'], t['valid'], d, b, ref['D_ref'], ref['B_ref'])
        lo, hi = 0, 255
        axs[0].hist(t['sar'][t['valid']], bins=64, range=(lo, hi), histtype='step',
                    density=True, lw=.9, label=tid)
        axs[1].hist(sar_n[t['valid']], bins=64, range=(lo, hi), histtype='step',
                    density=True, lw=.9, label=tid)
    axs[0].set_title('SAR stored values, 6 training tiles', fontsize=8)
    axs[1].set_title('after two-anchor normalisation', fontsize=8)
    for a in axs[:2]:
        a.set_xlabel('value')
        a.legend(fontsize=5, ncol=2)
    vals = [p['enl'] for p in enl['per_tile_enl']]
    axs[2].hist(vals, bins=30, color='#0a84ff')
    axs[2].axvline(enl['enl_median'], color='#ff375f', lw=1,
                   label=f"fixed ENL={enl['enl_median']:.1f}")
    axs[2].set_xlabel('ENL of the quietest 31x31 windows')
    axs[2].set_title('speckle level, measured', fontsize=8)
    axs[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_radiometry.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()

"""Ensemble + isotonic calibration for Problem 1 (vectorised scoring).

Why calibration precedes averaging: the three probabilistic models were trained with
different class weighting, so their scores do not share a scale -- the forest and the GBDT
needed thresholds near 0.85 while the U-Net works near 0.34. Averaging raw scores would
let that scale difference decide the ensemble. Each model is mapped to a frequency by
isotonic regression fitted on val, and only then combined.

Why the soft area matters: sum(p*a) estimates area only if p is a frequency. The U-Net's
raw soft area was off by -5.6% while its hard-threshold area was off by -1.7%, and that
-1.7% came from false positives and false negatives cancelling (FP/FN = 0.90). This
script reports both, plus FP/FN, so cancellation cannot pass as accuracy.

Scoring uses pre-loaded arrays and per-tile score histograms, so a threshold sweep is a
cumsum instead of a pass over 262 npz files. The first version reloaded every tile for
every candidate threshold and never finished.

Protocol: calibration and weights on val, threshold on val, test scored once.
"""
from pathlib import Path
import json
import pickle
import numpy as np
import torch

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines
from rf_model import features as rf_features
from rf_model import HistForest          # pickle needs these reachable in __main__
from gbdt_model import HistGBDT
from unet_model import UNet, load_split, epoch_pass, DEVICE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'ensemble'
NB = 200
EDGES = np.linspace(0, 1, NB + 1)
NAMES = ['rf', 'gbdt', 'unet']


# ---------------------------------------------------------------- isotonic
def pava(freq, weight):
    ys, ws, ns = [], [], []
    for f, w in zip(freq, weight):
        ys.append(float(f)); ws.append(float(w)); ns.append(1)
        while len(ys) > 1 and ys[-2] > ys[-1]:
            wsum = ws[-2] + ws[-1]
            y = (ys[-2] * ws[-2] + ys[-1] * ws[-1]) / max(wsum, 1e-12)
            n = ns[-2] + ns[-1]
            ys, ws, ns = ys[:-2] + [y], ws[:-2] + [wsum], ns[:-2] + [n]
    out = []
    for y, n in zip(ys, ns):
        out.extend([y] * n)
    return np.asarray(out)


def fit_isotonic(scores, labels, n_bins=200):
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels, np.float64)
    qs = np.unique(np.quantile(scores, np.linspace(0, 1, n_bins + 1)))
    if qs.size < 3:
        return np.array([0.0, 1.0]), np.array([float(labels.mean())] * 2)
    idx = np.clip(np.searchsorted(qs, scores, side='right') - 1, 0, qs.size - 1)
    cnt = np.bincount(idx, minlength=qs.size).astype(np.float64)
    pos = np.bincount(idx, weights=labels, minlength=qs.size)
    keep = cnt > 0
    ys = np.clip(pava(pos[keep] / cnt[keep], cnt[keep]), 0, 1)
    ys = np.maximum.accumulate(ys)
    xs = qs[keep]
    if xs.size < 2:
        return np.array([0.0, 1.0]), np.array([float(labels.mean())] * 2)
    return xs, ys


def apply_isotonic(table, s):
    return np.interp(np.asarray(s, np.float64), table[0], table[1])


def brier(scores, labels):
    return float(np.mean((np.asarray(scores, np.float64) - labels) ** 2))


# ---------------------------------------------------------------- data
def preload(ds):
    lab, val, area = [], [], []
    for tid in ds.ids:
        t = ds.load(tid)
        lab.append((t['label'] > 0))
        val.append(t['valid'])
        area.append(t['meta']['pixel_area_m2'])
    return {'ids': ds.ids, 'label': lab, 'valid': val, 'area': np.array(area, np.float64)}


def probs_forest(ds):
    with (ROOT / 'results' / 'rf' / 'model.pkl').open('rb') as f:
        forest = pickle.load(f)['forest']
    out = []
    for tid in ds.ids:
        t = ds.load(tid)
        X = rf_features(t['opt'], t['sar'], t['valid'])
        out.append(forest.predict_proba(X.reshape(-1, X.shape[-1])).reshape(t['label'].shape))
    return out


def probs_gbdt(ds):
    with (ROOT / 'results' / 'gbdt' / 'model.pkl').open('rb') as f:
        model = pickle.load(f)['model']
    out = []
    for tid in ds.ids:
        t = ds.load(tid)
        X = rf_features(t['opt'], t['sar'], t['valid'])
        out.append(model.predict_proba(X.reshape(-1, X.shape[-1])).reshape(t['label'].shape))
    return out


def unet_dir():
    for cand in ('unet_b48', 'unet'):
        if (ROOT / 'results' / cand / 'model.pt').exists():
            return ROOT / 'results' / cand
    raise FileNotFoundError('no U-Net checkpoint')


def probs_unet(name, cache):
    ck = torch.load(unet_dir() / 'model.pt', map_location=DEVICE)
    model = UNet(base=ck['base']).to(DEVICE)
    model.load_state_dict(ck['state'])
    model.eval()
    data = load_split(name, cache)
    with torch.no_grad():
        _, p = epoch_pass(model, data, None, 8)
    return [p[i] for i in range(len(data['ds'].ids))]


# ---------------------------------------------------------------- fast scoring
def hist_pack(maps, pre):
    n = len(maps)
    P = np.zeros((n, NB))
    N = np.zeros((n, NB))
    for i, m in enumerate(maps):
        v = pre['valid'][i]
        y = pre['label'][i]
        s = m[v]
        P[i] = np.histogram(s[y[v]], bins=EDGES)[0]
        N[i] = np.histogram(s[~y[v]], bins=EDGES)[0]
    return P, N


def curve(P, N, area):
    """Metrics for every threshold 'water = score >= edge[k]', computed at once."""
    cumP = np.cumsum(P[:, ::-1], axis=1)[:, ::-1]
    cumN = np.cumsum(N[:, ::-1], axis=1)[:, ::-1]
    pos_tot = P.sum(1)
    TP, FP = cumP.sum(0), cumN.sum(0)
    FN = pos_tot.sum() - TP
    prec = TP / np.maximum(TP + FP, 1)
    rec = TP / np.maximum(TP + FN, 1)
    f1 = 2 * TP / np.maximum(2 * TP + FP + FN, 1)
    iou = TP / np.maximum(TP + FP + FN, 1)
    pred_area = ((cumP + cumN) * area[:, None]).sum(0) / 1e6
    true_area = (pos_tot * area).sum() / 1e6
    return {'edge': EDGES[:NB], 'tp': TP, 'fp': FP, 'fn': FN, 'precision': prec,
            'recall': rec, 'f1': f1, 'iou': iou, 'pred_area': pred_area,
            'true_area': true_area, 'pooled_rel': (pred_area - true_area) / true_area}


def pick(c, k):
    return {'iou': float(c['iou'][k]), 'f1': float(c['f1'][k]),
            'precision': float(c['precision'][k]), 'recall': float(c['recall'][k]),
            'pooled_rel': float(c['pooled_rel'][k]),
            'pred_area_km2': float(c['pred_area'][k]),
            'fp': int(c['fp'][k]), 'fn': int(c['fn'][k]),
            'fp_over_fn': float(c['fp'][k] / max(c['fn'][k], 1))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    val, test = FloodTiles('val'), FloodTiles('test')
    pv, pt = preload(val), preload(test)

    print('member inference on val ...', flush=True)
    mv = {'rf': probs_forest(val), 'gbdt': probs_gbdt(val), 'unet': probs_unet('val', cache)}
    print('member inference on test ...', flush=True)
    mt = {'rf': probs_forest(test), 'gbdt': probs_gbdt(test), 'unet': probs_unet('test', cache)}

    report, calib = {}, {}
    for n in NAMES:
        sv = np.concatenate([m[v] for m, v in zip(mv[n], pv['valid'])])
        yv = np.concatenate([l[v] for l, v in zip(pv['label'], pv['valid'])]).astype(np.float64)
        table = fit_isotonic(sv, yv)
        calib[n] = table
        st = np.concatenate([m[v] for m, v in zip(mt[n], pt['valid'])])
        yt = np.concatenate([l[v] for l, v in zip(pt['label'], pt['valid'])]).astype(np.float64)
        report[n] = {'brier_val_raw': brier(sv, yv),
                     'brier_val_cal': brier(np.interp(sv, *table), yv),
                     'brier_test_raw': brier(st, yt),
                     'brier_test_cal': brier(np.interp(st, *table), yt),
                     'knots': int(table[0].size),
                     'mean_score_val_raw': float(sv.mean()),
                     'observed_rate_val': float(yv.mean())}
        print(f'  {n}: Brier test {report[n]["brier_test_raw"]:.4f} -> '
              f'{report[n]["brier_test_cal"]:.4f}', flush=True)

    cv = {n: [apply_isotonic(calib[n], m) for m in mv[n]] for n in NAMES}
    ct = {n: [apply_isotonic(calib[n], m) for m in mt[n]] for n in NAMES}
    packs_v = {n: hist_pack(cv[n], pv) for n in NAMES}
    packs_t = {n: hist_pack(ct[n], pt) for n in NAMES}
    print('histograms ready', flush=True)

    best = None
    grid = np.arange(0, 1.01, 0.1)
    for w1 in grid:
        for w2 in grid:
            if w1 + w2 > 1 + 1e-9:
                continue
            w = (w1, w2, 1 - w1 - w2)
            if max(w) <= 0:
                continue
            P = sum(wi * packs_v[n][0] for wi, n in zip(w, NAMES))
            N = sum(wi * packs_v[n][1] for wi, n in zip(w, NAMES))
            c = curve(P, N, pv['area'])
            k = int(np.nanargmax(c['f1']))
            if best is None or c['f1'][k] > best['f1']:
                best = {'w': w, 'f1': float(c['f1'][k])}
    w = best['w']
    print(f'  weights (rf,gbdt,unet) = {tuple(float(round(x,2)) for x in w)}  '
          f'val F1 {best["f1"]:.4f}', flush=True)

    results = {}
    for n in NAMES:
        kv = int(np.nanargmax(curve(*packs_v[n], pv['area'])['f1']))
        thr_n = float(EDGES[kv])
        preds_n = {tid: ct[n][i] for i, tid in enumerate(test.ids)}
        rep_n = evaluate_predictions(preds_n, test, threshold=thr_n)
        an = rep_n['all']['area']
        results[f'{n}_calibrated'] = {
            'val_threshold': thr_n,
            'test': pick(curve(*packs_t[n], pt['area']), kv),
            'metrics_py': {'hard_rel': an['pooled_relative_error'],
                           'soft_rel': an['pooled_relative_error_soft'],
                           'abs_km2': an['sum_absolute_error_km2'],
                           'median_abs': an['median_absolute_relative_error'],
                           'median_abs_soft': an['median_absolute_relative_error_soft']}}

    PT = sum(wi * packs_t[n][0] for wi, n in zip(w, NAMES))
    NT = sum(wi * packs_t[n][1] for wi, n in zip(w, NAMES))
    PV = sum(wi * packs_v[n][0] for wi, n in zip(w, NAMES))
    NV = sum(wi * packs_v[n][1] for wi, n in zip(w, NAMES))
    cT, cV = curve(PT, NT, pt['area']), curve(PV, NV, pv['area'])
    kv = int(np.nanargmax(cV['f1']))
    thr = float(EDGES[kv])
    results['ensemble'] = {'weights': {n: float(x) for n, x in zip(NAMES, w)},
                           'val_threshold': thr, 'test': pick(cT, kv)}

    # honest per-tile view for the ensemble, through metrics.py (hard + soft area)
    blend = {}
    for i, tid in enumerate(test.ids):
        blend[tid] = sum(wi * ct[n][i] for wi, n in zip(w, NAMES))
    rep = evaluate_predictions(blend, test, threshold=thr)
    results['ensemble']['metrics_py'] = {
        'pixel': rep['all']['pixel'], 'area': rep['all']['area'],
        'lines': summary_lines(rep), 'flagged': rep['sensitivity']['flagged']}

    summary = {'protocol': {'calibration': 'isotonic fitted on val, applied to test',
                            'weights': 'grid on val (0.1 step)',
                            'threshold': 'val pooled F1',
                            'test_used_for_selection': False,
                            'scoring': f'per-tile histograms, {NB} bins'},
               'calibration': report, 'results': results}
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print('\n' + '\n'.join(results['ensemble']['metrics_py']['lines']))


if __name__ == '__main__':
    main()

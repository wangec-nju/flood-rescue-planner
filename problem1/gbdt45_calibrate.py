"""Calibrate the 45-feature model and measure its area error, like the other candidates.

Why this step decides the model choice: the raw 45-feature model has an unstable operating
point. Its F1-optimal threshold came out at 0.88, 0.36, 0.32, 0.20 and 0.48 across the five
folds. Class weighting plus 1600 boosting rounds pushes the scores to their extremes and the
scale shifts fold to fold, so one threshold cannot be carried anywhere -- which is presumably
why the upstream delivery pins 0.72 by hand instead.

Isotonic regression fitted out-of-fold fixes the scale. The question this script answers is the
one the model must pass before it can replace U-Net: after calibration, is the soft area
estimate (sum of p * pixel area) at least as good as +0.5% +/- 13.0%?

Threshold sweeps run on per-tile score histograms, so a sweep costs a cumsum rather than a pass
over 816 tiles.
"""
from pathlib import Path
import json

import numpy as np

from dataset import FloodTiles

ROOT = Path(__file__).resolve().parent
CV = ROOT / 'results' / 'gbdt45_cv'
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
NB = 200
EDGES = np.linspace(0, 1, NB + 1)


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


def apply_iso(table, s):
    return np.interp(np.asarray(s, np.float64), table[0], table[1])


# ---------------------------------------------------------------- scoring
def hist_pack(cal, data, ids):
    P = np.zeros((len(ids), NB))
    N = np.zeros((len(ids), NB))
    area = np.zeros(len(ids))
    true = np.zeros(len(ids))
    soft = np.zeros(len(ids))
    for i, t in enumerate(ids):
        y, v, a = data[t]
        p = cal[t]
        s = p[v]
        P[i] = np.histogram(s[y[v]], bins=EDGES)[0]
        N[i] = np.histogram(s[~y[v]], bins=EDGES)[0]
        area[i] = float(a[v][0])
        true[i] = float((y * a).sum())
        soft[i] = float((p * v * a).sum())
    return P, N, area, true, soft


def curve(P, N, area):
    cumP = np.cumsum(P[:, ::-1], axis=1)[:, ::-1]
    cumN = np.cumsum(N[:, ::-1], axis=1)[:, ::-1]
    pos_tot = P.sum(1)
    TP, FP = cumP.sum(0), cumN.sum(0)
    FN = pos_tot.sum() - TP
    f1 = 2 * TP / np.maximum(2 * TP + FP + FN, 1)
    iou = TP / np.maximum(TP + FP + FN, 1)
    hard_area = ((cumP + cumN) * area[:, None]).sum(0)
    return {'edge': EDGES[:NB], 'f1': f1, 'iou': iou, 'hard_area': hard_area,
            'TP': TP, 'FP': FP, 'FN': FN}


def main():
    ids = json.loads((CV / 'oof45_ids.json').read_text())
    prob = np.load(CV / 'oof45.npy')
    fold_of = {t: int(k) for k, v in FOLDS.items() for t in v}
    folds = np.array([fold_of[t] for t in ids])

    ds = FloodTiles(None)
    data = {}
    for t in ids:
        z = ds.load(t)
        meta = z['meta'] if isinstance(z['meta'], dict) else json.loads(str(z['meta']))
        a = np.full(z['label'].shape, float(meta['pixel_area_m2']), np.float32)
        data[t] = ((z['label'] > 0), z['valid'], a)

    rows = []
    print('=== 嵌套：每折的校准表与阈值只用另外四折 ===')
    for k in range(5):
        tr = [ids[i] for i in np.flatnonzero(folds != k)]
        te = [ids[i] for i in np.flatnonzero(folds == k)]

        sv = np.concatenate([prob[i][data[ids[i]][1]] for i in np.flatnonzero(folds != k)])
        yv = np.concatenate([data[ids[i]][0][data[ids[i]][1]]
                             for i in np.flatnonzero(folds != k)]).astype(np.float64)
        table = fit_isotonic(sv, yv)
        raw_mean = float(sv.mean())
        cal_mean = float(np.interp(sv, table[0], table[1]).mean())

        cal = {t: apply_iso(table, prob[i]) for i, t in enumerate(ids)}
        P, N, area, true, soft = hist_pack({t: cal[t] for t in tr}, data, tr)
        c = curve(P, N, area)
        j = int(np.nanargmax(c['f1']))
        thr = float(EDGES[j])

        # held-out fold, at that threshold
        Pt, Nt, areat, truet, softt = hist_pack({t: cal[t] for t in te}, data, te)
        ct = curve(Pt, Nt, areat)
        hard = float(ct['hard_area'][j])
        true_te = float(truet.sum())
        soft_te = float(softt.sum())
        rows.append({'fold': k, 'thr': thr, 'raw_mean_score': round(raw_mean, 3),
                     'cal_mean_score': round(cal_mean, 3),
                     'iou': float(ct['iou'][j]), 'f1': float(ct['f1'][j]),
                     'hard_rel': (hard - true_te) / max(true_te, 1e-9),
                     'soft_rel': (soft_te - true_te) / max(true_te, 1e-9),
                     'true_km2': true_te / 1e6, 'hard_km2': hard / 1e6,
                     'soft_km2': soft_te / 1e6})
        print(f"  fold {k}: 阈值 {thr:.2f}  分数均值 {raw_mean:.3f}->{cal_mean:.3f}  "
              f"IoU {ct['iou'][j]:.4f}  硬面积 {rows[-1]['hard_rel']:+.3f}  "
              f"软面积 {rows[-1]['soft_rel']:+.3f}", flush=True)

    a = lambda key: np.array([r[key] for r in rows])
    print()
    for key in ('iou', 'f1', 'hard_rel', 'soft_rel'):
        print(f'  {key:9s} 均值 {a(key).mean():+.4f}   标准差 {a(key).std(ddof=1):.4f}')

    summary = {'protocol': '45 features, no regional experts; isotonic fitted on the four '
                           'training folds out-of-fold; threshold by pooled F1 on those folds',
               'per_fold': rows,
               'iou_mean': float(a('iou').mean()), 'iou_sd': float(a('iou').std(ddof=1)),
               'hard_rel_mean': float(a('hard_rel').mean()),
               'hard_rel_sd': float(a('hard_rel').std(ddof=1)),
               'soft_rel_mean': float(a('soft_rel').mean()),
               'soft_rel_sd': float(a('soft_rel').std(ddof=1)),
               'thresholds': [r['thr'] for r in rows]}
    (CV / 'calibrated.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                        encoding='utf-8')

    print('\n=== 与 U-Net base48 对照 ===')
    print('  45 维+校准:  IoU %.4f ± %.4f  软面积 %+.3f ± %.3f'
          % (summary['iou_mean'], summary['iou_sd'],
             summary['soft_rel_mean'], summary['soft_rel_sd']))
    print('  U-Net      :  IoU 0.7514 ± 0.0882  硬面积 +0.005 ± 0.130')
    print('  阈值: %s   （校准前曾是 [0.88, 0.36, 0.32, 0.20, 0.48]）' % summary['thresholds'])


if __name__ == '__main__':
    main()

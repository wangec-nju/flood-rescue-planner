"""Nested evaluation of calibration and ensembling on out-of-fold probabilities.

CORRECTED VERSION. The previous one summed weighted per-model score histograms to obtain the
ensemble, which is wrong: the weighted sum of histograms is the distribution of a randomly
chosen member (a mixture), not the distribution of the weighted average of the scores. That
made the reported ensemble numbers -- IoU 0.7695 for the area-weighted blend, 0.725 for the
F1-weighted blend, 0.750 for the 50/50 blend, and the whole weight search -- meaningless.
This version blends the calibrated probabilities pixel by pixel and only then histograms and
scores them.

Protocol stays nested: for each fold, the isotonic tables, the ensemble weights and the
threshold are fitted on the four training folds only, and the held-out fold is scored once.
"""
from pathlib import Path
import itertools
import json
import numpy as np

from dataset import FloodTiles

ROOT = Path(__file__).resolve().parent
CV = ROOT / 'results' / 'cv5'
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
MEMBERS = ['rf', 'gbdt', 'unet']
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


def apply_iso(table, arr):
    return np.interp(arr, table[0], table[1]).astype(np.float32)


# ---------------------------------------------------------------- scoring
def hist_pack(maps, labels, masks):
    n = len(maps)
    P = np.zeros((n, NB))
    N = np.zeros((n, NB))
    for i in range(n):
        v = masks[i]
        y = labels[i]
        s = maps[i][v]
        P[i] = np.histogram(s[y[v]], bins=EDGES)[0]
        N[i] = np.histogram(s[~y[v]], bins=EDGES)[0]
    return P, N


def curve(P, N, area):
    cumP = np.cumsum(P[:, ::-1], axis=1)[:, ::-1]
    cumN = np.cumsum(N[:, ::-1], axis=1)[:, ::-1]
    pos_tot = P.sum(1)
    TP, FP = cumP.sum(0), cumN.sum(0)
    FN = pos_tot.sum() - TP
    f1 = 2 * TP / np.maximum(2 * TP + FP + FN, 1)
    iou = TP / np.maximum(TP + FP + FN, 1)
    prec = TP / np.maximum(TP + FP, 1)
    rec = TP / np.maximum(TP + FN, 1)
    pred_area = ((cumP + cumN) * area[:, None]).sum(0) / 1e6
    true_area = (pos_tot * area).sum() / 1e6
    return {'edge': EDGES[:NB], 'f1': f1, 'iou': iou, 'precision': prec, 'recall': rec,
            'pred_area': pred_area, 'true_area': true_area,
            'rel': (pred_area - true_area) / true_area, 'fp': FP, 'fn': FN}


def best_idx(c, criterion='f1'):
    if criterion == 'f1':
        return int(np.nanargmax(c['f1']))
    return int(np.nanargmin(np.abs(c['rel'])))


def pick_row(c, j):
    return {'thr': float(EDGES[j]), 'f1': float(c['f1'][j]), 'iou': float(c['iou'][j]),
            'precision': float(c['precision'][j]), 'recall': float(c['recall'][j]),
            'rel': float(c['rel'][j]),
            'abs_area': float(abs(c['pred_area'][j] - c['true_area']))}


def blend(maps, w):
    """True per-pixel weighted average of the calibrated probabilities."""
    out = w[0] * maps[0]
    for wi, m in zip(w[1:], maps[1:]):
        out = out + wi * m
    return out


def main():
    ids = json.loads((CV / 'oof_ids_unet.json').read_text())
    fold_of = {}
    for k, v in FOLDS.items():
        for t in v:
            fold_of[t] = int(k)
    folds_present = np.array([fold_of[t] for t in ids])
    ds = FloodTiles(None)

    labels, masks, areas = [], [], []
    for tid in ids:
        t = ds.load(tid)
        labels.append((t['label'] > 0))
        masks.append(t['valid'])
        areas.append(t['meta']['pixel_area_m2'])
    areas = np.array(areas, np.float64)

    raw = [np.load(CV / f'oof_{m}.npy') for m in MEMBERS]
    print(f'{len(ids)} OOF tiles | per fold {np.bincount(folds_present).tolist()}', flush=True)

    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.2), repeat=3)
            if abs(sum(w) - 1) < 1e-9]
    per_fold = []
    for k in range(5):
        tr_idx = np.flatnonzero(folds_present != k)
        te_idx = np.flatnonzero(folds_present == k)

        calib = []
        for m, arr in enumerate(raw):
            sv = np.concatenate([arr[i][masks[i]] for i in tr_idx])
            yv = np.concatenate([labels[i][masks[i]] for i in tr_idx]).astype(np.float64)
            calib.append(fit_isotonic(sv, yv))

        cal_all = [apply_iso(calib[m], raw[m]) for m in range(len(MEMBERS))]
        cal_tr = [cal_all[m][tr_idx] for m in range(len(MEMBERS))]
        cal_te = [cal_all[m][te_idx] for m in range(len(MEMBERS))]
        lab_tr = [labels[i] for i in tr_idx]
        msk_tr = [masks[i] for i in tr_idx]
        lab_te = [labels[i] for i in te_idx]
        msk_te = [masks[i] for i in te_idx]

        row = {'fold': k}
        for m, name in enumerate(MEMBERS):
            cV = curve(*hist_pack(cal_tr[m], lab_tr, msk_tr), areas[tr_idx])
            j = best_idx(cV, 'f1')
            cT = curve(*hist_pack(cal_te[m], lab_te, msk_te), areas[te_idx])
            row[name] = pick_row(cT, j)

        for crit in ('f1', 'area'):
            best = None
            for w in grid:
                cV = curve(*hist_pack(blend(cal_tr, w), lab_tr, msk_tr), areas[tr_idx])
                j = best_idx(cV, 'f1')
                score = cV['f1'][j] if crit == 'f1' else -abs(cV['rel'][j])
                if best is None or score > best[0]:
                    best = (score, w, j)
            _, w, j = best
            cT = curve(*hist_pack(blend(cal_te, w), lab_te, msk_te), areas[te_idx])
            row[f'ens_{crit}'] = pick_row(cT, j) | {
                'weights': dict(zip(MEMBERS, [float(x) for x in w]))}

        w5050 = (0.0, 0.5, 0.5)
        cV = curve(*hist_pack(blend(cal_tr, w5050), lab_tr, msk_tr), areas[tr_idx])
        j = best_idx(cV, 'f1')
        cT = curve(*hist_pack(blend(cal_te, w5050), lab_te, msk_te), areas[te_idx])
        row['gbdt_unet_5050'] = pick_row(cT, j)

        per_fold.append(row)
        print(f"  fold {k}: unet {row['unet']['iou']:.4f} | ens_area {row['ens_area']['iou']:.4f} "
              f"w={tuple(row['ens_area']['weights'].values())} | "
              f"50/50 {row['gbdt_unet_5050']['iou']:.4f}", flush=True)
        del cal_all, cal_tr, cal_te

    # pooled OOF: one calibration, one threshold, evaluated on the same data (optimistic)
    calib_all = []
    for m, arr in enumerate(raw):
        sv = np.concatenate([arr[i][masks[i]] for i in range(len(ids))])
        yv = np.concatenate([labels[i][masks[i]] for i in range(len(ids))]).astype(np.float64)
        calib_all.append(fit_isotonic(sv, yv))
    cal = [apply_iso(calib_all[m], raw[m]) for m in range(len(MEMBERS))]
    pooled = {}
    for m, name in enumerate(MEMBERS):
        c = curve(*hist_pack(cal[m], labels, masks), areas)
        j = best_idx(c, 'f1')
        pooled[name] = pick_row(c, j) | {'pred_area': float(c['pred_area'][j]),
                                         'true_area': float(c['true_area'])}
    best = None
    for w in grid:
        c = curve(*hist_pack(blend(cal, w), labels, masks), areas)
        j = best_idx(c, 'area')
        if best is None or -abs(c['rel'][j]) > best[0]:
            best = (-abs(c['rel'][j]), w, j, c)
    _, w_area, j_area, c_area = best
    pooled['ens_area_pooled'] = pick_row(c_area, j_area) | {
        'weights': dict(zip(MEMBERS, [float(x) for x in w_area])),
        'pred_area': float(c_area['pred_area'][j_area]),
        'true_area': float(c_area['true_area'][j_area])}
    c = curve(*hist_pack(blend(cal, (0.0, 0.5, 0.5)), labels, masks), areas)
    j = best_idx(c, 'f1')
    pooled['gbdt_unet_5050'] = pick_row(c, j) | {'pred_area': float(c['pred_area'][j]),
                                                 'true_area': float(c['true_area'])}

    keys = MEMBERS + ['ens_f1', 'ens_area', 'gbdt_unet_5050']

    def stats(key, field='iou'):
        v = [r[key][field] for r in per_fold]
        return {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)),
                'min': float(np.min(v)), 'max': float(np.max(v))}

    summary = {
        'protocol': {'folds': 'dataset_v2/folds5.json component_folds',
                     'calibration': 'isotonic on the four training folds',
                     'threshold': 'pooled F1 on the four training folds',
                     'weights': '0.2-step grid on the four training folds',
                     'ensemble': 'per-pixel weighted average of calibrated probabilities',
                     'n_tiles': len(ids),
                     'note': 'replaces an earlier version that summed score histograms '
                             'instead of blending probabilities; those numbers were invalid'},
        'per_fold': per_fold,
        'nested_mean_sd': {k: stats(k) for k in keys},
        'nested_area_error': {k: stats(k, 'rel') for k in keys},
        'pooled_oof': pooled,
    }
    (CV / 'cv_results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding='utf-8')

    print('\n=== nested 5-fold (mean +/- sd) ===')
    for k in keys:
        s = summary['nested_mean_sd'][k]
        a = summary['nested_area_error'][k]
        print(f'  {k:16s} IoU {s["mean"]:.4f} +/- {s["sd"]:.4f} (min {s["min"]:.4f})   '
              f'area {a["mean"]:+.3f} +/- {a["sd"]:.3f}')
    print('\n=== pooled OOF ===')
    for k, v in pooled.items():
        print(f'  {k:16s} IoU {v["iou"]:.4f}  F1 {v["f1"]:.4f}  area {v["rel"]:+.3f}')


if __name__ == '__main__':
    main()

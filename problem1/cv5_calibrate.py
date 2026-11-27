"""Nested evaluation of calibration and ensembling on out-of-fold probabilities.

The previous ensemble study fitted the isotonic table and the ensemble weights on val and
then reported test numbers. That left one real hole: the probabilities entering the
calibration had already been used to choose the calibration. Here every probability is
out-of-fold, and the protocol is nested so that the fold being scored never contributed to
either the calibration table or the threshold or the weights.

For each fold k:
    fit isotonic per member on OOF of folds != k
    choose weights (two criteria: pooled F1, and |pooled area error|) on folds != k
    choose threshold on folds != k
    score fold k
Report mean and standard deviation across the five folds, plus the pooled OOF numbers.

The question this answers: does any ensemble beat the best single member once both are
evaluated under the same honest protocol?
"""
from pathlib import Path
import itertools
import json
import numpy as np

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines

ROOT = Path(__file__).resolve().parent
CV = ROOT / 'results' / 'cv5'
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
MEMBERS = ['rf', 'gbdt', 'unet']
NB = 200
EDGES = np.linspace(0, 1, NB + 1)


# ---------------------------------------------------------------- isotonic (as in stage 6)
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


# ---------------------------------------------------------------- histogram scoring
def hist_pack(maps, labels, masks, areas):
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
            'rel': (pred_area - true_area) / true_area,
            'fp': FP, 'fn': FN}


def best_idx(c, criterion):
    if criterion == 'f1':
        return int(np.nanargmax(c['f1']))
    return int(np.nanargmin(np.abs(c['rel'])))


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

    raw = {m: np.load(CV / f'oof_{m}.npy') for m in MEMBERS}
    print(f'{len(ids)} OOF tiles | per fold {np.bincount(folds_present).tolist()}', flush=True)

    # ---- nested loop
    per_fold = []
    for k in range(5):
        tr = folds_present != k
        te = folds_present == k
        calib = {}
        for m in MEMBERS:
            sv = np.concatenate([raw[m][i][masks[i]] for i in np.flatnonzero(tr)])
            yv = np.concatenate([labels[i][masks[i]] for i in np.flatnonzero(tr)]).astype(np.float64)
            calib[m] = fit_isotonic(sv, yv)
        cal = {m: [apply_iso(calib[m], raw[m][i]) for i in range(len(ids))] for m in MEMBERS}
        packs = {m: hist_pack([cal[m][i] for i in np.flatnonzero(tr)],
                              [labels[i] for i in np.flatnonzero(tr)],
                              [masks[i] for i in np.flatnonzero(tr)], areas[tr]) for m in MEMBERS}
        packs_te = {m: hist_pack([cal[m][i] for i in np.flatnonzero(te)],
                                 [labels[i] for i in np.flatnonzero(te)],
                                 [masks[i] for i in np.flatnonzero(te)], areas[te]) for m in MEMBERS}

        row = {'fold': k}
        # single members
        for m in MEMBERS:
            cV = curve(*packs[m], areas[tr])
            j = best_idx(cV, 'f1')
            cT = curve(*packs_te[m], areas[te])
            row[m] = {'thr': float(EDGES[j]), 'f1': float(cT['f1'][j]),
                      'iou': float(cT['iou'][j]), 'precision': float(cT['precision'][j]),
                      'recall': float(cT['recall'][j]), 'rel': float(cT['rel'][j]),
                      'abs_area': float(abs(cT['pred_area'][j] - cT['true_area']))}
        # weight search on train folds, two criteria
        grid = [w for w in itertools.product(np.arange(0, 1.01, 0.2), repeat=3)
                if abs(sum(w) - 1) < 1e-9]
        for crit in ('f1', 'area'):
            best = None
            for w in grid:
                P = sum(wi * packs[m][0] for wi, m in zip(w, MEMBERS))
                N = sum(wi * packs[m][1] for wi, m in zip(w, MEMBERS))
                c = curve(P, N, areas[tr])
                j = best_idx(c, 'f1' if crit == 'f1' else 'area')
                score = c['f1'][j] if crit == 'f1' else -abs(c['rel'][j])
                if best is None or score > best[0]:
                    best = (score, w, j)
            _, w, j = best
            P = sum(wi * packs_te[m][0] for wi, m in zip(w, MEMBERS))
            N = sum(wi * packs_te[m][1] for wi, m in zip(w, MEMBERS))
            cT = curve(P, N, areas[te])
            row[f'ens_{crit}'] = {'weights': dict(zip(MEMBERS, [float(x) for x in w])),
                                  'thr': float(EDGES[j]), 'f1': float(cT['f1'][j]),
                                  'iou': float(cT['iou'][j]),
                                  'precision': float(cT['precision'][j]),
                                  'recall': float(cT['recall'][j]), 'rel': float(cT['rel'][j]),
                                  'abs_area': float(abs(cT['pred_area'][j] - cT['true_area']))}
        # the specific 50/50 blend that looked good on test last time
        w = (0.0, 0.5, 0.5)
        P = sum(wi * packs_te[m][0] for wi, m in zip(w, MEMBERS))
        N = sum(wi * packs_te[m][1] for wi, m in zip(w, MEMBERS))
        cT = curve(P, N, areas[te])
        cV = curve(sum(wi * packs[m][0] for wi, m in zip(w, MEMBERS)),
                   sum(wi * packs[m][1] for wi, m in zip(w, MEMBERS)), areas[tr])
        j = best_idx(cV, 'f1')
        row['gbdt_unet_5050'] = {'thr': float(EDGES[j]), 'f1': float(cT['f1'][j]),
                                 'iou': float(cT['iou'][j]),
                                 'precision': float(cT['precision'][j]),
                                 'recall': float(cT['recall'][j]), 'rel': float(cT['rel'][j]),
                                 'abs_area': float(abs(cT['pred_area'][j] - cT['true_area']))}
        per_fold.append(row)
        print(f'  fold {k} done: unet IoU {row["unet"]["iou"]:.4f} | '
              f'ens_f1 {row["ens_f1"]["iou"]:.4f} w={tuple(row["ens_f1"]["weights"].values())} | '
              f'50/50 {row["gbdt_unet_5050"]["iou"]:.4f}', flush=True)

    # ---- pooled OOF with a single calibration fitted on everything
    calib_all = {}
    for m in MEMBERS:
        sv = np.concatenate([raw[m][i][masks[i]] for i in range(len(ids))])
        yv = np.concatenate([labels[i][masks[i]] for i in range(len(ids))]).astype(np.float64)
        calib_all[m] = fit_isotonic(sv, yv)
    pooled = {}
    for m in MEMBERS:
        cal = [apply_iso(calib_all[m], raw[m][i]) for i in range(len(ids))]
        P, N = hist_pack(cal, labels, masks, areas)
        c = curve(P, N, areas)
        j = best_idx(c, 'f1')
        pooled[m] = {'thr': float(EDGES[j]), 'f1': float(c['f1'][j]), 'iou': float(c['iou'][j]),
                     'precision': float(c['precision'][j]), 'recall': float(c['recall'][j]),
                     'rel': float(c['rel'][j]),
                     'abs_area': float(abs(c['pred_area'][j] - c['true_area'])),
                     'pred_area': float(c['pred_area'][j]), 'true_area': float(c['true_area'])}
    # ensemble at the weights that won most often in the nested loop
    win = [tuple(sorted(r['ens_f1']['weights'].items())) for r in per_fold]
    modal = max(set(win), key=win.count)
    best_single = min(MEMBERS, key=lambda m: -float(np.mean([r[m]['iou'] for r in per_fold])))

    def stats(key, sub=None):
        v = [r[key]['iou'] for r in per_fold] if sub is None else [r[key][sub] for r in per_fold]
        return {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)),
                'min': float(np.min(v)), 'max': float(np.max(v))}

    summary = {
        'protocol': {'folds': 'results/cv5/folds5.json component_folds',
                     'calibration': 'isotonic fitted on the four training folds of each split',
                     'threshold': 'pooled F1 on the four training folds (nested)',
                     'weights': 'grid of 0.2 steps on the four training folds (nested)',
                     'n_tiles': len(ids)},
        'per_fold': per_fold,
        'nested_mean_sd': {k: stats(k) for k in MEMBERS + ['ens_f1', 'ens_area', 'gbdt_unet_5050']},
        'nested_area_error': {k: {'mean': float(np.mean([r[k]['rel'] for r in per_fold])),
                                  'sd': float(np.std([r[k]['rel'] for r in per_fold], ddof=1))}
                              for k in MEMBERS + ['ens_f1', 'ens_area', 'gbdt_unet_5050']},
        'pooled_oof': pooled,
        'modal_ensemble_weights': dict(modal),
        'best_single_member': best_single,
    }
    (CV / 'cv_results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding='utf-8')

    print('\n=== 五折嵌套评估（均值 ± 标准差，n=816）===')
    for k in MEMBERS + ['ens_f1', 'ens_area', 'gbdt_unet_5050']:
        s = summary['nested_mean_sd'][k]
        a = summary['nested_area_error'][k]
        print(f'  {k:16s} IoU {s["mean"]:.4f} ± {s["sd"]:.4f} '
              f'(min {s["min"]:.4f})  面积误差 {a["mean"]:+.3f} ± {a["sd"]:.3f}')
    print('\n=== 池化 OOF（单次校准+阈值）===')
    for m in MEMBERS:
        p = pooled[m]
        print(f'  {m:8s} IoU {p["iou"]:.4f}  F1 {p["f1"]:.4f}  面积误差 {p["rel"]:+.3f}  '
              f'预测 {p["pred_area"]:.1f} / 真值 {p["true_area"]:.1f} km2')
    print('\n最常见权重:', summary['modal_ensemble_weights'])
    print('最优单一模型:', best_single)


if __name__ == '__main__':
    main()

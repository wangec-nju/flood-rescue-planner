"""Problem 2: multi-source fusion evidence, intensity grading, and how area uncertainty
propagates into the grade.

Grading without an uncertainty statement is not usable: a tile sitting near a boundary gets a
different level depending on which side of the error bar it lands. So this builds a
honestly-calibrated out-of-fold probability map (each tile calibrated by a table fitted on the
other four folds), grades by inundated-area share, and then propagates the measured area
uncertainty into the grade.

Levels follow the problem statement: 一般 / 较强 / 强 / 极强.
Threshold sweeps run on per-tile score histograms so a sweep is a cumsum, not a pass over 816
tiles x 65k pixels.
"""
from pathlib import Path
import json

import numpy as np

from dataset import FloodTiles

ROOT = Path(__file__).resolve().parent
CV = ROOT / 'results' / 'gbdt45_cv'
OUT = ROOT / 'results' / 'q2_grading'
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
LEVELS = ['一般', '较强', '强', '极强']
CUTS = [2.0, 10.0, 30.0]        # inundated share of the tile, percent
SIGMA = 0.071                   # fold-to-fold sd of soft-area relative error (gbdt45_calibrate)
N_MC = 4000
NB = 200
EDGES = np.linspace(0, 1, NB + 1)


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


def level_of(share):
    return np.searchsorted(CUTS, np.asarray(share, float), side='right')


def main():
    ids = json.loads((CV / 'oof45_ids.json').read_text())
    raw = np.load(CV / 'oof45.npy')
    row = {t: i for i, t in enumerate(ids)}
    fold_of = {t: int(k) for k, v in FOLDS.items() for t in v}
    folds = np.array([fold_of[t] for t in ids])

    ds = FloodTiles(None)
    lab, val, apix, tile_km2 = {}, {}, {}, {}
    for t in ids:
        z = ds.load(t)
        meta = z['meta'] if isinstance(z['meta'], dict) else json.loads(str(z['meta']))
        a = float(meta['pixel_area_m2'])
        lab[t] = (z['label'] > 0) & z['valid']
        val[t] = z['valid']
        apix[t] = a
        tile_km2[t] = z['valid'].sum() * a / 1e6

    # ---- nested calibration + threshold, per fold
    cal = {}
    thr_used = {}
    for k in range(5):
        tr_idx = np.flatnonzero(folds != k)
        sv = np.concatenate([raw[i][val[ids[i]]] for i in tr_idx])
        yv = np.concatenate([lab[ids[i]][val[ids[i]]] for i in tr_idx]).astype(np.float64)
        table = fit_isotonic(sv, yv)

        # calibrate the training folds once, then sweep thresholds on histograms
        P = np.zeros((len(tr_idx), NB))
        N = np.zeros((len(tr_idx), NB))
        for j, i in enumerate(tr_idx):
            t = ids[i]
            c = np.interp(raw[i], table[0], table[1])
            s = c[val[t]]
            P[j] = np.histogram(s[lab[t][val[t]]], bins=EDGES)[0]
            N[j] = np.histogram(s[~lab[t][val[t]]], bins=EDGES)[0]
        cumP = np.cumsum(P[:, ::-1], axis=1)[:, ::-1].sum(0)
        cumN = np.cumsum(N[:, ::-1], axis=1)[:, ::-1].sum(0)
        pos_tot = P.sum()
        TP, FP = cumP, cumN
        FN = pos_tot - TP
        f1 = 2 * TP / np.maximum(2 * TP + FP + FN, 1)
        j_best = int(np.nanargmax(f1))
        thr_used[k] = float(EDGES[j_best])
        print(f'  fold {k}: 校准后阈值 {thr_used[k]:.2f}  (训练折 F1 {f1[j_best]:.4f})', flush=True)

        for i in np.flatnonzero(folds == k):
            t = ids[i]
            cal[t] = np.interp(raw[i], table[0], table[1]).astype(np.float32)

    # ---- per-tile areas
    rows = []
    for t in ids:
        p, v, a = cal[t], val[t], apix[t]
        thr = thr_used[fold_of[t]]
        soft = float((p * v).sum()) * a / 1e6
        hard = float(((p >= thr) & v).sum()) * a / 1e6
        true = float(lab[t].sum()) * a / 1e6
        rows.append({'id': t, 'fold': int(fold_of[t]), 'tile_km2': tile_km2[t],
                     'soft_km2': soft, 'hard_km2': hard, 'true_km2': true,
                     'soft_share_pct': 100 * soft / tile_km2[t],
                     'true_share_pct': 100 * true / tile_km2[t]})

    share = np.array([r['soft_share_pct'] for r in rows])
    truth = np.array([r['true_share_pct'] for r in rows])
    lv, lv_true = level_of(share), level_of(truth)

    print(f'\n=== 分级（淹没占比，边界 {CUTS}%）===')
    print(f'  瓦片 {len(rows)}  占比中位 {np.median(share):.2f}%  p90 {np.percentile(share,90):.2f}%')
    for i, name in enumerate(LEVELS):
        lo = 0 if i == 0 else CUTS[i - 1]
        hi = CUTS[i] if i < 3 else float('inf')
        print(f'  {name}: 模型 {int((lv==i).sum()):4d} 个 | 真值 {int((lv_true==i).sum()):4d} 个 '
              f'| 区间 [{lo}, {hi})%')

    conf = np.zeros((4, 4), int)
    for a_, b_ in zip(lv_true, lv):
        conf[a_, b_] += 1
    print('\n=== 等级混淆（行=真值，列=模型）===')
    print('         ' + ' '.join(f'{n:>6}' for n in LEVELS))
    for i, name in enumerate(LEVELS):
        print(f'  {name:>4}   ' + ' '.join(f'{conf[i,j]:6d}' for j in range(4)))
    acc = float(np.trace(conf) / conf.sum())
    over = int(conf[np.tril_indices(4, -1)].sum())
    under = int(conf[np.triu_indices(4, 1)].sum())
    print(f'  等级准确率 {acc:.3f}   判偏高 {over}   判偏低 {under}   完全不同档 {int(conf.sum()-np.trace(conf))}')

    # ---- uncertainty propagation
    rng = np.random.default_rng(0)
    z = rng.standard_normal((N_MC, len(rows)))
    shifted = share[None, :] * np.exp(z * SIGMA)
    lv_mc = level_of(shifted.ravel()).reshape(shifted.shape)
    p_change = (lv_mc != lv[None, :]).mean(0)
    p_up = (lv_mc > lv[None, :]).mean(0)
    print(f'\n=== 面积误差传播到等级（σ={SIGMA}，{N_MC} 次）===')
    print(f'  等级有 ≥5% 概率改变的瓦片: {int((p_change>0.05).sum())} / {len(rows)}'
          f' = {100*(p_change>0.05).mean():.1f}%')
    print(f'  等级有 ≥30% 概率改变的瓦片: {int((p_change>0.3).sum())}')
    print(f'  可能上调的平均概率 {p_up.mean():.3f}')

    for r, pc, pu in zip(rows, p_change, p_up):
        r['level'] = LEVELS[int(level_of(r['soft_share_pct']))]
        r['level_true'] = LEVELS[int(level_of(r['true_share_pct']))]
        r['p_grade_change'] = float(pc)
        r['p_grade_up'] = float(pu)

    print('\n=== 分级边界敏感性（固定边界 vs 收紧 vs 放宽）===')
    for cut in ([1, 5, 20], CUTS, [3, 15, 40]):
        l = np.searchsorted(cut, share, side='right')
        print(f'  边界 {str(cut):14s} 一般 {int((l==0).sum()):4d} 较强 {int((l==1).sum()):4d} '
              f'强 {int((l==2).sum()):4d} 极强 {int((l==3).sum()):4d}')

    summary = {'cuts_pct': CUTS, 'levels': LEVELS, 'sigma_used': SIGMA, 'n_mc': N_MC,
               'n_tiles': len(rows), 'thresholds_per_fold': thr_used,
               'share_median_pct': float(np.median(share)),
               'share_p90_pct': float(np.percentile(share, 90)),
               'level_counts_model': {LEVELS[i]: int((lv == i).sum()) for i in range(4)},
               'level_counts_truth': {LEVELS[i]: int((lv_true == i).sum()) for i in range(4)},
               'grade_accuracy': acc, 'n_grade_over': over, 'n_grade_under': under,
               'confusion_rows_truth_cols_model': conf.tolist(),
               'n_change_ge5pct': int((p_change > 0.05).sum()),
               'n_change_ge30pct': int((p_change > 0.3).sum()),
               'tiles': rows}
    (OUT / 'grading.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    draw(share, truth, lv, p_change)
    print(f'\n写入 {OUT}')


def draw(share, truth, lv, p_change):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(truth, bins=40, alpha=.6, label='truth', color='#0a84ff')
    ax[0].hist(share, bins=40, alpha=.6, label='model (soft)', color='#ff9f0a')
    for c in CUTS:
        ax[0].axvline(c, color='k', lw=.6, ls=':')
    ax[0].set_xlabel('inundated share of tile (%)')
    ax[0].set_ylabel('tiles')
    ax[0].legend(fontsize=8)
    ax[0].set_title('area share vs grading cuts', fontsize=9)

    for i in range(4):
        m = lv == i
        if m.any():
            ax[1].scatter(share[m], np.maximum(p_change[m], 1e-4), s=12, label=LEVELS[i])
    ax[1].set_xlabel('inundated share (%)')
    ax[1].set_ylabel('P(grade changes)')
    ax[1].set_yscale('log')
    ax[1].legend(fontsize=8)
    ax[1].set_title('grade instability vs area', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_grading.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()

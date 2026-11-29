"""Recompute Problem 1's error decomposition and Problem 2's grading on the primary model.

The primary model is now the 22-channel U-Net (five-fold OOF IoU 0.8166). The earlier Q/D table
and grading numbers were computed on the 45-feature tree model, so they no longer describe the
model the paper reports. This script reruns both on the U-Net's out-of-fold probabilities.

Two operating points are kept distinct on purpose:

  raw 0.5   the threshold the model was scored at, so the Q/D table matches the published
            IoU of 0.8166 and the two can be read together;
  calibrated the isotonic-mapped probability, fitted per fold on the other four folds, needed
            because the soft area sum(p * a) is only meaningful as a probability mass.

The soft area therefore uses the calibrated map while the hard area uses raw 0.5. Mixing them
silently would be exactly the trap the problem notes warn about, so both are reported side by
side with their own bias.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dataset import FloodTiles
from gbdt45_calibrate import fit_isotonic

ROOT = Path(__file__).resolve().parent
DIR = ROOT / 'results' / 'q2_unet22'
CV = ROOT / 'results' / 'gbdt45_cv'
OUT = ROOT / 'results' / 'q1_qd_unet22'
OUT.mkdir(parents=True, exist_ok=True)
EXT = next(ROOT.parent.glob('*扩展数据1*')) / '支撑材料' / 'work' / 'cache' / 'att1_ext_raw.npz'
NAMES = {10: '树', 20: '灌木', 30: '草', 40: '农田', 50: '建成区', 60: '裸地',
         70: '雪', 80: '水体', 90: '湿地', 95: '红树林', 100: '苔藓'}
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
LEVELS = ['一般', '较强', '强', '极强']
CUTS = [2.0, 10.0, 30.0]


def decompose(y, pred, a):
    tp = float((a * (pred & y)).sum()); fp = float((a * (pred & ~y)).sum())
    fn = float((a * (~pred & y)).sum())
    q, d = abs(fp - fn), 2 * min(fp, fn)
    return {'tp_km2': tp / 1e6, 'fp_km2': fp / 1e6, 'fn_km2': fn / 1e6,
            'true_km2': (tp + fn) / 1e6, 'pred_km2': (tp + fp) / 1e6,
            'bias_pct': 100 * (fp - fn) / max(tp + fn, 1e-9),
            'Q_km2': q / 1e6, 'D_km2': d / 1e6, 'total_err_km2': (fp + fn) / 1e6,
            'D_share_pct': 100 * d / max(q + d, 1e-9),
            'precision': tp / max(tp + fp, 1e-9), 'recall': tp / max(tp + fn, 1e-9)}


def main():
    ids = json.loads((DIR / 'oof_unet22_ids.json').read_text())
    prob = np.load(DIR / 'oof_unet22.npy')
    wc_all = np.load(EXT)['wc']
    idx = pd.read_csv(ROOT / 'dataset_v2' / 'index.csv', dtype={'id': str}).set_index('id')
    row_of = {t: i for i, t in enumerate(idx.index)}
    area = float(idx['pixel_area_m2'].median())
    fold_of = {t: int(k) for k, v in FOLDS.items() for t in v}

    ds = FloodTiles(None)
    lab, val, wc = {}, {}, {}
    for t in ids:
        z = ds.load(t)
        lab[t] = (z['label'] > 0)
        val[t] = z['valid']
        wc[t] = wc_all[row_of[t]].astype(int)

    # ---------------- nested calibration, per fold
    cal = {}
    for k in range(5):
        tr = [t for t in ids if fold_of[t] != k]
        sv = np.concatenate([prob[ids.index(t)][val[t]] for t in tr])
        yv = np.concatenate([lab[t][val[t]] for t in tr]).astype(np.float64)
        tab = fit_isotonic(sv, yv)
        for t in ids:
            if fold_of[t] == k:
                cal[t] = np.interp(prob[ids.index(t)], tab[0], tab[1]).astype(np.float32)

    # ---------------- stacked pixels
    ys, hs, ss, cs = [], [], [], []
    for t in ids:
        v = val[t]
        ys.append(lab[t][v]); hs.append((prob[ids.index(t)][v] >= 0.5)); ss.append(cal[t][v])
        cs.append(wc[t][v])
    y = np.concatenate(ys); hard = np.concatenate(hs); soft = np.concatenate(ss)
    c = np.concatenate(cs)

    print('=== 22 通道 U-Net：总体 Q/D（硬预测 @ 原始 0.5）===')
    r = decompose(y, hard, area)
    print(f'  真值 {r["true_km2"]:.2f} km2  预测 {r["pred_km2"]:.2f} km2  偏差 {r["bias_pct"]:+.1f}%')
    print(f'  Q {r["Q_km2"]:.2f}  D {r["D_km2"]:.2f}  Q+D {r["total_err_km2"]:.2f}  D 占比 {r["D_share_pct"]:.1f}%')
    soft_km2 = float((soft * area).sum()) / 1e6
    soft_bias = 100 * (soft_km2 - r['true_km2']) / max(r['true_km2'], 1e-9)
    print(f'  校准后软面积 {soft_km2:.2f} km2  偏差 {soft_bias:+.1f}%')

    print('\n=== 按土地覆盖分层（硬预测）===')
    rows = []
    for cls in sorted(set(np.unique(c).tolist())):
        m = c == cls
        if m.sum() < 1000:
            continue
        rr = decompose(y[m], hard[m], area)
        rr['class'] = NAMES.get(cls, str(cls))
        rr['pixels_pct'] = 100 * m.sum() / m.size
        rows.append(rr)
    rows.sort(key=lambda z: -z['D_km2'])
    print('  地类   像元%  真值km2  FP    FN    偏差     Q     D   精确率 召回率 占D')
    for rr in rows:
        print('  %-6s %5.1f %6.2f %5.2f %5.2f %+6.1f%% %5.2f %5.2f  %5.3f %5.3f %5.1f%%'
              % (rr['class'], rr['pixels_pct'], rr['true_km2'], rr['fp_km2'], rr['fn_km2'],
                 rr['bias_pct'], rr['Q_km2'], rr['D_km2'], rr['precision'], rr['recall'],
                 100 * rr['D_km2'] / max(sum(x['D_km2'] for x in rows), 1e-9)))
    tot = sum(x['D_km2'] for x in rows)
    print(f'  合计 D {tot:.2f} km2，前三类占 {100*sum(x["D_km2"] for x in rows[:3])/max(tot,1e-9):.1f}%')

    # ---------------- grading
    print('\n=== 分级（边界 %s%%），三种面积口径 ===' % CUTS)
    tiles = []
    for t in ids:
        v = val[t]
        a = float(idx.loc[t, 'pixel_area_m2'])
        S = v.sum() * a / 1e6
        tiles.append({'id': t, 'tile_km2': S,
                      'soft_km2': float((cal[t] * v).sum()) * a / 1e6,
                      'hard_km2': float(((prob[ids.index(t)] >= 0.5) & v).sum()) * a / 1e6,
                      'true_km2': float((lab[t] & v).sum()) * a / 1e6})
    soft_sh = np.array([100 * x['soft_km2'] / x['tile_km2'] for x in tiles])
    hard_sh = np.array([100 * x['hard_km2'] / x['tile_km2'] for x in tiles])
    true_sh = np.array([100 * x['true_km2'] / x['tile_km2'] for x in tiles])
    bg = float(np.median(soft_sh[true_sh == 0])) if (true_sh == 0).any() else 0.0
    lv = lambda v: np.searchsorted(CUTS, v, side='right')
    grades = {}
    for name, sh in (('soft', soft_sh), ('soft_minus_bg', np.maximum(0, soft_sh - bg)),
                     ('hard', hard_sh)):
        l, lt = lv(sh), lv(true_sh)
        rec = [float((l[lt == i] == i).mean()) if (lt == i).any() else 0.0 for i in range(4)]
        grades[name] = {'accuracy': float((l == lt).mean()), 'balanced_recall': float(np.mean(rec)),
                        'per_class_recall': [round(x, 3) for x in rec],
                        'counts': [int((l == i).sum()) for i in range(4)]}
        print(f'  {name:14s} 准确率 {grades[name]["accuracy"]:.3f}  '
              f'宏召回 {grades[name]["balanced_recall"]:.3f}  '
              f'各类 {[round(x,2) for x in rec]}  计数 {grades[name]["counts"]}')
    print(f'  背景质量（真值为 0 的瓦片软占比中位）{bg:.2f} pp')
    print(f'  真值各级计数 {[int((lv(true_sh)==i).sum()) for i in range(4)]}')

    (OUT / 'qd_unet22.json').write_text(json.dumps(
        {'overall': r, 'soft_area_km2': soft_km2, 'soft_bias_pct': soft_bias,
         'by_class': rows, 'grading': grades, 'background_pp': bg,
         'cuts_pct': CUTS, 'levels': LEVELS,
         'tiles': tiles}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

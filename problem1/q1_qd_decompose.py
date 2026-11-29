"""Problem 1's real deliverable: where the error actually lives.

The problem notes warn against a specific trap -- reporting only the total-area error makes the
model look accurate even when it is not, because false positives and false negatives cancel. A
model can have +0.2% area bias while several square kilometres sit in the wrong place.

So this decomposes the pixel error the standard way:

    Q (quantity)   = |FP - FN|        area wrong in total
    D (allocation) = 2 * min(FP, FN)  area assigned to the wrong place
    Q + D          = FP + FN          the whole error, no cancellation

and then stratifies both by WorldCover class. The per-class D ranking is the failure list that
Problem 2 is supposed to answer: it says which land covers the fusion step has to fix.

Threshold is the pooled out-of-fold F1 optimum, matching the earlier probes, and the same
protocol is applied to U-Net so the comparison is like for like.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CV5 = ROOT / 'results' / 'cv5'
CV45 = ROOT / 'results' / 'gbdt45_cv'
OUT = ROOT / 'results' / 'q1_qd'
OUT.mkdir(parents=True, exist_ok=True)
EXT = next(ROOT.parent.glob('*扩展数据1*')) / '支撑材料' / 'work' / 'cache' / 'att1_ext_raw.npz'

# which model supplies the stratified table: '45feat' (5-channel tree) or 'unet' (8-channel U-Net)
PRIMARY = sys.argv[1] if len(sys.argv) > 1 else '45feat'

NAMES = {10: '树', 20: '灌木', 30: '草', 40: '农田', 50: '建成区', 60: '裸地',
         70: '雪', 80: '水体', 90: '湿地', 95: '红树林', 100: '苔藓'}


from gbdt45_calibrate import fit_isotonic as calib_table


def best_thr(y, p, a):
    best = None
    for t in np.arange(0.10, 0.92, 0.02):
        pred = p >= t
        fp = float((a * (pred & ~y)).sum()); fn = float((a * (~pred & y)).sum())
        tp = float((a * (pred & y)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        if best is None or f1 > best[1]:
            best = (float(t), f1)
    return best[0]


def gather(prob, ids, wc_all, row_of):
    """Stack the pixels once: label, probability, area, land cover."""
    ys, ps, cs = [], [], []
    for i, t in enumerate(ids):
        z = np.load(ROOT / 'dataset_v2' / 'tiles' / f'{t}.npz')
        v = z['valid']
        ys.append(z['label'][v] > 0)
        ps.append(prob[i][v])
        cs.append(wc_all[row_of[t]][v].astype(int))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(cs)


def decompose(y, pred, a):
    tp = float((a * (pred & y)).sum()); fp = float((a * (pred & ~y)).sum())
    fn = float((a * (~pred & y)).sum())
    q = abs(fp - fn)
    d = 2 * min(fp, fn)
    return {'tp_km2': tp / 1e6, 'fp_km2': fp / 1e6, 'fn_km2': fn / 1e6,
            'true_km2': (tp + fn) / 1e6, 'pred_km2': (tp + fp) / 1e6,
            'bias_km2': (fp - fn) / 1e6, 'bias_pct': 100 * (fp - fn) / max(tp + fn, 1e-9),
            'Q_km2': q / 1e6, 'D_km2': d / 1e6,
            'total_err_km2': (fp + fn) / 1e6,
            'Q_share_pct': 100 * q / max(q + d, 1e-9),
            'D_share_pct': 100 * d / max(q + d, 1e-9),
            'precision': tp / max(tp + fp, 1e-9), 'recall': tp / max(tp + fn, 1e-9)}


def main():
    wc_all = np.load(EXT)['wc']
    idx = pd.read_csv(ROOT / 'dataset_v2' / 'index.csv', dtype={'id': str}).set_index('id')
    row_of = {t: i for i, t in enumerate(idx.index)}
    area = float(idx['pixel_area_m2'].median())

    models = {}
    # primary: 45 features + isotonic
    ids45 = json.loads((CV45 / 'oof45_ids.json').read_text())
    raw45 = np.load(CV45 / 'oof45.npy')
    y45, p45, c45 = gather(raw45, ids45, wc_all, row_of)
    tab = calib_table(p45, y45.astype(np.float64))
    p45c = np.interp(p45, tab[0], tab[1])
    models['45feat'] = (y45, p45c, c45)
    # comparison: U-Net
    idsu = json.loads((CV5 / 'oof_ids_unet.json').read_text())
    rawu = np.load(CV5 / 'oof_unet.npy')
    yu, pu, cu = gather(rawu, idsu, wc_all, row_of)
    models['unet'] = (yu, pu, cu)
    assert np.array_equal(y45, yu), 'label stacks differ'

    report = {}
    print('=== 总体 Q/D 分解（面积按真实像元面积 %.3f m2）===' % area)
    print('  模型      真值km2  预测km2   偏差      Q(总量)  D(错位)   Q+D     D 占比')
    for name, (y, p, c) in models.items():
        thr = best_thr(y, p, area)
        pred = p >= thr
        r = decompose(y, pred, area)
        r['threshold'] = thr
        report[name] = r
        print('  %-8s %7.2f  %7.2f  %+6.1f%%  %6.2f  %6.2f  %6.2f  %5.1f%%'
              % (name, r['true_km2'], r['pred_km2'], r['bias_pct'],
                 r['Q_km2'], r['D_km2'], r['total_err_km2'], r['D_share_pct']))

    print('\n=== 按土地覆盖分层（{PRIMARY}）===')
    y, p, c = models[PRIMARY]
    thr = report[PRIMARY]['threshold']
    pred = p >= thr
    rows = []
    for cls in sorted(set(np.unique(c).tolist())):
        m = c == cls
        if m.sum() < 1000:
            continue
        r = decompose(y[m], pred[m], area)
        r['class'] = NAMES.get(cls, str(cls))
        r['pixels_pct'] = 100 * m.sum() / m.size
        rows.append(r)
    rows.sort(key=lambda r: -r['D_km2'])
    print('  地类    像元%  真值km2  FP     FN     偏差      Q      D    精确率 召回率  占D')
    for r in rows:
        print('  %-6s %5.1f  %6.2f  %5.2f  %5.2f  %+6.1f%%  %5.2f  %5.2f  %5.3f  %5.3f  %5.1f%%'
              % (r['class'], r['pixels_pct'], r['true_km2'], r['fp_km2'], r['fn_km2'],
                 r['bias_pct'], r['Q_km2'], r['D_km2'], r['precision'], r['recall'],
                 100 * r['D_km2'] / max(sum(x['D_km2'] for x in rows), 1e-9)))

    tot_d = sum(r['D_km2'] for r in rows)
    print(f'\n  错位误差合计 {tot_d:.2f} km2；其中最大的三类占 '
          f'{100*sum(r["D_km2"] for r in rows[:3])/max(tot_d,1e-9):.1f}%')
    fn_rows = sorted(rows, key=lambda r: -r['fn_km2'])
    print(f'  漏检最多：' + '、'.join(f"{r['class']} {r['fn_km2']:.2f}" for r in fn_rows[:3]))
    fp_rows = sorted(rows, key=lambda r: -r['fp_km2'])
    print(f'  误检最多：' + '、'.join(f"{r['class']} {r['fp_km2']:.2f}" for r in fp_rows[:3]))

    (OUT / f'qd_{PRIMARY}.json').write_text(json.dumps(
        {'pixel_area_m2': area,
         'note': 'Q = |FP-FN| 总量误差; D = 2*min(FP,FN) 错位误差; Q+D = FP+FN',
         'overall': report, 'by_class': rows}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

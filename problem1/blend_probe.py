"""Probe: does isotic calibration actually fix the soft (probability-mass) area?

The ensemble weight search collapsed onto the GBDT alone, so this asks the narrower but
more important question separately: for each calibrated member, what do the hard and soft
area errors look like, and does a forced GBDT+U-Net blend help?

Note that isotonic regression is monotone, so it cannot change IoU or F1 at the optimal
threshold -- it only re-scales the scores. Its measurable benefit can therefore appear
only in the soft area, which is what this script reports.
"""
from pathlib import Path
import json
import numpy as np

from dataset import FloodTiles
from metrics import evaluate_predictions
import ensemble_calibration as E
from rf_model import HistForest      # pickle 需要在 __main__ 可见
from gbdt_model import HistGBDT
from unet_model import DEVICE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'ensemble'


def main():
    val, test = FloodTiles('val'), FloodTiles('test')
    pv = E.preload(val)
    cache = {}
    mv = {'rf': E.probs_forest(val), 'gbdt': E.probs_gbdt(val), 'unet': E.probs_unet('val', cache)}
    mt = {'rf': E.probs_forest(test), 'gbdt': E.probs_gbdt(test), 'unet': E.probs_unet('test', cache)}

    calib = {}
    for n in E.NAMES:
        sv = np.concatenate([m[v] for m, v in zip(mv[n], pv['valid'])])
        yv = np.concatenate([l[v] for l, v in zip(pv['label'], pv['valid'])]).astype(np.float64)
        calib[n] = E.fit_isotonic(sv, yv)
    cv = {n: [E.apply_isotonic(calib[n], m) for m in mv[n]] for n in E.NAMES}
    ct = {n: [E.apply_isotonic(calib[n], m) for m in mt[n]] for n in E.NAMES}

    pv_pre = E.preload(val)
    pt = E.preload(test)
    packs_v = {n: E.hist_pack(cv[n], pv_pre) for n in E.NAMES}
    packs_t = {n: E.hist_pack(ct[n], pt) for n in E.NAMES}

    rows = {}
    for n in E.NAMES:
        cV = E.curve(*packs_v[n], pv_pre['area'])
        kv = int(np.nanargmax(cV['f1']))
        thr = float(E.EDGES[kv])
        preds = {tid: ct[n][i] for i, tid in enumerate(test.ids)}
        rep = evaluate_predictions(preds, test, threshold=thr)
        a = rep['all']['area']
        rows[n] = {'thr': thr,
                   'iou': rep['all']['pixel']['iou'],
                   'f1': rep['all']['pixel']['f1'],
                   'precision': rep['all']['pixel']['precision'],
                   'recall': rep['all']['pixel']['recall'],
                   'hard_rel': a['pooled_relative_error'],
                   'soft_rel': a['pooled_relative_error_soft'],
                   'abs_km2': a['sum_absolute_error_km2'],
                   'median_abs': a['median_absolute_relative_error'],
                   'median_abs_soft': a['median_absolute_relative_error_soft'],
                   'fp_over_fn': rep['all']['pixel']['fp'] / max(rep['all']['pixel']['fn'], 1),
                   'val_f1': float(cV['f1'][kv]), 'val_pooled_rel': float(cV['pooled_rel'][kv])}

    blends = {'gbdt+unet 50/50': {'gbdt': 0.5, 'unet': 0.5},
              'gbdt+unet 70/30': {'gbdt': 0.7, 'unet': 0.3},
              'all three equal': {'rf': 1 / 3, 'gbdt': 1 / 3, 'unet': 1 / 3}}
    for name, w in blends.items():
        PV = sum(wi * packs_v[n][0] for n, wi in w.items())
        NV = sum(wi * packs_v[n][1] for n, wi in w.items())
        PT = sum(wi * packs_t[n][0] for n, wi in w.items())
        NT = sum(wi * packs_t[n][1] for n, wi in w.items())
        cV, cT = E.curve(PV, NV, pv_pre['area']), E.curve(PT, NT, pt['area'])
        kv = int(np.nanargmax(cV['f1']))
        thr = float(E.EDGES[kv])
        preds = {}
        for i, tid in enumerate(test.ids):
            preds[tid] = sum(wi * ct[n][i] for n, wi in w.items())
        rep = evaluate_predictions(preds, test, threshold=thr)
        a = rep['all']['area']
        rows[name] = {'thr': thr, 'weights': w,
                      'iou': rep['all']['pixel']['iou'], 'f1': rep['all']['pixel']['f1'],
                      'precision': rep['all']['pixel']['precision'],
                      'recall': rep['all']['pixel']['recall'],
                      'hard_rel': a['pooled_relative_error'],
                      'soft_rel': a['pooled_relative_error_soft'],
                      'abs_km2': a['sum_absolute_error_km2'],
                      'median_abs': a['median_absolute_relative_error'],
                      'median_abs_soft': a['median_absolute_relative_error_soft'],
                      'fp_over_fn': rep['all']['pixel']['fp'] / max(rep['all']['pixel']['fn'], 1),
                   'val_f1': float(cV['f1'][kv]), 'val_pooled_rel': float(cV['pooled_rel'][kv])}

    prev = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    prev['soft_area_probe'] = rows
    (OUT / 'results.json').write_text(json.dumps(prev, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

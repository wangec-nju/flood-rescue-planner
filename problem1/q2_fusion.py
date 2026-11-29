"""Problem 2, first half: does fusing optical with SAR actually help?

The problem asks for a multi-source fusion model, so the claim has to be measured rather than
asserted. Three models are trained on the same five-fold-free fixed split (train 646 / val 132 /
test 130) with everything else identical, and differ only in which channels their features come
from:

    fusion   4 optical + SAR          -> 45 features
    optical  4 optical channels only  -> 36 features
    sar      SAR channel only         ->  9 features

Feature count is 5 + 8 * n_channels because the neighbourhood block is 4 windows x 2 statistics
per channel. Threshold is chosen on val by pooled pixel F1 and applied once to test.
"""
from pathlib import Path
import json

import numpy as np
import lightgbm as lgb
from scipy.ndimage import uniform_filter

from dataset import FloodTiles

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'q2_fusion'
OUT.mkdir(parents=True, exist_ok=True)
WINDOWS = (3, 7, 15, 31)
PER_TILE = 300
PARAMS = dict(objective='binary', num_leaves=255, learning_rate=0.05, n_estimators=800,
              min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, n_jobs=24, verbose=-1, random_state=0)
CONFIGS = {'fusion': (0, 1, 2, 3, 4), 'optical': (0, 1, 2, 3), 'sar': (4,)}


def local_stats(x, mask, size):
    w = uniform_filter(mask.astype(np.float32), size=size, mode='nearest')
    s = uniform_filter(np.where(mask, x, 0.0), size=size, mode='nearest')
    s2 = uniform_filter(np.where(mask, x * x, 0.0), size=size, mode='nearest')
    m = s / np.maximum(w, 1e-8)
    v = np.maximum(s2 / np.maximum(w, 1e-8) - m * m, 0.0)
    return m, np.sqrt(v)


def build(t, channels):
    x = np.concatenate([np.moveaxis(t['opt'].astype(np.float32), -1, 0),
                        t['sar'][None].astype(np.float32)], 0)[list(channels)]
    mask = t['valid']
    feats = [x]
    for size in WINDOWS:
        for ch in x:
            m, s = local_stats(ch, mask, size)
            feats += [m[None], s[None]]
    return np.concatenate(feats, 0).astype(np.float32)


def sample(ids, ds, rng, channels):
    Xs, ys = [], []
    for tid in ids:
        t = ds.load(tid)
        f = build(t, channels)
        flat = f.reshape(f.shape[0], -1).T
        m = t['valid'].ravel()
        idx = np.flatnonzero(m)
        if idx.size > PER_TILE:
            idx = rng.choice(idx, PER_TILE, replace=False)
        Xs.append(flat[idx])
        ys.append(t['label'].ravel()[idx].astype(np.float32))
    return np.concatenate(Xs), np.concatenate(ys)


def predict(model, ids, ds, channels):
    out = {}
    for tid in ids:
        t = ds.load(tid)
        f = build(t, channels)
        out[tid] = model.predict_proba(f.reshape(f.shape[0], -1).T)[:, 1].reshape(
            t['label'].shape).astype(np.float32)
    return out


def evaluate(probs, ids, ds, thr):
    tp = fp = fn = 0
    soft = hard = true = 0.0
    for tid in ids:
        t = ds.load(tid)
        meta = t['meta'] if isinstance(t['meta'], dict) else json.loads(str(t['meta']))
        a = float(meta['pixel_area_m2'])
        y = (t['label'] > 0) & t['valid']
        p = probs[tid]
        pred = (p >= thr) & t['valid']
        tp += int((pred & y).sum()); fp += int((pred & ~y).sum()); fn += int((~pred & y).sum())
        soft += float((p * t['valid']).sum()) * a
        hard += float(pred.sum()) * a
        true += float(y.sum()) * a
    return {'iou': tp / max(tp + fp + fn, 1), 'f1': 2 * tp / max(2 * tp + fp + fn, 1),
            'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
            'soft_rel': (soft - true) / max(true, 1e-9),
            'hard_rel': (hard - true) / max(true, 1e-9),
            'true_km2': true / 1e6}


def best_thr(probs, ids, ds):
    best = None
    for thr in np.arange(0.10, 0.93, 0.05):
        m = evaluate(probs, ids, ds, float(thr))
        if best is None or m['f1'] > best[1]['f1']:
            best = (float(thr), m)
    return best


def main():
    ds = FloodTiles(None)
    tr, va, te = FloodTiles('train'), FloodTiles('val'), FloodTiles('test')
    rows = []
    for name, chans in CONFIGS.items():
        rng = np.random.default_rng(0)
        print(f'{name}: {len(chans)} 通道 ...', flush=True)
        X, y = sample(tr.ids, ds, rng, chans)
        pos = float(y.mean())
        w = np.where(y > 0, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(X, y, sample_weight=w)
        pv = predict(model, va.ids, ds, chans)
        thr, mv = best_thr(pv, va.ids, ds)
        pt = predict(model, te.ids, ds, chans)
        mt = evaluate(pt, te.ids, ds, thr)
        rows.append({'config': name, 'channels': len(chans),
                     'features': 5 * len(chans) // 5 + 8 * len(chans),
                     'train_rows': int(len(y)), 'threshold': thr,
                     'val_f1': mv['f1'], **{f'test_{k}': v for k, v in mt.items()}})
        print(f"  特征 {8*len(chans)+len(chans)}, 阈值 {thr:.2f}, "
              f"test IoU {mt['iou']:.4f}, F1 {mt['f1']:.4f}, "
              f"软面积 {mt['soft_rel']:+.3f}", flush=True)

    (OUT / 'fusion.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('\n=== 多源融合消融（test 130 瓦片）===')
    print('  配置     通道  特征  Precision  Recall     F1     IoU   软面积')
    for r in rows:
        print(f"  {r['config']:8s} {r['channels']:4d} {r['features']:5d}   "
              f"{r['test_precision']:.4f}  {r['test_recall']:.4f}  {r['test_f1']:.4f}  "
              f"{r['test_iou']:.4f}  {r['test_soft_rel']:+.3f}")


if __name__ == '__main__':
    main()

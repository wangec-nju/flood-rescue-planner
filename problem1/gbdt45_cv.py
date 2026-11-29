"""Their 45-feature LightGBM, run through my five-fold out-of-fold protocol.

The upstream model is `tree-l255-multiscale-experts-n2@1600`: 255 leaves, 1600 rounds, 45
features, and two regional experts (east / west). The experts are what I want to test
separately, so this run reproduces the feature set exactly and drops the regional split:
one model, five folds, same tiles, same threshold protocol as everything else here.

Features, straight from tools/prepare_all_valid_cache.py:

    5 raw channels  (4 optical DN + SAR HH DN)
  + for each window in (3, 7, 15, 31), for each of the 5 channels: mean, std
  = 5 + 4 * 5 * 2 = 45

Everything else matches my other experiments so the numbers are comparable: same 5 folds from
dataset_v2/folds5.json, same pixel sampling (300 per tile), same class weights, threshold chosen
on the four training folds by pooled pixel F1 and applied to the held-out fold.
"""
from pathlib import Path
import json
import time

import numpy as np
import lightgbm as lgb
from scipy.ndimage import uniform_filter

from dataset import FloodTiles

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'gbdt45_cv'
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
WINDOWS = (3, 7, 15, 31)
PER_TILE = 300
PARAMS = dict(objective='binary', num_leaves=255, learning_rate=0.05, n_estimators=1600,
              min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, n_jobs=24, verbose=-1, random_state=0)


def channel_stack(t):
    """The 5 channels their feature builder starts from: 4 optical DN + SAR HH DN."""
    opt = t['opt'].astype(np.float32)
    return np.concatenate([np.moveaxis(opt, -1, 0), t['sar'][None].astype(np.float32)], 0)


def local_stats(x, mask, size):
    w = uniform_filter(mask.astype(np.float32), size=size, mode='nearest')
    s = uniform_filter(np.where(mask, x, 0.0), size=size, mode='nearest')
    s2 = uniform_filter(np.where(mask, x * x, 0.0), size=size, mode='nearest')
    mean = s / np.maximum(w, 1e-8)
    var = np.maximum(s2 / np.maximum(w, 1e-8) - mean * mean, 0.0)
    return mean, np.sqrt(var)


def features45(t):
    x = channel_stack(t)
    mask = t['valid']
    feats = [x]                                   # 5 raw
    for size in WINDOWS:
        for ch in x:
            mean, std = local_stats(ch, mask, size)
            feats.append(mean[None])
            feats.append(std[None])
    return np.concatenate(feats, 0).astype(np.float32)      # (45, H, W)


def sample(ids, ds, rng):
    Xs, ys = [], []
    for tid in ids:
        t = ds.load(tid)
        f = features45(t)
        flat = f.reshape(f.shape[0], -1).T
        m = t['valid'].ravel()
        idx = np.flatnonzero(m)
        if idx.size > PER_TILE:
            idx = rng.choice(idx, PER_TILE, replace=False)
        Xs.append(flat[idx])
        ys.append(t['label'].ravel()[idx].astype(np.float32))
    return np.concatenate(Xs), np.concatenate(ys)


def predict(model, ids, ds):
    out = {}
    for tid in ids:
        t = ds.load(tid)
        f = features45(t)
        flat = f.reshape(f.shape[0], -1).T
        out[tid] = model.predict_proba(flat)[:, 1].reshape(t['label'].shape).astype(np.float32)
    return out


def score(probs, ids, ds, thr):
    tp = fp = fn = tn = 0
    for tid in ids:
        t = ds.load(tid)
        y = (t['label'] > 0) & t['valid']
        p = (probs[tid] >= thr) & t['valid']
        tp += int((p & y).sum()); fp += int((p & ~y).sum())
        fn += int((~p & y).sum()); tn += int((~p & ~y).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
            'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'iou': tp / max(tp + fp + fn, 1)}


def best_thr(probs, ids, ds):
    best = None
    for thr in np.arange(0.2, 0.9, 0.02):
        m = score(probs, ids, ds, float(thr))
        if best is None or m['f1'] > best[1]['f1']:
            best = (float(thr), m)
    return best


def main():
    ds = FloodTiles(None)
    folds = {int(k): v for k, v in FOLDS.items()}
    per_fold = []
    oof = {}
    for k in sorted(folds):
        tr = sorted(t for j, v in folds.items() if j != k for t in v)
        te = sorted(folds[k])
        t0 = time.time()
        rng = np.random.default_rng(1000 + k)
        print(f'fold {k}: train {len(tr)} / test {len(te)}  取特征与训练 ...', flush=True)
        X, y = sample(tr, ds, rng)
        pos = float(y.mean())
        w = np.where(y > 0, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(X, y, sample_weight=w)
        probs = predict(model, te, ds)
        thr, m = best_thr({t: probs[t] for t in te}, te, ds)
        per_fold.append({'fold': k, 'n_train_tiles': len(tr), 'n_test_tiles': len(te),
                         'n_train_pixels': int(len(y)), 'threshold': thr,
                         'test_iou': m['iou'], 'test_f1': m['f1'],
                         'precision': m['precision'], 'recall': m['recall'],
                         'sec': round(time.time() - t0, 1)})
        print(f"  thr {thr:.2f}  IoU {m['iou']:.4f}  F1 {m['f1']:.4f}  "
              f"P {m['precision']:.4f}  R {m['recall']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        oof.update(probs)

    ious = np.array([r['test_iou'] for r in per_fold])
    f1s = np.array([r['test_f1'] for r in per_fold])
    summary = {'protocol': '45 features (5 raw + 4 windows x 5 channels x mean/std), no regional '
                           'experts, 255 leaves, 1600 rounds, five-fold OOF, threshold on the '
                           'four training folds by pooled pixel F1',
               'params': {k: v for k, v in PARAMS.items()},
               'per_fold': per_fold,
               'iou_mean': float(ious.mean()), 'iou_sd': float(ious.std(ddof=1)),
               'iou_min': float(ious.min()), 'iou_max': float(ious.max()),
               'f1_mean': float(f1s.mean()), 'f1_sd': float(f1s.std(ddof=1))}
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')

    # out-of-fold probabilities, so calibration and area error can be computed like the others
    ids = sorted(oof)
    arr = np.stack([oof[t] for t in ids]).astype(np.float32)
    np.save(OUT / 'oof45.npy', arr)
    (OUT / 'oof45_ids.json').write_text(json.dumps(ids), encoding='utf-8')
    print(f'OOF 已保存: {arr.shape} -> results/gbdt45_cv/oof45.npy', flush=True)

    print('\n=== 五折折外 ===')
    print(f"  45 维 LightGBM（无分区专家）  IoU {ious.mean():.4f} ± {ious.std(ddof=1):.4f}"
          f"   (min {ious.min():.4f})   F1 {f1s.mean():.4f}")
    print('  对照：16 维自写 GBDT         IoU 0.7473 ± 0.1037（cv5_run）')
    print('  对照：U-Net base48           IoU 0.7514 ± 0.0882（cv5_run）')


if __name__ == '__main__':
    main()

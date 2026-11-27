"""Five-fold cross-validation for Problem 1, producing out-of-fold probabilities.

Why: the calibration table and the ensemble weights were previously fitted on the same val
split that also selected the threshold, so the probability that entered the calibration had
already been used to choose it. Out-of-fold predictions -- each tile scored by a model that
never saw it -- are the honest input for calibration and for deciding whether the ensemble
is worth anything.

The folds come from dataset_v2/folds5.json (component_folds): 5 folds over 816 tiles, zero
cross-fold shared edges, 184 tiles dropped as a buffer. Buffer tiles are not used here.

Design choices that keep the CV honest:
  * the U-Net trains for a fixed 50 epochs -- no early stopping, because stopping on the
    held-out fold would leak it;
  * no member ever sees its held-out fold;
  * the threshold is NOT chosen here. This script only produces probabilities; the
    calibration script picks thresholds within a nested scheme, so that the fold being
    scored never chose its own threshold.

Outputs (in results/cv5/):
    oof_<member>.npy    (n_tiles, 256, 256) float32 positive-class probability
    oof_ids.json        tile ids in row order
    run.json            timings, per-fold tile counts, hyper-parameters
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch

from dataset import FloodTiles
from rf_model import HistForest, features, sample_training
from gbdt_model import HistGBDT
from radiometry import build_channels
from unet_model import UNet, epoch_pass, DEVICE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'cv5'
PARAMS = json.loads((ROOT / 'results' / 'preprocess_v3' / 'params.json').read_text())
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
MEMBERS = ['rf', 'gbdt', 'unet']
UNET_EPOCHS = 50


def fold_ids(k):
    return sorted(FOLDS[str(k)])


def train_ids(k):
    return sorted(t for j, v in FOLDS.items() if int(j) != k for t in v)


def all_ids():
    return sorted(t for v in FOLDS.values() for t in v)


# ---------------------------------------------------------------- U-Net data cache
class CubeCache:
    """8-channel inputs for every CV tile, built once (~1 GB in float16)."""

    def __init__(self, ds):
        ids = all_ids()
        self.ids = ids
        self.index = {t: i for i, t in enumerate(ids)}
        n = len(ids)
        self.X = np.empty((n, 8, 256, 256), np.float16)
        self.Y = np.empty((n, 256, 256), np.float32)
        self.V = np.empty((n, 256, 256), bool)
        t0 = time.time()
        for i, tid in enumerate(ids):
            t = ds.load(tid)
            ch = build_channels(t, PARAMS)
            self.X[i] = np.where(np.isfinite(ch), ch, 0.0).astype(np.float16)
            self.Y[i] = t['label'].astype(np.float32)
            self.V[i] = t['valid']
            if (i + 1) % 200 == 0:
                print(f'    cube {i + 1}/{n} ({time.time() - t0:.0f}s)', flush=True)
        print(f'    cube ready: {n} tiles, {self.X.nbytes / 2**30:.2f} GB', flush=True)

    def subset(self, ids):
        idx = np.array([self.index[t] for t in ids])
        return {'X': self.X[idx], 'Y': self.Y[idx], 'V': self.V[idx]}


# ---------------------------------------------------------------- members
def predict_rf(model, tiles, ds):
    out = {}
    for tid in tiles:
        t = ds.load(tid)
        X = features(t['opt'], t['sar'], t['valid'])
        out[tid] = model.predict_proba(X.reshape(-1, X.shape[-1])).reshape(t['label'].shape)
    return out


def predict_gbdt(model, tiles, ds):
    return predict_rf(model, tiles, ds)          # same feature interface


def train_unet(cube, tr_ids, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = UNet(base=48).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=UNET_EPOCHS)
    data = cube.subset(tr_ids)
    t0 = time.time()
    for ep in range(1, UNET_EPOCHS + 1):
        model.train()
        loss, _ = epoch_pass(model, data, opt, batch=12, augment=True)
        sched.step()
        if ep % 10 == 0 or ep == 1:
            print(f'      ep {ep:2d}/{UNET_EPOCHS}  loss {loss:.4f}  {time.time() - t0:.0f}s', flush=True)
    return model


def predict_unet(model, cube, tiles, batch=8):
    idx = np.array([cube.index[t] for t in tiles])
    model.eval()
    probs = np.empty((len(idx), 256, 256), np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            x = torch.as_tensor(cube.X[idx[s:s + batch]], dtype=torch.float32, device=DEVICE)
            probs[s:s + batch] = torch.sigmoid(model(x)[:, 0]).cpu().numpy()
    return {t: probs[i] for i, t in enumerate(tiles)}


# ---------------------------------------------------------------- run
def main():
    global UNET_EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument('--members', default=','.join(MEMBERS))
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--unet-epochs', type=int, default=UNET_EPOCHS)
    a = ap.parse_args()
    UNET_EPOCHS = a.unet_epochs
    members = [m for m in a.members.split(',') if m]
    folds = [int(x) for x in a.folds.split(',') if x != '']
    OUT.mkdir(parents=True, exist_ok=True)

    ds = FloodTiles(None)      # split=None -> every tile is loadable by id
    print('members:', members, '| folds:', folds, flush=True)
    ids = all_ids()
    row = {t: i for i, t in enumerate(ids)}

    cube = None
    if 'unet' in members:
        print('building cube ...', flush=True)
        cube = CubeCache(ds)

    timing = {}
    for m in members:
        arr = np.zeros((len(ids), 256, 256), np.float32)
        done = np.zeros(len(ids), bool)
        for k in folds:
            tr, te = train_ids(k), fold_ids(k)
            t0 = time.time()
            print(f'  [{m}] fold {k}: train {len(tr)} / predict {len(te)}', flush=True)
            rng = np.random.default_rng(1000 + k)
            if m in ('rf', 'gbdt'):
                X, y = sample_training(tr, ds, rng)
                pos = float(y.mean())
                w = np.where(y > 0, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
                model = HistForest(seed=k) if m == 'rf' else HistGBDT(rounds=150, depth=8, lr=0.1, seed=k)
                model.fit(X, y, w)
                preds = predict_rf(model, te, ds)
            else:
                model = train_unet(cube, tr, seed=k)
                preds = predict_unet(model, cube, te)
                del model
                torch.cuda.empty_cache()
            for tid, p in preds.items():
                arr[row[tid]] = p
                done[row[tid]] = True
            timing[f'{m}_fold{k}'] = round(time.time() - t0, 1)
            print(f'      done in {time.time() - t0:.0f}s', flush=True)
        arr = arr[done]
        kept = [t for t in ids if done[row[t]]]
        np.save(OUT / f'oof_{m}.npy', arr)
        (OUT / f'oof_ids_{m}.json').write_text(json.dumps(kept), encoding='utf-8')
        print(f'  {m}: {len(kept)} tiles written', flush=True)

    (OUT / 'run.json').write_text(json.dumps({
        'folds': {k: len(v) for k, v in FOLDS.items()},
        'members': members, 'folds_run': folds,
        'unet_epochs': UNET_EPOCHS, 'unet_base': 48, 'unet_lr': 1e-3,
        'gbdt': 'hand-written histogram Newton boosting, 150 rounds, depth 8, lr 0.1',
        'rf': 'hand-written histogram CART forest, 40 trees, depth 12',
        'timing_sec': timing}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(timing, indent=2))


if __name__ == '__main__':
    main()

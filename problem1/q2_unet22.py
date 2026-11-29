"""22-channel U-Net, trained on the same four folds as the tree model.

The notes' Q1 ranking (threshold -> LightGBM -> U-Net, pick U-Net) was never tested here: the
U-Net used 8 channels while the tree model was handed 40 explicit multi-scale statistics. This
gives the U-Net the notes' 22 channels.

Protocol note. An earlier attempt carved 20% out of the four training folds as an inner
validation set, which cut training from 648 tiles to 518 and confounded the very comparison the
run was meant to settle -- fold 0 gained +0.032 from the extra channels while fold 1 lost 0.043.
So this version uses all four folds (648 tiles, identical to the tree model) and a fixed 0.5
threshold, which costs little because the tuned thresholds came out at 0.48 and 0.50. The
best-threshold IoU is still printed, but labelled a diagnostic and never used as the headline,
since choosing it on the scored fold would be leakage.
"""
from pathlib import Path
import json
import time

import numpy as np
import torch

from unet_model import UNet, masked_bce, masked_dice

ROOT = Path(__file__).resolve().parent
DIR = ROOT / 'results' / 'q2_unet22'
FOLDS = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
EPOCHS = 40
BATCH = 8
THR = 0.5


def main():
    print('  载入 22 通道缓存到内存 ...', flush=True)
    X = np.asarray(np.load(DIR / 'chan22.npy', mmap_mode='r'))       # 2.35 GB
    Y = np.load(DIR / 'Y.npy')
    V = np.load(DIR / 'V.npy')
    ids = json.loads((DIR / 'ids.json').read_text())
    at = {t: i for i, t in enumerate(ids)}
    folds = {int(k): np.array([at[t] for t in v]) for k, v in FOLDS.items()}
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}'
          f'  训练 {EPOCHS} 轮  固定阈值 {THR}', flush=True)

    def to_dev(a, dt=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(dev, non_blocking=True)

    per_fold, oof = [], {}
    for k in sorted(folds):
        tr = np.array(sorted(i for j, v in folds.items() if j != k for i in v))
        te = np.array(sorted(folds[k]))
        t0 = time.time()
        print(f'fold {k}: train {len(tr)} / test {len(te)} ...', flush=True)
        torch.manual_seed(k)
        model = UNet(cin=22, base=48, depth=4).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        rng = np.random.default_rng(k)
        hist = []
        for ep in range(1, EPOCHS + 1):
            model.train()
            order = rng.permutation(len(tr))
            tot, seen = 0.0, 0
            for s in range(0, len(order), BATCH):
                b = tr[order[s:s + BATCH]]
                x = to_dev(X[b]); y = to_dev(Y[b].astype(np.float32)); v = to_dev(V[b].astype(np.float32))
                if np.random.rand() < 0.5:
                    x = torch.flip(x, [3]); y = torch.flip(y, [2]); v = torch.flip(v, [2])
                if np.random.rand() < 0.5:
                    x = torch.flip(x, [2]); y = torch.flip(y, [1]); v = torch.flip(v, [1])
                r = int(np.random.randint(4))
                if r:
                    x = torch.rot90(x, r, [2, 3]); y = torch.rot90(y, r, [1, 2]); v = torch.rot90(v, r, [1, 2])
                logits = model(x)[:, 0]
                loss = masked_bce(logits, y, v) + 0.5 * masked_dice(logits, y, v)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item() * len(b); seen += len(b)
            sched.step()
            hist.append({'epoch': ep, 'train_loss': round(tot / max(seen, 1), 4)})
            if ep % 10 == 0:
                print(f'    ep {ep:2d} train_loss {tot/max(seen,1):.4f}', flush=True)

        model.eval()
        probs = np.empty((len(te), 256, 256), np.float32)
        with torch.no_grad():
            for s in range(0, len(te), BATCH):
                b = te[s:s + BATCH]
                probs[s:s + len(b)] = torch.sigmoid(model(to_dev(X[b]))[:, 0]).float().cpu().numpy()
        for i, p in zip(te, probs):
            oof[ids[i]] = p

        yt = Y[te].astype(bool) & V[te]

        def at_thr(t):
            pp = (probs >= t) & V[te]
            tp = int((pp & yt).sum()); fp = int((pp & ~yt).sum()); fn = int((~pp & yt).sum())
            return tp, fp, fn

        tp, fp, fn = at_thr(THR)
        iou = tp / max(tp + fp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        diag = [(at_thr(float(t))[0] / max(sum(at_thr(float(t))), 1), float(t))
                for t in np.arange(0.20, 0.86, 0.02)]
        diag_iou, diag_thr = max(diag, key=lambda z: z[0])
        per_fold.append({'fold': int(k), 'train_tiles': int(len(tr)), 'test_tiles': int(len(te)),
                         'threshold': THR, 'test_iou': iou, 'test_f1': f1,
                         'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
                         'diag_best_iou': float(diag_iou), 'diag_best_thr': diag_thr,
                         'sec': round(time.time() - t0, 1)})
        print(f'  IoU {iou:.4f}  F1 {f1:.4f}   (诊断: 调阈值可得 {diag_iou:.4f} @ {diag_thr:.2f})  '
              f'{time.time()-t0:.0f}s', flush=True)
        (DIR / f'hist_fold{k}.json').write_text(json.dumps(hist), encoding='utf-8')
        del model
        torch.cuda.empty_cache()

    ious = np.array([r['test_iou'] for r in per_fold])
    f1s = np.array([r['test_f1'] for r in per_fold])
    summary = {'protocol': '22 channels; U-Net base48 depth4; masked BCE + 0.5*Dice; 40 epochs; '
                           'all four training folds (648 tiles, same budget as the tree model); '
                           'fixed threshold 0.5; five-fold OOF',
               'per_fold': per_fold, 'iou_mean': float(ious.mean()),
               'iou_sd': float(ious.std(ddof=1)), 'f1_mean': float(f1s.mean()),
               'f1_sd': float(f1s.std(ddof=1))}
    (DIR / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    oid = sorted(oof)
    np.save(DIR / 'oof_unet22.npy', np.stack([oof[t] for t in oid]).astype(np.float32))
    (DIR / 'oof_unet22_ids.json').write_text(json.dumps(oid), encoding='utf-8')

    print('\n=== 五折折外（固定阈值 0.5）===')
    print(f'  U-Net 22 通道    IoU {ious.mean():.4f} ± {ious.std(ddof=1):.4f}  F1 {f1s.mean():.4f}')
    print('  对照 U-Net 8 通道  IoU 0.7514 ± 0.0882  F1 0.8557')
    print('  对照 45 维 LightGBM IoU 0.8040 ± 0.0837  F1 0.8894')


if __name__ == '__main__':
    main()

"""U-Net for Problem 1: 8-channel input, BCE + Dice, CPU/GPU agnostic.

The four earlier stages are per-pixel or threshold decisions, so none of them can use
shape or spatial continuity. That is the gap this model is meant to close -- the error
analysis showed the residual failures are missed inundation under vegetation and in
urban blocks, where a single pixel carries almost no evidence but the surrounding patch
does.

Input is the 8-channel stack from radiometry.build_channels:
    B2, B3, B4, B8, NDVI, NDWI, SAR_norm, SAR_Lee
Loss is BCE + Dice computed over the valid mask only; NoData never contributes.

Protocol is unchanged from the earlier stages: fit on train, sweep the probability
threshold on val by pooled pixel F1, score test once through metrics.py (which also
gives the soft, probability-mass area).

Usage:
    python unet_model.py                 # single split, ~10 min on the RTX 5070
    python unet_model.py --epochs 60 --base 32
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines
from radiometry import build_channels

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'unet'
PARAMS = json.loads((ROOT / 'results' / 'preprocess_v3' / 'params.json').read_text())
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ------------------------------------------------------------------ data
def load_split(name, cache):
    """(N,8,256,256) float16 inputs + labels/valid, built once and reused."""
    if name in cache:
        return cache[name]
    ds = FloodTiles(name)
    X = np.empty((len(ds.ids), 8, 256, 256), np.float16)
    Y = np.empty((len(ds.ids), 256, 256), np.float32)
    V = np.empty((len(ds.ids), 256, 256), bool)
    for i, tid in enumerate(ds.ids):
        t = ds.load(tid)
        ch = build_channels(t, PARAMS)                    # (8,H,W)
        X[i] = np.where(np.isfinite(ch), ch, 0.0).astype(np.float16)
        Y[i] = t['label'].astype(np.float32)
        V[i] = t['valid']
    cache[name] = {'ds': ds, 'X': X, 'Y': Y, 'V': V}
    return cache[name]


# ----------------------------------------------------------------- model
class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, cin=8, base=32, depth=4):
        super().__init__()
        chs = [base * (2 ** i) for i in range(depth + 1)]
        self.down = nn.ModuleList()
        prev = cin
        for c in chs:
            self.down.append(DoubleConv(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList()
        for i in range(depth, 0, -1):
            self.up.append(nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2))
        self.reduce = nn.ModuleList([DoubleConv(chs[i - 1] * 2, chs[i - 1])
                                     for i in range(depth, 0, -1)])
        self.head = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = self.pool(x)
        for u, r, s in zip(self.up, self.reduce, reversed(skips)):
            x = u(x)
            x = r(torch.cat([x, s], dim=1))
        return self.head(x)


# ------------------------------------------------------------------ losses
def masked_bce(logits, y, v):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
    return (loss * v).sum() / v.sum().clamp_min(1.0)


def masked_dice(logits, y, v):
    p = torch.sigmoid(logits) * v
    y = y * v
    inter = (p * y).sum()
    return 1.0 - (2 * inter + 1.0) / (p.sum() + y.sum() + 1.0)


# ------------------------------------------------------------------ train
def to_dev(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=DEVICE)


def epoch_pass(model, data, opt=None, batch=8, augment=False, lam=0.5):
    """One pass over a split; trains when opt is given, otherwise only scores."""
    n = len(data['X'])
    order = np.random.permutation(n) if opt is not None else np.arange(n)
    tot, seen = 0.0, 0
    probs = np.empty((n, 256, 256), np.float32)
    for s in range(0, n, batch):
        idx = order[s:s + batch]
        x = to_dev(data['X'][idx])
        y = to_dev(data['Y'][idx])
        v = to_dev(data['V'][idx])
        if augment:
            # x is (B,C,H,W) but y and v are (B,H,W): the spatial dims differ by one
            if np.random.rand() < 0.5:
                x = torch.flip(x, [3]); y = torch.flip(y, [2]); v = torch.flip(v, [2])
            if np.random.rand() < 0.5:
                x = torch.flip(x, [2]); y = torch.flip(y, [1]); v = torch.flip(v, [1])
            k = int(np.random.randint(4))
            if k:
                x = torch.rot90(x, k, [2, 3])
                y = torch.rot90(y, k, [1, 2])
                v = torch.rot90(v, k, [1, 2])
        logits = model(x)[:, 0]
        if opt is not None:
            loss = lam * masked_bce(logits, y, v) + (1 - lam) * masked_dice(logits, y, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
            seen += len(idx)
        probs[idx] = torch.sigmoid(logits).detach().cpu().numpy()
    return (tot / max(seen, 1) if opt is not None else None), probs


def soft_dice(probs, data):
    p = probs * data['V']
    y = data['Y'] * data['V']
    inter = (p * y).sum()
    return float(2 * inter / max(p.sum() + y.sum(), 1e-6))


def threshold_sweep(probs, data, thresholds):
    y = data['Y'] > 0.5
    v = data['V']
    best = None
    for t in thresholds:
        pred = (probs >= t) & v
        tp = int((pred & y & v).sum())
        fp = int((pred & ~y & v).sum())
        fn = int((~pred & y & v).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if best is None or f1 > best['f1']:
            best = {'p': float(t), 'f1': f1,
                    'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1)}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--base', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=str, default='results/unet')
    a = ap.parse_args()
    global OUT
    OUT = ROOT / a.out
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    print(f'device: {DEVICE}' + (f' ({torch.cuda.get_device_name(0)})' if DEVICE == 'cuda' else ''))

    cache = {}
    tr = load_split('train', cache)
    va = load_split('val', cache)
    te = load_split('test', cache)
    print(f'train {len(tr["X"])} | val {len(va["X"])} | test {len(te["X"])} | device {DEVICE}', flush=True)

    model = UNet(base=a.base).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3)

    best_dice, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tr_loss, _ = epoch_pass(model, tr, opt, a.batch, augment=True)
        model.eval()
        with torch.no_grad():
            _, vp = epoch_pass(model, va, None, a.batch)
        d = soft_dice(vp, va)
        sched.step(d)
        hist.append({'epoch': ep, 'train_loss': tr_loss, 'val_soft_dice': d,
                     'lr': opt.param_groups[0]['lr'], 'sec': round(time.time() - t0, 1)})
        print(f'  ep {ep:3d}  loss {tr_loss:.4f}  val soft-Dice {d:.4f}  lr {opt.param_groups[0]["lr"]:.1e}'
              f'  {time.time() - t0:.0f}s', flush=True)
        if d > best_dice + 1e-4:
            best_dice, bad = d, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print(f'  early stop at epoch {ep} (best soft-Dice {best_dice:.4f})', flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({'state': model.state_dict(), 'base': a.base, 'params': PARAMS},
               OUT / 'model.pt')

    model.eval()
    with torch.no_grad():
        _, vp = epoch_pass(model, va, None, a.batch)
        _, tp_ = epoch_pass(model, te, None, a.batch)
    thresholds = [round(x, 2) for x in np.arange(0.05, 0.96, 0.01)]
    best = threshold_sweep(vp, va, thresholds)
    p_thr = best['p']

    # metrics.py takes probabilities directly now: hard and soft area in one call
    ds_te = te['ds']
    test_preds = {tid: tp_[i] for i, tid in enumerate(ds_te.ids)}
    rep = evaluate_predictions(test_preds, ds_te, threshold=p_thr)
    ds_va = va['ds']
    val_preds = {tid: vp[i] for i, tid in enumerate(ds_va.ids)}
    rep_va = evaluate_predictions(val_preds, ds_va, threshold=p_thr)

    earlier = {}
    for name in ('baseline_threshold', 'water_classifier', 'rf', 'gbdt'):
        p = ROOT / 'results' / name / 'results.json'
        earlier[name] = json.loads(p.read_text(encoding='utf-8')) if p.exists() else None

    summary = {
        'protocol': {'input': '8 channels from radiometry.build_channels',
                     'loss': 'BCE + Dice over the valid mask',
                     'fit_on': 'train', 'threshold_on': 'val (pooled pixel F1)',
                     'test_used_for_selection': False, 'device': DEVICE,
                     'epochs_run': len(hist), 'best_val_soft_dice': best_dice,
                     'base_channels': a.base, 'batch': a.batch, 'lr': a.lr},
        'val': {'selected': best},
        'test': {'pixel': rep['all']['pixel'], 'area': rep['all']['area'],
                 'lines': summary_lines(rep),
                 'sensitivity_flagged': rep['sensitivity']['flagged']},
        'val_in_sample': {'pixel': rep_va['all']['pixel'], 'area': rep_va['all']['area']},
        'history': hist,
    }
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    draw(hist, ds_te, test_preds, p_thr)

    print(json.dumps({
        'device': DEVICE, 'epochs': len(hist), 'best_val_soft_dice': round(best_dice, 4),
        'p_threshold': p_thr, 'val': best,
        'test_pixel': {k: round(v, 4) for k, v in rep['all']['pixel'].items()},
        'test_area': {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in rep['all']['area'].items() if 'pooled' in k or 'median' in k
                      or 'empty_tile' in k or 'sum_' in k},
    }, indent=2, ensure_ascii=False))


def draw(hist, ds, preds, p_thr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7, 3.4))
    ax1.plot([h['epoch'] for h in hist], [h['train_loss'] for h in hist], color='#0a84ff')
    ax1.set_xlabel('epoch'); ax1.set_ylabel('train loss', color='#0a84ff')
    ax2 = ax1.twinx()
    ax2.plot([h['epoch'] for h in hist], [h['val_soft_dice'] for h in hist], color='#30d158')
    ax2.set_ylabel('val soft Dice', color='#30d158')
    ax1.set_title('U-Net training', fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_training.png', dpi=140); plt.close(fig)

    rows = []
    for tid in ds.ids:
        t = ds.load(tid)
        rows.append((tid, float(t['label'].sum()), t, preds[tid]))
    picks = sorted(rows, key=lambda r: -r[1])[:2] + sorted(rows, key=lambda r: r[1])[:1]
    fig, axs = plt.subplots(len(picks), 4, figsize=(12, 2.9 * len(picks)))
    for row, (tid, _, t, p) in zip(np.atleast_2d(axs), picks):
        lo, hi = np.nanpercentile(t['sar'][t['valid']], [2, 98])
        row[0].imshow(np.where(t['valid'], t['sar'], np.nan), cmap='gray', vmin=lo, vmax=hi)
        row[0].set_title(f'{tid} SAR', fontsize=8)
        row[1].imshow(t['label'], cmap='Blues', vmin=0, vmax=1)
        row[1].set_title('label', fontsize=8)
        pred = (p >= p_thr) & t['valid']
        row[2].imshow(pred, cmap='Blues', vmin=0, vmax=1)
        row[2].set_title(f'U-Net p>={p_thr}', fontsize=8)
        err = np.zeros(t['label'].shape + (3,))
        err[..., 0] = pred & ~(t['label'] > 0) & t['valid']
        err[..., 1] = ~pred & (t['label'] > 0) & t['valid']
        row[3].imshow(err)
        row[3].set_title('red FP / green FN', fontsize=8)
        for aa in row:
            aa.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'fig_masks.png', dpi=130); plt.close(fig)


if __name__ == '__main__':
    main()

"""Gradient-boosted pixel classifier for Problem 1.

Self-written for the same reason as the forest in rf_model.py: neither scikit-learn nor
LightGBM is installed. This is histogram-based Newton boosting on the logistic loss --
the same family as LightGBM's core -- with depth-limited trees, row/column subsampling
and L2 regularisation on the leaf values.

Every protocol choice matches the earlier stages so the numbers are comparable:
same features, same train/val/test split, threshold chosen on val by pooled pixel F1,
test scored once through metrics.py.

Usage:
    python gbdt_model.py [--rounds 150] [--depth 8]
"""
from pathlib import Path
import argparse
import json
import pickle
import numpy as np

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines
from rf_model import FEATURES, features, sample_training

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'gbdt'
P_THRESHOLDS = [round(p, 2) for p in np.arange(0.10, 0.91, 0.02)]


# ---------------------------------------------------------------- binning
def make_bins(X, n_bins=64):
    edges = np.stack([np.quantile(X[:, f], np.linspace(0, 1, n_bins + 1)[1:-1])
                      for f in range(X.shape[1])])
    return edges


def binize(X, edges):
    codes = np.empty(X.shape, np.uint8)
    for f in range(X.shape[1]):
        codes[:, f] = np.searchsorted(edges[f], X[:, f], side='right')
    return codes


# ---------------------------------------------------------------- the model
class HistGBDT:
    """Newton boosting: each tree fits the gradient and the leaf value is the Newton
    step -G/(H+lambda), so every round corrects the residual of the previous ensemble."""

    def __init__(self, rounds=150, depth=8, lr=0.1, min_leaf=40, n_bins=64,
                 row_frac=0.8, col_frac=0.6, l2=1.0, seed=0):
        self.rounds, self.depth, self.lr = rounds, depth, lr
        self.min_leaf, self.n_bins, self.l2 = min_leaf, n_bins, l2
        self.row_frac, self.col_frac = row_frac, col_frac
        self.rng = np.random.default_rng(seed)
        self.trees = []
        self.importance = None

    # ---- fit
    def fit(self, X, y, w):
        self.edges = make_bins(X, self.n_bins)
        codes = binize(X, self.edges)
        n, F = X.shape
        self.importance = np.zeros(F)
        p0 = float(np.clip(np.average(y, weights=w), 1e-6, 1 - 1e-6))
        self.f0 = float(np.log(p0 / (1 - p0)))
        raw = np.full(n, self.f0)

        for r in range(self.rounds):
            p = 1.0 / (1.0 + np.exp(-raw))
            g = w * (p - y)                    # gradient of the logistic loss
            h = w * p * (1.0 - p)              # hessian
            rows = self.rng.random(n) < self.row_frac
            if rows.sum() < 200:
                rows = np.ones(n, bool)
            tree = self._grow(codes, g, h, rows, 0)
            self.trees.append(tree)
            raw = raw + self.lr * self._predict_tree(tree, codes)
            if r % 25 == 0 or r == self.rounds - 1:
                print(f'  round {r:3d}/{self.rounds}', flush=True)
        return self

    def _grow(self, codes, g, h, rows, depth):
        node = {'feat': [], 'bin': [], 'left': [], 'right': [], 'value': [], 'leaf': []}
        F = codes.shape[1]
        n_col = max(1, int(round(self.col_frac * F)))

        def new_node(idx, d):
            k = len(node['leaf'])
            for key in node:
                node[key].append(-1 if key != 'leaf' else 1)
            G = g[idx].sum()
            H = h[idx].sum()
            node['value'][k] = -G / (H + self.l2)
            if d >= self.depth or idx.size < 2 * self.min_leaf:
                return k
            best = None
            for f in self.rng.choice(F, n_col, replace=False):
                c = codes[idx, f]
                hg = np.bincount(c, weights=g[idx], minlength=self.n_bins)
                hh = np.bincount(c, weights=h[idx], minlength=self.n_bins)
                cg, ch = np.cumsum(hg)[:-1], np.cumsum(hh)[:-1]
                GL, HL = cg, ch
                GR, HR = G - GL, H - HL
                gain = (GL ** 2 / (HL + self.l2) + GR ** 2 / (HR + self.l2)
                        - G ** 2 / (H + self.l2))
                gain = np.where((HL > 1e-6) & (HR > 1e-6), gain, -np.inf)
                b = int(np.argmax(gain))
                if np.isfinite(gain[b]) and (best is None or gain[b] > best[0]):
                    best = (gain[b], f, b)
            if best is None or best[0] <= 1e-9:
                return k
            _, f, b = best
            mask = codes[idx, f] <= b
            if mask.sum() < self.min_leaf or (~mask).sum() < self.min_leaf:
                return k
            self.importance[f] += best[0]
            node['leaf'][k] = 0
            node['feat'][k], node['bin'][k] = f, b
            node['left'][k] = new_node(idx[mask], d + 1)
            node['right'][k] = new_node(idx[~mask], d + 1)
            return k

        new_node(np.flatnonzero(rows), depth)
        return {k: np.asarray(v) for k, v in node.items()}

    # ---- predict
    def _predict_tree(self, tree, codes):
        node = np.zeros(codes.shape[0], np.int32)
        active = np.ones(codes.shape[0], bool)
        while active.any():
            cur = node[active]
            f = tree['feat'][cur]
            b = tree['bin'][cur]
            go = codes[active, f] <= b
            node[active] = np.where(go, tree['left'][cur], tree['right'][cur])
            active = tree['leaf'][node] == 0
        return tree['value'][node]

    def predict_proba(self, X):
        codes = binize(X, self.edges)
        raw = np.full(codes.shape[0], self.f0)
        for tree in self.trees:
            raw += self.lr * self._predict_tree(tree, codes)
        return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)


# ---------------------------------------------------------------- pipeline
def run_split(ids, ds, model, thresholds):
    """Same helper shape as rf_model: pooled confusion at every candidate threshold."""
    counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in thresholds}
    probs = {}
    for tid in ids:
        t = ds.load(tid)
        X = features(t['opt'], t['sar'], t['valid'])
        p = model.predict_proba(X.reshape(-1, X.shape[-1])).reshape(t['label'].shape)
        probs[tid] = p
        lab = (t['label'] > 0) & t['valid']
        for thr in thresholds:
            pred = (p >= thr) & t['valid']
            counts[thr]['tp'] += int((pred & lab).sum())
            counts[thr]['fp'] += int((pred & ~lab).sum())
            counts[thr]['fn'] += int((~pred & lab).sum())
    best = max(({'p': k, 'f1': 2 * c['tp'] / max(2 * c['tp'] + c['fp'] + c['fn'], 1),
                 'precision': c['tp'] / max(c['tp'] + c['fp'], 1),
                 'recall': c['tp'] / max(c['tp'] + c['fn'], 1)}
                for k, c in counts.items()), key=lambda d: d['f1'])
    return probs, counts, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=150)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--lr', type=float, default=0.1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    train, val, test = FloodTiles('train'), FloodTiles('val'), FloodTiles('test')
    X, y = sample_training(train.ids, train, rng)
    pos = float(y.mean())
    w = np.where(y > 0, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))

    model = HistGBDT(rounds=a.rounds, depth=a.depth, lr=a.lr).fit(X, y, w)

    val_probs, val_counts, best = run_split(val.ids, val, model, P_THRESHOLDS)
    p_thr = best['p']
    test_probs, _, _ = run_split(test.ids, test, model, [p_thr])

    def preds(ds, probs):
        return {tid: ((probs[tid] >= p_thr) & ds.load(tid)['valid']).astype(np.uint8)
                for tid in ds.ids}

    rep = evaluate_predictions(preds(test, test_probs), test)
    rep_val = evaluate_predictions(preds(val, val_probs), val)

    rf = json.loads((ROOT / 'results' / 'rf' / 'results.json').read_text(encoding='utf-8'))
    imp = model.importance / max(model.importance.sum(), 1e-9)

    summary = {
        'protocol': {'features': FEATURES, 'fit_on': 'train',
                     'threshold_on': 'val (pooled pixel F1)',
                     'test_used_for_selection': False,
                     'boosting': f'{a.rounds} Newton rounds, depth {a.depth}, lr {a.lr}, '
                                 f'row 0.8 / col 0.6, L2 on leaves'},
        'model': {'training_pixels': int(len(y)), 'positive_rate': round(pos, 4)},
        'feature_importance': {n: round(float(v), 4) for n, v in zip(FEATURES, imp)},
        'val': {'selected': best},
        'test': {'pixel': rep['all']['pixel'], 'area': rep['all']['area'],
                 'lines': summary_lines(rep),
                 'sensitivity_flagged': rep['sensitivity']['flagged']},
        'val_in_sample': {'pixel': rep_val['all']['pixel'],
                          'area': rep_val['all']['area']},
        'vs_random_forest': {
            'rf_iou': rf['test']['pixel']['iou'], 'gbdt_iou': rep['all']['pixel']['iou'],
            'rf_f1': rf['test']['pixel']['f1'], 'gbdt_f1': rep['all']['pixel']['f1'],
            'rf_area': rf['test']['area']['pooled_relative_error'],
            'gbdt_area': rep['all']['area']['pooled_relative_error']},
    }
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    with (OUT / 'model.pkl').open('wb') as f:
        pickle.dump({'model': model, 'p_threshold': p_thr, 'features': FEATURES}, f)
    draw(imp, test, test_probs, p_thr)

    print(json.dumps({
        'p_threshold': p_thr, 'val': best,
        'test_pixel': {k: round(v, 4) for k, v in rep['all']['pixel'].items()},
        'test_area': {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in rep['all']['area'].items()},
        'top_features': sorted(zip(FEATURES, imp), key=lambda x: -x[1])[:6],
        'vs_rf': summary['vs_random_forest'],
    }, indent=2, ensure_ascii=False))


def draw(imp, ds, probs, p_thr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = np.argsort(imp)
    ax.barh(np.array(FEATURES)[order], imp[order], color='#5e5ce6')
    ax.set_xlabel('share of total split gain')
    ax.set_title('GBDT: feature contribution', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_importance.png', dpi=140)
    plt.close(fig)

    rows = []
    for tid in ds.ids:
        t = ds.load(tid)
        rows.append((tid, float(t['label'].sum()), t, probs[tid]))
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
        row[2].set_title(f'GBDT p>={p_thr}', fontsize=8)
        err = np.zeros(t['label'].shape + (3,))
        err[..., 0] = pred & ~(t['label'] > 0) & t['valid']
        err[..., 1] = ~pred & (t['label'] > 0) & t['valid']
        row[3].imshow(err)
        row[3].set_title('red FP / green FN', fontsize=8)
        for aa in row:
            aa.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_masks.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()

"""Random-forest model for Problem 1 (step 3).

Two things this file has to get right, beyond accuracy:

  * the features are per-pixel and local only -- optical bands, the SAR value and its
    neighbourhood statistics. Nothing derived from the label or from the test split
    enters the input, so the comparison with the earlier steps stays honest;
  * the random forest is implemented here because scikit-learn is not installed. It is a
    histogram-based forest (pre-binned features, class-weighted Gini), which keeps the
    training time on the order of minutes on 24 CPU cores and stays deterministic.

Protocol, identical to the earlier steps: fit on train, choose the probability threshold
on val by pooled pixel F1, touch test once, report through metrics.py.
"""
from pathlib import Path
import json
import pickle
import numpy as np
from scipy.ndimage import uniform_filter

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'rf'
SAR_THRESHOLD = 36.0
P_THRESHOLDS = [round(p, 2) for p in np.arange(0.10, 0.91, 0.02)]
FEATURES = ['B1', 'B2', 'B3', 'B4', 'rel_water', 'rel_veg', 'B3-B4',
            'sar', 'sar_mean3', 'sar_std3', 'sar_mean7', 'sar_std7', 'sar_minus_mean7',
            'B4_mean5', 'B4_std5', 'B2_mean5']


# ------------------------------------------------------------------ features
def _masked_mean_std(x, valid, size):
    w = uniform_filter(valid.astype(np.float32), size=size, mode='nearest')
    m = uniform_filter(np.where(valid, x, 0.0), size=size, mode='nearest') / np.maximum(w, 1e-8)
    v = (uniform_filter(np.where(valid, x * x, 0.0), size=size, mode='nearest')
         / np.maximum(w, 1e-8) - m * m)
    return m, np.sqrt(np.maximum(v, 0.0))


def features(opt, sar, valid):
    """Per-pixel feature stack. Invalid pixels get zeros; they are masked downstream."""
    b = opt.astype(np.float32) / 255.0
    s = np.where(np.isfinite(sar), sar, 0.0) / 255.0
    ok = valid & np.isfinite(sar)
    m3, s3 = _masked_mean_std(s, ok, 3)
    m7, s7 = _masked_mean_std(s, ok, 7)
    m4, s4 = _masked_mean_std(b[..., 3], valid, 5)
    m2 = uniform_filter(b[..., 1], 5, mode='nearest')
    b1, b2, b3, b4 = (b[..., k] for k in range(4))
    return np.stack([b1, b2, b3, b4,
                     (b2 - b4) / (b2 + b4 + 1e-6),
                     (b4 - b3) / (b4 + b3 + 1e-6),
                     (b3 - b4),
                     s, m3, s3, m7, s7, s - m7,
                     m4, s4, m2], axis=-1).astype(np.float32)


# ------------------------------------------------------------- histogram tree
class HistForest:
    """Histogram-based, class-weighted CART forest."""

    def __init__(self, n_trees=40, max_depth=12, min_samples_leaf=25, n_bins=64,
                 feature_fraction=0.6, seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.feature_fraction = feature_fraction
        self.rng = np.random.default_rng(seed)

    def _bin(self, X):
        edges = np.stack([np.quantile(X[:, f], np.linspace(0, 1, self.n_bins + 1)[1:-1])
                          for f in range(X.shape[1])])                # (F, nb-1)
        codes = np.empty(X.shape, np.uint8)
        for f in range(X.shape[1]):
            codes[:, f] = np.searchsorted(edges[f], X[:, f], side='right')
        return codes, edges

    def fit(self, X, y, w):
        self.codes, self.edges = self._bin(X)
        n, F = X.shape
        self.trees = []
        self.importance = np.zeros(F)
        for t in range(self.n_trees):
            boot = self.rng.integers(0, n, n)
            self.trees.append(self._grow(boot, y, w, 0))

    def _grow(self, idx, y, w, depth):
        codes = self.codes
        yw = w * y
        node = {'feat': [], 'bin': [], 'left': [], 'right': [], 'value': [],
                'is_leaf': []}

        def new_node(sample_idx, d):
            k = len(node['is_leaf'])
            node['feat'].append(-1); node['bin'].append(-1)
            node['left'].append(-1); node['right'].append(-1)
            node['is_leaf'].append(1)
            wy = yw[sample_idx].sum()
            wt = w[sample_idx].sum()
            node['value'].append(wy / max(wt, 1e-8))
            if (d >= self.max_depth or sample_idx.size < 2 * self.min_samples_leaf
                    or wy <= 0 or wy >= wt):
                return k
            F = codes.shape[1]
            n_feat = max(1, int(round(self.feature_fraction * F)))
            feats = self.rng.choice(F, n_feat, replace=False)
            best = None
            parent_w = wt
            parent_pos = wy
            parent_gini = 2 * parent_pos * (parent_w - parent_pos) / max(parent_w ** 2, 1e-12)
            for f in feats:
                c = codes[sample_idx, f]
                hp = np.bincount(c, weights=yw[sample_idx], minlength=self.n_bins)
                ha = np.bincount(c, weights=w[sample_idx], minlength=self.n_bins)
                cp, ca = np.cumsum(hp)[:-1], np.cumsum(ha)[:-1]
                with np.errstate(divide='ignore', invalid='ignore'):
                    gl = np.where(ca > 0, 2 * cp * (ca - cp) / ca ** 2, 0.0)
                    rt_p, rt_a = parent_pos - cp, parent_w - ca
                    gr = np.where(rt_a > 0, 2 * rt_p * (rt_a - rt_p) / rt_a ** 2, 0.0)
                    gain = parent_gini - (ca * gl + rt_a * gr) / parent_w
                gain = np.nan_to_num(gain, nan=-1.0)
                b = int(np.argmax(gain))
                if best is None or gain[b] > best[0]:
                    best = (gain[b], f, b)
            if best is None or best[0] <= 1e-9:
                return k
            _, f, b = best
            mask = codes[sample_idx, f] <= b
            if mask.sum() < self.min_samples_leaf or (~mask).sum() < self.min_samples_leaf:
                return k
            self.importance[f] += best[0] * parent_w
            node['is_leaf'][k] = 0
            node['feat'][k], node['bin'][k] = f, b
            node['left'][k] = new_node(sample_idx[mask], d + 1)
            node['right'][k] = new_node(sample_idx[~mask], d + 1)
            return k

        new_node(idx, depth)
        return {k: np.asarray(v) for k, v in node.items()}

    def predict_proba(self, X):
        codes = np.empty(X.shape, np.uint8)
        for f in range(X.shape[1]):
            codes[:, f] = np.searchsorted(self.edges[f], X[:, f], side='right')
        out = np.zeros(len(X), np.float32)
        for tree in self.trees:
            node = np.zeros(len(X), np.int32)
            active = np.ones(len(X), bool)
            while active.any():
                cur = node[active]
                f = tree['feat'][cur]
                b = tree['bin'][cur]
                go = codes[active, f] <= b
                nxt = np.where(go, tree['left'][cur], tree['right'][cur])
                node[active] = nxt
                active = tree['is_leaf'][node] == 0
            out += tree['value'][node]
        return out / self.n_trees


# ------------------------------------------------------------------ pipeline
def sample_training(ids, ds, rng, per_tile=300):
    Xs, ys = [], []
    for tid in ids:
        t = ds.load(tid)
        X = features(t['opt'], t['sar'], t['valid'])
        m = t['valid'].ravel()
        idx = np.flatnonzero(m)
        if idx.size > per_tile:
            idx = rng.choice(idx, per_tile, replace=False)
        Xs.append(X.reshape(-1, X.shape[-1])[idx])
        ys.append(t['label'].ravel()[idx].astype(np.float32))
    return np.concatenate(Xs), np.concatenate(ys)


def run_split(ids, ds, model, thresholds):
    """Probability per tile, plus pooled confusion at every candidate threshold."""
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
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    train, val, test = FloodTiles('train'), FloodTiles('val'), FloodTiles('test')

    X, y = sample_training(train.ids, train, rng)
    pos_rate = float(y.mean())
    w = np.where(y > 0, 0.5 / max(pos_rate, 1e-6), 0.5 / max(1 - pos_rate, 1e-6))
    model = HistForest(seed=0)
    model.fit(X, y, w)

    val_probs, val_counts, best = run_split(val.ids, val, model, P_THRESHOLDS)
    p_thr = best['p']
    test_probs, _, _ = run_split(test.ids, test, model, [p_thr])

    def preds(ds, probs):
        return {tid: ((probs[tid] >= p_thr) & ds.load(tid)['valid']).astype(np.uint8)
                for tid in ds.ids}

    rep = evaluate_predictions(preds(test, test_probs), test)
    rep_val = evaluate_predictions(preds(val, val_probs), val)

    # the two earlier steps are read from their own results file: single source of truth
    earlier = json.loads((ROOT / 'results' / 'water_classifier' / 'results.json')
                         .read_text(encoding='utf-8'))['step2_preview']['test']

    def pick(r):
        return {'pixel': {k: r['all']['pixel'][k] for k in
                          ('tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'iou')},
                'area': {k: r['all']['area'][k] for k in
                         ('sum_true_km2', 'sum_pred_km2', 'sum_signed_error_km2', 'pooled_relative_error',
                          'median_absolute_relative_error',
                          'empty_tile_predicted_area_km2')},
                'sensitivity_flagged': r['sensitivity']['flagged']}

    imp = model.importance / max(model.importance.sum(), 1e-9)
    summary = {
        'protocol': {'features': FEATURES, 'inputs': 'optical bands + SAR + local statistics',
                     'fit_on': 'train', 'threshold_on': 'val (pooled pixel F1)',
                     'test_used_for_selection': False},
        'forest': {'n_trees': model.n_trees, 'max_depth': model.max_depth,
                   'min_samples_leaf': model.min_samples_leaf, 'n_bins': model.n_bins,
                   'feature_fraction': model.feature_fraction,
                   'training_pixels': int(len(y)), 'positive_rate': round(pos_rate, 4)},
        'feature_importance': {n: round(float(v), 4) for n, v in zip(FEATURES, imp)},
        'val': {'selected': best, 'sweep': {str(k): v for k, v in val_counts.items()}},
        'test': {'pixel': rep['all']['pixel'], 'area': rep['all']['area'],
                 'boundary_note': 'computed in the comparison below via metrics.py only',
                 'lines': summary_lines(rep),
                 'sensitivity_flagged': rep['sensitivity']['flagged']},
        'comparison_test': {'step1_sar_threshold': earlier['step1'],
                            'step2_minus_prewater': earlier['step2'],
                            'step3_random_forest': pick(rep)},
        'val_in_sample': pick(rep_val),
    }
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    with (OUT / 'model.pkl').open('wb') as f:
        pickle.dump({'forest': model, 'p_threshold': p_thr, 'features': FEATURES}, f)
    draw(model, imp, test, test_probs, p_thr)

    print(json.dumps({
        'p_threshold': p_thr, 'val': best,
        'test_pixel': {k: round(v, 4) for k, v in rep['all']['pixel'].items()},
        'test_area': {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in rep['all']['area'].items()},
        'top_features': sorted(zip(FEATURES, imp), key=lambda x: -x[1])[:6],
        'comparison': {k: {'iou': round(v['pixel']['iou'], 4),
                           'f1': round(v['pixel']['f1'], 4),
                           'precision': round(v['pixel']['precision'], 4),
                           'recall': round(v['pixel']['recall'], 4),
                           'rel': (round(v['area']['pooled_relative_error'], 4)
                                   if isinstance(v['area']['pooled_relative_error'], float) else None)}
                       for k, v in summary['comparison_test'].items()},
    }, indent=2, ensure_ascii=False))


def draw(model, imp, ds, probs, p_thr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = np.argsort(imp)
    ax.barh(np.array(FEATURES)[order], imp[order], color='#0a84ff')
    ax.set_xlabel('share of total Gini importance')
    ax.set_title('random forest: which features carry the decision', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_importance.png', dpi=140)
    plt.close(fig)

    rows = []
    for tid in ds.ids:
        t = ds.load(tid)
        rows.append((tid, float(t['label'].sum()), t, probs[tid]))
    picks = sorted(rows, key=lambda r: -r[1])[:2] + sorted(rows, key=lambda r: r[1])[:1]
    fig, axs = plt.subplots(len(picks), 5, figsize=(14, 2.9 * len(picks)))
    for row, (tid, _, t, p) in zip(np.atleast_2d(axs), picks):
        lo, hi = np.nanpercentile(t['sar'][t['valid']], [2, 98])
        row[0].imshow(np.where(t['valid'], t['sar'], np.nan), cmap='gray', vmin=lo, vmax=hi)
        row[0].set_title(f'{tid} SAR', fontsize=8)
        row[1].imshow(t['label'], cmap='Blues', vmin=0, vmax=1)
        row[1].set_title('label', fontsize=8)
        pred = (p >= p_thr) & t['valid']
        base = (t['sar'] < SAR_THRESHOLD) & t['valid']
        row[2].imshow(base, cmap='Blues', vmin=0, vmax=1)
        row[2].set_title('step 1: SAR threshold', fontsize=8)
        row[3].imshow(pred, cmap='Blues', vmin=0, vmax=1)
        row[3].set_title(f'RF (p >= {p_thr})', fontsize=8)
        err = np.zeros(t['label'].shape + (3,))
        err[..., 0] = pred & ~(t['label'] > 0) & t['valid']
        err[..., 1] = ~pred & (t['label'] > 0) & t['valid']
        row[4].imshow(err)
        row[4].set_title('red FP / green FN (RF)', fontsize=8)
        for a in row:
            a.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_masks.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()

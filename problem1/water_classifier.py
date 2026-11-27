"""Pre-disaster water classifier (Problem 1, step 2 component).

Why a classifier instead of an optical index threshold: the four bands are individually
stretched display values, so NDWI has no physical meaning on them and any fixed cut such
as "NDWI > 0.1" is arbitrary. A supervised classifier can combine the bands and local
texture, and stays interpretable through its coefficients.

Leakage control, which is the point of the design:
  * inputs are the PRE-disaster optical bands plus local statistics only -- no SAR and no
    label, so nothing from the post-disaster data touches the prediction path;
  * the training target is a weak proxy built from the POST-disaster SAR and the label:
        positive = confidently dark SAR, far from labelled inundation
                   (therefore water that already existed before the flood)
        negative = confidently bright SAR, far from labelled inundation
    with a two-pixel ignore band around the label for the ambiguous shoreline, where a
    dark pixel could be either pre-existing water or missed new inundation;
  * the proxy is a proxy. If the label omitted new inundation those pixels become false
    "pre-existing water" targets, so the overlap between the predicted mask and the label
    is measured rather than assumed negligible.

Protocol: fit on train, choose the probability threshold on val, use test once.
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter
from scipy.optimize import minimize

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'water_classifier'
SAR_WATER = 50.0
SAR_LAND = 80.0
IGNORE_BAND = 2
SAMPLES_PER_CLASS = 150
SAR_THRESHOLD = 36.0        # from results/baseline_threshold, selected on val
FEATURE_NAMES = ['B1', 'B2 (green)', 'B3 (red)', 'B4 (nir)', 'rel. water index',
                 'rel. veg. index', 'B4 local mean', 'B4 local std', 'B2 local mean',
                 'B4 minus local mean', 'B3 minus B4']


# ------------------------------------------------------------------ features
def features(opt):
    """Optical-only per-pixel features. 'relative' because the bands are stretched."""
    b = opt.astype(np.float32) / 255.0
    b1, b2, b3, b4 = (b[..., k] for k in range(4))
    m4 = uniform_filter(b4, 5, mode='nearest')
    v4 = np.maximum(uniform_filter(b4 * b4, 5, mode='nearest') - m4 * m4, 0.0)
    m2 = uniform_filter(b2, 5, mode='nearest')
    return np.stack([b1, b2, b3, b4,
                     (b2 - b4) / (b2 + b4 + 1e-6),
                     (b4 - b3) / (b4 + b3 + 1e-6),
                     m4, np.sqrt(v4), m2, b4 - m4, b3 - b4], axis=-1).astype(np.float32)


# --------------------------------------------------------------- weak labels
def proxy_labels(sar, label, valid):
    """+1 pre-existing water, -1 confident land, 0 ignore."""
    far = ~binary_dilation(label.astype(bool), iterations=IGNORE_BAND) & valid
    y = np.zeros(sar.shape, np.int8)
    y[far & (sar < SAR_WATER)] = 1
    y[far & (sar > SAR_LAND)] = -1
    return y


# ---------------------------------------------------------------- the model
def fit_logistic(X, y, l2=1.0, iters=500):
    """Balanced logistic regression on standardised features, L2, L-BFGS."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    pos = y > 0
    w = np.where(pos, len(y) / (2 * max(pos.sum(), 1)),
                 len(y) / (2 * max((~pos).sum(), 1)))
    yy = pos.astype(np.float64)

    def loss(theta):
        b, beta = theta[0], theta[1:]
        z = b + Xs @ beta
        # log(1 + e^z) - y z, written so that large |z| cannot overflow
        ll = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z))) - yy * z
        p = 1.0 / (1.0 + np.exp(-z))
        g = w * (p - yy)
        return (w * ll).sum() + 0.5 * l2 * (beta @ beta), \
               np.concatenate([[g.sum()], Xs.T @ g + l2 * beta])

    res = minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method='L-BFGS-B',
                   options={'maxiter': iters})
    return {'b': float(res.x[0]), 'beta': res.x[1:], 'mu': mu, 'sd': sd,
            'loss': float(res.fun), 'ok': bool(res.success), 'iters': int(res.nit)}


def predict_proba(model, X):
    z = model['b'] + ((X - model['mu']) / model['sd']) @ model['beta']
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


# ------------------------------------------------------------------- pipeline
def sample_training(ids, ds, rng, per_class=SAMPLES_PER_CLASS):
    Xs, ys = [], []
    for tid in ids:
        t = ds.load(tid)
        y = proxy_labels(t['sar'], t['label'], t['valid'])
        keep = []
        for cls in (1, -1):
            idx = np.flatnonzero((y == cls).ravel())
            if idx.size:
                keep.append(rng.choice(idx, min(per_class, idx.size), replace=False))
        if not keep:
            continue
        m = np.zeros(y.size, bool)
        m[np.concatenate(keep)] = True
        m = m.reshape(y.shape)
        Xs.append(features(t['opt'])[m])
        ys.append(y[m])
    return np.concatenate(Xs), np.concatenate(ys)


def scan(ids, ds, model, thresholds):
    """One streaming pass: score histogram for AUC, counts per threshold, per-tile masks."""
    nb = 200
    hist_p = np.zeros(nb)
    hist_n = np.zeros(nb)
    counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in thresholds}
    rows = []
    for tid in ids:
        t = ds.load(tid)
        p = predict_proba(model, features(t['opt']))
        y = proxy_labels(t['sar'], t['label'], t['valid'])
        sel = y != 0
        h, _ = np.histogram(p[sel & (y > 0)], bins=nb, range=(0, 1))
        hist_p += h
        h, _ = np.histogram(p[sel & (y < 0)], bins=nb, range=(0, 1))
        hist_n += h
        for thr in thresholds:
            pred = p >= thr
            counts[thr]['tp'] += int((pred & (y > 0)).sum())
            counts[thr]['fp'] += int((pred & (y < 0)).sum())
            counts[thr]['fn'] += int((~pred & (y > 0)).sum())
        rows.append({'id': tid, 'sar': t['sar'], 'label': t['label'].astype(bool),
                     'valid': t['valid'], 'opt_b4': t['opt'][..., 3],
                     'area_m2': t['meta']['pixel_area_m2'], 'prob': p})
    # AUC = P(score of a positive > score of a negative): walk the bins upwards and let
    # each positive bin beat the negatives strictly below it.
    auc = 0.0
    cum_below = 0.0
    for k in range(nb):
        auc += hist_p[k] * (cum_below + 0.5 * hist_n[k])
        cum_below += hist_n[k]
    auc /= max(hist_p.sum() * hist_n.sum(), 1)
    return {'auc': float(auc), 'counts': counts, 'rows': rows}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    train, val, test = FloodTiles('train'), FloodTiles('val'), FloodTiles('test')

    X, y = sample_training(train.ids, train, rng)
    model = fit_logistic(X, y)

    thresholds = [round(p, 2) for p in np.arange(0.20, 0.86, 0.02)]
    sv = scan(val.ids, val, model, thresholds)
    best = max(({'p': t, 'f1': 2 * c['tp'] / max(2 * c['tp'] + c['fp'] + c['fn'], 1),
                 'precision': c['tp'] / max(c['tp'] + c['fp'], 1),
                 'recall': c['tp'] / max(c['tp'] + c['fn'], 1)}
                for t, c in sv['counts'].items()), key=lambda d: d['f1'])
    p_thr = best['p']

    st = scan(test.ids, test, model, [p_thr])

    # per-split description of the predicted mask
    described = {}
    for name, res in (('val', sv), ('test', st)):
        rows = res['rows']
        pre = 0.0
        lab_tot = 0.0
        flagged = []
        b4w, b4l = [], []
        for r in rows:
            w = (r['prob'] >= p_thr) & r['valid']
            lab = r['label'] & r['valid']
            pre += w.sum() * r['area_m2'] / 1e6
            lab_tot += lab.sum() * r['area_m2'] / 1e6
            flagged.append((w & lab).sum() / max(lab.sum(), 1))
            if w.any():
                b4w.append(r['opt_b4'][w].mean())
            rest = r['valid'] & ~w & ~lab
            if rest.any():
                b4l.append(r['opt_b4'][rest].mean())
        described[name] = {'pre_water_km2': pre, 'label_km2': lab_tot,
                           'mean_fraction_of_label_flagged_prewater': float(np.mean(flagged)),
                           'mean_b4_predicted_water': float(np.mean(b4w)) if b4w else None,
                           'mean_b4_land': float(np.mean(b4l)) if b4l else None}

    # step 2 preview: subtract the predicted pre-existing water from the SAR threshold
    def pick(rep):
        return {'pixel': {k: rep['all']['pixel'][k] for k in
                          ('tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'iou')},
                'area': {k: rep['all']['area'][k] for k in
                         ('sum_true_km2', 'sum_pred_km2', 'pooled_relative_error',
                          'median_absolute_relative_error', 'empty_tile_predicted_area_km2',
                          'empty_tiles_with_any_false_positive')},
                'sensitivity': rep['sensitivity']}

    comparison = {}
    for name, ds, res in (('val', val, sv), ('test', test, st)):
        base_preds, new_preds = {}, {}
        for r in res['rows']:
            base = (r['sar'] < SAR_THRESHOLD) & r['valid']
            pre = (r['prob'] >= p_thr) & r['valid']
            base_preds[r['id']] = base.astype(np.uint8)
            new_preds[r['id']] = (base & ~pre).astype(np.uint8)
        rep_b = evaluate_predictions(base_preds, ds)
        rep_n = evaluate_predictions(new_preds, ds)
        comparison[name] = {
            'step1': pick(rep_b), 'step2': pick(rep_n),
            'delta': {'iou': rep_n['all']['pixel']['iou'] - rep_b['all']['pixel']['iou'],
                      'f1': rep_n['all']['pixel']['f1'] - rep_b['all']['pixel']['f1'],
                      'precision': rep_n['all']['pixel']['precision'] - rep_b['all']['pixel']['precision'],
                      'recall': rep_n['all']['pixel']['recall'] - rep_b['all']['pixel']['recall'],
                      'pooled_relative_error': (rep_n['all']['area']['pooled_relative_error']
                                                - rep_b['all']['area']['pooled_relative_error'])},
            'lines': {'step1': summary_lines(rep_b), 'step2': summary_lines(rep_n)}}

    pos_m = X[y > 0].mean(0)
    neg_m = X[y < 0].mean(0)
    sd_all = X.std(0) + 1e-8

    summary = {
        'feature_effect_sizes': {n: round(float(v), 3) for n, v in
                                 zip(FEATURE_NAMES, (pos_m - neg_m) / sd_all)},
        'protocol': {
            'inputs': 'pre-disaster optical only (no SAR, no label at inference)',
            'training_target': f'sar<{SAR_WATER} positive, sar>{SAR_LAND} negative, both '
                               f'>{IGNORE_BAND}px from labelled inundation',
            'fit_on': 'train', 'p_threshold_on': 'val (agreement with the proxy)',
            'sar_threshold_for_step2': SAR_THRESHOLD,
            'test_used_for_selection': False,
            'features': FEATURE_NAMES},
        'model': {'coefficients_standardised': dict(zip(
                      FEATURE_NAMES, [round(float(v), 4) for v in model['beta']])),
                  'intercept': model['b'], 'l2': 1.0, 'loss': model['loss'],
                  'converged': model['ok'], 'iterations': model['iters'],
                  'n_training_pixels': int(len(y)), 'positives': int((y > 0).sum()),
                  'negatives': int((y < 0).sum())},
        'val_agreement_with_proxy': {'auc': sv['auc'], 'selected': best},
        'predicted_prewater': described,
        'step2_preview': comparison,
    }
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    (OUT / 'model.json').write_text(json.dumps(
        {'feature_names': FEATURE_NAMES, 'b': model['b'],
         'beta': model['beta'].tolist(), 'mu': model['mu'].tolist(),
         'sd': model['sd'].tolist(), 'p_threshold': p_thr,
         'sar_threshold': SAR_THRESHOLD, 'positive_proxy': f'sar<{SAR_WATER}',
         'negative_proxy': f'sar>{SAR_LAND}', 'ignore_band_px': IGNORE_BAND},
        indent=2), encoding='utf-8')

    draw(model, st, p_thr)
    print(json.dumps({
        'auc_val': round(sv['auc'], 4), 'p_threshold': p_thr, 'val_proxy': best,
        'val': described['val'], 'test': described['test'],
        'test': {s: {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in comparison['test'][s]['pixel'].items() if k in
                      ('precision', 'recall', 'f1', 'iou')}
                 for s in ('step1', 'step2')},
        'test_area': {s: {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in comparison['test'][s]['area'].items() if k in
                          ('sum_pred_km2', 'pooled_relative_error',
                           'median_absolute_relative_error',
                           'empty_tile_predicted_area_km2')}
                      for s in ('step1', 'step2')},
        'val_area': {s: {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in comparison['val'][s]['area'].items() if k in
                         ('sum_pred_km2', 'pooled_relative_error')}
                     for s in ('step1', 'step2')},
    }, indent=2, ensure_ascii=False))


def draw(model, st, p_thr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = np.argsort(model['beta'])
    ax.barh(np.array(FEATURE_NAMES)[order], model['beta'][order], color='#0a84ff')
    ax.axvline(0, color='k', lw=.6)
    ax.set_xlabel('standardised coefficient (log-odds of pre-existing water)')
    ax.set_title('water classifier: contribution of each optical feature', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_coefficients.png', dpi=140)
    plt.close(fig)

    rows = sorted(st['rows'], key=lambda r: -r['label'].sum())
    picks = rows[:2] + rows[-1:]
    fig, axs = plt.subplots(len(picks), 5, figsize=(14, 2.9 * len(picks)))
    for row, r in zip(np.atleast_2d(axs), picks):
        lo, hi = np.nanpercentile(r['opt_b4'][r['valid']], [2, 98])
        row[0].imshow(np.where(r['valid'], r['opt_b4'], np.nan), cmap='gray', vmin=lo, vmax=hi)
        row[0].set_title(f"{r['id']} pre-flood B4", fontsize=8)
        pre = (r['prob'] >= p_thr) & r['valid']
        row[1].imshow(pre, cmap='Blues', vmin=0, vmax=1)
        row[1].set_title('predicted pre-existing water', fontsize=8)
        base = (r['sar'] < SAR_THRESHOLD) & r['valid']
        row[2].imshow(base, cmap='Blues', vmin=0, vmax=1)
        row[2].set_title(f'step 1: SAR < {SAR_THRESHOLD:.0f}', fontsize=8)
        new = base & ~pre
        row[3].imshow(new, cmap='Blues', vmin=0, vmax=1)
        row[3].set_title('step 2: minus pre-existing water', fontsize=8)
        err = np.zeros(r['label'].shape + (3,))
        err[..., 0] = new & ~r['label'] & r['valid']
        err[..., 1] = ~new & r['label'] & r['valid']
        row[4].imshow(err)
        row[4].set_title('red FP / green FN (step 2)', fontsize=8)
        for a in row:
            a.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_masks.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()

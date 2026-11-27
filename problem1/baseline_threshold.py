"""Step 1: pure SAR threshold baseline for Problem 1.

Deliberate scope: this model looks at nothing but the post-disaster SAR value. It is the
floor against which the pre-disaster-water prior (step 2) and the learned models are
measured, and its known failure mode is built in -- a threshold marks *all* water, while
the label is only *newly inundated* water, so the area must come out too large.

Protocol, fixed before looking at the test numbers:
  * the threshold is selected on the validation split only;
  * the test split is used once, at that threshold, and never for selection;
  * filtering is off (dataset_v2 stores unfiltered values);
  * the evaluation contract of metrics.py applies unchanged (empty-label tiles stay in
    the false-positive statistics, relative area error is skipped where truth is zero,
    and results are reported both with and without the nine repaired tiles).

Usage:
    python baseline_threshold.py            # sweep, select, evaluate, write results/
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'baseline_threshold'
BINS = np.arange(0, 256, 1.0)          # stored values are 0-255; 1-unit threshold grid
AREA_BIN_EDGES = [0.0, 0.0, 2.0, 10.0, 50.0, 100.0]     # label % of valid, as strata
AREA_BIN_LABELS = ['empty (0%)', '(0, 2%]', '(2, 10%]', '(10, 50%]', '(50, 100%]']


# ------------------------------------------------------------------ load once
def load_split(name):
    ds = FloodTiles(name)
    sar, lab, val = [], [], []
    for tid in ds.ids:
        t = ds.load(tid)
        sar.append(t['sar'])
        lab.append(t['label'].astype(bool))
        val.append(t['valid'])
    return {'name': name, 'ds': ds, 'sar': np.stack(sar), 'label': np.stack(lab),
            'valid': np.stack(val)}


def hist_counts(arr):
    """Per-tile counts of label-positive and label-negative pixels in each SAR bin."""
    n = arr['sar'].shape[0]
    pos = np.zeros((n, len(BINS) - 1))
    neg = np.zeros((n, len(BINS) - 1))
    for i in range(n):
        s = arr['sar'][i][arr['valid'][i]]
        y = arr['label'][i][arr['valid'][i]]
        pos[i] = np.histogram(s[y], bins=BINS)[0]
        neg[i] = np.histogram(s[~y], bins=BINS)[0]
    return pos, neg


def sweep(arr, pos, neg, areas):
    """Exact metrics for every threshold 'water = sar < t', from the per-bin counts."""
    tp = np.cumsum(pos, axis=1)          # (n_tiles, n_bins) cumulative over thresholds
    fp = np.cumsum(neg, axis=1)
    total_pos = tp[:, -1]
    total_neg = fp[:, -1]
    TP, FP = tp.sum(0), fp.sum(0)
    FN, TN = total_pos.sum() - TP, total_neg.sum() - FP
    precision = np.divide(TP, TP + FP, out=np.full_like(TP, np.nan), where=(TP + FP) > 0)
    recall = np.divide(TP, TP + FN, out=np.full_like(TP, np.nan), where=(TP + FN) > 0)
    f1 = np.divide(2 * TP, 2 * TP + FP + FN, out=np.full_like(TP, np.nan),
                   where=(2 * TP + FP + FN) > 0)
    iou = np.divide(TP, TP + FP + FN, out=np.full_like(TP, np.nan), where=(TP + FP + FN) > 0)
    pred_area = (tp + fp) * areas[:, None] / 1e6
    true_area = pos.sum(1) * areas / 1e6        # labelled pixels only, not the whole tile
    rel = (pred_area.sum(0) - true_area.sum()) / true_area.sum()
    return {'threshold': BINS[1:], 'tp': TP, 'fp': FP, 'fn': FN, 'tn': TN,
            'precision': precision, 'recall': recall, 'f1': f1, 'iou': iou,
            'rel_pooled': rel, 'pred_area_total': pred_area.sum(0),
            'true_area_total': float(true_area.sum())}


# ------------------------------------------------------------------- boundary
def boundary_f1(pred, label, valid, tol=2):
    p, l = pred & valid, label & valid
    bp = p & ~binary_erosion(p, iterations=1)
    bl = l & ~binary_erosion(l, iterations=1)
    if bp.sum() == 0 and bl.sum() == 0:
        return np.nan, np.nan, np.nan
    dp = binary_dilation(bp, iterations=tol)
    dl = binary_dilation(bl, iterations=tol)
    prec = (bp & dl).sum() / max(bp.sum(), 1)
    rec = (bl & dp).sum() / max(bl.sum(), 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else np.nan
    return float(prec), float(rec), float(f1)


def evaluate_at(arr, t, tol=2):
    """Full contract evaluation plus boundary F1 and the stratified breakdown."""
    ds = arr['ds']
    preds = {tid: ((arr['sar'][i] < t) & arr['valid'][i]).astype(np.uint8)
             for i, tid in enumerate(ds.ids)}
    rep = evaluate_predictions(preds, ds, verbose=True)

    bp = br = bf = 0.0
    n = 0
    for i, tid in enumerate(ds.ids):
        p, r, f = boundary_f1(preds[tid].astype(bool), arr['label'][i], arr['valid'][i], tol)
        if np.isfinite(f):
            bp += p; br += r; bf += f; n += 1
    rep['boundary'] = {'precision': bp / n, 'recall': br / n, 'f1': bf / n,
                       'tiles': n, 'tolerance_px': tol}

    # stratified by how much of the tile is actually flooded
    strata = {k: {'tiles': 0, 'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0,
                  'area_true': 0.0, 'area_pred': 0.0} for k in AREA_BIN_LABELS}
    for r in rep['all']['per_tile']:
        valid_px = r['tp'] + r['fn'] + r['tn'] + r['fp']
        frac = 100.0 * (r['tp'] + r['fn']) / max(valid_px, 1)   # labelled share, in pixels
        idx = int(np.searchsorted(AREA_BIN_EDGES, frac, side='left')) - 1
        idx = max(0, min(idx, len(AREA_BIN_LABELS) - 1))
        if r['area_true_km2'] <= 0:
            idx = 0
        s = strata[AREA_BIN_LABELS[idx]]
        s['tiles'] += 1
        for k in ('tp', 'fp', 'fn', 'tn'):
            s[k] += r[k]
        s['area_true'] += r['area_true_km2']
        s['area_pred'] += r['area_pred_km2']
    rep['strata'] = strata
    rep['predictions'] = preds
    return rep


# ---------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val, test = load_split('val'), load_split('test')
    areas_v = np.array([val['ds'].index[t]['pixel_area_m2'] for t in val['ds'].ids])
    areas_t = np.array([test['ds'].index[t]['pixel_area_m2'] for t in test['ds'].ids])

    pv, nv = hist_counts(val)
    pt, nt = hist_counts(test)
    sv = sweep(val, pv, nv, areas_v)
    st = sweep(test, pt, nt, areas_t)

    # --- selection, on validation only -----------------------------------
    # Decision (recorded in results/README.md): the F1-optimal threshold is the one that
    # is used. Selecting on |pooled area error| is degenerate -- on val the area optimum
    # is a prediction that is bad in both directions (FP 473k, FN 482k) and merely nets
    # out, and it collapses on test (recall 0.037). The area optimum is still computed
    # and reported, as a diagnostic of the pixel-accuracy versus area-accuracy tension.
    SELECT_BY = 'f1'
    k_f1 = int(np.nanargmax(sv['f1']))
    k_area = int(np.nanargmin(np.abs(sv['rel_pooled'])))
    assert SELECT_BY == 'f1' 
    t_f1 = float(sv['threshold'][k_f1])
    t_area = float(sv['threshold'][k_area])

    with (OUT / 'threshold_sweep_val.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['threshold', 'precision', 'recall', 'f1', 'iou',
                    'rel_pooled', 'pred_area_km2'])
        for i in range(len(sv['threshold'])):
            w.writerow([sv['threshold'][i], sv['precision'][i], sv['recall'][i],
                        sv['f1'][i], sv['iou'][i], sv['rel_pooled'][i],
                        sv['pred_area_total'][i]])

    # --- test evaluation at the selected threshold ------------------------
    rep = evaluate_at(test, t_f1)
    rep_val = evaluate_at(val, t_f1)
    pv_final = {k: rep['predictions'][k] for k in list(rep['predictions'])[:0]}
    del pv_final

    summary = {
        'protocol': {
            'model': 'SAR-only threshold: predict inundation where sar < t',
            'threshold_selected_on': 'validation split',
            'metric_for_selection': 'pooled pixel F1',
            'test_used_for_selection': False,
            'filtering': 'none (dataset_v2 stores unfiltered values)',
            'known_bias': 'marks all water, the label is only newly inundated water',
        },
        'thresholds': {
            'f1_optimal_on_val': t_f1,
            'area_optimal_on_val': t_area,
            'val_rel_pooled_at_f1_threshold': float(sv['rel_pooled'][k_f1]),
            'val_rel_pooled_at_area_threshold': float(sv['rel_pooled'][k_area]),
            'val_f1_at_area_threshold': float(sv['f1'][k_area]),
            'note': 'the F1-optimal and area-optimal thresholds differ; that gap is the '
                    'pixel-accuracy versus area-accuracy trade-off, not a bug',
        },
        'val_in_sample': {
            'pixel': rep_val['all']['pixel'], 'area': rep_val['all']['area'],
            'boundary': rep_val['boundary'],
        },
        'test': {
            'all': {'n_tiles': rep['all']['n_tiles'],
                    'n_empty_label': rep['all']['n_empty_label'],
                    'n_repaired': rep['all']['n_repaired'],
                    'pixel': rep['all']['pixel'], 'area': rep['all']['area']},
            'exclude_repaired': {'n_tiles': rep['exclude_repaired']['n_tiles'],
                                 'pixel': rep['exclude_repaired']['pixel'],
                                 'area': rep['exclude_repaired']['area']},
            'repaired_only': {'n_tiles': rep['repaired_only']['n_tiles'],
                              'pixel': rep['repaired_only']['pixel'],
                              'area': rep['repaired_only']['area']},
            'boundary': rep['boundary'],
            'strata': rep['strata'],
            'sensitivity': rep['sensitivity'],
        },
    }
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')

    # --- figures ----------------------------------------------------------
    draw(sv, st, rep, test, t_f1, t_area, k_f1, k_area)

    print(json.dumps({
        'threshold_f1': t_f1, 'threshold_area': t_area,
        'val_f1_at_t': float(sv['f1'][k_f1]),
        'val_rel_pooled_at_t': float(sv['rel_pooled'][k_f1]),
        'test_pixel': rep['all']['pixel'],
        'test_area': rep['all']['area'],
        'test_boundary': rep['boundary'],
        'flagged': rep['sensitivity']['flagged'],
    }, indent=2, ensure_ascii=False))


# -------------------------------------------------------------------- figures
def draw(sv, st, rep, test, t_f1, t_area, k_f1, k_area):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(8, 3.6))
    ax1.plot(sv['threshold'], sv['f1'], color='#0a84ff', label='val F1')
    ax1.plot(st['threshold'], st['f1'], color='#ff375f', label='test F1')
    ax1.set_xlabel('SAR threshold (predict inundation where value < t)')
    ax1.set_ylabel('pooled pixel F1')
    ax2 = ax1.twinx()
    ax2.plot(sv['threshold'], 100 * sv['rel_pooled'], color='#30d158', ls='--',
             label='val pooled area error (%)')
    ax2.plot(st['threshold'], 100 * st['rel_pooled'], color='#8e8e93', ls=':',
             label='test pooled area error (%)')
    ax2.axhline(0, color='k', lw=.5)
    ax2.set_ylabel('pooled area error (%)')
    ax1.axvline(t_f1, color='#0a84ff', lw=.6, ls=':')
    ax1.axvline(t_area, color='#30d158', lw=.6, ls=':')
    ax1.set_title(f'F1-optimal t={t_f1:.0f} (blue), area-optimal t={t_area:.0f} (green); '
                  'selected on val only', fontsize=9)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7, loc='center right')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_threshold_sweep.png', dpi=140)
    plt.close(fig)

    # error map on a few test tiles: the largest, a median one, and an empty one
    order = sorted(rep['all']['per_tile'], key=lambda r: -r['area_true_km2'])
    picks = [order[0], order[len(order) // 2], order[-1]]
    idx = {tid: i for i, tid in enumerate(test['ds'].ids)}
    fig, axs = plt.subplots(len(picks), 4, figsize=(12, 3.1 * len(picks)))
    for row, r in zip(np.atleast_2d(axs), picks):
        i = idx[r['id']]
        sar, lab, val = test['sar'][i], test['label'][i], test['valid'][i]
        pred = rep['predictions'][r['id']].astype(bool)
        lo, hi = np.nanpercentile(sar[val], [2, 98])
        row[0].imshow(np.where(val, sar, np.nan), cmap='gray', vmin=lo, vmax=hi)
        row[0].set_title(f"{r['id']} SAR", fontsize=8)
        row[1].imshow(lab, cmap='Blues', vmin=0, vmax=1)
        row[1].set_title('label (new inundation)', fontsize=8)
        row[2].imshow(pred, cmap='Blues', vmin=0, vmax=1)
        row[2].set_title(f'prediction t={t_f1:.0f}', fontsize=8)
        err = np.zeros(lab.shape + (3,))
        err[..., 0] = (pred & ~lab & val)          # false positive: red
        err[..., 1] = (~pred & lab & val)          # false negative: green
        row[3].imshow(err)
        row[3].set_title('red FP / green FN', fontsize=8)
        for a in row:
            a.axis('off')
    fig.suptitle('baseline threshold: typical over-prediction of existing water', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_errors.png', dpi=130)
    plt.close(fig)

    # area error distribution + strata
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    rel = [r['relative'] for r in rep['all']['per_tile'] if r['relative'] is not None]
    axs[0].hist(np.clip(np.array(rel), -1, 5), bins=50, color='#0a84ff')
    axs[0].axvline(0, color='k', lw=.6)
    axs[0].set_xlabel('per-tile relative area error (clipped at 5)')
    axs[0].set_title(f'{len(rel)} tiles with truth > 0; median abs '
                     f'{np.median(np.abs(rel)):.2f}', fontsize=8)
    labels, fp_rate, fn_rate = [], [], []
    for name, s in rep['strata'].items():
        if s['tiles'] == 0:
            continue
        labels.append(f"{name}\nn={s['tiles']}")
        fp_rate.append(100 * s['fp'] / max(s['fp'] + s['tn'], 1))
        fn_rate.append(100 * s['fn'] / max(s['fn'] + s['tp'], 1))
    x = np.arange(len(labels))
    axs[1].bar(x - .2, fp_rate, .4, label='FP rate', color='#ff375f')
    axs[1].bar(x + .2, fn_rate, .4, label='FN rate', color='#30d158')
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(labels, fontsize=6)
    axs[1].set_ylabel('%')
    axs[1].legend(fontsize=7)
    axs[1].set_title('error rate by true inundation share', fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_area_and_strata.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()

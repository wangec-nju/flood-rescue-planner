"""Evaluation contract for the problem-1 models.

The three rules below are decisions, not suggestions, and they are enforced here so a
training script cannot quietly report the flattering number:

1. The 15 tiles with an all-zero label are kept as negative samples. They are scored
   like every other tile, so a model that fires on empty ground gets that counted as
   false positives. Only the per-tile *relative* area error is skipped when the truth
   area is zero; absolute errors and pooled pixel metrics still include those tiles.
2. Speckle filtering is off for the baseline. `dataset.lee_filter_enl` refuses to run
   without a measured ENL, so no placeholder value can leak into a result.
3. The 9 repaired tiles stay in the dataset. Every report is computed twice -- over all
   tiles and with those 9 removed -- and the difference is surfaced explicitly.

Typical use:

    from dataset import FloodTiles
    from metrics import evaluate_predictions

    ds = FloodTiles('test')
    preds = {tid: model_output for ...}
    report = evaluate_predictions(preds, ds)
    print(report['all']['pixel']['iou'], report['exclude_repaired']['pixel']['iou'])
    if report['sensitivity']['flagged']:
        ...  # discuss the repair assumption separately
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset_v2'

# A difference between the two subsets at or above these thresholds counts as
# "the conclusion depends on the repaired tiles" and has to be discussed on its own.
SENSITIVITY_THRESHOLDS = {'iou': 0.02, 'f1': 0.02, 'precision': 0.02,
                          'recall': 0.02, 'relative_area_error_abs': 0.05}


# ------------------------------------------------------------------ pixel level
def tile_confusion(label, pred, valid, threshold=0.5):
    """TP/FP/FN/TN for one tile, restricted to the valid mask."""
    y = (label > 0.5) & valid
    p = (pred > threshold) & valid
    return {'tp': int((y & p).sum()), 'fp': int((~y & p).sum()),
            'fn': int((y & ~p).sum()), 'tn': int((~y & ~p).sum())}


def aggregate_pixels(confusions):
    s = {k: int(sum(c[k] for c in confusions)) for k in ('tp', 'fp', 'fn', 'tn')}
    tp, fp, fn = s['tp'], s['fp'], s['fn']
    precision = tp / (tp + fp) if tp + fp else float('nan')
    recall = tp / (tp + fn) if tp + fn else float('nan')
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float('nan')
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else float('nan')
    return {**s, 'precision': precision, 'recall': recall, 'f1': f1, 'iou': iou,
            'dice': f1}


# ------------------------------------------------------------------- area level
def tile_area(label, pred, valid, pixel_area_m2, threshold=0.5):
    """Hard and soft area error for one tile.

    hard = count(pred > threshold) * area
    soft = sum(clip(pred, 0, 1)) * area      <- probability mass, the requested estimator

    `relative` is None when the true area is zero: with no ground-truth inundation a
    ratio is undefined, and writing 0 or inf there would distort any average. The
    absolute error is still returned, so false positives on empty tiles stay visible.
    """
    a_true = float((label > 0.5)[valid].sum()) * pixel_area_m2 / 1e6
    a_hard = float((pred > threshold)[valid].sum()) * pixel_area_m2 / 1e6
    a_soft = float(np.clip(pred.astype(np.float64), 0.0, 1.0)[valid].sum()) * pixel_area_m2 / 1e6
    return {'area_true_km2': a_true, 'area_pred_km2': a_hard,
            'area_pred_soft_km2': a_soft,
            'signed_error_km2': a_hard - a_true,          # positive = over-prediction
            'signed_error_soft_km2': a_soft - a_true,
            'relative': None if a_true <= 0 else (a_hard - a_true) / a_true,
            'relative_soft': None if a_true <= 0 else (a_soft - a_true) / a_true}


def aggregate_areas(per_tile):
    """Pooled area totals plus the relative-error average over tiles that have truth."""
    nz = [t for t in per_tile if t['relative'] is not None]
    empty = [t for t in per_tile if t['relative'] is None]
    return {
        'sum_true_km2': float(sum(t['area_true_km2'] for t in per_tile)),
        'sum_pred_km2': float(sum(t['area_pred_km2'] for t in per_tile)),
        'sum_signed_error_km2': float(sum(t['signed_error_km2'] for t in per_tile)),
        'sum_absolute_error_km2': float(sum(abs(t['signed_error_km2']) for t in per_tile)),
        'mean_relative_error': float(np.mean([t['relative'] for t in nz])) if nz else None,
        'median_absolute_relative_error':
            float(np.median([abs(t['relative']) for t in nz])) if nz else None,
        'n_tiles_scored_for_relative': len(nz),
        'n_empty_truth_tiles': len(empty),
        'empty_tile_predicted_area_km2': float(sum(t['area_pred_km2'] for t in empty)),
        'empty_tiles_with_any_false_positive':
            int(sum(1 for t in empty if t['area_pred_km2'] > 0)),
        # Pooled relative error is the stable headline: the per-tile mean is dominated by
        # tiles whose true area is a few pixels, where any error becomes thousands of
        # percent. Report both, but do not select a model on the per-tile mean.
        'sum_pred_soft_km2': float(sum(t['area_pred_soft_km2'] for t in per_tile)),
        'sum_signed_error_soft_km2': float(sum(t['signed_error_soft_km2'] for t in per_tile)),
        'pooled_relative_error_soft':
            (float((sum(t['area_pred_soft_km2'] for t in per_tile)
                    - sum(t['area_true_km2'] for t in per_tile))
                   / sum(t['area_true_km2'] for t in per_tile))
             if sum(t['area_true_km2'] for t in per_tile) > 0 else None),
        'median_absolute_relative_error_soft':
            (float(np.median([abs(t['relative_soft']) for t in per_tile
                              if t['relative_soft'] is not None]))
             if any(t['relative_soft'] is not None for t in per_tile) else None),
        'empty_tile_predicted_soft_km2':
            float(sum(t['area_pred_soft_km2'] for t in per_tile if t['relative'] is None)),
        'pooled_relative_error': (float((sum(t['area_pred_km2'] for t in per_tile)
                                         - sum(t['area_true_km2'] for t in per_tile))
                                        / sum(t['area_true_km2'] for t in per_tile))
                                  if sum(t['area_true_km2'] for t in per_tile) > 0 else None),
    }


# -------------------------------------------------------------------- reporting
def evaluate_predictions(preds, dataset, verbose=False, threshold=0.5):
    """Score one prediction per tile, three ways.

    'all'              every tile in the split, including the empty-label negatives
    'exclude_repaired' the 9 repaired tiles removed, to test whether they drive anything
    'repaired_only'    just those tiles, so the repair assumption can be judged on its
                       own instead of hiding inside a pool of 600 other tiles
    """
    per_tile = []
    for tid in dataset.ids:
        if tid not in preds:
            raise KeyError(f'missing prediction for tile {tid}')
        t = dataset.load(tid)
        pred = np.asarray(preds[tid], dtype=np.float32)
        if pred.shape != t['label'].shape:
            raise ValueError(f'{tid}: prediction shape {pred.shape} != {t["label"].shape}')
        c = tile_confusion(t['label'], pred, t['valid'], threshold)
        a = tile_area(t['label'], pred, t['valid'], t['meta']['pixel_area_m2'],
                      threshold)
        per_tile.append({'id': tid, 'repaired': bool(dataset.index[tid]['label_repaired']),
                         **c, **a})

    def bundle(rows):
        return {'n_tiles': len(rows),
                'n_empty_label': int(sum(1 for r in rows if r['area_true_km2'] <= 0)),
                'n_repaired': int(sum(1 for r in rows if r['repaired'])),
                'pixel': aggregate_pixels(rows),
                'area': aggregate_areas(rows),
                'per_tile': rows if verbose else None}

    all_tiles = bundle(per_tile)
    kept = [r for r in per_tile if not r['repaired']]
    only = [r for r in per_tile if r['repaired']]
    excl = bundle(kept)
    rep = bundle(only)
    # Comparing the repaired tiles with the rest only makes sense where an IoU exists:
    # several of the repaired tiles carry an all-zero label, and scoring them against
    # "no inundation" would flag the repair for the wrong reason.
    rep_pos = bundle([r for r in only if r['area_true_km2'] > 0])
    rest_pos = bundle([r for r in kept if r['area_true_km2'] > 0])
    return {'all': all_tiles, 'exclude_repaired': excl, 'repaired_only': rep,
            'repaired_with_truth': rep_pos, 'rest_with_truth': rest_pos,
            'n_excluded_repaired': len(per_tile) - len(kept),
            'sensitivity': compare(all_tiles, excl, rep_pos, rest_pos)}


def compare(a, b, rep=None, rest=None):
    """How much the subsets disagree on each headline metric."""
    deltas = {
        'iou': b['pixel']['iou'] - a['pixel']['iou'],
        'f1': b['pixel']['f1'] - a['pixel']['f1'],
        'precision': b['pixel']['precision'] - a['pixel']['precision'],
        'recall': b['pixel']['recall'] - a['pixel']['recall'],
    }
    ra, rb = a['area']['mean_relative_error'], b['area']['mean_relative_error']
    deltas['relative_area_error_abs'] = (None if ra is None or rb is None
                                         else abs(rb) - abs(ra))
    flagged = any(abs(deltas[k]) > SENSITIVITY_THRESHOLDS[k]
                  for k in ('iou', 'f1', 'precision', 'recall')
                  if deltas[k] is not None and np.isfinite(deltas[k]))
    if deltas['relative_area_error_abs'] is not None:
        flagged = flagged or abs(deltas['relative_area_error_abs']) > \
            SENSITIVITY_THRESHOLDS['relative_area_error_abs']

    # Dropping the repaired tiles also removes whatever empty-label tiles they contain,
    # so the 'exclude' comparison is not a clean control. Quote the overlap.
    extra = {'n_empty_lost_by_excluding': a['n_empty_label'] - b['n_empty_label'],
             'delta_repaired_vs_rest': None}
    if rep is not None and rest is not None and rep['n_tiles'] > 0 and rest['n_tiles'] > 0:
        d = {'iou': rep['pixel']['iou'] - rest['pixel']['iou'],
             'f1': rep['pixel']['f1'] - rest['pixel']['f1'],
             'precision': rep['pixel']['precision'] - rest['pixel']['precision'],
             'recall': rep['pixel']['recall'] - rest['pixel']['recall']}
        d = {k: (None if v is None or not np.isfinite(v) else v) for k, v in d.items()}
        extra['delta_repaired_vs_rest'] = d
        extra['n_repaired_with_truth'] = rep['n_tiles']
        # A repair that matters shows up as those tiles behaving differently from the rest.
        if any(abs(v) > 0.05 for v in d.values() if v is not None):
            flagged = True
    elif rep is not None:
        extra['n_repaired_with_truth'] = rep['n_tiles']
        extra['repaired_vs_rest_note'] = ('no repaired tile in this evaluation carries a '
                                          'non-zero label, so the pixel metrics cannot '
                                          'separate the repair effect here')

    return {'delta_excluding_repaired': deltas, 'flagged': bool(flagged),
            'thresholds': SENSITIVITY_THRESHOLDS, **extra,
            'note': 'flagged means the headline conclusion moves when the repaired tiles '
                    'are isolated or removed, so the repair assumption must be discussed '
                    'separately instead of reporting only the better subset'}


def summary_lines(report):
    out = []

    def f4(v):
        return 'n/a' if v is None or not np.isfinite(v) else f'{v:.4f}'

    for name in ('all', 'exclude_repaired', 'repaired_only'):
        r = report[name]
        px, ar = r['pixel'], r['area']
        head = (f'{name:17s} n={r["n_tiles"]:4d} (empty {r["n_empty_label"]:2d}, '
                f'repaired {r["n_repaired"]})  IoU={f4(px["iou"])} F1={f4(px["f1"])} '
                f'P={f4(px["precision"])} R={f4(px["recall"])}  '
                f'dA={ar["sum_signed_error_km2"]:+.3f} km2 (|dA|={ar["sum_absolute_error_km2"]:.3f})  '
                f'rel_pooled={f4(ar["pooled_relative_error"])} '
                f'(soft {f4(ar["pooled_relative_error_soft"])}) '
                f'rel_median_abs={f4(ar["median_absolute_relative_error"])}')
        out.append(head)
    s = report['sensitivity']
    out.append(f'sensitivity flagged={s["flagged"]}  '
               f'deltas_excl={{{", ".join(f"{k}: {v:+.4f}" for k, v in s["delta_excluding_repaired"].items() if v is not None)}}}')
    if s.get('delta_repaired_vs_rest'):
        out.append('  repaired-vs-rest (tiles with truth only, n=%d) deltas='
                   % s.get('n_repaired_with_truth', 0)
                   + ', '.join(f'{k}: {v:+.4f}'
                               for k, v in s['delta_repaired_vs_rest'].items()
                               if v is not None))
    elif s.get('repaired_vs_rest_note'):
        out.append('  ' + s['repaired_vs_rest_note'])
    out.append(f'  excluding the repaired tiles also drops {s["n_empty_lost_by_excluding"]} '
               f'empty-label tile(s): quote both sets')
    return out


# ---------------------------------------------------------------------- self-test
def held_out(root=DATA):
    """val + test together: the only split pair that has enough empty and repaired
    tiles for the two diagnostics the evaluation contract asks for."""
    from dataset import FloodTiles, read_splits
    ids = read_splits(root)['ids']
    return FloodTiles(split=None, root=root, ids=sorted(ids['val'] + ids['test']))


if __name__ == '__main__':
    from dataset import FloodTiles

    sets = {'test': FloodTiles('test'),
            'val+test': held_out()}
    for name, ds in sets.items():
        print(f'\n=== {name}: {len(ds)} tiles, '
              f'{sum(1 for t in ds.ids if ds.index[t]["label_repaired"])} repaired, '
              f'{sum(1 for t in ds.ids if ds.index[t]["empty_label"])} empty-label ===')
        preds = {t: (np.nan_to_num(ds.load(t)['sar'], nan=255) < 50).astype(np.uint8)
                 for t in ds.ids}
        rep = evaluate_predictions(preds, ds)
        print('  [sar<50, sanity check only -- not the baseline model]')
        for line in summary_lines(rep):
            print('  ' + line)
        ar = rep['all']['area']
        print(f'  empty-truth tiles: {ar["n_empty_truth_tiles"]}, '
              f'predicted non-empty: {ar["empty_tiles_with_any_false_positive"]}, '
              f'area invented there {ar["empty_tile_predicted_area_km2"]:.4f} km2')

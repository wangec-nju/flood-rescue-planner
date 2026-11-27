"""LightGBM version of the pixel classifier, for comparison with the hand-written booster.

Why this exists: when the pipeline was first built the machine was offline and neither
LightGBM nor scikit-learn could be installed, so gbdt_model.py implements histogram Newton
boosting by hand. The network is now available, so this runs the real thing on identical
features, identical split, identical threshold protocol, and identical weights -- the only
thing that changes is the boosting library.

Two configurations are reported:

  lgbm_es     early stopping on val (standard practice, but val then influences the number
              of trees, so its score is slightly optimistic)
  lgbm_fixed  150 rounds, i.e. the same capacity budget as the hand-written model, which
              never looked at val during fitting

Both then pick their probability threshold on val by pooled pixel F1 and are scored on test
exactly once through metrics.py.
"""
from pathlib import Path
import json
import numpy as np
import lightgbm as lgb

from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines
from rf_model import FEATURES, features, sample_training
from gbdt_model import run_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'gbdt_lgbm'
P_GRID = [round(p, 2) for p in np.arange(0.10, 0.91, 0.02)]


class PosOnly:
    """run_split expects a 1-D positive-class probability, which is what the
    hand-written booster returns; LGBMClassifier gives (n, 2) instead."""

    def __init__(self, model):
        self.model = model

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

PARAMS = dict(objective='binary', num_leaves=63, learning_rate=0.05,
              min_child_samples=40, feature_fraction=0.6, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, n_jobs=24, verbose=-1, random_state=0)


def val_matrix(ds, stride=4):
    """Subsampled val pixels, enough for early stopping without holding 0.5 GB."""
    Xs, ys = [], []
    for tid in ds.ids:
        t = ds.load(tid)
        X = features(t['opt'], t['sar'], t['valid'])[::stride, ::stride]
        y = (t['label'][::stride, ::stride] > 0)
        v = t['valid'][::stride, ::stride]
        Xs.append(X[v])
        ys.append(y[v].astype(np.float32))
    return np.concatenate(Xs), np.concatenate(ys)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    train, val, test = FloodTiles('train'), FloodTiles('val'), FloodTiles('test')

    X, y = sample_training(train.ids, train, rng)
    pos = float(y.mean())
    w = np.where(y > 0, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
    Xv, yv = val_matrix(val)
    print(f'train {X.shape[0]} pixels | val early-stop {Xv.shape[0]} pixels | pos rate {pos:.4f}', flush=True)

    rows = {}

    # ---- 1) with early stopping on val
    m_es = lgb.LGBMClassifier(**(PARAMS | {'n_estimators': 2000}))
    m_es.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_metric='binary_logloss',
             callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iter = int(m_es.best_iteration_ or m_es.n_estimators_)
    print(f'  early stopping -> {best_iter} trees', flush=True)

    # ---- 2) fixed 150 trees (same budget as the hand-written model)
    m_fx = lgb.LGBMClassifier(**(PARAMS | {'n_estimators': 150}))
    m_fx.fit(X, y, sample_weight=w)

    for tag, model, meta in (('lgbm_es', m_es, {'trees': best_iter, 'early_stopping': 'val'}),
                             ('lgbm_fixed', m_fx, {'trees': 150, 'early_stopping': None})):
        val_probs, _, best = run_split(val.ids, val, PosOnly(model), P_GRID)
        p_thr = best['p']
        test_probs, _, _ = run_split(test.ids, test, PosOnly(model), [p_thr])

        def preds(ds, probs):
            return {tid: ((probs[tid] >= p_thr) & ds.load(tid)['valid']).astype(np.uint8)
                    for tid in ds.ids}

        rep = evaluate_predictions(preds(test, test_probs), test)
        rep_v = evaluate_predictions(preds(val, val_probs), val)
        rows[tag] = {'config': meta | {'p_threshold': p_thr, 'val': best},
                     'test': {'pixel': rep['all']['pixel'], 'area': rep['all']['area'],
                              'lines': summary_lines(rep),
                              'flagged': rep['sensitivity']['flagged']},
                     'val_in_sample': {'pixel': rep_v['all']['pixel'],
                                       'area': rep_v['all']['area']}}

    imp = m_es.booster_.feature_importance(importance_type='gain')
    imp = imp / max(imp.sum(), 1e-9)
    rf = json.loads((ROOT / 'results' / 'rf' / 'results.json').read_text(encoding='utf-8'))
    mine = json.loads((ROOT / 'results' / 'gbdt' / 'results.json').read_text(encoding='utf-8'))

    summary = {
        'protocol': {'features': FEATURES, 'fit_on': 'train',
                     'threshold_on': 'val (pooled pixel F1)',
                     'test_used_for_selection': False,
                     'params': {k: v for k, v in PARAMS.items()},
                     'library': f'lightgbm {lgb.__version__}'},
        'results': rows,
        'feature_importance_gain': {n: round(float(v), 4) for n, v in zip(FEATURES, imp)},
        'comparison': {
            'hand_written_gbdt': {'iou': mine['test']['pixel']['iou'],
                                  'f1': mine['test']['pixel']['f1'],
                                  'recall': mine['test']['pixel']['recall'],
                                  'precision': mine['test']['pixel']['precision'],
                                  'area': mine['test']['area']['pooled_relative_error']},
            'random_forest': {'iou': rf['test']['pixel']['iou'], 'f1': rf['test']['pixel']['f1'],
                              'area': rf['test']['area']['pooled_relative_error']},
            'lightgbm_es': {'iou': rows['lgbm_es']['test']['pixel']['iou'],
                            'f1': rows['lgbm_es']['test']['pixel']['f1'],
                            'recall': rows['lgbm_es']['test']['pixel']['recall'],
                            'precision': rows['lgbm_es']['test']['pixel']['precision'],
                            'area': rows['lgbm_es']['test']['area']['pooled_relative_error']},
            'lightgbm_fixed': {'iou': rows['lgbm_fixed']['test']['pixel']['iou'],
                               'f1': rows['lgbm_fixed']['test']['pixel']['f1'],
                               'recall': rows['lgbm_fixed']['test']['pixel']['recall'],
                               'precision': rows['lgbm_fixed']['test']['pixel']['precision'],
                               'area': rows['lgbm_fixed']['test']['area']['pooled_relative_error']},
        },
    }
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    draw(imp, test, test_probs, p_thr)

    print(json.dumps({'early_stop_trees': best_iter,
                      'comparison': summary['comparison']}, indent=2, ensure_ascii=False))
    print('\n' + '\n'.join(rows['lgbm_es']['test']['lines']))


def draw(imp, ds, probs, p_thr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = np.argsort(imp)
    ax.barh(np.array(FEATURES)[order], imp[order], color='#30d158')
    ax.set_xlabel('gain share')
    ax.set_title('LightGBM: feature contribution (gain)', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_importance.png', dpi=140)
    plt.close(fig)

    rows = [(tid, float(ds.load(tid)['label'].sum()), ds.load(tid), probs[tid]) for tid in ds.ids]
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
        row[2].set_title(f'LightGBM p>={p_thr}', fontsize=8)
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

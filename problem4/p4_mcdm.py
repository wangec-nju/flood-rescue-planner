"""Problem 4: weights, TOPSIS, and how stable the ranking is.

Three weighting routes are combined, as the notes ask for: a subjective AHP matrix, an objective
entropy weight, and a game-theoretic combination of the two that minimises the deviation from
both. The units are then ranked by TOPSIS, and the notes' Monte Carlo step is applied to the
weights so that the output carries a rank interval instead of a single ordinal.

Simplifications, stated rather than hidden:
  * units are 1 km cells, not weighted Voronoi around the 17 township seats, because the seats and
    their official areas are absent from the data pack;
  * island population from the road graph is not computed, so vulnerability rests on distance to
    the nearest medical facility, distance to the county edge and mean HAND of the flooded part;
  * only one MCDM family (TOPSIS) is used, so there is no second-method cross-check.

Indicators are oriented so that larger always means more severe. HAND enters as a cost: higher
ground inside the flooded footprint means the water there was shallower.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'p4_mcdm'
OUT.mkdir(parents=True, exist_ok=True)
UNITS = ROOT / 'results' / 'p4_units' / 'units.csv'
N_MC = 500
TOP_K = 20

# benefit (+) or cost (-), and the AHP pairwise preference over these ten
INDICATORS = [
    ('flood_km2', '+'), ('flood_share', '+'), ('intensity', '+'),
    ('pop_in_flood_proxy', '+'), ('buildings_in_flood', '+'),
    ('road_km_in_flood', '+'), ('cropland_km2', '+'),
    ('dist_medical_km', '+'), ('dist_edge_km', '+'), ('hand_mean_flood', '-'),
]
# Saaty-style pairwise matrix: row i vs column j, 1 = equal, 9 = i far more important
AHP = np.array([
    [1, 3, 2, 4, 5, 6, 4, 3, 3, 2],   # flood_km2
    [1/3, 1, 1, 2, 3, 4, 2, 2, 2, 1],  # flood_share
    [1/2, 1, 1, 3, 4, 5, 3, 2, 2, 1],  # intensity
    [1/4, 1/2, 1/3, 1, 2, 3, 1, 1, 1, 1/2],   # pop
    [1/5, 1/3, 1/4, 1/2, 1, 2, 1/2, 1/2, 1/2, 1/3],   # buildings
    [1/6, 1/4, 1/5, 1/3, 1/2, 1, 1/3, 1/3, 1/3, 1/4],  # roads
    [1/4, 1/2, 1/3, 1, 2, 3, 1, 1, 1, 1/2],   # cropland
    [1/3, 1/2, 1/2, 1, 2, 3, 1, 1, 1, 1/2],   # dist medical
    [1/3, 1/2, 1/2, 1, 2, 3, 1, 1, 1, 1/2],   # dist edge
    [1/2, 1, 1, 2, 3, 4, 2, 2, 2, 1],  # hand
], float)


def ahp_weights(A):
    w, v = np.linalg.eig(A)
    k = int(np.argmax(w.real))
    lam = float(w[k].real)
    wt = np.abs(v[:, k].real)
    wt /= wt.sum()
    n = A.shape[0]
    ci = (lam - n) / (n - 1)
    ri = {1: 0, 2: 0, 3: .58, 4: .9, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}[n]
    return wt, {'lambda_max': lam, 'CI': ci, 'CR': ci / ri if ri else 0.0}


def entropy_weights(X):
    P = (X + 1e-12) / (X + 1e-12).sum(0)
    k = 1.0 / np.log(len(X))
    e = -k * (P * np.log(P + 1e-12)).sum(0)
    d = np.clip(1 - e, 0, None)
    return d / max(d.sum(), 1e-12), {'entropy': e.tolist()}


def game_combine(w1, w2):
    """Minimise ||a1 w1 + a2 w2 - wk|| over both, the standard two-route combination."""
    W = np.vstack([w1, w2])
    G = W @ W.T
    d = np.array([w1 @ w1, w2 @ w2])
    try:
        a = np.linalg.solve(G, d)
    except np.linalg.LinAlgError:
        a = np.array([0.5, 0.5])
    a = np.clip(a, 0, None)
    if a.sum() <= 0:
        a = np.array([0.5, 0.5])
    a = np.abs(a) / np.abs(a).sum()
    return a[0] * w1 + a[1] * w2, {'alpha_ahp': float(a[0]), 'alpha_entropy': float(a[1])}


def topsis(X, w):
    V = X * w
    best, worst = V.max(0), V.min(0)
    dp = np.sqrt(((V - best) ** 2).sum(1))
    dn = np.sqrt(((V - worst) ** 2).sum(1))
    return dn / np.maximum(dp + dn, 1e-12)


def main():
    df = pd.read_csv(UNITS, encoding='utf-8')
    sub = df[df.flood_km2 > 0].reset_index(drop=True)
    print(f'参与排序的单元 {len(sub)}（有淹没的县内单元）')

    M = sub[[c for c, _ in INDICATORS]].to_numpy(float)
    signs = np.array([1 if s == '+' else -1 for _, s in INDICATORS])
    M = np.nan_to_num(M, nan=0.0)
    lo, hi = M.min(0), M.max(0)
    X = (M - lo) / np.maximum(hi - lo, 1e-12)
    X[:, signs < 0] = 1 - X[:, signs < 0]          # cost indicators flipped

    w_ahp, ahp_info = ahp_weights(AHP)
    w_ent, ent_info = entropy_weights(X)
    w, comb_info = game_combine(w_ahp, w_ent)

    names = [c for c, _ in INDICATORS]
    print('\n=== 权重 ===')
    print('  指标                     AHP     熵权    组合')
    for i, n in enumerate(names):
        print(f'  {n:22s} {w_ahp[i]:.4f}  {w_ent[i]:.4f}  {w[i]:.4f}')
    print(f'  AHP 一致性: CR = {ahp_info["CR"]:.4f} '
          f'({"通过" if ahp_info["CR"] < 0.1 else "未通过"})')

    score = topsis(X, w)
    rank = (-score).argsort().argsort() + 1
    sub['score'] = score
    sub['rank'] = rank

    # ---------------------------------------------------------------- Monte Carlo over weights
    print(f'\n=== 蒙特卡罗（{N_MC} 次权重扰动）===', flush=True)
    rng = np.random.default_rng(0)
    k = 60.0
    ranks = np.empty((N_MC, len(sub)), np.int32)
    for t in range(N_MC):
        wp = rng.dirichlet(np.maximum(w * k, 1e-6))
        s = topsis(X, wp)
        ranks[t] = (-s).argsort().argsort() + 1
    sub['rank_p05'] = np.percentile(ranks, 5, axis=0)
    sub['rank_p95'] = np.percentile(ranks, 95, axis=0)
    sub['rank_median'] = np.median(ranks, axis=0)
    sub['top20_freq'] = (ranks <= TOP_K).mean(0)
    sub['rank_span'] = sub['rank_p95'] - sub['rank_p05']

    sub = sub.sort_values('rank')
    sub.to_csv(OUT / 'ranking.csv', index=False, encoding='utf-8')

    print(sub.head(10)[['unit_id', 'flood_km2', 'flood_share', 'pop_in_flood_proxy',
                         'buildings_in_flood', 'dist_medical_km', 'score', 'rank',
                         'rank_p05', 'rank_p95', 'top20_freq']]
          .to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    stable = sub[sub.top20_freq >= 0.8]
    print(f'\n前 20 名中，在 ≥80% 扰动下仍在前 20 的单元: {int((sub.top20_freq>=0.8).sum())}')
    print(f'排名区间宽度中位 {sub.rank_span.median():.0f}')

    weights_doc = {'indicators': names, 'signs': [s for _, s in INDICATORS],
                   'ahp': w_ahp.tolist(), 'entropy': w_ent.tolist(), 'combined': w.tolist(),
                   'ahp_diagnostics': ahp_info, 'entropy_diagnostics': ent_info,
                   'game_theory': comb_info,
                   'n_units': int(len(sub)), 'n_mc': N_MC, 'dirichlet_concentration': k,
                   'caveats': ['1 km cells, not weighted Voronoi: township seats/areas absent',
                               'single MCDM family (TOPSIS), no VIKOR cross-check',
                               'island population not computed; vulnerability uses distance and HAND']}
    (OUT / 'weights.json').write_text(json.dumps(weights_doc, indent=2, ensure_ascii=False),
                                      encoding='utf-8')

    top = sub.head(10)[['unit_id', 'flood_km2', 'pop_in_flood_proxy', 'buildings_in_flood',
                        'score', 'rank', 'rank_p05', 'rank_p95']].to_dict('records')
    summary = {'n_units_ranked': int(len(sub)),
               'top10': top,
               'n_stable_top20': int((sub.top20_freq >= 0.8).sum()),
               'median_rank_span': float(sub.rank_span.median()),
               'cr': ahp_info['CR'],
               'weights_combined': {n: round(float(x), 4) for n, x in zip(names, w)},
               'alpha_ahp': comb_info['alpha_ahp']}
    (OUT / 'ranking_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                              encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

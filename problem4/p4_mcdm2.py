"""Problem 4, extended: twelve indicators, two MCDM families, and the disagreement between them.

Adds what the notes list and the first pass lacked: critical facilities as an exposure indicator and
island population as a vulnerability indicator, bringing the set to 3 hazard + 5 exposure +
4 vulnerability = 12. It also runs VIKOR beside TOPSIS, so the ranking can be checked against a
second method instead of resting on one.

The AHP matrix keeps the ten judged comparisons of the first pass and extends them with the two new
rows, scaled from the most comparable existing indicator and made reciprocal, so the added rows
carry a judgement rather than a fabricated consistency.

VIKOR needs two acceptance tests and both are reported: a ranking is only "acceptable" if the
leader beats the runner-up by more than 1/(n-1) in Q, and if the leader also leads on at least one
of S or R. Reporting Q ranks without those tests is the usual way VIKOR is misused.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
import p4_cfg
UNITS = p4_cfg.units_csv()
OUT = p4_cfg.base('p4_mcdm2')
OUT.mkdir(parents=True, exist_ok=True)
N_MC = 500
TOP_K = 20

# (name, sign, group, comparability anchor for the AHP extension)
INDICATORS = [
    ('flood_km2', '+', 'H'), ('flood_share', '+', 'H'), ('intensity', '+', 'H'),
    ('pop_in_flood_proxy', '+', 'E'), ('buildings_in_flood', '+', 'E'),
    ('road_km_in_flood', '+', 'E'), ('cropland_km2', '+', 'E'), ('facility_count', '+', 'E'),
    ('hand_mean_flood', '-', 'V'), ('dist_medical_km', '+', 'V'), ('dist_edge_km', '+', 'V'),
    ('island_pop', '+', 'V'),
]
BASE10 = np.array([
    [1, 3, 2, 4, 5, 6, 4, 3, 3, 2],
    [1/3, 1, 1, 2, 3, 4, 2, 2, 2, 1],
    [1/2, 1, 1, 3, 4, 5, 3, 2, 2, 1],
    [1/4, 1/2, 1/3, 1, 2, 3, 1, 1, 1, 1/2],
    [1/5, 1/3, 1/4, 1/2, 1, 2, 1/2, 1/2, 1/2, 1/3],
    [1/6, 1/4, 1/5, 1/3, 1/2, 1, 1/3, 1/3, 1/3, 1/4],
    [1/4, 1/2, 1/3, 1, 2, 3, 1, 1, 1, 1/2],
    [1/3, 1/2, 1/2, 1, 2, 3, 1, 1, 1, 1/2],
    [1/3, 1/2, 1/2, 1, 2, 3, 1, 1, 1, 1/2],
    [1/2, 1, 1, 2, 3, 4, 2, 2, 2, 1],
], float)
OLD = ['flood_km2', 'flood_share', 'intensity', 'pop_in_flood_proxy', 'buildings_in_flood',
       'road_km_in_flood', 'cropland_km2', 'dist_medical_km', 'dist_edge_km', 'hand_mean_flood']
NEW_ANCHOR = {'facility_count': ('buildings_in_flood', 1.5), 'island_pop': ('pop_in_flood_proxy', 1.5)}


def ahp_extend():
    names = [n for n, _, _ in INDICATORS]
    A = np.zeros((len(names), len(names)))
    pos = {n: i for i, n in enumerate(names)}
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if ni in OLD and nj in OLD:
                A[i, j] = BASE10[OLD.index(ni), OLD.index(nj)]
            elif ni in NEW_ANCHOR and nj in OLD:
                anchor, k = NEW_ANCHOR[ni]
                A[i, j] = BASE10[OLD.index(anchor), OLD.index(nj)] * k
            elif ni in OLD and nj in NEW_ANCHOR:
                anchor, k = NEW_ANCHOR[nj]
                A[i, j] = BASE10[OLD.index(ni), OLD.index(anchor)] / k
            elif ni in NEW_ANCHOR and nj in NEW_ANCHOR:
                if ni == nj:
                    A[i, j] = 1.0
                else:
                    a1, k1 = NEW_ANCHOR[ni]; a2, k2 = NEW_ANCHOR[nj]
                    A[i, j] = (BASE10[OLD.index(a1), OLD.index(a2)] * k1) / k2
    return A, names


def ahp_weights(A):
    w, v = np.linalg.eig(A)
    k = int(np.argmax(w.real)); lam = float(w[k].real)
    wt = np.abs(v[:, k].real); wt /= wt.sum()
    n = A.shape[0]
    ci = (lam - n) / (n - 1)
    ri = {10: 1.49, 11: 1.51, 12: 1.54}[n]
    return wt, {'lambda_max': lam, 'CI': ci, 'CR': ci / ri}


def entropy_weights(X):
    P = (X + 1e-12) / (X + 1e-12).sum(0)
    e = -(1 / np.log(len(X))) * (P * np.log(P + 1e-12)).sum(0)
    d = np.clip(1 - e, 0, None)
    return d / max(d.sum(), 1e-12), {'entropy': e.tolist()}


def game_combine(w1, w2):
    W = np.vstack([w1, w2]); G = W @ W.T
    d = np.array([w1 @ w1, w2 @ w2])
    try:
        a = np.linalg.solve(G, d)
    except np.linalg.LinAlgError:
        a = np.array([.5, .5])
    a = np.clip(a, 0, None)
    if a.sum() <= 0:
        a = np.array([.5, .5])
    a = np.abs(a) / np.abs(a).sum()
    return a[0] * w1 + a[1] * w2, {'alpha_ahp': float(a[0]), 'alpha_entropy': float(a[1])}


def topsis(X, w):
    V = X * w
    dp = np.sqrt(((V - V.max(0)) ** 2).sum(1))
    dn = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    return dn / np.maximum(dp + dn, 1e-12)


def vikor(X, w, v=0.5):
    best, worst = X.max(0), X.min(0)
    span = np.maximum(best - worst, 1e-12)
    d = (best - X) / span
    S = (w * d).sum(1)
    R = (w * d).max(1)
    Sstar, Sminus = S.min(), S.max()
    Rstar, Rminus = R.min(), R.max()
    Q = v * (S - Sstar) / max(Sminus - Sstar, 1e-12) + \
        (1 - v) * (R - Rstar) / max(Rminus - Rstar, 1e-12)
    return Q, S, R


def main():
    df = pd.read_csv(UNITS, encoding='utf-8')
    sub = df[df.flood_km2 > 0].reset_index(drop=True)
    missing = [c for c, _, _ in INDICATORS if c not in sub.columns]
    if missing:
        raise SystemExit(f'missing indicator columns: {missing}; run p4_ext.py first')
    print(f'参与排序的单元 {len(sub)}，指标 {len(INDICATORS)} 项')

    A, names = ahp_extend()
    M = np.nan_to_num(sub[names].to_numpy(float), nan=0.0)
    lo, hi = M.min(0), M.max(0)
    X = (M - lo) / np.maximum(hi - lo, 1e-12)
    signs = np.array([1 if s == '+' else -1 for _, s, _ in INDICATORS])
    X[:, signs < 0] = 1 - X[:, signs < 0]

    w_ahp, ahp_info = ahp_weights(A)
    w_ent, ent_info = entropy_weights(X)
    w, comb = game_combine(w_ahp, w_ent)
    print(f'\nAHP CR = {ahp_info["CR"]:.4f} ({len(names)}x{len(names)})，'
          f'博弈论 alpha_ahp={comb["alpha_ahp"]:.3f}')

    print('\n=== 权重（12 项）===')
    print('  指标                    组   AHP     熵权    组合')
    for i, (n, _, g) in enumerate(INDICATORS):
        print(f'  {n:22s} {g}  {w_ahp[i]:.4f}  {w_ent[i]:.4f}  {w[i]:.4f}')

    score = topsis(X, w)
    rank_t = (-score).argsort().argsort() + 1
    Q, S, R = vikor(X, w)
    order_q = np.argsort(Q)
    rank_v = np.empty(len(Q), int); rank_v[order_q] = np.arange(1, len(Q) + 1)

    rho = float(spearmanr(rank_t, rank_v).statistic)
    top_t = set(np.argsort(-score)[:TOP_K]); top_v = set(order_q[:TOP_K])
    overlap = len(top_t & top_v)
    print(f'\n=== 两套 MCDM 的一致性 ===')
    print(f'  Spearman 秩相关 {rho:.4f}')
    print(f'  前 {TOP_K} 名重叠 {overlap}/{TOP_K}')

    # VIKOR acceptance tests
    n = len(Q)
    dq = Q[order_q[1]] - Q[order_q[0]]
    accept_advantage = dq >= 1.0 / (n - 1)
    # VIKOR's second test is that the alternative ranked first by Q must ALSO be ranked first by S
    # or by R over the whole set. Comparing it with the runner-up instead -- "is rank1 better than
    # rank2 on S?" -- asks a far weaker question, almost always passes, and hides a real
    # disagreement about which unit is worst.
    s_opt, r_opt = int(np.argmin(S)), int(np.argmin(R))
    accept_stability = (s_opt == order_q[0]) or (r_opt == order_q[0])
    print(f'  VIKOR 检验: 优势阈值 1/(n-1)={1/(n-1):.2e}, 实际 ΔQ={dq:.2e} -> '
          f'{"通过" if accept_advantage else "未通过"}')
    print(f'  稳定性检验（首位须为全局 S 或 R 最小）: {"通过" if accept_stability else "未通过"}')
    print(f'    Q 首位 {sub.unit_id[order_q[0]]}  S 最优 {sub.unit_id[s_opt]}  '
          f'R 最优 {sub.unit_id[r_opt]}')
    vikor_ids = {'q_first': str(sub.unit_id[order_q[0]]), 's_opt': str(sub.unit_id[s_opt]),
                 'r_opt': str(sub.unit_id[r_opt])}

    # Monte Carlo on the combined weights, tracking both rankings
    rng = np.random.default_rng(0)
    k = 60.0
    ranks_t = np.empty((N_MC, n), np.int32)
    ranks_v = np.empty((N_MC, n), np.int32)
    for t in range(N_MC):
        wp = rng.dirichlet(np.maximum(w * k, 1e-6))
        ranks_t[t] = (-topsis(X, wp)).argsort().argsort() + 1
        q, _, _ = vikor(X, wp)
        o = np.argsort(q)
        rk = np.empty(n, int); rk[o] = np.arange(1, n + 1)
        ranks_v[t] = rk

    sub['score'] = score
    sub['rank_topsis'] = rank_t
    sub['Q_vikor'] = Q
    sub['rank_vikor'] = rank_v
    sub['rank_p05'] = np.percentile(ranks_t, 5, axis=0)
    sub['rank_p95'] = np.percentile(ranks_t, 95, axis=0)
    sub['top20_freq'] = (ranks_t <= TOP_K).mean(0)
    sub['top20_freq_vikor'] = (ranks_v <= TOP_K).mean(0)
    sub['rank_span'] = sub['rank_p95'] - sub['rank_p05']
    sub = sub.sort_values('rank_topsis')
    sub.to_csv(OUT / 'ranking.csv', index=False, encoding='utf-8')

    n_stable = int((sub.top20_freq >= 0.8).sum())
    print(f'\n=== 蒙特卡罗（{N_MC} 次）===')
    print(f'  前 {TOP_K} 名中 ≥80% 扰动仍稳定: {n_stable}')
    print(f'  排名区间中位宽 {sub.rank_span.median():.0f}')
    print(f'\n前 10 名（TOPSIS）:')
    print(sub.head(10)[['unit_id', 'flood_km2', 'pop_in_flood_proxy', 'buildings_in_flood',
                         'island_pop', 'facility_count', 'score', 'rank_topsis', 'rank_vikor',
                         'top20_freq']].to_string(index=False, float_format=lambda x: f'{x:.3f}'))

    weights_doc = {'indicators': [(n, s, g) for n, s, g in INDICATORS],
                   'ahp': w_ahp.tolist(), 'entropy': w_ent.tolist(), 'combined': w.tolist(),
                   'ahp_diagnostics': ahp_info, 'entropy_diagnostics': ent_info,
                   'game_theory': comb, 'n_units': int(n), 'n_mc': N_MC,
                   'spearman_topsis_vikor': rho, 'top20_overlap': overlap,
                   'vikor_accept_advantage': bool(accept_advantage),
               'vikor_ids': vikor_ids,
                   'vikor_ids': vikor_ids,
                   'vikor_accept_stability': bool(accept_stability),
                   'n_stable_top20': n_stable,
                   'median_rank_span': float(sub.rank_span.median()),
                   'caveats': ['1 km cells, not weighted Voronoi: township seats/areas absent',
                               'water depth absent: no level, mark or hydrodynamic model',
                               'facility_count is presence, not damage']}
    (OUT / 'weights.json').write_text(json.dumps(weights_doc, indent=2, ensure_ascii=False),
                                      encoding='utf-8')

    summary = {'n_units_ranked': int(n), 'n_indicators': len(INDICATORS),
               'cr': ahp_info['CR'], 'alpha_ahp': comb['alpha_ahp'],
               'spearman': rho, 'top20_overlap': overlap,
               'vikor_accept_advantage': bool(accept_advantage),
               'vikor_accept_stability': bool(accept_stability),
               'n_stable_top20': n_stable,
               'median_rank_span': float(sub.rank_span.median()),
               'top10': sub.head(10)[['unit_id', 'flood_km2', 'pop_in_flood_proxy',
                                      'island_pop', 'score', 'rank_topsis', 'rank_vikor',
                                      'top20_freq']].to_dict('records')}
    (OUT / 'ranking_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                              encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

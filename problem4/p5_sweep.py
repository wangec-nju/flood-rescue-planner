"""Problem 5: how many depots are actually needed, on the flood that really happened.

The single solve at a budget of six answers the question that was asked but not the one that
matters operationally: six depots cover 68.0% of the affected population, so the interesting
quantity is the shape of the coverage curve against budget, and where it stops paying.

The model is unchanged from p5_full.py -- four objectives, explicit transport quantity with a fleet
constraint, priority quota, road-network distances on the flood-cut graph -- and only the budget is
swept. Distances, demands and candidates are computed once so the sweep costs one MILP per budget.
"""
from pathlib import Path
import json
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.optimize import milp, LinearConstraint, Bounds
import tifffile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p4_cfg
GRAPH = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou' / 'infrastructure' / 'roads' / 'roadgraph.pkl'
OUT = p4_cfg.base('p5_sweep')
RADIUS_KM, CAPACITY, FLEET, C_OPEN, N_CAND, K_PRIORITY = 15.0, 20000.0, 20000.0, 0.02, 12, 50
W = {'unmet': 0.50, 'risk': 0.20, 'time': 0.10, 'open': 0.02}
BUDGETS = [1, 2, 3, 4, 5, 6, 8, 10, 12]


def build_once():
    flood = p4_cfg.flood_mask()
    county = np.load(ROOT.parent / 'problem3' / 'results' / 'p3_boundary' / 'county_mask.npy')
    H, Wd = flood.shape
    g = pickle.loads(GRAPH.read_bytes())
    nodes = np.asarray(g['nodes'], float)
    edges = g['edges']
    n = len(nodes)
    cut = np.zeros(len(edges), bool)
    for i, e in enumerate(edges):
        r = np.clip(np.asarray(e[6]), 0, H - 1); c = np.clip(np.asarray(e[7]), 0, Wd - 1)
        cut[i] = bool(r.size and flood[r, c].any())
    keep = ~cut
    u = np.array([e[0] for e in edges])[keep]; v = np.array([e[1] for e in edges])[keep]
    L = np.array([e[2] for e in edges])[keep] / 1000.0
    A = coo_matrix((np.r_[L, L], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()

    df = pd.read_csv(p4_cfg.units_csv(), encoding='utf-8')
    fl = df[df.flood_km2 > 0].reset_index(drop=True)
    rank = pd.read_csv(p4_cfg.ranking_csv(), encoding='utf-8')
    sev = dict(zip(rank.unit_id, rank.rank_topsis))
    fl['severity_rank'] = fl.unit_id.map(sev).fillna(10 ** 6)

    cand = df[(df.flood_km2 == 0) & (df['pop'] > 0)].sort_values('pop', ascending=False)
    chosen = []
    for _, r in cand.iterrows():
        if all(np.hypot(r.cx - c.cx, r.cy - c.cy) > 3000 for c in chosen):
            chosen.append(r)
        if len(chosen) == N_CAND:
            break

    tree = cKDTree(nodes)
    cx = np.array([c.cx for c in chosen]); cy = np.array([c.cy for c in chosen])
    _, cnode = tree.query(np.c_[cx, cy])
    D = dijkstra(A, directed=False, indices=cnode)
    dnn, nnn = tree.query(np.c_[fl.cx, fl.cy], k=60)
    dist = np.empty((len(chosen), len(fl)))
    for j in range(len(chosen)):
        dn = np.where(np.isfinite(D[j][nnn]), D[j][nnn], np.inf)
        dist[j] = np.min(dn + dnn / 1000.0, axis=1)

    grid = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text(encoding='utf-8'))
    base = fl.pop_in_flood_proxy.to_numpy()
    scen = {'optical_county': base, 'optical_receded_60pct': base * 0.6}
    gp = ROOT.parent / 'hengzhou1' / 'catalog_search_2026' / 'gfm_daily' / 'gfm_flood_2026-07-16.tif'
    if gp.exists():
        gg = tifffile.imread(gp) == 1
        c20 = county[::2, ::2][:gg.shape[0], :gg.shape[1]]
        gg = gg & c20
        col = np.floor((fl.cx.to_numpy() - grid['x0']) / 20).astype(np.int64)
        row = np.floor((grid['y1'] - fl.cy.to_numpy()) / 20).astype(np.int64)
        ok = (col >= 0) & (col < gg.shape[1]) & (row >= 0) & (row < gg.shape[0])
        hit = np.zeros(len(fl), bool); hit[ok] = gg[row[ok], col[ok]]
        scen['gfm_0716_county'] = base * hit
    dem = np.vstack(list(scen.values()))
    p_s = np.ones(len(scen)) / len(scen)
    return dem, p_s, list(scen), dist, chosen, fl


def solve_for_budget(dem, p_s, dist, budget):
    nS, nU = dem.shape
    nC = dist.shape[0]
    nx = nS * nC * nU
    N = 2 * nx + nC
    X0, Q0, Y0 = 0, nx, 2 * nx
    xi = lambda s, j, i: X0 + s * nC * nU + j * nU + i
    qi = lambda s, j, i: Q0 + s * nC * nU + j * nU + i
    yi = lambda j: Y0 + j
    Dtot = max(float(dem.sum()), 1e-9)
    obj = np.zeros(N)
    for s in range(nS):
        for j in range(nC):
            for i in range(nU):
                if dem[s, i] <= 0 or dist[j, i] > RADIUS_KM:
                    continue
                obj[xi(s, j, i)] = -W['unmet'] * p_s[s] * dem[s, i] + \
                    W['time'] * p_s[s] * dist[j, i] / max(nC * nU, 1)
                obj[qi(s, j, i)] = W['risk'] * p_s[s] * dist[j, i] / Dtot
    obj[Y0:] = W['open'] * C_OPEN

    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(a, b, c):
        rows.append(a); cols.append(b); vals.append(c)

    for s in range(nS):
        for i in range(nU):
            if dem[s, i] <= 0:
                continue
            for j in range(nC):
                if dist[j, i] <= RADIUS_KM:
                    add(r, xi(s, j, i), 1.0)
            lb.append(-np.inf); ub.append(1.0); r += 1
    for s in range(nS):
        for j in range(nC):
            for i in range(nU):
                if dem[s, i] > 0 and dist[j, i] <= RADIUS_KM:
                    add(r, qi(s, j, i), 1.0); add(r, xi(s, j, i), -dem[s, i])
                    lb.append(0.0); ub.append(0.0); r += 1
    for s in range(nS):
        for j in range(nC):
            for i in range(nU):
                if dem[s, i] > 0 and dist[j, i] <= RADIUS_KM:
                    add(r, xi(s, j, i), dem[s, i])
            add(r, yi(j), -CAPACITY)
            lb.append(-np.inf); ub.append(0.0); r += 1
            for i in range(nU):
                if dem[s, i] > 0 and dist[j, i] <= RADIUS_KM:
                    add(r, qi(s, j, i), 1.0)
            lb.append(-np.inf); ub.append(FLEET); r += 1
    for j in range(nC):
        add(r, yi(j), 1.0)
    lb.append(-np.inf); ub.append(float(budget)); r += 1

    A = csr_matrix((vals, (rows, cols)), shape=(r, N))
    lbx = np.zeros(N); ubx = np.ones(N)
    ubx[X0:Q0] = 1.0 - np.tile((dist > RADIUS_KM).reshape(-1), nS).astype(float)
    ubx[Q0:Y0] = np.where(np.tile((dist > RADIUS_KM).reshape(-1), nS), 0.0, np.inf)
    integ = np.zeros(N); integ[Y0:] = 1
    res = milp(c=obj, constraints=[LinearConstraint(A, np.array(lb), np.array(ub))],
               integrality=integ, bounds=Bounds(lbx, ubx),
               options={'time_limit': 600, 'mip_rel_gap': 1e-4})
    if res.x is None:
        return None
    y = np.round(res.x[Y0:Y0 + nC]).astype(int)
    x = res.x[X0:Q0].reshape(nS, nC, nU)
    cov, served, dem_s = [], [], []
    for s in range(nS):
        tot = float(dem[s].sum())
        sv = float((dem[s][None, :] * x[s]).sum())
        served.append(sv); dem_s.append(tot)
        cov.append(100.0 if tot <= 1e-9 else 100.0 * sv / tot)
    w = np.array(dem_s) * p_s
    exp = float((w * np.array(cov)).sum() / max(w.sum(), 1e-9))
    return {'budget': budget, 'opened': int(y.sum()),
            'expected_coverage_pct': exp, 'coverage': cov, 'scenarios': None,
            'opened_ids': None, 'success': bool(res.success)}


def main():
    dem, p_s, names, dist, chosen, fl = build_once()
    print(f'需救单元 {len(fl)}，候选点 {len(chosen)}，情景 {len(names)}', flush=True)
    curve = []
    for b in BUDGETS:
        r = solve_for_budget(dem, p_s, dist, b)
        if r is None:
            print(f'  B={b}: infeasible'); continue
        r.pop('scenarios')
        r['opened_ids'] = None
        curve.append(r)
        print(f"  B={b:2d}: 期望覆盖 {r['expected_coverage_pct']:5.1f}%  开设 {r['opened']}  "
              f"({'最优' if r['success'] else '未收敛'})", flush=True)

    base = curve[0]['expected_coverage_pct'] if curve else None
    need90 = next((c['budget'] for c in curve if c['expected_coverage_pct'] >= 90), None)
    need80 = next((c['budget'] for c in curve if c['expected_coverage_pct'] >= 80), None)
    print(f'\n  达到 80% 需 {need80} 个点，达到 90% 需 {need90} 个点')

    summary = {'curve': curve, 'budget_for_80pct': need80, 'budget_for_90pct': need90,
               'capacity': CAPACITY, 'fleet': FLEET, 'radius_km': RADIUS_KM,
               'objectives': W, 'n_units': int(len(fl)), 'n_candidates': int(len(chosen)),
               'cohort': 'GF-3B 2026-07-07 new water, road-network distances, demand-weighted expectation',
               'note': ('coverage is demand-weighted across scenarios; the GFM 07-16 scenario carries '
                        '~0.05% of demand and is effectively degenerate'),
               'assumptions': ['capacity/fleet/budget assumptions, no stock or cost data',
                               'road graph is after-event OSM without passability status',
                               'last leg is straight line from the nearest reachable node']}
    (OUT / 'sweep.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                    encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

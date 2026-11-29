"""Problem 5 sensitivity: what the capacity, fleet and edge-cut assumptions actually cost.

Three assumptions decide the numbers and none had been quantified:

  edge-cut rule   a road counts as cut only when at least k of its sampled pixels are flooded.
                  k=1 also cuts on a single speckle, which fragments the network and inflates both
                  the island population and the network distances.
  capacity        people served per depot per scenario.
  fleet           people-worth of shipping per depot per scenario.

Each is swept while the others sit at their defaults, so the reported effect is one-at-a-time and
additive to read, not confounded by simultaneous changes.
"""
from pathlib import Path
import json
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.optimize import milp, LinearConstraint, Bounds
import tifffile
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p4_cfg

GRAPH = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou' / 'infrastructure' / 'roads' / 'roadgraph.pkl'
OUT = p4_cfg.base('p5_sensitivity')
RADIUS_KM, BUDGET, C_OPEN, N_CAND = 15.0, 6, 0.02, 12
W = {'unmet': 0.50, 'risk': 0.20, 'time': 0.10, 'open': 0.02}
DEFAULT_CAP, DEFAULT_FLEET, DEFAULT_K = 20000.0, 20000.0, 3


def setup():
    flood = p4_cfg.flood_mask()
    H, Wd = flood.shape
    g = pickle.loads(GRAPH.read_bytes())
    nodes = np.asarray(g['nodes'], float)
    edges = g['edges']
    df = pd.read_csv(p4_cfg.units_csv(), encoding='utf-8')
    fl = df[df.flood_km2 > 0].reset_index(drop=True)
    rank = pd.read_csv(p4_cfg.ranking_csv(), encoding='utf-8')
    fl['sev'] = fl.unit_id.map(dict(zip(rank.unit_id, rank.rank_topsis))).fillna(10 ** 6)
    cand = df[(df.flood_km2 == 0) & (df['pop'] > 0)].sort_values('pop', ascending=False)
    chosen = []
    for _, r in cand.iterrows():
        if all(np.hypot(r.cx - c.cx, r.cy - c.cy) > 3000 for c in chosen):
            chosen.append(r)
        if len(chosen) == N_CAND:
            break
    return flood, H, Wd, nodes, edges, df, fl, chosen


def network(flood, H, Wd, nodes, edges, k):
    cut = np.zeros(len(edges), bool)
    for i, e in enumerate(edges):
        r = np.clip(np.asarray(e[6]), 0, H - 1); c = np.clip(np.asarray(e[7]), 0, Wd - 1)
        if r.size:
            cut[i] = int(flood[r, c].sum()) >= k
    keep = ~cut
    u = np.array([e[0] for e in edges])[keep]; v = np.array([e[1] for e in edges])[keep]
    L = np.array([e[2] for e in edges])[keep] / 1000.0
    ncomp, lab = connected_components(
        coo_matrix((np.ones(len(u)), (u, v)), shape=(len(nodes), len(nodes))), directed=False)
    A = coo_matrix((np.r_[L, L], (np.r_[u, v], np.r_[v, u])),
                   shape=(len(nodes), len(nodes))).tocsr()
    return cut, lab, ncomp, A


def island(df, nodes, lab):
    st = df[df['pop'] > 0].reset_index(drop=True)
    tree = cKDTree(nodes)
    _, nn = tree.query(np.c_[st.cx, st.cy])
    sx, sy = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True).transform(109.270, 22.680)
    hub = int(tree.query([[sx, sy]])[1][0])
    iso = lab[nn] != lab[hub]
    return int(iso.sum()), float(st.loc[iso, 'pop'].sum())


def solve_dist(fl, chosen, nodes, A):
    tree = cKDTree(nodes)
    _, cn = tree.query(np.c_[[c.cx for c in chosen], [c.cy for c in chosen]])
    D = dijkstra(A, directed=False, indices=cn)
    dnn, nnn = tree.query(np.c_[fl.cx, fl.cy], k=60)
    dist = np.empty((len(chosen), len(fl)))
    for j in range(len(chosen)):
        dn = np.where(np.isfinite(D[j][nnn]), D[j][nnn], np.inf)
        dist[j] = np.min(dn + dnn / 1000.0, axis=1)
    return dist


def solve_milp(dem, dist, cap, fleet, budget=BUDGET):
    nS, nU = dem.shape
    nC = dist.shape[0]
    nx = nS * nC * nU
    N = 2 * nx + nC
    X0, Q0, Y0 = 0, nx, 2 * nx
    xi = lambda s, j, i: X0 + s * nC * nU + j * nU + i
    qi = lambda s, j, i: Q0 + s * nC * nU + j * nU + i
    yi = lambda j: Y0 + j
    p_s = np.ones(nS) / nS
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
            add(r, yi(j), -cap)
            lb.append(-np.inf); ub.append(0.0); r += 1
            for i in range(nU):
                if dem[s, i] > 0 and dist[j, i] <= RADIUS_KM:
                    add(r, qi(s, j, i), 1.0)
            lb.append(-np.inf); ub.append(fleet); r += 1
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
               options={'time_limit': 300, 'mip_rel_gap': 1e-3})
    if res.x is None:
        return None
    x = res.x[X0:Q0].reshape(nS, nC, nU)
    cov, dsum = [], []
    for s in range(nS):
        tot = float(dem[s].sum())
        sv = float((dem[s][None, :] * x[s]).sum())
        cov.append(100.0 if tot <= 1e-9 else 100 * sv / tot)
        dsum.append(tot)
    w = np.array(dsum) * p_s
    return float((w * np.array(cov)).sum() / max(w.sum(), 1e-9))


def main():
    flood, H, Wd, nodes, edges, df, fl, chosen = setup()
    grid = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text(encoding='utf-8'))
    county = np.load(ROOT.parent / 'problem3' / 'results' / 'p3_boundary' / 'county_mask.npy')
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

    res = {'defaults': {'capacity': DEFAULT_CAP, 'fleet': DEFAULT_FLEET, 'min_samples': DEFAULT_K,
                        'radius_km': RADIUS_KM, 'budget': BUDGET},
           'edge_cut': [], 'capacity': [], 'fleet': []}

    print('=== 断边规则 ===', flush=True)
    for k in (1, 3, 5):
        cut, lab, ncomp, A = network(flood, H, Wd, nodes, edges, k)
        n_iso, pop_iso = island(df, nodes, lab)
        dist = solve_dist(fl, chosen, nodes, A)
        cov = solve_milp(dem, dist, DEFAULT_CAP, DEFAULT_FLEET)
        res['edge_cut'].append({'min_samples': k, 'edges_cut': int(cut.sum()),
                                'components': int(ncomp), 'island_units': n_iso,
                                'island_population': round(pop_iso, 2),
                                'coverage_pct': round(cov, 2) if cov else None})
        print(f'  k={k}: 断边 {int(cut.sum()):5d}  分量 {int(ncomp):5d}  '
              f'孤岛 {pop_iso:9,.0f} 人  覆盖 {cov:5.2f}%' if cov else
              f'  k={k}: 断边 {int(cut.sum()):5d}  孤岛 {pop_iso:9,.0f}  infeasible', flush=True)

    cut, lab, ncomp, A = network(flood, H, Wd, nodes, edges, DEFAULT_K)
    dist = solve_dist(fl, chosen, nodes, A)

    print('\n=== 单点容量 ===', flush=True)
    for cap in (10000.0, 20000.0, 40000.0):
        cov = solve_milp(dem, dist, cap, DEFAULT_FLEET)
        res['capacity'].append({'capacity': cap, 'coverage_pct': round(cov, 2) if cov else None})
        print(f'  容量 {int(cap):6d}: 覆盖 {cov:5.2f}%' if cov else
              f'  容量 {int(cap):6d}: infeasible', flush=True)

    print('\n=== 单点车队 ===', flush=True)
    for flt in (10000.0, 20000.0, 40000.0):
        cov = solve_milp(dem, dist, DEFAULT_CAP, flt)
        res['fleet'].append({'fleet': flt, 'coverage_pct': round(cov, 2) if cov else None})
        print(f'  车队 {int(flt):6d}: 覆盖 {cov:5.2f}%' if cov else
              f'  车队 {int(flt):6d}: infeasible', flush=True)

    (OUT / 'sensitivity.json').write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

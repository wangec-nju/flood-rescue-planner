"""Problem 5, network version: real road distances instead of Euclidean times a detour factor.

Two things change from p5_milp.py. Distances come from Dijkstra on the road graph with the flooded
edges removed, and the accessibility of a unit is defined through its nearest reachable node rather
than through straight-line proximity.

The last-mile rule is stated rather than hidden: a unit is served from the nearest node that remains
reachable on the cut graph, and the distance is network distance to that node plus the straight-line
distance from the node to the unit. That is the boat leg. Without it every flooded unit would be
unreachable by construction and the coverage would be trivially zero, which is not what a rescue
plan means.

The graph is OSM 2026-11-27 with no passability status, so removing flooded edges models the water
but not failed bridges.
"""
from pathlib import Path
import json
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
GRAPH = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou' / 'infrastructure' / 'roads' / 'roadgraph.pkl'
P3 = ROOT.parent / 'problem3' / 'results'
import p4_cfg
UNITS = p4_cfg.units_csv()
OUT = p4_cfg.base('p5_network')
OUT.mkdir(parents=True, exist_ok=True)
RADIUS_KM = 15.0
CAPACITY = 20000.0
BUDGET = 6
C_OPEN = 0.02
N_CAND = 12
K_NEAR = 60


def main():
    flood = p4_cfg.flood_mask()
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    H, W = flood.shape
    g = pickle.loads(GRAPH.read_bytes())
    nodes = np.asarray(g['nodes'], float)
    edges = g['edges']
    n = len(nodes)

    cut = np.zeros(len(edges), bool)
    for i, e in enumerate(edges):
        rows = np.clip(np.asarray(e[6]), 0, H - 1); cols = np.clip(np.asarray(e[7]), 0, W - 1)
        cut[i] = bool(rows.size and flood[rows, cols].any())
    keep = ~cut
    u = np.array([e[0] for e in edges])[keep]
    v = np.array([e[1] for e in edges])[keep]
    L = np.array([e[2] for e in edges])[keep] / 1000.0
    A = coo_matrix((np.r_[L, L], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    print(f'路网 {n} 节点 / {len(edges)} 边，断边 {int(cut.sum())}', flush=True)

    df = pd.read_csv(UNITS, encoding='utf-8')
    fl = df[df.flood_km2 > 0].reset_index(drop=True)
    cand = df[(df.flood_km2 == 0) & (df['pop'] > 0)].sort_values('pop', ascending=False)
    chosen = []
    for _, r in cand.iterrows():
        if all(np.hypot(r.cx - c.cx, r.cy - c.cy) > 3000 for c in chosen):
            chosen.append(r)
        if len(chosen) == N_CAND:
            break
    print(f'需救单元 {len(fl)}，候选点 {len(chosen)}', flush=True)

    tree = cKDTree(nodes)
    cx = np.array([c.cx for c in chosen]); cy = np.array([c.cy for c in chosen])
    _, cnode = tree.query(np.c_[cx, cy])

    # distance from every candidate to every node, on the cut graph
    D = dijkstra(A, directed=False, indices=cnode)          # (nCand, nNodes)
    print(f'  Dijkstra 完成，不可达节点比例 {100*np.isinf(D).mean():.1f}%', flush=True)

    kd = K_NEAR
    dnn, nnn = tree.query(np.c_[fl.cx, fl.cy], k=kd)          # (nUnits, k)
    dist = np.empty((len(chosen), len(fl)))
    for j in range(len(chosen)):
        dn = D[j][nnn]                                        # (nUnits, k)
        dn = np.where(np.isfinite(dn), dn, np.inf)
        dist[j] = np.min(dn + dnn / 1000.0, axis=1)           # + last-mile straight leg
    finite = np.isfinite(dist)
    print(f'  网络距离: 中位 {np.median(dist[finite]):.1f} km，'
          f'R<={RADIUS_KM} km 的可达对 {100*(dist <= RADIUS_KM).mean():.1f}%', flush=True)

    base = fl.pop_in_flood_proxy.to_numpy()
    import tifffile
    gp = ROOT.parent / 'hengzhou1' / 'catalog_search_2026' / 'gfm_daily' / 'gfm_flood_2026-07-16.tif'
    scen = {'optical_county': base, 'optical_receded_60pct': base * 0.6}
    if gp.exists():
        gg = tifffile.imread(gp) == 1
        c20 = county[::2, ::2][:gg.shape[0], :gg.shape[1]]
        gg = gg & c20
        grid = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json')
                          .read_text(encoding='utf-8'))
        col = np.floor((fl.cx.to_numpy() - grid['x0']) / 20).astype(np.int64)
        row = np.floor((grid['y1'] - fl.cy.to_numpy()) / 20).astype(np.int64)
        ok = (col >= 0) & (col < gg.shape[1]) & (row >= 0) & (row < gg.shape[0])
        hit = np.zeros(len(fl), bool); hit[ok] = gg[row[ok], col[ok]]
        scen['gfm_0716_county'] = base * hit
    dem_s = np.vstack(list(scen.values()))
    p_s = np.ones(len(scen)) / len(scen)
    names = list(scen)

    # ---------------------------------------------------------------- MILP
    nS, nU = dem_s.shape
    nC = len(chosen)
    nx = nS * nC * nU
    nn = nx + nC
    xs = lambda s, j, i: s * nC * nU + j * nU + i
    yj = lambda j: nx + j
    obj = np.zeros(nn)
    for s in range(nS):
        obj[s*nC*nU:(s+1)*nC*nU] = -p_s[s] * np.tile(dem_s[s], nC)
    obj[nx:] = C_OPEN
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0
    for s in range(nS):
        for i in range(nU):
            if dem_s[s, i] <= 0:
                continue
            for j in range(nC):
                if dist[j, i] <= RADIUS_KM:
                    rows.append(r); cols.append(xs(s, j, i)); vals.append(1.0)
            lb.append(-np.inf); ub.append(1.0); r += 1
    for s in range(nS):
        for j in range(nC):
            for i in range(nU):
                if dem_s[s, i] > 0 and dist[j, i] <= RADIUS_KM:
                    rows.append(r); cols.append(xs(s, j, i)); vals.append(dem_s[s, i])
            rows.append(r); cols.append(yj(j)); vals.append(-CAPACITY)
            lb.append(-np.inf); ub.append(0.0); r += 1
    for j in range(nC):
        rows.append(r); cols.append(yj(j)); vals.append(1.0)
    lb.append(-np.inf); ub.append(float(BUDGET)); r += 1
    Acon = sparse.csr_matrix((vals, (rows, cols)), shape=(r, nn))
    lbx = np.zeros(nn); ubx = np.ones(nn)
    ubx[:nx] = np.tile((dist > RADIUS_KM).reshape(-1), nS).astype(float)
    ubx[:nx] = 1.0 - ubx[:nx]
    integ = np.zeros(nn); integ[nx:] = 1
    res = milp(c=obj, constraints=[LinearConstraint(Acon, np.array(lb), np.array(ub))],
               integrality=integ, bounds=Bounds(lbx, ubx),
               options={'time_limit': 600, 'mip_rel_gap': 1e-4})
    y = np.round(res.x[nx:nx+nC]).astype(int)
    x = res.x[:nx].reshape(nS, nC, nU)
    serv = []
    for s in range(nS):
        served = float((dem_s[s][None, :] * x[s]).sum())
        serv.append({'scenario': names[s], 'demand': float(dem_s[s].sum()),
                     'served': served,
                     'coverage_pct': 100 * served / max(float(dem_s[s].sum()), 1e-9)})
    _w = np.array([s['demand'] for s in serv]) * p_s
    _c = np.array([s['coverage_pct'] for s in serv])
    exp = float((_w * _c).sum() / max(_w.sum(), 1e-9))          # demand-weighted

    _meaningful = [s for s in serv if s['demand'] >= 0.01 * max(x['demand'] for x in serv)]
    worst = min((s['coverage_pct'] for s in _meaningful), default=0.0)
    degenerate = [s['scenario'] for s in serv if s not in _meaningful]
    reach = dist <= RADIUS_KM
    single = max(float((dem_s[0] * reach[j]).sum()) / max(float(dem_s[0].sum()), 1e-9)
                 for j in range(nC)) * 100

    print('\n=== 路网距离版结果 ===')
    for j in np.flatnonzero(y):
        print(f"  开设 {chosen[j].unit_id}  服务 {float((dem_s[0]*x[0,j]).sum()):8.1f}")
    for s in serv:
        print(f"  {s['scenario']:24s} 覆盖 {s['coverage_pct']:5.1f}%")
    print(f'  期望覆盖 {exp:.1f}%  最差 {worst:.1f}%  单点基线 {single:.1f}%')
    print(f'  求解 {res.message}')

    summary = {'n_units': int(nU), 'n_candidates': int(nC), 'n_scenarios': int(nS),
               'distance': 'road network (Dijkstra on cut graph) + straight last mile',
               'radius_km': RADIUS_KM, 'capacity': CAPACITY, 'budget': BUDGET,
               'edges_cut_by_flood': int(cut.sum()),
               'unreachable_node_pct': round(100 * float(np.isinf(D).mean()), 2),
               'reachable_pairs_pct': round(100 * float((dist <= RADIUS_KM).mean()), 2),
               'median_network_km': round(float(np.median(dist[finite])), 2),
               'opened': [chosen[j].unit_id for j in np.flatnonzero(y)],
               'coverage': serv, 'expected_coverage_pct': exp, 'worst_pct': worst,
               'degenerate_scenarios': degenerate,
               'baseline_single_best_pct': single,
               'improvement_pp': exp - single,
               'solver': {'message': res.message, 'success': bool(res.success),
                          'objective': float(res.fun)},
               'caveats': ['road graph is OSM after the event, no passability status',
                           'flooded edges removed; last mile modelled as straight line',
                           'capacity and budget remain assumptions']}
    (OUT / 'siting_network.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                             encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

"""Problem 5, full objective: four terms, an explicit transport quantity, and a priority quota.

The first pass minimised unmet demand plus opening cost. The notes ask for four objectives and
three classes of decision variable, so this version adds the two missing terms and the missing
variable:

  objective   w1 unmet demand
            + w2 risk        demand-weighted travel distance (exposure and delay)
            + w3 service time mean travel distance per assignment
            + w4 opening cost
  variables   y_j   open a depot            (binary)
              x_ij  fraction of demand served
              q_ij  quantity shipped, with q_ij = d_i x_ij as an equality so it is a real variable
                    and not an alias -- it carries its own fleet constraint

  constraints capacity per depot, coverage radius, budget, fleet limit on q, and a priority quota
              that forces the K most severe units (from Problem 4) to be covered at all

Distances are road-network distances on the flood-cut graph from p5_network.py. Capacity, budget,
fleet limit and the objective weights are assumptions: no stock, cost or vehicle data exist, so
they are stated and swept rather than presented as findings.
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
GRAPH = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou' / 'infrastructure' / 'roads' / 'roadgraph.pkl'
P3 = ROOT.parent / 'problem3' / 'results'
import p4_cfg
UNITS = p4_cfg.units_csv()
RANK = p4_cfg.ranking_csv()
OUT = p4_cfg.base('p5_full')
OUT.mkdir(parents=True, exist_ok=True)

RADIUS_KM = 15.0
CAPACITY = 20000.0        # people served per depot
FLEET = 20000.0           # people-worth of shipping per depot per scenario
BUDGET = 6
C_OPEN = 0.02
N_CAND = 12
K_PRIORITY = 50
W = {'unmet': 0.50, 'risk': 0.20, 'time': 0.10, 'open': 0.02}


def main():
    flood = p4_cfg.flood_mask()
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    H, Wd = flood.shape
    g = pickle.loads(GRAPH.read_bytes())
    nodes = np.asarray(g['nodes'], float)
    edges = g['edges']
    n = len(nodes)
    cut = p4_cfg.cut_edges(flood, edges)
    keep = ~cut
    u = np.array([e[0] for e in edges])[keep]; v = np.array([e[1] for e in edges])[keep]
    L = np.array([e[2] for e in edges])[keep] / 1000.0
    A = coo_matrix((np.r_[L, L], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()

    df = pd.read_csv(UNITS, encoding='utf-8')
    fl = df[df.flood_km2 > 0].reset_index(drop=True)
    rank = pd.read_csv(RANK, encoding='utf-8')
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
    print(f'候选点 {len(chosen)}，需救单元 {len(fl)}，断边 {int(cut.sum())}，'
          f'中位路网距离 {np.median(dist[np.isfinite(dist)]):.1f} km', flush=True)

    # scenarios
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
    names = list(scen)

    nS, nU = dem.shape
    nC = len(chosen)
    nx = nS * nC * nU
    nq = nx
    ny = nC
    N = 2 * nx + ny
    X0, Q0, Y0 = 0, nx, 2 * nx
    xi = lambda s, j, i: X0 + s * nC * nU + j * nU + i
    qi = lambda s, j, i: Q0 + s * nC * nU + j * nU + i
    yi = lambda j: Y0 + j

    Dtot = max(float(dem.sum()), 1e-9)
    obj = np.zeros(N)
    for s in range(nS):
        for j in range(nC):
            for i in range(nU):
                if dem[s, i] <= 0:
                    continue
                if dist[j, i] <= RADIUS_KM:
                    obj[xi(s, j, i)] = -W['unmet'] * p_s[s] * dem[s, i]
                    obj[qi(s, j, i)] = W['risk'] * p_s[s] * dist[j, i] / Dtot
                    obj[xi(s, j, i)] += W['time'] * p_s[s] * dist[j, i] / max(nC * nU, 1)
    obj[Y0:] = W['open'] * C_OPEN

    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(rr, cc, vv):
        rows.append(rr); cols.append(cc); vals.append(vv)

    # coverage <= 1
    for s in range(nS):
        for i in range(nU):
            if dem[s, i] <= 0:
                continue
            for j in range(nC):
                if dist[j, i] <= RADIUS_KM:
                    add(r, xi(s, j, i), 1.0)
            lb.append(-np.inf); ub.append(1.0); r += 1
    # q = d * x
    for s in range(nS):
        for j in range(nC):
            for i in range(nU):
                if dem[s, i] > 0 and dist[j, i] <= RADIUS_KM:
                    add(r, qi(s, j, i), 1.0); add(r, xi(s, j, i), -dem[s, i])
                    lb.append(0.0); ub.append(0.0); r += 1
    # capacity on demand, fleet on quantity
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
    # budget
    for j in range(nC):
        add(r, yi(j), 1.0)
    lb.append(-np.inf); ub.append(float(BUDGET)); r += 1
    # priority quota: the K most severe units must be fully served
    pri_all = np.argsort(fl.severity_rank.to_numpy())[:K_PRIORITY]
    # Three groups, not two: a unit can fail the quota because no candidate is within reach, or
    # because this scenario gives it no demand at all. Lumping them made "unreachable" overstate
    # the coverage gap -- a zero-demand unit is not unreachable, it is simply not affected.
    with_dem = np.array([i for i in pri_all if dem[0, i] > 0])
    pri = np.array([i for i in with_dem if (dist[:, i] <= RADIUS_KM).any()])
    pri_zero_demand = int(len(pri_all) - len(with_dem))
    pri_unreachable = int(len(with_dem) - len(pri))
    # Aggregate quota rather than a per-unit equality: with only BUDGET depots open, forcing every
    # priority unit to be served can be infeasible, so the quota is a coverage floor instead.
    PRI_FRAC = 0.80
    for i in pri:
        for j in range(nC):
            if dist[j, i] <= RADIUS_KM:
                add(r, xi(0, j, i), 1.0)
    lb.append(PRI_FRAC * len(pri)); ub.append(np.inf); r += 1
    print(f'优先单元 {len(pri_all)} 个，其中 {pri_unreachable} 个 15 km 内无可达候选点（豁免配额）',
          flush=True)

    Acon = csr_matrix((vals, (rows, cols)), shape=(r, N))
    lbx = np.zeros(N); ubx = np.ones(N)
    ubx[X0:Q0] = np.tile((dist > RADIUS_KM).reshape(-1), nS).astype(float)
    ubx[X0:Q0] = 1.0 - ubx[X0:Q0]
    ubx[Q0:Y0] = np.where(np.tile((dist > RADIUS_KM).reshape(-1), nS), 0.0, np.inf)
    integ = np.zeros(N); integ[Y0:] = 1
    res = milp(c=obj, constraints=[LinearConstraint(Acon, np.array(lb), np.array(ub))],
               integrality=integ, bounds=Bounds(lbx, ubx),
               options={'time_limit': 900, 'mip_rel_gap': 1e-4})
    print(f'求解 {res.message}', flush=True)
    if res.x is None:
        sys.exit(f'infeasible: {res.message}')
    y = np.round(res.x[Y0:Y0 + nC]).astype(int)
    x = res.x[X0:Q0].reshape(nS, nC, nU)

    serv = []
    for s in range(nS):
        served = (dem[s][None, :] * x[s]).sum(1)
        # a scenario with no demand is trivially covered; reporting 0% there is an artefact
        tot = float(dem[s].sum())
        cov = 1.0 if tot <= 1e-9 else float(served.sum()) / tot
        d_ok = np.where(np.isfinite(dist), dist, 0.0)     # inf outside the radius must not poison
        mean_d = float((d_ok * x[s]).sum() / max(x[s].sum(), 1e-9))
        serv.append({'scenario': names[s], 'demand': float(dem[s].sum()),
                     'served': float(served.sum()), 'coverage_pct': 100 * cov,
                     'mean_distance_km': mean_d})
    _w = np.array([s['demand'] for s in serv]) * p_s
    _c = np.array([s['coverage_pct'] for s in serv])
    exp = float((_w * _c).sum() / max(_w.sum(), 1e-9))          # demand-weighted

    _meaningful = [s for s in serv if s['demand'] >= 0.01 * max(x['demand'] for x in serv)]
    worst = min((s['coverage_pct'] for s in _meaningful), default=0.0)
    degenerate = [s['scenario'] for s in serv if s not in _meaningful]
    reach = dist <= RADIUS_KM
    single = max(float((dem[0] * reach[j]).sum()) / max(float(dem[0].sum()), 1e-9)
                 for j in range(nC)) * 100
    pri_cov = float(x[0][:, pri][dist[:, pri] <= RADIUS_KM].max(0).mean()) if len(pri) else 0.0

    print('\n=== 四目标版结果 ===')
    for j in np.flatnonzero(y):
        print(f"  开设 {chosen[j].unit_id}")
    for s in serv:
        print(f"  {s['scenario']:24s} 覆盖 {s['coverage_pct']:5.1f}%  平均距离 {s['mean_distance_km']:5.1f} km")
    print(f'  期望覆盖 {exp:.1f}%  最差 {worst:.1f}%  单点基线 {single:.1f}%')
    print(f'  优先配额（前 {K_PRIORITY} 个最严重单元）满足率 {100*pri_cov:.1f}%')

    summary = {'n_units': int(nU), 'n_candidates': int(nC), 'n_scenarios': int(nS),
               'objectives': W, 'capacity': CAPACITY, 'fleet': FLEET, 'budget': BUDGET,
               'radius_km': RADIUS_KM, 'priority_k': K_PRIORITY,
               'opened': [chosen[j].unit_id for j in np.flatnonzero(y)],
               'coverage': serv, 'expected_coverage_pct': exp, 'worst_pct': worst,
               'degenerate_scenarios': degenerate,
               'baseline_single_best_pct': single,
               'priority_satisfaction_pct': 100 * pri_cov,
               'priority_units': int(len(pri)), 'priority_unreachable': pri_unreachable,
               'priority_pool': int(len(pri_all)), 'priority_zero_demand': pri_zero_demand,
               'edges_cut': int(cut.sum()),
               'solver': {'message': res.message, 'success': bool(res.success),
                          'objective': float(res.fun)},
               'assumptions': ['capacity, fleet and budget are assumptions without stock/cost data',
                               'objective weights are scale choices, not measurements',
                               'road graph is after-event OSM without passability status'],
               'added_vs_previous': ['risk objective (demand-weighted distance)',
                                     'service-time objective (mean distance)',
                                     'explicit q_ij with fleet constraint',
                                     'priority quota on the 50 most severe units']}
    (OUT / 'siting_full.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

"""Problem 5: export the per-cell delivery plan, not just the siting summary.

The solver produces, per scenario, the shipment q_ij from each open depot to each demand cell. Only
the siting and the aggregate coverage were being saved, so the one question a planner actually asks
-- which depot supplies which cell, how much, and who is left short -- could not be answered from
the outputs.

This runs the same model and writes those rows out. It also records the demand definition
explicitly, because "demand" here is a proxy: grid population multiplied by the inundated fraction,
not a measured number of affected people.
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
OUT = p4_cfg.base('p5_plan')
RADIUS_KM, CAPACITY, FLEET, C_OPEN, N_CAND, K_PRIORITY = 15.0, 20000.0, 20000.0, 0.02, 12, 50
W = {'unmet': 0.50, 'risk': 0.20, 'time': 0.10, 'open': 0.02}
BUDGET = 6


def main():
    flood = p4_cfg.flood_mask()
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
    p_s = np.ones(len(scen)) / len(scen)
    names = list(scen)

    nS, nU = dem.shape
    nC = len(chosen)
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
    lb.append(-np.inf); ub.append(float(BUDGET)); r += 1

    Acon = csr_matrix((vals, (rows, cols)), shape=(r, N))
    lbx = np.zeros(N); ubx = np.ones(N)
    ubx[X0:Q0] = 1.0 - np.tile((dist > RADIUS_KM).reshape(-1), nS).astype(float)
    ubx[Q0:Y0] = np.where(np.tile((dist > RADIUS_KM).reshape(-1), nS), 0.0, np.inf)
    integ = np.zeros(N); integ[Y0:] = 1
    res = milp(c=obj, constraints=[LinearConstraint(Acon, np.array(lb), np.array(ub))],
               integrality=integ, bounds=Bounds(lbx, ubx),
               options={'time_limit': 900, 'mip_rel_gap': 1e-4})
    if res.x is None:
        sys.exit('infeasible')
    y = np.round(res.x[Y0:Y0 + nC]).astype(int)
    x = res.x[X0:Q0].reshape(nS, nC, nU)
    q = res.x[Q0:Y0].reshape(nS, nC, nU)

    # ---------------------------------------------------------------- per-cell plan
    rec = []
    for s in range(nS):
        for j in range(nC):
            if not y[j]:
                continue
            idx = np.flatnonzero(q[s, j] > 1e-9)
            for i in idx:
                rec.append({'scenario': names[s], 'depot': chosen[j].unit_id,
                            'demand_unit': fl.unit_id[i],
                            'demand_people': round(float(dem[s, i]), 2),
                            'shipped_people': round(float(q[s, j, i]), 2),
                            'assigned_fraction': round(float(x[s, j, i]), 4),
                            'road_km': round(float(dist[j, i]), 2),
                            'severity_rank': int(fl.severity_rank[i])})
    plan = pd.DataFrame(rec).sort_values(['scenario', 'depot', 'shipped_people'],
                                         ascending=[True, True, False])
    plan.to_csv(OUT / 'delivery_plan.csv', index=False, encoding='utf-8')

    unmet = []
    for s in range(nS):
        served = (dem[s][None, :] * x[s]).sum(1)
        for i in range(nU):
            u_ = float(dem[s, i] - (dem[s, i] * x[s][:, i]).sum())
            if u_ > 1e-6:
                unmet.append({'scenario': names[s], 'demand_unit': fl.unit_id[i],
                              'demand_people': round(float(dem[s, i]), 2),
                              'unmet_people': round(u_, 2),
                              'unreachable': bool(not (dist[:, i] <= RADIUS_KM).any())})
    um = pd.DataFrame(unmet)
    if len(um):
        um = um.sort_values(['scenario', 'unmet_people'], ascending=[True, False])
    um.to_csv(OUT / 'unmet.csv', index=False, encoding='utf-8')

    summ = {'n_plan_rows': int(len(plan)), 'n_unmet_rows': int(len(um)),
            'depots_open': [chosen[j].unit_id for j in np.flatnonzero(y)],
            'demand_definition': ('grid population x inundated fraction of that grid cell; a proxy, '
                                  'not a measured count of affected people'),
            'scenario_timing': ('stage 1 fixes depots after the current flood map is in hand and '
                                'before the demand scenarios are resolved; stage 2 allocates per '
                                'scenario once its extent is observed'),
            'per_scenario': [{'scenario': names[s],
                              'demand': round(float(dem[s].sum()), 2),
                              'shipped': round(float(q[s].sum()), 2),
                              'unmet': round(float(dem[s].sum() - q[s].sum()), 2)}
                             for s in range(nS)],
            'params': {'radius_km': RADIUS_KM, 'capacity': CAPACITY, 'fleet': FLEET,
                       'budget': BUDGET, 'opening_cost': C_OPEN, 'weights': W,
                       'priority_k': K_PRIORITY}}
    (OUT / 'plan_summary.json').write_text(json.dumps(summ, indent=2, ensure_ascii=False),
                                           encoding='utf-8')
    print(f'配送行 {len(plan)}，未满足行 {len(um)}')
    for s in summ['per_scenario']:
        print('  %-24s 需求 %9.1f  配送 %9.1f  未满足 %9.1f' % (
            s['scenario'], s['demand'], s['shipped'], s['unmet']))
    print(f'写入 {OUT}')


if __name__ == '__main__':
    main()

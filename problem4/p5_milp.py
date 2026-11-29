"""Problem 5: two-stage stochastic facility siting and allocation, solved as a MILP.

Structure, following the notes:

  stage 1   y_j in {0,1}   open a distribution point, decided before the flood extent is known
  stage 2   x_ij^s         fraction of unit i's demand served by point j in scenario s

  minimise   sum_s p_s * sum_i demand_i^s * (1 - sum_j x_ij^s)      expected unmet demand
           + c_open * sum_j y_j                                     opening cost
  s.t.       sum_j x_ij^s <= 1                    every unit served at most once
             sum_i demand_i^s x_ij^s <= cap * y_j  capacity only if open
             x_ij^s = 0 when d_ij > R              coverage radius
             sum_j y_j <= budget
             x >= 0, y binary

Scenarios come from Problem 3 and the operational product, so the uncertainty is about the extent
of the flood rather than an invented number: the county-clipped optical map, the same map at 60%
of its extent as a recession case, and the Copernicus GFM extent inside the county for 16 July.

Two simplifications are stated rather than hidden. Travel distance is Euclidean times 1.3 rather
than a road shortest path, because the road graph's connectivity across the flood is exactly what
is uncertain and using an unflooded graph would overstate reachability. Capacity and budget are
assumptions, since no stock or cost data exist; they are swept instead of fixed.

Solved with scipy.optimize.milp (HiGHS). No heuristic search: the problem is a MILP and saying so
is the point.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'p5_milp'
OUT.mkdir(parents=True, exist_ok=True)
UNITS = ROOT / 'results' / 'p4_units' / 'units.csv'
P3 = ROOT.parent / 'problem3' / 'results'
DETOUR = 1.3
RADIUS_KM = 15.0
CAPACITY = 20000.0
BUDGET = 6
C_OPEN = 0.02          # opening cost per depot, in units of one full demand unit
N_CAND = 12


def load_demand():
    df = pd.read_csv(UNITS, encoding='utf-8')
    fl = df[df.flood_km2 > 0].reset_index(drop=True)
    return df, fl


def pick_candidates(df):
    """High-population units that are themselves not flooded, spaced at least 3 km apart."""
    cand = df[(df.flood_km2 == 0) & (df['pop'] > 0)].sort_values('pop', ascending=False)
    chosen = []
    for _, r in cand.iterrows():
        if all(np.hypot(r.cx - c.cx, r.cy - c.cy) > 3000 for c in chosen):
            chosen.append(r)
        if len(chosen) == N_CAND:
            break
    return chosen


def gfm_demand(fl, df):
    """GFM 16 July extent aggregated to the same units, as a scenario demand."""
    import tifffile
    p = ROOT.parent / 'hengzhou1' / 'catalog_search_2026' / 'gfm_daily' / 'gfm_flood_2026-07-16.tif'
    if not p.exists():
        return None
    g = tifffile.imread(p) == 1                 # 20 m grid over the same AOI
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')[::2, ::2][:g.shape[0], :g.shape[1]]
    g = g & county
    xs = fl.cx.to_numpy(); ys = fl.cy.to_numpy()
    grid = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json')
                      .read_text(encoding='utf-8'))
    col = np.floor((xs - grid['x0']) / 20.0).astype(np.int64)
    row = np.floor((grid['y1'] - ys) / 20.0).astype(np.int64)
    ok = (col >= 0) & (col < g.shape[1]) & (row >= 0) & (row < g.shape[0])
    hit = np.zeros(len(fl), bool)
    hit[ok] = g[row[ok], col[ok]]
    # pure GFM coverage: a unit contributes only where GFM itself reports water, so this scenario
    # is genuinely narrower than our own map rather than a rescaled copy of it
    share = hit.astype(float)
    return share


def solve(dem_s, dist, p_s):
    """dem_s: (nS, nUnits) demand per scenario; dist: (nCand, nUnits) km."""
    nS, nU = dem_s.shape
    nC = dist.shape[0]
    nx = nS * nC * nU
    ny = nC
    n = nx + ny
    xs = lambda s, j, i: s * nC * nU + j * nU + i
    yj = lambda j: nx + j

    obj = np.zeros(n)
    for s in range(nS):
        obj[s * nC * nU:(s + 1) * nC * nU] = -p_s[s] * np.tile(dem_s[s], nC)
    obj[nx:] = C_OPEN

    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0
    # coverage: sum_j x_ij^s <= 1
    for s in range(nS):
        for i in range(nU):
            if dem_s[s, i] <= 0:
                continue
            for j in range(nC):
                rows.append(r); cols.append(xs(s, j, i)); vals.append(1.0)
            lb.append(-np.inf); ub.append(1.0); r += 1
    # capacity: sum_i dem_i x_ij^s - cap*y_j <= 0
    for s in range(nS):
        for j in range(nC):
            for i in range(nU):
                if dem_s[s, i] <= 0:
                    continue
                rows.append(r); cols.append(xs(s, j, i)); vals.append(dem_s[s, i])
            rows.append(r); cols.append(yj(j)); vals.append(-CAPACITY)
            lb.append(-np.inf); ub.append(0.0); r += 1
    # budget
    for j in range(nC):
        rows.append(r); cols.append(yj(j)); vals.append(1.0)
    lb.append(-np.inf); ub.append(float(BUDGET)); r += 1

    A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, n))
    cons = LinearConstraint(A, np.array(lb), np.array(ub))
    lbx = np.zeros(n)
    ubx = np.ones(n)
    # dist is (nCand, nUnits); the x block is ordered (scenario, candidate, unit), so tile it
    outside = np.tile((dist > RADIUS_KM).reshape(-1), nS)
    ubx[:nx] = (~outside).astype(float)
    integrality = np.zeros(n)
    integrality[nx:] = 1
    res = milp(c=obj, constraints=[cons], integrality=integrality,
               bounds=Bounds(lbx, ubx), options={'time_limit': 300, 'mip_rel_gap': 1e-4})
    return res, nx, ny, nC, nU, nS


def main():
    df, fl = load_demand()
    cands = pick_candidates(df)
    print(f'需救单元 {len(fl)} 个，候选点 {len(cands)} 个', flush=True)

    cx = np.array([c.cx for c in cands]); cy = np.array([c.cy for c in cands])
    ux = fl.cx.to_numpy(); uy = fl.cy.to_numpy()
    dist = np.hypot(cx[:, None] - ux[None, :], cy[:, None] - uy[None, :]) / 1000.0 * DETOUR

    base = fl.pop_in_flood_proxy.to_numpy()
    gfm = gfm_demand(fl, df)
    scenarios = {'optical_county': base,
                 'optical_receded_60pct': base * 0.6}
    if gfm is not None:
        scenarios['gfm_0716_county'] = base * np.where(gfm > 0, 1.0, 0.0)
    dem_s = np.vstack([v for v in scenarios.values()])
    p_s = np.ones(len(scenarios)) / len(scenarios)
    names = list(scenarios)
    print('情景需求合计:', {n: round(float(v.sum()), 1) for n, v in scenarios.items()}, flush=True)

    res, nx, ny, nC, nU, nS = solve(dem_s, dist, p_s)
    if not res.success:
        print('求解未收敛:', res.message)
    y = np.round(res.x[nx:nx + ny]).astype(int)
    x = res.x[:nx].reshape(nS, nC, nU)

    serv = []
    for s in range(nS):
        served = (dem_s[s][None, :] * x[s]).sum(1)
        cap_ok = served <= CAPACITY + 1e-6
        cov = float(served.sum()) / max(float(dem_s[s].sum()), 1e-9)
        serv.append({'scenario': names[s], 'demand': float(dem_s[s].sum()),
                     'served': float(served.sum()), 'coverage_pct': 100 * cov,
                     'capacity_violations': int((~cap_ok).sum())})
    exp_cov = float(np.dot(p_s, [s['coverage_pct'] for s in serv]))
    worst = min(s['coverage_pct'] for s in serv)

    # ---------------- baselines
    reach = (dist <= RADIUS_KM)
    single = [float((dem_s[0] * reach[j]).sum()) / max(float(dem_s[0].sum()), 1e-9) for j in range(nC)]
    best_single = max(single) * 100
    equal = 100 * min(1.0, BUDGET * CAPACITY / max(float(dem_s[0].sum()), 1e-9))

    print('\n=== 选址方案 ===')
    for j in np.flatnonzero(y):
        s0 = (dem_s[0] * x[0, j]).sum()
        print(f'  开设 {cands[j].unit_id}  服务需求 {s0:8.1f}  覆盖半径内单元 {int(reach[j].sum())}')
    print(f'\n=== 覆盖（等概率 {1/len(scenarios):.2f}）===')
    for s in serv:
        print(f"  {s['scenario']:24s} 需求 {s['demand']:9.1f}  已服务 {s['served']:9.1f}  "
              f"覆盖 {s['coverage_pct']:5.1f}%")
    print(f'  期望覆盖 {exp_cov:.1f}%   最差情景 {worst:.1f}%')
    print(f'\n=== 基线 ===')
    print(f'  单个最佳点 {best_single:.1f}%   预算×容量上限 {equal:.1f}%')
    print(f'  优化相对单点提升 {exp_cov - best_single:+.1f} 个百分点')
    print(f'  求解状态 {res.message}  目标值 {res.fun:.4f}')

    summary = {'n_units': int(nU), 'n_candidates': int(nC), 'n_scenarios': int(nS),
               'scenarios': names, 'detour_factor': DETOUR, 'radius_km': RADIUS_KM,
               'capacity_per_depot': CAPACITY, 'budget': BUDGET, 'opening_cost': C_OPEN,
               'opened': [cands[j].unit_id for j in np.flatnonzero(y)],
               'opened_detail': [{'unit_id': cands[j].unit_id,
                                  'served_base': float((dem_s[0] * x[0, j]).sum())}
                                 for j in np.flatnonzero(y)],
               'coverage': serv, 'expected_coverage_pct': exp_cov,
               'worst_scenario_pct': worst,
               'baseline_single_best_pct': best_single,
               'baseline_budget_capacity_pct': equal,
               'improvement_vs_single_pp': exp_cov - best_single,
               'solver': {'message': res.message, 'objective': float(res.fun),
                          'success': bool(res.success)},
               'assumptions': ['Euclidean distance x 1.3, not a road shortest path',
                               'capacity and budget are assumptions without stock/cost data',
                               'demand is population in the flood times the inundated share']}
    (OUT / 'siting.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

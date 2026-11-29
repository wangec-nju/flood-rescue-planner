"""Q4/Q5 rebuilt for the current data situation: ensemble grading and stochastic allocation.

Two things changed since the first version.

First, the mainline model is now the 22-channel U-Net, and no Hengzhou extent produced by it
exists yet. Every number this script emits therefore carries an explicit claim status, and a
product that is not the mainline one may not be quoted in the paper.

Second, the seven Q3 candidate scenarios disagree with each other (rank correlation around
0.55 between O13 and C2), so grading a single scenario and allocating against it is fragile.
This script grades every cell by its average rank position across the ensemble, reports how
often the grade survives a scenario switch, and allocates supplies against the ensemble as a
sample-average approximation instead of one scene.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('q45', ROOT / 'tools/q45_assessment.py')
q45 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q45)

DEFAULT_RUN = 'results/hengzhou-q234-v2'
GRADE_QUANTILES = (0.50, 0.80, 0.95)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def grade(values):
    cuts = np.quantile(values, GRADE_QUANTILES)
    return np.searchsorted(cuts, values, side='right') + 1


def scenario_matrices(run, bound):
    """Per-scenario indicator blocks over cells that have population in every scenario."""
    regions, population, _, scenarios = q45.load_inputs(run)
    per = {s: {c['region_id']: c for c in q45.cells_for(s, regions, population, scenarios, bound)}
           for s in bound}
    common = sorted(set.intersection(*[set(v) for v in per.values()]))
    common = [c for c in common if all(per[s][c]['people_known'] for s in bound)]
    names = list(bound)
    shape = (len(common), len(names))
    share = np.zeros(shape)
    people = np.zeros(shape)
    h_lo = np.zeros(shape)
    h_hi = np.zeros(shape)
    for j, s in enumerate(names):
        for i, c in enumerate(common):
            cell = per[s][c]
            share[i, j] = cell['new_share']
            people[i, j] = cell['people']
            h_lo[i, j] = max(cell['h1_lower'], 0.0)
            h_hi[i, j] = max(cell['h1_upper'], 0.0)
    return dict(names=names, cells=common, meta=[per[names[0]][c] for c in common],
                share=share, people=people, h_lo=h_lo, h_hi=h_hi, per=per, regions=regions)


def score_ensemble(m):
    """Average TOPSIS rank across scenarios, with a lower/upper bound variant."""
    n, k = m['shape'] = (len(m['cells']), len(m['names']))
    out = {'mean': np.zeros(n), 'low': np.zeros(n), 'high': np.zeros(n),
           'per': np.zeros((n, k)), 'weights': {}}
    for j, s in enumerate(m['names']):
        x = np.column_stack([m['share'][:, j], m['people'][:, j], m['h_lo'][:, j]])
        w = q45.entropy_weights(np.where(x > 0, x, 0.0))
        c = q45.topsis(q45.minmax(x), w)
        out['per'][:, j] = c
        out['weights'][s] = [float(v) for v in w]
        xl = np.column_stack([m['share'][:, j], m['people'][:, j], np.zeros(n)])
        xu = np.column_stack([m['share'][:, j], m['people'][:, j], m['h_hi'][:, j]])
        out['low'] += q45.topsis(q45.minmax(xl), w) / k
        out['high'] += q45.topsis(q45.minmax(xu), w) / k
    out['mean'] = out['per'].mean(axis=1)
    return out


def grade_stability(scores, m):
    """Grade each scenario, then report how often a cell keeps its ensemble grade."""
    n = len(m['cells'])
    per_grade = np.column_stack([grade(scores['per'][:, j]) for j in range(len(m['names']))])
    robust = grade(scores['mean'])
    keep = (per_grade == robust[:, None]).mean(axis=1)
    lo = grade(scores['low'])
    hi = grade(scores['high'])
    return robust, per_grade, keep, np.minimum(lo, hi), np.maximum(lo, hi)


def demand_matrix(m, reach):
    """Demand per cell and scenario; unreachable cells carry zero servable demand."""
    d = m['people'].copy()
    d[~reach] = 0.0
    return d


def reachability(m, run, bound, depot):
    """Travel time per scenario; a cell is reachable only if finite under that closure."""
    graph = q45.load_graph(run)
    times = {}
    for s in m['names']:
        closed = q45.closed_edges(graph, ROOT / q45.raster_path(s, bound, run))
        t = q45.travel_minutes(graph, depot, closed)
        times[s] = t[q45.nearest_node(graph, np.array(
            [[(c['x_min'] + c['x_max']) / 2, (c['y_min'] + c['y_max']) / 2] for c in m['meta']]))]
    return times


def saa_allocate(demand, supply, alpha=0.0):
    """Sample-average allocation: one kit vector x, served y_{i,s} <= min(x_i, d_{i,s}).

    The coupling must be per cell, not aggregate: a single row per scenario would let the
    solver park x anywhere and still claim served demand, which produced a plan that
    "allocated" the full supply while serving exactly zero in every scenario.
    """
    from scipy.sparse import coo_matrix, vstack
    cells, k = demand.shape
    nv = cells + cells * k
    c = np.zeros(nv)
    for j in range(k):
        c[cells + j * cells: cells + (j + 1) * cells] = -1.0 / k
    rows, cols, vals = [], [], []
    row = 0
    for j in range(k):
        for i in range(cells):
            rows += [row, row]
            cols += [cells + j * cells + i, i]
            vals += [1.0, -1.0]
            row += 1
    a_parts = [coo_matrix((vals, (rows, cols)), shape=(row, nv))]
    b_parts = [np.zeros(row)]
    if alpha > 0:
        rows, cols, vals, row = [], [], [], 0
        for j in range(k):
            for i in range(cells):
                if demand[i, j] > 0:
                    rows.append(row); cols.append(cells + j * cells + i); vals.append(-1.0)
                    row += 1
        a_parts.append(coo_matrix((vals, (rows, cols)), shape=(row, nv)))
        b_parts.append(np.array([-alpha * d for j in range(k) for d in demand[:, j] if d > 0]))
    supply_row = coo_matrix((np.ones(cells), (np.zeros(cells), np.arange(cells))), shape=(1, nv))
    a_parts.append(supply_row)
    b_parts.append(np.array([supply]))
    a_ub = vstack(a_parts).tocsr()
    b_ub = np.concatenate(b_parts)
    bounds = [(0.0, None)] * cells
    for j in range(k):
        bounds += [(0.0, float(demand[i, j])) for i in range(cells)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        return None
    return res.x[:cells]


def evaluate(plan, demand):
    """Served kits per scenario for a fixed plan."""
    return np.minimum(plan[:, None], demand)


def summarise_plan(plan, demand, times):
    served = evaluate(plan, demand)
    tot = demand.sum(axis=0)
    cov = served.sum(axis=0) / np.where(tot > 0, tot, 1)
    return dict(mean_coverage=float(cov.mean()), worst_coverage=float(cov.min()),
                served_per_scenario=[float(v) for v in served.sum(axis=0)],
                coverage_per_scenario=[float(v) for v in cov])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default=DEFAULT_RUN)
    ap.add_argument('--output', default='results/q45-robust-v1')
    ap.add_argument('--model-id', default='legacy-frozen-lightgbm',
                    help='22ch-unet makes this a paper-grade product; anything else is provisional')
    ap.add_argument('--supply-fraction', type=float, default=0.5)
    ap.add_argument('--alpha', type=float, default=0.0)
    args = ap.parse_args()
    run = (ROOT / args.run).resolve()
    out = ROOT / args.output
    if out.exists():
        raise ValueError('refuse to overwrite')

    bound = q45.bind_scenarios(run)
    print('bound scenarios:', ', '.join(bound), flush=True)
    m = scenario_matrices(run, bound)
    print(f'common cells {len(m["cells"])}', flush=True)
    scores = score_ensemble(m)
    print('ensemble scored', flush=True)
    robust, per_grade, keep, g_lo, g_hi = grade_stability(scores, m)

    # one declared depot for the ensemble, placed at the demand-weighted centroid
    graph = q45.load_graph(run)
    xy = np.array([[(c['x_min'] + c['x_max']) / 2, (c['y_min'] + c['y_max']) / 2] for c in m['meta']])
    w = m['people'].sum(axis=1)
    depot = int(q45.nearest_node(graph, np.array([np.average(xy, axis=0, weights=w)]))[0])
    print('depot', depot, flush=True)
    times = reachability(m, run, bound, depot)
    print('travel times done', flush=True)
    reach = np.column_stack([np.isfinite(times[s]) for s in m['names']])
    demand = demand_matrix(m, reach)
    supply = args.supply_fraction * demand.sum(axis=0).mean()

    print(f'supply {supply:.1f}; solving sample-average LP', flush=True)
    plan = saa_allocate(demand, supply, alpha=args.alpha)
    print('robust plan done', flush=True)
    if plan is None:
        raise RuntimeError('sample-average allocation infeasible; lower the equity floor')

    # baselines: plan as if one scenario were true, evaluated on the whole ensemble
    baselines = {}
    for j, s in enumerate(m['names']):
        print(f'  baseline {s}', flush=True)
        single = saa_allocate(demand[:, [j]], supply, alpha=args.alpha)
        if single is not None:
            baselines[s] = summarise_plan(single, demand, times)
    proportional = w / w.sum() * supply
    baselines['proportional_to_mean_demand'] = summarise_plan(proportional, demand, times)

    summary = summarise_plan(plan, demand, times)
    out.mkdir(parents=True)
    with open(out / 'q4_robust.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['region_id', 'mean_score', 'score_low', 'score_high', 'grade',
                     'grade_low', 'grade_high', 'grade_keep_share', 'people_mean', 'new_share_mean'])
        for i, c in enumerate(m['cells']):
            wr.writerow([c, scores['mean'][i], scores['low'][i], scores['high'][i], robust[i],
                         g_lo[i], g_hi[i], keep[i], m['people'][i].mean(), m['share'][i].mean()])
    with open(out / 'q5_allocation.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['region_id', 'kits', 'demand_mean', 'reachable_scenarios'])
        for i, c in enumerate(m['cells']):
            wr.writerow([c, plan[i], demand[i].mean(), int(reach[i].sum())])

    status = 'paper_grade' if args.model_id == '22ch-unet' else 'provisional_dry_run'
    receipt = dict(status='complete', claim_status=status, model_id=args.model_id,
                   cohort_note='candidate extents from the Q3 product bound below; population '
                               'support 27.98%; not observed inundation',
                   scenarios=list(m['names']), cells=int(len(m['cells'])),
                   depot_node=depot, supply_kits=float(supply),
                   supply_fraction=args.supply_fraction, alpha=args.alpha,
                   q4=dict(mean_grade_counts={str(g): int((robust == g).sum()) for g in range(1, 5)},
                           median_grade_keep=float(np.median(keep)),
                           share_cells_keep_all=float((keep == 1).mean()),
                           weights=scores['weights']),
                   q5=dict(robust=summary, baselines=baselines,
                           delta_vs_best_baseline=float(
                               summary['mean_coverage'] - max(v['mean_coverage']
                                                              for v in baselines.values()))),
                   inputs_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                                  [run / 'q23/region_scenarios.csv', run / 'q23/regions.csv',
                                   run / 'population-on-unvalidated-candidates.json',
                                   run / 'population-on-unvalidated-candidates.grid-1km.csv']},
                   notes=['grade interval comes from the H1 lower/upper bounds, not from model refits',
                          'sample-average allocation maximises expected served kits across the ensemble',
                          'every plan is evaluated on all scenarios, including those it ignores'])
    (out / 'summary.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('claim_status', 'scenarios', 'cells', 'q4', 'q5')},
                     ensure_ascii=False, indent=1)[:2500])


if __name__ == '__main__':
    main()

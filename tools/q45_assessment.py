"""Q4 composite assessment and Q5 supply allocation on the fixed 1-km research grid.

The seven-indicator Q4 table is blocked because buildings, hospitals, shelters and road
exposure have no verified source. This script instead rebuilds a reduced, auditable
indicator set from the Q3 candidate products plus the population grid, scores it with
entropy weights and TOPSIS, and then solves a relief-supply allocation whose demand is
taken directly from that assessment.

Every number is conditional on: unvalidated candidate inundation extents, a population
support footprint covering 27.98% of the research rectangle, and declared travel speeds.
Nothing here is observed disaster impact, victims, or verified road closure.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = 'results/hengzhou-q234-v2'
DEFAULT_SCENARIOS = ('O13', 'C2', 'fusion_consensus')
REQUIRED_COLUMNS = ('region_id', 'scenario', 'new_area_km2', 'new_fraction_full',
                    'h1_index_lower', 'h1_index_upper', 'coverage', 'observed_area_km2')
GRADE_QUANTILES = (0.50, 0.80, 0.95)   # predeclared convention, not a validated standard
WEIGHT_SCHEMES = {'entropy': None, 'equal': (1 / 3, 1 / 3, 1 / 3), 'prior': (0.4, 0.3, 0.3)}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def number(value):
    return None if value in ('', None) else float(value)


def entropy_weights(x):
    """Shannon entropy weights for a non-negative benefit matrix; columns with no mass get 0."""
    n, m = x.shape
    total = x.sum(axis=0)
    live = total > 0
    if not live.any() or n < 2:
        return np.full(m, 1.0 / m)
    r = np.zeros_like(x)
    r[:, live] = x[:, live] / total[live]
    with np.errstate(divide='ignore', invalid='ignore'):
        term = np.where(r > 0, r * np.log(r), 0.0)
    e = -term.sum(axis=0) / math.log(n)
    d = np.where(live, 1.0 - e, 0.0)
    return d / d.sum() if d.sum() > 0 else np.full(m, 1.0 / m)


def minmax(x):
    lo, hi = x.min(axis=0), x.max(axis=0)
    return (x - lo) / np.where(hi > lo, hi - lo, 1.0)


def topsis(z, w):
    v = z * w
    dp = np.sqrt(((v - v.max(axis=0)) ** 2).sum(axis=1))
    dn = np.sqrt(((v - v.min(axis=0)) ** 2).sum(axis=1))
    den = dp + dn
    return np.divide(dn, den, out=np.zeros_like(dn), where=den > 0)


def grade_of(score, quantiles=GRADE_QUANTILES):
    cuts = np.quantile(score, quantiles)
    return np.searchsorted(cuts, score, side='right') + 1


def gini(values):
    v = np.sort(np.asarray(values, dtype=float))
    v = v[v >= 0]
    if v.size == 0 or v.sum() <= 0:
        return None
    n = v.size
    return float(2 * (np.arange(1, n + 1) * v).sum() / (n * v.sum()) - (n + 1) / n)


class UpstreamSchemaError(RuntimeError):
    """Raised when the upstream Q3/population products no longer match this consumer."""


def bind_scenarios(run):
    """Bind each candidate scenario to its population column by raster content hash.

    The population grid names its columns map_01..map_10 and its metadata records a SHA-256
    per map; the Q3 report records the SHA-256 of every candidate raster. Matching on the hash
    means a retrained upstream run re-binds automatically, and a population grid that was not
    regenerated fails loudly instead of silently pairing the wrong column.
    """
    report = run / 'q23/report.json'
    popjson = run / 'population-on-unvalidated-candidates.json'
    for path in (report, popjson):
        if not path.exists():
            raise UpstreamSchemaError(f'missing upstream product: {path}')
    scenarios = json.loads(report.read_text()).get('scenarios')
    maps = json.loads(popjson.read_text()).get('maps')
    if not isinstance(scenarios, dict) or not isinstance(maps, list):
        raise UpstreamSchemaError('q23 report or population metadata has an unexpected shape')
    by_sha = {m.get('sha256'): m.get('map_id') for m in maps if m.get('sha256')}
    bound, unmatched = {}, []
    for name, meta in scenarios.items():
        sha = meta.get('expected_sha') or meta.get('output_sha256')
        column = by_sha.get(sha)
        if column is None:
            unmatched.append(name)
        else:
            bound[name] = column
    if unmatched:
        raise UpstreamSchemaError(
            'no population column matches the candidate raster hash for: '
            + ', '.join(sorted(unmatched))
            + '. Regenerate results/hengzhou-q234-v2 population products after retraining; '
              'do not reuse the previous grid.')
    return bound


def require_columns(rows, label):
    if not rows:
        raise UpstreamSchemaError(f'{label} is empty')
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        raise UpstreamSchemaError(f'{label} is missing columns: ' + ', '.join(missing))


def load_inputs(run):
    regions = {r['region_id']: r for r in read_csv(run / 'q23/regions.csv')}
    population = {r['cell_id']: r for r in
                  read_csv(run / 'population-on-unvalidated-candidates.grid-1km.csv')}
    meta = json.loads((run / 'population-on-unvalidated-candidates.json').read_text())
    scenarios = {}
    for row in read_csv(run / 'q23/region_scenarios.csv'):
        scenarios.setdefault(row['scenario'], {})[row['region_id']] = row
    return regions, population, meta, scenarios


def cells_for(scenario, regions, population, scenarios, bound):
    """Per-cell indicators; missing population stays None instead of being imputed."""
    table, map_id = scenarios[scenario], bound[scenario]
    out = []
    for rid, region in regions.items():
        row = table[rid]
        if float(row['observed_area_km2']) <= 0:
            continue
        pop = population[rid]
        people = number(pop[f'{map_id}_known_new_candidate_people'])
        coverage = float(pop['population_coverage_fraction'])
        out.append(dict(region_id=rid, row=int(region['region_row']), col=int(region['region_col']),
                        x_min=float(region['x_min']), y_min=float(region['y_min']),
                        x_max=float(region['x_max']), y_max=float(region['y_max']),
                        new_area_km2=float(row['new_area_km2']),
                        new_share=float(row['new_fraction_full']),
                        h1_lower=float(row['h1_index_lower']), h1_upper=float(row['h1_index_upper']),
                        observed_km2=float(row['observed_area_km2']),
                        observation_coverage=float(row['coverage']),
                        people=people, people_coverage=coverage,
                        people_known=people is not None and coverage > 0))
    return out


def score(cells, weights=None, use_people=True):
    """TOPSIS closeness over the cells that carry every indicator in the chosen set."""
    if use_people:
        idx = [i for i, c in enumerate(cells) if c['people_known']]
    else:
        idx = list(range(len(cells)))
    if len(idx) < 3:
        return None
    x = np.array([[cells[i]['new_share'],
                   cells[i]['people'] if use_people else 0.0,
                   max(cells[i]['h1_lower'], 0.0)] for i in idx], dtype=float)
    if not use_people:
        x = x[:, [0, 2]]
    z = minmax(x)
    if weights is None:
        w = entropy_weights(x)
    else:
        w = np.array(weights, dtype=float)
        if not use_people:
            w = w[[0, 2]] / w[[0, 2]].sum()
    return dict(idx=idx, score=topsis(z, w), weights=w)


def build_q4(regions, population, scenarios, bound):
    packs = {}
    for scenario in bound:
        if scenario not in scenarios:
            raise UpstreamSchemaError(f'scenario {scenario} missing from region_scenarios.csv')
        cells = cells_for(scenario, regions, population, scenarios, bound)
        full, area = score(cells), score(cells, use_people=False)
        if full is None:
            raise ValueError(f'no scored cohort for {scenario}')
        grades = grade_of(full['score'])
        _, counts = np.unique(np.round(full['score'], 12), return_counts=True)
        degenerate = bool(counts.max() / len(full['score']) > 0.5)
        for k, i in enumerate(full['idx']):
            cells[i]['score'] = float(full['score'][k])
            cells[i]['grade'] = '' if degenerate else int(grades[k])
        packs_note = dict(degenerate=degenerate,
                          modal_share=float(counts.max() / len(full['score'])),
                          distinct_scores=int(len(counts)))
        for k, i in enumerate(area['idx']):
            cells[i]['score_area_only'] = float(area['score'][k])
        packs[scenario] = dict(cells=cells, weights=full['weights'], grading=packs_note)
    return packs


def stability(packs):
    base = packs['O13']
    out = {'weight_schemes': {}, 'scenarios': {}, 'population_vs_area_only': {}}
    for name, w in WEIGHT_SCHEMES.items():
        alt = score(base['cells'], weights=w)
        alt_score = {cells_i: float(s) for cells_i, s in zip(alt['idx'], alt['score'])}
        base_ids = [c['region_id'] for c in base['cells'] if 'score' in c]
        pairs = [(base['cells'][i]['region_id'], s) for i, s in alt_score.items()
                 if 'score' in base['cells'][i]]
        top_base = {c['region_id'] for c in
                    sorted((c for c in base['cells'] if 'score' in c), key=lambda c: -c['score'])[:100]}
        top_alt = set(r for r, _ in sorted(pairs, key=lambda t: -t[1])[:100])
        out['weight_schemes'][name] = dict(
            weights=[float(v) for v in alt['weights']],
            kendall_tau=float(kendalltau([c['score'] for c in base['cells'] if 'score' in c],
                                         [s for _, s in pairs]).statistic),
            top100_overlap=len(top_base & top_alt) / 100)
    for other in ('C2', 'fusion_consensus'):
        a = {c['region_id']: c['score'] for c in base['cells'] if 'score' in c}
        b = {c['region_id']: c['score'] for c in packs[other]['cells'] if 'score' in c}
        common = sorted(set(a) & set(b))
        if len(common) > 10:
            out['scenarios'][other] = dict(common_cells=len(common), spearman=float(
                spearmanr([a[k] for k in common], [b[k] for k in common]).statistic))
    a = {c['region_id']: c['score_area_only'] for c in base['cells'] if 'score_area_only' in c}
    b = {c['region_id']: c['score'] for c in base['cells'] if 'score' in c}
    common = sorted(set(a) & set(b))
    rank_a = np.argsort(-np.array([a[k] for k in common]))
    rank_b = np.argsort(-np.array([b[k] for k in common]))
    out['population_vs_area_only'] = dict(
        common_cells=len(common),
        spearman=float(spearmanr([a[k] for k in common], [b[k] for k in common]).statistic),
        top100_overlap=len(set(np.array(common)[rank_a][:100]) & set(np.array(common)[rank_b][:100])) / 100)
    return out


def load_graph(run):
    z = np.load(run / 'roadgraph/roadgraph_numeric.npz', allow_pickle=True)
    return dict(nodes=z['nodes_xy'], edges=z['edges_uv'], minutes=z['edge_fields_2_3'][:, 1],
                rows=z['sample_rows'], cols=z['sample_cols'], offsets=z['sample_offsets'])


def closed_edges(graph, raster_path):
    """Scenario: an edge is impassable if any sampled pixel falls in candidate class 1 or 2."""
    with rasterio.open(raster_path) as ds:
        raster = ds.read(1)
    hits = np.isin(raster[graph['rows'], graph['cols']], [1, 2])
    off = graph['offsets']
    closed = np.zeros(len(graph['edges']), dtype=bool)
    for e in range(len(closed)):
        lo, hi = off[e], off[e + 1]
        if hi > lo and hits[lo:hi].any():
            closed[e] = True
    return closed


def travel_minutes(graph, source, closed=None):
    n = len(graph['nodes'])
    uv, w = graph['edges'], graph['minutes']
    keep = np.ones(len(uv), dtype=bool) if closed is None else ~closed
    m = coo_matrix((w[keep], (uv[keep, 0], uv[keep, 1])), shape=(n, n))
    return dijkstra(m, directed=False, indices=[source])[0]


def nearest_node(graph, points):
    nodes = graph['nodes']
    return np.array([int(np.argmin(np.hypot(*(nodes - p).T))) for p in points])


def allocate(demand, supply, policy='max_volume', alpha=0.0, times=None):
    """Allocate kits under a total-supply cap.

    max_volume   : maximise served kits (ties broken arbitrarily by the solver).
    min_shortfall: first maximise served kits, then minimise the largest per-cell
                   shortfall fraction, which removes the solver's freedom to pick an
                   arbitrary unequal vertex.
    """
    n = len(demand)
    if policy == 'max_volume':
        res = linprog(-np.ones(n), A_ub=np.ones((1, n)), b_ub=[supply],
                      bounds=[(alpha * d, d) for d in demand], method='highs')
        return res.x if res.success else None
    stage1 = linprog(-np.ones(n), A_ub=np.ones((1, n)), b_ub=[supply],
                     bounds=[(0.0, d) for d in demand], method='highs')
    if not stage1.success:
        return None
    served = float(-stage1.fun)
    if policy == 'min_time':
        # Same volume, but serve the closest demand first.
        A = np.vstack([np.ones(n), -np.ones(n)])
        b = [supply, -served * (1 - 1e-6)]
        res = linprog(np.asarray(times, dtype=float), A_ub=A, b_ub=b,
                      bounds=[(0.0, d) for d in demand], method='highs')
        return res.x if res.success else None
    # Variables x_1..x_n, t ; x_i + t*d_i >= d_i  ->  -x_i - d_i t <= -d_i
    A_ub = np.zeros((n + 2, n + 1))
    A_ub[0, :n] = np.ones(n)                       # supply cap
    A_ub[1:n + 1, :n] = -np.eye(n)                 # shortfall rows
    A_ub[1:n + 1, n] = -np.asarray(demand)
    A_ub[n + 1, :n] = -np.ones(n)                  # served >= stage-1 optimum
    b_ub = np.concatenate([[supply], -np.asarray(demand), [-served * (1 - 1e-6)]])
    c = np.zeros(n + 1); c[n] = 1.0
    bounds = [(0.0, d) for d in demand] + [(0.0, 1.0)]
    stage2 = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if not stage2.success:
        return None
    return stage2.x[:n]


def build_q5(packs, scenario='O13', kit_ratio=1.0, supply_fraction=0.5, closure=True,
             policy='max_volume', bound=None, run=None):
    run = Path(run) if run is not None else ROOT / DEFAULT_RUN
    graph = load_graph(run)
    cells = [c for c in packs[scenario]['cells'] if c['people_known'] and c['people'] > 0]
    demand = np.array([c['people'] * kit_ratio for c in cells])
    xy = np.array([[(c['x_min'] + c['x_max']) / 2, (c['y_min'] + c['y_max']) / 2] for c in cells])
    depot = int(nearest_node(graph, np.array([np.average(xy, axis=0, weights=demand)]))[0])
    closed = closed_edges(graph, ROOT / raster_path(scenario, bound, run)) if closure else None
    times = travel_minutes(graph, depot, closed)
    cell_time = times[nearest_node(graph, xy)]
    reachable = np.isfinite(cell_time)
    unreachable_demand = float(demand[~reachable].sum())
    supply = supply_fraction * demand[reachable].sum()
    plan = np.zeros_like(demand)
    plan[reachable] = allocate(demand[reachable], supply, policy=policy,
                               times=cell_time[reachable])
    if not np.isfinite(plan).all():
        raise ValueError('allocation infeasible')
    ratio = np.divide(plan, demand, out=np.zeros_like(plan), where=demand > 0)
    shortfall = 1.0 - ratio[reachable]
    return dict(cells=cells, demand=demand, plan=plan, time=cell_time, depot=depot,
                supply=supply, served=float(plan.sum()),
                coverage=float(plan.sum() / demand[reachable].sum()),
                gini=gini(ratio[reachable]), fully_served=int((ratio[reachable] > 1 - 1e-9).sum()),
                closed_edges=int(closed.sum()) if closed is not None else None,
                reachable=int(reachable.sum()), unreachable_demand=unreachable_demand,
                reachable_demand=float(demand[reachable].sum()),
                max_shortfall=float(shortfall.max()),
                mean_time_served=float(np.average(cell_time[reachable], weights=plan[reachable]))
                if plan.sum() > 0 else None)


def raster_path(scenario, bound, run):
    map_id = bound[scenario]
    meta = json.loads((run / 'population-on-unvalidated-candidates.json').read_text())
    for m in meta['maps']:
        if m['map_id'] == map_id:
            return m['path'].replace(str(ROOT) + '/', '')
    raise KeyError(map_id)


def frontier(packs, scenario='O13', fractions=(0.2, 0.4, 0.6, 0.8), bound=None, run=None):
    """Same volume, two policies: fill what you can versus equalise the worst cell."""
    rows = []
    for f in fractions:
        for policy in ('max_volume', 'min_time', 'min_shortfall'):
            base = build_q5(packs, scenario, supply_fraction=f, policy=policy, bound=bound, run=run)
            rows.append(dict(scenario=scenario, policy=policy, supply_fraction=f,
                             demand_servable_people=base['reachable_demand'],
                             demand_unreachable_people=base['unreachable_demand'],
                             served_people=base['served'], coverage=base['coverage'],
                             gini=base['gini'], max_shortfall=base['max_shortfall'],
                             fully_served=base['fully_served'],
                             mean_time_served=base['mean_time_served']))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default=DEFAULT_RUN, help='upstream Q3/population result directory')
    ap.add_argument('--output', default='results/q45-framework-v1')
    ap.add_argument('--scenarios', default=','.join(DEFAULT_SCENARIOS),
                    help='comma separated; each must bind to a population column by raster hash')
    args = ap.parse_args()
    run = (ROOT / args.run).resolve()
    out = ROOT / args.output
    if out.exists():
        raise ValueError('refuse to overwrite')

    bound_all = bind_scenarios(run)
    wanted = [s.strip() for s in args.scenarios.split(',') if s.strip()]
    missing = [s for s in wanted if s not in bound_all]
    if missing:
        raise UpstreamSchemaError('scenarios not found upstream: ' + ', '.join(missing))
    bound = {s: bound_all[s] for s in wanted}

    inputs = [run / 'q23/region_scenarios.csv', run / 'q23/regions.csv',
              run / 'population-on-unvalidated-candidates.grid-1km.csv',
              run / 'population-on-unvalidated-candidates.json', run / 'q23/report.json',
              run / 'roadgraph/roadgraph_numeric.npz', Path(__file__)]
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}

    regions, population, _, scenarios = load_inputs(run)
    require_columns(read_csv(run / 'q23/region_scenarios.csv'), 'q23/region_scenarios.csv')
    packs = build_q4(regions, population, scenarios, bound)
    stab = stability(packs)
    out.mkdir(parents=True)

    summary = {}
    for scenario, pack in packs.items():
        with open(out / f'q4_scores_{scenario}.csv', 'w', newline='', encoding='utf-8') as f:
            cols = ['region_id', 'row', 'col', 'new_area_km2', 'new_share', 'h1_lower',
                    'people', 'people_coverage', 'observation_coverage', 'score', 'grade',
                    'score_area_only']
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore', restval='')
            w.writeheader()
            w.writerows(pack['cells'])
        scored = [c for c in pack['cells'] if 'score' in c]
        summary[scenario] = dict(
            observed_cells=len(pack['cells']), scored_cells=len(scored),
            scored_share=len(scored) / len(pack['cells']),
            weights=[float(v) for v in pack['weights']],
            grade_counts={str(k): int(sum(c['grade'] == k for c in scored)) for k in range(1, 5)},
            grading=pack['grading'],
            new_area_top50_km2=float(sum(sorted((c['new_area_km2'] for c in scored), reverse=True)[:50])),
            new_area_scored_km2=float(sum(c['new_area_km2'] for c in scored)),
            people_scored=float(sum(c['people'] for c in scored)))

    q5 = build_q5(packs, wanted[0], bound=bound, run=run)
    rows = frontier(packs, wanted[0], bound=bound, run=run)
    with open(out / 'q5_allocation.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['region_id', 'people', 'demand_kits', 'allocated_kits', 'coverage_ratio',
                    'travel_minutes', 'new_area_km2'])
        for c, d, x, t in zip(q5['cells'], q5['demand'], q5['plan'], q5['time']):
            w.writerow([c['region_id'], c['people'], d, x, x / d, t, c['new_area_km2']])
    with open(out / 'q5_frontier.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    after = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    receipt = dict(status='complete', upstream_run=args.run,
                   bound_scenarios={k: v for k, v in bound.items()},
                   scope='Unvalidated Q3 candidates on the fixed 1-km grid; population support '
                         '27.98%; travel times from the extracted road graph with declared closure scenario.',
                   q4=summary, stability=stab,
                   q5=dict(cells=int(len(q5['cells'])), demand_kits=float(q5['demand'].sum()),
                           supply_kits=float(q5['supply']), served_kits=float(q5['served']),
                           coverage=float(q5['coverage']), gini=float(q5['gini']),
                           fully_served=int(q5['fully_served']), closed_edges=q5['closed_edges'],
                           reachable_cells=int(q5['reachable']), depot_node=int(q5['depot']),
                           unreachable_demand_people=float(q5['unreachable_demand']),
                           reachable_demand_people=float(q5['reachable_demand']),
                           max_shortfall=float(q5['max_shortfall']),
                           mean_time_served=q5['mean_time_served']),
                   inputs_unchanged=before == after, inputs_before=before, inputs_after=after)
    (out / 'summary.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if not k.startswith('inputs_')},
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

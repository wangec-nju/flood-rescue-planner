"""Q4/Q5 v3: grade and allocate with the new building, road and facility exposure layers.

Five indicators per cell and candidate scenario: new-inundation share, exposed people,
building footprints intersecting the candidate extent, road length inside it, and distance
to the nearest mapped medical point. Scoring is the same ensemble TOPSIS as before, so the
result is comparable to the earlier three-indicator run while adding what the new data pack
makes measurable.

Q5 demand becomes people plus a declared number of kits per exposed building, with the
building weight swept because that coefficient is an assumption, not a measurement.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


q45 = load('q45', 'tools/q45_assessment.py')
q45r = load('q45r', 'tools/q45_robust.py')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default='results/hengzhou-q234-v2')
    ap.add_argument('--exposure', default='results/q45-exposure-v1/exposure_grids.npz')
    ap.add_argument('--output', default='results/q45-exposure-assess-v1')
    ap.add_argument('--kit-per-building', type=float, default=0.5)
    ap.add_argument('--supply-fraction', type=float, default=0.5)
    args = ap.parse_args()
    run = (ROOT / args.run).resolve()
    out = ROOT / args.output
    if out.exists():
        raise ValueError('refuse to overwrite')
    bound = q45.bind_scenarios(run)
    m = q45r.scenario_matrices(run, bound)
    z = np.load(ROOT / args.exposure, allow_pickle=True)
    n, k = len(m['cells']), len(m['names'])
    rows = np.array([c['row'] for c in m['meta']])
    cols = np.array([c['col'] for c in m['meta']])
    bgrids = z['buildings'].item() if z['buildings'].dtype == object else z['buildings']
    rgrids = z['roads'].item() if z['roads'].dtype == object else z['roads']
    bld = np.column_stack([bgrids[bound[s]][rows, cols] for s in m['names']]).astype(float)
    road = np.column_stack([rgrids[bound[s]][rows, cols] for s in m['names']])
    med = z['medical_km'][rows, cols]
    shel = z['shelter_km'][rows, cols]

    score = {'per': np.zeros((n, k))}
    for j in range(k):
        x = np.column_stack([m['share'][:, j], m['people'][:, j], bld[:, j], road[:, j],
                             np.maximum(0.0, med.max() - med)])
        w = q45.entropy_weights(np.where(x > 0, x, 0.0))
        score['per'][:, j] = q45.topsis(q45.minmax(x), w)
    score['mean'] = score['per'].mean(axis=1)
    score['low'] = score['per'].min(axis=1)
    score['high'] = score['per'].max(axis=1)
    robust, per_grade, keep, lo, hi = q45r.grade_stability(score, m)

    graph = q45.load_graph(run)
    xy = np.array([[(c['x_min'] + c['x_max']) / 2, (c['y_min'] + c['y_max']) / 2] for c in m['meta']])
    ew = m['people'].sum(axis=1)
    depot = int(q45.nearest_node(graph, np.array([np.average(xy, axis=0, weights=ew)]))[0])
    times = q45r.reachability(m, run, bound, depot)
    reach = np.column_stack([np.isfinite(times[s]) for s in m['names']])

    results = {}
    for label, kappa in (('people_only', 0.0), ('kits_0.5', 0.5), ('kits_1.0', 1.0)):
        demand = (m['people'] + kappa * bld) * reach
        supply = args.supply_fraction * demand.sum(axis=0).mean()
        plan = q45r.saa_allocate(demand, supply)
        if plan is None:
            raise RuntimeError('infeasible allocation')
        served = np.minimum(plan[:, None], demand)
        cov = served.sum(axis=0) / np.where(demand.sum(axis=0) > 0, demand.sum(axis=0), 1)
        results[label] = dict(kappa=kappa, supply=float(supply), plan_sum=float(plan.sum()),
                              mean_coverage=float(cov.mean()), worst_coverage=float(cov.min()))

    out.mkdir(parents=True)
    with open(out / 'q4_exposure_scores.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['region_id', 'mean_score', 'grade', 'grade_keep', 'grade_low', 'grade_high',
                    'people_mean', 'buildings_mean', 'road_m_mean', 'medical_km', 'shelter_km'])
        for i, c in enumerate(m['cells']):
            w.writerow([c, score['mean'][i], robust[i], keep[i], lo[i], hi[i],
                        m['people'][i].mean(), bld[i].mean(), road[i].mean(), med[i], shel[i]])
    with open(out / 'q5_demand.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['region_id', 'people_mean', 'buildings_mean', 'demand_kits_0.5', 'reachable_scenarios'])
        for i, c in enumerate(m['cells']):
            w.writerow([c, m['people'][i].mean(), bld[i].mean(),
                        (m['people'][i].mean() + 0.5 * bld[i].mean()), int(reach[i].sum())])
    receipt = dict(status='complete', claim_status='provisional_dry_run',
                   model_id='legacy-frozen-lightgbm ensemble',
                   scenarios=list(m['names']), cells=int(n), depot_node=depot,
                   indicators=['new_share', 'people', 'buildings', 'road_length', 'medical_distance'],
                   q4=dict(grade_counts={str(g): int((robust == g).sum()) for g in range(1, 5)},
                           median_keep=float(np.median(keep)),
                           buildings_exposed_total=float(bld.sum()),
                           road_exposed_km_total=float(road.sum() / 1000),
                           medical_distance_median_km=float(np.median(med)),
                           shelter_distance_median_km=float(np.median(shel))),
                   q5=results,
                   inputs={str(p.relative_to(ROOT)): sha(p) for p in
                           [run / 'q23/region_scenarios.csv', run / 'q23/regions.csv',
                            run / 'population-on-unvalidated-candidates.json',
                            ROOT / args.exposure]},
                   limitations=['candidate extents, not observed inundation',
                                'buildings are model outlines published after the event',
                                'medical points are map markers; only 2 of 5 shelters located',
                                'kit-per-building coefficient is an assumption, hence the sweep'])
    (out / 'summary.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('q4', 'q5')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

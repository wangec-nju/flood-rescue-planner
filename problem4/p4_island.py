"""Problem 4: island population from the road graph.

The notes ask for this: treat the road network as a graph, remove the segments the flood cuts,
recompute connected components, and overlap them with settlements. That is strictly better defined
than asking whether a road is "interrupted", and it feeds Problem 5 directly.

Each edge in roadgraph.pkl carries the grid pixel indices sampled along it, so deciding whether the
flood cuts an edge is a lookup rather than a geometry operation: an edge is cut when any of its
sampled pixels is inundated.

Definition used, stated because "island" is a choice: the component holding the most population is
the mainland, and every settlement whose nearest node lies in another component is isolated. A unit
is settled if it holds any population.

Caveat: the road graph is OSM 2026-11-27, i.e. after the event, and carries no passability status.
Removing flooded edges models the water but cannot model bridges that failed or roads that were
later repaired.
"""
from pathlib import Path
import json
import pickle
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p3_common as C

GRAPH = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou' / 'infrastructure' / 'roads' / 'roadgraph.pkl'
P3 = ROOT.parent / 'problem3' / 'results'
UNITS = ROOT / 'results' / 'p4_units' / 'units.csv'
OUT = ROOT / 'results' / 'p4_island'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    flood = np.load(P3 / 'p3_flood' / 'flood_mask.npy')
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    H, W = flood.shape
    g = pickle.loads(GRAPH.read_bytes())
    nodes = np.asarray(g['nodes'], float)
    edges = g['edges']
    n = len(nodes)
    print(f'路网 {n} 节点 / {len(edges)} 边', flush=True)

    cut = np.zeros(len(edges), bool)
    inside = np.zeros(len(edges), bool)
    for i, e in enumerate(edges):
        rows = np.asarray(e[6]); cols = np.asarray(e[7])
        if rows.size == 0:
            continue
        rows = np.clip(rows, 0, H - 1); cols = np.clip(cols, 0, W - 1)
        cut[i] = bool(flood[rows, cols].any())
        inside[i] = bool(county[rows, cols].any())
    print(f'  被洪涝切断的边 {int(cut.sum())} ({100*cut.mean():.2f}%)，'
          f'触及县界的边 {int(inside.sum())}', flush=True)

    # ---------------------------------------------------------------- components with cut edges
    keep = ~cut
    u = np.array([e[0] for e in edges])[keep]
    v = np.array([e[1] for e in edges])[keep]
    w = np.array([e[2] for e in edges])[keep]
    A = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    ncomp, lab = connected_components(A, directed=False)
    lab_full = connected_components(coo_matrix((np.ones(len(edges)), (
        np.array([e[0] for e in edges]), np.array([e[1] for e in edges]))), shape=(n, n)),
        directed=False)[1]
    print(f'  断边后连通分量 {ncomp} 个（未断边 {lab_full.max()+1} 个）', flush=True)

    # ---------------------------------------------------------------- settle units on nodes
    import pandas as pd
    df = pd.read_csv(UNITS, encoding='utf-8')
    settled = df[df['pop'] > 0].reset_index(drop=True)
    tree = cKDTree(nodes)
    d_nn, nn = tree.query(np.c_[settled.cx, settled.cy])
    settled['node'] = nn
    settled['component_cut'] = lab[nn]
    settled['component_full'] = lab_full[nn]

    pop_by_comp = settled.groupby('component_cut')['pop'].sum().sort_values(ascending=False)
    main_comp = int(pop_by_comp.index[0])
    settled['isolated'] = settled.component_cut != main_comp
    settled['isolated_by_flood'] = settled.isolated & (settled.component_full == main_comp)

    island_pop = float(settled.loc[settled.isolated, 'pop'].sum())
    island_pop_by_flood = float(settled.loc[settled.isolated_by_flood, 'pop'].sum())
    n_units_iso = int(settled.isolated.sum())
    print(f'\n=== 孤岛人口 ===')
    print(f'  主连通分量容纳 {pop_by_comp.iloc[0]:,.0f} 人')
    print(f'  孤岛单元 {n_units_iso} 个，人口 {island_pop:,.0f}')
    print(f'  其中"因洪水才孤岛"（未断边时同一分量）: '
          f'{int(settled.isolated_by_flood.sum())} 个单元，{island_pop_by_flood:,.0f} 人')
    print(f'  占县内人口 {100*island_pop/max(df["pop"].sum(),1e-9):.3f}%')

    top = settled[settled.isolated].nlargest(10, 'pop')[
        ['unit_id', 'cx', 'cy', 'pop', 'flood_share', 'dist_medical_km', 'component_cut']]
    print('\n  最大的孤立居民点：')
    print(top.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    settled.to_csv(OUT / 'settled_units.csv', index=False, encoding='utf-8')

    summary = {'n_nodes': n, 'n_edges': len(edges),
               'n_edges_cut_by_flood': int(cut.sum()),
               'pct_edges_cut': round(100 * float(cut.mean()), 3),
               'n_components_after_cut': int(ncomp),
               'n_components_before_cut': int(lab_full.max() + 1),
               'main_component_population': float(pop_by_comp.iloc[0]),
               'island_units': n_units_iso,
               'island_population': island_pop,
               'island_units_due_to_flood': int(settled.isolated_by_flood.sum()),
               'island_population_due_to_flood': island_pop_by_flood,
               'island_share_of_county_pop_pct': round(100 * island_pop / max(float(df['pop'].sum()), 1e-9), 3),
               'top_isolated': top.to_dict('records'),
               'definition': 'mainland = component holding the most population; everything else is isolated',
               'caveats': ['road graph is OSM after the event, no passability status',
                           'removing flooded edges models water only, not failed bridges',
                           'settlements mapped to the nearest graph node, ignoring building-level access']}
    (OUT / 'island.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

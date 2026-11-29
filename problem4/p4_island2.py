"""Problem 4: make island population robust by defining isolation against a hub, not a plurality.

The original definition took the most populous connected component as the mainland and called
everything else isolated. That works when the road network fragments into one big piece and a few
small ones, which is what the threshold mask produced (584 components, 109,104 people isolated).
It collapses when the mask is fragmented enough to cut the network into many pieces of comparable
size, which is what the model's probability map does: the largest component then holds only part of
the population and "isolated" balloons to 567,966 people, 63% of the county. That number is an
artefact of the definition, not a finding.

Isolation is therefore defined operationally: a settlement is isolated when it cannot reach the
county seat without crossing a flooded road segment. The seat is 横州市政府 at 109.270 E, 22.680 N,
mapped to the nearest road node; reachability is a BFS on the graph with the flood-cut edges
removed. That is the question a rescue planner actually asks, and it does not depend on how the
population happens to be distributed between components.

Both definitions are reported so the difference stays visible.
"""
from pathlib import Path
import json
import pickle
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p4_cfg

GRAPH = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou' / 'infrastructure' / 'roads' / 'roadgraph.pkl'
OUT = p4_cfg.base('p4_island')
SEAT = (109.270, 22.680)          # 横州市政府


def main():
    flood = p4_cfg.flood_mask()
    H, W = flood.shape
    g = pickle.loads(GRAPH.read_bytes())
    nodes = np.asarray(g['nodes'], float)
    edges = g['edges']
    n = len(nodes)

    cut = p4_cfg.cut_edges(flood, edges)
    keep = ~cut
    u = np.array([e[0] for e in edges])[keep]; v = np.array([e[1] for e in edges])[keep]
    A = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    ncomp, lab = connected_components(A, directed=False)
    full = connected_components(coo_matrix((np.ones(len(edges)), (
        np.array([e[0] for e in edges]), np.array([e[1] for e in edges]))), shape=(n, n)),
        directed=False)[1]
    print(f'断边 {int(cut.sum())} / {len(edges)}，连通分量 {ncomp}（未断 {full.max()+1}）')

    df = pd.read_csv(p4_cfg.units_csv(), encoding='utf-8')
    st = df[df['pop'] > 0].reset_index(drop=True)
    tree = cKDTree(nodes)
    _, nn = tree.query(np.c_[st.cx, st.cy])
    st['node'] = nn
    st['comp'] = lab[nn]
    st['comp_full'] = full[nn]

    # ---- definition 1: not in the most populous component
    by = st.groupby('comp')['pop'].sum().sort_values(ascending=False)
    main = int(by.index[0])
    st['iso_comp'] = st.comp != main

    # ---- definition 2: cannot reach the county seat on the cut graph
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True)
    sx, sy = tr.transform(*SEAT)
    _, hub = tree.query([[sx, sy]])
    hub = int(hub[0])
    st['iso_hub'] = st.comp != lab[hub]
    reachable_people = float(st.loc[~st.iso_hub, 'pop'].sum())
    print(f'县城节点 {hub} 所在分量 {lab[hub]}，可达人口 {reachable_people:,.0f}')

    # Component labels are local to each graph. Use the full graph's label for
    # the reference node before comparing with settlements' full-graph labels.
    mainland_node = int(np.flatnonzero(lab == main)[0])
    st['iso_comp_flood'] = st.iso_comp & (st.comp_full == full[mainland_node])
    st['iso_hub_flood'] = st.iso_hub & (st.comp_full == full[hub])

    p1 = st.loc[st.iso_comp, 'pop'].sum()
    p2 = st.loc[st.iso_hub, 'pop'].sum()
    n1 = int(st.iso_comp.sum()); n2 = int(st.iso_hub.sum())
    print(f'\n=== 孤岛人口 ===')
    print(f'  按最大分量（旧）: {n1} 个居民点，{p1:,.0f} 人（{100*p1/df["pop"].sum():.2f}%）')
    print(f'  按县城可达（新）: {n2} 个居民点，{p2:,.0f} 人（{100*p2/df["pop"].sum():.2f}%）')

    top = st[st.iso_hub].nlargest(8, 'pop')[
        ['unit_id', 'pop', 'flood_share', 'dist_medical_km', 'dist_edge_km']]
    print('\n  最大孤立居民点（县城可达口径）：')
    print(top.to_string(index=False, float_format=lambda x: f'{x:.2f}'))

    # p4_ext reads a column called 'isolated'; keep the name stable and point it at the primary
    # definition, otherwise the downstream merge silently loses the island population
    st['isolated'] = st['iso_hub']
    st.to_csv(OUT / 'settled_units.csv', index=False, encoding='utf-8')
    summ = {'variant': p4_cfg.VARIANT,
            'n_edges': len(edges), 'n_edges_cut_by_flood': int(cut.sum()),
            'n_components_after_cut': int(ncomp), 'n_components_before_cut': int(full.max() + 1),
            'hub_node': hub, 'hub_component': int(lab[hub]),
            'reachable_population': reachable_people,
            'island_units_definition_largest_component': n1,
            'island_population_definition_largest_component': float(p1),
            'island_units': n2,
            'island_population': float(p2),
            'island_units_due_to_flood': int(st.iso_hub_flood.sum()),
            'island_population_due_to_flood': float(st.loc[st.iso_hub_flood, 'pop'].sum()),
            'island_share_of_county_pop_pct': round(100 * p2 / max(float(df['pop'].sum()), 1e-9), 3),
            'definition': 'a settlement is isolated when it cannot reach the county seat without crossing a flooded edge',
            'old_definition_note': ('largest connected component as mainland; collapses when the mask '
                                    'fragments the network, so it is reported but not used'),
            'caveats': ['road graph is OSM after the event, no passability status',
                        'removing flooded edges models water only, not failed bridges',
                        'settlements mapped to the nearest graph node']}
    (OUT / 'island.json').write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

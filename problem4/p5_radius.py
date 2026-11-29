"""Problem 5: reachability ceiling against service radius, on whichever flood mask is in force.

The siting model fixes a 15 km radius, so the useful question after the fact is how much of the
demand any subset of the candidate pool could reach if that radius were relaxed. That ceiling is a
property of the demand and the network, not of the budget, which is why it explains why adding
depots stops helping.

The numbers must be recomputed per mask. An earlier version of this analysis was done on the GF-3
threshold mask and its 25 km figure (86.6%) was then quoted for the model mask, where the same
radius gives a very different answer: the two masks put the demand in different places, and
reachability is entirely a question of where the demand sits.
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p4_cfg

GRAPH = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou' / 'infrastructure' / 'roads' / 'roadgraph.pkl'
OUT = p4_cfg.base('p5_radius')
RADII = [10, 15, 20, 25, 30, 40, 60]
N_CAND = 12
SPACING_M = 3000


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
    L = np.array([e[2] for e in edges])[keep] / 1000.0
    A = coo_matrix((np.r_[L, L], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()

    df = pd.read_csv(p4_cfg.units_csv(), encoding='utf-8')
    fl = df[df.flood_km2 > 0].reset_index(drop=True)
    cand = df[(df.flood_km2 == 0) & (df['pop'] > 0)].sort_values('pop', ascending=False)
    chosen = []
    for _, r in cand.iterrows():
        if all(np.hypot(r.cx - c.cx, r.cy - c.cy) > SPACING_M for c in chosen):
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

    dem = fl.pop_in_flood_proxy.to_numpy()
    tot = float(dem.sum())
    rows = []
    print(f'variant={p4_cfg.VARIANT}  单元 {len(fl)}  候选 {len(chosen)}  需救人口 {tot:,.0f}')
    for R in RADII:
        reach = (dist <= R).any(0)
        frac = 100 * float(dem[reach].sum()) / max(tot, 1e-9)
        rows.append({'radius_km': R, 'reachable_pct': round(frac, 2),
                     'unreachable_units': int((~reach).sum())})
        print(f'  R={R:3d} km  可达需求 {frac:5.2f}%  （{int((~reach).sum())} 个单元不可达）')

    summary = {'variant': p4_cfg.VARIANT, 'n_units': int(len(fl)),
               'n_candidates': int(len(chosen)), 'demand_total': tot,
               'edges_cut': int(cut.sum()), 'curve': rows,
               'note': ('ceiling with all candidates open, so it bounds any siting plan at that '
                        'radius; reachability can never exceed it by adding depots'),
               'why_recomputed': ('the 25 km figure previously quoted (86.6%) came from the GF-3 '
                                  'mask; reachability depends on where the demand is, so it must '
                                  'be recomputed for each mask')}
    (OUT / 'radius.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print(f'写入 {OUT}')


if __name__ == '__main__':
    main()

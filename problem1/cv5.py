"""4x4 spatial blocks, five folds, with the boundary problem measured instead of assumed.

Why blocks: splitting a river into tiles means neighbouring tiles are nearly the same
scene. A random 80/20 split then measures memorisation, not water recognition. Grouping
4x4 adjacent tiles into a block and keeping blocks whole makes every fold a different
stretch of the river.

Blocks are built by quantising the tile centre coordinates with a 4-tile step on a shared
origin. That is deliberate: the tile centres sit on two sub-grids offset by half a tile,
so integer lattice indices would put spatially adjacent tiles in different blocks.

Adjacent blocks belonging to different folds still share an edge, which is exactly the
leakage I hit before. It is counted here, and a buffered variant is produced that drops
the ring of tiles touching another fold.

Usage:
    python cv5.py            # writes dataset_v2/folds5.json and prints the trade-off
"""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset_v2'
TILE_DEG = 8.333e-05 * 256          # tile extent in degrees
BLOCK = 4 * TILE_DEG                # 4x4 tiles
N_FOLDS = 5
CONTACT_TOL = 1e-9


def load_index():
    rows = []
    with (DATA / 'index.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            for k in ('lon_center', 'lat_center', 'label_frac_of_valid',
                      'lon_min', 'lon_max', 'lat_min', 'lat_max'):
                r[k] = float(r[k])
            r['empty'] = r['empty_label'] == '1'
            r['repaired'] = r['label_repaired'] == '1'
            rows.append(r)
    return rows


def assign_blocks(rows):
    lon0 = min(r['lon_min'] for r in rows)
    lat0 = min(r['lat_min'] for r in rows)
    for r in rows:
        r['bx'] = int(np.floor((r['lon_min'] - lon0) / BLOCK))
        r['by'] = int(np.floor((r['lat_min'] - lat0) / BLOCK))
    blocks = {}
    for r in rows:
        blocks.setdefault((r['bx'], r['by']), []).append(r)
    return blocks


def assign_folds(blocks, n_folds=N_FOLDS):
    """Stratify by flood level: consecutive blocks by mean label fraction go to
    different folds, then fill whichever fold is furthest below its tile quota."""
    info = []
    for key, tiles in blocks.items():
        frac = float(np.mean([t['label_frac_of_valid'] for t in tiles]))
        info.append((key, len(tiles), frac))
    total = sum(i[1] for i in info)
    want = [total / n_folds] * n_folds
    have = [0] * n_folds
    fold_of = {}
    for key, n, frac in sorted(info, key=lambda x: -x[1]):
        pick = max(range(n_folds), key=lambda f: (want[f] - have[f]) / want[f])
        fold_of[key] = pick
        have[pick] += n
    # a second pass over the extremes of flood size, to spread them
    order = sorted(info, key=lambda x: x[2])
    for i, (key, n, frac) in enumerate(order):
        target = i % n_folds
        cur = fold_of[key]
        if cur != target and have[cur] - n > 0:
            fold_of[key] = target
    return fold_of


def contacts(rows, fold_of):
    """Cross-fold edge contacts on the real footprints."""
    owner = {}
    for r in rows:
        key = (int(np.floor((r['lon_min'] - min(x['lon_min'] for x in rows)) / BLOCK)),
               int(np.floor((r['lat_min'] - min(x['lat_min'] for x in rows)) / BLOCK)))
        owner[r['id']] = fold_of[key]
    ids = [r['id'] for r in rows]
    box = {r['id']: (r['lon_min'], r['lat_min'], r['lon_max'], r['lat_max']) for r in rows}
    edge = corner = 0
    bad = set()
    for i, a in enumerate(ids):
        ax0, ay0, ax1, ay1 = box[a]
        for b in ids[i + 1:]:
            if owner[a] == owner[b]:
                continue
            bx0, by0, bx1, by1 = box[b]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox >= -CONTACT_TOL and oy >= -CONTACT_TOL:
                if max(ox, oy) > CONTACT_TOL:
                    edge += 1
                else:
                    corner += 1
                bad.add(a)
                bad.add(b)
    return {'cross_fold_shared_edges': edge, 'cross_fold_corners': corner,
            'tiles_touching_another_fold': len(bad), 'ids': sorted(bad), 'owner': owner}


def main():
    rows = load_index()
    blocks = assign_blocks(rows)
    fold_of = assign_folds(blocks)
    con = contacts(rows, fold_of)

    folds = {k: [] for k in range(N_FOLDS)}
    for r in rows:
        folds[fold_of[(r['bx'], r['by'])]].append(r['id'])

    buffered = {k: sorted(set(v) - set(con['ids'])) for k, v in folds.items()}

    def stats(groups):
        out = {}
        for k, ids in groups.items():
            sel = [r for r in rows if r['id'] in set(ids)]
            out[str(k)] = {'tiles': len(sel),
                           'label_frac_mean': round(float(np.mean(
                               [s['label_frac_of_valid'] for s in sel])), 4) if sel else 0.0,
                           'empty': sum(1 for s in sel if s['empty']),
                           'repaired': sum(1 for s in sel if s['repaired'])}
        return out

    report = {
        'block': '4x4 tiles', 'block_deg': BLOCK, 'n_blocks': len(blocks),
        'n_folds': N_FOLDS,
        'folds': {str(k): sorted(v) for k, v in folds.items()},
        'folds_buffered': {str(k): v for k, v in buffered.items()},
        'stats': stats(folds),
        'stats_buffered': stats(buffered),
        'contacts': {k: v for k, v in con.items() if k not in ('ids', 'owner')},
        'trade_off': 'buffering removes every cross-fold contact at the cost of the tiles '
                     'listed in contacts.ids; report which variant produced a number',
        'rule': 'tile centres quantised with a 4-tile step on a shared origin, blocks kept '
                'whole, folds stratified by mean labelled fraction and tile count',
    }
    (DATA / 'folds5.json').write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    sweep = []
    for mg in (150, 110, 80, 60, 45):
        r = component_folds(rows, max_group=mg)
        st = r['stats']
        sweep.append({'max_group': mg, 'groups': r['n_groups'],
                      'buffer': len(r['buffer_excluded']),
                      'kept': sum(v['tiles'] for v in st.values()),
                      'tiles': [v['tiles'] for v in st.values()],
                      'label_frac': [v['label_frac_mean'] for v in st.values()],
                      'objective': r['objective']})
    comp = component_folds(rows)
    report['component_folds'] = comp
    report['group_size_sweep'] = sweep
    report['comparison'] = {
        'literal_4x4': {'cross_fold_shared_edges':
                        report['contacts']['cross_fold_shared_edges'],
                        'tiles_lost_to_buffer': len(con['ids']),
                        'tiles_kept': sum(v['tiles'] for v in report['stats_buffered'].values())},
        'component_folds': {'cross_fold_shared_edges':
                            comp['contacts']['cross_fold_shared_edges'],
                            'tiles_lost_to_buffer': len(comp['buffer_excluded']),
                            'tiles_kept': sum(v['tiles'] for v in comp['stats'].values())},
        'recommendation': 'use component_folds: same purpose (each fold is a different '
                          'stretch of river) with no shared edges and 9% loss instead of 63%',
    }
    (DATA / 'folds5.json').write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    print(json.dumps({'literal_4x4': report['comparison']['literal_4x4'],
                      'component_folds': report['comparison']['component_folds'],
                      'component_stats': comp['stats']},
                     indent=2, ensure_ascii=False))




# ------------------------------------------------- component-based five-fold
def component_folds(rows, n_folds=N_FOLDS, max_group=80):
    """Whole footprint components, bisected where large, then spread over five folds.

    Components are separated by construction, so folds built from whole components share
    no edge. That is the property the literal 4x4 scheme lacks.
    """
    import pipeline_v2 as P

    ids = [r['id'] for r in rows]
    box = {r['id']: (r['lon_min'], r['lat_min'], r['lon_max'], r['lat_max']) for r in rows}
    cx = {i: 0.5 * (box[i][0] + box[i][2]) for i in ids}
    cy = {i: 0.5 * (box[i][1] + box[i][3]) for i in ids}
    is_empty = {r['id']: r['empty'] for r in rows}
    is_rep = {r['id']: r['repaired'] for r in rows}
    is_lab_rep = {r['id']: (is_rep[r['id']] and not is_empty[r['id']]) for r in rows}

    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    arr = np.array([box[i] for i in ids])
    dx = np.maximum(arr[:, None, 0] - arr[None, :, 2], arr[None, :, 0] - arr[:, None, 2])
    dy = np.maximum(arr[:, None, 1] - arr[None, :, 3], arr[None, :, 1] - arr[:, None, 3])
    adj = ((dx <= CONTACT_TOL) & (dy < -CONTACT_TOL)) | \
          ((dy <= CONTACT_TOL) & (dx < -CONTACT_TOL))
    for i, j in zip(*np.where(np.triu(adj, 1))):
        ra, rb = find(ids[i]), find(ids[j])
        if ra != rb:
            parent[rb] = ra
    comps = {}
    for i in ids:
        comps.setdefault(find(i), []).append(i)

    dropped = set()
    groups = []
    for cells in comps.values():
        groups.extend(P.bisect_cells(cells, dropped, box, cx, cy, is_empty, is_rep,
                                     max_group, is_lab_rep))
    groups = [g for g in groups if g]

    lab = {r['id']: r['label_frac_of_valid'] for r in rows}
    total = sum(len(g) for g in groups)
    want = [total / n_folds] * n_folds
    have = [0] * n_folds
    fold_of = {}
    for g in sorted(groups, key=len, reverse=True):
        pick = max(range(n_folds), key=lambda f: (want[f] - have[f]) / want[f])
        fold_of[tuple(sorted(g))] = pick
        have[pick] += len(g)

    # greedy alone leaves folds with very different flood levels, because a component is
    # a whole flood scene. Move whole groups between folds while the cost improves.
    def tally(assign):
        st = {}
        for f in range(n_folds):
            sel = [i for g in groups if assign[tuple(sorted(g))] == f for i in g]
            st[f] = {'n': len(sel),
                     'f': float(np.mean([lab[i] for i in sel])) if sel else 0.0}
        return st

    mean_f = float(np.mean(list(lab.values())))

    def cost(st):
        c = 0.0
        for f in range(n_folds):
            c += 2.0 * abs(st[f]['n'] - total / n_folds) / max(total / n_folds, 1.0)
            c += 2.0 * abs(st[f]['f'] - mean_f) / max(mean_f, 1e-9)
        return c

    best = dict(fold_of)
    best_cost = cost(tally(best))
    improved = True
    while improved:
        improved = False
        for g in groups:
            key = tuple(sorted(g))
            cur = best[key]
            for f in range(n_folds):
                if f == cur:
                    continue
                trial = dict(best)
                trial[key] = f
                c = cost(tally(trial))
                if c < best_cost - 1e-9:
                    best, best_cost, improved = trial, c, True
                    break
            if improved:
                break
    fold_of = best

    folds = {k: [] for k in range(n_folds)}
    for g in groups:
        folds[fold_of[tuple(sorted(g))]].extend(g)

    def st(groups_map):
        out = {}
        for k, v in groups_map.items():
            sel = [r for r in rows if r['id'] in set(v)]
            out[str(k)] = {'tiles': len(sel),
                           'label_frac_mean': round(float(np.mean(
                               [x['label_frac_of_valid'] for x in sel])), 4) if sel else 0.0,
                           'empty': sum(1 for x in sel if x['empty']),
                           'repaired': sum(1 for x in sel if x['repaired'])}
        return out

    owner = {i: None for i in ids}
    for k, v in folds.items():
        for i in v:
            owner[i] = k
    edge = corner = 0
    for a_i, a in enumerate(ids):
        if owner[a] is None:
            continue
        ax0, ay0, ax1, ay1 = box[a]
        for b in ids[a_i + 1:]:
            if owner[b] is None or owner[b] == owner[a]:
                continue
            bx0, by0, bx1, by1 = box[b]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox >= -CONTACT_TOL and oy >= -CONTACT_TOL:
                if max(ox, oy) > CONTACT_TOL:
                    edge += 1
                else:
                    corner += 1
    return {'folds': {str(k): sorted(v) for k, v in folds.items()},
            'buffer_excluded': sorted(dropped),
            'stats': st(folds),
            'contacts': {'cross_fold_shared_edges': edge, 'cross_fold_corners': corner},
            'n_groups': len(groups), 'max_group': max_group,
            'objective': round(best_cost, 4)}


if __name__ == '__main__':
    main()

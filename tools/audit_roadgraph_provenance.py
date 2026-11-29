"""Audit the provenance and geometry of the road network used for Q5 routing.

The network reaches this repository as an opaque pickle inside the upstream data delivery.
This script records what can actually be established about it -- source, licence, git blob,
field semantics, connectivity -- and lists what cannot, so the paper does not imply more
than is known.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import importlib.util

ROOT = Path(__file__).resolve().parents[1]
GRAPH = 'results/hengzhou-q234-v2/roadgraph/roadgraph_numeric.npz'
INSPECTION = 'results/hengzhou-q234-v2/roadgraph/inspection.json'
UPSTREAM_COMMIT = '316f5c36bf80300108fcefc9bcec7ad6bd6691ad'
DELIVERED_BLOB = '56e33fdb98c1'      # data/hengzhou/roadgraph.pkl, 5,792,383 bytes
ATTRIBUTION = '© OpenStreetMap contributors, ODbL 1.0'
LICENCE_URL = 'https://opendatacommons.org/licenses/odbl/1-0/'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def audit(graph_path, inspection_path):
    z = np.load(graph_path, allow_pickle=True)
    xy, uv, fields = z['nodes_xy'], z['edges_uv'], z['edge_fields_2_3']
    length, minutes = fields[:, 0], fields[:, 1]
    flag = z['edge_field5']
    euclid = np.hypot(*(xy[uv[:, 0]] - xy[uv[:, 1]]).T)

    degree = np.bincount(uv.ravel(), minlength=len(xy))
    adj = coo_matrix((np.ones(len(uv)), (uv[:, 0], uv[:, 1])), shape=(len(xy), len(xy)))
    n_comp, labels = connected_components(adj, directed=False)
    sizes = np.bincount(labels)

    implied_kmh = (euclid / 1000) / (minutes / 60)
    receipt = {
        'status': 'complete',
        'source': {
            'dataset': 'OpenStreetMap road network, delivered as a pickle in the upstream data pack',
            'upstream_commit': UPSTREAM_COMMIT,
            'upstream_path': 'data/hengzhou/roadgraph.pkl',
            'upstream_blob_sha1_prefix': DELIVERED_BLOB,
            'upstream_bytes': 5792383,
            'stated_in': 'data/hengzhou/README.md ("OSM 路网 + 各路段用于取值的栅格采样点")',
            'attribution': ATTRIBUTION,
            'licence': 'ODbL 1.0',
            'licence_url': LICENCE_URL,
            'extraction_date': None,
            'highway_classes_retained': None,
            'note': 'The delivery states OSM but not the extraction date or the tag filter, so the '
                    'vintage of the network cannot be reproduced from this repository alone.',
        },
        'numeric_extract': {
            'path': GRAPH, 'sha256': sha(ROOT / GRAPH),
            'inspection_path': INSPECTION, 'inspection_sha256': sha(ROOT / INSPECTION),
            'nodes': int(len(xy)), 'edges': int(len(uv)),
            'samples': int(len(z['sample_rows'])),
        },
        'field_evidence': {
            'field2_vs_planar_length_m': {
                'max_abs_difference': float(np.abs(length - euclid).max()),
                'median_ratio': float(np.median(length / euclid)),
                'reading': 'field 2 is edge length in metres',
            },
            'field3_implied_speed_kmh': {
                'p05': float(np.percentile(implied_kmh, 5)),
                'median': float(np.median(implied_kmh)),
                'p95': float(np.percentile(implied_kmh, 95)),
                'reading': 'consistent with travel time in minutes at urban and rural speeds; '
                           'unit is inferred, not documented upstream',
            },
            'field5': {
                'true_edges': int(flag.sum()), 'fraction': float(flag.mean()),
                'median_length_true_m': float(np.median(euclid[flag])) if flag.any() else None,
                'median_length_false_m': float(np.median(euclid[~flag])),
                'reading': 'boolean with no documented meaning; not used in any computation',
            },
        },
        'geometry': {
            'total_length_km': float(euclid.sum() / 1000),
            'extent_x': [float(xy[:, 0].min()), float(xy[:, 0].max())],
            'extent_y': [float(xy[:, 1].min()), float(xy[:, 1].max())],
            'degree_median': float(np.median(degree)),
            'degree_max': int(degree.max()),
            'isolated_nodes': int((degree == 0).sum()),
            'duplicate_undirected_edges': int(len(uv) - len({tuple(sorted(e)) for e in uv.tolist()})),
            'components': int(n_comp),
            'largest_component_nodes': int(sizes.max()),
            'nodes_outside_largest': int(len(xy) - sizes.max()),
            'directedness_used': 'undirected',
            'directedness_note': 'one-way restrictions are not present in the delivered fields, so '
                                 'routing treats every edge as two-way; this can understate travel time '
                                 'on one-way streets and must be declared.',
        },
        'consumption': {
            'used_by': 'tools/q45_assessment.py (Q5 travel times, closure scenario)',
            'closure_rule': 'an edge is treated as impassable if any sampled pixel falls in candidate class 1 or 2',
        },
    }
    return receipt


def access_split():
    """Separate cells unreachable because the graph is fragmented from those lost to closures."""
    spec = importlib.util.spec_from_file_location('q45', ROOT / 'tools/q45_assessment.py')
    q45 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q45)
    run = ROOT / 'results/hengzhou-q234-v2'
    bound = q45.bind_scenarios(run)
    regions, population, _, scenarios = q45.load_inputs(run)
    packs = q45.build_q4(regions, population, scenarios, bound)
    open_ = q45.build_q5(packs, 'O13', closure=False, bound=bound, run=run)
    shut = q45.build_q5(packs, 'O13', closure=True, bound=bound, run=run)
    return {
        'scenario': 'O13',
        'demand_cells': int(len(shut['cells'])),
        'baseline_unreachable_cells': int(len(shut['cells']) - open_['reachable']),
        'baseline_unreachable_people': float(open_['unreachable_demand']),
        'closed_edges': int(shut['closed_edges']),
        'closure_unreachable_cells': int(len(shut['cells']) - shut['reachable']),
        'closure_unreachable_people': float(shut['unreachable_demand']),
        'incremental_cells_from_closure': int(open_['reachable'] - shut['reachable']),
        'incremental_people_from_closure': float(shut['unreachable_demand'] - open_['unreachable_demand']),
        'reading': 'the baseline term is the delivered network being fragmented (7 components); '
                   'only the incremental term is caused by the declared closure scenario.',
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', default='results/roadgraph-provenance-v1/provenance.json')
    args = ap.parse_args()
    out = ROOT / args.output
    if out.exists():
        raise ValueError('refuse to overwrite')
    receipt = audit(GRAPH, INSPECTION)
    receipt['access_split'] = access_split()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('source', 'numeric_extract', 'geometry')},
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

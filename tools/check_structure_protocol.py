"""Independent fail-closed checks for the exploratory structure experiment."""
from pathlib import Path
import argparse
import hashlib
import json
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = {'fit', 'internal_calibration', 'seen_outer_benchmark'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def validate_partition(source, split):
    original = {int(r['id']): r for r in source['tiles']}
    rows = split['tiles']
    ids = [int(r['id']) for r in rows]
    require(len(ids) == len(set(ids)), 'partition overlap / duplicate tile')
    require(set(ids) == set(original), 'partition population changed')
    gap = float(split['buffer_degrees'])
    require(gap >= .011, 'spatial buffer reduced')
    for r in rows:
        old = original[int(r['id'])]
        require(r['original_split'] == old['split'], 'original split changed')
        for key in ('region', 'bounds', 'center', 'block'):
            require(r[key] == old[key], 'source geometry changed: ' + key)
        if old['split'] == 'train':
            cut = split['cuts_latitude'][r['region']]
            expected = ('fit' if r['bounds'][3] < cut-gap else
                        'internal_calibration' if r['bounds'][1] > cut+gap else 'internal_buffer')
        elif old['split'] == 'val':
            expected = 'seen_outer_benchmark'
        else:
            expected = 'excluded_original_' + old['split']
        require(r['role'] == expected, 'invalid partition / cut buffer / original-test inclusion')
    counts = Counter(r['role'] for r in rows)
    require(all(counts[x] > 0 for x in ACTIVE), 'empty active partition')
    return dict(counts)

def validate_samples(split, meta, targets, indices, x_shape):
    fit = {r['id']: r for r in split['tiles'] if r['role'] == 'fit'}
    patches = meta['patches']
    core, halo, patch = meta['core'], meta['halo'], meta['patch']
    points, per_tile = meta['points_per_patch'], meta['patches_per_fit_tile']
    require((core, halo, patch, points, per_tile) == (64, 32, 128, 256, 2), 'sample protocol changed')
    n = len(fit)*per_tile
    require(len(patches) == n and tuple(x_shape) == (n, 5, patch, patch), 'training input shape')
    require(targets.shape == indices.shape == (n, points), 'missing supervised points')
    require(np.isin(targets, [0, 1]).all(), 'nonbinary target')
    require(np.issubdtype(indices.dtype, np.integer), 'indices must be integers')
    counts = Counter()
    seen = set()
    for i, p in enumerate(patches):
        require(p['id'] in fit, 'non-fit tile supervised')
        require(p['region'] == fit[p['id']]['region'], 'patch region changed')
        ids = np.asarray(p['indices'])
        require(ids.shape == (points,) and np.array_equal(ids, indices[i]), 'sample indices changed')
        require(((ids >= 0) & (ids < core*core)).all(), 'indices outside core')
        rr, cc = p['core_row'], p['core_col']
        require(rr in range(0, 256, core) and cc in range(0, 256, core), 'invalid core grid')
        for v in ids:
            coordinate = (p['id'], rr+int(v)//core, cc+int(v)%core)
            require(coordinate not in seen, 'duplicate supervised coordinate')
            seen.add(coordinate)
        counts[p['id']] += 1
    require(set(counts) == set(fit) and all(v == per_tile for v in counts.values()), 'unequal tile sampling')
    require(meta['total_supervised_points'] == n*points, 'supervision budget changed')
    return n*points

def validate_eval(entry, arrays):
    x, y, valid, area = [arrays[k] for k in ('x', 'y', 'valid', 'area')]
    require(x.shape == (5, 256, 256) and y.shape == valid.shape == area.shape == (256, 256), 'evaluation geometry changed')
    require(valid.dtype == np.bool_, 'evaluation mask type changed')
    require(np.isfinite(x).all() and np.isfinite(area).all() and (area > 0).all(), 'invalid evaluation input / area')
    require(np.isin(y[valid], [0, 1]).all(), 'evaluation labels not binary')
    require(int(valid.sum()) == entry['valid_pixels'], 'evaluation domain changed')
    require(int((valid & (y == 1)).sum()) == entry['positive_pixels'], 'evaluation labels changed')
    require(np.isclose(area[valid].sum()/1e6, entry['evaluated_km2'], rtol=1e-10, atol=1e-10), 'evaluation area changed')

def validate_hashes(expected, actual, description):
    require(bool(expected), description + ' hash population empty')
    require(expected == actual, description + ' hash changed / missing / unexpected file')

def check(root=ROOT, protocol_path=None):
    root = Path(root)
    source_path = root/'problem/data/attachment1/split.json'
    split_path = root/'structure_split.json'
    cache = root/'results/attachment1-structure/data-cache'
    source = json.loads(source_path.read_text())
    split = json.loads(split_path.read_text())
    meta_path = cache/'train_meta.json'
    meta = json.loads(meta_path.read_text())
    counts = validate_partition(source, split)
    require(split['source_split_sha256'] == meta['source_split_sha256'] == sha(source_path), 'source split hash changed')
    require(meta['structure_split_sha256'] == sha(split_path), 'structure split hash changed')
    require(meta['preparation_script_sha256'] == sha(root/'tools/prepare_structure_experiment.py'), 'preparation script changed')
    original = {r['id']: r for r in source['tiles']}
    expected_sources = {f['path']: f['sha256'] for r in split['tiles'] if r['role'] in ACTIVE for f in original[r['id']]['files'].values()}
    validate_hashes(expected_sources, meta['source_files'], 'source manifest')
    validate_hashes(expected_sources, {p: sha(root/p) for p in expected_sources}, 'original source')
    actual_paths = {str(p.relative_to(cache)) for p in cache.rglob('*') if p.is_file() and p != meta_path}
    require(actual_paths == set(meta['cache_hashes']), 'cache population changed')
    validate_hashes(meta['cache_hashes'], {p: sha(cache/p) for p in actual_paths}, 'cache')
    targets = np.load(cache/'train_targets.npy', mmap_mode='r')
    indices = np.load(cache/'train_indices.npy', mmap_mode='r')
    x = np.load(cache/'train_x.npy', mmap_mode='r')
    points = validate_samples(split, meta, targets, indices, x.shape)
    require(x.dtype == targets.dtype == np.float32 and indices.dtype == np.int64, 'training dtype changed')
    for start in range(0, len(x), 16):
        require(np.isfinite(x[start:start+16]).all(), 'nonfinite training inputs')
    eval_rows = {r['id']: r for r in split['tiles'] if r['role'] in ACTIVE-{'fit'}}
    entries = meta['evaluation_tiles']
    require(len(entries) == len(eval_rows) and {e['id'] for e in entries} == set(eval_rows), 'evaluation population changed')
    for e in entries:
        require(e['role'] == eval_rows[e['id']]['role'] and e['region'] == eval_rows[e['id']]['region'], 'evaluation role changed')
        with np.load(cache/'tiles'/f'{e["id"]}.npz') as arrays:
            validate_eval(e, arrays)
    protocol_path = Path(protocol_path) if protocol_path else root/'structure_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    require(bool(protocol), 'empty protocol')
    require(protocol['split_sha256'] == sha(split_path), 'protocol split hash changed')
    require(protocol['cache_manifest_sha256'] == sha(meta_path), 'protocol cache manifest hash changed')
    require(protocol['evaluation']['expected_role_counts'] == counts, 'protocol population counts changed')
    require(protocol['input']['supervised_points'] == points, 'protocol supervision budget changed')
    require(protocol['evaluation']['no_original_test'] is True, 'original-test exclusion disabled')
    require(np.allclose(protocol['thresholds'], np.arange(1, 20)/20, rtol=0, atol=1e-12), 'threshold grid changed')
    for p, expected in protocol.get('frozen_hashes', {}).items():
        require(sha(root/p) == expected, 'frozen protocol input changed: '+p)
    return dict(status='passed', counts=counts, supervised_points=points, source_files=len(expected_sources),
                source_split_sha256=sha(source_path), structure_split_sha256=sha(split_path),
                train_meta_sha256=sha(meta_path), protocol_sha256=sha(protocol_path))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args()
    try:
        result = check(args.root, args.protocol)
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': str(exc)}))
        return 1
    print(json.dumps(result, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())

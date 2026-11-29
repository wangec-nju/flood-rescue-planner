"""Independent fail-closed search protocol/cache checks and selection boundary guards.

--schema-only never reads raster data. Full checks read only source train/val
files after checking the complete source allow-list. Selection guards must be
called by the scorer before obtaining labels; they are not a process sandbox.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PROTOCOL_SHA256 = '421ebac55e5a1c84a27e82cb0aac19a861b1ae45d5ad5ab38f54d1b840b550b9'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked_path(root, relative):
    root = Path(root).resolve()
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'unsafe manifest path')
    target = (root / value).resolve()
    require(target.is_relative_to(root), 'manifest path escapes root')
    return target


def validate_digest(actual, expected, name='protocol'):
    require(actual == expected, name + ' hash changed')


def validate_protocol(p):
    require(p['schema'] == 1, 'unsupported protocol schema')
    d = p['data']
    expected = dict(fit_source_role='train', development_source_role='val',
                    forbidden_raster_roles=['test', 'buffer'], fit_tiles=571,
                    development_tiles=146, patch=128, core=64, halo=32,
                    patches_per_tile=2, supervision_per_patch=256,
                    supervised_pixels=292352, development_samples_per_tile=2048,
                    context_windows=[3, 7, 15, 31])
    for key, value in expected.items():
        require(d[key] == value, 'data contract changed: ' + key)
    require(d['feature_columns'] == {k: list(range(n)) for k, n in
            [('raw', 5), ('local', 25), ('multiscale', 45)]}, 'feature column contract changed')
    require(p['folds']['count'] == 3 and p['folds']['never_use_labels_to_assign'] is True,
            'fold contract changed')
    require(p['neural']['validation_access_during_training'] is False,
            'training allowed development label access')
    require(p['thresholds']['grid'] == [.005] + [i/100 for i in range(1, 100)] + [.995],
            'threshold grid changed')
    require(p['thresholds']['policies'] == ['global', 'regional'], 'threshold policies changed')
    trees = p['tree']['configurations']
    expected_trees = [dict(id=f'tree-l{l}-{f}-{g}-n{w}', leaves=l, features=f,
                          domain=g, negative_weight=w, checkpoints=[100, 400, 1600])
                      for l, f, g, w in itertools.product([15, 63, 255],
                      ['raw', 'local', 'multiscale'], ['pooled', 'experts'], [1, 2])]
    require(trees == expected_trees, 'candidate library tree mutation / omission / duplicate')
    recipes = [dict(id='cosine', loss='bce', peak_lr=.001, schedule='warmup_cosine', negative_weight=1),
               dict(id='fast', loss='bce', peak_lr=.003, schedule='warmup_cosine', negative_weight=1),
               dict(id='focal', loss='focal', peak_lr=.001, schedule='warmup_cosine', negative_weight=1, gamma=2),
               dict(id='negative', loss='weighted_bce', peak_lr=.001, schedule='warmup_cosine', negative_weight=2),
               dict(id='constant', loss='bce', peak_lr=.001, schedule='constant', negative_weight=1)]
    expected_nn = [dict(id=f'nn-{a}-{r["id"]}', architecture=a, recipe=r,
                       seeds=[20261129, 20261130, 20261131], checkpoints=[8, 32, 64])
                   for a, r in itertools.product(['pixel_mlp_wide', 'local_cnn', 'unet_early'], recipes)]
    require(p['neural']['configurations'] == expected_nn, 'candidate library neural mutation')
    objective = p['objective']
    require((objective['baseline_model'], objective['baseline_checkpoint'], objective['baseline_policy']) ==
            ('tree-l15-raw-pooled-n1', 100, 'global'), 'baseline changed')
    require(objective['guard'] == 'all area-F1 >= baseline all area-F1 on the exact same inner crossed predictions',
            'selection guard changed')
    require(p['extensions']['tree']['checkpoints'] == [1600, 3200] and
            p['extensions']['tree']['leaves'] == 511 and p['extensions']['neural']['checkpoint'] == 128,
            'extension budgets changed')
    return dict(tree_configurations=36, tree_checkpoints=108, neural_configurations=15,
                neural_seed_fits=45, neural_ensemble_checkpoints=45)


def geometry_folds(source):
    """No labels or label counts are accepted by this assignment function."""
    result = {}
    by_region = defaultdict(lambda: defaultdict(list))
    for row in source['tiles']:
        if row['split'] == 'val':
            by_region[row['region']][row['block']].append(row)
    for region, blocks in by_region.items():
        require(region in ('east', 'west') and len(blocks) >= 3, 'insufficient region blocks')
        ordered = sorted(blocks, key=lambda block: (
            float(np.mean([r['center'][1] for r in blocks[block]])),
            float(np.mean([r['center'][0] for r in blocks[block]])), block))
        for fold, names in enumerate(np.array_split(np.asarray(ordered), 3)):
            for block in names:
                for row in blocks[str(block)]:
                    result[row['id']] = fold
    return result


def validate_development(source, entries):
    rows = {r['id']: r for r in source['tiles'] if r['split'] == 'val'}
    ids = [r['id'] for r in entries]
    require(len(ids) == len(set(ids)), 'development duplicate / crossfold overlap')
    require(set(ids) == set(rows), 'development includes non-val / original-test / old calibration')
    expected = geometry_folds(source)
    for row in entries:
        old = rows[row['id']]
        require(row['region'] == old['region'] and row['block'] == old['block'], 'development geometry changed')
        require(type(row['fold']) is int and row['fold'] == expected[row['id']], 'fold assignment / block overlap changed')
    return expected


def validate_label_access(entries, outer_fold, requested_ids, calibration_fold=None):
    """For outer k, allow only its inner A+B, or the named A/B calibration fold.

    A caller must use the returned ids to obtain labels, not merely record them.
    For the explicitly final all-development branch use outer_fold='final'.
    """
    require(outer_fold in (0, 1, 2, 'final'), 'unknown selection branch')
    rows = {r['id']: r for r in entries}
    requested = list(requested_ids)
    require(requested and len(requested) == len(set(requested)), 'empty / duplicate calibration ids')
    require(set(requested) <= set(rows), 'non-development labels / old calibration accessed')
    if calibration_fold is not None:
        require(calibration_fold in (0, 1, 2) and calibration_fold != outer_fold,
                'outer labels used as calibration fold')
    allowed = {r['id'] for r in entries if
               (outer_fold == 'final' or r['fold'] != outer_fold) and
               (calibration_fold is None or r['fold'] == calibration_fold)}
    require(set(requested) == allowed, 'outer labels / whole-development prior / wrong inner fold accessed')
    return tuple(requested)


def validate_branch_admission(branch, candidate_id, admitted_by_branch, base_candidate_ids=()):
    require(branch in (0, 1, 2, 'final'), 'unknown selection branch')
    if candidate_id in set(base_candidate_ids):
        return True
    admitted = admitted_by_branch.get(str(branch), admitted_by_branch.get(branch, []))
    require(candidate_id in admitted, 'cross-branch extension admission / unadmitted candidate')
    return True


def validate_source_manifest(source, actual):
    expected = {f['path']: f['sha256'] for r in source['tiles'] if r['split'] in ('train', 'val')
                for f in r['files'].values()}
    require(actual == expected, 'source manifest includes forbidden original-test/buffer or missing source')
    return expected


def validate_train_samples(source, patches, indices, targets, x, features, regions):
    fit = {r['id']: r for r in source['tiles'] if r['split'] == 'train'}
    n = len(fit) * 2
    require(len(patches) == n and x.shape == (n, 5, 128, 128), 'training patch population / shape')
    require(indices.shape == targets.shape == (n, 256), 'supervision shape / budget')
    require(indices.dtype == np.int64 and targets.dtype == x.dtype == np.float32, 'training dtypes')
    require(features.shape == (n*256, 45) and features.dtype == np.float32, 'training features shape/dtype')
    require(regions.shape == (n*256,) and regions.dtype == np.int8, 'training regions shape/dtype')
    require(np.isin(targets, [0, 1]).all(), 'nonbinary training labels')
    counts, cores = Counter(), defaultdict(set)
    for i, row in enumerate(patches):
        ident = row['id']
        require(ident in fit, 'original-test / non-train supervision')
        require(row['region'] == fit[ident]['region'], 'training region mismatch')
        rr, cc = row['core_row'], row['core_col']
        require(rr in (0, 64, 128, 192) and cc in (0, 64, 128, 192), 'invalid training core')
        require((rr, cc) not in cores[ident], 'duplicate supervised core')
        cores[ident].add((rr, cc))
        ids = indices[i]
        require(np.array_equal(ids, row['indices']), 'training indices manifest mismatch')
        require(len(np.unique(ids)) == 256, 'duplicate supervised point')
        require(((ids >= 0) & (ids < 4096)).all(), 'supervised point outside core')
        raw = x[i, :, 32 + ids//64, 32 + ids%64]
        require(np.isfinite(x[i]).all(), 'nonfinite training patch')
        require(np.array_equal(features[i*256:(i+1)*256, :5], raw), 'tree/neural supervised inputs differ')
        require((regions[i*256:(i+1)*256] == (0 if row['region'] == 'east' else 1)).all(),
                'tree/neural training regions differ')
        counts[ident] += 1
    require(set(counts) == set(fit) and set(counts.values()) == {2}, 'unequal training tile sampling')
    require(np.isfinite(features).all(), 'nonfinite training context features')
    return n*256


def validate_sample_weights(indices, weights, area, valid, expected_count=2048):
    require(indices.shape == weights.shape == (expected_count,), 'development sample shape')
    require(indices.dtype == np.int64 and weights.dtype == np.float64, 'development sampling dtype')
    require(len(np.unique(indices)) == expected_count, 'duplicate development sample')
    require(((indices >= 0) & (indices < valid.size)).all(), 'development index outside tile')
    require(valid.ravel()[indices].all(), 'development sample outside valid domain')
    expected = area.ravel()[indices] * np.count_nonzero(valid)/expected_count
    require(np.isfinite(weights).all() and (weights > 0).all() and
            np.allclose(weights, expected, rtol=1e-12, atol=1e-10), 'sample area weight incorrect')


def validate_geodesic_area(entry, area):
    from pyproj import CRS, Geod
    a, b, c, d, e, f = entry['transform'][:6]
    require(b == d == 0 and CRS.from_user_input(entry['crs']).to_epsg() == 4326,
            'independent area check needs axis-aligned WGS84')
    geod = Geod(ellps='WGS84')
    expected = np.asarray([abs(geod.polygon_area_perimeter(
        [c, c+a, c+a, c], [f+r*e, f+r*e, f+(r+1)*e, f+(r+1)*e])[0])
        for r in range(area.shape[0])])[:, None]
    require(np.allclose(area, expected, rtol=2e-7, atol=1e-5), 'geodesic pixel area incorrect')


def check(root=ROOT, schema_only=False):
    root = Path(root)
    protocol_path = root/'search_protocol.json'
    validate_digest(sha(protocol_path), FROZEN_PROTOCOL_SHA256)
    p = json.loads(protocol_path.read_text())
    counts = validate_protocol(p)
    source_path = checked_path(root, p['source_split'])
    validate_digest(sha(source_path), p['source_split_sha256'], 'source split')
    source = json.loads(source_path.read_text())
    role_counts = Counter(r['split'] for r in source['tiles'])
    require(role_counts['train'] == 571 and role_counts['val'] == 146, 'source role population changed')
    folds = geometry_folds(source)
    result = dict(status='passed', scope='schema-only' if schema_only else 'protocol-and-cache',
                  protocol_sha256=FROZEN_PROTOCOL_SHA256, **counts)
    if schema_only:
        result['limitations'] = ['Cache not checked; selection runtime guards not exercised by this command.']
        return result
    cache = checked_path(root, p['cache_dir'])
    manifest_path = cache/'manifest.json'
    m = json.loads(manifest_path.read_text())
    validate_digest(m['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'cache protocol')
    validate_digest(m['source_split_sha256'], p['source_split_sha256'], 'cache source split')
    # Establish role allow-list before any image file is opened, even for hashing.
    sources = validate_source_manifest(source, m['source_files'])
    for relative, digest in sources.items():
        validate_digest(sha(checked_path(root, relative)), digest, 'source ' + relative)
    required_files = {name+'.npy' for name in ('train_x', 'train_targets', 'train_indices',
        'tree_train_features', 'train_regions', 'dev_features', 'dev_targets', 'dev_weights', 'dev_indices')}
    required_files |= {f'devtiles/{ident}.npz' for ident in folds}
    require(set(m['files']) == required_files, 'cache manifest population / unexpected file')
    actual_files = {str(f.relative_to(cache)) for f in cache.rglob('*') if f.is_file() and f != manifest_path}
    require(actual_files == required_files, 'cache file population changed')
    for relative, digest in m['files'].items():
        validate_digest(sha(checked_path(cache, relative)), digest, 'cache ' + relative)
    load = lambda name: np.load(cache/(name+'.npy'), mmap_mode='r', allow_pickle=False)
    points = validate_train_samples(source, m['train_patches'], load('train_indices'), load('train_targets'),
                                    load('train_x'), load('tree_train_features'), load('train_regions'))
    validate_development(source, m['dev_tiles'])
    features, targets, weights, indices = [load(n) for n in ('dev_features', 'dev_targets', 'dev_weights', 'dev_indices')]
    require(features.shape == (146, 2048, 45) and features.dtype == np.float32 and np.isfinite(features).all(),
            'development features shape/dtype/finite')
    require(targets.shape == (146, 2048) and targets.dtype == np.uint8 and np.isin(targets, [0, 1]).all(),
            'development targets shape/dtype')
    require(weights.shape == indices.shape == targets.shape, 'development sample population')
    for i, entry in enumerate(m['dev_tiles']):
        with np.load(cache/'devtiles'/f'{entry["id"]}.npz', allow_pickle=False) as arrays:
            x, y, valid, mask, area = [arrays[k] for k in ('x', 'y', 'valid', 'input_mask', 'area')]
            require(x.shape == (5, 256, 256) and y.shape == valid.shape == mask.shape == area.shape == (256, 256),
                    'development full tile shape')
            require(valid.dtype == mask.dtype == np.bool_, 'development mask dtype')
            require((~valid | mask).all() and np.isin(y[valid], [0, 1]).all(), 'invalid development domain')
            require(np.isfinite(x[:, mask]).all() and np.isfinite(area).all() and (area > 0).all(), 'invalid cached tile')
            require(int(valid.sum()) == entry['valid_pixels'] and int((valid & (y == 1)).sum()) == entry['positive_pixels'],
                    'development mask/label counts changed')
            validate_geodesic_area(entry, area)
            validate_sample_weights(indices[i], weights[i], area, valid)
            require(np.array_equal(targets[i], y.ravel()[indices[i]]), 'sample/full labels differ')
            require(np.array_equal(features[i, :, :5], x.reshape(5, -1)[:, indices[i]].T),
                    'sample/full raw inputs differ')
    result.update(supervised_pixels=points, development_tiles=146, development_blocks=len({r['block'] for r in m['dev_tiles']}),
                  cache_manifest_sha256=sha(manifest_path), limitations=[
                      'Checks manifest provenance and raw-feature agreement; context-feature formula requires separate verifier.',
                      'Selection label-access and admission helpers must be integrated by the scorer; no OS sandbox claim.'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--schema-only', action='store_true')
    args = parser.parse_args()
    try:
        result = check(args.root, args.schema_only)
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

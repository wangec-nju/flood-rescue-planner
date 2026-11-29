"""Independent source, nesting, coordinate and feature checks for supervision cache.

Never trains or opens development/test/buffer rasters. Reconstructs point ordering
independently, compares every original-512 feature/label to the parent, re-aligns
all original train inputs, and spot-checks context by direct neighborhoods.
"""
from pathlib import Path
import argparse
import hashlib
import json
from collections import defaultdict
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, checked_path, validate_digest

FOLLOWUP_SHA256 = 'b60aa21a0336241e2235385bfca682257f8af8f52ad7c112fdd4ad90e26bb2ac'
PARENT_SHA256 = 'ebf928991101245fce992b7d619476bc43385a07d6dc8bbe482d1801d8f4ef9c'
BUDGETS = (2048, 8192, 32768)


def independent_order(valid, original, tile_id):
    original = np.asarray(original, dtype=np.int64)
    require(original.shape == (512,) and len(set(original.tolist())) == 512, 'parent prefix duplicates / missing')
    require(((original >= 0) & (original < valid.size)).all() and valid.reshape(-1)[original].all(), 'parent prefix invalid')
    available = valid.reshape(-1).copy()
    available[original] = False
    remaining = np.nonzero(available)[0]
    seed = int(hashlib.sha256(f'20261128:supervision:{tile_id}'.encode()).hexdigest()[:16], 16)
    # Shuffle an explicit list in-place, independently of preparer's permutation call.
    np.random.default_rng(seed).shuffle(remaining)
    return np.concatenate([original, remaining])[:min(32768, np.count_nonzero(valid))]


def validate_points(indices, valid, original, tile_id, budgets):
    expected = independent_order(valid, original, tile_id)
    require(indices.dtype == np.int64 and indices.shape == expected.shape, 'supervision index shape/dtype')
    require(len(np.unique(indices)) == len(indices), 'duplicate supervision coordinates')
    require(((indices >= 0) & (indices < valid.size)).all() and valid.ravel()[indices].all(), 'supervision point outside valid domain')
    require(np.array_equal(indices, expected), 'nested sampling prefix / permutation changed')
    require(budgets == {str(b): min(b, int(valid.sum())) for b in BUDGETS}, 'budget counts changed')
    for lower, upper in zip(BUDGETS, BUDGETS[1:]):
        n, k = budgets[str(lower)], budgets[str(upper)]
        require(n <= k and np.array_equal(indices[:n], indices[:k][:n]), 'supervision ladder not nested')


def check_population(source, manifest):
    fit = sorted([r for r in source['tiles'] if r['split'] == 'train'], key=lambda r: r['id'])
    require(manifest['training_ids'] == [r['id'] for r in fit] and
            [t['id'] for t in manifest['tiles']] == manifest['training_ids'], 'nontraining/duplicate/missing cache tile')
    require(all(t['original_split'] == 'train' for t in manifest['tiles']), 'original test/dev/buffer included')
    expected = {f['path']: f['sha256'] for r in fit for f in r['files'].values()}
    require(manifest['source_files'] == expected, 'source allow-list includes original-test/dev/buffer or changed file')
    return fit


def coordinate_tests():
    # Instrument functions are the objects under test, never used to generate
    # verifier reference coordinates or feature statistics.
    from prepare_supervision_cache import core_arrays, core_schedule, sparse_core_indices, batch_has_supervision
    sentinel = np.arange(65536).reshape(256, 256)
    x = np.stack([sentinel+i*65536 for i in range(5)]).astype(np.float32)
    valid = np.ones((256, 256), dtype=bool)
    valid[:64, :64] = False
    valid[64:128, :64] = False
    valid[64, :13] = True
    for core_id in range(16):
        r, c = 64*(core_id//4), 64*(core_id % 4)
        patch, labels, mask = core_arrays(x, sentinel, valid, core_id)
        positions = (np.arange(r, r+64)[:, None]*256+np.arange(c, c+64)[None, :])
        require(np.array_equal(labels, positions), 'sentinel dense core label misalignment')
        require(np.array_equal(patch[:, 32:96, 32:96], x[:, r:r+64, c:c+64]), 'sentinel core input misalignment')
        require(np.array_equal(mask, valid.ravel()[positions]), 'sentinel core mask misalignment')
        sampled = sparse_core_indices(mask, 17, 20261129, 1, core_id)
        require(len(sampled) == min(256, int(mask.sum())) and len(np.unique(sampled)) == len(sampled) and
                mask.ravel()[sampled].all(), 'sparse empty/partial core handling')
        require(np.array_equal(labels.ravel()[sampled], positions.ravel()[sampled]), 'sparse sentinel label misalignment')
    visited = np.concatenate([core_schedule(17, 20261129, epoch) for epoch in range(1, 9)])
    require(sorted(visited.tolist()) == list(range(16)), 'core rotation omits/repeats cells')
    for epoch in range(1, 9):
        require(np.array_equal(core_schedule(17, 20261129, epoch), core_schedule(17, 20261129, epoch+8)), 'core rotation cycle drift')
    require(not batch_has_supervision(np.zeros((2, 64, 64), dtype=bool)) and
            batch_has_supervision(np.array([False, True])), 'all-invalid batch step guard incorrect')
    # Changing class values does not enter scheduling or sparse sampling APIs.
    rejected = []
    original = np.arange(512, dtype=np.int64)
    mask = np.ones((256, 256), dtype=bool)
    correct = independent_order(mask, original, 17)
    budgets = {str(b): b for b in BUDGETS}
    validate_points(correct, mask, original, 17, budgets)
    for name, mutate in [
        ('duplicate-point', lambda a: a.__setitem__(512, a[0])),
        ('changed-parent-order', lambda a: a.__setitem__(slice(0, 2), a[:2][::-1])),
        ('changed-extra-permutation', lambda a: a.__setitem__(slice(512, 514), a[512:514][::-1])),
        ('out-of-domain-index', lambda a: a.__setitem__(512, 65536))]:
        bad = correct.copy()
        mutate(bad)
        try:
            validate_points(bad, mask, original, 17, budgets)
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError('counterexample survived: '+name)
    shifted = np.roll(sentinel, 1, axis=1)[:64, :64]
    require(not np.array_equal(shifted, sentinel[:64, :64]), 'shifted dense sentinel counterexample survived')
    rejected.append('one-column-dense-label-shift')
    # A label-valid mask would remove input context and zero the standard deviation.
    from verify_search_context import direct_features, verify_features
    xx = np.broadcast_to(np.arange(256, dtype=np.float32)[None, None, :]/255., (5, 256, 256)).copy()
    input_mask = np.ones((256, 256), dtype=bool)
    label_mask = np.zeros_like(input_mask)
    label_mask[100, 100] = True
    reference = direct_features(xx, input_mask, [(100, 100)])
    wrong = direct_features(xx, label_mask, [(100, 100)])
    try:
        verify_features(wrong, reference)
    except ValueError:
        rejected.append('label-valid-mask-used-for-input-context')
    else:
        raise AssertionError('context mask counterexample survived')
    return dict(status='passed', sentinel_cores=16, rotation_epochs=16, empty_core_points=0,
                partial_core_points=13, all_invalid_batch_step_allowed=False,
                rejected_counterexamples=rejected, actual_optimizer_run=False)


def verify():
    tests = coordinate_tests()
    fp = ROOT/'search_supervision_followup.json'
    validate_digest(sha(fp), FOLLOWUP_SHA256, 'followup')
    followup = json.loads(fp.read_text())
    pp = ROOT/'search_protocol.json'
    validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
    p = json.loads(pp.read_text())
    source_path = checked_path(ROOT, p['source_split'])
    validate_digest(sha(source_path), p['source_split_sha256'], 'source split')
    source = json.loads(source_path.read_text())
    parent = checked_path(ROOT, p['cache_dir'])
    parent_path = parent/'manifest.json'
    validate_digest(sha(parent_path), PARENT_SHA256, 'parent manifest')
    parent_m = json.loads(parent_path.read_text())
    cache = checked_path(ROOT, followup['cache_dir'])
    mp = cache/'manifest.json'
    m = json.loads(mp.read_text())
    initial_manifest_sha = sha(mp)
    require(m['followup_sha256'] == FOLLOWUP_SHA256 and m['parent_protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and
            m['parent_manifest_sha256'] == PARENT_SHA256 and m['source_split_sha256'] == p['source_split_sha256'], 'cache fingerprint mismatch')
    require(m['training_performed'] is False, 'preparation receipt claims training')
    rows = check_population(source, m)
    require(len(rows) == 571 and m['training_ids'] == parent_m['train_ids'], 'wrong train population')
    require(m['development_reference'] == dict(cache_dir=p['cache_dir'], manifest_sha256=PARENT_SHA256, copied=False), 'development reference changed/copied')
    require(m['context_windows'] == [3, 7, 15, 31] and m['feature_columns'] == p['data']['feature_columns'], 'context feature definition changed')
    require(m['feature_mask'] == 'input_mask, never supervision-valid mask', 'context supervision-mask confusion')
    require(m['cores']['empty_core_rule'] == followup['empty_core_rule'], 'empty core rule changed')
    for path, digest in m['source_files'].items():
        validate_digest(sha(checked_path(ROOT, path)), digest, 'train source')
    for name, digest in m['helpers'].items():
        validate_digest(sha(checked_path(ROOT/'tools', name)), digest, 'preparation helper')
    names = {'full_train_x.npy', 'full_train_y.npy', 'full_train_valid.npy', 'full_train_input_mask.npy',
             'train_features.npy', 'train_y.npy', 'train_regions.npy', 'train_indices.npy'}
    require(set(m['files']) == names and {f.name for f in cache.iterdir() if f.is_file()} == names | {'manifest.json'}, 'unexpected/missing supervision cache files')
    arrays = {}
    for name in sorted(names):
        validate_digest(sha(cache/name), m['files'][name], 'supervision cache '+name)
        arrays[name] = np.load(cache/name, mmap_mode='r', allow_pickle=False)
    fx, fy, fv, fm = [arrays[n] for n in ('full_train_x.npy', 'full_train_y.npy', 'full_train_valid.npy', 'full_train_input_mask.npy')]
    require(fx.shape == (571, 5, 256, 256) and fx.dtype == np.float32, 'full input shape/dtype')
    require(fy.shape == fv.shape == fm.shape == (571, 256, 256) and fy.dtype == np.uint8 and
            fv.dtype == fm.dtype == np.bool_, 'full target/mask shape/dtype')
    count = sum(t['count'] for t in m['tiles'])
    features, targets, regions, indices = [arrays[n] for n in ('train_features.npy', 'train_y.npy', 'train_regions.npy', 'train_indices.npy')]
    require(features.shape == (count, 45) and features.dtype == np.float32, 'feature table shape/dtype')
    require(targets.shape == regions.shape == indices.shape == (count,) and targets.dtype == np.uint8 and
            regions.dtype == np.int8 and indices.dtype == np.int64, 'flat supervision shape/dtype')
    parent_arrays = {}
    for name in ('tree_train_features.npy', 'train_targets.npy', 'train_indices.npy', 'train_x.npy'):
        validate_digest(sha(parent/name), parent_m['files'][name], 'parent '+name)
        parent_arrays[name] = np.load(parent/name, mmap_mode='r', allow_pickle=False)
    patches = defaultdict(list)
    for j, row in enumerate(parent_m['train_patches']):
        patches[row['id']].append((j, row))
    selected_tiles = set()
    for region in ('east', 'west'):
        positions = [i for i, t in enumerate(m['tiles']) if t['region'] == region]
        selected_tiles.update(positions[j] for j in np.linspace(0, len(positions)-1, 3, dtype=int))
    from run_attachment1 import read_tile
    from verify_search_context import direct_features, verify_features, choose_points
    from prepare_supervision_cache import core_arrays, core_schedule, sparse_core_indices
    reports, offset, dense_real_cores, real_counterexamples = [], 0, 0, []
    for i, (row, entry) in enumerate(zip(rows, m['tiles'])):
        require(entry['full_tile_index'] == i and entry['offset'] == offset and entry['region'] == row['region'], 'tile offset/order/region changed')
        valid, mask, x, y = fv[i], fm[i], fx[i], fy[i]
        im, actual_mask, actual_y, actual_valid, _, _, _ = read_tile(ROOT, row)
        expected_x = np.nan_to_num(im, nan=0.).astype(np.float32)/255.
        require(np.array_equal(x, expected_x) and np.array_equal(y, actual_y.astype(np.uint8)) and
                np.array_equal(valid, actual_valid) and np.array_equal(mask, actual_mask), 'full source alignment mismatch')
        require(np.isin(y[valid], [0, 1]).all() and (~valid | mask).all(), 'full supervision mask/label invalid')
        require(entry['valid_pixels'] == int(valid.sum()) and entry['input_pixels'] == int(mask.sum()), 'full mask counts changed')
        original, patch_ids, origins = [], [], []
        for j, patch in patches[row['id']]:
            local = parent_arrays['train_indices.npy'][j]
            require(np.array_equal(local, patch['indices']), 'parent indices inconsistent')
            rr, cc = patch['core_row'], patch['core_col']
            original.extend(((rr+local//64)*256+cc+local%64).tolist())
            patch_ids.append(j)
            origins.append([rr, cc])
        require(original == entry['orig512coords'] and patch_ids == entry['original_patch_rows'] and
                origins == entry['original_core_origins'], 'parent prefix manifest changed')
        n = entry['count']
        points = indices[offset:offset+n]
        validate_points(points, valid, original, row['id'], entry['budget_counts'])
        values = features[offset:offset+n]
        require(np.isfinite(values).all() and np.array_equal(values[:, :5], x.reshape(5, -1)[:, points].T), 'flat/raw coordinate mismatch')
        require(np.array_equal(targets[offset:offset+n], y.ravel()[points]) and
                (regions[offset:offset+n] == (0 if row['region'] == 'east' else 1)).all(), 'flat label/region coordinate mismatch')
        old_features = np.concatenate([parent_arrays['tree_train_features.npy'][j*256:(j+1)*256] for j in patch_ids])
        old_y = np.concatenate([parent_arrays['train_targets.npy'][j] for j in patch_ids])
        require(np.array_equal(values[:512], old_features) and np.array_equal(targets[offset:offset+512], old_y), 'original 512 feature/label mismatch')
        core_counts = [int(valid[r:r+64, c:c+64].sum()) for r in range(0, 256, 64) for c in range(0, 256, 64)]
        require(entry['core_valid_counts'] == core_counts and sum(core_counts) == entry['valid_pixels'], 'core-valid accounting mismatch')
        for j, (r, c) in zip(patch_ids, origins):
            padded = np.pad(x, ((0, 0), (32, 32), (32, 32)), mode='reflect')
            require(np.array_equal(padded[:, r:r+128, c:c+128], parent_arrays['train_x.npy'][j]), 'parent patch input drift')
        if i in selected_tiles:
            coordinates = np.column_stack((points//256, points%256))
            sample = choose_points(coordinates)
            require(sample is not None, 'missing boundary/interior verification coordinates')
            expected = direct_features(x, mask, coordinates[sample])
            error = verify_features(values[sample], expected)
            reports.append(dict(id=row['id'], region=row['region'], checked_points=len(sample), max_context_error=error,
                                flat_coordinates=points[sample].tolist()))
            for epoch in range(1, 9):
                seed = 20261129
                expected_seed = int(hashlib.sha256(f'{seed}:supervision-core-order:{row["id"]}'.encode()).hexdigest()[:16], 16)
                order = np.random.default_rng(expected_seed).permutation(16)
                schedule = core_schedule(row['id'], seed, epoch)
                require(np.array_equal(schedule, order[(epoch-1)*2:epoch*2]), 'real rotation differs from declared geometry RNG')
                for core_id in schedule:
                    r, c = int(core_id)//4*64, int(core_id)%4*64
                    patch, cy, cv = core_arrays(x, y, valid, int(core_id))
                    flat = np.arange(r, r+64)[:, None]*256+np.arange(c, c+64)[None, :]
                    require(np.array_equal(cy, y.ravel()[flat]) and np.array_equal(cv, valid.ravel()[flat]) and
                            np.array_equal(patch[:, 32:96, 32:96], x[:, r:r+64, c:c+64]), 'real dense rotating core mismatch')
                    sparse = sparse_core_indices(cv, row['id'], seed, epoch, int(core_id))
                    require(len(sparse) == min(256, core_counts[int(core_id)]) and cv.ravel()[sparse].all() and
                            np.array_equal(cy.ravel()[sparse], y.ravel()[flat.ravel()[sparse]]), 'real sparse rotating core mismatch')
                    dense_real_cores += 1
            if not real_counterexamples:
                bad_features = np.array(values[sample], copy=True)
                bad_features[0, 5] += .05
                try:
                    verify_features(bad_features, expected)
                except ValueError:
                    real_counterexamples.append('real-context-feature-plus-0.05-rejected')
                else:
                    raise ValueError('real context mutation survived')
                bad_points = points.copy()
                bad_points[512] = bad_points[0]
                try:
                    validate_points(bad_points, valid, original, row['id'], entry['budget_counts'])
                except ValueError:
                    real_counterexamples.append('real-duplicate-supervision-point-rejected')
                else:
                    raise ValueError('real point mutation survived')
        offset += n
        if (i+1) % 50 == 0:
            print(json.dumps(dict(stage='independent-supervision-verification', completed_tiles=i+1, total_tiles=571)), flush=True)
    require(offset == count, 'flat table offset coverage mismatch')
    validate_digest(sha(mp), initial_manifest_sha, 'manifest changed during verification')
    totals = {str(b): sum(t['budget_counts'][str(b)] for t in m['tiles']) for b in BUDGETS}
    return dict(status='passed', scope='train-only-supervision-cache-and-coordinate-instruments',
        followup_sha256=FOLLOWUP_SHA256, parent_manifest_sha256=PARENT_SHA256, cache_manifest_sha256=initial_manifest_sha,
        verifier_sha256=sha(Path(__file__)), context_verifier_sha256=sha(ROOT/'tools/verify_search_context.py'),
        training_tiles=571, source_files_verified=len(m['source_files']), parent_prefix_points_verified=571*512,
        full_training_pixels_aligned=571*65536, all_valid_training_points=sum(t['valid_pixels'] for t in m['tiles']),
        supervised_points_by_budget=totals, additional_points_by_budget={k: v-571*512 for k, v in totals.items()},
        total_cores=571*16, empty_valid_cores=sum(v == 0 for t in m['tiles'] for v in t['core_valid_counts']),
        real_rotating_dense_cores_checked=dense_real_cores, direct_context_checks=reports,
        coordinate_tests=tests, real_counterexamples=real_counterexamples,
        original_test_read=False, development_arrays_read=False, training_performed=False,
        fit_admission_granted=False,
        limitations=['40 context columns are directly spot-checked, not exhaustively recomputed by a second implementation.',
                     'All-invalid optimizer-step behavior is only an instrument contract here; an actual trainer must independently enforce and test it.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'results/attachment1-search/supervision/verification.json')
    args = parser.parse_args()
    try:
        if args.self_test:
            print(json.dumps(coordinate_tests(), indent=2))
            return 0
        require(not args.output.exists(), 'refuse to overwrite supervision verification receipt')
        result = verify()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

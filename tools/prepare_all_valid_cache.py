"""Prepare a conditional all-valid TRAIN cache; never grant training admission.

The CLI can only build the full-valid ladder. It has no budget/class-resampling
switch. Invocation must be coordinated after the separate frontier decision;
the produced manifest is explicitly conditional-unadmitted, not a fit permit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from benchmark_core import local_stats
from prepare_supervision_cache import (rng_key, ordered_ladder, FOLLOWUP_SHA256,
                                       PARENT_MANIFEST_SHA256)
from verify_supervision_cache import independent_order
from search_protocol_checker import FROZEN_PROTOCOL_SHA256

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = (3, 7, 15, 31)
INPUT_NAMES = ('full_train_x.npy', 'full_train_y.npy', 'full_train_valid.npy',
               'full_train_input_mask.npy', 'train_features.npy', 'train_y.npy',
               'train_regions.npy', 'train_indices.npy')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1048576), b''):
            digest.update(part)
    return digest.hexdigest()


def safe(root, name):
    path = (root/name).resolve()
    require(path.is_relative_to(root.resolve()), 'path outside workspace')
    return path


def full_order(valid, original, tile_id, original_count=512):
    """Exactly the old permutation with only its final truncation removed."""
    original = np.asarray(original)
    require(valid.ndim == 2 and valid.dtype == np.bool_, 'valid mask shape/type')
    require(original.dtype == np.int64 and original.shape == (original_count,)
            and len(np.unique(original)) == original_count, 'original prefix missing/duplicate')
    require(np.all((original >= 0) & (original < valid.size)) and valid.ravel()[original].all(), 'original prefix outside valid domain')
    remaining = np.setdiff1d(np.flatnonzero(valid), original, assume_unique=True)
    permutation = rng_key(f'20261128:supervision:{tile_id}').permutation(remaining)
    return np.concatenate((original, permutation)).astype(np.int64, copy=False)


def validate_order(indices, valid, original, tile_id, original_count=512):
    """Full independent in-place shuffle mirrors the frozen verifier algorithm."""
    original = np.asarray(original, dtype=np.int64)
    require(indices.dtype == np.int64 and indices.shape == (int(valid.sum()),), 'full order shape/type')
    require(len(np.unique(indices)) == len(indices) and np.all((indices >= 0) & (indices < valid.size)), 'duplicate/out-of-range coordinate')
    require(valid.ravel()[indices].all() and np.array_equal(np.sort(indices), np.flatnonzero(valid)), 'full order omits/adds valid pixels')
    require(original.shape == (original_count,) and np.array_equal(indices[:original_count], original), 'original prefix order changed')
    available = valid.reshape(-1).copy()
    available[original] = False
    remaining = np.nonzero(available)[0]
    seed = int(hashlib.sha256(f'20261128:supervision:{tile_id}'.encode()).hexdigest()[:16], 16)
    np.random.default_rng(seed).shuffle(remaining)
    require(np.array_equal(indices, np.concatenate((original, remaining))), 'remaining permutation changed')


def selected_features(x, input_mask, indices):
    require(x.ndim == 3 and x.shape[0] == 5 and x.dtype == np.float32
            and input_mask.shape == x.shape[1:] and input_mask.dtype == np.bool_, 'feature geometry/type')
    result = np.empty((len(indices), 45), dtype=np.float32)
    result[:, :5] = x.reshape(5, -1).T[indices]
    column = 5
    for window in WINDOWS:
        for channel in x:
            mean, variance, _ = local_stats(channel, input_mask, window)
            result[:, column] = mean.ravel()[indices]
            result[:, column+1] = np.sqrt(np.maximum(variance, 0)).ravel()[indices]
            column += 2
    require(np.isfinite(result).all(), 'nonfinite contextual features')
    return result


def validate_extended_tile(x, y, valid, input_mask, original, tile_id, indices,
                           features, targets, prefix_indices, prefix_features,
                           prefix_targets, prefix_budget=32768, original_count=512):
    require(x.shape[0] == 5 and x.shape[1:] == y.shape == valid.shape == input_mask.shape
            and x.dtype == np.float32 and y.dtype == np.uint8
            and valid.dtype == input_mask.dtype == np.bool_, 'tile input geometry/type')
    require(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, 'normalized input invalid')
    require(np.all(~valid | input_mask) and np.isin(y[valid], [0, 1]).all(), 'label-valid domain outside input or labels invalid')
    validate_order(indices, valid, original, tile_id, original_count)
    count = min(prefix_budget, int(valid.sum()))
    require(prefix_indices.dtype == np.int64 and prefix_indices.shape == (count,)
            and np.array_equal(indices[:count], prefix_indices), 'parent 32768 prefix coordinates shifted')
    require(prefix_features.dtype == np.float32 and prefix_features.shape == (count, 45)
            and prefix_targets.dtype == np.uint8 and prefix_targets.shape == (count,), 'parent prefix shape/type')
    require(features.dtype == np.float32 and features.shape == (len(indices), 45)
            and targets.dtype == np.uint8 and targets.shape == indices.shape and np.isfinite(features).all(), 'extended feature/label shape/type')
    require(np.array_equal(features[:count], prefix_features), 'parent 45-feature prefix changed')
    require(np.array_equal(targets[:count], prefix_targets), 'parent label prefix changed')
    require(np.array_equal(targets, y.ravel()[indices]) and np.isin(targets, [0, 1]).all(), 'extended labels/domain differ from full train labels')
    require(np.array_equal(features[:, :5], x.reshape(5, -1).T[indices]), 'raw-five input alignment changed')


def extend_tile(x, y, valid, input_mask, original, tile_id, prefix_indices,
                prefix_features, prefix_targets, prefix_budget=32768, original_count=512):
    """Budget parameters are for small synthetic tests; CLI fixes 32768/512."""
    require(prefix_budget >= original_count > 0, 'invalid prefix budget')
    indices = full_order(valid, np.asarray(original, dtype=np.int64), tile_id, original_count)
    count = min(prefix_budget, len(indices))
    require(np.array_equal(indices[:count], prefix_indices), 'parent prefix/order mismatch')
    require(prefix_features.shape == (count, 45) and prefix_features.dtype == np.float32, 'parent feature shape/type')
    features = np.empty((len(indices), 45), dtype=np.float32)
    features[:count] = prefix_features  # Bit-exact 45-column prefix preservation.
    if len(indices) > count:
        features[count:] = selected_features(x, input_mask, indices[count:])
    targets = y.ravel()[indices].copy()
    validate_extended_tile(x, y, valid, input_mask, original, tile_id, indices, features,
        targets, prefix_indices, prefix_features, prefix_targets, prefix_budget, original_count)
    return indices, features, targets


def validate_population(p, old, manifest):
    require(manifest['training_ids'] == old['train_ids'] and len(old['train_ids']) == 571
            and len(set(old['train_ids'])) == 571, 'original training population changed')
    require([r['id'] for r in manifest['tiles']] == old['train_ids'] and all(r['original_split'] == 'train' for r in manifest['tiles']), 'label domain leakage/nontraining tile')
    by_id = {ident: [] for ident in old['train_ids']}
    for patch in old['train_patches']:
        require(patch['id'] in by_id, 'parent patch outside training population')
        points = np.asarray(patch['indices'], dtype=np.int64)
        require(points.shape == (256,) and len(np.unique(points)) == 256
                and np.all((points >= 0) & (points < 4096)), 'invalid original patch indices')
        by_id[patch['id']].extend(((patch['core_row']+points//64)*256+patch['core_col']+points%64).tolist())
    offset = 0
    for i, row in enumerate(manifest['tiles']):
        require(row['full_tile_index'] == i and row['offset'] == offset and row['region'] in ('east', 'west'), 'parent tile ordering/offset/region changed')
        require(row['count'] == min(32768, row['valid_pixels']) and row['orig512coords'] == by_id[row['id']]
                and len(by_id[row['id']]) == 512, 'parent ladder prefix/population changed')
        offset += row['count']
    require(manifest['context_windows'] == list(WINDOWS) and manifest['feature_columns'] == p['data']['feature_columns'], 'feature definition changed')
    require(manifest['sampling']['seed_key'] == '20261128:supervision:{tile_id}', 'parent sampling namespace changed')
    return offset


def prepare(root=ROOT):
    pp, fp = root/'search_protocol.json', root/'search_supervision_followup.json'
    require(sha(pp) == FROZEN_PROTOCOL_SHA256 and sha(fp) == FOLLOWUP_SHA256, 'frozen protocols changed')
    p, f = json.loads(pp.read_text()), json.loads(fp.read_text())
    require(f['parent_protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and f['tree_training_point_ladder']['seed_key'] == '20261128:supervision:{tile_id}', 'follow-up parent/seed mismatch')
    source = safe(root, f['cache_dir'])
    parent_manifest_path = safe(root, p['cache_dir'])/'manifest.json'
    manifest_path = source/'manifest.json'
    require(sha(parent_manifest_path) == PARENT_MANIFEST_SHA256, 'original parent manifest changed')
    old, manifest = json.loads(parent_manifest_path.read_text()), json.loads(manifest_path.read_text())
    binding = {'parent_protocol_sha256': sha(pp), 'followup_protocol_sha256': sha(fp),
               'parent_manifest_sha256': sha(parent_manifest_path), 'followup_manifest_sha256': sha(manifest_path)}
    require(old['protocol_sha256'] == binding['parent_protocol_sha256']
            and manifest['followup_sha256'] == binding['followup_protocol_sha256']
            and manifest['parent_protocol_sha256'] == binding['parent_protocol_sha256']
            and manifest['parent_manifest_sha256'] == binding['parent_manifest_sha256'], 'parent cache binding mismatch')
    parent_count = validate_population(p, old, manifest)
    verifier_path = source.parent/'verification.json'
    verifier = json.loads(verifier_path.read_text())
    verifier_hash = sha(verifier_path)
    require(verifier['status'] == 'passed' and verifier['cache_manifest_sha256'] == binding['followup_manifest_sha256']
            and verifier['followup_sha256'] == binding['followup_protocol_sha256']
            and verifier['parent_manifest_sha256'] == binding['parent_manifest_sha256']
            and verifier['training_tiles'] == 571 and verifier['source_files_verified'] == 1713, 'parent source verification missing/stale')
    require(verifier['verifier_sha256'] == sha(root/'tools/verify_supervision_cache.py')
            and verifier['context_verifier_sha256'] == sha(root/'tools/verify_search_context.py'), 'independent verifier source changed')
    names = set(manifest['helpers']) | {'prepare_all_valid_cache.py', 'verify_supervision_cache.py', 'verify_search_context.py', 'search_protocol_checker.py'}
    source_hashes = {name: sha(safe(root/'tools', name)) for name in names}
    require(all(source_hashes[name] == digest for name, digest in manifest['helpers'].items()), 'frozen preparation helper changed')
    arrays, input_hashes = {}, {}
    for name in INPUT_NAMES:
        path = source/name
        digest = sha(path)
        require(digest == manifest['files'][name], 'input cache hash changed: '+name)
        arrays[name] = np.load(path, mmap_mode='r', allow_pickle=False)
        input_hashes[name] = digest
    x, y, valid, mask = (arrays[name] for name in INPUT_NAMES[:4])
    require(x.shape == (571, 5, 256, 256) and x.dtype == np.float32 and y.shape == valid.shape == mask.shape == (571, 256, 256)
            and y.dtype == np.uint8 and valid.dtype == mask.dtype == np.bool_, 'full input shape/type')
    require(arrays['train_features.npy'].shape == (parent_count, 45) and arrays['train_features.npy'].dtype == np.float32
            and arrays['train_y.npy'].shape == arrays['train_regions.npy'].shape == arrays['train_indices.npy'].shape == (parent_count,)
            and arrays['train_y.npy'].dtype == np.uint8 and arrays['train_regions.npy'].dtype == np.int8
            and arrays['train_indices.npy'].dtype == np.int64, 'parent flat arrays shape/type')
    total = sum(int(v.sum()) for v in valid)
    require(total == sum(row['valid_pixels'] for row in manifest['tiles']), 'full valid population mismatch')
    output = safe(root, f['output_dir'])/'all-valid-cache'
    require(not output.exists(), 'refuse overwrite all-valid cache, including incomplete directories')
    required_bytes = total*(45*4+1+1+8) + 8*1024*1024
    require(shutil.disk_usage(output.parent).free >= int(required_bytes*1.02), 'insufficient disk for all-valid cache')
    output.mkdir()
    output_arrays = {name: np.lib.format.open_memmap(output/name, mode='w+', dtype=dtype, shape=shape)
                     for name, dtype, shape in (('train_features.npy', np.float32, (total, 45)),
                       ('train_y.npy', np.uint8, (total,)), ('train_regions.npy', np.int8, (total,)),
                       ('train_indices.npy', np.int64, (total,)))}
    entries, offset = [], 0
    for i, row in enumerate(manifest['tiles']):
        start, count = row['offset'], row['count']
        original = np.asarray(row['orig512coords'], dtype=np.int64)
        prefix = arrays['train_indices.npy'][start:start+count]
        # Execute both frozen predecessor algorithms, not only the new routine.
        require(np.array_equal(prefix, ordered_ladder(valid[i], original, row['id']))
                and np.array_equal(prefix, independent_order(valid[i], original, row['id'])), 'frozen prefix reconstruction mismatch')
        region = 0 if row['region'] == 'east' else 1
        require(np.all(arrays['train_regions.npy'][start:start+count] == region), 'parent region labels changed')
        indices, features, targets = extend_tile(x[i], y[i], valid[i], mask[i], original, row['id'], prefix,
            arrays['train_features.npy'][start:start+count], arrays['train_y.npy'][start:start+count])
        require(len(indices) == row['valid_pixels'], 'tile valid population differs')
        stop = offset+len(indices)
        output_arrays['train_features.npy'][offset:stop] = features
        output_arrays['train_y.npy'][offset:stop] = targets
        output_arrays['train_regions.npy'][offset:stop] = region
        output_arrays['train_indices.npy'][offset:stop] = indices
        # Validate the actual stored slices, including every prefix feature byte.
        validate_extended_tile(x[i], y[i], valid[i], mask[i], original, row['id'],
            output_arrays['train_indices.npy'][offset:stop], output_arrays['train_features.npy'][offset:stop],
            output_arrays['train_y.npy'][offset:stop], prefix, arrays['train_features.npy'][start:start+count], arrays['train_y.npy'][start:start+count])
        entries.append({'id': row['id'], 'region': row['region'], 'original_split': 'train', 'full_tile_index': i,
            'offset': offset, 'count': len(indices), 'parent_offset': start, 'parent_count': count,
            'valid_pixels': len(indices), 'original_512_prefix_preserved': True,
            'parent_32768_prefix_preserved': True, 'prefix_features_45_exact': True,
            'ordered_indices_sha256': hashlib.sha256(indices.tobytes()).hexdigest()})
        offset = stop
        if (i+1) % 50 == 0:
            print(json.dumps({'stage': 'all-valid-train-cache', 'completed_tiles': i+1, 'total_tiles': 571}), flush=True)
    require(offset == total, 'output population mismatch')
    for array in output_arrays.values():
        array.flush()
    for name, digest in input_hashes.items():
        require(sha(source/name) == digest, 'input changed during construction')
    require(sha(pp) == binding['parent_protocol_sha256'] and sha(fp) == binding['followup_protocol_sha256']
            and sha(parent_manifest_path) == binding['parent_manifest_sha256'] and sha(manifest_path) == binding['followup_manifest_sha256'], 'metadata changed during construction')
    require(sha(verifier_path) == verifier_hash, 'source verification changed during construction')
    require(all(sha(root/'tools'/name) == digest for name, digest in source_hashes.items()), 'source changed during construction')
    final = {'schema': 1, 'status': 'conditional-unadmitted', 'training_admitted': False,
        'training_performed': False, 'requires_frontier_and_branch_admission': True,
        'activation_condition': f['tree_training_point_ladder']['further_extension'], 'trigger_evidence': None,
        'binding': binding, 'parent_cache_dir': str(source.relative_to(root)),
        'parent_manifest_path': str(manifest_path.relative_to(root)), 'original_parent_manifest_path': str(parent_manifest_path.relative_to(root)),
        'source_verification_path': str(verifier_path.relative_to(root)), 'source_verification_sha256': verifier_hash,
        'input_hashes': input_hashes, 'helpers': source_hashes, 'training_ids': list(manifest['training_ids']),
        'tiles': entries, 'total_points': total, 'parent_prefix_points': parent_count,
        'feature_columns': p['data']['feature_columns'], 'context_windows': list(WINDOWS),
        'feature_mask': 'input_mask, never label-valid/class mask', 'source_files': manifest['source_files'],
        'sampling': {'seed_key': f['tree_training_point_ladder']['seed_key'],
            'order': 'original 512 in original order, then the SAME full valid-minus-original permutation; remove 32768 truncation only',
            'rng': 'NumPy default_rng(int(SHA256(UTF8(key)).hexdigest()[:16],16))', 'class_resampling': False},
        'files': {name: sha(output/name) for name in output_arrays},
        'original_rasters_opened': False, 'development_arrays_opened': False, 'test_arrays_opened': False,
        'numpy': np.__version__}
    temporary = output/'manifest.tmp.json'
    temporary.write_text(json.dumps(final, indent=2, allow_nan=False)+'\n')
    temporary.replace(output/'manifest.json')
    print(json.dumps({'status': 'conditional-unadmitted', 'points': total, 'output': str(output),
                      'manifest_sha256': sha(output/'manifest.json'), 'training_admitted': False}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', required=True,
                        help='Build all valid training points only; does not admit any fit')
    parser.parse_args()
    prepare()


if __name__ == '__main__':
    main()

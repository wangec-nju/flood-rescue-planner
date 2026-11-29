"""Prepare nested supervision caches from original training tiles only; never train.

The original ordered 512 coordinates are retained verbatim. All extra coordinates
are a fixed permutation of remaining valid positions independent of label class.
Full input-domain context uses input_mask, never the label-valid supervision mask.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, checked_path, validate_digest

FOLLOWUP_SHA256 = 'b60aa21a0336241e2235385bfca682257f8af8f52ad7c112fdd4ad90e26bb2ac'
PARENT_MANIFEST_SHA256 = 'ebf928991101245fce992b7d619476bc43385a07d6dc8bbe482d1801d8f4ef9c'
BUDGETS = (2048, 8192, 32768)
CORE_GRID = [(r, c) for r in range(0, 256, 64) for c in range(0, 256, 64)]


def rng_key(text):
    return np.random.default_rng(int(hashlib.sha256(text.encode('utf8')).hexdigest()[:16], 16))


def ordered_ladder(valid, original, tile_id):
    original = np.asarray(original, dtype=np.int64)
    require(original.shape == (512,) and len(np.unique(original)) == 512, 'original 512 coordinates duplicate/missing')
    require(((original >= 0) & (original < valid.size)).all() and valid.ravel()[original].all(), 'original point outside valid domain')
    remaining = np.setdiff1d(np.flatnonzero(valid), original, assume_unique=True)
    permutation = rng_key(f'20261128:supervision:{tile_id}').permutation(remaining)
    return np.concatenate((original, permutation))[:min(32768, int(valid.sum()))]


def core_schedule(tile_id, seed, epoch):
    require(isinstance(epoch, int) and epoch >= 1, 'epoch must be positive integer')
    order = rng_key(f'{seed}:supervision-core-order:{tile_id}').permutation(16)
    return order[2*((epoch-1) % 8):2*((epoch-1) % 8)+2]


def sparse_core_indices(valid_core, tile_id, seed, epoch, core_id):
    require(valid_core.shape == (64, 64) and valid_core.dtype == np.bool_, 'core valid geometry')
    candidates = np.flatnonzero(valid_core)
    return np.sort(rng_key(f'{seed}:supervision-core-points:{tile_id}:{epoch}:{core_id}').choice(
        candidates, min(256, len(candidates)), replace=False))


def core_arrays(x, y, valid, core_id):
    require(core_id in range(16), 'core id out of range')
    row, col = CORE_GRID[core_id]
    padded = np.pad(x, ((0, 0), (32, 32), (32, 32)), mode='reflect')
    return (padded[:, row:row+128, col:col+128],
            y[row:row+64, col:col+64], valid[row:row+64, col:col+64])


def batch_has_supervision(valid_masks):
    return bool(np.asarray(valid_masks, dtype=bool).any())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    followup_path = ROOT/'search_supervision_followup.json'
    validate_digest(sha(followup_path), FOLLOWUP_SHA256, 'followup')
    followup = json.loads(followup_path.read_text())
    pp = ROOT/'search_protocol.json'
    validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
    p = json.loads(pp.read_text())
    require(followup['parent_protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and
            followup['tree_training_point_ladder']['budgets_per_tile'] == list(BUDGETS), 'followup parent/budget mismatch')
    source_path = checked_path(ROOT, p['source_split'])
    validate_digest(sha(source_path), p['source_split_sha256'], 'source split')
    source = json.loads(source_path.read_text())
    rows = sorted([r for r in source['tiles'] if r['split'] == 'train'], key=lambda r: r['id'])
    require(len(rows) == 571 and len({r['id'] for r in rows}) == 571, 'training population mismatch')
    parent = checked_path(ROOT, p['cache_dir'])
    mp = parent/'manifest.json'
    validate_digest(sha(mp), PARENT_MANIFEST_SHA256, 'parent manifest')
    m = json.loads(mp.read_text())
    require(m['protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and m['train_ids'] == [r['id'] for r in rows], 'parent training population changed')
    validate_digest(sha(ROOT/'tools/prepare_search_cache.py'), m['preparation_script_sha256'], 'parent preparation source')
    parent_names = ('tree_train_features.npy', 'train_targets.npy', 'train_indices.npy', 'train_x.npy')
    parent_arrays = {}
    for name in parent_names:
        validate_digest(sha(parent/name), m['files'][name], 'parent '+name)
        parent_arrays[name] = np.load(parent/name, mmap_mode='r', allow_pickle=False)
    patches = defaultdict(list)
    for i, row in enumerate(m['train_patches']):
        patches[row['id']].append((i, row))
    require(set(patches) == {r['id'] for r in rows} and all(len(v) == 2 for v in patches.values()), 'parent patch population changed')
    sources = {info['path']: info['sha256'] for row in rows for info in row['files'].values()}
    require(len(sources) == 1713 and all(m['source_files'].get(path) == digest for path, digest in sources.items()), 'train source allow-list changed')
    # Establish and verify the train-only allow-list before opening any image.
    for path, digest in sources.items():
        validate_digest(sha(checked_path(ROOT, path)), digest, 'train source')
    cache = checked_path(ROOT, followup['cache_dir'])
    require(not cache.exists(), 'refuse to overwrite existing supervision cache')
    cache.mkdir(parents=True)
    def allocate(name, dtype, shape):
        return np.lib.format.open_memmap(cache/(name+'.npy'), mode='w+', dtype=dtype, shape=shape)
    full_x = allocate('full_train_x', np.float32, (571, 5, 256, 256))
    full_y = allocate('full_train_y', np.uint8, (571, 256, 256))
    full_valid = allocate('full_train_valid', bool, (571, 256, 256))
    full_mask = allocate('full_train_input_mask', bool, (571, 256, 256))
    from run_attachment1 import read_tile
    tile_entries = []
    offset = 0
    for i, row in enumerate(rows):
        require(row['split'] == 'train', 'forbidden nontraining raster access')
        im, input_mask, y, valid, _, _, _ = read_tile(ROOT, row)
        x = np.nan_to_num(im, nan=0.).astype(np.float32)/255.
        require(x.shape == (5, 256, 256) and valid.dtype == np.bool_ and (~valid | input_mask).all(), 'training geometry/domain')
        require(np.isfinite(x).all() and np.isin(y[valid], [0, 1]).all(), 'training values invalid')
        full_x[i], full_y[i], full_valid[i], full_mask[i] = x, y.astype(np.uint8), valid, input_mask
        original, patch_rows, core_origins = [], [], []
        for patch_index, patch in patches[row['id']]:
            local = parent_arrays['train_indices.npy'][patch_index]
            require(np.array_equal(local, patch['indices']), 'parent sample indices mismatch')
            rr, cc = patch['core_row'], patch['core_col']
            original.extend(((rr+local//64)*256+cc+local%64).tolist())
            patch_rows.append(patch_index)
            core_origins.append([rr, cc])
        ordered = ordered_ladder(valid, original, row['id'])
        core_counts = [int(valid[r:r+64, c:c+64].sum()) for r, c in CORE_GRID]
        tile_entries.append(dict(id=row['id'], region=row['region'], original_split='train', full_tile_index=i,
            offset=offset, count=len(ordered), valid_pixels=int(valid.sum()), input_pixels=int(input_mask.sum()),
            budget_counts={str(b): min(b, int(valid.sum())) for b in BUDGETS},
            orig512coords=original, original_patch_rows=patch_rows, original_core_origins=core_origins,
            core_valid_counts=core_counts))
        offset += len(ordered)
        if (i+1) % 50 == 0:
            print(json.dumps(dict(stage='full-train-inputs', completed_tiles=i+1, total_tiles=571)), flush=True)
    for array in (full_x, full_y, full_valid, full_mask):
        array.flush()
    features = allocate('train_features', np.float32, (offset, 45))
    targets = allocate('train_y', np.uint8, (offset,))
    regions = allocate('train_regions', np.int8, (offset,))
    indices = allocate('train_indices', np.int64, (offset,))
    from benchmark_core import local_stats
    for i, entry in enumerate(tile_entries):
        x, valid, mask = full_x[i], full_valid[i], full_mask[i]
        selected = ordered_ladder(valid, entry['orig512coords'], entry['id'])
        channels = list(x)
        for window in p['data']['context_windows']:
            for channel in x:
                mean, variance, _ = local_stats(channel, mask, window)
                channels.extend((mean, np.sqrt(np.maximum(variance, 0))))
        feature_map = np.stack(channels, axis=-1).astype(np.float32)
        values = feature_map.reshape(-1, 45)[selected]
        require(np.isfinite(values).all(), 'nonfinite supervision features')
        start, count = entry['offset'], entry['count']
        features[start:start+count] = values
        targets[start:start+count] = full_y[i].ravel()[selected]
        regions[start:start+count] = 0 if entry['region'] == 'east' else 1
        indices[start:start+count] = selected
        old_features = np.concatenate([parent_arrays['tree_train_features.npy'][j*256:(j+1)*256] for j in entry['original_patch_rows']])
        old_targets = np.concatenate([parent_arrays['train_targets.npy'][j] for j in entry['original_patch_rows']])
        require(np.array_equal(values[:512], old_features), 'original 512 features not exactly equal to parent')
        require(np.array_equal(targets[start:start+512], old_targets), 'original 512 labels not exactly equal to parent')
        for j, origin in zip(entry['original_patch_rows'], entry['original_core_origins']):
            core_id = CORE_GRID.index(tuple(origin))
            patch, _, _ = core_arrays(x, full_y[i], valid, core_id)
            require(np.array_equal(patch, parent_arrays['train_x.npy'][j]), 'parent neural patch input mismatch')
        if (i+1) % 50 == 0:
            print(json.dumps(dict(stage='nested-features', completed_tiles=i+1, total_tiles=571)), flush=True)
    for array in (features, targets, regions, indices):
        array.flush()
    validate_digest(sha(followup_path), FOLLOWUP_SHA256, 'followup changed during preparation')
    validate_digest(sha(mp), PARENT_MANIFEST_SHA256, 'parent manifest changed during preparation')
    helpers = ['prepare_supervision_cache.py', 'prepare_search_cache.py', 'run_attachment1.py', 'benchmark_core.py']
    manifest = dict(schema=1, status='prepared-not-training-admitted', followup_sha256=FOLLOWUP_SHA256,
        parent_protocol_sha256=FROZEN_PROTOCOL_SHA256, parent_manifest_sha256=PARENT_MANIFEST_SHA256,
        source_split_sha256=p['source_split_sha256'], training_ids=[r['id'] for r in rows], tiles=tile_entries,
        source_files=sources, parent_cache_dir=p['cache_dir'], development_reference=dict(
            cache_dir=p['cache_dir'], manifest_sha256=PARENT_MANIFEST_SHA256, copied=False),
        feature_columns=p['data']['feature_columns'], context_windows=p['data']['context_windows'],
        feature_mask='input_mask, never supervision-valid mask',
        sampling=dict(seed_key=followup['tree_training_point_ladder']['seed_key'],
            rng='NumPy default_rng(int(SHA256(UTF8(key)).hexdigest()[:16],16))',
            original_order='parent manifest patch order, then each patch index order',
            remaining_order='permutation of ascending remaining valid flat coordinates', budgets=list(BUDGETS)),
        cores=dict(grid=[list(c) for c in CORE_GRID], schedule_key='{seed}:supervision-core-order:{tile_id}',
            sparse_key='{seed}:supervision-core-points:{tile_id}:{epoch}:{core_id}',
            epoch_indexing='one-based, two distinct cores per epoch, repeat after eight epochs',
            empty_core_rule=followup['empty_core_rule']),
        helpers={name: sha(ROOT/'tools'/name) for name in helpers},
        files={f.name: sha(f) for f in sorted(cache.iterdir()) if f.is_file()},
        training_performed=False)
    (cache/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    totals = {str(b): sum(t['budget_counts'][str(b)] for t in tile_entries) for b in BUDGETS}
    summary = dict(status='prepared', training_tiles=571, parent_supervised_points=571*512,
        supervised_points_by_budget=totals,
        additional_points_by_budget={b: n-571*512 for b, n in totals.items()},
        all_valid_training_points=sum(t['valid_pixels'] for t in tile_entries),
        total_cores=571*16, empty_valid_cores=sum(c == 0 for t in tile_entries for c in t['core_valid_counts']),
        features_shape=list(features.shape), manifest_sha256=sha(cache/'manifest.json'),
        followup_sha256=FOLLOWUP_SHA256, training_performed=False)
    (cache.parent/'preparation-summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

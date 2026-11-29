"""Direct masked neighborhood verification, independent of local_stats/uniform_filter.

Reads only authorized train/val source tiles for input alignment, then uses explicit
numpy symmetric padding and neighborhood reductions at cached supervised points.
Does not evaluate predictions, select models, or load original-test/buffer rasters.
"""
from pathlib import Path
import argparse
import json
from collections import defaultdict
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, validate_digest, checked_path


def direct_features(x, mask, coordinates, windows=(3, 7, 15, 31)):
    require(x.shape == (5, 256, 256) and mask.shape == (256, 256), 'input shape')
    answer = np.empty((len(coordinates), 45), dtype=np.float64)
    for i, (r, c) in enumerate(coordinates):
        answer[i, :5] = x[:, r, c]
    column = 5
    for width in windows:
        radius = width//2
        # scipy's reflect is half-sample symmetric, corresponding to np.pad symmetric.
        padded_x = np.pad(np.asarray(x, dtype=np.float64), ((0, 0), (radius, radius), (radius, radius)), mode='symmetric')
        padded_mask = np.pad(mask, ((radius, radius), (radius, radius)), mode='symmetric')
        for i, (r, c) in enumerate(coordinates):
            support = padded_mask[r:r+width, c:c+width]
            require(support.any(), 'empty neighborhood support')
            values = padded_x[:, r:r+width, c:c+width][:, support]
            mean = values.mean(axis=1)
            variance = np.maximum(np.square(values).mean(axis=1)-mean*mean, 0.)
            for channel in range(5):
                answer[i, column+2*channel] = mean[channel]
                answer[i, column+2*channel+1] = np.sqrt(variance[channel])
        column += 10
    return answer


def verify_features(actual, expected):
    require(actual.shape == expected.shape and np.isfinite(actual).all(), 'context feature shape / finite')
    require(np.allclose(actual, expected, rtol=2e-5, atol=2e-6), 'context feature mismatch')
    return float(np.max(np.abs(actual.astype(np.float64)-expected)))


def choose_points(coords, count=8):
    coords = np.asarray(coords, dtype=np.int64)
    distance = np.min(np.column_stack((coords, 255-coords)), axis=1)
    boundary = np.flatnonzero(distance < 15)
    interior = np.flatnonzero(distance >= 15)
    if len(boundary) < count or len(interior) < count:
        return None
    # Prioritize the nearest edge; this includes actual reflection support where available.
    boundary = sorted(boundary.tolist(), key=lambda i: (int(distance[i]), int(coords[i, 0]), int(coords[i, 1])))[:count]
    interior = sorted(interior.tolist(), key=lambda i: (int(coords[i, 0]), int(coords[i, 1])))
    interior = [interior[i] for i in np.linspace(0, len(interior)-1, count, dtype=int)]
    return np.asarray(boundary+interior, dtype=np.int64)


def verify(root=ROOT):
    root = Path(root)
    pp = root/'search_protocol.json'
    validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
    p = json.loads(pp.read_text())
    sp = checked_path(root, p['source_split'])
    validate_digest(sha(sp), p['source_split_sha256'], 'source split')
    source = {r['id']: r for r in json.loads(sp.read_text())['tiles']}
    cache = checked_path(root, p['cache_dir'])
    mp = cache/'manifest.json'
    m = json.loads(mp.read_text())
    validate_digest(m['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'cache protocol')
    names = ('tree_train_features.npy', 'dev_features.npy', 'dev_indices.npy', 'train_indices.npy')
    for name in names:
        validate_digest(sha(cache/name), m['files'][name], 'cache '+name)
    train_features, dev_features, dev_indices, train_indices = [np.load(cache/n, mmap_mode='r', allow_pickle=False) for n in names]
    train_points = defaultdict(list)
    for patch_number, row in enumerate(m['train_patches']):
        require(row['id'] in source and source[row['id']]['split'] == 'train', 'non-train patch')
        ids = train_indices[patch_number]
        require(np.array_equal(ids, row['indices']), 'train sampling manifest mismatch')
        for j, flat in enumerate(ids):
            train_points[row['id']].append((row['core_row']+int(flat)//64,
                row['core_col']+int(flat)%64, patch_number*256+j))
    dev_positions = {r['id']: i for i, r in enumerate(m['dev_tiles'])}
    plans = []
    for role in ('train', 'val'):
        for region in ('east', 'west'):
            eligible = []
            population = train_points if role == 'train' else dev_positions
            for ident in sorted(population):
                row = source[ident]
                require(row['split'] == role, 'forbidden original-test or buffer source')
                if row['region'] != region:
                    continue
                if role == 'train':
                    pts = train_points[ident]
                    coords = np.array([q[:2] for q in pts], dtype=np.int64)
                    positions = np.array([q[2] for q in pts], dtype=np.int64)
                else:
                    flat = dev_indices[dev_positions[ident]]
                    coords = np.column_stack((flat//256, flat%256))
                    positions = np.arange(len(flat))
                selected = choose_points(coords)
                if selected is not None:
                    eligible.append((ident, coords[selected], positions[selected]))
            require(len(eligible) >= 3, 'insufficient real boundary/interior samples')
            chosen = np.linspace(0, len(eligible)-1, 3, dtype=int)
            plans.extend((role, region, *eligible[i]) for i in chosen)
    # Import only the raster alignment reader; never use preparation/statistic code.
    from run_attachment1 import read_tile
    records, mutated_example = [], None
    for role, region, ident, coords, positions in plans:
        row = source[ident]
        require(row['split'] in ('train', 'val'), 'forbidden raster role')
        for info in row['files'].values():
            validate_digest(sha(checked_path(root, info['path'])), info['sha256'], 'source tile')
        im, mask, _, valid, _, _, _ = read_tile(root, row)
        x = np.nan_to_num(im, nan=0.).astype(np.float32)/255.
        require(valid[coords[:, 0], coords[:, 1]].all(), 'selected cache point outside source domain')
        expected = direct_features(x, mask, coords, p['data']['context_windows'])
        if role == 'train':
            actual = np.asarray(train_features[positions])
        else:
            actual = np.asarray(dev_features[dev_positions[ident], positions])
            tilepath = cache/'devtiles'/f'{ident}.npz'
            validate_digest(sha(tilepath), m['files'][f'devtiles/{ident}.npz'], 'development tile')
            with np.load(tilepath, allow_pickle=False) as tile:
                require(np.array_equal(x, tile['x']) and np.array_equal(mask, tile['input_mask']), 'source/cache input alignment')
        max_error = verify_features(actual, expected)
        if mutated_example is None:
            corrupted = actual.copy()
            corrupted[0, 5] += .05
            try:
                verify_features(corrupted, expected)
            except ValueError as exc:
                mutated_example = dict(status='rejected', mutation='add 0.05 to one cached context-mean feature in memory',
                    tile=ident, feature_column=5, error=str(exc), files_modified=False)
            else:
                raise ValueError('context corruption counterexample was not detected')
        distance = np.min(np.column_stack((coords, 255-coords)), axis=1)
        records.append(dict(id=ident, role=role, region=region, coordinates=coords.tolist(),
            checked_points=len(coords), boundary_points=int((distance < 15).sum()),
            interior_points=int((distance >= 15).sum()),
            reflected_neighborhood_points={str(w): int((distance < w//2).sum()) for w in p['data']['context_windows']},
            max_absolute_feature_error=max_error))
    return dict(status='passed', protocol_sha256=FROZEN_PROTOCOL_SHA256,
        cache_manifest_sha256=sha(mp), verifier_sha256=sha(Path(__file__)),
        method='direct masked float64 neighborhood reductions with np.pad symmetric; no local_stats/uniform_filter',
        relative_tolerance=2e-5, absolute_tolerance=2e-6,
        selected_tiles=len(records), checked_points=sum(r['checked_points'] for r in records),
        context_columns_per_point=40, source_roles=['train', 'val'], original_test_read=False,
        records=records, mutation_counterexample=mutated_example,
        limitations=['Deterministic spot-check of 3 tiles per region and role, not exhaustive checking of every cached feature.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/attachment1-search/context-verification.json')
    args = parser.parse_args()
    try:
        require(not args.output.exists(), 'refuse to overwrite context receipt')
        result = verify()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
        print(json.dumps({k: v for k, v in result.items() if k not in ('records', 'limitations')}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

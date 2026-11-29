"""Admission-bound supervision tree instrument. No fitting in verify-input mode.

train opens only the three follow-up flat training arrays; predict opens only the
parent development feature array. Training matrices are filled tile by tile into
one contiguous float32 allocation for each domain, without global fancy indexing.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import re
import time
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, checked_path, validate_digest
from prepare_supervision_cache import FOLLOWUP_SHA256, PARENT_MANIFEST_SHA256

BUDGETS = (2048, 8192, 32768)
CHECKPOINTS = (100, 400, 1600, 3200)


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def helpers():
    return {name: sha(ROOT/'tools'/name) for name in (
        'run_supervision_tree.py', 'prepare_supervision_cache.py', 'verify_supervision_cache.py', 'search_protocol_checker.py')}


def metadata():
    pp, fp = ROOT/'search_protocol.json', ROOT/'search_supervision_followup.json'
    validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
    validate_digest(sha(fp), FOLLOWUP_SHA256, 'followup')
    p, f = json.loads(pp.read_text()), json.loads(fp.read_text())
    require(f['parent_protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and
            f['tree_training_point_ladder']['budgets_per_tile'] == list(BUDGETS) and
            f['tree_training_point_ladder']['checkpoints'] == list(CHECKPOINTS), 'supervision protocol mismatch')
    parent, cache = checked_path(ROOT, p['cache_dir']), checked_path(ROOT, f['cache_dir'])
    parent_path, new_path = parent/'manifest.json', cache/'manifest.json'
    validate_digest(sha(parent_path), PARENT_MANIFEST_SHA256, 'parent manifest')
    old, new = json.loads(parent_path.read_text()), json.loads(new_path.read_text())
    require(old['protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and new['parent_protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and
            new['followup_sha256'] == FOLLOWUP_SHA256 and new['parent_manifest_sha256'] == PARENT_MANIFEST_SHA256,
            'cache protocol provenance mismatch')
    require(new['training_ids'] == old['train_ids'] and len(new['training_ids']) == 571 and len(set(new['training_ids'])) == 571,
            'original training population changed')
    require([r['id'] for r in new['tiles']] == old['train_ids'] and all(r['original_split'] == 'train' for r in new['tiles']),
            'nontraining/duplicate/misordered cache tile')
    for name, digest in new['helpers'].items():
        validate_digest(sha(checked_path(ROOT/'tools', name)), digest, 'preparation helper')
    verification_path = cache.parent/'verification.json'
    verification = json.loads(verification_path.read_text())
    require(verification['status'] == 'passed' and verification['cache_manifest_sha256'] == sha(new_path) and
            verification['followup_sha256'] == FOLLOWUP_SHA256 and verification['parent_manifest_sha256'] == PARENT_MANIFEST_SHA256,
            'independent cache verification missing/stale')
    validate_digest(verification['verifier_sha256'], sha(ROOT/'tools/verify_supervision_cache.py'), 'independent verifier source')
    binding = dict(parent_protocol_sha256=FROZEN_PROTOCOL_SHA256, followup_protocol_sha256=FOLLOWUP_SHA256,
        parent_manifest_sha256=PARENT_MANIFEST_SHA256, followup_manifest_sha256=sha(new_path),
        cache_verification_sha256=sha(verification_path), script_hashes=helpers())
    return p, f, old, new, binding


def native_parent(p, parent_id):
    require('@' not in parent_id, 'parent_config_id must omit checkpoint suffix')
    bases = {c['id']: c for c in p['tree']['configurations']}
    if parent_id in bases:
        return bases[parent_id]
    for features in p['data']['feature_columns']:
        for domain in ('pooled', 'experts'):
            for weight in (1, 2):
                expected = f'tree-ext-l511-{features}-{domain}-n{weight}'
                if parent_id == expected:
                    return dict(id=expected, features=features, domain=domain, negative_weight=weight,
                                leaves=p['extensions']['tree']['leaves'])
    raise ValueError('parent must be a declared native tree configuration')


def validate_admission(admission, p, binding, config_id, budget, selection=None):
    require(admission.get('status') == 'admitted' and admission.get('outer_scores_read') is False,
            'missing admission / outer scores used')
    for key in ('parent_protocol_sha256', 'followup_protocol_sha256', 'parent_manifest_sha256', 'followup_manifest_sha256'):
        require(admission.get(key) == binding[key], 'admission fingerprint mismatch: '+key)
    require(isinstance(admission.get('selection_sha256'), str) and re.fullmatch('[0-9a-f]{64}', admission['selection_sha256']),
            'invalid selection fingerprint')
    require(budget in BUDGETS, 'undeclared budget; all-valid requires a separate future instrument')
    configurations = admission['configurations']
    require(len({c['id'] for c in configurations}) == len(configurations), 'duplicate admitted configuration id')
    for cfg in configurations:
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', cfg['id']) is not None, 'unsafe configuration id')
        parent = native_parent(p, cfg['parent_config_id'])
        for field in ('features', 'domain', 'leaves', 'negative_weight'):
            require(cfg[field] == parent[field], 'admitted configuration changes parent '+field)
        require(cfg['checkpoints'] == list(CHECKPOINTS) and cfg['budgets'] == list(BUDGETS), 'undeclared checkpoint/budget ladder')
        branches = cfg['originating_branches']
        require(isinstance(branches, list) and branches and len(branches) == len(set(branches)) and
                all(b in ('0', '1', '2', 'final') for b in branches), 'invalid originating branches')
        if selection is not None:
            for branch in branches:
                require(branch in selection['branches'], 'admission branch missing from inner selection')
                rank = selection['branches'][branch]['ranking']
                feasible_native = [r for r in rank if r['feasible'] and
                    r['model_id'].startswith('tree-') and not r['model_id'].startswith('tree-ensemble')]
                require(feasible_native, 'inner branch has no feasible native tree')
                chosen_parent = feasible_native[0]['model_id'].rsplit('@', 1)[0]
                native_parent(p, chosen_parent)
                require(chosen_parent == cfg['parent_config_id'], 'configuration is not branch highest-ranked feasible native tree')
    matches = [c for c in configurations if c['id'] == config_id]
    require(len(matches) == 1, 'requested configuration not admitted')
    return matches[0]


def admission_for(path, p, binding, config_id, budget):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT.resolve()), 'admission outside workspace')
    admission = json.loads(path.read_text())
    require('selection_path' in admission, 'admission needs selection_path to verify its selection_sha256')
    selected_path = Path(admission['selection_path'])
    selected_path = selected_path.resolve() if selected_path.is_absolute() else checked_path(ROOT, str(selected_path))
    require(selected_path.is_relative_to(ROOT.resolve()), 'selection outside workspace')
    validate_digest(sha(selected_path), admission['selection_sha256'], 'admitted selection')
    selection = json.loads(selected_path.read_text())
    require(selection['status'] == 'complete' and selection['scope'] == 'inner-selection-only' and
            selection['outer_metrics_emitted'] is False, 'selection is not inner-only')
    require(selection['protocol_sha256'] == binding['parent_protocol_sha256'] and
            selection['manifest_sha256'] == binding['parent_manifest_sha256'], 'selection data binding mismatch')
    cfg = validate_admission(admission, p, binding, config_id, budget, selection)
    result = dict(binding, admission_sha256=sha(path), admission_path=str(path.relative_to(ROOT)),
                  selection_sha256=sha(selected_path), selection_path=str(selected_path.relative_to(ROOT)))
    return cfg, result


def checked_array(cache, manifest, name, allowed):
    require(name in allowed, 'array outside command read allow-list')
    path = cache/name
    validate_digest(sha(path), manifest['files'][name], 'cache '+name)
    return np.load(path, mmap_mode='r', allow_pickle=False)


def tile_slices(manifest, budget, domain):
    require(budget in BUDGETS, 'undeclared budget')
    require(domain in ('pooled', 'east', 'west'), 'invalid training domain')
    result, offset = [], 0
    ids = set()
    for row in manifest['tiles']:
        require(row['id'] not in ids and row['original_split'] == 'train' and row['region'] in ('east', 'west'), 'invalid train tile identity')
        ids.add(row['id'])
        require(row['offset'] == offset and row['count'] == min(32768, row['valid_pixels']) and row['count'] >= 512,
                'training offset/count mismatch')
        require(len(row['orig512coords']) == 512 and len(set(row['orig512coords'])) == 512, 'original 512 prefix invalid')
        require(row['budget_counts'] == {str(b): min(b, row['valid_pixels']) for b in BUDGETS}, 'budget count mismatch')
        count = min(budget, row['count'])
        if domain == 'pooled' or row['region'] == domain:
            result.append((row, row['offset'], count))
        offset += row['count']
    require(result, 'empty admitted training domain')
    return result


def load_arrays(cache, manifest):
    allowed = ('train_features.npy', 'train_y.npy', 'train_regions.npy')
    features, y, regions = [checked_array(cache, manifest, name, allowed) for name in allowed]
    n = sum(r['count'] for r in manifest['tiles'])
    require(features.shape == (n, 45) and features.dtype == np.float32, 'training feature shape/type')
    require(y.shape == regions.shape == (n,) and y.dtype == np.uint8 and regions.dtype == np.int8, 'training label/region shape/type')
    return features, y, regions


def domain_matrix(arrays, manifest, budget, domain, columns, negative_weight):
    require(columns == list(range(len(columns))) and len(columns) in (5, 25, 45), 'feature columns must be a declared prefix')
    require(negative_weight in (1, 2), 'unregistered negative-class weight')
    pieces = tile_slices(manifest, budget, domain)
    n = sum(count for _, _, count in pieces)
    # Exactly one final X allocation; each source tile slice is a view. No global
    # row index vector, X[allrows], or X[allrows][:,columns] temporary is built.
    x = np.empty((n, len(columns)), dtype=np.float32, order='C')
    labels = np.empty(n, dtype=np.uint8)
    weights = np.empty(n, dtype=np.float32)
    features, targets, regions = arrays
    cursor, counts, tile_counts, identities = 0, {'east': 0, 'west': 0}, {'east': 0, 'west': 0}, []
    for row, offset, count in pieces:
        end = offset+count
        values = features[offset:end, :len(columns)]
        yy = targets[offset:end]
        require(np.isfinite(values).all() and np.isin(yy, [0, 1]).all(), 'invalid training values')
        require((regions[offset:end] == (0 if row['region'] == 'east' else 1)).all(), 'training region/domain mismatch')
        x[cursor:cursor+count] = values
        labels[cursor:cursor+count] = yy
        weights[cursor:cursor+count] = np.where(yy == 1, 1., negative_weight)
        cursor += count
        counts[row['region']] += count
        tile_counts[row['region']] += 1
        identities.append(dict(id=row['id'], offset=offset, count=count, original_prefix_retained=512))
    require(cursor == n and x.flags.c_contiguous, 'training fill count/contiguity mismatch')
    digest = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    statistics = dict(budget=budget, domain=domain, train_pixels=n, tile_count=len(pieces),
        region_point_counts=counts, region_tile_counts=tile_counts, positive_pixels=int((labels == 1).sum()),
        negative_pixels=int((labels == 0).sum()), original_prefix_points=512*len(pieces),
        ordered_slice_sha256=digest, feature_columns=columns, x_bytes=int(x.nbytes),
        loader='single contiguous float32 X populated by tile-prefix slice copies')
    return x, labels, weights, statistics


def train(args):
    import lightgbm as lgb
    p, f, old, new, binding = metadata()
    cfg, binding = admission_for(args.admission, p, binding, args.config, args.budget)
    cache = checked_path(ROOT, f['cache_dir'])
    out = checked_path(ROOT, f['output_dir'])/'tree'/f'{cfg["id"]}-b{args.budget}'
    require(not out.exists(), 'refuse to overwrite existing training run')
    out.mkdir(parents=True)
    record = dict(status='running', config=cfg, budget=args.budget, originating_branches=cfg['originating_branches'],
        binding=binding, training_arrays={name: new['files'][name] for name in ('train_features.npy', 'train_y.npy', 'train_regions.npy')},
        models={}, domain_statistics={}, checkpoints=list(CHECKPOINTS), seed=p['tree']['seed'],
        threads=4, learning_rate=p['tree']['learning_rate'], min_child_samples=p['tree']['min_child_samples'],
        no_early_stopping=True, class_resampling=False, development_arrays_read=False, lightgbm=lgb.__version__)
    save(out/'training.json', record)
    started = time.perf_counter()
    try:
        arrays = load_arrays(cache, new)
        columns = p['data']['feature_columns'][cfg['features']]
        for domain in (('pooled',) if cfg['domain'] == 'pooled' else ('east', 'west')):
            x, labels, weights, stats = domain_matrix(arrays, new, args.budget, domain, columns, cfg['negative_weight'])
            model = lgb.LGBMClassifier(n_estimators=3200, num_leaves=cfg['leaves'], learning_rate=p['tree']['learning_rate'],
                min_child_samples=p['tree']['min_child_samples'], random_state=p['tree']['seed'], n_jobs=4,
                deterministic=True, force_col_wise=True, verbosity=-1, subsample=1., subsample_freq=0, colsample_bytree=1.)
            model.fit(x, labels, sample_weight=weights)
            booster = model.booster_
            require(booster.current_iteration() >= max(CHECKPOINTS), 'trajectory ended before declared checkpoints')
            booster.free_dataset()
            del x, labels, weights, model
            gc.collect()
            path = out/(domain+'.txt')
            booster.save_model(str(path))
            record['models'][domain] = dict(file=path.name, sha256=sha(path), actual_rounds=booster.current_iteration(),
                checkpoint_iterations=list(CHECKPOINTS), train_pixels=stats['train_pixels'])
            record['domain_statistics'][domain] = stats
            del booster
            gc.collect()
        require(helpers() == binding['script_hashes'], 'training helper changed during fit')
        validate_digest(sha(args.admission), binding['admission_sha256'], 'admission changed during fit')
        record.update(status='trained', training_seconds=time.perf_counter()-started)
        save(out/'training.json', record)
    except Exception as exc:
        record.update(status='failed', error=str(exc), training_seconds=time.perf_counter()-started)
        save(out/'training.json', record)
        raise
    print(json.dumps(dict(status='trained', config=args.config, budget=args.budget, training_seconds=record['training_seconds'])))


def predict(args):
    import lightgbm as lgb
    p, f, old, new, binding = metadata()
    cfg, binding = admission_for(args.admission, p, binding, args.config, args.budget)
    out = checked_path(ROOT, f['output_dir'])/'tree'/f'{cfg["id"]}-b{args.budget}'
    training_path = out/'training.json'
    record = json.loads(training_path.read_text())
    require(record['status'] == 'trained' and record['binding'] == binding and record['config'] == cfg and
            record['budget'] == args.budget and record['originating_branches'] == cfg['originating_branches'], 'training/prediction binding mismatch')
    receipt = out/'predictions.json'
    require(not receipt.exists() and all(not (out/f'sample_probs-{n}.npy').exists() for n in CHECKPOINTS), 'refuse to overwrite predictions')
    parent = checked_path(ROOT, p['cache_dir'])
    features = checked_array(parent, old, 'dev_features.npy', ('dev_features.npy',))
    require(features.shape == (146, 2048, 45) and features.dtype == np.float32, 'development feature shape/type')
    columns = p['data']['feature_columns'][cfg['features']]
    domains = ('pooled',) if cfg['domain'] == 'pooled' else ('east', 'west')
    require(set(record['models']) == set(domains), 'trained expert population mismatch')
    models = {}
    for domain in domains:
        info = record['models'][domain]
        path = checked_path(out, info['file'])
        validate_digest(sha(path), info['sha256'], 'trained model')
        booster = lgb.Booster(model_file=str(path))
        require(booster.num_feature() == len(columns) and booster.current_iteration() == info['actual_rounds'] and
                booster.current_iteration() >= 3200 and int(booster.params['seed']) == p['tree']['seed'], 'trained tree checkpoint/seed/dimension mismatch')
        models[domain] = booster
    started, scores = time.perf_counter(), {}
    for checkpoint in CHECKPOINTS:
        output = np.empty((146, 2048), dtype=np.float32)
        for i, tile in enumerate(old['dev_tiles']):
            domain = 'pooled' if cfg['domain'] == 'pooled' else tile['region']
            values = np.array(features[i, :, :len(columns)], copy=True, order='C')
            require(np.isfinite(values).all(), 'nonfinite prediction input')
            output[i] = models[domain].predict(values, num_iteration=checkpoint, num_threads=4).astype(np.float32)
        require(np.isfinite(output).all() and ((output >= 0) & (output <= 1)).all(), 'invalid probabilities')
        path = out/f'sample_probs-{checkpoint}.npy'
        with path.open('xb') as stream:
            np.save(stream, output, allow_pickle=False)
        scores[str(checkpoint)] = dict(file=path.name, sha256=sha(path))
    save(receipt, dict(status='complete', config_id=cfg['id'], budget=args.budget, originating_branches=cfg['originating_branches'],
        binding=binding, training_sha256=sha(training_path), scores=scores, labels_read=False, area_read=False,
        tile_ids=[r['id'] for r in old['dev_tiles']], prediction_input_sha256=old['files']['dev_features.npy'],
        prediction_seconds=time.perf_counter()-started))
    print(json.dumps(dict(status='predicted', config=args.config, budget=args.budget, labels_read=False)))


def verify_input(output):
    p, f, old, new, binding = metadata()
    cache, parent = checked_path(ROOT, f['cache_dir']), checked_path(ROOT, p['cache_dir'])
    features, labels, regions = load_arrays(cache, new)
    indices = checked_array(cache, new, 'train_indices.npy', ('train_indices.npy',))
    old_allowed = ('tree_train_features.npy', 'train_targets.npy', 'train_indices.npy')
    old_features, old_y, old_indices = [checked_array(parent, old, name, old_allowed) for name in old_allowed]
    for row in new['tiles']:
        start, count = row['offset'], row['count']
        require(np.array_equal(indices[start:start+512], row['orig512coords']), 'loader original prefix coordinates changed')
        j, k = row['original_patch_rows']
        require(np.array_equal(features[start:start+256], old_features[j*256:(j+1)*256]) and
                np.array_equal(features[start+256:start+512], old_features[k*256:(k+1)*256]) and
                np.array_equal(labels[start:start+256], old_y[j]) and np.array_equal(labels[start+256:start+512], old_y[k]),
                'loader original point features/labels changed')
        for patch_id, origin, prefix in zip((j, k), row['original_core_origins'], (0, 256)):
            local = old_indices[patch_id]
            expected = (origin[0]+local//64)*256+origin[1]+local%64
            require(np.array_equal(indices[start+prefix:start+prefix+256], expected), 'loader parent local/global coordinate mismatch')
        require((regions[start:start+count] == (0 if row['region'] == 'east' else 1)).all(), 'loader region identity changed')
        for budget in BUDGETS:
            n = min(budget, count)
            positions = [start, start+511, start+n-1]
            require(np.isfinite(features[positions]).all() and np.isin(labels[positions], [0, 1]).all(), 'loader sampled values invalid')
    totals = {}
    for budget in BUDGETS:
        totals[str(budget)] = {}
        for domain in ('pooled', 'east', 'west'):
            pieces = tile_slices(new, budget, domain)
            totals[str(budget)][domain] = dict(tiles=len(pieces), points=sum(n for _, _, n in pieces), original_prefix_points=512*len(pieces))
    result = dict(status='passed', binding=binding, training_tiles=571, parent_prefix_points=292352,
        budgets=totals, full_training_matrix_allocated=False, source_arrays='followup train arrays and parent train arrays only',
        development_arrays_read=False, training_performed=False, admission_granted=False)
    require(not output.exists(), 'refuse to overwrite tree input verification')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'predict', 'verify-input'))
    parser.add_argument('--admission', type=Path)
    parser.add_argument('--config')
    parser.add_argument('--budget', type=int, choices=BUDGETS)
    for budget in BUDGETS:
        parser.add_argument(f'--budget{budget}', dest='budget', action='store_const', const=budget)
    parser.add_argument('--output', type=Path, default=ROOT/'results/attachment1-search/supervision/tree-input-verification.json')
    args = parser.parse_args()
    try:
        if args.action == 'verify-input':
            verify_input(args.output)
        else:
            require(args.admission is not None and args.config is not None and args.budget is not None,
                    'train/predict require --admission, --config and --budget')
            (train if args.action == 'train' else predict)(args)
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

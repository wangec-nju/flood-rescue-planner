"""Independently recompute fixed predictions for every sealed base-bank candidate.

Input-only audit: no labels, targets, y arrays, masks or evaluation metrics are read.
Supports exactly 108 tree checkpoints or the complete 153 base checkpoints, with
all three neural seeds checked before their ensemble. Reuses model definitions,
not either runner's prediction function. --self-test uses only synthetic arrays.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from search_protocol_checker import (ROOT, FROZEN_PROTOCOL_SHA256, require, sha,
    validate_digest, validate_protocol, checked_path, validate_development)

TOLERANCE = 1e-6


def compare_probabilities(actual, expected, description):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and actual.size > 0, description+': probability shape mismatch')
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), description+': nonfinite probability')
    require(((actual >= 0) & (actual <= 1)).all() and ((expected >= 0) & (expected <= 1)).all(),
            description+': out-of-range probability')
    error = float(np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64))))
    require(error <= TOLERANCE, description+': recomputed probability mismatch')
    return error


def candidate_set(protocol, scope):
    require(scope in ('tree_family', 'complete_base_bank'), 'unsupported bank scope')
    families = ('tree',) if scope == 'tree_family' else ('tree', 'neural')
    return {f'{cfg["id"]}@{checkpoint}' for family in families
            for cfg in protocol[family]['configurations'] for checkpoint in cfg['checkpoints']}


def validate_sealed_population(bank, protocol):
    require(bank.get('status') == 'sealed', 'unsealed or partial bank cannot be verified')
    expected = candidate_set(protocol, bank.get('scope'))
    declared = bank['expected_candidate_ids']
    require(len(declared) == len(set(declared)) and set(declared) == set(bank['scores']) == expected,
            'bank must contain exactly complete declared base population; extensions unsupported')
    return expected


def fixed_plan(entries, tiles_per_region, points_per_tile):
    result = []
    for region in ('east', 'west'):
        members = sorted([i for i, r in enumerate(entries) if r['region'] == region], key=lambda i: entries[i]['id'])
        require(len(members) >= tiles_per_region, 'insufficient development tile coverage')
        chosen = [members[0]] if tiles_per_region == 1 else [members[0], members[-1]]
        positions = np.linspace(0, 2047, points_per_tile, dtype=np.int64)
        require(len(np.unique(positions)) == points_per_tile, 'duplicate verification positions')
        result.extend((i, positions) for i in chosen)
    return result


def directly_forward_points(model, architecture, x, flat_indices):
    """Use independent core crops, never the runner's full-tile inference helper."""
    import torch
    require(x.shape == (5, 256, 256) and x.dtype == np.float32 and np.isfinite(x).all(), 'invalid neural input')
    flat = np.asarray(flat_indices, dtype=np.int64)
    require(flat.ndim == 1 and ((flat >= 0) & (flat < 65536)).all(), 'invalid neural coordinate')
    with torch.inference_mode():
        if architecture == 'pixel_mlp_wide':
            inputs = torch.from_numpy(x.reshape(5, -1)[:, flat].copy()).unsqueeze(0).unsqueeze(2)
            return torch.sigmoid(model(inputs)[0, 0, 0]).numpy()
        rows, cols = flat//256, flat%256
        origins = sorted({(int(r//64)*64, int(c//64)*64) for r, c in zip(rows, cols)})
        padded = np.pad(x, ((0, 0), (32, 32), (32, 32)), mode='reflect')
        patches = np.stack([padded[:, r:r+128, c:c+128] for r, c in origins])
        output = torch.sigmoid(model(torch.from_numpy(patches))).numpy()
        result = np.empty(len(flat), dtype=np.float32)
        for j, (rr, cc) in enumerate(origins):
            selected = (rows//64 == rr//64) & (cols//64 == cc//64)
            result[selected] = output[j, 0, 32+rows[selected]-rr, 32+cols[selected]-cc]
        return result


class Verifier:
    def __init__(self, root, bank_path):
        self.root = Path(root).resolve()
        self.bank_path = Path(bank_path).resolve()
        pp = self.root/'search_protocol.json'
        validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
        self.protocol = json.loads(pp.read_text())
        validate_protocol(self.protocol)
        self.bank = json.loads(self.bank_path.read_text())
        self.bank_sha = sha(self.bank_path)
        self.expected = validate_sealed_population(self.bank, self.protocol)
        validate_digest(self.bank['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'bank protocol')
        self.cache = checked_path(self.root, self.protocol['cache_dir'])
        self.manifest_path = self.cache/'manifest.json'
        self.manifest_sha = sha(self.manifest_path)
        validate_digest(self.bank['manifest_sha256'], self.manifest_sha, 'bank manifest')
        self.manifest = json.loads(self.manifest_path.read_text())
        validate_digest(self.manifest['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'cache protocol')
        validate_digest(self.manifest['source_split_sha256'], self.protocol['source_split_sha256'], 'cache source split')
        source = checked_path(self.root, self.protocol['source_split'])
        validate_digest(sha(source), self.protocol['source_split_sha256'], 'source split')
        self.entries = self.manifest['dev_tiles']
        validate_development(json.loads(source.read_text()), self.entries)
        self.files = {}
        self.loaded_x = {}
        self.indices = self.cache_array('dev_indices.npy')
        require(self.indices.shape == (146, 2048) and self.indices.dtype == np.int64, 'development index shape/type')
        require(((self.indices >= 0) & (self.indices < 65536)).all(), 'development index out of range')
        self.features = self.cache_array('dev_features.npy')
        require(self.features.shape == (146, 2048, 45) and self.features.dtype == np.float32, 'development feature shape/type')
        self.tree_plan = fixed_plan(self.entries, 2, 32)
        self.neural_plan = fixed_plan(self.entries, 1, 16)
        self.tree_configs = {c['id']: c for c in self.protocol['tree']['configurations']}
        self.neural_configs = {c['id']: c for c in self.protocol['neural']['configurations']}
        for relative, digest in self.bank.get('sources', {}).items():
            # Bank sources are JSON receipts, never raster data or label arrays.
            path = checked_path(self.root, relative)
            require(path.suffix == '.json', 'bank source must be a JSON receipt')
            self.record_file(path, digest)
        if 'sealer_sha256' in self.bank:
            self.record_file(self.root/'tools/seal_search_bank.py', self.bank['sealer_sha256'])

    def record_file(self, path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(self.root), 'artifact escapes workspace')
        digest = sha(path)
        if expected is not None:
            validate_digest(digest, expected, str(path.name))
        self.files[str(path.relative_to(self.root))] = digest
        return digest

    def cache_array(self, name):
        require(name in ('dev_indices.npy', 'dev_features.npy'), 'forbidden cache array access')
        path = self.cache/name
        self.record_file(path, self.manifest['files'][name])
        return np.load(path, mmap_mode='r', allow_pickle=False)

    def input_x(self, tile_index):
        if tile_index not in self.loaded_x:
            relative = f'devtiles/{self.entries[tile_index]["id"]}.npz'
            path = self.cache/relative
            self.record_file(path, self.manifest['files'][relative])
            with np.load(path, allow_pickle=False) as archive:
                x = archive['x']  # Never access y, labels, area, valid or input_mask.
            require(x.shape == (5, 256, 256) and x.dtype == np.float32 and np.isfinite(x).all(), 'bad x tile')
            self.loaded_x[tile_index] = x
        return self.loaded_x[tile_index]

    def read_record(self, path):
        self.record_file(path)
        return json.loads(Path(path).read_text())

    def scores(self, path, digest):
        self.record_file(path, digest)
        result = np.load(path, mmap_mode='r', allow_pickle=False)
        require(result.shape == (146, 2048) and result.dtype == np.float32, 'probability array shape/type')
        return result

    def binding(self, record):
        validate_digest(record['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'model protocol')
        validate_digest(record['manifest_sha256'], self.manifest_sha, 'model manifest')

    def tree(self, ident):
        import lightgbm as lgb
        info = self.bank['scores'][ident]
        config_id, checkpoint = ident.rsplit('@', 1)
        checkpoint = int(checkpoint)
        cfg = self.tree_configs[config_id]
        require(info['family'] == 'tree' and info['config_id'] == config_id and info['checkpoint'] == checkpoint,
                'tree bank identity mismatch')
        root = checked_path(self.root, self.protocol['output_dir'])/'tree'/config_id
        training_path, prediction_path = root/'training.json', root/'predictions.json'
        require(all(str(path.relative_to(self.root)) in self.bank['sources'] for path in (training_path, prediction_path)),
                'tree receipts not pinned in sealed bank')
        training, receipt = self.read_record(training_path), self.read_record(prediction_path)
        self.binding(training)
        self.binding(receipt)
        require(training['status'] == 'trained' and receipt['status'] == 'complete' and training['config'] == cfg,
                'tree training metadata mismatch')
        require(receipt['config_id'] == config_id and receipt['labels_read'] is False, 'tree prediction metadata mismatch')
        validate_digest(receipt['training_sha256'], sha(training_path), 'tree training receipt')
        script = self.root/'tools/run_search_tree.py'
        self.record_file(script, training['script_sha256'])
        validate_digest(receipt['script_sha256'], training['script_sha256'], 'tree prediction script')
        score_path = checked_path(self.root, info['path'])
        expected_path = checked_path(root, receipt['scores'][str(checkpoint)]['file'])
        require(score_path == expected_path, 'tree score path mismatch')
        validate_digest(info['sha256'], receipt['scores'][str(checkpoint)]['sha256'], 'tree score binding')
        scores = self.scores(score_path, info['sha256'])
        domains = ['pooled'] if cfg['domain'] == 'pooled' else ['east', 'west']
        require(set(training['models']) == set(domains), 'tree model domain mismatch')
        models, model_files = {}, []
        for domain in domains:
            model_info = training['models'][domain]
            model_path = checked_path(root, model_info['file'])
            self.record_file(model_path, model_info['sha256'])
            booster = lgb.Booster(model_file=str(model_path))
            require(booster.current_iteration() == model_info['actual_rounds'] and booster.current_iteration() >= checkpoint,
                    'tree checkpoint exceeds actual fitted iterations')
            require(int(booster.params['seed']) == self.protocol['tree']['seed'], 'tree seed mismatch')
            require(int(booster.params['num_leaves']) == cfg['leaves'], 'tree leaf configuration mismatch')
            require(booster.num_feature() == len(self.protocol['data']['feature_columns'][cfg['features']]),
                    'tree feature dimension mismatch')
            models[domain] = booster
            model_files.append(str(model_path.relative_to(self.root)))
        columns = self.protocol['data']['feature_columns'][cfg['features']]
        errors, points = [], []
        for i, positions in self.tree_plan:
            x = self.input_x(i)
            flat = self.indices[i, positions]
            features = np.asarray(self.features[i, positions][:, columns], order='C')
            require(np.isfinite(features).all(), 'nonfinite tree inputs')
            require(np.array_equal(self.features[i, positions, :5], x.reshape(5, -1)[:, flat].T), 'tree input/coordinate alignment')
            domain = 'pooled' if cfg['domain'] == 'pooled' else self.entries[i]['region']
            actual = models[domain].predict(features, num_iteration=checkpoint, num_threads=2).astype(np.float32)
            errors.append(compare_probabilities(scores[i, positions], actual, ident))
            points.append(dict(tile_id=self.entries[i]['id'], region=self.entries[i]['region'],
                sample_positions=positions.tolist(), flat_coordinates=flat.tolist(), max_error=errors[-1]))
        return dict(candidate_id=ident, family='tree', seed=self.protocol['tree']['seed'], checkpoint=checkpoint,
                    checked_points=sum(len(v) for _, v in self.tree_plan), max_error=max(errors),
                    model_files=model_files, score_file=str(score_path.relative_to(self.root)), samples=points)

    def neural_seed(self, cfg, checkpoint, component):
        import torch
        from structure_models import make_model
        seed = component['seed']
        require(seed in cfg['seeds'], 'unregistered neural seed')
        root = checked_path(self.root, self.protocol['output_dir'])/'neural'/f'{cfg["id"]}-s{seed}'
        run = self.read_record(root/'run.json')
        require(str((root/f'prediction-{checkpoint}.json').relative_to(self.root)) in self.bank['sources'],
                'neural prediction receipt not pinned in sealed bank')
        receipt = self.read_record(root/f'prediction-{checkpoint}.json')
        require(run['status'] == 'complete' and run['final_epoch'] == 64 and run['seed'] == seed and run['configuration'] == cfg,
                'neural run identity mismatch')
        self.binding(run['binding'])
        validate_digest(receipt['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'neural prediction protocol')
        require(receipt['tile_ids'] == [r['id'] for r in self.entries] and receipt['metrics_computed'] is False,
                'neural tile order/metadata mismatch')
        model_path = root/f'checkpoint-{checkpoint}.pt'
        self.record_file(model_path, receipt['checkpoint_sha256'])
        saved = torch.load(model_path, map_location='cpu', weights_only=True)
        require(saved['seed'] == seed and saved['epoch'] == checkpoint and saved['configuration'] == cfg,
                'neural checkpoint seed/epoch/config mismatch')
        self.binding(saved['binding'])
        require(saved['binding'] == run['binding'], 'neural checkpoint/run binding mismatch')
        scripts = saved['binding']['script_hashes']
        require(set(scripts) == {'search_neural_models.py', 'run_search_neural.py', 'structure_models.py'},
                'neural architecture script population mismatch')
        require(receipt['script_hashes'] == scripts, 'neural prediction script mismatch')
        for name, digest in scripts.items():
            self.record_file(self.root/'tools'/name, digest)
        # Compare recorded hashes only: do not open any training label/target array.
        require(saved['binding']['training_hashes'] == {n: self.manifest['files'][n] for n in
                ('train_x.npy', 'train_targets.npy', 'train_indices.npy')}, 'neural training cache binding mismatch')
        scheduler = saved['scheduler']
        require(scheduler['cycle_start'] == 0 and scheduler['cycle_length'] == 64 and
                scheduler['completed_cycle_epoch'] == checkpoint and scheduler['recipe'] == cfg['recipe'],
                'neural checkpoint scheduler identity mismatch')
        score_path = checked_path(self.root, component['path'])
        require(score_path == root/f'sample_probs-{checkpoint}.npy', 'neural score path mismatch')
        validate_digest(component['sha256'], receipt['probabilities_sha256'], 'neural score binding')
        scores = self.scores(score_path, component['sha256'])
        model = make_model(cfg['architecture'], seed).eval()
        model.load_state_dict(saved['model'], strict=True)
        errors, recomputed, stored = [], [], []
        for i, positions in self.neural_plan:
            direct = directly_forward_points(model, cfg['architecture'], self.input_x(i), self.indices[i, positions])
            reference = np.asarray(scores[i, positions])
            errors.append(compare_probabilities(reference, direct, f'{cfg["id"]}/{seed}@{checkpoint}'))
            recomputed.append(direct)
            stored.append(reference)
        return dict(seed=seed, epoch=checkpoint, checked_points=sum(len(v) for _, v in self.neural_plan),
                    max_error=max(errors), model_file=str(model_path.relative_to(self.root)),
                    checkpoint_sha256=receipt['checkpoint_sha256'], score_file=str(score_path.relative_to(self.root))), np.concatenate(recomputed), np.concatenate(stored)

    def neural(self, ident):
        info = self.bank['scores'][ident]
        config_id, checkpoint = ident.rsplit('@', 1)
        checkpoint = int(checkpoint)
        cfg = self.neural_configs[config_id]
        require(info['family'] == 'neural_ensemble' and info['config_id'] == config_id and info['checkpoint'] == checkpoint,
                'ensemble bank identity mismatch')
        components = info['components']
        require([c['seed'] for c in components] == cfg['seeds'] and len(components) == 3, 'ensemble seed population mismatch')
        score_path = checked_path(self.root, info['path'])
        ensemble = self.scores(score_path, info['sha256'])
        details, computed, stored = [], [], []
        for component in components:
            detail, a, b = self.neural_seed(cfg, checkpoint, component)
            details.append(detail)
            computed.append(a.astype(np.float64))
            stored.append(b.astype(np.float64))
        actual = np.concatenate([ensemble[i, positions] for i, positions in self.neural_plan])
        direct_mean = np.mean(computed, axis=0).astype(np.float32)
        saved_mean = np.mean(stored, axis=0).astype(np.float32)
        direct_error = compare_probabilities(actual, direct_mean, ident+' direct mean')
        stored_error = compare_probabilities(actual, saved_mean, ident+' stored seed mean')
        require(np.array_equal(actual, saved_mean), 'ensemble is not exact float64 seed mean cast float32')
        samples = [dict(tile_id=self.entries[i]['id'], region=self.entries[i]['region'],
            sample_positions=positions.tolist(), flat_coordinates=self.indices[i, positions].tolist())
            for i, positions in self.neural_plan]
        return dict(candidate_id=ident, family='neural_ensemble', checkpoint=checkpoint,
                    checked_points=len(actual), checked_seed_points=sum(r['checked_points'] for r in details),
                    max_error=max(direct_error, stored_error, *(r['max_error'] for r in details)),
                    direct_ensemble_error=direct_error, stored_seed_mean_error=stored_error,
                    seed_checks=details, score_file=str(score_path.relative_to(self.root)), samples=samples)

    def run(self):
        if self.bank['scope'] == 'complete_base_bank':
            import torch
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
        records = []
        for ident in sorted(self.expected):
            result = self.tree(ident) if ident.startswith('tree-') else self.neural(ident)
            records.append(result)
            if len(records) % 12 == 0:
                print(json.dumps(dict(progress=len(records), total=len(self.expected), status='verifying')), flush=True)
        require({r['candidate_id'] for r in records} == self.expected, 'verification candidate coverage incomplete')
        validate_digest(sha(self.bank_path), self.bank_sha, 'bank changed during verification')
        validate_digest(sha(self.manifest_path), self.manifest_sha, 'manifest changed during verification')
        validate_digest(sha(self.root/'search_protocol.json'), FROZEN_PROTOCOL_SHA256, 'protocol changed during verification')
        return dict(status='passed', scope='all-sealed-base-candidates-fixed-point-prediction-check',
            bank_scope=self.bank['scope'], bank_path=str(self.bank_path.relative_to(self.root)),
            bank_sha256=self.bank_sha, protocol_sha256=FROZEN_PROTOCOL_SHA256,
            manifest_sha256=self.manifest_sha, verifier_sha256=sha(Path(__file__)),
            absolute_tolerance=TOLERANCE, relative_tolerance=0,
            candidate_count=len(records), tree_candidates=sum(r['family'] == 'tree' for r in records),
            neural_ensemble_candidates=sum(r['family'] == 'neural_ensemble' for r in records),
            neural_seed_checkpoints=sum(len(r.get('seed_checks', [])) for r in records),
            max_error=max(r['max_error'] for r in records),
            inputs_accessed=['dev_features.npy', 'dev_indices.npy', 'devtiles/<selected-id>.npz:x'],
            labels_read=False, outer_metrics_computed=False, full_probability_arrays_regenerated=False,
            interpretation='Every sealed candidate checked at fixed coordinates; not exhaustive re-generation of all probabilities.',
            limitations=['Tree inputs use independently spot-checked cached context features.',
                         'Model architecture definitions are reused; crop/gather/inference logic is independent of runners.'],
            files=self.files, candidates=records)


def self_test():
    reference = np.array([.1, .3, .7, .9], dtype=np.float32)
    require(compare_probabilities(reference, reference.copy(), 'clean') == 0., 'clean comparison failed')
    rejected = []
    for label, incorrect in [('shifted-scores', np.roll(reference, 1)),
                             ('corrupted-score', reference + np.array([0, 0, .02, 0], dtype=np.float32)),
                             ('wrong-shape', reference[:3])]:
        try:
            compare_probabilities(incorrect, reference, label)
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError('counterexample survived: '+label)
    p = json.loads((ROOT/'search_protocol.json').read_text())
    ids = sorted(candidate_set(p, 'tree_family'))
    clean = dict(status='sealed', scope='tree_family', expected_candidate_ids=ids, scores={i: {} for i in ids})
    validate_sealed_population(clean, p)
    for label, corrupted in [('partial-bank', {**clean, 'expected_candidate_ids': ids[:-1]}),
                             ('unsealed-bank', {**clean, 'status': 'running'})]:
        try:
            validate_sealed_population(corrupted, p)
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError('counterexample survived: '+label)
    # Coordinate-only fake model: output is sigmoid(channel 0), making a crop
    # offset observable independently of any trained model or actual data.
    import torch
    class CoordinateModel(torch.nn.Module):
        def forward(self, x):
            return x[:, :1]
    x = np.broadcast_to(np.linspace(-2, 2, 256*256, dtype=np.float32).reshape(1, 256, 256), (5, 256, 256)).copy()
    flat = np.array([0, 63, 64, 255, 256, 16000, 65535], dtype=np.int64)
    expected = torch.sigmoid(torch.from_numpy(x[0].ravel()[flat])).numpy()
    for arch in ('pixel_mlp_wide', 'local_cnn', 'unet_early'):
        result = directly_forward_points(CoordinateModel(), arch, x, flat)
        compare_probabilities(result, expected, 'coordinate gather '+arch)
    return dict(status='passed', synthetic_only=True, real_bank_verified=False,
                coordinate_gather_cases=3, rejected_counterexamples=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    try:
        if args.self_test:
            print(json.dumps(self_test(), indent=2))
            return 0
        require(args.bank is not None and args.output is not None, '--bank and --output required')
        require(not args.output.exists(), 'refuse to overwrite prediction verification receipt')
        result = Verifier(ROOT, args.bank).run()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({k: v for k, v in result.items() if k not in ('files', 'candidates')}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

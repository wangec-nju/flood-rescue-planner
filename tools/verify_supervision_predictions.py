"""Pre-selection independent fixed-coordinate verification of supervision scores.

No supervision inner-selection is required or read. Parent predictions inherit a
rehash-validated ensembled-bank proof; every new supervision candidate and seed
is numerically checked from input-only caches. This is not exhaustive inference.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, checked_path, validate_digest, validate_development
from prepare_supervision_cache import FOLLOWUP_SHA256, PARENT_MANIFEST_SHA256
from verify_search_predictions import Verifier as BaseVerifier, directly_forward_points, compare_probabilities, fixed_plan, candidate_set, TOLERANCE
from verify_search_added_predictions import inherited_entries
from predict_supervision_full import supervision_configurations, resources, same_binding, PARENT_FAMILIES, SUP_FAMILIES


def inventory(bank, parent, expected, binding):
    require(bank['status'] == 'sealed' and bank['scope'] == 'complete_base_bank', 'unsealed supervision bank')
    names = bank['expected_candidate_ids']
    require(len(names) == len(set(names)) and set(names) == set(bank['scores']), 'bank candidate population mismatch')
    inherited_entries(parent, bank)
    require(set(bank['scores'])-set(parent['scores']) == set(expected), 'missing/extra supervision candidates')
    require(set(bank['supervision']['added_candidate_ids']) == set(expected), 'supervision declared population mismatch')
    for name, info in bank['scores'].items():
        require(info.get('family') in PARENT_FAMILIES+SUP_FAMILIES, 'unsupported prediction family')
        if name not in expected:
            continue
        spec = expected[name]
        require(same_binding(info.get('binding'), binding) and info['originating_branches'] == spec['origins'], 'supervision binding/origin mismatch')
        require(info['checkpoint'] == spec['epoch'], 'checkpoint fingerprint mismatch')
        admitted = {b for b, ids in bank['admissions'].items() if name in ids}
        require(admitted == set(spec['origins']), 'cross-branch supervision candidate')
        require(info['config_id'] == spec['config']['id'], 'configuration identity mismatch')
        if spec['kind'] == 'tree':
            require(info['family'] == 'tree_supervision' and info['budget'] == spec['budget'] and
                    info['parent_config_id'] == spec['config']['parent_config_id'], 'tree budget fingerprint mismatch')
        else:
            require(info['family'] == 'neural_supervision_ensemble' and info['arm'] == spec['arm'] and
                    info['architecture'] == spec['config']['architecture'] and info['parent_config_id'] == spec['config']['id'], 'neural arm fingerprint mismatch')
            require([c['seed'] for c in info['components']] == spec['config']['seeds'] and len(info['components']) == 3, 'missing/misordered/duplicate seed')


def check_mean(actual, stored_seed_scores, direct_seed_scores):
    require(len(stored_seed_scores) == len(direct_seed_scores) == 3, 'all three seeds required for mean verification')
    stored = np.mean([np.asarray(x, dtype=np.float64) for x in stored_seed_scores], axis=0).astype(np.float32)
    direct = np.mean([np.asarray(x, dtype=np.float64) for x in direct_seed_scores], axis=0).astype(np.float32)
    require(np.array_equal(actual, stored), 'stored three-seed mean mismatch')
    return compare_probabilities(actual, direct, 'independent three-seed mean')


class SupervisionVerifier(BaseVerifier):
    def __init__(self, root, bank_path, parent_verification):
        self.root = Path(root).resolve()
        self.bank_path, self.parent_receipt_path = Path(bank_path).resolve(), Path(parent_verification).resolve()
        self.files, self.loaded_x = {}, {}
        self.bank_sha = self.record_file(self.bank_path)
        self.bank = json.loads(self.bank_path.read_text())
        pp, fp = self.root/'search_protocol.json', self.root/'search_supervision_followup.json'
        self.record_file(pp, FROZEN_PROTOCOL_SHA256)
        self.record_file(fp, FOLLOWUP_SHA256)
        self.protocol, self.followup = json.loads(pp.read_text()), json.loads(fp.read_text())
        self.cache = checked_path(self.root, self.protocol['cache_dir'])
        self.manifest_path = self.cache/'manifest.json'
        self.manifest_sha = self.record_file(self.manifest_path, PARENT_MANIFEST_SHA256)
        self.manifest = json.loads(self.manifest_path.read_text())
        followup_manifest_path = checked_path(self.root, self.followup['cache_dir'])/'manifest.json'
        fm_hash = self.record_file(followup_manifest_path)
        self.new_manifest = json.loads(followup_manifest_path.read_text())
        self.context_binding = dict(parent_protocol_sha256=FROZEN_PROTOCOL_SHA256, followup_protocol_sha256=FOLLOWUP_SHA256,
            parent_manifest_sha256=self.manifest_sha, followup_manifest_sha256=fm_hash)
        require(same_binding(self.bank['supervision']['binding'], self.context_binding), 'supervision bank provenance mismatch')
        require(self.bank['protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and self.bank['manifest_sha256'] == self.manifest_sha and
                self.new_manifest['parent_manifest_sha256'] == self.manifest_sha and self.new_manifest['followup_sha256'] == FOLLOWUP_SHA256 and
                self.new_manifest['training_ids'] == self.manifest['train_ids'], 'manifest protocol/population mismatch')
        # The parent proof is the ensembled-bank receipt from the separate added
        # checker, whose evidence includes the complete original153 proof chain.
        self.parent_receipt_sha = self.record_file(self.parent_receipt_path)
        receipt = json.loads(self.parent_receipt_path.read_text())
        require(receipt['status'] == 'passed' and receipt['scope'] == 'verified-parent-base-plus-independent-added-predictions' and
                receipt['parent_candidates_rehashed'] == 153 and receipt['labels_read'] is False and receipt['area_read'] is False and
                receipt['outer_metrics_computed'] is False, 'parent ensembled verification missing/incomplete')
        self.record_file(self.root/'tools/verify_search_added_predictions.py', receipt['verifier_sha256'])
        self.record_file(self.root/'tools/verify_search_predictions.py', receipt['numerical_helper_sha256'])
        require(receipt['protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and receipt['manifest_sha256'] == self.manifest_sha, 'parent verification data mismatch')
        self.parent_path = checked_path(self.root, self.bank['parent_bank_path'])
        require(self.parent_path == checked_path(self.root, receipt['bank_path']), 'wrong parent verified bank')
        self.parent_sha = self.record_file(self.parent_path, receipt['bank_sha256'])
        require(self.bank['parent_bank_sha256'] == self.parent_sha, 'parent bank pointer hash mismatch')
        self.parent = json.loads(self.parent_path.read_text())
        require(self.parent['status'] == 'sealed' and self.parent['scope'] == 'complete_base_bank' and
                self.parent['protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and self.parent['manifest_sha256'] == self.manifest_sha,
                'parent bank binding mismatch')
        base_ids = candidate_set(self.protocol, 'complete_base_bank')
        require(base_ids <= set(self.parent['scores']) and all('ensemble-b'+b+'-top3' in self.parent['scores'] for b in ('0','1','2','final')), 'parent is not completed ensembled bank')
        require(receipt['total_candidates'] == len(self.parent['scores']) and
                {r['candidate_id'] for r in receipt['added_candidates']} == set(self.parent['scores'])-base_ids and
                len(receipt['added_candidates']) == receipt['added_candidates_recomputed'] == len(self.parent['scores'])-153, 'parent proof candidate coverage mismatch')
        require(receipt['files'], 'parent proof has no source evidence')
        for relative, digest in receipt['files'].items():
            self.record_file(checked_path(self.root, relative), digest)
        for relative, digest in self.parent['sources'].items():
            require(receipt['files'].get(relative) == digest, 'parent source omitted from verification')
        for info in self.parent['scores'].values():
            require(receipt['files'].get(info['path']) == info['sha256'], 'parent score omitted from verification')
            self.record_file(checked_path(self.root, info['path']), info['sha256'])
        self.record_file(self.root/'tools/seal_supervision_bank.py', self.bank['sealer_sha256'])
        for relative, digest in self.bank['sources'].items():
            require(Path(relative).suffix == '.json', 'bank source must be metadata JSON')
            self.record_file(checked_path(self.root, relative), digest)
        for relative, digest in self.bank['model_files'].items():
            self.record_file(checked_path(self.root, relative), digest)
        self.tree_admission = self.bound_json(self.bank['supervision']['tree_admission_path'], self.bank['supervision']['tree_admission_sha256'])
        self.neural_admission = self.bound_json(self.bank['supervision']['neural_admission_path'], self.bank['supervision']['neural_admission_sha256'])
        # These are earlier fit admissions, not a future supervision-label selection.
        for admission in (self.tree_admission, self.neural_admission):
            self.bound_json(admission['selection_path'], admission['selection_sha256'])
        self.expected = supervision_configurations(self.protocol, self.tree_admission, self.neural_admission, self.context_binding)
        inventory(self.bank, self.parent, self.expected, self.context_binding)
        self.entries = self.manifest['dev_tiles']
        source = checked_path(self.root, self.protocol['source_split'])
        self.record_file(source, self.protocol['source_split_sha256'])
        validate_development(json.loads(source.read_text()), self.entries)
        self.indices, self.features = self.cache_array('dev_indices.npy'), self.cache_array('dev_features.npy')
        require(self.indices.shape == (146,2048) and self.indices.dtype == np.int64 and
                ((self.indices >= 0) & (self.indices < 65536)).all() and self.features.shape == (146,2048,45) and
                self.features.dtype == np.float32, 'fixed-point input shape/range mismatch')
        self.tree_plan, self.neural_plan = fixed_plan(self.entries, 2, 32), fixed_plan(self.entries, 1, 16)
        self.record_file(self.root/'tools/predict_supervision_full.py')

    def bound_json(self, relative, expected=None):
        path = checked_path(self.root, relative)
        require(relative in self.bank['sources'], 'metadata not bound in sealed bank')
        digest = self.bank['sources'][relative]
        if expected is not None:
            validate_digest(digest, expected, 'metadata pointer')
        self.record_file(path, digest)
        return json.loads(path.read_text())

    def resource(self, ident):
        info = self.bank['scores'][ident]
        # No finalists, policy or selection is fabricated. The pure resources
        # function needs only the admitted branches of this bank candidate.
        entry = dict(info=info, branch_admissions={b: [] for b in info['originating_branches']}, dependency_branches=[])
        spec = resources(entry, self.bank, self.protocol, self.followup, self.context_binding,
                         self.tree_admission, self.neural_admission, root=self.root)
        for relative, digest in spec['dependencies'].items():
            self.record_file(checked_path(self.root, relative), digest)
        return spec

    def tree_added(self, ident):
        import lightgbm as lgb
        info, spec = self.bank['scores'][ident], self.resource(ident)
        cfg, epoch = spec['config'], spec['epoch']
        training = self.bound_json(info['training_path'])
        for name, digest in training['binding']['script_hashes'].items():
            self.record_file(checked_path(self.root/'tools', name), digest)
        prediction = self.bound_json(info['prediction_path'])
        require(prediction['labels_read'] is False and prediction['area_read'] is False and
                prediction['tile_ids'] == [r['id'] for r in self.entries], 'tree prediction order/label boundary')
        require(training['training_arrays'] == {n: self.new_manifest['files'][n] for n in ('train_features.npy','train_y.npy','train_regions.npy')}, 'tree supervision training fingerprint')
        columns = self.protocol['data']['feature_columns'][cfg['features']]
        models = {}
        for domain, path in spec['files'].items():
            booster = lgb.Booster(model_file=str(path))
            require(booster.current_iteration() == training['models'][domain]['actual_rounds'] and booster.current_iteration() >= 3200 and
                    booster.num_feature() == len(columns) and int(booster.params['num_leaves']) == cfg['leaves'] and
                    int(booster.params['seed']) == self.protocol['tree']['seed'], 'tree model parameters/budget mismatch')
            models[domain] = booster
        scores = self.scores(checked_path(self.root, info['path']), info['sha256'])
        samples, errors = [], []
        for i, positions in self.tree_plan:
            flat, x = self.indices[i, positions], self.input_x(i)
            require(np.array_equal(self.features[i,positions,:5], x.reshape(5,-1)[:,flat].T), 'tree raw input coordinate mismatch')
            values = np.asarray(self.features[i,positions][:,columns], order='C')
            model = models['pooled' if cfg['domain'] == 'pooled' else self.entries[i]['region']]
            direct = model.predict(values, num_iteration=epoch, num_threads=2).astype(np.float32)
            errors.append(compare_probabilities(scores[i,positions], direct, ident))
            samples.append(dict(tile_id=self.entries[i]['id'], region=self.entries[i]['region'], sample_positions=positions.tolist(), flat_coordinates=flat.tolist()))
        return dict(candidate_id=ident, family=info['family'], budget=info['budget'], checkpoint=epoch,
            checked_points=128, max_error=max(errors), samples=samples, originating_branches=info['originating_branches'])

    def neural_added(self, ident):
        import torch
        from structure_models import make_model
        info, spec = self.bank['scores'][ident], self.resource(ident)
        cfg, epoch = spec['config'], spec['epoch']
        stored_parts, direct_parts, details = [], [], []
        for seed, path in spec['files']:
            piece = next(c for c in info['components'] if c['seed'] == seed)
            run, receipt = self.bound_json(piece['run_path']), self.bound_json(piece['prediction_path'])
            for name, digest in run['binding']['script_hashes'].items():
                self.record_file(checked_path(self.root/'tools', name), digest)
            payload = torch.load(path, map_location='cpu', weights_only=True)
            require(payload['configuration'] == cfg and payload['seed'] == seed and payload['epoch'] == epoch and
                    payload['arm'] == info['arm'] and payload['originating_branches'] == info['originating_branches'] and
                    payload['binding'] == run['binding'], 'neural checkpoint seed/arm/epoch fingerprint mismatch')
            require(payload['scheduler'] == dict(cycle_length=64, cycle_start=0, completed_cycle_epoch=epoch, recipe=cfg['recipe']), 'neural scheduler fingerprint mismatch')
            require(all(run['binding'][k] == v for k,v in receipt['binding'].items()) and receipt['labels_read'] is False and
                    receipt['metrics_computed'] is False and receipt['tile_ids'] == [r['id'] for r in self.entries], 'neural prediction binding/order mismatch')
            model = make_model(cfg['architecture'], seed).eval()
            model.load_state_dict(payload['model'], strict=True)
            scores = self.scores(checked_path(self.root, piece['path']), piece['sha256'])
            stored, direct_values, errors, samples = [], [], [], []
            for i, positions in self.neural_plan:
                flat = self.indices[i,positions]
                direct = directly_forward_points(model, cfg['architecture'], self.input_x(i), flat)
                observed = np.asarray(scores[i,positions])
                errors.append(compare_probabilities(observed, direct, ident+f'/seed{seed}'))
                stored.append(observed)
                direct_values.append(direct)
                samples.append(dict(tile_id=self.entries[i]['id'], region=self.entries[i]['region'], sample_positions=positions.tolist(), flat_coordinates=flat.tolist()))
            stored_parts.append(np.concatenate(stored))
            direct_parts.append(np.concatenate(direct_values))
            details.append(dict(seed=seed, checked_points=32, max_error=max(errors), samples=samples, checkpoint_sha256=piece['checkpoint_sha256']))
        scores = self.scores(checked_path(self.root, info['path']), info['sha256'])
        actual = np.concatenate([scores[i,positions] for i,positions in self.neural_plan])
        error = check_mean(actual, stored_parts, direct_parts)
        return dict(candidate_id=ident, family=info['family'], arm=info['arm'], checkpoint=epoch, checked_points=32,
            checked_seed_points=96, seed_checks=details, max_error=max(error, *(r['max_error'] for r in details)), originating_branches=info['originating_branches'])

    def run(self):
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        require(TOLERANCE == 1e-6, 'numerical tolerance changed')
        records = []
        for ident, spec in sorted(self.expected.items()):
            records.append(self.tree_added(ident) if spec['kind'] == 'tree' else self.neural_added(ident))
            print(json.dumps(dict(status='verifying-supervision', completed=len(records), total=len(self.expected))), flush=True)
        require(len(records) == len(self.expected), 'incomplete candidate verification')
        for relative, digest in self.files.items():
            validate_digest(sha(checked_path(self.root, relative)), digest, 'verification evidence changed')
        return dict(status='passed', scope='all-supervision-candidates-fixed-point-prediction-check',
            bank_path=str(self.bank_path.relative_to(self.root)), bank_sha256=self.bank_sha,
            parent_verification_path=str(self.parent_receipt_path.relative_to(self.root)), parent_verification_sha256=self.parent_receipt_sha,
            parent_bank_sha256=self.parent_sha, inherited_parent_candidates=len(self.parent['scores']),
            binding=self.context_binding, verifier_sha256=sha(Path(__file__)),
            numerical_helper_sha256=sha(self.root/'tools/verify_search_predictions.py'),
            resource_checker_sha256=sha(self.root/'tools/predict_supervision_full.py'),
            candidate_count=len(records), tree_candidates=sum(r['family']=='tree_supervision' for r in records),
            neural_candidates=sum(r['family']=='neural_supervision_ensemble' for r in records),
            max_error=max(r['max_error'] for r in records), absolute_tolerance=1e-6, relative_tolerance=0,
            labels_read=False, area_read=False, outer_metrics_computed=False, supervision_inner_selection_read=False,
            full_probability_arrays_regenerated=False, interpretation='All new candidates at fixed coordinates; inherited parent predictions rehashed without recomputing.',
            files=self.files, candidates=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--parent-verification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        require(not args.output.exists(), 'refuse to overwrite verification receipt')
        result = SupervisionVerifier(ROOT, args.bank, args.parent_verification).run()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('files','candidates')}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

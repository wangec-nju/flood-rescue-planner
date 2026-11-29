"""Verify only additions to a previously verified complete 153-candidate base bank.

Checks immutable parent receipt/bank/files first. New 511-leaf trees and epoch-128
neural checkpoints are recomputed on fixed real input points; branch ensembles
are reconstructed over ALL sampled probabilities using ordered float64 weighted
addition then float32 cast. No labels/areas or outer metrics are accessed.
"""
from pathlib import Path
import argparse
import json
import tempfile
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, checked_path, validate_digest, validate_protocol, validate_development
from verify_search_predictions import (Verifier as BaseVerifier, directly_forward_points,
    compare_probabilities, fixed_plan, candidate_set, TOLERANCE)


def inherited_entries(parent, bank):
    require(set(parent['scores']) <= set(bank['scores']), 'parent candidate removed')
    for name, entry in parent['scores'].items():
        require(bank['scores'][name] == entry, 'parent score metadata/bytes binding changed: '+name)
    for relative, digest in parent.get('sources', {}).items():
        require(bank.get('sources', {}).get(relative) == digest, 'parent source binding changed')
    if 'admissions' in parent:
        require(set(bank['admissions']) == set(parent['admissions']), 'parent branch population changed')
        for branch, names in parent['admissions'].items():
            retained = [n for n in bank['admissions'][branch] if n in parent['scores']]
            require(retained == names, 'parent candidate branch admissions changed')


def added_family(info):
    family = info.get('family')
    if family == 'tree_extension':
        require(info.get('checkpoint') in (1600, 3200), 'undeclared tree extension checkpoint')
    elif family == 'neural_ensemble':
        require(info.get('checkpoint') == 128, 'added neural checkpoint must be 128')
    elif family != 'cross_model_ensemble':
        raise ValueError('unsupported added family: '+str(family))
    return family


def check_originating(bank, ident, expected):
    require(expected and len(expected) == len(set(expected)) and all(b in ('0', '1', '2', 'final') for b in expected),
            'invalid originating branch declaration')
    actual = []
    for branch, names in bank['admissions'].items():
        require(branch in ('0', '1', '2', 'final') and len(names) == len(set(names)), 'invalid bank admissions')
        if ident in names:
            actual.append(branch)
    require(set(actual) == set(expected), 'cross-branch addition admission mismatch')


def weighted_probabilities(components, arrays):
    names = [c['model_id'] for c in components]
    weights = [c['weight'] for c in components]
    require(len(components) == 3 and len(set(names)) == 3, 'ensemble needs three distinct members')
    require(all(isinstance(w, (int, float)) and np.isfinite(w) and w > 0 for w in weights) and
            np.isclose(sum(weights), 1., rtol=0, atol=1e-12), 'ensemble weights must be positive and sum to one')
    shape = arrays[names[0]].shape
    result = np.zeros(shape, dtype=np.float64)
    for component in components:
        values = np.asarray(arrays[component['model_id']])
        require(values.shape == shape and np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
                'invalid ensemble component probabilities')
        result += values.astype(np.float64) * component['weight']
    return result.astype(np.float32)


class AddedVerifier(BaseVerifier):
    def __init__(self, root, bank_path, parent_verification):
        # Deliberately do not invoke BaseVerifier.__init__: it correctly rejects
        # extension banks. Only its input-only utility methods are reused.
        self.root = Path(root).resolve()
        self.bank_path = Path(bank_path).resolve()
        self.parent_receipt_path = Path(parent_verification).resolve()
        require(self.bank_path.is_relative_to(self.root) and self.parent_receipt_path.is_relative_to(self.root), 'artifact outside workspace')
        self.files, self.loaded_x = {}, {}
        pp = self.root/'search_protocol.json'
        validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
        self.protocol = json.loads(pp.read_text())
        validate_protocol(self.protocol)
        parent_receipt = json.loads(self.parent_receipt_path.read_text())
        self.parent_receipt_sha = self.record_file(self.parent_receipt_path)
        require(parent_receipt['status'] == 'passed' and parent_receipt['bank_scope'] == 'complete_base_bank' and
                parent_receipt['scope'] == 'all-sealed-base-candidates-fixed-point-prediction-check' and
                parent_receipt['candidate_count'] == 153 and parent_receipt['tree_candidates'] == 108 and
                parent_receipt['neural_ensemble_candidates'] == 45 and parent_receipt['neural_seed_checkpoints'] == 135 and
                parent_receipt['labels_read'] is False and parent_receipt['outer_metrics_computed'] is False,
                'parent complete-base verification missing/incomplete')
        self.record_file(self.root/'tools/verify_search_predictions.py', parent_receipt['verifier_sha256'])
        validate_digest(parent_receipt['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'parent verification protocol')
        self.base_ids = candidate_set(self.protocol, 'complete_base_bank')
        require({r['candidate_id'] for r in parent_receipt['candidates']} == self.base_ids and
                len(parent_receipt['candidates']) == 153, 'parent verification coverage mismatch')
        self.base_path = checked_path(self.root, parent_receipt['bank_path'])
        self.record_file(self.base_path, parent_receipt['bank_sha256'])
        self.base_bank = json.loads(self.base_path.read_text())
        require(self.base_bank['status'] == 'sealed' and self.base_bank['scope'] == 'complete_base_bank' and
                set(self.base_bank['scores']) == self.base_ids and set(self.base_bank['expected_candidate_ids']) == self.base_ids,
                'parent bank is not complete original base bank')
        # Revalidate every byte previously used as evidence, including all original
        # model/checkpoint/source JSONs and sampled score arrays; no y is decoded.
        require(parent_receipt['files'], 'parent verification has no evidence files')
        for relative, digest in parent_receipt['files'].items():
            self.record_file(checked_path(self.root, relative), digest)
        for name, info in self.base_bank['scores'].items():
            require(parent_receipt['files'].get(info['path']) == info['sha256'], 'parent score not covered by verification')
            self.record_file(checked_path(self.root, info['path']), info['sha256'])
            for component in info.get('components', []):
                require(parent_receipt['files'].get(component['path']) == component['sha256'], 'parent seed score verification missing')
        for relative, digest in self.base_bank['sources'].items():
            require(parent_receipt['files'].get(relative) == digest, 'parent source verification missing')
        self.bank = json.loads(self.bank_path.read_text())
        self.bank_sha = self.record_file(self.bank_path)
        require(self.bank['status'] == 'sealed' and self.bank['scope'] == 'complete_base_bank', 'unsealed added bank')
        declared = self.bank['expected_candidate_ids']
        require(len(declared) == len(set(declared)) and set(declared) == set(self.bank['scores']), 'added bank population mismatch')
        inherited_entries(self.base_bank, self.bank)
        self.added_ids = set(self.bank['scores'])-self.base_ids
        require(self.added_ids, 'bank contains no additions')
        # Verify the actual immutable chain (ensembled -> extended -> base).
        current, current_path, seen = self.bank, self.bank_path, set()
        while current_path != self.base_path:
            require(current_path not in seen and len(seen) < 4, 'cyclic/unsupported bank ancestry')
            seen.add(current_path)
            ancestor_path = checked_path(self.root, current['parent_bank_path'])
            self.record_file(ancestor_path, current['parent_bank_sha256'])
            ancestor = json.loads(ancestor_path.read_text())
            require(ancestor['status'] == 'sealed' and ancestor['scope'] == 'complete_base_bank', 'invalid bank ancestor')
            inherited_entries(ancestor, current)
            current, current_path = ancestor, ancestor_path
        require(current == self.base_bank, 'bank ancestry does not terminate at verified base')
        for name in self.added_ids:
            added_family(self.bank['scores'][name])  # Unknown supervision families fail explicitly.
        self.cache = checked_path(self.root, self.protocol['cache_dir'])
        self.manifest_path = self.cache/'manifest.json'
        self.manifest_sha = self.record_file(self.manifest_path)
        for label, record in [('parent verification', parent_receipt), ('base bank', self.base_bank), ('added bank', self.bank)]:
            validate_digest(record['protocol_sha256'], FROZEN_PROTOCOL_SHA256, label+' protocol')
            validate_digest(record['manifest_sha256'], self.manifest_sha, label+' manifest')
        self.manifest = json.loads(self.manifest_path.read_text())
        validate_digest(self.manifest['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'cache protocol')
        source = checked_path(self.root, self.protocol['source_split'])
        validate_digest(sha(source), self.protocol['source_split_sha256'], 'source split')
        self.entries = self.manifest['dev_tiles']
        validate_development(json.loads(source.read_text()), self.entries)
        for relative, digest in self.bank['sources'].items():
            path = checked_path(self.root, relative)
            require(path.suffix == '.json', 'sealed source must be metadata JSON')
            self.record_file(path, digest)
        self.record_file(self.root/'tools/extend_search_bank.py', self.bank['sealer_sha256'])
        self.indices, self.features = self.cache_array('dev_indices.npy'), self.cache_array('dev_features.npy')
        require(self.indices.shape == (146, 2048) and self.indices.dtype == np.int64 and
                self.features.shape == (146, 2048, 45) and self.features.dtype == np.float32, 'input sample shape/dtype')
        self.tree_plan, self.neural_plan = fixed_plan(self.entries, 2, 32), fixed_plan(self.entries, 1, 16)
        self.neural_configs = {c['id']: c for c in self.protocol['neural']['configurations']}
        base = checked_path(self.root, self.protocol['output_dir'])
        self.tree_admission_path, self.neural_admission_path = base/'tree-extension-admission.json', base/'neural-extension-admission.json'
        self.tree_admission = self.bound_record(self.tree_admission_path)
        self.neural_admission = self.bound_record(self.neural_admission_path)
        for path, admission in ((self.tree_admission_path, self.tree_admission), (self.neural_admission_path, self.neural_admission)):
            self.binding(admission)
            require(admission['status'] == 'admitted' and admission['outer_scores_read'] is False, 'unadmitted extension source')
            self.record_file(checked_path(self.root, admission['selection_path']), admission['selection_sha256'])
        require(self.neural_admission['allowed'] is True, 'neural continuation not allowed')
        tree_expected = {f'{c["id"]}@{n}' for c in self.tree_admission['configurations'] for n in (1600, 3200)}
        neural_expected = {c+'@128' for c in self.neural_admission['configurations']}
        native_added = {n for n in self.added_ids if self.bank['scores'][n]['family'] != 'cross_model_ensemble'}
        require(native_added == tree_expected | neural_expected, 'missing/extra admitted extension candidates')
        ensembles = self.added_ids-native_added
        if ensembles:
            require(ensembles == {'ensemble-b'+b+'-top3' for b in self.bank['admissions']},
                    'missing/extra branch ensembles')
        require(((self.indices >= 0) & (self.indices < 65536)).all(), 'development coordinates out of range')

    def bound_record(self, path):
        relative = str(Path(path).relative_to(self.root))
        require(relative in self.bank['sources'], 'extension metadata not pinned by bank')
        self.record_file(path, self.bank['sources'][relative])
        return json.loads(Path(path).read_text())

    def tree_added(self, ident):
        import lightgbm as lgb
        info = self.bank['scores'][ident]
        cfg_id, epoch = ident.rsplit('@', 1)
        epoch = int(epoch)
        cfg = next((c for c in self.tree_admission['configurations'] if c['id'] == cfg_id), None)
        require(cfg is not None and info['config_id'] == cfg_id and info['checkpoint'] == epoch and
                cfg['leaves'] == 511 and cfg['checkpoints'] == [1600, 3200] and cfg['max_rounds'] == 3200,
                'tree extension identity/budget mismatch')
        check_originating(self.bank, ident, cfg['originating_branches'])
        for branch in cfg['originating_branches']:
            require(ident in self.tree_admission['admitted_by_branch'][branch], 'tree branch not admitted')
        base_configs = {c['id']: c for c in self.protocol['tree']['configurations']}
        require(cfg['originating_base_configurations'], 'tree originating base missing')
        for origin in cfg['originating_base_configurations']:
            parent = base_configs[origin]
            require(all(cfg[k] == parent[k] for k in ('features', 'domain', 'negative_weight')), 'tree extension changed nonbudget parameters')
        folder = checked_path(self.root, self.protocol['output_dir'])/'tree-extensions'/cfg_id
        training_path = folder/'training.json'
        training, receipt = self.bound_record(training_path), self.bound_record(folder/'predictions.json')
        self.binding(training)
        self.binding(receipt)
        require(training['status'] == 'trained' and training['config'] == cfg and receipt['status'] == 'complete' and
                receipt['config_id'] == cfg_id and receipt['labels_read'] is False, 'tree extension receipt identity')
        admission_sha = sha(self.tree_admission_path)
        require(training['admission_sha256'] == receipt['admission_sha256'] == admission_sha, 'tree admission binding mismatch')
        validate_digest(receipt['training_sha256'], sha(training_path), 'extension training receipt')
        self.record_file(self.root/'tools/run_search_tree_extensions.py', training['script_sha256'])
        require(receipt['script_sha256'] == training['script_sha256'], 'tree extension prediction script mismatch')
        self.record_file(self.root/'tools/run_search_tree.py', training['base_helper_sha256'])
        score_path = checked_path(self.root, info['path'])
        require(score_path == checked_path(folder, receipt['scores'][str(epoch)]['file']) and
                info['sha256'] == receipt['scores'][str(epoch)]['sha256'], 'tree extension score binding')
        scores = self.scores(score_path, info['sha256'])
        domains = ['pooled'] if cfg['domain'] == 'pooled' else ['east', 'west']
        require(set(training['models']) == set(domains), 'tree extension expert population')
        columns = self.protocol['data']['feature_columns'][cfg['features']]
        models, model_files = {}, []
        for domain in domains:
            record = training['models'][domain]
            path = checked_path(folder, record['file'])
            self.record_file(path, record['sha256'])
            booster = lgb.Booster(model_file=str(path))
            require(booster.current_iteration() == record['actual_rounds'] and booster.current_iteration() >= epoch and
                    int(booster.params['seed']) == self.protocol['tree']['seed'] and int(booster.params['num_leaves']) == 511 and
                    booster.num_feature() == len(columns), 'tree extension fitted parameters mismatch')
            models[domain] = booster
            model_files.append(str(path.relative_to(self.root)))
        samples, errors = [], []
        for i, positions in self.tree_plan:
            x, flat = self.input_x(i), self.indices[i, positions]
            require(np.array_equal(self.features[i, positions, :5], x.reshape(5, -1)[:, flat].T), 'tree coordinate alignment mismatch')
            features = np.asarray(self.features[i, positions][:, columns], order='C')
            model = models['pooled' if cfg['domain'] == 'pooled' else self.entries[i]['region']]
            direct = model.predict(features, num_iteration=epoch, num_threads=2).astype(np.float32)
            errors.append(compare_probabilities(scores[i, positions], direct, ident))
            samples.append(dict(tile_id=self.entries[i]['id'], sample_positions=positions.tolist(), flat_coordinates=flat.tolist()))
        return dict(candidate_id=ident, family='tree_extension', checkpoint=epoch, seed=self.protocol['tree']['seed'],
            originating_branches=cfg['originating_branches'], checked_points=128, max_error=max(errors),
            model_files=model_files, score_file=info['path'], samples=samples)

    def neural_added(self, ident):
        import torch
        from structure_models import make_model
        info = self.bank['scores'][ident]
        cfg_id, epoch = ident.rsplit('@', 1)
        require(int(epoch) == info['checkpoint'] == 128 and info['config_id'] == cfg_id, 'neural extension identity mismatch')
        cfg = self.neural_configs[cfg_id]
        origins = self.neural_admission['originating_branches'][cfg_id]
        check_originating(self.bank, ident, origins)
        require(all(ident in self.neural_admission['admitted_by_branch'][b] for b in origins), 'neural branch not admitted')
        require([c['seed'] for c in info['components']] == cfg['seeds'] and len(info['components']) == 3, 'neural extension seed population')
        details, direct_parts, stored_parts = [], [], []
        for component in info['components']:
            seed = component['seed']
            folder = checked_path(self.root, self.protocol['output_dir'])/'neural'/f'{cfg_id}-s{seed}'
            run = self.bound_record(folder/'run-extension.json')
            receipt = self.bound_record(folder/'prediction-128.json')
            require(run['status'] == 'complete' and run['final_epoch'] == 128 and run['cycle_start'] == 64 and
                    run['seed'] == seed and run['configuration'] == cfg and run['train_only'] is True, 'neural extension run identity')
            self.binding(run['binding'])
            require(run['binding']['extension_admission_sha256'] == sha(self.neural_admission_path), 'neural extension admission mismatch')
            require(receipt['protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and receipt['metrics_computed'] is False and
                    receipt['tile_ids'] == [r['id'] for r in self.entries], 'neural extension prediction order/identity')
            path = folder/'checkpoint-128.pt'
            self.record_file(path, receipt['checkpoint_sha256'])
            saved = torch.load(path, map_location='cpu', weights_only=True)
            require(saved['configuration'] == cfg and saved['seed'] == seed and saved['epoch'] == 128 and
                    saved['binding'] == run['binding'], 'neural extension checkpoint identity mismatch')
            scheduler = saved['scheduler']
            require(scheduler == dict(cycle_start=64, cycle_length=64, completed_cycle_epoch=64, recipe=cfg['recipe']),
                    'neural continuation scheduler mismatch')
            scripts = saved['binding']['script_hashes']
            require(set(scripts) == {'search_neural_models.py', 'run_search_neural.py', 'structure_models.py'} and
                    receipt['script_hashes'] == scripts, 'neural extension script population')
            for name, digest in scripts.items():
                self.record_file(self.root/'tools'/name, digest)
            require(saved['binding']['training_hashes'] == {n: self.manifest['files'][n] for n in
                ('train_x.npy', 'train_targets.npy', 'train_indices.npy')}, 'neural extension training binding')
            # The actual parent checkpoint was already rehashed from the base verification.
            parent_checkpoint = str((folder/'checkpoint-64.pt').relative_to(self.root))
            require(parent_checkpoint in self.files, 'verified parent64 checkpoint missing')
            score_path = checked_path(self.root, component['path'])
            require(score_path == folder/'sample_probs-128.npy' and component['sha256'] == receipt['probabilities_sha256'], 'neural extension score binding')
            scores = self.scores(score_path, component['sha256'])
            model = make_model(cfg['architecture'], seed).eval()
            model.load_state_dict(saved['model'], strict=True)
            errors, fresh, stored = [], [], []
            for i, positions in self.neural_plan:
                direct = directly_forward_points(model, cfg['architecture'], self.input_x(i), self.indices[i, positions])
                reference = np.asarray(scores[i, positions])
                errors.append(compare_probabilities(reference, direct, f'{ident}/seed{seed}'))
                fresh.append(direct)
                stored.append(reference)
            direct_parts.append(np.concatenate(fresh).astype(np.float64))
            stored_parts.append(np.concatenate(stored).astype(np.float64))
            details.append(dict(seed=seed, epoch=128, checked_points=32, max_error=max(errors),
                model_file=str(path.relative_to(self.root)), checkpoint_sha256=receipt['checkpoint_sha256'], score_file=component['path']))
        ensemble = self.scores(checked_path(self.root, info['path']), info['sha256'])
        actual = np.concatenate([ensemble[i, positions] for i, positions in self.neural_plan])
        # This producer uses np.mean for equal neural seeds; branch ensembles below
        # use the distinct ordered weighted-add implementation instead.
        fresh = np.mean(direct_parts, axis=0).astype(np.float32)
        stored = np.mean(stored_parts, axis=0).astype(np.float32)
        error = compare_probabilities(actual, fresh, ident+' direct three-seed mean')
        require(np.array_equal(actual, stored), 'stored neural extension seed mean mismatch')
        return dict(candidate_id=ident, family='neural_ensemble', checkpoint=128, originating_branches=origins,
            checked_points=32, checked_seed_points=96, seed_checks=details, score_file=info['path'],
            max_error=max(error, *(d['max_error'] for d in details)))

    def ensemble_added(self, ident):
        info = self.bank['scores'][ident]
        components = info['components']
        require(ident.startswith('ensemble-b') and ident.endswith('-top3'), 'unknown branch ensemble id')
        branch = ident[len('ensemble-b'):-len('-top3')]
        check_originating(self.bank, ident, [branch])
        names = [c['model_id'] for c in components]
        require(set(names) <= self.base_ids and len({n.rsplit('@', 1)[0] for n in names}) == 3, 'ensemble members must be distinct original base configurations')
        # Establish that these ordered components are precisely the branch proposal
        # in a source selection bound to this bank's direct parent.
        matched = []
        for relative in self.bank['sources']:
            path = checked_path(self.root, relative)
            value = json.loads(path.read_text())
            if value.get('scope') == 'inner-selection-only' and value.get('sealed_bank_sha256') == self.bank['parent_bank_sha256']:
                if branch in value.get('branches', {}) and value['branches'][branch]['admission_proposals'].get('ensemble_members') == names:
                    require(value['status'] == 'complete' and value['outer_metrics_emitted'] is False and
                            value['protocol_sha256'] == FROZEN_PROTOCOL_SHA256 and value['manifest_sha256'] == self.manifest_sha,
                            'ensemble selection provenance mismatch')
                    matched.append(relative)
        require(matched, 'ensemble member proposal not bound to branch selection')
        arrays = {name: self.scores(checked_path(self.root, self.bank['scores'][name]['path']), self.bank['scores'][name]['sha256']) for name in names}
        expected = weighted_probabilities(components, arrays)
        actual = self.scores(checked_path(self.root, info['path']), info['sha256'])
        error = compare_probabilities(actual, expected, ident+' weighted all-sample probabilities')
        require(np.array_equal(actual, expected), 'ensemble differs from exact ordered float64 weighted sum cast float32')
        return dict(candidate_id=ident, family='cross_model_ensemble', originating_branches=[branch],
            checked_points=int(actual.size), full_sample_array_checked=True, max_error=error,
            components=components, selection_sources=matched, score_file=info['path'])

    def run(self):
        if any(self.bank['scores'][n]['family'] == 'neural_ensemble' for n in self.added_ids):
            import torch
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
        records = []
        for ident in sorted(self.added_ids):
            family = added_family(self.bank['scores'][ident])
            handler = {'tree_extension': self.tree_added, 'neural_ensemble': self.neural_added,
                       'cross_model_ensemble': self.ensemble_added}[family]
            records.append(handler(ident))
            print(json.dumps(dict(status='verifying-added', completed=len(records), total=len(self.added_ids))), flush=True)
        require({r['candidate_id'] for r in records} == self.added_ids, 'added candidate coverage incomplete')
        validate_digest(sha(self.bank_path), self.bank_sha, 'added bank changed during verification')
        validate_digest(sha(self.parent_receipt_path), self.parent_receipt_sha, 'parent verification changed')
        validate_digest(sha(self.manifest_path), self.manifest_sha, 'cache manifest changed')
        return dict(status='passed', scope='verified-parent-base-plus-independent-added-predictions',
            bank_path=str(self.bank_path.relative_to(self.root)), bank_sha256=self.bank_sha,
            parent_verification_path=str(self.parent_receipt_path.relative_to(self.root)), parent_verification_sha256=self.parent_receipt_sha,
            parent_bank_sha256=sha(self.base_path), parent_candidates_rehashed=153,
            original_predictions_changed=False, added_candidates_recomputed=len(records), total_candidates=len(self.bank['scores']),
            protocol_sha256=FROZEN_PROTOCOL_SHA256, manifest_sha256=self.manifest_sha,
            verifier_sha256=sha(Path(__file__)), numerical_helper_sha256=sha(self.root/'tools/verify_search_predictions.py'),
            absolute_tolerance=TOLERANCE, relative_tolerance=0, max_added_error=max(r['max_error'] for r in records),
            labels_read=False, area_read=False, outer_metrics_computed=False,
            interpretation='Parent153 proof revalidated; all added native candidates checked on fixed input points and branch ensembles on every stored sample.',
            limitations=['Native tree/neural probability maps are spot-checked, not exhaustively regenerated.',
                         'Supervision follow-up model families are explicitly unsupported and require a separate verifier.'],
            files=self.files, added_candidates=records)


def self_test():
    rejected = []
    values = {'a': np.array([[.1, .8]], dtype=np.float32), 'b': np.array([[.9, .4]], dtype=np.float32),
              'c': np.array([[.3, .2]], dtype=np.float32)}
    components = [dict(model_id=n, weight=w) for n, w in zip(values, (.2, .3, .5))]
    result = weighted_probabilities(components, values)
    direct = np.zeros((1, 2), dtype=np.float64)
    for component in components:
        direct += values[component['model_id']].astype(np.float64)*component['weight']
    require(np.array_equal(result, direct.astype(np.float32)), 'weighted reconstruction failed')
    wrong_mean = np.mean([values[n].astype(np.float64) for n in values], axis=0).astype(np.float32)
    tests = [
        ('shifted-score', lambda: compare_probabilities(np.roll(result, 1), result, 'shifted score')),
        ('unweighted-mean-substitution', lambda: compare_probabilities(wrong_mean, result, 'unweighted mean')),
        ('nonpositive-weight', lambda: weighted_probabilities([dict(model_id='a', weight=-.1), dict(model_id='b', weight=.6), dict(model_id='c', weight=.5)], values)),
        ('unnormalized-weights', lambda: weighted_probabilities([dict(model_id=n, weight=.5) for n in values], values)),
        ('unsupported-supervision-family', lambda: added_family(dict(family='supervision_tree', checkpoint=3200))),
        ('undeclared-neural-epoch', lambda: added_family(dict(family='neural_ensemble', checkpoint=256))),
        ('cross-branch-addition', lambda: check_originating({'admissions': {'0': ['x']}}, 'x', ['1'])),
        ('parent-score-binding-change', lambda: inherited_entries({'scores': {'base': {'sha256': 'old'}}}, {'scores': {'base': {'sha256': 'new'}}})),
        ('parent-branch-admission-change', lambda: inherited_entries({'scores': {'base': {}}, 'admissions': {'0': ['base']}}, {'scores': {'base': {}}, 'admissions': {'0': []}})),
    ]
    for name, call in tests:
        try:
            call()
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError('counterexample survived: '+name)
    with tempfile.TemporaryDirectory(prefix='added-prediction-parent-mutation-') as directory:
        path = Path(directory)/'parent.npy'
        np.save(path, values['a'])
        digest = sha(path)
        np.save(path, values['b'])
        try:
            validate_digest(sha(path), digest, 'parent probability bytes')
        except ValueError:
            rejected.append('changed-parent-probability-bytes')
        else:
            raise AssertionError('parent byte mutation survived')
    import torch
    class CoordinateModel(torch.nn.Module):
        def forward(self, x):
            return x[:, :1]
    x = np.broadcast_to(np.linspace(-2, 2, 65536, dtype=np.float32).reshape(1, 256, 256), (5, 256, 256)).copy()
    flat = np.array([0, 63, 64, 255, 16000, 65535], dtype=np.int64)
    reference = torch.sigmoid(torch.from_numpy(x[0].ravel()[flat])).numpy()
    for architecture in ('pixel_mlp_wide', 'local_cnn', 'unet_early'):
        direct = directly_forward_points(CoordinateModel(), architecture, x, flat)
        compare_probabilities(direct, reference, architecture+' clean coordinate sentinel')
        shifted = directly_forward_points(CoordinateModel(), architecture, x, np.roll(flat, 1))
        try:
            compare_probabilities(shifted, reference, architecture+' shifted coordinate sentinel')
        except ValueError:
            rejected.append(architecture+'-shifted-input-coordinates')
        else:
            raise AssertionError('coordinate mutation survived: '+architecture)
    return dict(status='passed', synthetic_only=True, real_bank_verified=False, coordinate_architectures_checked=3,
                weighted_accumulation='ordered float64 add -> float32', rejected_counterexamples=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--parent-verification', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    try:
        if args.self_test:
            print(json.dumps(self_test(), indent=2))
            return 0
        require(args.bank is not None and args.parent_verification is not None and args.output is not None,
                '--bank, --parent-verification and --output required')
        require(not args.output.exists(), 'refuse to overwrite added verification receipt')
        result = AddedVerifier(ROOT, args.bank, args.parent_verification).run()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({k: v for k, v in result.items() if k not in ('files', 'added_candidates')}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

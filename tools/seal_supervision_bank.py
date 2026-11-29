"""Seal a complete, admitted supervision follow-up into a parent ensembled bank.

No fitting, input images, labels or areas are read. All required budgets, epochs,
three seeds and provenance must validate before any new output is written.
"""
from pathlib import Path
import argparse
import copy
import json
import re
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, checked_path, sha, require, validate_digest
from prepare_supervision_cache import FOLLOWUP_SHA256, PARENT_MANIFEST_SHA256

BUDGETS = [2048, 8192, 32768]
TREE_EPOCHS = [100, 400, 1600, 3200]
NEURAL_EPOCHS = [8, 32, 64]
ARMS = ['dense_fixed', 'sparse_cycle', 'dense_cycle']
PARAMETERS = {'pixel_mlp_wide': 32385, 'local_cnn': 3073, 'unet_early': 29905}
HELPERS = {
    'tree': {'run_supervision_tree.py', 'prepare_supervision_cache.py', 'verify_supervision_cache.py', 'search_protocol_checker.py'},
    'neural': {'run_supervision_neural.py', 'prepare_supervision_cache.py', 'search_protocol_checker.py', 'search_neural_models.py', 'run_search_neural.py', 'structure_models.py'}}


def tree_id(config, budget, epoch):
    return f'sup-tree-{config}-b{budget}@{epoch}'


def neural_id(config, arm, epoch):
    return f'sup-neural-{config}-{arm}@{epoch}'


class Sealer:
    def __init__(self, root, p, f, old, new, binding, parent_path, tree_admission, neural_admission):
        self.root, self.p, self.f, self.old, self.new, self.binding = Path(root).resolve(), p, f, old, new, binding
        self.parent_path = Path(parent_path).resolve()
        self.parent_hash = sha(self.parent_path)
        self.parent = json.loads(self.parent_path.read_text())
        require(self.parent['status'] == 'sealed' and self.parent['scope'] == 'complete_base_bank' and
                self.parent['protocol_sha256'] == binding['parent_protocol_sha256'] and
                self.parent['manifest_sha256'] == binding['parent_manifest_sha256'], 'parent bank binding mismatch')
        require(set(self.parent['admissions']) == {'0', '1', '2', 'final'}, 'parent branch population')
        require(set(self.parent['scores']) == set(self.parent['expected_candidate_ids']) and
                len(self.parent['expected_candidate_ids']) == len(self.parent['scores']), 'parent bank population mismatch')
        self.bank = copy.deepcopy(self.parent)
        self.bank.setdefault('model_files', {})
        self.added, self.generated = {}, {}
        self.sources = self.bank['sources']
        for relative, digest in list(self.sources.items()):
            require(Path(relative).suffix == '.json', 'parent source must be JSON')
            self.pin(checked_path(self.root, relative), digest)
        for relative, digest in list(self.bank['model_files'].items()):
            self.pin(checked_path(self.root, relative), digest)
        for entry in self.parent['scores'].values():
            self.probability(checked_path(self.root, entry['path']), entry['sha256'])
            for component in entry.get('components', []):
                if 'path' in component:
                    self.probability(checked_path(self.root, component['path']), component['sha256'])
        # Old banks bind model/checkpoint digests through source receipts rather
        # than a top-level model_files table. Resolve and preserve that evidence.
        for relative in self.parent['sources']:
            path = checked_path(self.root, relative)
            record = json.loads(path.read_text())
            if isinstance(record.get('models'), dict):
                for info in record['models'].values():
                    require('file' in info and 'sha256' in info, 'unsupported parent model receipt')
                    self.pin(checked_path(path.parent, info['file']), info['sha256'], model=True)
            match = re.fullmatch(r'prediction-(\d+)\.json', path.name)
            if match and 'checkpoint_sha256' in record:
                self.pin(path.parent/f'checkpoint-{match.group(1)}.pt', record['checkpoint_sha256'], model=True)
        self.tree_path, self.neural_path = Path(tree_admission).resolve(), Path(neural_admission).resolve()
        self.ta, self.na = self.source(self.tree_path), self.source(self.neural_path)
        for admission in (self.ta, self.na):
            require(admission['status'] == 'admitted' and admission['outer_scores_read'] is False, 'follow-up not admitted')
            for k, v in binding.items():
                require(admission[k] == v, 'admission protocol/manifest binding mismatch')
            selection = self.source(checked_path(self.root, admission['selection_path']), admission['selection_sha256'])
            require(selection['status'] == 'complete' and selection['scope'] == 'inner-selection-only' and
                    selection['outer_metrics_emitted'] is False and selection['protocol_sha256'] == binding['parent_protocol_sha256'] and
                    selection['manifest_sha256'] == binding['parent_manifest_sha256'], 'admission selection provenance mismatch')
        require(self.ta['configurations'] and self.na['configurations'], 'empty supervision admission')
        require(len({c['id'] for c in self.ta['configurations']}) == len(self.ta['configurations']), 'duplicate tree admission')
        require(len({c['parent_config_id'] for c in self.na['configurations']}) == len(self.na['configurations']), 'duplicate neural admission')

    def relative(self, path):
        path = Path(path).resolve()
        require(path.is_relative_to(self.root), 'artifact outside workspace')
        return str(path.relative_to(self.root))

    def pin(self, path, digest=None, model=False):
        relative = self.relative(path)
        actual = sha(path)
        if digest is not None:
            validate_digest(actual, digest, relative)
        if model:
            previous = self.bank['model_files'].get(relative)
            require(previous is None or previous == actual, 'model binding collision')
            self.bank['model_files'][relative] = actual
        return actual

    def source(self, path, digest=None):
        relative = self.relative(path)
        require(Path(path).suffix == '.json', 'source must be JSON metadata')
        actual = self.pin(path, digest)
        require(relative not in self.sources or self.sources[relative] == actual, 'source binding collision')
        self.sources[relative] = actual
        return json.loads(Path(path).read_text())

    def probability(self, path, digest):
        self.pin(path, digest)
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        require(array.shape == (146, 2048) and array.dtype == np.float32 and np.isfinite(array).all() and
                ((array >= 0) & (array <= 1)).all(), 'invalid probability shape/type/value')
        return array

    def check_binding(self, record, family, admission=None):
        for key, value in self.binding.items():
            require(record[key] == value, 'artifact protocol/manifest binding mismatch')
        require(set(record['script_hashes']) == HELPERS[family], 'producer helper population mismatch')
        for name, digest in record['script_hashes'].items():
            self.pin(self.root/'tools'/name, digest)
        if admission is not None:
            path = self.tree_path if family == 'tree' else self.neural_path
            require(record['admission_sha256'] == sha(path) and record['selection_sha256'] == admission['selection_sha256'] and
                    record['selection_path'] == admission['selection_path'], 'artifact admission/selection binding mismatch')

    def origins(self, actual, expected):
        require(actual == expected and actual and len(actual) == len(set(actual)) and
                set(actual) <= set(self.bank['admissions']), 'cross-branch or missing originating branch')

    def add(self, ident, entry, branches):
        require(ident not in self.bank['scores'] and ident not in self.added, 'candidate identity collision')
        self.origins(branches, branches)
        self.added[ident] = dict(entry, originating_branches=list(branches), binding=dict(self.binding))

    def trees(self):
        from run_supervision_tree import validate_admission
        selection = json.loads(checked_path(self.root, self.ta['selection_path']).read_text())
        for cfg in self.ta['configurations']:
            require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', cfg['id']), 'unsafe config id')
            require(cfg['budgets'] == BUDGETS and cfg['checkpoints'] == TREE_EPOCHS, 'incomplete tree budget/checkpoint ladder')
            for budget in BUDGETS:
                validate_admission(self.ta, self.p, self.binding, cfg['id'], budget, selection)
                folder = checked_path(self.root, self.f['output_dir'])/'tree'/f'{cfg["id"]}-b{budget}'
                training_path, prediction_path = folder/'training.json', folder/'predictions.json'
                training, prediction = self.source(training_path), self.source(prediction_path)
                require(training['status'] == 'trained' and training['config'] == cfg and training['budget'] == budget and
                        training['checkpoints'] == TREE_EPOCHS and prediction['status'] == 'complete' and
                        prediction['config_id'] == cfg['id'] and prediction['budget'] == budget, 'tree budget/configuration confusion')
                self.check_binding(training['binding'], 'tree', self.ta)
                require(prediction['binding'] == training['binding'], 'tree prediction binding mismatch')
                self.origins(training['originating_branches'], cfg['originating_branches'])
                self.origins(prediction['originating_branches'], cfg['originating_branches'])
                require(prediction['training_sha256'] == sha(training_path) and prediction['labels_read'] is False and
                        prediction['area_read'] is False and prediction['tile_ids'] == [r['id'] for r in self.old['dev_tiles']], 'tree prediction source/order mismatch')
                require(prediction['prediction_input_sha256'] == self.old['files']['dev_features.npy'], 'tree input fingerprint mismatch')
                require(training['training_arrays'] == {n: self.new['files'][n] for n in ('train_features.npy', 'train_y.npy', 'train_regions.npy')}, 'tree training data fingerprint mismatch')
                domains = ['pooled'] if cfg['domain'] == 'pooled' else ['east', 'west']
                require(set(training['models']) == set(domains) and set(prediction['scores']) == set(map(str, TREE_EPOCHS)), 'missing tree domain/checkpoint')
                models = {}
                for domain in domains:
                    info = training['models'][domain]
                    require(info['actual_rounds'] >= 3200 and info['checkpoint_iterations'] == TREE_EPOCHS, 'incomplete tree trajectory')
                    path = checked_path(folder, info['file'])
                    self.pin(path, info['sha256'], model=True)
                    models[domain] = dict(path=self.relative(path), sha256=info['sha256'])
                    stats = training['domain_statistics'][domain]
                    tiles = [t for t in self.new['tiles'] if domain == 'pooled' or t['region'] == domain]
                    require(stats['budget'] == budget and stats['domain'] == domain and stats['tile_count'] == len(tiles) and
                            stats['train_pixels'] == info['train_pixels'] == sum(min(budget, t['count']) for t in tiles), 'tree point/budget accounting mismatch')
                for epoch in TREE_EPOCHS:
                    info = prediction['scores'][str(epoch)]
                    path = checked_path(folder, info['file'])
                    require(path.name == f'sample_probs-{epoch}.npy', 'tree checkpoint score identity')
                    self.probability(path, info['sha256'])
                    self.add(tree_id(cfg['id'], budget, epoch), dict(family='tree_supervision', config_id=cfg['id'],
                        parent_config_id=cfg['parent_config_id'], budget=budget, checkpoint=epoch,
                        path=self.relative(path), sha256=info['sha256'], complexity=cfg['leaves']*epoch*len(domains),
                        training_path=self.relative(training_path), prediction_path=self.relative(prediction_path), models=models), cfg['originating_branches'])

    def neural(self):
        import torch
        from run_supervision_neural import validate_admission
        for admitted in self.na['configurations']:
            config_id = admitted['parent_config_id']
            require(len(admitted['seeds']) == 3 and len(set(admitted['seeds'])) == 3, 'all three unique neural seeds required')
            require(set(admitted['arms']) == set(ARMS) and len(admitted['arms']) == 3, 'incomplete neural arms')
            for arm in ARMS:
                for epoch in NEURAL_EPOCHS:
                    pieces, components = [], []
                    for seed in admitted['seeds']:
                        cfg, branches = validate_admission(self.na, self.p, self.binding, config_id, arm, seed, root=self.root)
                        require(cfg['checkpoints'] == NEURAL_EPOCHS, 'neural checkpoint ladder changed')
                        folder = checked_path(self.root, self.f['output_dir'])/'neural'/f'{config_id}-{arm}-s{seed}'
                        run_path, prediction_path = folder/'run.json', folder/f'prediction-{epoch}.json'
                        run, prediction = self.source(run_path), self.source(prediction_path)
                        require(run['status'] == 'complete' and run['final_epoch'] == 64 and run['configuration'] == cfg and
                                run['arm'] == arm and run['seed'] == seed and run['training_only'] is True and run['from_scratch'] is True, 'incomplete/wrong neural run')
                        self.check_binding(run['binding'], 'neural', self.na)
                        self.check_binding(prediction['binding'], 'neural')
                        require(all(run['binding'][k] == v for k, v in prediction['binding'].items()), 'neural prediction binding mismatch')
                        self.origins(run['originating_branches'], branches)
                        self.origins(prediction['originating_branches'], branches)
                        require(prediction['status'] == 'complete' and prediction['labels_read'] is False and prediction['metrics_computed'] is False and
                                prediction['tile_ids'] == [r['id'] for r in self.old['dev_tiles']], 'neural prediction source/order mismatch')
                        cp = folder/f'checkpoint-{epoch}.pt'
                        self.pin(cp, prediction['checkpoint_sha256'], model=True)
                        payload = torch.load(cp, map_location='cpu', weights_only=True)
                        require(payload['configuration'] == cfg and payload['epoch'] == epoch and payload['arm'] == arm and
                                payload['seed'] == seed and payload['binding'] == run['binding'], 'neural checkpoint identity/budget mismatch')
                        self.origins(payload['originating_branches'], branches)
                        require(payload['scheduler'] == dict(cycle_length=64, cycle_start=0, completed_cycle_epoch=epoch, recipe=cfg['recipe']), 'neural scheduler mismatch')
                        path = folder/f'sample_probs-{epoch}.npy'
                        array = self.probability(path, prediction['probabilities_sha256'])
                        pieces.append(array.astype(np.float64))
                        components.append(dict(seed=seed, path=self.relative(path), sha256=prediction['probabilities_sha256'],
                            checkpoint_path=self.relative(cp), checkpoint_sha256=prediction['checkpoint_sha256'],
                            run_path=self.relative(run_path), prediction_path=self.relative(prediction_path)))
                    require(len(components) == 3 and [c['seed'] for c in components] == cfg['seeds'], 'missing/duplicate neural seed')
                    ident = neural_id(config_id, arm, epoch)
                    self.generated[ident] = np.mean(pieces, axis=0).astype(np.float32)
                    self.add(ident, dict(family='neural_supervision_ensemble', config_id=config_id, parent_config_id=config_id,
                        architecture=cfg['architecture'], arm=arm, checkpoint=epoch, components=components,
                        complexity=PARAMETERS[cfg['architecture']]*3), branches)

    def seal(self, output):
        output = Path(output).resolve()
        self.relative(output)
        score_dir = output.parent/(output.stem+'-scores')
        require(not output.exists() and not score_dir.exists(), 'refuse to overwrite supervision seal')
        self.trees()
        self.neural()
        expected = {tree_id(c['id'], b, e) for c in self.ta['configurations'] for b in BUDGETS for e in TREE_EPOCHS}
        expected |= {neural_id(c['parent_config_id'], a, e) for c in self.na['configurations'] for a in ARMS for e in NEURAL_EPOCHS}
        require(set(self.added) == expected, 'incomplete supervision candidate population')
        validate_digest(sha(self.parent_path), self.parent_hash, 'parent bank changed during seal')
        for relative, digest in self.sources.items():
            self.pin(checked_path(self.root, relative), digest)
        for relative, digest in self.bank['model_files'].items():
            self.pin(checked_path(self.root, relative), digest)
        for entry in list(self.parent['scores'].values())+list(self.added.values()):
            if 'path' in entry:
                self.pin(checked_path(self.root, entry['path']), entry['sha256'])
            for component in entry.get('components', []):
                if 'path' in component:
                    self.pin(checked_path(self.root, component['path']), component['sha256'])
        # All sources, budgets, models and seeds have passed before creating output.
        score_dir.mkdir(parents=True)
        for ident, array in self.generated.items():
            path = score_dir/(ident+'.npy')
            with path.open('xb') as stream:
                np.save(stream, array, allow_pickle=False)
            self.added[ident].update(path=self.relative(path), sha256=sha(path))
        for ident, entry in self.added.items():
            self.bank['scores'][ident] = entry
            self.bank['expected_candidate_ids'].append(ident)
            for branch in entry['originating_branches']:
                self.bank['admissions'][branch].append(ident)
        self.bank.update(parent_bank_path=self.relative(self.parent_path), parent_bank_sha256=self.parent_hash,
            sealer_sha256=sha(Path(__file__)), supervision=dict(binding=self.binding,
                tree_admission_path=self.relative(self.tree_path), tree_admission_sha256=sha(self.tree_path),
                neural_admission_path=self.relative(self.neural_path), neural_admission_sha256=sha(self.neural_path),
                added_candidate_ids=sorted(self.added), budgets=BUDGETS, neural_arms=ARMS, labels_read=False, outer_metrics_computed=False))
        require(all(self.bank['scores'][k] == v for k, v in self.parent['scores'].items()), 'parent scores changed')
        with output.open('x') as stream:
            json.dump(self.bank, stream, indent=2, allow_nan=False)
            stream.write('\n')
        return dict(status='sealed', output=self.relative(output), parent_candidates=len(self.parent['scores']),
                    added_candidates=len(self.added), total_candidates=len(self.bank['scores']), labels_read=False, training_performed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--tree-admission', type=Path, required=True)
    parser.add_argument('--neural-admission', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        pp, fp = ROOT/'search_protocol.json', ROOT/'search_supervision_followup.json'
        validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
        validate_digest(sha(fp), FOLLOWUP_SHA256, 'followup')
        p, f = json.loads(pp.read_text()), json.loads(fp.read_text())
        pm, fm = checked_path(ROOT, p['cache_dir'])/'manifest.json', checked_path(ROOT, f['cache_dir'])/'manifest.json'
        validate_digest(sha(pm), PARENT_MANIFEST_SHA256, 'parent manifest')
        old, new = json.loads(pm.read_text()), json.loads(fm.read_text())
        binding = dict(parent_protocol_sha256=sha(pp), followup_protocol_sha256=sha(fp), parent_manifest_sha256=sha(pm), followup_manifest_sha256=sha(fm))
        require(new['parent_protocol_sha256'] == sha(pp) and new['followup_sha256'] == sha(fp) and
                new['parent_manifest_sha256'] == sha(pm) and new['training_ids'] == old['train_ids'], 'supervision manifest binding mismatch')
        sealer = Sealer(ROOT, p, f, old, new, binding, args.parent, args.tree_admission, args.neural_admission)
        require(all('ensemble-b'+b+'-top3' in sealer.parent['scores'] for b in ('0', '1', '2', 'final')), 'parent must be completed ensembled bank')
        from verify_search_predictions import candidate_set
        require(candidate_set(p, 'complete_base_bank') <= set(sealer.parent['scores']), 'parent omits original base candidates')
        validate_digest(sealer.parent['sealer_sha256'], sha(ROOT/'tools/extend_search_bank.py'), 'parent ensembled sealer')
        for path in (pp, fp, pm, fm):
            sealer.source(path)
        print(json.dumps(sealer.seal(args.output), indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

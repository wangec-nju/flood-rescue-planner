"""Nested full-pixel evaluation for the unified supervision bank.

Strict phases: provenance -> branch inner choices -> freeze all decisions -> OOF.
Only full-pixel finalists and the baseline can enter a branch comparison.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import predict_supervision_full as full
from search_protocol_checker import validate_label_access, validate_protocol
from search_selection import (BASELINE, tile_threshold_counts, branch_crossfit,
                              ranking_key, apply_thresholds, metrics)

ROOT = Path(__file__).resolve().parents[1]
require, sha = full.require, full.sha


def digest_decisions(decisions):
    return hashlib.sha256(json.dumps(decisions, sort_keys=True, allow_nan=False).encode()).hexdigest()


def index_binding(context):
    root = context['root']
    return {**context['binding'], 'bank_sha256': context['bank_sha256'],
        'selection_sha256': context['selection_sha256'],
        'bank_path': str(context['bank_path'].relative_to(root)),
        'selection_path': str(context['selection_path'].relative_to(root)),
        'helper_hashes': context['helper_hashes'], 'prediction_stage': 'supervision-unified'}


def validate_index(index_path, context):
    """Validate every score, receipt and model dependency before labels are opened."""
    root, union, specs = context['root'], context['union'], context['specs']
    index_path = full.path_in(root, index_path)
    output = full.path_in(root, context['f']['output_dir'])/'full-predictions'
    require(index_path == output/'index.json', 'index is not the independent supervision output')
    index = json.loads(index_path.read_text())
    expected = index_binding(context)
    require(index.get('status') == 'complete' and all(index.get(k) == v for k, v in expected.items()), 'index provenance mismatch')
    admissions = {branch: sorted(decision['admission_proposals']['full_pixel_finalists'])
                  for branch, decision in context['selection']['branches'].items()}
    require(index.get('branch_admissions') == admissions, 'index contains forged or missing finalists')
    require(set(index.get('models', {})) == set(union), 'index model/dependency population mismatch')
    rows = context['parent_manifest']['dev_tiles']
    require(len(rows) == 146 and len({r['id'] for r in rows}) == 146, 'development population must contain 146 unique tiles')
    for name, digest in context['helper_hashes'].items():
        require(sha(full.path_in(root/'tools', name)) == digest, 'prediction helper changed')
    arrays = {}
    for model, info in index['models'].items():
        folder = output/model
        score_path, receipt_path = full.path_in(root, info['scores_path']), full.path_in(root, info['receipt_path'])
        require(score_path == folder/'scores.npy' and receipt_path == folder/'receipt.json', 'model output path identity mismatch')
        require(sha(score_path) == info['scores_sha256'] and sha(receipt_path) == info['receipt_sha256'], 'score/receipt source changed')
        receipt = json.loads(receipt_path.read_text())
        require(receipt.get('status') == 'complete' and receipt.get('scores_sha256') == info['scores_sha256'], 'incomplete model receipt')
        require(receipt.get('shape') == [146, 256, 256] and receipt.get('dtype') == 'float32'
                and receipt.get('outside_input_mask') == 'NaN' and receipt.get('labels_read') is False
                and receipt.get('area_read') is False and receipt.get('metrics_computed') is False, 'prediction receipt domain/role mismatch')
        binding = receipt['binding']
        require(all(binding.get(k) == v for k, v in expected.items()) and binding.get('model_id') == model
                and binding.get('tile_ids') == [r['id'] for r in rows]
                and binding.get('domain') == 'input_mask' and binding.get('threads') == 4, 'model receipt binding mismatch')
        entry = union[model]
        for field in ('branch_admissions', 'dependency_branches', 'dependency_only'):
            require(binding.get(field) == entry[field], 'model receipt branch/dependency mismatch')
        require(info.get('dependency_only') == entry['dependency_only'], 'index dependency-only flag mismatch')
        dependencies = dict(specs[model]['dependencies'])
        if specs[model]['kind'] == 'ensemble':
            for component in specs[model]['components']:
                member = index['models'][component['model_id']]
                for path_key, hash_key in (('receipt_path', 'receipt_sha256'), ('scores_path', 'scores_sha256')):
                    dependencies[member[path_key]] = member[hash_key]
        require(binding.get('model_dependencies') == dependencies, 'model dependencies differ from verified resources')
        for path, digest in dependencies.items():
            require(sha(full.path_in(root, path)) == digest, 'model dependency source changed')
        array = np.load(score_path, mmap_mode='r', allow_pickle=False)
        require(array.shape == (146, 256, 256) and array.dtype == np.float32, 'full score shape/type mismatch')
        arrays[model] = array
    return index, arrays


class DiskTileReader:
    """Called only after CountCollector grants access to the requested label rows."""
    def __init__(self, context, arrays):
        self.context, self.arrays = context, arrays

    def __call__(self, model, position):
        context = self.context
        manifest = context['parent_manifest']
        row = manifest['dev_tiles'][position]
        cache = full.path_in(context['root'], context['p']['cache_dir'])
        relative = f'devtiles/{row["id"]}.npz'
        path = cache/relative
        require(sha(path) == manifest['files'][relative], 'evaluation label/area archive changed')
        with np.load(path, allow_pickle=False) as archive:
            valid, input_mask = archive['valid'], archive['input_mask']
            require(valid.shape == input_mask.shape == (256, 256) and valid.dtype == input_mask.dtype == np.bool_
                    and valid.any() and np.all(~valid | input_mask), 'invalid evaluation/input domain')
            # Label and area gather is deliberately below the caller's access gate.
            labels = archive['y'][valid]
            weights = archive['area'][valid]
            scores = self.arrays[model][position][valid]
        return scores, labels, weights


class CountCollector:
    def __init__(self, entries, grid, admissions, reader):
        require(len(entries) == 146 and len({r['id'] for r in entries}) == 146, '146 unique development rows required')
        self.entries, self.grid, self.admissions, self.reader = entries, grid, admissions, reader
        self.cache = {}
        self.decisions = None
        self.frozen_hash = None
        self.outer_started = False
        self.access_log = []

    def collect(self, model, positions, branch, outer=False):
        require(str(branch) in self.admissions, 'unregistered evaluation branch')
        allowed_models = {c.rsplit('/', 1)[0] for c in self.admissions[str(branch)]}
        require(model in allowed_models, 'dependency-only or unadmitted model cannot be scored')
        require(positions and len(positions) == len(set(positions))
                and all(isinstance(i, (int, np.integer)) and 0 <= i < len(self.entries) for i in positions), 'invalid tile positions')
        requested_ids = [self.entries[i]['id'] for i in positions]
        if outer:
            require(branch in (0, 1, 2) and self.frozen_hash is not None and self.decisions is not None, 'outer access before all choices freeze')
            require(digest_decisions(self.decisions) == self.frozen_hash, 'frozen decisions changed')
            expected = {i for i, row in enumerate(self.entries) if row['fold'] == branch}
            require(set(positions) == expected, 'outer access must match exactly its held-out fold')
            # The final-role whitelist can name one fold. It is used only after
            # choices freeze, for evaluation; no calibration follows this grant.
            granted = validate_label_access(self.entries, 'final', requested_ids, calibration_fold=branch)
            self.outer_started = True
        else:
            require(self.frozen_hash is None and not self.outer_started, 'inner selection cannot resume after freeze')
            granted = validate_label_access(self.entries, branch, requested_ids)
        require(tuple(requested_ids) == granted, 'label gate did not grant exactly requested rows')
        key = (model, tuple(positions))
        if key not in self.cache:
            counts = []
            for position in positions:
                self.access_log.append({'phase': 'outer' if outer else 'inner', 'branch': branch, 'id': self.entries[position]['id']})
                scores, labels, weights = self.reader(model, position)
                counts.append(tile_threshold_counts(np.asarray(scores)[None], np.asarray(labels)[None], np.asarray(weights)[None], self.grid)[0])
            self.cache[key] = np.stack(counts)
        return self.cache[key]

    def freeze(self, decisions):
        require(self.frozen_hash is None and not self.outer_started, 'decisions already frozen')
        require(set(decisions) == set(self.admissions) and {'0', '1', '2'} <= set(decisions), 'not all branch choices completed')
        for branch, decision in decisions.items():
            for role in ('choice', 'baseline'):
                require(decision[role]['candidate_id'] in self.admissions[branch], 'frozen candidate not admitted')
                require(set(decision[role]['refit_inner_thresholds']) == {'east', 'west'}
                        and all(t in self.grid for t in decision[role]['refit_inner_thresholds'].values()), 'frozen thresholds not registered')
        self.decisions = decisions
        self.frozen_hash = digest_decisions(decisions)
        return self.frozen_hash


def select_branch(branch_name, collector, bank):
    branch = 'final' if branch_name == 'final' else int(branch_name)
    allowed = collector.admissions[branch_name]
    require(BASELINE+'/global' in allowed and len(allowed) == len(set(allowed)), 'baseline/candidate admission mismatch')
    entries, grid = collector.entries, collector.grid
    positions = [i for i, row in enumerate(entries) if branch == 'final' or row['fold'] != branch]
    rows = [entries[i] for i in positions]
    evaluated = []
    for candidate in allowed:
        model, policy = candidate.rsplit('/', 1)
        counts = collector.collect(model, positions, branch)
        measured, transfers, thresholds = branch_crossfit(counts, rows, entries, branch, policy, grid)
        complexity = bank['scores'][model]['complexity']
        require(isinstance(complexity, (int, float)) and np.isfinite(complexity) and complexity > 0, 'invalid frozen model complexity')
        evaluated.append(dict(candidate_id=candidate, model_id=model, policy=policy, complexity=complexity,
            metrics=measured, transfers=transfers, refit_inner_thresholds=thresholds))
    baseline = next(r for r in evaluated if r['candidate_id'] == BASELINE+'/global')
    bound = baseline['metrics']['all']['area_f1']
    for row in evaluated:
        row['feasible'] = row['metrics']['all']['area_f1'] >= bound
    feasible = sorted([r for r in evaluated if r['feasible']], key=ranking_key)
    require(feasible, 'baseline must make at least one candidate feasible')
    return {'choice': feasible[0], 'baseline': baseline, 'ranking': sorted(evaluated, key=ranking_key),
            'interpretation': ('all-development model selection only; excluded from OOF' if branch == 'final'
                               else 'full-pixel inner selection excluding the corresponding outer fold')}


def evaluate_nested(entries, grid, admissions, bank, reader, freeze_callback=None):
    require(set(admissions) in ({'0', '1', '2'}, {'0', '1', '2', 'final'}), 'incomplete evaluation branches')
    collector = CountCollector(entries, grid, admissions, reader)
    decisions = {branch: select_branch(branch, collector, bank) for branch in admissions}
    decision_hash = collector.freeze(decisions)
    if freeze_callback is not None:
        freeze_callback(copy.deepcopy(decisions), decision_hash)
    oof, baseline_oof = np.full((146, 4), np.nan), np.full((146, 4), np.nan)
    visits = np.zeros(146, dtype=np.int64)
    folds, per_tile = [], []
    for branch in range(3):
        positions = [i for i, row in enumerate(entries) if row['fold'] == branch]
        rows = [entries[i] for i in positions]
        choice, reference = decisions[str(branch)]['choice'], decisions[str(branch)]['baseline']
        taken = {}
        for role, decision in (('selected', choice), ('baseline', reference)):
            counts = collector.collect(decision['model_id'], positions, branch, outer=True)
            thresholds = {region: grid.index(value) for region, value in decision['refit_inner_thresholds'].items()}
            taken[role] = apply_thresholds(counts, [row['region'] for row in rows], thresholds)
            (oof if role == 'selected' else baseline_oof)[positions] = taken[role]
        visits[positions] += 1
        folds.append({'fold': branch, 'candidate': choice['candidate_id'], 'thresholds': choice['refit_inner_thresholds'],
                      'selected': metrics(taken['selected'], rows), 'baseline': metrics(taken['baseline'], rows)})
        for j, row in enumerate(rows):
            per_tile.append({'id': row['id'], 'region': row['region'], 'block': row['block'], 'fold': branch,
                'candidate': choice['candidate_id'], 'threshold': choice['refit_inner_thresholds'][row['region']],
                'selected_area_confusion': taken['selected'][j].tolist(),
                'baseline_area_confusion': taken['baseline'][j].tolist()})
    require(np.all(visits == 1) and len(per_tile) == 146 and len({r['id'] for r in per_tile}) == 146
            and np.isfinite(oof).all() and np.isfinite(baseline_oof).all(), 'OOF must cover each development tile exactly once')
    require(digest_decisions(decisions) == decision_hash, 'choices changed during outer evaluation')
    order = {r['id']: i for i, r in enumerate(entries)}
    per_tile.sort(key=lambda row: order[row['id']])
    return {'status': 'complete', 'scope': 'seen-development nested full-pixel policy evaluation',
        'stage': 'supervision-unified', 'independent_test': False,
        'decisions_sha256_before_outer_evaluation': decision_hash, 'decisions': decisions,
        'outer_folds': folds, 'pooled_oof_selected': metrics(oof, entries), 'pooled_oof_baseline': metrics(baseline_oof, entries),
        'per_tile': per_tile, 'oof_tile_count': 146, 'oof_each_tile_once': True,
        'final_branch_is_all_development_selection': 'final' in decisions,
        'limitations': ['Previously observed development population, not a pristine independent test.',
            'OOF evaluates the selection procedure, not the final all-development chosen model.',
            'Only branch-admitted full-fidelity finalists were compared; dependency-only models were not candidates.',
            'The supervision follow-up is adaptive research, not evidence of a global optimum.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    index_path = full.path_in(ROOT, args.index)
    output = full.path_in(ROOT, args.output)
    require(not output.exists(), 'refuse to overwrite evaluation')
    index = json.loads(index_path.read_text())
    context = full.load_context(index['bank_path'], index['selection_path'])
    validate_protocol(context['p'])
    require(output.is_relative_to(full.path_in(ROOT, context['f']['output_dir'])), 'evaluation output must remain in the supervision stage')
    index, arrays = validate_index(index_path, context)
    index_hash = sha(index_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    freeze_path = output.with_name(output.stem+'-decisions-before-outer.json')
    def freeze(decisions, decision_hash):
        snapshot = {'status': 'frozen-before-outer-evaluation', 'stage': 'supervision-unified',
            **context['binding'], 'index_sha256': index_hash, 'index_path': str(index_path.relative_to(ROOT)),
            'bank_sha256': context['bank_sha256'], 'selection_sha256': context['selection_sha256'],
            'decisions_sha256': decision_hash, 'decisions': decisions, 'script_sha256': sha(Path(__file__))}
        if freeze_path.exists():
            require(json.loads(freeze_path.read_text()) == snapshot, 'existing decision freeze differs')
        else:
            with freeze_path.open('x') as stream:
                json.dump(snapshot, stream, indent=2, allow_nan=False)
                stream.write('\n')
    result = evaluate_nested(context['parent_manifest']['dev_tiles'], context['p']['thresholds']['grid'],
        index['branch_admissions'], context['bank'], DiskTileReader(context, arrays), freeze)
    require(sha(index_path) == index_hash, 'prediction index changed during evaluation')
    result.update(**context['binding'], protocol_sha256=context['binding']['parent_protocol_sha256'],
        manifest_sha256=context['binding']['parent_manifest_sha256'], index_sha256=index_hash,
        index_path=str(index_path.relative_to(ROOT)), script_sha256=sha(Path(__file__)),
        selection_helper_sha256=sha(ROOT/'tools/search_selection.py'),
        full_predictor_sha256=sha(ROOT/'tools/predict_supervision_full.py'),
        bank_sha256=context['bank_sha256'], selection_sha256=context['selection_sha256'],
        decisions_freeze_path=str(freeze_path.relative_to(ROOT)), decisions_freeze_sha256=sha(freeze_path))
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'complete', 'output': str(output),
                      'selected': result['pooled_oof_selected'], 'baseline': result['pooled_oof_baseline']}))


if __name__ == '__main__':
    main()

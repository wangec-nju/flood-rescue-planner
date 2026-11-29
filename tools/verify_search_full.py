"""Independent full OOF boolean recomputation after evaluator output exists.

Does not import evaluator/scorer metrics or threshold-count functions. Uses each
frozen outer-fold decision's score >= threshold directly on the full valid domain.
Checks provenance, branch/policy admission and per-tile/pooled arithmetic. This
verifies the evaluated policy, not the optional all-development final model, and
does not independently repeat hyperparameter or threshold selection.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, checked_path, validate_digest

BASELINE = 'tree-l15-raw-pooled-n1@100/global'


def direct_confusion(scores, labels, valid, area, threshold, input_mask=None):
    require(scores.shape == labels.shape == valid.shape == area.shape, 'full tile shape mismatch')
    require(valid.dtype == np.bool_ and np.isin(labels[valid], [0, 1]).all(), 'invalid full evaluation domain')
    require(np.isfinite(area).all() and (area > 0).all(), 'invalid area weights')
    require(np.isfinite(scores[valid]).all() and ((scores[valid] >= 0) & (scores[valid] <= 1)).all(),
            'invalid scored probabilities')
    if input_mask is not None:
        require(input_mask.dtype == np.bool_ and input_mask.shape == valid.shape and (~valid | input_mask).all(),
                'valid pixels outside input mask')
        require(np.isnan(scores[~input_mask]).all(), 'scores outside input mask are not NaN')
        require(np.isfinite(scores[input_mask]).all() and
                ((scores[input_mask] >= 0) & (scores[input_mask] <= 1)).all(), 'invalid input-domain scores')
    positive = labels == 1
    predicted = scores.astype(np.float64) >= float(threshold)
    masks = (valid & predicted & positive, valid & predicted & ~positive,
             valid & ~predicted & positive, valid & ~predicted & ~positive)
    return np.array([np.sum(area[mask], dtype=np.float64) for mask in masks])


def independent_metrics(counts, rows):
    result = {}
    for region in ('all', 'east', 'west'):
        positions = [i for i, row in enumerate(rows) if region == 'all' or row['region'] == region]
        require(positions, 'empty regional metric')
        values = np.asarray(counts)[positions]
        tp, fp, fn, tn = np.sum(values, axis=0, dtype=np.float64)
        denominator = 2*tp+fp+fn
        result[region] = dict(area_f1=float(2*tp/denominator) if denominator else 0.,
            recall=float(tp/(tp+fn)) if tp+fn else None,
            fpr=float(fp/(fp+tn)) if fp+tn else None,
            fp_km2=float(fp/1e6), fn_km2=float(fn/1e6),
            signed_bias_km2=float((fp-fn)/1e6),
            tile_area_mae_km2=float(np.mean(np.abs(values[:, 1]-values[:, 2]))/1e6),
            tile_count=len(positions), block_count=len({rows[i]['block'] for i in positions}))
    return result


def numeric_equal(actual, expected, description):
    if expected is None:
        require(actual is None, description+': expected undefined metric')
        return
    require(isinstance(actual, (int, float)) and np.isfinite(actual) and
            np.isclose(actual, expected, rtol=1e-10, atol=1e-10), description+': metric mismatch')


def compare_metrics(actual, expected, description):
    require(set(actual) == set(expected), description+': metric regions mismatch')
    for region, fields in expected.items():
        require(set(actual[region]) == set(fields), description+': metric fields mismatch')
        for name, value in fields.items():
            numeric_equal(actual[region][name], value, f'{description}/{region}/{name}')


def expected_union(bank, selection, protocol):
    base = {f'{cfg["id"]}@{n}' for family in ('tree', 'neural')
            for cfg in protocol[family]['configurations'] for n in cfg['checkpoints']}
    require(base <= set(bank['scores']), 'incomplete sealed base bank')
    require(set(selection['branches']) in ({'0', '1', '2'}, {'0', '1', '2', 'final'}), 'wrong branch population')
    union, admitted = {}, {}
    def member(name, branch, stack):
        require(name not in stack and name in bank['scores'], 'missing/cyclic ensemble dependency')
        require(name in base or name in bank.get('admissions', {}).get(branch, []), 'cross-branch model admission')
        record = union.setdefault(name, dict(branch_admissions={}, dependency_branches=set()))
        record['dependency_branches'].add(branch)
        info = bank['scores'][name]
        if info['family'] == 'cross_model_ensemble':
            components = info['components']
            require(len(components) == 3 and len({c['model_id'] for c in components}) == 3, 'ensemble member population')
            for c in components:
                require(c['model_id'] in base, 'ensemble member outside base bank')
                member(c['model_id'], branch, stack+[name])
    for branch, decision in selection['branches'].items():
        require(str(decision['branch']) == branch, 'selection branch identity mismatch')
        candidates = decision['admission_proposals']['full_pixel_finalists']
        require(BASELINE in candidates and len(candidates) == len(set(candidates)), 'invalid finalist population')
        ranking = {r['candidate_id']: r for r in decision['ranking']}
        require(len(ranking) == len(decision['ranking']), 'duplicate ranking id')
        admitted[branch] = sorted(candidates)
        for candidate in candidates:
            name, policy = candidate.rsplit('/', 1)
            require(policy in protocol['thresholds']['policies'] and candidate in ranking, 'unranked/invalid finalist policy')
            row = ranking[candidate]
            require(row['model_id'] == name and row['policy'] == policy and row['feasible'] is True, 'finalist identity/feasibility mismatch')
            member(name, branch, [])
            union[name]['branch_admissions'].setdefault(branch, []).append(candidate)
    for row in union.values():
        row['branch_admissions'] = {b: sorted(v) for b, v in row['branch_admissions'].items()}
    return union, admitted


def verify(root, result_path):
    root = Path(root).resolve()
    result_path = Path(result_path).resolve()
    require(result_path.is_relative_to(root), 'evaluation output outside root')
    result = json.loads(result_path.read_text())
    require(result['status'] == 'complete' and result['independent_test'] is False, 'not a seen-development evaluation')
    pp = root/'search_protocol.json'
    validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
    validate_digest(result['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'evaluation protocol')
    p = json.loads(pp.read_text())
    validate_digest(sha(root/'tools/evaluate_search_full.py'), result['script_sha256'], 'evaluation source')
    validate_digest(sha(root/'tools/search_selection.py'), result['selection_helper_sha256'], 'selection helper')
    index_path = checked_path(root, result['index_path'])
    validate_digest(sha(index_path), result['index_sha256'], 'full index')
    index = json.loads(index_path.read_text())
    require(index['status'] == 'complete', 'incomplete full index')
    bank_path, selection_path = Path(index['bank_path']).resolve(), Path(index['selection_path']).resolve()
    require(bank_path.is_relative_to(root) and selection_path.is_relative_to(root), 'upstream path outside root')
    validate_digest(sha(bank_path), index['bank_sha256'], 'bank')
    validate_digest(sha(selection_path), index['selection_sha256'], 'sample selection')
    bank, selection = json.loads(bank_path.read_text()), json.loads(selection_path.read_text())
    require(bank['status'] == 'sealed' and bank['scope'] == 'complete_base_bank', 'incomplete bank')
    require(selection['status'] == 'complete' and selection['scope'] == 'inner-selection-only' and
            selection['outer_metrics_emitted'] is False and selection['bank_scope'] == 'complete_base_bank', 'wrong sample selection scope')
    require(selection['sealed_bank'] == bank and selection['sealed_bank_sha256'] == sha(bank_path), 'sample selection bank mismatch')
    cache = checked_path(root, p['cache_dir'])
    mp = cache/'manifest.json'
    manifest_sha = sha(mp)
    m = json.loads(mp.read_text())
    for name, data in [('evaluation', result), ('index', index), ('bank', bank), ('selection', selection)]:
        validate_digest(data['manifest_sha256'], manifest_sha, name+' manifest')
        validate_digest(data['protocol_sha256'], FROZEN_PROTOCOL_SHA256, name+' protocol')
    validate_digest(m['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'cache protocol')
    entries = m['dev_tiles']
    require(len(entries) == 146 and len({r['id'] for r in entries}) == 146, 'development population mismatch')
    union, admissions = expected_union(bank, selection, p)
    require(index['branch_admissions'] == admissions and set(index['models']) == set(union), 'index union/admission mismatch')
    arrays = {}
    for name, info in index['models'].items():
        score_path = checked_path(root, info['scores_path'])
        rp = checked_path(root, info['receipt_path'])
        validate_digest(sha(score_path), info['scores_sha256'], 'full scores')
        validate_digest(sha(rp), info['receipt_sha256'], 'full receipt')
        receipt = json.loads(rp.read_text())
        require(receipt['status'] == 'complete' and receipt['scores_sha256'] == info['scores_sha256'] and
                receipt['labels_read'] is False and receipt['metrics_computed'] is False, 'full prediction receipt mismatch')
        binding = receipt['binding']
        for field in ('bank_sha256', 'selection_sha256', 'protocol_sha256', 'manifest_sha256'):
            require(binding[field] == index[field], 'full receipt provenance mismatch')
        require(binding['model_id'] == name and binding['tile_ids'] == [r['id'] for r in entries], 'full tile/model order mismatch')
        expected = union[name]
        require({b: sorted(v) for b, v in binding['branch_admissions'].items()} == expected['branch_admissions'], 'receipt branch admission mismatch')
        require(set(binding['dependency_branches']) == expected['dependency_branches'] and
                binding['dependency_only'] == info['dependency_only'] == (not bool(expected['branch_admissions'])), 'dependency-only model promoted to finalist')
        for relative, digest in binding['model_dependencies'].items():
            validate_digest(sha(checked_path(root, relative)), digest, 'full model dependency')
        for relative, digest in binding['helper_hashes'].items():
            validate_digest(sha(checked_path(root/'tools', relative)), digest, 'full helper')
        array = np.load(score_path, mmap_mode='r', allow_pickle=False)
        require(array.shape == (146, 256, 256) and array.dtype == np.float32, 'full score shape/dtype')
        arrays[name] = array
    decisions = result['decisions']
    digest = hashlib.sha256(json.dumps(decisions, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(digest == result['decisions_sha256_before_outer_evaluation'], 'decisions changed after freeze')
    require(set(decisions) == set(admissions), 'decision branch population mismatch')
    stored_tiles = {r['id']: r for r in result['per_tile']}
    require(len(stored_tiles) == len(result['per_tile']) == len(entries) and set(stored_tiles) == {r['id'] for r in entries}, 'OOF tile population mismatch')
    selected, baseline = np.empty((146, 4)), np.empty((146, 4))
    max_error = 0.
    for i, row in enumerate(entries):
        branch = str(row['fold'])
        require(branch in ('0', '1', '2'), 'OOF may not use final all-development branch')
        decision = decisions[branch]
        file = cache/'devtiles'/f'{row["id"]}.npz'
        validate_digest(sha(file), m['files'][str(file.relative_to(cache))], 'full evaluation tile')
        with np.load(file, allow_pickle=False) as z:
            labels, valid, area, mask = z['y'], z['valid'], z['area'], z['input_mask']
        stored = stored_tiles[row['id']]
        require((stored['fold'], stored['region'], stored['block']) == (row['fold'], row['region'], row['block']), 'OOF tile identity mismatch')
        for key, target in [('choice', selected), ('baseline', baseline)]:
            picked = decision[key]
            candidate = picked['candidate_id']
            require(candidate in admissions[branch], 'unadmitted full decision')
            name, policy = candidate.rsplit('/', 1)
            require(name == picked['model_id'] and policy == picked['policy'], 'full decision identity mismatch')
            if key == 'baseline':
                require(candidate == BASELINE, 'baseline identity changed')
            thresholds = picked['refit_inner_thresholds']
            require(set(thresholds) == {'east', 'west'} and all(t in p['thresholds']['grid'] for t in thresholds.values()), 'threshold outside frozen grid')
            require(policy != 'global' or thresholds['east'] == thresholds['west'], 'global policy has regional thresholds')
            threshold = thresholds[row['region']]
            target[i] = direct_confusion(arrays[name][i], labels, valid, area, threshold, mask)
            field = 'selected_area_confusion' if key == 'choice' else 'baseline_area_confusion'
            saved = np.asarray(stored[field], dtype=np.float64)
            require(saved.shape == (4,) and np.isfinite(saved).all() and
                    np.allclose(saved, target[i], rtol=1e-10, atol=1e-5), 'per-tile direct boolean confusion mismatch')
            max_error = max(max_error, float(np.max(np.abs(saved-target[i]))))
            if key == 'choice':
                require(stored['candidate'] == candidate and stored['threshold'] == threshold, 'per-tile frozen decision mismatch')
    pooled_selected, pooled_baseline = independent_metrics(selected, entries), independent_metrics(baseline, entries)
    compare_metrics(result['pooled_oof_selected'], pooled_selected, 'pooled selected')
    compare_metrics(result['pooled_oof_baseline'], pooled_baseline, 'pooled baseline')
    folds = {r['fold']: r for r in result['outer_folds']}
    require(set(folds) == {0, 1, 2} and len(result['outer_folds']) == 3, 'outer fold population mismatch')
    for fold in range(3):
        positions = [i for i, r in enumerate(entries) if r['fold'] == fold]
        rows = [entries[i] for i in positions]
        choice = decisions[str(fold)]['choice']
        require(folds[fold]['candidate'] == choice['candidate_id'] and folds[fold]['thresholds'] == choice['refit_inner_thresholds'], 'outer fold choice mismatch')
        compare_metrics(folds[fold]['selected'], independent_metrics(selected[positions], rows), f'fold {fold} selected')
        compare_metrics(folds[fold]['baseline'], independent_metrics(baseline[positions], rows), f'fold {fold} baseline')
    return dict(status='passed', scope='independent-full-domain-OOF-boolean-recomputation',
        protocol_sha256=FROZEN_PROTOCOL_SHA256, manifest_sha256=manifest_sha,
        evaluation_path=str(result_path.relative_to(root)), evaluation_sha256=sha(result_path),
        verifier_sha256=sha(Path(__file__)), verified_tiles=146, verified_outer_folds=3,
        direct_decisions_per_tile=2, max_confusion_absolute_error_m2=max_error,
        pooled_oof_selected=pooled_selected, pooled_oof_baseline=pooled_baseline,
        independent_test=False, final_all_development_model_evaluated=False,
        interpretation='OOF selection-policy arithmetic verified; optional final all-development choice has no independent score.',
        limitations=['Does not repeat inner candidate selection or prove the unseen-label discipline; separate synthetic mutation tests cover that property.',
                     'Uses hash-bound cached labels, valid masks and geodesic areas; does not re-derive reference-label semantics.'])


def self_test():
    scores = np.array([[.5, .9], [.1, np.nan]], dtype=np.float32)
    labels = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    valid = np.array([[True, True], [True, False]])
    area = np.array([[2., 3.], [5., 7.]])
    result = direct_confusion(scores, labels, valid, area, .5, valid)
    require(np.array_equal(result, [2., 3., 5., 0.]), 'direct weighted confusion failed')
    rejected = []
    bad = scores.copy()
    bad[1, 1] = 0.
    try:
        direct_confusion(bad, labels, valid, area, .5, valid)
    except ValueError:
        rejected.append('score-outside-input-domain')
    else:
        raise AssertionError('invalid-domain counterexample survived')
    try:
        numeric_equal(.9, .2, 'fabricated F1')
    except ValueError:
        rejected.append('fabricated-metric')
    else:
        raise AssertionError('fabricated metric counterexample survived')
    return dict(status='passed', synthetic_only=True, real_evaluation_verified=False, rejected_counterexamples=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    try:
        if args.self_test:
            print(json.dumps(self_test(), indent=2))
            return 0
        require(args.evaluation is not None and args.output is not None, '--evaluation and --output required')
        require(not args.output.exists(), 'refuse to overwrite verification receipt')
        result = verify(ROOT, args.evaluation)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

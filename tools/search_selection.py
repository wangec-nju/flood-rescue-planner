"""Independent inner selection; never evaluates or emits held-out outer metrics.

A complete sealed bank is mandatory. Base candidate IDs are config_id@checkpoint.
Each seal scores entry has path, sha256, and positive numerical complexity.
The scorer reads only inner label rows after validate_label_access. Optional final
branch uses three-way cross-fitting for seen-development selection, not testing.
"""
from pathlib import Path
import argparse
import json
import tempfile
import numpy as np
from search_protocol_checker import (ROOT, FROZEN_PROTOCOL_SHA256, require, sha,
    validate_digest, validate_protocol, validate_development,
    validate_label_access, validate_branch_admission, checked_path)

BASELINE = 'tree-l15-raw-pooled-n1@100'


def base_candidates(protocol):
    return {f'{c["id"]}@{n}' for family in ('tree', 'neural')
            for c in protocol[family]['configurations'] for n in c['checkpoints']}


def validate_bank(seal, score_paths, protocol, manifest_sha256, root=ROOT):
    require(seal.get('status') == 'sealed', 'unsealed / partial bank cannot be scored')
    validate_digest(seal['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'bank protocol')
    validate_digest(seal['manifest_sha256'], manifest_sha256, 'bank manifest')
    expected = seal['expected_candidate_ids']
    require(len(expected) == len(set(expected)), 'duplicate sealed candidate')
    scope = seal.get('scope', 'complete_base_bank')
    require(scope in ('tree_family', 'complete_base_bank'), 'unsupported bank scope')
    base = base_candidates(protocol)
    if scope == 'tree_family':
        require(set(expected) == {n for n in base if n.startswith('tree-')},
                'tree-family bank must contain exactly all 108 tree checkpoints')
    else:
        require(base <= set(expected), 'partial bank missing predefined base candidates')
    require(set(expected) == set(score_paths) == set(seal['scores']), 'sealed bank population mismatch')
    require(BASELINE in score_paths, 'baseline missing')
    for name, path in score_paths.items():
        info = seal['scores'][name]
        resolved = checked_path(root, info['path'])
        require(Path(path).resolve() == resolved, 'score path differs from seal')
        validate_digest(sha(resolved), info['sha256'], 'score ' + name)
        require(isinstance(info['complexity'], (int, float)) and
                np.isfinite(info['complexity']) and info['complexity'] > 0, 'missing candidate complexity')
    admissions = seal.get('admissions', {})
    for branch, names in admissions.items():
        require(str(branch) in ('0', '1', '2', 'final'), 'unknown admission branch')
        require(len(names) == len(set(names)) and set(names) <= set(expected), 'invalid branch admission population')
    extensions = set(expected) - base_candidates(protocol)
    admitted_union = {n for names in admissions.values() for n in names}
    require(extensions <= admitted_union, 'extension lacks originating branch')


def tile_threshold_counts(scores, labels, weights, grid):
    """Area [TP, FP, FN, TN] by tile and threshold, >= semantics.

    Binning each score by number of passed thresholds avoids N*101 boolean masks.
    The implementation is independent of both training and prediction programs.
    """
    require(scores.shape == labels.shape == weights.shape and scores.ndim == 2, 'count array shape mismatch')
    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), 'invalid probability')
    require(np.isin(labels, [0, 1]).all() and np.isfinite(weights).all() and (weights > 0).all(), 'invalid label/weight')
    grid = np.asarray(grid, dtype=np.float64)
    require(grid.ndim == 1 and np.all(np.diff(grid) > 0), 'unordered thresholds')
    result = np.empty((len(scores), len(grid), 4), dtype=np.float64)
    for i, (s, y, w) in enumerate(zip(scores, labels, weights)):
        bins = np.searchsorted(grid, s.astype(np.float64), side='right')
        positive = y == 1
        yes = np.bincount(bins[positive], weights=w[positive], minlength=len(grid)+1)
        no = np.bincount(bins[~positive], weights=w[~positive], minlength=len(grid)+1)
        tp, fp = np.cumsum(yes[::-1])[::-1][1:], np.cumsum(no[::-1])[::-1][1:]
        result[i, :, 0], result[i, :, 1] = tp, fp
        result[i, :, 2], result[i, :, 3] = yes.sum()-tp, no.sum()-fp
    # Float subtraction may leave sub-ulp negative residuals.
    return np.maximum(result, 0.)


def f1(counts):
    tp, fp, fn = np.moveaxis(np.asarray(counts)[..., :3], -1, 0)
    den = 2*tp+fp+fn
    return np.divide(2*tp, den, out=np.zeros_like(den, dtype=np.float64), where=den > 0)


def select_thresholds(counts, regions, policy):
    require(policy in ('global', 'regional'), 'unknown threshold policy')
    regions = np.asarray(regions)
    selection = {}
    for region in ('east', 'west'):
        take = np.ones(len(regions), dtype=bool) if policy == 'global' else regions == region
        require(take.any(), 'calibration region empty')
        total = counts[take].sum(axis=0)
        require((total[:, 0]+total[:, 2]).max() > 0, 'calibration region has no positives')
        # np.argmax picks the lowest grid threshold on exact ties, as frozen.
        selection[region] = int(np.argmax(f1(total)))
    return selection


def apply_thresholds(counts, regions, thresholds):
    return np.stack([row[thresholds[region]] for row, region in zip(counts, regions)])


def metrics(tile_counts, rows):
    result = {}
    for region in ('all', 'east', 'west'):
        chosen = np.array([region == 'all' or r['region'] == region for r in rows])
        require(chosen.any(), 'selection region empty')
        c = tile_counts[chosen]
        tp, fp, fn, tn = c.sum(axis=0)
        result[region] = dict(area_f1=float(f1(c.sum(axis=0))),
            recall=float(tp/(tp+fn)) if tp+fn else None,
            fpr=float(fp/(fp+tn)) if fp+tn else None,
            fp_km2=float(fp/1e6), fn_km2=float(fn/1e6),
            signed_bias_km2=float((fp-fn)/1e6),
            tile_area_mae_km2=float(np.abs(c[:, 1]-c[:, 2]).mean()/1e6),
            tile_count=int(chosen.sum()), block_count=len({r['block'] for r, keep in zip(rows, chosen) if keep}))
    return result


def branch_crossfit(counts, rows, all_entries, branch, policy, grid):
    """counts/rows must contain only this branch's allowed inner population."""
    validate_label_access(all_entries, branch, [r['id'] for r in rows])
    folds = sorted({r['fold'] for r in rows})
    require(len(folds) == (3 if branch == 'final' else 2), 'invalid crossfit fold count')
    result = np.empty((len(rows), 4), dtype=np.float64)
    regions = np.array([r['region'] for r in rows])
    row_folds = np.array([r['fold'] for r in rows])
    transfers = []
    for evaluation_fold in folds:
        fit = row_folds != evaluation_fold
        evaluate = ~fit
        calibration_ids = [r['id'] for r, yes in zip(rows, fit) if yes]
        if branch == 'final':
            # Validate as an outer split first: final threshold fitting still excludes
            # the current crossfit evaluation fold, despite final's broader access.
            validate_label_access(all_entries, evaluation_fold, calibration_ids)
        else:
            calibration_fold = next(f for f in folds if f != evaluation_fold)
            validate_label_access(all_entries, branch, calibration_ids, calibration_fold=calibration_fold)
        selected = select_thresholds(counts[fit], regions[fit], policy)
        result[evaluate] = apply_thresholds(counts[evaluate], regions[evaluate], selected)
        transfers.append(dict(calibration_folds=sorted(set(row_folds[fit].tolist())),
                              inner_evaluation_fold=int(evaluation_fold),
                              thresholds={r: float(grid[k]) for r, k in selected.items()}))
    # Fit on A+B for a later, separate outer evaluator; do not evaluate outer here.
    validate_label_access(all_entries, branch, [r['id'] for r in rows])
    refit = select_thresholds(counts, regions, policy)
    return metrics(result, rows), transfers, {r: float(grid[k]) for r, k in refit.items()}


def ranking_key(row):
    return (-row['metrics']['west']['area_f1'], -row['metrics']['all']['area_f1'],
            row['metrics']['west']['tile_area_mae_km2'], row['complexity'], row['candidate_id'])


def decide_branch(evaluated, branch, protocol):
    baseline_id = BASELINE + '/global'
    require(baseline_id in {r['candidate_id'] for r in evaluated}, 'crossfit baseline absent')
    baseline = next(r for r in evaluated if r['candidate_id'] == baseline_id)
    bound = baseline['metrics']['all']['area_f1']
    for row in evaluated:
        row['feasible'] = row['metrics']['all']['area_f1'] >= bound
        row['delta_west_vs_baseline'] = row['metrics']['west']['area_f1'] - baseline['metrics']['west']['area_f1']
        row['delta_all_vs_baseline'] = row['metrics']['all']['area_f1'] - bound
    ranked = sorted(evaluated, key=ranking_key)
    feasible = [r for r in ranked if r['feasible']]
    require(feasible, 'no feasible candidate, baseline must be feasible')
    base = base_candidates(protocol)
    def distinct(rows, key, limit):
        seen, answer = set(), []
        for row in rows:
            value = key(row)
            if value not in seen:
                answer.append(row)
                seen.add(value)
                if len(answer) == limit:
                    break
        return answer
    # Training-budget exploration must not silently omit an architecture merely
    # because its lower-budget candidates fail the deployment-selection guard.
    # Prefer feasible candidates, then fill the declared exploration quota.
    exploration = feasible + [r for r in ranked if not r['feasible']]
    tree_rows = [r for r in exploration if r['model_id'] in base and r['model_id'].startswith('tree-')]
    trees = distinct(tree_rows, lambda r: r['model_id'].split('@')[0], 2)
    neural = {}
    for arch in ('pixel_mlp_wide', 'local_cnn', 'unet_early'):
        choices = [r for r in exploration if r['model_id'] in base and r['model_id'].startswith('nn-'+arch+'-')]
        neural[arch] = choices[0]['model_id'].split('@')[0] if choices else None
    ensemble = distinct([r for r in feasible if r['model_id'] in base], lambda r: r['model_id'].split('@')[0], 3)
    finalists = [r['candidate_id'] for r in feasible[:3]]
    if baseline_id not in finalists:
        finalists.append(baseline_id)
    return dict(branch=branch, interpretation='seen-development selection only; no independent outer metric',
                baseline_candidate=baseline_id, baseline_all_f1=bound,
                ranking=ranked, choice=feasible[0]['candidate_id'],
                admission_proposals=dict(tree_base_configurations=[r['model_id'].split('@')[0] for r in trees],
                    neural_base_configurations=neural,
                    ensemble_members=[r['model_id'] for r in ensemble] if len(ensemble) == 3 else [],
                    full_pixel_finalists=finalists),
                admission_note='Proposals authorize only this branch; seal explicit extension IDs before adding them. Budget exploration prioritizes feasible configurations, then fills its declared quota from infeasible ones; final choice and ensemble always require the guard.')


def run_selection(score_paths, manifest, dev_weights, labels, sealed_bank, protocol,
                  manifest_sha256, root=ROOT, branches=(0, 1, 2)):
    validate_protocol(protocol)
    validate_bank(sealed_bank, score_paths, protocol, manifest_sha256, root)
    validate_digest(manifest['protocol_sha256'], FROZEN_PROTOCOL_SHA256, 'cache protocol')
    source_path = checked_path(root, protocol['source_split'])
    validate_digest(sha(source_path), protocol['source_split_sha256'], 'source split')
    validate_development(json.loads(source_path.read_text()), manifest['dev_tiles'])
    entries = manifest['dev_tiles']
    require(labels.shape == dev_weights.shape == (146, 2048), 'selection sample shapes')
    base = base_candidates(protocol)
    results = {}
    require(len(branches) == len(set(branches)), 'duplicate requested branch')
    for branch in branches:
        require(branch in (0, 1, 2, 'final'), 'unknown selection branch')
        positions = [i for i, r in enumerate(entries) if branch == 'final' or r['fold'] != branch]
        rows = [entries[i] for i in positions]
        # The label permission check happens BEFORE ANY indexing into labels.
        validate_label_access(entries, branch, [r['id'] for r in rows])
        y = labels[positions]
        w = dev_weights[positions]
        evaluated = []
        admitted = sealed_bank.get('admissions', {})
        branch_ids = set(admitted.get(str(branch), admitted.get(branch, [])))
        for name in sorted(score_paths):
            if name not in base and name not in branch_ids:
                continue
            validate_branch_admission(branch, name, admitted, base)
            scores = np.load(score_paths[name], mmap_mode='r', allow_pickle=False)
            require(scores.shape == (146, 2048), 'candidate score shape changed')
            counts = tile_threshold_counts(scores[positions], y, w, protocol['thresholds']['grid'])
            for policy in protocol['thresholds']['policies']:
                result, transfers, refit = branch_crossfit(counts, rows, entries, branch, policy,
                                                           protocol['thresholds']['grid'])
                evaluated.append(dict(candidate_id=name+'/'+policy, model_id=name, policy=policy,
                    complexity=sealed_bank['scores'][name]['complexity'], metrics=result,
                    transfers=transfers, refit_inner_thresholds=refit))
        decision = decide_branch(evaluated, branch, protocol)
        if sealed_bank.get('scope') == 'tree_family':
            decision['admission_proposals'] = {'tree_base_configurations':
                decision['admission_proposals']['tree_base_configurations']}
            decision['interpretation'] = 'complete tree-family inner screening only; neural bank and full study incomplete'
        results[str(branch)] = decision
    return dict(status='complete', scope='inner-selection-only',
                bank_scope=sealed_bank.get('scope', 'complete_base_bank'),
                full_study_complete=False, outer_metrics_emitted=False,
                protocol_sha256=FROZEN_PROTOCOL_SHA256, manifest_sha256=manifest_sha256,
                sealed_bank=sealed_bank, script_sha256=sha(Path(__file__)), branches=results)


def self_test():
    """No real bank scores or real labels accessed."""
    grid = [.25, .5, .75]
    s = np.array([[.25, .5, .75, 1.], [.1, .9, .5, .7]])
    y = np.array([[0, 1, 1, 0], [0, 1, 0, 1]])
    w = np.array([[1., 2, 3, 4], [4., 3, 2, 1]])
    c = tile_threshold_counts(s, y, w, grid)
    for i in range(2):
        for j, t in enumerate(grid):
            p, q = s[i] >= t, y[i] == 1
            expected = [w[i][m].sum() for m in (p&q, p&~q, ~p&q, ~p&~q)]
            np.testing.assert_allclose(c[i, j], expected)
    entries = [dict(id=10*k+r, fold=k, region=region, block=f'{k}-{r}')
               for k in range(3) for r, region in enumerate(('east', 'west'))]
    rows = [r for r in entries if r['fold'] != 0]
    cc = np.tile(c, (2, 1, 1))
    answer, transfers, refit = branch_crossfit(cc, rows, entries, 0, 'regional', grid)
    require(answer['all']['tile_count'] == 4 and len(transfers) == 2, 'crossfit test failed')
    require(set(refit) == {'east', 'west'}, 'threshold refit test failed')
    rejected = []
    for name, fn in [
        ('outer-labels', lambda: branch_crossfit(np.tile(c, (3, 1, 1)), entries, entries, 0, 'global', grid)),
        ('unsealed-bank', lambda: validate_bank({}, {}, {}, 'unused')),
        ('cross-branch-admission', lambda: validate_branch_admission(0, 'extension', {'1': ['extension']})),
    ]:
        try:
            fn()
        except (ValueError, KeyError):
            rejected.append(name)
        else:
            raise AssertionError('counterexample survived: '+name)
    protocol = json.loads((ROOT/'search_protocol.json').read_text())
    base = base_candidates(protocol)
    tree_ids = sorted(n for n in base if n.startswith('tree-'))
    # Tiny synthetic score file proves exact bank population rules without scoring
    # any real data. Reuse is intentional here: this tests the sealing interface.
    with tempfile.TemporaryDirectory(prefix='search-selection-counterexamples-') as directory:
        root = Path(directory)
        path = root/'fake.npy'
        np.save(path, s.astype(np.float32))
        def make_seal(names, scope):
            return dict(status='sealed', scope=scope, protocol_sha256=FROZEN_PROTOCOL_SHA256,
                manifest_sha256='fixture', expected_candidate_ids=names,
                scores={name: dict(path='fake.npy', sha256=sha(path), complexity=1.) for name in names})
        seal = make_seal(tree_ids, 'tree_family')
        validate_bank(seal, {n: path for n in tree_ids}, protocol, 'fixture', root)
        complete = make_seal(sorted(base), 'complete_base_bank')
        validate_bank(complete, {n: path for n in base}, protocol, 'fixture', root)
        for name, names, scope in [
            ('partial-tree-bank', tree_ids[:-1], 'tree_family'),
            ('neural-mixed-tree-bank', tree_ids+[next(n for n in base if n.startswith('nn-'))], 'tree_family'),
            ('trees-mislabeled-complete-bank', tree_ids, 'complete_base_bank'),
        ]:
            try:
                validate_bank(make_seal(names, scope), {n: path for n in names}, protocol, 'fixture', root)
            except ValueError:
                rejected.append(name)
            else:
                raise AssertionError('counterexample survived: '+name)
    import copy
    def decision_row(model, west, overall, complexity):
        return dict(candidate_id=model+'/global', model_id=model, complexity=complexity,
            metrics=dict(west=dict(area_f1=west, tile_area_mae_km2=.1), all=dict(area_f1=overall)))
    baseline = decision_row(BASELINE, .3, .6, 1.)
    tempting = decision_row('tree-l63-raw-pooled-n1@100', .9, .59, 2.)
    legal = decision_row('tree-l255-raw-pooled-n1@100', .4, .61, 3.)
    decision = decide_branch(copy.deepcopy([baseline, tempting, legal]), 0, protocol)
    require(decision['choice'] == legal['candidate_id'], 'all-F1 guard failed to exclude tempting candidate')
    fallback = decide_branch(copy.deepcopy([baseline, tempting]), 0, protocol)
    require(fallback['choice'] == baseline['candidate_id'], 'baseline fallback failed')
    # Exact-threshold ties choose the first grid position, including regional ties.
    tied = np.tile(np.array([[[1., 0, 0, 1.]]]), (2, 3, 1))
    require(select_thresholds(tied, ['east', 'west'], 'regional') == {'east': 0, 'west': 0}, 'threshold tie changed')
    final_metrics, final_transfers, _ = branch_crossfit(np.tile(c, (3, 1, 1)), entries, entries,
                                                       'final', 'global', grid)
    require(len(final_transfers) == 3 and final_metrics['all']['tile_count'] == 6, 'final branch crossfit failed')
    return dict(status='passed', direct_count_cases=6, crossfit_cases=2,
                complete_scope_cases=2, guard_cases=2, threshold_tie_cases=1,
                rejected_counterexamples=rejected, real_bank_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--include-final', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    try:
        if args.self_test:
            print(json.dumps(self_test(), indent=2))
            return 0
        require(args.bank is not None and args.output is not None, '--bank and --output required')
        require(not args.output.exists(), 'refuse to overwrite selection result')
        pp = ROOT/'search_protocol.json'
        validate_digest(sha(pp), FROZEN_PROTOCOL_SHA256)
        p = json.loads(pp.read_text())
        cache = checked_path(ROOT, p['cache_dir'])
        mp = cache/'manifest.json'
        m = json.loads(mp.read_text())
        seal = json.loads(args.bank.read_text())
        score_paths = {name: checked_path(ROOT, v['path']) for name, v in seal['scores'].items()}
        # Validate sealed bank before even opening the label array.
        validate_bank(seal, score_paths, p, sha(mp))
        for name in ('dev_targets.npy', 'dev_weights.npy'):
            validate_digest(sha(cache/name), m['files'][name], 'cache '+name)
        labels = np.load(cache/'dev_targets.npy', mmap_mode='r', allow_pickle=False)
        weights = np.load(cache/'dev_weights.npy', mmap_mode='r', allow_pickle=False)
        branches = (0, 1, 2, 'final') if args.include_final else (0, 1, 2)
        result = run_selection(score_paths, m, weights, labels, seal, p, sha(mp), branches=branches)
        result['sealed_bank_sha256'] = sha(args.bank)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps(dict(status='complete', output=str(args.output), outer_metrics_emitted=False)))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

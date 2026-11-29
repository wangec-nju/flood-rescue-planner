"""Posthoc ranking/calibration diagnostics; no training or threshold deployment.

Run only after all 12 frozen runs finish. Reads cached outer labels and saved
scores, never original-test imagery. Sampling is identical across every run.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261128
POINTS = 2048
GROUPS = ('all', 'east', 'west')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sample_f1(y, score, threshold):
    predicted = score >= threshold
    positive = y == 1
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    denominator = 2*tp+fp+fn
    return {'f1': 2*tp/denominator if denominator else None, 'threshold': float(threshold),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': int(len(y)-tp-fp-fn)}


def continuous_oracle(y, score):
    """All distinct stored scores; tied predictions enter together under >=."""
    positives = int(np.count_nonzero(y == 1))
    if not positives:
        return {'f1': None, 'threshold': None, 'reason': 'no positive sample labels'}
    order = np.argsort(-score, kind='stable')
    sorted_score = score[order]
    ends = np.r_[np.flatnonzero(sorted_score[1:] != sorted_score[:-1]), len(score)-1]
    tp = np.cumsum(y[order] == 1, dtype=np.int64)[ends]
    predicted = ends+1
    f1 = 2*tp/(predicted+positives)
    # ends are in descending threshold order; last maximum gives lowest tie.
    best = np.flatnonzero(f1 == f1.max())[-1]
    result = sample_f1(y, score, float(sorted_score[ends[best]]))
    result.update(distinct_thresholds=int(len(ends)), tie_break='lowest threshold', deployable=False)
    return result


def new_calibration():
    return {'n': np.zeros(10, dtype=np.int64), 'positives': np.zeros(10, dtype=np.int64),
            'score_sum': np.zeros(10), 'squared_error_sum': 0.0,
            'total_score_sum': 0.0, 'pixels': 0, 'positive_pixels': 0}


def add_calibration(acc, score, y):
    # Inputs are valid-domain float64 probabilities, not scores cast to float32 thresholds.
    bins = np.minimum((score*10).astype(np.int64), 9)
    acc['n'] += np.bincount(bins, minlength=10)
    acc['positives'] += np.bincount(bins[y == 1], minlength=10)
    acc['score_sum'] += np.bincount(bins, weights=score, minlength=10)
    acc['squared_error_sum'] += float(np.square(score-y).sum(dtype=np.float64))
    acc['total_score_sum'] += float(score.sum(dtype=np.float64))
    acc['pixels'] += len(y)
    acc['positive_pixels'] += int(np.count_nonzero(y == 1))


def finish_calibration(acc):
    n = acc['pixels']
    require(n > 0, 'empty full-pixel group')
    bins = []
    for i in range(10):
        count = int(acc['n'][i])
        bins.append(dict(lower=i/10, upper=(i+1)/10, upper_inclusive=i == 9,
                         count=count, positives=int(acc['positives'][i]),
                         mean_score=float(acc['score_sum'][i]/count) if count else None,
                         positive_fraction=float(acc['positives'][i]/count) if count else None))
    return dict(weighting='all valid pixels equally weighted, not geodesic area weighted',
                pixels=n, positive_pixels=acc['positive_pixels'], prevalence=acc['positive_pixels']/n,
                mean_score=acc['total_score_sum']/n, brier=acc['squared_error_sum']/n,
                bins=bins)


def analyze(root, output):
    base = root/'results/attachment1-structure'
    protocol_path = root/'structure_protocol.json'
    split_path = root/'structure_split.json'
    protocol = json.loads(protocol_path.read_text())
    split = json.loads(split_path.read_text())
    cache = root/protocol['cache_dir']
    meta_path = cache/'train_meta.json'
    meta = json.loads(meta_path.read_text())
    require(sha(split_path) == protocol['split_sha256'], 'split hash changed')
    require(sha(meta_path) == protocol['cache_manifest_sha256'], 'cache manifest hash changed')
    expected_pairs = [(model, seed) for model, definition in protocol['models'].items() for seed in definition['seeds']]
    require(len(expected_pairs) == 12, 'this diagnostic requires the frozen 12-run design')
    outer = sorted((r for r in split['tiles'] if r['role'] == 'seen_outer_benchmark'), key=lambda r: r['id'])
    require(len(outer) == 146 and all(r['original_split'] == 'val' for r in outer), 'outer population changed / original test included')
    all_eval_ids = {str(r['id']) for r in split['tiles'] if r['role'] in ('internal_calibration', 'seen_outer_benchmark')}
    sources = {str(p.relative_to(root)): sha(p) for p in (protocol_path, split_path, meta_path)}
    sources[str(Path(__file__).resolve().relative_to(root))] = sha(Path(__file__))
    runs = []
    for model, seed in expected_pairs:
        directory = base/'runs'/f'{model}-s{seed}'
        path = directory/'run.json'
        info = json.loads(path.read_text())
        require(info['status'] == 'complete' and (info['model'], info['seed']) == (model, seed), 'all runs must be complete and correctly identified')
        require(info['protocol_sha256'] == sources[str(protocol_path.relative_to(root))] and info['split_sha256'] == protocol['split_sha256'], 'run protocol drift')
        require(info['cache_manifest_sha256'] == protocol['cache_manifest_sha256'], 'run cache drift')
        require(set(info['score_hashes']) == all_eval_ids, 'run score manifest includes unexpected tiles')
        require(sha(directory/info['model_file']) == info['model_sha256'], 'model hash changed')
        canonical = json.dumps(meta['source_files'], sort_keys=True, separators=(',', ':')).encode()
        require(info['source_manifest_sha256'] == hashlib.sha256(canonical).hexdigest(), 'run original-source manifest drift')
        for script, digest in info['script_hashes'].items():
            require(sha(root/script) == digest, 'run script changed')
            sources[script] = digest
        thresholds_path = directory/'thresholds.json'
        thresholds = json.loads(thresholds_path.read_text())
        require(thresholds['selected'] == info['selected_thresholds'] and thresholds['model_sha256'] == info['model_sha256'], 'selected threshold binding changed')
        for path in (path, thresholds_path):
            sources[str(path.relative_to(root))] = sha(path)
        runs.append((directory, info))
    # Freeze one geometry/valid-mask sample per tile, independent of scores and labels.
    tiles, sample_manifest = {}, []
    for row in outer:
        ident = row['id']
        path = cache/'tiles'/f'{ident}.npz'
        digest = sha(path)
        require(digest == meta['cache_hashes'][f'tiles/{ident}.npz'], 'outer cached input changed')
        sources[str(path.relative_to(root))] = digest
        with np.load(path, allow_pickle=False) as data:
            valid, y = data['valid'].copy(), data['y'].copy()
        require(valid.dtype == np.bool_ and valid.shape == y.shape == (256, 256), 'outer domain geometry changed')
        require(np.isin(y[valid], [0, 1]).all(), 'nonbinary reference labels')
        candidates = np.flatnonzero(valid)
        require(len(candidates) >= POINTS, 'insufficient uniform sampling population')
        tile_seed = int(hashlib.sha256(f'{SEED}:structure-ranking:{ident}'.encode()).hexdigest()[:16], 16)
        indices = np.sort(np.random.default_rng(tile_seed).choice(candidates, POINTS, replace=False))
        tiles[ident] = {'valid': valid, 'y': y, 'indices': indices, 'region': row['region']}
        sample_manifest.append({'id': ident, 'region': row['region'], 'points': POINTS,
                                'flat_indices': indices.tolist(), 'valid_pixels': len(candidates)})
    per_seed = []
    for directory, info in runs:
        samples = {group: {'y': [], 'score': []} for group in GROUPS}
        calibration = {group: new_calibration() for group in GROUPS}
        for row in outer:
            ident = row['id']
            tile = tiles[ident]
            path = directory/'score'/f'{ident}.npz'
            digest = sha(path)
            require(digest == info['score_hashes'][str(ident)], 'saved score hash changed')
            sources[str(path.relative_to(root))] = digest
            cached_path = str((cache/'tiles'/f'{ident}.npz').relative_to(root))
            require(info['evaluation_input_hashes'][cached_path] == sources[cached_path], 'run evaluation-domain drift')
            with np.load(path, allow_pickle=False) as data:
                score = data['score']
            valid, y = tile['valid'], tile['y']
            require(score.dtype == np.float32 and score.shape == valid.shape, 'score dtype/geometry changed')
            require(np.isnan(score[~valid]).all(), 'score outside frozen evaluation domain')
            s = score[valid].astype(np.float64)
            require(np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all(), 'invalid probability')
            sampled_y = y.ravel()[tile['indices']]
            sampled_score = score.ravel()[tile['indices']].astype(np.float64)
            for group in ('all', tile['region']):
                samples[group]['y'].append(sampled_y)
                samples[group]['score'].append(sampled_score)
                add_calibration(calibration[group], s, y[valid])
        for group in GROUPS:
            y = np.concatenate(samples[group]['y'])
            score = np.concatenate(samples[group]['score'])
            positive_count = int(np.count_nonzero(y == 1))
            per_seed.append(dict(model=info['model'], seed=info['seed'], region=group,
                sampled_pixels=len(y), sample_positive_pixels=positive_count, sample_prevalence=positive_count/len(y),
                average_precision=float(average_precision_score(y, score)) if positive_count else None,
                roc_auc=float(roc_auc_score(y, score)) if 0 < positive_count < len(y) else None,
                fixed_0_5=sample_f1(y, score, .5),
                inner_f1_selected=sample_f1(y, score, info['selected_thresholds']['f1']),
                inner_area_mae_selected=sample_f1(y, score, info['selected_thresholds']['area_mae']),
                continuous_sample_oracle=continuous_oracle(y, score),
                full_pixel_calibration=finish_calibration(calibration[group])))
        print(f'Computed posthoc diagnostics: {info["model"]} seed {info["seed"]}', flush=True)
    means = []
    fields = {'average_precision': lambda r: r['average_precision'], 'roc_auc': lambda r: r['roc_auc'],
              'fixed_0_5_sample_f1': lambda r: r['fixed_0_5']['f1'],
              'inner_selected_sample_f1': lambda r: r['inner_f1_selected']['f1'],
              'inner_area_mae_selected_sample_f1': lambda r: r['inner_area_mae_selected']['f1'],
              'continuous_sample_oracle_f1': lambda r: r['continuous_sample_oracle']['f1'],
              'full_pixel_brier': lambda r: r['full_pixel_calibration']['brier'],
              'full_pixel_mean_score': lambda r: r['full_pixel_calibration']['mean_score']}
    for model in protocol['models']:
        for group in GROUPS:
            members = [r for r in per_seed if r['model'] == model and r['region'] == group]
            summary = dict(model=model, region=group, actual_fit_count=len(members), seeds=[r['seed'] for r in members],
                           sample_prevalence=members[0]['sample_prevalence'], sampled_pixels=members[0]['sampled_pixels'])
            for key, getter in fields.items():
                values = [getter(row) for row in members]
                summary[key] = float(np.mean(values)) if all(v is not None for v in values) else None
            means.append(summary)
    result = dict(status='complete', analysis_type='posthoc exploratory ranking and calibration diagnostic',
        preregistered=False, used_for_model_selection=False, new_training=False,
        sampling=dict(seed=SEED, points_per_outer_tile=POINTS, balancing=False,
            population='146 previously seen original validation tiles; original test never loaded',
            method='SHA256(seed:structure-ranking:tile_id), first 16 hex digits, NumPy default_rng choice without replacement, sorted flat indices',
            weighting='equal fixed sample size per tile; sample pixel metrics differ from full geodesic-area metrics',
            same_samples_for_all_runs=True, manifest=sample_manifest),
        metric_definitions=dict(average_precision='sklearn.average_precision_score; stepwise AP, not trapezoidal PR-AUC',
            roc_auc='sklearn.roc_auc_score; undefined when the sampled group has only one label class',
            oracle='max F1 over all distinct stored sample scores under >=; sample labels are used retrospectively; not deployable',
            calibration='one full-valid-pixel pass per model/tile; bins [0,.1),...,[.9,1]; pixel weighting',
            seed_means='arithmetic mean of separately evaluated seed metrics; not pooled or ensembled predictions; no best seed selection'),
        limitations=[
            'This diagnostic was requested after inspecting initial architecture results and is explicitly posthoc, not preregistered.',
            'Oracle thresholds must not be used for deployment, tuning, additional training, or replacing the frozen benchmark scores.',
            'Higher AP with lower selected-threshold F1 motivates investigating calibration/threshold transfer; it does not establish calibration as the sole cause.',
            'Low AP or a low sample oracle F1 suggests threshold adjustment alone is insufficient; AP depends on prevalence, so compare models on identical regional samples.',
            'Sample F1 and oracle are unweighted pixel statistics on 2048 points per tile; do not substitute them for full-domain area-weighted F1.',
            'Two neural seeds are limited replicates; seed means are not ensemble scores. The outer population has been seen before.',
            'Only agreement with provided binary reference labels is assessed; no inferred land-cover, permanent-water or newly inundated truth.'
        ], sources=sources, per_seed=per_seed, means_of_seed_metrics=means)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return {'status': 'complete', 'runs': len(runs), 'per_seed_region_rows': len(per_seed), 'output': str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root/'results/attachment1-structure/posthoc-ranking.json'
    try:
        require(not output.exists(), 'refusing to overwrite posthoc diagnostic')
        print(json.dumps(analyze(root, output)))
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': str(exc)}))
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())

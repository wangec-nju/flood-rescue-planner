"""Independently reconstruct scores, selection and metrics; never imports runner metrics.

Default requires all protocol runs. --run PATH verifies one finished run.
A receipt is written only after every requested check passes.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from pyproj import CRS, Geod
from check_structure_protocol import ROOT, check, require, sha

GRID = np.arange(1, 20, dtype=np.float64)/20
OPS = ('fixed_0.5', 'f1', 'area_mae')
ROLES = ('internal_calibration', 'seen_outer_benchmark')

def independent_counts(score, y, valid, area):
    require(score.dtype == np.float32 and score.shape == valid.shape, 'score shape/dtype changed')
    require(np.isnan(score[~valid]).all(), 'score domain changed outside valid mask')
    s = score[valid].astype(np.float64)
    require(np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all(), 'invalid score probability')
    positive = y[valid] == 1
    weights = area[valid].astype(np.float64)
    result = np.empty((2, 19, 4), dtype=np.float64)
    # Direct boolean classification differs from the runner histogram implementation.
    for k, threshold in enumerate(GRID):
        predicted = s >= threshold
        masks = (predicted & positive, predicted & ~positive, ~predicted & positive, ~predicted & ~positive)
        for j, mask in enumerate(masks):
            result[0, k, j] = np.count_nonzero(mask)
            result[1, k, j] = weights[mask].sum(dtype=np.float64)
    return result

def geodesic_area(entry, area):
    transform = entry['label_transform']
    a, b, c, d, e, f = transform[:6]
    require(b == d == 0 and CRS.from_user_input(entry['label_crs']).to_epsg() == 4326,
            'independent area verifier requires this study axis-aligned WGS84 grid')
    geod = Geod(ellps='WGS84')
    rows = []
    for row in range(area.shape[0]):
        top, bottom = f+row*e, f+(row+1)*e
        value, _ = geod.polygon_area_perimeter([c, c+a, c+a, c], [top, top, bottom, bottom])
        rows.append(abs(value))
    expected = np.broadcast_to(np.asarray(rows)[:, None], area.shape)
    require(np.allclose(area, expected, rtol=2e-7, atol=1e-5), 'cached geodesic pixel area inconsistent with transform')

def select(counts):
    per_tile = np.stack([c[1] for c in counts])
    total = per_tile.sum(axis=0)
    denom = 2*total[:, 0]+total[:, 1]+total[:, 2]
    f1 = np.divide(2*total[:, 0], denom, out=np.zeros(19), where=denom != 0)
    require((total[:, 0]+total[:, 2]).max() > 0, 'no calibration positives')
    mae = np.abs(per_tile[:, :, 1]-per_tile[:, :, 2]).mean(axis=0)/1e6
    return {'fixed_0.5': 9, 'f1': int(f1.argmax()), 'area_mae': int(mae.argmin())}, f1, mae

def aggregate(counts, index):
    values = np.stack([c[:, index] for c in counts])
    totals = values.sum(axis=0)
    result = {'tile_count': len(values)}
    for prefix, total in zip(('pixel_', 'area_'), totals):
        tp, fp, fn, tn = total
        for key, numerator, denominator in [('f1', 2*tp, 2*tp+fp+fn), ('iou', tp, tp+fp+fn),
                                              ('precision', tp, tp+fp), ('recall', tp, tp+fn), ('fpr', fp, fp+tn)]:
            result[prefix+key] = float(numerator/denominator) if denominator else None
        result.update({prefix+k: float(v) for k, v in zip(('tp', 'fp', 'fn', 'tn'), total)})
    tp, fp, fn, _ = totals[1]
    result.update(area_bias_km2=float((fp-fn)/1e6), tile_mae_km2=float(np.abs(values[:, 1, 1]-values[:, 1, 2]).mean()/1e6),
                  relative_area_bias=float((fp-fn)/(tp+fn)) if tp+fn else None,
                  true_water_km2=float((tp+fn)/1e6), predicted_water_km2=float((tp+fp)/1e6),
                  precision=result['area_precision'], recall=result['area_recall'], fpr=result['area_fpr'],
                  fp_km2=float(fp/1e6), fn_km2=float(fn/1e6), signed_bias_km2=float((fp-fn)/1e6))
    return result

def numeric_equal(actual, expected, context):
    if expected is None:
        require(actual is None or actual == '', 'undefined metric changed: '+context)
    else:
        require(actual is not None and actual != '' and np.isclose(float(actual), expected, rtol=2e-9, atol=1e-7),
                'metric mismatch: '+context+f' ({actual} vs {expected})')

def verify_csv(path, expected_rows, keys):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    actual = {tuple(str(r[k]) for k in keys): r for r in rows}
    require(len(actual) == len(rows) == len(expected_rows), 'CSV duplicate/missing rows: '+str(path))
    for expected in expected_rows:
        key = tuple(str(expected[k]) for k in keys)
        require(key in actual, 'CSV population mismatch: '+str(key))
        row = actual[key]
        for name, value in expected.items():
            require(name in row, 'CSV missing column: '+name)
            if isinstance(value, str):
                require(row[name] == value, 'CSV metadata mismatch: '+name)
            else:
                numeric_equal(row[name], value, str(key)+':'+name)

def verify_run(root, run_dir, protocol, meta, split, integrity):
    info_path = run_dir/'run.json'
    info = json.loads(info_path.read_text())
    require(info['status'] == 'complete', 'run incomplete: '+str(run_dir))
    name, seed = info['model'], info['seed']
    require(name in protocol['models'] and seed in protocol['models'][name]['seeds'], 'unregistered model/seed')
    require(info['protocol_sha256'] == integrity['protocol_sha256'] and info['split_sha256'] == integrity['structure_split_sha256'], 'run protocol/split drift')
    require(info['cache_manifest_sha256'] == integrity['train_meta_sha256'], 'run cache manifest binding changed')
    canonical = json.dumps(meta['source_files'], sort_keys=True, separators=(',', ':')).encode()
    require(info['source_manifest_sha256'] == hashlib.sha256(canonical).hexdigest(), 'run original sources binding changed')
    require(info['supervised_pixels'] == integrity['supervised_points'], 'model supervision budget changed')
    require(info['training'] == protocol['training'], 'model optimizer/training protocol changed')
    require(info['fit_tiles'] == integrity['counts']['fit'] and info['training_patches'] == len(meta['patches']), 'run training population changed')
    cache = root/protocol['cache_dir']
    expected_inputs = [cache/n for n in ('train_x.npy', 'train_targets.npy', 'train_indices.npy', 'train_meta.json')]
    expected_inputs += [root/'structure_split.json', root/'structure_protocol.json']
    require(set(info['input_hashes']) == {str(p.relative_to(root)) for p in expected_inputs}, 'run input manifest population')
    scripts = {'tools/run_structure_experiment.py', 'tools/structure_models.py'}
    require(set(info['script_hashes']) == scripts, 'run script manifest population')
    for mapping in (info['input_hashes'], info['script_hashes']):
        for p, digest in mapping.items():
            require(sha(root/p) == digest, 'run input/script changed: '+p)
    require(sha(run_dir/info['model_file']) == info['model_sha256'], 'model artifact changed')
    for filename, field in (('metrics.csv', 'metrics_sha256'), ('per_tile.csv', 'per_tile_sha256')):
        require(sha(run_dir/filename) == info[field], 'result CSV hash changed')
    rows = [r for r in split['tiles'] if r['role'] in ROLES]
    entries = {e['id']: e for e in meta['evaluation_tiles']}
    require(info['evaluation_tiles'] == len(rows), 'run evaluation count changed')
    require(set(info['score_hashes']) == {str(r['id']) for r in rows}, 'score manifest includes unexpected/missing tile')
    require({p.name for p in (run_dir/'score').iterdir()} == {f'{r["id"]}.npz' for r in rows}, 'score file population changed')
    expected_eval_inputs = {str((cache/'tiles'/f'{r["id"]}.npz').relative_to(root)): meta['cache_hashes'][f'tiles/{r["id"]}.npz'] for r in rows}
    require(info['evaluation_input_hashes'] == expected_eval_inputs, 'model evaluation domain/input hash changed')
    records = []
    for row in rows:
        ident = row['id']
        score_path = run_dir/'score'/f'{ident}.npz'
        require(sha(score_path) == info['score_hashes'][str(ident)], 'score file hash changed')
        with np.load(score_path, allow_pickle=False) as saved, np.load(cache/'tiles'/f'{ident}.npz', allow_pickle=False) as data:
            geodesic_area(entries[ident], data['area'])
            counts = independent_counts(saved['score'], data['y'], data['valid'], data['area'])
        records.append((row, counts))
    chosen, f1, mae = select([c for r, c in records if r['role'] == 'internal_calibration'])
    thresholds = json.loads((run_dir/'thresholds.json').read_text())
    expected_selection = {op: float(GRID[i]) for op, i in chosen.items()}
    require(info['selected_thresholds'] == thresholds['selected'] == expected_selection, 'threshold not independently selected on calibration')
    require(thresholds['model_sha256'] == info['model_sha256'], 'threshold model binding changed')
    for curve in (thresholds['curve'], info['calibration_curve']):
        require(np.array_equal(curve['grid'], GRID) and curve['tie_break'] == 'lowest threshold', 'threshold grid/tie rule changed')
        require(np.allclose(curve['area_weighted_f1'], f1, rtol=2e-9, atol=1e-10), 'calibration F1 curve changed')
        require(np.allclose(curve['tile_mae_km2'], mae, rtol=2e-9, atol=1e-10), 'calibration MAE curve changed')
    metrics, tiles = [], []
    for op, index in chosen.items():
        base = dict(model=name, seed=seed, operating_point=op, threshold=float(GRID[index]))
        for role in ROLES:
            for region in ('all', 'east', 'west'):
                group = [c for r, c in records if r['role'] == role and (region == 'all' or r['region'] == region)]
                if group:
                    metrics.append(dict(base, role=role, region=region, **aggregate(group, index)))
        for row, counts in records:
            tiles.append(dict(base, role=row['role'], region=row['region'], id=row['id'], block=row['block'], **aggregate([counts], index)))
    verify_csv(run_dir/'metrics.csv', metrics, ('model', 'seed', 'role', 'region', 'operating_point'))
    verify_csv(run_dir/'per_tile.csv', tiles, ('model', 'seed', 'id', 'operating_point'))
    return dict(model=name, seed=seed, status='passed', run_sha256=sha(info_path), selected_thresholds=expected_selection,
                metric_rows=len(metrics), tile_rows=len(tiles), score_files=len(records), scripts=info['script_hashes'])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run', type=Path, help='verify one finished run instead of requiring the complete experiment')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        integrity = check(root)
        protocol = json.loads((root/'structure_protocol.json').read_text())
        meta = json.loads((root/protocol['cache_dir']/'train_meta.json').read_text())
        split = json.loads((root/'structure_split.json').read_text())
        expected = [(name, seed) for name, definition in protocol['models'].items() for seed in definition['seeds']]
        base = root/'results/attachment1-structure'
        paths = [args.run.resolve()] if args.run else [base/'runs'/f'{name}-s{seed}' for name, seed in expected]
        results = [verify_run(root, path, protocol, meta, split, integrity) for path in paths]
        if not args.run:
            require({(r['model'], r['seed']) for r in results} == set(expected), 'missing model seeds')
            require(all(r['scripts'] == results[0]['scripts'] for r in results), 'script versions differ across models')
        output = args.output or ((paths[0]/'verification.json') if args.run else base/'verification.json')
        require(not output.exists(), 'refusing to overwrite existing verification receipt')
        receipt = dict(status='passed', scope='single_run' if args.run else 'complete_experiment', integrity=integrity,
                       verifier_sha256=sha(Path(__file__)), checker_sha256=sha(Path(__file__).with_name('check_structure_protocol.py')),
                       independence='Direct boolean confusion; WGS84 polygon areas; no runner/model metrics imported.', runs=results)
        output.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
        print(json.dumps({'status': 'passed', 'runs': len(results), 'receipt': str(output)}))
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': str(exc)}))
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())

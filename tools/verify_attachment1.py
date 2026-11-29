"""Independently verify saved Attachment 1 predictions, without loading the runner.

Run --self-test without experiment outputs. After training finishes, run with
--results results/attachment1-spatial to write verification.json. Only test
predictions are independently rescored; validation CSV aggregation is checked
for consistency, not claimed to be independent validation inference.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sys

import numpy as np
import rasterio
from affine import Affine
from pyproj import Geod
from rasterio.io import MemoryFile
from rasterio.warp import reproject, Resampling

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('problem/data/attachment1')
MODELS = ('sar_threshold', 'lgb_sar', 'lgb_optical', 'lgb_fusion',
          'lgb_sar_context', 'lgb_fusion_context')
OPS = ('f1', 'area_mae')
ANOMALIES = frozenset((1038, 1093, 1148, 1200, 1250, 1301, 1352, 1404, 1455))
AREA_KEYS = ('tp_m2', 'fp_m2', 'fn_m2', 'tn_m2')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def number_equal(actual, expected, name):
    if expected is None:
        require(actual in (None, ''), f'{name}: expected undefined, got {actual!r}')
        return
    require(actual not in (None, ''), f'{name}: missing number')
    actual = float(actual)
    require(math.isfinite(actual), f'{name}: nonfinite number')
    # Geodesic area summation differs slightly between histogram/pixel methods.
    tolerance = 0.02 if name.rsplit('.', 1)[-1].endswith('_m2') else 2e-8
    require(math.isclose(actual, float(expected), rel_tol=2e-9, abs_tol=tolerance),
            f'{name}: {actual!r} != {expected!r}')


def explicit_valid(array, nodata):
    valid = np.isfinite(array)
    if nodata is not None:
        valid &= array != nodata
    return valid


def geodesic_areas(profile):
    t = profile['transform']
    require(profile['crs'].to_epsg() == 4326, 'area grid must be EPSG:4326')
    require(t.b == 0 and t.d == 0 and t.a > 0 and t.e < 0,
            'area grid must be north-up, nonrotated')
    geod = Geod(ellps='WGS84')
    rows = []
    for r in range(profile['height']):
        west, north = t * (0, r)
        east, south = t * (1, r + 1)
        value, _ = geod.polygon_area_perimeter(
            [west, west, east, east], [north, south, south, north])
        rows.append(abs(value))
    result = np.repeat(np.asarray(rows)[:, None], profile['width'], axis=1)
    require(np.isfinite(result).all() and (result > 0).all(), 'invalid geodesic area')
    return result


def input_support(path, profile, count):
    """No read_masks, dataset_mask, masked reads, or RGBA-derived alpha masks."""
    support = np.ones((profile['height'], profile['width']), dtype=bool)
    with rasterio.open(path) as src:
        require(src.count == count and all(d == 'uint8' for d in src.dtypes),
                f'{path}: input band count/type changed')
        require(src.crs is not None, f'{path}: missing CRS')
        for b in range(1, count + 1):
            values = src.read(b).astype('float32')
            valid = explicit_valid(values, src.nodatavals[b - 1])
            values[~valid] = np.nan
            warped_values = np.full(support.shape, np.nan, dtype='float32')
            warped_mask = np.zeros(support.shape, dtype='uint8')
            common = dict(src_transform=src.transform, src_crs=src.crs,
                          dst_transform=profile['transform'], dst_crs=profile['crs'],
                          num_threads=1, init_dest_nodata=True)
            reproject(values, warped_values, src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.bilinear, **common)
            reproject(valid.astype('uint8'), warped_mask, src_nodata=0, dst_nodata=0,
                      resampling=Resampling.nearest, **common)
            support &= np.isfinite(warped_values) & (warped_mask == 1)
    return support


def reference(root, tile):
    paths = tile['files']
    with rasterio.open(root / paths['label']['path']) as src:
        require(src.count == 1 and src.dtypes == ('uint8',), 'label must be one uint8 band')
        y = src.read(1)
        profile = src.profile.copy()
        label_valid = explicit_valid(y, src.nodatavals[0])
        require(np.isin(y[label_valid], [0, 1]).all(), f'{tile["id"]}: nonbinary label')
    support = input_support(root / paths['optical']['path'], profile, 4)
    support &= input_support(root / paths['sar']['path'], profile, 1)
    valid = support & label_valid
    require(valid.any(), f'{tile["id"]}: empty common domain')
    return y, valid, support, geodesic_areas(profile), profile


def read_prediction(src, profile, valid):
    require(src.count == 1 and src.dtypes == ('uint8',), 'prediction must be single uint8 band')
    require(src.nodata == 255, 'prediction nodata must be explicitly 255')
    require((src.height, src.width) == valid.shape, 'prediction shape differs from label')
    require(src.crs == profile['crs'], 'prediction CRS differs from label')
    require(np.allclose(tuple(src.transform), tuple(profile['transform']), rtol=0, atol=1e-12),
            'prediction transform differs from label')
    pred = src.read(1)
    require(np.isin(pred, [0, 1, 255]).all(), 'corrupt/nonbinary prediction')
    require(np.array_equal(pred != 255, valid), 'prediction common-valid domain mismatch')
    return pred


def confusion(y, pred, valid, area):
    require(y.shape == pred.shape == valid.shape == area.shape, 'confusion shapes differ')
    require(valid.any() and np.isin(y[valid], [0, 1]).all()
            and np.isin(pred[valid], [0, 1]).all(), 'invalid confusion population')
    require(np.isfinite(area[valid]).all() and (area[valid] > 0).all(), 'invalid area weights')
    # 2*y + prediction => 0 TN, 1 FP, 2 FN, 3 TP.
    code = 2 * y[valid].astype('int64') + pred[valid].astype('int64')
    weighted = np.bincount(code, weights=area[valid], minlength=4)
    pixels = np.bincount(code, minlength=4)
    return weighted[[3, 1, 2, 0]], pixels[[3, 1, 2, 0]]


def summarize(counts):
    a = np.asarray(counts, dtype='float64')
    require(a.ndim == 2 and a.shape[1] == 4 and len(a) > 0, 'empty/invalid counts')
    require(np.isfinite(a).all() and (a >= 0).all(), 'invalid confusion area')
    tp, fp, fn, tn = a.sum(axis=0).tolist()
    truth = a[:, 0] + a[:, 2]
    absolute = np.abs(a[:, 1] - a[:, 2])
    positive = truth > 0
    def ratio(x, y):
        return x / y if y else None
    return dict(tp_m2=tp, fp_m2=fp, fn_m2=fn, tn_m2=tn,
                f1=ratio(2 * tp, 2 * tp + fp + fn), iou=ratio(tp, tp + fp + fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                pixel_accuracy=ratio(tp + tn, tp + fp + fn + tn),
                bias_km2=(fp - fn) / 1e6, quantity_km2=abs(fp - fn) / 1e6,
                allocation_km2=2 * min(fp, fn) / 1e6,
                true_water_km2=(tp + fn) / 1e6, pred_water_km2=(tp + fp) / 1e6,
                evaluated_km2=(tp + fp + fn + tn) / 1e6,
                evaluated_m2=tp + fp + fn + tn, tile_count=len(a),
                sum_abs_tile_error_km2=float(absolute.sum() / 1e6),
                tile_mae_km2=float(absolute.mean() / 1e6),
                relative_area_bias=ratio(fp - fn, tp + fn),
                mean_relative_abs_error=float((absolute[positive] / truth[positive]).mean()) if positive.any() else None,
                relative_abs_error_tile_count=int(positive.sum()),
                zero_label_tile_count=int((~positive).sum()),
                zero_label_falsepositive_km2=float(a[~positive, 1].sum() / 1e6))


def compare_metrics(row, expected, context):
    for key, value in expected.items():
        require(key in row, f'{context}: missing {key}')
        number_equal(row[key], value, f'{context}.{key}')


def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def indexed(rows, per_tile=False):
    output = {}
    for row in rows:
        require(row['model'] in MODELS and row['op'] in OPS and row['split'] in ('val', 'test'),
                'unexpected method/operating point/split')
        require(row['method'] == row['model'] and row['operating_point'] == row['op'],
                'inconsistent method/op aliases')
        key = (row['model'], row['op'], row['split'])
        if per_tile:
            key += (int(row['id']),)
        require(key not in output, f'duplicate CSV entry {key}')
        output[key] = row
    return output


def verify(root, out):
    run_path = out / 'run.json'
    run = json.loads(run_path.read_text(encoding='utf-8'))
    require(run['status'] == 'complete', 'experiment has not completed')
    captured = {str(p.relative_to(out)): digest(p) for p in
                (run_path, out / 'per_tile.csv', out / 'metrics.csv')}
    protocol_path = root / 'attachment1_protocol.json'
    split_path = root / BASE / 'split.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    split = json.loads(split_path.read_text(encoding='utf-8'))
    require(protocol == run['protocol'], 'embedded protocol changed')
    require(protocol['models'] == list(MODELS), 'unexpected model protocol')
    required_code = {'attachment1_protocol.json', str(BASE / 'split.json'),
                     str(BASE / 'tile_index.csv'), 'tools/run_attachment1.py', 'tools/benchmark_core.py'}
    require(set(run['start_hashes']) == required_code, 'missing/unexpected tracked code hashes')
    for path, expected in run['start_hashes'].items():
        require(digest(root / path) == expected, f'code/protocol hash mismatch: {path}')
    for key, path in [('protocol_sha256', protocol_path), ('split_sha256', split_path),
                      ('script_sha256', root / 'tools/run_attachment1.py')]:
        require(run[key] == digest(path), f'{key} mismatch')
    tiles = split['tiles']
    require(sorted(int(t['id']) for t in tiles) == list(range(1001, 2001)), 'split IDs changed')
    expected_files = {}
    for tile in tiles:
        require(set(tile['files']) == {'optical', 'sar', 'label'}, 'missing tile layer')
        for item in tile['files'].values():
            require(item['path'] not in expected_files, 'duplicate input path')
            expected_files[item['path']] = item['sha256']
    require(run['data_sha256'] == expected_files, 'run and frozen split input hashes differ')
    require(len(expected_files) == 3000, 'expected 3000 source files')
    for path, expected in expected_files.items():
        require(digest(root / path) == expected, f'source hash mismatch: {path}')
    manifest_hash = hashlib.sha256(json.dumps(expected_files, sort_keys=True).encode()).hexdigest()
    require(manifest_hash == run['data_manifest_sha256'], 'data manifest digest mismatch')
    groups = {part: sorted([t for t in tiles if t['split'] == part], key=lambda x: x['id'])
              for part in ('train', 'val', 'test', 'buffer')}
    sizes = {part: len(group) for part, group in groups.items()}
    require(sizes == split['counts'] == run['split_tile_counts'], 'split counts disagree')
    require(sizes == {'train': 571, 'val': 146, 'test': 177, 'buffer': 106}, 'frozen split counts changed')
    test_ids = {int(t['id']) for t in groups['test']}
    require(ANOMALIES <= test_ids and len(test_ids - ANOMALIES) == 168,
            'expected 168 primary and 9 anomaly test tiles')
    require(set(run['known_label_xres_anomaly_ids']) == ANOMALIES, 'anomaly declaration changed')
    per_tile = indexed(csv_rows(out / 'per_tile.csv'), True)
    aggregated = indexed(csv_rows(out / 'metrics.csv'))
    recorded = indexed(run['rows'])
    expected_keys = {(m, op, part, int(t['id'])) for m in MODELS for op in OPS
                     for part in ('val', 'test') for t in groups[part]}
    require(set(per_tile) == expected_keys, 'per_tile missing/extra rows')
    summary_keys = {(m, op, part) for m in MODELS for op in OPS for part in ('val', 'test')}
    require(set(aggregated) == set(recorded) == summary_keys, 'metrics missing/extra rows')
    domains = {int(r['id']): r for r in run['tile_domains']}
    require(len(domains) == len(run['tile_domains']), 'duplicate tile domain')
    require(set(domains) == {int(t['id']) for t in tiles if t['split'] != 'buffer'},
            'tile_domains population mismatch')
    expected_predictions = {f'predictions/{m}_{op}/{i}.tif' for m in MODELS for op in OPS for i in test_ids}
    found_predictions = {str(p.relative_to(out)) for p in (out / 'predictions').rglob('*') if p.is_file()}
    require(found_predictions == expected_predictions, 'prediction files missing/extra')
    checks = 0
    thresholds = {}
    for m in MODELS:
        selection = run['selection'][m]
        grid = np.asarray(selection['threshold_grid'], dtype=float)
        require(np.array_equal(grid, np.asarray(protocol['probability_thresholds'], dtype=float)),
                f'{m}: threshold grid changed')
        require(selection['tie_break'] == 'lowest threshold', 'threshold tie rule changed')
        f1 = np.asarray(selection['f1'], dtype=float)
        mae = np.asarray(selection['tile_mae_km2'], dtype=float)
        require(f1.shape == mae.shape == grid.shape and np.isfinite(f1).all() and np.isfinite(mae).all(),
                'invalid validation objectives')
        for op, index in [('f1', int(np.argmax(f1))), ('area_mae', int(np.argmin(mae)))]:
            chosen = selection['selected'][op]
            require(chosen['index'] == index, f'{m}/{op}: chosen index violates validation objective')
            number_equal(chosen['threshold'], grid[index], 'selected.threshold')
            thresholds[m, op] = float(grid[index])
    # Check every validation row and its CSV aggregate, but do not claim validation inference replay.
    for key, row in per_tile.items():
        m, op, part, tile_id = key
        tile = next(t for t in groups[part] if int(t['id']) == tile_id)
        require(row['block'] == str(tile['block']), f'{key}: block mismatch')
        number_equal(row['threshold'], thresholds[m, op], f'{key}.threshold')
        compare_metrics(row, summarize([[float(row[k]) for k in AREA_KEYS]]), str(key))
    for key in summary_keys:
        m, op, part = key
        counts = [[float(per_tile[m, op, part, int(t['id'])][k]) for k in AREA_KEYS] for t in groups[part]]
        summary = summarize(counts)
        for container in (aggregated, recorded):
            compare_metrics(container[key], summary, str(key))
            number_equal(container[key]['threshold'], thresholds[m, op], f'{key}.threshold')
    counts_by_method = {(m, op): {} for m in MODELS for op in OPS}
    pixel_by_method = {(m, op): np.zeros(4, dtype='int64') for m in MODELS for op in OPS}
    for tile in groups['test']:
        tile_id = int(tile['id'])
        y, valid, support, area, profile = reference(root, tile)
        d = domains[tile_id]
        require(d['split'] == 'test' and str(d['block']) == str(tile['block']), 'domain split/block mismatch')
        expected_domain = dict(grid_pixels=int(valid.size), input_pixels=int(support.sum()),
                               evaluated_pixels=int(valid.sum()), input_coverage=float(support.mean()),
                               evaluated_coverage=float(valid.mean()), grid_area_m2=float(area.sum()),
                               input_area_m2=float(area[support].sum()), evaluated_m2=float(area[valid].sum()),
                               evaluated_area_coverage=float(area[valid].sum() / area.sum()))
        for k, v in expected_domain.items():
            number_equal(d[k], v, f'domain.{tile_id}.{k}')
        for m in MODELS:
            for op in OPS:
                path = out / 'predictions' / f'{m}_{op}' / f'{tile_id}.tif'
                captured[str(path.relative_to(out))] = digest(path)
                with rasterio.open(path) as src:
                    pred = read_prediction(src, profile, valid)
                c, pixels = confusion(y, pred, valid, area)
                compare_metrics(per_tile[m, op, 'test', tile_id], summarize([c]), f'{m}/{op}/{tile_id}')
                counts_by_method[m, op][tile_id] = c
                pixel_by_method[m, op] += pixels
                checks += 1
    summaries = []
    for m in MODELS:
        for op in OPS:
            all_counts = counts_by_method[m, op]
            full = summarize([all_counts[i] for i in sorted(test_ids)])
            compare_metrics(aggregated[m, op, 'test'], full, f'independent.{m}/{op}')
            summaries.append(dict(model=m, op=op, threshold=thresholds[m, op],
                                  all_177=full,
                                  primary_168=summarize([all_counts[i] for i in sorted(test_ids - ANOMALIES)]),
                                  anomaly_9=summarize([all_counts[i] for i in sorted(ANOMALIES)]),
                                  all_177_pixel_counts=dict(zip(('tp', 'fp', 'fn', 'tn'),
                                                               pixel_by_method[m, op].tolist()))))
    # Bind the receipt to the exact outputs and detect concurrent mutation.
    for path, expected in captured.items():
        require(digest(out / path) == expected, f'output changed during verification: {path}')
    for path, expected in {**run['start_hashes'], **expected_files}.items():
        require(digest(root / path) == expected, f'input changed during verification: {path}')
    return dict(status='passed', verifier_sha256=digest(Path(__file__)),
                protocol_sha256=run['protocol_sha256'], split_sha256=run['split_sha256'],
                runner_sha256=run['script_sha256'], data_manifest_sha256=manifest_hash,
                output_sha256=captured, split_counts=sizes, verified_prediction_files=checks,
                verified_test_tiles=len(test_ids), primary_test_tiles=168, anomaly_test_tiles=9,
                anomaly_ids=sorted(ANOMALIES), mask_rule='explicit nodata + finite + nearest source footprint; no RGBA alpha mask',
                area_method='independent WGS84 ellipsoidal pixel polygons via pyproj.Geod',
                scope='all saved test predictions rescored; validation CSV consistency only; no model retraining or label-semantic certification',
                summaries=summaries)


def self_test():
    y = np.array([[1, 0], [1, 0]], dtype='uint8')
    p = np.array([[1, 1], [0, 0]], dtype='uint8')
    valid = np.ones((2, 2), dtype=bool)
    weights = np.array([[1., 2.], [3., 4.]])
    c, pixels = confusion(y, p, valid, weights)
    require(np.array_equal(c, [1, 2, 3, 4]), 'hand-computed 2x2 confusion failed')
    require(np.array_equal(pixels, [1, 1, 1, 1]), 'hand-computed pixel counts failed')
    result = summarize([c])
    for key, expected in dict(f1=2/7, iou=1/6, precision=1/3, recall=1/4,
                              pixel_accuracy=.5, bias_km2=-1e-6, quantity_km2=1e-6,
                              allocation_km2=4e-6, true_water_km2=4e-6,
                              pred_water_km2=3e-6, evaluated_m2=10,
                              mean_relative_abs_error=.25).items():
        number_equal(result[key], expected, f'self_test.{key}')
    empty_positive = summarize([[0., 2., 0., 4.]])
    require(empty_positive['relative_area_bias'] is None and empty_positive['recall'] is None,
            'zero-reference denominator must stay undefined')
    require(empty_positive['zero_label_tile_count'] == 1, 'zero-label count failed')
    profile = dict(driver='GTiff', width=2, height=2, count=1, dtype='uint8',
                   nodata=255, crs=rasterio.crs.CRS.from_epsg(4326),
                   transform=Affine(.0001, 0, 112, 0, -.0001, 29))
    rejected = []
    cases = [('valid', p, {}, False),
             ('corrupt_value', np.array([[2, 1], [0, 0]], dtype='uint8'), {}, True),
             ('missing_valid_pixel', np.array([[255, 1], [0, 0]], dtype='uint8'), {}, True),
             ('shifted_grid', p, {'transform': profile['transform'] * Affine.translation(.5, 0)}, True),
             ('wrong_crs', p, {'crs': 'EPSG:3857'}, True),
             ('missing_nodata', p, {'nodata': None}, True)]
    for name, values, changes, should_fail in cases:
        with MemoryFile() as memory:
            with memory.open(**(profile | changes)) as dst:
                dst.write(values, 1)
            with memory.open() as src:
                try:
                    read_prediction(src, profile, valid)
                except ValueError:
                    require(should_fail, f'unexpected rejection: {name}')
                    rejected.append(name)
                else:
                    require(not should_fail, f'failed to reject {name}')
    # Fourth channel's zeros must NOT mask the first three channels implicitly.
    rgba_profile = profile | {'count': 4, 'nodata': None}
    rgba = np.full((4, 2, 2), 20, dtype='uint8')
    rgba[3] = 0
    with MemoryFile() as memory:
        with memory.open(**rgba_profile) as dst:
            dst.write(rgba)
            dst.colorinterp = (rasterio.enums.ColorInterp.red, rasterio.enums.ColorInterp.green,
                               rasterio.enums.ColorInterp.blue, rasterio.enums.ColorInterp.alpha)
        require(input_support(memory.name, profile, 4).all(), 'implicit alpha contaminated domain')
    require(np.array_equal(explicit_valid(np.array([0., 255., np.nan]), 255), [True, False, False]),
            'explicit nodata/finite policy failed')
    shifted_profile = profile | {'transform': profile['transform'] * Affine.translation(1, 0)}
    with MemoryFile() as memory:
        with memory.open(**profile) as dst:
            dst.write(np.array([[1, 255], [1, 1]], dtype='uint8'), 1)
        require(np.array_equal(input_support(memory.name, shifted_profile, 1),
                               [[False, False], [True, False]]), 'footprint/nodata warp check failed')
    areas = geodesic_areas(profile)
    require(areas.shape == (2, 2) and (areas > 0).all() and np.allclose(areas[:, 0], areas[:, 1]),
            'geodesic area geometry failed')
    print(json.dumps(dict(status='self-test passed', manual_confusion=c.tolist(),
                          rejected=rejected, alpha_ignored=True, explicit_nodata_and_footprint_checked=True)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--results', type=Path, default=ROOT / 'results/attachment1-spatial')
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return
    out = args.results.resolve()
    try:
        receipt = verify(ROOT, out)
    except Exception as exc:
        # Fail closed; never preserve an earlier passing receipt after a failed rerun.
        receipt = dict(status='failed', error=f'{type(exc).__name__}: {exc}',
                       verifier_sha256=digest(Path(__file__)))
        if out.is_dir():
            (out / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(receipt), file=sys.stderr)
        raise SystemExit(1)
    (out / 'verification.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2,
                                                     allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k not in ('output_sha256', 'summaries')}))


if __name__ == '__main__':
    main()

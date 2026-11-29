#!/usr/bin/env python3
"""Independently verify six candidate rasters, without importing their producer.

Full output histograms are reconciled with diagnostics. Selected source windows
are recomputed in stored-value space. This checks numerical/spatial consistency,
not flooding accuracy or exhaustive source-to-output pixel equality.
"""
from contextlib import ExitStack
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from hengzhou_data_paths import legacy_raster_dir, legacy_raster_path

COMMIT = '316f5c36bf80300108fcefc9bcec7ad6bd6691ad'
# Independently specified integer storage boundaries: (dB + 35) * 5.
STORED_LIMITS = {'C1': (85, 45), 'C2': (95, 55), 'C3': (105, 65)}
DB_LIMITS = {'C1': [-18., -26.], 'C2': [-16., -24.], 'C3': [-14., -22.]}
OPT_DATES = ('2026-07-12', '2026-07-13', '2026-07-25')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def basename(name):
    require(isinstance(name, str) and Path(name).name == name and name not in ('', '.', '..'),
            'unsafe or ambiguous input filename')
    return name


def geometry(ds, grid, bands, output=False):
    require((ds.width, ds.height, ds.count) == (grid['W'], grid['H'], bands),
            'raster dimensions/bands mismatch: ' + ds.name)
    require(ds.crs == rasterio.crs.CRS.from_user_input(grid['crs']) and ds.crs.is_projected,
            'raster CRS mismatch: ' + ds.name)
    expected = (10., 0., grid['x0'], 0., -10., grid['y1'], 0., 0., 1.)
    require(np.allclose(tuple(ds.transform), expected, rtol=0, atol=1e-8),
            'raster affine/header shift: ' + ds.name)
    require(all(x == 'uint8' for x in ds.dtypes), 'raster dtype must be uint8: ' + ds.name)
    require(all(Path(p).resolve() == Path(ds.name).resolve() for p in ds.files),
            'unbound GDAL sidecar: ' + ds.name)
    if output:
        require(ds.nodata == 255, 'output nodata must be 255: ' + ds.name)


def histogram_and_anchors(ds, codes):
    """Scan all output pixels; retain the first row-major coordinate per class."""
    hist = np.zeros(256, dtype=np.int64)
    first = {}
    for top in range(0, ds.height, 128):
        win = Window(0, top, ds.width, min(128, ds.height - top))
        values = ds.read(1, window=win)
        masks = ds.read_masks(1, window=win) != 0
        require(np.array_equal(masks, values != 255), 'output mask differs from nodata classification')
        bins = np.bincount(values.ravel(), minlength=256)
        hist += bins
        for code in np.flatnonzero(bins):
            code = int(code)
            require(code in codes, 'unknown output class: ' + str(code))
            if code not in first:
                flat = int(np.flatnonzero(values.ravel() == code)[0])
                first[code] = (top + flat // ds.width, flat % ds.width)
    anchors = [{'reason': 'first_class_' + str(k), 'row': v[0], 'col': v[1]}
               for k, v in sorted(first.items())]
    anchors.extend({'reason': reason, 'row': r, 'col': c} for reason, r, c in
                   [('top_left', 0, 0), ('top_right', 0, ds.width - 1),
                    ('bottom_left', ds.height - 1, 0), ('bottom_right', ds.height - 1, ds.width - 1),
                    ('center', ds.height // 2, ds.width // 2)])
    return {str(c): int(hist[c]) for c in codes}, anchors


def windows_for(anchors, height, width):
    result = {}
    h, w = min(64, height), min(64, width)
    for a in anchors:
        top = max(0, min(a['row'] - 32, height - h))
        left = max(0, min(a['col'] - 32, width - w))
        result.setdefault((left, top, w, h), []).append(a['reason'])
    return [(Window(*bounds), reasons) for bounds, reasons in result.items()]


def recompute_sar(datasets, window, limits):
    raw = [d.read(1, window=window) for d in datasets]
    masks = [d.read_masks(1, window=window) != 0 for d in datasets]
    valid = np.ones(raw[0].shape, dtype=bool)
    for values, mask in zip(raw, masks):
        valid &= (values != 0) & mask
    before = (raw[0] <= limits[0]) & (raw[1] <= limits[1])
    after = (raw[2] <= limits[0]) & (raw[3] <= limits[1])
    # A truth-table lookup differs from producer's sequential assignments.
    lookup = np.array([0, 2, 3, 1], dtype=np.uint8)
    output = lookup[before.astype(np.uint8) * 2 + after.astype(np.uint8)]
    output[~valid] = 255
    return output


def recompute_optical(datasets, window):
    output = np.full((int(window.height), int(window.width)), 255, dtype=np.uint8)
    for ds in datasets:  # caller verifies lexicographic order
        raw = ds.read(window=window)
        masks = ds.read_masks(window=window)
        eligible = ((masks[0] != 0) & (masks[1] != 0) & (masks[2] != 0) &
                    (raw[0] >= 1) & (raw[0] <= 201) & (raw[1] >= 1) & (raw[1] <= 201) &
                    ((raw[2] == 4) | (raw[2] == 5) | (raw[2] == 6)))
        take = (output == 255) & eligible
        output[take] = ((raw[0] > 101) & (raw[1] > 101))[take].astype(np.uint8)
    return output


def reconcile(hist, diagnostics, kind, key, total):
    require(sum(hist.values()) == total, 'histogram total mismatch')
    if kind == 'sar':
        expected = {'dry': hist['0'], 'persistent': hist['1'], 'new_dark': hist['2'], 'retreat': hist['3'],
                    'valid': total - hist['255'], 'before': hist['1'] + hist['3'],
                    'after': hist['1'] + hist['2'], 'net': hist['2'] - hist['3']}
        declared = diagnostics['sar_transition'][key]
        require(expected['net'] == expected['after'] - expected['before'], 'net balance mismatch')
    else:
        expected = {'valid': hist['0'] + hist['1'], 'candidate': hist['1'], 'unknown': hist['255']}
        declared = diagnostics['optical_per_date'][key]
    for metric, count in expected.items():
        require(metric in declared and declared[metric]['pixels'] == count,
                f'diagnostics pixel count mismatch: {kind}/{key}/{metric}')
        area = declared[metric]['projected_grid_km2']
        require(isinstance(area, (int, float)) and math.isfinite(area) and
                math.isclose(area, count / 10000., rel_tol=0, abs_tol=1e-8),
                f'diagnostics area mismatch: {kind}/{key}/{metric}')
    return expected


def check_area_records(value, location='diagnostics'):
    """Arithmetic consistency only for fields not recoverable from output codes."""
    count = 0
    if isinstance(value, dict):
        if 'pixels' in value and 'projected_grid_km2' in value:
            pixels, area = value['pixels'], value['projected_grid_km2']
            require(type(pixels) is int and isinstance(area, (int, float)) and math.isfinite(area),
                    'invalid count/area at ' + location)
            require(math.isclose(area, pixels / 10000., rel_tol=0, abs_tol=1e-8),
                    'count/area arithmetic mismatch at ' + location)
            count += 1
        for key, child in value.items():
            count += check_area_records(child, location + '/' + key)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            count += check_area_records(child, location + '/' + str(i))
    return count


def verify(data_dir, candidate_dir):
    data_dir, candidate_dir = Path(data_dir), Path(candidate_dir)
    grid_path, diag_path = data_dir / 'grid.json', candidate_dir / 'diagnostics.json'
    diag_hash = sha256(diag_path)
    diagnostics = json.loads(diag_path.read_text())
    grid = json.loads(grid_path.read_text())
    require(diagnostics.get('status') == 'completed_unvalidated' and diagnostics.get('unvalidated') is True,
            'candidate diagnostics not complete/unvalidated')
    require(diagnostics.get('source_commit') == COMMIT and diagnostics.get('verified_source_commit') == COMMIT,
            'candidate source commit is not audit-verified')
    require(diagnostics.get('provenance_rechecked_after_processing') is True, 'candidate provenance was not rechecked')
    require(diagnostics.get('grid') == grid, 'diagnostics grid mismatch')
    require(grid['W'] > 0 and grid['H'] > 0 and grid['x1'] - grid['x0'] == grid['W'] * 10 and
            grid['y1'] - grid['y0'] == grid['H'] * 10, 'grid must be positive with 10m pixels')
    require(rasterio.crs.CRS.from_user_input(grid['crs']) == rasterio.crs.CRS.from_epsg(32649),
            'expected EPSG:32649 grid')
    total = grid['W'] * grid['H']
    require(diagnostics.get('grid_pixels') == total and
            math.isclose(diagnostics['grid_projected_km2'], total / 10000., rel_tol=0, abs_tol=1e-8),
            'diagnostics grid pixel/area total mismatch')
    require(diagnostics.get('thresholds_db') == DB_LIMITS, 'unexpected declared SAR thresholds')
    manifest_path = Path(diagnostics['audit_manifest_path'])
    manifest_hash = sha256(manifest_path)
    require(manifest_hash == diagnostics.get('audit_manifest_sha256'), 'audit manifest hash mismatch')
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get('status') == 'complete' and manifest.get('all_git_objects_match') is True and
            manifest.get('source_commit') == COMMIT and manifest.get('grid') == grid, 'audit manifest assertions invalid')
    manifest_rasters = {}
    for row in manifest['rasters']:
        name = basename(row['file'])
        require(name not in manifest_rasters, 'duplicate audit filename')
        manifest_rasters[name] = row['sha256']
    bound_inputs = diagnostics['input_sha256']
    require(type(bound_inputs) is dict and 'grid.json' in bound_inputs, 'input hash map missing')
    for name, expected in bound_inputs.items():
        basename(name)
        require(sha256(legacy_raster_path(data_dir, name)) == expected, 'source input hash mismatch: ' + name)
        if name != 'grid.json':
            require(manifest_rasters.get(name) == expected, 'audit input hash mismatch: ' + name)
    sar_names = [f's1_{date}_{pol}.tif' for date in ('2026-07-04', '2026-07-16') for pol in ('vv', 'vh')]
    optical_names = {}
    for date, expected_count in zip(OPT_DATES, (2, 6, 6)):
        names = diagnostics['sources']['optical'][date]
        require(type(names) is list and names == sorted(set(names)) and len(names) == expected_count,
                'optical source names/order/count mismatch')
        actual = sorted(p.name for p in legacy_raster_dir(data_dir, 's2_').glob(f's2_{date}_*.tif'))
        require(names == actual, 'optical source list differs from source directory')
        optical_names[date] = [basename(n) for n in names]
    for name in sar_names + [n for names in optical_names.values() for n in names]:
        require(name in bound_inputs, 'recomputed source absent from provenance: ' + name)
    output_specs = [('sar', key, f'sar_2026-07-04_to_2026-07-16_{key}.tif') for key in STORED_LIMITS]
    output_specs += [('s2', date, f's2_{date}_candidate.tif') for date in OPT_DATES]
    output_hashes = {name: sha256(candidate_dir / name) for _, _, name in output_specs}
    result = {
        'status': 'passed_numerical_spatial_consistency',
        'scope': 'all-output-pixel histograms plus selected source-window recomputation; not exhaustive source recomputation',
        'source_commit': COMMIT, 'commit_basis': 'existing audit manifest assertions and matching source hashes; not a new remote Git audit',
        'verification_tool_sha256': sha256(Path(__file__)),
        'diagnostics': {'path': str(diag_path), 'sha256': diag_hash},
        'audit_manifest': {'path': str(manifest_path), 'sha256': manifest_hash},
        'input_sha256': bound_inputs, 'output_sha256': output_hashes,
        'area_records_arithmetic_checked': check_area_records(diagnostics),
        'limitations': ['No ground truth, flood attribution, accuracy or road-state validation.',
                        'Window checks do not prove equality at every source-derived pixel.',
                        'S2 covered/overlap/disagreement/sensitivity counts are only area-arithmetic checked, not recovered from 0/1/255 output.',
                        'Projected 10m cell areas are arithmetic grid areas, not exact geodesic or administrative areas.',
                        'Provenance hashes are not signatures; the existing audit receipt supplies commit assertions.'],
        'outputs': []}
    with ExitStack() as stack:
        sar = [stack.enter_context(rasterio.open(legacy_raster_path(data_dir, name))) for name in sar_names]
        optical = {date: [stack.enter_context(rasterio.open(legacy_raster_path(data_dir, name))) for name in names]
                   for date, names in optical_names.items()}
        for ds in sar:
            geometry(ds, grid, 1)
        for group in optical.values():
            for ds in group:
                geometry(ds, grid, 3)
        for kind, key, name in output_specs:
            with rasterio.open(candidate_dir / name) as dst:
                geometry(dst, grid, 1, output=True)
                codes = [0, 1, 2, 3, 255] if kind == 'sar' else [0, 1, 255]
                hist, anchors = histogram_and_anchors(dst, codes)
                expected_counts = reconcile(hist, diagnostics, kind, key, total)
                windows = []
                observed_classes = set()
                for win, reasons in windows_for(anchors, dst.height, dst.width):
                    expected = (recompute_sar(sar, win, STORED_LIMITS[key]) if kind == 'sar' else
                                recompute_optical(optical[key], win))
                    actual = dst.read(1, window=win)
                    wrong = expected != actual
                    if wrong.any():
                        rr, cc = np.argwhere(wrong)[0]
                        raise ValueError(f'source-window pixel mismatch: {name}, row={int(win.row_off)+int(rr)}, '
                                         f'col={int(win.col_off)+int(cc)}, expected={int(expected[rr,cc])}, '
                                         f'actual={int(actual[rr,cc])}, mismatches={int(wrong.sum())}')
                    observed_classes.update(int(c) for c in np.unique(expected))
                    positive = np.isin(expected, (1, 2)) if kind == 'sar' else expected == 1
                    windows.append({'col_off': int(win.col_off), 'row_off': int(win.row_off),
                                    'width': int(win.width), 'height': int(win.height), 'anchor_reasons': reasons,
                                    'pixels_checked': int(expected.size), 'valid_pixels': int((expected != 255).sum()),
                                    'positive_pixels': int(positive.sum()), 'unknown_pixels': int((expected == 255).sum()),
                                    'class_histogram': {str(c): int((expected == c).sum()) for c in codes}, 'mismatches': 0})
                appearing = {int(c) for c, count in hist.items() if count}
                require(appearing <= observed_classes, 'window coverage missed an occurring class')
                result['outputs'].append({'file': name, 'kind': kind, 'histogram': hist,
                                          'diagnostics_counts_reconciled': expected_counts, 'anchors': anchors,
                                          'windows': windows, 'classes_present': sorted(appearing),
                                          'classes_verified_in_windows': sorted(observed_classes),
                                          'window_counts_note': 'windows can overlap; counts are per-window checks, not unique spatial coverage'})
    require(sha256(diag_path) == diag_hash and sha256(manifest_path) == manifest_hash,
            'diagnostics/audit manifest changed during verification')
    for name, digest in bound_inputs.items():
        require(sha256(legacy_raster_path(data_dir, name)) == digest, 'input changed during verification: ' + name)
    for name, digest in output_hashes.items():
        require(sha256(candidate_dir / name) == digest, 'output changed during verification: ' + name)
    require(sha256(Path(__file__)) == result['verification_tool_sha256'], 'verifier changed during verification')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--candidate-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New JSON file; existing paths are refused')
    args = p.parse_args()
    require(not args.output.exists(), 'verification output must be a new file')
    try:
        result = verify(args.data_dir, args.candidate_dir)
        code = 0
    except (ValueError, KeyError, OSError, TypeError) as exc:
        result = {'status': 'failed', 'reason': str(exc), 'verification_tool_sha256': sha256(Path(__file__)),
                  'scope': 'numerical/spatial consistency only; no flood accuracy claim'}
        code = 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output)}))
    return code


if __name__ == '__main__':
    raise SystemExit(main())

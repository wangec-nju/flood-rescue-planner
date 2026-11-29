#!/usr/bin/env python3
"""Adapt supplemental optical changes to the standard Q23/Q4 grid interface.

Only the old Q23 numeric helpers are reused. Supplemental scenarios retain
separate source-report identities; no old SAR/baseline provenance is asserted.
"""
import argparse
from contextlib import ExitStack
import importlib.util
import math
from pathlib import Path
import re
import json

import numpy as np
import rasterio
from rasterio.windows import Window

HELPER_PATH = Path(__file__).with_name('assess_hengzhou_q23.py')
_SPEC = importlib.util.spec_from_file_location('_supplemental_q23_math', HELPER_PATH)
Q23 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(Q23)
require = Q23.require


def check_source_inputs(report):
    inputs = report.get('provenance', {}).get('inputs')
    require(isinstance(inputs, list) and inputs, 'Source report must bind original input hashes')
    bound = []
    seen = set()
    for item in inputs:
        require(isinstance(item, dict) and isinstance(item.get('path'), str), 'Malformed source input binding')
        path = Path(item['path'])
        require(path.is_absolute(), 'Source input paths must be absolute and unambiguous')
        require(str(path.resolve()) not in seen, 'Duplicate source input path')
        seen.add(str(path.resolve()))
        actual = Q23.sha256(path)
        require(item.get('sha256') == actual, 'Original supplemental input hash mismatch: ' + str(path))
        bound.append({'path': str(path.resolve()), 'sha256': actual})
    return bound


def source_snapshot(grid_path, source_report, transitions):
    grid, grid_sha = Q23.load_json(grid_path)
    report, report_sha = Q23.load_json(source_report)
    require(report.get('status') == 'completed_unvalidated' and report.get('noGT') is True and
            report.get('noeventfloodattribution') is True,
            'Supplemental report must be complete and preserve scientific limitations')
    require(report.get('grid') == grid, 'Supplemental report grid differs from requested grid')
    original_inputs = check_source_inputs(report)
    outputs = report.get('outputs')
    require(isinstance(outputs, dict), 'Source report outputs must be filename-keyed object')
    require(bool(transitions), 'At least one supplemental transition required')
    bound, metadata = {}, {}
    seen_paths = set()
    for label, path in transitions.items():
        require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', label) is not None and
                label not in ('C1', 'C2', 'C3', 'O13', 'O25', 'fusion_consensus', 'fusion_union'),
                'Invalid scenario label or reserved legacy identity')
        absolute = str(path.resolve())
        require(absolute not in seen_paths, 'Duplicate transition input path')
        seen_paths.add(absolute)
        require(path.name.startswith('change_') and path.name.endswith('.tif'), 'Expected supplemental change_*.tif')
        entry = outputs.get(path.name)
        require(isinstance(entry, dict), 'Transition missing from supplemental report: ' + path.name)
        require(isinstance(entry.get('counts'), dict) and 'baseline' in entry and 'later' in entry,
                'Supplemental transition must declare counts and baseline/later identities')
        actual = Q23.sha256(path)
        require(entry.get('sha256') == actual, 'Supplemental transition SHA mismatch: ' + path.name)
        bound[label] = actual
        metadata[label] = {'family': 'supplemental_optical', 'scenario_kind': 'two_date_transition',
                           'scenario_metric': 'new_candidate', 'producer_key': path.name,
                           'input_file': absolute, 'input_sha256': actual,
                           'producer_declared_path': entry.get('path'),
                           'baseline': entry['baseline'], 'later': entry['later'],
                           'date_basis': 'source report and repository scene metadata; not independently authenticated acquisition/event truth'}
    evidence = {'grid_sha256': grid_sha, 'source_report_path': str(Path(source_report).resolve()),
                'source_report_sha256': report_sha, 'original_inputs_rechecked': original_inputs,
                'input_sha256': bound, 'tool_sha256': Q23.sha256(Path(__file__)),
                'q23_numeric_helper_sha256': Q23.sha256(HELPER_PATH),
                'core_sha256': Q23.sha256(Q23.CORE_PATH),
                'source_identity_scope': 'supplemental optical source report only; no inherited C1/C2/O13 or original-commit claim'}
    return grid, report, metadata, evidence


def reconcile(histogram, declared):
    dry, persistent, gain, retreat, unknown = map(int, histogram)
    expected = {'dry': dry, 'persistent': persistent, 'gain': gain, 'retreat': retreat,
                'unknown': unknown, 'common_valid': dry + persistent + gain + retreat,
                'net': gain - retreat}
    for key, count in expected.items():
        require(type(declared.get(key)) is int and declared[key] == count,
                'Supplemental producer count mismatch: ' + key)
    return expected


def analyze(grid_path, source_report, transitions, output_dir):
    transitions = {label: Path(path) for label, path in transitions.items()}
    output_dir = Path(output_dir)
    require(not output_dir.exists(), 'Output directory must be new; no overwrite')
    grid, producer, metadata, initial = source_snapshot(grid_path, source_report, transitions)
    require(grid['crs'] == 'EPSG:32649' and type(grid['W']) is int and type(grid['H']) is int and
            grid['W'] > 0 and grid['H'] > 0 and grid['x1'] - grid['x0'] == grid['W'] * 10 and
            grid['y1'] - grid['y0'] == grid['H'] * 10, 'Expected positive 10m projected grid')
    units = Q23.regions(grid, 100)
    ncols = math.ceil(grid['W'] / 100)
    histograms = {label: np.zeros((len(units), 5), dtype=np.int64) for label in transitions}
    # This is an independent full-code histogram pass, not reuse of producer regional totals.
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024))
        sources = {label: stack.enter_context(rasterio.open(path)) for label, path in transitions.items()}
        for ds in sources.values():
            Q23.check_grid(ds, grid)
        col_ids = np.arange(grid['W']) // 100
        for top in range(0, grid['H'], 100):
            window = Window(0, top, grid['W'], min(100, grid['H'] - top))
            idx = slice((top // 100) * ncols, (top // 100 + 1) * ncols)
            for label, ds in sources.items():
                codes = ds.read(1, window=window)
                require(np.all(np.isin(codes, (0, 1, 2, 3, 255))), 'Invalid transition code: ' + label)
                require(np.array_equal(ds.read_masks(1, window=window) > 0, codes != 255),
                        'GDAL mask differs from nodata255: ' + label)
                histograms[label][idx] += Q23.stripe_hist(np.where(codes == 255, 4, codes), col_ids, ncols, 5)
    _, _, _, final = source_snapshot(grid_path, source_report, transitions)
    require(final == initial, 'Source inputs/report/tool/core changed during aggregation')
    scenario_records, rows = {}, []
    producer_counts_verified = {}
    for label, meta in metadata.items():
        global_hist = histograms[label].sum(axis=0)
        producer_counts_verified[label] = reconcile(global_hist, producer['outputs'][meta['producer_key']]['counts'])
        total_counts = Q23.transition_counts(global_hist)
        require(total_counts['total_pixels'] == grid['W'] * grid['H'], 'Global area conservation failure')
        scenario_records[label] = {**meta, 'counts': Q23.enrich(total_counts)}
        for i, unit in enumerate(units):
            counts = Q23.transition_counts(histograms[label][i])
            require(counts['total_pixels'] == unit['total_pixels'], 'Edge-cell area conservation failure')
            rows.append({'region_id': unit['region_id'], 'scenario': label,
                         'scenario_kind': 'two_date_transition', 'scenario_metric': 'new_candidate',
                         **Q23.enrich(counts)})
    # Create deliverables only after geometry, all-pixel codes, provenance, and totals pass.
    output_dir.mkdir(parents=True, exist_ok=False)
    Q23.write_csv(output_dir / 'regions.csv', units)
    Q23.write_csv(output_dir / 'region_scenarios.csv', rows)
    result = {
        'title': '补充光学时序新增候选的Q2/Q3标准区域接口',
        'status': 'completed_unvalidated_conditional_H1',
        'unvalidated': True, 'noGT': True, 'noeventfloodattribution': True,
        'validated_business_disaster_levels': False,
        'source_model_used': None, 'training_performed': False,
        'source_family': 'supplemental_optical', 'provenance': final,
        'source_hashes_rechecked_after_processing': True,
        'verification_scope': 'Every selected 10m transition code and mask, complete per-unit/global histograms, producer-count reconciliation, source/report hashes and numeric H1; not independent optical classification or event attribution',
        'producer_counts_verified': producer_counts_verified,
        'grid': grid, 'grid_pixels': grid['W'] * grid['H'],
        'grid_projected_km2': grid['W'] * grid['H'] / 10000.,
        'area_basis': '100m2 per projected grid cell; not exact geodesic/equal-area measurement or administrative boundary',
        'region_definition': {'cell_pixels': 100, 'nominal_cell_m': 1000, 'region_count': len(units),
                              'id': 'R{zero_based_region_row:03d}C{zero_based_region_col:03d}',
                              'alignment': 'same origin as supplied 10m grid; edge cells use actual height/width'},
        'H1': Q23.CORE.H1,
        'H1_formula': 'I=(A/S)*log1p(A/1km2); A is gain candidate area only, S is complete research-cell area',
        'H1_interpretation': 'Conditional research hypothesis, not validated disaster grades. Equal cutoffs belong to lower grade; unknown area prevents single-grade assignment.',
        'coverage_bounds': 'Observed gain lower; observed gain plus unknown upper. Classification error excluded. Not confidence intervals.',
        'scenarios': scenario_records,
        'source_baseline_sensitivity': producer.get('baseline_sensitivity'),
        'resampling_note': 'Producer may nearest-expand20m optical evidence to compatible10m cells. This adapter preserves those classes and grid support; it does not claim new10m information or independent subpixel observations.',
        'tables': {name: {'file': name, 'sha256': Q23.sha256(output_dir / name)}
                   for name in ('regions.csv', 'region_scenarios.csv')},
        'regional_scenario_rows': len(rows),
        'limitations': ['Supplemental scenes retain their own baseline/later identities, never old SAR scenario provenance.',
                       'Optical gain is not independently verified flood attribution or flood-peak extent.',
                       'Coverage and H1 bounds condition on observed classifications; unknown is not dry or zero severity.',
                       'No water depth inferred from DEM and no retraining of frozen source model.',
                       'Research grid is not an administrative region; missing Q4 exposures must remain unavailable.'],
    }
    with (output_dir / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--source-report', type=Path, required=True)
    parser.add_argument('--transition', action='append', required=True, help='LABEL:PATH, repeated')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    transitions = {}
    for item in args.transition:
        label, sep, path = item.partition(':')
        require(bool(sep and path) and label not in transitions, 'Invalid/duplicate LABEL:PATH')
        transitions[label] = Path(path)
    report = analyze(args.grid, args.source_report, transitions, args.output_dir)
    print(f"{report['status']}: {args.output_dir}; supplemental optical, not business grades")


if __name__ == '__main__':
    main()

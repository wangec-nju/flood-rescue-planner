#!/usr/bin/env python3
"""Q2/Q3 spatial aggregation of unvalidated candidate changes and conditional H1.

No training, water-depth reconstruction, administrative extent, or business
flood classification. Source receipts bind bytes, not physical truth.
"""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

CORE_PATH = Path(__file__).with_name('flood_assessment_core.py')
_SPEC = importlib.util.spec_from_file_location('_hengzhou_q23_core', CORE_PATH)
CORE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CORE)
COMMIT = '316f5c36bf80300108fcefc9bcec7ad6bd6691ad'
DATES = ('2026-07-13', '2026-07-25')
FUSIONS = ('fusion_consensus', 'fusion_union')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    def reject(value):
        raise ValueError('Nonfinite JSON number: ' + value)
    def number(value):
        result = float(value)
        require(math.isfinite(result), 'Nonfinite JSON number: ' + value)
        return result
    raw = Path(path).read_bytes()
    return json.loads(raw, parse_constant=reject, parse_float=number), hashlib.sha256(raw).hexdigest()


def h1_bounds(new_pixels, unknown_pixels, total_pixels, rule=None):
    require(all(type(n) is int for n in (new_pixels, unknown_pixels, total_pixels)) and
            total_pixels > 0 and new_pixels >= 0 and unknown_pixels >= 0 and
            new_pixels + unknown_pixels <= total_pixels, 'Invalid H1 count geometry')
    total, lower, upper = (total_pixels / 10000., new_pixels / 10000.,
                           (new_pixels + unknown_pixels) / 10000.)
    low = CORE.intensity(lower, total, rule)
    high = CORE.intensity(upper, total, rule)
    return {'new_lower_km2': lower, 'new_upper_km2': upper,
            'h1_index_lower': low['index'], 'h1_index_upper': high['index'],
            'h1_level_lower': low['level'], 'h1_level_upper': high['level'],
            'h1_possible_levels': list(range(low['level'], high['level'] + 1)),
            'h1_conditional_level': low['level'] if unknown_pixels == 0 else None}


def regions(grid, cell_pixels):
    require(type(cell_pixels) is int and cell_pixels > 0, 'cell_pixels must be positive integer')
    result = []
    for rr, top in enumerate(range(0, grid['H'], cell_pixels)):
        height = min(cell_pixels, grid['H'] - top)
        for cc, left in enumerate(range(0, grid['W'], cell_pixels)):
            width = min(cell_pixels, grid['W'] - left)
            result.append({'region_id': f'R{rr:03d}C{cc:03d}', 'region_row': rr, 'region_col': cc,
                           'row_off': top, 'col_off': left, 'height_px': height, 'width_px': width,
                           'x_min': grid['x0'] + left * 10, 'y_min': grid['y1'] - (top + height) * 10,
                           'x_max': grid['x0'] + (left + width) * 10, 'y_max': grid['y1'] - top * 10,
                           'total_pixels': width * height, 'total_area_km2': width * height / 10000.})
    return result


def transition_counts(hist):
    dry, persistent, new, retreat, unknown = map(int, hist)
    observed = dry + persistent + new + retreat
    net = new - retreat
    pre, post = persistent + retreat, persistent + new
    require(net == post - pre, 'Net closure failure')
    return {'total_pixels': observed + unknown, 'observed_pixels': observed, 'unknown_pixels': unknown,
            'noncandidate_pixels': dry, 'persistent_pixels': persistent, 'new_pixels': new,
            'retreat_pixels': retreat, 'net_pixels': net, 'baseline_candidate_pixels': pre,
            'later_candidate_pixels': post}


def binary_counts(hist):
    zero, one, unknown = map(int, hist)
    return {'total_pixels': zero + one + unknown, 'observed_pixels': zero + one, 'unknown_pixels': unknown,
            'noncandidate_pixels': zero, 'persistent_pixels': None, 'new_pixels': one,
            'retreat_pixels': None, 'net_pixels': None, 'baseline_candidate_pixels': None,
            'later_candidate_pixels': None}


def enrich(counts):
    total, observed, unknown, new = (counts[k] for k in
                                    ('total_pixels', 'observed_pixels', 'unknown_pixels', 'new_pixels'))
    require(total > 0 and total == observed + unknown, 'Observed/unknown partition failure')
    result = dict(counts)
    for key in ('total', 'observed', 'unknown', 'persistent', 'new', 'retreat', 'net'):
        value = counts[key + '_pixels']
        result[key + '_area_km2'] = value / 10000. if value is not None else None
    result.update(coverage=observed / total, new_fraction_full=new / total,
                  new_fraction_observed=new / observed if observed else None)
    result.update(h1_bounds(new, unknown, total))
    return result


def fuse_new(sar, optical):
    """Both maps must be observed. Missing in either never expands the union."""
    common = (sar != 255) & (optical != 255)
    a, b = sar == 2, optical == 2
    intersection = np.where(common, a & b, 255).astype(np.uint8)
    union = np.where(common, a | b, 255).astype(np.uint8)
    # 0 neither, 1 SAR-only, 2 optical-only, 3 both, 4 unknown.
    agreement = np.where(common, a.astype(np.uint8) + 2 * b.astype(np.uint8), 4)
    return intersection, union, agreement


def check_grid(ds, grid):
    require(ds.width == grid['W'] and ds.height == grid['H'] and ds.count == 1, 'Raster shape/count mismatch: ' + ds.name)
    require(ds.crs == rasterio.crs.CRS.from_epsg(32649), 'Raster CRS mismatch: ' + ds.name)
    require(np.allclose(tuple(ds.transform), tuple(from_origin(grid['x0'], grid['y1'], 10, 10)),
                        rtol=0, atol=1e-8), 'Raster affine mismatch: ' + ds.name)
    require(ds.dtypes == ('uint8',) and ds.nodata == 255, 'Expected uint8/nodata255: ' + ds.name)
    require(all(Path(p).resolve() == Path(ds.name).resolve() for p in ds.files), 'Unbound GDAL sidecar: ' + ds.name)


def provenance(grid_path, sar_diagnostics, candidate_receipt, baseline_report, specs):
    grid, grid_sha = load_json(grid_path)
    sar, sar_sha = load_json(sar_diagnostics)
    checked, checked_sha = load_json(candidate_receipt)
    baseline, baseline_sha = load_json(baseline_report)
    for name, doc in [('SAR diagnostics', sar), ('baseline report', baseline)]:
        require(doc.get('status') == 'completed_unvalidated' and doc.get('noGT') is True and
                doc.get('unvalidated') is True and doc.get('noeventfloodattribution') is True,
                name + ' must be complete and preserve scientific limitations')
        require(doc.get('grid') == grid, name + ' grid differs')
    require(sar.get('verified_source_commit') == COMMIT and sar.get('provenance_rechecked_after_processing') is True,
            'SAR provenance not verified/rechecked')
    require(checked.get('status') == 'passed_numerical_spatial_consistency' and checked.get('source_commit') == COMMIT,
            'Candidate independent numerical verification must have passed')
    require(checked.get('diagnostics', {}).get('sha256') == sar_sha, 'Independent receipt diagnostics hash mismatch')
    require(checked.get('audit_manifest', {}).get('sha256') == sar.get('audit_manifest_sha256'), 'SAR audit hash mismatch')
    require(sar.get('input_sha256', {}).get('grid.json') == grid_sha and
            checked.get('input_sha256', {}).get('grid.json') == grid_sha, 'SAR grid hash mismatch')
    bp = baseline.get('provenance', {})
    require(baseline.get('source_hashes_rechecked_after_processing') is True and
            bp.get('candidate_verification_receipt_sha256') == checked_sha and
            bp.get('candidate_diagnostics_sha256') == sar_sha and
            bp.get('audit_manifest_sha256') == sar.get('audit_manifest_sha256') and
            bp.get('input_sha256', {}).get('grid.json') == grid_sha, 'Baseline provenance chain mismatch')
    allowed = {}
    for key in ('C1', 'C2', 'C3'):
        name = f'sar_2026-07-04_to_2026-07-16_{key}.tif'
        allowed[name] = {'expected_sha': checked.get('output_sha256', {}).get(name), 'family': 'sar',
                         'producer_key': key, 'scenario_kind': 'two_date_transition', 'scenario_metric': 'new_dark',
                         'dates': ['2026-07-04', '2026-07-16'], 'date_basis': 'repository declaration only'}
    for date in DATES:
        entry = baseline.get('outputs', {}).get(date, {})
        name = entry.get('file')
        require(isinstance(name, str) and Path(name).name == name and name not in allowed,
                'Baseline output filename missing/ambiguous')
        allowed[name] = {'expected_sha': entry.get('sha256'), 'family': 'optical',
                         'producer_key': date, 'scenario_kind': 'two_date_transition', 'scenario_metric': 'new_candidate',
                         'dates': ['provided_baseline_temporal_origin_unverified', date],
                         'date_basis': 'baseline origin/sceneIDs/year not authenticated; later date repository-declared'}
    require(len(specs) == 5 and {p.name for p in specs.values()} == set(allowed), 'Exactly three SAR and two baseline optical transition files required')
    records = {}
    for label, path in specs.items():
        require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', label) is not None and label not in FUSIONS,
                'Invalid or reserved scenario label')
        spec = allowed[path.name]
        actual = sha256(path)
        require(spec['expected_sha'] == actual, 'Transition SHA mismatch: ' + path.name)
        records[label] = {**spec, 'input_file': str(path.resolve()), 'input_sha256': actual}
    evidence = {'grid_sha256': grid_sha, 'sar_diagnostics_sha256': sar_sha,
                'candidate_verification_receipt_sha256': checked_sha, 'baseline_report_sha256': baseline_sha,
                'tool_sha256': sha256(Path(__file__)), 'core_sha256': sha256(CORE_PATH),
                'input_sha256': {label: row['input_sha256'] for label, row in records.items()}}
    return grid, evidence, records, sar, baseline


def stripe_hist(codes, col_ids, ncols, classes):
    require(codes.shape[1] == len(col_ids), 'Column grouping mismatch')
    encoded = codes.astype(np.int64) + col_ids[None, :] * classes
    return np.bincount(encoded.ravel(), minlength=ncols * classes).reshape(ncols, classes)


def write_csv(path, rows):
    require(bool(rows), 'CSV must contain rows')
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(',', ':')) if isinstance(v, list) else v for k, v in row.items()})


def reconcile(counts, producer, family):
    mapping = {'persistent_pixels': 'persistent', 'new_pixels': 'new_dark' if family == 'sar' else 'gain',
               'retreat_pixels': 'retreat', 'net_pixels': 'net',
               'observed_pixels': 'valid' if family == 'sar' else 'common_valid'}
    for ours, theirs in mapping.items():
        require(producer.get(theirs, {}).get('pixels') == counts[ours], 'Producer count mismatch: ' + theirs)
        expected_area = counts[ours] / 10000.
        area = producer[theirs].get('projected_grid_km2')
        require(isinstance(area, (float, int)) and math.isfinite(area) and
                math.isclose(area, expected_area, rel_tol=0, abs_tol=1e-8), 'Producer area mismatch: ' + theirs)


def temporal_context(baseline):
    histogram = baseline.get('doy', {}).get('positive_histogram', {})
    require(isinstance(histogram, dict), 'Invalid baseline DOY histogram')
    pairs = []
    for key, count in histogram.items():
        require(isinstance(key, str) and key.isdigit() and int(key) > 0 and
                type(count) is int and count >= 0, 'Invalid baseline DOY histogram entry')
        if count:
            pairs.append((int(key), count))
    dominant = max(pairs, key=lambda pair: pair[1]) if pairs else None
    total = sum(count for _, count in pairs)
    return {'producer_doy_summary': baseline.get('doy'),
            'dominant_positive_doy': dominant[0] if dominant else None,
            'dominant_share_of_positive_doy': dominant[1] / total if dominant else None,
            'conditional_days_before_2026_July06': 187 - dominant[0] if dominant else None,
            'conditional_days_before_2026_July13': 194 - dominant[0] if dominant else None,
            'interpretation': 'Only if DOY is calendar2026: DOY94 is April4, 93 days before July6 and 100 days before July13. A dominant94 baseline is about three months earlier, not an immediately pre-event observation. Origin/year/sceneIDs remain independently unverified.'}


def analyze(grid_path, sar_diagnostics, candidate_receipt, baseline_report, transitions,
            fusion_sar, fusion_optical, output_dir, cell_pixels=100):
    specs = {label: Path(path) for label, path in transitions.items()}
    output_dir = Path(output_dir)
    require(not output_dir.exists(), 'Output directory must be new')
    grid, initial, records, sar_report, optical_report = provenance(
        grid_path, sar_diagnostics, candidate_receipt, baseline_report, specs)
    require(grid['crs'] == 'EPSG:32649' and type(grid['W']) is int and type(grid['H']) is int and
            grid['W'] > 0 and grid['H'] > 0 and grid['x1'] - grid['x0'] == grid['W'] * 10 and
            grid['y1'] - grid['y0'] == grid['H'] * 10, 'Invalid projected 10m grid')
    units = regions(grid, cell_pixels)
    ncols = math.ceil(grid['W'] / cell_pixels)
    nregions = len(units)
    resolved = {str(p.resolve()): label for label, p in specs.items()}
    require(len(resolved) == 5, 'Duplicate transition input paths')
    sar_label = resolved.get(str(Path(fusion_sar).resolve()))
    opt_label = resolved.get(str(Path(fusion_optical).resolve()))
    require(sar_label is not None and records[sar_label]['family'] == 'sar' and
            records[sar_label]['producer_key'] == 'C2', 'Fusion SAR must be supplied C2 transition')
    require(opt_label is not None and records[opt_label]['family'] == 'optical' and
            records[opt_label]['producer_key'] == DATES[0], 'Fusion optical must be supplied baseline-to-Jul13 transition')
    families = {family: [label for label, r in records.items() if r['family'] == family] for family in ('sar', 'optical')}
    histograms = {label: np.zeros((nregions, 5), np.int64) for label in specs}
    fusion_hist = {label: np.zeros((nregions, 3), np.int64) for label in FUSIONS}
    agree_hist = np.zeros((nregions, 5), np.int64)
    common_sensitivity = {family: {label: np.zeros(nregions, np.int64) for label in labels}
                          for family, labels in families.items()}
    sensitivity_valid = {family: np.zeros(nregions, np.int64) for family in families}
    fusion_names = {'fusion_consensus': 'fusion_new_consensus.tif', 'fusion_union': 'fusion_new_union.tif'}
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024))
        sources = {label: stack.enter_context(rasterio.open(path)) for label, path in specs.items()}
        for ds in sources.values():
            check_grid(ds, grid)
        output_dir.mkdir(parents=True, exist_ok=False)
        profile = dict(driver='GTiff', width=grid['W'], height=grid['H'], count=1, dtype='uint8',
                       crs=grid['crs'], transform=from_origin(grid['x0'], grid['y1'], 10, 10),
                       nodata=255, tiled=True, compress='deflate', BIGTIFF='IF_SAFER')
        writers = {label: stack.enter_context(rasterio.open(output_dir / name, 'w', **profile))
                   for label, name in fusion_names.items()}
        for ds in writers.values():
            ds.update_tags(status='pending_completion', noGT='true', noeventfloodattribution='true',
                           interpretation='intersection/union of new candidates on mutually observed domain; not confidence bounds')
        # At most128 rows in memory; default100-row stripes exactly align spatial units.
        col_ids = np.arange(grid['W']) // cell_pixels
        # Split each row stripe at both the128-row budget and cell boundaries.
        top = 0
        while top < grid['H']:
            height = min(128, cell_pixels - (top % cell_pixels), grid['H'] - top)
            win = Window(0, top, grid['W'], height)
            rows = slice((top // cell_pixels) * ncols, (top // cell_pixels + 1) * ncols)
            arrays = {}
            for label, ds in sources.items():
                codes = ds.read(1, window=win)
                mask = ds.read_masks(1, window=win) > 0
                require(np.all(np.isin(codes, (0, 1, 2, 3, 255))), 'Illegal transition code: ' + label)
                require(np.array_equal(mask, codes != 255), 'GDAL mask differs from nodata codes: ' + label)
                arrays[label] = codes
                histograms[label][rows] += stripe_hist(np.where(codes == 255, 4, codes), col_ids, ncols, 5)
            consensus, union, agreement = fuse_new(arrays[sar_label], arrays[opt_label])
            for label, values in zip(FUSIONS, (consensus, union)):
                writers[label].write(values, 1, window=win)
                fusion_hist[label][rows] += stripe_hist(np.where(values == 255, 2, values), col_ids, ncols, 3)
            agree_hist[rows] += stripe_hist(agreement, col_ids, ncols, 5)
            for family, labels in families.items():
                common = np.logical_and.reduce([arrays[label] != 255 for label in labels])
                counts = stripe_hist(common.astype(np.uint8), col_ids, ncols, 2)
                sensitivity_valid[family][rows] += counts[:, 1]
                for label in labels:
                    new = common & (arrays[label] == 2)
                    common_sensitivity[family][label][rows] += stripe_hist(new.astype(np.uint8), col_ids, ncols, 2)[:, 1]
            top += height
        _, final, _, _, _ = provenance(grid_path, sar_diagnostics, candidate_receipt, baseline_report, specs)
        require(final == initial, 'Inputs/reports/tool/core changed during aggregation')
        for label, metadata in records.items():
            producer = (sar_report['sar_transition'][metadata['producer_key']] if metadata['family'] == 'sar'
                        else optical_report['transitions'][metadata['producer_key']])
            reconcile(transition_counts(histograms[label].sum(axis=0)), producer, metadata['family'])
        for ds in writers.values():
            ds.update_tags(status='completed_unvalidated', tool_sha256=final['tool_sha256'], source_hashes_rechecked='true')
    regional_rows, scenario_records = [], {}
    for label, metadata in records.items():
        total_counts = transition_counts(histograms[label].sum(axis=0))
        scenario_records[label] = {**metadata, 'counts': enrich(total_counts)}
        for i, unit in enumerate(units):
            counts = transition_counts(histograms[label][i])
            require(counts['total_pixels'] == unit['total_pixels'], 'Region area conservation failed')
            regional_rows.append({'region_id': unit['region_id'], 'scenario': label,
                                  'scenario_kind': metadata['scenario_kind'], 'scenario_metric': metadata['scenario_metric'],
                                  **enrich(counts)})
    for label in FUSIONS:
        metric = 'new_candidate_evidence_intersection' if label == 'fusion_consensus' else 'new_candidate_evidence_union'
        scenario_records[label] = {'scenario_kind': 'fusion_new_candidate_only', 'scenario_metric': metric,
                                  'input_sources': [{'scenario': k, 'input_file': records[k]['input_file'],
                                                     'input_sha256': records[k]['input_sha256']} for k in (sar_label, opt_label)],
                                  'output_file': fusion_names[label], 'output_sha256': sha256(output_dir / fusion_names[label]),
                                  'counts': enrich(binary_counts(fusion_hist[label].sum(axis=0)))}
        for i, unit in enumerate(units):
            counts = binary_counts(fusion_hist[label][i])
            require(counts['total_pixels'] == unit['total_pixels'], 'Fusion region area conservation failed')
            regional_rows.append({'region_id': unit['region_id'], 'scenario': label,
                                  'scenario_kind': 'fusion_new_candidate_only', 'scenario_metric': metric, **enrich(counts)})
    agreement_rows, sensitivity_rows = [], []
    for i, unit in enumerate(units):
        names = ('neither_pixels', 'sar_only_pixels', 'optical_only_pixels', 'intersection_pixels', 'unknown_pixels')
        a = dict(zip(names, map(int, agree_hist[i])))
        a['union_pixels'] = a['sar_only_pixels'] + a['optical_only_pixels'] + a['intersection_pixels']
        a['observed_pixels'] = unit['total_pixels'] - a['unknown_pixels']
        require(a['observed_pixels'] == a['union_pixels'] + a['neither_pixels'], 'Fusion agreement partition failure')
        agreement_rows.append({'region_id': unit['region_id'], **a})
        for family, labels in families.items():
            native = [int(histograms[label][i, 2]) for label in labels]
            shared = [int(common_sensitivity[family][label][i]) for label in labels]
            coverage = [1 - int(histograms[label][i, 4]) / unit['total_pixels'] for label in labels]
            sensitivity_rows.append({'region_id': unit['region_id'], 'family': family,
                                     'scenarios': labels, 'native_new_min_pixels': min(native), 'native_new_max_pixels': max(native),
                                     'native_coverage_min': min(coverage), 'native_coverage_max': max(coverage),
                                     'family_common_observed_pixels': int(sensitivity_valid[family][i]),
                                     'common_new_min_pixels': min(shared), 'common_new_max_pixels': max(shared),
                                     'common_new_by_scenario_pixels': shared})
    global_sensitivity = {}
    for family, labels in families.items():
        global_sensitivity[family] = {'scenarios': labels,
            'family_common_observed_pixels': int(sensitivity_valid[family].sum()),
            'common_new_pixels': {label: int(values.sum()) for label, values in common_sensitivity[family].items()},
            'native_new_pixels': {label: scenario_records[label]['counts']['new_pixels'] for label in labels},
            'native_coverage': {label: scenario_records[label]['counts']['coverage'] for label in labels}}
    for name, rows in [('regions.csv', units), ('region_scenarios.csv', regional_rows),
                       ('region_fusion_agreement.csv', agreement_rows), ('region_sensitivity.csv', sensitivity_rows)]:
        write_csv(output_dir / name, rows)
    totals = dict(zip(('neither_pixels', 'sar_only_pixels', 'optical_only_pixels', 'intersection_pixels', 'unknown_pixels'),
                      map(int, agree_hist.sum(axis=0))))
    totals['union_pixels'] = totals['intersection_pixels'] + totals['sar_only_pixels'] + totals['optical_only_pixels']
    report = {'title': 'Q2/Q3 未验证候选变化的空间聚合、融合与条件H1参考分级',
              'status': 'completed_unvalidated_conditional_H1', 'unvalidated': True, 'noGT': True,
              'noeventfloodattribution': True, 'validated_business_disaster_levels': False,
              'source_model_used': None, 'training_performed': False,
              'provenance': final, 'source_hashes_rechecked_after_processing': True,
              'grid': grid, 'grid_pixels': grid['W'] * grid['H'],
              'grid_projected_km2': grid['W'] * grid['H'] / 10000.,
              'area_basis': '100 m2 per projected grid pixel; not exact geodesic/equal-area measurement or administrative city area',
              'region_definition': {'cell_pixels': cell_pixels, 'nominal_cell_m': cell_pixels * 10,
                                    'region_count': nregions, 'id': 'R{zero_based_region_row:03d}C{zero_based_region_col:03d}',
                                    'alignment': 'same upper-left origin as 10m grid; boundary cells use actual pixel count'},
              'H1': CORE.H1, 'H1_formula': 'I=(A/S)*log1p(A/1km2); A is new candidate area only; S is complete unit area',
              'H1_interpretation': 'Conditional research hypothesis on unvalidated candidates. Equal cutoffs belong to lower level. No single level when unknown area remains.',
              'coverage_bounds': 'A_lower=observed new candidate area; A_upper=A_lower+unknown area. Classification error excluded; these are not confidence intervals.',
              'scenarios': scenario_records,
              'baseline_temporal_context': temporal_context(optical_report),
              'fusion': {'sar_scenario': sar_label, 'optical_scenario': opt_label, 'agreement_counts': totals,
                         'domain': 'both selected transitions observed; unknown in either remains unknown in both fusion products',
                         'dates': 'SAR Jul4-to-Jul16 versus provided optical baseline-to-Jul13; dates/baselines differ and remain unverified',
                         'interpretation': 'intersection/union are evidence combinations, not truth bounds, calibrated confidence or statistical confidence intervals; persistent/retreat/net undefined for fusion'},
              'sensitivity': global_sensitivity,
              'sensitivity_interpretation': 'Three SAR thresholds and two optical later dates are scenarios, not flood-peak observations. Family-common domains reported separately from native coverage. New counts need not be monotone across SAR thresholds.',
              'tables': {name: {'file': name, 'sha256': sha256(output_dir / name)} for name in
                         ('regions.csv', 'region_scenarios.csv', 'region_fusion_agreement.csv', 'region_sensitivity.csv')},
              'regional_scenario_rows': len(regional_rows),
              'limitations': ['No independent flood attribution or target accuracy.',
                              'No water-depth inference from DEM without water-level and hydraulic evidence.',
                              'No application or retraining of the fixed source LightGBM.',
                              'These grid units are not administrative regions.',
                              'Baseline output hashes are producer-bound; Q23 additionally checks full output codes/counts, not independent scene truth.']}
    with (output_dir / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('grid', 'sar-diagnostics', 'candidate-receipt', 'baseline-report', 'fusion-sar', 'fusion-optical', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--transition', action='append', required=True, help='LABEL:PATH, repeated for exactly five transition rasters')
    parser.add_argument('--cell-pixels', type=int, default=100)
    args = parser.parse_args()
    specs = {}
    for item in args.transition:
        label, sep, path = item.partition(':')
        require(sep and label not in specs and path, 'Invalid/duplicate transition LABEL:PATH')
        specs[label] = Path(path)
    result = analyze(args.grid, args.sar_diagnostics, args.candidate_receipt, args.baseline_report,
                     specs, args.fusion_sar, args.fusion_optical, args.output_dir, args.cell_pixels)
    print(f"{result['status']}: {args.output_dir}; not business disaster levels")


if __name__ == '__main__':
    main()

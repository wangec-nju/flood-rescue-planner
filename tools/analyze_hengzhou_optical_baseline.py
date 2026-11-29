#!/usr/bin/env python3
"""Provided-baseline versus later water-candidate differences, not verified flood maps.

Independent offline tool. Does not import the prior candidate producer, train any
model, or alter its products. Receipt verification binds bytes and provenance
assertions, not acquisition dates, reflectance calibration, or scientific truth.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from hengzhou_data_paths import legacy_raster_path

COMMIT = '316f5c36bf80300108fcefc9bcec7ad6bd6691ad'
DATES = ('2026-07-13', '2026-07-25')
BANDS = ('B02', 'B03', 'B04', 'B08', 'B11', 'B12')
ROWS = 128


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_receipt(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def baseline_candidates(raw, masks, doy, doy_mask):
    """Zero reflectance is permitted; validity is not raw>0 per band."""
    require(raw.shape[0] == 6 and masks.shape == raw.shape, 'Expected six optical bands/masks')
    mask_ok = np.all(masks, axis=0)
    finite = np.all(np.isfinite(raw), axis=0)
    nonnegative = np.all(raw >= 0, axis=0)
    dated = doy_mask & (doy > 0)
    eligible = mask_ok & finite & nonnegative & dated
    green, nir, swir = (raw[i].astype(np.float64) for i in (1, 3, 4))
    d_m, d_n = green + swir, green + nir
    denominators = np.isfinite(d_m) & np.isfinite(d_n) & (d_m > 0) & (d_n > 0)
    calculable = eligible & denominators
    mi, ni = np.zeros(doy.shape, np.float64), np.zeros(doy.shape, np.float64)
    # Subtraction occurs only on finite inputs, including float32 infinities in rejected bands.
    delta_m, delta_n = np.zeros(doy.shape, np.float64), np.zeros(doy.shape, np.float64)
    np.subtract(green, swir, out=delta_m, where=calculable)
    np.subtract(green, nir, out=delta_n, where=calculable)
    np.divide(delta_m, d_m, out=mi, where=calculable)
    np.divide(delta_n, d_n, out=ni, where=calculable)
    physical_m = np.isfinite(mi) & (mi >= -1) & (mi <= 1)
    physical_n = np.isfinite(ni) & (ni >= -1) & (ni <= 1)
    bad = calculable & ~(physical_m & physical_n)
    valid = calculable & ~bad
    candidate = valid & (mi > 0) & (ni > 0)
    out_calendar = (doy < 91) | (doy > 184)
    stats = {
        'total': doy.size, 'all_six_gdal_valid': np.count_nonzero(mask_ok),
        'invalid_any_nonfinite': np.count_nonzero(~finite),
        'invalid_any_negative': np.count_nonzero(~nonnegative),
        'doy_positive_and_masked_valid': np.count_nonzero(dated),
        'eligible_before_denominators': np.count_nonzero(eligible),
        'eligible_invalid_denominator': np.count_nonzero(eligible & ~denominators),
        'mndwi_outside_physical_range': np.count_nonzero(calculable & ~physical_m),
        'ndwi_outside_physical_range': np.count_nonzero(calculable & ~physical_n),
        'either_index_outside_physical_range': np.count_nonzero(bad),
        'valid': np.count_nonzero(valid), 'unknown': doy.size - np.count_nonzero(valid),
        'candidate': np.count_nonzero(candidate),
        'valid_with_any_zero_reflectance': np.count_nonzero(valid & np.any(raw == 0, axis=0)),
        'valid_doy_outside_91_184_if_calendar_2026': np.count_nonzero(valid & out_calendar),
    }
    return valid, candidate, stats


def compare(before, after_codes, before_valid, after_mask):
    require(np.all(np.isin(after_codes, (0, 1, 255))), 'Invalid later candidate code')
    require(np.array_equal(after_mask, after_codes != 255), 'Later candidate mask disagrees with nodata255')
    common = before_valid & after_mask & (after_codes != 255)
    after = after_codes == 1
    lookup = np.array([0, 2, 3, 1], np.uint8)
    result = lookup[before.astype(np.uint8) * 2 + after.astype(np.uint8)]
    result[~common] = 255
    counts = {k: int(np.count_nonzero(result == code)) for k, code in
              (('dry', 0), ('persistent', 1), ('gain', 2), ('retreat', 3), ('unknown', 255))}
    counts['common_valid'] = int(np.count_nonzero(common))
    counts['baseline_candidate_common'] = counts['persistent'] + counts['retreat']
    counts['later_candidate_common'] = counts['persistent'] + counts['gain']
    counts['net'] = counts['gain'] - counts['retreat']
    require(counts['net'] == counts['later_candidate_common'] - counts['baseline_candidate_common'], 'Net balance failed')
    return result, counts


def geometry(ds, grid, count, dtypes, nodata=None):
    require((ds.width, ds.height, ds.count) == (grid['W'], grid['H'], count), 'Shape/band mismatch: ' + ds.name)
    require(ds.crs == rasterio.crs.CRS.from_epsg(32649), 'Expected EPSG:32649: ' + ds.name)
    require(np.allclose(tuple(ds.transform), tuple(from_origin(grid['x0'], grid['y1'], 10, 10)),
                        rtol=0, atol=1e-8), 'Affine/grid mismatch: ' + ds.name)
    require(all(d in dtypes for d in ds.dtypes), 'Unsupported dtype: ' + ds.name)
    require(all(Path(p).resolve() == Path(ds.name).resolve() for p in ds.files), 'Unbound GDAL sidecar: ' + ds.name)
    if nodata is not None:
        require(ds.nodata == nodata, 'Nodata mismatch: ' + ds.name)


def asset_binding(release_dir, name):
    path = release_dir / 'files' / name
    receipt_path = release_dir / (name + '.receipt.json')
    receipt, receipt_sha = read_receipt(receipt_path)
    require(receipt.get('status') == 'success' and receipt.get('name') == name,
            'Asset receipt must be successful and named correctly: ' + name)
    require(type(receipt.get('asset_id')) is int and receipt['asset_id'] > 0, 'Asset ID missing: ' + name)
    sha = digest(path)
    size = path.stat().st_size
    require(receipt.get('expected_sha256') == sha and receipt.get('independent_final_sha256') == sha,
            'Asset SHA256 mismatch: ' + name)
    require(receipt.get('expected_size') == size and receipt.get('independent_final_size') == size,
            'Asset size mismatch: ' + name)
    return {'asset_id': receipt['asset_id'], 'sha256': sha, 'bytes': size,
            'receipt_sha256': receipt_sha, 'receipt_path': str(receipt_path.resolve()),
            'asset_url': receipt.get('url'), 'path': str(path.resolve())}


def provenance(data_dir, release_dir, candidate_dir, candidate_receipt, audit_manifest, grid, terrain):
    audit, audit_sha = read_receipt(audit_manifest)
    require(audit.get('status') == 'complete' and audit.get('all_git_objects_match') is True and
            audit.get('source_commit') == COMMIT and audit.get('grid') == grid, 'Audit manifest incomplete or incompatible')
    rows = audit.get('rasters')
    require(isinstance(rows, list), 'Missing audit rasters')
    matching = [r for r in rows if r.get('file') == 's2_pre_doy.tif']
    require(len(matching) == 1, 'DOY must appear exactly once in audit manifest')
    doy_sha = digest(legacy_raster_path(data_dir, 's2_pre_doy.tif'))
    require(matching[0].get('sha256') == doy_sha, 'DOY differs from audited hash')
    grid_sha = digest(data_dir / 'grid.json')
    require(json.loads((data_dir / 'grid.json').read_bytes()) == grid, 'Actual grid changed')
    checked, checked_sha = read_receipt(candidate_receipt)
    require(checked.get('status') == 'passed_numerical_spatial_consistency' and
            checked.get('source_commit') == COMMIT, 'Candidate independent verification did not pass')
    require(checked.get('audit_manifest', {}).get('sha256') == audit_sha, 'Candidate verifier used different audit manifest')
    diag_path = candidate_dir / 'diagnostics.json'
    diag, diag_sha = read_receipt(diag_path)
    require(checked.get('diagnostics', {}).get('sha256') == diag_sha, 'Candidate diagnostics hash mismatch')
    require(diag.get('status') == 'completed_unvalidated' and diag.get('verified_source_commit') == COMMIT and
            diag.get('grid') == grid and diag.get('audit_manifest_sha256') == audit_sha,
            'Candidate diagnostics incomplete or provenance incompatible')
    require(diag.get('noGT') is True and diag.get('noeventfloodattribution') is True,
            'Candidate diagnostics must retain scientific limitations')
    require(checked.get('input_sha256', {}).get('grid.json') == grid_sha and
            diag.get('input_sha256', {}).get('grid.json') == grid_sha, 'Candidate/audit grid input mismatch')
    output_hashes = {}
    for d in DATES:
        name = f's2_{d}_candidate.tif'
        sha = digest(candidate_dir / name)
        require(checked.get('output_sha256', {}).get(name) == sha, 'Later candidate hash mismatch: ' + name)
        output_hashes[name] = sha
    assets = {name: asset_binding(release_dir, name) for name in
              ['s2_pre_mosaic.tif'] + ([f'static_{k}.tif' for k in ('dem', 'slope', 'hand')] if terrain else [])}
    return {
        'git_source_commit': COMMIT,
        'git_commit_scope': 'DOY and earlier candidate provenance only; Release assets are separately bound by asset ID and SHA256',
        'audit_manifest_sha256': audit_sha, 'audit_manifest_path': str(Path(audit_manifest).resolve()),
        'candidate_verification_receipt_sha256': checked_sha,
        'candidate_verification_receipt_path': str(Path(candidate_receipt).resolve()),
        'candidate_verification_scope': checked.get('scope'),
        'candidate_diagnostics_sha256': diag_sha,
        'input_sha256': {'grid.json': grid_sha, 's2_pre_doy.tif': doy_sha, **output_hashes},
        'release_assets': assets, 'tool_sha256': digest(Path(__file__)),
    }


def add(target, counts):
    for key, value in counts.items():
        target[key] = target.get(key, 0) + int(value)


def with_area(counts):
    return {k: {'pixels': int(v), 'projected_grid_km2': int(v) / 10000.} for k, v in counts.items()}


def terrain_strata(values, valid_mask, gain, kind):
    good = valid_mask & np.isfinite(values)
    if kind == 'slope':
        good &= (values >= 0) & (values <= 90)
        groups = {'le5_deg': values <= 5, 'gt5_le15_deg': (values > 5) & (values <= 15), 'gt15_deg': values > 15}
    elif kind == 'hand':
        good &= values >= 0
        groups = {'le2_m': values <= 2, 'gt2_le10_m': (values > 2) & (values <= 10), 'gt10_m': values > 10}
    else:
        groups = {'le50_m': values <= 50, 'gt50_le200_m': (values > 50) & (values <= 200), 'gt200_m': values > 200}
    counts = {key: np.count_nonzero(gain & good & mask) for key, mask in groups.items()}
    counts['unknown_or_invalid'] = np.count_nonzero(gain & ~good)
    return counts


def analyze(data_dir, release_dir, candidate_dir, candidate_receipt, audit_manifest, output_dir, include_terrain=False):
    data_dir, release_dir, candidate_dir, output_dir = map(Path, (data_dir, release_dir, candidate_dir, output_dir))
    require(not output_dir.exists(), 'Output directory must be new; no overwrite')
    grid = json.loads((data_dir / 'grid.json').read_bytes())
    require(grid['W'] > 0 and grid['H'] > 0 and grid['crs'] == 'EPSG:32649' and
            grid['x1'] - grid['x0'] == grid['W'] * 10 and grid['y1'] - grid['y0'] == grid['H'] * 10,
            'Invalid projected 10m Hengzhou grid')
    initial = provenance(data_dir, release_dir, candidate_dir, candidate_receipt, audit_manifest, grid, include_terrain)
    baseline_stats, doy_stats = {}, {}
    transitions = {d: {} for d in DATES}
    strata = {d: {} for d in DATES}
    doy_hist = np.zeros(65536, np.int64)
    output_names = {d: f'provided_baseline_to_s2_{d}_candidate_change.tif' for d in DATES}
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024))
        base = stack.enter_context(rasterio.open(release_dir / 'files' / 's2_pre_mosaic.tif'))
        doy = stack.enter_context(rasterio.open(legacy_raster_path(data_dir, 's2_pre_doy.tif')))
        later = {d: stack.enter_context(rasterio.open(candidate_dir / f's2_{d}_candidate.tif')) for d in DATES}
        terrain = {k: stack.enter_context(rasterio.open(release_dir / 'files' / f'static_{k}.tif'))
                   for k in ('dem', 'slope', 'hand')} if include_terrain else {}
        geometry(base, grid, 6, ('uint16', 'float32'))
        geometry(doy, grid, 1, ('uint16',))
        for ds in later.values():
            geometry(ds, grid, 1, ('uint8',), 255)
        for ds in terrain.values():
            geometry(ds, grid, 1, ('float32', 'float64', 'int16', 'uint16', 'int32'))
        actual = {'dtypes': list(base.dtypes), 'count': base.count, 'crs': str(base.crs),
                  'transform': list(base.transform), 'descriptions': list(base.descriptions),
                  'scales': list(base.scales), 'offsets': list(base.offsets),
                  'shape': [base.height, base.width], 'nodata_repr': str(base.nodata),
                  'dtype_matches_documented_uint16': all(d == 'uint16' for d in base.dtypes)}
        # Ratios require common scale and zero additive offset; never silently reinterpret metadata.
        require(len(set(base.scales)) == 1 and base.scales[0] > 0 and all(x == 0 for x in base.offsets),
                'Per-band scale or offset requires explicit radiometric interpretation')
        output_dir.mkdir(parents=True, exist_ok=False)
        profile = dict(driver='GTiff', width=grid['W'], height=grid['H'], count=1, dtype='uint8',
                       crs=grid['crs'], transform=from_origin(grid['x0'], grid['y1'], 10, 10),
                       nodata=255, compress='deflate', tiled=True, BIGTIFF='IF_SAFER')
        writers = {d: stack.enter_context(rasterio.open(output_dir / name, 'w', **profile))
                   for d, name in output_names.items()}
        for ds in writers.values():
            ds.update_tags(status='pending_completion', noGT='true', noeventfloodattribution='true',
                           interpretation='provided baseline versus later water candidate difference; not flood map')
        for row in range(0, grid['H'], ROWS):
            win = Window(0, row, grid['W'], min(ROWS, grid['H'] - row))
            raw = base.read(window=win)
            masks = base.read_masks(window=win) > 0
            days = doy.read(1, window=win)
            day_mask = doy.read_masks(1, window=win) > 0
            valid, candidate, stats = baseline_candidates(raw, masks, days, day_mask)
            add(baseline_stats, stats)
            positive = day_mask & (days > 0)
            outside = positive & ((days < 91) | (days > 184))
            add(doy_stats, {'total': days.size, 'gdal_valid': np.count_nonzero(day_mask),
                            'zero_raw': np.count_nonzero(days == 0), 'positive_gdal_valid': np.count_nonzero(positive),
                            'outside_91_184_if_calendar_2026': np.count_nonzero(outside)})
            doy_hist += np.bincount(days[positive], minlength=65536)
            terrain_arrays = {k: (ds.read(1, window=win), ds.read_masks(1, window=win) > 0) for k, ds in terrain.items()}
            for d, ds in later.items():
                codes, counts = compare(candidate, ds.read(1, window=win), valid, ds.read_masks(1, window=win) > 0)
                writers[d].write(codes, 1, window=win)
                add(transitions[d], counts)
                for kind, (values, mask) in terrain_arrays.items():
                    add(strata[d].setdefault(kind, {}), terrain_strata(values, mask, codes == 2, kind))
        final = provenance(data_dir, release_dir, candidate_dir, candidate_receipt, audit_manifest, grid, include_terrain)
        require(final == initial, 'Input/receipt/tool changed during processing; no successful report')
        for d, counts in transitions.items():
            require(counts['net'] == counts['later_candidate_common'] - counts['baseline_candidate_common'], 'Net closure failed')
            for counts_by_class in strata[d].values():
                require(sum(counts_by_class.values()) == counts['gain'], 'Terrain strata do not partition gain candidates')
        for ds in writers.values():
            ds.update_tags(status='completed_unvalidated', provenance_rechecked='true',
                           tool_sha256=final['tool_sha256'],
                           release_asset_id=str(final['release_assets']['s2_pre_mosaic.tif']['asset_id']),
                           release_asset_sha256=final['release_assets']['s2_pre_mosaic.tif']['sha256'])
    observed_doys = np.flatnonzero(doy_hist)
    report = {
        'title': '提供基线与后期的水体候选差异', 'status': 'completed_unvalidated',
        'unvalidated': True, 'noGT': True, 'noeventfloodattribution': True,
        'source_model_used': None, 'training_performed': False,
        'provenance': final, 'source_hashes_rechecked_after_processing': True,
        'grid': grid, 'grid_pixels': grid['W'] * grid['H'],
        'grid_projected_km2': grid['W'] * grid['H'] / 10000.,
        'area_basis': '100 m2 projected grid cell; not exact equal-area/geodesic area and not administrative city extent',
        'window_rows': ROWS, 'actual_baseline_header': actual,
        'declared_band_order': list(BANDS),
        'band_mapping_basis': 'repository declaration B02/B03/B04/B08/B11/B12 only; scene IDs/calibration not independently authenticated',
        'index_rule': 'MNDWI=(B03-B11)/(B03+B11); NDWI=(B03-B08)/(B03+B08); candidate both >0',
        'radiometry': 'Ratios use actual stored values with float64 arithmetic. Common positive multiplicative scale cancels; no assumption that float32 proves physical reflectance calibration.',
        'validity_rule': 'All six GDAL masks valid; all six finite and nonnegative; DOY GDAL-valid and >0; both denominators >0; both indices finite within [-1,1]. Zero reflectance may be valid.',
        'baseline_native_domain': with_area(baseline_stats),
        'baseline_count_note': 'Invalid-condition counts can overlap; only valid + unknown is a partition.',
        'doy': {'counts': with_area(doy_stats),
                'observed_positive_min': int(observed_doys[0]) if len(observed_doys) else None,
                'observed_positive_max': int(observed_doys[-1]) if len(observed_doys) else None,
                'positive_histogram': {str(int(k)): int(doy_hist[k]) for k in observed_doys},
                'calendar_interpretation': '2026 Jan1=1 would put declared Apr1-Jul3 window at DOY91..184. Out-of-window positives are reported, not silently removed.',
                'conditional_window_conflict': doy_stats['outside_91_184_if_calendar_2026'] > 0,
                'independently_authenticated_dates': False,
                'missing_provenance': ['sceneIDs', 'day-of-year epoch/origin convention', 'independent year/acquisition verification']},
        'later_dates': 'Jul13/Jul25 2026 are repository declarations; not independently authenticated acquisition dates',
        'transition_codes': {'0': 'noncandidate both', '1': 'persistent candidate', '2': 'gain candidate', '3': 'retreat candidate', '255': 'unknown'},
        'transition_domain': 'Per-date intersection of valid provided baseline and later candidate mask; unknown is not dry',
        'transitions': {d: with_area(c) for d, c in transitions.items()},
        'terrain_gain_strata': {d: {k: with_area(c) for k, c in groups.items()} for d, groups in strata.items()},
        'terrain_enabled': include_terrain,
        'terrain_note': 'Description of gain candidates only; no terrain/forest hard exclusion. DEM/HAND units metres, slope degrees from repository declaration.',
        'outputs': {d: {'file': n, 'sha256': digest(output_dir / n)} for d, n in output_names.items()},
        'limitations': ['Baseline temporal origin and scene identities unverified; this is not an independently certified pre-event scene.',
                       'Differences are water-candidate changes, not confirmed flood extent or July6 event attribution.',
                       'Receipt verification proves byte consistency with supplied records, not label accuracy or acquisition dates.',
                       'Prior candidate verifier checks histograms and sampled windows, not every source-to-output pixel.',
                       'No fixed LightGBM application, no new training, no population/route/administrative conclusions.'],
    }
    with (output_dir / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True, help='Existing grid.json and s2_pre_doy.tif')
    p.add_argument('--release-dir', type=Path, required=True, help='Asset receipts plus files/ directory')
    p.add_argument('--candidate-dir', type=Path, required=True)
    p.add_argument('--candidate-receipt', type=Path, required=True, help='Successful independent candidate verification JSON')
    p.add_argument('--audit-manifest', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True, help='Must not exist')
    p.add_argument('--include-terrain', action='store_true', help='Require successful DEM/slope/HAND asset receipts and report strata')
    a = p.parse_args()
    report = analyze(a.data_dir, a.release_dir, a.candidate_dir, a.candidate_receipt,
                     a.audit_manifest, a.output_dir, a.include_terrain)
    print(f"{report['status']}: {a.output_dir}; no independent flood attribution")


if __name__ == '__main__':
    main()

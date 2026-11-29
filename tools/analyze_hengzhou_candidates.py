#!/usr/bin/env python3
"""Independent, unvalidated water-candidate diagnostics; no model or labels used."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from hengzhou_data_paths import legacy_raster_dir, legacy_raster_path

COMMIT = '316f5c36bf80300108fcefc9bcec7ad6bd6691ad'
DATES = ('2026-05-22', '2026-06-03', '2026-06-15', '2026-06-27',
         '2026-07-04', '2026-07-16', '2026-07-28', '2026-08-09')
OPT_DATES = ('2026-07-12', '2026-07-13', '2026-07-25')
THRESHOLDS = {'C1': (-18., -26.), 'C2': (-16., -24.), 'C3': (-14., -22.)}
ROW_BLOCK = 128


def decode_index(raw):
    return (raw.astype(np.float32) - 101.) / 100.


def sar_candidates(vv, vh, vv_mask, vh_mask):
    valid = (vv > 0) & (vh > 0) & vv_mask & vh_mask
    vv_db, vh_db = vv.astype(np.float32) / 5. - 35., vh.astype(np.float32) / 5. - 35.
    return valid, {k: valid & (vv_db <= a) & (vh_db <= b)
                   for k, (a, b) in THRESHOLDS.items()}


def transition(before, after, valid):
    """255 unknown, 0 dry both dates, 1 persistent, 2 new, 3 retreat."""
    out = np.full(valid.shape, 255, dtype=np.uint8)
    out[valid] = 0
    out[valid & before & after] = 1
    out[valid & ~before & after] = 2
    out[valid & before & ~after] = 3
    counts = {name: int(np.count_nonzero(out == code)) for name, code in
              [('dry', 0), ('persistent', 1), ('new_dark', 2), ('retreat', 3)]}
    counts['valid'] = int(np.count_nonzero(valid))
    counts['before'] = counts['persistent'] + counts['retreat']
    counts['after'] = counts['persistent'] + counts['new_dark']
    counts['net'] = counts['new_dark'] - counts['retreat']
    assert counts['net'] == counts['after'] - counts['before']
    assert sum(counts[k] for k in ('dry', 'persistent', 'new_dark', 'retreat')) == counts['valid']
    return out, counts


def optical_mosaic(tiles, shape):
    """Input tile order is authoritative: caller supplies lexicographic order.

    Tiles are (three bands, three GDAL valid masks). Overlap/disagreement
    are boolean unions, counting each geographic pixel at most once.
    """
    seen = np.zeros(shape, bool)
    overlap = np.zeros(shape, bool)
    any_water = np.zeros(shape, bool)
    any_dry = np.zeros(shape, bool)
    covered = np.zeros(shape, bool)
    water = np.zeros(shape, bool)
    lo, hi = np.zeros(shape, bool), np.zeros(shape, bool)
    selected_counts = []
    for bands, masks in tiles:
        a, b, scl = bands
        gdal_valid = np.all(masks, axis=0)
        index_valid = (a >= 1) & (a <= 201) & (b >= 1) & (b <= 201)
        covered |= gdal_valid & index_valid & (scl > 0)
        valid = gdal_valid & index_valid & np.isin(scl, (4, 5, 6))
        mi, ni = decode_index(a), decode_index(b)
        candidate = valid & (mi > 0.) & (ni > 0.)
        overlap |= seen & valid
        any_water |= candidate
        any_dry |= valid & ~candidate
        take = valid & ~seen
        water[take] = candidate[take]
        lo[take] = ((mi > -0.1) & (ni > 0.))[take]
        hi[take] = ((mi > 0.1) & (ni > 0.))[take]
        selected_counts.append(int(np.count_nonzero(take)))
        seen |= valid
    return {'valid': seen, 'candidate': water, 'covered': covered,
            'overlap': overlap, 'disagreement': any_water & any_dry,
            'mndwi_gt_minus_0_1': lo, 'mndwi_gt_plus_0_1': hi,
            'selected_counts': selected_counts}


def increment(target, values):
    for key, value in values.items():
        target[key] = target.get(key, 0) + int(value)


def add_area(counts):
    """Each count retains its signed count and projected-grid area."""
    return {k: {'pixels': int(v), 'projected_grid_km2': int(v) * 0.0001}
            for k, v in counts.items()}


def validate_grid(ds, grid, bands, dtype=None):
    expected = from_origin(grid['x0'], grid['y1'], 10, 10)
    if (ds.width, ds.height, ds.count) != (grid['W'], grid['H'], bands):
        raise ValueError(f'Grid dimensions/band count mismatch: {ds.name}')
    if ds.crs != rasterio.crs.CRS.from_string(grid['crs']):
        raise ValueError(f'CRS mismatch: {ds.name}')
    if not np.allclose(tuple(ds.transform), tuple(expected), rtol=0, atol=1e-8):
        raise ValueError(f'Grid transform mismatch: {ds.name}')
    if dtype and any(d != dtype for d in ds.dtypes):
        raise ValueError(f'Dtype mismatch: {ds.name}: {ds.dtypes}')


def sha256_file(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def provenance_snapshot(input_paths, grid, audit_manifest=None):
    """Compare bytes actually consumed with the independent audit receipt.

    This validates the receipt's claims and hashes; it is not a signature or
    an independent network fetch of the Git commit.
    """
    manifest = None
    manifest_sha = None
    if audit_manifest is not None:
        raw = Path(audit_manifest).read_bytes()
        manifest_sha = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if (manifest.get('status') != 'complete' or
                manifest.get('all_git_objects_match') is not True or
                manifest.get('source_commit') != COMMIT):
            raise ValueError('Audit manifest must be complete, all_git_objects_match=true, and match pinned commit')
        if manifest.get('grid') != grid:
            raise ValueError('Audit manifest grid differs from actual grid.json')
        entries = manifest.get('rasters')
        if not isinstance(entries, list):
            raise ValueError('Audit manifest rasters must be a list')
        by_name = {}
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get('file'), str):
                raise ValueError('Malformed audit raster entry')
            name = entry['file']
            if Path(name).name != name or name in by_name:
                raise ValueError('Ambiguous audit raster filename')
            by_name[name] = entry.get('sha256')
    hashes = {}
    for path in input_paths:
        path = Path(path)
        actual = sha256_file(path)
        if path.name == 'grid.json':
            if json.loads(path.read_bytes()) != grid:
                raise ValueError('grid.json changed during provenance verification')
        elif manifest is not None:
            expected = by_name.get(path.name)
            if (not isinstance(expected, str) or len(expected) != 64 or
                    expected.lower() != actual):
                raise ValueError(f'Input SHA256 differs from audit manifest: {path.name}')
        hashes[path.name] = actual
    return {
        'source_commit': COMMIT,
        'source_commit_status': 'verified_against_audit_manifest' if manifest is not None else 'declared_unverified',
        'verified_source_commit': COMMIT if manifest is not None else None,
        'source_commit_basis': 'manifest complete/git-object match assertion plus actual input SHA256 and grid equality' if manifest is not None else 'task declaration only; arbitrary data-dir is not proven to originate from this commit',
        'audit_manifest_path': str(Path(audit_manifest).resolve()) if audit_manifest is not None else None,
        'audit_manifest_sha256': manifest_sha,
        'tool_sha256': sha256_file(Path(__file__)),
        'input_sha256': hashes,
    }


def analyze(data_dir, output_dir, audit_manifest=None):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Output directory must be new: {output_dir}')
    grid = json.loads((data_dir / 'grid.json').read_text(encoding='utf-8'))
    if rasterio.crs.CRS.from_string(grid['crs']) != rasterio.crs.CRS.from_epsg(32649):
        raise ValueError('Expected Hengzhou projected grid EPSG:32649')
    if (grid['W'] <= 0 or grid['H'] <= 0 or
        not np.isclose(grid['x1'] - grid['x0'], grid['W'] * 10, rtol=0, atol=1e-8) or
        not np.isclose(grid['y1'] - grid['y0'], grid['H'] * 10, rtol=0, atol=1e-8)):
        raise ValueError('grid.json must describe a positive 10m grid')
    optical_paths = {d: sorted(legacy_raster_dir(data_dir, 's2_').glob(f's2_{d}_*.tif')) for d in OPT_DATES}
    for d, expected in zip(OPT_DATES, (2, 6, 6)):
        if len(optical_paths[d]) != expected:
            raise ValueError(f'{d}: expected {expected} optical tiles, found {len(optical_paths[d])}')
    static_paths = {name: legacy_raster_path(data_dir, f'static_{name}.tif') for name in ('wc', 'occ')
                    if (legacy_raster_path(data_dir, f'static_{name}.tif')).is_file()}
    input_paths = [data_dir / 'grid.json'] + [legacy_raster_path(data_dir, f's1_{d}_{p}.tif')
                  for d in DATES for p in ('vv', 'vh')]
    input_paths += [p for paths in optical_paths.values() for p in paths] + list(static_paths.values())
    initial_provenance = provenance_snapshot(input_paths, grid, audit_manifest)
    sar_stats = {d: {k: {} for k in THRESHOLDS} for d in DATES}
    change_stats = {k: {} for k in THRESHOLDS}
    opt_stats = {d: {} for d in OPT_DATES}
    source_counts = {d: {p.name: 0 for p in optical_paths[d]} for d in OPT_DATES}
    cross, opt_change, strata = {}, {}, {}
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024))
        sar = {d: [stack.enter_context(rasterio.open(legacy_raster_path(data_dir, f's1_{d}_{p}.tif')))
                   for p in ('vv', 'vh')] for d in DATES}
        optical = {d: [stack.enter_context(rasterio.open(p)) for p in optical_paths[d]]
                   for d in OPT_DATES}
        static = {name: stack.enter_context(rasterio.open(path)) for name, path in static_paths.items()}
        all_sources = [ds for pair in sar.values() for ds in pair]
        all_sources += [ds for sources in optical.values() for ds in sources] + list(static.values())
        for ds in all_sources:
            if any(Path(p).resolve() != Path(ds.name).resolve() for p in ds.files):
                raise ValueError(f'Unbound GDAL sidecar input is not allowed: {ds.name}')
        for pair in sar.values():
            for ds in pair:
                validate_grid(ds, grid, 1, 'uint8')
        for sources in optical.values():
            for ds in sources:
                validate_grid(ds, grid, 3, 'uint8')
        for ds in static.values():
            validate_grid(ds, grid, 1)
        # Only create the output after all required inputs and headers validate.
        output_dir.mkdir(parents=True, exist_ok=False)
        profile = dict(driver='GTiff', width=grid['W'], height=grid['H'], count=1,
                       dtype='uint8', crs=grid['crs'],
                       transform=from_origin(grid['x0'], grid['y1'], 10, 10),
                       nodata=255, compress='deflate', tiled=True, BIGTIFF='IF_SAFER')
        writers = {k: stack.enter_context(rasterio.open(
            output_dir / f'sar_2026-07-04_to_2026-07-16_{k}.tif', 'w', **profile))
            for k in THRESHOLDS}
        opt_writers = {d: stack.enter_context(rasterio.open(
            output_dir / f's2_{d}_candidate.tif', 'w', **profile)) for d in OPT_DATES}
        for ds in list(writers.values()) + list(opt_writers.values()):
            ds.update_tags(status='unvalidated water candidate diagnostics', noGT='true',
                           noeventfloodattribution='true', source_commit=COMMIT,
                           source_commit_status='declared_unverified_pending_completion',
                           dates='repository declared; acquisition dates unverified')
        for row in range(0, grid['H'], ROW_BLOCK):
            h = min(ROW_BLOCK, grid['H'] - row)
            win = Window(0, row, grid['W'], h)
            shape = (h, grid['W'])
            s = {}
            for d, (vv, vh) in sar.items():
                s[d] = sar_candidates(vv.read(1, window=win), vh.read(1, window=win),
                                      vv.read_masks(1, window=win) > 0,
                                      vh.read_masks(1, window=win) > 0)
            common = np.logical_and.reduce([s[d][0] for d in DATES])
            for d in DATES:
                valid, candidates = s[d]
                for k in THRESHOLDS:
                    increment(sar_stats[d][k], {'native_valid': np.count_nonzero(valid),
                        'native_unknown': valid.size - np.count_nonzero(valid),
                        'native_candidate': np.count_nonzero(candidates[k]),
                        'eight_date_common_valid': np.count_nonzero(common),
                        'eight_date_common_candidate': np.count_nonzero(common & candidates[k])})
            # Transition uses pairwise common valid domain; eight-date-domain counts above are separate.
            pair_valid = s['2026-07-04'][0] & s['2026-07-16'][0]
            new_c2 = None
            for k in THRESHOLDS:
                codes, counts = transition(s['2026-07-04'][1][k], s['2026-07-16'][1][k], pair_valid)
                increment(change_stats[k], counts)
                writers[k].write(codes, 1, window=win)
                if k == 'C2':
                    new_c2 = codes == 2
            mosaics = {}
            for d, sources in optical.items():
                tiles = ((ds.read(window=win), ds.read_masks(window=win) > 0) for ds in sources)
                m = optical_mosaic(tiles, shape)
                mosaics[d] = m
                increment(opt_stats[d], {key: np.count_nonzero(m[key]) for key in
                    ('valid', 'candidate', 'covered', 'overlap', 'disagreement',
                     'mndwi_gt_minus_0_1', 'mndwi_gt_plus_0_1')})
                increment(opt_stats[d], {'unknown': m['valid'].size - np.count_nonzero(m['valid'])})
                for path, count in zip(optical_paths[d], m['selected_counts']):
                    source_counts[d][path.name] += count
                codes = np.where(m['valid'], m['candidate'].astype(np.uint8), 255).astype(np.uint8)
                opt_writers[d].write(codes, 1, window=win)
            m13, m25 = mosaics['2026-07-13'], mosaics['2026-07-25']
            _, changes = transition(m13['candidate'], m25['candidate'], m13['valid'] & m25['valid'])
            increment(opt_change, changes)
            cv = s['2026-07-16'][0] & m13['valid']
            sc, oc = s['2026-07-16'][1]['C2'], m13['candidate']
            increment(cross, {'common_valid': np.count_nonzero(cv),
                             'both_candidate': np.count_nonzero(cv & sc & oc),
                             'sar_only': np.count_nonzero(cv & sc & ~oc),
                             'optical_only': np.count_nonzero(cv & ~sc & oc),
                             'neither': np.count_nonzero(cv & ~sc & ~oc)})
            for name, ds in static.items():
                values = ds.read(1, window=win)
                good = (ds.read_masks(1, window=win) > 0) & np.isfinite(values)
                if name == 'wc':
                    allowed = np.isin(values, (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100))
                    good &= allowed
                    classes = {'forest': values == 10, 'cropland': values == 40,
                               'built': values == 50, 'historic_water_class': values == 80,
                               'other_class': ~np.isin(values, (10, 40, 50, 80))}
                else:
                    good &= (values >= 0) & (values <= 100)
                    classes = {'occ_zero': values == 0, 'occ_gt0_le50': (values > 0) & (values <= 50),
                               'historic_water_occ_gt50': values > 50}
                stats = {label: np.count_nonzero(new_c2 & good & mask) for label, mask in classes.items()}
                stats['unknown_or_invalid'] = np.count_nonzero(new_c2 & ~good)
                increment(strata.setdefault(name, {}), stats)
        final_provenance = provenance_snapshot(input_paths, grid, audit_manifest)
        if final_provenance != initial_provenance:
            raise ValueError('Inputs, tool, or audit manifest changed during analysis; outputs are incomplete')
        for ds in list(writers.values()) + list(opt_writers.values()):
            ds.update_tags(source_commit_status=final_provenance['source_commit_status'],
                           verified_source_commit=final_provenance['verified_source_commit'] or 'none',
                           audit_manifest_sha256=final_provenance['audit_manifest_sha256'] or 'none',
                           tool_sha256=final_provenance['tool_sha256'])
    for counts in change_stats.values():
        assert counts['net'] == counts['after'] - counts['before']
    assert sum(cross[k] for k in ('both_candidate', 'sar_only', 'optical_only', 'neither')) == cross['common_valid']
    for d in OPT_DATES:
        assert sum(source_counts[d].values()) == opt_stats[d]['valid']
    for name, counts in strata.items():
        assert sum(counts.values()) == change_stats['C2']['new_dark']
    # Clearer wording for optical changes: these are not SAR darkening or an event baseline.
    opt_change['new_candidate'] = opt_change.pop('new_dark')
    report = {
        'title': '未独立验证的水体候选诊断', 'status': 'completed_unvalidated',
        **final_provenance,
        'provenance_rechecked_after_processing': True,
        'dates': 'repository-declared only; acquisition date/year/orbit not independently verified',
        'unvalidated': True, 'noGT': True, 'noeventfloodattribution': True,
        'model_used': None, 'training_performed': False,
        'grid': grid, 'grid_pixels': grid['W'] * grid['H'],
        'area_basis': '100 m2 per projected 10m grid cell; not exact equal-area/geodesic area; not administrative city extent',
        'grid_projected_km2': grid['W'] * grid['H'] * 0.0001,
        'window_rows': ROW_BLOCK, 'thresholds_db': THRESHOLDS,
        'sar_rule': 'VV AND VH <= thresholds; both raw >0 and both GDAL masks valid',
        'sar_per_date': {d: {k: add_area(v) for k, v in thresholds.items()} for d, thresholds in sar_stats.items()},
        'sar_transition_domain': '2026-07-04 AND 2026-07-16 valid; independent of other six dates',
        'sar_transition_codes': {'255': 'unknown', '0': 'dry both', '1': 'persistent candidate', '2': 'new dark candidate', '3': 'retreat candidate'},
        'sar_transition': {k: add_area(v) for k, v in change_stats.items()},
        'optical_rule': 'same-date lexicographic first-valid; SCL in 4,5,6; both indices stored 1..201; all three GDAL masks valid; MNDWI>0 AND NDWI>0',
        'optical_overlap_definition': 'unique pixels with >=2 quality-valid sources; disagreement is any candidate AND any noncandidate among quality-valid sources',
        'optical_covered_definition': 'unique pixels with GDAL-valid three bands, both indices 1..201, SCL>0 before quality exclusion',
        'optical_sensitivity': 'same selected first-valid sources; vary only MNDWI > -0.1 / +0.1, NDWI remains >0',
        'optical_per_date': {d: add_area(v) for d, v in opt_stats.items()},
        'optical_selected_sources_pixels': source_counts,
        'optical_transition_note': 'Jul13 to Jul25 candidate change only; neither date is a Jul6 pre-event baseline',
        'optical_transition': add_area(opt_change),
        'cross_date_comparison_note': 'S1 Jul16 C2 vs S2 Jul13, three-day offset; agreement counts only, not accuracy/F1 or independent verification',
        'cross_date_comparison': add_area(cross),
        'sar_C2_new_dark_historic_strata': {k: add_area(v) for k, v in strata.items()},
        'static_layers_missing': sorted(set(('wc', 'occ')) - set(strata)),
        'static_note': 'historical stratification only; no candidates removed based on WC/JRC; neither is current ground truth',
        'limitations': ['No event-flood attribution', 'No target ground truth or calibrated probability',
                       'Orbit compatibility unverified', 'Missing coverage is unknown, not dry',
                       'No population/administrative/hospital/route conclusions'],
        'sources': {'sar': [f's1_{d}_{p}.tif' for d in DATES for p in ('vv', 'vh')],
                    'optical': {d: [p.name for p in ps] for d, ps in optical_paths.items()}}
    }
    (output_dir / 'diagnostics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='Must not exist')
    parser.add_argument('--audit-manifest', type=Path,
                        help='Require complete pinned-source audit receipt and matching input hashes')
    args = parser.parse_args()
    report = analyze(args.data_dir, args.output_dir, args.audit_manifest)
    print(f"{report['status']}: {args.output_dir} (unvalidated; no ground truth; no event attribution)")


if __name__ == '__main__':
    main()

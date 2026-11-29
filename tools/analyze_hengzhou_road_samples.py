#!/usr/bin/env python3
"""Count candidate-water hits at original road samples, with nine pixel shifts.

No length, closure, direction, reachability or edge-field5 inference is made.
Missing observations remain unknown. Shift ranges are scenario ranges, not CIs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SHIFTS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
CODES = {'sar': {'post_water_candidate': (1, 2), 'new_dark_candidate': (2,)},
         's2': {'water_candidate': (1,)}}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_samples(offsets, rows, cols):
    for name, a in [('offsets', offsets), ('rows', rows), ('cols', cols)]:
        if not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype.kind not in 'iu':
            raise ValueError(name + ' must be a one-dimensional integer array')
        if a.size and (a.min() < -(2**62) or a.max() >= 2**62):
            raise ValueError(name + ' exceeds safe integer range')
    if len(offsets) < 2 or offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError('offsets must begin at zero and be nondecreasing')
    if len(rows) != len(cols) or offsets[-1] != len(rows):
        raise ValueError('offsets and sample array lengths disagree')


def sample_scenario(raster, offsets, rows, cols, candidate_codes, dr=0, dc=0, valid_mask=None):
    """Pure small-array testable kernel; out-of-bounds observations are missing."""
    check_samples(offsets, rows, cols)
    if not isinstance(raster, np.ndarray) or raster.ndim != 2 or raster.dtype.kind not in 'iu':
        raise ValueError('raster must be a two-dimensional integer array')
    if dr not in (-1, 0, 1) or dc not in (-1, 0, 1):
        raise ValueError('only the documented nine shifts are allowed')
    if not candidate_codes or 255 in candidate_codes:
        raise ValueError('candidate codes must not include nodata')
    if valid_mask is not None and (valid_mask.shape != raster.shape or valid_mask.dtype != bool):
        raise ValueError('valid_mask must be a matching boolean raster')
    rr, cc = rows.astype(np.int64) + dr, cols.astype(np.int64) + dc
    inside = (rr >= 0) & (rr < raster.shape[0]) & (cc >= 0) & (cc < raster.shape[1])
    sampled = np.full(len(rows), 255, dtype=np.int64)
    sampled[inside] = raster[rr[inside], cc[inside]]
    observed = inside & (sampled != 255)
    if valid_mask is not None:
        mask = np.zeros(len(rows), dtype=bool)
        mask[inside] = valid_mask[rr[inside], cc[inside]]
        observed &= mask
    hits = observed & np.isin(sampled, candidate_codes)
    # Prefix sums also handle empty road segments without reduceat ambiguities.
    counts = np.diff(offsets.astype(np.int64))
    obs_prefix = np.concatenate(([0], np.cumsum(observed, dtype=np.int64)))
    hit_prefix = np.concatenate(([0], np.cumsum(hits, dtype=np.int64)))
    observed_counts = obs_prefix[offsets[1:]] - obs_prefix[offsets[:-1]]
    hit_counts = hit_prefix[offsets[1:]] - hit_prefix[offsets[:-1]]
    missing = counts - observed_counts
    empty = counts == 0
    none_observed = (~empty) & (observed_counts == 0)
    partial = (observed_counts > 0) & (observed_counts < counts)
    full = (~empty) & (missing == 0)
    any_hit = hit_counts > 0
    stats = {
        'total_edges': len(counts), 'edges_without_samples': int(empty.sum()),
        'edges_no_observations_nonempty': int(none_observed.sum()),
        'edges_partial_coverage': int(partial.sum()), 'edges_complete_coverage': int(full.sum()),
        'edges_with_candidate_hit': int(any_hit.sum()),
        'edges_fully_observed_without_hit': int((full & ~any_hit).sum()),
        'edges_without_hit_with_missing_coverage': int(((~empty) & (missing > 0) & ~any_hit).sum()),
        'sample_records': len(rows), 'observed_sample_records': int(observed.sum()),
        'missing_sample_records': int((~observed).sum()), 'out_of_bounds_sample_records': int((~inside).sum()),
        'candidate_hit_sample_records': int(hits.sum())}
    detail = {'sample_count': counts, 'observed_sample_count': observed_counts,
              'missing_sample_count': missing, 'candidate_sample_count': hit_counts,
              'full_coverage': full, 'any_hit': any_hit}
    return stats, detail


def edge_rows(detail, metric, dr, dc):
    for i, count in enumerate(detail['sample_count']):
        obs = int(detail['observed_sample_count'][i])
        hit = int(detail['candidate_sample_count'][i])
        full = bool(detail['full_coverage'][i])
        # True if a hit was observed; false only if all original samples were observed.
        decision = True if hit else (False if full else None)
        status = ('no_samples' if count == 0 else 'candidate_hit_observed' if hit else
                  'fully_observed_without_hit' if full else 'unknown_without_hit')
        yield {'edge_id': i, 'metric': metric, 'dr': dr, 'dc': dc, 'sample_count': int(count),
               'observed_sample_count': obs, 'missing_sample_count': int(detail['missing_sample_count'][i]),
               'candidate_sample_count': hit if obs else None,
               'observed_candidate_fraction': hit / obs if obs else None,
               'candidate_hit_decision': decision, 'status': status}


def analyze_raster(raster, offsets, rows, cols, kind, valid_mask=None, csv_writer=None):
    if kind not in CODES:
        raise ValueError('unknown raster kind')
    allowed = [0, 1, 2, 3, 255] if kind == 'sar' else [0, 1, 255]
    if not np.isin(raster, allowed).all():
        raise ValueError('unexpected raster class codes for ' + kind)
    metrics = {}
    for metric, codes in CODES[kind].items():
        scenarios = []
        for dr, dc in SHIFTS:
            stats, detail = sample_scenario(raster, offsets, rows, cols, codes, dr, dc, valid_mask)
            scenarios.append({'dr': dr, 'dc': dc, 'counts': stats})
            if csv_writer is not None:
                csv_writer.writerows(edge_rows(detail, metric, dr, dc))
        ranges = {key: {'min': min(s['counts'][key] for s in scenarios),
                        'max': max(s['counts'][key] for s in scenarios)} for key in scenarios[0]['counts']}
        metrics[metric] = {'candidate_codes': list(codes),
                           'baseline_counts': scenarios[4]['counts'], 'scenarios': scenarios,
                           'nine_shift_count_ranges': ranges}
    return metrics


def load_geotiff(path, grid):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    dx = (grid['x1'] - grid['x0']) / grid['W']
    dy = (grid['y1'] - grid['y0']) / grid['H']
    if dx <= 0 or dy <= 0:
        raise ValueError('grid resolution must be positive')
    expected = from_origin(grid['x0'], grid['y1'], dx, dy)
    with rasterio.open(path) as src:
        if src.count != 1 or (src.height, src.width) != (grid['H'], grid['W']):
            raise ValueError('candidate raster must have one band and match grid dimensions')
        if src.crs != CRS.from_user_input(grid['crs']) or not src.crs.is_projected:
            raise ValueError('candidate raster CRS must match the declared projected grid CRS')
        if not np.allclose(tuple(src.transform), tuple(expected), atol=1e-7, rtol=0):
            raise ValueError('candidate raster affine transform differs from grid')
        if src.nodata not in (None, 255):
            raise ValueError('candidate nodata metadata must be absent or 255')
        raster = src.read(1)
        mask = src.read_masks(1) != 0
        metadata = {'crs': str(src.crs), 'transform': list(src.transform),
                    'width': src.width, 'height': src.height, 'nodata': src.nodata,
                    'dtype': str(raster.dtype), 'geometry_check': 'matches declared projected grid; no independent geodetic validation'}
    return raster, mask, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roads', type=Path, required=True)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--sar', type=Path, action='append', default=[])
    parser.add_argument('--s2', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--edge-csv', action='store_true', help='Write per-edge, per-metric, per-shift CSV; missing numbers are blank')
    args = parser.parse_args()
    inputs = [('sar', p) for p in args.sar] + [('s2', p) for p in args.s2]
    if not inputs:
        parser.error('provide at least one --sar or --s2 candidate GeoTIFF')
    roads_hash, grid_hash = sha256(args.roads), sha256(args.grid)
    grid = json.loads(args.grid.read_text())
    with np.load(args.roads, allow_pickle=False) as source:
        offsets, rows, cols = (source[key].copy() for key in ('sample_offsets', 'sample_rows', 'sample_cols'))
        edge_count = len(source['edges_uv'])
    check_samples(offsets, rows, cols)
    if edge_count != len(offsets) - 1:
        raise ValueError('edge count differs from offsets')
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'roads': {'path': str(args.roads), 'sha256': roads_hash},
              'grid': {'path': str(args.grid), 'sha256': grid_hash, 'value': grid},
              'semantics': {
                  'sar_codes': {'255': 'no observation', '0': 'dry class', '1': 'persistent candidate', '2': 'new dark candidate', '3': 'retreat candidate'},
                  's2_codes': {'255': 'no observation', '0': 'other', '1': 'water candidate'},
                  'shift_definition': 'sample raster[row+dr,col+dc], same dr/dc applied to every sample; all nine offsets in {-1,0,1} squared',
                  'range_definition': 'minimum and maximum of counts across exactly the listed nine shifts; not confidence intervals or probabilistic bounds',
                  'coverage_partition': 'no samples, nonempty no observations, partial coverage, complete coverage are disjoint and exhaustive',
                  'no_hit_with_missing': 'nonempty edges only; excludes no-sample edges; cannot be treated as negative',
                  'csv_missing': 'blank candidate count/fraction when zero observations; numeric zero only when observed without hits',
                  'candidate_hit_decision': 'true=observed a hit; false=all original samples observed with no hit; blank=unknown',
                  'sampling': 'original records preserved, including duplicate pixels; counts are neither unique geometry nor lengths'},
              'limitations': ['Candidate raster classes are not verified flooding, road damage, closure or passability.',
                              'No length, direction, field5, connectivity or reachability inference.',
                              'Out-of-bounds and nodata samples are unobserved, never clipped or counted as negatives.',
                              'Only agreement with declared projected grid geometry is checked; no independent CRS or geolocation validation.',
                              'The nine shifts do not encompass every possible registration error.',
                              'Do not multiply sampling record counts by pixel size to estimate flooded road length.'],
              'rasters': []}
    for index, (kind, path) in enumerate(inputs):
        raster_hash = sha256(path)
        raster, mask, metadata = load_geotiff(path, grid)
        entry = {'kind': kind, 'path': str(path), 'sha256': raster_hash, 'geometry': metadata}
        if args.edge_csv:
            csv_path = args.output / f'{index:02d}_{kind}_edges.csv'
            fields = ['edge_id', 'metric', 'dr', 'dc', 'sample_count', 'observed_sample_count',
                      'missing_sample_count', 'candidate_sample_count', 'observed_candidate_fraction',
                      'candidate_hit_decision', 'status']
            with csv_path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                entry['metrics'] = analyze_raster(raster, offsets, rows, cols, kind, mask, writer)
            entry['edge_csv'] = {'path': str(csv_path), 'sha256': sha256(csv_path)}
        else:
            entry['metrics'] = analyze_raster(raster, offsets, rows, cols, kind, mask)
        if sha256(path) != raster_hash:
            raise ValueError('raster changed while being analyzed: ' + str(path))
        report['rasters'].append(entry)
    if sha256(args.roads) != roads_hash or sha256(args.grid) != grid_hash:
        raise ValueError('road or grid input changed while being analyzed')
    destination = args.output / 'road_sample_candidates.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(destination)


if __name__ == '__main__':
    main()

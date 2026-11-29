#!/usr/bin/env python3
"""Known medical-point overlap, never directory completeness or facility failure.

Native WGS84/CGCS2000 coordinates are projected with pyproj. GCJ-02 is NOT
an EPSG CRS: by default it remains unlocated; --allow-gcj-approximation opts
into an explicitly unverified numerical inverse scenario. An override CSV may
supply facility_id,longitude,latitude,coordinate_system,source,verification_status.
Additional --maps JSON is a list of {scenario,path,kind,exposure_scope,sha256?};
kind is transition (new=2) or binary (candidate=1); scope is new_extent or
post_water_candidate. Use --q23-dir for its seven declared new-extent maps.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.windows import Window

HOSPITAL_TYPES = {'综合医院', '中医医院', '精神专科医院', '眼科医院'}
SHIFTS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def medical_group(declared_type):
    if declared_type in HOSPITAL_TYPES:
        return 'explicit_hospital'
    return {'妇幼保健院': 'maternal_child_care', '乡镇卫生院': 'township_health_center',
            '卫生院医疗点': 'health_center_service_point', '诊所': 'clinic'}.get(declared_type, 'unclassified_medical')


def gcj_forward(lon, lat):
    """Common approximate mathematical transform, not an authoritative service."""
    require(72.004 <= lon <= 137.8347 and .8293 <= lat <= 55.8271, 'GCJ coordinate outside supported approximation domain')
    x, y = lon - 105., lat - 35.
    dlat = -100 + 2*x + 3*y + .2*y*y + .1*x*y + .2*math.sqrt(abs(x))
    dlat += (20*math.sin(6*x*math.pi) + 20*math.sin(2*x*math.pi))*2/3
    dlat += (20*math.sin(y*math.pi) + 40*math.sin(y*math.pi/3))*2/3
    dlat += (160*math.sin(y*math.pi/12) + 320*math.sin(y*math.pi/30))*2/3
    dlon = 300 + x + 2*y + .1*x*x + .1*x*y + .1*math.sqrt(abs(x))
    dlon += (20*math.sin(6*x*math.pi) + 20*math.sin(2*x*math.pi))*2/3
    dlon += (20*math.sin(x*math.pi) + 40*math.sin(x*math.pi/3))*2/3
    dlon += (150*math.sin(x*math.pi/12) + 300*math.sin(x*math.pi/30))*2/3
    rad = lat * math.pi / 180
    magic = 1 - .00669342162296594323 * math.sin(rad)**2
    dlat = dlat * 180 / ((6378245. * (1-.00669342162296594323)) / (magic**1.5) * math.pi)
    dlon = dlon * 180 / (6378245. / math.sqrt(magic) * math.cos(rad) * math.pi)
    return lon + dlon, lat + dlat


def gcj_inverse(lon, lat):
    x, y = lon, lat
    for _ in range(20):
        gx, gy = gcj_forward(x, y)
        dx, dy = gx-lon, gy-lat
        x -= dx; y -= dy
        if max(abs(dx), abs(dy)) < 1e-10:
            return x, y
    raise ValueError('GCJ approximation did not converge')


def locate_facilities(rows, grid, allow_gcj=False, overrides=None):
    overrides = overrides or {}
    ids = set(); result = []
    for row in rows:
        uid = row.get('facility_id', '').strip()
        require(uid and uid not in ids, 'missing or duplicate facility_id')
        ids.add(uid)
        point = dict(row)
        point.update(medical_group=medical_group(row.get('type', '')), x=None, y=None,
                     geometry_status='unlocated', location_reason=None, coordinate_verified=False,
                     capacity_beds=None, operation_status='unverified', directory_complete=False,
                     effective_directory_year=None)
        override = overrides.get(uid)
        if override:
            lon_raw, lat_raw = override.get('longitude'), override.get('latitude')
            system, source = override.get('coordinate_system'), override.get('source')
            verified = override.get('verification_status') == 'verified'
            point['coordinate_override'] = override
        else:
            lon_raw, lat_raw = row.get('longitude_source'), row.get('latitude_source')
            system, source = row.get('coordinate_system'), row.get('coordinate_source_url')
            verified = False  # catalog map matches are not independent verification
        if lon_raw in (None, '') or lat_raw in (None, ''):
            point['location_reason'] = 'coordinates_missing'
        elif not source:
            point['location_reason'] = 'coordinate_source_missing'
        else:
            try:
                lon, lat = float(lon_raw), float(lat_raw)
                require(math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90,
                        'invalid_longitude_latitude')
                if system in ('GCJ-02', 'GCJ02'):
                    require(allow_gcj, 'GCJ02_not_WGS84_approximation_not_enabled')
                    lon, lat = gcj_inverse(lon, lat)
                    crs = 'EPSG:4326'; mode = 'approximate_GCJ02_inverse_not_verified'; verified = False
                else:
                    crs = {'WGS84': 'EPSG:4326', 'WGS-84': 'EPSG:4326', 'EPSG:4326': 'EPSG:4326',
                           'CGCS2000': 'EPSG:4490', 'EPSG:4490': 'EPSG:4490'}.get(system)
                    require(crs is not None, 'unsupported_or_missing_coordinate_system')
                    mode = 'declared_geographic_CRS_projected'
                x, y = Transformer.from_crs(crs, grid['crs'], always_xy=True).transform(lon, lat)
                require(math.isfinite(x) and math.isfinite(y), 'nonfinite_projected_coordinates')
                point.update(x=x, y=y, geometry_status=mode, coordinate_verified=verified,
                             transformed_longitude=lon, transformed_latitude=lat)
            except (ValueError, TypeError) as exc:
                point['location_reason'] = str(exc)
        result.append(point)
    require(set(overrides) <= ids, 'coordinate override refers to unknown facility')
    return result


def region_id(x, y, grid):
    if x is None or y is None or not (grid['x0'] <= x < grid['x1'] and grid['y0'] < y <= grid['y1']):
        return None
    row = math.floor((grid['y1'] - y) / 10)
    col = math.floor((x - grid['x0']) / 10)
    return f'R{row // 100:03d}C{col // 100:03d}'


def sample_points(dataset, points, grid, scenario, kind, scope, shift_distance_m=None):
    require(kind in ('transition', 'binary'), 'map kind must be transition or binary')
    require(scope in ('new_extent', 'post_water_candidate'), 'explicit map exposure scope required')
    require(dataset.count == 1 and dataset.dtypes == ('uint8',), 'candidate must be single uint8 class band')
    require(dataset.crs == rasterio.crs.CRS.from_user_input(grid['crs']), 'candidate CRS must match study projection')
    t = dataset.transform
    require(t.a > 0 and t.e < 0 and t.b == t.d == 0, 'candidate must be north-up')
    if shift_distance_m is not None:
        require(math.isfinite(shift_distance_m) and shift_distance_m > 0, 'positive finite displacement required')
    dx = t.a if shift_distance_m is None else shift_distance_m
    dy = t.e if shift_distance_m is None else -shift_distance_m
    require(dataset.nodata in (None, 255), 'candidate nodata must be 255 or absent with explicit 255 codes')
    require(all(Path(p).resolve() == Path(dataset.name).resolve() for p in dataset.files), 'unbound candidate GDAL sidecar')
    allowed = (0, 1, 2, 3, 255) if kind == 'transition' else (0, 1, 255)
    positives = (2,) if kind == 'transition' and scope == 'new_extent' else (1, 2) if kind == 'transition' else (1,)
    records = []
    for point in points:
        for dr, dc in SHIFTS:
            x, y = point['x'], point['y']
            original_unit = region_id(x, y, grid)
            shifted_x = x + dc * dx if x is not None else None
            shifted_y = y + dr * dy if y is not None else None
            unit = region_id(shifted_x, shifted_y, grid)
            row = col = code = hit = None
            if x is None:
                status = 'unlocated'
            elif unit is None:
                status = 'outside_study_grid'
            else:
                row, col = dataset.index(shifted_x, shifted_y)
                if not (0 <= row < dataset.height and 0 <= col < dataset.width):
                    status = 'outside_candidate_raster'
                else:
                    window = Window(col, row, 1, 1)
                    code = int(dataset.read(1, window=window)[0, 0])
                    require(code in allowed, 'unsupported candidate class at medical sample')
                    if code == 255 or dataset.read_masks(1, window=window)[0, 0] == 0:
                        status = 'no_observation'
                    else:
                        hit = code in positives
                        status = 'candidate_hit' if hit else 'observed_no_candidate'
            records.append({'scenario': scenario, 'facility_id': point['facility_id'], 'name': point.get('name'),
                            'declared_type': point.get('type'), 'medical_group': point['medical_group'],
                            'geometry_status': point['geometry_status'], 'coordinate_verified': point['coordinate_verified'],
                            'exposure_scope': scope, 'dr': dr, 'dc': dc, 'shift_x_m': dc * dx, 'shift_y_m': dr * dy,
                            'region_id_baseline': original_unit, 'region_id_shifted': unit,
                            'sample_row': row, 'sample_col': col, 'class_code': code,
                            'candidate_hit': hit, 'observation_status': status,
                            'facility_operation': 'unverified', 'capacity_beds': None})
    return records


def summarize(records, scenario, scope, source_description):
    baseline = [r for r in records if r['dr'] == r['dc'] == 0]
    by_unit = defaultdict(list)
    for row in baseline:
        if row['region_id_baseline']:
            by_unit[(row['region_id_baseline'], row['medical_group'])].append(row)
    units, q4 = [], []
    for (unit, group), members in sorted(by_unit.items()):
        observed = sum(r['candidate_hit'] is not None for r in members)
        positive = sum(r['candidate_hit'] is True for r in members)
        cov = observed / len(members)
        item = {'region_id': unit, 'scenario': scenario, 'medical_group': group,
                'known_located_entities': len(members), 'observed_entities': observed,
                'unobserved_entities': len(members) - observed,
                'known_only_candidate_hit_count': positive if observed else None,
                'known_located_subset_observation_fraction': cov, 'directory_complete': False,
                'exposure_scope': scope, 'source': source_description,
                'interpretation': 'conditional count among listed located points; not complete regional facility burden'}
        units.append(item)
        if group == 'explicit_hospital' and scope == 'new_extent':
            q4.append({'region_id': unit, 'scenario': scenario, 'indicator': 'hospital_exposed_count',
                       'value': positive if observed else None, 'unit': 'count', 'source': source_description,
                       'complete': 'false', 'coverage': cov, 'exposure_scope': 'q23_new_extent',
                       'missing_reason': 'directory incomplete; many entities unlocated; coordinate and temporal truth unverified',
                       'coverage_basis': 'observations / listed located explicit hospitals in this unit only',
                       'known_located_hospital_count': len(members)})
    shift_counts = []
    for dr, dc in SHIFTS:
        selected = [r for r in records if (r['dr'], r['dc']) == (dr, dc)]
        shift_counts.append({'dr': dr, 'dc': dc, 'listed_entities': len(selected),
                             'observed_entities': sum(r['candidate_hit'] is not None for r in selected),
                             'known_candidate_hits': sum(r['candidate_hit'] is True for r in selected),
                             'explicit_hospital_hits': sum(r['candidate_hit'] is True and r['medical_group'] == 'explicit_hospital' for r in selected),
                             'status_counts': dict(Counter(r['observation_status'] for r in selected))})
    sensitivity = []
    for facility in sorted({r['facility_id'] for r in records}):
        subset = [r for r in records if r['facility_id'] == facility]
        observed = sum(r['candidate_hit'] is not None for r in subset)
        hits = sum(r['candidate_hit'] is True for r in subset)
        sensitivity.append({'facility_id': facility, 'scenario': scenario,
                            'observed_shift_count': observed, 'candidate_hit_shift_count': hits,
                            'unknown_shift_count': 9 - observed, 'shift_count': 9,
                            'observed_hit_min': min(int(r['candidate_hit']) for r in subset if r['candidate_hit'] is not None) if observed else None,
                            'observed_hit_max': max(int(r['candidate_hit']) for r in subset if r['candidate_hit'] is not None) if observed else None,
                            'all_nine_observed_no_hit': observed == 9 and hits == 0,
                            'region_ids_under_shifts': sorted({r['region_id_shifted'] for r in subset if r['region_id_shifted']}),
                            'interpretation': 'nine declared projected-coordinate displacement scenarios; see sample shift_x_m/shift_y_m; not a location-error bound or probability'})
    return units, q4, shift_counts, sensitivity


def map_specs(q23_dir=None, extra_maps=None):
    specs = []
    if q23_dir:
        q23_dir = Path(q23_dir)
        report = json.loads((q23_dir / 'report.json').read_text())
        for name, item in report['scenarios'].items():
            if item.get('input_file'):
                path = Path(item['input_file']); digest = item['input_sha256']; kind = 'transition'
            else:
                path = q23_dir / item['output_file']; digest = item['output_sha256']; kind = 'binary'
            specs.append({'scenario': name, 'path': str(path), 'sha256': digest, 'kind': kind, 'exposure_scope': 'new_extent'})
    if extra_maps:
        specs += json.loads(Path(extra_maps).read_text())
    require(specs and len({s['scenario'] for s in specs}) == len(specs), 'nonempty unique map scenarios required')
    for s in specs:
        require(s.get('kind') in ('transition', 'binary') and s.get('exposure_scope') in ('new_extent', 'post_water_candidate'),
                'map kind/scope must be explicit')
    return specs


def analyze(medical_csv, grid_path, output, q23_dir=None, maps_path=None, override_path=None, allow_gcj=False, shift_distance_m=10.):
    output = Path(output); require(not output.exists(), 'output directory must be new')
    grid = json.loads(Path(grid_path).read_text())
    require(grid['crs'] == 'EPSG:32649' and grid['x1'] - grid['x0'] == grid['W'] * 10 and
            grid['y1'] - grid['y0'] == grid['H'] * 10, 'expected fixed EPSG:32649 10m research grid')
    inputs = [Path(medical_csv), Path(grid_path)]
    if q23_dir:
        inputs.append(Path(q23_dir) / 'report.json')
        require(json.loads(inputs[-1].read_text())['grid'] == grid, 'Q23/study grid mismatch')
    if maps_path: inputs.append(Path(maps_path))
    if override_path: inputs.append(Path(override_path))
    bound = {str(p): sha256(p) for p in inputs}
    overrides = {}
    if override_path:
        for row in read_csv(override_path):
            require(row['facility_id'] not in overrides, 'duplicate coordinate override')
            overrides[row['facility_id']] = row
    original = read_csv(medical_csv)
    points = locate_facilities(original, grid, allow_gcj, overrides)
    specs = map_specs(q23_dir, maps_path)
    all_records, all_units, q4_rows, shifts, sensitivity, maps = [], [], [], {}, [], []
    for spec in specs:
        path = Path(spec['path']); digest = sha256(path)
        if spec.get('sha256'): require(spec['sha256'] == digest, 'candidate SHA256 mismatch')
        bound[str(path)] = digest
        with rasterio.open(path) as ds:
            records = sample_points(ds, points, grid, spec['scenario'], spec['kind'], spec['exposure_scope'], shift_distance_m)
            metadata = {'crs': str(ds.crs), 'transform': list(ds.transform), 'shape': [ds.height, ds.width],
                        'native_pixel_m': [ds.transform.a, -ds.transform.e]}
        source = f'medical_csv_sha256={bound[str(Path(medical_csv))]};map_sha256={digest};located_subset;GCJ_approximation={allow_gcj}'
        units, q4, scenarios, sens = summarize(records, spec['scenario'], spec['exposure_scope'], source)
        all_records.extend(records); all_units.extend(units); q4_rows.extend(q4); sensitivity.extend(sens)
        shifts[spec['scenario']] = scenarios
        maps.append({**spec, 'sha256': digest, 'geometry': metadata})
    require(all(sha256(path) == digest for path, digest in bound.items()), 'input changed during medical analysis')
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'facility_inventory.csv', points)
    write_csv(output / 'facility_samples.csv', all_records)
    write_csv(output / 'unit_medical_known_only.csv', all_units,
              fields=list(all_units[0]) if all_units else ['region_id', 'scenario', 'medical_group', 'known_only_candidate_hit_count'])
    write_csv(output / 'q4_hospital_exposures.csv', q4_rows,
              fields=list(q4_rows[0]) if q4_rows else ['region_id', 'scenario', 'indicator', 'value', 'unit', 'source', 'complete', 'coverage', 'exposure_scope'])
    write_csv(output / 'location_sensitivity.csv', sensitivity)
    duplicate_names = Counter(r.get('name', '') for r in original)
    report = {'status': 'known_listed_medical_points_only', 'inputs_sha256': bound,
              'tool_sha256': sha256(Path(__file__)), 'grid': grid, 'maps': maps,
              'inventory': {'listed_entities': len(points), 'declared_type_counts': dict(Counter(p.get('type') for p in points)),
                            'medical_group_counts': dict(Counter(p['medical_group'] for p in points)),
                            'located_entities': sum(p['x'] is not None for p in points),
                            'coordinate_verified_entities': sum(p['coordinate_verified'] for p in points),
                            'unlocated_entities': sum(p['x'] is None for p in points),
                            'geometry_status_counts': dict(Counter(p['geometry_status'] for p in points)),
                            'missing_directory_source_count': sum(not p.get('directory_source_urls') for p in points),
                            'repeated_names_not_automatically_merged': {n: c for n, c in duplicate_names.items() if c > 1},
                            'directory_complete': False, 'effective_year': None, 'capacity_available': False,
                            'access_dates_are_not_effective_years': True},
              'allow_gcj_approximation': allow_gcj, 'shift_distance_m': shift_distance_m, 'shift_counts': shifts,
              'limitations': ['The catalog exists but is not demonstrated complete; absence of a row is not zero facilities.',
                              'Only declared comprehensive/TCM/psychiatric/eye hospitals feed hospital_exposed_count; maternal care and health centers remain separate.',
                              'GCJ-02 approximate inverse is not authoritative coordinate verification; numerical convergence is not positional accuracy.',
                              'Nine offsets use the declared projected-coordinate shift_distance_m (default 10m), independent of native raster resolution; not an error bound, confidence interval or probability.',
                              'Region membership follows each displaced point; fixed research-grid IDs are not official township identities.',
                              'Unlocated entities cannot be assigned to units and remain unobserved in every map.',
                              'Candidate water at a point does not establish facility inundation, damage, closure, operation or capacity.',
                              'All Q4 exposure rows are complete=false and cannot produce full seven-indicator scores.',
                              'Access date is not facility inventory effective year or event-time operational evidence.'],
              'outputs': {p.name: sha256(p) for p in output.glob('*.csv')}}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--medical-csv', type=Path, required=True)
    p.add_argument('--grid', type=Path, required=True)
    p.add_argument('--q23-dir', type=Path)
    p.add_argument('--maps', type=Path)
    p.add_argument('--coordinate-overrides', type=Path)
    p.add_argument('--allow-gcj-approximation', action='store_true')
    p.add_argument('--shift-distance-m', type=float, default=10., help='Projected-coordinate displacement per axis; default 10m, not an error bound')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    report = analyze(a.medical_csv, a.grid, a.output, a.q23_dir, a.maps, a.coordinate_overrides, a.allow_gcj_approximation, a.shift_distance_m)
    print(json.dumps({'status': report['status'], 'inventory': report['inventory'], 'output': str(a.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

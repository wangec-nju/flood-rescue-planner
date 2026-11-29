#!/usr/bin/env python3
"""Q4 application: fixed-anchor seven-indicator scoring and explicit missingness.

Inputs: Q23 regions.csv/region_scenarios.csv/report.json; optional population
CSV+JSON; optional long-form exposure CSV. Exposure columns:
region_id,scenario,indicator,value,unit,source,complete,coverage,exposure_scope
Optional total (same units) and source_sha256. exposure_scope must be
q23_new_extent. Indicators/units are listed in INDICATORS below. These are
preaggregated exposures, not GIS intersections or verified road closures.

Use --write-config-template NEW.json to produce an unfilled configuration.
Anchors must be explicitly predeclared, sourced and fixed across all scenarios.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from flood_assessment_core import intensity, fixed_anchor_scores

INDICATORS = ('new_area_m2', 'new_ratio', 'population_exposed_people', 'building_exposed_m2',
              'hospital_exposed_count', 'shelter_exposed_count', 'road_exposed_m')
UNITS = ('m2', 'ratio', 'people', 'm2', 'count', 'count', 'm')
REFERENCE_WEIGHTS = (.20, .20, .30, .15, .05, .05, .05)
EPS = 1e-9
NEW_METRICS = {'new_dark', 'new_candidate', 'new_candidate_evidence_intersection', 'new_candidate_evidence_union'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def number(value, name, nullable=True):
    if value is None or str(value).strip().lower() in ('', 'na', 'null', 'none'):
        require(nullable, 'missing numeric field: ' + name)
        return None
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError('invalid numeric field: ' + name) from exc
    require(math.isfinite(result), 'nonfinite numeric field: ' + name)
    return result


def coverage(value, name):
    value = number(value, name)
    if value is not None:
        require(-EPS <= value <= 1 + EPS, 'coverage outside [0,1]: ' + name)
        value = min(1., max(0., value))
    return value


def boolean(value, name):
    if value in (True, 'true', 'True', '1', 1):
        return True
    if value in (False, 'false', 'False', '0', 0):
        return False
    raise ValueError('explicit true/false required: ' + name)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def config_template():
    return {'normalization_version': 'REPLACE_WITH_FROZEN_VERSION', 'predeclared': False,
            'anchor_declaration': 'Replace null upper values using external evidence before looking at rankings.',
            'anchors': {name: {'lower': 0., 'upper': 1. if name == 'new_ratio' else None,
                               'unit': unit, 'source': '', 'direction': 'higher_severity'}
                        for name, unit in zip(INDICATORS, UNITS)},
            'minimum_core_coverage': 1., 'minimum_population_coverage': 1., 'minimum_asset_coverage': 1.,
            'tie_tolerance': 1e-10, 'top_k': 10, 'generate_weight_sensitivity': True,
            'weight_scenarios': {},
            'notes': 'Reference weights fixed at .20,.20,.30,.15,.05,.05,.05. No missingness reweighting. Full formal scores require complete support even if a minimum threshold is lowered.'}


def validate_config(config):
    config = dict(config or {})
    for key in ('minimum_core_coverage', 'minimum_population_coverage', 'minimum_asset_coverage'):
        config[key] = coverage(config.get(key, 1.), key)
        require(config[key] is not None, 'coverage threshold must be explicit numeric')
    tolerance = number(config.get('tie_tolerance', 1e-10), 'tie_tolerance', False)
    require(0 <= tolerance <= 1e-3, 'tie tolerance must be in [0,0.001]')
    config['tie_tolerance'] = tolerance
    top_k = config.get('top_k', 10)
    require(type(top_k) is int and top_k > 0, 'top_k must be a positive integer')
    config['top_k'] = top_k
    anchors = config.get('anchors', {})
    require(type(anchors) is dict and set(anchors) <= set(INDICATORS), 'unknown anchor indicator')
    normalized, gaps = {}, []
    if config.get('predeclared') is not True or not config.get('normalization_version'):
        gaps.append('anchors_not_predeclared_with_version')
    for name, unit in zip(INDICATORS, UNITS):
        a = anchors.get(name)
        if not a or a.get('lower') is None or a.get('upper') is None or not a.get('source'):
            gaps.append('anchor_missing_or_unsourced:' + name)
            continue
        require(a.get('unit') == unit and a.get('direction', 'higher_severity') == 'higher_severity',
                'anchor unit/direction mismatch: ' + name)
        lo, hi = number(a['lower'], name + '.lower', False), number(a['upper'], name + '.upper', False)
        require(0 <= lo < hi, 'anchors must be nonnegative finite and strictly ordered: ' + name)
        if name == 'new_ratio':
            require(lo == 0 and hi == 1, 'new_ratio must retain physical anchors 0,1')
        normalized[name] = {'lower': lo, 'upper': hi, 'unit': unit, 'source': a['source']}
    config['validated_anchors'] = normalized
    config['anchor_gaps'] = gaps
    return config


def weight_scenarios(config):
    """Preference scenarios keep all seven columns, including constant columns."""
    weights = np.asarray(REFERENCE_WEIGHTS)
    result = {'reference': weights.copy()}
    if config.get('generate_weight_sensitivity', True):
        groups = [(name, [i]) for i, name in enumerate(INDICATORS)]
        groups += [('H_group', [0, 1]), ('E_group', [2, 3]), ('K_group', [4, 5, 6])]
        for label, indices in groups:
            for factor in (.8, 1.2):
                w = weights.copy(); w[indices] *= factor; w /= w.sum()
                result[f'{label}_x{factor:.1f}'] = w
    custom = config.get('weight_scenarios', {})
    require(type(custom) is dict, 'weight_scenarios must be an object')
    for name, raw in custom.items():
        require(name not in result and set(raw) == set(INDICATORS), 'custom weights require exactly seven named columns')
        w = np.asarray([number(raw[k], 'weight:' + k, False) for k in INDICATORS])
        require((w >= 0).all() and math.isclose(float(w.sum()), 1., rel_tol=0, abs_tol=1e-10), 'custom weights must be nonnegative and sum to one')
        result[name] = w
    # Duplicated preferences must not inflate frequency denominators.
    unique, signatures = {}, set()
    for name, w in result.items():
        signature = tuple(np.round(w, 14))
        require(signature not in signatures, 'duplicate weight scenario: ' + name)
        signatures.add(signature); unique[name] = w
    return unique


def metric(name, value=None, cov=None, complete=False, source=None, reasons=None, total=None, **extra):
    index = INDICATORS.index(name)
    value = number(value, name)
    cov = coverage(cov, name)
    total = number(total, name + '.total')
    require(value is None or value >= 0, 'negative exposure: ' + name)
    require(total is None or total >= 0, 'negative total: ' + name)
    if value is not None and total is not None:
        require(value <= total + 1e-6, 'exposure exceeds same-support total: ' + name)
    if name in ('hospital_exposed_count', 'shelter_exposed_count') and value is not None:
        require(value.is_integer(), 'unique-facility counts must be integers')
    if name == 'new_ratio' and value is not None:
        require(value <= 1 + EPS, 'ratio exceeds one')
    gaps = list(reasons or [])
    if value is None: gaps.append('missing_value')
    if not source: gaps.append('missing_source')
    if cov is None: gaps.append('unknown_coverage')
    elif cov < 1 - EPS: gaps.append('incomplete_observation_coverage')
    if not complete: gaps.append('source_or_domain_not_complete')
    return {'indicator': name, 'unit': UNITS[index], 'known_only_value': value, 'coverage': cov,
            'complete': bool(complete), 'source': source, 'total_same_support': total,
            'missing_reasons': list(dict.fromkeys(gaps)), **extra}


def dense_ranks(scores, tolerance):
    """Dense ranks plus ordinal tie intervals; ties compared with group leader."""
    result = [None] * len(scores)
    order = sorted((i for i, value in enumerate(scores) if value is not None), key=lambda i: -scores[i])
    start, rank = 0, 1
    while start < len(order):
        end = start + 1
        while end < len(order) and abs(scores[order[end]] - scores[order[start]]) <= tolerance:
            end += 1
        for i in order[start:end]:
            result[i] = {'dense_rank': rank, 'rank_min': start + 1, 'rank_max': end}
        rank += 1; start = end
    return result


def score_units(records, raw_config):
    """Pure application scoring for canonical records; never derives data anchors."""
    config = validate_config(raw_config)
    weights_by_name = weight_scenarios(config)
    groups = {}
    seen = set()
    for record in records:
        key = (record['scenario'], record['region_id'])
        require(key not in seen, 'duplicate scenario/unit row')
        seen.add(key); groups.setdefault(record['scenario'], []).append(record)
    base_rows, sensitivity_rows, robustness_rows, indicator_rows, q5_rows = [], [], [], [], []
    for scenario, cohort in sorted(groups.items()):
        cohort = sorted(cohort, key=lambda r: r['region_id'])
        n = len(cohort)
        matrix = np.full((n, 7), np.nan)
        reasons_by_row = []
        normalized = [None] * n
        for i, record in enumerate(cohort):
            reasons = list(config['anchor_gaps']) + list(record.get('missing_reasons', []))
            for j, name in enumerate(INDICATORS):
                m = record['metrics'].get(name, metric(name))
                # Revalidate caller-provided cells rather than trusting complete flags.
                value = number(m.get('known_only_value'), name)
                cov = coverage(m.get('coverage'), name)
                issues = list(m.get('missing_reasons', []))
                if m.get('unit') != UNITS[j]: issues.append('wrong_unit')
                if value is None: issues.append('missing_value')
                elif value < 0: raise ValueError('negative metric: ' + name)
                if not m.get('source'): issues.append('missing_source')
                if m.get('complete') is not True: issues.append('source_or_domain_not_complete')
                if cov is None or cov < 1 - EPS: issues.append('not_full_observation')
                threshold = config['minimum_core_coverage' if j < 2 else 'minimum_population_coverage' if j == 2 else 'minimum_asset_coverage']
                if cov is None or cov + EPS < threshold: issues.append('below_declared_minimum_coverage')
                a = config['validated_anchors'].get(name)
                if value is not None and a and not a['lower'] <= value <= a['upper']:
                    issues.append('out_of_anchor')
                reasons.extend(name + ':' + issue for issue in dict.fromkeys(issues))
                matrix[i, j] = np.nan if value is None else value
                indicator_rows.append({'scenario': scenario, 'region_id': record['region_id'], **m,
                                       'eligible_for_formal_indicator': not issues,
                                       'formal_value': value if not issues else None,
                                       'issues': list(dict.fromkeys(issues))})
            reasons_by_row.append(list(dict.fromkeys(reasons)))
            if reasons:
                matrix[i] = np.nan
            else:
                normalized[i] = [(matrix[i, j] - config['validated_anchors'][name]['lower']) /
                                  (config['validated_anchors'][name]['upper'] - config['validated_anchors'][name]['lower'])
                                  for j, name in enumerate(INDICATORS)]
        eligible = np.isfinite(matrix).all(axis=1)
        eligible_ids = [cohort[i]['region_id'] for i in range(n) if eligible[i]]
        results = {}
        for weight_name, weights in weights_by_name.items():
            if config['anchor_gaps']:
                values = {'topsis': [None] * n, 'weighted_sum': [None] * n}
            else:
                lower = [config['validated_anchors'][name]['lower'] for name in INDICATORS]
                upper = [config['validated_anchors'][name]['upper'] for name in INDICATORS]
                values = fixed_anchor_scores(matrix, weights, lower, upper, np.ones(7, dtype=bool))
                require(values['out_of_anchor_cells'] == 0, 'internal failure: clipping forbidden')
            rt = dense_ranks(values['topsis'], config['tie_tolerance'])
            rw = dense_ranks(values['weighted_sum'], config['tie_tolerance'])
            results[weight_name] = (values, rt, rw)
            for i, record in enumerate(cohort):
                if not eligible[i]:
                    # Ineligible units are fully represented in unit_scores and
                    # stability missing counts; do not replicate NA 21 times.
                    continue
                sensitivity_rows.append({'scenario': scenario, 'region_id': record['region_id'], 'weight_scenario': weight_name,
                                         'topsis': values['topsis'][i], 'weighted_sum': values['weighted_sum'][i],
                                         'dense_rank': rt[i]['dense_rank'] if rt[i] else None,
                                         'rank_min': rt[i]['rank_min'] if rt[i] else None,
                                         'rank_max': rt[i]['rank_max'] if rt[i] else None,
                                         'weighted_sum_dense_rank': rw[i]['dense_rank'] if rw[i] else None,
                                         'eligible_cohort_count': len(eligible_ids), 'total_unit_count': n})
        values, ranks, sum_ranks = results['reference']
        for i, record in enumerate(cohort):
            r = ranks[i]
            base = {k: v for k, v in record.items() if k != 'metrics'}
            base.update(eligible=bool(eligible[i]), status='scored_conditional_on_input_assumptions' if eligible[i] else 'not_scored_missing_or_invalid_inputs',
                        missing_reasons=reasons_by_row[i], topsis=values['topsis'][i], weighted_sum=values['weighted_sum'][i],
                        dense_rank=r['dense_rank'] if r else None, rank_min=r['rank_min'] if r else None,
                        rank_max=r['rank_max'] if r else None,
                        weighted_sum_dense_rank=sum_ranks[i]['dense_rank'] if sum_ranks[i] else None,
                        normalized_values=normalized[i],
                        weighted_contributions=(np.asarray(normalized[i]) * np.asarray(REFERENCE_WEIGHTS)).tolist() if normalized[i] is not None else None,
                        eligible_cohort_count=len(eligible_ids), total_unit_count=n,
                        rank_scope='complete seven-indicator subset within this water scenario; not all units unless all eligible')
            for name in INDICATORS:
                base[name + '_known_only'] = record['metrics'].get(name, {}).get('known_only_value')
            base_rows.append(base)
            valid_ranks = [item[1][i] for item in results.values() if item[1][i] is not None]
            count = len(valid_ranks)
            robustness_rows.append({'scenario': scenario, 'region_id': record['region_id'],
                                    'unique_weight_scenario_count': len(results), 'scored_count': count,
                                    'missing_score_count': len(results) - count,
                                    'best_ordinal_rank': min(x['rank_min'] for x in valid_ranks) if count else None,
                                    'worst_ordinal_rank': max(x['rank_max'] for x in valid_ranks) if count else None,
                                    'top_k': config['top_k'],
                                    'topk_definite_frequency': sum(x['rank_max'] <= config['top_k'] for x in valid_ranks) / len(results) if count == len(results) else None,
                                    'topk_possible_frequency': sum(x['rank_min'] <= config['top_k'] for x in valid_ranks) / len(results) if count == len(results) else None,
                                    'frequency_basis': 'listed distinct preference scenarios, fixed eligible cohort; not probability or CI',
                                    'eligible_cohort_count': len(eligible_ids)})
            q5_rows.append({'scenario': scenario, 'region_id': record['region_id'],
                            'known_new_extent_population_estimate': record['metrics'].get(INDICATORS[2], {}).get('known_only_value'),
                            'population_complete': record['metrics'].get(INDICATORS[2], {}).get('complete', False),
                            'severity_topsis': values['topsis'][i], 'severity_weighted_sum': values['weighted_sum'][i],
                            'route_closure': 'unverified', 'accessibility': 'unverified',
                            'facility_operation': 'unverified', 'new_isolated_people': None, 'medical_delay_minutes': None,
                            'evacuation_demand_people': None, 'supply_demand': None,
                            'interpretation': 'candidate exposure estimate; not victims, evacuees or validated rescue demand; do not multiply population by score'})
    return {'unit_scores': base_rows, 'indicator_table': indicator_rows, 'weight_scores': sensitivity_rows,
            'weight_stability': robustness_rows, 'q5_interface': q5_rows, 'config': config,
            'weights': {k: dict(zip(INDICATORS, map(float, v))) for k, v in weights_by_name.items()}}


def load_q23(directory):
    directory = Path(directory)
    regions, rows = read_csv(directory / 'regions.csv'), read_csv(directory / 'region_scenarios.csv')
    report = json.loads((directory / 'report.json').read_text())
    for filename in ('regions.csv', 'region_scenarios.csv'):
        receipt = report.get('tables', {}).get(filename)
        if receipt is not None:
            require(receipt.get('file') == filename and receipt.get('sha256') == sha256(directory / filename),
                    'Q23 table hash mismatch: ' + filename)
    require(report.get('region_definition', {}).get('cell_pixels', 100) == 100,
            'Q4 population adapter requires declared 100-pixel research cells')
    units = {}
    for row in regions:
        uid = row['region_id']
        require(uid not in units, 'duplicate region_id')
        area = number(row['total_area_km2'], 'total_area_km2', False) * 1e6
        require(area > 0, 'region area must be positive')
        row = dict(row, area_m2=area)
        for name in ('region_row', 'region_col', 'row_off', 'col_off', 'height_px', 'width_px'):
            value = number(row[name], name, False); require(value.is_integer() and value >= 0, 'invalid region index/shape')
            row[name] = int(value)
        require(row['height_px'] > 0 and row['width_px'] > 0 and
                close(row['height_px'] * row['width_px'] * 100, area), 'region edge area disagrees with actual pixels')
        for name in ('x_min', 'y_min', 'x_max', 'y_max'):
            row[name] = number(row[name], name, False)
        require(close((row['x_max'] - row['x_min']) * (row['y_max'] - row['y_min']), area), 'region bbox area mismatch')
        grid = report['grid']
        require(grid['crs'] == 'EPSG:32649', 'Q23 grid must declare EPSG:32649')
        require(row['row_off'] == row['region_row'] * 100 and row['col_off'] == row['region_col'] * 100,
                'Q23 region indexing must be 100-pixel cells')
        require(row['height_px'] == min(100, grid['H'] - row['row_off']) and
                row['width_px'] == min(100, grid['W'] - row['col_off']), 'Q23 edge shape mismatch')
        require(close(row['x_min'], grid['x0'] + row['col_off'] * 10) and
                close(row['y_max'], grid['y1'] - row['row_off'] * 10), 'Q23 region/grid geometry mismatch')
        require(close(row['x_max'] - row['x_min'], row['width_px'] * 10) and
                close(row['y_max'] - row['y_min'], row['height_px'] * 10), 'Q23 bbox extent mismatch')
        units[uid] = row
    require(units, 'no Q23 units')
    require(len({(u['region_row'], u['region_col']) for u in units.values()}) == len(units), 'overlapping Q23 region indices')
    require(close(sum(u['area_m2'] for u in units.values()), report['grid']['W'] * report['grid']['H'] * 100),
            'Q23 regions do not cover declared grid area')
    records, seen = [], set()
    scenarios = report['scenarios']
    for row in rows:
        uid, scenario = row['region_id'], row['scenario']
        require(uid in units and scenario in scenarios, 'unknown Q23 unit/scenario')
        require((uid, scenario) not in seen, 'duplicate Q23 unit/scenario')
        seen.add((uid, scenario))
        area = units[uid]['area_m2']
        require(close(number(row['total_area_km2'], 'scenario total area', False) * 1e6, area), 'scenario area mismatch')
        observed = number(row['observed_area_km2'], 'observed_area', False) * 1e6
        unknown = number(row['unknown_area_km2'], 'unknown_area', False) * 1e6
        new = number(row['new_area_km2'], 'new_area', False) * 1e6
        cov = coverage(row['coverage'], 'Q23 coverage')
        require(0 <= new <= observed + 1e-6 and 0 <= observed <= area + 1e-6 and unknown >= 0 and
                close(observed + unknown, area) and cov is not None and close(cov, observed / area), 'Q23 area/coverage conservation failure')
        for field, expected in [('observed_pixels', observed / 100), ('unknown_pixels', unknown / 100), ('new_pixels', new / 100)]:
            if row.get(field) not in ('', None):
                require(close(number(row[field], field, False), expected), 'Q23 pixel/area mismatch: ' + field)
        lower, upper = new, min(area, new + unknown)
        for field, expected in [('new_lower_km2', lower / 1e6), ('new_upper_km2', upper / 1e6), ('new_fraction_full', new / area)]:
            if row.get(field) not in ('', None): require(close(number(row[field], field, False), expected), 'Q23 bound mismatch: ' + field)
        retreat = number(row.get('retreat_area_km2'), 'retreat_area')
        net = number(row.get('net_area_km2'), 'net_area')
        if retreat is None and row.get('retreat_pixels') not in ('', None): retreat = number(row['retreat_pixels'], 'retreat_pixels', False) / 10000.
        if net is None and row.get('net_pixels') not in ('', None): net = number(row['net_pixels'], 'net_pixels', False) / 10000.
        if retreat is not None:
            require(retreat >= 0 and new + retreat * 1e6 <= observed + 1e-6, 'new/retreat exceed observed domain')
        if retreat is not None and net is not None:
            require(close(new / 1e6 - retreat, net), 'net != new - retreat')
        mode = row.get('scenario_metric', scenarios[scenario].get('scenario_metric'))
        domain_known = mode in NEW_METRICS
        core_complete = cov >= 1 - EPS and domain_known
        reasons = [] if domain_known else ['scenario_is_not_a_declared_new_extent']
        source = 'q23:' + scenario
        metrics = {
            INDICATORS[0]: metric(INDICATORS[0], new if observed else None, cov, core_complete, source,
                                  reasons, total=area, lower_bound=lower, upper_bound=upper, coverage_basis='classification area / complete unit area'),
            INDICATORS[1]: metric(INDICATORS[1], new / area if observed else None, cov, core_complete, source,
                                  reasons, total=1., observed_domain_ratio=new / observed if observed else None,
                                  lower_bound=lower / area, upper_bound=upper / area, coverage_basis='classification area / complete unit area')}
        h1_rule = report.get('H1')
        low_h1, high_h1 = intensity(lower / 1e6, area / 1e6, h1_rule), intensity(upper / 1e6, area / 1e6, h1_rule)
        for field, expected in [('h1_index_lower', low_h1['index']), ('h1_index_upper', high_h1['index']),
                                ('h1_level_lower', low_h1['level']), ('h1_level_upper', high_h1['level'])]:
            if row.get(field) not in ('', None): require(close(number(row[field], field, False), expected), 'H1 input mismatch')
        records.append({'region_id': uid, 'scenario': scenario, 'scenario_metric': mode,
                        'unit_type': 'projected_research_grid_not_official_town',
                        'area_m2': area, 'observed_area_m2': observed, 'unknown_area_m2': unknown,
                        'classification_coverage': cov, 'new_observed_area_m2': new,
                        'retreat_observed_area_m2': retreat * 1e6 if retreat is not None else None,
                        'net_observed_area_m2': net * 1e6 if net is not None else None,
                        'h1_index_lower': low_h1['index'], 'h1_index_upper': high_h1['index'],
                        'h1_level_lower': low_h1['level'], 'h1_level_upper': high_h1['level'],
                        'h1_conditional_level': low_h1['level'] if core_complete else None,
                        'h1_rule': low_h1['rule_id'], 'metrics': metrics})
    # Missing entire records must not silently change the comparison roster.
    require(seen == {(uid, scenario) for uid in units for scenario in scenarios}, 'Q23 scenario/unit roster is incomplete')
    return records, units, report


def attach_population(records, units, q23_report, csv_path=None, json_path=None):
    if csv_path is None and json_path is None:
        return
    require(csv_path is not None and json_path is not None, 'population requires both CSV and provenance JSON')
    report = json.loads(Path(json_path).read_text())
    research = report['research_grid']
    require(research.get('cell_size_fine_pixels') == 100, 'population grid must use 100-pixel cells')
    require(isinstance(research.get('csv_sha256'), str) and len(research['csv_sha256']) == 64,
            'population CSV must be hash-bound by provenance JSON')
    require(sha256(csv_path) == research['csv_sha256'], 'population CSV hash mismatch')
    if report.get('target', {}).get('crs') != 'EPSG:32649':
        raise ValueError('population target CRS mismatch')
    mapped = {}
    by_grid = {(u['region_row'], u['region_col']): uid for uid, u in units.items()}
    for row in read_csv(csv_path):
        gr = number(row['grid_row'], 'grid_row', False); gc = number(row['grid_col'], 'grid_col', False)
        require(gr.is_integer() and gc.is_integer(), 'population grid indices must be integers')
        index = (int(gr), int(gc))
        require(index in by_grid, 'population unit outside Q23 roster')
        uid = by_grid[index]; require(uid not in mapped, 'duplicate population grid unit')
        u = units[uid]
        for field, expected in [('cell_area_m2', u['area_m2']), ('xmin', u['x_min']), ('ymax', u['y_max'])]:
            require(close(number(row[field], field, False), expected), 'population/Q23 geometry mismatch: ' + field)
        cov = coverage(row['population_coverage_fraction'], 'population support coverage')
        support = number(row['known_population_support_area_m2'], 'known support', False)
        require(cov is not None and support >= 0 and close(support / u['area_m2'], cov), 'population support/coverage mismatch')
        mapped[uid] = row
    map_items = report['maps']
    by_hash = {}
    for i, item in enumerate(map_items, 1):
        by_hash.setdefault(item['sha256'], []).append((i, item))
    for record in records:
        uid, scenario = record['region_id'], record['scenario']
        row = mapped.get(uid)
        if row is None:
            record['metrics'][INDICATORS[2]] = metric(INDICATORS[2], reasons=['population_unit_missing'])
            continue
        scenario_meta = q23_report['scenarios'][scenario]
        digest = scenario_meta.get('input_sha256') or scenario_meta.get('output_sha256')
        matches = by_hash.get(digest, [])
        if len(matches) != 1:
            record['metrics'][INDICATORS[2]] = metric(INDICATORS[2], reasons=['population_new_extent_source_not_matched'])
            continue
        i, item = matches[0]; prefix = f'map_{i:02d}_'
        source_cov = coverage(row['population_coverage_fraction'], 'population coverage')
        total = number(row.get('known_source_people'), 'known_source_people')
        unknown_people = number(row.get(prefix + 'known_unknown_classification_people'), 'unknown classification people')
        post = number(row.get(prefix + 'known_candidate_people'), 'post candidate people')
        noncandidate = number(row.get(prefix + 'known_noncandidate_people'), 'noncandidate people')
        new = number(row.get(prefix + 'known_new_candidate_people'), 'new candidate people')
        reasons = []
        semantics_ok = item.get('kind') in ('sar', 'transition') or item.get('exposure_scope') == 'new_extent'
        if not semantics_ok: reasons.append('population_map_not_declared_new_extent')
        if new is None: reasons.append('per_unit_new_candidate_population_not_available')
        if total is not None:
            require(total >= 0 and all(v is not None and 0 <= v <= total + 1e-6 for v in (post, noncandidate, unknown_people)),
                    'population class partition requires three nonnegative known counts')
            require(close(post + noncandidate + unknown_people, total), 'population class partition does not conserve known total')
            require(new is None or 0 <= new <= post + 1e-6, 'new population exceeds post-candidate population')
        else:
            require(all(v is None for v in (new, post, noncandidate, unknown_people)),
                    'population class estimates require a known total')
        population_complete = row.get('population_status') == 'complete' and source_cov is not None and source_cov >= 1 - EPS
        classified_fraction = (1 - unknown_people / total if total and unknown_people is not None else
                               1. if total == 0 and record['classification_coverage'] >= 1 - EPS else None)
        full = population_complete and record['classification_coverage'] >= 1 - EPS and semantics_ok
        if unknown_people is None: reasons.append('unknown_population_classification_coverage')
        elif unknown_people > 1e-6: reasons.append('population_in_unknown_classification_domain')
        record['metrics'][INDICATORS[2]] = metric(INDICATORS[2], new, source_cov, full, 'population:' + item['sha256'], reasons,
                                                total=total, coverage_basis='population-source known support area / unit area',
                                                population_classification_fraction=classified_fraction,
                                                known_unknown_classification_people=unknown_people,
                                                post_water_candidate_people_known_only=post,
                                                source_population_year=report.get('population', {}).get('tags', {}).get('YEAR'),
                                                population_assumption='estimated source-cell counts with declared uniform within-cell spatial allocation')


def attach_exposures(records, paths):
    lookup = {(r['region_id'], r['scenario']): r for r in records}
    seen = set()
    for path in paths:
        for row in read_csv(path):
            key = (row['region_id'], row['scenario'])
            require(key in lookup, 'external exposure references unknown unit/scenario')
            name = row['indicator']
            require(name not in lookup[key]['metrics'], 'ambiguous duplicate exposure source; no implicit override: ' + name)
            require(name in INDICATORS[2:], 'external exposures may supply P/B/Hsp/Sh/Rd only')
            require((*key, name) not in seen, 'duplicate external exposure row')
            seen.add((*key, name))
            require(row.get('unit') == UNITS[INDICATORS.index(name)], 'external exposure unit mismatch')
            require(bool(row.get('source', '').strip()), 'external exposure source required')
            require(row.get('exposure_scope') == 'q23_new_extent', 'external exposure must explicitly refer to Q23 new extent')
            complete = boolean(row.get('complete'), 'external complete')
            cov = coverage(row.get('coverage'), 'external exposure coverage')
            require(cov is not None, 'external exposure coverage must be declared')
            m = metric(name, row.get('value'), cov, complete, row['source'], total=row.get('total'),
                       coverage_basis='declared external exposure support', exposure_scope=row['exposure_scope'],
                       source_sha256=row.get('source_sha256') or None)
            if name == 'building_exposed_m2' and m['known_only_value'] is not None:
                require(m['known_only_value'] <= lookup[key]['area_m2'] + 1e-6, 'building union exceeds unit area')
            lookup[key]['metrics'][name] = m


def write_table(path, rows, empty_fields=None):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or list(empty_fields or [])
    with Path(path).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def run(q23_dir, output, config_path=None, population_csv=None, population_json=None, exposure_paths=()):
    output = Path(output)
    require(not output.exists(), 'output directory must be new')
    inputs = [Path(q23_dir) / name for name in ('regions.csv', 'region_scenarios.csv', 'report.json')]
    inputs += [Path(p) for p in (config_path, population_csv, population_json, *exposure_paths) if p is not None]
    initial = {str(p): sha256(p) for p in inputs}
    raw_config = json.loads(Path(config_path).read_text()) if config_path else {}
    records, units, q23_report = load_q23(q23_dir)
    attach_population(records, units, q23_report, population_csv, population_json)
    attach_exposures(records, exposure_paths)
    for record in records:
        new_area = record['new_observed_area_m2']
        for name in INDICATORS[2:]:
            value = record['metrics'].get(name, {}).get('known_only_value')
            if value is not None:
                require(new_area > 0 or value == 0, 'positive exposure on an empty observed new extent: ' + name)
                if name == 'building_exposed_m2':
                    require(value <= new_area + 1e-6, 'building union exposure exceeds observed new extent area')
    result = score_units(records, raw_config)
    require(all(sha256(p) == digest for p, digest in initial.items()), 'input changed during Q4 calculation')
    output.mkdir(parents=True, exist_ok=False)
    for key in ('unit_scores', 'indicator_table', 'weight_scores', 'weight_stability', 'q5_interface'):
        write_table(output / (key + '.csv'), result[key], empty_fields=[
            'scenario', 'region_id', 'weight_scenario', 'topsis', 'weighted_sum', 'dense_rank',
            'rank_min', 'rank_max', 'weighted_sum_dense_rank', 'eligible_cohort_count', 'total_unit_count'])
    report = {'status': 'q4_computed_with_explicit_missingness', 'unit_count': len(units),
              'unit_scenario_count': len(records), 'formally_scored_count': sum(r['eligible'] for r in result['unit_scores']),
              'unscored_count': sum(not r['eligible'] for r in result['unit_scores']),
              'inputs_sha256': initial, 'tool_sha256': sha256(Path(__file__)),
              'numerical_core_sha256': sha256(Path(__file__).with_name('flood_assessment_core.py')),
              'configuration': result['config'], 'weight_scenarios': result['weights'],
              'formal_indicator_order': list(INDICATORS), 'reference_weights': list(REFERENCE_WEIGHTS),
              'normalization': 'fixed declared anchors; all seven required; out-of-anchor rows rejected before numerical core; no clipping or missingness reweighting',
              'ranking': 'descending severity; tolerance-based dense ties and ordinal intervals; same eligible cohort across weight scenarios',
              'weight_stability': 'per water scenario only; fixed anchors/roster/column set; preference frequencies, not probabilities or confidence intervals; weight_scores contains eligible rows only, unscored units retain explicit missing_score_count in weight_stability and NA in unit_scores',
              'source_support_limits': ['Research grid is not official township boundaries or complete administrative-city coverage.',
                                        'Water candidates/H1 remain conditional research assumptions, not validated flood truth.',
                                        'Population estimates are known-source conditional exposures, not observed victims.',
                                        'Externally supplied exposures are preaggregated declarations; GIS intersection/deduplication is not performed by this tool.',
                                        'Sampling-point road hits are never converted into road length.',
                                        'Route closure, accessibility, facility operation, evacuation and supply demand remain unverified or NA.',
                                        'A/R both retained per requested seven-indicator reference; they are redundant on equal-area units and H1 is not weighted again.',
                                        'Absent anchors yield explicit NA formal scores; unknown sources/coverage never become zero.'],
              'outputs': {p.name: sha256(p) for p in sorted(output.glob('*.csv'))}}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return report


def synthetic_demo(destination):
    """Create and execute complete synthetic inputs; no Hengzhou observations."""
    destination = Path(destination)
    require(not destination.exists(), 'synthetic demo destination must be new')
    destination.mkdir(parents=True)
    q23 = destination / 'q23'; q23.mkdir()
    # Four hand-checkable z=(q,...,q) vectors and one heterogeneous contrast.
    vectors = [[q] * 7 for q in (0., .25, .75, .75)] + [[.5, .5, .9, .1, 0., 0., .8]]
    uppers = [1e6, 1., 100., 1e6, 4., 4., 1000.]
    grid = {'crs': 'EPSG:32649', 'x0': 0., 'x1': len(vectors) * 1000.,
            'y0': 0., 'y1': 1000., 'W': len(vectors) * 100, 'H': 100}
    region_rows, scenario_rows, external_rows = [], [], []
    for i, z in enumerate(vectors):
        uid = f'R000C{i:03d}'
        region_rows.append({'region_id': uid, 'region_row': 0, 'region_col': i, 'row_off': 0, 'col_off': i * 100,
                            'height_px': 100, 'width_px': 100, 'x_min': i * 1000., 'x_max': (i + 1) * 1000.,
                            'y_min': 0., 'y_max': 1000., 'total_pixels': 10000, 'total_area_km2': 1.})
        scenario_rows.append({'region_id': uid, 'scenario': 'synthetic_new_extent', 'scenario_kind': 'synthetic',
                              'scenario_metric': 'new_candidate', 'total_area_km2': 1., 'observed_area_km2': 1.,
                              'unknown_area_km2': 0., 'coverage': 1., 'new_area_km2': z[0],
                              'new_lower_km2': z[0], 'new_upper_km2': z[0], 'new_fraction_full': z[0],
                              'retreat_pixels': 0, 'net_pixels': z[0] * 10000.})
        for j in range(2, 7):
            external_rows.append({'region_id': uid, 'scenario': 'synthetic_new_extent', 'indicator': INDICATORS[j],
                                  'value': z[j] * uppers[j], 'unit': UNITS[j], 'source': 'synthetic_hand_calculated_fixture',
                                  'complete': 'true', 'coverage': 1., 'exposure_scope': 'q23_new_extent', 'total': uppers[j]})
    write_table(q23 / 'regions.csv', region_rows)
    write_table(q23 / 'region_scenarios.csv', scenario_rows)
    (q23 / 'report.json').write_text(json.dumps({'is_synthetic': True, 'grid': grid,
        'scenarios': {'synthetic_new_extent': {'scenario_kind': 'synthetic', 'scenario_metric': 'new_candidate'}}}, indent=2) + '\n')
    write_table(destination / 'exposures.csv', external_rows)
    config = config_template()
    config.update(predeclared=True, normalization_version='synthetic-fixed-anchor-v1', top_k=2)
    for name, upper in zip(INDICATORS, uppers):
        config['anchors'][name].update(upper=upper, source='synthetic test declaration; not a Hengzhou empirical anchor')
    (destination / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    result = run(q23, destination / 'assessment', destination / 'config.json', exposure_paths=[destination / 'exposures.csv'])
    expected = {'is_synthetic': True, 'not_hengzhou_observations': True,
                'first_four_normalized_vectors': vectors[:4], 'first_four_expected_weighted_sum_and_topsis': [0., .25, .75, .75],
                'equal_units': ['R000C002', 'R000C003'], 'fifth_normalized_vector': vectors[4],
                'fifth_reference_weighted_sum': float(np.dot(vectors[4], REFERENCE_WEIGHTS)),
                'formally_scored_count': result['formally_scored_count'],
                'rerun_command': f'.venv/bin/python tools/assess_hengzhou_q4.py --q23-dir {q23} --exposures {destination / "exposures.csv"} --config {destination / "config.json"} --output NEW_OUTPUT_DIRECTORY'}
    (destination / 'expected.json').write_text(json.dumps(expected, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q23-dir', type=Path)
    parser.add_argument('--population-csv', type=Path)
    parser.add_argument('--population-json', type=Path)
    parser.add_argument('--exposures', type=Path, action='append', default=[])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--write-config-template', type=Path)
    parser.add_argument('--synthetic-demo', type=Path, help='New directory: generate complete synthetic inputs/config and execute scoring')
    args = parser.parse_args()
    if args.synthetic_demo:
        report = synthetic_demo(args.synthetic_demo)
        print(json.dumps({'is_synthetic': True, 'scored': report['formally_scored_count'], 'path': str(args.synthetic_demo)}))
        return 0
    if args.write_config_template:
        with args.write_config_template.open('x') as stream:
            stream.write(json.dumps(config_template(), indent=2) + '\n')
        return 0
    if args.q23_dir is None or args.output is None:
        parser.error('--q23-dir and --output are required')
    report = run(args.q23_dir, args.output, args.config, args.population_csv, args.population_json, args.exposures)
    print(json.dumps({'status': report['status'], 'scored': report['formally_scored_count'], 'unscored': report['unscored_count']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

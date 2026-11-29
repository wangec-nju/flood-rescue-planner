#!/usr/bin/env python3
"""Filter the one Overture release partition selected by its STAC spatial index.

Read only Parquet row groups whose bbox statistics may overlap the Q4 region;
stream output to avoid ever loading the 4.9-million-building partition at once.
Overture is an independent candidate layer; do not add its counts to OSM counts.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
from shapely import wkb
from shapely.geometry import mapping, shape
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'raw' / 'overture'
OUT = ROOT / 'processed'
SOURCE = RAW / 'part-00375-2026-11-18.zstd.parquet'
BOUND = OUT / 'hengxian_2015_boundary_REFERENCE.geojson'
REGION = (108.74333217836, 22.43583357959, 109.66916550799, 23.18750024325)
SOURCE_URL = ('https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/release/2026-11-18.0/'
              'theme=buildings/type=building/part-00375-0c84b558-cb72-52b4-b675-f8d6257d25c1-c000.zstd.parquet')


def intersects(b: dict, aoi: tuple) -> bool:
    return b['xmin'] <= aoi[2] and b['xmax'] >= aoi[0] and b['ymin'] <= aoi[3] and b['ymax'] >= aoi[1]


def hash_file(p: Path) -> str:
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def header(name: str, purpose: str) -> str:
    return json.dumps({'type': 'FeatureCollection', 'name': name,
                       'metadata': {'source': SOURCE_URL, 'release': '2026-11-18.0',
                                    'data_collection_time': 'after 2026-07 flood',
                                    'license': 'Check per-feature sources; OSM-derived components may require ODbL attribution',
                                    'spatial_filter': purpose,
                                    'geometry_crs': 'WGS84 lon/lat', 'bbox_lonlat': list(REGION)}},
                      ensure_ascii=False, separators=(',', ':'))[:-1] + ',"features":['


def may_intersect_group(group, indices: dict, aoi: tuple) -> bool:
    b = {}
    for field in ('xmin', 'xmax', 'ymin', 'ymax'):
        stats = group.column(indices[f'bbox.{field}']).statistics
        if not stats or not stats.has_min_max:
            raise RuntimeError('Source partition has no spatial statistics; refusing full scan')
        b[field] = (stats.min, stats.max)
    return b['xmin'][0] <= aoi[2] and b['xmax'][1] >= aoi[0] and b['ymin'][0] <= aoi[3] and b['ymax'][1] >= aoi[1]


def main() -> None:
    assert SOURCE.is_file() and SOURCE.stat().st_size == 480091191
    county = prep(shape(json.loads(BOUND.read_text(encoding='utf-8'))['features'][0]['geometry']))
    box_file = OUT / 'buildings_overture_bbox.geojson'
    county_file = OUT / 'buildings_overture_INTERSECTS_2015county_REFERENCE.geojson'
    report_file = OUT / 'overture_buildings_report.json'
    if any(f.exists() for f in (box_file, county_file, report_file)):
        raise FileExistsError('Refusing to overwrite extracted Overture data')
    parquet = pq.ParquetFile(SOURCE)
    assert parquet.metadata.num_rows == 4912869
    indices = {parquet.metadata.row_group(0).column(i).path_in_schema: i for i in range(parquet.metadata.num_columns)}
    candidate_groups = [i for i in range(parquet.metadata.num_row_groups)
                        if may_intersect_group(parquet.metadata.row_group(i), indices, REGION)]
    assert 0 < len(candidate_groups) < 40
    counters = Counter()
    providers = Counter()
    with box_file.open('w', encoding='utf-8') as bfile, county_file.open('w', encoding='utf-8') as cfile:
        bfile.write(header('Overture_2026-11_buildings_bbox', 'source bbox overlaps 2015 county envelope + approx 0.05 degree'))
        cfile.write(header('Overture_2026-11_buildings_reference', 'source bbox overlaps 2015 envelope and polygon intersects 2015 old county'))
        for group_idx in candidate_groups:
            table = parquet.read_row_group(group_idx,
                    columns=['id', 'geometry', 'bbox', 'sources', 'subtype', 'class', 'height', 'version'])
            bbox_list = table.column('bbox').to_pylist()
            interested = [i for i, b in enumerate(bbox_list) if b and intersects(b, REGION)]
            if not interested:
                continue
            arrays = {key: table.column(key).to_pylist() for key in ('id', 'geometry', 'sources', 'subtype', 'class', 'height', 'version')}
            counters['selected_row_groups'] += 1
            for i in interested:
                geom = wkb.loads(arrays['geometry'][i])
                if geom.is_empty:
                    counters['empty_geometries'] += 1
                    continue
                sources = arrays['sources'][i]
                for s in sources or []:
                    providers[str(s.get('dataset') or 'unknown')] += 1
                properties = {'id': arrays['id'][i], 'subtype': arrays['subtype'][i],
                              'class': arrays['class'][i], 'height': arrays['height'][i],
                              'version': arrays['version'][i], 'sources': sources,
                              'source_release': '2026-11-18.0'}
                feature = json.dumps({'type': 'Feature', 'geometry': mapping(geom), 'properties': properties},
                                     ensure_ascii=False, separators=(',', ':'))
                if counters['bbox_features']:
                    bfile.write(',')
                bfile.write(feature)
                counters['bbox_features'] += 1
                if county.intersects(geom):
                    if counters['county_features']:
                        cfile.write(',')
                    cfile.write(feature)
                    counters['county_features'] += 1
            print('row_group', group_idx, 'bbox_features_so_far', counters['bbox_features'],
                  'county_features_so_far', counters['county_features'], flush=True)
        bfile.write(']}\n')
        cfile.write(']}\n')
    if not counters['bbox_features']:
        raise ValueError('No Overture buildings within Hengzhou bbox')
    report = {'source_url': SOURCE_URL, 'release': '2026-11-18.0', 'source_size': SOURCE.stat().st_size,
              'source_sha256': hash_file(SOURCE), 'partition_total_buildings': parquet.metadata.num_rows,
              'candidate_row_groups_by_bbox_stats': candidate_groups,
              'counts': dict(counters), 'feature_source_datasets': dict(providers),
              'bbox_output_sha256': hash_file(box_file), 'county_output_sha256': hash_file(county_file),
              'warnings': ['Post-event map release; not flood-day building inventory.',
                           'The historical 2015 county boundary is not proven current.',
                           'Source footprints may mix contributors/licenses; preserve sources and attribution.',
                           'Do not sum Overture and OSM counts, as they may duplicate the same buildings.',
                           'Incomplete coverage is possible even when polygons are present.']}
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('COMPLETE', dict(counters), 'source_datasets', dict(providers), flush=True)


if __name__ == '__main__':
    main()

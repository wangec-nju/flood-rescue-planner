#!/usr/bin/env python3
"""Read-only integrity/coverage checks for the Q4 data folder."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import tifffile

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'processed'


def digest(file: Path) -> str:
    h = hashlib.sha256()
    with file.open('rb') as src:
        for chunk in iter(lambda: src.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def count_geojson(file: str) -> int:
    collection = json.loads((P / file).read_text(encoding='utf-8'))
    assert collection['type'] == 'FeatureCollection'
    for feat in collection['features']:
        assert feat['type'] == 'Feature' and feat['geometry']['type']
    return len(collection['features'])


def count_csv(file: str) -> int:
    with (P / file).open(encoding='utf-8-sig', newline='') as src:
        return sum(1 for _ in csv.DictReader(src))


def main() -> None:
    for script in (ROOT / 'scripts').glob('*.py'):
        ast.parse(script.read_text(encoding='utf-8'), filename=str(script))
    for path in (ROOT / 'raw' / 'official').glob('*.json'):
        json.loads(path.read_text(encoding='utf-8'))
    zipfile = ROOT / 'raw' / 'geofabrik' / 'guangxi-latest-free.gpkg.zip'
    with ZipFile(zipfile) as z:
        assert z.testzip() is None
        assert z.getinfo('guangxi.gpkg').file_size == (ROOT / 'raw' / 'geofabrik' / 'guangxi.gpkg').stat().st_size
    source = ROOT / 'raw' / 'worldpop' / 'chn_pop_2026_CN_100m_R2025A_v1.tif'
    assert source.stat().st_size == 920795037
    assert digest(source) == 'ca74e52f5862ddcc90ba0e2b5a31159c2d407af68664b2bc29d55e72b8b5248f'
    info = json.loads((P / 'population_crop_info.json').read_text())
    target = P / 'hengzhou_worldpop_2026_bbox5km.tif'
    assert digest(target) == info['crop_sha256']
    with tifffile.TiffFile(target) as tf:
        page = tf.pages[0]
        assert page.shape == tuple(info['crop_shape'])
        assert float(page.tags[42113].value) == -99999
        assert 4326 in page.tags[34735].value
    assert count_geojson('hengxian_2015_boundary_REFERENCE.geojson') == 1
    assert count_geojson('roads_osm_bbox.geojson') == 6612
    assert count_geojson('roads_osm_INTERSECTS_2015county_REFERENCE.geojson') == 2249
    assert count_geojson('buildings_osm_bbox.geojson') == 1059
    assert count_geojson('buildings_osm_INTERSECTS_2015county_REFERENCE.geojson') == 315
    overture = json.loads((P / 'overture_buildings_report.json').read_text())
    assert overture['counts']['bbox_features'] == 657162
    assert overture['counts']['county_features'] == 260731
    o_source = ROOT / 'raw' / 'overture' / 'part-00375-2026-11-18.zstd.parquet'
    assert o_source.stat().st_size == 480091191 and digest(o_source) == overture['source_sha256']
    assert digest(P / 'buildings_overture_bbox.geojson') == overture['bbox_output_sha256']
    assert digest(P / 'buildings_overture_INTERSECTS_2015county_REFERENCE.geojson') == overture['county_output_sha256']
    assert count_geojson('medical_facilities_government_map_WGS84_APPROX.geojson') == 21
    assert count_csv('medical_facilities_nanning_2025_subset.csv') == 18
    assert count_csv('shelter_sites_reported_with_2_school_MAP_CANDIDATES.csv') == 5
    assert count_geojson('shelter_school_markers_2_APPROX.geojson') == 2
    sanity = json.loads((P / 'population_sanity_check_2015county.json').read_text())
    assert 870000 < sanity['population_estimate_2026_in_2015_reference_border'] < 930000
    manifest = ROOT / 'SHA256SUMS.txt'
    if manifest.exists():
        rows = manifest.read_text(encoding='utf-8').splitlines()
        expected = {f'{digest(p)}  {p.relative_to(ROOT).as_posix()}' for p in ROOT.rglob('*') if p.is_file() and p != manifest and '__pycache__' not in p.parts}
        assert set(rows) == expected, f'SHA256SUMS mismatch: {len(rows)} vs {len(expected)}'
    print('PASS data integrity, georeferences, expected feature counts, scripts, and manifest (if present)')


if __name__ == '__main__':
    main()

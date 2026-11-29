#!/usr/bin/env python3
"""Create optional historical-geometry filters, NOT present-day Hengzhou layers."""
from pathlib import Path
import json
from shapely.geometry import shape
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'processed'
boundary = shape(json.loads((OUT / 'hengxian_2015_boundary_REFERENCE.geojson').read_text())['features'][0]['geometry'])
inside = prep(boundary)
for name in ('roads_osm_bbox.geojson', 'buildings_osm_bbox.geojson',
             'pois_points_osm_bbox.geojson', 'pois_polygons_osm_bbox.geojson'):
    src = OUT / name
    dst = OUT / name.replace('_bbox.geojson', '_INTERSECTS_2015county_REFERENCE.geojson')
    if dst.exists():
        raise FileExistsError(dst)
    collection = json.loads(src.read_text(encoding='utf-8'))
    selected = [f for f in collection['features'] if inside.intersects(shape(f['geometry']))]
    collection['name'] = collection.get('name', name) + '_INTERSECTS_2015county_REFERENCE'
    collection['features'] = selected
    collection['metadata']['filter'] = (
        'Feature geometry intersects 2015 Hengxian polygon; not clipped; '
        'not proven to equal 2026 Hengzhou boundary. Never treat this as a current official border.'
    )
    dst.write_text(json.dumps(collection, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print(name, len(selected), 'intersect historical polygon')

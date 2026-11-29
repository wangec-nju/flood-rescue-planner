#!/usr/bin/env python3
"""Match reported July flood shelters to school map markers; no shelter footprint."""
import csv
import json
from pathlib import Path
from lxml import html
from geocode_official_health import govt_bd09_to_wgs84

ROOT = Path(__file__).resolve().parents[1]
raw = ROOT / 'raw' / 'official' / 'hengzhou_school_middle.html'
output = ROOT / 'processed'
source = 'https://www.gxhx.gov.cn/zwdt/jyzy/cz/'
place = {}
for li in html.fromstring(raw.read_bytes()).xpath('//li[@data-coordinate][.//h4]'):
    name = ' '.join(li.xpath('.//h4')[0].text_content().split())
    bd09 = list(map(float, li.get('data-coordinate').split(',')))
    place[name] = {'raw_bd09_lonlat': bd09, 'converted_wgs84_lonlat': govt_bd09_to_wgs84(*bd09)}
rows = []
with (output / 'shelter_sites_documented_NO_COORDS.csv').open(encoding='utf-8-sig', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        row['school_map_source'] = ''
        row['raw_school_bd09_lonlat'] = ''
        row['location_quality'] = 'not_geocoded'
        if row['name'] in place:
            point = place[row['name']]
            row['longitude'], row['latitude'] = point['converted_wgs84_lonlat']
            row['school_map_source'] = source
            row['raw_school_bd09_lonlat'] = ','.join(map(str, point['raw_bd09_lonlat']))
            row['location_quality'] = 'school_government_map_marker_APPROX_not_shelter_room'
            row['position_verified'] = 'school_marker_from_city_portal_not_a_surveyed_shelter_point'
        rows.append(row)
assert len(rows) == 5 and sum(bool(r['longitude']) for r in rows) == 2
path = output / 'shelter_sites_reported_with_2_school_MAP_CANDIDATES.csv'
geo = output / 'shelter_school_markers_2_APPROX.geojson'
assert not path.exists() and not geo.exists()
with path.open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
features = [{'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [r['longitude'], r['latitude']]},
             'properties': {k: v for k, v in r.items() if k not in ('longitude', 'latitude')}}
            for r in rows if r['longitude']]
geo.write_text(json.dumps({'type': 'FeatureCollection',
                           'name': 'TWO_reported_shelters_approx_schools_NOT_complete_registry',
                           'features': features}, ensure_ascii=False, separators=(',', ':')) + '\n')
print('documented shelters',len(rows),'approx school map markers',len(features),'unlocated',len(rows)-len(features))

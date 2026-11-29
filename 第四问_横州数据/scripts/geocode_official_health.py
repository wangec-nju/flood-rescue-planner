#!/usr/bin/env python3
"""Extract government-map BD09 markers and reproduce its displayed WGS84 points.

Reference: each local HTML file stores data-coordinate and a client-side
CoordinateConverter.BD09II2WGS84. These are map markers, not surveyed sites.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from lxml import html

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "official"
OUT = ROOT / "processed"
PAGES = {
    "township": "https://www.gxhx.gov.cn/zwdt/ylws_59671/xzwsfwjg/",
    "secondary": "https://www.gxhx.gov.cn/zwdt/ylws_59671/ejyljg/",
    "tertiary": "https://www.gxhx.gov.cn/zwdt/ylws_59671/sjyljg/",
}
PI = math.pi
X_PI = PI * 3000.0 / 180.0
A = 6378245.0
EE = 0.00669342162296594323


def offset(lat: float, lon: float) -> tuple[float, float]:
    if lon < 72.004 or lon > 137.8347 or lat < 0.8293 or lat > 55.8271:
        return 0., 0.
    x, y = lon - 105., lat - 35.
    dlat = -100. + 2. * x + 3. * y + .2 * y * y + .1 * x * y + .2 * math.sqrt(abs(x))
    dlat += (20 * math.sin(6 * x * PI) + 20 * math.sin(2 * x * PI)) * 2 / 3
    dlat += (160 * math.sin(y * PI / 12) + 320 * math.sin(y * PI / 30)) * 2 / 3
    dlon = 300. + x + 2. * y + .1 * x * x + .1 * x * y + .1 * math.sqrt(abs(x))
    dlon += (20 * math.sin(6 * x * PI) + 20 * math.sin(2 * x * PI)) * 2 / 3
    dlon += (150 * math.sin(x * PI / 12) + 300 * math.sin(x * PI / 30)) * 2 / 3
    radlat = lat / 180 * PI
    sqrtmagic = math.sqrt(1 - EE * math.sin(radlat) ** 2)
    return (dlat * 180 / ((A * (1 - EE)) / sqrtmagic**3 * PI),
            dlon * 180 / (A / sqrtmagic * math.cos(radlat) * PI))


def govt_bd09_to_wgs84(lon: float, lat: float) -> tuple[float, float]:
    # Mirror source HTML: +0.0002/+0.0001 preprocessing and magnetic tweaks
    # are non-standard; they are preserved for reproducibility, not validation.
    lon, lat = lon + .0002, lat + .0001
    x, y = lon - .0065, lat - .006
    z = math.hypot(x, y) - .00002 * math.sin(y * X_PI)
    theta = math.atan2(y, x) - .000003 * math.cos(x * X_PI)
    gcjlon, gcjlat = z * math.cos(theta), z * math.sin(theta)
    dlat, dlon = offset(gcjlat, gcjlon)
    wlon, wlat = round(gcjlon - dlon, 7), round(gcjlat - dlat, 7)
    decl = -5.89 * PI / 180
    return wlon - .000003 * math.sin(decl), wlat + .000002 * math.cos(decl)


def main() -> None:
    records = []
    features = []
    for tier, url in PAGES.items():
        root = html.fromstring((RAW / f"hengzhou_health_{tier}.html").read_bytes())
        for li in root.xpath('//li[@data-coordinate][.//h4]'):
            name = " ".join(li.xpath('.//h4')[0].text_content().split())
            rawlon, rawlat = map(float, li.get("data-coordinate").split(","))
            lon, lat = govt_bd09_to_wgs84(rawlon, rawlat)
            text = [" ".join(p.text_content().split()) for p in li.xpath('.//div[@class="place-desc"]//p')]
            address = next((s.split("：", 1)[1].strip() for s in text if s.startswith("地址：")), "")
            assert 108.7 < lon < 109.7 and 22.4 < lat < 23.3, (name, lon, lat)
            attrs = {
                "name": name, "tier_from_portal_section": tier, "address": address,
                "raw_bd09_lon": rawlon, "raw_bd09_lat": rawlat,
                "longitude": lon, "latitude": lat,
                "location_quality": "government_map_marker_converted_approximate_NOT_surveyed",
                "conversion_method": "reproduce_city_portal_BD09II2WGS84_script_including_custom_adjustments",
                "source_url": url,
                "service_on_flood_day": "unverified",
            }
            records.append(attrs)
            features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                             "properties": {k: v for k, v in attrs.items() if k not in ("longitude", "latitude")}})
    assert len(records) == 21
    csvfile = OUT / "medical_facilities_government_map_WGS84_APPROX.csv"
    geofile = OUT / "medical_facilities_government_map_WGS84_APPROX.geojson"
    assert not csvfile.exists() and not geofile.exists()
    with csvfile.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    geofile.write_text(json.dumps({"type": "FeatureCollection",
                                   "name": "Hengzhou_official_government_map_approximate_medical_markers",
                                   "features": features}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print("medical facilities with municipality BD09-derived approximate WGS84 markers", len(records))


if __name__ == "__main__":
    main()

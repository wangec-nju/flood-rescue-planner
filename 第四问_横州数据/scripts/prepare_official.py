#!/usr/bin/env python3
"""Convert authoritative source snapshots into clearly qualified Q4 GIS inputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

from lxml import html

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "official"
OUT = ROOT / "processed"
URL = {
    "township": "https://www.gxhx.gov.cn/zwdt/ylws_59671/xzwsfwjg/",
    "secondary": "https://www.gxhx.gov.cn/zwdt/ylws_59671/ejyljg/",
    "tertiary": "https://www.gxhx.gov.cn/zwdt/ylws_59671/sjyljg/",
    "nanning": "https://wjw.nanning.gov.cn/tzgg/t6544778.html",
}
SHELTERS = [
    {
        "name": "横州市校椅镇第二初级中学",
        "locality": "校椅镇东圩村",
        "type": "reported_flood_evacuation_shelter",
        "evidence_date": "2026-07-06/07",
        "source_url": "https://www.news.cn/20260707/c0143eca56934184811e31d613a51c34/c.html",
        "evidence": "校椅镇第二初级中学坐落于东圩村，是防汛避险安置点之一。",
    },
    {
        "name": "横州市校椅镇第一初级中学",
        "locality": "校椅镇",
        "type": "reported_flood_evacuation_shelter",
        "evidence_date": "2026-07-08",
        "source_url": "https://www.nanning.gov.cn/ywzx/tpxw/t6677270.html",
        "evidence": "横州市校椅镇第一初级中学安置点，志愿者和工作人员正有序搬运生活物资。",
    },
    {
        "name": "横州茉莉极萃园",
        "locality": "校椅镇",
        "type": "reported_temporary_shelter_and_logistics_site",
        "evidence_date": "2026-07-07",
        "source_url": "https://www.news.cn/20260707/c0143eca56934184811e31d613a51c34/c.html",
        "evidence": "两座厂房收纳物资、一座厂房用作转移群众临时安置点。",
    },
    {
        "name": "陶圩镇镇海村避险安置点",
        "locality": "陶圩镇镇海村",
        "type": "reported_flood_evacuation_shelter_unspecified_site",
        "evidence_date": "2026-07-07",
        "source_url": "https://www.gxhx.gov.cn/yw/hzsyw/2026nhzsyw/t6677126.html",
        "evidence": "陶圩卫生院医护人员到镇海村避险安置点为群众检查身体。",
    },
    {
        "name": "马岭镇振兴村临时安置点",
        "locality": "马岭镇振兴村",
        "type": "reported_temporary_shelter_unspecified_site",
        "evidence_date": "2026-07-07",
        "source_url": "https://www.news.cn/20260707/c0143eca56934184811e31d613a51c34/c.html",
        "evidence": "当地在紧邻云表镇的马岭镇振兴村搭建临时安置点。",
    },
]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def source_text(name: str) -> html.HtmlElement:
    return html.fromstring((RAW / name).read_bytes())


def hospitals() -> None:
    entries = []
    for tier in ("township", "secondary", "tertiary"):
        root = source_text(f"hengzhou_health_{tier}.html")
        for li in root.xpath("//li[.//h4]"):
            headings = li.xpath(".//h4")
            if len(headings) != 1:
                continue
            name = " ".join(headings[0].text_content().split())
            if not ("医院" in name or "卫生院" in name or "保健院" in name):
                continue
            text = " ".join(li.text_content().split())
            match = re.search(r"地址\s*[:：]\s*(.*)$", text)
            if not match:
                raise ValueError(f"Missing address for {name}: {text}")
            entries.append({
                "name": name,
                "category": tier,
                "address": match.group(1).strip(),
                "longitude": "",
                "latitude": "",
                "location_verified": "no_address_only",
                "source_url": URL[tier],
                "source_version": "portal undated; retrieved on 2026-11-27",
                "note": "Official address, not geocoded; service status on event day unknown",
            })
    if len(entries) < 19:
        raise ValueError(f"Unexpectedly few medical facilities ({len(entries)})")
    write_csv(OUT / "medical_facilities_official_address_only.csv", entries, list(entries[0]))
    print("official portal medical entries", len(entries))
    nanning = []
    for tr in source_text("nanning_health_2025_obstetric.html").xpath("//tr"):
        cells = [" ".join(td.text_content().split()) for td in tr.xpath("./td")]
        if len(cells) < 5 or cells[2] != "横州市":
            continue
        nanning.append({
            "name": cells[3], "address": cells[4], "category": "2025_obstetric_or_emergency_center_list",
            "source_url": URL["nanning"], "source_publication_date": "2026-01-26",
            "note": "Subset list, not a complete registry of all Hengzhou health facilities",
        })
    if not (15 <= len(nanning) <= 25):
        raise ValueError(f"Unexpected 2025 medical table size ({len(nanning)})")
    write_csv(OUT / "medical_facilities_nanning_2025_subset.csv", nanning, list(nanning[0]))
    print("Nanning 2025 Hengzhou subset", len(nanning))


def boundary() -> None:
    raw = json.loads((RAW / "hengxian_boundary_2015_esri.json").read_text(encoding="utf-8"))
    assert len(raw["features"]) == 1, "Expected a single polygon"
    feature = raw["features"][0]
    attrs = feature["attributes"]
    assert attrs["NAME"] == "横县" and attrs["PAC"] == "450127000000"
    assert attrs["ELEMSTIME"] == "20150630"
    rings = feature["geometry"]["rings"]
    assert len(rings) == 1 and len(rings[0]) > 1000
    # GeoJSON convention is lon/lat WGS84. CGCS2000 EPSG:4490 source degrees
    # are copied without a datum transform; deviation is far below 100 m.
    record = {
        "type": "FeatureCollection",
        "name": "2015_Hengxian_REFERENCE_NOT_PRESENT_Hengzhou",
        "features": [{
            "type": "Feature",
            "properties": {
                "source_name": attrs["NAME"],
                "source_pac": attrs["PAC"],
                "source_date": attrs["ELEMSTIME"],
                "use_status": "2015_historical_reference_boundary_only",
                "source_crs": "EPSG:4490 CGCS2000",
                "coordinate_handling": "degrees copied into GeoJSON WGS84 lonlat; no datum transformation",
                "source_url": (
                    "https://guangxi.tianditu.gov.cn/arcgis/rest/services/"
                    "gxcitycountybl/MapServer/3/query?where=PAC%3D%27450127000000%27"
                ),
            },
            "geometry": {"type": "Polygon", "coordinates": rings},
        }],
    }
    path = OUT / "hengxian_2015_boundary_REFERENCE.geojson"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print("boundary vertices", len(rings[0]))


def shelters() -> None:
    for row in SHELTERS:
        row.update({
            "longitude": "", "latitude": "", "position_verified": "no_source_has_precise_geocoordinates",
            "completeness": "reported_sites_only_NOT_an_official_complete_registry",
            "current_status": "unknown_do_not_assume_operational",
        })
    write_csv(OUT / "shelter_sites_documented_NO_COORDS.csv", SHELTERS, list(SHELTERS[0]))
    print("reported shelter sites", len(SHELTERS))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hospitals()
    boundary()
    shelters()


if __name__ == "__main__":
    main()

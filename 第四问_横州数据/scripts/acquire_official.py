#!/usr/bin/env python3
"""Download a small, immutable evidence snapshot for Hengzhou Q4 (no large imagery)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "official"
URLS = {
    "hengzhou_2025_statistics.html": "https://www.gxhx.gov.cn/sj/tjgb/t6647673.html",
    "hengzhou_health_township.html": "https://www.gxhx.gov.cn/zwdt/ylws_59671/xzwsfwjg/",
    "hengzhou_health_secondary.html": "https://www.gxhx.gov.cn/zwdt/ylws_59671/ejyljg/",
    "hengzhou_health_tertiary.html": "https://www.gxhx.gov.cn/zwdt/ylws_59671/sjyljg/",
    "nanning_health_2025_obstetric.html": "https://wjw.nanning.gov.cn/tzgg/t6544778.html",
    "mca_guangxi_divisions.json": "https://dmfw.mca.gov.cn/9095/xzqh/getList?code=45",
    "mca_hengzhou_2021.html": "http://xzqh.mca.gov.cn/ssdescription?dcps=45&dcpid=2021",
    "hengzhou_shelters_government.html": "https://www.gxhx.gov.cn/yw/hzsyw/2026nhzsyw/t6677126.html",
    "hengzhou_shelters_xinhua.html": "https://www.news.cn/20260707/c0143eca56934184811e31d613a51c34/c.html",
    "hengzhou_shelters_nanning.html": "https://www.nanning.gov.cn/ywzx/tpxw/t6677270.html",
    "worldpop_2026_landing.html": "https://hub.worldpop.org/geodata/summary?id=72928",
    "geofabrik_guangxi_landing.html": "https://download.geofabrik.de/asia/china/guangxi.html",
}
query = {
    "where": "PAC='450127000000'",
    "outFields": "NAME,PAC,ELEMSTIME",
    "returnGeometry": "true",
    "geometryPrecision": "7",
    "f": "json",
}
URLS["hengxian_boundary_2015_esri.json"] = (
    "https://guangxi.tianditu.gov.cn/arcgis/rest/services/gxcitycountybl/MapServer/3/query?"
    + urllib.parse.urlencode(query)
)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in URLS.items():
        path = RAW / name
        request = urllib.request.Request(url, headers={"User-Agent": "APMCM2026A-academic-research/1.0"})
        with urllib.request.urlopen(request, timeout=40) as response:
            data = response.read(8_000_001)
            if len(data) > 8_000_000:
                raise ValueError(f"Unexpectedly large response for {name}")
            if response.status != 200 or len(data) < 100:
                raise ValueError(f"HTTP {response.status} or short response for {name}")
            record = {
                "name": name,
                "source_url": url,
                "final_url": response.url,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "http_status": response.status,
                "last_modified": response.headers.get("Last-Modified"),
                "content_type": response.headers.get("Content-Type"),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Existing source snapshot differs: {path}")
        if not path.exists():
            path.write_bytes(data)
        if name.endswith(".json"):
            json.loads(data.decode("utf-8"))
        records.append(record)
        print(name, len(data))
    manifest = RAW / "acquisition.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("saved", len(records), "source snapshots")


if __name__ == "__main__":
    main()

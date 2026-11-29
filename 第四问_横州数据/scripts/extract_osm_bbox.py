#!/usr/bin/env python3
"""Filter Geofabrik's Guangxi GeoPackage to the provisional Hengzhou bbox.

The source GeoPackage contains no RTree index. Scan its selected layers, reject
out-of-bounds features by the GeoPackage envelope, then decode retained WKB.
Roads/buildings are NOT clipped to the (unverified) 2015 administrative border.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import struct

from shapely import wkb
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "geofabrik"
GPKG = RAW / "guangxi.gpkg"
ZIP = RAW / "guangxi-latest-free.gpkg.zip"
OUT = ROOT / "processed"
BBOX = (108.74366, 22.43650, 109.66900, 23.18675)  # 2015 envelope + ~0.05 degree
LAYERS = {
    "gis_osm_roads_free": "roads_osm_bbox.geojson",
    "gis_osm_buildings_a_free": "buildings_osm_bbox.geojson",
    "gis_osm_pois_free": "pois_points_osm_bbox.geojson",
    "gis_osm_pois_a_free": "pois_polygons_osm_bbox.geojson",
}
SOURCE_URL = "https://download.geofabrik.de/asia/china/guangxi/guangxi-latest-free.gpkg.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gpkg_wkb_and_bbox(blob: bytes) -> tuple[bytes, tuple[float, float, float, float]]:
    if blob[:2] != b"GP":
        raise ValueError("Not a GeoPackage binary geometry")
    flags = blob[3]
    envelope_kind = (flags >> 1) & 7
    header_len = {0: 8, 1: 40, 2: 56, 3: 56, 4: 72}[envelope_kind]
    body = blob[header_len:]
    if envelope_kind:
        a, b, c, d = struct.unpack_from(("<" if flags & 1 else ">") + "4d", blob, 8)
        envelope = (a, c, b, d)
    else:
        order = "<" if body[0] == 1 else ">"
        if struct.unpack_from(order + "I", body, 1)[0] != 1:
            raise ValueError("Geometry without bounding envelope is not a point")
        x, y = struct.unpack_from(order + "2d", body, 5)
        envelope = (x, y, x, y)
    return body, envelope


def intersects_bbox(bounds: tuple[float, float, float, float]) -> bool:
    return bounds[0] <= BBOX[2] and bounds[2] >= BBOX[0] and bounds[1] <= BBOX[3] and bounds[3] >= BBOX[1]


def normalized(name: str) -> str:
    return name.replace("南宁市", "").replace("横州市", "").replace("横县", "").replace("（", "(").replace("）", ")").strip()


def main() -> None:
    assert GPKG.is_file() and ZIP.is_file()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    pois = []
    with sqlite3.connect("file:" + str(GPKG.resolve()) + "?mode=ro", uri=True) as db:
        crs = db.execute("SELECT organization_coordsys_id,definition FROM gpkg_spatial_ref_sys WHERE srs_id=100000").fetchone()
        assert crs[0] == 100000 and "WGS 84 (CRS84)" in crs[1]
        for table, filename in LAYERS.items():
            path = OUT / filename
            if path.exists():
                raise FileExistsError(path)
            db.row_factory = sqlite3.Row
            cols = [r[1] for r in db.execute(f'PRAGMA table_info("{table}")')]
            assert "geom" in cols and "osm_id" in cols and "fclass" in cols
            features = []
            categories: Counter[str] = Counter()
            skipped_bad = 0
            seen = 0
            for row in db.execute(f'SELECT * FROM "{table}"'):
                seen += 1
                blob = row["geom"]
                if not blob:
                    continue
                try:
                    body, bounds = gpkg_wkb_and_bbox(blob)
                    if not intersects_bbox(bounds):
                        continue
                    geom = wkb.loads(body)
                    props = {k: row[k] for k in cols if k not in ("fid", "geom")}
                    props["source_layer"] = table
                    feature = {"type": "Feature", "geometry": mapping(geom), "properties": props}
                    features.append(feature)
                    categories[str(row["fclass"])] += 1
                    if "pois" in table:
                        pois.append(feature)
                except (ValueError, struct.error) as exc:
                    skipped_bad += 1
                    if skipped_bad > 3:
                        raise ValueError(f"Too many unreadable geometries in {table}") from exc
            if not features:
                raise ValueError(f"Empty region in {table}")
            collection = {"type": "FeatureCollection", "name": table,
                          "metadata": {"source_url": SOURCE_URL, "license": "OSM ODbL 1.0",
                                       "spatial_filter": "feature envelope intersects 2015 county bbox + 0.05 degree; not county-clipped",
                                       "bbox_lonlat": list(BBOX), "crs": "WGS84 lon/lat CRS84"},
                          "features": features}
            path.write_text(json.dumps(collection, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            stats[table] = {"regional_feature_count": len(features), "whole_guangxi_count": seen,
                            "unreadable_geometries": skipped_bad,
                            "categories": dict(categories.most_common()), "output": filename,
                            "output_bytes": path.stat().st_size, "output_sha256": sha256(path)}
            print(table, len(features), "regional features from", seen)
    # OSM positions are separate leads and must not silently replace official addresses.
    with (OUT / "medical_facilities_official_address_only.csv").open(encoding="utf-8-sig", newline="") as f:
        official = list(csv.DictReader(f))
    candidates = []
    for of in official:
        for feat in pois:
            source_name = str(feat["properties"].get("name") or "").strip()
            if source_name and normalized(source_name) == normalized(of["name"]):
                from shapely.geometry import shape
                center = shape(feat["geometry"]).representative_point()
                candidates.append({"official_name": of["name"], "official_address": of["address"],
                                   "osm_name": source_name, "osm_id": feat["properties"]["osm_id"],
                                   "osm_class": feat["properties"]["fclass"],
                                   "longitude_candidate": center.x, "latitude_candidate": center.y,
                                   "match_method": "normalized_exact_name_only_not_position_verified",
                                   "osm_license": "ODbL 1.0"})
    candidate_file = OUT / "medical_osm_position_CANDIDATES.csv"
    with candidate_file.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ("official_name", "official_address", "osm_name", "osm_id", "osm_class",
                  "longitude_candidate", "latitude_candidate", "match_method", "osm_license")
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(candidates)
    stats["medical_osm_name_match_candidates"] = len(candidates)
    stats["source"] = {"zip_url": SOURCE_URL, "license": "OpenStreetMap ODbL 1.0",
                       "source_zip_sha256": sha256(ZIP), "source_zip_bytes": ZIP.stat().st_size,
                       "source_gpkg_sha256": sha256(GPKG),
                       "note": "Acquired 2026-11-27, AFTER 2026-07-06 event; local completeness is not assured."}
    outpath = OUT / "osm_extract_report.json"
    if outpath.exists():
        raise FileExistsError(outpath)
    outpath.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("medical exact-name OSM candidates", len(candidates))


if __name__ == "__main__":
    main()

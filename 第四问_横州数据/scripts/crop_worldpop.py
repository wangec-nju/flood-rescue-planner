#!/usr/bin/env python3
"""Create a bounded, georeferenced Q4 window from the official China WorldPop GeoTIFF.

Run with a Python environment containing numpy, tifffile and imagecodecs. Never load
or rewrite the 3.3-billion-pixel source raster in memory.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("WORLDPOP_TIF", str(ROOT / "raw" / "worldpop" / "chn_pop_2026_CN_100m_R2025A_v1.tif")))
OUTPUT = ROOT / "processed" / "hengzhou_worldpop_2026_bbox5km.tif"
INFO = ROOT / "processed" / "population_crop_info.json"
SOURCE_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2015_2030/"
    "R2025A/2026/CHN/v1/100m/constrained/chn_pop_2026_CN_100m_R2025A_v1.tif"
)
# Provisional 2015 Hengxian county polygon envelope, plus 0.05 degree buffer.
# This window includes the historical county, but is NOT the chosen Q3 AOI.
BOUNDARY_ENVELOPE_2015 = (108.79366, 22.48654, 109.619, 23.13675)
MARGIN_DEGREES = 0.05


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    assert SOURCE.is_file(), SOURCE
    assert not OUTPUT.exists() and not INFO.exists(), "Refuse to overwrite an existing crop"
    with tifffile.TiffFile(SOURCE) as tf:
        page = tf.pages[0]
        assert page.shape == (45337, 73530), "Unexpected source dimensions"
        assert page.dtype == np.dtype("float32") and page.compression.name == "LZW"
        geokeys = tuple(page.tags[34735].value)
        assert (2048, 0, 1, 4326) in [tuple(geokeys[i:i + 4]) for i in range(4, len(geokeys), 4)]
        nodata = float(page.tags[42113].value)
        assert nodata == -99999
        _, _, _, lon0, lat0, _ = page.tags[33922].value
        dx, dy, _ = page.tags[33550].value
        minlon, minlat, maxlon, maxlat = BOUNDARY_ENVELOPE_2015
        x0 = math.floor((minlon - MARGIN_DEGREES - lon0) / dx)
        x1 = math.ceil((maxlon + MARGIN_DEGREES - lon0) / dx)
        y0 = math.floor((lat0 - maxlat - MARGIN_DEGREES) / dy)
        y1 = math.ceil((lat0 - minlat + MARGIN_DEGREES) / dy)
        assert 0 <= x0 < x1 <= page.imagewidth and 0 <= y0 < y1 <= page.imagelength
        height, width = y1 - y0, x1 - x0
        assert width * height < 2_000_000
        data = np.full((height, width), nodata, dtype=np.float32)
        tile_w, tile_h = page.tilewidth, page.tilelength
        n_tiles_x = math.ceil(page.imagewidth / tile_w)
        tiles = 0
        for ty in range(y0 // tile_h, (y1 - 1) // tile_h + 1):
            for tx in range(x0 // tile_w, (x1 - 1) // tile_w + 1):
                index = ty * n_tiles_x + tx
                tf.filehandle.seek(int(page.dataoffsets[index]))
                buf = tf.filehandle.read(int(page.databytecounts[index]))
                tile = np.asarray(page.decode(buf, index)[0]).reshape(tile_h, tile_w)
                gx0, gx1 = max(x0, tx * tile_w), min(x1, (tx + 1) * tile_w)
                gy0, gy1 = max(y0, ty * tile_h), min(y1, (ty + 1) * tile_h)
                data[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = tile[
                    gy0 - ty * tile_h:gy1 - ty * tile_h, gx0 - tx * tile_w:gx1 - tx * tile_w
                ]
                tiles += 1
        new_lon0, new_lat0 = lon0 + x0 * dx, lat0 - y0 * dy
        # Preserve the WorldPop GeoTIFF keys, adjust origin and carry forward NoData.
        geotags = [
            (33550, "d", 3, (dx, dy, 0.0), False),
            (33922, "d", 6, (0., 0., 0., new_lon0, new_lat0, 0.), False),
            (34735, "H", len(geokeys), geokeys, False),
            (42113, "s", 7, "-99999", False),
        ]
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(
            OUTPUT, data, dtype=np.float32, photometric="minisblack",
            compression="deflate", tile=(256, 256), metadata=None,
            description="WorldPop R2025A v1 CHN 2026; bbox clip with 0.05 degree buffer; people per pixel",
            extratags=geotags,
        )
        with tifffile.TiffFile(OUTPUT) as check:
            out = check.pages[0]
            assert out.shape == data.shape and out.dtype == data.dtype
            assert tuple(out.tags[34735].value) == geokeys
            assert out.tags[42113].value == "-99999"
            assert np.array_equal(out.asarray(), data, equal_nan=True)
        info = {
            "source_url": SOURCE_URL,
            "source_path_at_processing": str(SOURCE),
            "source_bytes": SOURCE.stat().st_size,
            "source_sha256": sha256(SOURCE),
            "source_release": "WorldPop R2025A alpha v1; 2026 estimate produced 2025",
            "units": "people per source pixel (NOT population density)",
            "crs_epsg": 4326,
            "pixel_size_degrees": [dx, dy],
            "nodata": nodata,
            "source_window_colrow": [x0, y0, x1, y1],
            "crop_envelope_lonlat": [new_lon0, new_lat0 - height * dy,
                                     new_lon0 + width * dx, new_lat0],
            "boundary_envelope_2015_lonlat": list(BOUNDARY_ENVELOPE_2015),
            "margin_degrees": MARGIN_DEGREES,
            "crop_shape": [height, width],
            "decoded_source_tiles": tiles,
            "crop_positive_pixels": int(np.count_nonzero((data > 0) & np.isfinite(data))),
            "crop_nonnegative_pixels": int(np.count_nonzero((data >= 0) & np.isfinite(data))),
            "crop_nodata_pixels": int(np.count_nonzero(data == nodata)),
            "crop_sha256": sha256(OUTPUT),
            "limitations": [
                "This envelope follows a 2015 Hengxian boundary, not verified 2026 Hengzhou limits.",
                "The crop has NOT been masked to a chosen flood-study AOI or common observation area.",
                "NoData must never be summed as negative population; product-specific NoData semantics need checking.",
            ],
        }
        INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("crop", OUTPUT, "shape", data.shape, "source tiles", tiles)
        print("positive", info["crop_positive_pixels"], "nonnegative", info["crop_nonnegative_pixels"])
        print("sha256", info["crop_sha256"])


if __name__ == "__main__":
    main()

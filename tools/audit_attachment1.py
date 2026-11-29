"""Audit the 1000 Attachment-1 triples and write a reproducible tile index.

Reads only the extracted tiles; writes problem/data/attachment1/audit.json and
tile_index.csv. It does not train, split, or modify imagery.
"""
from pathlib import Path
import csv
import json
import statistics

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "problem/data/attachment1"
TILES = BASE / "tiles"
OUT_JSON = BASE / "audit.json"
OUT_CSV = BASE / "tile_index.csv"
IDS = range(1001, 2001)
PIXEL_DEG = 8.3e-5  # nominal grid step; used only to express sub-pixel offsets


def paths(tile_id):
    return {
        "optical": TILES / "optical" / f"before_s2_{tile_id}.TIF",
        "sar": TILES / "sar" / f"after_gf3_hh_{tile_id}.TIF",
        "label": TILES / "labels" / f"label_{tile_id}.tif",
    }


def main():
    missing = [i for i in IDS if not all(p.is_file() for p in paths(i).values())]
    if missing:
        raise SystemExit(f"missing triples: {missing[:10]} ({len(missing)} total)")

    rows = []
    shapes, dtypes, crs_values, label_values = set(), set(), set(), set()
    fractions, inside_means, outside_means = [], [], []
    opt_label_dx, opt_label_dy, sar_label_dx, sar_label_dy = [], [], [], []
    min_lon = min_lat = float("inf")
    max_lon = max_lat = float("-inf")
    optical_min, optical_max = 255, 0
    sar_min, sar_max = 255, 0
    for tile_id in IDS:
        p = paths(tile_id)
        with rasterio.open(p["optical"]) as src:
            optical = src.read()
            optical_transform, optical_crs = src.transform, src.crs
            optical_shape, optical_dtype = optical.shape, str(optical.dtype)
        with rasterio.open(p["sar"]) as src:
            sar = src.read(1).astype("float32")
            sar_transform, sar_crs = src.transform, src.crs
            sar_shape, sar_dtype = sar.shape, "uint8"
            sar_bounds = src.bounds
        with rasterio.open(p["label"]) as src:
            label = src.read(1)
            label_transform, label_crs = src.transform, src.crs
            label_shape, label_dtype = label.shape, str(label.dtype)
        if not (optical_crs == sar_crs == label_crs):
            raise SystemExit(f"CRS mismatch at {tile_id}")
        shapes.add((optical_shape, sar_shape, label_shape))
        dtypes.add((optical_dtype, sar_dtype, label_dtype))
        crs_values.add(str(optical_crs))
        values = set(np.unique(label).tolist())
        label_values |= values
        if not values <= {0, 1}:
            raise SystemExit(f"unexpected label values at {tile_id}: {values}")
        mask = label == 1
        fraction = float(mask.mean())
        fractions.append(fraction)
        inside = float(sar[mask].mean()) if mask.any() else None
        outside = float(sar[~mask].mean()) if (~mask).any() else None
        if inside is not None:
            inside_means.append(inside)
        if outside is not None:
            outside_means.append(outside)
        optical_min = min(optical_min, int(optical.min()))
        optical_max = max(optical_max, int(optical.max()))
        sar_min = min(sar_min, int(sar.min()))
        sar_max = max(sar_max, int(sar.max()))
        opt_label_dx.append((optical_transform.c - label_transform.c) / PIXEL_DEG)
        opt_label_dy.append((optical_transform.f - label_transform.f) / PIXEL_DEG)
        sar_label_dx.append((sar_transform.c - label_transform.c) / PIXEL_DEG)
        sar_label_dy.append((sar_transform.f - label_transform.f) / PIXEL_DEG)
        min_lon = min(min_lon, sar_bounds.left)
        min_lat = min(min_lat, sar_bounds.bottom)
        max_lon = max(max_lon, sar_bounds.right)
        max_lat = max(max_lat, sar_bounds.top)
        rows.append({
            "tile_id": tile_id,
            "optical": p["optical"].relative_to(ROOT).as_posix(),
            "sar": p["sar"].relative_to(ROOT).as_posix(),
            "label": p["label"].relative_to(ROOT).as_posix(),
            "width": optical_shape[2],
            "height": optical_shape[1],
            "crs": str(optical_crs),
            "min_lon": round(sar_bounds.left, 8),
            "min_lat": round(sar_bounds.bottom, 8),
            "max_lon": round(sar_bounds.right, 8),
            "max_lat": round(sar_bounds.top, 8),
            "label_fraction": round(fraction, 6),
            "label_pixels": int(mask.sum()),
            "sar_mean_in": None if inside is None else round(inside, 3),
            "sar_mean_out": None if outside is None else round(outside, 3),
        })

    quantiles = np.quantile(fractions, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(6).tolist()
    audit = {
        "source": "Attachment 1 Model Training Dataset.tar",
        "tiles": len(rows),
        "ids": {"min": min(IDS), "max": max(IDS), "count": len(rows)},
        "grid": {
            "shapes": [list(map(list, s)) for s in shapes],
            "dtypes": [list(d) for d in dtypes],
            "crs": sorted(crs_values),
            "size": [256, 256],
        },
        "optical": {"bands": 4, "dtype": "uint8", "min": optical_min, "max": optical_max,
                    "band_descriptions": "not stored in the GeoTIFF"},
        "sar": {"bands": 1, "polarization": "HH (from filename)", "dtype": "uint8",
                "min": sar_min, "max": sar_max,
                "note": "digital numbers, not calibrated dB"},
        "label": {
            "values": sorted(label_values),
            "zero_tiles": int(sum(f == 0 for f in fractions)),
            "fully_flooded_tiles": int(sum(f > 0.995 for f in fractions)),
            "fraction_quantiles_0_10_25_50_75_90_100": quantiles,
            "mean_fraction": round(float(np.mean(fractions)), 6),
        },
        "sar_separation": {
            "mean_sar_inside_label": round(float(np.mean(inside_means)), 3),
            "mean_sar_outside_label": round(float(np.mean(outside_means)), 3),
            "tiles_inside_darker": int(sum(i < o for i, o in zip(inside_means, outside_means))),
            "tiles_with_both_classes": len(inside_means),
        },
        "extent": {"min_lon": round(min_lon, 6), "min_lat": round(min_lat, 6),
                   "max_lon": round(max_lon, 6), "max_lat": round(max_lat, 6)},
        "subpixel_offsets": {
            "optical_minus_label_px": {
                "dx_min": round(min(opt_label_dx), 6), "dx_max": round(max(opt_label_dx), 6),
                "dy_min": round(min(opt_label_dy), 6), "dy_max": round(max(opt_label_dy), 6),
                "dx_median": round(statistics.median(opt_label_dx), 6),
                "dy_median": round(statistics.median(opt_label_dy), 6),
            },
            "sar_minus_label_px": {
                "dx_min": round(min(sar_label_dx), 6), "dx_max": round(max(sar_label_dx), 6),
                "dy_min": round(min(sar_label_dy), 6), "dy_max": round(max(sar_label_dy), 6),
                "dx_median": round(statistics.median(sar_label_dx), 6),
                "dy_median": round(statistics.median(sar_label_dy), 6),
            },
            "interpretation": "origin differences divided by the nominal 8.3e-5 degree grid step",
        },
        "caveats": [
            "No official train/validation/test split is provided in the attachment.",
            "GeoTIFF band descriptions are absent; the 4 optical bands are not labelled B/G/R/NIR in the files.",
            "Labels are 0/1 flood extent; sample 1001 labels a pre-existing river channel, so do not assume the label is newly inundated only. Verify by subtracting a pre-disaster water mask.",
            "The 15 all-zero tiles are valid no-flood labels, not missing data.",
        ],
    }
    OUT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"\nwrote {OUT_JSON.relative_to(ROOT)} and {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

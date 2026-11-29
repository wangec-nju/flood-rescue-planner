#!/usr/bin/env python3
"""One conservative sanity check; 2015 boundary and 2025 statistics are not 2026 truth."""
import json
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'processed'
pop = OUT / 'hengzhou_worldpop_2026_bbox5km.tif'
bound = OUT / 'hengxian_2015_boundary_REFERENCE.geojson'
result = OUT / 'population_sanity_check_2015county.json'
if result.exists():
    raise FileExistsError(result)
ring = json.loads(bound.read_text())['features'][0]['geometry']['coordinates'][0]
with tifffile.TiffFile(pop) as tf:
    page = tf.pages[0]
    raster = page.asarray()
    _, _, _, west, north, _ = page.tags[33922].value
    dx, dy, _ = page.tags[33550].value
    nodata = float(page.tags[42113].value)
mask = Image.new('1', (raster.shape[1], raster.shape[0]), 0)
ImageDraw.Draw(mask).polygon([((x - west) / dx, (north - y) / dy) for x, y in ring], fill=1)
inside = np.asarray(mask, dtype=bool)
valid = inside & np.isfinite(raster) & (raster >= 0)
assert np.all(inside == (inside & ((raster == nodata) | valid))), 'Unexpected invalid population values'
estimate = float(raster[valid].sum(dtype=np.float64))
reference = 911400
record = {
    'population_estimate_2026_in_2015_reference_border': round(estimate, 2),
    'reference_2025_usual_residents_official': reference,
    'relative_difference_percent': round(100 * (estimate / reference - 1), 3),
    'boundary_pixel_centers_in_old_county': int(inside.sum()),
    'nonnegative_pixels_in_old_county': int(valid.sum()),
    'nodata_pixels_in_old_county': int((inside & (raster == nodata)).sum()),
    'positive_pixels_in_old_county': int((valid & (raster > 0)).sum()),
    'maximum_valid_people_per_pixel': float(raster[valid].max()),
    'pixel_selection': 'ImageDraw pixel-center approximation; boundary uses EPSG4490 degrees as WGS84 without datum transform',
    'boundary_age_and_population_year': '2015 old Hengxian polygon, 2026 alpha population model, 2025 Hengzhou usual residents',
    'official_stat_source': 'https://www.gxhx.gov.cn/sj/tjgb/t6647673.html',
    'interpretation': 'Plausibility check only, not proof of cell-level accuracy or current administrative boundary',
}
result.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(record)

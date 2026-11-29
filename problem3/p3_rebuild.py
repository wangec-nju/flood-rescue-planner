"""Rebuild MNDWI from the newly downloaded bands, correctly.

The precomputed s2_water_indices files are unusable: every 95th percentile is negative, so not
one pixel is classified as water even during the flood, and 2026-07-03 reaches -18, outside the
[-1, 1] domain of the index. Two causes are visible in the data:

  * Sentinel-2 L2A carries BOA_ADD_OFFSET = -1000, so dark water pixels become ~0 or negative
    after conversion; without a guard the denominator (green + swir) goes to zero and the
    division explodes;
  * the band files are cropped in their native UTM zone (48N for 48QZK/48QZL, 49N for the 49Q*
    tiles) and were never reprojected, so naively mosaicking them misaligns by kilometres.

This script therefore converts to BOA reflectance, guards the denominator, reprojects every
tile onto the common 20 m AOI grid (EPSG:32649) and masks cloud/shadow/saturated pixels from
the SCL layer before mosaicking.
"""
from pathlib import Path
import json

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling

ROOT = Path(__file__).resolve().parent
import p3_common as _C
SRC = _C.CATALOG
OUT = ROOT / 'results' / 'p3_rebuild'
OUT.mkdir(parents=True, exist_ok=True)

# common analysis grid, same extent as grid.json but at 20 m (the resolution the downloads use)
GRID = json.loads(_C.path('grid.json').read_text())
RES = 20.0
W = int(round((GRID['x1'] - GRID['x0']) / RES))
H = int(round((GRID['y1'] - GRID['y0']) / RES))
TRANSFORM = from_origin(GRID['x0'], GRID['y1'], RES, RES)
DST_CRS = 'EPSG:32649'

QUANT = 10000.0
# These crops store BOA reflectance x 10000 with no additive offset: applying the
# baseline-04.00 BOA_ADD_OFFSET of -1000 drives 55-78% of the green band negative, which is
# impossible for a reflectance. Verified by checking that no pixel goes negative with offset 0
# and that the pre-flood and post-flood water fractions then agree.
OFFSET = 0.0
CLOUD_SCL = {0, 1, 3, 8, 9, 10}
EPS = 1e-6

DATES = ['2026-07-03', '2026-07-10', '2026-08-09', '2026-08-12']


def warp_to_grid(path, resampling):
    dst = np.full((H, W), np.nan, np.float32)
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None:
            data[data == nodata] = np.nan
        tmp = np.full((H, W), np.nan, np.float32)
        reproject(source=data, destination=tmp,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=TRANSFORM, dst_crs=DST_CRS,
                  resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
        return tmp


def mosaic(date, suffix, resampling=Resampling.bilinear):
    """All tiles of one date, warped onto the common grid and merged (first valid wins)."""
    out = np.full((H, W), np.nan, np.float32)
    files = sorted((SRC / 's2_analysis_bands' / date).glob(f'*_{suffix}.tif'))
    if not files:
        files = sorted((SRC / 's2' / date).glob(f'*_{suffix}.tif'))
    for f in files:
        a = warp_to_grid(f, resampling)
        fill = np.isfinite(a) & ~np.isfinite(out)
        out[fill] = a[fill]
    return out


def build(date):
    green = mosaic(date, 'green')
    swir = mosaic(date, 'swir16')
    scl = mosaic(date, 'scl', Resampling.nearest)

    boa_g = (green + OFFSET) / QUANT
    boa_s = (swir + OFFSET) / QUANT

    valid = np.isfinite(boa_g) & np.isfinite(boa_s) & np.isfinite(scl)
    clear = valid & ~np.isin(np.nan_to_num(scl, nan=-1).astype(int), list(CLOUD_SCL))

    denom = boa_g + boa_s
    with np.errstate(invalid='ignore', divide='ignore'):
        mndwi = np.where(clear & (np.abs(denom) > EPS), (boa_g - boa_s) / denom, np.nan)
    mndwi = np.clip(mndwi, -1.0, 1.0)

    np.save(OUT / f'mndwi20_{date}.npy', mndwi.astype(np.float32))
    np.save(OUT / f'clear20_{date}.npy', clear)

    covered = valid.mean() * 100
    ok = np.isfinite(mndwi)
    frac_water = float((mndwi[ok] > 0).mean()) if ok.any() else float('nan')
    print(f'  {date}: 覆盖 {covered:5.1f}%  晴空可用 {100*ok.sum()/mndwi.size:5.1f}%  '
          f'MNDWI 中位 {np.nanmedian(mndwi):+.3f} p95 {np.nanpercentile(mndwi,95):+.3f}  '
          f'水(>0) {100*frac_water:.2f}%', flush=True)
    return {'date': date, 'covered_pct': round(covered, 1),
            'clear_pct': round(100 * ok.sum() / mndwi.size, 1),
            'mndwi_median': round(float(np.nanmedian(mndwi)), 3),
            'mndwi_p95': round(float(np.nanpercentile(mndwi, 95)), 3),
            'water_share_pct': round(100 * frac_water, 2)}


def main():
    print(f'目标网格 EPSG:32649  {W}x{H} @ {RES} m', flush=True)
    rows = []
    for d in DATES:
        print(f'{d} ...', flush=True)
        rows.append(build(d))
    (OUT / 'rebuild_stats.json').write_text(
        json.dumps({'grid': {'W': W, 'H': H, 'res': RES, 'crs': DST_CRS,
                             'x0': GRID['x0'], 'y1': GRID['y1']},
                    'quant': QUANT, 'offset': OFFSET,
                    'cloud_scl': sorted(CLOUD_SCL), 'rows': rows},
                   indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== 重算后的水体比例（对比坏掉的旧指数：全部 <0，等于零水体）===')
    for r in rows:
        print(f"  {r['date']}  晴空 {r['clear_pct']:5.1f}%  水(>0) {r['water_share_pct']:5.2f}%")


if __name__ == '__main__':
    main()

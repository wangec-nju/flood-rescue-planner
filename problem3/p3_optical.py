"""Independent check with Sentinel-2: is there any new water at all?

Sentinel-1 showed nothing -- the flood-date pair darkened less than a pair of two pre-flood
dates, and the largest connected darkening was 1 km^2 of paddy fields. Before concluding that
the AOI did not flood, the optical side has to be asked the same question, because the two
sensors fail differently.

Optical gives MNDWI directly, which is what the pre-flood composite and the mid-disaster
scenes both carry (the pre composite as B03/B11, the event scenes precomputed with the
( index * 100 + 101 ) encoding). New water = water on the event date and not water before.

Clouds are masked with SCL, because roughly a fifth of each event scene is cloud or shadow.
"""
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

import p3_common as C

OUT = Path(__file__).resolve().parent / 'results' / 'p3_optical'
OUT.mkdir(parents=True, exist_ok=True)
TILES = ['48QZK', '48QZL', '49QBE', '49QBF', '49QCE', '49QCF']
CLOUD_SCL = {0, 1, 3, 8, 9, 10}          # none / saturated / shadow / cloud / cirrus


def pre_mndwi():
    """MNDWI from the pre-flood composite: 6 bands B02,B03,B04,B08,B11,B12, uint16 x10000."""
    import tifffile as tf
    a = tf.imread(C.path('s2_pre_mosaic.tif'))
    b03 = a[..., 1].astype(np.float32)
    b11 = a[..., 4].astype(np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = (b03 - b11) / (b03 + b11)
    m[(b03 + b11) <= 0] = np.nan
    return m


def event_mndwi(date):
    """Mosaic one date's MNDWI across tiles, plus a cloud mask."""
    m = np.full((C.H, C.W), np.nan, np.float32)
    clear = np.zeros((C.H, C.W), bool)
    covered = np.zeros((C.H, C.W), bool)
    for t in TILES:
        try:
            a = C.read_s2(date, t)
        except FileNotFoundError:
            continue
        idx = a[..., 0].astype(np.float32)
        scl = a[..., 2]
        ok = idx > 0
        val = np.where(ok, (idx - 101.0) / 100.0, np.nan)
        fill = ok & ~covered
        m[fill] = val[fill]
        covered |= ok
        clear |= ok & ~np.isin(scl, list(CLOUD_SCL))
    m[~clear] = np.nan              # keep only cloud-free pixels for the comparison
    return m, covered, clear


def stats(name, m, ref, pix, plain):
    w = np.isfinite(m) & plain
    out = {'scene': name, 'valid_km2': C.area_km2(w, pix)}
    for thr in (0.0, 0.1, 0.2):
        water = w & (m > thr)
        out[f'water_gt{thr}'] = {'km2': round(C.area_km2(water, pix), 1),
                                 'share_pct': round(100 * water.sum() / max(w.sum(), 1), 2)}
    if ref is not None:
        both = w & np.isfinite(ref)
        for thr in (0.0, 0.1):
            new = both & (m > thr) & ~(ref > thr)
            gone = both & ~(m > thr) & (ref > thr)
            lab, n = ndimage.label(new)
            big = int(ndimage.sum(new, lab, range(1, n + 1)).max()) if n else 0
            out[f'new_water_gt{thr}'] = {
                'km2': round(C.area_km2(new, pix), 1),
                'share_of_common_pct': round(100 * new.sum() / max(both.sum(), 1), 2),
                'largest_blob_km2': round(big * float(np.median(pix)) / 1e6, 1)}
            out[f'water_lost_gt{thr}'] = {'km2': round(C.area_km2(gone, pix), 1)}
    return out


def main():
    pix = C.pixel_area_by_row()
    plain = C.terrain_masks()['plain']
    print(f'floodplain {C.area_km2(plain, pix):.0f} km2', flush=True)

    print('pre-flood composite ...', flush=True)
    pre = pre_mndwi()
    pre_w = np.isfinite(pre) & plain
    print(f'  pre: valid {C.area_km2(pre_w, pix):.0f} km2, '
          f'water(MNDWI>0) {C.area_km2(pre_w & (pre > 0), pix):.0f} km2', flush=True)
    np.save(OUT / 'mndwi_pre.npy', pre.astype(np.float32))

    rows = [stats('pre-flood composite', np.where(plain, pre, np.nan), None, pix, plain)]
    for date in ('2026-07-12', '2026-07-13', '2026-07-25'):
        print(f'{date} ...', flush=True)
        m, cov, clear = event_mndwi(date)
        print(f'  coverage {100*cov.mean():.1f}%, cloud-free {100*clear.mean():.1f}%', flush=True)
        rows.append(stats(date, m, pre, pix, plain))
        np.save(OUT / f'mndwi_{date}.npy', m.astype(np.float32))

    (OUT / 'optical.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    print('\n=== 逐景水体面积（限制在河漫滩内，已去云）===', flush=True)
    for r in rows:
        print(f"  {r['scene']:20s} 有效 {r['valid_km2']:7.0f} km2 | "
              f"水>0 {r['water_gt0.0']['km2']:7.1f} km2 ({r['water_gt0.0']['share_pct']:.2f}%) | "
              f"水>0.2 {r['water_gt0.2']['km2']:7.1f} km2", flush=True)
    print('\n=== 相对灾前的新增水体 ===', flush=True)
    for r in rows[1:]:
        n = r.get('new_water_gt0.0')
        if not n:
            continue
        print(f"  {r['scene']:20s} 新增 {n['km2']:7.1f} km2 "
              f"(占共同覆盖 {n['share_of_common_pct']:.2f}%) "
              f"最大连通块 {n['largest_blob_km2']:.1f} km2 | "
              f"减少 {r['water_lost_gt0.0']['km2']:.1f} km2", flush=True)


if __name__ == '__main__':
    main()

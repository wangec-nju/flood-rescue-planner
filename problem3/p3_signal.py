"""Is the flood in Hengzhou actually visible in Sentinel-1?

The AOI-wide statistics were discouraging: from 07-04 to 07-16 the median VV moved by only
-0.20 dB and the share of very dark pixels rose from 2.8% to 3.3%. Two readings are possible
-- the flood is real but confined to river corridors and therefore diluted by the 6420 km^2
AOI, or there is no flood signal at all (July is rice-paddy flooding season in Guangxi, which
produces plenty of dark patches on its own).

This separates them the only way that can: spatially. It computes the change against a
pre-flood median, restricts it to the floodplain, measures the largest connected darkening
region, and compares all of it against a null pair of two pre-flood dates that cannot contain
a flood.
"""
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

import p3_common as C

OUT = Path(__file__).resolve().parent / 'results' / 'p3_signal'
OUT.mkdir(parents=True, exist_ok=True)


def largest_component(mask, min_px=200):
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0, 0, mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_px
    out = keep[lab]
    big = int(sizes.max()) if n else 0
    return int(sizes[keep[1:]].sum()) if n else 0, big, out


def pair_stats(a, b, mask, pix, label):
    d = b - a
    valid = np.isfinite(d) & mask
    dv = d[valid]
    dark3 = valid & (d < -3.0)
    dark5 = valid & (d < -5.0)
    n3, big3, _ = largest_component(dark3)
    return {'pair': label, 'floodplain_px': int(valid.sum()),
            'median_db': float(np.median(dv)),
            'p05_db': float(np.percentile(dv, 5)),
            'dark_3db_share': float(dark3.sum() / max(valid.sum(), 1)),
            'dark_5db_share': float(dark5.sum() / max(valid.sum(), 1)),
            'dark_3db_km2': C.area_km2(dark3, pix),
            'dark_5db_km2': C.area_km2(dark5, pix),
            'largest_3db_km2': C.area_km2(ndimage.binary_dilation(
                (ndimage.label(dark3)[0] == (np.argmax(np.bincount(
                    ndimage.label(dark3)[0].ravel())) if dark3.any() else 0)), iterations=0), pix),
            'biggest_blob_px': big3}


def main():
    print('pixel area ...', flush=True)
    pix = C.pixel_area_by_row()
    print(f'  nominal 100 m2, geodesic median {np.median(pix):.3f} m2 '
          f'({np.min(pix):.3f}..{np.max(pix):.3f})', flush=True)

    print('terrain masks ...', flush=True)
    m = C.terrain_masks()
    plain = m['plain'] & np.isfinite(C.read_s1(C.FLOOD_DATE, 'vv'))
    print(f'  floodplain (slope<=5, hand<=10, occ<=50): {C.area_km2(plain, pix):.0f} km2 '
          f'({100*plain.sum()/plain.size:.1f}% of grid)', flush=True)

    print('loading pre-flood stack ...', flush=True)
    pre = np.stack([C.read_s1(d, 'vv') for d in C.PRE_DATES])
    ref = np.nanmedian(pre, axis=0)
    del pre

    flood = C.read_s1(C.FLOOD_DATE, 'vv')
    late = C.read_s1('2026-07-28', 'vv')
    early = C.read_s1('2026-05-22', 'vv')
    mid = C.read_s1('2026-06-03', 'vv')

    rows = [
        pair_stats(ref, flood, plain, pix, 'reference -> 07-16 (flood)'),
        pair_stats(ref, late, plain, pix, 'reference -> 07-28 (post)'),
        pair_stats(early, mid, plain, pix, '05-22 -> 06-03 (null pair, both pre-flood)'),
    ]
    tab = [{'pair': r['pair'],
            'median_db': round(r['median_db'], 2),
            'dark_3db_share_pct': round(100 * r['dark_3db_share'], 2),
            'dark_3db_km2': round(r['dark_3db_km2'], 1),
            'dark_5db_km2': round(r['dark_5db_km2'], 1),
            'biggest_blob_km2': round(C.area_km2(
                np.zeros_like(plain), pix), 1)} for r in rows]
    for r, t in zip(rows, tab):
        t['biggest_blob_km2'] = round(r['biggest_blob_px'] * float(np.median(pix)) / 1e6, 1)

    print('\n=== 洪水对比 vs 空对照（限制在河漫滩内）===', flush=True)
    for t in tab:
        print(f"  {t['pair']:44s} 中位变化 {t['median_db']:+.2f} dB | "
              f"<-3dB 占 {t['dark_3db_share_pct']:.2f}% ({t['dark_3db_km2']:.0f} km2) | "
              f"最大连通块 {t['biggest_blob_km2']:.0f} km2", flush=True)

    # where does the darkening sit relative to the river network
    d = flood - ref
    dark = plain & (d < -3.0)
    _, big, blobs = largest_component(dark)
    lab, n = ndimage.label(dark)
    if n:
        sizes = ndimage.sum(dark, lab, range(1, n + 1))
        order = np.argsort(-sizes)[:5]
        print('\n最大的 5 个变暗连通块（像元 / km2）:', flush=True)
        for o in order:
            print(f'   #{o+1}  {int(sizes[o]):8d} px  {sizes[o]*float(np.median(pix))/1e6:6.1f} km2',
                  flush=True)

    summary = {'pixel_area_m2': {'median': float(np.median(pix)), 'min': float(pix.min()),
                                 'max': float(pix.max())},
               'floodplain_km2': C.area_km2(plain, pix),
               'pairs': tab,
               'note': 'null pair is two pre-flood dates; any flood-pair excess over it is '
                       'signal that cannot be explained by seasonal change alone'}
    (OUT / 'signal.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    np.save(OUT / 'dv_0716_minus_ref.npy', d.astype(np.float32))
    np.save(OUT / 'plain_mask.npy', plain)
    print(f'\n写入 {OUT}', flush=True)


if __name__ == '__main__':
    main()

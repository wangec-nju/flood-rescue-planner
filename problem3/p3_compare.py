"""Old results vs new data, on like-for-like pixels.

Comparing per-date water fractions directly is misleading: each date's cloud-free area sits in
a different part of the AOI, so 2.26% of one region and 2.75% of another say nothing about the
flood. Every comparison here is therefore restricted to the intersection of the two dates'
clear masks, i.e. the same ground observed twice.

Three questions:
  1. does the water present on 07-13 (the map we published) come back to the pre-flood level by
     08-12? If yes the 57.4 km^2 was a flood pulse; if not it is likely paddy irrigation;
  2. what does the new 07-03 baseline say about the same 57.4 km^2, given the old baseline was
     2026-04-04, three months earlier;
  3. how does the operational SAR product (GFM, 3.99 km^2 on 07-16) relate to the optical map.
"""
from pathlib import Path
import json

import numpy as np
from scipy import ndimage
import tifffile as tf

import p3_rebuild as R

OLD = Path(__file__).resolve().parent / 'results' / 'p3_optical'
FLOOD = Path(__file__).resolve().parent / 'results' / 'p3_flood'
OUT = Path(__file__).resolve().parent / 'results' / 'p3_compare'
OUT.mkdir(parents=True, exist_ok=True)
import p3_common as _C
GFM = _C.CATALOG / 'gfm_daily' if _C.CATALOG else None

PX20 = 400.0 / 1e6          # km^2 per 20 m pixel


def down(a):
    """Old 10 m grid -> 20 m grid (same origin, so every second pixel lines up)."""
    return a[::2, ::2]


def load_new(date):
    return np.load(R.OUT / f'mndwi20_{date}.npy')


def load_old(name):
    return down(np.load(OLD / name))


def water_share(m, mask):
    sel = mask & np.isfinite(m)
    if sel.sum() == 0:
        return float('nan'), 0.0
    return 100.0 * float((m[sel] > 0).mean()), float(sel.sum() * PX20)


def main():
    new = {d: load_new(d) for d in R.DATES}
    old = {'pre_apr04': load_old('mndwi_pre.npy'),
           'd0713': load_old('mndwi_2026-07-13.npy'),
           'd0725': load_old('mndwi_2026-07-25.npy')}
    flood_old = down(np.load(FLOOD / 'flood_mask.npy'))

    rows = []
    print('=== 1. 同一块地上，水体比例随时间变化（严格取共同晴空像元）===')
    for a_name, a in (('灾前 04-04(旧)', old['pre_apr04']),
                      ('灾前 07-03(新)', new['2026-07-03']),
                      ('灾中 07-13(旧)', old['d0713']),
                      ('灾后 08-12(新)', new['2026-08-12'])):
        for b_name, b in (('灾后 08-12(新)', new['2026-08-12']),):
            common = np.isfinite(a) & np.isfinite(b)
            if a_name == b_name:
                continue
            wa, area = water_share(a, common)
            wb, _ = water_share(b, common)
            rows.append({'pair': f'{a_name} -> {b_name}', 'common_km2': round(area, 1),
                         'water_before_pct': round(wa, 2), 'water_after_pct': round(wb, 2),
                         'change_pct': round(wb - wa, 2)})
            print(f'  {a_name:14s} -> {b_name}: 共同 {area:6.1f} km2  '
                  f'水 {wa:5.2f}% -> {wb:5.2f}%  ({wb-wa:+.2f}pp)')

    print('\n=== 2. 我们那张 57.4 km2 的图，在新数据里是什么状态 ===')
    for name, m in (('灾前 07-03(新)', new['2026-07-03']),
                    ('灾中 07-10(新)', new['2026-07-10']),
                    ('灾后 08-09(新)', new['2026-08-09']),
                    ('灾后 08-12(新)', new['2026-08-12']),
                    ('灾前 04-04(旧)', old['pre_apr04'])):
        w, area = water_share(m, flood_old)
        obs = float(((flood_old) & np.isfinite(m)).sum() * PX20)
        rows.append({'map': name, 'observed_km2': round(obs, 2), 'water_pct': round(w, 2)})
        print(f'  {name:14s} 可观测 {obs:5.2f} km2 其中判为水 {w:5.2f}%')

    print('\n=== 3. 与 GFM（SAR 业务产品）对比 ===')
    gfm = {}
    for d in ('2026-07-04', '2026-07-16', '2026-07-28'):
        a = tf.imread(GFM / f'gfm_flood_{d}.tif')
        gfm[d] = (a == 1)
        print(f'  GFM {d}: 洪水 {gfm[d].sum()*PX20:6.2f} km2  '
              f'NoData {100*(a==255).mean():5.1f}%')
    g16 = gfm['2026-07-16']
    inter = flood_old & g16
    only_ours = flood_old & ~g16
    only_gfm = g16 & ~flood_old
    print(f'  我们的图 {flood_old.sum()*PX20:.1f} km2 | GFM 07-16 {g16.sum()*PX20:.2f} km2')
    print(f'  交集 {inter.sum()*PX20:.2f} km2 | 仅我们 {only_ours.sum()*PX20:.1f} km2 | '
          f'仅 GFM {only_gfm.sum()*PX20:.2f} km2')
    prec = inter.sum() / max(g16.sum(), 1)
    rec = inter.sum() / max(flood_old.sum(), 1)
    print(f'  以 GFM 为参照: GFM 里有 {100*prec:.1f}% 也在我们图内; '
          f'我们图里只有 {100*rec:.2f}% 属于 GFM')
    rows.append({'gfm': {'date': '2026-07-16', 'gfm_km2': round(g16.sum()*PX20, 2),
                         'ours_km2': round(flood_old.sum()*PX20, 1),
                         'intersection_km2': round(inter.sum()*PX20, 2),
                         'ours_only_km2': round(only_ours.sum()*PX20, 1),
                         'gfm_only_km2': round(only_gfm.sum()*PX20, 2),
                         'gfm_recall_by_ours_pct': round(100*prec, 1),
                         'ours_share_in_gfm_pct': round(100*rec, 2)}})

    (OUT / 'compare.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    np.save(OUT / 'gfm_0716.npy', g16)
    np.save(OUT / 'flood_old_20m.npy', flood_old)
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

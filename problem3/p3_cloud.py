"""How badly do clouds hide the places that matter?

31% of the AOI is unobserved on 2026-07-13. That headline number is misleading either way:
if the clouds sit over hills, the flood map is barely affected; if they sit over the river
corridor, the map is blind exactly where water would be. This stratifies the blind spot by
HAND and land cover, then asks whether combining the three dates recovers the gaps.
"""
import json
from pathlib import Path

import numpy as np

import p3_common as C

OUT = Path(__file__).resolve().parent / 'results' / 'p3_flood'
CLASSES = {10: '树', 20: '灌木', 30: '草', 40: '农田', 50: '建成区', 60: '裸地',
           70: '裸地', 80: '水体', 90: '湿地'}


def main():
    pix = C.pixel_area_by_row()
    hand = C.read_static('hand')
    slope = C.read_static('slope')
    wc = C.read_static('wc').astype(int)

    unobs = np.load(OUT / 'unobserved_mask.npy')
    flood = np.load(OUT / 'flood_mask.npy')
    total = np.ones_like(unobs, bool)

    def share(mask_in, sel):
        n = sel.sum()
        return 100.0 * (mask_in & sel).sum() / max(n, 1)

    print('=== 云遮蔽（07-13）分层 ===')
    print(f'  整个 AOI            {share(unobs, total):5.1f}%  ({C.area_km2(unobs, pix):6.0f} km2)')
    bands = {'HAND 0-2 m（最可能被淹）': hand < 2,
             'HAND 2-5 m': (hand >= 2) & (hand < 5),
             'HAND 5-10 m': (hand >= 5) & (hand < 10),
             'HAND >10 m（高地）': hand >= 10}
    for name, sel in bands.items():
        print(f'  {name:22s} {share(unobs, sel):5.1f}%  (该带共 {C.area_km2(sel, pix):6.0f} km2)')

    print('\n  按土地覆盖:')
    groups = {'农田': np.isin(wc, [40]), '林地': np.isin(wc, [10, 20, 95]),
              '建成区': wc == 50, '水体/湿地': np.isin(wc, [80, 90])}
    for name, sel in groups.items():
        print(f'    {name:10s} {share(unobs, sel):5.1f}%  (共 {C.area_km2(sel, pix):6.0f} km2)')

    print('\n=== 三期合并能否补上 ===')
    clear = {}
    for d in ('2026-07-12', '2026-07-13', '2026-07-25'):
        m = np.load(OUT.parent / 'p3_optical' / f'mndwi_{d}.npy')
        clear[d] = np.isfinite(m)
    union = clear['2026-07-12'] | clear['2026-07-13'] | clear['2026-07-25']
    inter = clear['2026-07-12'] & clear['2026-07-13'] & clear['2026-07-25']
    print(f'  07-13 单期        观测 {share(clear["2026-07-13"], total):5.1f}%')
    print(f'  三期并集          观测 {share(union, total):5.1f}%  '
          f'-> 仍不可观测 {100-share(union, total):5.1f}% ({C.area_km2(~union, pix):.0f} km2)')
    print(f'  三期交集          观测 {share(inter, total):5.1f}%')

    print('\n  河漫滩（HAND<2m）内用三期并集:')
    low = hand < 2
    print(f'    仍不可观测 {share(~union, low):5.1f}%  ({C.area_km2(~union & low, pix):.0f} km2)')
    print(f'    已观测里洪水占 {share(flood, union):.2f}%')

    # how much unknown could hide: bound the answer
    obs_flood = C.area_km2(flood & clear['2026-07-13'], pix)
    unobs_low = C.area_km2(unobs & low, pix)
    print(f'\n=== 面积区间 ===')
    print(f'  已观测洪水            {obs_flood:.1f} km2')
    print(f'  若未观测区与已观测区同比例  {obs_flood * C.area_km2(~clear["2026-07-13"] & low, pix) / max(C.area_km2(clear["2026-07-13"] & low, pix), 1e-9):.1f} km2（外推，仅供参考）')
    print(f'  若未观测区全部被淹（荒谬上界）  {obs_flood + unobs_low:.1f} km2')

    summary = {'unobserved_pct_aoi': round(share(unobs, total), 2),
               'unobserved_pct_hand_lt2': round(share(unobs, low), 2),
               'observed_pct_union': round(share(union, total), 2),
               'unobserved_pct_union': round(100 - share(union, total), 2),
               'unobserved_hand_lt2_km2': round(C.area_km2(unobs & low, pix), 1),
               'unobserved_after_union_hand_lt2_km2': round(C.area_km2(~union & low, pix), 1)}
    (OUT / 'cloud_strata.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding='utf-8')


if __name__ == '__main__':
    main()

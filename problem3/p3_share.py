"""Problem 3: net water increment and area share, the two quantities the question asks for by name.

Candidate new area answers "how much water did we find". The question also asks for the *net*
increment, which is a different quantity: the change in total water between the before and after
dates, measured on the pixels both dates actually observed. Computing it on a common valid domain
matters, because a before/after difference taken over different footprints mixes cloud holes into
the answer.

Area share is reported against two denominators and both are named, because they answer different
questions:
  * share of the county (3,454.59 km2) -- how much of Hengzhou was inundated
  * share of the analysed rectangle (6,419.37 km2) -- how much of the scene was inundated

The 48.9% figure that has been quoted elsewhere is the GF-3B **swath coverage** of the county, not an
inundation share, and conflating the two is exactly the kind of unit error that survives a check.
"""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem1'))
import p3_common as C

P3 = ROOT / 'results'
OUT = P3 / 'p3_share'
OUT.mkdir(parents=True, exist_ok=True)
PX = 100.0 / 1e6


def main():
    pre = np.load(P3 / 'p3_optical' / 'mndwi_pre.npy')
    post = np.load(P3 / 'p3_optical' / 'mndwi_2026-07-13.npy')
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    optical_new = np.load(P3 / 'p3_flood' / 'flood_mask.npy')
    gf3 = np.load(P3 / 'p3_gf3_map' / 'new_water_gf3.npy')
    gf3_10 = np.repeat(np.repeat(gf3, 2, axis=0), 2, axis=1)[:county.shape[0], :county.shape[1]]

    # common valid domain: both dates observed the pixel (neither is cloud or nodata)
    both = np.isfinite(pre) & np.isfinite(post)
    w_pre = both & (pre > 0)
    w_post = both & (post > 0)
    a_pre = float(w_pre.sum() * PX)
    a_post = float(w_post.sum() * PX)
    net = a_post - a_pre
    print(f'共同有效域 {both.sum()*PX:,.2f} km2（两期都观测到）')
    print(f'  灾前水面 {a_pre:8.2f} km2')
    print(f'  灾后水面 {a_post:8.2f} km2')
    print(f'  净增量   {net:+8.2f} km2')
    print(f'  仅灾后新增 {float((w_post & ~w_pre).sum()*PX):8.2f} km2')
    print(f'  仅灾前消失 {float((w_pre & ~w_post).sum()*PX):8.2f} km2')
    print(f'  （灾前水面中被云遮的比例 {100*(np.isfinite(pre)&~both).sum()/max(np.isfinite(pre).sum(),1):.1f}%）')

    # channel coherence: net increment restricted to the county
    both_c = both & county
    net_c = float((w_post & both_c).sum() * PX) - float((w_pre & both_c).sum() * PX)
    print(f'\n县界内（同域）: 灾前 {float((w_pre&both_c).sum()*PX):.2f}  灾后 '
          f'{float((w_post&both_c).sum()*PX):.2f}  净增量 {net_c:+.2f} km2')

    # area shares against two named denominators
    county_km2 = float(county.sum() * PX)
    aoi_km2 = float(county.size * PX)
    # the GF-3 mask is on a 20 m grid: using the 10 m pixel area here understated it by 4x
    PX20 = 400.0 / 1e6
    sar_new = float(gf3.sum() * PX20)                   # 20 m mask, whole scene
    sar_new_c = float((gf3_10 & county).sum() * PX)
    opt_c = float((optical_new & county).sum() * PX)
    print(f'\n=== 面积占比（分母必须点明）===')
    rows = [
        ('GF-3 新增水 / 全县', sar_new_c, county_km2),
        ('GF-3 新增水 / 分析矩形', sar_new, aoi_km2),
        ('光学新增淹没 / 全县', opt_c, county_km2),
        ('净增量 / 全县（同域）', net_c, county_km2),
    ]
    for name, num, den in rows:
        print(f'  {name:26s} {num:8.2f} / {den:9.2f} = {100*num/den:5.3f}%')

    gf3_cover = 1689.92
    share = {
        'common_domain_km2': float(both.sum() * PX),
        'pre_water_km2': a_pre, 'post_water_km2': a_post,
        'net_increment_km2': net,
        'new_only_km2': float((w_post & ~w_pre).sum() * PX),
        'lost_only_km2': float((w_pre & ~w_post).sum() * PX),
        'net_increment_county_km2': net_c,
        'county_km2': county_km2, 'aoi_km2': aoi_km2,
        'shares': {name: round(100 * num / den, 3) for name, num, den in rows},
        'swath_coverage_pct_of_county': round(100 * gf3_cover / county_km2, 1),
        'warning': ('48.9% is GF-3B swath coverage of the county, not an inundation share; the two '
                    'were conflated in an earlier draft'),
        'definition': ('net increment = water area after minus water area before, on pixels observed '
                       'by both dates; it differs from the candidate new area, which comes from a '
                       'single-date threshold plus a permanent-water screen')}
    (OUT / 'share.json').write_text(json.dumps(share, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

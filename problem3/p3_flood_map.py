"""Problem 3 flood map for Hengzhou, optical-primary.

The Sentinel-1 series turned out to be blind to this event: inside the 22 km^2 water body that
MNDWI resolves cleanly (pre -0.46 -> event +0.48), VV stays within 0.4 dB of the surrounding
fields on every date, because the water sits under a rice canopy. So the flood is mapped from
MNDWI, and the industry default of thresholding SAR first would have found nothing here.

Pipeline, following the supporting-material approach rather than any single paper:

  1. water on the event date, from cloud-masked MNDWI;
  2. subtract water present in the pre-flood composite;
  3. exclude permanent water (JRC occurrence) and steep ground;
  4. drop specks, then check the result recedes over the three dates;
  5. report area with the projection's true pixel area, plus the area that clouds hid.

Unobserved is not the same as dry, which is the one point the GFM documentation insists on, so
cloud-blocked ground is counted and reported separately from "no flood".
"""
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

import p3_common as C

OUT = Path(__file__).resolve().parent / 'results' / 'p3_flood'
OUT.mkdir(parents=True, exist_ok=True)
EVENTS = ['2026-07-12', '2026-07-13', '2026-07-25']
PRIMARY = '2026-07-13'
THRESHOLDS = [0.0, 0.1, 0.2, 0.3]
MIN_PX = 10                    # 0.1 km^2 of specks removed
CLOUD_SCL = [0, 1, 3, 8, 9, 10]


def load(name):
    return np.load(OUT.parent / 'p3_optical' / name)


def clean(mask, min_px=MIN_PX):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask, 0
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_px
    return keep[lab], int(sizes.max()) if n else 0


def main():
    pix = C.pixel_area_by_row()
    slope = C.read_static('slope')
    hand = C.read_static('hand')
    occ = C.read_static('occ')
    wc = C.read_static('wc')

    pre = load('mndwi_pre.npy')
    obs_pre = np.isfinite(pre)
    perm = obs_pre & (occ > 50)
    steep = slope > 5.0

    grids = {}
    for d in EVENTS:
        grids[d] = load(f'mndwi_{d}.npy')

    aoi_km2 = C.area_km2(np.ones_like(pre, bool), pix)
    report = {'aoi_km2': round(aoi_km2, 1),
              'pre_observed_km2': round(C.area_km2(obs_pre, pix), 1),
              'pixel_area_m2': round(float(np.median(pix)), 3),
              'primary_date': PRIMARY, 'thresholds': {}}

    for thr in THRESHOLDS:
        row = {}
        for d in EVENTS:
            m = grids[d]
            obs = np.isfinite(m)
            water_now = obs & (m > thr)
            water_pre = obs_pre & (pre > thr)
            common = obs & obs_pre
            new = common & water_now & ~water_pre & ~perm & ~steep
            new_clean, biggest = clean(new)
            row[d] = {
                'observed_km2': round(C.area_km2(obs, pix), 1),
                'unobserved_km2': round(C.area_km2(~obs & np.ones_like(obs), pix), 1),
                'water_km2': round(C.area_km2(water_now, pix), 1),
                'new_raw_km2': round(C.area_km2(new, pix), 1),
                'new_clean_km2': round(C.area_km2(new_clean, pix), 1),
                'largest_blob_km2': round(biggest * float(np.median(pix)) / 1e6, 1),
                'new_share_of_aoi_pct': round(100 * new_clean.sum() / pre.size, 2),
            }
        report['thresholds'][str(thr)] = row

    # the map we stand behind
    thr = 0.0
    m = grids[PRIMARY]
    obs = np.isfinite(m)
    new = obs & obs_pre & (m > thr) & ~(pre > thr) & ~perm & ~steep
    flood, biggest = clean(new)

    # characterise it
    def band(lo, hi):
        sel = flood & (hand >= lo) & (hand < hi)
        return round(C.area_km2(sel, pix), 2)

    classes = {10: '树', 30: '草', 40: '农田', 50: '建成区', 60: '裸地', 80: '水体', 90: '湿地'}
    u, c = np.unique(wc[flood].astype(int), return_counts=True)
    comp = {classes.get(int(v), str(int(v))): round(100 * n / max(flood.sum(), 1), 1)
            for v, n in sorted(zip(u, c), key=lambda x: -x[1]) if n > 0}
    report['map'] = {
        'date': PRIMARY, 'threshold': thr,
        'area_km2': round(C.area_km2(flood, pix), 2),
        'share_of_aoi_pct': round(100 * C.area_km2(flood, pix) / aoi_km2, 2),
        'largest_blob_km2': round(biggest * float(np.median(pix)) / 1e6, 1),
        'hand_lt2_km2': band(0, 2), 'hand_2_5_km2': band(2, 5), 'hand_5_10_km2': band(5, 10),
        'hand_gt10_km2': round(C.area_km2(flood & (hand >= 10), pix), 2),
        'landcover_pct': comp,
        'excluded_permanent_water_km2': round(C.area_km2(new & perm & obs, pix), 1),
        'excluded_steep_km2': round(C.area_km2(new & steep & obs, pix), 1),
        'cloud_blocked_km2': round(C.area_km2(~obs, pix), 1),
    }

    # how much would each constraint take away, i.e. what do the constraints buy
    base = obs & obs_pre & (m > thr) & ~(pre > thr)
    a0 = C.area_km2(base, pix)
    s1 = base & ~perm
    a1 = C.area_km2(s1, pix)
    s2 = s1 & ~steep
    a2 = C.area_km2(s2, pix)
    a3 = C.area_km2(flood, pix)
    # sequential, so the three steps add up to the total change
    report['constraint_effect_km2'] = {
        'step0_raw_new_water': round(a0, 1),
        'step1_minus_permanent_water': round(a1, 1),
        'step2_minus_steep_ground': round(a2, 1),
        'step3_minus_specks': round(a3, 1),
        'lost_to_permanent_water': round(a0 - a1, 1),
        'lost_to_steep_ground': round(a1 - a2, 1),
        'lost_to_speckle_filter': round(a2 - a3, 1),
    }

    np.save(OUT / 'flood_mask.npy', flood)
    np.save(OUT / 'unobserved_mask.npy', ~obs)
    (OUT / 'results.json').write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                      encoding='utf-8')

    print(f"AOI {report['aoi_km2']:.0f} km2 | 像元 {report['pixel_area_m2']:.2f} m2")
    print('\n=== 敏感性：不同 MNDWI 阈值下的新增淹没 ===')
    print('  阈值   07-12(km2)  07-13(km2)  07-25(km2)   07-13 最大连通块')
    for t in THRESHOLDS:
        r = report['thresholds'][str(t)]
        print(f'  {t:4.1f}  {r["2026-07-12"]["new_clean_km2"]:10.1f}  '
              f'{r["2026-07-13"]["new_clean_km2"]:10.1f}  {r["2026-07-25"]["new_clean_km2"]:10.1f}'
              f'   {r["2026-07-13"]["largest_blob_km2"]:8.1f}')
    mm = report['map']
    print(f"\n=== 采用的地图（{mm['date']}, MNDWI>{mm['threshold']}）===")
    print(f"  淹没面积 {mm['area_km2']:.1f} km2，占 AOI {mm['share_of_aoi_pct']:.2f}%")
    print(f"  最大连通块 {mm['largest_blob_km2']:.1f} km2")
    print(f"  HAND 分布: <2m {mm['hand_lt2_km2']:.1f} | 2-5m {mm['hand_2_5_km2']:.1f} | "
          f"5-10m {mm['hand_5_10_km2']:.1f} | >10m {mm['hand_gt10_km2']:.1f} km2")
    print(f"  地物: {mm['landcover_pct']}")
    print(f"  云遮蔽 {mm['cloud_blocked_km2']:.0f} km2（不可观测，不等于无洪水）")
    print(f"  约束效果: {report['constraint_effect_km2']}")

    draw(pre, m, flood, ~obs)


def draw(pre, m, flood, cloud):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    step = 8
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))
    v = np.isfinite(pre)
    ax[0, 0].imshow(np.where(v, pre, np.nan)[::step, ::step], cmap='RdBu', vmin=-0.6, vmax=0.6)
    ax[0, 0].set_title('pre-flood MNDWI', fontsize=9)

    v2 = np.isfinite(m)
    ax[0, 1].imshow(np.where(v2, m, np.nan)[::step, ::step], cmap='RdBu', vmin=-0.6, vmax=0.6)
    ax[0, 1].set_title('2026-07-13 MNDWI', fontsize=9)

    ax[1, 0].imshow(flood[::step, ::step], cmap='Blues')
    ax[1, 0].set_title('new inundation (optical, terrain-constrained)', fontsize=9)

    ax[1, 1].imshow(cloud[::step, ::step], cmap='gray')
    ax[1, 1].set_title('unobserved (cloud / no coverage)', fontsize=9)

    for a in ax.ravel():
        a.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_flood_map.png', dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()

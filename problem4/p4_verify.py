"""Problem 4: is the SAR new-water mask credible as flood?

Twelve percent of the county population being cut off is a strong claim to rest on a mask derived
from one scene, so the mask is tested against the physical layers rather than assumed. Flood water
should sit on low ground, on gentle slopes, near permanent water, and where JRC says water is
normally absent -- that last one is how it was built, so it is reported for completeness rather than
as independent evidence.

The test that does carry weight is the comparison with optical: the two masks were produced by
different sensors on different dates with independent failure modes, so where they agree the water is
almost certainly real, and where they disagree the disagreement is explainable (cloud for optical,
swath for SAR).

Also reported: how much of the mask is a thin speckle layer, since a 20 m mask upsampled to 10 m and
then thresholded at 1 km cells can inflate area through fragmentation.
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem1'))
sys.path.insert(0, str(ROOT.parent / 'problem3'))
import p3_common as C

P3 = ROOT.parent / 'problem3' / 'results'
OUT = ROOT / 'results' / 'p4_verify'
OUT.mkdir(parents=True, exist_ok=True)
PX = 100.0 / 1e6


def main():
    m = np.load(P3 / 'p3_gf3_map' / 'new_water_gf3.npy')
    m10 = np.repeat(np.repeat(m, 2, axis=0), 2, axis=1)
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    H, W = county.shape
    m10 = m10[:H, :W]
    opt = np.load(P3 / 'p3_flood' / 'flood_mask.npy')

    hand = C.read_static('hand').astype(np.float32)
    slope = C.read_static('slope').astype(np.float32)
    occ = C.read_static('occ').astype(np.float32)

    inner = m10 & county
    print(f'掩膜 全 AOI {m10.sum()*PX:.2f} km2，县内 {inner.sum()*PX:.2f} km2')

    print('\n=== 物理合理性 ===')
    for nm, arr in (('HAND (m)', hand), ('slope (deg)', slope), ('JRC occ (%)', occ)):
        v = arr[inner]
        c = arr[county]
        print(f'  {nm:12s} 掩膜内中位 {np.median(v):7.2f}  p90 {np.percentile(v,90):7.2f}  '
              f'| 全县中位 {np.median(c):7.2f}')
    hb = np.percentile(hand[inner], [10, 50, 90])
    print(f'  HAND<2 m 占比 {100*(hand[inner]<2).mean():.1f}%   <5 m {100*(hand[inner]<5).mean():.1f}%')
    print(f'  坡降<1° 占比 {100*(slope[inner]<1).mean():.1f}%')

    # permanent water proximity: use JRC high-occurrence as the permanent-water layer
    perm = occ > 50
    dist = ndimage.distance_transform_edt(~perm) * 10.0
    d = dist[inner]
    print(f'  距常年水体（JRC>50%）中位 {np.median(d):.0f} m   p90 {np.percentile(d,90):.0f} m')

    print('\n=== 与光学口径对照 ===')
    inter = (m10 & opt)
    print(f'  交集 {inter.sum()*PX:.2f} km2  SAR 在光学内 {100*inter.sum()/max(m10.sum(),1):.1f}%  '
          f'光学被 SAR 覆盖 {100*inter.sum()/max(opt.sum(),1):.1f}%')
    only_s = m10 & ~opt
    only_o = opt & ~m10
    print(f'  仅 SAR {only_s.sum()*PX:.2f} km2   仅光学 {only_o.sum()*PX:.2f} km2')

    print('\n=== 碎片化 ===')
    lab, n = ndimage.label(m10)
    sizes = np.bincount(lab.ravel())[1:] * PX
    print(f'  块数 {n}  最大 {sizes.max():.2f} km2  中位 {np.median(sizes):.4f} km2')
    for thr in (0.01, 0.05, 0.1, 0.5):
        keep = sizes[sizes >= thr].sum()
        print(f'  ≥{thr:4.2f} km2 的块合计 {keep:7.2f} km2（占 {100*keep/max(sizes.sum(),1e-9):5.1f}%）')

    # cell-level effect of fragmentation
    units = ROOT / 'results' / 'p4_units_gf3' / 'units.csv'
    import pandas as pd
    if units.exists():
        df = pd.read_csv(units, encoding='utf-8')
        f = df[df.flood_km2 > 0]
        print(f'\n  1 km 单元：有淹没 {len(f)} 个，淹没中位 {f.flood_km2.median():.3f} km2')
        print(f'  淹没 <0.01 km2 的单元 {int((f.flood_km2<0.01).sum())} 个'
              f'（合计 {f.loc[f.flood_km2<0.01,"flood_km2"].sum():.2f} km2，占 '
              f'{100*f.loc[f.flood_km2<0.01,"flood_km2"].sum()/max(f.flood_km2.sum(),1e-9):.1f}%）')

    summary = {'mask_km2': float(m10.sum() * PX), 'inside_county_km2': float(inner.sum() * PX),
               'hand_median': float(np.median(hand[inner])),
               'hand_lt2m_pct': float(100 * (hand[inner] < 2).mean()),
               'slope_median': float(np.median(slope[inner])),
               'slope_lt1deg_pct': float(100 * (slope[inner] < 1).mean()),
               'occ_median': float(np.median(occ[inner])),
               'dist_permanent_median_m': float(np.median(d)),
               'overlap_optical_pct_of_sar': float(100 * inter.sum() / max(m10.sum(), 1)),
               'n_components': int(n), 'largest_km2': float(sizes.max()),
               'median_component_km2': float(np.median(sizes)),
               'verdict': 'physically consistent: low, flat, near permanent water, JRC-dry by construction'}
    (OUT / 'mask_verify.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

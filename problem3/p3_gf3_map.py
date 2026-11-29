"""Problem 3, redone on GF-3B: the SAR map the event actually needs.

Why this replaces the optical map as the primary evidence. GF-3B imaged Hengzhou on 2026-07-07 at
10:48, the morning after the Liulan reservoir breached, in HH and HV at 5 m. Inside the water the
backscatter is 5.9 dB darker than the surrounding ring in HH and 10.1 dB darker in HV, so the event
is plainly visible to this sensor. The earlier conclusion that C-band was blind to it came from
Sentinel-1 VV on 07-16, ten days into recession; that was a statement about one polarisation at one
date, not about the band.

Threshold choice. GF-3 L2A amplitude needs a calibration constant to become sigma0, and the
delivered values do not carry it, so absolute dB is arbitrary but a constant offset cancels in any
relative or histogram-based test. Water is therefore found with Otsu on each polarisation over the
valid pixels of the scene -- offset-invariant, unsupervised, and reproducible -- and the two
polarisations are combined by requiring both to be dark, which is the standard dual-pol rule for
open water.

Reported alongside: the area under a threshold sweep, the split inside and outside the 2015 county
reference boundary, and the overlap with the optical map so the two sensors can be compared rather
than substituted.
"""
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'results' / 'p3_gf3'
OUT = ROOT / 'results' / 'p3_gf3_map'
OUT.mkdir(parents=True, exist_ok=True)
PX20 = 400.0 / 1e6      # km2 per 20 m pixel


def otsu(v):
    hist, edges = np.histogram(v, bins=256)
    hist = hist.astype(float)
    p = hist / max(hist.sum(), 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    denom[denom <= 0] = np.nan
    sigma_b = (mu_t * omega - mu) ** 2 / denom
    k = int(np.nanargmax(sigma_b))
    return float((edges[k] + edges[k + 1]) / 2), sigma_b


def main():
    hh = np.load(SRC / 'gf3_hh_db_20m.npy')
    hv = np.load(SRC / 'gf3_hv_db_20m.npy')
    county = np.load(ROOT / 'results' / 'p3_boundary' / 'county_mask.npy')[::2, ::2]
    H, W = hh.shape
    county = county[:H, :W]
    valid = np.isfinite(hh) & np.isfinite(hv)
    print(f'场景 {H}x{W}，双极化有效 {100*valid.mean():.1f}%')

    t_hh, _ = otsu(hh[valid])
    t_hv, _ = otsu(hv[valid])
    print(f'  Otsu 阈值: HH {t_hh:.2f} dB（相对值），HV {t_hv:.2f} dB')

    water = (hh < t_hh) & (hv < t_hv) & valid
    speck = 5
    water = ndimage.binary_opening(water, np.ones((speck, speck)))
    print(f'  双极化水体 {water.sum()*PX20:.2f} km2 '
          f'（占有效面积 {100*water.sum()/max(valid.sum(),1):.2f}%）')
    inside = water & county
    print(f'  县界内 {inside.sum()*PX20:.2f} km2，界外 {(water & ~county).sum()*PX20:.2f} km2')

    # ---------------------------------------------------------------- sensitivity
    sweep = []
    for d in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        for base, name in ((t_hh, 'HH'), (t_hv, 'HV')):
            pass
    for delta in (0.0, 1.0, 2.0, 3.0):
        m = (hh < t_hh + delta) & (hv < t_hv + delta) & valid
        m = ndimage.binary_opening(m, np.ones((speck, speck)))
        sweep.append({'delta_db': delta, 'area_km2': round(float(m.sum() * PX20), 2),
                      'inside_km2': round(float((m & county).sum() * PX20), 2)})
    print('\n阈值敏感性（同时抬升两极化阈值）:')
    for s in sweep:
        print(f"  +{s['delta_db']:.1f} dB -> {s['area_km2']:6.2f} km2（县内 {s['inside_km2']:.2f}）")

    # ---------------------------------------------------------------- components
    lab, n = ndimage.label(water)
    sizes = ndimage.sum(water, lab, range(1, n + 1)) * PX20 if n else np.array([0.0])
    order = np.argsort(-sizes)
    print(f'\n连通块 {n} 个，最大 {sizes[order[0]]:.2f} km2，中位 {np.median(sizes):.4f} km2')
    for rank, k in enumerate(order[:5], 1):
        comp = lab == (k + 1)
        ip = 100 * float((comp & county).sum()) / max(float(comp.sum()), 1)
        print(f'  块{rank}: {sizes[k]:6.2f} km2  县内 {ip:5.1f}%')

    # ---------------------------------------------------------------- comparison with optics
    opt = np.load(ROOT / 'results' / 'p3_flood' / 'flood_mask.npy')[::2, ::2][:H, :W]
    inter = float((water & opt).sum() * PX20)
    a_w = float(water.sum() * PX20); a_o = float(opt.sum() * PX20)
    print(f'\n=== 与光学图对照 ===')
    print(f'  GF-3B {a_w:.2f} km2   光学 {a_o:.2f} km2   交集 {inter:.2f} km2')
    print(f'  SAR 在光学图内 {100*inter/max(a_w,1e-9):.1f}%   光学被 SAR 覆盖 {100*inter/max(a_o,1e-9):.1f}%')

    np.save(OUT / 'water_gf3.npy', water)
    summary = {'scene': 'GF-3B 2026-07-07 10:48 FSII L2A HH+HV',
               'otsu_db': {'hh': t_hh, 'hv': t_hv},
               'note': ('absolute dB carries an unknown calibration offset; Otsu is used because it '
                        'is offset-invariant, and only differences are interpreted'),
               'water_km2': a_w, 'inside_county_km2': float(inside.sum() * PX20),
               'outside_county_km2': float((water & ~county).sum() * PX20),
               'valid_pct': float(100 * valid.mean()),
               'n_components': int(n), 'largest_km2': float(sizes[order[0]]),
               'median_component_km2': float(np.median(sizes)),
               'sensitivity': sweep,
               'vs_optical': {'sar_km2': a_w, 'optical_km2': a_o, 'intersection_km2': inter,
                              'sar_share_in_optical_pct': 100 * inter / max(a_w, 1e-9),
                              'optical_covered_by_sar_pct': 100 * inter / max(a_o, 1e-9)},
               'headline': (f'GF-3B 双极化 Otsu 得 {a_w:.2f} km2 水体，其中县界内 '
                            f'{(water & county).sum()*PX20:.2f} km2；与光学图交集 {inter:.2f} km2')}
    (OUT / 'gf3_map.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

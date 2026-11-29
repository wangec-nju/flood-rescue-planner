"""Is the July water a flood, or paddy irrigation?

Two discriminators, both computable from data already on disk:

  CONNECTIVITY. Flood water spills out of the channel, so it must be contiguous with water that
  exists all year. Paddy water is held in bunded fields and only reaches the river through
  canals, so it should be isolated. Seeding on the JRC water-occurrence layer (an independent
  1984-2021 record of where water normally is) and checking which flood components touch it
  separates the two.

  SHAPE. A flood body is a few large irregular blobs. Irrigated fields are many small patches of
  similar size. The component size distribution therefore says which one this is.

Neither test alone is conclusive -- a bunded field adjacent to a canal that the JRC layer does
not resolve could look connected -- but together they are the best available evidence, and both
are independent of the MNDWI threshold.
"""
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

import p3_common as C

OUT = Path(__file__).resolve().parent / 'results' / 'p3_shape'
OUT.mkdir(parents=True, exist_ok=True)
PX10 = 100.0 / 1e6


def main():
    flood = np.load(Path(__file__).resolve().parent / 'results' / 'p3_flood' / 'flood_mask.npy')
    pix = C.pixel_area_by_row()
    occ = C.read_static('occ')
    hand = C.read_static('hand')

    total_km2 = float(flood.sum()) * float(np.median(pix)) / 1e6
    print(f'淹没图 {total_km2:.1f} km2, {flood.sum()} 像元', flush=True)

    # ---------------------------------------------------------------- shape
    lab, n = ndimage.label(flood)
    sizes = ndimage.sum(flood, lab, range(1, n + 1)) * float(np.median(pix)) / 1e6
    order = np.argsort(-sizes)
    print(f'\n=== 形状：连通块 {n} 个 ===')
    print('  最大 10 块 (km2): ' + ', '.join(f'{sizes[i]:.2f}' for i in order[:10]))
    for thr in (10, 1, 0.1, 0.01):
        share = 100 * sizes[sizes >= thr].sum() / total_km2
        print(f'  >= {thr:5.2f} km2 的块: {int((sizes >= thr).sum()):5d} 个, 占面积 {share:5.1f}%')
    print(f'  中位块大小 {np.median(sizes):.4f} km2')
    big = sizes[order[0]]
    print(f'  最大块占全部 {100*big/total_km2:.1f}%')

    # ---------------------------------------------------------------- connectivity
    print('\n=== 连通性：以 JRC 常年水体为种子 ===')
    conn = {}
    for occ_thr in (10, 30, 50):
        seed = occ > occ_thr
        seed_km2 = float(seed.sum()) * float(np.median(pix)) / 1e6
        full_lab, fn = ndimage.label(flood | seed)
        has_seed = np.zeros(fn + 1, bool)
        ids = np.unique(full_lab[seed])
        has_seed[ids] = True
        has_seed[0] = False
        attached = has_seed[full_lab] & flood
        frac = 100 * float(attached.sum()) / max(float(flood.sum()), 1)
        conn[f'occ>{occ_thr}'] = {'seed_km2': round(seed_km2, 1),
                                  'flood_attached_pct': round(frac, 1),
                                  'flood_attached_km2': round(attached.sum() * float(np.median(pix)) / 1e6, 1)}
        print(f'  occ>{occ_thr:2d}: 种子 {seed_km2:7.1f} km2  ->  淹没中与河道连通 {frac:5.1f}% '
              f'({attached.sum()*float(np.median(pix))/1e6:5.1f} km2)')

    # ---------------------------------------------------------------- distance
    print('\n=== 距常年水体的距离（洪水应紧邻河道）===')
    seed = occ > 30
    dist = ndimage.distance_transform_edt(~seed) * 10.0      # metres
    d_flood = dist[flood]
    plain = C.terrain_masks()['plain'] & np.isfinite(hand)
    d_bg = dist[plain & ~flood]
    print(f'  淹没区内  中位 {np.median(d_flood):7.0f} m   p90 {np.percentile(d_flood,90):7.0f} m')
    print(f'  河漫滩背景 中位 {np.median(d_bg):7.0f} m   p90 {np.percentile(d_bg,90):7.0f} m')
    for lim in (100, 500, 2000):
        f_in = 100 * float((d_flood <= lim).mean())
        b_in = 100 * float((d_bg <= lim).mean())
        print(f'  <= {lim:4d} m: 淹没 {f_in:5.1f}%  背景 {b_in:5.1f}%  (富集 {f_in/max(b_in,1e-9):4.1f}x)')

    # ---------------------------------------------------------------- verdict support
    summary = {'flood_km2': round(total_km2, 1), 'n_components': int(n),
               'largest_km2': round(float(big), 2),
               'largest_share_pct': round(100 * float(big) / total_km2, 1),
               'median_component_km2': round(float(np.median(sizes)), 4),
               'components_ge_1km2': int((sizes >= 1).sum()),
               'connectivity': conn,
               'distance': {'flood_median_m': round(float(np.median(d_flood)), 0),
                            'background_median_m': round(float(np.median(d_bg)), 0),
                            'flood_share_within_500m_pct': round(100 * float((d_flood <= 500).mean()), 1),
                            'background_share_within_500m_pct': round(100 * float((d_bg <= 500).mean()), 1)}}
    (OUT / 'shape_connectivity.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

"""Problem 3: apply the trained 24-channel model to Hengzhou -- the transfer the notes demand.

This is what the earlier Hengzhou work did not have: an actual model output rather than a
threshold. The transfer rule follows from what is comparable between the domains, measured
rather than assumed:

  live      pre and post Sentinel-1 VV/VH (both stored as (dB+35)*5, verified to be within
            ~2 dB between domains and with the same ~6 dB VV-VH offset), their difference, and
            the ten geographic priors (occurrence, slope, HAND, relative elevation, WorldCover
            one-hot), which are the same physical quantities on both sides;
  zeroed    GF-3, which Hengzhou does not have, and the optical channels, because the attachment
            stores per-band stretched display values and the stretch is not invertible -- feeding
            Hengzhou reflectance into channels trained on display values would be nonsense.

Zeroing is exactly the condition the model was trained under (modality dropout), and q2_unet24.py
already reports the in-domain cost of that condition, so the transfer can be judged before it is
trusted.

Pre-flood date 2026-07-04 and post 2026-07-16, the same pair the upstream Hengzhou pipeline used.
Pixel area is the measured 99.996 m2, not a nominal 100.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem1'))     # unet_model.py lives there

import p3_common as C
from unet_model import UNet

DST = ROOT / 'results' / 'p3_transfer'
DST.mkdir(parents=True, exist_ok=True)
M24 = ROOT.parent / 'problem1' / 'results' / 'q2_unet24'
TILE = 256
PRE, POST = '2026-07-04', '2026-07-16'
THR = 0.5


def main():
    ids = json.loads((M24 / 'ids.json').read_text())
    meta = json.loads((M24 / 'results.json').read_text()) if (M24 / 'results.json').exists() else {}
    print(f'模型折数 {len(list(M24.glob("model_fold*.pt")))}，通道协议见 results.json', flush=True)

    # ---------------------------------------------------------------- static + S1 on the 10 m grid
    print('载入横州静态层与 S1 ...', flush=True)
    occ = C.read_static('occ').astype(np.float32)
    slope = C.read_static('slope').astype(np.float32)
    hand = C.read_static('hand').astype(np.float32)
    dem = C.read_static('dem').astype(np.float32)
    wc = C.read_static('wc').astype(np.int16)
    H, W = dem.shape
    pre_vv = C.read_s1(PRE, 'vv').astype(np.float32)
    pre_vh = C.read_s1(PRE, 'vh').astype(np.float32)
    post_vv = C.read_s1(POST, 'vv').astype(np.float32)
    post_vh = C.read_s1(POST, 'vh').astype(np.float32)
    print(f'  网格 {H}x{W}', flush=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = []
    for p in sorted(M24.glob('model_fold*.pt')):
        m = UNet(cin=24, base=48, depth=4).to(dev)
        sd = torch.load(p, map_location=dev, weights_only=True)
        m.load_state_dict({k: v.float() for k, v in sd.items()})
        m.eval()
        models.append(m)
    print(f'  载入 {len(models)} 个折模型', flush=True)

    per_model_area = [0] * len(models)
    ny, nx = int(np.ceil(H / TILE)), int(np.ceil(W / TILE))
    prob = np.zeros((H, W), np.float32)
    t0 = time.time()
    zero = list(range(0, 6)) + [10, 11]

    for iy in range(ny):
        for ix in range(nx):
            y0, x0 = iy * TILE, ix * TILE
            y1, x1 = min(y0 + TILE, H), min(x0 + TILE, W)
            hh, ww = y1 - y0, x1 - x0
            if hh < 8 or ww < 8:
                continue
            patch = np.zeros((24, TILE, TILE), np.float32)
            sl = (slice(y0, y1), slice(x0, x1))

            def put(ch, arr):
                patch[ch, :hh, :ww] = arr[sl]

            put(6, pre_vv); put(7, pre_vh); put(8, post_vv); put(9, post_vh)
            put(12, occ); put(13, slope); put(14, hand)
            d = dem[sl]
            valid = np.isfinite(d)
            floor = float(np.nanpercentile(d[valid], 2)) if valid.any() else 0.0
            put(15, dem - floor)
            for ch, cls in ((16, 10), (17, 30), (18, 40), (19, 50), (20, 80), (21, 90)):
                patch[ch, :hh, :ww] = (wc[sl] == cls).astype(np.float32)   # 已在切片上，不能再 put
            put(22, post_vv - pre_vv)
            put(23, post_vh - pre_vh)
            patch[zero] = 0.0
            patch = np.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)

            x = torch.as_tensor(patch[None]).to(dev)
            with torch.no_grad():
                acc = None
                for mi, m in enumerate(models):
                    p = torch.sigmoid(m(x)[:, 0]).float().cpu().numpy()
                    per_model_area[mi] += int((p[0, :hh, :ww] >= THR).sum())
                    acc = p if acc is None else acc + p
                acc /= len(models)
            prob[y0:y1, x0:x1] = acc[0, :hh, :ww]
        if iy % 5 == 0:
            print(f'  行 {iy+1}/{ny}，{time.time()-t0:.0f}s', flush=True)

    np.save(DST / 'prob_hengzhou.npy', prob)
    print(f'推理完成 {time.time()-t0:.0f}s', flush=True)

    # ---------------------------------------------------------------- area
    pix = C.pixel_area_by_row()
    mask = prob >= THR
    area = float((mask * pix[:, None]).sum()) / 1e6
    print(f'\n=== 横州迁移结果（阈值 {THR}）===')
    print(f'  淹没面积 {area:.2f} km2   ({100*area/6419.37:.2f}% of AOI)')
    print(f'  概率分位 p50 {np.median(prob):.3f}  p95 {np.percentile(prob,95):.3f}  '
          f'p99 {np.percentile(prob,99):.3f}')

    pm_km2 = [float(n) * float(np.median(pix)) / 1e6 for n in per_model_area]
    print(f'  逐模型面积: ' + ', '.join(f'{x:.2f}' for x in pm_km2) +
          f'  (极差 {max(pm_km2)-min(pm_km2):.2f} km2)' if pm_km2 else '')

    # connected components
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, lab, range(1, n + 1)) * float(np.median(pix)) / 1e6
        order = np.argsort(-sizes)
        print(f'  连通块 {n} 个，最大 {sizes[order[0]]:.2f} km2，'
              f'中位 {np.median(sizes):.4f} km2')
        print(f'  ≥1 km2 的块 {int((sizes>=1).sum())} 个，占 {100*sizes[sizes>=1].sum()/max(area,1e-9):.1f}%')

    # ---------------------------------------------------------------- comparison with the threshold map
    flood_path = ROOT / 'results' / 'p3_flood' / 'flood_mask.npy'
    if flood_path.exists():
        old = np.load(flood_path)
        inter = float((mask & old).sum() * np.median(pix)) / 1e6
        a_old = float(old.sum() * np.median(pix)) / 1e6
        print(f'\n=== 与阈值法对照 ===')
        print(f'  阈值法 {a_old:.2f} km2   模型 {area:.2f} km2   交集 {inter:.2f} km2')
        print(f'  模型落在阈值图内 {100*inter/max(area,1e-9):.1f}%   '
              f'阈值图被模型覆盖 {100*inter/max(a_old,1e-9):.1f}%')

    summary = {'threshold': THR, 'area_km2': area, 'aoi_km2': 6419.3724,
               'pct_of_aoi': 100 * area / 6419.3724,
               'n_components': int(n),
               'prob_percentiles': {str(q): float(np.percentile(prob, q)) for q in (50, 90, 95, 99)},
               'dates': {'pre': PRE, 'post': POST},
               'live_channels': ['S1pre VV/VH', 'S1post VV/VH', 'diff VV/VH',
                                 'occ', 'slope', 'hand', 'rel_elev', 'wc one-hot x6'],
               'zeroed_channels': ['optical B2/B3/B4/B8/NDVI/NDWI', 'GF-3 raw/Lee'],
               'per_model_area_km2': pm_km2,
               'per_model_spread_km2': (max(pm_km2) - min(pm_km2)) if pm_km2 else None,
               'note': 'zeroing is the training condition (modality dropout), not an assumption; '
                       'per-model areas are reported because the folds disagree sharply'}
    if flood_path.exists():
        summary['vs_threshold'] = {'threshold_km2': a_old, 'intersection_km2': inter,
                                   'model_share_in_threshold_pct': 100 * inter / max(area, 1e-9),
                                   'threshold_covered_pct': 100 * inter / max(a_old, 1e-9)}
    (DST / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    print(f'\n写入 {DST}')


if __name__ == '__main__':
    main()

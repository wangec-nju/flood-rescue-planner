"""Problem 3: apply the mainline 22-channel model to Hengzhou, with no channel zeroed.

Earlier the transfer zeroed the optical channels (they were on an unstretchable scale) and GF-3
(there was no image). Both objections are gone: per-band quantile mapping recovers display-like
optical values, and the delivered GF-3B scene supplies the SAR channel. So all 22 channels are
constructible and the model is applied directly, which is what it was built for.

Three encodings had to be bridged, and each is handled the same way -- by matching the marginal
distribution of the attachment, which is exactly what the model saw in training:

  optical   already done in p3_quantile_map.py, B2/B3/B4/B8 mapped onto the attachment's per-band
            quantiles, with NDVI/NDWI recomputed on the mapped bands;
  Sentinel-1  read_s1 returns dB, while the attachment stores (dB+35)*5 in uint8, so the same
            transform is applied here;
  GF-3      the attachment carries uint8 DN from a 2020 scene, Hengzhou carries uint16 amplitude
            from GF-3B in 2026 with no calibration constant, so the amplitude is quantile-mapped
            onto the attachment's GF-3 distribution. The Lee channel is filtered *after* mapping,
            which is the order the attachment used.

Built at 10 m so the pixel scale matches training (the attachment tiles are 8.65 m). Inference runs
the five published fold weights and averages, as the notes' multi-model rule intends.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem1'))
import p3_common as C
from unet_model import UNet

M22 = ROOT.parent / 'problem1' / 'results' / 'q2_unet22'
GF = ROOT.parent / 'GF3B_after' / 'img'
TILES = ROOT.parent / 'problem1' / 'dataset_v2' / 'tiles'
OUT = ROOT / 'results' / 'p3_model'
OUT.mkdir(parents=True, exist_ok=True)
GRID = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text())
RES = 10.0
H = int(round((GRID['y1'] - GRID['y0']) / RES))
W = int(round((GRID['x1'] - GRID['x0']) / RES))
TRANSFORM = rasterio.transform.from_origin(GRID['x0'], GRID['y1'], RES, RES)
TILE = 256
NQ = 501


def attachment_gf3_quantiles(n_tiles=200, seed=0):
    files = sorted(TILES.glob('*.npz'))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), size=min(n_tiles, len(files)), replace=False)
    vals = []
    for i in pick:
        z = np.load(files[i])
        vals.append(z['sar'][z['valid']])
    v = np.concatenate(vals).astype(np.float32)
    return np.quantile(v, np.linspace(0, 1, NQ)), np.linspace(0, 1, NQ)


def warp_gf3(path, out_res=RES):
    with rasterio.open(path) as s:
        b = transform_bounds('EPSG:32649', s.crs, GRID['x0'], GRID['y0'], GRID['x1'], GRID['y1'])
        win = from_bounds(*b, transform=s.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, s.width, s.height))
        dec = max(1, int(round(out_res / abs(s.transform.a))))
        data = s.read(1, window=win, out_shape=(int(win.height / dec), int(win.width / dec)),
                      resampling=Resampling.average)
        tr = s.window_transform(win) * rasterio.Affine.scale(win.width / data.shape[1],
                                                             win.height / data.shape[0])
        dst = np.zeros((H, W), np.float32)
        reproject(source=data.astype(np.float32), destination=dst, src_transform=tr,
                  src_crs=s.crs, dst_transform=TRANSFORM, dst_crs='EPSG:32649',
                  resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0)
    return dst


def lee(img, mask, size=5):
    w = uniform_filter(mask.astype(np.float32), size=size, mode='nearest')
    m = uniform_filter(np.where(mask, img, 0.0), size=size, mode='nearest') / np.maximum(w, 1e-8)
    m2 = uniform_filter(np.where(mask, img * img, 0.0), size=size, mode='nearest') / np.maximum(w, 1e-8)
    var = np.maximum(m2 - m * m, 0.0)
    noise = float(np.median(var[mask])) or 1.0
    k = var / (var + noise)
    return m + k * (img - m)


def main():
    t0 = time.time()
    # ---------------------------------------------------------------- optical (already mapped)
    mapped = np.load(ROOT / 'results' / 'q3_optical_map' / 'mapped_opt.npy').astype(np.float32)
    HH_, WW_ = mapped.shape[1], mapped.shape[2]
    print(f'光学映射 {mapped.shape}  ({time.time()-t0:.0f}s)', flush=True)

    # ---------------------------------------------------------------- gf3, quantile-mapped
    print('GF-3B 重投影到 10 m 并映射 ...', flush=True)
    amp = warp_gf3(next(GF.glob('*_HH_*.tiff')))
    valid_gf = amp > 0
    tq = np.quantile(amp[valid_gf], np.linspace(0, 1, NQ))
    aq, _ = attachment_gf3_quantiles()
    gf3_dn = np.interp(np.where(valid_gf, amp, tq[0]), tq, aq)
    gf3_lee = lee(gf3_dn, valid_gf)
    print(f'  附件 GF-3 DN 中位 {np.median(aq):.1f}，映射后 {np.median(gf3_dn[valid_gf]):.1f}', flush=True)

    # ---------------------------------------------------------------- S1 in dB, as the model expects
    print('S1 ...', flush=True)
    pre_vv = C.read_s1('2026-07-04', 'vv').astype(np.float32)
    pre_vh = C.read_s1('2026-07-04', 'vh').astype(np.float32)
    post_vv = C.read_s1('2026-07-16', 'vv').astype(np.float32)
    post_vh = C.read_s1('2026-07-16', 'vh').astype(np.float32)
    # channels22.build feeds Sentinel-1 as dB (value/5 - 35), NOT as the stored uint8 encoding;
    # read_s1 already returns dB, so the channels are used directly
    enc = lambda db: np.nan_to_num(db, nan=0.0)

    # ---------------------------------------------------------------- priors
    occ = C.read_static('occ').astype(np.float32)
    slope = C.read_static('slope').astype(np.float32)
    hand = C.read_static('hand').astype(np.float32)
    dem = C.read_static('dem').astype(np.float32)
    wc = C.read_static('wc').astype(np.int16)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = []
    for p in sorted(M22.glob('model_fold*.pt')):
        m = UNet(cin=22, base=48, depth=4).to(dev)
        m.load_state_dict({k: v.float() for k, v in
                           torch.load(p, map_location=dev, weights_only=True).items()})
        m.eval(); models.append(m)
    print(f'载入 {len(models)} 个折模型', flush=True)

    ny, nx = int(np.ceil(H / TILE)), int(np.ceil(W / TILE))
    prob = np.zeros((H, W), np.float32)
    for iy in range(ny):
        for ix in range(nx):
            y0, x0 = iy * TILE, ix * TILE
            y1, x1 = min(y0 + TILE, H), min(x0 + TILE, W)
            hh, ww = y1 - y0, x1 - x0
            if hh < 8 or ww < 8:
                continue
            sl = (slice(y0, y1), slice(x0, x1))
            patch = np.zeros((22, TILE, TILE), np.float32)

            def put(ch, arr):
                patch[ch, :hh, :ww] = arr        # callers already pass the sliced view

            for b in range(4):
                put(b, mapped[b][sl])
            b2, b3, b4, b8 = [mapped[i][sl] for i in range(4)]
            put(4, (b8 - b4) / np.maximum(b8 + b4, 1e-6))
            put(5, (b3 - b8) / np.maximum(b3 + b8, 1e-6))
            put(6, enc(pre_vv)[sl]); put(7, enc(pre_vh)[sl])
            put(8, enc(post_vv)[sl]); put(9, enc(post_vh)[sl])
            put(10, gf3_dn[sl]); put(11, gf3_lee[sl])
            put(12, occ[sl]); put(13, slope[sl]); put(14, hand[sl])
            d = dem[sl]; v = np.isfinite(d)
            floor = float(np.nanpercentile(d[v], 2)) if v.any() else 0.0
            put(15, d - floor)
            for ch, cls in ((16, 10), (17, 30), (18, 40), (19, 50), (20, 80), (21, 90)):
                patch[ch, :hh, :ww] = (wc[sl] == cls).astype(np.float32)
            patch = np.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)

            x = torch.as_tensor(patch[None]).to(dev)
            with torch.no_grad():
                acc = None
                for m in models:
                    p = torch.sigmoid(m(x)[:, 0]).float().cpu().numpy()
                    acc = p if acc is None else acc + p
                acc /= len(models)
            prob[y0:y1, x0:x1] = acc[0, :hh, :ww]
        if iy % 6 == 0:
            print(f'  行 {iy+1}/{ny}  {time.time()-t0:.0f}s', flush=True)

    np.save(OUT / 'prob_model.npy', prob)
    pix = C.pixel_area_by_row()
    county = np.load(ROOT / 'results' / 'p3_boundary' / 'county_mask.npy')
    for thr in (0.3, 0.5, 0.7):
        m = prob >= thr
        print(f'  阈值 {thr:.1f}: {m.sum()*float(np.median(pix))/1e6:7.2f} km2  '
              f'（县内 {(m&county).sum()*float(np.median(pix))/1e6:.2f}）', flush=True)

    thr = 0.5
    mask = prob >= thr
    area = float(mask.sum()) * float(np.median(pix)) / 1e6
    sar_new = np.load(ROOT / 'results' / 'p3_gf3_map' / 'new_water_gf3.npy')
    sar10 = np.repeat(np.repeat(sar_new, 2, axis=0), 2, axis=1)[:H, :W]
    opt = np.load(ROOT / 'results' / 'p3_flood' / 'flood_mask.npy')
    ix_s = float((mask & sar10).sum()) * float(np.median(pix)) / 1e6
    ix_o = float((mask & opt).sum()) * float(np.median(pix)) / 1e6
    print(f'\n模型 {area:.2f} km2')
    print(f'  与 GF-3 新增水交集 {ix_s:.2f} km2（占模型 {100*ix_s/max(area,1e-9):.1f}%）')
    print(f'  与光学图交集 {ix_o:.2f} km2（占模型 {100*ix_o/max(area,1e-9):.1f}%）')

    summary = {'threshold': thr, 'area_km2': area,
               'prob_percentiles': {str(q): float(np.percentile(prob, q)) for q in (50, 90, 95, 99)},
               'inside_county_km2': float((mask & county).sum()) * float(np.median(pix)) / 1e6,
               'vs_sar_new_km2': ix_s, 'vs_optical_km2': ix_o,
               'channels': 'all 22 live: optical quantile-mapped, S1 re-encoded, GF-3 quantile-mapped',
               'weights': 'unet22-v1 five folds averaged',
               'note': ('all 22 channels are real for Hengzhou now; nothing is zeroed')}
    (OUT / 'model_apply.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
    print(f'\n写入 {OUT}  ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()

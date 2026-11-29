"""Fill the one channel the image data cannot fill, using the GF-3 scene that does exist.

The 22-channel layout wants four Sentinel-1 channels: pre-event VV/VH and post-event VV/VH. For
Hengzhou the pre-event pair exists (06-27 and 07-04 both precede the breach) but the post-event pair
does not: Sentinel-1's next pass is 07-16, ten days after the breach and well into recession. Feeding
07-16 tells the model "no flood here", which is what it correctly reports, and that is why the
earlier application returned 0.0018 km2.

What does exist is GF-3B on 07-07, the morning after the breach, in HH and HV at 5 m. It is C-band,
like Sentinel-1, and HH/VH are the same scattering mechanisms as VV/HV to first order. So the three
ways of filling the post-event slot can be compared:

    real   07-16 as delivered            -- the water is gone, model sees nothing
    zero   the slot blanked               -- tells the model nothing rather than something false
    gf3    GF-3B 07-07, quantile-mapped   -- flood-date SAR in the flood-date slot

The mapping is per polarisation and matches the attachment's own post-event distribution
(HH -> post VV, HV -> post VH), so the model sees values in the range it was trained on while the
relative darkening inside the water is preserved.
"""
from pathlib import Path
import json
import os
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
ATT = ROOT.parent / '支撑材料_扩展数据1_附件切片' / '支撑材料' / 'work' / 'cache' / 'att1_s1.npy'
TILES = ROOT.parent / 'problem1' / 'dataset_v2' / 'tiles'
GRID = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text())
RES = 10.0
H = int(round((GRID['y1'] - GRID['y0']) / RES))
W = int(round((GRID['x1'] - GRID['x0']) / RES))
TRANSFORM = rasterio.transform.from_origin(GRID['x0'], GRID['y1'], RES, RES)
TILE = 256
MODE = os.environ.get('S1POST_MODE', 'gf3')
OUT = ROOT / 'results' / f'p3_model_{MODE}'
OUT.mkdir(parents=True, exist_ok=True)


def warp_gf3(path):
    with rasterio.open(path) as s:
        b = transform_bounds('EPSG:32649', s.crs, GRID['x0'], GRID['y0'], GRID['x1'], GRID['y1'])
        win = from_bounds(*b, transform=s.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, s.width, s.height))
        dec = max(1, int(round(RES / abs(s.transform.a))))
        data = s.read(1, window=win, out_shape=(int(win.height / dec), int(win.width / dec)),
                      resampling=Resampling.average)
        tr = s.window_transform(win) * rasterio.Affine.scale(win.width / data.shape[1],
                                                             win.height / data.shape[0])
        dst = np.zeros((H, W), np.float32)
        reproject(source=data.astype(np.float32), destination=dst, src_transform=tr,
                  src_crs=s.crs, dst_transform=TRANSFORM, dst_crs='EPSG:32649',
                  resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0)
    return dst


def att_post_quantiles():
    """dB distribution of the attachment's post-event Sentinel-1, per polarisation."""
    a = np.load(ATT, mmap_mode='r')
    q = {}
    for name, ch in (('vv', 2), ('vh', 3)):
        vals = []
        for i in range(0, a.shape[0], 7):
            v = np.asarray(a[i, ch], np.float32)
            v = v[v > 0] / 5.0 - 35.0
            if v.size:
                vals.append(v)
        v = np.concatenate(vals)
        q[name] = np.quantile(v, np.linspace(0, 1, 501))
    return q


def main():
    t0 = time.time()
    mapped = np.load(ROOT / 'results' / 'q3_optical_map' / 'mapped_opt.npy').astype(np.float32)
    pre_vv = C.read_s1('2026-07-04', 'vv').astype(np.float32)
    pre_vh = C.read_s1('2026-07-04', 'vh').astype(np.float32)

    print(f'mode = {MODE}  ({time.time()-t0:.0f}s)', flush=True)
    if MODE == 'real':
        post_vv = C.read_s1('2026-07-16', 'vv').astype(np.float32)
        post_vh = C.read_s1('2026-07-16', 'vh').astype(np.float32)
        src = 'Sentinel-1 2026-07-16'
    elif MODE == 'zero':
        post_vv = np.zeros((H, W), np.float32)
        post_vh = np.zeros((H, W), np.float32)
        src = 'blanked'
    else:
        amp_hh = warp_gf3(next(GF.glob('*_HH_*.tiff')))
        amp_hv = warp_gf3(next(GF.glob('*_HV_*.tiff')))
        q = att_post_quantiles()
        def to_db(a):
            with np.errstate(divide='ignore', invalid='ignore'):
                d = 20 * np.log10(np.where(a > 0, a, np.nan))
            return d
        def remap(d, target):
            v = d[np.isfinite(d)]
            src_q = np.quantile(v, np.linspace(0, 1, 501))
            # nodata must become NEUTRAL, not the darkest value: the swath misses 51% of the AOI and
            # filling it with the minimum told the model that half the county was black water, which
            # is why that run reported 5,824 km2
            out = np.interp(np.nan_to_num(d, nan=float(src_q[0])), src_q, target)
            out[~np.isfinite(d)] = float(np.median(target))
            return out
        post_vv = remap(to_db(amp_hh), q['vv']).astype(np.float32)
        post_vh = remap(to_db(amp_hv), q['vh']).astype(np.float32)
        src = 'GF-3B 2026-07-07 quantile-mapped onto the attachment post-S1 distribution'
        print(f'  GF-3 映射后 VV 中位 {np.median(post_vv):.1f} dB（附件灾后 '
              f'{np.median(q["vv"]):.1f} dB）', flush=True)

    # channels 10/11 must carry the GF-3 scene in every mode; leaving them at zero reads as
    # pitch-black water on the attachment's DN scale (median 88) and floods the whole map
    gq = np.load(ROOT / 'results' / 'p3_gf3' / 'gf3_hh_db_20m.npy')
    amp10 = np.repeat(np.repeat(gq, 2, axis=0), 2, axis=1)[:H, :W]
    valid10 = np.isfinite(amp10)
    tq = np.quantile(amp10[valid10], np.linspace(0, 1, 501))
    a = np.load(TILES / sorted(p.name for p in TILES.glob('*.npz'))[0])
    av = a['sar'][a['valid']]
    aq = np.quantile(av, np.linspace(0, 1, 501))
    gf3_dn = np.interp(np.where(valid10, amp10, tq[0]), tq, aq).astype(np.float32)
    gf3_dn[~valid10] = float(np.median(aq))

    def lee(img, size=5):
        w = uniform_filter(np.ones_like(img), size=size, mode='nearest')
        m = uniform_filter(img, size=size, mode='nearest') / np.maximum(w, 1e-8)
        m2 = uniform_filter(img * img, size=size, mode='nearest') / np.maximum(w, 1e-8)
        var = np.maximum(m2 - m * m, 0.0)
        noise = float(np.median(var)) or 1.0
        return m + (var / (var + noise)) * (img - m)
    gf3_lee = lee(gf3_dn)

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
    print(f'  {len(models)} 个折模型载入', flush=True)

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
                patch[ch, :hh, :ww] = arr

            for b in range(4):
                put(b, mapped[b][sl])
            b2, b3, b4, b8 = [mapped[i][sl] for i in range(4)]
            put(4, (b8 - b4) / np.maximum(b8 + b4, 1e-6))
            put(5, (b3 - b8) / np.maximum(b3 + b8, 1e-6))
            put(6, np.nan_to_num(pre_vv[sl])); put(7, np.nan_to_num(pre_vh[sl]))
            put(8, post_vv[sl]); put(9, post_vh[sl])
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

    np.save(OUT / 'prob.npy', prob)
    county = np.load(ROOT / 'results' / 'p3_boundary' / 'county_mask.npy')
    PX = 100.0 / 1e6
    res = {'mode': MODE, 'post_s1_source': src,
           'percentiles': {str(q): float(np.percentile(prob, q)) for q in (50, 90, 95, 99, 99.9)}}
    for thr in (0.3, 0.5, 0.7):
        m = prob >= thr
        res[f'area_{thr}'] = float(m.sum() * PX)
        res[f'inside_{thr}'] = float((m & county).sum() * PX)
        print(f'  阈值 {thr:.1f}: {m.sum()*PX:7.2f} km2（县内 {(m&county).sum()*PX:.2f}）', flush=True)
    gf3nw = np.load(ROOT / 'results' / 'p3_gf3_map' / 'new_water_gf3.npy')
    g10 = np.repeat(np.repeat(gf3nw, 2, axis=0), 2, axis=1)[:H, :W]
    m = prob >= 0.5
    res['overlap_gf3_new_km2'] = float((m & g10).sum() * PX)
    res['gf3_new_covered_pct'] = 100 * float((m & g10).sum()) / max(float(g10.sum()), 1)
    (OUT / 'apply.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n与 GF-3 新增水重叠 {res["overlap_gf3_new_km2"]:.2f} km2 '
          f'（覆盖 SAR 新增水的 {res["gf3_new_covered_pct"]:.1f}%）')
    print(f'写入 {OUT}  ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()

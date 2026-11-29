"""Problem 3: does GF-3B see the Liulan reservoir breach flood?

This is the test that decides the mechanism story, and it could not be run before because no
GF-3 image of the event existed in hand. The delivered scene is:

    GF3B_MH1_FSII_024323_E109.6_N23.2_20260707_L2_HHHV
    imaging time 2026-07-07 10:48, ascending, Fine Strip II, 5 m, HH and HV, L2A

Two things make it decisive. The date is the morning after the storm, so it is near the peak
rather than during recession, and the folder name states the cause plainly: 六蓝水库决堤,
the Liulan reservoir breached on 2026-07-06. That is the fluvial and reservoir mechanism the
reference notes anticipated, and it contradicts the rain-ponding reading derived from the optical
map alone.

Processing: GF-3 L2A delivers amplitude in uint16, so dB is 20*log10(DN) with DN=0 as no data.
The scene is on a custom transverse Mercator (central meridian 109.636, false northing 100000),
not EPSG:32649, so it is warped onto the same 20 m AOI grid used elsewhere before any comparison.

The test compares, inside our mapped water bodies and in a 300 m surrounding ring, the median HH.
If the water is dark against the ring, SAR sees this flood and the earlier blindness finding was a
property of Sentinel-1 VV rather than of C-band in general.
"""
from pathlib import Path
import json
import sys

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
GF = ROOT.parent / 'GF3B_after' / 'img'
P3 = ROOT / 'results'
OUT = ROOT / 'results' / 'p3_gf3'
OUT.mkdir(parents=True, exist_ok=True)
RES = 20.0
GRID = json.loads((ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz' / 'grid.json').read_text())
W = int(round((GRID['x1'] - GRID['x0']) / RES))
H = int(round((GRID['y1'] - GRID['y0']) / RES))
TRANSFORM = rasterio.transform.from_origin(GRID['x0'], GRID['y1'], RES, RES)


def load_band(path):
    """Read the AOI window at 10 m then warp to the 20 m AOI grid, returning dB."""
    with rasterio.open(path) as s:
        b = transform_bounds('EPSG:32649', s.crs, GRID['x0'], GRID['y0'], GRID['x1'], GRID['y1'])
        win = from_bounds(*b, transform=s.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, s.width, s.height))
        if win.width <= 0 or win.height <= 0:
            raise RuntimeError('AOI does not intersect the scene')
        dec = max(1, int(round(10.0 / abs(s.transform.a))))
        data = s.read(1, window=win, out_shape=(int(win.height / dec), int(win.width / dec)),
                      resampling=Resampling.average).astype(np.float32)
        tr = s.window_transform(win) * rasterio.Affine.scale(win.width / data.shape[1],
                                                            win.height / data.shape[0])
        dst = np.full((H, W), np.nan, np.float32)
        reproject(source=data, destination=dst, src_transform=tr, src_crs=s.crs,
                  dst_transform=TRANSFORM, dst_crs='EPSG:32649',
                  resampling=Resampling.bilinear, src_nodata=0, dst_nodata=np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        db = 20.0 * np.log10(dst)
    db[~np.isfinite(db)] = np.nan
    return db


def main():
    hh_p = next(GF.glob('*_HH_*.tiff'))
    hv_p = next(GF.glob('*_HV_*.tiff'))
    print(f'GF-3B {hh_p.name[:40]}  ->  AOI {H}x{W} @ {RES} m', flush=True)
    hh = load_band(hh_p)
    hv = load_band(hv_p)
    np.save(OUT / 'gf3_hh_db_20m.npy', hh)
    np.save(OUT / 'gf3_hv_db_20m.npy', hv)
    ok = np.isfinite(hh)
    print(f'  HH 有效 {100*ok.mean():.1f}%  p05 {np.nanpercentile(hh,5):.1f}  '
          f'p50 {np.nanmedian(hh):.1f}  p95 {np.nanpercentile(hh,95):.1f} dB')
    print(f'  HV 有效 {100*np.isfinite(hv).mean():.1f}%  p50 {np.nanmedian(hv):.1f} dB')
    print(f'  HH-HV 中位差 {np.nanmedian(hh - hv):.1f} dB')

    # ---------------------------------------------------------------- darkening test
    flood = np.load(P3 / 'p3_flood' / 'flood_mask.npy')[::2, ::2]
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')[::2, ::2]
    flood = flood[:H, :W]
    county = county[:H, :W]
    ring = ndimage.binary_dilation(flood, iterations=15) & ~flood      # ~300 m at 20 m

    rows = []
    for name, body in (('all AOI flood', flood), ('flood inside county', flood & county)):
        if body.sum() < 50:
            continue
        for band, arr in (('HH', hh), ('HV', hv)):
            v_in = arr[body & np.isfinite(arr)]
            v_rg = arr[ring & np.isfinite(arr)]
            if v_in.size < 30 or v_rg.size < 30:
                continue
            rows.append({'region': name, 'band': band,
                         'n_in': int(v_in.size), 'n_ring': int(v_rg.size),
                         'in_median_db': float(np.median(v_in)),
                         'ring_median_db': float(np.median(v_rg)),
                         'delta_db': float(np.median(v_in) - np.median(v_rg)),
                         'pct_below_minus3db': float(100 * (v_in < np.median(v_rg) - 3).mean())})
            print(f"  {name:22s} {band}: 区内中位 {np.median(v_in):6.2f} dB  "
                  f"环带 {np.median(v_rg):6.2f} dB  Δ {np.median(v_in)-np.median(v_rg):+6.2f} dB  "
                  f"暗于 −3dB 的比例 {100*(v_in < np.median(v_rg)-3).mean():5.1f}%")

    # ---------------------------------------------------------------- largest body
    lab, n = ndimage.label(flood)
    if n:
        sizes = ndimage.sum(flood, lab, range(1, n + 1))
        big = lab == (int(np.argmax(sizes)) + 1)
        for band, arr in (('HH', hh), ('HV', hv)):
            v_in = arr[big & np.isfinite(arr)]
            v_rg = arr[ndimage.binary_dilation(big, iterations=15) & ~big & np.isfinite(arr)]
            if v_in.size > 30 and v_rg.size > 30:
                rows.append({'region': 'largest body', 'band': band, 'n_in': int(v_in.size),
                             'n_ring': int(v_rg.size),
                             'in_median_db': float(np.median(v_in)),
                             'ring_median_db': float(np.median(v_rg)),
                             'delta_db': float(np.median(v_in) - np.median(v_rg)),
                             'pct_below_minus3db': float(100*(v_in < np.median(v_rg)-3).mean())})
                print(f"  最大水体 {band}: 区内 {np.median(v_in):6.2f} dB  环带 "
                      f"{np.median(v_rg):6.2f} dB  Δ {np.median(v_in)-np.median(v_rg):+6.2f} dB")

    det = [r for r in rows if r['region'] == 'all AOI flood' and r['band'] == 'HH']
    verdict = 'unknown'
    if det:
        d = det[0]['delta_db']
        verdict = ('SAR sees the flood' if d <= -2.0 else
                   'SAR partially sees it' if d <= -1.0 else 'SAR does not see it')
    print(f'\n判定（全 AOI 水体、HH、Δ ≤ −2 dB 为"看得见"）: {verdict}')

    summary = {'scene': {'satellite': 'GF3B', 'mode': 'FSII', 'level': 'L2A',
                         'imaging_time': '2026-07-07T10:48:19', 'pixel_m': 5,
                         'polarisations': ['HH', 'HV'],
                         'cause_from_filename': '六蓝水库决堤 (Liulan reservoir breach), 2026-07-06',
                         'reprojected_to': f'EPSG:32649 {RES} m {H}x{W}'},
               'band_stats': {'hh_median_db': float(np.nanmedian(hh)),
                              'hv_median_db': float(np.nanmedian(hv)),
                              'hh_valid_pct': float(100 * ok.mean())},
               'tests': rows, 'verdict': verdict,
               'note': ('dB = 20*log10(uint16 amplitude); DN=0 treated as no data. '
                        'The scene sits on a custom transverse Mercator, so it was warped onto '
                        'the common AOI grid before comparison.')}
    (OUT / 'gf3.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                  encoding='utf-8')
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

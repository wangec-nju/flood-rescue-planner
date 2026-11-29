"""Problem 3: make the Hengzhou optical channels comparable to the attachment's.

The attachment's four optical channels are per-band independently stretched display products; the
stretch is unknown and not invertible. Hengzhou supplies Sentinel-2 L2A reflectance, so its values
live on an entirely different scale: the attachment's near-infrared median is 143 while a 1.4%
reflectance would read 140 in its own units. Feeding one into a model trained on the other is
meaningless.

The recovering assumption is stated plainly: suppose the attachment's stretch was a per-band
monotone mapping of reflectance, chosen to spread each band over 0--255. Then the *rank* of a
Hengzhou pixel within its band carries the same information as the rank of an attachment pixel
within the same band, and a quantile-quantile transfer recovers a display-like value.

This is an assumption, not a reconstruction. What can be checked is checked:
  * after mapping, the marginal distributions must agree by construction (that is the point);
  * NDVI and NDWI computed on the mapped bands are compared against NDVI and NDWI computed on
    true reflectance, which quantifies how much the per-band mapping distorts band ratios --
    it cannot preserve them, and the size of the distortion is reported rather than hidden.

Output is uint8 on the Hengzhou 10 m grid, which is exactly what the model's /255 expects.
"""
from pathlib import Path
import json
import sys

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem1'))
OUT = ROOT / 'results' / 'q3_optical_map'
OUT.mkdir(parents=True, exist_ok=True)
HZ = ROOT.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz'
if not (HZ / 's2_pre_mosaic.tif').exists():
    HZ = ROOT.parent / 'flood-rescue-planner' / 'data' / 'hengzhou'
ATT_TILES = ROOT.parent / 'problem1' / 'dataset_v2' / 'tiles'
NQ = 1001


def attachment_quantiles(n_tiles=300, seed=0):
    """Per-band quantile tables from the attachment's own tiles, valid pixels only."""
    files = sorted(ATT_TILES.glob('*.npz'))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), size=min(n_tiles, len(files)), replace=False)
    per_band = [[], [], [], []]
    for i in pick:
        z = np.load(files[i])
        v = z['valid']
        opt = z['opt'][v]                      # (N, 4)
        for b in range(4):
            per_band[b].append(opt[:, b])
    q = np.linspace(0, 1, NQ)
    tables = [np.quantile(np.concatenate(per_band[b]).astype(np.float32), q) for b in range(4)]
    return tables, q, int(sum(len(x) for x in per_band))


def main():
    print('构造附件的逐波段分位数表 ...', flush=True)
    tables, q, n_px = attachment_quantiles()
    print(f'  使用 {n_px:,} 个有效像元/波段', flush=True)
    for b, name in enumerate(['B2', 'B3', 'B4', 'B8']):
        print(f'    {name}: p05 {tables[b][50]:6.1f}  p50 {tables[b][500]:6.1f}  '
              f'p95 {tables[b][950]:6.1f}', flush=True)

    src = HZ / 's2_pre_mosaic.tif'
    with rasterio.open(src) as s:
        H, W = s.height, s.width
        print(f'\n横州灾前合成 {src.name}: {s.count} 波段 {H}x{W}, dtype {s.dtypes[0]}', flush=True)
        # band order in the mosaic is B02,B03,B04,B08,B11,B12
        raw = {b: s.read(b + 1).astype(np.float32) for b in range(4)}
    nodata = {}
    for b in range(4):
        arr = raw[b]
        bad = ~np.isfinite(arr) | (arr <= 0)
        nodata[b] = bad
        arr[bad] = np.nan

    mapped = np.zeros((4, H, W), np.uint8)
    report = {'quantile_points': NQ, 'attachment_pixels_per_band': n_px, 'bands': {}}
    print('\n逐波段分位数映射 ...', flush=True)
    for b, name in enumerate(['B2', 'B3', 'B4', 'B8']):
        a = raw[b]
        v = np.isfinite(a)
        tq = np.quantile(a[v], q)                      # target (Hengzhou reflectance) quantiles
        # NaN（无数据）先填成最小分位数再映射，否则 astype(uint8) 会得到未定义值
        m = np.interp(np.nan_to_num(a, nan=tq[0]), tq, tables[b],
                      left=tables[b][0], right=tables[b][-1])
        m = np.clip(np.rint(m), 0, 255).astype(np.uint8)
        m[nodata[b]] = 0
        mapped[b] = m
        mv = m[v]
        report['bands'][name] = {
            'target_before': {'p05': float(np.percentile(a[v], 5)),
                              'p50': float(np.percentile(a[v], 50)),
                              'p95': float(np.percentile(a[v], 95))},
            'after': {'p05': float(np.percentile(mv, 5)),
                      'p50': float(np.percentile(mv, 50)),
                      'p95': float(np.percentile(mv, 95))},
            'attachment': {'p05': float(tables[b][50]), 'p50': float(tables[b][500]),
                           'p95': float(tables[b][950])},
            'valid_pct': float(100 * v.mean())}
        print(f'  {name}: 映射前 p50 {report["bands"][name]["target_before"]["p50"]:8.0f} -> '
              f'映射后 p50 {report["bands"][name]["after"]["p50"]:6.1f}  '
              f'(附件 p50 {tables[b][500]:6.1f})', flush=True)

    np.save(OUT / 'mapped_opt.npy', mapped)
    (OUT / 'quantile_tables.json').write_text(
        json.dumps({'probabilities': q.tolist(),
                    'attachment_quantiles': {n: t.tolist() for n, t in
                                             zip(['B2', 'B3', 'B4', 'B8'], tables)}},
                   ensure_ascii=False), encoding='utf-8')

    # ---------------------------------------------------------------- distortion of band ratios
    print('\n=== 逐波段映射对波段比值的扭曲 ===', flush=True)
    mx = ~nodata[0] & ~nodata[1] & ~nodata[2] & ~nodata[3]
    b3, b4, b8 = raw[1], raw[2], raw[3]
    m3, m4, m8 = mapped[1].astype(np.float32), mapped[2].astype(np.float32), mapped[3].astype(np.float32)

    def nd(x, y):
        return (x - y) / np.maximum(x + y, 1e-6)

    ndvi_true = nd(b8, b4)[mx]
    ndvi_map = nd(m8, m4)[mx]
    ndwi_true = nd(b3, b8)[mx]
    ndwi_map = nd(m3, m8)[mx]
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    report['ratio_distortion'] = {
        'ndvi_corr_true_vs_mapped': corr(ndvi_true, ndvi_map),
        'ndwi_corr_true_vs_mapped': corr(ndwi_true, ndwi_map),
        'ndvi_true_median': float(np.median(ndvi_true)),
        'ndvi_mapped_median': float(np.median(ndvi_map)),
        'ndwi_true_median': float(np.median(ndwi_true)),
        'ndwi_mapped_median': float(np.median(ndwi_map)),
        'note': ('per-band mapping cannot preserve band ratios; NDVI/NDWI are recomputed on the '
                 'mapped bands so that they match what the model saw in training, and this '
                 'correlation is the size of the distortion that costs')}
    print(f"  NDVI 真实 vs 映射 相关 {corr(ndvi_true, ndvi_map):.3f}  "
          f"中位 {np.median(ndvi_true):+.3f} -> {np.median(ndvi_map):+.3f}")
    print(f"  NDWI 真实 vs 映射 相关 {corr(ndwi_true, ndwi_map):.3f}  "
          f"中位 {np.median(ndwi_true):+.3f} -> {np.median(ndwi_map):+.3f}")

    (OUT / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    draw(tables, mapped, mx)
    print(f'\n写入 {OUT}')


def draw(tables, mapped, mx):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    names = ['B2', 'B3', 'B4', 'B8']
    for b in range(4):
        ax[0].hist(tables[b], bins=60, density=True, histtype='step', label=f'attach {names[b]}')
    sub = slice(0, None, 37)
    for b in range(4):
        ax[0].hist(mapped[b][mx][sub], bins=60, density=True, histtype='step', ls='--')
    ax[0].set_xlabel('display value (0-255)')
    ax[0].set_title('attachment (solid) vs mapped Hengzhou (dashed)', fontsize=9)
    ax[0].legend(fontsize=7)
    ax[1].imshow(mapped[3][::20, ::20], cmap='gray')
    ax[1].set_title('mapped Hengzhou B8 (subsampled)', fontsize=9)
    ax[1].axis('off')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_qmap.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()

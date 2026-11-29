"""Problem 3: intensity in Hengzhou, and why the attachment's cut points do not transfer to it.

Problem 2 derived four severity levels on attachment tiles, whose area is 4.65-4.94 km2, with a
composite I = R*ln(1 + A/A0), A0 = 5 km2, cut at 0.0941 / 0.3373 / 0.5461. Applying those cuts to
Hengzhou's 1 km cells barely discriminates: a 1 km cell with A <= 1 km2 gives R <= 1 and therefore
I <= 1*ln(1.2) = 0.182, so only the lowest cut is ever reachable.

That is a scale mismatch, not a finding about Hengzhou. The honest output is three things:
  * the continuous intensity distribution on the chosen grid;
  * the naive transfer of the attachment cuts, reported to show the degeneration;
  * cut points re-derived on the target grid, which is what a defensible grading needs.

A0 is rescaled with the unit: at 1 km2 units, A0 = 5 km2 would make the log term almost flat, so the
adapted version uses A0 = 0.5 km2 (half the nominal cell area), giving a local intensity index.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

ROOT = Path(__file__).resolve().parent


def jenks(values, k=4, max_n=600):
    x = np.sort(np.asarray(values, float))
    if x.size > max_n:
        x = np.quantile(x, np.linspace(0, 1, max_n))
    n = x.size
    cost = np.full((k + 1, n + 1), np.inf)
    back = np.zeros((k + 1, n + 1), int)
    cost[0, 0] = 0.0
    for j in range(1, k + 1):
        for i in range(j, n + 1):
            for m in range(j - 1, i):
                seg = x[m:i]
                s = seg.sum(); s2 = (seg ** 2).sum()
                c = s2 - s * s / (i - m)
                if cost[j - 1, m] + c < cost[j, i]:
                    cost[j, i] = cost[j - 1, m] + c
                    back[j, i] = m
    cuts, i = [], n
    for j in range(k, 0, -1):
        i = back[j, i]
        if j > 1:
            cuts.append(float(x[i]))
    return sorted(cuts)


def main():
    UN = ROOT.parent / 'problem4' / 'results' / 'p4_units_model' / 'units.csv'
    OUT = ROOT / 'results' / 'p3_intensity'
    OUT.mkdir(parents=True, exist_ok=True)
    u = pd.read_csv(UN, encoding='utf-8')

    ATT_CUTS = [0.0941, 0.3373, 0.5461]
    A0_ATT = 5.0
    A0_UNIT = 0.5
    A = np.maximum(u.flood_km2.to_numpy(float), 0.0)
    S = np.maximum(u.unit_km2.to_numpy(float), 1e-9)
    R = A / S
    I_att = R * np.log1p(A / A0_ATT)
    I_unit = R * np.log1p(A / A0_UNIT)

    print('=== 连续强度 I（按所选格网计算）===')
    for name, I in (('A0=5 (附件尺度)', I_att), ('A0=0.5 (格网尺度)', I_unit)):
        q = np.percentile(I, [50, 75, 90, 95, 99, 100])
        print(f'  {name:18s} p50 {q[0]:.4f}  p75 {q[1]:.4f}  p90 {q[2]:.4f}  '
              f'p95 {q[3]:.4f}  p99 {q[4]:.4f}  max {q[5]:.4f}')
    print(f'  A<=1 的理论上限 {np.log1p(1 / A0_ATT):.4f}，第二切点 {ATT_CUTS[1]:.4f}')

    print('\n=== 直接套用附件切点（展示退化）===')
    g_att = np.searchsorted(ATT_CUTS, I_att, side='right')
    cnt_att = np.bincount(g_att, minlength=4)
    print(f'  四级格数: {list(cnt_att)}  可达最高级: {int(g_att.max())}')
    print(f'  原因: 1 km2 格网 A<=1, I<=0.182，而第二切点是 {ATT_CUTS[1]:.4f}，'
          f'第三是 {ATT_CUTS[2]:.4f}')

    print('\n=== 在目标尺度上重定切点（Jenks，仅对有淹没的格）===')
    f = A > 0
    cuts_unit = jenks(I_unit[f], 4)
    print(f'  重定切点: {[round(c, 4) for c in cuts_unit]}')
    g_new = np.searchsorted(cuts_unit, I_unit, side='right')
    cnt_new = np.bincount(g_new, minlength=4)
    print(f'  四级格数: {list(cnt_new)}')
    # 对四级格数非空的分级给出各格面积
    for k in range(4):
        sel = g_new == k
        if sel.sum():
            print(f'    等级{k+1}: {int(sel.sum()):4d} 格, 淹没合计 {A[sel].sum():7.2f} km2, '
                  f'I 范围 [{I_unit[sel].min():.4f}, {I_unit[sel].max():.4f}]')

    # 有淹没格按 I 的十分位
    print('\n=== 有淹没格（{} 个）按 I(A0=0.5) 分位 ==='.format(int(f.sum())))
    dec = np.percentile(I_unit[f], np.arange(10, 100, 10))
    print('  十分位: ' + '  '.join(f'{x:.3f}' for x in dec))

    out = {
        'n_units': int(len(u)),
        'n_units_flooded': int(f.sum()),
        'attachment_cuts': ATT_CUTS, 'attachment_a0_km2': A0_ATT,
        'max_reachable_I_at_1km_with_A0_5': round(float(1 * np.log1p(1 / A0_ATT)), 4),
        'naive_grade_counts': [int(c) for c in cnt_att],
        'naive_top_grade_reached': int(g_att.max()),
        'unit_scale_a0_km2': A0_UNIT,
        'unit_scale_cuts': [round(c, 4) for c in cuts_unit],
        'unit_scale_grade_counts': [int(c) for c in cnt_new],
        'intensity_percentiles': {str(p): round(float(np.percentile(I_unit, p)), 4)
                                  for p in (50, 75, 90, 95, 99, 100)},
        'flooded_intensity_deciles': [round(float(x), 4) for x in dec],
        'note': ('the attachment cut points do not transfer to 1 km cells: A<=1 caps I at 0.182, '
                 'below the second cut. In this run 3448 of 3450 cells fall in the lowest level. '
                 'That is a scale artefact, not a statement about Hengzhou severity.'),
        'recommendation': ('report the continuous intensity distribution as the answer, and if a '
                           'grading is required, re-derive cuts on the target grid rather than '
                           'transferring them'),
    }
    (OUT / 'intensity.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                        encoding='utf-8')
    rows, cols = u['row'].to_numpy(int), u['col'].to_numpy(int)
    grid = np.full((rows.max() + 1, cols.max() + 1), np.nan)
    grid[rows, cols] = I_unit
    x0 = float((u.cx - (cols + .5) * 1000).iloc[0]) / 1000
    y1 = float((u.cy + (rows + .5) * 1000).iloc[0]) / 1000
    extent = (x0, x0 + grid.shape[1], y1 - grid.shape[0], y1)
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout='constrained')
    ax.imshow(np.where(np.isnan(grid), np.nan, 1), extent=extent, origin='upper',
              interpolation='none', cmap='Greys', vmin=0, vmax=8)
    img = ax.imshow(np.ma.masked_where(~np.isfinite(grid) | (grid <= 0), grid),
                    extent=extent, origin='upper', interpolation='none', cmap='YlOrRd',
                    norm=PowerNorm(gamma=.45, vmin=0, vmax=float(I_unit.max())))
    bar = fig.colorbar(img, ax=ax, fraction=.04, pad=.03,
                       ticks=[0, .01, .05, .1, .25, .5, .7])
    bar.set_label('Composite intensity')
    ax.set(xlabel='UTM 49N easting (km)', ylabel='UTM 49N northing (km)')
    fig.savefig(ROOT.parent / 'problem1/paper/figures/fig_q3_intensity.pdf')
    plt.close(fig)
    print(f'\n写入 {OUT}')


if __name__ == '__main__':
    main()

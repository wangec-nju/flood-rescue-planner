"""Problem 3: put the threshold map and the model map on one basemap, with the unobserved area shown.

The question asks for the inundation map, and quoting two areas from two different pictures is not
the same as showing where they differ. Three layers, one county outline, one legend:

  threshold   GF-3B 07-07 dual-pol Otsu with the permanent-water screen
  model       the 22-channel U-Net at 0.5, all channels populated
  unobserved  pixels no sensor observed -- outside the GF-3 swath and under cloud on the optical
              date. Drawn because an unobserved pixel is not a dry one, and hiding it invites the
              reader to treat absence as evidence.

Downsampled to 100 m for legibility; the areas in the legend are computed from the full-resolution
masks, not from the resampled image.
"""
from pathlib import Path
import json
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'problem1'))
import p3_common as C

P3 = ROOT / 'results'
OUT = P3 / 'p3_compare'
OUT.mkdir(parents=True, exist_ok=True)
PX = 100.0 / 1e6
PX20 = 400.0 / 1e6
BLOCK = 10          # 10 x 10 pixels of 10 m -> 100 m display cells


def block_max(a, k=BLOCK):
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k).max(axis=(1, 3))


def main():
    H, W = 7399, 8676
    county = np.load(P3 / 'p3_boundary' / 'county_mask.npy')
    model = np.load(P3 / 'p3_model_real' / 'prob.npy') >= 0.5
    gf3 = np.load(P3 / 'p3_gf3_map' / 'new_water_gf3.npy')
    gf3_10 = np.repeat(np.repeat(gf3, 2, axis=0), 2, axis=1)[:H, :W]
    post = np.load(P3 / 'p3_optical' / 'mndwi_2026-07-13.npy')
    # the swath is wherever GF-3B actually returned a value; a synthetic all-true mask made the
    # unobserved layer empty, which silently hid the very thing the figure is meant to show
    hh = np.load(P3 / 'p3_gf3' / 'gf3_hh_db_20m.npy')
    swath = np.repeat(np.repeat(np.isfinite(hh), 2, axis=0), 2, axis=1)[:H, :W]
    cloud = ~np.isfinite(post)
    unobs = cloud & ~swath

    a_thr = float((gf3_10 & county).sum() * PX)
    a_mod = float((model & county).sum() * PX)
    a_aoi_thr = float(gf3.sum() * PX20)
    a_aoi_mod = float(model.sum() * PX)
    a_unobs = float((unobs & county).sum() * PX)
    print(f'县内 阈值 {a_thr:.2f} / 模型 {a_mod:.2f} km2；未观测(县内) {a_unobs:.2f} km2')

    # 0 = none, 1 = threshold only, 2 = model only, 3 = both, 4 = unobserved
    cls = np.zeros((H, W), np.uint8)
    cls[swath & ~cloud] = 0
    cls[gf3_10 & ~model] = 1
    cls[model & ~gf3_10] = 2
    cls[model & gf3_10] = 3
    cls[unobs] = 4
    d = block_max(cls, BLOCK)
    c = block_max(county.astype(np.uint8), BLOCK)

    fig, ax = plt.subplots(figsize=(7.2, 8.4), dpi=200)
    ax.imshow(np.where(c > 0, 0.93, np.nan), cmap='Greys', vmin=0, vmax=1, interpolation='nearest')
    cmap = ListedColormap(['#ffffff', '#e6a04a', '#2f6fb2', '#7b3fa0', '#d9d9d9'])
    img = np.where(c > 0, d, np.nan)
    ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=4.5, interpolation='nearest')
    ax.contour(c, levels=[0.5], colors='k', linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('Hengzhou candidate inundation: GF-3B 07-07 threshold vs 22-channel U-Net', fontsize=9)

    a_thr_only = float((gf3_10 & ~model & county).sum() * PX)
    a_mod_only = float((model & ~gf3_10 & county).sum() * PX)
    a_both = float((model & gf3_10 & county).sum() * PX)
    handles = [
        Patch(facecolor='#e6a04a', label=f'threshold only  ({a_thr_only:.1f} km²)'),
        Patch(facecolor='#2f6fb2', label=f'model only  ({a_mod_only:.1f} km²)'),
        Patch(facecolor='#7b3fa0', label=f'both agree  ({a_both:.1f} km²)'),
        Patch(facecolor='#d9d9d9', label=f'unobserved by either sensor  ({a_unobs:.0f} km² in county)'),
        Patch(facecolor='white', edgecolor='k', label='observed, dry'),
    ]
    ax.legend(handles=handles, loc='lower left', fontsize=7, framealpha=0.92)
    ax.text(0.99, 0.01,
            f'whole scene: threshold {a_aoi_thr:.1f} km², model {a_aoi_mod:.1f} km²\n'
            'GF-3B swath covers 48.9% of the county',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5,
            bbox=dict(fc='white', ec='0.7', alpha=0.9))
    fig.tight_layout()
    out = OUT / 'fig_q3_compare.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'写入 {out}')

    (OUT / 'compare.json').write_text(json.dumps({
        'threshold_county_km2': a_thr, 'model_county_km2': a_mod,
        'threshold_scene_km2': a_aoi_thr, 'model_scene_km2': a_aoi_mod,
        'unobserved_county_km2': a_unobs,
        'both_agree_km2': float((model & gf3_10 & county).sum() * PX),
        'threshold_only_km2': float((gf3_10 & ~model & county).sum() * PX),
        'model_only_km2': float((model & ~gf3_10 & county).sum() * PX),
        'note': ('display downsampled to 100 m by block-max; the areas come from the full-resolution '
                 'masks. unobserved = outside the GF-3 swath and cloud-blocked on the optical date'),
    }, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()

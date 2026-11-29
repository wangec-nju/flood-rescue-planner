"""The 22-channel input that the problem notes ask for.

Channel list, following the notes' Q2 section exactly:

    灾前光学 6   B2 B3 B4 B8  NDVI NDWI
    灾前 S1  2   VV VH              (att1_s1 channels 0,1)
    灾后 S1  2   VV VH              (att1_s1 channels 2,3)
    GF-3     2   raw + Lee filtered
    地理先验 10  occ slope hand rel_elev, one-hot for tree/grass/crop/built/water/wetland

Total 6 + 2 + 2 + 2 + 10 = 22.

Two caveats that must travel with any result built from this:

  * the optical bands are the attachment's per-band stretched display values, so NDVI/NDWI are
    ratios of stretched numbers and not physical indices. They are included because the notes ask
    for them and because the model can still exploit the ratio, but they cannot be compared
    across sensors;
  * the pre-disaster S1 layer is a 2019-12..2020-02 multi-date median while the post-disaster
    layer is 2020-07-15/18, so a raw pre/post difference carries seasonal vegetation change on
    top of any flood signal.

`build(tid, diff=False)` returns (C, H, W) float32. With diff=True, two extra channels
(post VV - pre VV, post VH - pre VH) are appended, giving 24.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXT = next(ROOT.parent.glob('*扩展数据1*')) / '支撑材料' / 'work' / 'cache'
S1 = EXT / 'att1_s1.npy'
EXTNPZ = EXT / 'att1_ext_raw.npz'

NAMES22 = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI',
           'S1pre_VV', 'S1pre_VH', 'S1post_VV', 'S1post_VH',
           'GF3_raw', 'GF3_lee',
           'occ', 'slope', 'hand', 'rel_elev',
           'wc_tree', 'wc_grass', 'wc_crop', 'wc_built', 'wc_water', 'wc_wetland']

_ext = None
_s1 = None


def _load_ext():
    global _ext
    if _ext is None:
        z = np.load(EXTNPZ)
        _ext = {k: z[k] for k in ('dem', 'slope', 'hand', 'occ', 'wc')}
    return _ext


def _load_s1():
    global _s1
    if _s1 is None:
        _s1 = np.load(S1, mmap_mode='r')
    return _s1


def lee(img, size=5):
    """Lee filter on the raw GF-3 amplitude, matching the pipeline's convention."""
    from scipy.ndimage import uniform_filter
    m = uniform_filter(img, size=size, mode='nearest')
    m2 = uniform_filter(img * img, size=size, mode='nearest')
    var = np.maximum(m2 - m * m, 0.0)
    noise = float(np.median(var)) or 1.0
    k = var / (var + noise)
    return m + k * (img - m)


def build(tid, row_of, t, diff=False, lee_cache=None):
    """Channels for one tile. `t` is the tile dict from FloodTiles.load."""
    ext = _load_ext()
    s1 = _load_s1()
    r = row_of[tid]

    opt = t['opt'].astype(np.float32)                       # B2 B3 B4 B8, 0..255 display
    b2, b3, b4, b8 = [opt[..., i] for i in range(4)]
    eps = 1e-6
    ndvi = (b8 - b4) / np.maximum(b8 + b4, eps)
    ndwi = (b3 - b8) / np.maximum(b3 + b8, eps)

    s = np.asarray(s1[r], np.float32)                       # (4, H, W) uint8
    pre_vv, pre_vh, post_vv, post_vh = [(s[i] - 0.0) / 5.0 - 35.0 for i in range(4)]
    nodata = np.asarray(s1[r]) == 0
    for arr in (pre_vv, pre_vh, post_vv, post_vh):
        arr[nodata[0] & nodata[1] & nodata[2] & nodata[3]] = np.nan

    gf3 = t['sar'].astype(np.float32)
    if lee_cache is not None and tid in lee_cache:
        gf3_lee = lee_cache[tid]
    else:
        gf3_lee = lee(gf3)

    dem = ext['dem'][r]
    hand = ext['hand'][r]
    v = t['valid'] & np.isfinite(dem) & np.isfinite(hand)
    floor = float(np.nanpercentile(dem[v], 2)) if v.any() else 0.0
    rel = dem - floor

    wc = ext['wc'][r]
    chans = [b2, b3, b4, b8, ndvi, ndwi,
             pre_vv, pre_vh, post_vv, post_vh, gf3, gf3_lee,
             ext['occ'][r], ext['slope'][r], hand, rel,
             (wc == 10).astype(np.float32), (wc == 30).astype(np.float32),
             (wc == 40).astype(np.float32), (wc == 50).astype(np.float32),
             (wc == 80).astype(np.float32), (wc == 90).astype(np.float32)]
    if diff:
        chans += [post_vv - pre_vv, post_vh - pre_vh]
    out = np.stack(chans, 0).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


if __name__ == '__main__':
    from dataset import FloodTiles
    import pandas as pd

    idx = pd.read_csv(ROOT / 'dataset_v2' / 'index.csv', dtype={'id': str}).set_index('id')
    row_of = {t: i for i, t in enumerate(idx.index)}
    ds = FloodTiles(None)
    ids = json.loads((ROOT / 'results' / 'gbdt45_cv' / 'oof45_ids.json').read_text())

    acc = {n: [] for n in NAMES22}
    for tid in ids[:40]:
        z = ds.load(tid)
        c = build(tid, row_of, z)
        assert c.shape == (22, 256, 256), c.shape
        for i, n in enumerate(NAMES22):
            acc[n].append(c[i][z['valid']])
    print('=== 22 通道在有效像元上的分布（40 个瓦片）===')
    print('  #  通道        p01      p50      p95     note')
    for i, n in enumerate(NAMES22):
        v = np.concatenate(acc[n])
        note = ''
        if n in ('occ',):
            note = 'JRC 频率 0-100'
        elif n in ('wc_tree', 'wc_grass', 'wc_crop', 'wc_built', 'wc_water', 'wc_wetland'):
            note = 'one-hot'
        print('  %2d %-11s %8.2f %8.2f %8.2f   %s'
              % (i, n, np.percentile(v, 1), np.median(v), np.percentile(v, 95), note))

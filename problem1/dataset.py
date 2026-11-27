"""Training-time access to the corrected problem-1 tiles (problem1/dataset_v2).

The dataset keeps the raw stored values; nothing is smoothed or scaled on disk:
  opt   uint8  (H, W, 4)  pre-disaster optical, bit-exact copy of the source tile
  sar   float32(H, W)     post-disaster SAR, resampled to the optical grid, NaN = no data
  label uint8  (H, W)     0/1 on the optical grid, nearest-neighbour from the label raster
  valid bool   (H, W)     True where both SAR and label carry data

Everything that changes the numbers (speckle filtering, normalisation, augmentation,
class weights) belongs here, in the training pipeline, so that each choice can be
switched off and reported as an ablation.
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset_v2'


# --------------------------------------------------------------------- metadata
def read_index(root=DATA):
    """Parsed index.csv as a list of dicts with numeric fields cast."""
    path = Path(root) / 'index.csv'
    ints = {'source_id', 'height', 'width', 'fill_pixels', 'label_repaired',
            'empty_label'}
    floats = {'lat_center', 'lon_center', 'pixel_area_m2', 'tile_area_km2',
              'label_scale_ratio_x', 'label_scale_ratio_y', 'valid_fraction',
              'label_frac', 'label_frac_of_valid', 'sar_dark_frac_of_valid'}
    rows = []
    with path.open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            out = dict(r)
            for k in ints & r.keys():
                out[k] = int(r[k])
            for k in floats & r.keys():
                out[k] = float(r[k])
            rows.append(out)
    return rows


def read_splits(root=DATA):
    return json.loads((Path(root) / 'splits.json').read_text(encoding='utf-8'))


# -------------------------------------------------------------------- filtering
def lee_filter_enl(img, valid=None, size=5, enl=None):
    """Lee filter with the noise variance taken from the equivalent number of looks.

    The common mistake (and what problem1/preprocess_checklist.py did) is to use the
    variance of the whole scene as the noise variance: that mixes scene contrast into
    the filter strength, so the same land cover is smoothed differently from tile to
    tile. For a fully developed speckle field the noise variance is mean^2 / ENL.

    `enl` has no default on purpose. It has to be measured on a homogeneous area of
    this product, inspected, and then held fixed for the comparison; a placeholder
    value would silently define the experiment. Use `enl_candidates`/`measure_enl`.

    Caveat that cannot be filtered away: these tiles are 8-bit display values, not
    calibrated intensity, so an ENL estimated from them is a proxy. Report it as such.
    """
    if enl is None:
        raise ValueError('lee_filter_enl requires a measured ENL; call measure_enl() '
                         'on a homogeneous area first and hold the value fixed')
    a = np.asarray(img, dtype=np.float32)
    ok = np.isfinite(a) if valid is None else (valid & np.isfinite(a))
    w = uniform_filter(ok.astype(np.float32), size=size, mode='nearest')
    x = np.where(ok, a, 0.0)
    mean = uniform_filter(x, size=size, mode='nearest') / np.maximum(w, 1e-8)
    mean_sq = uniform_filter(x * x, size=size, mode='nearest') / np.maximum(w, 1e-8)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    noise = float(np.nanmean(np.where(ok, a, np.nan))) ** 2 / max(enl, 1e-6)
    k = var / (var + noise + 1e-6)
    out = mean + k * (a - mean)
    return np.where(ok, out, np.nan).astype(np.float32)


def enl_candidates(sar, valid=None, size=31, top=5):
    """The most homogeneous windows of one tile, with their ENL.

    Ranking windows by lowest local coefficient of variation, then reading the ENL off
    the winner, is biased high: the selection picks the quietest patch on purpose. That
    bias is acceptable only because the value is inspected and frozen before use.
    """
    a = np.asarray(sar, dtype=np.float32)
    ok = np.isfinite(a) if valid is None else (valid & np.isfinite(a))
    w = uniform_filter(ok.astype(np.float32), size=size, mode='nearest')
    x = np.where(ok, a, 0.0)
    mean = uniform_filter(x, size=size, mode='nearest') / np.maximum(w, 1e-8)
    mean_sq = uniform_filter(x * x, size=size, mode='nearest') / np.maximum(w, 1e-8)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    cv = np.sqrt(var) / np.maximum(mean, 1e-6)
    cv = np.where(w > 0.999, cv, np.inf)
    flat = np.argsort(cv, axis=None)[:top * 4]
    out, seen = [], set()
    for idx in flat:
        r, c = np.unravel_index(idx, cv.shape)
        r = int(np.clip(r, 0, cv.shape[0] - 1))
        c = int(np.clip(c, 0, cv.shape[1] - 1))
        if (r // size, c // size) in seen:
            continue
        seen.add((r // size, c // size))
        out.append({'row': r, 'col': c, 'window': int(size),
                    'mean': round(float(mean[r, c]), 2),
                    'std': round(float(np.sqrt(var[r, c])), 2),
                    'cv': round(float(cv[r, c]), 4),
                    'enl': round(float(1.0 / max(cv[r, c] ** 2, 1e-6)), 2)})
        if len(out) >= top:
            break
    return out


def measure_enl(dataset, ids=None, size=31, top=3, out_path=None):
    """Pick candidate homogeneous areas over several tiles and report a value to fix.

    This only proposes numbers. The choice has to be made (and written down) before any
    filtered-vs-unfiltered comparison, because a re-estimated ENL turns that comparison
    into a parameter search instead of an ablation.
    """
    ids = list(ids if ids is not None else dataset.ids)
    per_tile = []
    for tid in ids:
        t = dataset.load(tid)
        cand = enl_candidates(t['sar'], t['valid'], size=size, top=top)
        if cand:
            per_tile.append({'tile': tid, 'candidates': cand})
    values = sorted(c['enl'] for p in per_tile for c in p['candidates'])
    report = {
        'window': int(size),
        'tiles_scanned': len(ids),
        'candidate_values': values,
        'suggested_enl_median_of_candidates': round(float(np.median(values)), 2) if values else None,
        'per_tile': per_tile,
        'caveat': 'estimated on 8-bit display values, not calibrated intensity; treat as '
                  'a proxy, state it in the paper, and hold it fixed for every comparison',
        'decision_required': 'choose one value from candidate_values, record it, and pass it '
                             'to lee_filter_enl for both sides of the comparison',
    }
    if out_path is not None:
        import json as _json
        Path(out_path).write_text(_json.dumps(report, indent=2, ensure_ascii=False),
                                  encoding='utf-8')
    return report


# --------------------------------------------------------------------- dataset
class FloodTiles:
    """Minimal, framework-agnostic view over dataset_v2.

    >>> ds = FloodTiles('train')
    >>> x, y, m, tid = ds.input(0)      # (H, W, C) float32 in [0,1], labels, valid, id
    >>> ids = ds.ids                    # tile ids in this split
    """

    def __init__(self, split='train', root=DATA, ids=None):
        self.root = Path(root)
        self.index = {r['id']: r for r in read_index(root)}
        if ids is None:
            ids = read_splits(root)['ids'][split] if split else sorted(self.index)
        self.ids = list(ids)
        self.split = split

    def __len__(self):
        return len(self.ids)

    def load(self, i):
        tid = self.ids[i] if isinstance(i, (int, np.integer)) else i
        z = np.load(self.root / 'tiles' / f'{tid}.npz', allow_pickle=False)
        return {'id': tid, 'opt': z['opt'], 'sar': z['sar'],
                'label': z['label'], 'valid': z['valid'],
                'meta': json.loads(str(z['meta']))}

    def input(self, i, use_optical=True, use_sar=True, smooth_sar=False, enl=1.0,
              include_valid_channel=False):
        """Model input tensor plus label, valid mask and tile id.

        smooth_sar is off by default: whether the filter helps is an open question, so
        it has to be an explicit, reportable choice rather than baked into the data.

        NoData is written as 0, the same value as the darkest water. That is harmless
        over the valid area, but pass include_valid_channel=True when the model has to
        tell "no data" from "dark water" (relevant for the nine padded tiles).
        """
        t = self.load(i)
        sar = t['sar']
        if smooth_sar:
            sar = lee_filter_enl(sar, t['valid'], size=5, enl=enl)
        chans = []
        if use_optical:
            chans.extend(np.moveaxis(t['opt'], -1, 0).astype(np.float32) / 255.0)
        if use_sar:
            chans.append(np.where(np.isfinite(sar), sar, 0.0) / 255.0)
        if include_valid_channel:
            chans.append(t['valid'].astype(np.float32))
        x = np.stack(chans, axis=-1)
        y = t['label'].astype(np.float32)
        return x, y, t['valid'], t['id']

    # ---------------------------------------------------------------- helpers
    def to_arrays(self, limit=None):
        """Stack a whole split into memory (about 0.6 MB per tile uncompressed)."""
        ids = self.ids[:limit] if limit else self.ids
        tiles = [np.load(self.root / 'tiles' / f'{i}.npz') for i in ids]
        return (np.stack([t['opt'] for t in tiles]), np.stack([t['sar'] for t in tiles]),
                np.stack([t['label'] for t in tiles]), np.stack([t['valid'] for t in tiles]))

    def stats(self):
        idx = [self.index[i] for i in self.ids]
        lab = np.array([r['label_frac_of_valid'] for r in idx])
        return {'n': len(idx),
                'label_frac_mean': round(float(lab.mean()), 4),
                'label_frac_median': round(float(np.median(lab)), 4),
                'empty_tiles': int((lab == 0).sum()),
                'pixel_area_m2_mean': round(float(np.mean(
                    [r['pixel_area_m2'] for r in idx])), 2),
                'total_area_km2': round(float(sum(r['tile_area_km2'] for r in idx)), 2)}

    def export_ids(self, path):
        Path(path).write_text('\n'.join(self.ids) + '\n', encoding='utf-8')


def area_km2(mask, pixel_area_m2):
    """Ground area of a binary mask; pixel_area_m2 comes from the tile's latitude."""
    return float(mask.sum()) * float(pixel_area_m2) / 1e6


def summarise_areas(ds, preds):
    """Area error of predictions, per tile, with the true pixel area of each tile."""
    out = []
    for i, (tid, pred) in enumerate(zip(ds.ids, preds)):
        t = ds.load(tid)
        a_true = area_km2(t['label'], t['meta']['pixel_area_m2'])
        a_pred = area_km2((pred > 0.5) & t['valid'], t['meta']['pixel_area_m2'])
        out.append({'id': tid, 'area_true_km2': a_true, 'area_pred_km2': a_pred,
                    'rel_area_error': (a_pred - a_true) / a_true if a_true > 0 else np.nan})
    return out


if __name__ == '__main__':
    for split in ('train', 'val', 'test'):
        ds = FloodTiles(split)
        print(split, ds.stats())
    ds = FloodTiles('test')
    x, y, m, tid = ds.input(0)
    print('example', tid, x.shape, x.dtype, 'input range', float(x.min()), float(x.max()),
          'label mean', float(y.mean()), 'valid mean', float(m.mean()))

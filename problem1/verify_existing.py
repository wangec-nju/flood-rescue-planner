"""Independent audit of problem1 outputs. Does not modify preprocessed_dataset."""
from pathlib import Path
import json
import numpy as np
import tifffile as tf

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'paired_dataset'
OUT = ROOT / 'verify_report.json'
PRE = ROOT / 'preprocessed_dataset'
ALI = ROOT / 'alignment_check'


def meta(path):
    with tf.TiffFile(path) as t:
        p = t.pages[0]
        m = dict(t.geotiff_metadata)
        raster_type = m.get('GTRasterTypeGeoKey')
        tags = {k: (p.tags[k].dtype, p.tags[k].count) for k in p.tags
                if k in (33550, 33922, 34264, 34735, 34736, 34737, 42113)}
        shape = p.shape
        dtype = str(p.dtype)
        a = t.asarray()
    return m, raster_type, tags, shape, dtype, a


def main():
    groups = sorted(p for p in SRC.iterdir() if p.is_dir())
    report = {}

    # ---------- 1. integrity of the rewritten dataset ----------
    rows = []
    raster_types = set()
    zero_counts = []
    scales = []
    for d in groups:
        rec = {}
        for pat in ('before*', 'after*', 'label*'):
            s = next(d.glob(pat))
            p = PRE / d.name / s.name
            rec[pat] = (s, p)
        row = {'id': d.name}
        # label: must be byte identical
        ls, lp = rec['label*']
        row['label_bytes_identical'] = lp.read_bytes() == ls.read_bytes()
        # optical / sar
        for pat in ('before*', 'after*'):
            s, p = rec[pat]
            ms, rts, _, shp_s, dt_s, a_s = meta(s)
            mp, rtp, _, shp_p, dt_p, a_p = meta(p)
            row[pat + '_shape_ok'] = tuple(shp_s) == tuple(shp_p)
            row[pat + '_geotiff_equal'] = ms == mp
            row[pat + '_rastertype_src'] = int(rts)
            row[pat + '_nan_count'] = int(np.isnan(a_p).sum())
            if pat == 'before*':
                row['before_values_equal'] = bool(
                    np.allclose(a_p, a_s.astype(np.float32), equal_nan=True))
            else:
                row['sar_changed'] = not bool(
                    np.allclose(a_p, a_s.astype(np.float32), equal_nan=True))
                row['sar_zero_src'] = int((a_s == 0).sum())
                row['sar_zero_pre'] = int((a_p == 0).sum())
                zero_counts.append((int((a_s == 0).sum()), d.name))
            raster_types.add(int(rts))
            if pat == 'before*':
                scales.append((d.name, tuple(np.round(ms['ModelPixelScale'], 6))))
        rows.append(row)
    report['n_groups'] = len(groups)
    report['all_label_bytes_identical'] = all(r['label_bytes_identical'] for r in rows)
    report['all_shape_ok'] = all(r['before*_shape_ok'] and r['after*_shape_ok'] for r in rows)
    report['all_geotiff_metadata_equal'] = all(
        r['before*_geotiff_equal'] and r['after*_geotiff_equal'] for r in rows)
    report['all_optical_values_unchanged'] = all(r['before_values_equal'] for r in rows)
    report['all_sar_actually_filtered'] = all(r['sar_changed'] for r in rows)
    report['nan_counts_unique'] = sorted({r['before*_nan_count'] for r in rows} |
                                         {r['after*_nan_count'] for r in rows})
    report['src_raster_type_values'] = sorted(raster_types)
    report['sar_zero_pixels_total'] = int(sum(z for z, _ in zero_counts))
    report['sar_images_with_zero_pixels'] = sum(1 for z, _ in zero_counts if z > 0)
    worst = max(zero_counts) if zero_counts else None
    report['worst_zero_sample'] = ({'zeros': worst[0], 'id': worst[1]}
                                if worst else None)

    # resolution anomaly
    per = []
    for d in groups:
        ss = []
        for pat in ('before*', 'after*', 'label*'):
            m, *_ = meta(next(d.glob(pat)))
            ss.append(np.array(m['ModelPixelScale'][:2], dtype=float))
        ss = np.array(ss)
        rel = float(np.max((ss.max(0) - ss.min(0)) / ss.min(0)))
        per.append((rel, d.name))
    per.sort(reverse=True)
    report['resolution_worst5'] = [{'id': n, 'rel_diff': r} for r, n in per[:5]]

    # pixel size / tiepoint spread across tiles
    uniq_scales = sorted({s[1] for s in scales})
    report['unique_pixel_scales'] = [list(u) for u in uniq_scales]
    report['n_unique_pixel_scales'] = len(uniq_scales)

    # ---------- 2. the alignment resample: is any resampling needed at all? ----------
    d = SRC / '0001'
    det = {}
    for pat in ('before*', 'after*', 'label*'):
        m, rt, tags, shp, dt, _ = meta(next(d.glob(pat)))
        det[pat] = {'pixel_scale': m['ModelPixelScale'], 'tiepoint': m['ModelTiepoint'],
                    'raster_type': int(m['GTRasterTypeGeoKey']), 'shape': list(shp),
                    'crs_keys': {k: m.get(k) for k in
                                 ('GTModelTypeGeoKey', 'GeographicTypeGeoKey',
                                  'ProjectedCSTypeGeoKey', 'GTRasterTypeGeoKey')}}
    report['sample0001_georef'] = det

    # grid offsets of before/after relative to label, in pixels
    lm, *_ = meta(next(d.glob('label*')))
    offs = {}
    for pat in ('before*', 'after*'):
        sm, *_ = meta(next(d.glob(pat)))
        ts, tt = lm['ModelPixelScale'], lm['ModelTiepoint']
        ss, st = sm['ModelPixelScale'], sm['ModelTiepoint']
        x = tt[3] + (0 + .5 - tt[0]) * ts[0]
        y = tt[4] - (0 + .5 - tt[1]) * ts[1]
        ix = (x - st[3]) / ss[0] + st[0] - .5
        iy = (st[4] - y) / ss[1] + st[1] - .5
        # far corner too
        x2 = tt[3] + (255 + .5 - tt[0]) * ts[0]
        y2 = tt[4] - (255 + .5 - tt[1]) * ts[1]
        ix2 = (x2 - st[3]) / ss[0] + st[0] - .5
        iy2 = (st[4] - y2) / ss[1] + st[1] - .5
        offs[pat] = {'index_of_label_px0': [float(ix), float(iy)],
                     'index_of_label_px255': [float(ix2), float(iy2)]}
    report['label_grid_offsets'] = offs

    # what does the npz actually contain
    z = np.load(ALI / 'sample_0001_aligned.npz')
    vm = z['valid_mask']
    inv = ~vm
    report['npz'] = {
        'keys': list(z.keys()),
        'valid_fraction': float(vm.mean()),
        'invalid_total': int(inv.sum()),
        'invalid_on_1px_border': int(inv[1:-1, 1:-1].sum()),
        'invalid_by_edge': {'top': int(inv[0].sum()), 'bottom': int(inv[-1].sum()),
                            'left': int(inv[:, 0].sum()), 'right': int(inv[:, -1].sum())},
        'nan_in_aligned_sar': int(np.isnan(z['after']).sum()),
        'nan_in_aligned_optical': int(np.isnan(z['before']).sum()),
        'label_pixels_lost': int((z['label'] == 1)[inv].sum()),
    }

    # ---------- 3. Lee filter quality ----------
    def enl(img):
        v = img[np.isfinite(img) & (img > 0)]
        return float(v.mean() ** 2 / v.var())

    def lee_pdf(a, size=5):
        from scipy.ndimage import uniform_filter
        valid = np.isfinite(a)
        w = uniform_filter(valid.astype(np.float32), size)
        x = np.where(valid, a, 0)
        mean = uniform_filter(x, size) / np.maximum(w, 1e-8)
        ms = uniform_filter(x * x, size) / np.maximum(w, 1e-8)
        var = np.maximum(ms - mean * mean, 0)
        k = var / (var + np.nanvar(a) + 1e-6)
        return mean + k * (a - mean), k, var

    def lee_enl(a, size=5, enl_fixed=1.0):
        from scipy.ndimage import uniform_filter
        valid = np.isfinite(a)
        w = uniform_filter(valid.astype(np.float32), size)
        x = np.where(valid, a, 0)
        mean = uniform_filter(x, size) / np.maximum(w, 1e-8)
        ms = uniform_filter(x * x, size) / np.maximum(w, 1e-8)
        var = np.maximum(ms - mean * mean, 0)
        noise = (np.nanmean(a) ** 2) / enl_fixed
        k = var / (var + noise + 1e-6)
        return mean + k * (a - mean), k

    lf = {}
    for name in ('0001', '0500', '0900'):
        a, = [tf.imread(PRE / name / f.name) for f in (PRE / name).glob('after*')]
        b = tf.imread(next((SRC / name).glob('after*'))).astype(np.float32)
        k = float(np.nanmean(lee_pdf(b)[1]))
        fixed, k2 = lee_enl(b)
        lf[name] = {
            'enl_src': round(enl(b), 2),
            'enl_after_current_filter': round(enl(a), 2),
            'mean_k_current': round(k, 3),
            'mean_k_enl_based': round(float(np.nanmean(k2)), 3),
            'rmse_current_vs_enlB': round(float(np.sqrt(np.nanmean((a - fixed) ** 2))), 2),
            'std_src': round(float(np.nanstd(b)), 2),
            'std_current': round(float(np.nanstd(a)), 2),
            'std_enlB': round(float(np.nanstd(fixed)), 2),
            'p99_shift': round(float(np.nanpercentile(a - b, 99)), 2),
        }
    report['lee_filter'] = lf

    # ---------- 4. does the label mean pre-existing water or new inundation? ----------
    rng = np.random.default_rng(0)
    pick = [groups[i] for i in rng.choice(len(groups), 60, replace=False)]
    pre_w = []; in_lab = []; sar_w = []
    for d in pick:
        b = tf.imread(next(d.glob('before*'))).astype(np.float32)
        s = tf.imread(next(d.glob('after*'))).astype(np.float32)
        l = tf.imread(next(d.glob('label*'))).astype(bool)
        ndwi = (b[..., 1] - b[..., 3]) / (b[..., 1] + b[..., 3] + 1e-6)
        pre_w.append(ndwi > 0.1)
        in_lab.append(l)
        sar_w.append(s < 50)
    pre_w = np.concatenate(pre_w); in_lab = np.concatenate(in_lab); sar_w = np.concatenate(sar_w)
    report['label_semantics'] = {
        'pixels': int(pre_w.size),
        'label_fraction': round(float(in_lab.mean()), 4),
        'preexisting_water_fraction': round(float(pre_w.mean()), 4),
        'P(prewater|label)': round(float(pre_w[in_lab].mean()), 4),
        'P(label|prewater)': round(float(in_lab[pre_w].mean()), 4),
        'P(darkSAR|label)': round(float(sar_w[in_lab].mean()), 4),
        'P(label|darkSAR)': round(float(in_lab[sar_w].mean()), 4),
        'iou_label_darkSAR': round(float((in_lab & sar_w).sum() /
                                        max((in_lab | sar_w).sum(), 1)), 4),
    }

    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ('sample0001_georef',)}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

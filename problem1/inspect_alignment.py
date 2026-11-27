from pathlib import Path
import json
import numpy as np
import tifffile as tf
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'alignment_check'
OUT.mkdir(exist_ok=True)

def read(path):
    with tf.TiffFile(path) as t:
        return t.asarray(), t.geotiff_metadata

def resample(a, source, target, shape):
    # Pixel-is-area: map destination pixel centres to source pixel centres.
    sy, sx = np.indices(shape, dtype=np.float64)
    ts = target['ModelPixelScale']; tt = target['ModelTiepoint']
    ss = source['ModelPixelScale']; st = source['ModelTiepoint']
    x = tt[3] + (sx + .5 - tt[0]) * ts[0]
    y = tt[4] - (sy + .5 - tt[1]) * ts[1]
    ix = (x - st[3]) / ss[0] + st[0] - .5
    iy = (st[4] - y) / ss[1] + st[1] - .5
    valid = (ix >= 0) & (ix <= a.shape[1]-1) & (iy >= 0) & (iy <= a.shape[0]-1)
    bands = a[..., None] if a.ndim == 2 else a
    result = np.stack([map_coordinates(b.astype(np.float32), [iy, ix], order=1,
                       mode='constant', cval=np.nan, prefilter=False)
                       for b in np.moveaxis(bands, -1, 0)], axis=-1)
    return (result[..., 0] if a.ndim == 2 else result), valid

def show(ax, data, title, label=None):
    lo, hi = np.nanpercentile(data, [2, 98])
    ax.imshow(data, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    if label is not None:
        ax.contour(label == 1, levels=[.5], colors=['#ff4747'], linewidths=.6)
    ax.set_title(title, fontsize=10); ax.axis('off')

def main():
    folder = ROOT.parent / 'paired_dataset' / '0001'
    before, bm = read(next(folder.glob('before*')))
    after, am = read(next(folder.glob('after*')))
    label, lm = read(next(folder.glob('label*')))
    for m in [bm, am, lm]:
        assert int(m['GTModelTypeGeoKey']) == 2
        assert int(m['GTRasterTypeGeoKey']) == 1
        assert np.isclose(m['GeogSemiMajorAxisGeoKey'],6378137)
        assert np.isclose(m['GeogInvFlatteningGeoKey'],298.257223563)
    aligned_before, vb = resample(before, bm, lm, label.shape)
    aligned_after, va = resample(after, am, lm, label.shape)
    valid = vb & va
    np.savez_compressed(OUT / 'sample_0001_aligned.npz', before=aligned_before,
                        after=aligned_after, label=label, valid_mask=valid)
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))
    for k in range(4): show(axs.flat[k], before[..., k], f'Optical band {k+1} (order unconfirmed)')
    show(axs.flat[4], after, 'Post-disaster SAR: stored uint8 values')
    axs.flat[5].imshow(label, cmap='gray', vmin=0, vmax=1)
    axs.flat[5].set_title('Label: white = 1; black = 0'); axs.flat[5].axis('off')
    fig.suptitle('Sample 0001 / original ID 1001 | each panel stretched independently')
    fig.tight_layout(); fig.savefig(OUT/'sample_0001_bands.png',dpi=160); plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    show(axs[0,0], before[...,0], 'Original optical band 1 + label boundary', label)
    show(axs[0,1], aligned_before[...,0], 'Optical resampled to label grid', label)
    show(axs[1,0], after, 'Original SAR + label boundary', label)
    show(axs[1,1], aligned_after, 'SAR resampled to label grid', label)
    fig.suptitle('Red = label 1 boundary | geometric correction, not proven registration')
    fig.tight_layout(); fig.savefig(OUT/'sample_0001_alignment.png',dpi=180); plt.close(fig)
    report = {'sample':'0001','reference':'label grid; label unchanged',
              'valid_pixels':int(valid.sum()),'total_pixels':int(valid.size),
              'valid_fraction':float(valid.mean()),
              'label_values':np.unique(label).tolist(),
              'note':'Bilinear interpolation of stored image values; no dB conversion. Outside support is NaN. Band names and label meaning unconfirmed.'}
    (OUT/'sample_0001_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()

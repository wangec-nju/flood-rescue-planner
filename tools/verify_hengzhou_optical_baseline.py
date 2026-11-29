#!/usr/bin/env python3
"""Independent sampled optical-baseline consistency audit, never accuracy validation."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from hengzhou_data_paths import legacy_raster_path

CODES = {0: 'dry', 1: 'persistent', 2: 'gain', 3: 'retreat', 255: 'unknown'}
BANDS = ['B02', 'B03', 'B04', 'B08', 'B11', 'B12']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def recompute(raw, masks, days, day_mask, post, post_mask):
    """Use order comparisons, not producer normalized-difference implementation."""
    require(raw.shape[0] == 6 and raw.shape == masks.shape, 'six band shape')
    require(np.isin(post, [0, 1, 255]).all(), 'post code')
    require(np.array_equal(post_mask, post != 255), 'post nodata mask')
    values = raw.astype(np.float64)
    g, n, s = values[1], values[3], values[4]
    valid = masks.all(axis=0) & np.isfinite(values).all(axis=0) & (values >= 0).all(axis=0)
    valid &= day_mask & (days > 0)
    valid &= np.isfinite(g+n) & np.isfinite(g+s) & (g+n > 0) & (g+s > 0)
    before = (g > n) & (g > s)
    result = np.full(days.shape, 255, np.uint8)
    common = valid & post_mask
    result[common & ~before & (post == 0)] = 0
    result[common & before & (post == 1)] = 1
    result[common & ~before & (post == 1)] = 2
    result[common & before & (post == 0)] = 3
    return result


def check_counts(hist, reported):
    counts = {name: int(hist[code]) for code, name in CODES.items()}
    counts.update(common_valid=sum(counts[n] for n in ('dry', 'persistent', 'gain', 'retreat')),
                  baseline_candidate_common=counts['persistent']+counts['retreat'],
                  later_candidate_common=counts['persistent']+counts['gain'],
                  net=counts['gain']-counts['retreat'])
    require(int(hist.sum()) == sum(counts[n] for n in CODES.values()), 'unexpected transition codes')
    for k, v in counts.items():
        require(reported[k]['pixels'] == v, 'histogram mismatch: '+k)
        require(abs(reported[k]['projected_grid_km2']-v/10000) < 1e-9, 'area mismatch: '+k)
    return counts


def header(ds, grid, count, dtype, nodata=None):
    require(ds.shape == (grid['H'], grid['W']) and ds.count == count, 'header shape: '+ds.name)
    require(ds.crs == rasterio.crs.CRS.from_epsg(32649), 'header CRS: '+ds.name)
    require(ds.transform == from_origin(grid['x0'], grid['y1'], 10, 10), 'header transform: '+ds.name)
    require(all(t == dtype for t in ds.dtypes), 'header dtype: '+ds.name)
    require(all(Path(f).resolve() == Path(ds.name).resolve() for f in ds.files), 'unbound sidecar: '+ds.name)
    if nodata is not None:
        require(ds.nodata == nodata, 'header nodata: '+ds.name)
    return dict(shape=list(ds.shape), count=ds.count, dtypes=list(ds.dtypes), crs=str(ds.crs),
                transform=list(ds.transform), nodata_repr=str(ds.nodata), descriptions=list(ds.descriptions),
                scales=list(ds.scales), offsets=list(ds.offsets))


def verify(report_path, data_dir, candidate_dir):
    report_path, data_dir, candidate_dir = map(Path, (report_path, data_dir, candidate_dir))
    report = json.loads(report_path.read_bytes())
    p = report['provenance']; grid = report['grid']
    require(report['status'] == 'completed_unvalidated' and report['noGT'] and report['noeventfloodattribution'], 'scientific limitation flags')
    require(report['declared_band_order'] == BANDS, 'band declaration')
    bindings = {}
    def bind(path, expected=None):
        path = Path(path).resolve(); actual = sha(path)
        require(expected is None or actual == expected, 'SHA256 mismatch: '+str(path))
        bindings[str(path)] = actual
        return path
    bind(report_path); bind(__file__)
    bind(p['audit_manifest_path'], p['audit_manifest_sha256'])
    receipt_path = bind(p['candidate_verification_receipt_path'], p['candidate_verification_receipt_sha256'])
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt['status'] == 'passed_numerical_spatial_consistency', 'candidate receipt status')
    bind(candidate_dir/'diagnostics.json', p['candidate_diagnostics_sha256'])
    bind(data_dir/'grid.json', p['input_sha256']['grid.json'])
    require(json.loads((data_dir/'grid.json').read_bytes()) == grid, 'grid JSON mismatch')
    asset = p['release_assets']['s2_pre_mosaic.tif']
    base_path = bind(asset['path'], asset['sha256'])
    asset_receipt = bind(asset['receipt_path'], asset['receipt_sha256'])
    ar = json.loads(asset_receipt.read_bytes())
    require(ar['independent_final_sha256'] == asset['sha256'] and ar['asset_id'] == asset['asset_id'], 'asset receipt binding')
    doy_path = bind(legacy_raster_path(data_dir, 's2_pre_doy.tif'), p['input_sha256']['s2_pre_doy.tif'])
    output = dict(status='passed_numerical_spatial_consistency', scope='full transition histograms and deterministic 64x64 source patch recomputation; not exhaustive source recomputation', noGT=True, noeventfloodattribution=True, headers={}, dates={})
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64*1024*1024))
        base = stack.enter_context(rasterio.open(base_path)); doy = stack.enter_context(rasterio.open(doy_path))
        bh = header(base, grid, 6, 'uint16')
        output['headers']['baseline'] = bh
        recorded = report['actual_baseline_header']
        require(all(recorded[k] == v for k,v in bh.items()), 'recorded baseline header mismatch')
        require(list(base.descriptions) == BANDS, 'actual band order')
        require(len(set(base.scales)) == 1 and base.scales[0]>0 and all(v==0 for v in base.offsets), 'radiometric scale/offset')
        output['headers']['doy'] = header(doy, grid, 1, 'uint16')
        for date, info in report['outputs'].items():
            post_name = f's2_{date}_candidate.tif'
            post_path = bind(candidate_dir/post_name, p['input_sha256'][post_name])
            require(receipt['output_sha256'][post_name] == bindings[str(post_path)], 'candidate receipt output')
            out_path = bind(report_path.parent/info['file'], info['sha256'])
            post = stack.enter_context(rasterio.open(post_path)); out = stack.enter_context(rasterio.open(out_path))
            output['headers'][post_name] = header(post, grid, 1, 'uint8', 255)
            output['headers'][info['file']] = header(out, grid, 1, 'uint8', 255)
            hist = np.zeros(256, np.int64); first = {}
            for r in range(0, out.height, 128):
                win = Window(0, r, out.width, min(128, out.height-r))
                a = out.read(1, window=win)
                require(np.array_equal(out.read_masks(1, window=win)>0, a != 255), 'output nodata mask')
                hist += np.bincount(a.ravel(), minlength=256)
                for code in CODES:
                    if code not in first:
                        ix = np.flatnonzero(a == code)
                        if len(ix): first[code] = [r+int(ix[0])//out.width, int(ix[0])%out.width]
            counts = check_counts(hist, report['transitions'][date])
            anchors = [(r,c) for r in (0, out.height//2, out.height-1) for c in (0,out.width//2,out.width-1)] + [tuple(x) for x in first.values()]
            windows = sorted({(min(max(r-32,0),max(0,out.height-64)), min(max(c-32,0),max(0,out.width-64))) for r,c in anchors})
            patches = []
            for r,c in windows:
                win = Window(c,r,min(64,out.width),min(64,out.height))
                expected = recompute(base.read(window=win), base.read_masks(window=win)>0, doy.read(1,window=win), doy.read_masks(1,window=win)>0, post.read(1,window=win), post.read_masks(1,window=win)>0)
                actual = out.read(1,window=win)
                require(np.array_equal(expected, actual), f'patch mismatch {date} row={r} col={c} differing={np.count_nonzero(expected!=actual)}')
                patches.append(dict(row=r,col=c,height=int(win.height),width=int(win.width),pixels=int(actual.size)))
            output['dates'][date] = dict(counts=counts,first_class_pixels=first,patches=patches,patch_pixels=sum(x['pixels'] for x in patches))
        dh = np.zeros(65536,np.int64)
        for r in range(0,doy.height,128):
            win=Window(0,r,doy.width,min(128,doy.height-r)); a=doy.read(1,window=win)
            valid=(doy.read_masks(1,window=win)>0)&(a>0)
            dh += np.bincount(a[valid],minlength=65536)
        observed={str(i):int(dh[i]) for i in np.flatnonzero(dh)}
        require(observed == report['doy']['positive_histogram'], 'DOY full histogram mismatch')
        output['doy'] = dict(positive_histogram=observed, doy94_fraction=float(dh[94]/dh.sum()), limitation='If Jan1=1 in calendar 2026, DOY94 is April4. Dominant baseline is not immediately pre-event; dates and flood accuracy are not independently authenticated.')
    require(all(sha(path)==digest for path,digest in bindings.items()), 'bound file changed during verification')
    output['bound_sha256'] = bindings
    output['not_verified'] = ['flood accuracy or event attribution', 'scene provenance/calendar origin', 'terrain strata numerical recomputation', 'all source pixels outside sampled patches']
    return output


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report',required=True); ap.add_argument('--data-dir',required=True)
    ap.add_argument('--candidate-dir',required=True); ap.add_argument('--output',required=True)
    a=ap.parse_args(); destination=Path(a.output)
    require(not destination.exists(),'refuse overwrite receipt')
    try:
        result=verify(a.report,a.data_dir,a.candidate_dir)
    except Exception as exc:
        result=dict(status='failed',error_type=type(exc).__name__,error=str(exc),report_path=a.report,tool_sha256=sha(__file__))
        with destination.open('x') as f: json.dump(result,f,indent=2)
        raise
    with destination.open('x') as f: json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps(dict(status=result['status'],output=str(destination),dates=result['dates'])))

if __name__=='__main__':
    main()

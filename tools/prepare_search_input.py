"""Standalone optical/SAR preprocessing; no workspace or ground truth required.

CLI: --optical 4-band-uint8.tif --sar 1-band-uint8.tif --grid grid.json
     --output aligned.npz
Grid JSON: {"crs":"EPSG:4326","width":256,"height":256,"transform":[a,b,c,d,e,f]}
The transform is affine row-major order, NOT GDAL geotransform order; 9 values
ending in [0,0,1] are also accepted. The key "affine" may replace "transform".
Output contains only x/input_mask; <output>.receipt.json records source hashes.
Dependencies: numpy, rasterio and Python's standard library. No band/region/grid
inference is performed. Optical bands retain stored order, then one SAR band.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import Affine

FROZEN_WARP_FUNCTION_SHA256 = 'b6995584bbdb3416b93baf7aa7a51aa12122c713191a7eb37ae9436cc4377748'
FROZEN_SOURCE_FILE_SHA256 = 'be661f38434447aa54536ad3ca0d9e6e6c55a99e0c8a44786210fb4d11808f90'


def warp_input(path, profile, count):
    """Warp DN bilinearly and source masks independently with nearest neighbour."""
    shape = (count, profile["height"], profile["width"])
    result = np.full(shape, np.nan, dtype="float32")
    masks = np.zeros(shape, dtype="uint8")
    with rasterio.open(path) as src:
        if src.count != count or any(dtype != "uint8" for dtype in src.dtypes):
            raise ValueError(f"expected {count} uint8 bands: {path}")
        if src.crs is None or profile["crs"] is None:
            raise ValueError(f"missing CRS: {path}")
        metadata = dict(colorinterp=[value.name for value in src.colorinterp],
                        descriptions=list(src.descriptions), nodata=src.nodata,
                        mask_flags=[[value.name for value in flags] for flags in src.mask_flag_enums],
                        transform=list(src.transform), crs=str(src.crs))
        source = src.read().astype("float32")
        # The fourth stored channel is empirically variable and its alpha
        # interpretation is unverified. Do not let GDAL's automatic alpha mask
        # silently choose the experiment domain. Honor explicit nodata only.
        source_masks = np.isfinite(source)
        for band, nodata in enumerate(src.nodatavals):
            if nodata is not None:
                source_masks[band] &= source[band] != nodata
        source[~source_masks] = np.nan
        kwargs = dict(src_transform=src.transform, src_crs=src.crs,
                      dst_transform=profile["transform"], dst_crs=profile["crs"],
                      num_threads=1, init_dest_nodata=True)
        for band in range(count):
            reproject(source[band], result[band], src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.bilinear, **kwargs)
            reproject(source_masks[band].astype("uint8"), masks[band],
                      src_nodata=0, dst_nodata=0, resampling=Resampling.nearest, **kwargs)
    return result, (masks > 0) & np.isfinite(result), metadata


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def function_sha256():
    text = Path(__file__).read_text()
    nodes = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'warp_input']
    require(len(nodes) == 1, 'missing embedded warp definition')
    return hashlib.sha256(ast.get_source_segment(text, nodes[0]).encode()).hexdigest()


def parse_grid(value):
    require(isinstance(value, dict), 'grid must be a JSON object')
    transform_keys = {'affine', 'transform'} & set(value)
    require(len(transform_keys) == 1, 'specify exactly one affine/transform key')
    key = next(iter(transform_keys))
    require(set(value) == {'crs', 'height', 'width', key}, 'grid requires only explicit CRS, width, height, affine/transform')
    require(type(value['width']) is int and type(value['height']) is int
            and value['width'] == value['height'] == 256, 'grid must be exactly 256x256')
    require(isinstance(value['crs'], str) and value['crs'].strip(), 'missing explicit grid CRS')
    try:
        crs = rasterio.crs.CRS.from_user_input(value['crs'])
    except Exception as exc:
        raise ValueError('invalid grid CRS') from exc
    matrix = value[key]
    require(isinstance(matrix, list) and len(matrix) in (6, 9)
            and all(type(v) in (int, float) and math.isfinite(v) for v in matrix), 'affine must contain 6 or 9 finite numeric values')
    require(len(matrix) == 6 or matrix[6:] == [0, 0, 1], 'non-affine final matrix row')
    transform = Affine(*matrix[:6])
    require(math.isfinite(transform.determinant) and transform.determinant != 0, 'singular/nonfinite affine grid')
    corners = [(transform.a*x+transform.b*y+transform.c, transform.d*x+transform.e*y+transform.f)
               for x in (0, 256) for y in (0, 256)]
    require(np.isfinite(corners).all(), 'nonfinite grid bounds')
    return {'width': 256, 'height': 256, 'crs': crs, 'transform': transform}


def prepare(optical, sar, grid_path, output):
    optical, sar, grid_path, output = map(lambda p: Path(p).resolve(), (optical, sar, grid_path, output))
    receipt_path = output.with_name(output.name+'.receipt.json')
    require(output.suffix.lower() == '.npz', 'output must use .npz suffix')
    require(not output.exists() and not receipt_path.exists(), 'refuse existing output or receipt')
    require(len({optical, sar, grid_path, output, receipt_path}) == 5, 'source/output paths must be distinct')
    require(function_sha256() == FROZEN_WARP_FUNCTION_SHA256, 'embedded frozen warp function changed')
    script_hash = sha(Path(__file__))
    hashes = {role: sha(path) for role, path in (('optical', optical), ('sar', sar), ('grid', grid_path))}
    profile = parse_grid(json.loads(grid_path.read_text()))
    optical_x, optical_mask, optical_meta = warp_input(optical, profile, 4)
    sar_x, sar_mask, sar_meta = warp_input(sar, profile, 1)
    image = np.concatenate([optical_x, sar_x], axis=0)
    input_mask = np.all(np.concatenate([optical_mask, sar_mask], axis=0), axis=0)
    image[:, ~input_mask] = np.nan
    x = np.nan_to_num(image, nan=0.).astype('float32')/255.
    require(x.dtype == np.float32 and x.shape == (5, 256, 256) and input_mask.dtype == np.bool_
            and np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all() and (x[:, ~input_mask] == 0).all(), 'normalized input contract failed')
    for role, path in (('optical', optical), ('sar', sar), ('grid', grid_path)):
        require(sha(path) == hashes[role], 'source changed during preprocessing: '+role)
    require(sha(Path(__file__)) == script_hash, 'preprocessor source changed while running')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream, x=x, input_mask=input_mask)
    receipt = {'status': 'complete', 'scope': 'input-only-alignment-and-normalization',
        'script_sha256': script_hash, 'frozen_warp_source': 'run_attachment1.py:warp_input',
        'frozen_warp_function_sha256': FROZEN_WARP_FUNCTION_SHA256, 'frozen_source_file_sha256': FROZEN_SOURCE_FILE_SHA256,
        'sources': {role: {'path': str(path), 'sha256': hashes[role]} for role, path in (('optical', optical), ('sar', sar), ('grid', grid_path))},
        'grid': {'crs': str(profile['crs']), 'height': 256, 'width': 256, 'transform': list(profile['transform'])},
        'source_metadata': {'optical': optical_meta, 'sar': sar_meta},
        'input_contract': {'optical': '4 stored-order uint8 bands', 'sar': '1 uint8 band',
            'data_resampling': 'bilinear', 'mask_resampling': 'nearest', 'mask': 'all-five-band finite/explicit-nodata/footprint intersection; no implicit alpha or labels',
            'normalization': 'float32 DN /255; all five channels zero outside common input_mask'},
        'output_path': str(output), 'output_sha256': sha(output), 'arrays': ['x', 'input_mask'],
        'x_sha256': hashlib.sha256(x.tobytes(order='C')).hexdigest(),
        'input_mask_sha256': hashlib.sha256(input_mask.tobytes(order='C')).hexdigest(),
        'input_pixels': int(input_mask.sum()), 'raster_files_opened': [str(optical), str(sar)],
        'ground_truth_opened': False, 'prediction_performed': False, 'training_performed': False,
        'versions': {'numpy': np.__version__, 'rasterio': rasterio.__version__, 'gdal': rasterio.__gdal_version__}}
    with receipt_path.open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optical', type=Path, required=True)
    parser.add_argument('--sar', type=Path, required=True)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = prepare(args.optical, args.sar, args.grid, args.output)
    print(json.dumps({'status': receipt['status'], 'output': receipt['output_path'],
                      'receipt': str(args.output.resolve())+'.receipt.json', 'input_pixels': receipt['input_pixels']}))


if __name__ == '__main__':
    main()

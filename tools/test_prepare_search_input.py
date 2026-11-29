"""Synthetic input-only preprocessing tests; reference labels are never opened."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import Affine
from rasterio.warp import reproject, Resampling
import prepare_search_input as prep

ROOT = Path(__file__).resolve().parents[1]


def raster(path, values, transform=Affine(16, 0, 0, 0, -16, 256), crs='EPSG:3857', nodata=None, alpha=False):
    with rasterio.open(path, 'w', driver='GTiff', count=len(values), width=values.shape[2], height=values.shape[1],
                       dtype=values.dtype, transform=transform, crs=crs, nodata=nodata) as dst:
        dst.write(values)
        if alpha:
            dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic-raw-input-')
        self.root = Path(self.temp.name)
        self.optical, self.sar = self.root/'optical.tif', self.root/'sar.tif'
        optical = np.broadcast_to(np.array([50, 100, 150, 0], dtype=np.uint8)[:, None, None], (4, 16, 16)).copy()
        raster(self.optical, optical, alpha=True)
        raster(self.sar, np.full((1, 16, 16), 200, dtype=np.uint8))
        self.grid = dict(crs='EPSG:3857', width=256, height=256, transform=[1, 0, 0, 0, -1, 256])
        self.grid_path = self.root/'grid.json'
        self.grid_path.write_text(json.dumps(self.grid))
        self.output = self.root/'aligned.npz'

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_frozen_function_and_alpha_not_implicit_domain_mask(self):
        source = (ROOT/'tools/run_attachment1.py').read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'warp_input')
        frozen = ast.get_source_segment(source, node)
        self.assertEqual(hashlib.sha256(frozen.encode()).hexdigest(), prep.function_sha256())
        self.assertEqual(prep.sha(ROOT/'tools/run_attachment1.py'), prep.FROZEN_SOURCE_FILE_SHA256)
        with rasterio.open(self.optical) as src:
            self.assertFalse(src.read_masks(1).any())
        receipt = prep.prepare(self.optical, self.sar, self.grid_path, self.output)
        with np.load(self.output) as result:
            self.assertEqual(set(result.files), {'x', 'input_mask'})
            self.assertTrue(result['input_mask'].all())
            self.assertEqual(result['x'].dtype, np.float32)
            expected = np.broadcast_to(np.array([50, 100, 150, 0, 200], dtype=np.float32)[:, None, None]/255., (5, 256, 256))
            np.testing.assert_array_equal(result['x'], expected)
        self.assertFalse(receipt['ground_truth_opened'])
        self.assertEqual(receipt['input_pixels'], 65536)

    def test_explicit_nodata_changed_grid_and_all_channels_zero_outside(self):
        optical = np.broadcast_to(np.array([40, 80, 120, 160], dtype=np.uint8)[:, None, None], (4, 16, 16)).copy()
        optical[:, :4, :4] = 0
        source = self.root/'nodata.tif'
        raster(source, optical, nodata=0)
        grid = dict(self.grid, transform=[1, 0, 128, 0, -1, 256])
        self.grid_path.write_text(json.dumps(grid))
        receipt = prep.prepare(source, self.sar, self.grid_path, self.output)
        with np.load(self.output) as result:
            x, mask = result['x'], result['input_mask']
        self.assertTrue(mask.any())
        self.assertFalse(mask[:, 128:].any())
        self.assertTrue((x[:, ~mask] == 0).all())
        self.assertEqual(receipt['source_metadata']['optical']['nodata'], 0.)
        # Independent call to the exact frozen source, using no read_tile/GT.
        text = (ROOT/'tools/run_attachment1.py').read_text()
        node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'warp_input')
        namespace = {'np': np, 'rasterio': rasterio, 'reproject': reproject, 'Resampling': Resampling}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-warp-only>', 'exec'), namespace)
        profile = prep.parse_grid(grid)
        ox, om, _ = namespace['warp_input'](source, profile, 4)
        sx, sm, _ = namespace['warp_input'](self.sar, profile, 1)
        expected_mask = np.all(np.concatenate([om, sm]), axis=0)
        image = np.concatenate([ox, sx])
        image[:, ~expected_mask] = np.nan
        np.testing.assert_array_equal(x, np.nan_to_num(image, nan=0.).astype('float32')/255.)
        np.testing.assert_array_equal(mask, expected_mask)
        # Same target extent now includes explicit nodata, not just source edges.
        self.grid_path.write_text(json.dumps(self.grid))
        prep.prepare(source, self.sar, self.grid_path, self.root/'nodata-aligned.npz')
        with np.load(self.root/'nodata-aligned.npz') as result:
            self.assertFalse(result['input_mask'][:64, :64].any())
            self.assertTrue((result['x'][:, ~result['input_mask']] == 0).all())

    def test_invalid_grids_and_missing_source_crs_or_wrong_bands_dtype(self):
        bad_grids = [dict(self.grid, crs=''), dict(self.grid, crs='not-a-crs'), dict(self.grid, width=255),
            dict(self.grid, width=256.), dict(self.grid, transform=[0]*6), dict(self.grid, transform=[1]*7),
            dict(self.grid, transform=[1, 0, 0, 0, -1, 256, 0, 1, 1]), dict(self.grid, transform=[1, 0, float('nan'), 0, -1, 256]),
            dict(self.grid, transform=[True, 0, 0, 0, -1, 256]), dict(self.grid, affine=self.grid['transform'])]
        missing = dict(self.grid)
        del missing['crs']
        bad_grids.append(missing)
        for value in bad_grids:
            with self.assertRaises(ValueError):
                prep.parse_grid(value)
        for i, (count, dtype, crs) in enumerate([(3, np.uint8, 'EPSG:3857'), (4, np.uint16, 'EPSG:3857'), (4, np.uint8, None)]):
            path = self.root/f'bad-{i}.tif'
            raster(path, np.ones((count, 16, 16), dtype=dtype), crs=crs)
            with self.assertRaises(ValueError):
                prep.prepare(path, self.sar, self.grid_path, self.output)
            self.assertFalse(self.output.exists())
        self.assertEqual(prep.parse_grid(dict(crs='EPSG:3857', width=256, height=256, affine=self.grid['transform']+[0, 0, 1]))['transform'], Affine(*self.grid['transform']))

    def test_only_two_designated_rasters_are_opened_and_overwrite_refused(self):
        gt = self.root/'never-open-ground-truth.tif'
        gt.write_bytes(b'not a raster; must never be opened')
        opened = []
        original_open = rasterio.open
        def tracked(path, *args, **kwargs):
            path = Path(path).resolve()
            self.assertIn(path, (self.optical, self.sar))
            opened.append(str(path))
            return original_open(path, *args, **kwargs)
        with patch.object(prep.rasterio, 'open', side_effect=tracked):
            receipt = prep.prepare(self.optical, self.sar, self.grid_path, self.output)
        self.assertEqual(opened, [str(self.optical), str(self.sar)])
        self.assertEqual(receipt['raster_files_opened'], opened)
        with self.assertRaisesRegex(ValueError, 'existing output'):
            prep.prepare(self.optical, self.sar, self.grid_path, self.output)

    def test_single_script_runs_relocated_with_isolated_python(self):
        isolated = self.root/'unrelated'
        isolated.mkdir()
        script = isolated/'prepare_search_input.py'
        shutil.copyfile(Path(prep.__file__), script)
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        run = subprocess.run([sys.executable, '-I', str(script), '--optical', str(self.optical), '--sar', str(self.sar),
            '--grid', str(self.grid_path), '--output', str(self.output)], cwd=isolated, env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout+'\n'+run.stderr)
        with np.load(self.output) as output:
            self.assertEqual(set(output.files), {'x', 'input_mask'})
        receipt = json.loads(Path(str(self.output)+'.receipt.json').read_text())
        self.assertEqual(receipt['script_sha256'], prep.sha(script))
        self.assertEqual(receipt['frozen_warp_function_sha256'], prep.FROZEN_WARP_FUNCTION_SHA256)


if __name__ == '__main__':
    unittest.main(verbosity=2)

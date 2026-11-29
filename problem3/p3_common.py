"""Shared access layer for Problem 3 (Hengzhou).

Everything reads the same 10 m UTM grid defined in data/hengzhou/grid.json. Two rules baked
in here, because Problem 1 showed how easy it is to get them wrong:

  * SAR values are stored as (dB + 35) * 5 in uint8, with 0 meaning no data. Nothing in this
    file treats the stored integer as a physical quantity.
  * every area is converted with the projection's own scale factor, not with 100 m^2 per
    pixel. UTM 49N at this easting is off the central meridian by ~228 km, so a nominal 10 m
    pixel is not exactly 100 m^2.
"""
from pathlib import Path
import json

import numpy as np
import tifffile as tf
from pyproj import CRS, Transformer
from pyproj import Geod

ROOT = Path(__file__).resolve().parent


def _find(*rels):
    """Locate a data directory by walking up from this file.

    Works both in the working copy (APMCM/problem3/, data at APMCM/hengzhou1/) and inside the
    repository (APMCM/flood-rescue-planner/problem3/, data at .../data/hengzhou/).
    """
    here = Path(__file__).resolve()
    for base in here.parents:
        for r in rels:
            p = base / r
            if p.is_dir():
                return p
    return None


HZ_CANDIDATES = [p for p in (_find('hengzhou1/支撑材料/work/hz'),
                             _find('data/hengzhou')) if p]
if not HZ_CANDIDATES:
    raise FileNotFoundError('找不到横州数据目录（hengzhou1/ 或 data/hengzhou/）')
HZ = HZ_CANDIDATES[0]
CATALOG = _find('hengzhou1/catalog_search_2026', 'catalog_search_2026')

GRID = json.loads((HZ / 'grid.json').read_text())
W, H = GRID['W'], GRID['H']
X0, Y0, X1, Y1 = GRID['x0'], GRID['y0'], GRID['x1'], GRID['y1']
RES = 10.0
CRS_EPSG = GRID['crs']

S1_DATES = ['2026-05-22', '2026-06-03', '2026-06-15', '2026-06-27',
            '2026-07-04', '2026-07-16', '2026-07-28', '2026-08-09']
PRE_DATES = ['2026-05-22', '2026-06-03', '2026-06-15', '2026-06-27', '2026-07-04']
FLOOD_DATE = '2026-07-16'
POST_DATES = ['2026-07-16', '2026-07-28', '2026-08-09']


def path(name):
    for d in HZ_CANDIDATES:
        p = d / name
        if p.exists():
            return p
    raise FileNotFoundError(f'{name} not found in any of {HZ_CANDIDATES}')


# ---------------------------------------------------------------- SAR
def read_s1(date, pol):
    """Backscatter in dB, NaN where the stored value is 0."""
    a = tf.imread(path(f's1_{date}_{pol}.tif'))
    out = np.full(a.shape, np.nan, np.float32)
    m = a > 0
    out[m] = a[m].astype(np.float32) / 5.0 - 35.0
    return out


def read_static(name):
    """dem / slope / hand / occ / wc, float32 (wc is a class code)."""
    return tf.imread(path(f'static_{name}.tif'))


def read_s2(date, tile):
    """3 bands: MNDWI, NDWI, SCL. Index = (stored - 101) / 100, 0 means no coverage."""
    return tf.imread(path(f's2_{date}_{tile}.tif'))


# ---------------------------------------------------------------- geometry
_geod = Geod(ellps='WGS84')
_to_ll = Transformer.from_crs(CRS.from_user_input(CRS_EPSG), CRS.from_epsg(4326),
                              always_xy=True)


def pixel_area_by_row():
    """True area of one pixel (m^2) for each raster row, geodesically.

    UTM is not equal-area: the scale factor grows with distance from the central meridian,
    and this grid sits ~228 km west of it, so a nominal 10 m pixel is about 100.05 m^2.
    Rows differ from each other only slightly, but computing them costs a fraction of a
    second and removes an avoidable approximation.
    """
    out = np.empty(H, np.float64)
    xm = 0.5 * (X0 + X1)
    for r in range(H):
        y = Y1 - (r + 0.5) * RES
        lon0, lat0 = _to_ll.transform(xm, y)
        lon1, lat1 = _to_ll.transform(xm + RES, y)
        lon2, lat2 = _to_ll.transform(xm, y + RES)
        _, _, a = _geod.inv(lon0, lat0, lon1, lat1)
        _, _, b = _geod.inv(lon0, lat0, lon2, lat2)
        out[r] = a * b
    return out


def area_km2(mask, pix_area):
    """Sum of true pixel areas over a boolean mask, in km^2."""
    rows = np.flatnonzero(np.any(mask, axis=1))
    if rows.size == 0:
        return 0.0
    return float((mask.sum(axis=1)[rows] * pix_area[rows]).sum() / 1e6)


# ---------------------------------------------------------------- masks
def terrain_masks(slope_max=5.0, hand_max=10.0, occ_max=50.0):
    """Floodplain where water can actually pond; excludes radar shadow on steep ground and
    areas that are water most of the year."""
    slope = read_static('slope')
    hand = read_static('hand')
    occ = read_static('occ')
    return {'slope_ok': slope <= slope_max,
            'hand_ok': hand <= hand_max,
            'not_permanent': occ <= occ_max,
            'plain': (slope <= slope_max) & (hand <= hand_max) & (occ <= occ_max)}


def describe():
    return {'grid': GRID, 'crs': CRS_EPSG, 'res_m': RES,
            's1_dates': S1_DATES, 'pre': PRE_DATES, 'flood': FLOOD_DATE, 'post': POST_DATES}

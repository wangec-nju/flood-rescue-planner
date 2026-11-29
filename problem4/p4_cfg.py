"""Variant switch for the Problem 4 and 5 chains.

The exposure and siting results were first built on the optical map (12.66 km2 inside the county,
imaged 2026-07-13, seven days into recession). Problem 3 then established that the peak-date GF-3B
scene of 07-07 sees 122.41 km2 of new water. Keeping both means the paper reports one flood for the
hazard and a ten-times smaller one for the exposure, which cannot be right.

So the chain can now run on either mask. Set P4_VARIANT=gf3 for the SAR new-water product; the
default keeps the optical one so nothing that already exists is disturbed.

The SAR mask is 20 m; it is upsampled to the 10 m grid and cropped to that grid's exact shape, so
every downstream aggregation still runs on one common grid. The 48.9% swath coverage of the county
is a property of the mask and is carried in the limitations rather than corrected here.
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VARIANT = os.environ.get('P4_VARIANT', 'optical').lower()
P3 = ROOT.parent / 'problem3' / 'results'


def base(name):
    """Output directory for a stage, suffixed for the non-default variant."""
    d = ROOT / 'results' / (name if VARIANT == 'optical' else f'{name}_gf3')
    d.mkdir(parents=True, exist_ok=True)
    return d


def flood_mask():
    """Inundation mask on the 10 m grid used by every Problem 4 stage."""
    optical = np.load(P3 / 'p3_flood' / 'flood_mask.npy')
    if VARIANT != 'gf3':
        return optical
    m20 = np.load(P3 / 'p3_gf3_map' / 'new_water_gf3.npy')
    H, W = optical.shape
    up = np.repeat(np.repeat(m20, 2, axis=0), 2, axis=1)
    out = np.zeros((H, W), bool)
    h, w = min(H, up.shape[0]), min(W, up.shape[1])
    out[:h, :w] = up[:h, :w]
    return out


def units_csv():
    return ROOT / 'results' / ('p4_units' if VARIANT == 'optical' else 'p4_units_gf3') / 'units.csv'


def island_csv():
    return ROOT / 'results' / ('p4_island' if VARIANT == 'optical' else 'p4_island_gf3') / 'settled_units.csv'


def ranking_csv():
    return ROOT / 'results' / ('p4_mcdm2' if VARIANT == 'optical' else 'p4_mcdm2_gf3') / 'ranking.csv'

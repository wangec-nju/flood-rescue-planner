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
    d = ROOT / 'results' / (name if VARIANT == 'optical' else f'{name}_{VARIANT}')
    d.mkdir(parents=True, exist_ok=True)
    return d


def flood_mask():
    """Inundation mask on the 10 m grid used by every Problem 4 stage."""
    optical = np.load(P3 / 'p3_flood' / 'flood_mask.npy')
    if VARIANT == 'model':
        # the mainline 22-channel model's own product, all channels fed; the new reference
        return np.load(P3 / 'p3_model_real' / 'prob.npy') >= 0.5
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
    return ROOT / 'results' / ('p4_units' if VARIANT == 'optical' else f'p4_units_{VARIANT}') / 'units.csv'


def island_csv():
    return ROOT / 'results' / ('p4_island' if VARIANT == 'optical' else f'p4_island_{VARIANT}') / 'settled_units.csv'


def ranking_csv():
    return ROOT / 'results' / ('p4_mcdm2' if VARIANT == 'optical' else f'p4_mcdm2_{VARIANT}') / 'ranking.csv'


# A road edge counts as cut only when at least this many of its sampled pixels are flooded.
# A single flooded sample is usually a speckle from thresholding or from the 20 m to 10 m
# upsample, and cutting on it fragments the network into pieces that do not exist on the ground:
# with 1 the model mask severed 1,522 edges into 1,397 components, with 3 it severs 399 into 328.
MIN_FLOODED_SAMPLES = 3


def cut_edges(flood, edges, min_samples=MIN_FLOODED_SAMPLES):
    """Boolean per edge: does the flood cut it?"""
    H, W = flood.shape
    cut = np.zeros(len(edges), bool)
    for i, e in enumerate(edges):
        r = np.clip(np.asarray(e[6]), 0, H - 1)
        c = np.clip(np.asarray(e[7]), 0, W - 1)
        if r.size:
            cut[i] = int(flood[r, c].sum()) >= min_samples
    return cut

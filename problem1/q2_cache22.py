"""Cache the 22-channel tensors once so the U-Net can train from a memmap.

Building 22 channels on the fly inside the training loop costs about 30 ms per tile per epoch,
which would dominate 50 epochs over 650 tiles. One pass to a float16 memmap on disk (2.3 GB) is
cheaper than paying that every epoch.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dataset import FloodTiles
import channels22 as C22

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'q2_unet22'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    idx = pd.read_csv(ROOT / 'dataset_v2' / 'index.csv', dtype={'id': str}).set_index('id')
    row_of = {t: i for i, t in enumerate(idx.index)}
    folds = json.loads((ROOT / 'dataset_v2' / 'folds5.json').read_text())['component_folds']['folds']
    ids = sorted(t for v in folds.values() for t in v)
    n = len(ids)

    X = np.lib.format.open_memmap(OUT / 'chan22.npy', mode='w+', dtype=np.float16,
                                 shape=(n, 22, 256, 256))
    Y = np.zeros((n, 256, 256), np.uint8)
    V = np.zeros((n, 256, 256), np.bool_)
    ds = FloodTiles(None)
    for i, tid in enumerate(ids):
        z = ds.load(tid)
        X[i] = C22.build(tid, row_of, z).astype(np.float16)
        Y[i] = (z['label'] > 0).astype(np.uint8)
        V[i] = z['valid']
        if (i + 1) % 200 == 0:
            print(f'  {i+1}/{n}', flush=True)
    X.flush()
    np.save(OUT / 'Y.npy', Y)
    np.save(OUT / 'V.npy', V)
    (OUT / 'ids.json').write_text(json.dumps(ids), encoding='utf-8')
    print(f'写入 {OUT}  X{tuple(X.shape)} {X.dtype}  Y{Y.shape}  V{V.shape}')
    print(f'有效像元比例 {100*V.mean():.1f}%，正类比例 {100*(Y[V]==1).mean():.2f}%')


if __name__ == '__main__':
    main()

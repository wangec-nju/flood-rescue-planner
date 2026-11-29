# Mainline model weights

The mainline model is the 22-channel U-Net in `q2_unet22.py`. Its weights are **not in git** —
`.pt` is gitignored — so they live in a GitHub release:

**<https://github.com/wangec-nju/flood-rescue-planner/releases/tag/unet22-v1>**

| file | what |
|---|---|
| `model_fold{0..4}.pt` | one state dict per fold, float16, ~33 MB each |
| `WEIGHTS_MANIFEST.json` | SHA256 per file, per-fold metrics, channel list, threshold |

## Why this matters

The first 22-channel run saved only out-of-fold probabilities, not weights. When the model was
needed later for the Hengzhou transfer there was nothing to load: no weights in the working tree,
none in git history, none in a release. Retraining cost 55 minutes at the point where time was
scarcest. Every training script now saves weights by default, and this release is the durable copy.

## Loading

```python
import torch
from channels22 import build          # the channel builder, same order as training
from unet_model import UNet

model = UNet(cin=22, base=48, depth=4)
sd = torch.load('model_fold0.pt', map_location='cpu', weights_only=True)
model.load_state_dict({k: v.float() for k, v in sd.items()})   # weights are float16
model.eval()

x = torch.as_tensor(build(tile_id, row_of, tile, diff=False)[None])   # (1, 22, 256, 256)
prob = torch.sigmoid(model(x)[:, 0])                                  # threshold at 0.5
```

`build` returns the 22 channels in the order documented in `WEIGHTS_MANIFEST.json`: six optical
(B2/B3/B4/B8/NDVI/NDWI), four Sentinel-1 (pre and post VV/VH), two GF-3 (raw and Lee) and ten
geographic priors. The optical bands are the attachment's per-band stretched display values; to
apply the model to another sensor they must first be mapped, which
`problem3/p3_quantile_map.py` does for Hengzhou.

## Reproducing

```bash
python q2_cache22.py     # ~2 min, writes chan22.npy (2.3 GB, gitignored)
python q2_unet22.py      # ~60 min on an RTX 5070, five folds x 40 epochs
python publish_weights.py --tag unet22-v1     # needs GH_TOKEN
```

Training is not bit-reproducible: the seeds are fixed but CUDA convolutions are not deterministic,
so a rerun moves per-fold IoU by up to about 0.01. The published numbers come from the run recorded
in `results.json`; a rerun will differ slightly and `results.json` will overwrite it, so keep the
manifest with the paper if exact correspondence matters.

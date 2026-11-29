# Q2: 22-channel U-Net

Run: `python q2_cache22.py` then `python q2_unet22.py`  ->  `results.json`, `oof_unet22.npy`

## Why this run exists

The notes ranked 阈值法 0.8366 → LightGBM 0.8993 → **U-Net 0.9149** and selected U-Net. Our earlier
work contradicted that: U-Net scored 0.7514 while a 45-feature tree model scored 0.8040. The
comparison was not fair. The tree model was handed 40 explicit multi-scale neighbourhood
statistics while the U-Net got 8 raw channels and had to learn the same spatial context from 646
training tiles. This run gives the U-Net the notes' 22 channels.

## Channels (`channels22.py`)

| group | count | content |
|---|---|---|
| 灾前光学 | 6 | B2 B3 B4 B8 + NDVI + NDWI |
| 灾前 S1 | 2 | VV VH (`att1_s1.npy` ch 0,1; `dB = value/5 - 35`) |
| 灾后 S1 | 2 | VV VH (ch 2,3) |
| GF-3 | 2 | raw + Lee filtered |
| 地理先验 | 10 | occ slope hand rel_elev + one-hot 树/草/农田/建成区/水体/湿地 |

Total 22. `q2_cache22.py` writes them to a float16 memmap (`chan22.npy`, 2.3 GB, not committed).

Two caveats travel with any number built from these channels: the optical bands are the
attachment's per-band stretched display values, so NDVI/NDWI are ratios of stretched numbers
rather than physical indices; and the pre-disaster S1 layer is a 2019-12..2020-02 multi-date
median while the post-disaster layer is 2020-07-15/18, so a raw pre/post difference carries
seasonal vegetation change as well as any flood signal.

## Protocol (`q2_unet22.py`)

- U-Net base 48, depth 4, 22 input channels
- masked BCE + 0.5 × Dice, AdamW lr 1e-3 wd 1e-4, cosine schedule, 40 epochs, batch 8
- augmentation: random flips and 90° rotations
- five folds from `dataset_v2/folds5.json`; **all four training folds used (648 tiles)**, same
  budget as the tree model
- **fixed threshold 0.5**. The tuned threshold is printed but labelled diagnostic and never used
  as the headline, because choosing it on the scored fold would be leakage

### Two protocol mistakes worth recording

An earlier version carved 20% out of the four training folds as an inner validation set, cutting
training from 648 to 518 tiles. That confounded the very comparison the run was meant to settle:
fold 0 gained +0.032 from the extra channels while fold 1 lost 0.043. Fixed by using all four
folds and a fixed threshold.

An earlier version also had a misplaced parenthesis in the validation Dice
(`2I/P + Y + 1` instead of `2I/(P+Y)`), which made the score ~2e6 and broke both early stopping
and best-epoch selection. Fixed; the corrected formula is in the current script.

## Result

| fold | U-Net 8ch | **U-Net 22ch** | 45-feature LightGBM |
|---|---|---|---|
| 0 | 0.8490 | **0.8778** | 0.8860 |
| 1 | 0.7820 | **0.8124** | 0.7477 |
| 2 | 0.7948 | **0.8264** | 0.8302 |
| 3 | 0.6205 | **0.6820** | 0.6882 |
| 4 | 0.7107 | **0.8844** | 0.8677 |
| **mean** | 0.7514 | **0.8166** | 0.8040 |
| sd | 0.0882 | 0.0815 | 0.0837 |
| F1 | 0.8557 | **0.8972** | 0.8894 |

Paired tests over the five folds:

| comparison | mean ΔIoU | t | p |
|---|---|---|---|
| 22ch vs 8ch U-Net | **+0.0652** | 2.35 | **0.079** |
| 22ch U-Net vs 45-feature LightGBM | +0.0126 | 0.92 | 0.411 |

Per-fold channel gain: +0.0289, +0.0304, +0.0317, +0.0614, +0.1737 — **positive in all five
folds**, so the direction is consistent even though the t-test is only marginal (p=0.079) because
the magnitudes vary.

## What this does and does not establish

**Established:** the U-Net was channel-starved, not model-limited. Going 8 → 22 channels lifts it
from 0.7514 to 0.8166, and it now leads the tree model on the point estimate.

**Not established:** that the U-Net is significantly better than the tree model. +0.0126 with
p=0.411 is a tie as far as five folds can tell. Both models land at 0.80–0.82 on this data.

**Not attempted:** the notes' architectural items — dual-stream encoders, mask-gated fusion,
FiLM prior modulation, temporal differencing with a shared decoder, and random modality dropout.
Those are separate from the channel-count question and remain open.

## Reproducing

```powershell
cd problem1
python q2_cache22.py     # ~2 min, writes chan22.npy (2.3 GB)
python q2_unet22.py      # ~55 min on an RTX 5070, five folds x 40 epochs
```

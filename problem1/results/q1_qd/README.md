# Q1: error decomposition (Q/D) and per-land-cover stratification

Run: `python q1_qd_decompose.py`  ->  `qd.json`

## Why this exists

Reporting only the total-area error makes a model look accurate when it is not: false positives
and false negatives cancel. U-Net's headline bias was **+2.2%**, which sounds good. It hides
**195.29 km²** of pixel error.

The decomposition is the standard one:

```
Q (quantity)   = |FP - FN|         area wrong in total
D (allocation) = 2 * min(FP, FN)   area assigned to the wrong place
Q + D          = FP + FN           the whole error, no cancellation
```

## Overall

| model | truth km² | predicted km² | bias | Q | D | Q+D | D share |
|---|---|---|---|---|---|---|---|
| **45-feature + isotonic** | 774.70 | 739.41 | −4.6% | 35.28 | **114.88** | 150.16 | **76.5%** |
| U-Net base48 | 774.70 | 791.54 | +2.2% | 16.84 | **178.45** | 195.29 | **91.4%** |

**The bias is not the story.** For U-Net, 91.4% of the error is placement: the total area almost
matches while ~178 km² sits in the wrong place. That is exactly the trap the problem notes warn
about.

## By land cover (45-feature model)

| class | pixels % | truth km² | FP | FN | bias | Q | D | precision | recall | share of D |
|---|---|---|---|---|---|---|---|---|---|---|
| 农田 | 35.8 | 298.78 | 18.36 | 32.66 | −4.8% | 14.30 | **36.71** | 0.935 | 0.891 | **32.0%** |
| 水体 | 11.5 | 125.77 | 15.39 | 15.67 | −0.2% | 0.29 | **30.78** | 0.877 | 0.875 | **26.8%** |
| 湿地 | 8.7 | 264.16 | 12.33 | 19.63 | −2.8% | 7.30 | **24.65** | 0.952 | 0.926 | **21.5%** |
| 树 | 30.2 | 27.49 | 6.85 | 11.87 | −18.3% | 5.02 | 13.69 | 0.695 | 0.568 | 11.9% |
| 草 | 5.4 | 44.22 | 3.00 | 5.98 | −6.7% | 2.98 | 6.00 | 0.927 | 0.865 | 5.2% |
| 建成区 | 6.9 | 7.29 | 0.80 | 4.31 | **−48.2%** | 3.51 | 1.60 | 0.788 | **0.408** | 1.4% |
| 裸地 | 1.5 | 6.98 | 0.72 | 2.60 | −26.9% | 1.88 | 1.44 | 0.859 | 0.628 | 1.3% |

## The failure list

**农田 + 水体 + 湿地 account for 80.2% of all placement error.** These three classes look alike
to the sensor: saturated cropland, permanent water and wetland all have low SAR backscatter and
high MNDWI.

Two classes are systematically missed rather than misplaced:

- **建成区 recall 0.408, bias −48.2%** — half of urban inundation is never detected. Double
  bounce and shadow make built-up flooding ambiguous in SAR.
- **树 recall 0.568, bias −18.3%** — canopy volume scattering hides thin water underneath.

## Why this matters for Problem 2

This table *is* the requirement document for the fusion step. Problem 2 has to explain how each
of these three failure modes is addressed, not just report a higher F1:

1. cropland/water/wetland confusion -> needs the pre-flood optical prior and a change criterion,
   not a per-pixel brightness threshold;
2. urban inundation -> needs a separate treatment (HAND, relative elevation, or explicit
   omission);
3. canopy-hidden water -> cannot be recovered from SAR alone; needs optical SWIR or a stated
   omission.

## Notes

- Threshold is the pooled out-of-fold F1 optimum, matching the earlier probes; U-Net is scored
  the same way so the comparison is like for like.
- Pixel area is the measured 74.940 m², not the nominal 100 m².
- `qn + d = fp + fn` holds exactly by construction.
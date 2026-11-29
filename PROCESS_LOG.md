# Process log

An audit trail of what was done, what was found, and — more usefully — what was wrong and had to be
withdrawn. Numbers come from `contracts/result_bundle.json`; this file explains how they got there.

---

## 0. Where this started

The repository held a working pipeline for Problem 1 of APMCM 2026 Problem A and a specification
document (`APMCM2026-A-思路文档.md`) covering all five questions. Problems 4 and 5 had no results.
Problem 3 had a flood map that had never been compared against anything.

The work below is the audit and completion of that pipeline. Almost every substantive finding is a
correction, so the corrections are listed together in section 7.

---

## 1. The data audit

**Ground pixel area.** The attachment's 1000 tiles are 256×256 with a stated 10 m spacing, which
invites the assumption of 100 m² per pixel. Measured from the geo-transform, the true area is
**74.79–75.40 m² (mean 75.02)**. Every area figure derived from the attachment was therefore
25% too large. The Hengzhou grid genuinely is 10 m (99.996 m²).

**Band encoding.** The optical bands are per-band independently stretched display values, so the
stretch is not invertible and the bands cannot be converted to reflectance. This is why the model
cannot be handed another sensor's imagery without a mapping step.

**SAR encoding.** Attachment Sentinel-1 is uint8 with `dB = value/5 − 35`; Hengzhou uses the same
encoding, with a comparable ~6 dB VV–VH offset, which is what made cross-domain comparison possible
at all.

**Labels.** Class 1 is used as the target. Its semantic identity is not independently established,
so "area of class 1" is not necessarily "newly inundated area". This is carried as a limitation
throughout.

---

## 2. Problem 1 — recognition

Structure: a **8-channel U-Net baseline** whose error is decomposed rather than summarised.

| model | IoU | F1 |
|---|---|---|
| Random forest | 0.7102 | 0.8257 |
| HAND GBDT | 0.7473 | 0.8521 |
| LightGBM, 45 features | 0.8040 | 0.8894 |
| **U-Net 8ch (baseline)** | **0.7514** | 0.8557 |

The finding that carries the question is the **Q/D decomposition**: `Q = |FP − FN|` (quantity),
`D = 2·min(FP, FN)` (allocation), `Q + D = FP + FN`. The 8-channel model has an area bias of only
+2.2% yet **allocation error 178.45 km², which is 91.4% of all error**. A total-area metric would
have called this model accurate.

Stratified by land cover, the failure is specific: cropland, water and wetland carry 85.1% of
allocation error, while tree and built-up areas fail by omission (recall 0.531 and 0.465).

Both the pixel-area bug and a broken Dice term were fixed here. The Dice bug —
`(2*inter+1)/(p*v).sum() + (y*v).sum() + 1` — produced validation Dice of 1,960,244 and silently
destroyed early stopping and best-epoch selection.

---

## 3. Problem 2 — fusion and grading

Fusion is measured, not assumed. Adding channels one modality at a time:

| input | IoU |
|---|---|
| optical only | 0.318 |
| SAR only | 0.456 |
| pre-disaster optical + post-disaster SAR | 0.778 |

Area error goes from +53% to −1.5% and the quantity error alone nearly vanishes, so fusion works
mainly by suppressing SAR's false dark areas with a pre-disaster prior.

**The 22-channel model** (6 optical + 4 Sentinel-1 + 2 GF-3 + 10 geographic priors) reaches
**IoU 0.8178 ± 0.0831, F1 0.8979** over five folds, +0.065 over the 8-channel baseline (positive in
all five folds, t = 2.35, p = 0.079). Against the 45-feature LightGBM the gain is +0.0126
(t = 0.92, p = 0.411), i.e. **not significant** — reported as such.

Grading: the reference formula `Z = A/√A₀` with A₀ = 100 is **degenerate at this scale** — its
maximum, 0.4907, cannot reach 0.5, so the top grade is unreachable and recall is 0.00. A composite
`I = R·ln(1+A/A₀)` with A₀ = 5 restores balance (balanced recall 0.866) and is insensitive to A₀
(accuracy moves 0.961→0.966 across A₀ = 0.5…100).

An earlier protocol error was corrected here: carving 20% of the training folds for threshold tuning
confounded the 22-vs-8 comparison, so it was replaced with all four folds and a fixed threshold of
0.5.

---

## 4. Problem 3 — the Hengzhou case, rewritten three times

This question took three passes and the first two were wrong.

**Pass 1 — optical change detection.** MNDWI > 0, cloud masking, pre-flood subtraction, permanent
water removal, slope constraint, minimum speckle size. Result: 57.40 km². Interpretation: rain
ponding in low-lying fields.

**Pass 2 — the boundary correction.** The analysis rectangle (6,419 km²) is the county's bounding
box, so roughly 46% of it is neighbouring territory. Clipping to the 2015 reference boundary
(3,454.60 km², within 0.05% of the official 3,452.81) leaves **12.74 km²**. Every large body turned
out to lie 14.7–18.6 km outside the county, and the dominant mechanism reading changed with them:
inside the county the water sits a median **94 m** from permanent water on mixed land, which is
river-connected rather than isolated ponding.

**Pass 3 — the delivered GF-3B scene.** This superseded both readings and produced the final answer.
The scene is `GF3B_MH1_FSII_024323_E109.6_N23.2_20260707_L2_HHHV`, imaged **2026-07-07 10:48**, the
morning after the breach named in its own folder: **六蓝水库决堤**, 2026-07-06.

- **The reservoir is inside Hengzhou.** Nominatim and Wikipedia both place 六蓝水库 at
  **109.250°E / 22.955°N**; the 2015 polygon reaches 109.481°E at that latitude, so it contains the
  dam comfortably. An earlier claim that the reservoir sits in a neighbouring county was wrong.
- **C-band sees this flood.** Inside the water the backscatter is **−5.87 dB** below the surrounding
  300 m ring in HH and **−10.09 dB** in HV, with 65.8% of water pixels more than 3 dB darker. The
  earlier conclusion that C-band was blind came from **Sentinel-1 VV on 07-16**, ten days into
  recession, and is withdrawn: it described one polarisation at one date, not the band.
- **The dam itself is drained.** Within 10 km of the reservoir the HH difference is only −0.16 dB,
  which is what a breached reservoir looks like after it empties.
- **The water is downstream.** New water by JRC occurrence (≤10%) totals **122.41 km²**, distributed
  as 3.00 km² within 10 km of the dam, 21.57 at 10–20 km, **69.26 at 20–30 km**, 27.94 at 30–40 km.
  A breach wave ponding in the flat valley 20–40 km below the dam.

Two calibration facts bound this: GF-3 L2A amplitude ships without a calibration constant, so
absolute dB carries an unknown offset and only differences and offset-invariant Otsu are used; and
the rotated swath covers only **48.9%** of the county (1,689.92 of 3,454.62 km²), so the in-county
figure of 64.32 km² rests on half the county.

The two sensors are complementary rather than competing. On the 1,833.64 km² where both are usable
the water fraction is nearly identical — **4.96% from SAR against 4.89% from optical** — yet they
share only 45.32 km², each seeing roughly half of what the other sees. Optical is cloud-blocked over
2,587.86 km², GF-3 does not image 1,087.26 km², and **911.48 km² (14.2%) has neither**.

**Why the model could not do this instead.** The 22-channel model was applied with every channel
live — optical and GF-3 quantile-mapped, Sentinel-1 in dB, priors unchanged — and returns
**0.0018 km²**, with p99 probability 0.0075. The same weights reproduce the attachment (tile 0700:
98.1% water by label, 97.3% predicted), so the checkpoint is sound. The cause is the observation:
the model detects water from a darker post-event acquisition, and that separation is **6.8 dB** in
the attachment against **0.20 dB** in Hengzhou. Sentinel-1 revisits every 12 days, so the only pair
available is 07-04 and 07-16 — which brackets the breach *and its recession*. No Sentinel-1 image
exists at the peak, and GF-3B's single peak-date scene cannot supply a change pair. The retrieval on
the peak-date GF-3B is therefore the only estimator these observations support, not a shortcut.

---

## 5. Problem 4 — regional assessment

**Units.** The notes specify weighted Voronoi cells around the 17 township seats with weights fitted
to official areas. That is impossible: the administrative file stops at county level and the 2025
statistical bulletin carries no township area table, so the constraint that would invert the weights
does not exist. The unit is a **1 km cell clipped to the county** — 3,450 of them, declared as an
approximation. Population sums to 903,913 against the county's published 911,400, a −0.8% check on
the whole chain.

**Indicators.** Twelve, covering the notes' three layers: 3 hazard, 5 exposure (including critical
facilities), 4 vulnerability (including island population). Every layer is summed to the cell by
block index from the 10 m rasters, so nothing is resampled twice.

**Mask credibility.** Exposure rests on the SAR flood, so the mask is tested: HAND median **0.93 m**
against 12.73 m county-wide, slope median **1.12°**, and only **1.5%** of it was already water in
the April baseline (median MNDWI −0.490). That last check closes the obvious objection — Guangxi
paddies are flooded in July by design, and JRC occurrence cannot exclude them because paddy water is
seasonal and therefore rare in a 1984–2021 frequency. The independent discriminator is **2.812 km²
of the mask on built-up land**, which irrigation does not reach; optical found 0.086 km² there.

**Weights.** AHP (CR **0.0077**), entropy, and the game-theoretic combination of the two. Entropy
raises what AHP discounted — road length 0.027→0.112, buildings 0.040→0.103, critical facilities
0.051→0.144, island population 0.088→0.146 — because their dispersion is high. That is also flagged
as a weakness: binary-ish indicators have maximal dispersion, so rare attributes can dominate.

**Ranking.** TOPSIS against VIKOR, plus 500 Dirichlet weight draws. Spearman **0.98** and top-20
overlap **18/20**: the two families now agree, which they did not on the optical mask (0.93 and
6/20). Seventeen of the top twenty stay in the top twenty in ≥80% of draws.

**Island population.** Every road edge carries the grid pixels sampled along it, so deciding whether
water cuts an edge is a lookup. Removing the **643** cut edges leaves **584** components where there
were 7. Taking the most populous component as the mainland, **313 settlements holding 109,104 people
(12.07%)** fall outside it — 295 of them, 105,622 people, only because of the flood. The largest
isolated settlements have almost no inundation of their own: they are dry places the water cut off,
which a flood-depth-driven plan would miss entirely.

---

## 6. Problem 5 — siting and allocation

**Model.** Two-stage stochastic MILP with four objectives — unmet demand, risk (demand-weighted
travel distance), service time (mean distance), opening cost — an explicit transport quantity `q_ij`
with its own fleet constraint rather than an implicit alias, a priority quota, capacity, radius and
budget. Solved with HiGHS; the solver reports **optimal**, and no heuristic is used because the
problem is a MILP and saying so is the point.

**Distances.** Dijkstra on the road graph with the flood-cut edges removed, plus a straight last leg
from the nearest reachable node, so the boat leg is explicit. The network is sparser than
straight-line distance suggests: median candidate–unit distance 35.2 km, only 12.0% of pairs inside
15 km.

**Result.** Six depots, expected coverage **68.0%** (demand-weighted across scenarios), worst
scenario 68.0%, single-site baseline 35.1%, mean service distance 7.6 km, priority quota satisfied
at 100%.

**The sweep is the real answer.** Coverage is 35.1% at one depot, 57.5% at two, 65.5% at four,
**68.0% from five onward — unchanged at twelve**. The binding constraint is not budget but
reachability: with all twelve candidates open the ceiling is 68.0% at a 15 km radius, 75.1% at 20,
**86.6% at 25**, 88.6% at 30, and **11.4% of demand is stranded even at 40 km** because the flood cut
the roads. The stranded third holds 27.1 km² of inundation, 42.3% of the county total.

So: **five depots suffice under a 15 km doctrine; reaching beyond 68% requires a 25 km radius or a
different delivery mode, not a bigger budget.**

---

## 7. Everything that was wrong, and what replaced it

| # | Claim | Verdict | Replacement |
|---|---|---|---|
| 1 | Ground pixel area is 100 m² | **withdrawn** | 74.79–75.40 m² (mean 75.02) |
| 2 | The 22-channel U-Net is the mainline for Q1 | **restructured** | Q1 is the 8-channel baseline; 22ch is the Q2 fusion gain |
| 3 | Model choice is the bottleneck | **withdrawn** | Input information is; RF→U-Net moves IoU 0.004, 8→22ch moves 0.065 |
| 4 | Total-area error measures accuracy | **withdrawn** | 91.4% of the error is allocation |
| 5 | 57.40 km² is the Hengzhou flood | **corrected** | 12.74 km² inside the county; the rest is neighbouring territory |
| 6 | The flood is rain ponding in fields | **withdrawn** | A **reservoir breach** (六蓝水库, 07-06); water ponded 20–40 km downstream |
| 7 | C-band SAR is blind to this event | **withdrawn** | GF-3B HH −5.87 dB / HV −10.09 dB; S1's silence was VV + recession timing |
| 8 | 六蓝水库 is in a neighbouring county | **withdrawn by the user** | 109.250°E/22.955°N, inside Hengzhou |
| 9 | The peak was never observed | **corrected** | GF-3B imaged 07-07 10:48, the morning after |
| 10 | The model can be transferred to Hengzhou | **measured and rejected** | 0.0018 km²; the S1 pair brackets the recession, separation 0.20 dB vs 6.8 dB |
| 11 | Q4 can produce a ranking | **done** | 12 indicators, AHP+entropy+game theory, TOPSIS+VIKOR, 500 draws |
| 12 | Q5 is specified but not solved | **done** | Four-objective MILP, solved optimal, budget swept |
| 13 | Six depots are insufficient | **refined** | Coverage saturates at five; the limit is reachability, not budget |
| 14 | Optical flood gives 49 buildings exposed | **withdrawn** | 5,262 — the optical map understated by two orders of magnitude |
| 15 | Equal-weight scenario averaging is fine | **withdrawn** | A near-empty scenario made 68% read as 45.3%; now demand-weighted |

---

## 8. Bugs found and fixed

1. **Pixel area** — 100 m² assumed; true 74.99 m².
2. **Dice term** — misplaced parenthesis gave Dice ≈ 1,960,244, destroying early stopping.
3. **`feature_map` concatenation** — 2-D arrays appended to a 3-D list.
4. **Threshold-tuning protocol** — carving 20% of training folds confounded the model comparison.
5. **`CRSError`** — the WorldPop bbox raster has no CRS; defaulted to EPSG:4326.
6. **Double slicing in `put()`** — `arr[sl][sl]` produced zero-width patches; hit twice, in
   `p3_transfer.py` and `p3_model_apply.py`.
7. **GFM comparison grid** — 20 m GFM against a 10 m mask; decimated before comparing.
8. **`p_s` array vs scalar** — the scenario probability vector was multiplied into a scalar slot.
9. **Zero-demand scenario scored 0%** — zero demand is trivially covered; it was reported as 0%.
10. **Equal-weight scenario averaging** — see #15 above.
11. **`hand_mean_flood`** — metres-per-pixel summed and divided by km², inflating the indicator
    **10,000×** (reported median HAND 54.7 km). Ranks were unaffected because min-max normalisation
    cancels the constant; the reported value was not.
12. **Sentinel-1 channel encoding** — fed as uint8 (~130) where `channels22` expects dB (~−7); the
    model predicted nothing for a reason that had nothing to do with the data.
13. **Infeasible priority quota** — 11 of the 50 most severe units have no candidate inside 15 km,
    so a per-unit quota made the model infeasible; it is now aggregate.

The lesson from #12 is the one worth keeping: the source-domain backtest (tile 0700, 97.3% against
98.1%) is what separated "my code is broken" from "the data cannot support this". Without it the
transfer failure would have been reported as a modelling result.

---

## 9. Deliverables

| item | location |
|---|---|
| Result contract | `contracts/result_bundle.json` (validates, all five `paper_grade`) |
| Mainline weights | release **`unet22-v1`** — 5 folds, 35 MB each, float16, SHA256 in `WEIGHTS_MANIFEST.json` |
| Loading instructions | `problem1/results/q2_unet22/WEIGHTS.md` |
| Weight uploader | `problem1/publish_weights.py` |
| Channel builder | `problem1/channels22.py` |
| Paper tables | `problem1/paper/generated/` (emit with `--emit-tex`, never by hand) |

The weights live in a release because `.pt` is gitignored, and the first 22-channel run saved only
out-of-fold probabilities — which cost a 55-minute retrain at the point where time was scarcest.
Every training script now saves weights by default.

---

## 10. Known limitations

**Not implemented from the specification.** Two non-shared ResNet34 encoders, five-scale feature
fusion, channel and spatial attention, mask-gated fusion, FiLM prior modulation, a shared
temporal-difference decoder, the 22-feature LightGBM variant, and 4-model probability averaging with
TTA. FiLM is the one that cannot be emulated by a tree model, because it modulates feature maps.

**Impossible with the data.** Weighted Voronoi over 17 townships (no seats, no areas); water depth
(no level, no flood mark, no hydrodynamic model); a genuine pre-event SAR pair for Hengzhou (12-day
revisit, no acquisition at the peak).

**Structural.** Class 1's semantics are not independently established. The 2015 reference boundary
is not the current administrative boundary. GF-3 covers 48.9% of the county. The road graph is an
after-event OSM snapshot without passability status. Capacity, fleet and budget are assumptions.

**Method-level.** Only one MCDM family is now cross-checked, and the two still disagree on the
identity of the worst cells even when they agree on the ordering (6/20 overlap on the optical mask).
Entropy weighting can over-reward rare binary attributes.

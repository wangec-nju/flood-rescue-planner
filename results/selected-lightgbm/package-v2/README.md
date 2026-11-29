# User-fixed LightGBM flood-score inference

Selection: tree-l255-multiscale-experts-n2@1600/global; threshold east=west=0.72.
This package follows the user's fixed selection, supported by inner-development
selection and independently checked base-model predictions at fixed coordinates.
It is NOT an independently validated outer-fold or held-out-test model. The
separate two-image receipt checks numerical portability, not predictive accuracy.
No global-optimum claim or new training is involved.

The output named `probability` is an UNCALIBRATED LightGBM score. Negative-class
weight 2 was used during training; do not interpret scores as calibrated flood
probabilities, confidence intervals or risk probabilities.

Separately, the physical semantics of attachment label 1 have NOT been confirmed:
it has not been established whether label 1 denotes all post-event water or newly
inundated area. `binary` predicts attachment label 1 only. It must not be treated
as Wpre, Wpost or verified new inundation without an independently established
label definition. This semantic limitation is distinct from score calibration.

## Install and run

Use Python 3.12 or newer and install requirements.txt in a clean environment.
The pinned numpy 2.5.5, scipy 1.18.1 and rasterio 1.5.2 packages require Python
>=3.12. This bundle was tested with Python 3.14.4 on the current Linux host;
binary compatibility and wheel availability on other platforms are not verified.
Inference requires numpy, scipy and lightgbm. The included raster preprocessor
also requires rasterio; its exact tested version is in requirements.txt.

    python infer.py --input aligned.npz --region east --output prediction.npz

Choose east or west explicitly according to the original dataset's region
semantics. These labels do NOT establish that Hengzhou (横州) belongs to either
supported model domain. New locations/sensors/grids require applicability checks
and local validation; this package does not supply a Hengzhou domain mapping.

## Input preparation without ground truth

    python prepare_search_input.py --optical optical.tif --sar sar.tif --grid grid.json --output aligned.npz

Supply four optical uint8 bands in their original stored order and one uint8 SAR
band. Supply an independently defined target grid JSON with `crs`, `width`:256,
`height`:256 and `transform` (six or nine row-major affine numbers, not GDAL's
geotransform order). CRS, units, resolution, band semantics and tile alignment
must match the intended input domain. No label raster or GT values are needed.
Raw bands are aligned bilinearly and explicit nodata/footprint validity by nearest
neighbor; implicit GDAL alpha masks do not remove otherwise valid pixels.

The NPZ must contain exactly `x` float32[5,256,256] and `input_mask` bool[256,256].
The five channels are optical bands 1..4 then SAR, stored DN divided by 255.
Every channel is zero outside the common input mask. No per-tile rescaling occurs.
45 features comprise raw5 plus mean/std for each channel at windows 3/7/15/31,
using the INPUT mask and float64 reflected local statistics. No labels or label
validity masks enter inference. Treat the 256x256 tile and reflect boundaries as
part of the reproduced training contract; changing tiling can change scores.

The package contains two native 1600-round LightGBM models. Only the requested
region's expert supplies scores. Output arrays are `probability` float32[256,256]
and `binary` bool[256,256]. Outside input_mask they are NaN and False. Inside it,
binary is `probability.astype(float64) >= 0.72`; do not round the threshold to
float32. Existing output files are refused.

Source paths in manifest.json are provenance strings, never runtime dependencies.
Checksums detect file changes but are not signatures. The runtime verifies its
inventory before prediction. This directory can be moved away from the original
workspace; no original code/cache/models or GT is required at runtime.

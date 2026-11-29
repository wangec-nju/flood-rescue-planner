"""Fixed Attachment 1 spatial benchmark; run from any working directory.

Usage: .venv/bin/python tools/run_attachment1.py
Reads attachment1_protocol.json and problem/data/attachment1/split.json.
Never chooses a model or parameter using test labels. Labels supply only the
reference grid and supervised/evaluation mask, never the input feature domain.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import platform
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import scipy
import lightgbm
from lightgbm import LGBMClassifier
from benchmark_core import local_stats, pixel_areas, metrics, threshold_counts

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("problem/data/attachment1")
SEED = 20261128
MODELS = ("sar_threshold", "lgb_sar", "lgb_optical", "lgb_fusion",
          "lgb_sar_context", "lgb_fusion_context")
THRESHOLDS = np.arange(1, 20, dtype="float64") / 20
TREE = dict(n_estimators=100, num_leaves=15, max_depth=-1,
            min_child_samples=100, learning_rate=0.05)
OPS = ("f1", "area_mae")
# Stack order: four unidentified optical DN bands, SAR HH DN, followed by
# window-major/channel-major mean and std. No physical band names or dB claims.
FEATURE_NAMES = [f"optical_dn_{i}" for i in range(1, 5)] + ["sar_hh_dn"]
for _window in (3, 7):
    for _channel in FEATURE_NAMES[:5]:
        FEATURE_NAMES.extend([f"{_channel}_mean_{_window}", f"{_channel}_std_{_window}"])
FEATURE_COLUMNS = {
    "lgb_sar": [4], "lgb_optical": [0, 1, 2, 3],
    "lgb_fusion": list(range(5)), "lgb_sar_context": [4, 13, 14, 23, 24],
    "lgb_fusion_context": list(range(25)),
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def paths(tile_id):
    return {"optical": BASE / "tiles/optical" / f"before_s2_{tile_id}.TIF",
            "sar": BASE / "tiles/sar" / f"after_gf3_hh_{tile_id}.TIF",
            "label": BASE / "tiles/labels" / f"label_{tile_id}.tif"}


def check_protocol(protocol):
    """Reject changed numerical settings instead of silently running a new study."""
    expected = {"seed": SEED, "samples_per_train_tile": 512, "threads": 4,
                "context_windows": [3, 7], "models": list(MODELS)}
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"protocol {key} must equal {value!r}")
    if protocol.get("tree") != TREE:
        raise ValueError(f"protocol tree must equal {TREE!r}")
    grid = np.asarray(protocol.get("probability_thresholds", []), dtype=float)
    if grid.shape != THRESHOLDS.shape or not np.allclose(grid, THRESHOLDS, rtol=0, atol=1e-12):
        raise ValueError("protocol probability_thresholds must be 0.05 to 0.95 by 0.05")


def check_split(split, index_ids):
    rows = split["tiles"]
    ids = [int(row["id"]) for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != index_ids:
        raise ValueError("split must contain every indexed tile exactly once")
    for row in rows:
        if row["split"] not in {"train", "val", "test", "buffer"} or not row.get("block"):
            raise ValueError(f"invalid split/block: {row}")
    # block labels describe bootstrap clusters, not assignment units; a grid
    # block may straddle a geographic cut. Split geometry is frozen upstream.
    if not {"train", "val", "test"}.issubset({r["split"] for r in rows}):
        raise ValueError("train, val and test must all be nonempty")
    return sorted(rows, key=lambda row: int(row["id"]))


def warp_input(path, profile, count):
    """Warp DN bilinearly and source masks independently with nearest neighbour."""
    shape = (count, profile["height"], profile["width"])
    result = np.full(shape, np.nan, dtype="float32")
    masks = np.zeros(shape, dtype="uint8")
    with rasterio.open(path) as src:
        if src.count != count or any(dtype != "uint8" for dtype in src.dtypes):
            raise ValueError(f"expected {count} uint8 bands: {path}")
        if src.crs is None or profile["crs"] is None:
            raise ValueError(f"missing CRS: {path}")
        metadata = dict(colorinterp=[value.name for value in src.colorinterp],
                        descriptions=list(src.descriptions), nodata=src.nodata,
                        mask_flags=[[value.name for value in flags] for flags in src.mask_flag_enums],
                        transform=list(src.transform), crs=str(src.crs))
        source = src.read().astype("float32")
        # The fourth stored channel is empirically variable and its alpha
        # interpretation is unverified. Do not let GDAL's automatic alpha mask
        # silently choose the experiment domain. Honor explicit nodata only.
        source_masks = np.isfinite(source)
        for band, nodata in enumerate(src.nodatavals):
            if nodata is not None:
                source_masks[band] &= source[band] != nodata
        source[~source_masks] = np.nan
        kwargs = dict(src_transform=src.transform, src_crs=src.crs,
                      dst_transform=profile["transform"], dst_crs=profile["crs"],
                      num_threads=1, init_dest_nodata=True)
        for band in range(count):
            reproject(source[band], result[band], src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.bilinear, **kwargs)
            reproject(source_masks[band].astype("uint8"), masks[band],
                      src_nodata=0, dst_nodata=0, resampling=Resampling.nearest, **kwargs)
    return result, (masks > 0) & np.isfinite(result), metadata


def read_tile(root, row):
    files = paths(int(row["id"]))
    with rasterio.open(root / files["label"]) as src:
        if src.count != 1:
            raise ValueError("label must have one band")
        y = src.read(1)
        label_mask = src.read_masks(1) > 0
        if not np.isin(y[label_mask], [0, 1]).all():
            raise ValueError(f"unexpected non-nodata label values: {row['id']}")
        profile = src.profile.copy()
        area = pixel_areas(src.transform, src.crs, src.height, src.width)
    optical, optical_mask, optical_meta = warp_input(root / files["optical"], profile, 4)
    sar, sar_mask, sar_meta = warp_input(root / files["sar"], profile, 1)
    image = np.concatenate([optical, sar], axis=0)
    input_mask = np.all(np.concatenate([optical_mask, sar_mask], axis=0), axis=0)
    image[:, ~input_mask] = np.nan
    evaluated = input_mask & label_mask & np.isin(y, [0, 1])
    if not evaluated.any():
        raise ValueError(f"no common valid labeled pixels: {row['id']}")
    metadata = dict(optical=optical_meta, sar=sar_meta,
                    label_transform=list(profile["transform"]), label_crs=str(profile["crs"]),
                    label_nodata=profile.get("nodata"))
    return image, input_mask, y, evaluated, area, profile, metadata


def coverage(row, mask, valid, area, metadata):
    full_area = float(area.sum())
    return dict(id=int(row["id"]), split=row["split"], block=str(row["block"]),
                grid_pixels=int(valid.size), input_pixels=int(mask.sum()),
                evaluated_pixels=int(valid.sum()), input_coverage=float(mask.mean()),
                evaluated_coverage=float(valid.mean()), grid_area_m2=full_area,
                input_area_m2=float(area[mask].sum()), evaluated_m2=float(area[valid].sum()),
                evaluated_area_coverage=float(area[valid].sum() / full_area), raster_metadata=metadata)


def feature_stack(image, input_mask):
    features = list(image)
    for size in (3, 7):
        for channel in image:
            mean, variance, _ = local_stats(channel, input_mask, size)
            features.extend([mean, np.sqrt(variance)])
    result = np.stack(features, axis=-1).astype("float32")
    if result.shape[-1] != 25 or not np.isfinite(result[input_mask]).all():
        raise ValueError("invalid fixed feature stack")
    return result


def predict(name, model, image, features, input_mask):
    score = np.full(input_mask.shape, np.nan, dtype="float64")
    if name == "sar_threshold":
        score[input_mask] = 1.0 - image[4, input_mask].astype("float64") / 255.0
    else:
        # Never use labels to decide where to compute model predictions.
        x = features[input_mask][:, FEATURE_COLUMNS[name]]
        score[input_mask] = model.booster_.predict(x, num_threads=4)
    if not np.isfinite(score[input_mask]).all():
        raise ValueError(f"nonfinite scores for {name}")
    return score


def summarize(counts):
    """counts is one [TP, FP, FN, TN] area row per tile (square metres)."""
    counts = np.asarray(counts, dtype="float64")
    total = counts.sum(axis=0)
    tp, fp, fn, tn = total
    truth = counts[:, 0] + counts[:, 2]
    absolute = np.abs(counts[:, 1] - counts[:, 2])
    nonzero = truth > 0
    result = metrics(total)
    result.update(dict(zip(("tp_m2", "fp_m2", "fn_m2", "tn_m2"), total.tolist())))
    result.update(pixel_accuracy=float((tp + tn) / total.sum()) if total.sum() else None,
                  sum_abs_tile_error_km2=float(absolute.sum() / 1e6),
                  tile_mae_km2=float(absolute.mean() / 1e6),
                  relative_area_bias=float((fp - fn) / (tp + fn)) if tp + fn else None,
                  mean_relative_abs_error=float(np.mean(absolute[nonzero] / truth[nonzero])) if nonzero.any() else None,
                  relative_abs_error_tile_count=int(nonzero.sum()),
                  zero_label_tile_count=int((~nonzero).sum()),
                  zero_label_falsepositive_km2=float(counts[~nonzero, 1].sum() / 1e6),
                  evaluated_m2=float(total.sum()), tile_count=int(len(counts)))
    return result


def select_thresholds(counts):
    # Validation-only objectives; ascending grid + argmax/argmin breaks ties low.
    total = counts.sum(axis=0)
    denominator = 2 * total[:, 0] + total[:, 1] + total[:, 2]
    f1 = np.divide(2 * total[:, 0], denominator, out=np.zeros_like(denominator), where=denominator > 0)
    mae = np.mean(np.abs(counts[:, :, 1] - counts[:, :, 2]), axis=0) / 1e6
    if not (total[:, 0] + total[:, 2]).max() > 0:
        raise ValueError("validation has no positive reference area; F1 selection undefined")
    chosen = {"f1": int(np.argmax(f1)), "area_mae": int(np.argmin(mae))}
    return chosen, {"threshold_grid": THRESHOLDS.tolist(), "f1": f1.tolist(),
                    "tile_mae_km2": mae.tolist(), "counts_m2": total.tolist(),
                    "tie_break": "lowest threshold", "selected": {
                        op: {"index": i, "threshold": float(THRESHOLDS[i])} for op, i in chosen.items()}}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true",
                        help="check imports, protocol, split and paths; do not read imagery, train or write outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/attachment1-spatial",
                        help="fresh output directory; existing nonempty directories are refused")
    args = parser.parse_args(argv)
    started = time.time()
    protocol_path = ROOT / "attachment1_protocol.json"
    split_path = ROOT / BASE / "split.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    check_protocol(protocol)
    with (ROOT / BASE / "tile_index.csv").open(newline="", encoding="utf-8") as stream:
        index_rows = list(csv.DictReader(stream))
    index_ids = {int(row["tile_id"]) for row in index_rows}
    if len(index_ids) != len(index_rows):
        raise ValueError("duplicate indexed tile")
    rows = check_split(split, index_ids)
    groups = {part: [r for r in rows if r["split"] == part] for part in ("train", "val", "test", "buffer")}
    missing = [str(p) for row in rows for p in paths(int(row["id"])).values() if not (ROOT / p).is_file()]
    if missing:
        raise FileNotFoundError(f"missing input files: {missing[:10]}")
    if args.validate_only:
        print(json.dumps({"status": "validated", "split_tile_counts": {k: len(v) for k, v in groups.items()},
                          "models": list(MODELS), "feature_counts": {k: len(v) for k, v in FEATURE_COLUMNS.items()},
                          "protocol_sha256": sha(protocol_path), "split_sha256": sha(split_path)}), flush=True)
        return
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing nonempty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir()
    tracked = [Path("attachment1_protocol.json"), BASE / "split.json", BASE / "tile_index.csv",
               Path("tools/run_attachment1.py"), Path("tools/benchmark_core.py")]
    code_hashes = {str(p): sha(ROOT / p) for p in tracked}
    data_hashes = {str(path): sha(ROOT / path) for row in rows for path in paths(int(row["id"])).values()}
    record = dict(status="running", protocol=protocol, start_hashes=code_hashes,
                  data_sha256=data_hashes,
                  data_manifest_sha256=hashlib.sha256(json.dumps(data_hashes, sort_keys=True).encode()).hexdigest(),
                  protocol_sha256=code_hashes["attachment1_protocol.json"],
                  split_sha256=code_hashes[str(BASE / "split.json")],
                  script_sha256=code_hashes["tools/run_attachment1.py"],
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__, rasterio=rasterio.__version__,
                                gdal=rasterio.__gdal_version__, lightgbm=lightgbm.__version__),
                  split_tile_counts={key: len(value) for key, value in groups.items()},
                  feature_names={name: [FEATURE_NAMES[i] for i in cols] for name, cols in FEATURE_COLUMNS.items()},
                  alignment_strategy="georeferenced: reproject every input band to the official label grid; bilinear data, nearest masks; no label-value alignment",
                  known_label_xres_anomaly_ids=[1038, 1093, 1148, 1200, 1250, 1301, 1352, 1404, 1455],
                  anomaly_handling="retain all tiles under the same official-georeferencing strategy; no parameter or threshold adjustment",
                  input_mask_rule="footprint AND finite AND explicit per-band nodata only; ignore implicit GDAL alpha interpretation; warp single-band numpy arrays",
                  optical_interpretation="four stored empirical DN channels; colorinterp metadata recorded but no asserted spectral identities",
                  training_sample_weight="none", predictions_domain="common input validity AND valid binary label mask",
                  context_boundary="reflect within each tile; no cross-tile context", selection={})
    save_json(out / "run.json", record)
    xs, ys, sample_counts, domain = [], [], {}, []
    for row in groups["train"]:
        image, mask, y, valid, area, profile, metadata = read_tile(ROOT, row)
        candidates = np.flatnonzero(valid)
        if len(candidates) < 512:
            raise ValueError(f"tile {row['id']} has fewer than 512 valid training pixels")
        tile_seed = int(hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest()[:16], 16)
        chosen = np.random.default_rng(tile_seed).choice(candidates, 512, replace=False)
        features = feature_stack(image, mask)
        xs.append(features.reshape(-1, 25)[chosen])
        ys.append(y.ravel()[chosen])
        sample_counts[str(row["id"])] = int(len(chosen))
        domain.append(coverage(row, mask, valid, area, metadata))
    X, Y = np.concatenate(xs), np.concatenate(ys)
    del xs, ys
    if set(np.unique(Y).tolist()) != {0, 1}:
        raise ValueError("uniform training sample does not contain both classes")
    record.update(train_samples=int(len(Y)), train_samples_per_tile=sample_counts,
                  train_sample_class_counts={str(int(c)): int((Y == c).sum()) for c in (0, 1)},
                  sampling="per-tile SHA256(seed:id) RNG; 512 without replacement; uniform, no class balancing")
    models, training_seconds = {}, {}
    for name in MODELS:
        t0 = time.perf_counter()
        model = None
        if name != "sar_threshold":
            model = LGBMClassifier(**TREE, random_state=SEED, n_jobs=4, verbosity=-1,
                                   deterministic=True, force_col_wise=True)
            model.fit(X[:, FEATURE_COLUMNS[name]], Y,
                      feature_name=record["feature_names"][name])
            model.booster_.save_model(str(out / "models" / f"{name}.txt"))
        else:
            save_json(out / "models" / "sar_threshold.json", {"score": "1 - DN/255", "band": "SAR HH"})
        models[name] = model
        training_seconds[name] = time.perf_counter() - t0
    del X, Y
    validation = {name: [] for name in MODELS}
    for row in groups["val"]:
        image, mask, y, valid, area, profile, metadata = read_tile(ROOT, row)
        features = feature_stack(image, mask)
        domain.append(coverage(row, mask, valid, area, metadata))
        for name in MODELS:
            score = predict(name, models[name], image, features, mask)
            validation[name].append(threshold_counts(score, y, valid, area, THRESHOLDS))
    chosen = {}
    for name in MODELS:
        validation[name] = np.asarray(validation[name])
        chosen[name], record["selection"][name] = select_thresholds(validation[name])
    # Persist all choices before any test pixels or labels are read for scoring.
    record["status"] = "thresholds_frozen_before_test"
    save_json(out / "run.json", record)
    per_tile, results = [], []
    def add_rows(part, group, method, op, threshold, counts):
        summary = summarize(counts)
        results.append(dict(model=method, op=op, method=method, operating_point=op, split=part, threshold=threshold,
                            **summary, train_samples=record["train_samples"] if method != "sar_threshold" else 0,
                            train_seconds=training_seconds[method]))
        for row, count in zip(group, counts):
            per_tile.append(dict(model=method, op=op, method=method, operating_point=op, split=part,
                                 id=int(row["id"]), block=str(row["block"]), threshold=threshold,
                                 **summarize(np.asarray([count]))))
    test_counts = {(name, op): [] for name in MODELS for op in OPS}
    for row in groups["test"]:
        image, mask, y, valid, area, profile, metadata = read_tile(ROOT, row)
        features = feature_stack(image, mask)
        domain.append(coverage(row, mask, valid, area, metadata))
        for name in MODELS:
            score = predict(name, models[name], image, features, mask)
            for op in OPS:
                threshold = float(THRESHOLDS[chosen[name][op]])
                count = threshold_counts(score, y, valid, area, [threshold])[0]
                test_counts[name, op].append(count)
                prediction = np.full(y.shape, 255, dtype="uint8")
                prediction[valid] = (score[valid] >= threshold).astype("uint8")
                destination = out / "predictions" / f"{name}_{op}"
                destination.mkdir(parents=True, exist_ok=True)
                output_profile = profile.copy()
                output_profile.update(dtype="uint8", nodata=255, count=1, compress="deflate")
                with rasterio.open(destination / f"{row['id']}.tif", "w", **output_profile) as dst:
                    dst.write(prediction, 1)
        print(f"scored test tile {row['id']}", flush=True)
    for name in MODELS:
        for op in OPS:
            index = chosen[name][op]
            threshold = float(THRESHOLDS[index])
            add_rows("val", groups["val"], name, op, threshold, validation[name][:, index])
            add_rows("test", groups["test"], name, op, threshold, np.asarray(test_counts[name, op]))
    for path, expected_hash in {**code_hashes, **data_hashes}.items():
        if sha(ROOT / path) != expected_hash:
            raise RuntimeError(f"input/code changed during run: {path}")
    write_csv(out / "metrics.csv", results)
    write_csv(out / "per_tile.csv", per_tile)
    record.update(status="complete", elapsed_seconds=time.time() - started,
                  tile_domains=domain, rows=results)
    save_json(out / "run.json", record)
    print(f"DONE {out}", flush=True)


if __name__ == "__main__":
    main()

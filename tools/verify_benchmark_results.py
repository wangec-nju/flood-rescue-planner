"""Independently audit completed pilot predictions; never runs or changes training.

Run only after the benchmark process finishes:
    .venv/bin/python tools/verify_benchmark_results.py
Tiny numerical tests elsewhere are not benchmark observations. This verifier
reads the actual exported GeoTIFFs and original data; only pixel_areas is shared
with the evaluator, not its confusion, metrics, loading, or mask functions.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone

import numpy as np
import rasterio
from benchmark_core import pixel_areas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sen1floods11-pilot"
AREA_ATOL_KM2 = 1e-6
METRIC_ATOL = 1e-9
GRID_ATOL_PIXELS = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def derive(counts):
    tp, fp, fn, tn = (float(x) for x in counts)
    def div(a, b):
        return a / b if b else None
    return {
        "f1": div(2 * tp, 2 * tp + fp + fn), "iou": div(tp, tp + fp + fn),
        "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
        "bias_km2": (fp - fn) / 1e6, "quantity_km2": abs(fp - fn) / 1e6,
        "allocation_km2": 2 * min(fp, fn) / 1e6,
        "true_water_km2": (tp + fn) / 1e6,
        "pred_water_km2": (tp + fp) / 1e6,
        "evaluated_km2": (tp + fp + fn + tn) / 1e6,
    }


def compare_value(actual, expected, tolerance, context):
    if expected is None:
        require(actual is None or actual == "", context + ": expected undefined value")
        return
    require(actual is not None and actual != "", context + ": missing value")
    actual = float(actual)
    require(math.isfinite(actual), context + ": nonfinite value")
    require(abs(actual - expected) <= tolerance,
            f"{context}: actual={actual!r}, expected={expected!r}, atol={tolerance}")


def compare_metrics(row, counts, context):
    for key, expected in derive(counts).items():
        require(key in row, f"{context}: missing {key}")
        tolerance = AREA_ATOL_KM2 if key.endswith("_km2") else METRIC_ATOL
        compare_value(row[key], expected, tolerance, f"{context}/{key}")
    # Check the reported quantities against each other as well as pixel counts.
    quantity, allocation = float(row["quantity_km2"]), float(row["allocation_km2"])
    compare_value(quantity + allocation, (counts[1] + counts[2]) / 1e6,
                  AREA_ATOL_KM2, context + "/Q+D=FP+FN")
    compare_value(abs(float(row["bias_km2"])), quantity,
                  AREA_ATOL_KM2, context + "/Q=abs(B)")


def keyed_rows(path, fields):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in result, f"{path.name}: duplicate row {key}")
        result[key] = row
    return result


def same_grid(src, crs, transform, shape, context):
    require(src.crs == crs and (src.height, src.width) == shape,
            context + ": CRS or shape mismatch")
    reference = np.array([[transform.a, transform.b], [transform.d, transform.e]], dtype=float)
    candidate = src.transform
    delta = np.array([[candidate.a - transform.a, candidate.b - transform.b],
                      [candidate.d - transform.d, candidate.e - transform.e]])
    origin_delta = np.array([candidate.c - transform.c, candidate.f - transform.f])
    height, width = shape
    corners = np.array([[0., 0.], [width, 0.], [0., height], [width, height]])
    # Subtract affine coefficients BEFORE evaluating corners, avoiding loss of
    # subpixel precision from subtracting large absolute longitude/latitude.
    world_delta = delta @ corners.T + origin_delta[:, None]
    pixel_delta = np.linalg.solve(reference, world_delta).T
    displacements = np.linalg.norm(pixel_delta, axis=1)
    maximum = float(np.max(displacements))
    require(np.isfinite(maximum) and maximum <= GRID_ATOL_PIXELS,
            f"{context}: maximum corner displacement {maximum:.17g} pixels exceeds {GRID_ATOL_PIXELS}")
    return {"context": context, "max_corner_displacement_pixels": maximum,
            "corner_displacements_pixels": displacements.tolist(),
            "max_affine_coefficient_difference": float(max(abs(x - y) for x, y in zip(candidate, transform))),
            "exact_affine_equal": candidate == transform}



def verify(record):
    expected_tracked = {
        "benchmark_protocol.json", "data/sen1floods11/manifest.json",
        "data/sen1floods11/frozen_selection.json", "tools/benchmark_core.py",
        "tools/run_benchmark.py", "tools/download_benchmark.py", "tools/test_benchmark_core.py",
    }
    hashes = record["start_hashes"]
    require(set(hashes) == expected_tracked, "incomplete start_hashes coverage")
    for relative, expected in hashes.items():
        require(sha(ROOT / relative) == expected, f"start hash changed: {relative}")
    require(record["protocol_sha256"] == hashes["benchmark_protocol.json"], "protocol hash mismatch")
    require(record["manifest_sha256"] == hashes["data/sen1floods11/manifest.json"], "manifest hash mismatch")
    for name, expected in record["code_sha256"].items():
        require(hashes["tools/" + name] == expected, f"code hash mismatch: {name}")
    protocol = json.loads((ROOT / "benchmark_protocol.json").read_text())
    require(record["protocol"] == protocol, "recorded protocol differs from frozen protocol")
    manifest = json.loads((ROOT / "data/sen1floods11/manifest.json").read_text())
    frozen = json.loads((ROOT / "data/sen1floods11/frozen_selection.json").read_text())
    rows = manifest["chips"]
    triples = lambda obj: [(r["chip"], r["event"], r["split"]) for r in obj["chips"]]
    require(triples(manifest) == triples(frozen), "selection no longer matches frozen selection")
    require(rows and len({r["chip"] for r in rows}) == len(rows), "empty or duplicate chip population")
    event_splits = {}
    for row in rows:
        require(row["split"] in {"train", "val", "test"}, "unknown split")
        event_splits.setdefault(row["event"], set()).add(row["split"])
        require(set(row["files"]) == {"S1Hand", "LabelHand"}, "unexpected input layers")
        for info in row["files"].values():
            require(sha(ROOT / info["path"]) == info["sha256"], "original data hash mismatch: " + info["path"])
    require(all(len(splits) == 1 for splits in event_splits.values()), "event leakage between splits")
    require({r["split"] for r in rows} == {"train", "val", "test"}, "empty split")
    tests = [r for r in rows if r["split"] == "test"]
    methods = protocol["models"]
    require(methods and len(methods) == len(set(methods)), "empty or duplicate methods")
    prediction_root = OUT / "predictions"
    require({p.name for p in prediction_root.iterdir() if p.is_dir()} == set(methods),
            "prediction method directories differ from protocol")
    expected_chips = {r["chip"] + ".tif" for r in tests}
    for method in methods:
        require({p.name for p in (prediction_root / method).glob("*.tif")} == expected_chips,
                f"{method}: missing or unexpected prediction tiles")
    chip_table = keyed_rows(OUT / "per_chip.csv", ("method", "chip"))
    event_table = keyed_rows(OUT / "per_event.csv", ("method", "event"))
    total_table = keyed_rows(OUT / "metrics.csv", ("method",))
    events = {r["event"] for r in tests}
    require(set(chip_table) == {(m, r["chip"]) for m in methods for r in tests}, "per_chip row coverage mismatch")
    require(set(event_table) == {(m, e) for m in methods for e in events}, "per_event row coverage mismatch")
    require(set(total_table) == {(m,) for m in methods}, "metrics row coverage mismatch")
    json_rows = {r["method"]: r for r in record["rows"]}
    require(len(json_rows) == len(record["rows"]) and set(json_rows) == set(methods), "JSON method coverage mismatch")
    totals = {m: np.zeros(4, dtype=np.float64) for m in methods}
    by_event = {(m, e): np.zeros(4, dtype=np.float64) for m in methods for e in events}
    details = []
    grid_checks = []
    for row in tests:
        chip, event = row["chip"], row["event"]
        with rasterio.open(ROOT / row["files"]["LabelHand"]["path"]) as src:
            require(src.count == 1, chip + ": unexpected label band count")
            label = src.read(1)
            label_mask = src.read_masks(1) > 0
            crs, transform, shape = src.crs, src.transform, label.shape
        require(np.isin(label, [-1, 0, 1]).all(), chip + ": unexpected label values")
        with rasterio.open(ROOT / row["files"]["S1Hand"]["path"]) as src:
            grid_checks.append(same_grid(src, crs, transform, shape, chip + "/SAR"))
            require(src.count == 2, chip + ": unexpected SAR band count")
            image = src.read()
            sar_valid = np.all((src.read_masks() > 0) & np.isfinite(image), axis=0)
        # Independent discrete support count: scipy 'reflect' repeats edge pixels,
        # matching numpy 'symmetric'. At least 50% of 49 pixels means >=25.
        padded = np.pad(sar_valid.astype(np.int16), 3, mode="symmetric")
        support = np.zeros(shape, dtype=np.int16)
        for dy in range(7):
            for dx in range(7):
                support += padded[dy:dy + shape[0], dx:dx + shape[1]]
        expected_domain = label_mask & np.isin(label, [0, 1]) & sar_valid & (support >= 25)
        require(expected_domain.any(), chip + ": empty evaluation domain")
        area = pixel_areas(transform, crs, *shape)
        require(np.isfinite(area).all() and np.all(area > 0), chip + ": invalid pixel area")
        first_domain = None
        for method in methods:
            path = prediction_root / method / (chip + ".tif")
            with rasterio.open(path) as src:
                grid_checks.append(same_grid(src, crs, transform, shape, method + "/" + chip))
                require(src.count == 1 and src.dtypes == ("uint8",) and src.nodata == 255,
                        method + "/" + chip + ": prediction format or NoData mismatch")
                prediction = src.read(1)
                domain = src.read_masks(1) > 0
            require(np.isin(prediction, [0, 1, 255]).all(), str(path) + ": invalid prediction values")
            require(np.array_equal(domain, prediction != 255), str(path) + ": raster mask contradicts NoData")
            require(np.array_equal(domain, expected_domain), str(path) + ": domain differs from frozen protocol")
            if first_domain is None:
                first_domain = domain.copy()
            require(np.array_equal(domain, first_domain), chip + ": method NoData masks differ")
            counts = np.array([
                area[domain & (label == 1) & (prediction == 1)].sum(dtype=np.float64),
                area[domain & (label == 0) & (prediction == 1)].sum(dtype=np.float64),
                area[domain & (label == 1) & (prediction == 0)].sum(dtype=np.float64),
                area[domain & (label == 0) & (prediction == 0)].sum(dtype=np.float64),
            ])
            reported = chip_table[(method, chip)]
            require(reported["event"] == event, method + "/" + chip + ": wrong event")
            compare_metrics(reported, counts, method + "/" + chip)
            for key, expected in zip(("tp_m2", "fp_m2", "fn_m2", "tn_m2"), counts):
                compare_value(reported[key], expected, AREA_ATOL_KM2 * 1e6, method + "/" + chip + "/" + key)
            totals[method] += counts
            by_event[(method, event)] += counts
            details.append({"method": method, "chip": chip, "event": event,
                            "tp_fp_fn_tn_m2": counts.tolist(), "valid_pixels": int(domain.sum()),
                            "prediction_sha256": sha(path)})
    for method in methods:
        f1_values = []
        for event in sorted(events):
            counts = by_event[(method, event)]
            compare_metrics(event_table[(method, event)], counts, method + "/event/" + event)
            f1 = derive(counts)["f1"]
            if f1 is not None:
                f1_values.append(f1)
        for source, reported in (("CSV", total_table[(method,)]), ("JSON", json_rows[method])):
            compare_metrics(reported, totals[method], method + "/pooled/" + source)
            compare_value(reported["macro_event_f1"], sum(f1_values) / len(f1_values) if f1_values else None,
                          METRIC_ATOL, method + "/macro/" + source)
            compare_value(reported["macro_event_f1_valid_count"], len(f1_values), 0,
                          method + "/macro_count/" + source)
    for relative, expected in hashes.items():
        require(sha(ROOT / relative) == expected, f"tracked file changed during verification: {relative}")
    return {"checks": ["start_hashes_unchanged", "original_data_hashes", "frozen_event_disjoint_splits",
                       "prediction_coverage_and_geographic_grids", "independent_fixed_domain",
                       "identical_method_nodata_masks", "per_chip_area_confusion", "per_event_metrics",
                       "pooled_csv_and_json_metrics", "quantity_allocation_identity", "macro_event_f1"],
            "methods": methods, "test_events": sorted(events), "test_chip_count": len(tests),
            "verified_prediction_count": len(details), "per_prediction": details,
            "grid_verification": {
                "tolerance_pixels": GRID_ATOL_PIXELS,
                "measure": "maximum Euclidean displacement of four outer corners in reference-label pixel coordinates",
                "finding": "Initial exact-affine comparison rejected SAR/label scale coefficient differences consistent with floating-point serialization. CRS and shape remain exact checks; no resampling or broad Affine default tolerance is used.",
                "max_measured_displacement_pixels": max(g["max_corner_displacement_pixels"] for g in grid_checks),
                "nonidentical_affine_count": sum(not g["exact_affine_equal"] for g in grid_checks),
                "comparisons": grid_checks,
            },
            "pooled_counts_m2": {m: c.tolist() for m, c in totals.items()}}


def main():
    # Existence is checked before reading inputs or writing any verification output.
    metrics_path = OUT / "metrics.json"
    if not metrics_path.is_file():
        print("Benchmark incomplete: metrics.json is absent. No verification output written.", file=sys.stderr)
        return 2
    report = {"passed": False, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "tolerance": {"absolute_km2": AREA_ATOL_KM2, "absolute_metric": METRIC_ATOL},
              "limitations": ["pixel_areas is shared with benchmark_core; area algorithm is not independently reimplemented",
                              "checks exported binary test predictions; does not retrain or verify probability calibration"],
              "verifier_sha256": sha(Path(__file__))}
    try:
        record = json.loads(metrics_path.read_text())
        report.update(verify(record))
        report["metrics_json_sha256"] = sha(metrics_path)
        report["passed"] = True
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "output": str(OUT / "verification.json"),
                      "error": report.get("error")}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Report the frozen structure experiment after every expected run completes.

Never trains, selects a best seed, changes thresholds, or reads original-test rasters.
Usage: .venv/bin/python tools/report_structure_experiment.py [--self-test]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("area_f1", "area_iou", "precision", "recall", "fpr", "fp_km2", "fn_km2",
           "signed_bias_km2", "tile_mae_km2", "relative_area_bias", "pixel_f1")
LIMITATIONS = [
    "The outer benchmark is the previously used original validation set, not a pristine independent test.",
    "This experiment uses a smaller fit population and a different supervision budget; its numbers cannot be directly compared with the earlier 0.5434 result.",
    "Two neural initialization/order seeds describe only limited variation, not strong robustness evidence. Trees have one actual deterministic fit each.",
    "Eight epochs and a common optimizer may underfit some architectures; these results do not establish architecture performance ceilings.",
    "Block-bootstrap intervals describe conditional spatial variation in this seen population; thresholds remain frozen and are not recalibrated per resample.",
    "Six predeclared comparisons and multiple operating points are exploratory; intervals are not adjusted for multiple comparisons.",
    "Observed training/inference durations depend on scheduling and system load; concurrent wall time is not a fair computational benchmark.",
    "Input spectral identities and label flood semantics remain unverified; reference masks are not asserted to be newly inundated ground truth.",
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value):
    return float(value) if value not in (None, "") else None


def load_runs(protocol):
    runs = {}
    protocol_hash = sha(ROOT / "structure_protocol.json")
    for name, cfg in protocol["models"].items():
        runs[name] = []
        for seed in cfg["seeds"]:
            directory = ROOT / "results/attachment1-structure/runs" / f"{name}-s{seed}"
            path = directory / "run.json"
            if not path.exists():
                raise ValueError(f"all 12 completed runs required; missing {name} seed {seed}")
            info = json.loads(path.read_text())
            if info.get("status") != "complete" or info["model"] != name or info["seed"] != seed:
                raise ValueError(f"incomplete/mismatched run: {directory.name}")
            if info["protocol_sha256"] != protocol_hash:
                raise ValueError(f"protocol hash mismatch: {directory.name}")
            for filename, key in (("metrics.csv", "metrics_sha256"), ("per_tile.csv", "per_tile_sha256")):
                if sha(directory / filename) != info[key]:
                    raise ValueError(f"metrics hash mismatch: {directory.name}/{filename}")
            if sha(directory / info["model_file"]) != info["model_sha256"]:
                raise ValueError(f"model hash mismatch: {directory.name}")
            metrics = csv_rows(directory / "metrics.csv")
            tiles = csv_rows(directory / "per_tile.csv")
            expected = {(role, region, op) for role in ("internal_calibration", "seen_outer_benchmark")
                        for region in ("all", "east", "west") for op in protocol["operating_points"]}
            keys = [(r["role"], r["region"], r["operating_point"]) for r in metrics]
            if len(keys) != len(set(keys)) or set(keys) != expected:
                raise ValueError(f"incomplete metric grid: {directory.name}")
            runs[name].append({"seed": seed, "info": info, "metrics": metrics, "tiles": tiles,
                               "directory": directory, "run_sha256": sha(path)})
    return runs


def require_verification(receipt, protocol_hash, runs):
    if receipt.get("status") != "passed" or receipt.get("scope") != "complete_experiment":
        raise ValueError("report requires independent complete-experiment verification")
    if receipt.get("integrity", {}).get("protocol_sha256") != protocol_hash:
        raise ValueError("verification receipt protocol hash mismatch")
    expected = {(model, run["seed"]): run["run_sha256"] for model, members in runs.items() for run in members}
    entries = receipt.get("runs", [])
    actual = {(r["model"], r["seed"]): r for r in entries}
    if len(entries) != len(actual) or set(actual) != set(expected):
        raise ValueError("verification receipt must cover every actual fit exactly once")
    for key, digest in expected.items():
        if actual[key].get("status") != "passed" or actual[key].get("run_sha256") != digest:
            raise ValueError(f"verification receipt stale or failed: {key}")


def summary_rows(protocol, runs):
    result = []
    for name, members in runs.items():
        for role in ("internal_calibration", "seen_outer_benchmark"):
            for region in ("all", "east", "west"):
                for op in protocol["operating_points"]:
                    group = []
                    for run in members:
                        row = next(r for r in run["metrics"] if (r["role"], r["region"], r["operating_point"]) == (role, region, op))
                        data = {"model": name, "role": role, "region": region, "operating_point": op,
                                "statistic": "seed", "seed": run["seed"], "actual_fit_count": len(members),
                                "threshold": float(row["threshold"]), **{k: number(row[k]) for k in METRICS}}
                        result.append(data)
                        group.append(data)
                    for stat, function in (("mean", np.mean), ("min", np.min), ("max", np.max)):
                        data = {"model": name, "role": role, "region": region, "operating_point": op,
                                "statistic": stat, "seed": "", "actual_fit_count": len(members)}
                        for key in ("threshold",) + METRICS:
                            values = [r[key] for r in group]
                            data[key] = float(function(values)) if all(v is not None for v in values) else None
                        result.append(data)
    return result


def block_arrays(tile_rows, tile_ids, blocks, op):
    lookup = {int(r["id"]): r for r in tile_rows if r["role"] == "seen_outer_benchmark" and r["operating_point"] == op}
    if len(lookup) != len([r for r in tile_rows if r["role"] == "seen_outer_benchmark" and r["operating_point"] == op]):
        raise ValueError("duplicate outer tile")
    if not set(tile_ids).issubset(lookup):
        raise ValueError("missing paired tile")
    block_index = {block: i for i, block in enumerate(blocks)}
    # Columns TP,FP,FN,TN, sum(abs(tile FP-FN)), number of tiles.
    result = np.zeros((len(blocks), 6), dtype="float64")
    for tile_id in tile_ids:
        row = lookup[tile_id]
        counts = np.array([float(row["area_" + k]) for k in ("tp", "fp", "fn", "tn")])
        index = block_index[row["block"]]
        result[index, :4] += counts
        result[index, 4] += abs(counts[1] - counts[2])
        result[index, 5] += 1
    return result


def aggregate_draws(seed_blocks, weights):
    """Recompute each fit's ratio and tile MAE, then average actual fit metrics."""
    per_seed = []
    for array in seed_blocks:
        summed = weights @ array
        tp, fp, fn = summed[:, 0], summed[:, 1], summed[:, 2]
        denominator = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)
        mae = np.divide(summed[:, 4], summed[:, 5], out=np.full(len(weights), np.nan), where=summed[:, 5] > 0) / 1e6
        per_seed.append(np.stack((f1, mae), axis=1))
    return np.mean(np.stack(per_seed), axis=0)


def bootstrap(protocol, runs, split):
    seed = protocol["uncertainty"]["seed"]
    repeats = protocol["uncertainty"]["bootstrap_replicates"]
    rng = np.random.default_rng(seed)
    records, draw_manifest = [], {}
    outer = [r for r in split["tiles"] if r["role"] == "seen_outer_benchmark"]
    for region in ("all", "east", "west"):
        rows = [r for r in outer if region == "all" or r["region"] == region]
        ids = [int(r["id"]) for r in rows]
        blocks = sorted({r["block"] for r in rows})
        # Exactly one draw matrix per region, reused for every model, seed and op.
        draws = rng.integers(0, len(blocks), size=(repeats, len(blocks)))
        weights = np.stack([np.bincount(d, minlength=len(blocks)) for d in draws]).astype("float64")
        draw_manifest[region] = {"blocks": blocks, "tile_count": len(ids),
                                 "draws_sha256": hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()}
        for op in protocol["operating_points"]:
            distributions, observed = {}, {}
            for model, members in runs.items():
                arrays = [block_arrays(run["tiles"], ids, blocks, op) for run in members]
                distributions[model] = aggregate_draws(arrays, weights)
                observed[model] = aggregate_draws(arrays, np.ones((1, len(blocks))))[0]
            for comparison in protocol["predeclared_comparisons"]:
                candidate, reference = comparison["candidate"], comparison["reference"]
                delta = distributions[candidate] - distributions[reference]
                point = observed[candidate] - observed[reference]
                for j, metric in enumerate(("area_f1", "tile_mae_km2")):
                    finite = np.isfinite(delta[:, j])
                    values = delta[finite, j]
                    records.append({**comparison, "region": region, "operating_point": op, "metric": metric,
                                    "delta_candidate_minus_reference": float(point[j]) if np.isfinite(point[j]) else None,
                                    "ci95_percentile": np.quantile(values, [0.025, 0.975]).tolist() if len(values) else [None, None],
                                    "valid_replicates": int(finite.sum()), "undefined_replicates": int((~finite).sum()),
                                    "candidate_fit_count": len(runs[candidate]), "reference_fit_count": len(runs[reference]),
                                    "favorable_direction": "positive" if metric == "area_f1" else "negative"})
    return {"replicates": repeats, "seed": seed, "draws": draw_manifest, "comparisons": records,
            "method": "Resample geographic blocks with replacement within each reported population; common draws across all models, actual fits and operating points. Recompute ratios/MAE per actual fit, then mean fits. Fixed inner-selected thresholds; no seed resampling or synthetic tree repeats.",
            "interval_scope": "conditional spatial percentile intervals, not multiplicity-adjusted"}


def configure_plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 170, "figure.facecolor": "white", "axes.facecolor": "#f7f9fc"})
    return plt


def plots(protocol, runs, summary, split, out):
    plt = configure_plotting()
    models = list(protocol["models"])
    labels = [m.replace("pixel_mlp_", "MLP ").replace("unet_", "UNet ").replace("lgb_", "LGB ").replace("_", " ") for m in models]
    colors = ["#4169a1", "#69a3d5", "#8c63b6", "#c294cc", "#228a75", "#d58a2e", "#c34e4e"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    for col, op in enumerate(protocol["operating_points"]):
        for row, (region, metric, title) in enumerate((("all", "area_f1", "All: area F1"), ("west", "area_f1", "West: area F1"), ("west", "tile_mae_km2", "West: tile area MAE (km²)"))):
            ax = axes[row, col]
            for i, model in enumerate(models):
                group = [r for r in summary if r["model"] == model and r["role"] == "seen_outer_benchmark" and r["region"] == region and r["operating_point"] == op]
                mean = next(r[metric] for r in group if r["statistic"] == "mean")
                raw = [r[metric] for r in group if r["statistic"] == "seed"]
                ax.bar(i, np.nan if mean is None else mean, color=colors[i], alpha=.8)
                finite = [v for v in raw if v is not None]
                if finite:
                    ax.plot([i, i], [min(finite), max(finite)], color="black", lw=2)
                    ax.scatter(np.linspace(i - .07, i + .07, len(finite)), finite, s=19, color="black", zorder=4)
            ax.set_title(f"{title} | {op}")
            ax.set_xticks(range(len(models)), labels, rotation=45, ha="right")
            ax.grid(axis="y", alpha=.22)
            if metric == "area_f1": ax.set_ylim(0, 1)
    fig.suptitle("Seen outer benchmark — bars: mean of actual fits; dots/ranges: seeds (not confidence intervals)", fontsize=14)
    fig.savefig(out / "performance.png"); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    neural = [m for m in models if protocol["models"][m]["family"] == "neural"]
    for ax, model in zip(axes.flat, neural):
        for run in runs[model]:
            loss = run["info"]["epoch_losses"]
            ax.plot([v["epoch"] for v in loss], [v["mean_bce"] for v in loss], marker="o", label=str(run["seed"]))
        ax.set_title(model); ax.set_xlabel("Epoch"); ax.set_ylabel("Training sparse-point BCE"); ax.legend(); ax.grid(alpha=.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.03, .85, "Final epoch only; no best-epoch selection.\n\nSame 152,576 supervised pixels,\n8 epochs, AdamW, no augmentation.\n\nLoss curves describe training fit;\nthey do not prove generalization.", va="top", linespacing=1.7)
    fig.savefig(out / "learning_curves.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
    for panel, (key, title) in enumerate((("parameters", "Neural trainable parameters"), ("train", "Observed fit duration (seconds)"), ("infer", "Observed inference: 244 tiles (seconds)"))):
        ax = axes[panel]
        for i, model in enumerate(models):
            values = []
            for run in runs[model]:
                info = run["info"]
                value = info["definition"]["trainable_parameters"] if key == "parameters" else info["train_seconds"] if key == "train" else sum(info["inference_seconds"].values())
                if value is not None: values.append(value)
            if values:
                ax.bar(i, np.mean(values), color=colors[i]); ax.scatter([i] * len(values), values, color="black", s=18, zorder=4)
            else:
                ax.text(i, .02, "tree: N/A", rotation=90, ha="center", transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(models)), labels, rotation=45, ha="right"); ax.set_title(title); ax.grid(axis="y", alpha=.2)
    fig.suptitle("Observed compute, not a controlled speed benchmark; scheduling/load may differ", fontsize=13)
    fig.savefig(out / "cost.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    palette = {"fit": "#3c8d76", "internal_calibration": "#df9b39", "seen_outer_benchmark": "#7156a4",
               "internal_buffer": "#c9ced6", "excluded_original_test": "#d8d8d8", "excluded_original_buffer": "#ececec"}
    for ax, region in zip(axes, ("east", "west")):
        for role, color in palette.items():
            rows = [r for r in split["tiles"] if r["region"] == region and r["role"] == role]
            if rows: ax.scatter([r["center"][0] for r in rows], [r["center"][1] for r in rows], s=18, marker="s", color=color, label=f"{role} ({len(rows)})")
        ax.set_title(region); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(fontsize=7, loc="best"); ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle("Frozen spatial assignment — excluded test locations only; no test raster or labels read")
    fig.savefig(out / "split.png"); plt.close(fig)


def self_test():
    # Unequal block sizes distinguish correct tile MAE from mean block MAE.
    a = np.array([[10, 4, 2, 30, 6, 2], [8, 1, 5, 20, 4, 1], [7, 3, 2, 10, 1, 1]], dtype="float64")
    rng = np.random.default_rng(20261128)
    weights = np.stack([np.bincount(d, minlength=3) for d in rng.integers(0, 3, (2000, 3))])
    lhs = aggregate_draws([a, a * np.array([1.2, .9, 1.1, 1, 1.3, 1])], weights)
    rhs = aggregate_draws([a.copy(), a * np.array([1.2, .9, 1.1, 1, 1.3, 1])], weights)
    assert np.array_equal(lhs - rhs, np.zeros_like(lhs))
    observed = aggregate_draws([a], np.ones((1, 3)))[0]
    assert np.isclose(observed[0], 50 / 67) and np.isclose(observed[1], 11 / 4 / 1e6)
    # Duplicating a deterministic fit must never change the statistic.
    assert np.array_equal(aggregate_draws([a], weights), aggregate_draws([a, a], weights))
    print("PASS: identical candidate/reference gives exactly zero for all 2000 paired draws; pooled F1, tile-weighted MAE and deterministic-fit statistics checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    protocol_path = ROOT / "structure_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    split_path = ROOT / protocol["split_path"]
    if sha(split_path) != protocol["split_sha256"]: raise ValueError("split hash mismatch")
    split = json.loads(split_path.read_text())
    runs = load_runs(protocol)  # Refuse partial report before creating outputs.
    verification_path = ROOT / "results/attachment1-structure/verification.json"
    receipt = json.loads(verification_path.read_text())
    require_verification(receipt, sha(protocol_path), runs)
    summary = summary_rows(protocol, runs)
    boot = bootstrap(protocol, runs, split)
    out = ROOT / "results/attachment1-structure/report"
    out.mkdir(parents=True, exist_ok=False)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    save_json(out / "bootstrap.json", boot)
    plots(protocol, runs, summary, split, out)
    sources = {str(protocol_path.relative_to(ROOT)): sha(protocol_path), str(split_path.relative_to(ROOT)): sha(split_path),
               str(verification_path.relative_to(ROOT)): sha(verification_path),
               str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__))}
    for members in runs.values():
        for run in members:
            for name in ("run.json", "metrics.csv", "per_tile.csv"):
                path = run["directory"] / name; sources[str(path.relative_to(ROOT))] = sha(path)
    data = {"protocol_sha256": sha(protocol_path), "sources": sources, "limitations": LIMITATIONS,
            "actual_fit_counts": {m: len(v) for m, v in runs.items()}, "summary": summary,
            "bootstrap": boot, "threshold_summary_note": "Mean/min/max threshold values are descriptive only; no averaged threshold is deployed.",
            "costs": {model: [{"seed": r["seed"], "parameters": r["info"]["definition"]["trainable_parameters"],
                               "train_seconds": r["info"]["train_seconds"], "inference_seconds": r["info"]["inference_seconds"],
                               "tree_actual_leaves": r["info"].get("tree_actual_leaves"), "tree_actual_trees": r["info"].get("tree_actual_trees")}
                              for r in members] for model, members in runs.items()}}
    data["artifacts"] = {path.name: sha(path) for path in sorted(out.iterdir()) if path.is_file()}
    save_json(out / "report-data.json", data)
    print(json.dumps({"output": str(out), "actual_fits": sum(map(len, runs.values())), "summary_rows": len(summary), "bootstrap_comparisons": len(boot["comparisons"])}))


if __name__ == "__main__":
    main()

"""Report the completed fixed Attachment 1 run; never trains or selects settings.

Run .venv/bin/python tools/report_attachment1.py after run.json says complete.
The main population excludes only the predeclared metadata-anomaly IDs. All
uncertainty is conditional on this spatial split and fitted models.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/.mplconfig"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, Patch
import rasterio

SEED = 20261128
REPLICATES = 2000
OPS = ("f1", "area_mae")
SHORT = {"sar_threshold": "SAR threshold", "lgb_sar": "SAR tree",
         "lgb_optical": "Optical tree", "lgb_fusion": "Fusion tree",
         "lgb_sar_context": "SAR + context", "lgb_fusion_context": "Fusion + context"}
CONDITION = ("Percentile 95% paired spatial-block bootstrap intervals, conditional on one "
             "fixed split and fitted models; not event-level generalization or training uncertainty.")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def statistics(counts):
    counts = np.asarray(counts, dtype=float)
    tp, fp, fn, tn = counts.sum(axis=0)
    truth = counts[:, 0] + counts[:, 2]
    abs_error = np.abs(counts[:, 1] - counts[:, 2])
    positive = truth > 0
    ratio = lambda numerator, denominator: float(numerator / denominator) if denominator else None
    return dict(tile_count=len(counts), tp_m2=float(tp), fp_m2=float(fp), fn_m2=float(fn), tn_m2=float(tn),
                f1=ratio(2 * tp, 2 * tp + fp + fn), iou=ratio(tp, tp + fp + fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                pixel_accuracy=ratio(tp + tn, tp + fp + fn + tn),
                positive_area_fraction=ratio(tp + fn, tp + fp + fn + tn),
                true_water_km2=float((tp + fn) / 1e6), pred_water_km2=float((tp + fp) / 1e6),
                fp_km2=float(fp / 1e6), fn_km2=float(fn / 1e6), bias_km2=float((fp - fn) / 1e6),
                quantity_km2=float(abs(fp - fn) / 1e6), allocation_km2=float(2 * min(fp, fn) / 1e6),
                sum_abs_tile_error_km2=float(abs_error.sum() / 1e6), tile_mae_km2=float(abs_error.mean() / 1e6),
                relative_area_bias=ratio(fp - fn, tp + fn),
                mean_relative_abs_error=float(np.mean(abs_error[positive] / truth[positive])) if positive.any() else None,
                relative_abs_error_tile_count=int(positive.sum()), zero_label_tile_count=int((~positive).sum()),
                zero_label_falsepositive_km2=float(counts[~positive, 1].sum() / 1e6),
                evaluated_m2=float(counts.sum()), evaluated_km2=float(counts.sum() / 1e6))


def percentile_interval(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return dict(lower=float(np.percentile(finite, 2.5)) if len(finite) else None,
                upper=float(np.percentile(finite, 97.5)) if len(finite) else None,
                valid_replicates=int(len(finite)), undefined_replicates=int(len(values) - len(finite)))


def bootstrap_group(ids, rows, counts, models, comparisons):
    """One shared block draw matrix pairs every method AND both operating points."""
    blocks = sorted({str(rows[i]["block"]) for i in ids})
    membership = np.array([[str(rows[i]["block"]) == block for i in ids] for block in blocks], dtype=float)
    # Resample blocks with replacement, retaining all member tiles each time.
    # Same seed/order makes a group's exact draw plan independently reproducible.
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=REPLICATES)
    tile_counts = draws @ membership.sum(axis=1)
    samples, result = {}, []
    for op in OPS:
        for model in models:
            c = counts[model, op, tuple(ids)]
            sampled_counts = draws @ (membership @ c)
            tp, fp, fn = sampled_counts[:, :3].T
            denominator = 2 * tp + fp + fn
            f1 = np.divide(2 * tp, denominator, out=np.full(REPLICATES, np.nan), where=denominator > 0)
            mae = (draws @ (membership @ np.abs(c[:, 1] - c[:, 2]))) / tile_counts / 1e6
            samples[model, op] = (f1, mae)
        for candidate, reference in comparisons:
            cf1, cmae = samples[candidate, op]
            rf1, rmae = samples[reference, op]
            cpoint = statistics(counts[candidate, op, tuple(ids)])
            rpoint = statistics(counts[reference, op, tuple(ids)])
            result.append(dict(candidate=candidate, reference=reference, op=op,
                               delta_f1=None if cpoint["f1"] is None or rpoint["f1"] is None else cpoint["f1"] - rpoint["f1"],
                               delta_f1_ci95=percentile_interval(cf1 - rf1),
                               delta_tile_mae_km2=cpoint["tile_mae_km2"] - rpoint["tile_mae_km2"],
                               delta_tile_mae_km2_ci95=percentile_interval(cmae - rmae)))
    return dict(tile_count=len(ids), block_count=len(blocks), blocks=blocks,
                replicates=REPLICATES, seed=SEED,
                paired_draws_sha256=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),
                draw_algorithm="numpy.default_rng(seed).multinomial(B, ones(B)/B, size=2000)",
                caution="One spatial block: bootstrap degenerates; interval does not establish uncertainty." if len(blocks) < 2 else None,
                comparisons=result)


def comparison_plot(out, summary, models):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    lookup = {(r["model"], r["op"]): r for r in summary if r["population"] == "primary"}
    x = np.arange(len(models))
    for ax, metric, ylabel in zip(axes, ("f1", "tile_mae_km2"), ("Area-weighted F1 (higher is better)", "Tile area MAE, km2 (lower is better)")):
        for offset, op, color, label in ((-0.19, "f1", "#2563eb", "Validation F1 threshold"),
                                          (0.19, "area_mae", "#f59e0b", "Validation area-MAE threshold")):
            values = [lookup[m, op][metric] for m in models]
            ax.bar(x + offset, [np.nan if value is None else value for value in values], width=0.36, color=color, label=label)
        ax.set_xticks(x, [SHORT[m] for m in models], rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Attachment 1: primary test population (n={lookup[models[0], 'f1']['tile_count']})\nFixed methods; thresholds selected on validation only", fontsize=13)
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def split_plot(out, split, excluded):
    colors = dict(train="#2563eb", val="#f59e0b", test="#16a34a", buffer="#d1d5db")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for ax, region in zip(axes, ("west", "east")):
        regional = [r for r in split["tiles"] if r["region"] == region]
        for row in regional:
            left, bottom, right, top = row["bounds"]
            anomaly = int(row["id"]) in excluded
            ax.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                   facecolor=colors[row["split"]], edgecolor="#b91c1c" if anomaly else "white",
                                   linewidth=0.9 if anomaly else 0.15, hatch="//" if anomaly else None))
        ax.autoscale_view()
        ax.set_aspect(1 / np.cos(np.deg2rad(np.mean([r["center"][1] for r in regional]))))
        ax.set_title(f"{region.title()} geographic cluster")
        ax.set_xlabel("Longitude (degrees)")
        ax.set_ylabel("Latitude (degrees)")
        for cut in split.get("cuts", {}).get(region, []):
            ax.axvline(cut, color="#475569", linewidth=0.7, linestyle="--")
    handles = [Patch(facecolor=color, label=part.title()) for part, color in colors.items()]
    handles.append(Patch(facecolor="white", edgecolor="#b91c1c", hatch="//", label="Predeclared grid anomaly"))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=9)
    fig.suptitle("Geometry-only spatial split; gray tiles are withheld buffers")
    fig.savefig(out / "spatial_split.png", dpi=170)
    plt.close(fig)


def examples_plot(out, ids, rows):
    # This import is for aligned display arrays only; no runner main/fit call.
    from run_attachment1 import read_tile
    selected = [ids[0], ids[len(ids) // 2], ids[-1]]
    fig, axes = plt.subplots(3, 6, figsize=(17, 9), constrained_layout=True)
    water = ListedColormap(["#e5e7eb", "#2563eb"])
    errors = ListedColormap(["#f3f4f6", "#2563eb", "#ef4444", "#f59e0b"])
    titles = ["DN channels 1/2/3\n(not confirmed RGB)", "SAR HH DN", "Reference label",
              "SAR threshold", "Fusion + context", "Fusion + context errors"]
    for rr, tile_id in enumerate(selected):
        image, mask, y, valid, area, profile, metadata = read_tile(ROOT, rows[tile_id])
        shown = np.moveaxis(image[:3], 0, -1) / 255.0
        shown = np.nan_to_num(shown, nan=0.0)
        axes[rr, 0].imshow(np.dstack([shown, mask.astype(float)]))
        axes[rr, 1].imshow(np.ma.array(image[4], mask=~mask), cmap="gray", vmin=0, vmax=255)
        axes[rr, 2].imshow(np.ma.array(y, mask=~valid), cmap=water, vmin=0, vmax=1)
        predictions = []
        for cc, model in ((3, "sar_threshold"), (4, "lgb_fusion_context")):
            with rasterio.open(out / "predictions" / f"{model}_f1" / f"{tile_id}.tif") as src:
                pred = src.read(1)
            if not np.array_equal(pred != 255, valid):
                raise ValueError(f"prediction mask differs from display domain: {tile_id} {model}")
            predictions.append(pred)
            axes[rr, cc].imshow(np.ma.array(pred, mask=~valid), cmap=water, vmin=0, vmax=1)
        pred = predictions[-1]
        error = np.zeros(y.shape, dtype="uint8")
        error[valid & (y == 1) & (pred == 1)] = 1
        error[valid & (y == 0) & (pred == 1)] = 2
        error[valid & (y == 1) & (pred == 0)] = 3
        axes[rr, 5].imshow(np.ma.array(error, mask=~valid), cmap=errors, norm=BoundaryNorm(np.arange(-0.5, 4.5), 4))
        for cc in range(6):
            axes[rr, cc].set_xticks([])
            axes[rr, cc].set_yticks([])
            if rr == 0:
                axes[rr, cc].set_title(titles[cc], fontsize=10)
        axes[rr, 0].set_ylabel(f"Tile {tile_id}", fontsize=11)
    fig.legend(handles=[Patch(facecolor=color, label=label) for color, label in
                        zip(errors.colors, ("True negative", "True positive", "False positive", "False negative"))],
               loc="outside lower center", ncol=4)
    fig.suptitle("Predetermined examples: first / middle / last primary-test ID\nF1 operating point; not selected by performance; transparent pixels are outside the valid domain", fontsize=13)
    fig.savefig(out / "examples.png", dpi=160)
    plt.close(fig)
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/attachment1-spatial")
    args = parser.parse_args(argv)
    out = args.results.resolve()
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise ValueError("report requires a complete experiment run")
    protocol_path = ROOT / "attachment1_protocol.json"
    split_path = ROOT / "problem/data/attachment1/split.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    for key, path in (("protocol_sha256", protocol_path), ("split_sha256", split_path),
                      ("script_sha256", ROOT / "tools/run_attachment1.py")):
        if run[key] != sha(path):
            raise ValueError(f"frozen input changed: {path}")
    models = protocol["models"]
    excluded = set(map(int, protocol["primary_test_exclude_ids"]))
    rows = {int(row["id"]): row for row in split["tiles"]}
    test = sorted(i for i, row in rows.items() if row["split"] == "test")
    if not excluded.issubset(test):
        raise ValueError("predeclared exclusions must be test tiles")
    primary = sorted(set(test) - excluded)
    groups = {"primary": primary, "all_test": test, "metadata_anomalies": sorted(excluded)}
    for region in ("east", "west"):
        groups[f"primary_{region}"] = [i for i in primary if rows[i]["region"] == region]
        groups[f"all_test_{region}"] = [i for i in test if rows[i]["region"] == region]
    if len(primary) < 3:
        raise ValueError("at least three primary test tiles required")
    per_tile = read_csv(out / "per_tile.csv")
    metrics = read_csv(out / "metrics.csv")
    lookup = {}
    for row in per_tile:
        if row["split"] != "test":
            continue
        key = (row["model"], row["op"], int(row["id"]))
        if key in lookup:
            raise ValueError(f"duplicate per_tile key: {key}")
        if key[2] not in test or row["block"] != str(rows[key[2]]["block"]):
            raise ValueError(f"inconsistent test identity/block: {key}")
        lookup[key] = row
    expected = {(m, op, i) for m in models for op in OPS for i in test}
    if set(lookup) != expected:
        raise ValueError("test per_tile population does not match frozen models/ops/split")
    counts, summary = {}, []
    for group, ids in groups.items():
        if not ids:
            continue
        for model in models:
            for op in OPS:
                c = np.array([[float(lookup[model, op, i][k]) for k in ("tp_m2", "fp_m2", "fn_m2", "tn_m2")] for i in ids])
                if not np.isfinite(c).all() or (c < 0).any():
                    raise ValueError("invalid confusion areas")
                counts[model, op, tuple(ids)] = c
                threshold = float(run["selection"][model]["selected"][op]["threshold"])
                if any(float(lookup[model, op, i]["threshold"]) != threshold for i in ids):
                    raise ValueError("per-tile threshold differs from frozen validation choice")
                summary.append(dict(population=group, model=model, op=op, threshold=threshold,
                                    block_count=len({rows[i]["block"] for i in ids}), **statistics(c)))
    # Reconcile source metrics before producing any report artifacts.
    for model in models:
        for op in OPS:
            source = [r for r in metrics if r["split"] == "test" and r["model"] == model and r["op"] == op]
            if len(source) != 1:
                raise ValueError("expected exactly one all-test source summary per model/op")
            derived = statistics(counts[model, op, tuple(test)])
            for key, value in derived.items():
                if key not in source[0]:
                    continue
                existing = None if source[0][key] == "" else float(source[0][key])
                if (value is None) != (existing is None) or (value is not None and not np.isclose(value, existing, rtol=1e-9, atol=1e-8)):
                    raise ValueError(f"metrics/per_tile mismatch: {model}/{op}/{key}")
    comparisons = [(m, "sar_threshold") for m in models if m != "sar_threshold"]
    for text in protocol["primary_comparisons"]:
        candidate, reference = text.split(" versus ")
        if (candidate, reference) not in comparisons:
            comparisons.append((candidate, reference))
    bootstrap = dict(condition=CONDITION, difference_definition="candidate minus reference; positive delta F1 and negative delta MAE favor candidate",
                     numpy_version=np.__version__, groups={})
    for group, ids in groups.items():
        if ids:
            bootstrap["groups"][group] = bootstrap_group(ids, rows, counts, models, comparisons)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    save_json(out / "bootstrap.json", bootstrap)
    comparison_plot(out, summary, models)
    split_plot(out, split, excluded)
    example_ids = examples_plot(out, primary, rows)
    validation_baseline = next(row for row in metrics if row["split"] == "val" and row["model"] == "sar_threshold" and row["op"] == "f1")
    prevalence = dict(training_sample_positive_fraction=run["train_sample_class_counts"]["1"] / run["train_samples"],
                      validation_positive_area_fraction=float(validation_baseline["true_water_km2"]) / float(validation_baseline["evaluated_km2"]),
                      test_positive_area_fraction_by_population={row["population"]: row["positive_area_fraction"]
                          for row in summary if row["model"] == "sar_threshold" and row["op"] == "f1"},
                      note="Training fraction is unweighted sampled pixels; validation/test fractions are area weighted. Geographic split changes class prevalence; no post-hoc rebalancing or test retuning.")
    payload = dict(status="complete", primary_operating_point="f1", auxiliary_operating_point="area_mae",
                   population_ids=groups, excluded_ids=sorted(excluded), exclusion_reason=protocol["exclusion_reason"],
                   example_ids=example_ids, example_selection="ascending primary IDs: index 0, len(ids)//2, -1; not performance based",
                   condition=CONDITION, summary=summary, bootstrap=bootstrap, class_prevalence=prevalence,
                   all_negative_reference={"role": "diagnostic only; not a seventh trained model or tuned operating point",
                       "population": "primary", **statistics(np.column_stack([
                           np.zeros(len(primary)), np.zeros(len(primary)),
                           counts["sar_threshold", "f1", tuple(primary)][:, 0] + counts["sar_threshold", "f1", tuple(primary)][:, 2],
                           counts["sar_threshold", "f1", tuple(primary)][:, 1] + counts["sar_threshold", "f1", tuple(primary)][:, 3]]))},
                   validation_metrics=[row for row in metrics if row["split"] == "val"],
                   versions=dict(numpy=np.__version__, matplotlib=matplotlib.__version__),
                   source_sha256={str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha(path)
                                  for path in [out / "per_tile.csv", out / "metrics.csv", out / "run.json", protocol_path, split_path, Path(__file__)]},
                   caveats=["Label semantics do not establish newly inundated area.",
                            "Four stored optical DN channels have unconfirmed physical meaning.",
                            "Metadata-anomaly exclusions were specified before fitting; all-test and anomaly groups are sensitivity results.",
                            "Lower signed aggregate bias alone does not establish better spatial or tile-area accuracy.",
                            "East/west groups are geographic clusters, not land-cover classes."])
    save_json(out / "report-data.json", payload)
    print(f"Report complete: {out}; primary n={len(primary)}, all-test n={len(test)}", flush=True)


if __name__ == "__main__":
    main()

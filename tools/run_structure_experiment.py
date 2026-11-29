"""Fixed structure comparison runner; synthetic timing never reads study data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import platform
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch import nn

from structure_models import MODEL_NAMES, NN_NAMES, make_model, model_description


def benchmark(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(1907)
    x = torch.from_numpy(rng.random((16, 5, 128, 128), dtype=np.float32))
    y = torch.from_numpy(rng.integers(0, 2, (16, 256)).astype("float32"))
    idx = torch.from_numpy(np.stack([rng.choice(64 * 64, 256, replace=False) for _ in range(16)]))
    records = []
    for name in NN_NAMES if args.model is None else [args.model]:
        if name not in NN_NAMES:
            raise ValueError("synthetic timing supports neural models only")
        model = make_model(name, args.seed)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        criterion = nn.BCEWithLogitsLoss()
        durations = []
        for step in range(args.steps + 2):
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(x)[:, 0, 32:96, 32:96].reshape(16, -1).gather(1, idx)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            if step >= 2:
                durations.append(time.perf_counter() - start)
        model.eval()
        inference = []
        with torch.inference_mode():
            for _ in range(args.steps):
                start = time.perf_counter()
                p = model(x).sigmoid()
                inference.append(time.perf_counter() - start)
        assert p.shape == (16, 1, 128, 128) and torch.isfinite(p).all()
        info = model_description(name, args.seed)
        info.update(train_batch_seconds=float(np.median(durations)),
                    infer_batch_seconds=float(np.median(inference)),
                    fit_tiles=args.fit_tiles, epochs=8, batch_size=16,
                    estimated_fit_seconds=float(np.median(durations) * math.ceil(args.fit_tiles * 2 / 16) * 8),
                    measured_train_batch_seconds=durations, measured_infer_batch_seconds=inference,
                    final_synthetic_loss=float(loss.detach()))
        records.append(info)
        print(json.dumps(info), flush=True)
    return records


ROOT = Path(__file__).resolve().parents[1]
GRID = np.arange(1, 20, dtype="float64") / 20


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_nn(model, x, y, indices, seed, epochs, sampled_pointwise=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    losses = []
    model.train()
    start = time.perf_counter()
    for epoch in range(epochs):
        # Dedicated RNG prevents architecture-dependent initializers consuming shuffle RNG.
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed + epoch)).numpy()
        total, count = 0.0, 0
        for offset in range(0, len(order), 16):
            rows = order[offset:offset + 16]
            xb = torch.from_numpy(np.array(x[rows], copy=True))
            yb = torch.from_numpy(np.array(y[rows], copy=True))
            ib = torch.from_numpy(np.array(indices[rows], copy=True))
            optimizer.zero_grad(set_to_none=True)
            if sampled_pointwise:
                # RF1 + no normalization/dropout: unsupervised pixels have no
                # contribution to these logits or their parameter gradients.
                points = xb[:, :, 32:96, 32:96].flatten(2).gather(2, ib[:, None, :].expand(-1, 5, -1))
                logits = model(points.unsqueeze(2))[:, 0, 0, :]
            else:
                logits = model(xb)[:, 0, 32:96, 32:96].flatten(1).gather(1, ib)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("nonfinite training gradient")
            optimizer.step()
            total += float(loss.detach()) * len(rows)
            count += len(rows)
        losses.append({"epoch": epoch + 1, "mean_bce": total / count})
        print(json.dumps(losses[-1]), flush=True)
    return losses, time.perf_counter() - start


def predict_tile(model, name, x, threads):
    if x.shape != (5, 256, 256) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("invalid cached evaluation input")
    if name.startswith("lgb_"):
        return model.booster_.predict(x.reshape(5, -1).T, num_threads=threads).reshape(256, 256).astype("float32")
    padded = np.pad(x, ((0, 0), (32, 32), (32, 32)), mode="reflect")
    locations = [(r, c) for r in range(0, 256, 64) for c in range(0, 256, 64)]
    patches = np.stack([padded[:, r:r + 128, c:c + 128] for r, c in locations])
    with torch.inference_mode():
        cores = model(torch.from_numpy(patches))[:, 0, 32:96, 32:96].sigmoid().numpy()
    result = np.empty((256, 256), dtype="float32")
    for core, (r, c) in zip(cores, locations):
        result[r:r + 64, c:c + 64] = core
    return result


def counts_grid(score, y, valid, area):
    # Use histogram counts with >= threshold semantics, for pixels and m².
    if not valid.any() or not np.isfinite(score[valid]).all() or not np.isin(y[valid], [0, 1]).all():
        raise ValueError("invalid evaluation domain or prediction")
    bins = np.searchsorted(GRID, score[valid], side="right")
    positive = y[valid] == 1
    result = []
    for weights in (np.ones(int(valid.sum()), dtype="float64"), area[valid]):
        pos = np.bincount(bins[positive], weights=weights[positive], minlength=20)
        neg = np.bincount(bins[~positive], weights=weights[~positive], minlength=20)
        tp, fp = np.cumsum(pos[::-1])[::-1][1:], np.cumsum(neg[::-1])[::-1][1:]
        result.append(np.stack([tp, fp, pos.sum() - tp, neg.sum() - fp], 1))
    return np.stack(result)


def choose_thresholds(records):
    a = np.stack([r["counts"][1] for r in records])
    total = a.sum(0)
    denom = 2 * total[:, 0] + total[:, 1] + total[:, 2]
    f1 = np.divide(2 * total[:, 0], denom, out=np.zeros(19), where=denom > 0)
    mae = np.abs(a[:, :, 1] - a[:, :, 2]).mean(0) / 1e6
    if not (total[:, 0] + total[:, 2]).max() > 0:
        raise ValueError("calibration lacks positive reference area")
    return {"fixed_0.5": 9, "f1": int(np.argmax(f1)), "area_mae": int(np.argmin(mae))}, {
        "grid": GRID.tolist(), "area_weighted_f1": f1.tolist(), "tile_mae_km2": mae.tolist(), "tie_break": "lowest threshold"}


def summary(records, index):
    pc = np.stack([r["counts"][0, index] for r in records])
    ac = np.stack([r["counts"][1, index] for r in records])
    result = {"tile_count": len(records)}
    for prefix, values in (("pixel_", pc), ("area_", ac)):
        tp, fp, fn, tn = values.sum(0)
        ratio = lambda n, d: float(n / d) if d else None
        result.update({prefix + "f1": ratio(2 * tp, 2 * tp + fp + fn),
                       prefix + "iou": ratio(tp, tp + fp + fn),
                       prefix + "precision": ratio(tp, tp + fp),
                       prefix + "recall": ratio(tp, tp + fn), "" + prefix + "fpr": ratio(fp, fp + tn)})
        result.update({prefix + k: float(v) for k, v in zip(("tp", "fp", "fn", "tn"), (tp, fp, fn, tn))})
    tp, fp, fn, tn = ac.sum(0)
    result.update(area_bias_km2=float((fp - fn) / 1e6), tile_mae_km2=float(np.abs(ac[:, 1] - ac[:, 2]).mean() / 1e6),
                  relative_area_bias=float((fp - fn) / (tp + fn)) if tp + fn else None,
                  true_water_km2=float((tp + fn) / 1e6), predicted_water_km2=float((tp + fp) / 1e6))
    result.update(precision=result["area_precision"], recall=result["area_recall"], fpr=result["area_fpr"],
                  fp_km2=float(fp / 1e6), fn_km2=float(fn / 1e6), signed_bias_km2=float((fp - fn) / 1e6))
    return result


def check_protocol(p, model, seed):
    expected_training = {"epochs": 8, "batch_size": 16, "optimizer": "AdamW", "lr": 0.001,
                         "weight_decay": 0.0001, "threads": 4, "loss": "BCEWithLogitsLoss",
                         "class_weight": None, "augmentation": False, "checkpoint": "final_epoch",
                         "shuffle_seed": "model_seed+epoch", "paired_unet_backend_init": True}
    expected_input = {"channels": 5, "scale": 255, "patch": 128, "core": 64, "halo": 32,
                      "patches_per_tile": 2, "points_per_patch": 256}
    for group, expected in (("training", expected_training), ("input", expected_input)):
        for k, v in expected.items():
            if p[group].get(k) != v:
                raise ValueError(f"protocol {group}.{k} must equal {v!r}")
    if set(p["models"]) != set(MODEL_NAMES) or seed not in p["models"][model]["seeds"]:
        raise ValueError("model/seed not authorized by protocol")
    if p["models"][model]["family"] != ("tree" if model.startswith("lgb_") else "neural"):
        raise ValueError("protocol family mismatch")
    if not np.array_equal(np.asarray(p["thresholds"]), GRID):
        raise ValueError("threshold grid must equal .05:.05:.95")
    if p["operating_points"] != ["fixed_0.5", "f1", "area_mae"]:
        raise ValueError("unexpected operating points")
    expected_eval = {"calibration_role": "internal_calibration", "benchmark_role": "seen_outer_benchmark", "no_original_test": True}
    if any(p["evaluation"].get(k) != v for k, v in expected_eval.items()):
        raise ValueError("evaluation roles must remain frozen")
    for name, cfg in p["models"].items():
        if name.startswith("lgb_"):
            expected = {"n_estimators": 100, "num_leaves": 15 if name == "lgb_small" else 63,
                        "learning_rate": 0.05, "min_child_samples": 100, "class_weight": None}
            if any(cfg.get(k) != v for k, v in expected.items()) or cfg["seeds"] != [20261128]:
                raise ValueError(f"changed tree definition: {name}")
        elif cfg["parameters"] != model_description(name)["trainable_parameters"] or cfg["seeds"] != [20261128, 20261129]:
            raise ValueError(f"changed neural definition: {name}")


def run_experiment(args):
    protocol_path = Path(args.protocol).resolve()
    p = json.loads(protocol_path.read_text())
    check_protocol(p, args.model, args.seed)
    cache = ROOT / p["cache_dir"]
    split_path = ROOT / p["split_path"]
    split = json.loads(split_path.read_text())
    rows = split["tiles"]
    ids = [int(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate tile ids in split")
    fit_ids = {int(r["id"]) for r in rows if r["role"] == "fit"}
    eval_rows = [r for r in rows if r["role"] in ("internal_calibration", "seen_outer_benchmark")]
    if any(r["original_split"] == "test" for r in eval_rows) or any(r["original_split"] != "train" for r in rows if r["role"] == "fit"):
        raise ValueError("forbidden original test or nontraining fit access")
    train_paths = [cache / name for name in ("train_x.npy", "train_targets.npy", "train_indices.npy", "train_meta.json")]
    meta = json.loads(train_paths[3].read_text())
    if sha(split_path) != p["split_sha256"] or sha(train_paths[3]) != p["cache_manifest_sha256"]:
        raise ValueError("frozen split/cache manifest hash mismatch")
    if meta["structure_split_sha256"] != p["split_sha256"]:
        raise ValueError("cache is bound to a different split")
    for path in train_paths[:3]:
        if sha(path) != meta["cache_hashes"][path.name]:
            raise ValueError(f"training cache hash mismatch: {path.name}")
    patches = meta["patches"]
    if len(patches) != 2 * len(fit_ids) or {int(r["id"]) for r in patches} != fit_ids:
        raise ValueError("patch cache does not cover fit population exactly")
    for tile_id in fit_ids:
        group = [r for r in patches if int(r["id"]) == tile_id]
        if len(group) != 2 or len({(r["core_row"], r["core_col"]) for r in group}) != 2:
            raise ValueError("each fit tile needs two distinct cores")
    x, y, indices = [np.load(path, mmap_mode="r", allow_pickle=False) for path in train_paths[:3]]
    n = len(patches)
    if x.shape != (n, 5, 128, 128) or x.dtype != np.float32 or y.shape != (n, 256) or y.dtype != np.float32 or indices.shape != (n, 256) or indices.dtype != np.int64:
        raise ValueError("incorrect training cache shape or dtype")
    if not np.isin(y, [0, 1]).all() or indices.min() < 0 or indices.max() >= 4096 or any(len(np.unique(i)) != 256 for i in indices):
        raise ValueError("invalid supervision values or duplicate indices")
    if any(r["core_row"] not in (0, 64, 128, 192) or r["core_col"] not in (0, 64, 128, 192) for r in patches):
        raise ValueError("cores must be disjoint grid cells")
    if not np.array_equal(indices, np.asarray([r["indices"] for r in patches], dtype="int64")):
        raise ValueError("supervision indices differ from frozen manifest")
    if n * 256 != p["input"]["supervised_points"]:
        raise ValueError("supervised point count differs from protocol")
    for start in range(0, n, 16):
        xx = x[start:start + 16]
        if not np.isfinite(xx).all() or xx.min() < 0 or xx.max() > 1:
            raise ValueError("training inputs must be finite normalized DN")
    out = ROOT / args.output / f"{args.model}-s{args.seed}"
    # Atomic mkdir gives each run exclusive ownership, including concurrent invocations.
    out.mkdir(parents=True, exist_ok=False)
    (out / "score").mkdir()
    input_hashes = {str(path.relative_to(ROOT)): sha(path) for path in train_paths + [split_path, protocol_path]}
    script_hashes = {str(path.relative_to(ROOT)): sha(path) for path in [Path(__file__).resolve(), Path(__file__).with_name("structure_models.py").resolve()]}
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = make_model(args.model, args.seed, threads=4)
    info = {"status": "running", "model": args.model, "seed": args.seed,
            "protocol_sha256": sha(protocol_path), "split_sha256": sha(split_path),
            "input_hashes": input_hashes, "script_hashes": script_hashes,
            "source_manifest_sha256": hashlib.sha256(json.dumps(meta["source_files"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "cache_manifest_sha256": sha(train_paths[3]),
            "definition": model_description(args.model, args.seed),
            "training": p["training"],
            "training_compute_strategy": "gather_supervised_RF1_points_before_MLP" if args.model.startswith("pixel_mlp_") else "fixed_spatial_patch" if args.model in NN_NAMES else "fixed_supervised_point_features",
            "fit_tiles": len(fit_ids), "training_patches": n,
            "supervised_pixels": n * 256, "torch": torch.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "platform": platform.platform(),
            "paired_unet_backend_seed": args.seed + 1000003,
            "metric_convention": "pixel and area weighted classification; threshold selection uses area F1 and per tile area MAE; score>=threshold"}
    save_json(out / "run.json", info)
    if args.model.startswith("lgb_"):
        features = np.concatenate([np.take_along_axis(np.asarray(x[i:i + 16, :, 32:96, 32:96]).reshape(-1, 5, 4096),
                                   indices[i:i + 16, None, :], axis=2).transpose(0, 2, 1).reshape(-1, 5)
                                   for i in range(0, n, 16)])
        started = time.perf_counter()
        model.fit(features, np.asarray(y).reshape(-1))
        train_seconds = time.perf_counter() - started
        losses = []
        model_path = out / "model.txt"
        model.booster_.save_model(str(model_path))
        dump = model.booster_.dump_model()
        info["tree_actual_leaves"] = sum(t["num_leaves"] for t in dump["tree_info"])
        info["tree_actual_trees"] = len(dump["tree_info"])
        import lightgbm
        info["lightgbm"] = lightgbm.__version__
    else:
        losses, train_seconds = train_nn(model, x, y, indices, args.seed, p["training"]["epochs"],
                                        sampled_pointwise=args.model.startswith("pixel_mlp_"))
        model.eval()
        model_path = out / "model.pt"
        torch.save({"model": args.model, "seed": args.seed, "state_dict": model.state_dict()}, model_path)
    info.update(train_seconds=train_seconds, epoch_losses=losses, model_file=model_path.name, model_sha256=sha(model_path))
    save_json(out / "run.json", info)
    records = []
    score_hashes, eval_input_hashes = {}, {}
    inference_seconds = {"internal_calibration": 0.0, "seen_outer_benchmark": 0.0}
    chosen = None
    for role in ("internal_calibration", "seen_outer_benchmark"):
        # Outer files are not even opened until model and inner thresholds are frozen.
        for row in sorted((r for r in eval_rows if r["role"] == role), key=lambda r: int(r["id"])):
            path = cache / "tiles" / f"{row['id']}.npz"
            eval_input_hashes[str(path.relative_to(ROOT))] = sha(path)
            if eval_input_hashes[str(path.relative_to(ROOT))] != meta["cache_hashes"][str(path.relative_to(cache))]:
                raise ValueError(f"evaluation cache hash mismatch: {path.name}")
            with np.load(path, allow_pickle=False) as data:
                xx, yy, valid, area = (data[k] for k in ("x", "y", "valid", "area"))
            if yy.shape != (256, 256) or valid.shape != yy.shape or valid.dtype != bool or area.shape != yy.shape or not np.isfinite(area).all() or not (area > 0).all():
                raise ValueError("invalid evaluation cache")
            started = time.perf_counter()
            score = predict_tile(model, args.model, xx, 4)
            inference_seconds[role] += time.perf_counter() - started
            if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
                raise ValueError("invalid prediction probability")
            score[~valid] = np.nan
            score_path = out / "score" / f"{row['id']}.npz"
            np.savez_compressed(score_path, score=score)
            score_hashes[str(row["id"])] = sha(score_path)
            records.append({"row": row, "counts": counts_grid(score, yy, valid, area)})
        if role == "internal_calibration":
            chosen, curve = choose_thresholds(records)
            info["selected_thresholds"] = {op: float(GRID[index]) for op, index in chosen.items()}
            info["calibration_curve"] = curve
            save_json(out / "thresholds.json", {"selected": info["selected_thresholds"], "curve": curve, "model_sha256": info["model_sha256"]})
            save_json(out / "run.json", info)
    metric_rows, tile_rows = [], []
    for op, index in chosen.items():
        for role in ("internal_calibration", "seen_outer_benchmark"):
            for region in ("all", "east", "west"):
                group = [r for r in records if r["row"]["role"] == role and (region == "all" or r["row"]["region"] == region)]
                if group:
                    metric_rows.append({"model": args.model, "seed": args.seed, "role": role, "region": region,
                                        "operating_point": op, "threshold": float(GRID[index]), **summary(group, index)})
        for record in records:
            row = record["row"]
            tile_rows.append({"model": args.model, "seed": args.seed, "id": row["id"], "region": row["region"],
                              "role": row["role"], "block": row["block"], "operating_point": op,
                              "threshold": float(GRID[index]), **summary([record], index)})
    save_csv(out / "metrics.csv", metric_rows)
    save_csv(out / "per_tile.csv", tile_rows)
    info.update(status="complete", inference_seconds=inference_seconds, score_hashes=score_hashes,
                evaluation_input_hashes=eval_input_hashes, metrics_sha256=sha(out / "metrics.csv"),
                per_tile_sha256=sha(out / "per_tile.csv"), evaluation_tiles=len(records))
    save_json(out / "run.json", info)
    print(json.dumps({"output": str(out), "status": "complete", "train_seconds": train_seconds}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--fit-tiles", type=int, default=298)
    parser.add_argument("--protocol", default=str(ROOT / "structure_protocol.json"))
    parser.add_argument("--output", default="results/attachment1-structure/runs")
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args)
    elif args.model is None:
        parser.error("--model is required for a real run")
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()

"""Frozen search neural runner. Training opens no development arrays or rasters.

Commands: selftest; tiny-fit; train --config ID --seed N; predict --config ID
--seed N --epoch {8,32,64,128}. No validation metrics are computed here.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from search_neural_models import (ARCHITECTURES, make_model, active_loss,
                                  learning_rate, supervised_logits, checked_step)

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def script_hashes():
    return {name: sha(ROOT / "tools" / name) for name in
            ("search_neural_models.py", "run_search_neural.py", "structure_models.py")}


def setup():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def protocol(path):
    path = Path(path).resolve()
    p = json.loads(path.read_text())
    if p["neural"]["epochs"] != 64 or p["neural"]["threads"] != 4:
        raise ValueError("unexpected neural protocol")
    return p, sha(path)


def configuration(p, name, seed):
    matches = [c for c in p["neural"]["configurations"] if c["id"] == name]
    if len(matches) != 1 or seed not in matches[0]["seeds"]:
        raise ValueError("unregistered config/seed")
    return matches[0]


def cache_file(cache, manifest, name):
    path = cache / name
    expected = manifest["files"].get(name)
    if expected is None:
        expected = manifest["files"].get(str(path.relative_to(ROOT)))
    if expected is None or sha(path) != expected:
        raise ValueError("cache digest mismatch: " + name)
    return path


def load_train(p, digest):
    """Read allowlist: manifest plus exactly three training npy files only.

    Source hashes are provenance, not a request to open source rasters. In
    particular do not iterate over manifest.files to validate development data.
    """
    cache = ROOT / p["cache_dir"]
    manifest = json.loads((cache / "manifest.json").read_text())
    if manifest["protocol_sha256"] != digest or manifest["source_split_sha256"] != p["source_split_sha256"]:
        raise ValueError("cache/protocol binding mismatch")
    names = ("train_x.npy", "train_targets.npy", "train_indices.npy")
    paths = [cache_file(cache, manifest, n) for n in names]
    x, y, idx = [np.load(f, mmap_mode="r", allow_pickle=False) for f in paths]
    n = p["data"]["fit_tiles"] * 2
    if x.shape != (n, 5, 128, 128) or x.dtype != np.float32 or y.shape != (n, 256) or y.dtype != np.float32 or idx.shape != (n, 256) or idx.dtype != np.int64:
        raise ValueError("invalid train cache shape/type")
    patches = manifest["train_patches"]
    if len(patches) != n or not np.array_equal(idx, np.array([r["indices"] for r in patches], dtype=np.int64)):
        raise ValueError("training indices/manifest mismatch")
    groups = {}
    for row in patches:
        groups.setdefault(row["id"], []).append((row["core_row"], row["core_col"]))
        if row.get("original_split", "train") != "train":
            raise ValueError("forbidden training source")
    if len(groups) != p["data"]["fit_tiles"] or any(len(v) != 2 or len(set(v)) != 2 for v in groups.values()):
        raise ValueError("train tile coverage mismatch")
    if not np.isin(y, [0, 1]).all() or idx.min() < 0 or idx.max() >= 4096 or any(len(np.unique(row)) != 256 for row in idx):
        raise ValueError("invalid labels/indices")
    for offset in range(0, n, 16):
        a = x[offset:offset + 16]
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError("invalid train DN")
    binding = {"protocol_sha256": digest, "manifest_sha256": sha(cache / "manifest.json"),
               "training_hashes": {name: sha(path) for name, path in zip(names, paths)},
               "script_hashes": script_hashes()}
    return x, y, idx, binding


def batch(x, y, idx, rows):
    return tuple(torch.from_numpy(np.array(a[rows], copy=True)) for a in (x, y, idx))


def probe(model, architecture, recipe, tensors):
    model.eval()
    with torch.inference_mode():
        x, y, idx = tensors
        logits = supervised_logits(model, architecture, x, idx)
        result = {"probe_bce": float(F.binary_cross_entropy_with_logits(logits, y)),
                  "probe_active_loss": float(active_loss(logits, y, recipe))}
    model.train()
    return result


def rng_state():
    state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4])}


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))


def checkpoint(path, model, optimizer, epoch, cfg, seed, binding, cycle_start):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "epoch": epoch, "configuration": cfg, "seed": seed, "rng": rng_state(),
               "binding": binding, "scheduler": {"cycle_start": cycle_start, "cycle_length": 64,
               "completed_cycle_epoch": epoch - cycle_start, "recipe": cfg["recipe"]}}
    tmp = Path(str(path) + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train(args, p, digest):
    cfg = configuration(p, args.config, args.seed)
    x, y, indices, binding = load_train(p, digest)
    out = ROOT / p["output_dir"] / "neural" / f"{args.config}-s{args.seed}"
    cycle_start, start, end = 0, 0, 64
    if args.extend_admission:
        admission = json.loads(Path(args.extend_admission).read_text())
        if admission.get("protocol_sha256") != digest or admission.get("allowed") is not True or args.config not in admission.get("configurations", []) or not admission.get("branches"):
            raise ValueError("invalid extension admission")
        cycle_start, start, end = 64, 64, 128
        binding["extension_admission_sha256"] = sha(args.extend_admission)
    elif not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    if not out.is_dir():
        raise ValueError("missing run directory")
    model = make_model(cfg["architecture"], args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["recipe"]["peak_lr"], weight_decay=p["neural"]["weight_decay"])
    if args.extend_admission or args.resume:
        source = out / ("checkpoint-64.pt" if args.extend_admission else f"checkpoint-{args.resume}.pt")
        saved = torch.load(source, weights_only=True)
        if saved["configuration"] != cfg or saved["seed"] != args.seed:
            raise ValueError("checkpoint config mismatch")
        for key in ("protocol_sha256", "manifest_sha256", "training_hashes", "script_hashes"):
            if saved["binding"][key] != binding[key]:
                raise ValueError("checkpoint binding mismatch: " + key)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        start = saved["epoch"]
        if not args.extend_admission:
            cycle_start = saved["scheduler"]["cycle_start"]
            end = cycle_start + 64
    probe_rows = np.random.default_rng(20261128).choice(len(x), 16, replace=False)
    probe_data = batch(x, y, indices, probe_rows)
    log = out / ("epochs-extension.jsonl" if cycle_start else "epochs.jsonl")
    if args.resume and log.exists():
        # Never silently overwrite events newer than the requested checkpoint.
        events = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
        if events and max(e["epoch"] for e in events) > start:
            raise ValueError("log newer than resume checkpoint; preserve run and recover explicitly")
    if args.extend_admission and log.exists():
        raise ValueError("extension already started")
    run_info = {"configuration": cfg, "seed": args.seed, "binding": binding,
                "probe_rows": probe_rows.tolist(), "train_patches": len(x),
                "train_only": True, "torch": str(torch.__version__), "status": "running",
                "cycle_start": cycle_start, "initial_probe": probe(model, cfg["architecture"], cfg["recipe"], probe_data)}
    info_path = out / ("run-extension.json" if cycle_start else "run.json")
    atomic_json(info_path, run_info)
    for epoch in range(start + 1, end + 1):
        begun = time.perf_counter()
        lr = learning_rate(cfg["recipe"], epoch - cycle_start, p["neural"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(args.seed + epoch)).numpy()
        total, count = 0., 0
        model.train()
        for offset in range(0, len(order), p["neural"]["batch_size"]):
            rows = order[offset:offset + p["neural"]["batch_size"]]
            xb, yb, ib = batch(x, y, indices, rows)
            optimizer.zero_grad(set_to_none=True)
            loss = checked_step(model, optimizer, supervised_logits(model, cfg["architecture"], xb, ib), yb, cfg["recipe"])
            total += loss * len(rows)
            count += len(rows)
        record = {"epoch": epoch, "lr": lr, "train_active_loss": total / count,
                  **probe(model, cfg["architecture"], cfg["recipe"], probe_data),
                  "epoch_seconds": time.perf_counter() - begun}
        if epoch in cfg["checkpoints"] or epoch == 128:
            checkpoint(out / f"checkpoint-{epoch}.pt", model, optimizer, epoch, cfg, args.seed, binding, cycle_start)
        with log.open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
    run_info.update(status="complete", final_epoch=end)
    atomic_json(info_path, run_info)


def spatial_probabilities(model, x):
    padded = np.pad(x, ((0, 0), (32, 32), (32, 32)), mode="reflect")
    # Halo 32 exceeds the largest dependency radius; origin remains pool-phase
    # aligned (32 and 64 are multiples of both pooling strides).
    return model(torch.from_numpy(padded[None]))[0, 0, 32:288, 32:288].sigmoid().numpy()


def predict(args, p, digest):
    cfg = configuration(p, args.config, args.seed)
    if args.epoch not in cfg["checkpoints"] + [128]:
        raise ValueError("unregistered checkpoint")
    out = ROOT / p["output_dir"] / "neural" / f"{args.config}-s{args.seed}"
    dest = out / f"sample_probs-{args.epoch}.npy"
    if dest.exists():
        raise ValueError("predictions already exist")
    ckpath = out / f"checkpoint-{args.epoch}.pt"
    saved = torch.load(ckpath, weights_only=True)
    if saved["configuration"] != cfg or saved["seed"] != args.seed or saved["binding"]["protocol_sha256"] != digest:
        raise ValueError("checkpoint identity mismatch")
    cache = ROOT / p["cache_dir"]
    meta = json.loads((cache / "manifest.json").read_text())
    if sha(cache / "manifest.json") != saved["binding"]["manifest_sha256"]:
        raise ValueError("prediction cache mismatch")
    indices = np.load(cache_file(cache, meta, "dev_indices.npy"), allow_pickle=False)
    rows = meta["dev_tiles"]
    if indices.shape != (p["data"]["development_tiles"], 2048) or len(rows) != len(indices) or indices.dtype != np.int64 or indices.min() < 0 or indices.max() >= 65536:
        raise ValueError("development index mismatch")
    model = make_model(cfg["architecture"], args.seed)
    model.load_state_dict(saved["model"])
    model.eval()
    result = np.empty(indices.shape, dtype=np.float32)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            path = cache_file(cache, meta, f"devtiles/{row['id']}.npz")
            with np.load(path, allow_pickle=False) as data:
                x = data["x"]  # Labels/area/valid are deliberately not accessed.
            if x.shape != (5, 256, 256) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("invalid development input")
            if cfg["architecture"] == "pixel_mlp_wide":
                points = torch.from_numpy(x.reshape(5, -1)[:, indices[i]].copy())[None, :, None, :]
                result[i] = model(points)[0, 0, 0].sigmoid().numpy()
            else:
                result[i] = spatial_probabilities(model, x).ravel()[indices[i]]
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError("invalid output probabilities")
    tmp = Path(str(dest) + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, result, allow_pickle=False)
    os.replace(tmp, dest)
    atomic_json(out / f"prediction-{args.epoch}.json", {"checkpoint_sha256": sha(ckpath),
                "probabilities_sha256": sha(dest), "protocol_sha256": digest,
                "script_hashes": script_hashes(), "tile_ids": [r["id"] for r in rows], "metrics_computed": False})
    print(str(dest), flush=True)


def selftest(p):
    torch.manual_seed(1907)
    logits = torch.randn(2, 256, requires_grad=True)
    targets = torch.randint(0, 2, (2, 256)).float()
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    torch.testing.assert_close(active_loss(logits, targets, {"loss": "focal", "gamma": 0}), bce)
    torch.testing.assert_close(active_loss(logits, targets, {"loss": "weighted_bce", "negative_weight": 1}), bce)
    x = torch.rand(2, 5, 128, 128)
    idx = torch.stack([torch.randperm(4096)[:256] for _ in range(2)])
    dense = make_model("pixel_mlp_wide", 1907)
    sparse = copy.deepcopy(dense)
    a = dense(x)[:, 0, 32:96, 32:96].flatten(1).gather(1, idx)
    b = supervised_logits(sparse, "pixel_mlp_wide", x, idx)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    F.binary_cross_entropy_with_logits(a, targets).backward()
    F.binary_cross_entropy_with_logits(b, targets).backward()
    for left, right in zip(dense.parameters(), sparse.parameters()):
        torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=0)
    # Wrong spatial gather is a real executed counterexample, not a shape check.
    coordinate = torch.arange(128 * 128).reshape(1, 1, 128, 128).expand(2, 5, -1, -1)
    correct = coordinate[:, :, 32:96, 32:96].flatten(2).gather(2, idx[:, None].expand(-1, 5, -1))
    wrong = coordinate[:, :, 31:95, 32:96].flatten(2).gather(2, idx[:, None].expand(-1, 5, -1))
    assert not torch.equal(correct, wrong)
    spatial_errors = {}
    image = np.random.default_rng(1909).random((5, 256, 256), dtype=np.float32)
    padded = np.pad(image, ((0, 0), (32, 32), (32, 32)), mode="reflect")
    for arch in ("local_cnn", "unet_early"):
        model = make_model(arch, 1909).eval()
        tiled = np.empty((256, 256), dtype=np.float32)
        with torch.inference_mode():
            whole = spatial_probabilities(model, image)
            for r in range(0, 256, 64):
                for c in range(0, 256, 64):
                    patch = torch.from_numpy(padded[None, :, r:r+128, c:c+128].copy())
                    tiled[r:r+64, c:c+64] = model(patch)[0, 0, 32:96, 32:96].sigmoid().numpy()
        np.testing.assert_allclose(whole, tiled, atol=1e-6, rtol=0)
        spatial_errors[arch] = float(np.max(np.abs(whole - tiled)))
    records = []
    recipe = {"loss": "bce", "peak_lr": .003}
    for arch in ARCHITECTURES:
        torch.manual_seed(1908)
        # Balanced, separable channel task on spatially constant patches. The
        # exact 128/64-core/gather path is exercised, with two training examples.
        sx = torch.rand(2, 5, 1, 1).expand(-1, -1, 128, 128).clone()
        sx[0, 0] = .1
        sx[1, 0] = .9
        sy = torch.tensor([0., 1.])[:, None].expand(-1, 256).clone()
        si = torch.stack([torch.randperm(4096)[:256] for _ in range(2)])
        model = make_model(arch, 1908)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
        before = probe(model, arch, recipe, (sx, sy, si))["probe_bce"]
        first = next(model.parameters()).detach().clone()
        started = time.perf_counter()
        for step in range(400):
            opt.zero_grad(set_to_none=True)
            checked_step(model, opt, supervised_logits(model, arch, sx, si), sy, recipe)
            with torch.no_grad():
                sl = supervised_logits(model, arch, sx, si)
                final = float(F.binary_cross_entropy_with_logits(sl, sy))
                accuracy = float(((sl >= 0) == sy.bool()).float().mean())
            if final <= before * .2 and accuracy >= .95:
                break
        assert not torch.equal(first, next(model.parameters()).detach())
        assert final <= before * .2 and accuracy >= .95, (arch, before, final, accuracy)
        # Serialization and exact optimizer continuation on the same task.
        import io
        stream = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": rng_state()}, stream)
        stream.seek(0)
        saved = torch.load(stream, weights_only=True)
        clone = make_model(arch, 1909)
        clone.load_state_dict(saved["model"])
        cop = torch.optim.AdamW(clone.parameters(), lr=.003, weight_decay=.0001)
        cop.load_state_dict(saved["optimizer"])
        for m, o in ((model, opt), (clone, cop)):
            restore_rng(saved["rng"])
            o.zero_grad(set_to_none=True)
            checked_step(m, o, supervised_logits(m, arch, sx, si), sy, recipe)
        for a, b in zip(model.parameters(), clone.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        record = {"architecture": arch, "initial_bce": before, "final_bce": final,
                  "accuracy": accuracy, "steps": step + 1, "seconds": time.perf_counter() - started,
                  "resume_exact": True}
        records.append(record)
        print(json.dumps(record), flush=True)
    return {"status": "passed", "learning": records, "loss_equivalence": True,
            "sparse_gradients": True, "spatial_whole_vs_tiled_max_error": spatial_errors,
            "index_counterexample_detected": True, "script_hashes": script_hashes()}


def tiny_fit(p, digest):
    x, y, idx, binding = load_train(p, digest)
    rows = np.random.default_rng(20261128).choice(len(x), 16, replace=False)
    data = batch(x, y, idx, rows)
    records = []
    for arch in ARCHITECTURES:
        recipe = {"loss": "bce"}
        model = make_model(arch, 20261129)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
        initial = probe(model, arch, recipe, data)["probe_bce"]
        started = time.perf_counter()
        for step in range(400):
            optimizer.zero_grad(set_to_none=True)
            checked_step(model, optimizer, supervised_logits(model, arch, data[0], data[2]), data[1], recipe)
        final = probe(model, arch, recipe, data)["probe_bce"]
        with torch.inference_mode():
            prediction = supervised_logits(model, arch, data[0], data[2]) >= 0
            recall = {str(k): float((prediction[data[1] == k] == bool(k)).float().mean()) if (data[1] == k).any() else None for k in (0, 1)}
        record = {"architecture": arch, "initial_bce": initial, "final_bce": final,
                  "steps": 400, "class_recall": recall, "seconds": time.perf_counter() - started}
        if not np.isfinite(final) or final >= initial:
            raise ValueError("tiny train task failed to improve: " + str(record))
        records.append(record)
        print(json.dumps(record), flush=True)
    return {"status": "passed", "diagnostic_only": True, "binding": binding, "rows": rows.tolist(), "learning": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "predict", "selftest", "tiny-fit"))
    parser.add_argument("--protocol", default=str(ROOT / "search_protocol.json"))
    parser.add_argument("--config")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--resume", type=int, choices=(8, 32, 64))
    parser.add_argument("--extend-admission")
    parser.add_argument("--worker-slot", type=int, choices=(0, 1), default=0,
                        help="Coordinator-owned worker slot; total process cap is enforced by lead")
    args = parser.parse_args()
    setup()
    p, digest = protocol(args.protocol)
    base = ROOT / p["output_dir"] / "neural"
    base.mkdir(parents=True, exist_ok=True)
    # Lead owns the global <=2 training-process budget; each slot is exclusive.
    # Locks are released by the OS after failures. Default remains one worker.
    with (base / f".worker-{args.worker_slot}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "train":
            train(args, p, digest)
        elif args.command == "predict":
            predict(args, p, digest)
        elif args.command == "selftest":
            atomic_json(base / "selftest.json", selftest(p))
        else:
            atomic_json(base / "tiny-fit.json", tiny_fit(p, digest))


if __name__ == "__main__":
    main()

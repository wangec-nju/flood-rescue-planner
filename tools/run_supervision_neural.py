"""Train-only neural supervision follow-up; parent implementations stay immutable.

train requires an explicit hash-bound branch admission; verify-input does not fit.
predict reads parent development x/indices only and never scores labels.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from prepare_supervision_cache import (CORE_GRID, core_schedule, sparse_core_indices,
                                       core_arrays, FOLLOWUP_SHA256)
from search_neural_models import make_model, active_loss, learning_rate
from run_search_neural import (sha, atomic_json, batch as parent_batch, probe,
                               rng_state, restore_rng, spatial_probabilities)

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("dense_fixed", "sparse_cycle", "dense_cycle")


def require(value, message):
    if not value:
        raise ValueError(message)


def helpers():
    return {name: sha(ROOT / "tools" / name) for name in (
        "run_supervision_neural.py", "prepare_supervision_cache.py", "search_protocol_checker.py",
        "search_neural_models.py", "run_search_neural.py", "structure_models.py")}


def read_metadata():
    pp, fp = ROOT / "search_protocol.json", ROOT / "search_supervision_followup.json"
    p, f = json.loads(pp.read_text()), json.loads(fp.read_text())
    ph, fh = sha(pp), sha(fp)
    require(fh == FOLLOWUP_SHA256 and f["parent_protocol_sha256"] == ph, "protocol binding mismatch")
    parent, cache = ROOT / p["cache_dir"], ROOT / f["cache_dir"]
    pm, fm = parent / "manifest.json", cache / "manifest.json"
    old, new = json.loads(pm.read_text()), json.loads(fm.read_text())
    binding = {"parent_protocol_sha256": ph, "followup_protocol_sha256": fh,
               "parent_manifest_sha256": sha(pm), "followup_manifest_sha256": sha(fm), "script_hashes": helpers()}
    require(old["protocol_sha256"] == ph and new["parent_protocol_sha256"] == ph and new["followup_sha256"] == fh
            and new["parent_manifest_sha256"] == binding["parent_manifest_sha256"], "manifest binding mismatch")
    require(new["training_ids"] == old["train_ids"] and len(new["training_ids"]) == 571
            and len(set(new["training_ids"])) == 571, "training population mismatch")
    require([r["id"] for r in new["tiles"]] == old["train_ids"] and all(r["original_split"] == "train" for r in new["tiles"]), "forbidden tile source/order")
    require(new["cores"]["grid"] == [list(c) for c in CORE_GRID], "core geometry changed")
    require(new["cores"]["schedule_key"] == "{seed}:supervision-core-order:{tile_id}"
            and new["cores"]["sparse_key"] == "{seed}:supervision-core-points:{tile_id}:{epoch}:{core_id}", "sampling seed namespace mismatch")
    require(new["helpers"]["prepare_supervision_cache.py"] == sha(ROOT / "tools/prepare_supervision_cache.py"), "preparation helper changed")
    return p, f, old, new, binding


def checked_array(cache, manifest, name):
    path = cache / name
    require(sha(path) == manifest["files"][name], "cache file changed: " + name)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def load_training(p, f, old, new):
    """Allowlist is exactly four follow-up train arrays and three parent arrays."""
    cache, parent = ROOT / f["cache_dir"], ROOT / p["cache_dir"]
    x, y, valid, mask = [checked_array(cache, new, name) for name in (
        "full_train_x.npy", "full_train_y.npy", "full_train_valid.npy", "full_train_input_mask.npy")]
    require(x.shape == (571, 5, 256, 256) and x.dtype == np.float32, "full train input shape/type")
    require(y.shape == valid.shape == mask.shape == (571, 256, 256)
            and y.dtype == np.uint8 and valid.dtype == mask.dtype == np.bool_, "full train mask/target shape/type")
    ox, oy, oi = [checked_array(parent, old, name) for name in ("train_x.npy", "train_targets.npy", "train_indices.npy")]
    require(ox.shape == (1142, 5, 128, 128) and ox.dtype == np.float32 and oy.shape == oi.shape == (1142, 256)
            and oy.dtype == np.float32 and oi.dtype == np.int64, "parent probe arrays shape/type")
    id_to_index = {r["id"]: i for i, r in enumerate(new["tiles"])}
    require(len(old["train_patches"]) == 1142, "parent patch slots changed")
    fixed = []
    for j, patch in enumerate(old["train_patches"]):
        tile = id_to_index[patch["id"]]
        core = CORE_GRID.index((patch["core_row"], patch["core_col"]))
        fixed.append((tile, core))
        require(np.array_equal(oi[j], patch["indices"]), "parent supervision index changed")
        require(len(np.unique(oi[j])) == 256 and np.all((oi[j] >= 0) & (oi[j] < 4096)), "invalid parent indices")
        xx, yy, vv = core_arrays(x[tile], y[tile], valid[tile], core)
        require(np.array_equal(xx, ox[j]), "follow-up input differs from parent patch")
        require(vv.ravel()[oi[j]].all() and np.array_equal(yy.ravel()[oi[j]], oy[j]), "parent point labels/domain mismatch")
    for i, tile in enumerate(new["tiles"]):
        require(tile["full_tile_index"] == i and tile["region"] in ("east", "west"), "tile indexing/region mismatch")
        require(np.isfinite(x[i]).all() and x[i].min() >= 0 and x[i].max() <= 1, "invalid training input values")
        require((~valid[i] | mask[i]).all() and np.isin(y[i][valid[i]], [0, 1]).all(), "invalid supervision domain")
        counts = [int(valid[i, r:r+64, c:c+64].sum()) for r, c in CORE_GRID]
        require(counts == tile["core_valid_counts"], "core valid counts mismatch")
        require(sum(t == i for t, _ in fixed) == 2, "fixed core population mismatch")
    return {"x": x, "y": y, "valid": valid, "input_mask": mask, "fixed": fixed,
            "parent": (ox, oy, oi), "tile_ids": old["train_ids"]}


def validate_admission(admission, p, binding, config_id, arm, seed, root=ROOT):
    require(admission.get("status") == "admitted" and admission.get("outer_scores_read") is False, "follow-up not admitted")
    for key in ("parent_protocol_sha256", "followup_protocol_sha256", "parent_manifest_sha256", "followup_manifest_sha256"):
        require(admission.get(key) == binding[key], "admission binding mismatch: " + key)
    require(isinstance(admission.get("selection_sha256"), str) and len(admission["selection_sha256"]) == 64, "admission selection provenance missing")
    require(isinstance(admission.get("selection_path"), str) and admission["selection_path"], "admission selection path missing")
    source = (root / admission["selection_path"]).resolve()
    require(source.is_relative_to(root.resolve()) and source.is_file(), "selection source outside workspace or missing")
    require(sha(source) == admission["selection_sha256"], "selection source hash mismatch")
    selection = json.loads(source.read_text())
    require(selection.get("status") == "complete" and selection.get("scope") == "inner-selection-only"
            and selection.get("outer_metrics_emitted") is False, "selection source is incomplete or discloses outer metrics")
    require(selection.get("protocol_sha256") == binding["parent_protocol_sha256"]
            and selection.get("manifest_sha256") == binding["parent_manifest_sha256"], "selection source parent binding mismatch")
    source_branches = selection.get("branches", {})
    require(isinstance(source_branches, dict) and source_branches and set(source_branches) <= {"0", "1", "2", "final"}, "invalid selection source branches")
    configs = admission.get("configurations", [])
    require(len({c["parent_config_id"] for c in configs}) == len(configs), "duplicate physical admission")
    match = [c for c in configs if c["parent_config_id"] == config_id]
    require(len(match) == 1, "configuration not admitted")
    entry = match[0]
    cfg = next((c for c in p["neural"]["configurations"] if c["id"] == config_id), None)
    require(cfg is not None and set(entry["arms"]) == set(ARMS) and len(entry["arms"]) == 3 and arm in ARMS, "unknown/incomplete supervision arms")
    require(cfg.get("architecture") in ("pixel_mlp_wide", "local_cnn", "unet_early")
            and config_id.startswith("nn-" + cfg["architecture"] + "-")
            and entry.get("architecture", cfg["architecture"]) == cfg["architecture"], "neural configuration architecture mismatch")
    require(entry["seeds"] == cfg["seeds"] and len(entry["seeds"]) == 3 and seed in entry["seeds"], "all three parent seeds are required")
    branches = entry.get("originating_branches", [])
    require(branches and len(branches) == len(set(branches)) and set(branches) <= set(source_branches), "missing/invalid branch admission")
    for branch in branches:
        record = source_branches[branch]
        require(str(record.get("branch")) == branch, "selection branch identity mismatch")
        require(any(row.get("model_id", "").split("@")[0] == config_id for row in record.get("ranking", [])), "neural configuration absent from originating branch ranking")
    return cfg, branches


def epoch_slots(tile_ids, fixed, arm, seed, epoch):
    require(arm in ARMS and epoch >= 1, "invalid arm/epoch")
    if arm == "dense_fixed":
        return list(fixed)
    return [(i, int(core)) for i, tile in enumerate(tile_ids) for core in core_schedule(tile, seed, epoch)]


def make_batch(data, slots, arm, seed, epoch):
    images, labels, supervision = [], [], []
    for tile, core in slots:
        x, y, mask = core_arrays(data["x"][tile], data["y"][tile], data["valid"][tile], core)
        if arm == "sparse_cycle":
            indices = sparse_core_indices(mask, data["tile_ids"][tile], seed, epoch, core)
            selected = np.zeros((64, 64), dtype=bool)
            selected.ravel()[indices] = True
        else:
            selected = mask
        images.append(x)
        labels.append(y)
        supervision.append(selected)
    return (torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(labels)),
            torch.from_numpy(np.stack(supervision)))


def selected_logits(model, architecture, x, selected):
    if architecture == "pixel_mlp_wide":
        points = x[:, :, 32:96, 32:96].permute(0, 2, 3, 1)[selected]
        return model(points.T[None, :, None, :])[0, 0, 0]
    return model(x)[:, 0, 32:96, 32:96][selected]


def step_batch(model, optimizer, architecture, recipe, tensors):
    x, targets, selected = tensors
    count = int(selected.sum())
    if not count:
        # Even AdamW weight decay must not run on an empty supervision batch.
        optimizer.zero_grad(set_to_none=True)
        return {"stepped": False, "points": 0, "active_loss": None, "bce": None}
    optimizer.zero_grad(set_to_none=True)
    logits = selected_logits(model, architecture, x, selected)
    y = targets[selected].float()  # Invalid sentinel labels never enter the loss.
    require(torch.isfinite(y).all().item() and torch.all((y == 0) | (y == 1)).item(), "selected labels outside binary domain")
    loss = active_loss(logits, y, recipe)
    require(torch.isfinite(loss).item(), "nonfinite loss")
    loss.backward()
    require(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()), "nonfinite gradients")
    optimizer.step()
    return {"stepped": True, "points": count, "active_loss": float(loss.detach()),
            "bce": float(F.binary_cross_entropy_with_logits(logits.detach(), y))}


def checkpoint(path, model, optimizer, epoch, cfg, arm, seed, binding, branches):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
               "configuration": cfg, "arm": arm, "seed": seed, "binding": binding,
               "originating_branches": branches, "rng": rng_state(),
               "scheduler": {"cycle_length": 64, "cycle_start": 0, "completed_cycle_epoch": epoch, "recipe": cfg["recipe"]}}
    tmp = Path(str(path) + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_directory(f, config, arm, seed):
    require(arm in ARMS and isinstance(seed, int), "invalid run identity")
    return ROOT / f["output_dir"] / "neural" / f"{config}-{arm}-s{seed}"


def train(args, p, f, old, new, binding):
    require(args.admission is not None, "--admission required before fitting")
    admission = json.loads(args.admission.read_text())
    cfg, branches = validate_admission(admission, p, binding, args.config, args.arm, args.seed)
    binding = {**binding, "admission_sha256": sha(args.admission),
               "selection_sha256": admission["selection_sha256"],
               "selection_path": str((ROOT / admission["selection_path"]).resolve().relative_to(ROOT))}
    data = load_training(p, f, old, new)
    require(p["neural"]["epochs"] == 64 and p["neural"]["batch_size"] == 16, "parent training budget changed")
    out = run_directory(f, args.config, args.arm, args.seed)
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    else:
        require(out.is_dir(), "resume directory missing")
    model = make_model(cfg["architecture"], args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["recipe"]["peak_lr"], weight_decay=p["neural"]["weight_decay"])
    start = 0
    if args.resume:
        saved = torch.load(out / f"checkpoint-{args.resume}.pt", weights_only=True)
        require(saved["binding"] == binding and saved["configuration"] == cfg and saved["arm"] == args.arm and saved["seed"] == args.seed and saved["epoch"] == args.resume, "resume identity/binding mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        start = saved["epoch"]
        if (out / "epochs.jsonl").exists():
            events = [json.loads(line) for line in (out / "epochs.jsonl").read_text().splitlines() if line.strip()]
            require(not events or max(r["epoch"] for r in events) <= start, "log newer than checkpoint; refuse rewrite")
    probe_rows = np.random.default_rng(20261128).choice(1142, 16, replace=False)
    probe_data = parent_batch(*data["parent"], probe_rows)
    info = {"status": "running", "configuration": cfg, "arm": args.arm, "seed": args.seed,
            "binding": binding, "originating_branches": branches, "from_scratch": True,
            "probe_rows": probe_rows.tolist(), "probe_domain": "parent fixed 16x256 supervision",
            "initial_probe": probe(model, cfg["architecture"], cfg["recipe"], probe_data),
            "torch": str(torch.__version__), "training_only": True, "patch_slots_per_epoch": 1142,
            "empty_rule": f["empty_core_rule"], "sampling": new["cores"]}
    atomic_json(out / "run.json", info)
    for epoch in range(start + 1, 65):
        begun = time.perf_counter()
        slots = epoch_slots(data["tile_ids"], data["fixed"], args.arm, args.seed, epoch)
        require(len(slots) == 1142, "epoch slot count changed")
        order = torch.randperm(1142, generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        lr = learning_rate(cfg["recipe"], epoch, p["neural"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        total, bce_total, points, skipped, steps, empty_cores = 0., 0., 0, 0, 0, 0
        model.train()
        for offset in range(0, 1142, 16):
            tensors = make_batch(data, [slots[i] for i in order[offset:offset+16]], args.arm, args.seed, epoch)
            empty_cores += int((tensors[2].flatten(1).sum(1) == 0).sum())
            event = step_batch(model, optimizer, cfg["architecture"], cfg["recipe"], tensors)
            if not event["stepped"]:
                skipped += 1
                continue
            steps += 1
            points += event["points"]
            total += event["active_loss"] * event["points"]
            bce_total += event["bce"] * event["points"]
        record = {"epoch": epoch, "lr": lr, "train_active_loss": total / points if points else None,
                  "train_bce": bce_total / points if points else None, "supervised_points": points,
                  "optimizer_steps": steps, "skipped_empty_batches": skipped, "empty_core_slots": empty_cores,
                  "patch_slots": len(slots), "loss_aggregation": "point-weighted mean of per-batch normalized active loss",
                  **probe(model, cfg["architecture"], cfg["recipe"], probe_data),
                  "epoch_seconds": time.perf_counter() - begun}
        if epoch in cfg["checkpoints"]:
            checkpoint(out / f"checkpoint-{epoch}.pt", model, optimizer, epoch, cfg, args.arm, args.seed, binding, branches)
        with (out / "epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
    info.update(status="complete", final_epoch=64)
    atomic_json(out / "run.json", info)


def predict(args, p, f, old, new, binding):
    require(args.epoch in (8, 32, 64), "unsupported follow-up checkpoint")
    out = run_directory(f, args.config, args.arm, args.seed)
    cp = out / f"checkpoint-{args.epoch}.pt"
    saved = torch.load(cp, weights_only=True)
    for key, value in binding.items():
        require(saved["binding"][key] == value, "prediction checkpoint binding mismatch: " + key)
    cfg = next((c for c in p["neural"]["configurations"] if c["id"] == args.config), None)
    require(cfg is not None and saved["configuration"] == cfg and saved["arm"] == args.arm
            and saved["seed"] == args.seed and saved["epoch"] == args.epoch, "checkpoint identity mismatch")
    dest = out / f"sample_probs-{args.epoch}.npy"
    require(not dest.exists(), "refuse to overwrite predictions")
    cache = ROOT / p["cache_dir"]
    indices = checked_array(cache, old, "dev_indices.npy")
    require(indices.shape == (146, 2048) and indices.dtype == np.int64
            and np.all((indices >= 0) & (indices < 65536)), "development index shape/type/range")
    require(len(old["dev_tiles"]) == 146 and len({r["id"] for r in old["dev_tiles"]}) == 146, "development population mismatch")
    model = make_model(cfg["architecture"], args.seed)
    model.load_state_dict(saved["model"])
    model.eval()
    predictions = np.empty((146, 2048), dtype=np.float32)
    with torch.inference_mode():
        for i, row in enumerate(old["dev_tiles"]):
            path = cache / f"devtiles/{row['id']}.npz"
            require(sha(path) == old["files"][f"devtiles/{row['id']}.npz"], "development archive changed")
            with np.load(path, allow_pickle=False) as archive:
                x = archive["x"]
            require(x.shape == (5, 256, 256) and x.dtype == np.float32 and np.isfinite(x).all(), "invalid development input")
            if cfg["architecture"] == "pixel_mlp_wide":
                points = torch.from_numpy(x.reshape(5, -1)[:, indices[i]].copy())[None, :, None, :]
                predictions[i] = model(points)[0, 0, 0].sigmoid().numpy()
            else:
                predictions[i] = spatial_probabilities(model, x).ravel()[indices[i]]
    require(np.isfinite(predictions).all() and np.all((predictions >= 0) & (predictions <= 1)), "invalid predictions")
    temp = Path(str(dest) + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, predictions, allow_pickle=False)
    os.replace(temp, dest)
    atomic_json(out / f"prediction-{args.epoch}.json", {"status": "complete", "checkpoint_sha256": sha(cp),
        "probabilities_sha256": sha(dest), "binding": binding, "originating_branches": saved["originating_branches"],
        "tile_ids": [r["id"] for r in old["dev_tiles"]], "labels_read": False, "metrics_computed": False})
    print(str(dest), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "predict", "verify-input"))
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--resume", type=int, choices=(8, 32, 64))
    parser.add_argument("--worker-slot", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p, f, old, new, binding = read_metadata()
    if args.command == "verify-input":
        # Read-only digest/coordinate verification performs no neural compute and
        # does not occupy a training slot while the parent bank is still running.
        load_training(p, f, old, new)
        result = {"status": "passed", "binding": binding, "training_tiles": 571,
                  "parent_patches_exact": 1142, "parent_points_exact": 292352,
                  "development_arrays_opened": False, "training_performed": False}
        target = ROOT / f["output_dir"] / "neural-input-verification.json"
        atomic_json(target, result)
        print(json.dumps(result, indent=2))
        return
    # Reuse the parent's slot locks so a follow-up cannot silently occupy a third
    # neural worker. Coordinator still owns the total tree+neural process budget.
    locks = ROOT / p["output_dir"] / "neural"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f".worker-{args.worker_slot}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "train":
            train(args, p, f, old, new, binding)
        elif args.command == "predict":
            predict(args, p, f, old, new, binding)


if __name__ == "__main__":
    main()

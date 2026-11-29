"""Full-input-domain probabilities for branch-admitted finalists only.

No labels, label-valid mask, geodesic area, metrics or threshold fitting are read.
Usage: --bank sealed.json --selection inner-selection.json [--plan-only]
Synthetic gates: --self-test. Real inference must be scheduled by the coordinator.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "tree-l15-raw-pooled-n1@100"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def contained(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), "path escapes root")
    return path


def expected_base(p):
    return {f"{c['id']}@{epoch}" for family in ("tree", "neural")
            for c in p[family]["configurations"] for epoch in c["checkpoints"]}


def plan(bank, selection, p, bank_hash, protocol_hash, manifest_hash):
    """Validate populations and independent branch admission without opening data."""
    require(bank.get("status") == "sealed" and bank.get("scope") == "complete_base_bank", "complete sealed bank required")
    require(bank.get("protocol_sha256") == protocol_hash and bank.get("manifest_sha256") == manifest_hash, "bank binding mismatch")
    names = bank.get("expected_candidate_ids", [])
    require(len(names) == len(set(names)) and set(names) == set(bank.get("scores", {})), "bank population mismatch")
    base = expected_base(p)
    require(base <= set(names) and BASELINE in names, "incomplete base population")
    require(selection.get("status") == "complete" and selection.get("scope") == "inner-selection-only", "incomplete selection")
    require(selection.get("bank_scope") == "complete_base_bank", "partial selection bank")
    require(selection.get("sealed_bank_sha256") == bank_hash and selection.get("sealed_bank") == bank, "selection belongs to another bank")
    require(selection.get("protocol_sha256") == protocol_hash and selection.get("manifest_sha256") == manifest_hash, "selection binding mismatch")
    branches = selection.get("branches", {})
    require(set(branches) in ({"0", "1", "2"}, {"0", "1", "2", "final"}), "missing or unknown selection branch")
    result = {}
    for branch, decision in branches.items():
        require(str(decision.get("branch")) == branch, "branch identity mismatch")
        finalists = decision.get("admission_proposals", {}).get("full_pixel_finalists")
        require(isinstance(finalists, list) and finalists and len(finalists) == len(set(finalists)), "missing or duplicate full-pixel finalists")
        require(BASELINE + "/global" in finalists, "baseline must be retained in every branch")
        ranked = {r["candidate_id"]: r for r in decision.get("ranking", [])}
        require(len(ranked) == len(decision.get("ranking", [])), "duplicate ranked candidate")
        for candidate in finalists:
            require(isinstance(candidate, str) and candidate.count("/") == 1, "invalid candidate id")
            model_id, policy = candidate.split("/")
            require(policy in p["thresholds"]["policies"], "unknown threshold policy")
            require(re.fullmatch(r"[A-Za-z0-9_.@-]+", model_id) is not None and model_id not in (".", ".."), "unsafe model id")
            require(model_id in bank["scores"] and candidate in ranked, "finalist absent from bank/ranking")
            require(ranked[candidate].get("model_id") == model_id and ranked[candidate].get("policy") == policy and ranked[candidate].get("feasible") is True, "invalid finalist ranking identity")
            require(model_id in base or model_id in bank.get("admissions", {}).get(branch, []), "cross-branch extension admission denied")
            info = bank["scores"][model_id]
            require(info.get("family") in ("tree", "tree_extension", "tree_extensions", "neural_ensemble", "cross_model_ensemble"), "unsupported model family")
            if info["family"] != "cross_model_ensemble":
                require(re.fullmatch(r"[A-Za-z0-9_.-]+@[0-9]+", model_id) is not None, "native model id requires checkpoint")
                config_id, epoch = model_id.rsplit("@", 1)
                require(info.get("config_id") == config_id and info.get("checkpoint") == int(epoch), "bank model identity mismatch")
            entry = result.setdefault(model_id, {"model_id": model_id, "info": info, "branch_admissions": {}})
            entry["branch_admissions"].setdefault(branch, []).append(candidate)
    require(BASELINE in result, "baseline absent from prediction union")
    # Expand computational dependencies without promoting them to finalists.
    def visit(model_id, branch, stack):
        require(model_id not in stack, "ensemble dependency cycle")
        require(model_id in bank["scores"], "missing ensemble member")
        require(model_id in base or model_id in bank.get("admissions", {}).get(branch, []), "ensemble member not admitted to branch")
        info = bank["scores"][model_id]
        entry = result.setdefault(model_id, {"model_id": model_id, "info": info, "branch_admissions": {}})
        entry.setdefault("dependency_branches", [])
        if branch not in entry["dependency_branches"]:
            entry["dependency_branches"].append(branch)
        if info["family"] != "cross_model_ensemble":
            require(info["family"] in ("tree", "tree_extension", "tree_extensions", "neural_ensemble"), "unsupported dependency family")
            require(re.fullmatch(r"[A-Za-z0-9_.-]+@[0-9]+", model_id) is not None, "invalid dependency id")
            config, epoch = model_id.rsplit("@", 1)
            require(info.get("config_id") == config and info.get("checkpoint") == int(epoch), "dependency identity mismatch")
            return
        members = info.get("components", [])
        require(len(members) == 3 and len({c["model_id"] for c in members}) == 3, "ensemble requires three distinct members")
        weights = [c["weight"] for c in members]
        require(all(isinstance(w, (int, float)) and not isinstance(w, bool) and np.isfinite(w) and w > 0 for w in weights)
                and abs(sum(weights) - 1.) <= 1e-12, "invalid ensemble weights")
        for component in members:
            child = component["model_id"]
            require(child not in stack + [model_id], "ensemble dependency cycle")
            require(child in base, "ensemble members must be sealed base candidates")
            visit(child, branch, stack + [model_id])
    for model_id, entry in list(result.items()):
        for branch in entry["branch_admissions"]:
            visit(model_id, branch, [])
    for entry in result.values():
        entry["dependency_only"] = not bool(entry["branch_admissions"])
    return result


def topological_models(union):
    ordered, active, done = [], set(), set()
    def visit(name):
        require(name not in active, "ensemble dependency cycle")
        if name in done:
            return
        require(name in union, "missing computational dependency")
        active.add(name)
        if union[name]["info"]["family"] == "cross_model_ensemble":
            for component in union[name]["info"]["components"]:
                visit(component["model_id"])
        active.remove(name)
        done.add(name)
        ordered.append(name)
    for name in sorted(union):
        visit(name)
    return ordered


def verify_seal_files(bank):
    # Byte hashes only; do not load sample probabilities or labels.
    for name, digest in bank.get("sources", {}).items():
        require(sha(contained(ROOT, name)) == digest, "sealed source changed: " + name)
    for model_id, info in bank["scores"].items():
        require(sha(contained(ROOT, info["path"])) == info["sha256"], "sealed scores changed: " + model_id)


def bound_metadata(path, bank, dependencies):
    relative = str(path.relative_to(ROOT))
    require(relative in bank.get("sources", {}), "model metadata not bound by sealed bank: " + relative)
    digest = sha(path)
    require(digest == bank["sources"][relative], "sealed metadata changed")
    dependencies[relative] = digest
    return json.loads(path.read_text())


def resources(entry, bank, p, protocol_hash, manifest_hash):
    """Resolve model files and verify receipts before importing prediction engines."""
    info = entry["info"]
    if info["family"] == "cross_model_ensemble":
        return {"kind": "ensemble", "components": info["components"], "dependencies": {}}
    config_id, epoch = info["config_id"], info["checkpoint"]
    base = ROOT / p["output_dir"]
    dependencies = {}
    if info["family"] in ("tree", "tree_extension", "tree_extensions"):
        base_cfg = {c["id"]: c for c in p["tree"]["configurations"]}
        folder = base / ("tree" if config_id in base_cfg else "tree-extensions") / config_id
        training = bound_metadata(folder / "training.json", bank, dependencies)
        require(training["status"] == "trained" and training["protocol_sha256"] == protocol_hash and training["manifest_sha256"] == manifest_hash, "tree training binding mismatch")
        cfg = training["config"]
        require(cfg["id"] == config_id and epoch in cfg["checkpoints"], "tree checkpoint/config mismatch")
        if config_id in base_cfg:
            require(cfg == base_cfg[config_id], "base tree configuration changed")
        else:
            require(cfg["leaves"] == p["extensions"]["tree"]["leaves"] and epoch in p["extensions"]["tree"]["checkpoints"], "undeclared tree extension")
            require(set(entry["branch_admissions"]) <= set(cfg["originating_branches"]), "tree training branch mismatch")
        require(cfg["domain"] in ("pooled", "experts"), "unknown tree domain")
        domains = {"pooled"} if cfg["domain"] == "pooled" else {"east", "west"}
        require(set(training["models"]) == domains, "missing/extra expert")
        files = {}
        for domain, record in training["models"].items():
            path = contained(folder, record["file"])
            require(sha(path) == record["sha256"], "tree model changed")
            dependencies[str(path.relative_to(ROOT))] = record["sha256"]
            files[domain] = path
        return {"kind": "tree", "config": cfg, "epoch": epoch, "files": files, "dependencies": dependencies}
    require(info["family"] == "neural_ensemble", "unsupported model family")
    cfg = next((c for c in p["neural"]["configurations"] if c["id"] == config_id), None)
    require(cfg is not None and epoch in cfg["checkpoints"] + [128], "unknown neural config/checkpoint")
    require(len(cfg["seeds"]) == 3 and len(set(cfg["seeds"])) == 3, "neural ensemble requires all three seeds")
    components = info.get("components", [])
    require(len(components) == 3 and {c["seed"] for c in components} == set(cfg["seeds"]), "missing/duplicate neural seed")
    files = []
    for seed in cfg["seeds"]:
        folder = base / "neural" / f"{config_id}-s{seed}"
        prediction = bound_metadata(folder / f"prediction-{epoch}.json", bank, dependencies)
        require(prediction["protocol_sha256"] == protocol_hash, "neural prediction protocol mismatch")
        component = next(c for c in components if c["seed"] == seed)
        sample = folder / f"sample_probs-{epoch}.npy"
        require(contained(ROOT, component["path"]) == sample.resolve() and component["sha256"] == prediction["probabilities_sha256"] == sha(sample), "neural component changed")
        path = folder / f"checkpoint-{epoch}.pt"
        require(sha(path) == prediction["checkpoint_sha256"], "neural checkpoint changed")
        dependencies[str(path.relative_to(ROOT))] = prediction["checkpoint_sha256"]
        files.append((seed, path))
    return {"kind": "neural", "config": cfg, "epoch": epoch, "files": files, "dependencies": dependencies}


def features(x, mask, windows):
    from benchmark_core import local_stats
    channels = list(x)
    for window in windows:
        for channel in x:
            mean, variance, _ = local_stats(channel, mask, window)
            channels.extend((mean, np.sqrt(np.maximum(variance, 0))))
    return np.stack(channels, axis=-1).astype(np.float32)


def load_engines(spec, protocol_hash, manifest_hash):
    if spec["kind"] == "tree":
        import lightgbm as lgb
        return {name: lgb.Booster(model_file=str(path)) for name, path in spec["files"].items()}
    import torch
    from structure_models import make_model
    models = []
    for seed, path in spec["files"]:
        saved = torch.load(path, weights_only=True)
        require(saved["configuration"] == spec["config"] and saved["seed"] == seed and saved["epoch"] == spec["epoch"], "neural checkpoint identity mismatch")
        require(saved["binding"]["protocol_sha256"] == protocol_hash and saved["binding"]["manifest_sha256"] == manifest_hash, "neural checkpoint binding mismatch")
        for name, digest in saved["binding"]["script_hashes"].items():
            require(sha(contained(ROOT / "tools", name)) == digest, "frozen neural source changed")
        model = make_model(spec["config"]["architecture"], seed)
        model.load_state_dict(saved["model"])
        models.append(model.eval())
    return models


def predict_input(spec, engines, x, mask, region, p, tile_position=None):
    scores = np.full(mask.shape, np.nan, dtype=np.float32)
    if not mask.any():
        return scores
    if spec["kind"] == "ensemble":
        mean = np.zeros(int(mask.sum()), dtype=np.float64)
        for component in spec["components"]:
            values = engines[component["model_id"]][tile_position][mask]
            require(np.isfinite(values).all(), "ensemble component missing input-domain scores")
            mean += values.astype(np.float64) * component["weight"]
        scores[mask] = mean.astype(np.float32)
    elif spec["kind"] == "tree":
        cfg = spec["config"]
        cols = p["data"]["feature_columns"][cfg["features"]]
        xx = features(x, mask, p["data"]["context_windows"])[mask][:, cols]
        require(np.isfinite(xx).all(), "nonfinite tree inputs")
        model = engines["pooled" if cfg["domain"] == "pooled" else region]
        scores[mask] = model.predict(np.ascontiguousarray(xx), num_iteration=spec["epoch"], num_threads=4).astype(np.float32)
    else:
        import torch
        mean = np.zeros(int(mask.sum()), dtype=np.float64)
        with torch.inference_mode():
            for model in engines:
                if spec["config"]["architecture"] == "pixel_mlp_wide":
                    points = x[:, mask]
                    pred = np.empty(points.shape[1], dtype=np.float32)
                    for start in range(0, len(pred), 8192):
                        xb = torch.from_numpy(points[:, start:start+8192].copy())[None, :, None, :]
                        pred[start:start+8192] = model(xb)[0, 0, 0].sigmoid().numpy()
                else:
                    padded = np.pad(x, ((0, 0), (32, 32), (32, 32)), mode="reflect")
                    pred = model(torch.from_numpy(padded[None]))[0, 0, 32:288, 32:288].sigmoid().numpy()[mask]
                mean += pred.astype(np.float64)
        scores[mask] = (mean / len(engines)).astype(np.float32)
    require(np.isfinite(scores[mask]).all() and ((scores[mask] >= 0) & (scores[mask] <= 1)).all(), "invalid probabilities")
    require(np.isnan(scores[~mask]).all(), "scores outside input mask")
    return scores


def helpers():
    names = ("predict_search_full.py", "benchmark_core.py", "structure_models.py",
             "search_neural_models.py", "run_search_neural.py", "prepare_search_cache.py")
    return {name: sha(ROOT / "tools" / name) for name in names}


def reusable(folder, binding):
    if not folder.exists():
        return False
    receipt_path, score_path = folder / "receipt.json", folder / "scores.npy"
    require(receipt_path.is_file() and score_path.is_file(), "partial output exists; refuse overwrite")
    receipt = json.loads(receipt_path.read_text())
    require(receipt.get("status") == "complete" and receipt.get("binding") == binding, "existing receipt binding mismatch")
    require(sha(score_path) == receipt.get("scores_sha256"), "existing scores changed")
    arr = np.load(score_path, mmap_mode="r", allow_pickle=False)
    require(arr.shape == (146, 256, 256) and arr.dtype == np.float32, "existing scores shape/type mismatch")
    return True


def execute(args):
    pp = ROOT / "search_protocol.json"
    p = json.loads(pp.read_text())
    ph = sha(pp)
    cache = contained(ROOT, p["cache_dir"])
    mp = cache / "manifest.json"
    manifest = json.loads(mp.read_text())
    mh = sha(mp)
    require(manifest["protocol_sha256"] == ph, "manifest protocol mismatch")
    bank, selection = json.loads(args.bank.read_text()), json.loads(args.selection.read_text())
    bh, sh = sha(args.bank), sha(args.selection)
    union = plan(bank, selection, p, bh, ph, mh)
    verify_seal_files(bank)
    specs = {name: resources(entry, bank, p, ph, mh) for name, entry in union.items()}
    rows = manifest["dev_tiles"]
    require(len(rows) == 146 and len({r["id"] for r in rows}) == 146, "development population mismatch")
    require(all(r["region"] in ("east", "west") and r["fold"] in (0, 1, 2) for r in rows), "unknown development region/fold")
    helper_hashes = helpers()
    if args.plan_only:
        print(json.dumps({"status": "ready", "models": sorted(union), "branch_admissions": {k: v["branch_admissions"] for k, v in union.items()}, "inference_run": False}, indent=2))
        return
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = contained(ROOT, p["output_dir"]) / "full-predictions"
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / "index.json"
    index_binding = {"bank_sha256": bh, "selection_sha256": sh, "protocol_sha256": ph,
                     "manifest_sha256": mh, "bank_path": str(args.bank.resolve()),
                     "selection_path": str(args.selection.resolve())}
    if index_path.exists():
        existing_index = json.loads(index_path.read_text())
        require(existing_index.get("status") == "complete" and all(existing_index.get(k) == v for k, v in index_binding.items()), "existing index binding mismatch")
    with (output / ".compute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in topological_models(union):
            spec = specs[name]
            if spec["kind"] == "ensemble":
                for component in spec["components"]:
                    member_folder = output / component["model_id"]
                    for filename in ("receipt.json", "scores.npy"):
                        member_path = member_folder / filename
                        spec["dependencies"][str(member_path.relative_to(ROOT))] = sha(member_path)
            binding = {"bank_sha256": bh, "selection_sha256": sh, "protocol_sha256": ph,
                       "manifest_sha256": mh, "model_id": name,
                       "branch_admissions": union[name]["branch_admissions"],
                       "dependency_only": union[name]["dependency_only"],
                       "dependency_branches": union[name]["dependency_branches"],
                       "model_dependencies": spec["dependencies"], "helper_hashes": helper_hashes,
                       "tile_ids": [r["id"] for r in rows], "domain": "input_mask", "threads": 4}
            folder = output / name
            if reusable(folder, binding):
                print(json.dumps({"model_id": name, "status": "reused"}), flush=True)
                continue
            engines = ({c["model_id"]: np.load(output / c["model_id"] / "scores.npy", mmap_mode="r", allow_pickle=False)
                        for c in spec["components"]} if spec["kind"] == "ensemble" else load_engines(spec, ph, mh))
            folder.mkdir(exist_ok=False)
            tmp = folder / "scores.tmp.npy"
            array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(146, 256, 256))
            started = time.perf_counter()
            for i, row in enumerate(rows):
                key = f"devtiles/{row['id']}.npz"
                path = contained(cache, key)
                require(sha(path) == manifest["files"][key], "development input archive changed")
                with np.load(path, allow_pickle=False) as archive:
                    x = archive["x"]
                    mask = archive["input_mask"]
                require(x.shape == (5, 256, 256) and x.dtype == np.float32 and np.isfinite(x).all(), "invalid input tensor")
                require(mask.shape == (256, 256) and mask.dtype == np.bool_, "invalid input mask")
                array[i] = predict_input(spec, engines, x, mask, row["region"], p, tile_position=i)
            array.flush()
            del array, engines
            os.replace(tmp, folder / "scores.npy")
            receipt = {"status": "complete", "binding": binding,
                       "scores_sha256": sha(folder / "scores.npy"), "shape": [146, 256, 256],
                       "dtype": "float32", "outside_input_mask": "NaN", "labels_read": False,
                       "metrics_computed": False, "seconds": time.perf_counter() - started}
            temporary = folder / "receipt.tmp.json"
            temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
            os.replace(temporary, folder / "receipt.json")
            print(json.dumps({"model_id": name, "status": "complete", "seconds": receipt["seconds"]}), flush=True)
        index = {"status": "complete", **index_binding, "branch_admissions": {}, "models": {}}
        for branch in selection["branches"]:
            index["branch_admissions"][branch] = sorted(candidate for entry in union.values()
                for candidate in entry["branch_admissions"].get(branch, []))
        for name in sorted(union):
            folder = output / name
            score_path, receipt_path = folder / "scores.npy", folder / "receipt.json"
            receipt = json.loads(receipt_path.read_text())
            require(receipt["status"] == "complete" and receipt["binding"]["bank_sha256"] == bh
                    and receipt["binding"]["selection_sha256"] == sh, "incomplete model in final index")
            digest = sha(score_path)
            require(digest == receipt["scores_sha256"], "scores changed before final index")
            index["models"][name] = {"scores_path": str(score_path.relative_to(ROOT)),
                "scores_sha256": digest, "receipt_path": str(receipt_path.relative_to(ROOT)),
                "receipt_sha256": sha(receipt_path), "dependency_only": union[name]["dependency_only"]}
        temporary = output / "index.tmp.json"
        temporary.write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, index_path)
        print(json.dumps({"status": "complete", "index": str(index_path), "models": len(union)}), flush=True)


def self_test():
    p = {"tree": {"configurations": [{"id": "tree-l15-raw-pooled-n1", "checkpoints": [100]}]},
         "neural": {"configurations": []}, "thresholds": {"policies": ["global", "regional"]}}
    extension = "tree-extra@1600"
    bank = {"status": "sealed", "scope": "complete_base_bank", "protocol_sha256": "p", "manifest_sha256": "m",
            "expected_candidate_ids": [BASELINE, extension], "admissions": {"0": [extension]},
            "scores": {BASELINE: {"family": "tree", "config_id": BASELINE.split("@")[0], "checkpoint": 100},
                       extension: {"family": "tree_extension", "config_id": "tree-extra", "checkpoint": 1600}}}
    branches = {}
    for branch in ("0", "1", "2"):
        ids = [BASELINE + "/global", BASELINE + "/regional"] + ([extension + "/global"] if branch == "0" else [])
        branches[branch] = {"branch": branch, "admission_proposals": {"full_pixel_finalists": ids},
                            "ranking": [{"candidate_id": x, "model_id": x.split("/")[0], "policy": x.split("/")[1], "feasible": True} for x in ids]}
    selection = {"status": "complete", "scope": "inner-selection-only", "bank_scope": "complete_base_bank",
                 "sealed_bank_sha256": "b", "sealed_bank": bank, "protocol_sha256": "p", "manifest_sha256": "m", "branches": branches}
    good = plan(bank, selection, p, "b", "p", "m")
    require(len(good) == 2 and set(good[extension]["branch_admissions"]) == {"0"}, "model dedup/branch isolation failed")
    mutations = {
        "missing-branch": lambda b, s: s["branches"].pop("2"),
        "partial-bank": lambda b, s: b.update(scope="tree_family"),
        "missing-baseline": lambda b, s: s["branches"]["1"]["admission_proposals"].update(full_pixel_finalists=[BASELINE + "/regional"]),
        "cross-branch-extension": lambda b, s: b.update(admissions={"1": [extension]}),
        "unranked-candidate": lambda b, s: s["branches"]["0"].update(ranking=[]),
        "unsupported-family": lambda b, s: b["scores"][extension].update(family="unknown_model"),
        "changed-bank-binding": lambda b, s: s.update(sealed_bank_sha256="wrong"),
        "missing-base-checkpoint": lambda b, s: b["scores"].pop(BASELINE),
    }
    rejected = []
    for label, mutate in mutations.items():
        b, s = copy.deepcopy((bank, selection))
        mutate(b, s)
        s["sealed_bank"] = b
        try:
            plan(b, s, p, "b", "p", "m")
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError("counterexample survived: " + label)
    ep, eb, es = copy.deepcopy((p, bank, selection))
    members = [BASELINE, "tree-member2@100", "tree-member3@100"]
    for member in members[1:]:
        config_id = member.split("@")[0]
        ep["tree"]["configurations"].append({"id": config_id, "checkpoints": [100]})
        eb["expected_candidate_ids"].append(member)
        eb["scores"][member] = {"family": "tree", "config_id": config_id, "checkpoint": 100}
    ensemble = "ensemble-branch0"
    eb["expected_candidate_ids"].append(ensemble)
    eb["scores"][ensemble] = {"family": "cross_model_ensemble", "components": [{"model_id": m, "weight": 1/3} for m in members]}
    eb["admissions"]["0"].append(ensemble)
    es["branches"]["0"]["admission_proposals"]["full_pixel_finalists"].append(ensemble + "/global")
    es["branches"]["0"]["ranking"].append({"candidate_id": ensemble + "/global", "model_id": ensemble, "policy": "global", "feasible": True})
    es["sealed_bank"] = eb
    expanded = plan(eb, es, ep, "b", "p", "m")
    require(expanded[members[1]]["dependency_only"] and not expanded[members[1]]["branch_admissions"], "dependency promoted to finalist")
    order = topological_models(expanded)
    require(all(order.index(m) < order.index(ensemble) for m in members), "dependency evaluation order")
    ensemble_mutations = {
        "nonpositive-weight": lambda b: b["scores"][ensemble]["components"][0].update(weight=-1.),
        "weight-sum": lambda b: b["scores"][ensemble]["components"][0].update(weight=.8),
        "missing-member": lambda b: b["scores"][ensemble]["components"][0].update(model_id="absent@1"),
        "ensemble-cycle": lambda b: b["scores"][ensemble]["components"][0].update(model_id=ensemble),
        "extension-member": lambda b: b["scores"][ensemble]["components"][0].update(model_id=extension),
        "duplicate-member": lambda b: b["scores"][ensemble]["components"][0].update(model_id=members[1]),
    }
    for label, mutate in ensemble_mutations.items():
        b, s = copy.deepcopy((eb, es))
        mutate(b)
        s["sealed_bank"] = b
        try:
            plan(b, s, ep, "b", "p", "m")
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError("counterexample survived: " + label)
    mask = np.array([[True, False], [True, True]])
    engines = {m: np.full((1, 2, 2), value, dtype=np.float32) for m, value in zip(members, (.1, .2, .9))}
    mixed = predict_input({"kind": "ensemble", "components": eb["scores"][ensemble]["components"]}, engines, None, mask, "east", ep, tile_position=0)
    expected = np.float32(sum(float(engines[m][0, 0, 0]) / 3 for m in members))
    require(np.all(mixed[mask] == expected) and np.isnan(mixed[~mask]).all(), "ensemble precision/mask test")
    # Partial outputs and changed bindings must never be overwritten.
    with tempfile.TemporaryDirectory(prefix="full-predict-gate-") as directory:
        folder = Path(directory)
        try:
            reusable(folder, {})
        except ValueError:
            rejected.append("partial-output")
        else:
            raise AssertionError("partial output survived")
    return {"status": "passed", "rejected_counterexamples": rejected,
            "deduplicated_models": len(good), "branch_isolation": True, "study_data_read": False,
            "script_sha256": sha(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    require(args.bank is not None and args.selection is not None, "--bank and --selection are required")
    execute(args)


if __name__ == "__main__":
    main()

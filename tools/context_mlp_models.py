"""DRAFT context-MLP primitives and train-only data-equivalence verification.

There is deliberately no optimizer, training CLI, worker or admission creation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from structure_models import make_model
from run_search_neural import batch

ROOT = Path(__file__).resolve().parents[1]
PARENT_PROTOCOL = '421ebac55e5a1c84a27e82cb0aac19a861b1ae45d5ad5ab38f54d1b840b550b9'
PARENT_MANIFEST = 'ebf928991101245fce992b7d619476bc43385a07d6dc8bbe482d1801d8f4ef9c'
TRAIN_FILES = ('train_x.npy', 'train_targets.npy', 'train_indices.npy', 'tree_train_features.npy', 'train_regions.npy')
ARMS = {'multiscale45-pooled': (45, 'pooled'), 'raw5-experts': (5, 'experts'), 'multiscale45-experts': (45, 'experts')}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def make_context_mlp(seed, channels):
    require(channels in (5, 45), 'only raw5/multiscale45 declared')
    model = make_model('pixel_mlp_wide', seed)
    if channels == 45:
        original = model[0]
        # Preserve the base factory's post-construction RNG state as well as all
        # actual parameters; extra-input fan-in must not rescale original weights.
        with torch.random.fork_rng(devices=[]):
            expanded = torch.nn.Conv2d(45, 176, 1)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :5].copy_(original.weight)
            expanded.bias.copy_(original.bias)
        model[0] = expanded
    return model


def packed_batch(features, targets, rows, channels):
    require(channels in (5, 45), 'undeclared feature width')
    require(features.ndim == 3 and features.shape[1:] == (256, 45) and features.dtype == np.float32
            and targets.shape == features.shape[:2] and targets.dtype == np.float32, 'packed source shape/type')
    rows = np.asarray(rows)
    require(rows.ndim == 1 and np.issubdtype(rows.dtype, np.integer) and len(rows) > 0
            and len(np.unique(rows)) == len(rows) and np.all((rows >= 0) & (rows < len(features))), 'invalid/duplicate patch batch')
    points = torch.from_numpy(np.array(features[rows, :, :channels], copy=True)).permute(0, 2, 1).unsqueeze(2).contiguous()
    labels = torch.from_numpy(np.array(targets[rows], copy=True)).contiguous()
    require(torch.isfinite(points).all() and torch.isfinite(labels).all()
            and ((labels == 0) | (labels == 1)).all(), 'invalid input features/labels')
    return points, labels


def epoch_batches(regions, seed, epoch, domain='pooled', batch_size=16):
    regions = np.asarray(regions)
    require(regions.ndim == 1 and len(regions) > 0 and np.isin(regions, [0, 1]).all(), 'invalid patch domains')
    require(type(epoch) is int and epoch >= 1 and domain in ('pooled', 'east', 'west')
            and type(batch_size) is int and batch_size > 0, 'invalid epoch/domain/batch')
    order = torch.randperm(len(regions), generator=torch.Generator().manual_seed(seed+epoch)).numpy()
    if domain != 'pooled':
        order = order[regions[order] == (0 if domain == 'east' else 1)]
    require(len(order) > 0, 'empty expert domain')
    return [order[start:start+batch_size] for start in range(0, len(order), batch_size)]


def validate_train_arrays(x, y, indices, flat_features, flat_regions, patches):
    n = len(patches)
    require(x.shape == (n, 5, 128, 128) and x.dtype == np.float32 and y.shape == indices.shape == (n, 256)
            and y.dtype == np.float32 and indices.dtype == np.int64, 'original NN data shape/type')
    require(flat_features.shape == (n*256, 45) and flat_features.dtype == np.float32
            and flat_regions.shape == (n*256,) and flat_regions.dtype == np.int8, 'original tree-feature shape/type')
    require(np.array_equal(indices, np.array([p['indices'] for p in patches], dtype=np.int64))
            and np.all((indices >= 0) & (indices < 4096))
            and all(len(np.unique(row)) == 256 for row in indices), 'original coordinates/manifest changed')
    require(all(p.get('original_split', 'train') == 'train' and p['region'] in ('east', 'west') for p in patches), 'nontraining/unknown-domain patch')
    regions = np.array([0 if p['region'] == 'east' else 1 for p in patches], dtype=np.int8)
    require(np.array_equal(flat_regions, np.repeat(regions, 256)), 'feature region labels not aligned to patch order')
    groups = {}
    for patch in patches:
        groups.setdefault(patch['id'], []).append((patch['core_row'], patch['core_col']))
    require(all(len(cores) == len(set(cores)) == 2 for cores in groups.values()), 'two distinct original patches per tile required')
    features = flat_features.reshape(n, 256, 45)
    digests = {'raw5_packed': hashlib.sha256(), 'raw5_original_gather': hashlib.sha256(), 'labels': hashlib.sha256()}
    for start in range(0, n, 16):
        rows = np.arange(start, min(start+16, n))
        xb, yb, idx = batch(x, y, indices, rows)
        require(torch.isfinite(xb).all() and xb.min() >= 0 and xb.max() <= 1, 'original normalized x invalid')
        original = xb[:, :, 32:96, 32:96].flatten(2).gather(2, idx[:, None, :].expand(-1, 5, -1)).unsqueeze(2)
        packed, targets = packed_batch(features, y, rows, 5)
        require(packed.is_contiguous() and torch.equal(packed, original) and torch.equal(targets, yb), 'raw5 points/targets not bitwise equivalent to original batch/gather')
        require(np.isfinite(features[rows]).all(), 'nonfinite context features')
        digests['raw5_packed'].update(packed.numpy().tobytes())
        digests['raw5_original_gather'].update(original.numpy().tobytes())
        digests['labels'].update(targets.numpy().tobytes())
    return features, regions, {key: digest.hexdigest() for key, digest in digests.items()}


def validate_inheritance(draft, selection, protocol):
    """Validate model identity, not merely a recipe shared by architectures."""
    branches = {'0', '1', '2', 'final'}
    inheritance = draft.get('branch_recipe_inheritance', {})
    require(set(inheritance) == branches and set(selection.get('branches', {})) == branches, 'exact four-branch population required')
    configurations = protocol['neural']['configurations']
    cfgs = {c['id']: c for c in configurations}
    require(len(cfgs) == len(configurations), 'duplicate parent configuration')
    reference = draft['base_reference']
    source_sha = draft['evidence']['base_inner_selection']['sha256']
    arms = draft.get('new_arms', [])
    require(len(arms) == len(ARMS) and {a['id'] for a in arms} == set(ARMS), 'arm population mismatch')
    for arm in arms:
        require((arm['channels'], arm['domain']) == ARMS[arm['id']], 'arm features/domain changed')
        require(len(arm['originating_branches']) == 4 and set(arm['originating_branches']) == branches, 'arm originating branches incomplete/duplicate')
    identities = {}
    for branch in sorted(branches):
        ranked = []
        for row in selection['branches'][branch]['ranking']:
            model_id = row.get('model_id', '')
            if '@' not in model_id:
                continue
            parent, epoch = model_id.rsplit('@', 1)
            cfg = cfgs.get(parent)
            if (cfg is not None and cfg.get('architecture') == 'pixel_mlp_wide'
                    and epoch in ('8', '32', '64') and int(epoch) in cfg['checkpoints']
                    and row.get('feasible') is True):
                require(row['candidate_id'] == model_id+'/'+row['policy'], 'ranked candidate identity mismatch')
                ranked.append(row)
        inherited = inheritance[branch]
        require(ranked and ranked[0]['candidate_id'] == inherited['source_candidate_id'], 'branch recipe not from its own feasible base MLP ranking')
        parent = ranked[0]['model_id'].rsplit('@', 1)[0]
        require(inherited['parent_config_id'] == parent, 'same recipe cannot substitute a different parent configuration')
        cfg = cfgs[parent]
        require(cfg['architecture'] == 'pixel_mlp_wide', 'parent architecture must be pixel_mlp_wide')
        require(inherited['selection_sha256'] == source_sha, 'branch selection source hash mismatch')
        require(cfg['recipe'] == inherited['recipe'] == draft['training']['recipe'], 'branch recipe changed')
        require(reference['parent_config_id'] == parent and all(a['parent_config_id'] == parent for a in arms), 'reference/arm parent differs from own-branch parent')
        require(cfg['seeds'] == reference['seeds'] == draft['training']['seeds']
                and len(cfg['seeds']) == len(set(cfg['seeds'])) == 3, 'reference/training parent seeds differ')
        require(reference['arm'] == 'raw5-pooled' and reference['refit'] is False
                and reference['checkpoints'] == draft['training']['checkpoints'] == [8, 32, 64], 'reference trajectory changed')
        expected_scores = {f'{parent}@{epoch}' for epoch in (8, 32, 64)}
        scores = reference.get('frozen_base_scores', {})
        require(set(scores) == expected_scores, 'reference score identities changed')
        for ident, info in scores.items():
            require(info.get('config_id') == parent and info.get('checkpoint') == int(ident.rsplit('@', 1)[1])
                    and info.get('family') == 'neural_ensemble', 'reference score parent identity mismatch')
            require(len(info.get('components', [])) == 3 and {c['seed'] for c in info['components']} == set(cfg['seeds']), 'reference score seeds mismatch')
        identities[branch] = parent
    return identities


def verify_train(draft_path, output, root=ROOT):
    draft_path, output = Path(draft_path), Path(output)
    require(not output.exists(), 'refuse existing data-equivalence receipt')
    draft = json.loads(draft_path.read_text())
    require(draft['status'] == 'DRAFT' and draft['training_admitted'] is False, 'only unadmitted draft verification supported')
    pp = root/'search_protocol.json'
    require(sha(pp) == PARENT_PROTOCOL == draft['parent_protocol_sha256'], 'parent protocol changed')
    p = json.loads(pp.read_text())
    cache = root/p['cache_dir']
    mp = cache/'manifest.json'
    require(sha(mp) == PARENT_MANIFEST == draft['parent_manifest_sha256'], 'parent manifest changed')
    m = json.loads(mp.read_text())
    require(m['protocol_sha256'] == PARENT_PROTOCOL and m['source_split_sha256'] == p['source_split_sha256'], 'source binding changed')
    require(sha(root/'tools/prepare_search_cache.py') == m['preparation_script_sha256'], 'frozen cache preparer changed')
    for name, digest in draft['helper_hashes'].items():
        require(sha(root/'tools'/name) == digest, 'draft helper source changed')
    selection_info = draft['evidence']['base_inner_selection']
    selection_path = root/selection_info['path']
    require(sha(selection_path) == selection_info['sha256'], 'branch recipe source changed')
    selection = json.loads(selection_path.read_text())
    require(selection['status'] == 'complete' and selection['scope'] == 'inner-selection-only'
            and selection['outer_metrics_emitted'] is False and selection['protocol_sha256'] == PARENT_PROTOCOL
            and selection['manifest_sha256'] == PARENT_MANIFEST, 'branch selection source is not inner-only')
    inheritance = validate_inheritance(draft, selection, p)
    hashes, arrays = {}, []
    for name in TRAIN_FILES:
        path = cache/name
        digest = sha(path)
        require(digest == m['files'][name], 'train array changed: '+name)
        hashes[name] = digest
        arrays.append(np.load(path, mmap_mode='r', allow_pickle=False))
    require(len(m['train_ids']) == 571 and len(m['train_patches']) == 1142
            and {p['id'] for p in m['train_patches']} == set(m['train_ids']), 'training population mismatch')
    _, regions, digests = validate_train_arrays(*arrays, m['train_patches'])
    domains = {}
    for domain in ('pooled', 'east', 'west'):
        batches = epoch_batches(regions, 20261129, 1, domain)
        n = sum(len(b) for b in batches)
        domains[domain] = {'patches': n, 'points': n*256, 'optimizer_updates_per_epoch': len(batches),
                           'optimizer_updates_64_epochs': 64*len(batches), 'last_batch_patches': len(batches[-1])}
    epoch_evidence = []
    for seed in draft['training']['seeds']:
        for epoch in (1, 8, 32, 64):
            global_order = np.concatenate(epoch_batches(regions, seed, epoch))
            reference = torch.randperm(1142, generator=torch.Generator().manual_seed(seed+epoch)).numpy()
            require(np.array_equal(global_order, reference), 'pooled permutation changed')
            filtered = {}
            for domain, code in (('east', 0), ('west', 1)):
                order = np.concatenate(epoch_batches(regions, seed, epoch, domain))
                require(np.array_equal(order, reference[regions[reference] == code]), 'expert filter/rebatch order changed')
                filtered[domain] = hashlib.sha256(order.tobytes()).hexdigest()
            epoch_evidence.append({'seed': seed, 'epoch': epoch, 'pooled_order_sha256': hashlib.sha256(global_order.tobytes()).hexdigest(), 'expert_order_sha256': filtered})
    for name, digest in hashes.items():
        require(sha(cache/name) == digest, 'training inputs changed during verification')
    result = {'status': 'passed', 'scope': 'draft-context-MLP-train-only-equivalence', 'draft_sha256': sha(draft_path),
        'parent_protocol_sha256': PARENT_PROTOCOL, 'parent_manifest_sha256': PARENT_MANIFEST,
        'training_tiles': 571, 'training_patches': 1142, 'supervised_points': 292352,
        'raw5_bitwise_equal_to_original_batch_gather': True, 'labels_bitwise_equal': True,
        'branch_parent_identity_verified': inheritance,
        'digests': digests, 'input_hashes': hashes, 'helper_hashes': draft['helper_hashes'],
        'domains': domains, 'experts_total_updates_per_epoch': domains['east']['optimizer_updates_per_epoch']+domains['west']['optimizer_updates_per_epoch'],
        'global_permutation_then_region_filter_verified': epoch_evidence,
        'array_allowlist_opened': list(TRAIN_FILES), 'development_arrays_opened': False, 'rasters_opened': False,
        'model_forward_on_real_data': False, 'backward_called': False, 'optimizer_step_called': False,
        'training_performed': False, 'training_admitted': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', type=Path, required=True)
    parser.add_argument('--verify-train', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(verify_train(args.draft, args.output), indent=2))

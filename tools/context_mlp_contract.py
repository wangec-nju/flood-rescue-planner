"""Frozen context-MLP metadata/admission contract. No array loads in load_context."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from context_mlp_models import (ARMS, TRAIN_FILES, PARENT_PROTOCOL, PARENT_MANIFEST,
    require, sha, validate_inheritance, validate_train_arrays)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
EPOCHS = (8, 32, 64)
BRANCHES = ('0', '1', '2', 'final')
FAMILY = 'context_mlp_seed_ensemble'
REQUIRED_SOURCES = {'context_mlp_contract.py', 'run_context_mlp.py', 'context_mlp_models.py',
                    'structure_models.py', 'search_neural_models.py', 'run_search_neural.py', 'prepare_search_cache.py'}


def checked_path(root, value):
    root = Path(root).resolve()
    path = Path(value)
    path = (root/path).resolve() if not path.is_absolute() else path.resolve()
    require(path != root and root in path.parents, 'path escapes workspace')
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def pinned(root, reference):
    path = checked_path(root, reference['path'])
    require(sha(path) == reference['sha256'], 'artifact digest mismatch: '+str(path))
    return path


def _load_protocol(protocol_path, root=ROOT):
    root = Path(root).resolve()
    path = checked_path(root, protocol_path)
    p = read_json(path)
    require(p['status'] == 'FROZEN' and p['training_admitted'] is False, 'requires FROZEN protocol; admission is separate')
    pp = checked_path(root, p['parent_protocol_path'])
    mp = checked_path(root, p['parent_manifest_path'])
    require(sha(pp) == p['parent_protocol_sha256'] == PARENT_PROTOCOL, 'parent protocol changed')
    require(sha(mp) == p['parent_manifest_sha256'] == PARENT_MANIFEST, 'parent manifest changed')
    parent, manifest = read_json(pp), read_json(mp)
    require(manifest['protocol_sha256'] == PARENT_PROTOCOL and manifest['source_split_sha256'] == parent['source_split_sha256'], 'manifest binding mismatch')
    require(sha(checked_path(root, parent['source_split'])) == parent['source_split_sha256'], 'source split changed')
    sources = p['helper_hashes']
    require(REQUIRED_SOURCES <= set(sources), 'required runtime sources not frozen')
    for name, digest in sources.items():
        require(Path(name).name == name and sha(root/'tools'/name) == digest, 'source changed: '+name)
    selection = read_json(pinned(root, p['evidence']['base_inner_selection']))
    require(selection['scope'] == 'inner-selection-only' and selection['status'] == 'complete'
            and selection['outer_metrics_emitted'] is False and selection['protocol_sha256'] == PARENT_PROTOCOL
            and selection['manifest_sha256'] == PARENT_MANIFEST, 'recipe source not complete base inner selection')
    validate_inheritance(p, selection, parent)
    require(p['base_reference']['sealed_bank_sha256'] == selection['sealed_bank_sha256'], 'base-reference bank changed')
    for ident, score in p['base_reference']['frozen_base_scores'].items():
        require(score == selection['sealed_bank']['scores'][ident], 'base-reference score modified')
    settings = p['training']
    require(settings['epochs'] == 64 and settings['checkpoints'] == list(EPOCHS) and settings['batch_size'] == 16
            and settings['threads'] == 4 and settings['optimizer'] == 'AdamW', 'training budget/optimizer changed')
    for key in ('weight_decay', 'warmup_epochs', 'min_lr', 'augmentation', 'class_resampling'):
        require(settings[key] == parent['neural'][key], 'training setting differs: '+key)
    require(settings['early_stopping'] is False and settings['validation_during_fit'] is False
            and settings['drop_last'] is False, 'training selection/exposure changed')
    require(p['output_dir'] == 'results/attachment1-search/context-mlp', 'output must remain independent context-mlp directory')
    cache = checked_path(root, parent['cache_dir'])
    training_hashes = p['data']['training_hashes']
    require(set(training_hashes) == set(TRAIN_FILES), 'training array allowlist changed')
    for name in TRAIN_FILES:
        require(sha(cache/name) == training_hashes[name] == manifest['files'][name], 'training array digest mismatch: '+name)
    require(len(manifest['train_patches']) == 1142 and len(manifest['train_ids']) == 571, 'original training population changed')
    bank_path = pinned(root, p['integration_parent']['bank'])
    verification_path = pinned(root, p['integration_parent']['verification'])
    bank, verification = read_json(bank_path), read_json(verification_path)
    require(bank['status'] == 'sealed' and bank['scope'] == 'complete_base_bank' and 'supervision' in bank, 'integration parent must be full supervision bank')
    require(verification['status'] == 'passed' and verification['scope'] == 'all-supervision-candidates-fixed-point-prediction-check'
            and verification['bank_sha256'] == sha(bank_path) and verification['labels_read'] is False
            and verification['outer_metrics_computed'] is False, 'integration parent lacks independent verification')
    require(sha(root/'tools/verify_supervision_predictions.py') == verification['verifier_sha256'], 'parent verifier source changed')
    configs = {c['id']: c for c in parent['neural']['configurations']}
    return dict(root=root, protocol=p, parent_protocol=parent, manifest=manifest, cache=cache,
        output_dir=checked_path(root, p['output_dir']), protocol_path=path,
        parent_bank=bank, parent_verification=verification, parent_bank_path=bank_path,
        parent_verification_path=verification_path, arms={a['id']: a for a in p['new_arms']},
        source_configs={a['id']: configs[a['parent_config_id']] for a in p['new_arms']})


def load_context(admission, root=ROOT):
    root = Path(root).resolve()
    ap = checked_path(root, admission)
    a = read_json(ap)
    require(a.get('schema') == SCHEMA and a.get('status') == 'admitted' and a.get('allowed') is True
            and a.get('stage') == 'context-mlp' and a.get('slots_idle_verified') is True, 'invalid/unadmitted context stage')
    ctx = _load_protocol(pinned(root, a['protocol']), root)
    p = ctx['protocol']
    require(len(a['arms']) == len(ARMS) and set(a['arms']) == set(ARMS) and set(a['branches']) == set(BRANCHES), 'admission arm/branch population changed')
    for branch in BRANCHES:
        expected = {name for name, arm in ctx['arms'].items() if branch in arm['originating_branches']}
        require(len(a['branches'][branch]) == len(expected) and set(a['branches'][branch]) == expected, 'branch arm admission changed')
    require(a['seeds'] == p['training']['seeds'] and a['epochs'] == 64 and a['checkpoints'] == list(EPOCHS), 'admission seed/budget changed')
    eqpath = pinned(root, a['training_equivalence'])
    require(eqpath == checked_path(root, p['required_data_equivalence_receipt']), 'equivalence receipt path not declared')
    eq = read_json(eqpath)
    require(eq['status'] == 'passed' and eq['scope'] == 'frozen-context-mlp-train-only-equivalence'
            and eq['protocol_status'] == 'FROZEN' and eq['context_protocol_sha256'] == a['protocol']['sha256'], 'DRAFT/stale equivalence receipt rejected')
    require(eq['source_hashes'] == p['helper_hashes'] and eq['training_hashes'] == p['data']['training_hashes']
            and eq['parent_protocol_sha256'] == PARENT_PROTOCOL and eq['parent_manifest_sha256'] == PARENT_MANIFEST,
            'equivalence source binding mismatch')
    require(eq['raw5_bitwise_equal_to_original_batch_gather'] is True and eq['labels_bitwise_equal'] is True
            and eq['supervised_points'] == 292352 and eq['training_performed'] is False
            and eq['development_arrays_opened'] is False, 'incomplete input equivalence proof')
    binding = dict(context_protocol_sha256=sha(ctx['protocol_path']), parent_protocol_sha256=PARENT_PROTOCOL,
        parent_manifest_sha256=PARENT_MANIFEST, source_split_sha256=ctx['parent_protocol']['source_split_sha256'],
        admission_sha256=sha(ap), training_equivalence_sha256=sha(eqpath), parent_bank_sha256=sha(ctx['parent_bank_path']),
        parent_verification_sha256=sha(ctx['parent_verification_path']), source_hashes=p['helper_hashes'], training_hashes=p['data']['training_hashes'])
    ctx.update(admission=a, admission_path=ap, binding=binding)
    return ctx


def verify_input_equivalence(protocol_path, output, root=ROOT):
    ctx = _load_protocol(protocol_path, root)
    output = checked_path(ctx['root'], output)
    require(output == checked_path(ctx['root'], ctx['protocol']['required_data_equivalence_receipt']) and not output.exists(), 'equivalence output must be declared and new')
    arrays = [np.load(ctx['cache']/name, mmap_mode='r', allow_pickle=False) for name in TRAIN_FILES]
    _, regions, digests = validate_train_arrays(*arrays, ctx['manifest']['train_patches'])
    result = dict(schema=SCHEMA, status='passed', scope='frozen-context-mlp-train-only-equivalence', protocol_status='FROZEN',
        context_protocol_sha256=sha(ctx['protocol_path']), parent_protocol_sha256=PARENT_PROTOCOL, parent_manifest_sha256=PARENT_MANIFEST,
        source_hashes=ctx['protocol']['helper_hashes'], training_hashes=ctx['protocol']['data']['training_hashes'],
        raw5_bitwise_equal_to_original_batch_gather=True, labels_bitwise_equal=True, supervised_points=292352,
        digests=digests, patches_by_region={d: int((regions == i).sum()) for i, d in enumerate(('east', 'west'))},
        training_performed=False, development_arrays_opened=False, model_forward_on_real_data=False, backward_called=False, optimizer_step_called=False)
    # Pin the protocol, sources and all five arrays again before issuing evidence.
    refreshed = _load_protocol(protocol_path, root)
    require(refreshed['protocol'] == ctx['protocol'], 'protocol changed during equivalence check')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def validate_request(ctx, arm, seed, epoch=None):
    require(arm in ctx['arms'] and arm in ctx['admission']['arms'], 'unknown/unadmitted arm; raw baseline refit forbidden')
    require(type(seed) is int and seed in ctx['admission']['seeds'], 'unadmitted seed')
    require(epoch is None or type(epoch) is int and epoch in EPOCHS, 'unadmitted checkpoint')


def domains_for(ctx, arm):
    return ['pooled'] if ctx['arms'][arm]['domain'] == 'pooled' else ['east', 'west']


def run_dir(ctx, arm, seed):
    validate_request(ctx, arm, seed)
    return ctx['output_dir']/'neural'/f'{arm}-s{seed}'


def checkpoint_path(ctx, arm, seed, epoch, domain):
    validate_request(ctx, arm, seed, epoch)
    require(domain in domains_for(ctx, arm), 'wrong checkpoint domain')
    return run_dir(ctx, arm, seed)/domain/f'checkpoint-{epoch}.pt'


def prediction_path(ctx, arm, seed, epoch):
    validate_request(ctx, arm, seed, epoch)
    return run_dir(ctx, arm, seed)/f'sample_probs-{epoch}.npy'


def prediction_receipt_path(ctx, arm, seed, epoch):
    return run_dir(ctx, arm, seed)/f'sample_probs-{epoch}.receipt.json'

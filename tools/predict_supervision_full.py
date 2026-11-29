"""Full-input-domain prediction for a sealed parent + supervision candidate bank.

Public interfaces: plan(), resources(), helpers(), load_context(), load_engines().
Only cached x/input_mask are opened for prediction; no labels, area or scoring.
Outputs always live in the follow-up's independent full-predictions directory.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import time
import numpy as np
from predict_search_full import (sha, require, expected_base, topological_models,
                                 predict_input, reusable, BASELINE)
from search_protocol_checker import FROZEN_PROTOCOL_SHA256
from prepare_supervision_cache import FOLLOWUP_SHA256, PARENT_MANIFEST_SHA256

ROOT = Path(__file__).resolve().parents[1]
BINDINGS = ('parent_protocol_sha256', 'followup_protocol_sha256', 'parent_manifest_sha256', 'followup_manifest_sha256')
ARMS = ('dense_fixed', 'sparse_cycle', 'dense_cycle')
PARENT_FAMILIES = ('tree', 'tree_extension', 'tree_extensions', 'neural_ensemble', 'cross_model_ensemble')
SUP_FAMILIES = ('tree_supervision', 'neural_supervision_ensemble')


def path_in(root, value):
    require(isinstance(value, (str, Path)) and str(value), 'missing provenance path')
    path = (root / value).resolve()
    require(path.is_relative_to(root.resolve()), 'path outside workspace')
    return path


def same_binding(actual, binding):
    return isinstance(actual, dict) and all(actual.get(k) == binding[k] for k in BINDINGS)


def supervision_configurations(p, tree_admission, neural_admission, binding):
    lookup = {c['id']: c for c in p['neural']['configurations']}
    expected = {}
    for admission in (tree_admission, neural_admission):
        require(admission.get('status') == 'admitted' and admission.get('outer_scores_read') is False
                and same_binding(admission, binding), 'supervision admission missing/stale')
    trees = tree_admission.get('configurations', [])
    require(trees and len({c['id'] for c in trees}) == len(trees), 'tree admission population')
    for cfg in trees:
        require(cfg['budgets'] == [2048, 8192, 32768] and cfg['checkpoints'] == [100, 400, 1600, 3200], 'undeclared tree supervision budget')
        for budget in cfg['budgets']:
            for epoch in cfg['checkpoints']:
                ident = f'sup-tree-{cfg["id"]}-b{budget}@{epoch}'
                expected[ident] = dict(kind='tree', config=cfg, budget=budget, epoch=epoch, origins=cfg['originating_branches'])
    neural = neural_admission.get('configurations', [])
    require(neural and len({c['parent_config_id'] for c in neural}) == len(neural), 'neural admission population')
    for entry in neural:
        parent = lookup.get(entry['parent_config_id'])
        require(parent is not None and entry['seeds'] == parent['seeds'] and len(entry['seeds']) == 3
                and len(set(entry['seeds'])) == 3 and set(entry['arms']) == set(ARMS) and len(entry['arms']) == 3, 'neural admission architecture/seed/arm mismatch')
        require(entry.get('architecture', parent['architecture']) == parent['architecture'], 'neural admission architecture mismatch')
        for arm in entry['arms']:
            for epoch in parent['checkpoints']:
                ident = f'sup-neural-{parent["id"]}-{arm}@{epoch}'
                expected[ident] = dict(kind='neural', config=parent, admission_config=entry, arm=arm, epoch=epoch, origins=entry['originating_branches'])
    for spec in expected.values():
        origins = spec['origins']
        require(origins and len(origins) == len(set(origins)) and set(origins) <= {'0', '1', '2', 'final'}, 'invalid supervision originating branches')
    return expected


def plan(bank, selection, p, bank_hash, binding, tree_admission, neural_admission):
    """Pure metadata planning; dependency-only nodes never become finalists."""
    require(bank.get('status') == 'sealed' and bank.get('scope') == 'complete_base_bank', 'complete unified sealed bank required')
    require(bank.get('protocol_sha256') == binding['parent_protocol_sha256'] and bank.get('manifest_sha256') == binding['parent_manifest_sha256'], 'parent bank binding mismatch')
    require(same_binding(bank.get('supervision', {}).get('binding'), binding), 'supervision bank binding mismatch')
    names = bank.get('expected_candidate_ids', [])
    require(len(names) == len(set(names)) and set(names) == set(bank.get('scores', {})), 'sealed population mismatch')
    base = expected_base(p)
    require(base <= set(names) and BASELINE in names, 'parent base candidates missing')
    expected = supervision_configurations(p, tree_admission, neural_admission, binding)
    require(set(expected) <= set(names), 'admitted supervision checkpoints missing')
    actual_supervision = {k for k, v in bank['scores'].items() if v.get('family') in SUP_FAMILIES}
    require(actual_supervision == set(expected), 'unregistered supervision candidates')
    nn_lookup = {c['id']: c for c in p['neural']['configurations']}
    for ident, info in bank['scores'].items():
        require(re.fullmatch(r'[A-Za-z0-9_.@-]+', ident) and ident not in ('.', '..'), 'unsafe model identifier')
        require(info.get('family') in PARENT_FAMILIES + SUP_FAMILIES, 'illegal model family')
        if ident in expected:
            spec = expected[ident]
            require(same_binding(info.get('binding'), binding) and info.get('originating_branches') == spec['origins'], 'supervision model binding/origins changed')
            require(info.get('checkpoint') == spec['epoch'], 'supervision checkpoint mismatch')
            if spec['kind'] == 'tree':
                require(info['family'] == 'tree_supervision' and info.get('config_id') == spec['config']['id']
                        and info.get('parent_config_id') == spec['config']['parent_config_id'] and info.get('budget') == spec['budget'], 'supervision tree identity mismatch')
            else:
                require(info['family'] == 'neural_supervision_ensemble' and info.get('config_id') == spec['config']['id']
                        and info.get('parent_config_id') == spec['config']['id'] and info.get('arm') == spec['arm']
                        and info.get('architecture') == spec['config']['architecture'], 'supervision neural identity mismatch')
                pieces = info.get('components', [])
                require(len(pieces) == 3 and {c['seed'] for c in pieces} == set(spec['config']['seeds']), 'supervision neural seed missing/duplicate')
            for branch in spec['origins']:
                require(ident in bank.get('admissions', {}).get(branch, []), 'supervision model missing originating branch admission')
            admitted = {b for b, ids in bank.get('admissions', {}).items() if ident in ids}
            require(admitted == set(spec['origins']), 'supervision model admitted to another branch')
        elif info['family'] != 'cross_model_ensemble':
            require('@' in ident, 'parent checkpoint missing')
            config, epoch = ident.rsplit('@', 1)
            require(epoch.isdecimal() and info.get('config_id') == config and info.get('checkpoint') == int(epoch), 'parent model identity mismatch')
            if info['family'] == 'neural_ensemble':
                cfg = nn_lookup.get(config)
                require(cfg is not None and int(epoch) in cfg['checkpoints'] + [128], 'unknown parent neural configuration')
                require(len(info.get('components', [])) == 3 and {c['seed'] for c in info['components']} == set(cfg['seeds']), 'parent neural seeds incomplete')
    require(selection.get('status') == 'complete' and selection.get('scope') == 'inner-selection-only'
            and selection.get('outer_metrics_emitted') is False and selection.get('bank_scope') == 'complete_base_bank', 'inner-only unified selection required')
    require(selection.get('sealed_bank_sha256') == bank_hash and selection.get('sealed_bank') == bank, 'selection belongs to another bank')
    require(selection.get('protocol_sha256') == binding['parent_protocol_sha256']
            and selection.get('manifest_sha256') == binding['parent_manifest_sha256'], 'selection parent binding mismatch')
    branches = selection.get('branches', {})
    require(set(branches) in ({'0', '1', '2'}, {'0', '1', '2', 'final'}), 'selection branch population incomplete')
    union = {}
    def admitted(ident, branch):
        require(ident in bank['scores'], 'missing dependency/candidate')
        require(ident in base or ident in bank.get('admissions', {}).get(branch, []), 'wrong branch candidate/dependency')
        if ident in expected:
            require(branch in expected[ident]['origins'], 'wrong supervision originating branch')
    for branch, decision in branches.items():
        require(str(decision.get('branch')) == branch, 'selection branch identity mismatch')
        finalists = decision.get('admission_proposals', {}).get('full_pixel_finalists')
        require(isinstance(finalists, list) and finalists and len(finalists) == len(set(finalists)) and BASELINE+'/global' in finalists, 'baseline/finalist population missing')
        ranked = {r['candidate_id']: r for r in decision.get('ranking', [])}
        require(len(ranked) == len(decision.get('ranking', [])), 'duplicate ranking candidate')
        for candidate in finalists:
            require(isinstance(candidate, str) and candidate.count('/') == 1, 'invalid finalist identity')
            ident, policy = candidate.split('/')
            admitted(ident, branch)
            row = ranked.get(candidate, {})
            require(policy in p['thresholds']['policies'] and row.get('model_id') == ident and row.get('policy') == policy and row.get('feasible') is True, 'finalist not a feasible ranked candidate')
            entry = union.setdefault(ident, dict(model_id=ident, info=bank['scores'][ident], branch_admissions={}, dependency_branches=[]))
            entry['branch_admissions'].setdefault(branch, []).append(candidate)
    def visit(ident, branch, stack):
        require(ident not in stack, 'ensemble cycle')
        admitted(ident, branch)
        info = bank['scores'][ident]
        entry = union.setdefault(ident, dict(model_id=ident, info=info, branch_admissions={}, dependency_branches=[]))
        if branch not in entry['dependency_branches']:
            entry['dependency_branches'].append(branch)
        if info['family'] != 'cross_model_ensemble':
            return
        pieces = info.get('components', [])
        require(len(pieces) == 3 and len({c['model_id'] for c in pieces}) == 3, 'ensemble member population')
        weights = [c['weight'] for c in pieces]
        require(all(isinstance(w, (float, int)) and not isinstance(w, bool) and np.isfinite(w) and w > 0 for w in weights)
                and abs(sum(weights)-1.) <= 1e-12, 'ensemble weights invalid')
        for component in pieces:
            child = component['model_id']
            require(child not in stack+[ident], 'ensemble cycle')
            require(child in base, 'parent ensemble permits only its predeclared base members')
            visit(child, branch, stack+[ident])
    for ident, entry in list(union.items()):
        for branch in entry['branch_admissions']:
            visit(ident, branch, [])
    for entry in union.values():
        entry['dependency_only'] = not bool(entry['branch_admissions'])
    return union


def bound_json(root, bank, name, dependencies):
    path = path_in(root, name)
    relative = str(path.relative_to(root))
    require(relative in bank.get('sources', {}), 'JSON source absent from sealed bank: '+relative)
    digest = sha(path)
    require(digest == bank['sources'][relative], 'JSON source changed: '+relative)
    dependencies[relative] = digest
    return json.loads(path.read_text()), path


def bound_model(root, bank, name, digest, dependencies, supervision):
    path = path_in(root, name)
    relative = str(path.relative_to(root))
    require(sha(path) == digest, 'model/checkpoint source changed')
    if supervision:
        require(bank.get('model_files', {}).get(relative) == digest, 'model/checkpoint absent from sealed model_files')
    dependencies[relative] = digest
    return path


def check_scripts(root, record_binding):
    hashes = record_binding.get('script_hashes', {})
    require(hashes, 'missing training source hashes')
    for name, digest in hashes.items():
        require(sha(path_in(root/'tools', name)) == digest, 'frozen training helper changed')


def resources(entry, bank, p, f, binding, tree_admission, neural_admission, root=ROOT):
    """Return verified numeric prediction specs; never rewrite checkpoint binding."""
    info, dependencies = entry['info'], {}
    family = info['family']
    if family == 'cross_model_ensemble':
        return dict(kind='ensemble', components=info['components'], dependencies={}, supervision=False)
    epoch, config = info['checkpoint'], info['config_id']
    branches = set(entry['branch_admissions']) | set(entry['dependency_branches'])
    if family in ('tree', 'tree_extension', 'tree_extensions', 'tree_supervision'):
        supervised = family == 'tree_supervision'
        if supervised:
            cfg = next((c for c in tree_admission['configurations'] if c['id'] == config), None)
            require(cfg is not None, 'tree config not admitted')
            folder = root/f['output_dir']/'tree'/f'{config}-b{info["budget"]}'
            require(path_in(root, info['training_path']) == folder/'training.json' and path_in(root, info['prediction_path']) == folder/'predictions.json', 'tree supervision metadata path mismatch')
            training, tp = bound_json(root, bank, info['training_path'], dependencies)
            prediction, _ = bound_json(root, bank, info['prediction_path'], dependencies)
            require(training.get('status') == 'trained' and prediction.get('status') == 'complete' and training.get('config') == cfg
                    and same_binding(training.get('binding'), binding) and prediction.get('binding') == training.get('binding'), 'supervision tree training/prediction mismatch')
            require(training['binding']['admission_sha256'] == bank['supervision']['tree_admission_sha256'], 'supervision tree admission changed')
            require(training['budget'] == prediction['budget'] == info['budget'] and training['originating_branches'] == cfg['originating_branches']
                    and prediction['originating_branches'] == cfg['originating_branches'] and branches <= set(cfg['originating_branches']), 'supervision tree budget/branch mismatch')
            require(prediction['training_sha256'] == sha(tp), 'tree training receipt changed')
            score = prediction['scores'][str(epoch)]
            require(path_in(root, info['path']) == folder/score['file'] and info['sha256'] == score['sha256'], 'tree sample score binding mismatch')
            check_scripts(root, training['binding'])
        else:
            bases = {c['id']: c for c in p['tree']['configurations']}
            folder = root/p['output_dir']/('tree' if config in bases else 'tree-extensions')/config
            training, _ = bound_json(root, bank, folder/'training.json', dependencies)
            require(training['status'] == 'trained' and training['protocol_sha256'] == binding['parent_protocol_sha256']
                    and training['manifest_sha256'] == binding['parent_manifest_sha256'], 'parent tree binding mismatch')
            cfg = training['config']
            require(cfg['id'] == config and epoch in cfg['checkpoints'], 'parent tree checkpoint mismatch')
            if config in bases:
                require(cfg == bases[config], 'parent tree configuration changed')
            else:
                require(cfg['leaves'] == p['extensions']['tree']['leaves'] and branches <= set(cfg['originating_branches']), 'parent tree extension branch mismatch')
        domains = {'pooled'} if cfg['domain'] == 'pooled' else {'east', 'west'}
        require(cfg['domain'] in ('pooled', 'experts') and set(training['models']) == domains, 'tree domain/model population')
        files = {}
        for domain, meta in training['models'].items():
            path = folder/meta['file']
            if supervised:
                sealed = info['models'][domain]
                require(path_in(root, sealed['path']) == path and sealed['sha256'] == meta['sha256'], 'supervision tree model identity mismatch')
            files[domain] = bound_model(root, bank, path, meta['sha256'], dependencies, supervised)
        return dict(kind='tree', config=cfg, epoch=epoch, files=files, dependencies=dependencies, supervision=supervised)
    require(family in ('neural_ensemble', 'neural_supervision_ensemble'), 'unsupported resource family')
    supervised = family == 'neural_supervision_ensemble'
    cfg = next((c for c in p['neural']['configurations'] if c['id'] == config), None)
    require(cfg is not None and epoch in cfg['checkpoints'] + ([] if supervised else [128]), 'unknown neural parent/checkpoint')
    pieces = info['components']
    require(len(pieces) == 3 and {c['seed'] for c in pieces} == set(cfg['seeds']), 'three-seed ensemble incomplete')
    files = []
    for seed in cfg['seeds']:
        piece = next(c for c in pieces if c['seed'] == seed)
        folder = (root/f['output_dir']/'neural'/f'{config}-{info["arm"]}-s{seed}' if supervised else root/p['output_dir']/'neural'/f'{config}-s{seed}')
        prediction_name = piece['prediction_path'] if supervised else folder/f'prediction-{epoch}.json'
        require(path_in(root, prediction_name) == folder/f'prediction-{epoch}.json', 'neural prediction path mismatch')
        prediction, _ = bound_json(root, bank, prediction_name, dependencies)
        if supervised:
            require(path_in(root, piece['run_path']) == folder/'run.json' and path_in(root, piece['checkpoint_path']) == folder/f'checkpoint-{epoch}.pt', 'supervision neural run/checkpoint path mismatch')
            run, _ = bound_json(root, bank, piece['run_path'], dependencies)
            require(run['status'] == 'complete' and run['final_epoch'] == 64 and run['configuration'] == cfg
                    and run['arm'] == info['arm'] and run['seed'] == seed, 'supervision neural trajectory identity')
            require(same_binding(run.get('binding'), binding) and same_binding(prediction.get('binding'), binding), 'supervision neural binding mismatch')
            require(run['binding']['admission_sha256'] == bank['supervision']['neural_admission_sha256'], 'supervision neural admission changed')
            require(branches <= set(run['originating_branches']) and run['originating_branches'] == info['originating_branches']
                    and prediction['originating_branches'] == info['originating_branches'], 'supervision neural branch mismatch')
            check_scripts(root, run['binding'])
            require(piece['checkpoint_sha256'] == prediction['checkpoint_sha256'], 'supervision neural checkpoint digest mismatch')
        else:
            require(prediction['protocol_sha256'] == binding['parent_protocol_sha256'], 'parent neural protocol mismatch')
        sample = path_in(root, piece['path'])
        require(sample == folder/f'sample_probs-{epoch}.npy' and sha(sample) == piece['sha256'] == prediction['probabilities_sha256'], 'neural sample score changed')
        checkpoint_path = folder/f'checkpoint-{epoch}.pt'
        files.append((seed, bound_model(root, bank, checkpoint_path, prediction['checkpoint_sha256'], dependencies, supervised)))
    return dict(kind='neural', config=cfg, epoch=epoch, files=files, dependencies=dependencies, supervision=supervised,
                arm=info.get('arm'), originating_branches=info.get('originating_branches'),
                admission_sha256=bank['supervision'].get('neural_admission_sha256') if supervised else None)


def helpers(root=ROOT):
    names = ('predict_supervision_full.py', 'predict_search_full.py', 'benchmark_core.py', 'structure_models.py',
             'search_neural_models.py', 'run_search_neural.py', 'run_supervision_neural.py',
             'run_supervision_tree.py', 'prepare_supervision_cache.py', 'search_protocol_checker.py',
             'seal_supervision_bank.py', 'admit_supervision_search.py', 'search_selection.py')
    return {name: sha(root/'tools'/name) for name in names}


def load_engines(spec, binding, root=ROOT):
    if spec['kind'] == 'tree':
        import lightgbm as lgb
        return {domain: lgb.Booster(model_file=str(path)) for domain, path in spec['files'].items()}
    require(spec['kind'] == 'neural', 'ensemble dependencies must load separately')
    import torch
    from structure_models import make_model
    models = []
    for seed, path in spec['files']:
        saved = torch.load(path, weights_only=True)
        require(saved['configuration'] == spec['config'] and saved['seed'] == seed and saved['epoch'] == spec['epoch'], 'checkpoint identity mismatch')
        if spec['supervision']:
            require(same_binding(saved.get('binding'), binding) and saved['arm'] == spec['arm']
                    and saved['originating_branches'] == spec['originating_branches']
                    and saved['binding']['admission_sha256'] == spec['admission_sha256'], 'supervision checkpoint provenance mismatch')
        else:
            require(saved['binding']['protocol_sha256'] == binding['parent_protocol_sha256']
                    and saved['binding']['manifest_sha256'] == binding['parent_manifest_sha256'], 'parent checkpoint provenance mismatch')
        check_scripts(root, saved['binding'])
        model = make_model(spec['config']['architecture'], seed)
        model.load_state_dict(saved['model'])
        models.append(model.eval())
    return models


def validate_parent_preservation(bank, parent):
    require(parent.get('status') == 'sealed' and parent.get('scope') == 'complete_base_bank', 'parent bank incomplete')
    require('supervision' not in parent, 'recursive supervision banks are not declared')
    for name, info in parent['scores'].items():
        require(bank['scores'].get(name) == info, 'parent score entry was rewritten')
    for path, digest in parent.get('sources', {}).items():
        require(bank.get('sources', {}).get(path) == digest, 'parent source entry was rewritten')
    for branch, ids in parent.get('admissions', {}).items():
        require(bank.get('admissions', {}).get(branch, [])[:len(ids)] == ids, 'parent branch admission prefix changed')
    added = bank['supervision'].get('added_candidate_ids', [])
    require(len(added) == len(set(added)) and set(bank['scores']) - set(parent['scores']) == set(added), 'supervision added population mismatch')


def load_context(bank_path, selection_path, root=ROOT):
    """Verify all provenance before any model forward or label-array access."""
    pp, fp = root/'search_protocol.json', root/'search_supervision_followup.json'
    require(sha(pp) == FROZEN_PROTOCOL_SHA256 and sha(fp) == FOLLOWUP_SHA256, 'frozen protocols changed')
    p, f = json.loads(pp.read_text()), json.loads(fp.read_text())
    pm, fm = path_in(root, p['cache_dir'])/'manifest.json', path_in(root, f['cache_dir'])/'manifest.json'
    require(sha(pm) == PARENT_MANIFEST_SHA256, 'frozen parent manifest changed')
    old, new = json.loads(pm.read_text()), json.loads(fm.read_text())
    binding = dict(zip(BINDINGS, (sha(pp), sha(fp), sha(pm), sha(fm))))
    require(f['parent_protocol_sha256'] == binding['parent_protocol_sha256']
            and old['protocol_sha256'] == binding['parent_protocol_sha256']
            and new['followup_sha256'] == binding['followup_protocol_sha256']
            and new['parent_protocol_sha256'] == binding['parent_protocol_sha256']
            and new['parent_manifest_sha256'] == binding['parent_manifest_sha256'], 'manifest protocol provenance mismatch')
    bp, sp = path_in(root, bank_path), path_in(root, selection_path)
    bank, selection = json.loads(bp.read_text()), json.loads(sp.read_text())
    bh, sh = sha(bp), sha(sp)
    require(bank.get('sealer_sha256') == sha(root/'tools/seal_supervision_bank.py'), 'supervision sealer changed')
    require(selection.get('script_sha256') == sha(root/'tools/search_selection.py'), 'unified selector source changed')
    parent_path = path_in(root, bank['parent_bank_path'])
    require(sha(parent_path) == bank['parent_bank_sha256'], 'parent bank source changed')
    parent = json.loads(parent_path.read_text())
    validate_parent_preservation(bank, parent)
    for path, digest in bank.get('sources', {}).items():
        require(sha(path_in(root, path)) == digest, 'sealed JSON source changed: '+path)
    for path, digest in bank.get('model_files', {}).items():
        require(sha(path_in(root, path)) == digest, 'sealed model file changed: '+path)
    for info in bank['scores'].values():
        require(sha(path_in(root, info['path'])) == info['sha256'], 'sealed sample prediction changed')
    for path in (pp, fp, pm, fm):
        require(bank['sources'].get(str(path.relative_to(root))) == sha(path), 'protocol/manifest absent from seal sources')
    supervision = bank['supervision']
    require(supervision.get('labels_read') is False and supervision.get('outer_metrics_computed') is False, 'bank not prediction-only sealed')
    admissions, evidence = {}, {}
    for kind in ('tree', 'neural'):
        name = supervision[kind+'_admission_path']
        admission, path = bound_json(root, bank, name, evidence)
        require(sha(path) == supervision[kind+'_admission_sha256'] and admission.get('status') == 'admitted'
                and admission.get('outer_scores_read') is False and same_binding(admission, binding), 'supervision admission changed')
        require(admission.get('script_sha256') == sha(root/'tools/admit_supervision_search.py'), 'admission generator changed')
        source, path = bound_json(root, bank, admission['selection_path'], evidence)
        require(sha(path) == admission['selection_sha256'] and source.get('status') == 'complete'
                and source.get('scope') == 'inner-selection-only' and source.get('outer_metrics_emitted') is False
                and source.get('protocol_sha256') == binding['parent_protocol_sha256']
                and source.get('manifest_sha256') == binding['parent_manifest_sha256']
                and source.get('script_sha256') == sha(root/'tools/search_selection.py'), 'admission selection source invalid')
        for cfg in admission['configurations']:
            require(set(cfg['originating_branches']) <= set(source['branches']), 'admission origin absent from source selection')
        admissions[kind] = admission
    union = plan(bank, selection, p, bh, binding, admissions['tree'], admissions['neural'])
    rows = old['dev_tiles']
    require(len(rows) == 146 and len({r['id'] for r in rows}) == 146
            and all(r['region'] in ('east', 'west') and r['fold'] in (0, 1, 2) for r in rows), 'development tile population mismatch')
    specs = {name: resources(entry, bank, p, f, binding, admissions['tree'], admissions['neural'], root)
             for name, entry in union.items()}
    return dict(bank=bank, selection=selection, p=p, f=f, binding=binding, parent_manifest=old,
                followup_manifest=new, tree_admission=admissions['tree'], neural_admission=admissions['neural'],
                bank_path=bp, selection_path=sp, bank_sha256=bh, selection_sha256=sh,
                union=union, specs=specs, helper_hashes=helpers(root), root=root)


def execute(context, plan_only=False):
    root = context['root']
    p, f = context['p'], context['f']
    union, specs, binding = context['union'], context['specs'], context['binding']
    if plan_only:
        print(json.dumps({'status': 'ready', 'inference_run': False, 'models': sorted(union),
              'admissions': {name: {'branch_admissions': e['branch_admissions'], 'dependency_only': e['dependency_only']}
                             for name, e in union.items()}}, indent=2))
        return
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = path_in(root, f['output_dir'])/'full-predictions'
    parent_output = path_in(root, p['output_dir'])/'full-predictions'
    require(output != parent_output and not output.is_relative_to(parent_output), 'refuse parent output location')
    output.mkdir(parents=True, exist_ok=True)
    index_path = output/'index.json'
    index_binding = {**binding, 'bank_sha256': context['bank_sha256'], 'selection_sha256': context['selection_sha256'],
                     'bank_path': str(context['bank_path'].relative_to(root)),
                     'selection_path': str(context['selection_path'].relative_to(root)),
                     'helper_hashes': context['helper_hashes'], 'prediction_stage': 'supervision-unified'}
    rows = context['parent_manifest']['dev_tiles']
    cache = path_in(root, p['cache_dir'])
    with (output/'.compute.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if index_path.exists():
            old_index = json.loads(index_path.read_text())
            require(old_index.get('status') == 'complete' and all(old_index.get(k) == v for k, v in index_binding.items()), 'existing index provenance differs')
        for name in topological_models(union):
            spec, entry = specs[name], union[name]
            if spec['kind'] == 'ensemble':
                for component in spec['components']:
                    folder = output/component['model_id']
                    for filename in ('scores.npy', 'receipt.json'):
                        path = folder/filename
                        spec['dependencies'][str(path.relative_to(root))] = sha(path)
            receipt_binding = {**index_binding, 'model_id': name, 'model_dependencies': spec['dependencies'],
                'branch_admissions': entry['branch_admissions'], 'dependency_branches': entry['dependency_branches'],
                'dependency_only': entry['dependency_only'], 'tile_ids': [r['id'] for r in rows],
                'domain': 'input_mask', 'threads': 4}
            folder = output/name
            if reusable(folder, receipt_binding):
                print(json.dumps({'model_id': name, 'status': 'reused'}), flush=True)
                continue
            engines = ({c['model_id']: np.load(output/c['model_id']/'scores.npy', mmap_mode='r', allow_pickle=False)
                        for c in spec['components']} if spec['kind'] == 'ensemble' else load_engines(spec, binding, root))
            folder.mkdir(exist_ok=False)
            temporary = folder/'scores.tmp.npy'
            array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(146, 256, 256))
            begun = time.perf_counter()
            for i, row in enumerate(rows):
                name_in_cache = f'devtiles/{row["id"]}.npz'
                path = cache/name_in_cache
                require(sha(path) == context['parent_manifest']['files'][name_in_cache], 'cached input archive changed')
                with np.load(path, allow_pickle=False) as archive:
                    x, mask = archive['x'], archive['input_mask']
                require(x.shape == (5, 256, 256) and x.dtype == np.float32 and np.isfinite(x).all()
                        and mask.shape == (256, 256) and mask.dtype == np.bool_, 'invalid input geometry/domain')
                array[i] = predict_input(spec, engines, x, mask, row['region'], p, tile_position=i)
            array.flush()
            del array, engines
            os.replace(temporary, folder/'scores.npy')
            receipt = {'status': 'complete', 'binding': receipt_binding, 'scores_sha256': sha(folder/'scores.npy'),
                'shape': [146, 256, 256], 'dtype': 'float32', 'outside_input_mask': 'NaN',
                'labels_read': False, 'area_read': False, 'metrics_computed': False, 'seconds': time.perf_counter()-begun}
            tmp = folder/'receipt.tmp.json'
            tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
            os.replace(tmp, folder/'receipt.json')
            print(json.dumps({'model_id': name, 'status': 'complete', 'seconds': receipt['seconds']}), flush=True)
        index = {'status': 'complete', **index_binding, 'branch_admissions': {}, 'models': {}}
        for branch in context['selection']['branches']:
            index['branch_admissions'][branch] = sorted(c for e in union.values() for c in e['branch_admissions'].get(branch, []))
        for name, entry in union.items():
            folder = output/name
            rp, scores = folder/'receipt.json', folder/'scores.npy'
            receipt = json.loads(rp.read_text())
            require(receipt['status'] == 'complete' and all(receipt['binding'].get(k) == v for k, v in index_binding.items())
                    and sha(scores) == receipt['scores_sha256'], 'incomplete output at final index')
            index['models'][name] = {'scores_path': str(scores.relative_to(root)), 'scores_sha256': receipt['scores_sha256'],
                'receipt_path': str(rp.relative_to(root)), 'receipt_sha256': sha(rp), 'dependency_only': entry['dependency_only']}
        temporary = output/'index.tmp.json'
        temporary.write_text(json.dumps(index, indent=2, allow_nan=False)+'\n')
        os.replace(temporary, index_path)
        print(json.dumps({'status': 'complete', 'index': str(index_path), 'models': len(union)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    execute(load_context(args.bank, args.selection), args.plan_only)


if __name__ == '__main__':
    main()

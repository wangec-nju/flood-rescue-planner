"""Generate supervision admissions only after the complete parent study is sealed.

Reads selection rankings, provenance JSON and file hashes; never opens raw
sample labels or trains. Existing admission files are never overwritten.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from run_supervision_tree import native_parent
from search_protocol_checker import FROZEN_PROTOCOL_SHA256
from prepare_supervision_cache import FOLLOWUP_SHA256, PARENT_MANIFEST_SHA256

ROOT = Path(__file__).resolve().parents[1]
ARMS = ['dense_fixed', 'sparse_cycle', 'dense_cycle']
TREE_FAMILIES = {'tree', 'tree_base', 'tree_extension', 'tree_extensions'}
BINDINGS = ('parent_protocol_sha256', 'followup_protocol_sha256', 'parent_manifest_sha256', 'followup_manifest_sha256')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1048576), b''):
            h.update(part)
    return h.hexdigest()


def path_in(root, name):
    require(isinstance(name, (str, Path)) and str(name), 'missing source path')
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), 'source missing or outside workspace')
    return path


def read_bound(root, name, digest=None):
    path = path_in(root, name)
    if digest is not None:
        require(sha(path) == digest, 'source hash mismatch: '+str(name))
    return json.loads(path.read_text()), path


def base_candidates(p):
    return {f'{c["id"]}@{epoch}' for family in ('tree', 'neural')
            for c in p[family]['configurations'] for epoch in c['checkpoints']}


def validate_complete(selection, bank, p, tree_admission, neural_admission, binding):
    require(selection.get('status') == 'complete' and selection.get('scope') == 'inner-selection-only'
            and selection.get('outer_metrics_emitted') is False and selection.get('bank_scope') == 'complete_base_bank', 'complete inner-only selection required')
    require(selection.get('protocol_sha256') == binding['parent_protocol_sha256']
            and selection.get('manifest_sha256') == binding['parent_manifest_sha256'], 'selection parent binding mismatch')
    require(selection.get('sealed_bank') == bank, 'embedded sealed bank differs')
    require(bank.get('status') == 'sealed' and bank.get('scope') == 'complete_base_bank', 'complete sealed bank required')
    require(bank.get('protocol_sha256') == binding['parent_protocol_sha256']
            and bank.get('manifest_sha256') == binding['parent_manifest_sha256'], 'bank parent binding mismatch')
    branches = selection.get('branches', {})
    require(set(branches) in ({'0', '1', '2'}, {'0', '1', '2', 'final'}), 'missing selection branch')
    base = base_candidates(p)
    require(len(base) == 153, 'parent protocol must register exactly 153 base candidates')
    names = bank.get('expected_candidate_ids', [])
    require(len(names) == len(set(names)) and set(names) == set(bank.get('scores', {})) and base <= set(names), 'incomplete 153-candidate base bank')
    required = set(base)
    nn = {c['id']: c for c in p['neural']['configurations']}
    for kind, admission in (('tree', tree_admission), ('neural', neural_admission)):
        require(admission.get('status') == 'admitted' and admission.get('outer_scores_read') is False, 'missing extension admission')
        require(admission.get('protocol_sha256') == binding['parent_protocol_sha256']
                and admission.get('manifest_sha256') == binding['parent_manifest_sha256'], 'extension admission binding mismatch')
        mappings = admission.get('admitted_by_branch', {})
        require(set(mappings) == set(branches), 'extension admission branch coverage mismatch')
        expected_mappings = {b: set() for b in branches}
        if kind == 'tree':
            configs = admission.get('configurations', [])
            require(configs and len({c['id'] for c in configs}) == len(configs), 'empty/duplicate tree extensions')
            for cfg in configs:
                require(cfg['leaves'] == p['extensions']['tree']['leaves']
                        and cfg['checkpoints'] == p['extensions']['tree']['checkpoints'], 'tree extension budget mismatch')
                parent = native_parent(p, cfg['id'])
                require(all(cfg[k] == parent[k] for k in ('leaves', 'features', 'domain', 'negative_weight')), 'tree extension configuration mismatch')
                origins = cfg.get('originating_branches', [])
                require(origins and len(origins) == len(set(origins)) and set(origins) <= set(branches), 'invalid tree extension origins')
                ids = {f'{cfg["id"]}@{epoch}' for epoch in cfg['checkpoints']}
                required |= ids
                for branch in origins:
                    expected_mappings[branch] |= ids
        else:
            configs = admission.get('configurations', [])
            require(admission.get('allowed') is True and configs and len(configs) == len(set(configs)), 'empty/duplicate neural extension admission')
            origins = admission.get('originating_branches', {})
            require(set(origins) == set(configs), 'neural extension origins mismatch')
            for ident in configs:
                require(ident in nn and len(nn[ident]['seeds']) == 3, 'unknown neural extension configuration/seeds')
                origin = origins[ident]
                require(origin and len(origin) == len(set(origin)) and set(origin) <= set(branches), 'invalid neural extension origins')
                required.add(ident+'@128')
                for branch in origin:
                    expected_mappings[branch].add(ident+'@128')
        for branch, expected in expected_mappings.items():
            require(expected and len(mappings[branch]) == len(set(mappings[branch])) and set(mappings[branch]) == expected, 'extension admission candidate mapping mismatch')
            require(expected <= set(bank.get('admissions', {}).get(branch, [])), 'bank missing branch-specific extension admission')
    require(required <= set(names), 'complete bank missing admitted extension checkpoint, including 128')
    for ident in required:
        info = bank['scores'][ident]
        config, epoch_text = ident.rsplit('@', 1)
        epoch = int(epoch_text)
        require(info.get('config_id') == config and info.get('checkpoint') == epoch, 'bank configuration/checkpoint identity mismatch')
        if config in nn:
            require(info.get('family') == 'neural_ensemble', 'neural family mismatch')
            pieces = info.get('components', [])
            require(len(pieces) == 3 and {c['seed'] for c in pieces} == set(nn[config]['seeds']), 'missing checkpoint seed in neural bank')
        else:
            require(info.get('family') in TREE_FAMILIES, 'native tree family mismatch')
    for branch, decision in branches.items():
        require(str(decision.get('branch')) == branch, 'selection branch identity mismatch')
        ranking = decision.get('ranking', [])
        require(ranking and len({r['candidate_id'] for r in ranking}) == len(ranking), 'empty/duplicate ranking')
        ranked_models = set()
        for row in ranking:
            model, policy = row['model_id'], row['policy']
            require(model in bank['scores'] and policy in p['thresholds']['policies']
                    and row['candidate_id'] == model+'/'+policy and isinstance(row['feasible'], bool), 'ranking candidate identity mismatch')
            require(model in base or model in bank.get('admissions', {}).get(branch, []), 'ranking contains another branch extension')
            ranked_models.add(model)
        eligible = base | (required & set(bank.get('admissions', {}).get(branch, [])))
        require(eligible <= ranked_models, 'ranking omits eligible base/extension candidates')
    return required


def validate_verifications(records, binding, source_hashes, verification_sha256):
    require(set(records) == {'data', 'tree', 'neural'}, 'all three source/input verification receipts required')
    data = records['data']
    require(data.get('status') == 'passed' and data.get('cache_manifest_sha256') == binding['followup_manifest_sha256']
            and data.get('followup_sha256') == binding['followup_protocol_sha256']
            and data.get('parent_manifest_sha256') == binding['parent_manifest_sha256'], 'data verification missing/stale')
    require(data.get('source_files_verified') == 1713 and data.get('training_tiles') == 571
            and data.get('parent_prefix_points_verified') == 292352, 'source verification coverage missing')
    require(data.get('verifier_sha256') == source_hashes['verify_supervision_cache.py']
            and data.get('context_verifier_sha256') == source_hashes['verify_search_context.py'], 'data verifier source changed')
    for kind in ('tree', 'neural'):
        record = records[kind]
        require(record.get('status') == 'passed' and record.get('training_performed') is False, 'input verification missing/not read-only')
        receipt_binding = record.get('binding', {})
        require(all(receipt_binding.get(k) == binding[k] for k in BINDINGS), 'input verification binding stale')
        hashes = receipt_binding.get('script_hashes', {})
        require('run_supervision_'+kind+'.py' in hashes and 'prepare_supervision_cache.py' in hashes, 'input verifier source coverage missing')
        require(all(source_hashes.get(name) == digest for name, digest in hashes.items()), 'input verifier source changed')
        require(record.get('training_tiles') == 571, 'input tile coverage missing')
    require(records['tree']['binding'].get('cache_verification_sha256') == verification_sha256, 'tree input used another data verification')
    require(records['tree'].get('parent_prefix_points') == 292352 and records['tree'].get('development_arrays_read') is False, 'tree input verification coverage/domain')
    require(records['neural'].get('parent_patches_exact') == 1142 and records['neural'].get('parent_points_exact') == 292352
            and records['neural'].get('development_arrays_opened') is False, 'neural input verification coverage/domain')


def choose_rankings(selection, bank, p):
    """Only supplied branch rankings choose parents. Fallback never changes guard."""
    trees, neural, tree_choices, nn_choices = {}, {}, {}, {}
    nn_lookup = {c['id']: c for c in p['neural']['configurations']}
    for branch, decision in selection['branches'].items():
        ranking = decision['ranking']
        tree_rows = [r for r in ranking if r['feasible'] and bank['scores'][r['model_id']]['family'] in TREE_FAMILIES]
        require(tree_rows, 'no feasible native tree, including baseline')
        chosen = tree_rows[0]
        parent_id = chosen['model_id'].rsplit('@', 1)[0]
        parent = native_parent(p, parent_id)
        cfg = trees.setdefault(parent_id, dict(id='sup-'+parent_id, parent_config_id=parent_id,
            **{k: parent[k] for k in ('leaves', 'features', 'domain', 'negative_weight')},
            checkpoints=[100, 400, 1600, 3200], budgets=[2048, 8192, 32768], originating_branches=[]))
        cfg['originating_branches'].append(branch)
        tree_choices[branch] = {'parent_config_id': parent_id, 'selected_candidate_id': chosen['candidate_id'], 'feasible': True}
        neural_rows = [r for r in ranking if bank['scores'][r['model_id']]['family'] == 'neural_ensemble']
        require(neural_rows, 'no neural candidates for required exploration')
        feasible = [r for r in neural_rows if r['feasible']]
        chosen = feasible[0] if feasible else neural_rows[0]
        parent_id = chosen['model_id'].rsplit('@', 1)[0]
        require(parent_id in nn_lookup, 'unknown neural parent')
        parent = nn_lookup[parent_id]
        require(parent['architecture'] in ('pixel_mlp_wide', 'local_cnn', 'unet_early'), 'unknown neural architecture')
        cfg = neural.setdefault(parent_id, dict(parent_config_id=parent_id, architecture=parent['architecture'],
            arms=list(ARMS), seeds=list(parent['seeds']), originating_branches=[]))
        cfg['originating_branches'].append(branch)
        nn_choices[branch] = {'parent_config_id': parent_id, 'selected_candidate_id': chosen['candidate_id'],
            'exploration_fallback': not bool(feasible), 'selected_parent_feasible': chosen['feasible'],
            'deployment_guard_relaxed': False,
            'interpretation': 'training exploration only; deployment still requires the unchanged guard'}
    return (list(trees.values()), tree_choices), (list(neural.values()), nn_choices)


def verify_model_sources(root, bank, p, required, binding, neural_admission_hash, tree_admission_hash):
    for name, digest in bank.get('sources', {}).items():
        require(sha(path_in(root, name)) == digest, 'sealed source changed')
    for info in bank['scores'].values():
        require(sha(path_in(root, info['path'])) == info['sha256'], 'sealed candidate score changed')
    lookup = {c['id']: c for c in p['neural']['configurations']}
    base = root / p['output_dir']
    seen_tree = set()
    for ident in sorted(required):
        info = bank['scores'][ident]
        config, epoch = info['config_id'], info['checkpoint']
        if config not in lookup:
            is_base = config in {c['id'] for c in p['tree']['configurations']}
            folder = base / ('tree' if is_base else 'tree-extensions') / config
            pred_relative = str((folder/'predictions.json').relative_to(root))
            require(pred_relative in bank['sources'], 'tree checkpoint prediction receipt absent from bank')
            prediction, _ = read_bound(root, pred_relative, bank['sources'][pred_relative])
            require(prediction['status'] == 'complete' and prediction['protocol_sha256'] == binding['parent_protocol_sha256']
                    and prediction['manifest_sha256'] == binding['parent_manifest_sha256'], 'tree prediction binding mismatch')
            score = prediction['scores'][str(epoch)]
            require(path_in(root, info['path']) == path_in(folder, score['file']) and info['sha256'] == score['sha256'], 'tree checkpoint score receipt mismatch')
            require(prediction['training_sha256'] == sha(folder/'training.json'), 'tree training receipt changed')
            script = 'run_search_tree.py' if is_base else 'run_search_tree_extensions.py'
            require(prediction['script_sha256'] == sha(root/'tools'/script), 'tree prediction source changed')
            if config in seen_tree:
                continue
            seen_tree.add(config)
            relative = str((folder/'training.json').relative_to(root))
            require(relative in bank['sources'], 'tree training source absent from bank')
            training, _ = read_bound(root, relative, bank['sources'][relative])
            require(training['status'] == 'trained' and training['config']['id'] == config
                    and training['protocol_sha256'] == binding['parent_protocol_sha256']
                    and training['manifest_sha256'] == binding['parent_manifest_sha256'], 'tree training identity mismatch')
            parent = native_parent(p, config)
            require(all(training['config'][k] == parent[k] for k in ('leaves', 'features', 'domain', 'negative_weight'))
                    and training['script_sha256'] == sha(root/'tools'/script), 'tree training config/source changed')
            domains = {'pooled'} if parent['domain'] == 'pooled' else {'east', 'west'}
            require(set(training['models']) == domains, 'tree expert model missing')
            if not is_base:
                require(training['admission_sha256'] == prediction['admission_sha256'] == tree_admission_hash
                        and training['base_helper_sha256'] == sha(root/'tools/run_search_tree.py'), 'tree extension provenance changed')
            for model in training['models'].values():
                require(sha(path_in(folder, model['file'])) == model['sha256'], 'tree model changed')
            continue
        cfg = lookup[config]
        for component in info['components']:
            seed = component['seed']
            folder = base / 'neural' / f'{config}-s{seed}'
            receipt_path = folder / f'prediction-{epoch}.json'
            relative = str(receipt_path.relative_to(root))
            require(relative in bank['sources'], 'neural seed receipt absent from bank')
            receipt, _ = read_bound(root, relative, bank['sources'][relative])
            require(receipt['protocol_sha256'] == binding['parent_protocol_sha256'], 'seed prediction protocol mismatch')
            sample = path_in(root, component['path'])
            require(sample == (folder/f'sample_probs-{epoch}.npy').resolve()
                    and sha(sample) == component['sha256'] == receipt['probabilities_sha256'], 'neural seed probability changed')
            require(sha(folder/f'checkpoint-{epoch}.pt') == receipt['checkpoint_sha256'], 'neural checkpoint missing/changed')
            run_path = folder / ('run-extension.json' if epoch == 128 else 'run.json')
            run = json.loads(run_path.read_text())
            require(run['status'] == 'complete' and run['final_epoch'] == (128 if epoch == 128 else 64)
                    and run['configuration'] == cfg and run['seed'] == seed, 'neural trajectory incomplete')
            require(run['binding']['protocol_sha256'] == binding['parent_protocol_sha256']
                    and run['binding']['manifest_sha256'] == binding['parent_manifest_sha256'], 'neural trajectory data binding mismatch')
            if epoch == 128:
                require(run['binding']['extension_admission_sha256'] == neural_admission_hash, '128 trajectory admission mismatch')
            for name, digest in run['binding']['script_hashes'].items():
                require(sha(path_in(root/'tools', name)) == digest == receipt['script_hashes'][name], 'neural source changed')


def validate_extension_source(root, admission, script, binding):
    require(admission.get('script_sha256') == sha(root/'tools'/script), 'extension admission generator changed')
    source, _ = read_bound(root, admission['selection_path'], admission['selection_sha256'])
    require(source.get('status') == 'complete' and source.get('scope') == 'inner-selection-only'
            and source.get('outer_metrics_emitted') is False and source.get('protocol_sha256') == binding['parent_protocol_sha256']
            and source.get('manifest_sha256') == binding['parent_manifest_sha256'], 'extension admission source invalid')
    require(source.get('script_sha256') == sha(root/'tools/search_selection.py'), 'extension selection source script changed')


def generate(args):
    pp, fp = ROOT/'search_protocol.json', ROOT/'search_supervision_followup.json'
    p, f = json.loads(pp.read_text()), json.loads(fp.read_text())
    require(sha(pp) == FROZEN_PROTOCOL_SHA256 and sha(fp) == FOLLOWUP_SHA256
            and f['parent_protocol_sha256'] == sha(pp), 'frozen protocol fingerprints changed')
    output = ROOT/f['output_dir']
    destinations = [output/'tree-admission.json', output/'neural-admission.json']
    require(all(not path.exists() for path in destinations), 'refuse to overwrite admissions')
    parent_manifest = ROOT/p['cache_dir']/'manifest.json'
    followup_manifest = ROOT/f['cache_dir']/'manifest.json'
    binding = dict(zip(BINDINGS, (sha(pp), sha(fp), sha(parent_manifest), sha(followup_manifest))))
    require(binding['parent_manifest_sha256'] == PARENT_MANIFEST_SHA256, 'frozen parent manifest changed')
    old, new = json.loads(parent_manifest.read_text()), json.loads(followup_manifest.read_text())
    require(old['protocol_sha256'] == binding['parent_protocol_sha256'] and new['followup_sha256'] == binding['followup_protocol_sha256']
            and new['parent_manifest_sha256'] == binding['parent_manifest_sha256'], 'cache binding mismatch')
    selection_path = path_in(ROOT, args.selection)
    selection = json.loads(selection_path.read_text())
    require(selection.get('script_sha256') == sha(ROOT/'tools/search_selection.py'), 'selection script changed')
    bank_hash = selection.get('sealed_bank_sha256')
    if args.bank:
        bank_path = path_in(ROOT, args.bank)
        require(sha(bank_path) == bank_hash, 'bank source hash mismatch')
    else:
        matches = [path for path in (ROOT/p['output_dir']/'banks').glob('*.json') if sha(path) == bank_hash]
        require(len(matches) == 1, 'bank source hash must resolve uniquely; pass --bank')
        bank_path = path_in(ROOT, matches[0])
    bank = json.loads(bank_path.read_text())
    if 'sealer_sha256' in bank:
        require(bank['sealer_sha256'] == sha(ROOT/'tools/seal_search_bank.py'), 'bank sealer changed')
    base = ROOT/p['output_dir']
    tree_path, neural_path = base/'tree-extension-admission.json', base/'neural-extension-admission.json'
    tree_admission, neural_admission = json.loads(tree_path.read_text()), json.loads(neural_path.read_text())
    validate_extension_source(ROOT, tree_admission, 'admit_search_tree_extensions.py', binding)
    validate_extension_source(ROOT, neural_admission, 'run_search_neural_extensions.py', binding)
    required = validate_complete(selection, bank, p, tree_admission, neural_admission, binding)
    receipt_paths = {key: output/name for key, name in (('data', 'verification.json'), ('tree', 'tree-input-verification.json'), ('neural', 'neural-input-verification.json'))}
    require(all(path.is_file() for path in receipt_paths.values()), 'all three source/input verification receipts required')
    records = {key: json.loads(path.read_text()) for key, path in receipt_paths.items()}
    names = {'verify_supervision_cache.py', 'verify_search_context.py'} | set(new['helpers'])
    for key in ('tree', 'neural'):
        names |= set(records[key].get('binding', {}).get('script_hashes', {}))
    source_hashes = {name: sha(path_in(ROOT/'tools', name)) for name in names}
    require(all(source_hashes[name] == digest for name, digest in new['helpers'].items()), 'supervision preparation source changed')
    validate_verifications(records, binding, source_hashes, sha(receipt_paths['data']))
    verify_model_sources(ROOT, bank, p, required, binding, sha(neural_path), sha(tree_path))
    (trees, tree_choices), (neural, nn_choices) = choose_rankings(selection, bank, p)
    common = {'status': 'admitted', **binding, 'selection_path': str(selection_path.relative_to(ROOT)),
              'selection_sha256': sha(selection_path), 'bank_path': str(bank_path.relative_to(ROOT)), 'bank_sha256': bank_hash,
              'outer_scores_read': False, 'raw_development_labels_read': False, 'script_sha256': sha(Path(__file__)),
              'verification_receipts': {key: {'path': str(path.relative_to(ROOT)), 'sha256': sha(path)} for key, path in receipt_paths.items()},
              'extension_admissions': {str(path.relative_to(ROOT)): sha(path) for path in (tree_path, neural_path)},
              'source_hashes': source_hashes, 'deployment_guard_relaxed': False}
    payloads = [{**common, 'configurations': trees, 'branch_choices': tree_choices},
                {**common, 'configurations': neural, 'branch_choices': nn_choices}]
    # All validation finishes before either exclusive output creation.
    for path, payload in zip(destinations, payloads):
        with path.open('x') as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write('\n')
    print(json.dumps({'status': 'admitted', 'tree_configurations': len(trees), 'neural_configurations': len(neural),
                      'outputs': [str(p) for p in destinations], 'training_performed': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--bank', help='Optional explicit sealed bank path; otherwise resolve its hash under banks/')
    generate(parser.parse_args())


if __name__ == '__main__':
    main()

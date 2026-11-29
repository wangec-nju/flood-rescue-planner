"""Export only a verified final all-development choice to portable inference.

No real export is implied by installing this tool. OOF choices are never used as
fallbacks. The bundle requires aligned normalized inputs, not reference labels.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import predict_supervision_full as full
from verify_supervision_full import frozen_decisions

ROOT = Path(__file__).resolve().parents[1]
sha, require = full.sha, full.require

RUNTIME = '''"""Portable CPU inference. No source workspace or ground truth is required."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

def require(value, message):
    if not value:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def inside(name):
    path = (HERE/name).resolve()
    require(path.is_relative_to(HERE), 'bundle path escape')
    return path

def load_bundle():
    checksum = json.loads((HERE/'SHA256SUMS.json').read_text())
    for name, digest in checksum.items():
        require(sha(inside(name)) == digest, 'bundle checksum mismatch: '+name)
    manifest = json.loads((HERE/'manifest.json').read_text())
    require(manifest['format'] == 'search-final-portable-v1', 'unsupported bundle')
    require(set(checksum) == set(manifest['files']) | {'manifest.json'}, 'checksum inventory mismatch')
    require(all(checksum[name] == digest for name, digest in manifest['files'].items()), 'manifest inventory mismatch')
    return manifest

def threshold_probability(probability, mask, threshold):
    require(probability.dtype == np.float32 and mask.dtype == np.bool_ and probability.shape == mask.shape, 'output geometry/type')
    require(np.isfinite(probability[mask]).all() and ((probability[mask] >= 0) & (probability[mask] <= 1)).all()
            and np.isnan(probability[~mask]).all(), 'output probability domain')
    binary = np.zeros(mask.shape, dtype=bool)
    binary[mask] = probability[mask].astype(np.float64) >= float(threshold)
    return binary

def predict(manifest, x, mask, region):
    from numeric import predict_input
    require(region in ('east', 'west'), 'explicit east/west region required')
    require(x.shape == (5, 256, 256) and x.dtype == np.float32 and mask.shape == (256, 256) and mask.dtype == np.bool_, 'input shape/type')
    require(np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all() and (x[:, ~mask] == 0).all(), 'input normalization or outside-mask zero contract')
    nodes = manifest['models']
    if any(s['kind'] == 'neural' for s in nodes.values()):
        import torch
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
    scores = {}
    def visit(name):
        if name in scores:
            return scores[name]
        spec = nodes[name]
        if spec['kind'] == 'ensemble':
            engines = {c['model_id']: visit(c['model_id'])[None] for c in spec['components']}
        elif spec['kind'] == 'tree':
            import lightgbm as lgb
            engines = {domain: lgb.Booster(model_file=str(inside(path))) for domain, path in spec['files'].items()}
        else:
            import torch
            from structure_models import make_model
            engines = []
            for seed, path in spec['files']:
                model = make_model(spec['config']['architecture'], seed)
                model.load_state_dict(torch.load(inside(path), map_location='cpu', weights_only=True))
                engines.append(model.eval())
        scores[name] = predict_input(spec, engines, x, mask, region, manifest['numeric_protocol'], tile_position=0)
        return scores[name]
    probability = visit(manifest['model_id'])
    binary = threshold_probability(probability, mask, manifest['thresholds'][region])
    return probability, binary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--region', choices=('east', 'west'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'refuse output overwrite')
    manifest = load_bundle()
    with np.load(args.input, allow_pickle=False) as z:
        require(set(z.files) == {'x', 'input_mask'}, 'NPZ must contain only x and input_mask')
        x, mask = z['x'], z['input_mask']
    probability, binary = predict(manifest, x, mask, args.region)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, probability=probability, binary=binary)
    print(json.dumps({'status': 'complete', 'region': args.region, 'threshold': manifest['thresholds'][args.region], 'output': str(args.output)}))

if __name__ == '__main__':
    main()
'''

README = '''# Portable final-choice inference

This package contains the verified final all-development selected model. The
OOF score evaluates the selection procedure; it is not an independent test score
of these final weights. This export does not assert a global optimum.

Install requirements.txt in a suitable Python environment, then run:

    python infer.py --input aligned.npz --region east --output prediction.npz

Use exactly two NPZ arrays: x float32 [5,256,256], input_mask bool [256,256].
Region must explicitly be east or west; no region, band, scaling or georeferencing
is inferred. Output probability is float32 and binary is bool; outside input_mask
these are NaN and False. Thresholding uses probability.astype(float64) >= the
manifest threshold, not a float32-rounded threshold. Existing output is refused.

## Preprocessing contract, performed upstream

1. Supply an independently specified georeferenced 256x256 target grid with the
   resolution, CRS, affine alignment and tile convention of the training inputs.
   Training used reference-label grid metadata; deployment needs equivalent grid
   metadata, NOT a label raster or any ground-truth values. This tool does not
   resample rasters or infer that new grid geometry is appropriate.
2. Use the four optical source bands in their original stored order, followed by
   the single SAR source band. Do not guess RGB order, spectral identities, change
   band order, apply radiometric transformations, or normalize each tile anew.
3. Align source DN bands bilinearly to the supplied grid; align per-band validity
   masks with nearest-neighbor resampling. Validity uses finite values and explicit
   per-band nodata/footprint, not implicit GDAL alpha interpretation or labels.
   input_mask is the intersection of all five aligned per-band validities.
4. Set all five channels to zero outside input_mask. Convert DN to float32 and
   divide by 255 (no clipping). Resulting x must be finite in [0,1], with invalid
   pixels exactly zero. No ground-truth or class mask is used in local statistics.
5. Optical/SAR band semantics, units, spatial scale and region applicability must
   be confirmed by the caller. Unsupported sensors/grids are not auto-adapted.

The package is relocatable: no original workspace, cache, labels or raster files
are imported. Source paths in manifest.json are provenance strings only. Runtime
verifies SHA256SUMS.json and all manifest-listed files. These checks detect byte
changes; they are not a cryptographic signature or a trust authority.
'''


def extract(path, names, imports):
    text = path.read_text()
    tree = ast.parse(text)
    pieces = []
    for name in names:
        nodes = [node for node in tree.body if getattr(node, 'name', None) == name
                 or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
        require(len(nodes) == 1, 'frozen numeric definition missing: '+name)
        pieces.append(ast.get_source_segment(text, nodes[0]))
    body = imports+'\n\n'+'\n\n'.join(pieces)+'\n'
    return body, {'source_sha256': sha(path), 'definitions': names,
                  'extracted_definitions_sha256': hashlib.sha256('\n\n'.join(pieces).encode()).hexdigest()}


def validate_evidence(root, evaluation_path, verification_path, context):
    evaluation_path, verification_path = full.path_in(root, evaluation_path), full.path_in(root, verification_path)
    result, verified = json.loads(evaluation_path.read_text()), json.loads(verification_path.read_text())
    require(verified.get('status') == 'passed' and verified.get('scope') == 'independent-supervision-full-domain-OOF-boolean-recomputation', 'passed independent full verification required')
    require(verified.get('evaluation_path') == str(evaluation_path.relative_to(root))
            and verified.get('evaluation_sha256') == sha(evaluation_path), 'verification evaluation hash/path mismatch')
    require(verified.get('verifier_sha256') == sha(root/'tools/verify_supervision_full.py')
            and verified.get('independent_metric_helper_sha256') == sha(root/'tools/verify_search_full.py'), 'verification code changed')
    require(verified.get('verified_tiles') == 146 and verified.get('verified_outer_folds') == 3
            and verified.get('final_all_development_model_evaluated') is False, 'verification population/final interpretation mismatch')
    require(result.get('status') == 'complete' and result.get('stage') == 'supervision-unified'
            and result.get('independent_test') is False and result.get('final_branch_is_all_development_selection') is True, 'final all-development evaluation required')
    require(verified.get('binding') == context['binding'] and all(result.get(k) == v for k, v in context['binding'].items()), 'evaluation/verification protocol binding mismatch')
    index_path = full.path_in(root, result['index_path'])
    require(sha(index_path) == result['index_sha256'] == verified['index_sha256'], 'evaluation index changed')
    for key in ('bank_sha256', 'selection_sha256'):
        require(result[key] == verified[key] == context[key], 'upstream selection/bank changed')
    for filename, field in (('evaluate_supervision_full.py', 'script_sha256'), ('search_selection.py', 'selection_helper_sha256'), ('predict_supervision_full.py', 'full_predictor_sha256')):
        require(result[field] == sha(root/'tools'/filename), 'evaluation source changed')
    decisions, freeze_path = frozen_decisions(root, evaluation_path, result, context, index_path)
    require(verified['decisions_freeze_sha256'] == sha(freeze_path), 'verified decision freeze changed')
    for path in (evaluation_path, index_path, freeze_path, context['bank_path'], context['selection_path']):
        require(verified.get('files', {}).get(str(path.relative_to(root))) == sha(path), 'required evidence missing from verification files')
    require('final' in decisions and 'final' in context['selection']['branches'], 'missing final branch; OOF cannot substitute')
    choice = decisions['final']['choice']
    model, policy = choice['candidate_id'].rsplit('/', 1)
    require(choice['model_id'] == model and choice['policy'] == policy and choice.get('feasible') is True, 'invalid final choice identity/feasibility')
    require(choice['candidate_id'] in context['selection']['branches']['final']['admission_proposals']['full_pixel_finalists']
            and choice['candidate_id'] in context['union'][model]['branch_admissions'].get('final', [])
            and context['union'][model]['dependency_only'] is False, 'final model not admitted for final branch')
    thresholds = choice['refit_inner_thresholds']
    require(set(thresholds) == {'east', 'west'} and all(v in context['p']['thresholds']['grid'] for v in thresholds.values()), 'final thresholds outside frozen grid')
    require(policy in ('global', 'regional') and (policy != 'global' or thresholds['east'] == thresholds['west']), 'invalid final threshold policy')
    for dependency in closure(context['specs'], model):
        for relative, digest in context['specs'][dependency].get('dependencies', {}).items():
            require(verified['files'].get(relative) == digest and sha(full.path_in(root, relative)) == digest, 'selected dependency absent from verification or changed')
    for filename in ('predict_search_full.py', 'benchmark_core.py', 'structure_models.py'):
        require(verified['files'].get('tools/'+filename) == sha(root/'tools'/filename), 'frozen numeric source absent from verification or changed')
    return choice, {'evaluation_path': str(evaluation_path.relative_to(root)), 'evaluation_sha256': sha(evaluation_path),
        'verification_path': str(verification_path.relative_to(root)), 'verification_sha256': sha(verification_path),
        'index_sha256': sha(index_path), 'decisions_freeze_sha256': sha(freeze_path)}


def closure(specs, model):
    ordered, active = [], set()
    def visit(name):
        require(name in specs and name not in active, 'unknown/cyclic model dependency')
        if name in ordered:
            return
        active.add(name)
        spec = specs[name]
        require(spec['kind'] in ('tree', 'neural', 'ensemble'), 'unsupported export kind')
        if spec['kind'] == 'ensemble':
            parts = spec['components']
            require(len(parts) == 3 and len({c['model_id'] for c in parts}) == 3, 'three distinct ensemble members required')
            require(all(isinstance(c['weight'], (float, int)) and 0 < c['weight'] <= 1 for c in parts)
                    and abs(sum(c['weight'] for c in parts)-1) <= 1e-12, 'invalid ensemble weights')
            for component in parts:
                visit(component['model_id'])
        active.remove(name)
        ordered.append(name)
    visit(model)
    return ordered


def write_bundle(context, choice, evidence, output):
    root = context['root']
    output = Path(output).resolve()
    require(not output.exists(), 'refuse export overwrite')
    names = closure(context['specs'], choice['model_id'])
    output.mkdir(parents=True)
    has_tree = any(context['specs'][n]['kind'] == 'tree' for n in names)
    has_neural = any(context['specs'][n]['kind'] == 'neural' for n in names)
    nodes, sources = {}, {}
    for name in names:
        require('/' not in name and '\\' not in name and name not in ('.', '..'), 'unsafe model name')
        spec = context['specs'][name]
        if spec['kind'] == 'ensemble':
            nodes[name] = {'kind': 'ensemble', 'components': spec['components']}
            continue
        source_info = context['union'].get(name, {}).get('info', {})
        identity = {key: source_info[key] for key in ('family', 'parent_config_id', 'budget', 'arm', 'architecture', 'checkpoint', 'originating_branches') if key in source_info}
        if spec.get('arm') is not None:
            identity['arm'] = spec['arm']
        node = {'kind': spec['kind'], 'config': spec['config'], 'epoch': spec['epoch'],
                'supervision': spec.get('supervision', False), 'training_identity': identity,
                'files': {} if spec['kind'] == 'tree' else []}
        folder = output/'weights'/name
        folder.mkdir(parents=True)
        for relative, expected_digest in spec.get('dependencies', {}).items():
            require(sha(full.path_in(root, relative)) == expected_digest, 'model source changed before export')
        weight_paths = list(spec['files'].values()) if spec['kind'] == 'tree' else [path for _, path in spec['files']]
        require(all(spec.get('dependencies', {}).get(str(path.relative_to(root))) == sha(path) for path in weight_paths), 'weight absent from verified resources')
        # This loader checks actual parent vs supervision checkpoint bindings.
        engines = full.load_engines(spec, context['binding'], root)
        if spec['kind'] == 'tree':
            for domain, engine in engines.items():
                source = spec['files'][domain]
                require(engine.current_iteration() >= spec['epoch'] and engine.num_feature() == len(context['p']['data']['feature_columns'][spec['config']['features']]), 'tree rounds/features mismatch')
                target = folder/(domain+'.txt')
                engine.save_model(str(target), num_iteration=spec['epoch'])
                node['files'][domain] = str(target.relative_to(output))
                sources[str(target.relative_to(output))] = {'source_path': str(source.relative_to(root)), 'source_sha256': sha(source), 'transform': 'native Booster selected iteration prefix only'}
        else:
            import torch
            require(len(engines) == len(spec['files']) == 3 and len({seed for seed, _ in spec['files']}) == 3, 'three neural seeds required')
            for (seed, source), model in zip(spec['files'], engines):
                target = folder/f'seed-{seed}.pt'
                torch.save(model.state_dict(), target)
                node['files'].append([seed, str(target.relative_to(output))])
                sources[str(target.relative_to(output))] = {'source_path': str(source.relative_to(root)), 'source_sha256': sha(source), 'transform': 'validated model state_dict only; optimizer/RNG omitted'}
        nodes[name] = node
    definitions = ['require'] + (['features'] if has_tree else []) + ['predict_input']
    body, source = extract(root/'tools/predict_search_full.py', definitions, 'import numpy as np')
    (output/'numeric.py').write_text(body)
    numeric_sources = {'predict_search_full.py': source}
    if has_tree:
        body, source = extract(root/'tools/benchmark_core.py', ['local_stats'], 'import numpy as np\nfrom scipy.ndimage import uniform_filter')
        (output/'benchmark_core.py').write_text(body)
        numeric_sources['benchmark_core.py'] = source
    if has_neural:
        body, source = extract(root/'tools/structure_models.py', ['MODEL_NAMES', 'block', 'TinyUNet', 'make_model'], 'import torch\nfrom torch import nn\nfrom torch.nn import functional as F')
        (output/'structure_models.py').write_text(body)
        numeric_sources['structure_models.py'] = source
    (output/'infer.py').write_text(RUNTIME)
    (output/'README.md').write_text(README)
    packages = ['numpy'] + (['scipy', 'lightgbm'] if has_tree else []) + (['torch'] if has_neural else [])
    versions = {name: importlib.metadata.version(name) for name in packages}
    requirement_lines = (['--extra-index-url https://download.pytorch.org/whl/cpu'] if '+cpu' in versions.get('torch', '') else [])
    requirement_lines.extend(name+'=='+version for name, version in versions.items())
    (output/'requirements.txt').write_text('\n'.join(requirement_lines)+'\n')
    for name in names:
        for relative, digest in context['specs'][name].get('dependencies', {}).items():
            require(sha(full.path_in(root, relative)) == digest, 'model source changed during export')
    require(all(sha(root/'tools'/name) == record['source_sha256'] for name, record in numeric_sources.items()), 'numeric source changed during export')
    inventory = {str(path.relative_to(output)): sha(path) for path in output.rglob('*') if path.is_file()}
    manifest = {'format': 'search-final-portable-v1', 'selection_branch': 'final',
        'candidate_id': choice['candidate_id'], 'model_id': choice['model_id'], 'policy': choice['policy'],
        'thresholds': choice['refit_inner_thresholds'], 'binding': context['binding'],
        'source_evidence': evidence, 'models': nodes, 'source_weights': sources,
        'numeric_sources': numeric_sources, 'exporter_sha256': sha(Path(__file__)),
        'numeric_protocol': {'data': {key: context['p']['data'][key] for key in ('feature_columns', 'context_windows')}}, 'files': inventory, 'versions': versions,
        'input_contract': {'x': 'float32[5,256,256], normalized DN/255, optical original four-band order then SAR; zero outside input mask',
            'input_mask': 'bool[256,256], intersection of five input validity masks', 'region': 'explicit east or west', 'requires_ground_truth': False},
        'output_contract': {'probability': 'float32[256,256], NaN outside mask', 'binary': 'bool[256,256], float64(probability)>=threshold inside; False outside'},
        'independent_test': False, 'global_optimum_claimed': False}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    (output/'SHA256SUMS.json').write_text(json.dumps({**inventory, 'manifest.json': sha(output/'manifest.json')}, indent=2)+'\n')
    return manifest


def export(evaluation_path, verification_path, output, root=ROOT):
    root = Path(root).resolve()
    evaluation_path = full.path_in(root, evaluation_path)
    result = json.loads(evaluation_path.read_text())
    index = json.loads(full.path_in(root, result['index_path']).read_text())
    context = full.load_context(index['bank_path'], index['selection_path'], root=root)
    choice, evidence = validate_evidence(root, evaluation_path, verification_path, context)
    manifest = write_bundle(context, choice, evidence, output)
    return {'status': 'exported', 'output': str(Path(output).resolve()), 'candidate_id': manifest['candidate_id'],
            'manifest_sha256': sha(Path(output)/'manifest.json'), 'models': list(manifest['models'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.evaluation, args.verification, args.output), indent=2))


if __name__ == '__main__':
    main()

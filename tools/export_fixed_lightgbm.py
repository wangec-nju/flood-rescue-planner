"""Package the user-fixed LightGBM choice using inner-development evidence only.

No fitting, outer-fold certification, calibration, or model selection is performed.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import export_search_model as portable
from predict_search_full import require, sha

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'tree-l255-multiscale-experts-n2'
MODEL = CONFIG+'@1600'
CANDIDATE = MODEL+'/global'
THRESHOLDS = {'east': .72, 'west': .72}
PARENT_PROTOCOL = '421ebac55e5a1c84a27e82cb0aac19a861b1ae45d5ad5ab38f54d1b840b550b9'
PARENT_MANIFEST = 'ebf928991101245fce992b7d619476bc43385a07d6dc8bbe482d1801d8f4ef9c'
PREPROCESSOR = '8b2b434127b326c1208b03c2580f13579ba33a126c4f853c9d5cc8b8d166172a'
RUNTIME = portable.RUNTIME.replace('search-final-portable-v1', 'user-fixed-lightgbm-portable-v1')
README = '''# User-fixed LightGBM flood-score inference

Selection: tree-l255-multiscale-experts-n2@1600/global; threshold east=west=0.72.
This package follows the user's fixed selection, supported by inner-development
selection and independently checked base-model predictions at fixed coordinates.
It is NOT an independently validated outer-fold or held-out-test model. The
separate two-image receipt checks numerical portability, not predictive accuracy.
No global-optimum claim or new training is involved.

The output named `probability` is an UNCALIBRATED LightGBM score. Negative-class
weight 2 was used during training; do not interpret scores as calibrated flood
probabilities, confidence intervals or risk probabilities.

Separately, the physical semantics of attachment label 1 have NOT been confirmed:
it has not been established whether label 1 denotes all post-event water or newly
inundated area. `binary` predicts attachment label 1 only. It must not be treated
as Wpre, Wpost or verified new inundation without an independently established
label definition. This semantic limitation is distinct from score calibration.

## Install and run

Use Python 3.12 or newer and install requirements.txt in a clean environment.
The pinned numpy 2.5.5, scipy 1.18.1 and rasterio 1.5.2 packages require Python
>=3.12. This bundle was tested with Python 3.14.4 on the current Linux host;
binary compatibility and wheel availability on other platforms are not verified.
Inference requires numpy, scipy and lightgbm. The included raster preprocessor
also requires rasterio; its exact tested version is in requirements.txt.

    python infer.py --input aligned.npz --region east --output prediction.npz

Choose east or west explicitly according to the original dataset's region
semantics. These labels do NOT establish that Hengzhou (横州) belongs to either
supported model domain. New locations/sensors/grids require applicability checks
and local validation; this package does not supply a Hengzhou domain mapping.

## Input preparation without ground truth

    python prepare_search_input.py --optical optical.tif --sar sar.tif --grid grid.json --output aligned.npz

Supply four optical uint8 bands in their original stored order and one uint8 SAR
band. Supply an independently defined target grid JSON with `crs`, `width`:256,
`height`:256 and `transform` (six or nine row-major affine numbers, not GDAL's
geotransform order). CRS, units, resolution, band semantics and tile alignment
must match the intended input domain. No label raster or GT values are needed.
Raw bands are aligned bilinearly and explicit nodata/footprint validity by nearest
neighbor; implicit GDAL alpha masks do not remove otherwise valid pixels.

The NPZ must contain exactly `x` float32[5,256,256] and `input_mask` bool[256,256].
The five channels are optical bands 1..4 then SAR, stored DN divided by 255.
Every channel is zero outside the common input mask. No per-tile rescaling occurs.
45 features comprise raw5 plus mean/std for each channel at windows 3/7/15/31,
using the INPUT mask and float64 reflected local statistics. No labels or label
validity masks enter inference. Treat the 256x256 tile and reflect boundaries as
part of the reproduced training contract; changing tiling can change scores.

The package contains two native 1600-round LightGBM models. Only the requested
region's expert supplies scores. Output arrays are `probability` float32[256,256]
and `binary` bool[256,256]. Outside input_mask they are NaN and False. Inside it,
binary is `probability.astype(float64) >= 0.72`; do not round the threshold to
float32. Existing output files are refused.

Source paths in manifest.json are provenance strings, never runtime dependencies.
Checksums detect file changes but are not signatures. The runtime verifies its
inventory before prediction. This directory can be moved away from the original
workspace; no original code/cache/models or GT is required at runtime.
'''


def inside(root, name):
    root = Path(root).resolve()
    path = (root/name).resolve()
    require(path != root and root in path.parents, 'source path escapes workspace')
    return path


def metadata(path):
    return json.loads(path.read_text())


def validate_evidence(bank_path, verification_path, selection_path, root=ROOT):
    root = Path(root).resolve()
    paths = [inside(root, name) for name in (bank_path, verification_path, selection_path)]
    bp, vp, sp = paths
    bank, verified, selection = [metadata(path) for path in paths]
    pp = root/'search_protocol.json'
    p = metadata(pp)
    mp = inside(root, p['cache_dir'])/'manifest.json'
    require(sha(pp) == PARENT_PROTOCOL and sha(mp) == PARENT_MANIFEST, 'frozen protocol/cache manifest changed')
    cache = metadata(mp)
    require(bank['status'] == 'sealed' and bank['scope'] == 'complete_base_bank', 'complete sealed base bank required')
    expected = {c['id']+'@'+str(epoch) for family in ('tree', 'neural') for c in p[family]['configurations'] for epoch in c['checkpoints']}
    require(set(bank['scores']) == set(bank['expected_candidate_ids']) == expected and len(bank['expected_candidate_ids']) == len(expected) == 153, 'not exact original complete base population')
    require(bank['protocol_sha256'] == PARENT_PROTOCOL and bank['manifest_sha256'] == PARENT_MANIFEST, 'base bank binding mismatch')
    require(verified['status'] == 'passed' and verified['scope'] == 'all-sealed-base-candidates-fixed-point-prediction-check'
            and verified['bank_sha256'] == sha(bp) and inside(root, verified['bank_path']) == bp
            and verified['protocol_sha256'] == PARENT_PROTOCOL and verified['manifest_sha256'] == PARENT_MANIFEST
            and verified['candidate_count'] == 153 and verified['outer_metrics_computed'] is False, 'wrong independent base verification')
    require(verified['verifier_sha256'] == sha(root/'tools/verify_search_predictions.py'), 'base verifier changed')
    require(selection['status'] == 'complete' and selection['scope'] == 'inner-selection-only'
            and selection['outer_metrics_emitted'] is False and selection['protocol_sha256'] == PARENT_PROTOCOL
            and selection['manifest_sha256'] == PARENT_MANIFEST and selection['sealed_bank_sha256'] == sha(bp)
            and selection['sealed_bank'] == bank, 'source selection binding mismatch')
    rows = [r for r in selection['branches']['final']['ranking'] if r['candidate_id'] == CANDIDATE]
    require(len(rows) == 1 and rows[0]['feasible'] is True and rows[0]['model_id'] == MODEL
            and rows[0]['policy'] == 'global' and rows[0]['refit_inner_thresholds'] == THRESHOLDS, 'fixed choice/threshold not supported by source selection')
    info = bank['scores'][MODEL]
    require(info['family'] == 'tree' and info['config_id'] == CONFIG and info['checkpoint'] == 1600, 'fixed model identity mismatch')
    folder = inside(root, p['output_dir'])/'tree'/CONFIG
    trainpath, predpath = folder/'training.json', folder/'predictions.json'
    evidence_files = {str(path.relative_to(root)): sha(path) for path in paths+[pp, mp]}
    for path in (trainpath, predpath):
        rel = str(path.relative_to(root))
        digest = sha(path)
        require(bank['sources'].get(rel) == verified['files'].get(rel) == digest, 'training/prediction receipt not independently bound')
        evidence_files[rel] = digest
    training, predictions = metadata(trainpath), metadata(predpath)
    cfg = next(c for c in p['tree']['configurations'] if c['id'] == CONFIG)
    require(training['status'] == 'trained' and training['config'] == cfg and training['protocol_sha256'] == PARENT_PROTOCOL
            and training['manifest_sha256'] == PARENT_MANIFEST and training['source_files'] == cache['source_files'], 'training receipt/source binding mismatch')
    require(training['script_sha256'] == predictions['script_sha256'] == sha(root/'tools/run_search_tree.py'), 'training source changed')
    require(predictions['status'] == 'complete' and predictions['config_id'] == CONFIG and predictions['training_sha256'] == sha(trainpath)
            and predictions['protocol_sha256'] == PARENT_PROTOCOL and predictions['manifest_sha256'] == PARENT_MANIFEST, 'prediction receipt mismatch')
    scorepath = inside(root, info['path'])
    require(scorepath == folder/predictions['scores']['1600']['file'] and sha(scorepath) == info['sha256']
            == predictions['scores']['1600']['sha256'] == verified['files'].get(str(scorepath.relative_to(root))), 'selected source score changed')
    evidence_files[str(scorepath.relative_to(root))] = sha(scorepath)
    require(set(training['models']) == {'east', 'west'} and cfg['features'] == 'multiscale' and cfg['domain'] == 'experts', 'missing/wrong experts')
    require(p['data']['context_windows'] == [3, 7, 15, 31] and p['data']['feature_columns']['multiscale'] == list(range(45)), 'feature order changed')
    weights = {}
    for domain, record in training['models'].items():
        path = inside(root, str((folder/record['file']).relative_to(root)))
        rel = str(path.relative_to(root))
        require(record['actual_rounds'] == 1600 and sha(path) == record['sha256'] == verified['files'].get(rel), 'expert weights/rounds mismatch')
        evidence_files[rel] = sha(path)
        weights[domain] = path
    for name in ('run_search_tree.py', 'verify_search_predictions.py', 'predict_search_full.py', 'benchmark_core.py', 'export_search_model.py', 'prepare_search_input.py'):
        evidence_files['tools/'+name] = sha(root/'tools'/name)
    require(evidence_files['tools/prepare_search_input.py'] == PREPROCESSOR, 'verified raw preprocessor changed')
    return dict(root=root, p=p, config=cfg, weights=weights, choice=rows[0], evidence_files=evidence_files,
                binding={'parent_protocol_sha256': PARENT_PROTOCOL, 'parent_manifest_sha256': PARENT_MANIFEST,
                         'base_bank_sha256': sha(bp), 'base_verification_sha256': sha(vp), 'source_selection_sha256': sha(sp)})


def write_package(context, output):
    import lightgbm as lgb
    root, output = context['root'], Path(output).resolve()
    require(not output.exists(), 'refuse package overwrite')
    for relative, digest in context['evidence_files'].items():
        require(sha(inside(root, relative)) == digest, 'source changed before packaging')
    output.mkdir(parents=True)
    (output/'weights').mkdir()
    files, sources = {}, {}
    for domain in ('east', 'west'):
        source = context['weights'][domain]
        engine = lgb.Booster(model_file=str(source))
        require(engine.current_iteration() == 1600 and engine.num_feature() == 45, 'weight dimensions/rounds mismatch')
        target = output/'weights'/f'{domain}.txt'
        engine.save_model(str(target), num_iteration=1600)
        files[domain] = str(target.relative_to(output))
        sources[domain] = {'path': str(source.relative_to(root)), 'sha256': sha(source), 'rounds': 1600,
                           'transform': 'native Booster selected iteration prefix; no fitting'}
    numeric_sources = {}
    for filename, source, names, imports in [
        ('numeric.py', 'predict_search_full.py', ['require', 'features', 'predict_input'], 'import numpy as np'),
        ('benchmark_core.py', 'benchmark_core.py', ['local_stats'], 'import numpy as np\nfrom scipy.ndimage import uniform_filter')]:
        text, provenance = portable.extract(root/'tools'/source, names, imports)
        (output/filename).write_text(text)
        numeric_sources[source] = provenance
    (output/'infer.py').write_text(RUNTIME)
    (output/'README.md').write_text(README)
    shutil.copyfile(root/'tools/prepare_search_input.py', output/'prepare_search_input.py')
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'lightgbm', 'rasterio')}
    (output/'requirements.txt').write_text('\n'.join(f'{name}=={version}' for name, version in versions.items())+'\n')
    inventory = {str(path.relative_to(output)): sha(path) for path in output.rglob('*') if path.is_file()}
    manifest = dict(format='user-fixed-lightgbm-portable-v1', candidate_id=CANDIDATE, model_id=MODEL, policy='global',
        thresholds=THRESHOLDS, selection_basis='user-fixed-selection+inner-development evidence',
        independent_outer_validation=False, independent_test=False, global_optimum_claimed=False, scores_calibrated=False,
        label_1_semantics_confirmed=False,
        binary_semantics='Prediction of attachment label 1 only; all post-event water versus new inundation not verified; not Wpre/Wpost or verified new inundation',
        python_compatibility={'minimum': '3.12', 'tested': '3.14.4', 'tested_platform': 'current Linux host', 'other_platform_binaries_verified': False},
        binding=context['binding'], source_evidence_files=context['evidence_files'], source_inner_choice=context['choice'],
        models={MODEL: {'kind': 'tree', 'config': context['config'], 'epoch': 1600, 'files': files}},
        source_weights=sources, numeric_sources=numeric_sources, exporter_sha256=sha(Path(__file__)),
        numeric_protocol={'data': {key: context['p']['data'][key] for key in ('context_windows', 'feature_columns')}},
        files=inventory, versions=versions, ground_truth_required=False,
        region_contract='Explicit original east/west domain; no automatic Hengzhou mapping or new-area validity claim',
        output_contract='uncalibrated float32 score; NaN invalid; boolean float64(score)>=0.72; False invalid')
    for relative, digest in context['evidence_files'].items():
        require(sha(inside(root, relative)) == digest, 'source changed during packaging')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    (output/'SHA256SUMS.json').write_text(json.dumps({**inventory, 'manifest.json': sha(output/'manifest.json')}, indent=2)+'\n')
    return manifest


def export(bank, verification, selection, output, root=ROOT):
    return write_package(validate_evidence(bank, verification, selection, root), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('bank', 'verification', 'selection', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    result = export(args.bank, args.verification, args.selection, args.output)
    print(json.dumps({'status': 'exported', 'candidate_id': result['candidate_id'], 'thresholds': result['thresholds'],
        'manifest_sha256': sha(args.output/'manifest.json'), 'independent_outer_validation': False}, indent=2))

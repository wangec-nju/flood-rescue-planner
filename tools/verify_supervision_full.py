"""Independent full-domain OOF arithmetic and provenance check for supervision.

Only independent boolean confusion and metric functions are reused from the old
verifier. No evaluator/selector counting, metric or threshold-selection routine
is called. The all-development final choice is never used for OOF arithmetic.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import predict_supervision_full as full
from search_protocol_checker import ROOT, require, sha, checked_path, validate_digest
from verify_search_full import direct_confusion, independent_metrics, compare_metrics, BASELINE


def decision_digest(decisions):
    return hashlib.sha256(json.dumps(decisions, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_index(context, index_path, files):
    root, union, specs = context['root'], context['union'], context['specs']
    output = checked_path(root, context['f']['output_dir'])/'full-predictions'
    require(index_path == output/'index.json', 'wrong supervision full index location')
    index = json.loads(index_path.read_text())
    common = dict(context['binding'], bank_sha256=context['bank_sha256'], selection_sha256=context['selection_sha256'],
        bank_path=str(context['bank_path'].relative_to(root)), selection_path=str(context['selection_path'].relative_to(root)),
        helper_hashes=context['helper_hashes'], prediction_stage='supervision-unified')
    require(index['status'] == 'complete' and all(index.get(k) == v for k,v in common.items()), 'index binding mismatch')
    admissions = {b: sorted(r['admission_proposals']['full_pixel_finalists']) for b,r in context['selection']['branches'].items()}
    require(index['branch_admissions'] == admissions and set(index['models']) == set(union), 'index branch/model population mismatch')
    rows = context['parent_manifest']['dev_tiles']
    require(len(rows) == 146 and len({r['id'] for r in rows}) == 146, 'development tile population mismatch')
    for name, digest in context['helper_hashes'].items():
        path = checked_path(root/'tools', name)
        validate_digest(sha(path), digest, 'prediction helper')
        files[str(path.relative_to(root))] = digest
    arrays = {}
    for name, info in index['models'].items():
        folder = output/name
        sp, rp = checked_path(root, info['scores_path']), checked_path(root, info['receipt_path'])
        require(sp == folder/'scores.npy' and rp == folder/'receipt.json', 'full prediction model/path mismatch')
        for path, digest in ((sp,info['scores_sha256']), (rp,info['receipt_sha256'])):
            validate_digest(sha(path), digest, 'full prediction artifact')
            files[str(path.relative_to(root))] = digest
        receipt = json.loads(rp.read_text())
        require(receipt['status'] == 'complete' and receipt['scores_sha256'] == info['scores_sha256'] and
                receipt['shape'] == [146,256,256] and receipt['dtype'] == 'float32' and receipt['outside_input_mask'] == 'NaN' and
                receipt['labels_read'] is False and receipt['area_read'] is False and receipt['metrics_computed'] is False,
                'full prediction receipt domain/role mismatch')
        binding = receipt['binding']
        require(all(binding.get(k) == v for k,v in common.items()) and binding['model_id'] == name and
                binding['tile_ids'] == [r['id'] for r in rows] and binding['domain'] == 'input_mask' and binding['threads'] == 4,
                'full prediction receipt provenance mismatch')
        for field in ('branch_admissions','dependency_branches','dependency_only'):
            require(binding[field] == union[name][field], 'receipt branch/dependency ownership mismatch')
        require(info['dependency_only'] == union[name]['dependency_only'], 'dependency-only promoted to finalist')
        dependencies = dict(specs[name]['dependencies'])
        if specs[name]['kind'] == 'ensemble':
            for component in specs[name]['components']:
                member = index['models'][component['model_id']]
                dependencies[member['scores_path']] = member['scores_sha256']
                dependencies[member['receipt_path']] = member['receipt_sha256']
        require(binding['model_dependencies'] == dependencies, 'full model dependency population mismatch')
        for relative, digest in dependencies.items():
            validate_digest(sha(checked_path(root, relative)), digest, 'model dependency')
            files[relative] = digest
        array = np.load(sp, mmap_mode='r', allow_pickle=False)
        require(array.shape == (146,256,256) and array.dtype == np.float32, 'full score shape/type mismatch')
        arrays[name] = array
    return index, arrays, admissions


def frozen_decisions(root, result_path, result, context, index_path):
    expected_path = result_path.with_name(result_path.stem+'-decisions-before-outer.json')
    freeze_path = checked_path(root, result['decisions_freeze_path'])
    require(freeze_path == expected_path and freeze_path.is_file(), 'real decision freeze artifact missing/wrong path')
    validate_digest(sha(freeze_path), result['decisions_freeze_sha256'], 'decision freeze artifact')
    snapshot = json.loads(freeze_path.read_text())
    decisions = result['decisions']
    digest = decision_digest(decisions)
    expected = dict(status='frozen-before-outer-evaluation', stage='supervision-unified', **context['binding'],
        index_sha256=sha(index_path), index_path=str(index_path.relative_to(root)), bank_sha256=context['bank_sha256'],
        selection_sha256=context['selection_sha256'], decisions_sha256=digest, decisions=decisions,
        script_sha256=result['script_sha256'])
    require(snapshot == expected and result['decisions_sha256_before_outer_evaluation'] == digest, 'frozen decisions/provenance changed')
    return decisions, freeze_path


def verify(root, result_path):
    root = Path(root).resolve()
    result_path = full.path_in(root, result_path)
    result = json.loads(result_path.read_text())
    require(result['status'] == 'complete' and result['stage'] == 'supervision-unified' and
            result['scope'] == 'seen-development nested full-pixel policy evaluation' and result['independent_test'] is False,
            'not a supervision seen-development evaluation')
    index_path = checked_path(root, result['index_path'])
    validate_digest(sha(index_path), result['index_sha256'], 'evaluation index')
    raw_index = json.loads(index_path.read_text())
    context = full.load_context(raw_index['bank_path'], raw_index['selection_path'], root=root)
    require(result_path.is_relative_to(checked_path(root, context['f']['output_dir'])), 'evaluation outside supervision stage')
    files = {str(result_path.relative_to(root)): sha(result_path), str(index_path.relative_to(root)): sha(index_path)}
    for key,value in context['binding'].items():
        require(result.get(key) == value, 'evaluation protocol/manifest binding mismatch')
    require(result['protocol_sha256'] == context['binding']['parent_protocol_sha256'] and
            result['manifest_sha256'] == context['binding']['parent_manifest_sha256'] and
            result['bank_sha256'] == context['bank_sha256'] and result['selection_sha256'] == context['selection_sha256'], 'evaluation upstream source mismatch')
    for name, field in (('evaluate_supervision_full.py','script_sha256'), ('search_selection.py','selection_helper_sha256'),
                        ('predict_supervision_full.py','full_predictor_sha256')):
        path = root/'tools'/name
        validate_digest(sha(path), result[field], 'evaluation helper')
        files[str(path.relative_to(root))] = result[field]
    for path, digest in ((context['bank_path'],context['bank_sha256']), (context['selection_path'],context['selection_sha256'])):
        validate_digest(sha(path), digest, 'upstream bank/selection')
        files[str(path.relative_to(root))] = digest
    for relative,digest in context['bank'].get('sources',{}).items():
        validate_digest(sha(checked_path(root,relative)),digest,'sealed source')
        files[relative] = digest
    for relative,digest in context['bank'].get('model_files',{}).items():
        validate_digest(sha(checked_path(root,relative)),digest,'sealed model/checkpoint')
        files[relative] = digest
    index, arrays, admissions = verify_index(context,index_path,files)
    decisions, freeze_path = frozen_decisions(root,result_path,result,context,index_path)
    files[str(freeze_path.relative_to(root))] = sha(freeze_path)
    require(set(decisions) == set(admissions) and {'0','1','2'} <= set(decisions), 'decision branch population mismatch')
    require(result['final_branch_is_all_development_selection'] == ('final' in decisions), 'final deployment role misdeclared')
    entries, grid = context['parent_manifest']['dev_tiles'], context['p']['thresholds']['grid']
    # Validate all frozen choices (including final), without ever assigning final
    # to an OOF tile or recomputing its deployment-selection performance.
    for branch, decision in decisions.items():
        for role in ('choice','baseline'):
            picked = decision[role]
            candidate = picked['candidate_id']
            require(candidate in admissions[branch], 'unadmitted frozen choice')
            model, policy = candidate.rsplit('/',1)
            require(picked['model_id'] == model and picked['policy'] == policy and policy in context['p']['thresholds']['policies'], 'frozen candidate identity mismatch')
            require(not context['union'][model]['dependency_only'] and candidate in context['union'][model]['branch_admissions'].get(branch,[]), 'dependency-only/cross-branch choice')
            thresholds = picked['refit_inner_thresholds']
            require(set(thresholds) == {'east','west'} and all(t in grid for t in thresholds.values()), 'frozen threshold outside grid')
            require(policy != 'global' or thresholds['east'] == thresholds['west'], 'global policy regional threshold mismatch')
            if role == 'baseline':
                require(candidate == BASELINE, 'frozen baseline identity changed')
    stored = {r['id']:r for r in result['per_tile']}
    require(result['oof_tile_count'] == 146 and result['oof_each_tile_once'] is True and len(stored) == len(result['per_tile']) == 146 and
            [r['id'] for r in result['per_tile']] == [r['id'] for r in entries], 'OOF tile coverage/order mismatch')
    selected, baseline = np.empty((146,4)), np.empty((146,4))
    largest = 0.
    cache = checked_path(root,context['p']['cache_dir'])
    for i,row in enumerate(entries):
        branch = str(row['fold'])
        require(branch in ('0','1','2'), 'final all-development choice cannot own OOF tiles')
        saved = stored[row['id']]
        require((saved['fold'],saved['region'],saved['block']) == (row['fold'],row['region'],row['block']), 'OOF tile/fold access ownership mismatch')
        relative = f'devtiles/{row["id"]}.npz'
        path = cache/relative
        digest = context['parent_manifest']['files'][relative]
        validate_digest(sha(path),digest,'evaluation valid/label/area archive')
        files[str(path.relative_to(root))] = digest
        with np.load(path,allow_pickle=False) as z:
            y,valid,area,mask = z['y'],z['valid'],z['area'],z['input_mask']
        require(valid.shape == mask.shape == (256,256) and valid.dtype == mask.dtype == np.bool_ and valid.any() and
                (~valid | mask).all(), 'evaluation mask geometry invalid')
        for array in arrays.values():
            score = array[i]
            require(np.isnan(score[~mask]).all() and np.isfinite(score[mask]).all() and
                    ((score[mask] >= 0) & (score[mask] <= 1)).all(), 'full prediction input domain mismatch')
        for role,target,field in (('choice',selected,'selected_area_confusion'), ('baseline',baseline,'baseline_area_confusion')):
            picked = decisions[branch][role]
            threshold = picked['refit_inner_thresholds'][row['region']]
            target[i] = direct_confusion(arrays[picked['model_id']][i],y,valid,area,threshold,mask)
            recorded = np.asarray(saved[field],dtype=np.float64)
            require(recorded.shape == (4,) and np.isfinite(recorded).all() and
                    np.allclose(recorded,target[i],rtol=1e-10,atol=1e-5),'per-tile boolean area confusion mismatch')
            largest = max(largest,float(np.max(np.abs(recorded-target[i]))))
            if role == 'choice':
                require(saved['candidate'] == picked['candidate_id'] and saved['threshold'] == threshold,'OOF tile uses wrong frozen candidate/threshold')
    selected_metrics, baseline_metrics = independent_metrics(selected,entries), independent_metrics(baseline,entries)
    compare_metrics(result['pooled_oof_selected'],selected_metrics,'pooled selected')
    compare_metrics(result['pooled_oof_baseline'],baseline_metrics,'pooled baseline')
    folds = {r['fold']:r for r in result['outer_folds']}
    require(set(folds) == {0,1,2} and len(result['outer_folds']) == 3,'OOF fold/final role mismatch')
    for fold in range(3):
        positions = [i for i,r in enumerate(entries) if r['fold'] == fold]
        rows = [entries[i] for i in positions]
        choice = decisions[str(fold)]['choice']
        require(folds[fold]['candidate'] == choice['candidate_id'] and folds[fold]['thresholds'] == choice['refit_inner_thresholds'],'OOF fold frozen choice mismatch')
        compare_metrics(folds[fold]['selected'],independent_metrics(selected[positions],rows),f'fold {fold} selected')
        compare_metrics(folds[fold]['baseline'],independent_metrics(baseline[positions],rows),f'fold {fold} baseline')
    for relative,digest in files.items():
        validate_digest(sha(checked_path(root,relative)),digest,'verification evidence changed')
    return dict(status='passed',scope='independent-supervision-full-domain-OOF-boolean-recomputation',
        evaluation_path=str(result_path.relative_to(root)),evaluation_sha256=sha(result_path),binding=context['binding'],
        bank_sha256=context['bank_sha256'],selection_sha256=context['selection_sha256'],index_sha256=sha(index_path),
        decisions_freeze_sha256=sha(freeze_path),verifier_sha256=sha(Path(__file__)),
        independent_metric_helper_sha256=sha(Path(__file__).with_name('verify_search_full.py')),
        verified_tiles=146,verified_outer_folds=3,verified_regions=['all','east','west'],verified_full_score_arrays=len(arrays),
        direct_decisions_per_tile=2,max_confusion_absolute_error_m2=largest,pooled_oof_selected=selected_metrics,
        pooled_oof_baseline=baseline_metrics,independent_test=False,final_all_development_model_evaluated=False,
        interpretation='Frozen outer-fold policy arithmetic verified; final all-development deployment choice excluded from OOF.',
        limitations=['Does not repeat inner model/threshold selection or prove temporal label-access order from artifacts alone.',
                     'Uses hash-bound cached valid masks, labels and geodesic area; does not reconstruct reference rasters.'],files=files)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        require(not args.output.exists(),'refuse to overwrite verification receipt')
        result=verify(ROOT,args.evaluation)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write('\n')
        print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed',error=str(exc))))
        return 1


if __name__=='__main__':
    raise SystemExit(main())

"""Paired, region-stratified spatial-block bootstrap of verified OOF area counts.

Conditions on the already selected and fitted OOF procedure. It neither retrains
nor repeats selection, creates independent test data, or establishes optimality.
"""
from pathlib import Path
import argparse
import json
import re
import numpy as np
from search_protocol_checker import ROOT, FROZEN_PROTOCOL_SHA256, require, sha, checked_path, validate_digest
from prepare_supervision_cache import FOLLOWUP_SHA256, PARENT_MANIFEST_SHA256
from verify_search_full import independent_metrics, compare_metrics

REPLICATES = 2000
DEFAULT_SEED = 20261129
BINDINGS = ('parent_protocol_sha256','followup_protocol_sha256','parent_manifest_sha256','followup_manifest_sha256')


def inside(root, path):
    path = (root/Path(path)).resolve()
    require(path.is_relative_to(root.resolve()), 'input outside workspace')
    return path


def load_verified(root, evaluation, verification, expected_receipt_sha256):
    root = Path(root).resolve()
    ep, vp = inside(root,evaluation),inside(root,verification)
    require(isinstance(expected_receipt_sha256,str) and re.fullmatch('[0-9a-f]{64}',expected_receipt_sha256), 'explicit verification SHA256 pin required')
    validate_digest(sha(vp),expected_receipt_sha256,'independent verification receipt')
    receipt = json.loads(vp.read_text())
    require(receipt['status']=='passed' and receipt['scope']=='independent-supervision-full-domain-OOF-boolean-recomputation' and
            receipt['verified_tiles']==146 and receipt['verified_outer_folds']==3 and receipt['verified_regions']==['all','east','west'] and
            receipt['independent_test'] is False and receipt['final_all_development_model_evaluated'] is False,'wrong/incomplete verification scope')
    require(ep==checked_path(root,receipt['evaluation_path']),'evaluation path differs from verified artifact')
    digest=sha(ep)
    validate_digest(digest,receipt['evaluation_sha256'],'verified evaluation')
    require(receipt['files'].get(str(ep.relative_to(root)))==digest,'evaluation absent from verification evidence')
    validate_digest(sha(root/'tools/verify_supervision_full.py'),receipt['verifier_sha256'],'independent verifier source')
    validate_digest(sha(root/'tools/verify_search_full.py'),receipt['independent_metric_helper_sha256'],'independent mathematical helper')
    result=json.loads(ep.read_text())
    require(result['status']=='complete' and result['stage']=='supervision-unified' and
            result['scope']=='seen-development nested full-pixel policy evaluation' and result['independent_test'] is False and
            result['oof_tile_count']==146 and result['oof_each_tile_once'] is True,'evaluation is not the verified OOF population')
    for key in BINDINGS:
        require(result[key]==receipt['binding'][key],'evaluation/verification protocol or manifest binding differs')
    require(result['parent_protocol_sha256']==FROZEN_PROTOCOL_SHA256 and result['followup_protocol_sha256']==FOLLOWUP_SHA256 and
            result['parent_manifest_sha256']==PARENT_MANIFEST_SHA256,'frozen study identity changed')
    for key in ('bank_sha256','selection_sha256','index_sha256','decisions_freeze_sha256'):
        require(result[key]==receipt[key],'evaluation/verification source binding differs: '+key)
    freeze=checked_path(root,result['decisions_freeze_path'])
    require(freeze.is_file(),'verified freeze artifact missing')
    validate_digest(sha(freeze),receipt['decisions_freeze_sha256'],'verified freeze artifact')
    require(receipt['files'].get(str(freeze.relative_to(root)))==receipt['decisions_freeze_sha256'],'freeze absent from verification evidence')
    for field in ('pooled_oof_selected','pooled_oof_baseline'):
        compare_metrics(result[field],receipt[field],'verified '+field)
    return result,dict(evaluation_path=str(ep.relative_to(root)),evaluation_sha256=digest,
        verification_path=str(vp.relative_to(root)),verification_sha256=expected_receipt_sha256,
        decisions_freeze_path=str(freeze.relative_to(root)),decisions_freeze_sha256=sha(freeze),binding=receipt['binding'],
        bank_sha256=receipt['bank_sha256'],selection_sha256=receipt['selection_sha256'],index_sha256=receipt['index_sha256'],
        source_check_scope='Evaluation, externally pinned verification receipt, actual freeze, verifier and math source hashes; full score/label arrays are not reopened.')


def arrays_from_tiles(tiles):
    require(len(tiles)==146 and len({r['id'] for r in tiles})==146,'expected 146 unique OOF tiles')
    require({r['fold'] for r in tiles}=={0,1,2} and {r['region'] for r in tiles}=={'east','west'},'OOF fold/region population changed')
    # Explicit area schema: pixel-confusion arrays are never accepted as substitutes.
    selected=np.asarray([r['selected_area_confusion'] for r in tiles],dtype=np.float64)
    baseline=np.asarray([r['baseline_area_confusion'] for r in tiles],dtype=np.float64)
    require(selected.shape==baseline.shape==(146,4) and np.isfinite(selected).all() and np.isfinite(baseline).all() and
            (selected>=0).all() and (baseline>=0).all(),'invalid area TP FP FN TN')
    require(np.allclose(selected[:,0]+selected[:,2],baseline[:,0]+baseline[:,2],rtol=1e-10,atol=1e-5) and
            np.allclose(selected[:,1]+selected[:,3],baseline[:,1]+baseline[:,3],rtol=1e-10,atol=1e-5),'paired models have different reference area domains')
    groups={}
    for i,row in enumerate(tiles):
        groups.setdefault(row['block'],[]).append(i)
    require(len(groups)==14,'expected the original 14 spatial blocks')
    for ids in groups.values():
        require(len({tiles[i]['region'] for i in ids})==len({tiles[i]['fold'] for i in ids})==1,'spatial block crosses region/fold ownership')
    require(sum(tiles[ids[0]]['region']=='east' for ids in groups.values())==6 and
            sum(tiles[ids[0]]['region']=='west' for ids in groups.values())==8,'expected original east6/west8 spatial blocks')
    return selected,baseline,groups


def f1_from_area(counts):
    counts=np.asarray(counts,dtype=np.float64)
    denominator=2*counts[...,0]+counts[...,1]+counts[...,2]
    return np.divide(2*counts[...,0],denominator,out=np.zeros_like(denominator),where=denominator>0)


def paired_bootstrap(tiles,seed=DEFAULT_SEED):
    require(isinstance(seed,int) and seed>=0,'seed must be a nonnegative integer')
    selected,baseline,groups=arrays_from_tiles(tiles)
    blocks=sorted(groups,key=lambda name:(tiles[groups[name][0]]['region'],str(name)))
    block_selected=np.stack([selected[groups[b]].sum(axis=0,dtype=np.float64) for b in blocks])
    block_baseline=np.stack([baseline[groups[b]].sum(axis=0,dtype=np.float64) for b in blocks])
    selected_mae=np.array([np.abs(selected[groups[b],1]-selected[groups[b],2]).sum(dtype=np.float64)/1e6 for b in blocks])
    baseline_mae=np.array([np.abs(baseline[groups[b],1]-baseline[groups[b],2]).sum(dtype=np.float64)/1e6 for b in blocks])
    sizes=np.array([len(groups[b]) for b in blocks],dtype=np.int64)
    rng=np.random.default_rng(seed)
    draws={}
    for region in ('east','west'):
        ids=np.array([j for j,b in enumerate(blocks) if tiles[groups[b][0]]['region']==region],dtype=np.int64)
        draws[region]=rng.choice(ids,size=(REPLICATES,len(ids)),replace=True)
    draws['all']=np.concatenate((draws['east'],draws['west']),axis=1)
    point_selected,point_baseline=independent_metrics(selected,tiles),independent_metrics(baseline,tiles)
    regions={}
    for region in ('all','east','west'):
        sample=draws[region]
        a,b=block_selected[sample].sum(axis=1),block_baseline[sample].sum(axis=1)
        f1_delta=f1_from_area(a)-f1_from_area(b)
        # Repeat all tiles of a sampled block and divide by resulting tile count.
        # A simple average of block MAEs would change the estimator for unequal blocks.
        tile_counts=sizes[sample].sum(axis=1)
        mae_delta=(selected_mae[sample].sum(axis=1)-baseline_mae[sample].sum(axis=1))/tile_counts
        sm,bm=point_selected[region],point_baseline[region]
        regions[region]=dict(tile_count=sm['tile_count'],block_count=sm['block_count'],selected_area_f1=sm['area_f1'],baseline_area_f1=bm['area_f1'],
            area_f1_delta=dict(estimate=sm['area_f1']-bm['area_f1'],percentile_95_interval=np.percentile(f1_delta,[2.5,97.5],method='linear').tolist(),units='fraction',improvement_direction='positive'),
            selected_tile_area_mae_km2=sm['tile_area_mae_km2'],baseline_tile_area_mae_km2=bm['tile_area_mae_km2'],
            tile_area_mae_delta_km2=dict(estimate=sm['tile_area_mae_km2']-bm['tile_area_mae_km2'],percentile_95_interval=np.percentile(mae_delta,[2.5,97.5],method='linear').tolist(),units='km2',improvement_direction='negative'),
            bootstrap_tile_count_min=int(tile_counts.min()),bootstrap_tile_count_max=int(tile_counts.max()))
    folds=[]
    for fold in (0,1,2):
        ids=[i for i,r in enumerate(tiles) if r['fold']==fold]
        rows=[tiles[i] for i in ids]
        sm,bm=independent_metrics(selected[ids],rows),independent_metrics(baseline[ids],rows)
        folds.append(dict(fold=fold,selected=sm,baseline=bm,delta={r:dict(area_f1=sm[r]['area_f1']-bm[r]['area_f1'],
            tile_area_mae_km2=sm[r]['tile_area_mae_km2']-bm[r]['tile_area_mae_km2']) for r in ('all','east','west')}))
    return dict(status='complete',scope='conditional-spatial-block-bootstrap-of-verified-OOF-area-counts',
        resampling=dict(replicates=REPLICATES,seed=seed,generator='NumPy default_rng',numpy_version=np.__version__,paired=True,
            unit='whole spatial block with all its tiles',stratification='region',east_blocks_per_replicate=6,west_blocks_per_replicate=8,
            replacement=True,confidence_interval='2.5 and 97.5 empirical percentiles, linear interpolation',
            all_region_sampling_preserves_both_regions=True,tile_mae_aggregation='sum of repeated tile absolute area biases / repeated tile count'),
        confusion_order=['TP','FP','FN','TN'],confusion_units='m2',regions=regions,outer_folds=folds,
        blocks=[dict(block=b,region=tiles[groups[b][0]]['region'],fold=tiles[groups[b][0]]['fold'],tile_count=len(groups[b])) for b in blocks],
        independent_test=False,retraining_performed=False,selection_repeated=False,
        limitations=['Intervals condition on the already selected/fitted OOF procedure and fixed OOF predictions.',
            'Resampling 14 observed spatial blocks does not restore independence after development-data reuse.',
            'Intervals do not include uncertainty from retraining, repeating model/threshold selection, or unsampled spatial domains.',
            'Three outer-fold metrics are descriptive; final all-development deployment selection is excluded.',
            'No global-optimality claim, p-value, or additional statistical-significance conclusion is made.'])


def report(root,evaluation,verification,verification_sha256,seed=DEFAULT_SEED):
    result,provenance=load_verified(root,evaluation,verification,verification_sha256)
    output=paired_bootstrap(result['per_tile'],seed)
    selected,baseline,_=arrays_from_tiles(result['per_tile'])
    compare_metrics(result['pooled_oof_selected'],independent_metrics(selected,result['per_tile']),'OOF selected arithmetic')
    compare_metrics(result['pooled_oof_baseline'],independent_metrics(baseline,result['per_tile']),'OOF baseline arithmetic')
    recorded={r['fold']:r for r in result['outer_folds']}
    require(set(recorded)=={0,1,2} and len(result['outer_folds'])==3,'outer fold population mismatch')
    for fold in output['outer_folds']:
        source=recorded[fold['fold']]
        compare_metrics(source['selected'],fold['selected'],'outer fold selected arithmetic')
        compare_metrics(source['baseline'],fold['baseline'],'outer fold baseline arithmetic')
        fold.update(candidate=source['candidate'],thresholds=source['thresholds'])
    output.update(provenance=provenance,script_sha256=sha(Path(__file__)),independent_metric_helper_sha256=sha(Path(__file__).with_name('verify_search_full.py')))
    # Bind results to exactly the bytes checked before computation.
    validate_digest(sha(inside(Path(root),evaluation)),provenance['evaluation_sha256'],'evaluation changed during bootstrap')
    validate_digest(sha(inside(Path(root),verification)),verification_sha256,'verification changed during bootstrap')
    return output


def markdown(result):
    names={'all':'全域','east':'东部','west':'西部'}
    lines=['# 已验证 OOF 的空间块配对不确定性','',
        '固定已选定 OOF 预测，按东部 6 块、西部 8 块分层进行 2,000 次配对有放回抽样。区间为经验百分位 95% 区间。',
        'F1 增量为选定模型减基线，正值表示改善；瓦片面积 MAE 增量为选定模型减基线，负值表示改善。','',
        '| 区域 | 块数 | 瓦片数 | 基线 F1 | 选定 F1 | F1 增量／区间（百分点） | 面积 MAE 增量／区间（km²） |',
        '|---|---:|---:|---:|---:|---|---|']
    for region,row in result['regions'].items():
        f,m=row['area_f1_delta'],row['tile_area_mae_delta_km2']
        lo,hi=f['percentile_95_interval'];ml,mh=m['percentile_95_interval']
        lines.append(f'| {names[region]} | {row["block_count"]} | {row["tile_count"]} | {100*row["baseline_area_f1"]:.3f}% | {100*row["selected_area_f1"]:.3f}% | {100*f["estimate"]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}] | {m["estimate"]:+.6g} [{ml:+.6g}, {mh:+.6g}] |')
    lines += ['','| 外折 | 区域 | F1 增量（百分点） | 面积 MAE 增量（km²） |','|---:|---|---:|---:|']
    for fold in result['outer_folds']:
        for region,d in fold['delta'].items():
            lines.append(f'| {fold["fold"]} | {names[region]} | {100*d["area_f1"]:+.3f} | {d["tile_area_mae_km2"]:+.6g} |')
    lines += ['','这些区间条件于既有模型、阈值选择和 OOF 预测；没有重新训练或重复选择，也没有恢复开发数据的独立性。只有 14 个已观察空间块，区间不涵盖未采样地域或重新训练的不确定性。最终全开发集部署选择不计入 OOF。',
        '',f'随机种子：{result["resampling"]["seed"]}。验证回执 SHA-256：`{result["provenance"]["verification_sha256"]}`。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--verification',type=Path,required=True)
    parser.add_argument('--verification-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--markdown',type=Path)
    parser.add_argument('--seed',type=int,default=DEFAULT_SEED)
    args=parser.parse_args()
    try:
        require(not args.output.exists() and (args.markdown is None or not args.markdown.exists()),'refuse to overwrite uncertainty output')
        require(args.markdown is None or args.markdown.resolve()!=args.output.resolve(),'JSON and Markdown output paths must differ')
        result=report(ROOT,args.evaluation,args.verification,args.verification_sha256,args.seed)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        if args.markdown is not None:
            args.markdown.parent.mkdir(parents=True,exist_ok=True)
            with args.markdown.open('x') as stream:stream.write(markdown(result))
        print(json.dumps(dict(status='complete',output=str(args.output),regions=result['regions']),indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed',error=str(exc))))
        return 1


if __name__=='__main__':
    raise SystemExit(main())

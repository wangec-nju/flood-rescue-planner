"""Full-pixel nested selection and subsequent outer evaluation, with distinct stages."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from search_protocol_checker import ROOT,FROZEN_PROTOCOL_SHA256,validate_label_access,validate_protocol,sha
import predict_search_full as full_predict
from search_selection import BASELINE,tile_threshold_counts,branch_crossfit,ranking_key,apply_thresholds,metrics

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--index',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 index_path=Path(a.index).resolve();index=json.loads(index_path.read_text());out=Path(a.output).resolve();assert not out.exists();p=json.loads((ROOT/'search_protocol.json').read_text());validate_protocol(p)
 assert index['status']=='complete' and index['protocol_sha256']==sha(ROOT/'search_protocol.json')==FROZEN_PROTOCOL_SHA256
 bank_path=Path(index['bank_path']).resolve();selection_path=Path(index['selection_path']).resolve()
 assert bank_path.is_relative_to(ROOT) and selection_path.is_relative_to(ROOT)
 bank=json.loads(bank_path.read_text());selection=json.loads(selection_path.read_text())
 assert sha(bank_path)==index['bank_sha256'] and sha(selection_path)==index['selection_sha256']
 assert bank['status']=='sealed' and bank['scope']=='complete_base_bank' and selection['status']=='complete' and selection['outer_metrics_emitted'] is False
 expected_admissions={str(k):sorted(v['admission_proposals']['full_pixel_finalists']) for k,v in selection['branches'].items()}
 assert index['branch_admissions']==expected_admissions,'full-fidelity admissions differ from inner selection'
 cache=ROOT/p['cache_dir'];mp=cache/'manifest.json';m=json.loads(mp.read_text());assert sha(mp)==index['manifest_sha256'];entries=m['dev_tiles'];grid=p['thresholds']['grid']
 assert {'0','1','2'}<=set(index['branch_admissions'])
 assert m['protocol_sha256']==index['protocol_sha256']
 union=full_predict.plan(bank,selection,p,index['bank_sha256'],index['protocol_sha256'],index['manifest_sha256'])
 assert set(index['models'])==set(union),'missing or extra full-prediction models'
 full_predict.ROOT=ROOT
 full_predict.verify_seal_files(bank)
 expected_helpers=full_predict.helpers()
 arrays={}
 for model_id,info in index['models'].items():
  path=ROOT/info['scores_path'];assert sha(path)==info['scores_sha256'];rp=ROOT/info['receipt_path'];assert sha(rp)==info['receipt_sha256'];receipt=json.loads(rp.read_text());binding=receipt['binding']
  assert receipt['status']=='complete' and receipt['scores_sha256']==info['scores_sha256'] and binding['model_id']==model_id
  for field in ('bank_sha256','selection_sha256','protocol_sha256','manifest_sha256'):assert binding[field]==index[field]
  assert binding['tile_ids']==[r['id'] for r in entries]
  for field in ('branch_admissions','dependency_only','dependency_branches'):assert binding[field]==union[model_id][field]
  assert binding['helper_hashes']==expected_helpers
  expected_dependencies=full_predict.resources(union[model_id],bank,p,index['protocol_sha256'],index['manifest_sha256'])['dependencies']
  if union[model_id]['info']['family']=='cross_model_ensemble':
   for c in union[model_id]['info']['components']:
    info_member=index['models'][c['model_id']]
    for path_key,hash_key in [('receipt_path','receipt_sha256'),('scores_path','scores_sha256')]:expected_dependencies[info_member[path_key]]=info_member[hash_key]
  assert binding['model_dependencies']==expected_dependencies
  for name,h in binding['model_dependencies'].items():assert sha(ROOT/name)==h
  for name,h in binding['helper_hashes'].items():assert sha(ROOT/'tools'/name)==h
  arr=np.load(path,mmap_mode='r',allow_pickle=False);assert arr.shape==(146,256,256) and arr.dtype==np.float32;arrays[model_id]=arr
 decisions={};counts_cache={}
 def collect(model_id,positions,branch,outer=False):
  if outer:assert branch in (0,1,2) and set(positions)=={i for i,r in enumerate(entries) if r['fold']==branch}
  else:validate_label_access(entries,branch,[entries[i]['id'] for i in positions])
  key=(model_id,tuple(positions))
  if key not in counts_cache:
   collected=[]
   for i in positions:
    file=cache/'devtiles'/f'{entries[i]["id"]}.npz';assert sha(file)==m['files'][str(file.relative_to(cache))]
    with np.load(file,allow_pickle=False) as z:
     valid=z['valid'];y=z['y'][valid];w=z['area'][valid];score=arrays[model_id][i][valid]
    collected.append(tile_threshold_counts(score[None],y[None],w[None],grid)[0])
   counts_cache[key]=np.stack(collected)
  return counts_cache[key]
 # Complete every branch's choice before opening any branch's held-out labels
 # for evaluation. The optional final branch is explicitly development selection.
 for branch_name,allowed in index['branch_admissions'].items():
  branch='final' if branch_name=='final' else int(branch_name);assert branch in (0,1,2,'final');assert BASELINE+'/global' in allowed and len(allowed)==len(set(allowed))
  positions=[i for i,r in enumerate(entries) if branch=='final' or r['fold']!=branch];rows=[entries[i] for i in positions];evaluated=[]
  for candidate_id in allowed:
   model_id,policy=candidate_id.rsplit('/',1);assert model_id in arrays
   c=collect(model_id,positions,branch);mm,transfers,refit=branch_crossfit(c,rows,entries,branch,policy,grid)
   # Complexity was fixed by the originating sample bank, never inferred from outcomes.
   bank_path=Path(index['bank_path']);bank=json.loads(bank_path.read_text());assert sha(bank_path)==index['bank_sha256']
   evaluated.append(dict(candidate_id=candidate_id,model_id=model_id,policy=policy,complexity=bank['scores'][model_id]['complexity'],metrics=mm,transfers=transfers,refit_inner_thresholds=refit))
  baseline=next(r for r in evaluated if r['candidate_id']==BASELINE+'/global');bound=baseline['metrics']['all']['area_f1']
  for r in evaluated:r['feasible']=r['metrics']['all']['area_f1']>=bound
  feasible=sorted([r for r in evaluated if r['feasible']],key=ranking_key);assert feasible
  decisions[branch_name]=dict(choice=feasible[0],baseline=baseline,ranking=sorted(evaluated,key=ranking_key),interpretation='full-pixel inner selection; final branch is all-development model fitting only')
 frozen=json.dumps(decisions,sort_keys=True,allow_nan=False).encode();decision_hash=hashlib.sha256(frozen).hexdigest()
 oof=np.empty((146,4));baseline_oof=np.empty((146,4));folds=[];per_tile=[]
 for branch in range(3):
  positions=[i for i,r in enumerate(entries) if r['fold']==branch];rows=[entries[i] for i in positions];choice=decisions[str(branch)]['choice'];reference=decisions[str(branch)]['baseline']
  result={}
  for name,decision in [('selected',choice),('baseline',reference)]:
   c=collect(decision['model_id'],positions,branch,outer=True);thresholds={r:grid.index(value) for r,value in decision['refit_inner_thresholds'].items()};taken=apply_thresholds(c,[r['region'] for r in rows],thresholds);result[name]=taken
   (oof if name=='selected' else baseline_oof)[positions]=taken
  folds.append(dict(fold=branch,candidate=choice['candidate_id'],thresholds=choice['refit_inner_thresholds'],selected=metrics(result['selected'],rows),baseline=metrics(result['baseline'],rows)))
  for j,row in enumerate(rows):per_tile.append(dict(id=row['id'],region=row['region'],block=row['block'],fold=branch,candidate=choice['candidate_id'],threshold=choice['refit_inner_thresholds'][row['region']],selected_area_confusion=result['selected'][j].tolist(),baseline_area_confusion=result['baseline'][j].tolist()))
 assert len(per_tile)==146 and len({r['id'] for r in per_tile})==146 and hashlib.sha256(json.dumps(decisions,sort_keys=True,allow_nan=False).encode()).hexdigest()==decision_hash
 result=dict(status='complete',scope='seen-development nested full-pixel policy evaluation',independent_test=False,protocol_sha256=sha(ROOT/'search_protocol.json'),manifest_sha256=sha(mp),index_sha256=sha(index_path),index_path=str(index_path.relative_to(ROOT)),script_sha256=sha(Path(__file__)),selection_helper_sha256=sha(ROOT/'tools/search_selection.py'),decisions_sha256_before_outer_evaluation=decision_hash,decisions=decisions,outer_folds=folds,pooled_oof_selected=metrics(oof,entries),pooled_oof_baseline=metrics(baseline_oof,entries),per_tile=per_tile,limitations=['Previously observed development population, not a pristine independent test.','OOF evaluates the selection procedure, not the final all-development chosen model.','Only inner-admitted full-fidelity candidates were compared.'])
 with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps(dict(status='complete',output=str(out),selected=result['pooled_oof_selected'],baseline=result['pooled_oof_baseline'])))
if __name__=='__main__':main()

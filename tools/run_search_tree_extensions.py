"""Execute admitted leaf/iteration extensions, preserving originating branches."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import lightgbm as lgb
from run_search_tree import ROOT,sha,save,inputs,check_files

def main():
 p,cache,m,ph,mh=inputs();base=ROOT/p['output_dir'];ap=base/'tree-extension-admission.json';a=json.loads(ap.read_text());ah=sha(ap)
 assert a['status']=='admitted' and a['protocol_sha256']==ph and a['manifest_sha256']==mh and a['outer_scores_read'] is False
 assert sha(ROOT/a['selection_path'])==a['selection_sha256']
 check_files(cache,m,['tree_train_features.npy','train_targets.npy','train_regions.npy','dev_features.npy'])
 train_features=np.load(cache/'tree_train_features.npy',mmap_mode='r');y=np.load(cache/'train_targets.npy',mmap_mode='r').reshape(-1);regions=np.load(cache/'train_regions.npy');dev=np.load(cache/'dev_features.npy',mmap_mode='r');dev_regions=np.array([0 if r['region']=='east' else 1 for r in m['dev_tiles']]);progress=[]
 for cfg in a['configurations']:
  assert cfg['leaves']==p['extensions']['tree']['leaves'] and cfg['checkpoints']==p['extensions']['tree']['checkpoints'] and cfg['max_rounds']==p['extensions']['tree']['max_rounds']
  assert cfg['originating_branches'] and all(cfg['id']+'@1600' in a['admitted_by_branch'][b] for b in cfg['originating_branches'])
  out=base/'tree-extensions'/cfg['id'];out.parent.mkdir(exist_ok=True)
  if out.exists():
   record=json.loads((out/'predictions.json').read_text());assert record['status']=='complete' and record['admission_sha256']==ah
   progress.append(cfg['id']);continue
  out.mkdir();start=time.perf_counter();cols=p['data']['feature_columns'][cfg['features']];xx=train_features[:,cols]
  record=dict(status='running',config=cfg,protocol_sha256=ph,manifest_sha256=mh,admission_sha256=ah,script_sha256=sha(Path(__file__)),base_helper_sha256=sha(ROOT/'tools/run_search_tree.py'),models={},training_histories={})
  save(out/'training.json',record);models={}
  for domain in (['pooled'] if cfg['domain']=='pooled' else ['east','west']):
   take=np.ones(len(y),dtype=bool) if domain=='pooled' else regions==(0 if domain=='east' else 1);x=np.asarray(xx[take],order='C');yy=np.asarray(y[take]);w=np.where(yy==1,1.,cfg['negative_weight'])
   model=lgb.LGBMClassifier(n_estimators=3200,num_leaves=511,learning_rate=p['tree']['learning_rate'],min_child_samples=p['tree']['min_child_samples'],random_state=p['tree']['seed'],n_jobs=4,deterministic=True,force_col_wise=True,verbosity=-1)
   history={};model.fit(x,yy,sample_weight=w,eval_set=[(x,yy)],eval_sample_weight=[w],callbacks=[lgb.record_evaluation(history)]);file=out/(domain+'.txt');model.booster_.save_model(str(file));models[domain]=model.booster_;record['models'][domain]=dict(file=file.name,sha256=sha(file),actual_rounds=model.booster_.current_iteration(),train_pixels=int(take.sum()));record['training_histories'][domain]=history
  record.update(status='trained',training_seconds=time.perf_counter()-start);save(out/'training.json',record)
  start=time.perf_counter();scores={}
  for checkpoint in cfg['checkpoints']:
   pred=np.empty((146,2048),dtype='float32')
   for domain,model in models.items():
    ids=np.arange(146) if domain=='pooled' else np.flatnonzero(dev_regions==(0 if domain=='east' else 1));features=np.asarray(dev[ids][:,:,cols].reshape(-1,len(cols)),order='C');pred[ids]=model.predict(features,num_iteration=checkpoint,num_threads=4).reshape(-1,2048).astype('float32')
   assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all();file=out/f'sample_probs-{checkpoint}.npy';np.save(file,pred);scores[str(checkpoint)]=dict(file=file.name,sha256=sha(file))
  save(out/'predictions.json',dict(status='complete',config_id=cfg['id'],training_sha256=sha(out/'training.json'),protocol_sha256=ph,manifest_sha256=mh,admission_sha256=ah,script_sha256=sha(Path(__file__)),scores=scores,prediction_seconds=time.perf_counter()-start,labels_read=False))
  progress.append(cfg['id']);save(base/'tree-extension-progress.json',dict(status='running',completed=progress,total=len(a['configurations']),admission_sha256=ah));print('EXTENSION COMPLETE',cfg['id'],len(progress),'/',len(a['configurations']),flush=True)
 save(base/'tree-extension-progress.json',dict(status='complete',completed=progress,total=len(a['configurations']),admission_sha256=ah))
if __name__=='__main__':main()

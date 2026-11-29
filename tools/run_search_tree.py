"""Fixed tree search: train without development arrays; predict without scoring labels."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import lightgbm as lgb
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def inputs():
 pp=ROOT/'search_protocol.json';p=json.loads(pp.read_text());cache=ROOT/p['cache_dir'];mp=cache/'manifest.json';m=json.loads(mp.read_text());assert m['protocol_sha256']==sha(pp)
 return p,cache,m,sha(pp),sha(mp)
def check_files(cache,m,names):
 for name in names:assert sha(cache/name)==m['files'][name],('changed cache',name)
def train(name):
 p,cache,m,ph,mh=inputs();cfg=next(c for c in p['tree']['configurations'] if c['id']==name);out=ROOT/p['output_dir']/'tree'/name
 assert not out.exists(),('refuse overwrite',out);out.mkdir(parents=True)
 check_files(cache,m,['tree_train_features.npy','train_targets.npy','train_regions.npy'])
 columns=p['data']['feature_columns'][cfg['features']]
 x=np.load(cache/'tree_train_features.npy',mmap_mode='r')[:,columns];y=np.load(cache/'train_targets.npy',mmap_mode='r').reshape(-1);regions=np.load(cache/'train_regions.npy')
 assert x.shape==(292352,len(columns)) and y.shape==(292352,) and np.isfinite(x).all() and np.isin(y,[0,1]).all()
 record=dict(status='running',config=cfg,protocol_sha256=ph,manifest_sha256=mh,script_sha256=sha(Path(__file__)),source_files=m['source_files'],training_seconds=0.,models={},training_histories={},lightgbm=lgb.__version__)
 save(out/'training.json',record);start=time.perf_counter()
 domains=['pooled'] if cfg['domain']=='pooled' else ['east','west']
 for domain in domains:
  take=np.ones(len(y),dtype=bool) if domain=='pooled' else regions==(0 if domain=='east' else 1)
  xx=np.asarray(x[take],order='C');yy=np.asarray(y[take]);weights=np.where(yy==1,1.,cfg['negative_weight'])
  model=lgb.LGBMClassifier(n_estimators=p['tree']['max_rounds'],num_leaves=cfg['leaves'],learning_rate=p['tree']['learning_rate'],min_child_samples=p['tree']['min_child_samples'],random_state=p['tree']['seed'],n_jobs=p['tree']['threads'],deterministic=True,force_col_wise=True,verbosity=-1)
  history={};model.fit(xx,yy,sample_weight=weights,eval_set=[(xx,yy)],eval_sample_weight=[weights],callbacks=[lgb.record_evaluation(history)])
  file=out/(domain+'.txt');model.booster_.save_model(str(file));record['models'][domain]=dict(file=file.name,sha256=sha(file),actual_rounds=model.booster_.current_iteration(),train_pixels=int(take.sum()))
  record['training_histories'][domain]=history
 record.update(status='trained',training_seconds=time.perf_counter()-start);assert sha(ROOT/'search_protocol.json')==ph
 save(out/'training.json',record);print(json.dumps({'config':name,'status':'trained','seconds':record['training_seconds']}),flush=True)
def predict(name):
 p,cache,m,ph,mh=inputs();cfg=next(c for c in p['tree']['configurations'] if c['id']==name);out=ROOT/p['output_dir']/'tree'/name;record=json.loads((out/'training.json').read_text())
 assert record['status']=='trained' and record['protocol_sha256']==ph and record['manifest_sha256']==mh and record['script_sha256']==sha(Path(__file__))
 receipt=out/'predictions.json';assert not receipt.exists()
 check_files(cache,m,['dev_features.npy'])
 columns=p['data']['feature_columns'][cfg['features']];x=np.load(cache/'dev_features.npy',mmap_mode='r');tile_regions=np.array([0 if r['region']=='east' else 1 for r in m['dev_tiles']]);n=len(tile_regions);scores={};start=time.perf_counter()
 models={}
 for domain,info in record['models'].items():assert sha(out/info['file'])==info['sha256'];models[domain]=lgb.Booster(model_file=str(out/info['file']))
 for count in cfg['checkpoints']:
  dest=out/f'sample_probs-{count}.npy';assert not dest.exists();pred=np.empty((n,2048),dtype='float32')
  for domain,model in models.items():
   ids=np.arange(n) if domain=='pooled' else np.flatnonzero(tile_regions==(0 if domain=='east' else 1))
   xx=np.asarray(x[ids][:,:,columns].reshape(-1,len(columns)),order='C');pred[ids]=model.predict(xx,num_iteration=count,num_threads=4).reshape(-1,2048).astype('float32')
  assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all();np.save(dest,pred);scores[str(count)]=dict(file=dest.name,sha256=sha(dest))
 save(receipt,dict(status='complete',config_id=name,training_sha256=sha(out/'training.json'),protocol_sha256=ph,manifest_sha256=mh,script_sha256=sha(Path(__file__)),prediction_seconds=time.perf_counter()-start,scores=scores,labels_read=False))
 print(json.dumps({'config':name,'status':'predicted','seconds':time.perf_counter()-start}),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['train','predict']);ap.add_argument('--config',required=True);a=ap.parse_args()
 (train if a.action=='train' else predict)(a.config)
if __name__=='__main__':main()

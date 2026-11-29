"""Seal admitted budget extensions or branch-specific mean ensembles as new banks."""
from pathlib import Path
import argparse,json
import numpy as np
from run_search_tree import ROOT,sha,save

def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['extensions','ensembles']);ap.add_argument('--base',required=True);ap.add_argument('--selection');a=ap.parse_args();p=json.loads((ROOT/'search_protocol.json').read_text());base=ROOT/p['output_dir'];source=Path(a.base).resolve();bank=json.loads(source.read_text());ph=sha(ROOT/'search_protocol.json');assert bank['status']=='sealed' and bank['scope']=='complete_base_bank' and bank['protocol_sha256']==ph
 target=base/'banks'/('extended.json' if a.action=='extensions' else 'ensembled.json');assert not target.exists();bank['parent_bank_path']=str(source.relative_to(ROOT));bank['parent_bank_sha256']=sha(source);bank['sealer_sha256']=sha(Path(__file__))
 def add_source(file):bank['sources'][str(file.relative_to(ROOT))]=sha(file)
 def add_score(ident,entry,branches):
  assert ident not in bank['scores'];arr=np.load(ROOT/entry['path'],mmap_mode='r');assert arr.shape==(146,2048) and arr.dtype==np.float32 and np.isfinite(arr).all() and ((arr>=0)&(arr<=1)).all()
  bank['scores'][ident]=entry;bank['expected_candidate_ids'].append(ident)
  for branch in branches:bank['admissions'][branch].append(ident)
 if a.action=='extensions':
  ta_path=base/'tree-extension-admission.json';na_path=base/'neural-extension-admission.json';ta=json.loads(ta_path.read_text());na=json.loads(na_path.read_text());assert ta['protocol_sha256']==na['protocol_sha256']==ph and ta['manifest_sha256']==na['manifest_sha256']==bank['manifest_sha256'];add_source(ta_path);add_source(na_path)
  for cfg in ta['configurations']:
   d=base/'tree-extensions'/cfg['id'];train=json.loads((d/'training.json').read_text());r=json.loads((d/'predictions.json').read_text());assert train['status']=='trained' and r['status']=='complete' and train['config']==cfg and train['admission_sha256']==r['admission_sha256']==sha(ta_path) and r['training_sha256']==sha(d/'training.json')
   add_source(d/'training.json');add_source(d/'predictions.json')
   for info in train['models'].values():assert sha(d/info['file'])==info['sha256']
   for epoch in cfg['checkpoints']:
    ident=cfg['id']+'@'+str(epoch);f=d/r['scores'][str(epoch)]['file'];assert sha(f)==r['scores'][str(epoch)]['sha256']
    add_score(ident,dict(path=str(f.relative_to(ROOT)),sha256=sha(f),complexity=cfg['leaves']*epoch*(2 if cfg['domain']=='experts' else 1),family='tree_extension',config_id=cfg['id'],checkpoint=epoch),cfg['originating_branches'])
  lookup={c['id']:c for c in p['neural']['configurations']};params={'pixel_mlp_wide':32385,'local_cnn':3073,'unet_early':29905}
  for ident0 in na['configurations']:
   cfg=lookup[ident0];pieces=[];components=[]
   for seed in cfg['seeds']:
    d=base/'neural'/f'{ident0}-s{seed}';train=json.loads((d/'run-extension.json').read_text());r=json.loads((d/'prediction-128.json').read_text());f=d/'sample_probs-128.npy';assert train['status']=='complete' and train['final_epoch']==128 and train['binding']['extension_admission_sha256']==sha(na_path) and train['binding']['protocol_sha256']==r['protocol_sha256']==ph
    assert r['checkpoint_sha256']==sha(d/'checkpoint-128.pt') and r['probabilities_sha256']==sha(f);pieces.append(np.load(f).astype('float64'));components.append(dict(seed=seed,path=str(f.relative_to(ROOT)),sha256=sha(f)));add_source(d/'run-extension.json');add_source(d/'prediction-128.json')
   ident=ident0+'@128';f=base/'ensembles'/(ident+'.npy');pred=np.mean(pieces,axis=0).astype('float32')
   if f.exists():assert np.array_equal(np.load(f),pred)
   else:
    with f.open('xb') as stream:np.save(stream,pred)
   add_score(ident,dict(path=str(f.relative_to(ROOT)),sha256=sha(f),complexity=params[cfg['architecture']]*3,family='neural_ensemble',config_id=ident0,checkpoint=128,components=components),na['originating_branches'][ident0])
 else:
  assert a.selection;selection_path=Path(a.selection).resolve();s=json.loads(selection_path.read_text());assert s['status']=='complete' and not s['outer_metrics_emitted'] and s['sealed_bank_sha256']==sha(source);add_source(selection_path)
  for branch,d in s['branches'].items():
   members=d['admission_proposals']['ensemble_members'];assert len(members)==3 and len({n.split('@')[0] for n in members})==3
   original={f'{c["id"]}@{n}' for family in ('tree','neural') for c in p[family]['configurations'] for n in c['checkpoints']};assert set(members)<=original
   ident='ensemble-b'+branch+'-top3';result=np.zeros((146,2048),dtype='float64');components=[]
   for member in members:
    info=bank['scores'][member];assert sha(ROOT/info['path'])==info['sha256'];result+=np.load(ROOT/info['path']).astype('float64')*(1./3);components.append(dict(model_id=member,weight=1./3))
   f=base/'ensembles'/(ident+'.npy');assert not f.exists()
   with f.open('xb') as stream:np.save(stream,result.astype('float32'))
   add_score(ident,dict(path=str(f.relative_to(ROOT)),sha256=sha(f),complexity=sum(bank['scores'][n]['complexity'] for n in members),family='cross_model_ensemble',components=components),[branch])
 save(target,bank);print(json.dumps({'status':'sealed','stage':a.action,'candidates':len(bank['scores']),'output':str(target)}))
if __name__=='__main__':main()

"""Seal complete predeclared score banks without consulting development labels."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def checked_scores(p):
 a=np.load(p,allow_pickle=False);assert a.shape==(146,2048) and a.dtype==np.float32 and np.isfinite(a).all() and ((a>=0)&(a<=1)).all()
 return a
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scope',choices=['tree_family','complete_base_bank'],required=True);a=ap.parse_args()
 pp=ROOT/'search_protocol.json';p=json.loads(pp.read_text());base=ROOT/p['output_dir'];mp=ROOT/p['cache_dir']/'manifest.json';ph,mh=sha(pp),sha(mp)
 bankdir=base/'banks';bankdir.mkdir(exist_ok=True);dest=bankdir/('tree-base.json' if a.scope=='tree_family' else 'complete-base.json');assert not dest.exists()
 scores={};sources={};expected=[]
 for cfg in p['tree']['configurations']:
  d=base/'tree'/cfg['id'];t=json.loads((d/'training.json').read_text());r=json.loads((d/'predictions.json').read_text())
  assert t['status']=='trained' and r['status']=='complete' and t['protocol_sha256']==r['protocol_sha256']==ph and t['manifest_sha256']==r['manifest_sha256']==mh
  assert r['training_sha256']==sha(d/'training.json') and r['script_sha256']==t['script_sha256']==sha(ROOT/'tools/run_search_tree.py')
  for info in t['models'].values():assert sha(d/info['file'])==info['sha256']
  sources[str((d/'training.json').relative_to(ROOT))]=sha(d/'training.json');sources[str((d/'predictions.json').relative_to(ROOT))]=sha(d/'predictions.json')
  for checkpoint in cfg['checkpoints']:
   ident=cfg['id']+'@'+str(checkpoint);expected.append(ident);f=d/r['scores'][str(checkpoint)]['file'];assert sha(f)==r['scores'][str(checkpoint)]['sha256'];checked_scores(f)
   scores[ident]=dict(path=str(f.relative_to(ROOT)),sha256=sha(f),complexity=cfg['leaves']*checkpoint*(2 if cfg['domain']=='experts' else 1),family='tree',config_id=cfg['id'],checkpoint=checkpoint)
 if a.scope=='complete_base_bank':
  ens=base/'ensembles';ens.mkdir(exist_ok=True)
  params={'pixel_mlp_wide':32385,'local_cnn':3073,'unet_early':29905}
  for cfg in p['neural']['configurations']:
   for checkpoint in cfg['checkpoints']:
    ident=cfg['id']+'@'+str(checkpoint);expected.append(ident);pieces=[];components=[]
    for seed in cfg['seeds']:
     d=base/'neural'/f'{cfg["id"]}-s{seed}';run=json.loads((d/'run.json').read_text());rec=json.loads((d/f'prediction-{checkpoint}.json').read_text());f=d/f'sample_probs-{checkpoint}.npy'
     assert run['status']=='complete' and run['final_epoch']==64 and run['binding']['protocol_sha256']==rec['protocol_sha256']==ph and run['binding']['manifest_sha256']==mh
     assert sha(f)==rec['probabilities_sha256'] and sha(d/f'checkpoint-{checkpoint}.pt')==rec['checkpoint_sha256']
     for name,h in run['binding']['script_hashes'].items():assert sha(ROOT/'tools'/name)==h and rec['script_hashes'][name]==h
     pieces.append(checked_scores(f).astype('float64'));components.append(dict(seed=seed,path=str(f.relative_to(ROOT)),sha256=sha(f)))
     sources[str((d/f'prediction-{checkpoint}.json').relative_to(ROOT))]=sha(d/f'prediction-{checkpoint}.json')
    pred=np.mean(pieces,axis=0).astype('float32');out=ens/(ident+'.npy')
    if out.exists():assert np.array_equal(checked_scores(out),pred),'existing ensemble disagrees'
    else:
     with out.open('xb') as stream:np.save(stream,pred,allow_pickle=False)
    scores[ident]=dict(path=str(out.relative_to(ROOT)),sha256=sha(out),complexity=params[cfg['architecture']]*len(cfg['seeds']),family='neural_ensemble',config_id=cfg['id'],checkpoint=checkpoint,components=components)
 assert len(scores)==(108 if a.scope=='tree_family' else 153)
 bank=dict(status='sealed',scope=a.scope,protocol_sha256=ph,manifest_sha256=mh,expected_candidate_ids=expected,scores=scores,admissions={'0':[],'1':[],'2':[],'final':[]},sources=sources,sealer_sha256=sha(Path(__file__)),labels_read=False,complexity_note='Tie-break surrogate only: maximum tree leaf budget times expert count, or neural parameter count times ensemble members. Not a FLOP or speed claim.')
 with dest.open('x') as f:json.dump(bank,f,indent=2);f.write('\n')
 print(json.dumps({'status':'sealed','scope':a.scope,'candidates':len(scores),'path':str(dest)}))
if __name__=='__main__':main()

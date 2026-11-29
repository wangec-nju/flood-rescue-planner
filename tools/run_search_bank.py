"""Serial frozen-bank execution. Neural slots use a disjoint fixed parity partition."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('family',choices=['tree','neural']);ap.add_argument('--worker-slot',type=int,choices=[0,1],default=0);a=ap.parse_args()
 pp=ROOT/'search_protocol.json';p=json.loads(pp.read_text());base=ROOT/p['output_dir'];ph=sha(pp)
 names=['run_search_tree.py'] if a.family=='tree' else ['run_search_neural.py','search_neural_models.py','structure_models.py']
 pinned={n:sha(ROOT/'tools'/n) for n in names};progress=base/f'{a.family}-bank-slot{a.worker_slot}.json'
 tasks=[(c,None) for c in p['tree']['configurations']] if a.family=='tree' else [(c,s) for c in p['neural']['configurations'] for s in c['seeds']]
 if a.family=='neural':tasks=[t for i,t in enumerate(tasks) if i%2==a.worker_slot]
 done=[];started=time.time()
 def flush(status,failed=None):
  tmp=Path(str(progress)+'.tmp');tmp.write_text(json.dumps(dict(status=status,family=a.family,worker_slot=a.worker_slot,total_tasks=len(tasks),completed=done,failed=failed,protocol_sha256=ph,script_hashes=pinned,elapsed_seconds=time.time()-started),indent=2)+'\n');tmp.replace(progress)
 def call(args):
  result=subprocess.run([sys.executable]+args,cwd=ROOT)
  if result.returncode:flush('failed',{'command':args,'exit_code':result.returncode});raise SystemExit(result.returncode)
 for cfg,seed in tasks:
  assert sha(pp)==ph and all(sha(ROOT/'tools'/n)==h for n,h in pinned.items()),'frozen code/protocol changed'
  ident=cfg['id'];print('BANK START',a.family,ident,seed,flush=True)
  if a.family=='tree':
   out=base/'tree'/ident;meta=out/'training.json'
   if out.exists():
    r=json.loads(meta.read_text());assert r['status']=='trained' and r['protocol_sha256']==ph and r['script_sha256']==pinned['run_search_tree.py']
   else:call(['tools/run_search_tree.py','train','--config',ident])
   if not(out/'predictions.json').exists():call(['tools/run_search_tree.py','predict','--config',ident])
   r=json.loads((out/'predictions.json').read_text());assert r['status']=='complete' and r['training_sha256']==sha(meta) and r['protocol_sha256']==ph
  else:
   out=base/'neural'/f'{ident}-s{seed}';meta=out/'run.json';common=['--config',ident,'--seed',str(seed),'--worker-slot',str(a.worker_slot)]
   if out.exists():
    r=json.loads(meta.read_text());assert r['status']=='complete' and r['final_epoch']==64 and r['binding']['protocol_sha256']==ph
    assert all(r['binding']['script_hashes'][n]==h for n,h in pinned.items())
   else:call(['tools/run_search_neural.py','train']+common)
   for epoch in cfg['checkpoints']:
    receipt=out/f'prediction-{epoch}.json'
    if not receipt.exists():call(['tools/run_search_neural.py','predict']+common+['--epoch',str(epoch)])
    r=json.loads(receipt.read_text());assert r['protocol_sha256']==ph and r['probabilities_sha256']==sha(out/f'sample_probs-{epoch}.npy')
  done.append(dict(config=ident,seed=seed,status='complete'));flush('running');print('BANK COMPLETE',len(done),'/',len(tasks),flush=True)
 flush('complete')
if __name__=='__main__':main()

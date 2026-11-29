"""Admit per-branch 128-epoch continuations and execute disjoint worker queues."""
from pathlib import Path
import argparse,json,subprocess,sys
from run_search_tree import ROOT,sha,save

def admit(selection_path):
 p=json.loads((ROOT/'search_protocol.json').read_text());source=Path(selection_path).resolve();s=json.loads(source.read_text());base=ROOT/p['output_dir'];dest=base/'neural-extension-admission.json';assert not dest.exists()
 assert s['status']=='complete' and s['bank_scope']=='complete_base_bank' and s['scope']=='inner-selection-only' and not s['outer_metrics_emitted']
 assert s['protocol_sha256']==sha(ROOT/'search_protocol.json') and s['script_sha256']==sha(ROOT/'tools/search_selection.py')
 tree_selection=json.loads((base/'tree-inner-selection.json').read_text());lookup={c['id']:c for c in p['neural']['configurations']};admitted={};origins={}
 for branch,d in s['branches'].items():
  assert d['admission_proposals']['tree_base_configurations']==tree_selection['branches'][branch]['admission_proposals']['tree_base_configurations'],'tree-only and complete-base choices must agree'
  chosen=d['admission_proposals']['neural_base_configurations'];assert set(chosen)=={'pixel_mlp_wide','local_cnn','unet_early'};admitted[branch]=[]
  for arch,ident in chosen.items():
   assert ident in lookup and lookup[ident]['architecture']==arch
   admitted[branch].append(ident+'@128');origins.setdefault(ident,[]).append(branch)
 names=[c['id'] for c in p['neural']['configurations'] if c['id'] in origins]
 save(dest,dict(allowed=True,status='admitted',protocol_sha256=s['protocol_sha256'],manifest_sha256=s['manifest_sha256'],selection_path=str(source.relative_to(ROOT)),selection_sha256=sha(source),configurations=names,branches=list(admitted),admitted_by_branch=admitted,originating_branches=origins,continuation='all 3 seeds resume optimizer at 64; another 64-epoch LR cycle',outer_scores_read=False,script_sha256=sha(Path(__file__))))
 print(json.dumps({'status':'admitted','configurations':len(names),'additional_fits':len(names)*3,'output':str(dest)}))

def run(slot):
 p=json.loads((ROOT/'search_protocol.json').read_text());base=ROOT/p['output_dir'];path=base/'neural-extension-admission.json';a=json.loads(path.read_text());ah=sha(path);assert a['allowed'] and a['protocol_sha256']==sha(ROOT/'search_protocol.json') and sha(ROOT/a['selection_path'])==a['selection_sha256']
 lookup={c['id']:c for c in p['neural']['configurations']};tasks=[(ident,seed) for ident in a['configurations'] for seed in lookup[ident]['seeds']];tasks=[t for i,t in enumerate(tasks) if i%2==slot];done=[]
 for ident,seed in tasks:
  out=base/'neural'/f'{ident}-s{seed}';common=['--config',ident,'--seed',str(seed),'--worker-slot',str(slot)];meta=out/'run-extension.json'
  if meta.exists():
   r=json.loads(meta.read_text());assert r['status']=='complete' and r['final_epoch']==128 and r['binding']['extension_admission_sha256']==ah
  else:
   command=[sys.executable,'tools/run_search_neural.py','train']+common+['--extend-admission',str(path)];subprocess.run(command,cwd=ROOT,check=True)
  receipt=out/'prediction-128.json'
  if not receipt.exists():subprocess.run([sys.executable,'tools/run_search_neural.py','predict']+common+['--epoch','128'],cwd=ROOT,check=True)
  r=json.loads(receipt.read_text());assert r['probabilities_sha256']==sha(out/'sample_probs-128.npy') and r['checkpoint_sha256']==sha(out/'checkpoint-128.pt')
  done.append(dict(config=ident,seed=seed));save(base/f'neural-extension-slot{slot}.json',dict(status='running',completed=done,total_tasks=len(tasks),admission_sha256=ah));print('NEURAL EXTENSION COMPLETE',ident,seed,len(done),'/',len(tasks),flush=True)
 save(base/f'neural-extension-slot{slot}.json',dict(status='complete',completed=done,total_tasks=len(tasks),admission_sha256=ah))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['admit','run']);ap.add_argument('--selection');ap.add_argument('--worker-slot',type=int,choices=[0,1],default=0);args=ap.parse_args()
 if args.action=='admit':assert args.selection;admit(args.selection)
 else:run(args.worker_slot)

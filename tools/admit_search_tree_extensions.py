"""Admit only per-branch tree expansions proposed by the frozen inner selector."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--selection',required=True);a=ap.parse_args();source=Path(a.selection).resolve();s=json.loads(source.read_text());p=json.loads((ROOT/'search_protocol.json').read_text())
 assert s['status']=='complete' and s['scope']=='inner-selection-only' and not s['outer_metrics_emitted']
 assert s['protocol_sha256']==sha(ROOT/'search_protocol.json') and s['script_sha256']==sha(ROOT/'tools/search_selection.py')
 assert s['bank_scope']=='tree_family'
 configs={c['id']:c for c in p['tree']['configurations']};jobs={};admitted={}
 for branch,decision in s['branches'].items():
  assert branch in ('0','1','2','final');bases=decision['admission_proposals']['tree_base_configurations'];assert len(bases)==2 and len(set(bases))==2
  admitted[branch]=[]
  for base_id in bases:
   base=configs[base_id];ident=f'tree-ext-l511-{base["features"]}-{base["domain"]}-n{base["negative_weight"]}'
   cfg=jobs.setdefault(ident,dict(id=ident,leaves=511,features=base['features'],domain=base['domain'],negative_weight=base['negative_weight'],checkpoints=[1600,3200],max_rounds=3200,originating_branches=[],originating_base_configurations=[]))
   if branch not in cfg['originating_branches']:cfg['originating_branches'].append(branch)
   if base_id not in cfg['originating_base_configurations']:cfg['originating_base_configurations'].append(base_id)
   for epoch in cfg['checkpoints']:
    full=ident+'@'+str(epoch)
    if full not in admitted[branch]:admitted[branch].append(full)
 dest=ROOT/p['output_dir']/'tree-extension-admission.json';assert not dest.exists()
 with dest.open('x') as f:json.dump(dict(status='admitted',protocol_sha256=sha(ROOT/'search_protocol.json'),manifest_sha256=s['manifest_sha256'],selection_sha256=sha(source),selection_path=str(source.relative_to(ROOT)),configurations=list(jobs.values()),admitted_by_branch=admitted,outer_scores_read=False,script_sha256=sha(Path(__file__))),f,indent=2);f.write('\n')
 print(json.dumps({'status':'admitted','physical_jobs':len(jobs),'branches':list(admitted),'output':str(dest)}))
if __name__=='__main__':main()

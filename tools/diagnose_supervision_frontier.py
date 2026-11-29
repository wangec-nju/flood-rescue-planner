"""Assess the declared 8192 -> 32768 supervision trigger before outer evaluation.

Each budget independently picks its best feasible checkpoint/threshold policy
within the branch's admitted parent configuration. If a budget has no feasible
candidate, its best exploratory row is reported explicitly, never promoted.
"""
from pathlib import Path
import argparse,json
import numpy as np
from search_protocol_checker import ROOT,sha,checked_path,FROZEN_PROTOCOL_SHA256
from search_selection import ranking_key
from diagnose_search_budgets import direct_inner_counts,paired_blocks
BUDGETS=(2048,8192,32768)

def frontier(bank,decision,admission,branch):
 configs=[c for c in admission['configurations'] if str(branch) in c['originating_branches']]
 assert len(configs)==1,'branch must have exactly one admitted native parent'
 cfg=configs[0];groups={b:[] for b in BUDGETS};admitted=set(bank['admissions'][str(branch)])
 for row in decision['ranking']:
  info=bank['scores'][row['model_id']]
  if info.get('family')!='tree_supervision':continue
  assert row['model_id'] in admitted and str(branch) in info['originating_branches'],'foreign-branch supervision row'
  assert info['config_id']==cfg['id'] and info['parent_config_id']==cfg['parent_config_id'],'wrong branch parent'
  assert info['budget'] in BUDGETS and info['checkpoint'] in (100,400,1600,3200)
  assert row['feasible']==(row['metrics']['all']['area_f1']>=decision['baseline_all_f1'])
  groups[info['budget']].append(row)
 result={}
 for budget,rows in groups.items():
  assert len(rows)==8 and len({r['candidate_id'] for r in rows})==8,'incomplete checkpoint/policy budget'
  assert {(bank['scores'][r['model_id']]['checkpoint'],r['candidate_id'].rsplit('/',1)[1]) for r in rows}=={(e,p) for e in (100,400,1600,3200) for p in ('global','regional')}
  rows=sorted(rows,key=ranking_key);chosen=next((r for r in rows if r['feasible']),rows[0]);result[budget]=chosen
 return cfg,result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--selection',required=True);ap.add_argument('--verification',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 sp=checked_path(ROOT,a.selection);vp=checked_path(ROOT,a.verification);out=checked_path(ROOT,a.output);assert not out.exists()
 s=json.loads(sp.read_text());v=json.loads(vp.read_text());assert s['status']=='complete' and s['scope']=='inner-selection-only' and s['outer_metrics_emitted'] is False
 assert set(s['branches'])=={'0','1','2','final'},'all spatial and final branches required'
 assert s['script_sha256']==sha(ROOT/'tools/search_selection.py') and s['protocol_sha256']==FROZEN_PROTOCOL_SHA256
 assert v['status']=='passed' and v['scope']=='all-supervision-candidates-fixed-point-prediction-check' and v['verifier_sha256']==sha(ROOT/'tools/verify_supervision_predictions.py')
 for path,digest in v['files'].items():assert sha(checked_path(ROOT,path))==digest
 bp=checked_path(ROOT,v['bank_path']);assert sha(bp)==v['bank_sha256']==s['sealed_bank_sha256'];bank=json.loads(bp.read_text());assert bank==s['sealed_bank']
 pp=ROOT/'search_protocol.json';assert sha(pp)==FROZEN_PROTOCOL_SHA256;p=json.loads(pp.read_text());cache=ROOT/p['cache_dir'];mp=cache/'manifest.json';assert sha(mp)==s['manifest_sha256'];m=json.loads(mp.read_text())
 info=bank['supervision'];apath=checked_path(ROOT,info['tree_admission_path']);assert sha(apath)==info['tree_admission_sha256'];admission=json.loads(apath.read_text())
 for name in ('dev_targets.npy','dev_weights.npy'):assert sha(cache/name)==m['files'][name]
 y=np.load(cache/'dev_targets.npy',mmap_mode='r');w=np.load(cache/'dev_weights.npy',mmap_mode='r');records={}
 for name,decision in s['branches'].items():
  branch='final' if name=='final' else int(name);cfg,picks=frontier(bank,decision,admission,branch);counts={};rows=None
  for budget in (8192,32768):
   row=picks[budget];entry=bank['scores'][row['model_id']];path=checked_path(ROOT,entry['path']);assert sha(path)==entry['sha256']
   counts[budget],rows=direct_inner_counts(np.load(path,mmap_mode='r'),y,w,m['dev_tiles'],branch,row)
  comparison=paired_blocks(counts[8192],counts[32768],rows);trigger=comparison['delta']>=.005
  records[name]=dict(parent_config_id=cfg['parent_config_id'],configuration=cfg['id'],budget_choices={str(b):dict(candidate_id=r['candidate_id'],feasible=r['feasible'],west_f1=r['metrics']['west']['area_f1'],all_f1=r['metrics']['all']['area_f1']) for b,r in picks.items()},**comparison,
   all_valid_run_required=trigger,exploratory_comparison=not all(picks[b]['feasible'] for b in (8192,32768)),uncertainty_allows_one_point_gain=comparison['conditional_95_interval'][1]>=.01)
 report=dict(status='complete',scope='inner-supervision-budget-frontier',selection_sha256=sha(sp),verification_sha256=sha(vp),bank_sha256=sha(bp),script_sha256=sha(Path(__file__)),numeric_helper_sha256=sha(ROOT/'tools/diagnose_search_budgets.py'),branches=records,outer_metrics_emitted=False,all_valid_admitted=False,limitations=['This report signals required follow-up; it does not authorize new fits.','Conditional block intervals hold chosen models/policies/thresholds fixed; selection uncertainty is not removed.','Infeasible rows are explicitly exploratory, never relaxed deployment selections.','All-valid runs need a new cache and explicit branch admission; the32768 cache is insufficient.'])
 with out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({'status':'complete','all_valid_required_branches':[b for b,r in records.items() if r['all_valid_run_required']],'outer_metrics_emitted':False}))
if __name__=='__main__':main()

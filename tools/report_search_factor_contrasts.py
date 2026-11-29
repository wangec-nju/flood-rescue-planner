"""Descriptive matched technology contrasts over the completed factorial tree grid.
No new label access, fits, outer scores or independence claims across grid pairs.
"""
from pathlib import Path
import argparse,json,itertools
import numpy as np
from search_protocol_checker import ROOT,FROZEN_PROTOCOL_SHA256,sha
AXES={'features':[('raw','local'),('local','multiscale'),('raw','multiscale')], 'leaves':[(15,63),(63,255),(15,255)],'domain':[('pooled','experts')],'negative_weight':[(1,2)]}

def pairs(configs,ranking):
 expected=set(itertools.product((15,63,255),('raw','local','multiscale'),('pooled','experts'),(1,2)))
 observed={(c['leaves'],c['features'],c['domain'],c['negative_weight']) for c in configs}
 assert len(configs)==len(expected) and observed==expected,'incomplete or duplicate factorial grid'
 lookup={r['candidate_id']:r for r in ranking};records=[]
 for factor,contrasts in AXES.items():
  for low,high in contrasts:
   for first in configs:
    if first[factor]!=low:continue
    matches=[c for c in configs if c[factor]==high and all(c[k]==v for k,v in first.items() if k not in ('id',factor))]
    assert len(matches)==1,'missing or ambiguous matched factorial control';second=matches[0]
    assert {k for k in first if first[k]!=second[k]}=={'id',factor}
    for epoch in first['checkpoints']:
     for policy in ('global','regional'):
      a=lookup[f'{first["id"]}@{epoch}/{policy}'];b=lookup[f'{second["id"]}@{epoch}/{policy}']
      assert a['policy']==b['policy']==policy
      records.append(dict(factor=factor,from_level=low,to_level=high,checkpoint=epoch,policy=policy,from_candidate=a['candidate_id'],to_candidate=b['candidate_id'],from_feasible=a['feasible'],to_feasible=b['feasible'],west_f1_delta=b['metrics']['west']['area_f1']-a['metrics']['west']['area_f1'],all_f1_delta=b['metrics']['all']['area_f1']-a['metrics']['all']['area_f1']))
 return records

def summarize(rows):
 out={}
 for factor,contrasts in AXES.items():
  for low,high in contrasts:
   group=[r for r in rows if r['factor']==factor and r['from_level']==low and r['to_level']==high]
   d=np.array([r['west_f1_delta'] for r in group]);all_d=np.array([r['all_f1_delta'] for r in group]);assert len(d)
   out[f'{factor}:{low}->{high}']=dict(matched_pairs=len(d),west_median=float(np.median(d)),west_range=[float(d.min()),float(d.max())],west_positive_pairs=int((d>0).sum()),all_median=float(np.median(all_d)),both_feasible_pairs=sum(r['from_feasible'] and r['to_feasible'] for r in group),west_up_all_down_pairs=int(((d>0)&(all_d<0)).sum()))
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--selection',required=True);ap.add_argument('--verification',required=True);ap.add_argument('--output',required=True);a=ap.parse_args();sp=Path(a.selection).resolve();vp=Path(a.verification).resolve();op=Path(a.output).resolve();assert all(x.is_relative_to(ROOT) for x in (sp,vp,op)) and not op.exists()
 s=json.loads(sp.read_text());v=json.loads(vp.read_text());p=json.loads((ROOT/'search_protocol.json').read_text())
 assert sha(ROOT/'search_protocol.json')==s['protocol_sha256']==FROZEN_PROTOCOL_SHA256 and sha(ROOT/'tools/search_selection.py')==s['script_sha256']
 assert s['status']=='complete' and s['scope']=='inner-selection-only' and s['outer_metrics_emitted'] is False
 assert v['status']=='passed' and v['scope']=='all-sealed-base-candidates-fixed-point-prediction-check' and v['candidate_count']==153
 assert v['bank_sha256']==s['sealed_bank_sha256']==sha(ROOT/v['bank_path']) and s['sealed_bank']==json.loads((ROOT/v['bank_path']).read_text())
 assert sha(ROOT/'tools/verify_search_predictions.py')==v['verifier_sha256']
 branches={}
 for branch,decision in s['branches'].items():
  rows=pairs(p['tree']['configurations'],decision['ranking']);branches[branch]=dict(summary=summarize(rows),contrasts=rows)
 result=dict(status='complete',scope='inner-only-descriptive-matched-tree-contrasts',selection_sha256=sha(sp),verification_sha256=sha(vp),script_sha256=sha(Path(__file__)),branches=branches,outer_metrics_emitted=False,labels_loaded=False,limitations=['Every pair holds the named other configuration fields, checkpoint and threshold-policy family fixed; each policy refits thresholds using its permitted inner calibration folds.','Ranges and sign counts describe the tested grid, not confidence intervals or independent replications.','All pairs are retained, including infeasible endpoints; deployment feasibility is reported separately.','This does not establish effects in new geography or eliminate prior development exposure.'])
 with op.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps(branches['final']['summary'],indent=2))
if __name__=='__main__':main()

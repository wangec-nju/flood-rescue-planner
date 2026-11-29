"""Conditional spatial-block diagnostics of observed training-budget increments.

Uses inner cross-fitted thresholds only. Intervals condition on fitted models,
selected policies and thresholds; they do not re-run selection or prove global
optimality. Never computes the held-out outer fold's performance.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from search_protocol_checker import ROOT,FROZEN_PROTOCOL_SHA256,sha,validate_label_access

def f1(c):
 c=np.asarray(c);d=2*c[...,0]+c[...,1]+c[...,2]
 return np.divide(2*c[...,0],d,out=np.zeros_like(d,dtype=float),where=d>0)
def paired_blocks(before,after,rows,seed=20261129,draws=2000):
 blocks=sorted({r['block'] for r in rows if r['region']=='west'});assert len(blocks)>=2
 a=np.stack([before[[r['block']==b and r['region']=='west' for r in rows]].sum(0) for b in blocks]);z=np.stack([after[[r['block']==b and r['region']=='west' for r in rows]].sum(0) for b in blocks])
 picks=np.random.default_rng(seed).integers(0,len(blocks),(draws,len(blocks)))
 delta=f1(z[picks].sum(1))-f1(a[picks].sum(1))
 return dict(block_count=len(blocks),draws=draws,delta=float(f1(z.sum(0))-f1(a.sum(0))),conditional_95_interval=np.quantile(delta,[.025,.975]).tolist())
def direct_inner_counts(scores,labels,weights,entries,branch,rank):
 positions=[i for i,r in enumerate(entries) if branch=='final' or r['fold']!=branch];rows=[entries[i] for i in positions]
 validate_label_access(entries,branch,[r['id'] for r in rows]);transfers={t['inner_evaluation_fold']:t for t in rank['transfers']};counts=[]
 for i,r in zip(positions,rows):
  transfer=transfers[r['fold']];assert r['fold'] not in transfer['calibration_folds']
  predicted=np.asarray(scores[i],dtype=np.float64)>=transfer['thresholds'][r['region']];truth=labels[i].astype(bool);w=weights[i]
  counts.append([w[predicted&truth].sum(),w[predicted&~truth].sum(),w[~predicted&truth].sum(),w[~predicted&~truth].sum()])
 counts=np.asarray(counts);west=[r['region']=='west' for r in rows]
 assert abs(float(f1(counts[west].sum(0)))-rank['metrics']['west']['area_f1'])<1e-10
 return counts,rows

def comparisons(bank,decision):
 groups={}
 for row in decision['ranking']:
  info=bank['scores'][row['model_id']]
  if 'checkpoint' not in info:continue
  # ID before @ is a physical trajectory, including a supervision budget/arm.
  key=('iterations',row['model_id'].rsplit('@',1)[0]);level=info['checkpoint']
  groups.setdefault(key,{}).setdefault(level,[]).append(row)
  if info.get('family')=='tree_supervision':
   parent=info.get('parent_config_id',info.get('config_id'));key=('supervised_points_per_tile',f'{parent}@{info["checkpoint"]}')
   groups.setdefault(key,{}).setdefault(info['budget'],[]).append(row)
 result=[]
 for (axis,group),levels in groups.items():
  ordered=sorted(levels)
  if len(ordered)<2:continue
  # Ranking order is already frozen. Prefer a feasible policy within each level.
  picks={level:next((r for r in levels[level] if r['feasible']),levels[level][0]) for level in ordered}
  for lo,hi in zip(ordered,ordered[1:]):result.append((axis,group,lo,hi,picks[lo],picks[hi],hi==ordered[-1]))
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--selection',required=True);ap.add_argument('--output',required=True);args=ap.parse_args();source=Path(args.selection).resolve();target=Path(args.output).resolve();assert not target.exists();s=json.loads(source.read_text());assert s['status']=='complete' and s['scope']=='inner-selection-only' and s['outer_metrics_emitted'] is False
 p=json.loads((ROOT/'search_protocol.json').read_text());assert s['protocol_sha256']==sha(ROOT/'search_protocol.json')==FROZEN_PROTOCOL_SHA256;assert s['script_sha256']==sha(ROOT/'tools/search_selection.py');cache=ROOT/p['cache_dir'];m=json.loads((cache/'manifest.json').read_text());assert sha(cache/'manifest.json')==s['manifest_sha256'];bank=s['sealed_bank'];entries=m['dev_tiles']
 matches=[f for f in (ROOT/p['output_dir']/'banks').glob('*.json') if sha(f)==s['sealed_bank_sha256']];assert len(matches)==1 and json.loads(matches[0].read_text())==bank,'selection bank provenance mismatch'
 for file in ('dev_targets.npy','dev_weights.npy'):assert sha(cache/file)==m['files'][file]
 labels=np.load(cache/'dev_targets.npy',mmap_mode='r');weights=np.load(cache/'dev_weights.npy',mmap_mode='r');score_cache={};records=[]
 for name,decision in s['branches'].items():
  branch='final' if name=='final' else int(name);count_cache={}
  for axis,group,lo,hi,earlier,later,last in comparisons(bank,decision):
   for row in (earlier,later):
    ident=row['candidate_id'];model=row['model_id']
    if model not in score_cache:
     info=bank['scores'][model];path=ROOT/info['path'];assert sha(path)==info['sha256'];score_cache[model]=np.load(path,mmap_mode='r')
    if ident not in count_cache:count_cache[ident]=direct_inner_counts(score_cache[model],labels,weights,entries,branch,row)
   before,rows=count_cache[earlier['candidate_id']];after,rows2=count_cache[later['candidate_id']];assert rows==rows2
   bootstrap=paired_blocks(before,after,rows);gain=bootstrap['delta'];ci=bootstrap['conditional_95_interval'];both_feasible=earlier['feasible'] and later['feasible']
   records.append(dict(branch=name,axis=axis,group=group,from_budget=lo,to_budget=hi,last_observed_increment=last,from_candidate=earlier['candidate_id'],to_candidate=later['candidate_id'],from_feasible=earlier['feasible'],to_feasible=later['feasible'],**bootstrap,
    further_budget_signal=bool(last and later['feasible'] and gain>=.005),uncertainty_allows_one_point_gain=bool(ci[1]>=.01),saturation_status='infeasible_comparison' if not both_feasible else ('observed_gain_requires_followup' if gain>=.005 else 'inconclusive' if ci[1]>=.01 else 'no_material_gain_in_this_conditional_comparison')))
 result=dict(status='complete',scope='inner-only-conditional-budget-diagnostics',selection_path=str(source.relative_to(ROOT)),selection_sha256=sha(source),script_sha256=sha(Path(__file__)),protocol_sha256=s['protocol_sha256'],manifest_sha256=s['manifest_sha256'],outer_metrics_emitted=False,full_search_complete=False,comparisons=records,limitations=['Conditions on selected policies, thresholds and already fitted models; does not account for winner selection.','Sampled development pixels and spatial blocks; not exhaustive full-pixel confirmation.','Last observed budget is not proof that all declared or useful expansions were completed.','Inconclusive intervals must not be described as demonstrated saturation.'])
 with target.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps(dict(status='complete',comparisons=len(records),further_budget_signals=sum(r['further_budget_signal'] for r in records),outer_metrics_emitted=False)))
if __name__=='__main__':main()

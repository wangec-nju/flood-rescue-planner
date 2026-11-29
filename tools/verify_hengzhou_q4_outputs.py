#!/usr/bin/env python3
"""Independent exhaustive checks of actual Q4 NA and separate synthetic scores."""
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
from verify_hengzhou_optical_baseline import sha, require


def stream(path):
    with Path(path).open(newline='') as f:yield from csv.DictReader(f)


def verify(directory,synthetic):
    directory=Path(directory);rp=directory/'report.json';report=json.loads(rp.read_bytes());bindings={str(rp):sha(rp),str(Path(__file__).resolve()):sha(__file__)}
    for p,digest in report['inputs_sha256'].items():require(sha(p)==digest,'Q4 input hash');bindings[p]=digest
    for name,digest in report['outputs'].items():require(sha(directory/name)==digest,'Q4 output hash');bindings[str(directory/name)]=digest
    counts=Counter();reasons=Counter();keys=set(); assets=('building_exposed_m2','hospital_exposed_count','shelter_exposed_count','road_exposed_m')
    for row in stream(directory/'unit_scores.csv'):
        key=(row['scenario'],row['region_id']);require(key not in keys,'duplicate Q4 row');keys.add(key);counts[row['scenario']]+=1
        require(row['eligible']=='False' and row['status']=='not_scored_missing_or_invalid_inputs','real row scored')
        for k in ('topsis','weighted_sum','dense_rank','rank_min','rank_max','weighted_sum_dense_rank','normalized_values','weighted_contributions'):require(row[k]=='','score/rank not NA')
        rr=json.loads(row['missing_reasons']);reasons.update(rr)
        require('anchors_not_predeclared_with_version' in rr,'missing anchor reason')
        for name in assets:require(name+':missing_value' in rr and name+':missing_source' in rr,'missing asset reason');require(row[name+'_known_only']=='','invented asset')
    require(len(keys)==45066 and len(counts)==7 and set(counts.values())=={6438},'7x6438 roster')
    require(report['formally_scored_count']==0 and report['unscored_count']==len(keys),'report scores')
    tables={}
    for filename in ('weight_scores.csv','weight_stability.csv','q5_interface.csv','indicator_table.csv'):
        count=0;seen=set()
        for row in stream(directory/filename):
            key=(row['scenario'],row['region_id']);require(key in keys,'unknown roster');count+=1
            extra=row.get('weight_scenario',row.get('indicator','')); require((key,extra) not in seen,'duplicate related row');seen.add((key,extra))
            if filename=='weight_scores.csv':
                for k in ('topsis','weighted_sum','dense_rank','rank_min','rank_max','weighted_sum_dense_rank'):require(row[k]=='','weight produced rank')
            elif filename=='weight_stability.csv':
                require(int(row['scored_count'])==0,'stability scored');require(int(row['missing_score_count'])==len(report['weight_scenarios']),'missing score count')
                for k in ('best_ordinal_rank','worst_ordinal_rank','topk_definite_frequency','topk_possible_frequency'):require(row[k]=='','stability NA')
            elif filename=='q5_interface.csv':
                for k in ('severity_topsis','severity_weighted_sum','new_isolated_people','medical_delay_minutes','evacuation_demand_people','supply_demand'):require(row[k]=='','invented Q5 values')
                for k in ('route_closure','accessibility','facility_operation'):require(row[k]=='unverified','Q5 overclaim')
            elif row['indicator'] in assets:
                require(row['formal_value']=='' and row['known_only_value']=='' and row['eligible_for_formal_indicator']=='False','asset formal value')
        expected=(report['formally_scored_count']*len(report['weight_scenarios']) if filename=='weight_scores.csv' else len(keys)*(7 if filename=='indicator_table.csv' else 1))
        require(count==expected,'related table roster');tables[filename]=count
    sp=Path(synthetic);sr=json.loads((sp/'assessment/report.json').read_bytes());ex=json.loads((sp/'expected.json').read_bytes())
    require(ex['is_synthetic'] is True and ex['not_hengzhou_observations'] is True,'synthetic declaration')
    synthetic_rows=list(stream(sp/'assessment/unit_scores.csv'));require(len(synthetic_rows)==5 and sr['formally_scored_count']==5,'synthetic scored count')
    for row in synthetic_rows:
        require(row['eligible']=='True','synthetic eligibility')
        z=json.loads(row['normalized_values']);weights=[.2,.2,.3,.15,.05,.05,.05]
        linear=sum(a*b for a,b in zip(z,weights)); near=math.sqrt(sum((w*x)**2 for w,x in zip(weights,z))); far=math.sqrt(sum((w*(1-x))**2 for w,x in zip(weights,z)))
        require(math.isclose(float(row['weighted_sum']),linear,abs_tol=1e-12),'synthetic weighted sum')
        require(math.isclose(float(row['topsis']),near/(near+far),abs_tol=1e-12),'synthetic TOPSIS')
    for path in (sp/'expected.json',sp/'assessment/report.json',sp/'assessment/unit_scores.csv'):bindings[str(path)]=sha(path)
    require(all(sha(p)==v for p,v in bindings.items()),'changed during audit')
    return dict(status='passed_actual_NA_and_separate_synthetic_scores',actual=dict(unit_scenario_rows=len(keys),scenario_counts=dict(counts),formal_scores=0,reason_counts=dict(reasons),related_table_rows=tables),synthetic=dict(units=5,formally_scored=5,independent_weighted_sum_and_topsis_match=True,not_hengzhou_observations=True),bound_sha256=bindings,limitations=['Q4 actual formal scores remain NA due to missing anchors and building/facility/road exposure sources','Synthetic scores prove arithmetic on complete fixtures, not Hengzhou severity ranking'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--synthetic',required=True);p.add_argument('--output',required=True);a=p.parse_args();dest=Path(a.output);require(not dest.exists(),'refuse overwrite')
    try:result=verify(a.directory,a.synthetic)
    except Exception as e:
        with dest.open('x') as f:json.dump(dict(status='failed',error=str(e)),f,indent=2)
        raise
    with dest.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(result['status'])

if __name__=='__main__':main()

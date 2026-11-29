"""Q2–Q4 numerical core. No raster resampling, model training or invented observations.
CLI runs a clearly synthetic, hand-checkable integration example only.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np

H1={'id':'H1-research-assumption','area_reference_km2':1.0,'cutoffs':[.01,.05,.15],'validated_business_standard':False}

def require(condition,message):
 if not condition:raise ValueError(message)

def bool_array(a,shape=None):
 a=np.asarray(a);require(a.dtype==np.bool_ and (shape is None or a.shape==shape),'boolean masks and identical geometry required');return a

def intensity(area_km2,total_km2,rule=None):
 rule=H1 if rule is None else rule;a=float(area_km2);s=float(total_km2);ref=float(rule['area_reference_km2']);cuts=np.asarray(rule['cutoffs'],dtype=float)
 require(all(math.isfinite(x) for x in (a,s,ref)) and s>0 and 0<=a<=s and ref>0,'invalid area/reference geometry')
 require(cuts.shape==(3,) and np.isfinite(cuts).all() and (cuts>0).all() and (np.diff(cuts)>0).all(),'four positive levels require three distinct increasing boundaries')
 ratio=a/s;index=ratio*math.log1p(a/ref);level=0 if a==0 else 1+int(np.searchsorted(cuts,index,side='left'))
 return dict(area_km2=a,ratio=ratio,index=index,level=level,rule_id=rule['id'],rule_is_assumption=not rule.get('validated_business_standard',False))

def water_change(pre,post,valid_pre,valid_post,pixel_area_m2,unit_fraction=None,rule=None):
 pre=bool_array(pre);post=bool_array(post,pre.shape);vp=bool_array(valid_pre,pre.shape);vq=bool_array(valid_post,pre.shape)
 area=np.asarray(pixel_area_m2,dtype=float);fraction=np.ones(pre.shape) if unit_fraction is None else np.asarray(unit_fraction,dtype=float)
 require(area.shape==fraction.shape==pre.shape and np.isfinite(area).all() and (area>0).all(),'positive finite pixel areas in m2 required')
 require(np.isfinite(fraction).all() and ((fraction>=0)&(fraction<=1)).all(),'invalid unit overlap fractions')
 weights=area*fraction;total=float(weights.sum());require(total>0,'empty study unit')
 valid=vp&vq&(fraction>0);new=post&~pre&valid;retreat=pre&~post&valid
 summ=lambda mask:float(weights[mask].sum()/1e6)
 s=total/1e6;obs=summ(valid);missing=max(0.,s-obs);a_new=summ(new);a_retreat=summ(retreat);a_pre=summ(pre&valid);a_post=summ(post&valid);net=a_post-a_pre
 require(math.isclose(net,a_new-a_retreat,abs_tol=1e-10),'change conservation failed')
 low=intensity(a_new,s,rule);high=intensity(min(s,a_new+missing),s,rule)
 summary=dict(total_area_km2=s,observed_area_km2=obs,missing_area_km2=missing,coverage=obs/s,pre_water_observed_km2=a_pre,post_water_observed_km2=a_post,new_observed_km2=a_new,retreat_observed_km2=a_retreat,net_observed_km2=net,new_fraction_of_observed=a_new/obs if obs else None,new_observed_fraction_of_full=a_new/s,new_missingness_range_km2=[a_new,min(s,a_new+missing)],net_missingness_range_km2=[net-missing,net+missing],intensity_observed_lower=low,intensity_upper=high,possible_levels=list(range(low['level'],high['level']+1)),classification_error_included=False,interpretation='Coverage bounds condition on fixed observed classifications; not statistical confidence intervals.')
 return summary,dict(common_valid=valid,new=new,retreat=retreat)

def population_exposure(values,units,pixel_area_m2,unit_fraction,joint_flood_unit_fraction,observed_valid):
 """joint_fraction is area(P_i ∩ flood ∩ unit)/area(P_i), not product of fractions."""
 v=np.asarray(values,dtype=float);a=np.asarray(pixel_area_m2,dtype=float);u=np.asarray(unit_fraction,dtype=float);j=np.asarray(joint_flood_unit_fraction,dtype=float);observed=np.asarray(observed_valid)
 require(observed.shape==v.shape,'observed geometry mismatch')
 # Boolean means the entire unit portion of a source pixel is observed. For
 # partially observed coarse population pixels, provide the actual joint area fraction.
 obs=u*observed if observed.dtype==np.bool_ else np.asarray(observed,dtype=float)
 require(v.shape==a.shape==u.shape==j.shape and np.isfinite(a).all() and (a>0).all(),'population geometry/area mismatch')
 require(units in ('people_per_pixel','people_per_km2'),'explicit count/density units required')
 require(np.isfinite(u).all() and np.isfinite(j).all() and ((u>=0)&(u<=1)&(j>=0)&(j<=u)).all(),'joint overlap must be contained in unit overlap')
 require(not np.isinf(v).any() and not (v[np.isfinite(v)]<0).any(),'population must be nonnegative, missing may be NaN')
 require(np.isfinite(obs).all() and ((obs>=0)&(obs<=u)&(j<=obs)).all(),'flood intersection must be inside observed unit fraction')
 known=np.isfinite(v);counts=v if units=='people_per_pixel' else v*a/1e6;total_area=float(np.sum(a*u));require(total_area>0,'empty population study unit')
 area_known=float(np.sum((a*obs)[known]));result=float(np.sum((counts*j)[known]));unknown_pop=bool(np.any((~known)&(u>0)))
 return dict(exposed_people_in_joint_observed_domain=result,coverage=area_known/total_area,missing_joint_domain_km2=(total_area-area_known)/1e6,population_missing=unknown_pop,whole_unit_exposure_identified=bool(np.all(known[u>0]) and np.array_equal(obs,u)),within_population_pixel_assumption='uniform spatial distribution; requires sensitivity analysis',units=units)

def fixed_anchor_scores(matrix,weights,lower,upper,benefit):
 """Standard weighted TOPSIS: v=w*z, fixed worst=0, severe ideal=w.
Missing rows receive no score; no per-scenario extrema or silent weight changes.
"""
 x=np.asarray(matrix,dtype=float);w=np.asarray(weights,dtype=float);lo=np.asarray(lower,dtype=float);hi=np.asarray(upper,dtype=float);b=np.asarray(benefit)
 require(x.ndim==2 and x.shape[0]>0 and w.shape==lo.shape==hi.shape==b.shape==(x.shape[1],),'indicator dimensions mismatch')
 require(b.dtype==np.bool_ and np.isfinite(w).all() and (w>=0).all() and math.isclose(float(w.sum()),1.,abs_tol=1e-10),'weights must sum to one and directions be boolean')
 require(np.isfinite(lo).all() and np.isfinite(hi).all() and (hi>lo).all() and not np.isinf(x).any(),'finite fixed ordered anchors required')
 valid=np.isfinite(x).all(axis=1);z=np.full_like(x,np.nan);raw=(x[valid]-lo)/(hi-lo);z[valid]=np.where(b,np.clip(raw,0,1),1-np.clip(raw,0,1));weighted=z*w
 d_high=np.sqrt(np.square(weighted-w).sum(axis=1));d_low=np.sqrt(np.square(weighted).sum(axis=1));score=np.full(len(x),np.nan);score[valid]=d_low[valid]/(d_low[valid]+d_high[valid]);linear=np.sum(z*w,axis=1)
 return dict(topsis=[float(t) if math.isfinite(t) else None for t in score],weighted_sum=[float(t) if math.isfinite(t) else None for t in linear],complete_rows=valid.tolist(),out_of_anchor_cells=int(((raw<0)|(raw>1)).sum()),severe_direction='higher score is more severe',normalization='fixed external anchors; clipping reported',missing_policy='no score; weights unchanged')

def demo():
 pre=np.array([True,False,True,False]);post=np.array([False,True,True,True]);vp=np.ones(4,dtype=bool);vq=np.array([True,True,True,False]);areas=np.array([3e6,1e6,2e6,4e6])
 change,masks=water_change(pre,post,vp,vq,areas)
 pop=population_exposure([300.,100.,200.,400.],'people_per_pixel',areas,np.ones(4),masks['new'].astype(float),masks['common_valid'])
 rank=fixed_anchor_scores([[.2,.4],[.8,.7],[np.nan,.5]],[.5,.5],[0,0],[1,1],np.array([True,True]))
 return dict(status='synthetic-demonstration-only',is_hengzhou_observation=False,inputs=dict(pre=pre.tolist(),post=post.tolist(),valid_pre=vp.tolist(),valid_post=vq.tolist(),pixel_area_m2=areas.tolist()),rule=H1,water_change=change,population=pop,ranking=rank,expected=dict(new_km2=1,retreat_km2=3,net_km2=-2,coverage=.6,exposed_known_people=100,possible_levels=[3,4]))

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--demo-output',type=Path,required=True);a=ap.parse_args();require(not a.demo_output.exists(),'refuse overwrite');a.demo_output.parent.mkdir(parents=True,exist_ok=True)
 with a.demo_output.open('x') as f:json.dump(demo(),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
 print(a.demo_output)
if __name__=='__main__':main()

import math,unittest
import numpy as np
from flood_assessment_core import intensity,water_change,population_exposure,fixed_anchor_scores,demo
class AssessmentTests(unittest.TestCase):
 def test_new_retreat_net_and_missingness_do_not_collapse(self):
  r=demo();s=r['water_change'];self.assertEqual(s['new_observed_km2'],1);self.assertEqual(s['retreat_observed_km2'],3);self.assertEqual(s['net_observed_km2'],-2);self.assertEqual(s['coverage'],.6);self.assertEqual(s['possible_levels'],[3,4]);self.assertFalse(r['is_hengzhou_observation'])
 def test_no_observation_is_unknown_not_dry(self):
  s,_=water_change(np.array([False]),np.array([False]),np.array([False]),np.array([True]),[1e6]);self.assertIsNone(s['new_fraction_of_observed']);self.assertEqual(s['possible_levels'],[0,1,2,3,4]);self.assertEqual(s['new_missingness_range_km2'],[0,1])
 def test_grade_boundary_lower_and_invalid_rules(self):
  cut=.1*math.log(2);rule=dict(id='test',area_reference_km2=1,cutoffs=[cut,.2,.3]);self.assertEqual(intensity(1,10,rule)['level'],1)
  self.assertEqual(intensity(0,10)['level'],0)
  for a,s in [(2,1),(-1,1),(0,0),(float('nan'),1)]:
   with self.assertRaises(ValueError):intensity(a,s)
  with self.assertRaises(ValueError):intensity(1,10,dict(id='bad',area_reference_km2=1,cutoffs=[.1,.1,.3]))
 def test_fractional_boundary_conserves_area(self):
  s,_=water_change(np.array([False,False]),np.array([True,True]),np.ones(2,dtype=bool),np.ones(2,dtype=bool),[1e6,2e6],[.5,.25]);self.assertEqual(s['new_observed_km2'],1);self.assertEqual(s['coverage'],1)
 def test_count_density_equivalence_and_partial_observation(self):
  args=([2e6],[.5],[.1],[.25]);c=population_exposure([200],'people_per_pixel',*args);d=population_exposure([100],'people_per_km2',*args)
  self.assertEqual(c['exposed_people_in_joint_observed_domain'],20);self.assertEqual(d['exposed_people_in_joint_observed_domain'],20);self.assertEqual(c['coverage'],.5);self.assertFalse(c['whole_unit_exposure_identified'])
  with self.assertRaises(ValueError):population_exposure([200],'people_per_pixel',[2e6],[.5],[.3],[.25])
 def test_missing_population_is_not_zero_and_partition_counts_conserve(self):
  a=population_exposure([100,np.nan],'people_per_pixel',[1e6,1e6],[1,1],[1,1],np.ones(2,dtype=bool));self.assertTrue(a['population_missing']);self.assertEqual(a['coverage'],.5)
  exposures=[population_exposure([100],'people_per_pixel',[1e6],[f],[f],np.array([True]))['exposed_people_in_joint_observed_domain'] for f in [.3,.7]];self.assertEqual(sum(exposures),100)
 def test_topsis_fixed_anchor_direction_missing_and_invariance(self):
  args=([.5,.5],[0,0],[1,1],np.array([True,False]));a=fixed_anchor_scores([[0,1],[1,0],[np.nan,0]],*args);b=fixed_anchor_scores([[0,1],[1,0],[.2,.2],[.7,.8]],*args)
  self.assertEqual(a['topsis'],[0,1,None]);self.assertEqual(b['topsis'][:2],a['topsis'][:2]);self.assertEqual(a['weighted_sum'],[0,1,None])
  with self.assertRaises(ValueError):fixed_anchor_scores([[1,1]],[.3,.3],[0,0],[1,1],np.array([True,True]))
 def test_clipping_is_reported_not_hidden(self):
  r=fixed_anchor_scores([[2]],[1],[0],[1],np.array([True]));self.assertEqual(r['out_of_anchor_cells'],1)
if __name__=='__main__':unittest.main()

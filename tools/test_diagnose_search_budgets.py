import unittest
import numpy as np
from diagnose_search_budgets import paired_blocks,direct_inner_counts,comparisons
class BudgetTests(unittest.TestCase):
 def test_paired_interval_identical_and_perfect_gain(self):
  rows=[{'block':i,'region':'west'} for i in range(4)]
  a=np.tile([0.,1.,1.,0.],(4,1));b=np.tile([1.,0.,0.,1.],(4,1))
  self.assertEqual(paired_blocks(a,a,rows)['conditional_95_interval'],[0.,0.])
  self.assertEqual(paired_blocks(a,b,rows)['conditional_95_interval'],[1.,1.])
 def test_float32_threshold_and_outer_exclusion(self):
  entries=[dict(id=1000+f*2+j,fold=f,region=r,block=f'{f}-{r}') for f in range(3) for j,r in enumerate(('east','west'))]
  scores=np.tile(np.array([.7,.9],dtype=np.float32),(6,1));labels=np.tile([1,0],(6,1));weights=np.ones((6,2))
  rank={'transfers':[dict(inner_evaluation_fold=f,calibration_folds=[3-f],thresholds={'east':.7,'west':.7}) for f in (1,2)],'metrics':{'west':{'area_f1':0.}}}
  first,rows=direct_inner_counts(scores,labels,weights,entries,0,rank)
  labels[:2]=1-labels[:2];scores[:2]=np.nan
  second,_=direct_inner_counts(scores,labels,weights,entries,0,rank)
  np.testing.assert_array_equal(first,second);np.testing.assert_array_equal(first,np.tile([0,1,1,0],(4,1)))
  bad=dict(rank,transfers=[dict(inner_evaluation_fold=f,calibration_folds=[f],thresholds={'east':.7,'west':.7}) for f in (1,2)])
  with self.assertRaises(AssertionError):direct_inner_counts(scores,labels,weights,entries,0,bad)
 def test_trajectory_and_supervision_axes(self):
  bank={'scores':{}};rank=[]
  for budget in (2048,8192):
   for epoch in (100,400):
    ident=f'sup-b{budget}@{epoch}';bank['scores'][ident]=dict(family='tree_supervision',parent_config_id='p',budget=budget,checkpoint=epoch)
    rank.append(dict(model_id=ident,candidate_id=ident+'/global',feasible=True))
  result=comparisons(bank,{'ranking':rank})
  self.assertEqual(sum(x[0]=='iterations' for x in result),2)
  self.assertEqual(sum(x[0]=='supervised_points_per_tile' for x in result),2)
if __name__=='__main__':unittest.main()

import copy,unittest
from diagnose_supervision_frontier import frontier,BUDGETS
class FrontierTests(unittest.TestCase):
 def fixture(self):
  bank={'scores':{},'admissions':{'0':[]}};rows=[]
  for i,b in enumerate(BUDGETS):
   for j,e in enumerate((100,400,1600,3200)):
    m=f'sup-b{b}@{e}';bank['scores'][m]=dict(family='tree_supervision',config_id='sup-parent',parent_config_id='parent',budget=b,checkpoint=e,originating_branches=['0']);bank['admissions']['0'].append(m)
    for policy in ('global','regional'):
     rows.append(dict(model_id=m,candidate_id=m+'/'+policy,feasible=True,complexity=e,metrics={'west':{'area_f1':.4+i*.02+j*.001,'tile_area_mae_km2':.1},'all':{'area_f1':.8}}))
  return bank,{'ranking':rows,'baseline_all_f1':.6},{'configurations':[dict(id='sup-parent',parent_config_id='parent',originating_branches=['0'])]}
 def test_best_checkpoint_reselected_at_each_budget(self):
  b,d,a=self.fixture()
  for r in d['ranking']:
   info=b['scores'][r['model_id']]
   if info['budget']==8192 and info['checkpoint']==100:r['metrics']['west']['area_f1']=.7
  _,p=frontier(b,d,a,0);self.assertIn('@100/',p[8192]['candidate_id']);self.assertIn('@3200/',p[32768]['candidate_id'])
  self.assertLess(p[32768]['metrics']['west']['area_f1']-p[8192]['metrics']['west']['area_f1'],0)
 def test_feasibility_and_exploration_are_distinct(self):
  b,d,a=self.fixture()
  for r in d['ranking']:
   if b['scores'][r['model_id']]['budget']==32768:r['feasible']=False;r['metrics']['all']['area_f1']=.5
  _,p=frontier(b,d,a,0);self.assertFalse(p[32768]['feasible']);self.assertTrue(p[8192]['feasible'])
 def test_missing_checkpoint_wrong_parent_and_branch_rejected(self):
  for mutation in ('missing','parent','branch','forged_guard'):
   b,d,a=self.fixture()
   if mutation=='missing':d['ranking'].pop()
   elif mutation=='parent':next(iter(b['scores'].values()))['parent_config_id']='other'
   elif mutation=='branch':next(iter(b['scores'].values()))['originating_branches']=['1']
   else:d['ranking'][0]['feasible']=False
   with self.assertRaises(AssertionError):frontier(b,d,a,0)
if __name__=='__main__':unittest.main()

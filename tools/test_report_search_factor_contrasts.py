import copy,json,unittest
from report_search_factor_contrasts import ROOT,pairs,summarize
class FactorTests(unittest.TestCase):
 def fixture(self):
  configs=json.loads((ROOT/'search_protocol.json').read_text())['tree']['configurations'];rows=[]
  for c in configs:
   for e in c['checkpoints']:
    for p in ('global','regional'):
     value=.2+{'raw':0,'local':.03,'multiscale':.06}[c['features']]+(0 if p=='global' else .1)
     ident=f'{c["id"]}@{e}/{p}';rows.append(dict(candidate_id=ident,policy=p,feasible=False,metrics={'west':{'area_f1':value},'all':{'area_f1':value}}))
  return configs,rows
 def test_matched_effects_keep_policy_and_infeasible_pairs(self):
  configs,rows=self.fixture();contrasts=pairs(configs,rows);self.assertEqual(len(contrasts),648);s=summarize(contrasts)
  self.assertAlmostEqual(s['features:raw->multiscale']['west_median'],.06);self.assertEqual(s['features:raw->multiscale']['both_feasible_pairs'],0);self.assertEqual(s['features:raw->multiscale']['matched_pairs'],72)
  self.assertAlmostEqual(s['domain:pooled->experts']['west_median'],0)
 def test_missing_control_rejected(self):
  c,r=self.fixture()
  with self.assertRaises(AssertionError):pairs(c[1:],r)
 def test_second_changed_parameter_rejected(self):
  c,r=self.fixture()
  for row in c:row['learning_rate']=.03
  c[0]['learning_rate']=.5
  with self.assertRaises(AssertionError):pairs(c,r)
if __name__=='__main__':unittest.main()

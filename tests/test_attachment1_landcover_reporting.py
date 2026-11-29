"""Counterexamples for publication of stale or incomplete numeric verification."""
import importlib.util,json,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('q1report',ROOT/'tools/report_attachment1_landcover_area.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ReceiptTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name).resolve();self.run=self.root/'results/run'
  names=['results/run/analysis/report.json','results/run/analysis/class-scenarios.csv','results/run/analysis/shift-ranges.csv','results/run/analysis/bootstrap.csv','results/run/predictions-manifest.json','tools/verify_attachment1_landcover_area.py']
  for name in names:
   p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
  self.receipt={'status':'passed','source_sha256':{n:m.sha(self.root/n) for n in names}};self.save()
 def save(self):(self.run/'independent-verification.json').write_text(json.dumps(self.receipt))
 def test_current_receipt_accepted_then_modified_class_table_refused(self):
  m.verify_receipt(self.root,self.run)
  (self.run/'analysis/class-scenarios.csv').write_text('changed FP after verification')
  with self.assertRaisesRegex(AssertionError,'stale'):m.verify_receipt(self.root,self.run)
 def test_unverified_bootstrap_refused(self):
  del self.receipt['source_sha256']['results/run/analysis/bootstrap.csv'];self.save()
  with self.assertRaisesRegex(AssertionError,'incomplete'):m.verify_receipt(self.root,self.run)
 def test_changed_verifier_refused(self):
  (self.root/'tools/verify_attachment1_landcover_area.py').write_text('changed verifier')
  with self.assertRaisesRegex(AssertionError,'stale'):m.verify_receipt(self.root,self.run)
if __name__=='__main__':unittest.main()

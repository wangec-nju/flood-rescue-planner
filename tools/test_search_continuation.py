import importlib,json,tempfile,threading,unittest
from pathlib import Path
class ContinuationGateTests(unittest.TestCase):
 def partial_receipt(self,module_name,function,first_name,last_name,record):
  module=importlib.import_module(module_name)
  with tempfile.TemporaryDirectory(prefix='receipt-race-') as directory:
   root=Path(directory).resolve();(root/first_name).write_text(json.dumps(record));last=root/last_name;last.write_text('')
   ready=threading.Event();original=module.os.read
   def read(fd,n):ready.set();return original(fd,n)
   def finish():
    assert ready.wait(5);last.write_text(json.dumps(record))
   thread=threading.Thread(target=finish);module.os.read=read;thread.start()
   try:getattr(module,function)(root)
   finally:ready.set();thread.join(5);module.os.read=original
   self.assertFalse(thread.is_alive())
 def test_partial_queue_json_waits_for_close(self):
  self.partial_receipt('run_search_after_neural','await_queues','neural-bank-slot0.json','neural-bank-slot1.json',dict(status='complete',completed=[1],total_tasks=1))
 def test_partial_admission_json_waits_for_close(self):
  self.partial_receipt('run_search_after_admission','await_admissions','tree-admission.json','neural-admission.json',dict(status='admitted',outer_scores_read=False,selection_sha256='same'))
 def test_different_admission_sources_still_rejected(self):
  from run_search_after_admission import await_admissions
  with tempfile.TemporaryDirectory(prefix='receipt-source-') as directory:
   root=Path(directory).resolve()
   for name,value in [('tree','a'),('neural','b')]:
    (root/f'{name}-admission.json').write_text(json.dumps(dict(status='admitted',outer_scores_read=False,selection_sha256=value)))
   with self.assertRaises(AssertionError):await_admissions(root)
if __name__=='__main__':unittest.main()

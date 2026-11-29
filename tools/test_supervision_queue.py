import threading,unittest
from run_supervision_queue import dispatch,tasks_for
class QueueTests(unittest.TestCase):
 def test_budget_seed_arm_population(self):
  tree={'configurations':[{'id':'t1','budgets':[2048,8192,32768]},{'id':'t2','budgets':[2048,8192,32768]}]}
  nn={'configurations':[{'parent_config_id':'n','arms':['dense_fixed','sparse_cycle','dense_cycle'],'seeds':[1,2,3]}]}
  tasks=tasks_for(tree,nn);self.assertEqual(len(tasks),15)
  self.assertEqual(len([t for t in tasks if t['family']=='tree']),6)
  with self.assertRaises(AssertionError):tasks_for(tree,{'configurations':nn['configurations']*2})
 def test_exactly_once_two_slots(self):
  barrier=threading.Barrier(2,timeout=5);lock=threading.Lock();seen=[];active=0;peak=0;events=[]
  def run(task,slot):
   nonlocal active,peak
   with lock:active+=1;peak=max(peak,active)
   barrier.wait()
   with lock:seen.append((task,slot));active-=1
  dispatch(list(range(8)),run,lambda status,done,fail:events.append((status,list(done),list(fail))))
  self.assertEqual(peak,2);self.assertEqual(sorted(t for t,s in seen),list(range(8)));self.assertEqual({s for t,s in seen},{0,1});self.assertEqual(events[-1][0],'complete')
 def test_failure_preserved_and_not_reported_complete(self):
  events=[]
  def run(task,slot):raise ValueError('synthetic failure')
  with self.assertRaises(RuntimeError):dispatch([1,2,3],run,lambda s,d,f:events.append((s,d,f)))
  self.assertEqual(events[-1][0],'failed');self.assertTrue(events[-1][2]);self.assertFalse(any(s=='complete' for s,d,f in events))
if __name__=='__main__':unittest.main()

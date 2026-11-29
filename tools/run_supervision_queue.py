"""Execute admitted supervision trials with two dynamically filled compute slots.

Requires completed parent queues and actual branch admissions. Never selects
models or reads development labels; failed/partial runs are preserved and refused.
"""
from pathlib import Path
import argparse,concurrent.futures,fcntl,hashlib,json,queue,subprocess,sys,threading
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tasks_for(tree,neural):
 tasks=[]
 for budget in (2048,8192,32768):
  for c in tree['configurations']:
   assert budget in c['budgets'];tasks.append(dict(family='tree',config=c['id'],budget=budget))
 for c in neural['configurations']:
  for arm in c['arms']:
   for seed in c['seeds']:tasks.append(dict(family='neural',config=c['parent_config_id'],arm=arm,seed=seed))
 keys=[json.dumps(t,sort_keys=True) for t in tasks];assert len(keys)==len(set(keys)) and tasks
 return tasks

def execute(task,slot,base):
 family=task['family'];admission=base/(family+'-admission.json');digest=sha(admission)
 if family=='tree':
  folder=base/'tree'/f'{task["config"]}-b{task["budget"]}';record=folder/'training.json';args=['--admission',str(admission),'--config',task['config'],'--budget',str(task['budget'])];runner='tools/run_supervision_tree.py'
  if record.exists():
   r=json.loads(record.read_text());assert r['status']=='trained' and r['binding']['admission_sha256']==digest,'partial/foreign tree fit requires explicit recovery'
  else:subprocess.run([sys.executable,runner,'train']+args,cwd=ROOT,check=True)
  if not (folder/'predictions.json').exists():subprocess.run([sys.executable,runner,'predict']+args,cwd=ROOT,check=True)
  r=json.loads((folder/'predictions.json').read_text());assert r['status']=='complete' and r['binding']['admission_sha256']==digest and r['training_sha256']==sha(record)
  for epoch in (100,400,1600,3200):assert sha(folder/r['scores'][str(epoch)]['file'])==r['scores'][str(epoch)]['sha256']
 else:
  folder=base/'neural'/f'{task["config"]}-{task["arm"]}-s{task["seed"]}';record=folder/'run.json';args=['--config',task['config'],'--arm',task['arm'],'--seed',str(task['seed']),'--worker-slot',str(slot)];runner='tools/run_supervision_neural.py'
  if record.exists():
   r=json.loads(record.read_text());assert r['status']=='complete' and r['final_epoch']==64 and r['binding']['admission_sha256']==digest,'partial/foreign neural fit requires explicit recovery'
  else:subprocess.run([sys.executable,runner,'train','--admission',str(admission)]+args,cwd=ROOT,check=True)
  trained=json.loads(record.read_text());assert trained['status']=='complete' and trained['final_epoch']==64 and trained['binding']['admission_sha256']==digest
  for epoch in (8,32,64):
   receipt=folder/f'prediction-{epoch}.json'
   if not receipt.exists():subprocess.run([sys.executable,runner,'predict']+args+['--epoch',str(epoch)],cwd=ROOT,check=True)
   r=json.loads(receipt.read_text());assert r['status']=='complete' and all(trained['binding'][k]==v for k,v in r['binding'].items()) and r['probabilities_sha256']==sha(folder/f'sample_probs-{epoch}.npy') and r['checkpoint_sha256']==sha(folder/f'checkpoint-{epoch}.pt')

def dispatch(tasks,execute_task,notify):
 pending=queue.Queue()
 for t in tasks:pending.put(t)
 stop=threading.Event();lock=threading.Lock();done=[];failures=[]
 def worker(slot):
  while not stop.is_set():
   try:t=pending.get_nowait()
   except queue.Empty:return
   try:
    execute_task(t,slot)
    with lock:done.append(t);notify('running',list(done),list(failures))
   except Exception as exc:
    with lock:failures.append(dict(task=t,error=str(exc)));stop.set();notify('failed',list(done),list(failures))
    return
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(worker,s) for s in (0,1)]
  for f in futures:f.result()
 notify('failed' if failures else 'complete',done,failures)
 if failures:raise RuntimeError('supervision queue failed; partial evidence preserved')
 assert len(done)==len(tasks)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plan-only',action='store_true');args=ap.parse_args();p=json.loads((ROOT/'search_supervision_followup.json').read_text());base=ROOT/p['output_dir'];parent=ROOT/'results/attachment1-search'
 for family in ('neural-bank','neural-extension'):
  for slot in (0,1):
   r=json.loads((parent/f'{family}-slot{slot}.json').read_text());assert r['status']=='complete' and len(r['completed'])==r['total_tasks'],'parent training still active/incomplete'
 admissions={k:json.loads((base/f'{k}-admission.json').read_text()) for k in ('tree','neural')}
 for a in admissions.values():assert a['status']=='admitted' and a['outer_scores_read'] is False
 tasks=tasks_for(admissions['tree'],admissions['neural'])
 if args.plan_only:print(json.dumps(dict(status='ready',tasks=tasks,training_started=False),indent=2));return
 binding={k:sha(base/f'{k}-admission.json') for k in admissions};lock_path=base/'.supervision-queue.lock'
 with lock_path.open('a') as file:
  fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def notify(status,done,failures):
   record=dict(status=status,total_tasks=len(tasks),completed=done,failures=failures,admission_sha256=binding,script_sha256=sha(Path(__file__)),max_compute_slots=2)
   tmp=base/'queue-progress.tmp.json';tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(base/'queue-progress.json');print(json.dumps(dict(status=status,completed=len(done),total=len(tasks),failures=failures)),flush=True)
  dispatch(tasks,lambda t,s:execute(t,s,base),notify)
if __name__=='__main__':main()

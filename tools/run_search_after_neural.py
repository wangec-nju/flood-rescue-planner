"""Advance only after both complete initial neural queues; never score a partial bank."""
from pathlib import Path
import argparse,json,subprocess,sys,os,ctypes
ROOT=Path(__file__).resolve().parents[1]
def await_queues(base):
 # Kernel notifications rather than polling or sleeping. Some producers write
 # receipts directly, so a transient partial JSON must wait for the next close.
 libc=ctypes.CDLL(None,use_errno=True);libc.inotify_init1.argtypes=[ctypes.c_int];libc.inotify_init1.restype=ctypes.c_int;libc.inotify_add_watch.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_uint32];libc.inotify_add_watch.restype=ctypes.c_int
 fd=libc.inotify_init1(os.O_CLOEXEC)
 if fd<0:raise OSError(ctypes.get_errno(),'inotify_init1 failed')
 try:
  if libc.inotify_add_watch(fd,os.fsencode(base),0x8|0x80|0x400)<0:raise OSError(ctypes.get_errno(),'inotify_add_watch failed')
  while True:
   states=[]
   for s in (0,1):
    try:record=json.loads((base/f'neural-bank-slot{s}.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):record={}
    states.append(record)
   if any(r.get('status')=='failed' for r in states):raise RuntimeError('initial neural queue failed; continuation refused')
   if all(r.get('status')=='complete' and len(r['completed'])==r['total_tasks'] for r in states):return
   os.read(fd,65536)
   if not base.is_dir():raise RuntimeError('watched result directory disappeared')
 finally:os.close(fd)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--from-step',type=int,choices=range(12),default=0);ap.add_argument('--await-queues',action='store_true');a=ap.parse_args();b='results/attachment1-search'
 if a.await_queues:
  print('AWAITING BOTH INITIAL NEURAL QUEUES VIA FILESYSTEM EVENTS; NO ADDITIONAL TRAINING STARTED',flush=True);await_queues(ROOT/b)
 for slot in (0,1):
  record=json.loads((ROOT/b/f'neural-bank-slot{slot}.json').read_text());assert record['status']=='complete' and len(record['completed'])==record['total_tasks']
 steps=[
 ['tools/seal_search_bank.py','--scope','complete_base_bank'],
 ['tools/verify_search_predictions.py','--bank',b+'/banks/complete-base.json','--output',b+'/complete-base-verification.json'],
 ['tools/search_selection.py','--bank',b+'/banks/complete-base.json','--output',b+'/base-inner-selection.json','--include-final'],
 ['tools/run_search_neural_extensions.py','admit','--selection',b+'/base-inner-selection.json'],
 None,
 ['tools/extend_search_bank.py','extensions','--base',b+'/banks/complete-base.json'],
 ['tools/verify_search_added_predictions.py','--bank',b+'/banks/extended.json','--parent-verification',b+'/complete-base-verification.json','--output',b+'/extended-verification.json'],
 ['tools/search_selection.py','--bank',b+'/banks/extended.json','--output',b+'/extended-inner-selection.json','--include-final'],
 ['tools/extend_search_bank.py','ensembles','--base',b+'/banks/extended.json','--selection',b+'/extended-inner-selection.json'],
 ['tools/verify_search_added_predictions.py','--bank',b+'/banks/ensembled.json','--parent-verification',b+'/complete-base-verification.json','--output',b+'/ensembled-verification.json'],
 ['tools/search_selection.py','--bank',b+'/banks/ensembled.json','--output',b+'/ensembled-inner-selection.json','--include-final'],
 ['tools/admit_supervision_search.py','--selection',b+'/ensembled-inner-selection.json']]
 for i in range(a.from_step,len(steps)):
  print('POST-NEURAL STEP',i,steps[i],flush=True)
  if steps[i] is None:
   workers=[subprocess.Popen([sys.executable,'tools/run_search_neural_extensions.py','run','--worker-slot',str(slot)],cwd=ROOT) for slot in (0,1)]
   codes=[w.wait() for w in workers]
   if any(codes):raise SystemExit(next(c for c in codes if c))
  else:
   result=subprocess.run([sys.executable]+steps[i],cwd=ROOT)
   if result.returncode:raise SystemExit(result.returncode)
 print('INITIAL AND BUDGET-EXTENDED BANKS SEALED; SUPERVISION FOLLOW-UP ADMITTED; FULL-PIXEL STUDY STILL PENDING',flush=True)
if __name__=='__main__':main()

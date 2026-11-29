"""Continue admitted supervision fits and inner diagnostics; stop before outer evaluation."""
from pathlib import Path
import argparse,ctypes,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def await_admissions(base):
 libc=ctypes.CDLL(None,use_errno=True);libc.inotify_init1.argtypes=[ctypes.c_int];libc.inotify_init1.restype=ctypes.c_int;libc.inotify_add_watch.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_uint32];libc.inotify_add_watch.restype=ctypes.c_int
 fd=libc.inotify_init1(os.O_CLOEXEC)
 if fd<0:raise OSError(ctypes.get_errno(),'inotify_init1')
 try:
  if libc.inotify_add_watch(fd,os.fsencode(base),0x8|0x80|0x400)<0:raise OSError(ctypes.get_errno(),'inotify_add_watch')
  while True:
   files=[base/(family+'-admission.json') for family in ('tree','neural')]
   records=[]
   for path in files:
    try:records.append(json.loads(path.read_text()))
    except (FileNotFoundError,json.JSONDecodeError):break
   if len(records)==2:
    assert all(r['status']=='admitted' and r['outer_scores_read'] is False for r in records);assert records[0]['selection_sha256']==records[1]['selection_sha256'];return
   os.read(fd,65536)
   if not base.is_dir():raise RuntimeError('supervision directory disappeared')
 finally:os.close(fd)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--await-admissions',action='store_true');ap.add_argument('--from-step',type=int,choices=range(5),default=0);a=ap.parse_args();b='results/attachment1-search';f=b+'/supervision'
 if a.await_admissions:
  print('AWAITING VERIFIED PARENT BANK AND BOTH SUPERVISION ADMISSIONS VIA FILESYSTEM EVENTS; NO ADDITIONAL COMPUTE STARTED',flush=True);await_admissions(ROOT/f)
 steps=[
 ['tools/run_supervision_queue.py'],
 ['tools/seal_supervision_bank.py','--parent',b+'/banks/ensembled.json','--tree-admission',f+'/tree-admission.json','--neural-admission',f+'/neural-admission.json','--output',b+'/banks/supervision.json'],
 ['tools/verify_supervision_predictions.py','--bank',b+'/banks/supervision.json','--parent-verification',b+'/ensembled-verification.json','--output',f+'/prediction-verification.json'],
 ['tools/search_selection.py','--bank',b+'/banks/supervision.json','--output',f+'/inner-selection.json','--include-final'],
 ['tools/diagnose_search_budgets.py','--selection',f+'/inner-selection.json','--output',f+'/budget-diagnostics.json']]
 for i in range(a.from_step,len(steps)):
  print('SUPERVISION CONTINUATION STEP',i,steps[i],flush=True);r=subprocess.run([sys.executable]+steps[i],cwd=ROOT)
  if r.returncode:raise SystemExit(r.returncode)
 print('SUPERVISION INNER DIAGNOSTICS READY: REVIEW FURTHER-BUDGET SIGNALS BEFORE SEALING FINAL OUTER EVALUATION; NO OUTER SCORE EMITTED',flush=True)
if __name__=='__main__':main()

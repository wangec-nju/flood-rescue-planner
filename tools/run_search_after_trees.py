"""Continue the admitted tree branch, then give that compute slot to NN worker 1."""
from pathlib import Path
import argparse,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--from-step',type=int,choices=range(6),default=0);a=ap.parse_args();b='results/attachment1-search';progress=json.loads((ROOT/b/'tree-bank-slot0.json').read_text());assert progress['status']=='complete' and len(progress['completed'])==36
 steps=[['tools/seal_search_bank.py','--scope','tree_family'],['tools/verify_search_predictions.py','--bank',b+'/banks/tree-base.json','--output',b+'/tree-prediction-verification.json'],['tools/search_selection.py','--bank',b+'/banks/tree-base.json','--output',b+'/tree-inner-selection.json','--include-final'],['tools/admit_search_tree_extensions.py','--selection',b+'/tree-inner-selection.json'],['tools/run_search_tree_extensions.py'],['tools/run_search_bank.py','neural','--worker-slot','1']]
 for i in range(a.from_step,len(steps)):
  print('CONTINUATION STEP',i,steps[i],flush=True);r=subprocess.run([sys.executable]+steps[i],cwd=ROOT)
  if r.returncode:raise SystemExit(r.returncode)
 print('TREE EXTENSIONS AND NN SLOT1 COMPLETE',flush=True)
if __name__=='__main__':main()

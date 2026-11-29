"""Run every predeclared architecture/seed once, serially; never select by results."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'structure_protocol.json'
BASE=ROOT/'results/attachment1-structure'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    protocol=json.loads(P.read_text());start=time.time()
    pinned={str(p.relative_to(ROOT)):sha(p) for p in (P,ROOT/'structure_split.json',ROOT/'tools/run_structure_experiment.py',ROOT/'tools/structure_models.py')}
    runs=[]
    for name,cfg in protocol['models'].items():
        for seed in cfg['seeds']:
            for path,h in pinned.items():assert sha(ROOT/path)==h,('frozen input changed',path)
            path=BASE/'runs'/f'{name}-s{seed}';item={'model':name,'seed':seed,'output':str(path.relative_to(ROOT))}
            if path.exists():
                info=json.loads((path/'run.json').read_text());assert info['status']=='complete'
                assert info['protocol_sha256']==pinned['structure_protocol.json']
                assert all(info['script_hashes'][k]==v for k,v in pinned.items() if k.startswith('tools/'))
                item['execution']='already_complete'
            else:
                print(f'START {name} seed={seed}',flush=True)
                t=time.time();r=subprocess.run([sys.executable,str(ROOT/'tools/run_structure_experiment.py'),'--model',name,'--seed',str(seed)],cwd=ROOT)
                item.update(exit_code=r.returncode,wall_seconds=time.time()-t,execution='new_run')
                if r.returncode:
                    (BASE/'suite-progress.json').write_text(json.dumps({'status':'failed','runs':runs,'failed':item,'pinned':pinned},indent=2)+'\n')
                    raise SystemExit(r.returncode)
            runs.append(item)
            (BASE/'suite-progress.json').write_text(json.dumps({'status':'running','runs':runs,'pinned':pinned,'elapsed_seconds':time.time()-start},indent=2)+'\n')
            print(f'COMPLETE {len(runs)}/12 {name} seed={seed}',flush=True)
    (BASE/'suite-progress.json').write_text(json.dumps({'status':'complete','runs':runs,'pinned':pinned,'elapsed_seconds':time.time()-start},indent=2)+'\n')
if __name__=='__main__':main()

"""Read training evidence only; never use losses to select a model or score dev data."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def read_json(path):
 raw=path.read_bytes();return json.loads(raw),hashlib.sha256(raw).hexdigest()
def epoch_summary(path):
 raw=path.read_bytes();lines=raw.splitlines(keepends=True);complete=[json.loads(line) for line in lines if line.endswith(b'\n')]
 epochs=[r['epoch'] for r in complete];assert len(epochs)==len(set(epochs)) and epochs==sorted(epochs)
 assert not epochs or epochs==list(range(epochs[0],epochs[-1]+1)),'missing epoch in captured log'
 return dict(first_logged_epoch=min(epochs,default=None),log_snapshot_sha256=hashlib.sha256(raw).hexdigest(),logged_epochs=len(epochs),last_logged_epoch=max(epochs,default=None),epoch_wall_seconds_sum=sum(r['epoch_seconds'] for r in complete),first_training_probe_bce=complete[0]['probe_bce'] if complete else None,last_training_probe_bce=complete[-1]['probe_bce'] if complete else None,incomplete_trailing_line_ignored=bool(lines and not lines[-1].endswith(b'\n')))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output).resolve();assert out.is_relative_to(ROOT) and not out.exists();p,ph=read_json(ROOT/'search_protocol.json');base=ROOT/p['output_dir'];records=[]
 extension_path=base/'neural-extension-admission.json';extension_admission=read_json(extension_path)[0] if extension_path.exists() else None
 for cfg in p['neural']['configurations']:
  for seed in cfg['seeds']:
   folder=base/'neural'/f'{cfg["id"]}-s{seed}'
   for phase,meta,log in [('initial','run.json','epochs.jsonl'),('extension128','run-extension.json','epochs-extension.jsonl')]:
    if not (folder/meta).exists():
     if phase=='initial' or (extension_admission is not None and cfg['id'] in extension_admission['configurations']):records.append(dict(phase=phase,config=cfg['id'],architecture=cfg['architecture'],seed=seed,status='not_started'))
     continue
    r,rh=read_json(folder/meta);assert r['configuration']==cfg and r['seed']==seed and r['binding']['protocol_sha256']==ph
    row=dict(phase=phase,config=cfg['id'],architecture=cfg['architecture'],seed=seed,status=r['status'],record_path=str((folder/meta).relative_to(ROOT)),record_snapshot_sha256=rh)
    if (folder/log).exists():row.update(epoch_summary(folder/log))
    if r['status']=='complete':assert row['first_logged_epoch']==(1 if phase=='initial' else 65) and row['last_logged_epoch']==r['final_epoch'] and row['logged_epochs']==64
    records.append(row)
 summary={}
 for phase in ('initial','extension128'):
  for arch in sorted({c['architecture'] for c in p['neural']['configurations']}):
   rows=[r for r in records if r['phase']==phase and r['architecture']==arch];done=[r for r in rows if r['status']=='complete']
   summary[phase+':'+arch]=dict(complete=len(done),running=sum(r['status']=='running' for r in rows),not_started=None if phase=='extension128' and extension_admission is None else sum(r['status']=='not_started' for r in rows),completed_epoch_wall_seconds_sum=sum(r['epoch_wall_seconds_sum'] for r in done))
 result=dict(status='training_snapshot',protocol_sha256=ph,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),summary=summary,runs=records,development_labels_read=False,model_selection_performed=False,limitations=['Epoch wall times from parallel jobs are added; this is not experiment elapsed time or CPU-hours.','Timing excludes some startup, hashing, checkpoint and prediction costs; not an equal-cost architecture benchmark.','Common probe is training-only; loss changes do not establish validation improvement.','Snapshots of active logs are allowed and explicitly marked.'])
 with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps(summary))
if __name__=='__main__':main()

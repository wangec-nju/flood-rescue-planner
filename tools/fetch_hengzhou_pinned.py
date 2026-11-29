"""Resume a pinned partial checkout through immutable raw URLs; verify Git blob SHA1.
Already matching files are never rewritten. Failed partial downloads are retained.
"""
import argparse,concurrent.futures,hashlib,json,subprocess,urllib.request
from pathlib import Path
from watch_hengzhou_audit import git_blob_matches
from audit_hengzhou_rasters import COMMIT,digest

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--receipt',type=Path,required=True);a=ap.parse_args();repo=a.repo.resolve();data=(repo/'data/hengzhou').resolve();assert not a.receipt.exists();assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==COMMIT
 records=[]
 for item in subprocess.check_output(['git','ls-tree','-rz','HEAD','--','data/hengzhou'],cwd=repo).split(b'\0'):
  if item:
   meta,path=item.split(b'\t',1);records.append((path.decode(),meta.decode().split()[2]))
 def one(pair):
  name,blob=pair;p=(repo/name).resolve();assert p.is_relative_to(data)
  if git_blob_matches(p,blob):return dict(file=name,status='already-matching',git_blob_sha1=blob,sha256=digest(p),bytes=p.stat().st_size)
  if p.exists():return dict(file=name,status='failed',reason='existing file differs from pinned Git object; left untouched')
  url=f'https://raw.githubusercontent.com/wangec-nju/flood-rescue-planner/{COMMIT}/{name}';errors=[]
  for attempt in range(1,4):
   partial=p.with_name(p.name+f'.download-attempt-{attempt}');assert partial.resolve().is_relative_to(data)
   if partial.exists():errors.append('attempt path already exists');continue
   try:
    request=urllib.request.Request(url,headers={'User-Agent':'flood-rescue-data-audit','Accept-Encoding':'identity'})
    with urllib.request.urlopen(request,timeout=120) as source,partial.open('xb') as out:
     while True:
      chunk=source.read(1024*1024)
      if not chunk:break
      out.write(chunk)
    if not git_blob_matches(partial,blob):raise ValueError('download differs from pinned Git blob')
    if p.exists():raise ValueError('target appeared during download; refuse overwrite')
    partial.replace(p)
    print(json.dumps({'downloaded':name,'bytes':p.stat().st_size,'attempt':attempt}),flush=True)
    return dict(file=name,status='downloaded-verified',url=url,git_blob_sha1=blob,sha256=digest(p),bytes=p.stat().st_size,attempt=attempt,previous_errors=errors)
   except Exception as e:errors.append(str(e))
  return dict(file=name,status='failed',errors=errors)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:rows=list(executor.map(one,records))
 failed=[r for r in rows if r['status']=='failed'];result=dict(status='complete' if not failed else 'partial',commit=COMMIT,source='https://github.com/wangec-nju/flood-rescue-planner',files=rows,failed=len(failed),script_sha256=digest(Path(__file__)))
 a.receipt.parent.mkdir(parents=True,exist_ok=True)
 with a.receipt.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({'status':result['status'],'files':len(rows),'failed':len(failed)}),flush=True)
 if failed:raise SystemExit(1)
if __name__=='__main__':main()

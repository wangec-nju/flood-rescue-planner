"""Audit each pinned Git raster after checkout closes it; kernel events, no busy polling."""
import argparse,ctypes,hashlib,json,os,select,subprocess,time
from pathlib import Path
from audit_hengzhou_rasters import COMMIT,audit_raster,digest

def git_blob_matches(path,expected):
 if not path.is_file():return False
 before=path.stat();h=hashlib.sha1(b'blob '+str(before.st_size).encode()+b'\0')
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 after=path.stat()
 return before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns and h.hexdigest()==expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args();repo=a.repo.resolve();dest=a.output_dir.resolve()
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==COMMIT
 data=repo/'data/hengzhou';g=json.loads((data/'grid.json').read_text());records=[]
 for line in subprocess.check_output(['git','ls-tree','-rz','HEAD','--','data/hengzhou'],cwd=repo).split(b'\0'):
  if not line:continue
  meta,name=line.split(b'\t',1);name=name.decode()
  if name.endswith('.tif'):records.append((name,meta.decode().split()[2]))
 assert len(records)==41,'unexpected pinned raster inventory';dest.mkdir(parents=True,exist_ok=False)
 libc=ctypes.CDLL(None,use_errno=True);fd=libc.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
 if fd<0:raise OSError(ctypes.get_errno(),'inotify initialization')
 if libc.inotify_add_watch(fd,os.fsencode(data),0x8|0x80|0x100)<0:raise OSError(ctypes.get_errno(),'watch data directory')
 poller=select.poll();poller.register(fd,select.POLLIN);deadline=time.monotonic()+7200;rows=[]
 try:
  for name,expected in records:
   p=repo/name
   if not git_blob_matches(p,expected):print(json.dumps({'status':'waiting-checkout','file':name}),flush=True)
   while not git_blob_matches(p,expected):
    if time.monotonic()>deadline:raise TimeoutError('pinned checkout did not complete')
    if poller.poll(30000):
     try:os.read(fd,65536)
     except BlockingIOError:pass
   row=audit_raster(p,g);assert git_blob_matches(p,expected),'source Git object changed during audit';row['git_blob_sha1']=expected
   with (dest/(p.name+'.json')).open('x') as f:json.dump(row,f,indent=2,allow_nan=False);f.write('\n')
   rows.append(row);print(json.dumps({'done':len(rows),'total':len(records),'file':p.name,'grid_ok':row['matches_declared_grid'],'clear_pixels':row.get('clear_quality_pixels')}),flush=True)
 finally:os.close(fd)
 result=dict(status='complete',source_commit=COMMIT,source_repository='https://github.com/wangec-nju/flood-rescue-planner',data_path=str(data),grid=g,projected_grid_area_km2=g['W']*g['H']*.0001,area_is_administrative_boundary=False,raster_count=len(rows),all_git_objects_match=True,rasters=rows,missing_release_files=[n for n in ('s2_pre_mosaic.tif','static_dem.tif','static_hand.tif','static_slope.tif') if not (data/n).exists()],source_model_directly_compatible=False,index_inverse='(stored-101)/100; zero missing',scripts={Path(__file__).name:digest(Path(__file__)), 'audit_hengzhou_rasters.py':digest(Path(__file__).with_name('audit_hengzhou_rasters.py'))})
 with (dest/'manifest.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()

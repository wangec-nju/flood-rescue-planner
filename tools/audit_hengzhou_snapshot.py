#!/usr/bin/env python3
"""Audit local Hengzhou bytes against a pinned Git tree without checkout or fetching."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

from audit_hengzhou_rasters import audit_raster, digest

SOURCE_COMMIT = '316f5c36bf80300108fcefc9bcec7ad6bd6691ad'
TREE_PREFIX = PurePosixPath('data/hengzhou')
RELEASE_NAMES = ('s2_pre_mosaic.tif','static_dem.tif','static_slope.tif','static_hand.tif')


def git(repo, *args):
    env = dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_TERMINAL_PROMPT='0')
    result = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, env=env)
    if result.returncode:
        raise RuntimeError(f'git {" ".join(args)} failed: {result.stderr.decode(errors="replace").strip()}')
    return result.stdout


def tree_inventory(repo, commit):
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('source commit must be a full lowercase 40-character SHA1')
    try:
        git(repo,'cat-file','-e',commit+'^{commit}')
        raw = git(repo,'ls-tree','-rz',commit,'--',str(TREE_PREFIX))
    except RuntimeError as exc:
        raise RuntimeError(f'Pinned commit/tree unavailable locally: {commit}. Explicit metadata recovery: git -C {repo} fetch --depth=1 --filter=blob:none origin {commit}. No checkout required. {exc}') from exc
    records=[]
    for record in raw.split(b'\0'):
        if not record: continue
        meta,name = record.split(b'\t',1)
        mode,kind,sha = meta.decode().split()
        path=PurePosixPath(name.decode())
        relative=path.relative_to(TREE_PREFIX)
        if kind!='blob' or mode not in ('100644','100755') or '..' in relative.parts:
            raise ValueError(f'unsupported tree entry: {name!r}')
        records.append({'repository_path':str(path),'relative_path':str(relative),'git_blob_sha1':sha,'mode':mode})
    tifs=[r for r in records if r['relative_path'].endswith('.tif')]
    names={r['relative_path'] for r in records}
    if len(tifs)!=41 or not {'grid.json','roadgraph.pkl','README.md'}.issubset(names):
        raise ValueError(f'pinned inventory must contain 41 TIFFs plus grid.json/roadgraph.pkl/README.md; found {len(tifs)} TIFFs and {len(records)} entries')
    if names.intersection(RELEASE_NAMES):
        raise ValueError('Release assets unexpectedly present in pinned Git tree')
    return records


def file_binding(path):
    before=path.stat()
    sha1=hashlib.sha1(b'blob '+str(before.st_size).encode()+b'\0');sha256=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            sha1.update(chunk);sha256.update(chunk)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
        raise ValueError(f'file changed during hashing: {path}')
    return {'bytes':after.st_size,'git_blob_sha1':sha1.hexdigest(),'sha256':sha256.hexdigest()}


def reject_sidecars(path):
    import rasterio
    with rasterio.open(path) as ds:
        if ds.driver!='GTiff' or any(Path(p).resolve()!=path.resolve() for p in ds.files):
            raise ValueError(f'not a self-contained GeoTIFF: {path}')
    for sidecar in [Path(str(path)+s) for s in ('.aux.xml','.ovr','.msk')] + [path.with_suffix(s) for s in ('.tfw','.tifw','.wld','.aux','.xml')]:
        if sidecar.exists(): raise ValueError(f'unbound sidecar: {sidecar}')


def audit(repo, data_dir, commit, output_dir):
    repo=Path(repo).resolve(); data_dir=Path(data_dir).resolve(); output_dir=Path(output_dir).resolve()
    if output_dir.exists(): raise FileExistsError(f'refusing existing output directory: {output_dir}')
    output_dir.mkdir(parents=True)
    result={'status':'failed','complete':False,'source_commit':commit,'data_root':str(data_dir),'data_path':str(data_dir),'all_git_objects_match':False,'rasters':[]}
    try:
        head=git(repo,'rev-parse','HEAD').decode().strip()
        records=tree_inventory(repo,commit)
        scripts={str(Path(__file__).resolve()):digest(Path(__file__)),str(Path(__file__).with_name('audit_hengzhou_rasters.py').resolve()):digest(Path(__file__).with_name('audit_hengzhou_rasters.py'))}
        bound=[]
        for entry in records:
            path=data_dir/entry['relative_path']
            actual=file_binding(path)
            if actual['git_blob_sha1']!=entry['git_blob_sha1']:
                raise ValueError(f'Git blob mismatch: {path}; expected {entry["git_blob_sha1"]}, found {actual["git_blob_sha1"]}')
            bound.append({**entry,**actual,'path':str(path)})
        grid=json.loads((data_dir/'grid.json').read_text())
        for entry in bound:
            path=Path(entry['path'])
            if path.suffix.lower()!='.tif':continue
            reject_sidecars(path)
            row=audit_raster(path,grid)
            if row['sha256']!=entry['sha256'] or not row['matches_declared_grid']:
                raise ValueError(f'raster changed or grid mismatch: {path}')
            row['git_blob_sha1']=entry['git_blob_sha1']
            result['rasters'].append(row)
            (output_dir/(path.name+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'audited':len(result['rasters']),'file':path.name}),flush=True)
        for entry in bound:
            if file_binding(Path(entry['path']))['sha256']!=entry['sha256']:
                raise ValueError(f'input changed during audit: {entry["path"]}')
            if entry['relative_path'].endswith('.tif'):reject_sidecars(Path(entry['path']))
        if git(repo,'rev-parse','HEAD').decode().strip()!=head:
            raise ValueError('repository HEAD changed externally during audit')
        if any(digest(Path(p))!=sha for p,sha in scripts.items()):raise ValueError('audit tool changed during run')
        result.update(status='complete',complete=True,all_git_objects_match=True,grid=grid,raster_count=len(result['rasters']),git_objects=bound,source_repository=str(repo),head_before=head,head_after=head,scripts=scripts,projected_grid_area_km2=grid['W']*grid['H']*.0001,area_is_administrative_boundary=False,source_model_directly_compatible=False,release_assets={'scope':'not members of source commit; separately pinned release receipts required','names':list(RELEASE_NAMES)},missing_release_files=[n for n in RELEASE_NAMES if not (data_dir/n).exists()])
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
        (output_dir/'manifest.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        raise
    (output_dir/'manifest.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--data-dir',type=Path,default=Path('data/hengzhou'))
    p.add_argument('--source-commit',default=SOURCE_COMMIT)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();audit(a.repo,a.data_dir,a.source_commit,a.output_dir)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""One-command, fail-closed Hengzhou Q2-Q4 analysis from a normal Git checkout."""
import argparse
import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

from audit_hengzhou_snapshot import SOURCE_COMMIT, RELEASE_NAMES, tree_inventory, file_binding, git, snapshot_path, snapshot_copies, archived_readme
from audit_hengzhou_rasters import digest
from fetch_hengzhou_release import PINS

POP_BLOB='52821aab117fb147d4ff51611e30763bbe7dc48e'
POP_SIZE=1088285
TOOL_NAMES=('hengzhou_data_paths.py','audit_hengzhou_snapshot.py','audit_hengzhou_rasters.py','fetch_hengzhou_release.py','analyze_hengzhou_candidates.py','verify_hengzhou_candidates.py','analyze_hengzhou_optical_baseline.py','verify_hengzhou_optical_baseline.py','assess_hengzhou_q23.py','analyze_hengzhou_population.py','inspect_hengzhou_roadgraph.py','analyze_hengzhou_road_samples.py','assess_hengzhou_q4.py','flood_assessment_core.py','run_hengzhou_q234.py')


def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def write_receipt(path, receipt):
    temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    temp.replace(path)


def resolve_under(repo,path):
    path=Path(path)
    return (path if path.is_absolute() else repo/path).resolve()


def stage_plan(repo,data,release,population,out,python,commit=SOURCE_COMMIT,road_edge_csv=False):
    def cmd(tool,*args):return [str(python),str(repo/'tools'/tool),*map(str,args)]
    def stage(name,command,artifact=None,status=None):return {'name':name,'command':command,'artifact':str(artifact) if artifact else None,'expected_status':status}
    audit=out/'audit';c=out/'candidates';v=out/'candidate-verification.json';b=out/'optical-baseline';bv=out/'baseline-verification.json';q=out/'q23'
    p=out/'population-on-unvalidated-candidates.json';csv=out/'population-on-unvalidated-candidates.grid-1km.csv'
    sar=[c/f'sar_2026-07-04_to_2026-07-16_C{k}.tif' for k in (1,2,3)]
    s2=[c/f's2_2026-07-{d}_candidate.tif' for d in ('12','13','25')]
    optical=[b/f'provided_baseline_to_s2_2026-07-{d}_candidate_change.tif' for d in ('13','25')]
    fusion=[q/'fusion_new_consensus.tif',q/'fusion_new_union.tif']
    transitions=list(zip(('C1','C2','C3','O13','O25'),sar+optical))
    qcommand=cmd('assess_hengzhou_q23.py','--grid',data/'grid.json','--sar-diagnostics',c/'diagnostics.json','--candidate-receipt',v,'--baseline-report',b/'report.json','--fusion-sar',sar[1],'--fusion-optical',optical[0],'--output-dir',q)
    for label,path in transitions:qcommand+=['--transition',f'{label}:{path}']
    pcommand=cmd('analyze_hengzhou_population.py','--population',population,'--output',p,'--grid-csv',csv,'--batch-size','256')
    for kind,paths in [('sar',sar),('s2',s2),('transition',optical),('binary',fusion)]:
        for path in paths:pcommand+=['--candidate',f'{kind}:{path}']
    for path in fusion:pcommand+=['--binary-new',str(path)]
    road=cmd('analyze_hengzhou_road_samples.py','--roads',out/'roadgraph/roadgraph_numeric.npz','--grid',data/'grid.json','--output',out/'road-samples')
    if road_edge_csv:road+=['--edge-csv']
    for path in sar:road+=['--sar',str(path)]
    for path in s2:road+=['--s2',str(path)]
    return [
        stage('audit',cmd('audit_hengzhou_snapshot.py','--repo',repo,'--data-dir',data,'--source-commit',commit,'--output-dir',audit),audit/'manifest.json','complete'),
        stage('candidates',cmd('analyze_hengzhou_candidates.py','--data-dir',data,'--output-dir',c,'--audit-manifest',audit/'manifest.json'),c/'diagnostics.json','completed_unvalidated'),
        stage('candidate-independent-verification',cmd('verify_hengzhou_candidates.py','--data-dir',data,'--candidate-dir',c,'--output',v),v,'passed_numerical_spatial_consistency'),
        stage('optical-baseline-with-terrain',cmd('analyze_hengzhou_optical_baseline.py','--data-dir',data,'--release-dir',release,'--candidate-dir',c,'--candidate-receipt',v,'--audit-manifest',audit/'manifest.json','--output-dir',b,'--include-terrain'),b/'report.json','completed_unvalidated'),
        stage('baseline-independent-verification',cmd('verify_hengzhou_optical_baseline.py','--report',b/'report.json','--data-dir',data,'--candidate-dir',c,'--output',bv),bv,'passed_numerical_spatial_consistency'),
        stage('q23',qcommand,q/'report.json'),
        stage('population-ten-maps',pcommand,p),
        stage('roadgraph-safe-extraction',cmd('inspect_hengzhou_roadgraph.py',snapshot_path(data,'roadgraph.pkl',require_exists=False),'--grid',data/'grid.json','--output',out/'roadgraph'),out/'roadgraph/inspection.json','extracted'),
        stage('road-samples-six-original-maps',road,out/'road-samples/road_sample_candidates.json'),
        stage('q4-without-anchors',cmd('assess_hengzhou_q4.py','--q23-dir',q,'--population-csv',csv,'--population-json',p,'--output',out/'q4'),out/'q4/report.json'),
    ]


def ensure_unchanged(bindings):
    for path,sha in bindings.items():
        if not Path(path).is_file() or digest(Path(path))!=sha:
            raise ValueError(f'bound input/tool changed: {path}')


def execute_stages(plan,repo,out,receipt,bound_tools,run=subprocess.run):
    """Run synchronously, stop on first failure, persist the failed stage before raising."""
    logs=out/'logs';logs.mkdir()
    receipt_path=out/'execution-receipt.json'
    for step in plan:
        ensure_unchanged(bound_tools)
        record={**step,'started_at':now(),'returncode':None,'status':'running'}
        receipt['stages'].append(record);write_receipt(receipt_path,receipt)
        log=logs/(step['name']+'.log');record['log']=str(log)
        print(json.dumps({'stage':step['name'],'command':step['command']},ensure_ascii=False),flush=True)
        try:
            with log.open('x') as f:
                completed=run(step['command'],cwd=repo,stdout=f,stderr=subprocess.STDOUT,check=False)
            record['returncode']=completed.returncode
            if completed.returncode!=0:raise RuntimeError(f'stage {step["name"]} failed with exit {completed.returncode}; see {log}')
            if step.get('artifact'):
                artifact=Path(step['artifact'])
                obj=json.loads(artifact.read_text())
                if step.get('expected_status') and obj.get('status')!=step['expected_status']:
                    raise ValueError(f'stage {step["name"]} artifact status does not pass')
                record['artifact_sha256']=digest(artifact)
            ensure_unchanged(bound_tools)
            record['status']='passed';record['ended_at']=now()
        except Exception as exc:
            record.update(status='failed',ended_at=now(),error=f'{type(exc).__name__}: {exc}')
            receipt.update(status='failed',ended_at=now());write_receipt(receipt_path,receipt)
            raise
        write_receipt(receipt_path,receipt)


def preflight(repo,data,release,population,commit,fetch,receipt,out):
    if commit!=SOURCE_COMMIT:raise ValueError('Downstream production tools are pinned to '+SOURCE_COMMIT)
    head=git(repo,'rev-parse','HEAD').decode().strip()
    try:records=tree_inventory(repo,commit)
    except RuntimeError:
        command=['git','-C',str(repo),'fetch','--depth=1','--filter=blob:none','origin',commit]
        receipt['metadata_fetch_command']=command
        if not fetch:raise RuntimeError('Pinned metadata unavailable; rerun with --fetch-source-metadata or explicitly run: '+shlex.join(command))
        completed=subprocess.run(command,capture_output=True,text=True,env=dict(os.environ,GIT_TERMINAL_PROMPT='0'))
        receipt['metadata_fetch']={'command':command,'returncode':completed.returncode,'stdout':completed.stdout,'stderr':completed.stderr}
        if completed.returncode:raise RuntimeError('metadata fetch failed; see receipt')
        records=tree_inventory(repo,commit)
    if git(repo,'rev-parse','HEAD').decode().strip()!=head:raise ValueError('HEAD changed during metadata preflight')
    declaration,_=archived_readme(repo,records,commit)
    receipt['historical_readme']=declaration
    current_readme=data/'README.md'
    receipt['current_readme']={'path':str(current_readme),'exists':current_readme.is_file(),'role':'current worktree documentation; not matched to pinned README'}
    bound={}
    if current_readme.is_file():
        current=file_binding(current_readme);receipt['current_readme'].update(current);bound[str(current_readme)]=current['sha256']
    for record in records:
        if record['relative_path']=='README.md':continue
        for path in snapshot_copies(data,record['relative_path']):
            actual=file_binding(path)
            if actual['git_blob_sha1']!=record['git_blob_sha1']:raise ValueError(f'Git source tamper/mismatch: {path}')
            bound[str(path)]=actual['sha256']
    missing=[]
    for name in RELEASE_NAMES:
        path=release/'files'/name; rp=release/(name+'.receipt.json')
        if not path.is_file() or not rp.is_file():missing.append(name);continue
        rec=json.loads(rp.read_text());size,sha=PINS[name]
        if rec.get('status')!='success' or rec.get('name')!=name or path.stat().st_size!=size or digest(path)!=sha or any(rec.get(k)!=sha for k in ('expected_sha256','independent_final_sha256')) or any(rec.get(k)!=size for k in ('expected_size','independent_final_size')):
            raise ValueError(f'Release asset/receipt invalid: {name}')
        bound[str(path)]=sha;bound[str(rp)]=digest(rp)
    if missing:
        receipt['missing_release_assets']=missing
        receipt['release_recovery_command']=[sys.executable,str(repo/'tools/fetch_hengzhou_release.py'),'--out',str(release)]
        raise FileNotFoundError('Release assets/receipts missing: '+', '.join(missing)+'; download command: '+shlex.join(receipt['release_recovery_command'])+' (separate pinned Release assets, not source-commit members)')
    pop_name='hengzhou_worldpop_2026_100m.tif'
    selected_pop=snapshot_path(data,pop_name,require_exists=False)
    if selected_pop.is_file() or (data/pop_name).is_file():
        for local_copy in snapshot_copies(data,pop_name):
            actual=file_binding(local_copy)
            if actual['git_blob_sha1']!=POP_BLOB or actual['bytes']!=POP_SIZE:raise ValueError('Population local-copy pin mismatch')
            bound[str(local_copy)]=actual['sha256']
    pop=file_binding(population)
    if pop['git_blob_sha1']!=POP_BLOB or pop['bytes']!=POP_SIZE:
        raise ValueError('Population bytes do not match c877dd6 pinned blob '+POP_BLOB)
    bound[str(population)]=pop['sha256']
    receipt['head_before']=head;receipt['source_bindings_sha256']=bound
    receipt['population_source']={'commit':'c877dd69443d31c29aa0abf4fb8b69735c7fa455','git_blob_sha1':POP_BLOB,'bytes':POP_SIZE}
    return bound


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--data-dir',type=Path,default=Path('data/hz'))
    p.add_argument('--release-dir',type=Path,required=True,help='Existing pinned asset receipts and files/ directory')
    p.add_argument('--population',type=Path,help='Default: classified exposure/population path, with upstream-compatible legacy flat fallback')
    p.add_argument('--source-commit',default=SOURCE_COMMIT)
    p.add_argument('--out',type=Path,required=True,help='Must not exist')
    p.add_argument('--road-edge-csv',action='store_true',help='Opt in to large per-edge/per-shift road CSV exports; default produces summaries only')
    p.add_argument('--fetch-source-metadata',action='store_true',help='Explicitly permit git fetch of pinned commit/tree metadata; never checks out HEAD')
    a=p.parse_args(argv)
    repo=a.repo.resolve();out=resolve_under(repo,a.out);data=resolve_under(repo,a.data_dir);release=resolve_under(repo,a.release_dir)
    population=resolve_under(repo,a.population) if a.population else snapshot_path(data,'hengzhou_worldpop_2026_100m.tif',require_exists=False)
    if out.exists():raise FileExistsError(f'refusing existing output: {out}')
    out.mkdir(parents=True)
    receipt={'status':'running','started_at':now(),'repo':str(repo),'data_root':str(data),'release_root':str(release),'source_commit':a.source_commit,'analysis_scope':'reproduce original 316f support snapshot plus pinned c877 population and separately pinned Release; newer supplemental datasets excluded','scientific_status':'unvalidated candidates and conditional population overlap, not confirmed flood victims','default_q4_policy':'no external facilities or frozen anchors supplied; formal scores must remain NA','stages':[],'versions':{'python':sys.version,'platform':platform.platform()}}
    receipt_path=out/'execution-receipt.json';write_receipt(receipt_path,receipt)
    try:
        for package in ('numpy','rasterio','pyproj','shapely'):
            receipt['versions'][package]=importlib.metadata.version(package)
        tools={str(repo/'tools'/name):digest(repo/'tools'/name) for name in TOOL_NAMES}
        receipt['tool_sha256']=tools
        sources=preflight(repo,data,release,population,a.source_commit,a.fetch_source_metadata,receipt,out)
        plan=stage_plan(repo,data,release,population,out,sys.executable,a.source_commit,a.road_edge_csv)
        receipt['plan']=plan;write_receipt(receipt_path,receipt)
        execute_stages(plan,repo,out,receipt,tools)
        ensure_unchanged(sources);ensure_unchanged(tools)
        after=git(repo,'rev-parse','HEAD').decode().strip()
        if after!=receipt['head_before']:raise ValueError('HEAD changed externally during pipeline')
        receipt.update(status='completed_unvalidated',ended_at=now(),head_after=after)
        receipt['output_files_sha256']={str(f.relative_to(out)):digest(f) for f in sorted(out.rglob('*')) if f.is_file() and f!=receipt_path and f.suffix!='.tmp'}
        write_receipt(receipt_path,receipt)
        print(json.dumps({'status':receipt['status'],'receipt':str(receipt_path)}))
        return 0
    except Exception as exc:
        receipt.update(status='failed',ended_at=now(),error=f'{type(exc).__name__}: {exc}')
        write_receipt(receipt_path,receipt)
        raise


if __name__=='__main__':main()

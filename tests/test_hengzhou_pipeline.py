"""Small real Git/raster fixtures and mocked pipeline stages; no scientific claims."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS=Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0,str(TOOLS))
import audit_hengzhou_snapshot as audit
import run_hengzhou_q234 as runner
import numpy as np
import rasterio
from affine import Affine


class SnapshotAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.repo=self.root/'repo';self.repo.mkdir();self.data=self.repo/'data/hengzhou';self.data.mkdir(parents=True)
        self.git('init','-q')
        grid={'crs':'EPSG:32649','x0':272290,'y1':2560770,'x1':272300,'y0':2560760,'W':1,'H':1}
        (self.data/'grid.json').write_text(json.dumps(grid));(self.data/'README.md').write_text('fixture, not observations');(self.data/'roadgraph.pkl').write_bytes(b'not loaded by audit')
        for i in range(41):
            with rasterio.open(self.data/f'static_tile_{i:02d}.tif','w',driver='GTiff',height=1,width=1,count=1,dtype='uint8',crs=grid['crs'],transform=Affine(10,0,grid['x0'],0,-10,grid['y1'])) as ds:ds.write(np.array([[i]],dtype=np.uint8),1)
        self.git('add','data');self.git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture')
        self.pin=self.git('rev-parse','HEAD').strip()
        (self.repo/'newer.txt').write_text('HEAD remains newer than pin');self.git('add','newer.txt');self.git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','newer')
        self.head=self.git('rev-parse','HEAD').strip()
    def tearDown(self):self.temp.cleanup()
    def git(self,*args):return subprocess.run(['git','-C',str(self.repo),*args],check=True,capture_output=True,text=True).stdout
    def test_full_local_pinned_audit_without_checkout(self):
        result=audit.audit(self.repo,self.data,self.pin,self.root/'audit')
        self.assertEqual(result['status'],'complete');self.assertTrue(result['all_git_objects_match']);self.assertEqual(result['raster_count'],41)
        self.assertEqual(len(result['git_objects']),44);self.assertEqual(result['data_root'],str(self.data))
        self.assertEqual(self.git('rev-parse','HEAD').strip(),self.head)
        self.assertNotEqual(self.head,self.pin)
        with self.assertRaises(FileExistsError):audit.audit(self.repo,self.data,self.pin,self.root/'audit')
    def test_source_tamper_rejected_before_raster_analysis(self):
        (self.data/'static_tile_00.tif').write_bytes(b'tampered')
        with patch.object(audit,'audit_raster') as analyzer:
            with self.assertRaisesRegex(ValueError,'Git blob mismatch'):audit.audit(self.repo,self.data,self.pin,self.root/'bad')
            analyzer.assert_not_called()
        rec=json.loads((self.root/'bad/manifest.json').read_text());self.assertFalse(rec['all_git_objects_match']);self.assertEqual(rec['status'],'failed')
        self.assertEqual(self.git('rev-parse','HEAD').strip(),self.head)
    def test_missing_pin_explains_metadata_fetch_and_preserves_head(self):
        with self.assertRaisesRegex(RuntimeError,'fetch --depth=1 --filter=blob:none'):
            audit.tree_inventory(self.repo,'0'*40)
        self.assertEqual(self.git('rev-parse','HEAD').strip(),self.head)
    def test_classified_snapshot_archives_old_readme_and_hashes_current(self):
        static=self.data/'reference/static';static.mkdir(parents=True)
        roads=self.data/'infrastructure/roads';roads.mkdir(parents=True)
        for source in list(self.data.glob('*.tif'))+[self.data/'roadgraph.pkl']:
            destination=(roads if source.name=='roadgraph.pkl' else static)/source.name
            self.assertTrue(source.resolve().is_relative_to(self.root));self.assertTrue(destination.resolve().is_relative_to(self.root))
            source.rename(destination)
        (self.data/'README.md').write_text('new classified README, not the historical declaration')
        result=audit.audit(self.repo,self.data,self.pin,self.root/'classified-audit')
        self.assertTrue(result['all_git_objects_match']);self.assertEqual(result['raster_count'],41)
        archive=Path(result['historical_readme']['archive_path'])
        self.assertEqual(archive.read_text(),'fixture, not observations')
        self.assertNotEqual(result['historical_readme']['sha256'],result['current_readme']['sha256'])
        self.assertTrue(all('/reference/static/' in e['path'] for e in result['git_objects'] if e['relative_path'].endswith('.tif')))
        self.assertTrue(any('/infrastructure/roads/' in e['path'] for e in result['git_objects']))
        self.assertEqual(self.git('rev-parse','HEAD').strip(),self.head)
        self.assertIn('hengzhou_data_paths.py',' '.join(result['scripts']))
        receipt={}
        with patch.object(runner,'SOURCE_COMMIT',self.pin):
            with self.assertRaisesRegex(FileNotFoundError,'Release assets/receipts missing'):
                runner.preflight(self.repo,self.data,self.root/'release',self.root/'pop.tif',self.pin,False,receipt,self.root/'run')
        self.assertEqual(receipt['historical_readme']['sha256'],result['historical_readme']['sha256'])
        self.assertEqual(receipt['current_readme']['sha256'],result['current_readme']['sha256'])

    def test_duplicate_different_bytes_are_rejected_before_audit(self):
        import shutil
        static=self.data/'reference/static';static.mkdir(parents=True)
        for source in self.data.glob('*.tif'):shutil.copyfile(source,static/source.name)
        (static/'static_tile_00.tif').write_bytes(b'conflicting classified version')
        with patch.object(audit,'audit_raster') as scan:
            with self.assertRaisesRegex(ValueError,'conflicting flat/classified'):
                audit.audit(self.repo,self.data,self.pin,self.root/'duplicate-bad')
            scan.assert_not_called()

    def test_missing_release_is_separate_clear_gap(self):
        receipt={}
        with patch.object(runner,'SOURCE_COMMIT',self.pin):
            with self.assertRaisesRegex(FileNotFoundError,'Release assets/receipts missing'):
                runner.preflight(self.repo,self.data,self.root/'release',self.root/'pop.tif',self.pin,False,receipt,self.root/'out')
        self.assertEqual(len(receipt['missing_release_assets']),4)
        self.assertIn('--out',receipt['release_recovery_command'])
        self.assertEqual(self.git('rev-parse','HEAD').strip(),self.head)


class PipelineRunnerTests(unittest.TestCase):
    def test_plan_is_sequential_and_types_are_not_mislabelled(self):
        repo=Path('/repo');out=Path('/fresh');plan=runner.stage_plan(repo,repo/'data/hz',Path('/release'),Path('/pop.tif'),out,'python')
        self.assertEqual([s['name'] for s in plan][:6],['audit','candidates','candidate-independent-verification','optical-baseline-with-terrain','baseline-independent-verification','q23'])
        self.assertIn('--include-terrain',plan[3]['command'])
        population=plan[6]['command'];inputs=[population[i+1] for i,x in enumerate(population) if x=='--candidate']
        self.assertEqual([s.split(':',1)[0] for s in inputs],['sar']*3+['s2']*3+['transition']*2+['binary']*2)
        self.assertEqual(population.count('--binary-new'),2)
        road=next(s['command'] for s in plan if s['name']=='road-samples-six-original-maps')
        self.assertEqual(road.count('--sar'),3);self.assertEqual(road.count('--s2'),3)
        self.assertNotIn('--config',plan[-1]['command']);self.assertNotIn('--exposures',plan[-1]['command'])
        self.assertFalse(any('.upstream' in arg or arg=='checkout' for step in plan for arg in step['command']))
    def test_actual_road_cli_chain_and_optional_edge_csv(self):
        # Real subprocesses exercise the exact stage_plan artifact contract.
        import pickle
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=root/'data';data.mkdir()
            grid={'crs':'EPSG:32649','x0':0,'x1':100,'y0':0,'y1':100,'W':10,'H':10}
            (data/'grid.json').write_text(json.dumps(grid))
            graph={'nodes':np.array([[5.,95.],[15.,85.]]),'edges':[(0,1,float(np.sqrt(200)),.2,'road',False,np.array([0,1],dtype='i4'),np.array([0,1],dtype='i4'))]}
            (data/'roadgraph.pkl').write_bytes(pickle.dumps(graph,protocol=4))
            for enabled in (False,True):
                with self.subTest(road_edge_csv=enabled):
                    out=root/str(enabled);out.mkdir();c=out/'candidates';c.mkdir()
                    plan=runner.stage_plan(TOOLS.parent,data,root/'release',root/'pop.tif',out,sys.executable,road_edge_csv=enabled)
                    road_steps=[s for s in plan if s['name'] in ('roadgraph-safe-extraction','road-samples-six-original-maps')]
                    road=road_steps[1]['command']
                    for i,arg in enumerate(road):
                        if arg not in ('--sar','--s2'):continue
                        path=Path(road[i+1])
                        with rasterio.open(path,'w',driver='GTiff',height=10,width=10,count=1,dtype='uint8',crs=grid['crs'],transform=Affine(10,0,0,0,-10,100),nodata=255) as ds:
                            ds.write(np.ones((10,10),dtype=np.uint8),1)
                    receipt={'status':'running','stages':[]}
                    runner.execute_stages(road_steps,TOOLS.parent,out,receipt,{})
                    self.assertEqual([s['returncode'] for s in receipt['stages']],[0,0])
                    self.assertTrue(all(s['status']=='passed' for s in receipt['stages']))
                    self.assertEqual(Path(road_steps[0]['artifact']).name,'inspection.json')
                    self.assertEqual(json.loads((out/'roadgraph/inspection.json').read_text())['status'],'extracted')
                    self.assertFalse((out/'roadgraph/manifest.json').exists())
                    with np.load(out/'roadgraph/roadgraph_numeric.npz',allow_pickle=False) as npz:
                        self.assertEqual(npz['sample_offsets'].tolist(),[0,2])
                    report=json.loads((out/'road-samples/road_sample_candidates.json').read_text())
                    self.assertEqual(len(report['rasters']),6)
                    self.assertEqual(len(list((out/'road-samples').glob('*_edges.csv'))),6 if enabled else 0)
                    self.assertTrue(all(('edge_csv' in r)==enabled for r in report['rasters']))

    def test_actual_road_cli_zero_exit_without_extraction_is_rejected(self):
        import pickle
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=root/'data';data.mkdir();out=root/'out';out.mkdir()
            (data/'roadgraph.pkl').write_bytes(pickle.dumps({'example':[1,2]},protocol=4))
            # Missing companion grid: CLI decodes successfully (exit 0), but cannot extract.
            plan=runner.stage_plan(TOOLS.parent,data,root/'release',root/'pop',out,sys.executable)
            extraction=next(s for s in plan if s['name']=='roadgraph-safe-extraction')
            receipt={'status':'running','stages':[]}
            with self.assertRaisesRegex(ValueError,'artifact status does not pass'):
                runner.execute_stages([extraction],TOOLS.parent,out,receipt,{})
            self.assertEqual(receipt['stages'][0]['returncode'],0)
            self.assertEqual(receipt['stages'][0]['status'],'failed')
            self.assertEqual(json.loads((out/'roadgraph/inspection.json').read_text())['status'],'decoded')
            self.assertFalse((out/'roadgraph/roadgraph_numeric.npz').exists())

    def test_layout_resolution_duplicates_and_plan_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            mapping={'s1_fixture.tif':'observations/sentinel1','s2_fixture.tif':'observations/sentinel2/support_package','ls_fixture.tif':'observations/landsat','static_fixture.tif':'reference/static','hengzhou_worldpop_2026_100m.tif':'exposure/population','roadgraph.pkl':'infrastructure/roads'}
            for filename,collection in mapping.items():
                flat=root/filename;flat.write_bytes(b'same')
                self.assertEqual(audit.snapshot_path(root,filename),flat)
                classified=root/collection/filename;classified.parent.mkdir(parents=True,exist_ok=True)
                if filename!='roadgraph.pkl':
                    with self.assertRaisesRegex(FileNotFoundError,'upstream-selected'):
                        audit.snapshot_path(root,filename)
                classified.write_bytes(b'same')
                self.assertEqual(audit.snapshot_path(root,filename),classified)
                self.assertEqual(audit.snapshot_copies(root,filename),[classified,flat])
                classified.write_bytes(b'different')
                with self.assertRaisesRegex(ValueError,'conflicting flat/classified'):
                    audit.snapshot_path(root,filename)
                classified.write_bytes(b'same')
            population=audit.snapshot_path(root,'hengzhou_worldpop_2026_100m.tif')
            plan=runner.stage_plan(TOOLS.parent,root,root/'release',population,root/'out',sys.executable)
            extraction=next(s for s in plan if s['name']=='roadgraph-safe-extraction')
            self.assertEqual(extraction['command'][2],str(root/'infrastructure/roads/roadgraph.pkl'))
            pstep=next(s for s in plan if s['name']=='population-ten-maps')
            self.assertEqual(pstep['command'][pstep['command'].index('--population')+1],str(population))
            self.assertIn('hengzhou_data_paths.py',runner.TOOL_NAMES)

    def test_stage_nonzero_stops_and_records_failure(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);receipt={'status':'running','stages':[]};calls=[]
            def fake(command,**kwargs):
                calls.append(command);return subprocess.CompletedProcess(command,7 if len(calls)==2 else 0)
            plan=[{'name':str(i),'command':['tool',str(i)],'artifact':None,'expected_status':None} for i in range(3)]
            with self.assertRaisesRegex(RuntimeError,'exit 7'):runner.execute_stages(plan,out,out,receipt,{},run=fake)
            self.assertEqual(len(calls),2);self.assertEqual(receipt['status'],'failed');self.assertEqual(receipt['stages'][-1]['returncode'],7)
            saved=json.loads((out/'execution-receipt.json').read_text());self.assertEqual(saved['stages'][-1]['status'],'failed')
    def test_zero_exit_bad_artifact_stops(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);artifact=out/'artifact.json';artifact.write_text('{"status":"failed"}')
            plan=[{'name':'verify','command':['tool'],'artifact':str(artifact),'expected_status':'passed'}]
            with self.assertRaisesRegex(ValueError,'does not pass'):
                runner.execute_stages(plan,out,out,{'status':'running','stages':[]},{},run=lambda *a,**k:subprocess.CompletedProcess(a[0],0))
    def test_existing_output_rejected_without_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'existing';out.mkdir();sentinel=out/'keep';sentinel.write_text('unchanged')
            with patch.object(runner,'preflight') as preflight:
                with self.assertRaises(FileExistsError):runner.main(['--repo',str(root),'--out',str(out),'--release-dir',str(root/'release')])
                preflight.assert_not_called()
            self.assertEqual(sentinel.read_text(),'unchanged')
    def test_metadata_fetch_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);receipt={}
            with patch.object(runner,'git',return_value=b'abc\n'),patch.object(runner,'tree_inventory',side_effect=RuntimeError('absent')),patch.object(runner.subprocess,'run') as run:
                with self.assertRaisesRegex(RuntimeError,'--fetch-source-metadata'):
                    runner.preflight(root,root/'data',root/'release',root/'pop',runner.SOURCE_COMMIT,False,receipt,root/'out')
                run.assert_not_called()
            self.assertEqual(receipt['metadata_fetch_command'],['git','-C',str(root),'fetch','--depth=1','--filter=blob:none','origin',runner.SOURCE_COMMIT])
            self.assertNotIn('checkout',receipt['metadata_fetch_command'])

    def test_bound_tool_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tool.py';p.write_text('before');binding={str(p):runner.digest(p)};p.write_text('after')
            with self.assertRaisesRegex(ValueError,'changed'):runner.ensure_unchanged(binding)


if __name__=='__main__':unittest.main()

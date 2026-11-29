import importlib.util
from pathlib import Path
import unittest
import numpy as np
import shapely
from affine import Affine
from pyproj import Transformer

spec = importlib.util.spec_from_file_location('population', Path(__file__).resolve().parents[1]/'tools/analyze_hengzhou_population.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class PopulationConservationTests(unittest.TestCase):
    def test_four_way_split_including_unknown(self):
        image = np.array([[0,1],[2,255]],dtype=np.uint8)
        polys = shapely.box(np.array([0.]),np.array([0.]),np.array([20.]),np.array([20.]))
        m,a,o,e,s = p.overlap_batch(polys,[100.],[image],(2,2),Affine(10,0,0,0,-10,20))
        np.testing.assert_allclose(m[0][[0,1,2,255]],[25]*4)
        self.assertEqual(o,0); self.assertEqual(s,400); self.assertLess(e,1e-9)

    def test_partial_roi_does_not_renormalize(self):
        image = np.ones((1,1),dtype=np.uint8)
        polys = shapely.box(np.array([0.]),np.array([0.]),np.array([20.]),np.array([10.]))
        m,a,o,e,s = p.overlap_batch(polys,[100.],[image],(1,1),Affine(10,0,0,0,-10,10))
        self.assertEqual(m[0][1],50); self.assertEqual(o,50)
        self.assertEqual(m[0].sum()+o,100)

    def test_missing_support_not_zero_population(self):
        image = np.array([[1,255]], dtype=np.uint8)
        polys = shapely.box(np.array([0.]),np.array([0.]),np.array([10.]),np.array([10.]))
        m,a,o,e,s = p.overlap_batch(polys,[0.],[image],(1,2),Affine(10,0,0,0,-10,10))
        self.assertEqual(s,100); self.assertEqual(200-s,100)
        self.assertEqual(a[0][1],100); self.assertEqual(a[0][255],0)
        self.assertEqual(m[0].sum(),0)

    def test_rotated_cell_partition(self):
        poly = shapely.polygons([[[2,10],[10,19],[19,10],[10,1]]])
        image = np.array([[0,1],[2,255]],dtype=np.uint8)
        m,a,o,e,s = p.overlap_batch(poly,[93.],[image],(2,2),Affine(10,0,0,0,-10,20))
        self.assertAlmostEqual(m[0].sum()+o,93,places=10)
        self.assertAlmostEqual(s,shapely.area(poly)[0],places=10)

    def test_invalid_counts_and_codes_rejected(self):
        poly = shapely.box(np.array([0.]),np.array([0.]),np.array([10.]),np.array([10.]))
        for count in [-1.,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):
                p.overlap_batch(poly,[count],[np.zeros((1,1),dtype=np.uint8)],(1,1),Affine(10,0,0,0,-10,10))
        for image,kind in [(np.array([[2]],dtype=np.uint8),'s2'),(np.array([[4]],dtype=np.uint8),'sar'),(np.array([[0]],dtype=np.float32),'sar')]:
            with self.assertRaises(ValueError): p.validate_map(image,kind)

    def test_end_to_end_and_wrong_grid_guard(self):
        import tempfile
        import rasterio
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transform = Affine(10,0,0,0,-10,10)
            with rasterio.open(root/'population.tif','w',driver='GTiff',height=1,width=2,count=1,dtype='float32',crs='EPSG:32649',transform=transform,nodata=-99999) as ds:
                ds.write(np.array([[40,-99999]],dtype=np.float32),1)
                ds.update_tags(UNITS='people per cell')
            with rasterio.open(root/'candidate.tif','w',driver='GTiff',height=1,width=2,count=1,dtype='uint8',crs='EPSG:32649',transform=transform,nodata=255) as ds:
                ds.write(np.array([[255,1]],dtype=np.uint8),1)
            with patch.object(p,'TARGET_SHAPE',(1,2)), patch.object(p,'TARGET_TRANSFORM',transform):
                result=p.analyze(root/'population.tif',[('s2',root/'candidate.tif')],root/'out.json')
                self.assertEqual(result['maps'][0]['known_unknown_classification_people'],40)
                self.assertEqual(result['maps'][0]['known_observed_candidate_people'],0)
                self.assertEqual(result['maps'][0]['by_class']['1']['unknown_population_area_m2'],100)
                self.assertEqual(result['target']['unknown_population_area_m2'],100)
                self.assertAlmostEqual(result['maps'][0]['conservation_residual_people'],0)
                import csv
                with (root/'out.grid-1km.csv').open() as f:
                    cells=list(csv.DictReader(f))
                self.assertEqual(len(cells),1)
                self.assertEqual(float(cells[0]['cell_area_m2']),200)
                self.assertEqual(float(cells[0]['unknown_population_area_m2']),100)
                self.assertEqual(float(cells[0]['known_source_people']),40)
                self.assertEqual(cells[0]['population_status'],'partial')
                self.assertEqual(float(cells[0]['map_01_known_unknown_classification_people']),40)
                self.assertLess(abs(result['research_grid']['global_conservation_residual_people']),1e-9)
            with self.assertRaisesRegex(ValueError,'grid/count mismatch'):
                p.analyze(root/'population.tif',[('s2',root/'candidate.tif')],root/'wrong.json')

    def test_coarse_grid_cross_boundary_partition(self):
        image=np.ones((1,101),dtype=np.uint8)
        image[0,100]=255
        g={'width':2,'size':2,'kinds':['s2'],'people':np.zeros(2),'support':np.zeros(2),'classes':np.zeros((1,3,2))}
        polys=shapely.box(np.array([995.]),np.array([0.]),np.array([1005.]),np.array([10.]))
        p.overlap_batch(polys,[50.],[image],(1,101),Affine(10,0,0,0,-10,10),g)
        np.testing.assert_allclose(g['people'],[25,25])
        np.testing.assert_allclose(g['support'],[50,50])
        np.testing.assert_allclose(g['classes'][0,0],[25,0])
        np.testing.assert_allclose(g['classes'][0,2],[0,25])

    def test_all_kinds_new_population_csv_and_hash_contract(self):
        import csv
        import tempfile
        import rasterio
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); shape=(1,105); transform=Affine(10,0,0,0,-10,10)
            population=np.ones(shape,dtype=np.float32); population[0,-1]=-99999
            labels=np.resize(np.array([0,1,2,3,255],dtype=np.uint8),shape)
            binary=np.where(labels==255,255,np.where(labels==2,1,0)).astype(np.uint8)
            def save(name,data,nodata):
                path=root/name
                with rasterio.open(path,'w',driver='GTiff',height=1,width=105,count=1,dtype=data.dtype,crs='EPSG:32649',transform=transform,nodata=nodata) as ds:
                    ds.write(data,1)
                    if name=='population.tif': ds.update_tags(UNITS='people per cell')
                return path
            pop=save('population.tif',population,-99999)
            trans=save('transition.tif',labels,255)
            basic=save('basic.tif',binary,255)
            fusion=save('fusion.tif',binary,255)
            inputs=[('sar',trans),('transition',trans),('s2',basic),('binary',basic),('binary',fusion)]
            with patch.object(p,'TARGET_SHAPE',shape),patch.object(p,'TARGET_TRANSFORM',transform):
                result=p.analyze(pop,inputs,root/'output.json',binary_new_paths=[fusion])
                with self.assertRaisesRegex(ValueError,'must each match a binary'):
                    p.analyze(pop,inputs,root/'bad.json',binary_new_paths=[trans])
            with (root/'output.grid-1km.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual([r['cell_id'] for r in rows],['R000C000','R000C001'])
            self.assertEqual([float(r['cell_area_m2']) for r in rows],[10000,500])
            expected_new=float((labels[0,:104]==2).sum())
            for k in (0,1,4):
                key=f'map_{k+1:02d}_known_new_candidate_people'
                self.assertAlmostEqual(sum(float(r[key]) for r in rows),expected_new)
                self.assertEqual(result['maps'][k]['known_new_candidate_people'],expected_new)
                self.assertAlmostEqual(result['maps'][k]['grid_new_candidate_sum_residual_people'],0)
                for r in rows:
                    self.assertLessEqual(float(r[key]),float(r[f'map_{k+1:02d}_known_candidate_people']))
            for k in (2,3):
                self.assertIsNone(result['maps'][k]['known_new_candidate_people'])
                self.assertTrue(all(r[f'map_{k+1:02d}_known_new_candidate_people']=='' for r in rows))
            self.assertEqual(result['maps'][0]['sar_new_dark_code2_people'],expected_new)
            self.assertEqual(result['maps'][1]['kind'],'transition')
            self.assertEqual(result['maps'][4]['exposure_scope'],'new_extent')
            self.assertEqual(result['maps'][3]['exposure_scope'],'post_extent')
            grid=result['research_grid']
            self.assertEqual(grid['csv_sha256'],p.file_sha256(root/'output.grid-1km.csv'))
            self.assertEqual(grid['map_metadata']['map_05']['sha256'],p.file_sha256(fusion))
            self.assertEqual(grid['map_metadata']['map_02']['class_meanings']['2'],'new candidate')
            self.assertEqual(grid['unit_id']['template'],'R{grid_row:03d}C{grid_col:03d}')
            self.assertAlmostEqual(sum(float(r['known_source_people']) for r in rows),104)

    def test_kind_contract_guards(self):
        for kind in ('sar','transition'):
            p.validate_map(np.array([[0,1,2,3,255]],dtype=np.uint8),kind)
            self.assertEqual(p.kind_spec(kind)['new_candidate_code'],2)
        for kind in ('s2','binary'):
            p.validate_map(np.array([[0,1,255]],dtype=np.uint8),kind)
            with self.assertRaises(ValueError):p.validate_map(np.array([[2]],dtype=np.uint8),kind)
            self.assertIsNone(p.kind_spec(kind)['new_candidate_code'])
        self.assertEqual(p.kind_spec('binary',True)['new_candidate_code'],1)
        with self.assertRaises(ValueError):p.kind_spec('unknown')

    def test_provenance_tamper_and_sidecar_guards(self):
        import tempfile
        import rasterio
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); transform=Affine(10,0,0,0,-10,10)
            pop=root/'pop.tif'; candidate=root/'candidate.tif'
            for path,dtype,value in [(pop,'float32',10),(candidate,'uint8',1)]:
                with rasterio.open(path,'w',driver='GTiff',height=1,width=1,count=1,dtype=dtype,crs='EPSG:32649',transform=transform) as ds:
                    ds.write(np.array([[value]],dtype=dtype),1)
                    if path==pop:ds.update_tags(UNITS='people per cell',YEAR='2026')
            with patch.object(p,'TARGET_SHAPE',(1,1)),patch.object(p,'TARGET_TRANSFORM',transform):
                result=p.analyze(pop,[('binary',candidate)],root/'good.json')
                self.assertEqual(result['population']['header']['declared_year'],'2026')
                self.assertEqual(result['population']['header']['declared_units'],'people per cell')
                self.assertEqual(result['provenance']['tool_sha256'],p.file_sha256(p.__file__))
                original=p.overlap_batch
                def mutate(*args,**kwargs):
                    answer=original(*args,**kwargs)
                    with rasterio.open(candidate,'r+') as ds:ds.write(np.array([[0]],dtype=np.uint8),1)
                    return answer
                with patch.object(p,'overlap_batch',side_effect=mutate):
                    with self.assertRaisesRegex(ValueError,'changed during computation'):
                        p.analyze(pop,[('binary',candidate)],root/'tampered.json')
                self.assertFalse((root/'tampered.json').exists())
                self.assertFalse((root/'tampered.grid-1km.csv').exists())
                Path(str(pop)+'.aux.xml').write_text('<PAMDataset/>')
                with self.assertRaisesRegex(ValueError,'sidecar'):
                    p.analyze(pop,[('binary',candidate)],root/'sidecar.json')
            tool=root/'tool.py';tool.write_text('before')
            bound={str(tool):p.file_sha256(tool)};tool.write_text('after')
            with self.assertRaisesRegex(ValueError,'changed during computation'):
                p.verify_bound_inputs(bound,[])

    def test_densification_and_bad_target(self):
        trans = Transformer.from_crs(32649,32649,always_xy=True)
        for n in (1,2,4):
            polys=p.polygons_for_cells([0],[0],Affine(20,0,0,0,-20,20),trans,n)
            self.assertAlmostEqual(shapely.area(polys)[0],400)
        with self.assertRaises(ValueError): p.grid_bounds((1,1),Affine(10,1,0,0,-10,10))


if __name__ == '__main__': unittest.main()

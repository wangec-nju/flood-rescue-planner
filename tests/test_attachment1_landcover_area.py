"""Counterexamples for posthoc land-cover accounting, no model training."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
SPEC=importlib.util.spec_from_file_location('area_analysis',Path(__file__).resolve().parents[1]/'tools/analyze_attachment1_landcover_area.py')
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)

class AreaAccounting(unittest.TestCase):
    def setUp(self):
        self.pred=np.array([[True,False]])
        self.y=np.array([[0,1]],np.uint8)
        self.valid=np.ones((1,2),bool)
        self.area=np.ones((1,2),np.float64)
        self.classes=np.array([[10,40]],np.uint8)
    def compute(self): return M.confusion(self.pred,self.y,self.valid,self.area,self.classes)
    def test_equal_false_positive_negative_cancellation(self):
        c,p,_=self.compute(); m=M.metrics(p)
        self.assertEqual(m['signed_bias_m2'],0)
        self.assertEqual(m['gross_error_m2'],2)
        self.assertEqual(np.abs(c[:,1]-c[:,2]).sum(),2)
    def test_nonuniform_area_not_pixel_count(self):
        self.area[:]=[2,7]; _,p,_=self.compute()
        self.assertEqual(M.metrics(p)['signed_bias_m2'],-5)
        self.assertEqual(M.metrics(p)['gross_error_m2'],9)
    def test_all_unknown_keeps_totals(self):
        original=self.compute()[1]; self.classes[:]=0; c,p,n=self.compute()
        np.testing.assert_array_equal(p,original)
        np.testing.assert_array_equal(c[0],p)
        self.assertEqual(n[0],2); self.assertEqual(n[1:].sum(),0)
    def test_no_positives_undefined_rates(self):
        m=M.metrics([0,0,0,20])
        for key in ('fnr','precision','recall','bias_percent'): self.assertIsNone(m[key])
        self.assertEqual(m['fpr'],0)
    def test_invalid_geometry_code_area(self):
        cases=[dict(classes=np.array([[11,40]])),dict(classes=np.array([[10]])),dict(area=np.array([[np.nan,1]])),dict(area=np.array([[-1.,1.]])),dict(area=np.array([[0.,1.]]))]
        for changes in cases:
            args=dict(pred=self.pred,y=self.y,valid=self.valid,area=self.area,classes=self.classes); args.update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError): M.confusion(**args)
    def test_threshold_equality_positive_and_mask_preserved(self):
        scores=np.array([[.72,np.nextafter(.72,0),.99]],dtype=np.float64)
        mask=np.array([[True,True,False]])
        np.testing.assert_array_equal(M.threshold(scores,mask),[[True,False,False]])
    def test_float32_promotion_matches_portable(self):
        scores=np.array([[.72]],np.float32)
        self.assertTrue(M.threshold(scores,np.ones((1,1),bool))[0,0])
    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError): M.inside(Path('/tmp/q1-root'),'../escape')
    def test_output_overwrite_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'result.json'; M.dump(p,{'first':1})
            with self.assertRaises(FileExistsError): M.dump(p,{'second':2})
            self.assertEqual(M.load(p),{'first':1})
    def test_class_conservation_with_unknown_and_mask(self):
        rng=np.random.default_rng(42); shape=(19,23)
        pred=rng.random(shape)>.5; y=(rng.random(shape)>.4).astype('uint8'); valid=rng.random(shape)>.2
        area=rng.uniform(2,200,shape); classes=rng.choice(M.CODES,shape)
        c,p,n=M.confusion(pred,y,valid,area,classes)
        np.testing.assert_allclose(c.sum(axis=0),p,rtol=1e-14)
        self.assertEqual(n.sum(),valid.sum())
if __name__=='__main__': unittest.main()

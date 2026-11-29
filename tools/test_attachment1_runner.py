"""Small independent numerical and domain tests, without fitting any model."""
import tempfile,unittest
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.enums import ColorInterp
from run_attachment1 import summarize,select_thresholds,warp_input,feature_stack,FEATURE_COLUMNS
class RunnerTests(unittest.TestCase):
    def test_area_arithmetic(self):
        r=summarize([[2,3,5,7],[11,0,0,13]])
        self.assertAlmostEqual(r['f1'],26/34)
        self.assertAlmostEqual(r['iou'],13/21)
        self.assertAlmostEqual(r['bias_km2'],-2e-6)
        self.assertAlmostEqual(r['tile_mae_km2'],1e-6)
    def test_cancellation_not_accuracy(self):
        r=summarize([[0,10,0,90],[0,0,10,90]])
        self.assertEqual(r['bias_km2'],0)
        self.assertGreater(r['tile_mae_km2'],0)
        self.assertEqual(r['iou'],0)
    def test_low_threshold_tie(self):
        a=np.tile(np.array([1.,1.,1.,1.]),(2,19,1))
        chosen,_=select_thresholds(a)
        self.assertEqual(chosen,{'f1':0,'area_mae':0})
    def test_alpha_is_not_missing_data(self):
        base=Path(__file__).resolve().parents[1]/'.cache';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as td:
            p=Path(td)/'rgba.tif';profile=dict(driver='GTiff',height=4,width=4,count=4,dtype='uint8',crs='EPSG:4326',transform=from_origin(113,29,.0001,.0001))
            a=np.ones((4,4,4),dtype=np.uint8)*70;a[3]=0
            with rasterio.open(p,'w',**profile) as s:
                s.write(a);s.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
            values,masks,_=warp_input(p,profile,4)
            self.assertTrue(masks.all());self.assertTrue((values[3]==0).all())
    def test_context_columns(self):
        a=np.stack([np.ones((7,7))*i for i in range(5)]).astype('float32')
        f=feature_stack(a,np.ones((7,7),bool))
        np.testing.assert_allclose(f[3,3,FEATURE_COLUMNS['lgb_sar_context']],[4,4,0,4,0])
if __name__=='__main__':unittest.main()

import json,tempfile,unittest
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from audit_hengzhou_rasters import decode_index,decode_sar,clear_s2,audit_raster
class RasterAuditTests(unittest.TestCase):
 def test_inverse_offset_and_unsigned_underflow(self):
  a=decode_index(np.array([0,1,101,201],dtype=np.uint8));self.assertTrue(np.isnan(a[0]));np.testing.assert_array_equal(a[1:],[-1.,0.,1.]);self.assertNotEqual(101/100-101,0)
 def test_sar_mask_and_quantization(self):
  x=decode_sar(np.array([0,95,100],dtype=np.uint8));self.assertTrue(np.isnan(x[0]));np.testing.assert_array_equal(x[1:],[-16.,-15.])
 def test_quality_not_just_footprint(self):
  x=np.array([[[151,151,151,255]],[[151,151,151,151]],[[6,9,3,6]]],dtype=np.uint8);np.testing.assert_array_equal(clear_s2(x),[[True,False,False,False]])
 def test_actual_raster_metadata_and_counts(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'s2_2026-07-13_test.tif';g={'W':2,'H':2,'crs':'EPSG:32649','x0':272290.,'y1':2560770.};a=np.array([[[101,151],[0,255]],[[101,151],[0,151]],[[6,6],[0,6]]],dtype=np.uint8)
   with rasterio.open(p,'w',driver='GTiff',width=2,height=2,count=3,dtype='uint8',crs=g['crs'],transform=Affine(10,0,g['x0'],0,-10,g['y1']),nodata=0) as ds:ds.write(a)
   r=audit_raster(p,g);self.assertTrue(r['matches_declared_grid']);self.assertEqual(r['clear_quality_pixels'],2);self.assertEqual(r['optical_water_candidate_pixels'],1);self.assertEqual(r['index_code_outside_1_201'],1);json.dumps(r,allow_nan=False)
if __name__=='__main__':unittest.main()

import copy
import unittest
import numpy as np
from recompute_hengzhou_optical_radiometry import metadata_policy, raw_indices


class RadiometryScenarioTests(unittest.TestCase):
    def test_missing_or_false_offset_flag_is_rejected(self):
        base={'id':'scene','properties':{'datetime':'2026-07-03','earthsearch:boa_offset_applied':True},
              'assets':{b:{'raster:bands':[{'scale':.0001,'nodata':0,'offset':-.1}]} for b in ('green','nir','swir16')}}
        self.assertEqual(metadata_policy(base,'scene')['scenario_additional_offset'],0)
        for flag in (None,False,'true',1):
            bad=copy.deepcopy(base);bad['properties']['earthsearch:boa_offset_applied']=flag
            with self.assertRaises(ValueError):metadata_policy(bad,'scene')

    def test_unsigned_subtraction_and_double_offset_counterexample(self):
        raw=np.array([[[500,2000]],[[250,3000]],[[100,1000]]],np.uint16)
        values,valid=raw_indices(raw,np.ones_like(raw,bool),np.array([[6,4]]),np.ones((1,2),bool))
        np.testing.assert_allclose(values[:,0,0],[1/3,2/3],rtol=1e-6)
        self.assertLess(values[0,0,1],0)  # uint16 wraparound would incorrectly become water
        shifted=raw[:,0,0].astype(float)*.0001-.1
        self.assertLess((shifted[0]-shifted[1])/(shifted[0]+shifted[1]),0)
        self.assertTrue(valid.all())

    def test_nodata_cloud_and_missing_one_band_are_unknown(self):
        raw=np.array([[[100,0,100,100]],[[50,50,50,50]],[[20,20,20,20]]],np.uint16)
        mask=np.ones_like(raw,bool);mask[2,0,3]=False
        values,valid=raw_indices(raw,mask,np.array([[6,6,9,6]]),np.ones((1,4),bool))
        np.testing.assert_array_equal(valid,[[True,False,False,False]])
        self.assertTrue(np.all(values[:,0,1:]==-9999))


if __name__=='__main__':unittest.main()

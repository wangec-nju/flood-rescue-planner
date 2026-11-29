import unittest
import numpy as np
from verify_hengzhou_optical_baseline import recompute, check_counts, header
from rasterio.io import MemoryFile
from rasterio.transform import from_origin


class IndependentBaselineTests(unittest.TestCase):
    def fixture(self):
        raw=np.ones((6,1,10),dtype=float)
        raw[1]=2
        raw[1,0,:2]=.5
        masks=np.ones_like(raw,dtype=bool)
        days=np.full((1,10),94)
        dm=np.ones((1,10),bool)
        post=np.array([[0,1,1,0,0,0,0,0,0,255]],np.uint8)
        return raw,masks,days,dm,post,post!=255

    def test_hand_calculated_transitions(self):
        args=self.fixture()
        np.testing.assert_array_equal(recompute(*args)[0,:4],[0,2,1,3])

    def test_all_band_mask_and_nodata(self):
        args=self.fixture(); args[1][5,0,2]=False
        self.assertEqual(recompute(*args)[0,2],255)
        self.assertEqual(recompute(*args)[0,9],255)

    def test_nonfinite_negative_doy_and_denominator_counterexamples(self):
        for change in ('nan','negative','doyzero','daymask','zero_denominator'):
            with self.subTest(change=change):
                args=self.fixture()
                if change=='nan': args[0][0,0,2]=np.nan
                elif change=='negative': args[0][5,0,2]=-1
                elif change=='doyzero': args[2][0,2]=0
                elif change=='daymask': args[3][0,2]=False
                else: args[0][[1,3],0,2]=0
                self.assertEqual(recompute(*args)[0,2],255)

    def test_zero_reflectance_and_tie(self):
        args=self.fixture(); args[0][0,0,2]=0
        self.assertEqual(recompute(*args)[0,2],1)
        args[0][1,0,2]=1
        self.assertEqual(recompute(*args)[0,2],2)

    def test_unsigned_arithmetic_no_overflow(self):
        args=list(self.fixture()); args[0]=np.full((6,1,10),60000,np.uint16); args[0][1]=65000
        self.assertEqual(recompute(*args)[0,2],1)

    def test_bad_post_code_and_mask_rejected(self):
        args=self.fixture(); args[4][0,2]=2
        with self.assertRaisesRegex(ValueError,'post code'): recompute(*args)
        args=self.fixture(); args[5][0,2]=False
        with self.assertRaisesRegex(ValueError,'post nodata'): recompute(*args)

    def test_count_and_area_counterexamples(self):
        hist=np.zeros(256,np.int64); hist[[0,1,2,3,255]]=[10,2,3,4,5]
        counts=dict(dry=10,persistent=2,gain=3,retreat=4,unknown=5,common_valid=19,baseline_candidate_common=6,later_candidate_common=5,net=-1)
        report={k:dict(pixels=v,projected_grid_km2=v/10000) for k,v in counts.items()}
        self.assertEqual(check_counts(hist,report),counts)
        report['gain']['pixels']=4
        with self.assertRaisesRegex(ValueError,'histogram mismatch'): check_counts(hist,report)
        report['gain']['pixels']=3; report['gain']['projected_grid_km2']=9
        with self.assertRaisesRegex(ValueError,'area mismatch'): check_counts(hist,report)
        report['gain']['projected_grid_km2']=.0003; hist[7]=1
        with self.assertRaisesRegex(ValueError,'unexpected'): check_counts(hist,report)

    def test_shifted_geometry_rejected(self):
        grid=dict(H=2,W=2,x0=100,y1=200)
        with MemoryFile() as mem:
            with mem.open(driver='GTiff',height=2,width=2,count=1,dtype='uint8',crs='EPSG:32649',transform=from_origin(110,200,10,10),nodata=255) as ds:
                with self.assertRaisesRegex(ValueError,'transform'): header(ds,grid,1,'uint8',255)


if __name__=='__main__': unittest.main()

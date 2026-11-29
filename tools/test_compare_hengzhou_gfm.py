import unittest
import numpy as np
from compare_hengzhou_gfm import merge_scenes,contingency,summarize


class GFMAgreementTests(unittest.TestCase):
    def test_qa_union_does_not_fill_unobserved(self):
        f=[np.array([[0,1,255,1,0]],np.uint8),np.array([[255,0,255,1,1]],np.uint8)]
        ex=[np.array([[0,0,255,1,0]],np.uint8),np.array([[255,0,255,0,0]],np.uint8)]
        ad=[np.array([[0,0,255,0,4]],np.uint8),np.array([[255,2,255,0,0]],np.uint8)]
        masks=[(a!=255,b!=255,c!=255) for a,b,c in zip(f,ex,ad)]
        m=merge_scenes(f,ex,ad,masks)
        np.testing.assert_array_equal(m['observed'],[[True,True,False,True,True]])
        np.testing.assert_array_equal(m['positive'],[[False,True,False,True,True]])
        np.testing.assert_array_equal(m['strict'],[[True,False,False,False,False]])
        np.testing.assert_array_equal(m['scene_disagreement'],[[False,True,False,False,True]])

    def test_missing_qa_and_masks_cannot_be_dry(self):
        f=np.array([[0,1,1]],np.uint8);ex=np.array([[255,0,0]],np.uint8);ad=np.array([[0,255,0]],np.uint8)
        m=merge_scenes([f],[ex],[ad],[(np.array([[True,True,False]]),ex!=255,ad!=255)])
        self.assertEqual(m['strict'].sum(),0)
        self.assertEqual(m['qa_missing'].sum(),2)
        self.assertEqual(m['observed'].sum(),2)

    def test_unknown_extent_encoding_rejected(self):
        a=np.array([[2]],np.uint8);z=np.zeros_like(a);valid=np.ones_like(a,bool)
        with self.assertRaisesRegex(ValueError,'encoding'):merge_scenes([a],[z],[z],[(valid,valid,valid)])

    def test_hand_calculated_common_domain(self):
        a=np.array([0,0,1,1,1],bool);b=np.array([0,1,0,1,0],bool)
        c=contingency(a,np.array([1,1,1,1,0],bool),b,np.ones(5,bool))
        self.assertEqual(c,[1,1,1,1]);s=summarize(c,5)
        self.assertEqual(s['iou'],1/3);self.assertEqual(s['dice_agreement'],.5);self.assertEqual(s['common_fraction'],.8)
        self.assertNotIn('accuracy',s);self.assertNotIn('F1',s)

    def test_end_to_end_reprojection_hashes_and_date_offset(self):
        import tempfile,json
        from pathlib import Path
        import rasterio
        from rasterio.transform import from_origin
        from compare_hengzhou_gfm import compare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sid='ENSEMBLE_FLOOD_TEST';day='2026-07-16'
            def save(name,values,pixel):
                path=root/name
                with rasterio.open(path,'w',driver='GTiff',height=values.shape[0],width=values.shape[1],count=1,dtype='uint8',nodata=255,crs='EPSG:32649',transform=from_origin(272290,2560770,pixel,pixel)) as ds:ds.write(values,1)
                return str(path)
            flood=np.array([[1,0],[255,1]],np.uint8);exclude=np.array([[0,1],[255,0]],np.uint8);advisory=np.array([[0,0],[255,2]],np.uint8)
            scene={'id':sid}
            assets={}
            for key,role,values in [('extent','ensemble_flood_extent',flood),('exclusion','exclusion_mask',exclude),('advisory','advisory_flags',advisory)]:
                scene[key]=save(sid+'_'+role+'.tif',values,20);assets[role]={'href':'https://example.invalid/'+role,'raster:bands':[{'nodata':255}]}
            candidate=save('candidate.tif',np.repeat(np.repeat(flood,2,axis=0),2,axis=1),10)
            catalog=root/'catalog.json';catalog.write_text(json.dumps([{'id':sid,'properties':{'datetime':day+'T10:00:00Z','constellation':'sentinel-1'},'assets':assets}]))
            config=dict(catalog=str(catalog),gfm_date=day,layer='ensemble_flood_extent',scenes=[scene],grid_candidate=candidate,daily=scene['extent'],candidates=[dict(label='test',path=candidate,positive_codes=[1],allowed_codes=[0,1,255],nodata=255,date='2026-07-13',semantics='synthetic candidate')])
            cp=root/'config.json';cp.write_text(json.dumps(config));r=compare(cp,root/'result')
            self.assertEqual(r['candidates']['test']['date_offset_days'],-3)
            self.assertEqual(r['candidates']['test']['raw']['common_valid'],12)
            self.assertEqual(r['candidates']['test']['strict_qa_clear']['common_valid'],4)
            self.assertEqual(r['candidates']['test']['strict_qa_clear']['iou'],1)
            self.assertEqual(r['daily_reconstruction']['value_disagreements'],0)
            self.assertEqual(r['daily_reconstruction']['mask_disagreements'],0)
            self.assertGreaterEqual(len(r['bound_sha256']),7)
            with self.assertRaisesRegex(ValueError,'new output'):compare(cp,root/'result')

    def test_temporal_unknown_is_not_dry(self):
        from compare_hengzhou_gfm_temporal import transition
        before=np.array([[0,1,0,1,255,0]],np.uint8)
        after=np.array([[0,1,1,0,1,255]],np.uint8)
        np.testing.assert_array_equal(transition(before,after),[[0,1,2,3,255,255]])
        before[0,0]=2
        with self.assertRaisesRegex(ValueError,'binary'):transition(before,after)

    def test_empty_union_and_empty_domain_are_na(self):
        for counts in ([4,0,0,0],[0,0,0,0]):
            s=summarize(counts,4);self.assertIsNone(s['iou']);self.assertIsNone(s['dice_agreement'])
        self.assertIsNone(summarize([0,0,0,0],4)['disagreement_fraction'])


if __name__=='__main__':unittest.main()

import copy,json,unittest
from pathlib import Path
from check_attachment1_protocol import validate
ROOT=Path(__file__).resolve().parents[1]
class GuardTests(unittest.TestCase):
    def setUp(self):
        self.p=json.loads((ROOT/'attachment1_protocol.json').read_text());self.s=json.loads((ROOT/'problem/data/attachment1/split.json').read_text())
    def test_real_split(self):self.assertTrue(validate(self.p,self.s))
    def test_duplicate_id(self):
        self.s['tiles'][1]['id']=self.s['tiles'][0]['id']
        with self.assertRaises(AssertionError):validate(self.p,self.s)
    def test_spatial_overlap(self):
        a=next(r for r in self.s['tiles'] if r['split']=='train');b=next(r for r in self.s['tiles'] if r['split']=='test');b['bounds']=a['bounds']
        with self.assertRaises(AssertionError):validate(self.p,self.s)
    def test_duplicate_image(self):
        a=next(r for r in self.s['tiles'] if r['split']=='train');b=next(r for r in self.s['tiles'] if r['split']=='test');b['files']['sar']['sha256']=a['files']['sar']['sha256']
        with self.assertRaises(AssertionError):validate(self.p,self.s)
    def test_empty_test(self):
        for r in self.s['tiles']:
            if r['split']=='test':r['split']='buffer'
        with self.assertRaises(AssertionError):validate(self.p,self.s)
if __name__=='__main__':unittest.main()

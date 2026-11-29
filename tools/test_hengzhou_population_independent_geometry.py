import unittest
import numpy as np
from affine import Affine
from hengzhou_population_independent_geometry import area,clip_rect,allocate_cell


class ClippingTests(unittest.TestCase):
    def test_translation_and_reversal(self):
        for offset in (0,2560770,1e9):
            square=[(offset,offset),(offset+10,offset),(offset+10,offset+10),(offset,offset+10)]
            self.assertEqual(area(square),100)
            self.assertEqual(area(square[::-1]),100)
            self.assertEqual(area(clip_rect(square,offset+5,offset+5,offset+15,offset+15)),25)

    def test_diagonal_clip(self):
        triangle=[(0,0),(10,0),(0,10)]
        self.assertEqual(area(clip_rect(triangle,0,0,5,5)),25)
        self.assertEqual(area(clip_rect(triangle,5,0,10,5)),12.5)
        self.assertEqual(area(clip_rect(triangle,20,20,30,30)),0)
        self.assertEqual(area(clip_rect(triangle,10,0,20,10)),0)

    def test_mass_partition_unknown_and_zero(self):
        image=np.array([[0,1],[2,255]],np.uint8)
        transform=Affine(10,0,0,0,-10,20)
        polygon=[(-10,0),(20,0),(20,20),(-10,20)]
        mass,support=allocate_cell(polygon,60,[image],transform,image.shape)
        np.testing.assert_array_equal(mass[0,[0,1,2,255]],[10]*4)
        self.assertEqual(support.sum(),400)
        mass,support=allocate_cell(polygon,0,[image],transform,image.shape)
        self.assertEqual(mass.sum(),0)
        self.assertEqual(support.sum(),400)
        mass,support=allocate_cell(polygon,60,[image],transform,image.shape,(0,1,0,1))
        self.assertEqual(mass.sum(),10)
        self.assertEqual(support.sum(),100)


if __name__=='__main__': unittest.main()

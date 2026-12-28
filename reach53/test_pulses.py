import unittest
import numpy as np
from .pulses import pairs, generate, observe, certificate, ACTIVE


class SignCheck(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(54156)
        for l in ACTIVE[::2]:
            loc,h,p,_=pairs(l,generate(l,.62,3,rng),rng,2)
            a=certificate(l,loc,h,p)
            self.assertEqual(a['best_fixed'],.09375)
            self.assertEqual(a['original'],.125)
            self.assertEqual(a['uniform'],.1)
            self.assertEqual(a['targeted'],0.)
            for tag in ("pilot","none","shuffled"):
                o,y=observe(h,p,tag)
                if tag=="none":self.assertEqual(np.abs(o[:,:,:,:25]).max(),0.)
                np.testing.assert_array_equal(o[:,1,:,:25],o[:,3,:,:25])
                o,y=observe(h,p,tag,noise=.005)
                np.testing.assert_array_equal(o[:,1,:,:25],o[:,3,:,:25])


if __name__=="__main__":
    unittest.main()

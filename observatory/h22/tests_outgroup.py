import unittest
import numpy as np
from . import outgroup as O

class Test(unittest.TestCase):
    def test_boundaries(self):
        for a in [np.linspace(0.,1.,129),np.linspace(0.,1.,33),(np.arange(32)+.5)/32.]:
            w=O.weights(a)
            np.testing.assert_allclose(w.sum(1),1.)
            core=(a>=.25)&(a<.75)
            self.assertFalse(w[5:15,~core].any())
            self.assertFalse(w[np.r_[0:5,15:20],:][:,core].any())
    def test_units(self):
        for t,n in [(O.CUTS,320),(O.CUTOFF,201)]:
            v=np.array(t)[:,None]+np.arange(-12,3)
            self.assertEqual(len(np.unique(v)),v.size)
            self.assertGreaterEqual(v.min(),0)
            self.assertLess(v.max(),n)
        self.assertEqual(len(O.CUTS),8)
        self.assertEqual(len(O.CUTOFF),13)
        np.testing.assert_array_equal(np.sort(O.perm()),np.arange(173))

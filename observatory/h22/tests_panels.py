import unittest
import numpy as np
from . import outcomes as O,panel,turbulent as T,outgroup

class Tests(unittest.TestCase):
    def test_permutation(self):
        q=O.indices()
        self.assertEqual(panel.COUNT,1231)
        self.assertAlmostEqual(sum(O.MASS),1.)
        self.assertEqual(len(O.MASS),len(O.MAIN))
        self.assertEqual(len(O.groups()),7)
        np.testing.assert_array_equal(np.sort(q),np.arange(panel.COUNT))
        j=0
        order=O.groups()
        for part in O.rosters():
            for k,i,n in part:
                self.assertTrue(any(np.array_equal(q[v],np.arange(j,j+n))for v in order[k]))
                j+=n
        self.assertEqual(j,len(q))
    def test_turbulent(self):
        v=np.array(T.CUTS)[:,None]+np.arange(-12,3)
        self.assertEqual(len(np.unique(v)),v.size)
        self.assertGreaterEqual(v.min(),0)
        self.assertLess(v.max(),T.NSAMPLE)
        for x in [np.arange(256)/256.,.5-.5*np.cos(np.pi*(np.arange(64)+.5)/64.)]:
            a=outgroup.weights(x)
            mask=(x>=.25)&(x<.75)
            self.assertFalse(a[5:15,~mask].any())
            self.assertFalse(a[np.r_[0:5,15:20]][:,mask].any())
            np.testing.assert_allclose(a.sum(1),1.)

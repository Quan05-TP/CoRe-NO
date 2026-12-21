import unittest
import numpy as np
from . import depth


class TestDepth(unittest.TestCase):
    def test_deepest(self):
        d = depth.rings()
        self.assertEqual(list(map(len,d)),[36,28,20,12,4])
        np.testing.assert_array_equal(sorted(np.concatenate(d)),np.arange(100))
        y = np.zeros((64,2,100))
        y[:,1] = 2.
        pred = np.repeat(y[None],8,axis=0)
        pred[:,:,1,d[-1]] = 0.
        r = list(depth.depths(pred,y))
        self.assertEqual([row["change"] for row in r],[0.,0.,0.,0.,2.])
        self.assertEqual([row["skill_pct"] for row in r],[100.,100.,100.,100.,0.])

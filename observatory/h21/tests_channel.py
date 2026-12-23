import unittest
import numpy as np
from . import channel as C

class Channel(unittest.TestCase):
    def test_phase(self):
        a=np.random.default_rng(7).normal(size=(20,500))
        x=np.random.default_rng(9).normal(size=(20,16))
        y=C.phase(a)
        self.assertEqual(y.shape,(20,8,5))
        z=a.reshape(-1,5,10,10)
        for j,(i,k)in enumerate(((3,0),(6,0),(3,9),(6,9),(0,4),(0,5),(9,4),(9,5))):
            np.testing.assert_allclose(2*y[:,j,0].real,z[:,1,i,k]-z[:,3,i,k])
        metrics=C.cproduct(-a[:,None],a,C.scale(x))
        self.assertAlmostEqual(metrics["second_depth1to5"]["gain"],1.)
        self.assertAlmostEqual(metrics["core"]["gain"],-3.)
        for row in C.quadrature(x,-a,a):
            self.assertAlmostEqual(row["skill"],-3.)
            self.assertAlmostEqual(row["corr_real"],-1.)

    def test_core(self):
        a=np.random.default_rng(8).normal(size=(30,500))
        x=a.copy().reshape(-1,5,10,10)
        x[:,-1,3:7,3:7]=4.
        r=C.nest(x,a)
        self.assertAlmostEqual(r["texture"]["gain"],0.)
        self.assertTrue(r["area4"]["gain"]<0)

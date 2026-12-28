import unittest
import numpy as np
from .direction import window


class ProjectionTest(unittest.TestCase):
    def test_polarity(self):
        g=np.random.default_rng(410)
        y=g.normal(size=(7,16))
        p=np.broadcast_to(-2.*y[:,None],(7,45,16)).copy()
        a=window(y,p)
        self.assertAlmostEqual(a["original"],3*a["normalizer"])
        self.assertAlmostEqual(a["nonpositive"],a["normalizer"])
        self.assertAlmostEqual(a["positive"],a["normalizer"])
        self.assertAlmostEqual(a["signed"],0.)
        p[:,1]=y
        a=window(y,p)
        self.assertAlmostEqual(a["best_action"],0.)
        self.assertAlmostEqual(a["best_positive"],0.)
        self.assertGreater(a["positive"],0.)
        z=window(y,np.zeros_like(p))
        self.assertAlmostEqual(z["best_signed"],z["normalizer"])
        self.assertAlmostEqual(z["two_band"],z["normalizer"])

    def test_nesting(self):
        g=np.random.default_rng(376)
        y=g.normal(size=(21,16))
        p=g.normal(size=(21,45,16))
        a=window(y,p)
        for order in [("original","positive","signed","two_band","best_two_band"),
                      ("normalizer","positive","best_positive","best_signed","best_two_band"),
                      ("uniform","best_action","best_positive")]:
            for l,r in zip(order,order[1:]):
                self.assertGreaterEqual(a[l],a[r]-1.e-12)

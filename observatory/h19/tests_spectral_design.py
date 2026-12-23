import numpy as np
import unittest
from . import spectral_design as m


class RepeatedConditions(unittest.TestCase):
    def test_schur(self):
        g=np.random.default_rng(1821)
        x,y=g.normal(size=(3,35,210)),g.normal(size=(3,35,103))
        cov=m.estimate(x,y,.88)
        for policy in ("Trace","Static","Standard","Last","Magnitude","Joint"):
            ix=m.greedy(cov,14,policy)
            np.testing.assert_array_equal(ix,m.rule(cov,policy,14))
            coef,frac=m.regression(cov,ix)
            self.assertTrue(np.all((frac>=0.)&(frac<1.)))
            self.assertEqual(coef.shape,(14,103))

    def test_offsets_cancel(self):
        g=np.random.default_rng(1206)
        x,y=g.normal(size=(8,15,41)),g.normal(size=(8,15,65))
        s=g.normal(size=(8,196))
        a,b=m.moments(s,x,y,"Conditional")
        u,v=m.moments(s,x+g.normal(size=(8,1,41)),y+g.normal(size=(8,1,65)),"Conditional")
        np.testing.assert_allclose(a,u)
        np.testing.assert_allclose(b,v)
        cov=m.estimate(a,b)
        self.assertTrue(0.<=cov[-1]<=1.)
        idx=m.greedy(cov,10)
        np.testing.assert_array_equal(idx,m.greedy(m.estimate(u,v),10))
        self.assertTrue(np.allclose(m.captured(np.zeros_like(b),b),0.))

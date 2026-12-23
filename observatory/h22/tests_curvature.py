import unittest
import numpy as np
from . import curvature as C

class Curvature(unittest.TestCase):
    def test_identical(self):
        rng=np.random.default_rng(7122)
        y=rng.standard_normal((270,16))
        z=rng.standard_normal((270,16))*np.exp(rng.uniform(-5.,5.,(270,1)))
        z[:30]=y[:30]
        z[30:60]=-y[30:60]
        y[60:80]=0.
        z[60:70]=0.
        v=C.actions(z)
        p=C.labels(y,v)
        g=p[...,4]
        np.testing.assert_allclose(g*C.U.rms(v),C.U.rms(y)[:,None]-C.U.rms(y[:,None]-v),atol=1.e-12)
        np.testing.assert_allclose(g,p[...,0]+p[...,1]*C.phi(np.divide(p[...,2],p[...,1],
                          out=np.zeros_like(g),where=p[...,1]>0)),atol=5.e-8)
        self.assertLessEqual(p[...,1].max(),4./np.sqrt(27.)+1.e-12)
        a=C.bounds(p)
        np.testing.assert_allclose(a[...,8],g,atol=1.e-7)
        np.testing.assert_allclose(a[...,9],g,atol=1.e-7)
    def test_probability(self):
        rng=np.random.default_rng(127)
        for _ in range(10):
            y=rng.standard_normal((3600,16))
            v=C.actions(rng.standard_normal((360,16))).repeat(10,axis=0)
            p=C.labels(y,v).reshape(360,10,8,6)
            wt=rng.uniform(size=(360,10))
            m=np.einsum('nijk,ni->njk',p,wt/wt.sum(1,keepdims=True))
            a=C.bounds(m)
            for l,h in ((4,6),(6,8),(8,10),(10,9),(9,7),(7,5)):
                self.assertTrue(np.all(a[...,l]<=a[...,h]+1.e-12))

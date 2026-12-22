import unittest
import numpy as np
from .stress import bounded_update


class SignTests(unittest.TestCase):
    def test_degenerate(self):
        x=np.zeros((2,5,10))
        x[0,:,0]=1.e-42
        b=np.arange(50.).reshape(2,5,5)
        f=np.full((2,16),.24)
        v=bounded_update(np.full_like(f,1.e75),f,x,b)
        np.testing.assert_allclose(v,f)

    def test_bound_and_units(self):
        r=np.random.default_rng(1)
        a,f=r.normal(size=(2,24,16))
        x,y=r.normal(size=(24,5,10)),r.normal(size=(24,5,5))
        v=bounded_update(a,f,x,y)
        self.assertTrue(np.all(np.abs(v)<=1.))
        np.testing.assert_allclose(v,bounded_update(a,f,x*5+1,y*5+1),atol=1.e-12)
        np.testing.assert_allclose(bounded_update(a,f,x,x),np.clip(a,-1.,1.))

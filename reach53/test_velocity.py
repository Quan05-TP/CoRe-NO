import unittest
import numpy as np
from .geometry import PRIMARY
from .velocity_probe import stencils,basis,residual,stats


class TestExterior(unittest.TestCase):
    def test_fit(self):
        rng=np.random.default_rng(16)
        g=rng.normal(size=(100,4,2,2))
        v=rng.normal(size=(100,2))
        y=np.einsum("bijk,bk->bij",g,v)
        for j in range(4):
            f,b=residual(g,y,omit=j,penalty=0.)
            np.testing.assert_allclose(f,y,atol=1.e-8)
            np.testing.assert_allclose(b,v,atol=1.e-8)
            yp=y.copy()
            yp[:,j]=np.nan
            f1,b1=residual(g,yp,omit=j,penalty=0.)
            np.testing.assert_array_equal(b,b1)
            np.testing.assert_array_equal(f,f1)

    def test_affine(self):
        for l in PRIMARY[::2]:
            rng=np.random.default_rng(31)
            coeff=rng.normal(size=(23,2))
            t=np.array([-2.,0.])
            xy=l.xy()+.5
            u=coeff@xy.T
            x=u[:,None,:]+t[None,:,None]*.5
            g,pos,rate,*_=stencils(x,l)
            a=g/rate[...,None]*.5
            np.testing.assert_allclose(a,np.broadcast_to(coeff[:,None,None,:],a.shape),atol=1.e-11)
            z=stats(x,l)
            q=stats(-x,l)
            for k,v in z.items():np.testing.assert_array_equal(q[k],v)
            for k,v in stats(x*0.,l).items():self.assertTrue(np.isfinite(v).all())

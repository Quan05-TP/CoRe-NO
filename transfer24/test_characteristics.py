"""Validate coordinate convention, gradients, and use of fitted statistics."""
import unittest
import numpy as np
from . import characteristics as G, resolution as R, quadrant as Q
from . import refraction as V


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.gen = np.random.default_rng(64)

    def test_grad(self):
        p = self.gen.normal(size=(5,G.SIZE))
        d = self.gen.normal(size=p.shape)
        g = self.gen.normal(size=(5,160))
        e = 1.e-5
        for arm in G.ARMS:
            h,b = G.link(p,arm)
            w = (b(g)*d).sum()
            v = ((G.link(p+e*d,arm)[0]-G.link(p-e*d,arm)[0])*g).sum()/(2*e)
            np.testing.assert_allclose(w,v,rtol=2.e-6,atol=3.e-6)
            np.testing.assert_allclose(G.link(p[:1],arm)[0],h[:1],rtol=1.e-5,atol=3.e-6)

    def test_identity(self):
        p = self.gen.normal(size=(3,G.SIZE))
        a,_ = G.link(p,"NoFlow")
        q = p[:,:160].reshape(3,4,4,10)
        r = a.reshape(q.shape)
        np.testing.assert_allclose(r[:,0],q[:,0])
        # No other site can affect a lane when all lateral taps are zero.
        u = p.copy()
        u[:,np.arange(0,160,10)] += 100.
        h,_ = G.link(u,"NoFlow")
        np.testing.assert_allclose(h.reshape(q.shape)[:,:,:,1:],r[:,:,:,1:])

    def test_grid(self):
        x = self.gen.normal(size=(12,75)).astype("f4")
        z = self.gen.normal(size=(12,160))
        g = self.gen.normal(size=(48,Q.K))
        p = self.gen.normal(size=(48,100))
        d = self.gen.normal(size=(48,100))
        eps = 1.e-5
        for mode in Q.B.MODES:
            np.testing.assert_array_equal(Q.join(Q.divide(z,mode),mode),z)
            np.testing.assert_array_equal(Q.divide(Q.join(g,mode),mode),g)
            u,s,h = Q.pack(x,mode)
            np.testing.assert_allclose(u[:4],Q.pack(x[:1],mode)[0])
            for arm in Q.ARMS:
                a,k = Q.outputs(p,h,arm)
                b = Q.decode_grad(g,k,p.shape,arm)
                np.testing.assert_allclose((b*d).sum(),
                    ((Q.outputs(p+eps*d,h,arm)[0]-Q.outputs(p-eps*d,h,arm)[0])*g).sum()/(2*eps),
                    rtol=1.e-6,atol=2.e-5)

    def test_orthogonal(self):
        x = self.gen.normal(size=(64,16))
        y = R.split(x)
        np.testing.assert_allclose(y[:,1:].sum(1),x)
        np.testing.assert_allclose((y[:,1:]**2).sum((1,2)),(x**2).sum(1))
        r = V.compress(x[...,None])
        np.testing.assert_allclose(y[:,1:],r.transpose(0,2,1))
        np.testing.assert_allclose(R.table(x,x),np.r_[[100.]*6,[1.]*5],atol=.0002)

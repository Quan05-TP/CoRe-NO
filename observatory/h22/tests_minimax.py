import unittest
import numpy as np
from . import minimax as M

class Simultaneous(unittest.TestCase):
    def test_separation(self):
        h=np.array([[[1.,0.],[0.,1.]],[[0.,1.],[0.,-1.]]])
        c=np.zeros((2,2))
        lo,hi,u,p=M.support(h,c)
        np.testing.assert_allclose(lo,[np.sqrt(.5),0.],atol=1.e-10)
        np.testing.assert_allclose(hi,lo,atol=1.e-10)
        np.testing.assert_allclose(p.sum(1),1.)
        self.assertTrue((p>=0.).all())

    def test_unequal_costs(self):
        h=np.array([[[.9,0.],[0.,.3]],[[.4,0.],[.2,0.]],[[.5,.1],[-.9,-.18]]])
        c=np.array([[.1,.4],[.6,.1],[.1,.08]])
        lo,hi,u,p=M.support(h,c)
        np.testing.assert_allclose(hi,[-.1,-.2,-.092857142857],atol=1.e-8)
        self.assertTrue((lo<=hi+1.e-9).all())
        self.assertTrue((hi<0).all())

    def test_actions(self):
        rng=np.random.default_rng(112)
        y=rng.normal(size=(64,4,20,16))
        y+=rng.normal(size=(64,1,1,16))
        y[::2,:,-5:]=0.
        w=np.ones((64,4,20))/20
        h,c=M.tangent(y,w)
        lo,hi,u,p=M.support(h,c)
        self.assertTrue((lo<=hi+1.e-9).all())
        np.testing.assert_allclose(c[::2],.25)
        for k,(q,claim) in M.decide(y,w,[.01,.1,.25,.75]).items():
            if k in ("robust","linear"):
                norm=lambda x:np.sqrt((x*x).mean(-1))
                g=((norm(y)-norm(y-q[:,None,None]))*w).sum(-1)
                self.assertTrue((g.min(-1)>=claim-1.e-10).all())
                self.assertGreater(int((claim>0).sum()),0)

    def test_uniform_atom(self):
        y=np.array([[[[0.],[1.],[1.]],[[0.],[0.],[2.]]]])
        w=np.full(y.shape[:-1],1./3)
        a,b=M.tangent(y,w)
        lo,hi,u,p=M.support(a,b)
        self.assertLess(hi[0],0.)
        out=M.decide(y,w,[.001,.1,1.])
        self.assertEqual(out["robust"][1][0],0.)

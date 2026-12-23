import unittest
import numpy as np
from . import bank as B,contrast as C,shells as H,chaos as Q

class Expansion(unittest.TestCase):
    def test_history(self):
        for k in B.MODES:
            grid,idx=B.geometry(k)
            self.assertEqual(grid.shape,(75,3))
            self.assertEqual(len(idx),len(np.unique(idx)))
            self.assertEqual(int((grid[:,2]>0).sum()),0)
            self.assertFalse(np.logical_and(grid[:,:2]>=5,grid[:,:2]<15).all(1).any())
            self.assertTrue(np.array_equal(idx[:16],np.arange(16)))

    def test_invariance(self):
        r=np.random.default_rng(7273)
        grouped=[r.normal(size=(540,91))for _ in range(3)]
        estimate=C.bank(grouped)
        a=r.normal(size=(25,91))
        b=a.copy()
        b[:,75:]=np.nan
        u=C.candidates(a,estimate)[0]
        np.testing.assert_array_equal(u,C.candidates(b,estimate)[0])
        b[:,:75]=b[:,:75]*.25+2.
        np.testing.assert_allclose(.25*u,C.candidates(b,estimate)[0],atol=1.e-11)
        d=Q.fit(grouped[0])
        f,h,_,_=Q.forecast(a,d)
        g,v,_,_=Q.forecast(b,d)
        np.testing.assert_allclose(g,.25*f,atol=1.e-11)
        np.testing.assert_allclose(v,.25*h,atol=1.e-11)

    def test_oracles(self):
        r=np.random.default_rng(2474)
        x=r.normal(size=(50,16))
        a=B.status(x,-x)
        self.assertAlmostEqual(a["gain"],-100.)
        self.assertAlmostEqual(a["positive"],0.)
        self.assertAlmostEqual(a["axis"],100.,places=5)
        np.testing.assert_allclose(C.optimize(x[:,None],2*x),[2.],atol=1.e-6)

    def test_distance_probes(self):
        r=np.random.default_rng(385)
        u=r.normal(size=(24,500))
        v=H.decomposed(-u,u)
        self.assertAlmostEqual(v["cross1to5"]["gain"],100.)
        self.assertAlmostEqual(v["depth5"]["gain"],-300.)
        q,b=H.split(u)
        np.testing.assert_allclose(q[:,-1].sum(-1),u[:,B.CENTER].mean(-1))
        np.testing.assert_allclose(b[:,-1].mean(-1),0.,atol=1.e-11)

    def test_time_reversal(self):
        x=np.random.default_rng(0).normal(size=(2,75))
        for mode in B.MODES:
            p=B.geometry(mode)[0]
            rev=H.observations(x,p)
            np.testing.assert_array_equal(H.observations(rev["reverse"],p)["reverse"],x)
            np.testing.assert_array_equal(x,rev["actual"])
            np.testing.assert_allclose(H.observations(rev["flip"],p)["flip"],x)

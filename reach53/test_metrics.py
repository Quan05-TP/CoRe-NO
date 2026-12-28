import unittest
import numpy as np
from .metrics import (loss,units,parts,decompose,align,components,keep_weights,
                      reliability,RISK_FIELDS)


class Metrics(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(1757)
        y=rng.normal(size=(20,16))
        p=rng.normal(size=(4,20,16))
        m=decompose(y,p)
        np.testing.assert_allclose(m[...,3:,3],loss(y-p)[...,:2],rtol=1.e-11)
        np.testing.assert_allclose(m[...,4,0],np.broadcast_to(np.mean(y**2,-1),(4,20)))
        self.assertTrue(np.all(components(np.ones((4,16)))[:,1:]==0.))
        self.assertEqual(loss(np.zeros(16)).sum(),0.)
        self.assertTrue(np.all(align(decompose(y,2*y).sum(0))["slope"]==.5))
        a=align(decompose(y,np.zeros_like(y)).sum(0))
        np.testing.assert_array_equal(a["corrected"],0.)
        np.testing.assert_array_equal(a["reduction"],0.)
        np.testing.assert_allclose(a["risk"],1.)
        np.testing.assert_allclose(align(decompose(y,-y).sum(0))["reduction"],-3.)

    def test_groups(self):
        v=np.arange(2*7*3).reshape(2,7,3)
        idx=np.array([2,0,0,2,2,1,2])
        out=units(v,idx,3)
        for j in range(3):
            np.testing.assert_array_equal(out[:,j],v[:,idx==j].sum(1))

    def test_reliability(self):
        p=np.array([.5,.5,.1,.9])
        a=keep_weights(p,.5)
        np.testing.assert_equal(a,[.5,.5,0.,1.])
        d=[1.,2.,3.,4.]
        e=[3.,1.,3.,.1]
        s,bins,curve=reliability(d,e,np.stack([p,p,e],1))
        v=dict(zip(RISK_FIELDS,s))
        self.assertEqual(v["win"],.5)
        self.assertEqual(v["auc"],.875)
        self.assertAlmostEqual(v["coverage"],1.)
        self.assertAlmostEqual(v["rank_radius"],1.)
        self.assertAlmostEqual(curve[0,1],.1)
        self.assertEqual(bins[:,0].sum(),4)
        a,b,c=reliability(d,e,np.ones((4,3)))
        self.assertAlmostEqual(a[RISK_FIELDS.index("auc")],.5)
        self.assertTrue(np.isnan(a[RISK_FIELDS.index("rank_radius")]))
        np.testing.assert_allclose(c[:,1],c[-1,1])


if __name__=="__main__":unittest.main()

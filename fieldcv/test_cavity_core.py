import unittest
import numpy as np
from . import cavity_core as c
from .hxldc_center import panel


class Core(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(131)
        x=rng.normal(size=(19,90,3))
        q=rng.random((90,2))
        q=q[np.max(np.abs(q-.5),1)>.23][:42]
        z=.5+.4*(rng.random((20,2))-.5)
        self.s=dict(panel(x[:16],q),y=rng.normal(size=(16,42,3)))
        self.z=panel(x[16:],z)

    def test_harmonic_formula(self):
        rng=np.random.default_rng(11)
        loc=rng.normal(size=(6,2))
        q=rng.normal(size=(12,2))
        q[1]=loc[2]
        for n in (1,4):
            w=rng.normal(size=(6,n,1))
            expected=(c.angular(q[None]-loc[:,None],n==4)@w)[...,0].clip(0)
            np.testing.assert_allclose(c.evaluate_amplitude(q,loc,w),expected,atol=1e-12)

    def test_batch_invariance(self):
        pred=c.predict(self.s,self.z)
        for j in range(3):
            z={k:v[j:j+1] for k,v in self.z.items()}
            np.testing.assert_allclose(c.predict(self.s,z)[0],pred[j],atol=1e-11)

    def test_labels_forbidden(self):
        with self.assertRaises(ValueError):
            c.predict(self.s,dict(self.z,y=np.zeros((3,2,4))))
        with self.assertRaises(ValueError):
            c.predict(self.s,dict(self.z,sy=np.ones((3,1,1))))

    def test_overlap_forbidden(self):
        s=dict(self.s,q=self.s['q'].copy())
        s['q'][:,1]=.5
        with self.assertRaises(ValueError):
            c.predict(s,self.z)

    def test_history(self):
        t=np.arange(90)[None].astype(float)
        np.testing.assert_allclose(c.driver(t),[[89.,81.5,66.5]])
        v=t.copy()
        v[0,-8]+=20
        np.testing.assert_allclose(c.driver(t,'lag'),c.driver(v,'lag'))
        self.assertFalse(np.allclose(c.driver(t),c.driver(v)))

    def test_invisible_bump(self):
        q=self.s['q'][0]
        r=self.z['q'][0]
        bump=lambda u: np.maximum(0.,1.-np.max(np.abs(u-.5),axis=-1)/.22)**3
        self.assertTrue(np.all(bump(q)==0))
        self.assertGreater(bump(r).max(),0.)
        self.assertTrue(np.allclose(c.core(q,r,np.ones((1,len(q),1)),[False]),1.))

    def test_nonnegative_amplitude(self):
        q=self.s['q'][0]
        r=self.z['q'][0]
        out=c.core(q,r,-np.ones((2,len(q),2)),[False,True])
        np.testing.assert_allclose(out[...,0],-1.)
        np.testing.assert_allclose(out[...,1],0.)

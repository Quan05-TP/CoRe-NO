import unittest
import numpy as np
from . import radau as R

class Bounds(unittest.TestCase):
    def test_endpoints(self):
        v=np.array([-1.,0.,1.,.3,-.5,.85])
        for rule in R.gauss_bounds(v,v*v):
            np.testing.assert_allclose(rule[0],np.sqrt(1-v),atol=5.e-15)
        low,high=R.gauss_bounds(v,1.)
        np.testing.assert_allclose(low[0],(1.-v)/np.sqrt(2.))
        np.testing.assert_allclose(low[0],high[0],atol=5.e-15)
        with self.assertRaises(ValueError):R.gauss_bounds(.5,.24)

    def test_sharpness(self):
        rng=np.random.default_rng(95871)
        x=rng.uniform(-1,1,(4096,31))
        x[:4,:]=[-1.]*20+[1.]*11
        q=rng.dirichlet(np.full(x.shape[1],.085),size=len(x))
        mu=(x*q).sum(1)
        second=(x*x*q).sum(1)
        actual=(np.sqrt(1.-x)*q).sum(1)
        low,high=R.gauss_bounds(mu,second)
        self.assertTrue(np.all(actual+1.e-10>=low[0]))
        self.assertTrue(np.all(actual-1.e-10<=high[0]))
        for k,(_,v,w)in zip((1,-1),(low,high)):
            np.testing.assert_allclose(v*w+k*(1.-w),mu,atol=2.e-11)
            np.testing.assert_allclose(v*v*w+(1.-w),second,atol=2.e-11)

    def test_simultaneous(self):
        rng=np.random.default_rng(448003)
        n=1024
        y=rng.normal(size=(n,9,16))*np.exp(rng.uniform(-4,4,(n,9,1)))
        y[:200,0]=0.
        y[0]=0.
        w=rng.dirichlet(np.ones(9)*.35,size=n)
        r=np.exp(rng.uniform(-5,5,n))
        p=R.population(y,r,w)
        u=R.directions(p)
        d=R.envelope(p,u)
        a=R.actual(y,r,w,u)
        gap=2.e-10
        self.assertTrue((d["lower"]<=a+gap).all())
        self.assertTrue((d["upper"]>=a-gap).all())
        self.assertTrue((d["lower"]>=d["second_low"]-gap).all())
        self.assertTrue((d["upper"]<=d["second_high"]+gap).all())
        self.assertTrue((d["lower"]>=d["jensen"]-gap).all())
        self.assertLess((d["upper"]-d["lower"]).mean(),(d["second_high"]-d["second_low"]).mean())

    def test_perfectly_ambiguous(self):
        y=np.array([[1.,1.],[-1.,-1.]])
        u=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
        a=R.envelope(R.population(y,1.),u)
        np.testing.assert_allclose(a["lower"],[0.,1.-np.sqrt(2.)],atol=1.e-7)
        np.testing.assert_allclose(a["upper"],[0.,1.-np.sqrt(2.)],atol=1.e-7)

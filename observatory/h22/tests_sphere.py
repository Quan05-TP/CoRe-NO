import unittest
import numpy as np
from . import sphere as S,radau as R

class Sphere(unittest.TestCase):
    def test_dual(self):
        rng=np.random.default_rng(3371)
        eig=np.sort(rng.uniform(-1.,1.,(500,16)),1)
        b=rng.normal(size=eig.shape)
        b[0:100,-1]=0.
        b[100:150]=0.
        b[150:200,-1]*=1.e-20
        eig[0:200,-1]=10.
        al=rng.uniform(.4,2.,len(b))
        be=rng.uniform(-1.,2.,len(b))
        hi,lo,u=S.sphere(eig,b,al,be)
        np.testing.assert_allclose((u*u).sum(-1),1.,atol=1.e-11)
        self.assertLess((hi-lo).max(),4.e-10)
        self.assertGreater((hi-lo).min(),-1.e-12)
        np.testing.assert_allclose(lo[100:150],10.*al[100:150],atol=1.e-10)

    def test_cover(self):
        rng=np.random.default_rng(725)
        w=rng.dirichlet([.4,.5,.1,.3,.7],(41,))
        y=rng.normal(size=(41,5,2))
        r=np.exp(rng.normal(size=41))
        P=R.population(y,r,w)
        angles=np.linspace(0.,2*np.pi,2049)
        u=np.stack([np.cos(angles),np.sin(angles)],-1)
        data=R.envelope(P,u)
        phi=S.gap(data["mean"],data["raw"],(1.-P["radius"]*P["cost"]/P["weight"])[:,None]**2)
        ok=np.abs(phi)>1.e-9
        self.assertTrue(np.array_equal(phi[ok]>0,data["upper"][ok]>0))
        hi,lo,v=S.no_improvement(P)
        self.assertTrue((hi>=phi.max(1)-1.e-10).all())
        self.assertTrue((lo<=hi+1.e-10).all())
        self.assertTrue((lo<=phi.max(1)+1.e-4).all())
        self.assertTrue(np.all(R.actual(y,r,w,u)[hi<0.]<=1.e-10))
        self.assertGreater(int((hi<0.).sum()),0)

    def test_subspace(self):
        point=np.array([[0.,1.]])
        p=R.population(point,.5)
        self.assertGreater(S.no_improvement(p)[1],0.)
        self.assertLess(S.no_improvement(p,np.eye(2)[:,:1])[0],0.)
        # The perfect alignment degeneracy m = s = 1 is inconclusive
        # under a strict, negative upper condition.
        p=R.population(point,np.sqrt(.5))
        self.assertGreaterEqual(S.no_improvement(p)[0],-1.e-10)
        with self.assertRaises(ValueError):S.no_improvement(p,np.eye(2)*4.)

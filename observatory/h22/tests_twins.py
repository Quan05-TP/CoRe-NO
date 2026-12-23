import numpy as np
import unittest
from . import twins as T,openings as A,bank as B,refine as R,crosswave as C
class Tests(unittest.TestCase):
    def test_zero(self):
        rng=np.random.default_rng(377)
        a,b=rng.normal(size=(2,163,140))
        v,r=T.witness(a,b)
        self.assertEqual(r["dimension"],23)
        np.testing.assert_allclose(v@a[:,:124],v@b[:,:124],atol=1.e-11)
        np.testing.assert_allclose(v@a[:,124:],-v@b[:,124:],atol=1.e-11)
        self.assertAlmostEqual(T.rates(v@a,v@b)["hold"],1.,places=10)
        y=T.kernel(np.c_[a[:,:124]-b[:,:124],a[:,124:]+b[:,124:]].T)
        for _ in range(256):
            z=rng.normal(size=y.shape[1])
            u=y@z/np.linalg.norm(z)
            self.assertLessEqual(np.linalg.norm((u@(a-b))[124:]),r["gain"]+.000001)
    def test_pair(self):
        for layer in (False,True):
            a,b=T.material(4703,layer,80)
            c,d=R.material(4703,layer,80)
            np.testing.assert_array_equal(a,c)
            np.testing.assert_array_equal(b,d)
            delta=(a-b)
            self.assertGreater(np.linalg.norm(delta),0.)
            delta[20:60,20:60]=0.
            self.assertFalse(np.any(delta))
    def test_measurement(self):
        s=np.random.default_rng(348).normal(size=(4,21,20,20))
        q=A.instruments()
        self.assertEqual(len(q),len(np.unique(q,axis=0)))
        self.assertTrue((np.abs(q[:,:2]-9.5).max(1)>5.).all())
        self.assertTrue((q[:,2]<=0).all())
        x=C.project(s)[0]
        for y,z in zip(x,s):
            a=A.measurement(q,z)
            np.testing.assert_allclose(y,np.r_[a[:124],a[-16:]],atol=1.e-11)
        for p in A.positions().values():np.testing.assert_array_equal(p[:16],np.arange(16))
    def test_design(self):
        rng=np.random.default_rng(97722)
        A0=rng.normal(size=(2,30,40))
        Y0=rng.normal(size=(2,7,40))
        reg=.086
        known=None
        for mode in ("Target","Direct","Volume","Novelty","Worst","Gap"):
            q,G=A.design(A0,Y0,reg,mode,17,pilot=7)
            self.assertEqual(len(set(q)),17)
            np.testing.assert_array_equal(q[:7],np.arange(7))
            for i in range(2):
                X=A0[i,q]
                Y=Y0[i]
                good=Y@np.linalg.solve(np.eye(40)+X.T@X/reg,Y.T)
                np.testing.assert_allclose(good,G[i],atol=1.e-10)
                m=A.evaluate(A0[i],Y,q,reg)
                self.assertLessEqual(m["mean"],m["trace"]+1.e-9)
                self.assertLessEqual(m["worst"],m["radius"]+1.e-9)
                self.assertLess(m["residual"],1.e-10)
    def test_marginal(self):
        rng=np.random.default_rng(432)
        a=rng.normal(size=(3,8,10))
        y=rng.normal(size=(3,5,10))
        q,H=A.design(a,y,.045,count=5,pilot=2)
        def trace(q):
            g=0.
            for x,t in zip(a,y):
                z=x[q]
                v=t@np.linalg.solve(np.eye(10)+z.T@z/.045,t.T)
                g+=np.trace(v)/np.trace(t@t.T)
            return g
        for j in range(2,len(q)):
            best=min(set(range(8))-set(q[:j]),key=lambda k:trace(np.r_[q[:j],k]))
            self.assertEqual(best,q[j])

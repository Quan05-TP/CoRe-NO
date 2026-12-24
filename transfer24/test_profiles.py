"""Numerical checks on array symmetries, transport and masked supervision."""
import unittest
import numpy as np
from . import advection as A, shifts as S, thermal as T, signal as N, volume as V, clocks as C


class Profiles(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(731)

    def test_temporal_targets(self):
        x = self.r.normal(size=(3,100,20,20)).astype("f4")
        which = S.indices(24,len(x),self.r)
        for mode in S.B.MODES:
            a,b,y = S.read(x,which,mode,dense=True)
            self.assertTrue(np.array_equal(y.reshape(len(x)*8,160)[:,A.CORE],b))
            z = x.copy()
            # Mask the whole of the particular rotated hole for one row.
            _,t,origin,flip,rev = which[0]
            z[:,:,(origin+np.arange(5,15))%20,5:15] = np.nan
            z[:,t+1:] = np.nan
            v,b = S.read(z,which[:1],mode)
            self.assertTrue(np.array_equal(v,a[:1]))
            self.assertTrue(np.isnan(b).all())

    def test_wall_reflections(self):
        f = self.r.normal(size=(1,100,20,20)).astype("f4")
        for m in S.B.MODES:
            a,b = S.read(f,np.array([[0,81,0,0,0]]),m)
            g = S.B.geometry(m)[0]
            for (idx,j,sign),shift in zip(T.views(m),[[0,0],[1,0],[0,1],[1,1]]):
                p,z = S.read(f,np.array([[0,81,0,*shift]]),m)
                valid = idx>=0
                q = a if sign==1 else 1.-a
                self.assertTrue(np.array_equal(q[:,idx[valid]],p[:,valid]))
                self.assertTrue(np.array_equal(b[:,j]*sign,z))
                self.assertTrue(np.all(g[~valid,2]<=-4))

    def test_differentiation(self):
        hidden = self.r.normal(size=(4,160))
        perturb = self.r.normal(size=hidden.shape)
        residual = self.r.normal(size=hidden.shape)
        for arm in A.ARMS:
            if arm=="Direct":
                continue
            h,g = A.transport(hidden,arm)
            f = lambda t: (A.transport(hidden+t*perturb,arm)[0]*residual).sum()
            diff = (f(.000001)-f(-.000001))*500000
            dot = np.sum(g(residual)*perturb)
            self.assertAlmostEqual(float(diff),float(dot),5)
            truth = self.r.normal(size=h.shape)
            loss = lambda t:A.loss(h+t*residual,truth,arm)[0]
            slope = (loss(.000001)-loss(-.000001))*500000
            self.assertAlmostEqual(float(slope),float(np.sum(A.loss(h,truth,arm)[1]*residual)),6)

    def test_metrics(self):
        y = self.r.normal(size=(50,160))
        a = A.metrics(y,y)
        self.assertTrue(np.allclose(a,[100.,100.,100.,100.,100.,1.]))
        self.assertTrue(np.allclose(A.metrics(0.*y,y),0.))

    def test_subcell(self):
        v = V.Volume(2783,2,48,48,25)
        a,g = v.flow()
        self.assertTrue(np.allclose(v.frame(),a,atol=2.e-6))
        self.assertTrue(np.all(g==0))
        for _ in range(12):
            v.step()
        a,g = v.flow()
        self.assertLess(v.no_slip(),1.e-5)
        self.assertTrue(np.allclose(v.frame(),a,atol=2.e-6))
        self.assertGreater(np.abs(g[:,2:]).max(),1.e-6)

    def test_seeds(self):
        x = self.r.normal(size=(9,75))
        v = self.r.normal(size=(41,75))
        a = self.r.normal(size=(41,3))
        z,c = C.propose(x,v,a)
        self.assertEqual(z.shape,(9,3,3))
        self.assertEqual(c.shape,(9,2))
        h,t = C.propose(x[:1],v,a)
        self.assertTrue(np.array_equal(h,z[:1]))
        self.assertTrue(np.allclose(t,c[:1]))
        p = C.peaks(x)
        self.assertTrue(np.min(np.diff(np.sort(p,axis=1),axis=1))>3)

    def test_ignore_unattempted(self):
        y = self.r.normal(size=(3,6,30))
        y[:,:,0] = np.arange(6)
        j = np.broadcast_to(np.arange(6),(3,6))>=np.arange(3)[:,None]
        v,e,k = C.summarize(dict(fits=y,valid=j))
        self.assertTrue(np.array_equal(e,np.arange(3)))
        self.assertTrue(np.array_equal(k,y[np.arange(3),np.arange(3),12:14]))
        self.assertTrue(np.array_equal(v,y[np.arange(3),np.arange(3),-16:]))


if __name__=="__main__":
    unittest.main()

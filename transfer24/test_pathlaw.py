"""Inter-alternative checks, calibration, masks and path convention."""
import unittest
import numpy as np
from . import believe as F, pairedpaths as P, timestamps as D, impulse as I
L,B = P.L,P.B


class Paths(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(5920155)

    def drawn(self,n=56,k=5):
        r = self.r
        x = r.normal(size=(n,75))
        v = r.normal(size=(n,k,160))
        h = r.uniform(.1,1.,(n,k))
        w = h/h.sum(1,keepdims=True)
        a = (v[...,L.C]*w[:,:,None]).sum(1)
        return L.Packet(x,v,w,r.uniform(0.,1.,(n,k)),{"Anchor":a,"First":v[:,0,L.C]},
                        r.normal(size=(n,4)),a[...,None])

    def test_geometry(self):
        a = self.drawn()
        p = L.shape(a.paths)
        np.testing.assert_array_equal(L.fold(p),a.paths)
        x,y,z = L.moments(p)
        np.testing.assert_allclose(L.combine((x+y.imag+z)[:,:,3:5]),a.paths[...,L.C])
        np.testing.assert_allclose(L.orient(L.orient(y,"basis"),"inverse"),y,atol=3.e-14)

    def test_subset_and_swap(self):
        p = self.drawn()
        f,j = L.bridge(p)
        g = p.take(slice(None))
        ix = self.r.permutation(p.mass.shape[1])
        for name in ("paths","error","mass"):
            setattr(g,name,getattr(g,name)[:,ix])
        v,m = L.bridge(g)
        np.testing.assert_allclose(f,v,atol=1.e-12)
        np.testing.assert_allclose(j,m,atol=1.e-12)
        q = p.take([5,2])
        for arm in P.ARMS:
            a,b,s = L.design(p,arm=arm)
            h,t,_ = L.design(q,s,arm)
            np.testing.assert_allclose(a[[5,2]],h)
            np.testing.assert_allclose(b[[5,2]],t,atol=1.e-12)

    def test_static(self):
        p = self.drawn()
        h = p.point["Anchor"]
        u = F.stats(p,h,"Static")
        y = F.stats(p,h,"Relation")
        p.paths[...,:100] *= 5.
        np.testing.assert_array_equal(F.stats(p,h,"Static"),u)
        self.assertGreater(np.max(abs(y-F.stats(p,h,"Relation"))),1.e-4)

    def test_models(self):
        p = self.drawn()
        h = p.point["Anchor"]
        y = self.r.normal(size=h.shape)
        q = p.take([0,1,5])
        for arm in F.ARMS:
            model = F.fit(p,h,y,arm)
            values = F.predict(model,p,h)
            self.assertEqual(values.shape,(len(y),5))
            np.testing.assert_allclose(values[[0,1,5]],F.predict(model,q,h[[0,1,5]]))
            self.assertTrue(np.all((values>=0.)&(values<=1.)))
        a,b,s = L.design(p)
        t = L.weighted(a,b,y,.001,relative=.5)
        u = P.V.D.optimize(a,b,y,.001)
        np.testing.assert_allclose(t,u,atol=5.e-9)

    def test_thermal_mask(self):
        n = 12
        x = self.r.normal(size=(n,75)).astype("f4")
        q = self.r.normal(size=(n,4,160)).astype("f4")
        held = self.r.normal(size=(n,7,160)).astype("f4")
        # If the omitted trace is recovered exactly, defect must vanish,
        # even for a large nonzero ambient level.
        for mode in B.MODES:
            r = dict(Profile=q,Direct=q[...,L.C],Drop=q,Couple=q,held=held,
                     test=np.tile((x+10.)[:,None],(1,7,1)))
            p = P.heat(mode,x+10.,r)
            np.testing.assert_allclose(p.error,0.,atol=1.e-10)

    def test_sampling(self):
        c,k = np.array([345.,504.]),np.array([28.,40.])
        t = np.arange(24,30)
        a,b = D.wave(c,k,t)
        np.testing.assert_allclose(a,D.D.table(c,k,t),atol=1.e-12)
        z = .00001
        q = [D.R.oscillator(c[:,None],k[:,None],t[None]+s*z)for s in (-1,1)]
        np.testing.assert_allclose((q[1]-q[0])/(2*z),b,atol=2.e-6)

    def test_impulse(self):
        for j in range(I.GROUPS):
            rng = np.random.default_rng(I.BASE+j*129073+97831)
            u,v,s = I.bump(*((96,64)if j%2==0 else (120,80)),rng)
            amp = np.linalg.norm(v,axis=(1,2))
            np.testing.assert_allclose(amp,np.full(3,amp[0]),rtol=1.e-6)
            self.assertLess(v.max(),1.)

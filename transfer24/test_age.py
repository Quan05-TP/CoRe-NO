"""Identities and guard tests on unobserved random simulations."""
import unittest
import numpy as np
from . import age_operator as O, age_ladder as H, age_transport as P
from . import age_filter as G, age_augment as V
A,F,B,R=O.A,O.F,O.B,O.A.R


class Mechanical(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(237655)
        self.mode=B.MODES[0]

    def test_nodup(self):
        V.check()
        A.G.check()
        with self.assertRaises(ValueError):
            A.data(None,"test",self.mode,True)

    def test_schur(self):
        q=self.r.normal(size=(36,16,4))
        z=self.r.normal(size=(36,3))
        y=self.r.normal(size=(36,16))
        reg=.005
        aa=O.fit(O.moments(q,z,y),reg,.06)
        n=np.zeros((52,52))
        t=np.zeros(52)
        full=np.concatenate([q,(z[:,None,:,None]*np.eye(16)[None,:,None]).reshape(36,16,48)],2)
        for r,w,v in zip((.4,1.,.1),O.views(full),O.views(y)):
            a=w.reshape(-1,52)
            h=v.ravel()
            n+=a.T@a*(r/(h@h))
            t+=a.T@h*(r/(h@h))
        g=n[:4,:4]
        g+=reg*np.diag(np.diag(g))
        n[4:,4:]+=.06*np.trace(n[4:,4:])/48*np.eye(48)
        bb=np.linalg.solve(n,t)
        np.testing.assert_allclose(O.evaluate(q,z,aa),full@bb,rtol=1.e-7,atol=1.e-9)

    def test_signed(self):
        a=self.r.normal(size=(12,160))
        v=self.r.normal(size=(3,320))
        self.assertAlmostEqual((P.adjoint(v)*a).sum(),(P.decompose(a)*v).sum(),10)
        d=P.modes()
        np.testing.assert_allclose(d@d.T,np.eye(160),atol=2.e-7)
        for mode in B.MODES:
            q=P.M.change(mode,"Flow")
            np.testing.assert_allclose(q.T@q,np.eye(32),atol=4.e-7)

    def test_derivative(self):
        y=self.r.normal(size=(80,160))*.02
        a=self.r.normal(size=y.shape)*.02
        v=self.r.normal(size=y.shape)
        for kind in ["Incoming","Outgoing","Diagonal","ReverseWidth","Transform"]:
            m=P.operator(y,kind)
            self.assertGreater(np.linalg.eigvalsh(m)[0],0.)
            h,d=P.loss(a,y,m)
            g=(P.loss(a+1.e-6*v,y,m)[0]-P.loss(a-1.e-6*v,y,m)[0])*5.e5
            self.assertAlmostEqual(g,np.sum(d*v),6)

    def test_quartet(self):
        y=self.r.normal(size=(80,16))
        p=self.r.normal(size=(80,3,16))
        v=self.r.normal(size=p.shape)
        norm=H.scale(y)
        t,d=H.objective(y,p,norm)
        w=(H.objective(y,p+1.e-5*v,norm)[0]-H.objective(y,p-1.e-5*v,norm)[0])*.5e5
        self.assertAlmostEqual(w,np.sum(v*d),6)

    def test_modal(self):
        for arm in ("Flow","Mix","Plain"):
            p=self.r.normal(size=(4,160+16*48))
            g=self.r.normal(size=(4,160))
            v=self.r.normal(size=p.shape)
            b=self.r.normal(size=(4,32))
            y,back=P.M.vector(p,b,arm)
            u=P.M.vector(p+v*1.e-5,b,arm)[0]-P.M.vector(p-v*1.e-5,b,arm)[0]
            self.assertAlmostEqual((u*g).sum()*.5e5,(back(g)*v).sum(),6)

    def test_unique(self):
        x=self.r.normal(size=(80,75))
        for mode in B.MODES:
            for kind in ("Forward","Back","Plain","Skip","Near","Scramble"):
                idx=H.groups(mode,kind)
                self.assertEqual(sorted(np.concatenate(idx)),list(range(75)))
            for arm in G.FILTERS:
                law=G.project(x,mode,arm)
                y=G.apply(x,law)
                np.testing.assert_allclose(G.apply(x[7:8],law),y[7:8],atol=2.e-9)


if __name__=="__main__":
    unittest.main()

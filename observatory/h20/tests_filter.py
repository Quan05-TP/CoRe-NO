import unittest
import numpy as np
from . import belief,laws
from .stream import N,D,PILOT,Y,BUDGET,IDS,PLANS,Stream

class TestBelief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(33)
        cls.u=rng.normal(size=(6,N))
        data=[rng.standard_normal((220,D)) for _ in range(4)]
        cls.bank=laws.train(data)
    def test_budget(self):
        s=Stream(self.u)
        with self.assertRaises(ValueError):s.step(18)
        s.step(0)
        with self.assertRaises(ValueError):s.step(0)
        with self.assertRaises(ValueError):s.step(-1)
        with self.assertRaises(ValueError):s.receipt()
        for i in range(1,75):s.step(i)
        with self.assertRaises(ValueError):s.step(81)
    def test_linear_system(self):
        for rule in PLANS:
            ref=belief.fixed(self.bank,self.u,rule)
            y=belief.predict(self.bank,self.u,rule)
            for k in ref:np.testing.assert_allclose(y[k],ref[k],atol=1.e-11)
    def test_unread(self):
        a=belief.evaluate(self.bank,self.u)
        x=np.full_like(self.u,np.nan)
        rows=np.arange(len(x))[:,None]
        x[rows,a['order']]=self.u[rows,a['order']]
        b=belief.evaluate(self.bank,x,batch=1)
        for k in a:np.testing.assert_allclose(a[k],b[k],atol=1.e-10)
    def test_affine(self):
        u=self.u
        a=belief.evaluate(self.bank,u)
        b=belief.evaluate(self.bank,-2.*u+3.)
        np.testing.assert_array_equal(a["order"],b["order"])
        np.testing.assert_allclose(a["mean"]*(-2),b["mean"],atol=1e-10)
        np.testing.assert_allclose(a["var"]*4,b["var"],atol=1e-10)
    def test_single_component(self):
        bank=(self.bank[0][:1],np.ones(1))
        st=belief.Filter(bank,Stream(self.u)).state()
        s=belief.scores(st,3)
        for k in ("known","quadratic","cubic"):
            np.testing.assert_allclose(s["linear"][:,PILOT:],s[k][:,PILOT:],atol=1e-12)
    def test_bounds(self):
        st=belief.Filter(self.bank,Stream(self.u)).state()
        s=belief.scores(st,3)
        for a,b in (("linear","quadratic"),("quadratic","cubic")):
            self.assertTrue((s[a]<=s[b]+1e-13).all())
        self.assertTrue((s["cubic"][:,PILOT:]<=st.moments()[1].sum(1)[:,None]).all())
    def test_conflict(self):
        # Residual sign cannot distinguish two centered laws. A large absolute
        # reading reveals the law and therefore the unknown response sign.
        p=np.array([[.5,.5]])
        m=np.zeros((1,2,D))
        m[0,:,N]=[1.,-1.]
        v=np.broadcast_to(np.eye(D),(1,2,D,D)).copy()
        v[0,1,PILOT,PILOT]=9.
        state=belief.State(p,m,v,15,np.ones((1,N),bool))
        s=belief.scores(state,3)
        self.assertEqual(s["known"].max(),0.)
        self.assertEqual(s["linear"].max(),0.)
        expected=16./(3*41*13/11-25.)
        self.assertAlmostEqual(s["quadratic"][0,PILOT],expected,places=12)
        self.assertAlmostEqual(s["cubic"][0,PILOT],expected,places=12)

import unittest
import numpy as np
from . import dispersion as D, secants as S, supplement as Z
R = D.R


class Discovery(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(459331)

    def test_schur(self):
        u = self.r.normal(size=(12,6,75))
        k = self.r.normal(size=(12,6,160))
        m = self.r.normal(size=(12,75))
        s = self.r.uniform(.4,8.,len(m))
        prior = (np.zeros(75),np.zeros(160),np.eye(75),np.zeros((75,160)))
        out = S.solve(dict(visible=u,hidden=k,motion=m,scale=s),prior,local=.4)
        for j in range(len(m)):
            a = np.linalg.solve(u[j].T@u[j]+2.5*np.eye(75),m[j])
            np.testing.assert_allclose(s[j]*(k[j].T@u[j]@a),out["local_update"][j],atol=1.e-11)
            np.testing.assert_allclose(out["contraction"][j]+out["noise"][j],
                                       s[j]**2*(k[j]**2).sum(0),atol=1.e-11)
            self.assertTrue(0.<out["explained"][j]<1.)
        out = S.solve(dict(visible=u*0.,hidden=k,motion=m,scale=s),prior)
        self.assertEqual(np.max(out["contraction"]),0.)
        self.assertEqual(np.max(abs(out["local_update"])),0.)

    def test_quadrature(self):
        y = self.r.normal(size=(5,6,160))
        a,b,c = S.R.phasors(y)
        p = S.R.conjugate(y)
        for j in range(2):
            for i in range(2):
                ix = np.arange(4)*4+(i if not j else 3-i)
                np.testing.assert_allclose(p[...,j,:,i],a[...,j,ix])
        np.testing.assert_allclose(a,b[...,None,:]*c.conj())

    def test_stability(self):
        for c,b in ((103.,12.),(380.,39.),(520.,57.)):
            t = np.arange(0,30,2)
            m = D.evolution(c,b,t,2000,True)-R.oscillator(c,b,t)
            p = D.table(np.array([c]),np.array([b]),t)
            np.testing.assert_allclose(m,p[0],atol=2.e-13)
            self.assertTrue(np.all(np.abs(m[0])<1.e-12))

    def test_compensation(self):
        a = np.zeros((2,30))
        a[:,2] = 2
        a[:,3:9] = [[11.,17.,2.67,52.,51.,4.],[54.,5.,5.4,14.,20.,3.7]]
        a[:,12:14] = [[192.,16.],[516.,59.]]
        for mode in D.B.MODES:
            y,j,q = D.signal(a,mode,2)
            # Verify independent replay of the projected perturbation.
            v = []
            g = R.plan(mode)
            _,p,u = R.spectrum()
            f = R.pixel()@p
            for row in a:
                z = R.initial(row[None,3:9].reshape(1,2,3),np.ones((1,2)))[0]
                t = D.evolution(*row[12:14],np.arange(30),2000,True)
                h = f@((u@z@u.T)*t)@f.T
                s = h[g[:,2]+27,g[:,0],g[:,1]]
                s[75:] -= h[28,8:12,8:12].reshape(-1)
                v.append(s)
            np.testing.assert_allclose(y+q,v,atol=1.e-11)
            nuisance = self.r.normal(size=j.shape[:2])*.0001
            dy = np.einsum("nk,nkj->nj",nuisance,j)
            meas = (y+q+dy)[:,:75]
            r = D.partial(a,meas,mode,2)
            np.testing.assert_allclose(r["initial"]+r["orth"],(y+q+dy)[:,75:],atol=1.e-12)
            np.testing.assert_allclose(r["orth"],D.partial(a,y[:,:75],mode,2)["orth"])
            self.assertTrue(np.all((r["fraction"]>=0)&(r["fraction"]<=1.)))

    def test_frozen_observations(self):
        s = np.array([[1,2,3,4]]*4,float)
        a = self.r.normal(size=(4,30))
        a[:,0] = [0.,.1,.1,.2]
        flag = Z.need(np.ones(len(a)),s,a)
        np.testing.assert_array_equal(flag,[False,True,True,True])
        q = Z.update(self.r.normal(size=(9,75)),"Twelve",{"branch":np.full(9,2)})
        self.assertFalse(q["accept"].any())

    def test_split(self):
        a = np.zeros(30)
        for k in (2,3):
            a[2] = k
            a[3:12] = [5.,10.,2.,8.,11.,2.,50.,42.,4.]
            seq = np.stack(list(Z.S.slides(a)))
            self.assertEqual(seq.shape,(18*k,3,3))
            self.assertTrue(np.isfinite(seq).all())


if __name__=="__main__":
    unittest.main()

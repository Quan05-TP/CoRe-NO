import unittest
import numpy as np

from . import resonance as R, mixture as M, plates as P, cohort as C


class Checks(unittest.TestCase):
    def test_geometry(self):
        x = np.random.default_rng(51).normal(size=(13,20,20)).astype("<f4")
        with self.assertRaises(ValueError):
            C.projected(x,1)
        x[:,5:15,5:15] = 0.
        y = C.projected(x,1)
        for mode in R.B.MODES:
            g,j = R.B.geometry(mode)
            self.assertTrue(np.array_equal(y[0,j],x[g[:,2]+12,g[:,0],g[:,1]]))
        q = np.vstack((y,y))
        info = C.collisions(q,y)
        self.assertTrue(all(v["internal"]==v["previous"]==1 for v in info.values()))

    def test_wave(self):
        for b in (0,1,2):
            u = R.initial(*R.stimuli(102,4))
            a = R.propagate(u,220.,23.,0.,b)
            np.testing.assert_allclose(a,u,atol=1.e-12)
            a = R.propagate(u[0],280.,18.,np.arange(30),b)
            v = R.pixel()@a@R.pixel().T
            for mode in R.B.MODES:
                grid = R.plan(mode)
                k = R.kernels(280.,18.,grid,b)
                q = k.reshape(91,-1)@u[0].reshape(-1)
                p = v[27+grid[:75,2],grid[:75,0],grid[:75,1]]
                np.testing.assert_allclose(q[:75],p,atol=1.e-12)
                np.testing.assert_allclose(q[75:],(v[-1]-v[-2])[8:12,8:12].ravel(),atol=1.e-12)

    def test_schur(self):
        g = R.plan("Twelve")
        k = R.kernels(314.,21.,g)
        m,_ = M.compression(g)(k)
        a,r,f,s = M.conditional(m,.001)
        h = m[:75,:75]+np.eye(75)*np.trace(m[:75,:75])/75000.
        np.testing.assert_allclose(a.T@h@a,np.eye(75),atol=1.e-10)
        np.testing.assert_allclose(h@f,m[:75,75:],atol=1.e-10)
        self.assertAlmostEqual(np.linalg.slogdet(h)[1],r)
        self.assertGreater(np.linalg.eigvalsh(s)[0],0.)
        for t in (1.,2.,4.):
            p = M.responsibility(np.array([[1400.,-50.,0],[1.,2.,3.]])/t)
            np.testing.assert_allclose(p.sum(1),1.)

    def test_constant_and_projection(self):
        z = P.Plates(124,b=2)
        z.state.fill(0)
        z.step()
        np.testing.assert_allclose(z.state,0.,atol=1.e-8)
        np.testing.assert_allclose(z.frame().mean(axis=1),np.broadcast_to(1.-(np.arange(20)+.5)/20,(2,20)),
                                   atol=1.e-6)
        z = P.Plates(124,b=2)
        for _ in range(32):
            z.step()
        self.assertLess(z.no_slip(),1.e-5)
        self.assertTrue(np.isfinite(z.frame()).all())
        self.assertEqual(z.state.dtype,np.complex64)


if __name__=="__main__":
    unittest.main()

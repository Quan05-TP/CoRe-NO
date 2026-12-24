"""Theoretical contracts for linearized ambiguity and simulated fluxes."""
import unittest
import numpy as np
from . import flux as F, resonance as R, sensitivity as S, chart as C
from . import resonant as Q, advection as A


class Local(unittest.TestCase):
    def test_support(self):
        rng = np.random.default_rng(173)
        j = rng.normal(size=(2,9,75))
        h = rng.normal(size=(2,9,16))
        s = np.array([.005,.2])
        a = rng.normal(size=(2,16))
        cov = S.project(j,h,s)
        for i in range(2):
            v = h[i]@a[i]
            m = np.eye(9)+j[i]@j[i].T/s[i]**2
            p = np.linalg.solve(m,v)
            r = p/np.sqrt(p@m@p)
            self.assertAlmostEqual(r@r+np.sum((r@j[i])**2)/s[i]**2,1.)
            self.assertAlmostEqual(r@v,np.sqrt(a[i]@cov[i]@a[i]))

    def test_static_mode(self):
        j = np.zeros((1,2,75))
        j[0,0,0] = 1.
        cov = S.project(j,np.eye(2)[None],np.array([1.e-5]))
        self.assertTrue(np.allclose(cov[0],np.diag([1.e-10,1.]),atol=1.e-15))

    def test_numerical_truth(self):
        # Compare projected histories and responses on two pulses
        # with the analytic forward routine and the full path.
        y,params = Q.draw(13,1,3)
        q,keep = R.stimuli(7203711+13*49157,3)
        for mode in A.B.MODES:
            x = A.B.select(y,mode)
            for i in range(3):
                k = int(keep[i].sum())
                r = C.E.fast(q[i:i+1,:k],params[:1,0],mode,
                             damping=params[:1,1],get_jac=False)
                self.assertTrue(np.allclose(r[0],x[i],atol=1.e-6))
                row = np.zeros((1,30))
                row[0,2] = k
                row[0,3:3+3*k] = q[i,:k].ravel()
                row[0,12:14] = params[0]
                row[0,14:] = r[0,75:]
                v = C.path(row)[0]
                desired = y[i,140:].reshape(5,10,10)[1:,3:7,:].reshape(-1)
                self.assertTrue(np.allclose(v,desired,atol=1.e-6))

    def test_parity(self):
        g = np.ones((1,2,4,12,12),dtype="f4")
        i = np.array([[0,1,0,a,b] for a in range(2) for b in range(2)])
        u = F.read_flux(g,i)[:,:,0,0]
        expected = [[1,1,1,1],[1,-1,-1,1],[-1,1,-1,1],[-1,-1,1,1]]
        self.assertTrue(np.array_equal(u,expected))
        g[:,1] = np.arange(144).reshape(12,12)
        y = F.read_flux(g,i)
        self.assertTrue(np.array_equal(y[0,0],-y[2,0,::-1]))
        self.assertTrue(np.array_equal(y[0,1],-y[1,1,:,::-1]))
        i[0,2] = 5
        with self.assertRaises(ValueError):
            F.read_flux(g,i)


if __name__=="__main__":
    unittest.main()

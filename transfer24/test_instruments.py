import unittest
import numpy as np
from . import instruments as I, front as F


class Receiver(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(177476)

    def test_spending(self):
        q = self.r.normal(size=(8,124)).astype("f4")
        for m in I.B.MODES:
            p = F.readout(q,m)
            h = I.mask(m)
            np.testing.assert_array_equal(h[1:-1].sum(0),h[-1])
            self.assertTrue((h[-1]==(np.arange(75)>=16)).all())
            self.assertTrue(np.array_equal(p[:,:16],q[:,:16]))
            for mask in h:
                a = p.copy()
                a[:,mask] = np.nan
                v = np.broadcast_to(mask,a.shape)
                for x,y in zip(I.design(p,v,m),I.design(a,v,m)):
                    np.testing.assert_array_equal(x,y)
                    self.assertTrue(np.isfinite(y).all())

    def test_parity(self):
        for m in I.B.MODES:
            grid = I.B.geometry(m)[0]
            for j,(g,f,s) in enumerate(I.mirrors(m)):
                good = g>=0
                u = grid.copy()
                if j&1:
                    u[:,0] = 19-u[:,0]
                if j&2:
                    u[:,1] = 19-u[:,1]
                np.testing.assert_array_equal(u[good],grid[g[good]])
                np.testing.assert_array_equal(f[f],np.arange(160))

    def test_pilot(self):
        z = self.r.normal(size=(16,16))
        d = {k:self.r.normal(size=(70,75))for k in F.L.FAMILIES}
        out = F.L.choice(z,d)[1]
        for v in d.values():
            v[:,16:] = np.nan
        np.testing.assert_array_equal(out,F.L.choice(z,d)[1])
        self.assertRaises(ValueError,F.L.choice,np.zeros((16,17)),d)

    def test_router(self):
        r = np.array([1.,.001,.035,.17,.04])
        s = np.zeros((len(r),4))
        s[2:4,3] = 10.
        p = r>.9
        a = F.route(p,r,s)
        np.testing.assert_array_equal(a,[2,1,1,0,0])
        for h in ([1,0,2],[4],[0,3]):
            np.testing.assert_array_equal(a[h],F.route(p[h],r[h],s[h]))

    def test_score_derivatives(self):
        n = 15
        v = self.r.normal(size=(n,235))
        z = self.r.normal(size=(n,160))
        h = self.r.random((n,75))<.4
        u = self.r.normal(size=(n,75))
        for arm in ("Direct","Profile","Drop","Couple","Recover"):
            def loss(y):
                return I.objective(y,z,u,h,arm)
            base,g = loss(v)
            for j in range(3):
                r = self.r.normal(size=v.shape)
                a,b = loss(v+1.e-5*r),loss(v-1.e-5*r)
                self.assertAlmostEqual((a[0]-b[0])/2.e-5,np.sum(g*r),places=7)

    def test_blind(self):
        q = self.r.normal(size=(5,124)).astype("f4")
        for m in I.B.MODES:
            a = F.readout(q,m)
            q0 = q.copy()
            q0[:,np.setdiff1d(np.arange(124),I.B.geometry(m)[1])] = np.nan
            np.testing.assert_array_equal(a,F.readout(q0,m))
            mask = I.mask(m)
            hidden = np.broadcast_to(mask[-1],a.shape)
            x = I.design(a,hidden,m)[0]
            net = I.N.Signal([x.shape[1],64,235],self.r)
            v = (net,m,*I.N.statistics(x))
            step = I.reconstruct(v,a,"Set")
            for j,h in enumerate(mask[1:]):
                b = a.copy()
                b[:,h] += 50
                s = I.reconstruct(v,b,"Set")
                for k in ("test","held"):
                    np.testing.assert_array_equal(step[k][:,j],s[k][:,j])


if __name__=="__main__":
    unittest.main()

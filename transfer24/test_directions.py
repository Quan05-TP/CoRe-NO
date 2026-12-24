"""Contracts for conditional directions, path orientation and energy scores."""
import unittest
import numpy as np
from . import harmonic as H, defect as F, directions as D, arrival as Q, particles as T


class Directions(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(1037)

    def test_orthogonal(self):
        p = H.subspaces()
        x = self.r.normal(size=(6,7,16))
        v = H.divide(x)
        self.assertTrue(np.allclose(v.sum(-2),x))
        self.assertTrue(np.allclose((v*v).sum((-1,-2)),(x*x).sum(-1)))
        self.assertTrue(np.allclose(p,p@p))

    def test_anchor(self):
        x = self.r.normal(size=(6,160))
        v = H.harmonic(x)
        self.assertEqual(v.shape,(6,5,8))
        r = x.reshape(-1,4,4,10)
        hand = np.fft.fft(r,axis=1)[:,1]
        self.assertTrue(np.allclose(v[:,0,:4],hand[:,:,0]))
        self.assertTrue(np.allclose(v[:,-1,4:],hand[:,:,5]))
        self.assertTrue(np.allclose(v[:,3,4:],hand[:,:,6]))

    def test_projections(self):
        x = self.r.normal(size=(24,75))
        u = np.broadcast_to(x[:,None,:],(24,6,75))
        for mode in H.B.MODES:
            self.assertTrue(np.allclose(F.face(x,u,mode),0.))
            self.assertTrue(np.allclose(F.face(x,u,mode,"measured"),0.))

    def test_score(self):
        q = self.r.normal(size=(12,4,160))
        z = self.r.normal(size=(12,160))
        p = self.r.normal(size=q.shape)
        for arm in ("Energy","Collapse","Multi","Focus","Distribution"):
            value = lambda t:T.loss(q+t*p,z,arm)[0]
            diff = (value(.00001)-value(-.00001))/.00002
            exact = np.sum(p*T.loss(q,z,arm)[1])
            self.assertAlmostEqual(diff,exact,6)

    def test_partitions(self):
        ids = [T.fine_ids(f) for f in T.FOLDS]
        self.assertTrue(np.array_equal(np.sort(np.concatenate(ids)),np.arange(256)))
        for row in ids:
            self.assertTrue(np.all(row[::2]%2==0))
            self.assertTrue(np.array_equal(row[::2]+1,row[1::2]))

    def test_independence(self):
        # Batch composition, including an outlier with a huge magnitude
        # at a different position in the table, cannot change a prediction.
        def block(n,k=5):
            y = self.r.normal(size=(n,k,160))
            x = self.r.normal(size=(n,75))
            w = self.r.uniform(.1,1.,(n,k))
            w = w/w.sum(1,keepdims=True)
            base = self.r.normal(size=(n,16))
            c,g,q = H.geometry(y,w,base)
            return dict(evidence=w[...,None],alignment=H.pressure(x,x[:,None]*w[...,None],"Twelve"),
                        transport=c,modal=g,field=q,anchor=H.divide(base),weight=w,full=y)
        h = block(32)
        d = block(15)
        y = self.r.normal(size=(32,16))
        fit = D.fit(h,y,"Twelve")
        full = D.predict(fit,d)
        subset = {k:v[:3] for k,v in d.items()}
        self.assertTrue(np.allclose(D.predict(fit,subset),full[:3]))
        idx = [3,1,0,4,2]
        p = {k:v[:,idx]if k!="anchor" else v for k,v in d.items()}
        self.assertTrue(np.allclose(D.predict(fit,p),full))
        q = Q.proto(d["full"],d["weight"])
        u = Q.proto(p["full"],p["weight"])
        d["full"][4] *= 1.e5
        v = Q.proto(d["full"],d["weight"])
        for arm in Q.ARMS:
            self.assertTrue(np.allclose(Q.columns(q,arm),Q.columns(u,arm)))
            self.assertTrue(np.allclose(Q.columns(q,arm)[:3],Q.columns(v,arm)[:3]))


if __name__=="__main__":
    unittest.main()

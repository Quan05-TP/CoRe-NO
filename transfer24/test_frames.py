import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import judgment as J, resolution_time as T

F,L = J.F,J.L


def packet(n=9,k=10,sys=0):
    r = np.random.default_rng(4321+sys)
    w = r.uniform(.2,1.,(n,k))
    w /= w.sum(1,keepdims=True)
    x = r.normal(size=(n,75))
    q = r.normal(size=(n,k,160))
    y = r.normal(size=(n,16))
    d = {row[sys+1]:r.normal(size=(n,16))for row in J.PAIR}
    point = dict(Anchor=y,Direct=d["Anchor"])
    p = L.Packet(x,q,w,np.ones((n,k)),point,x[:,:3],y[...,None])
    return p,d,r.normal(size=(n,160))


class Tested(unittest.TestCase):
    def test_snapshot(self):
        with TemporaryDirectory()as where:
            out = Path(where)/"data.npz"
            p,d,y = packet()
            m = dict(s=(p,d,y),a=[.5,7,None,"value"])
            J.G.save(out,m)
            t = J.G.load(out)
            self.assertEqual(m["a"],t["a"])
            np.testing.assert_array_equal(p.paths,t["s"][0].paths)
            np.testing.assert_array_equal(d["Stack"],t["s"][1]["Stack"])

    def test_exclusive(self):
        trained = J.fit([packet(64,5,0),packet(64,7,1)])
        for j in range(2):
            p,d,y = packet(8,5+j*2,j)
            ix = np.array([5])
            k = {name:v[ix]for name,v in d.items()}
            t = J.read(trained,p,d,j,J.B.MODES[j])
            s = J.read(trained,p.take(ix),k,j,J.B.MODES[j])
            for row,group in zip(s,t):
                self.assertEqual(row.keys(),group.keys())
                for tag in row:
                    np.testing.assert_allclose(row[tag],group[tag][ix],atol=1.e-8)

    def test_degenerate(self):
        p,d,y = packet()
        h = d["Resolved"]
        p.paths.fill(0.)
        a = np.zeros_like(h)
        for arm in J.PROPOSE:
            u = F.matrix(p,a,arm)
            self.assertTrue(np.isfinite(u).all())
            np.testing.assert_allclose(u,0.)
        self.assertTrue((J.J.labels(y[:,J.C],a)==0).all())

    def test_orthogonal_event(self):
        p,d,y = packet(218)
        t = y[:,J.C]
        h = d["Resolved"]
        a,b = J.J.parts(t),J.J.parts(h)
        np.testing.assert_array_equal(J.J.labels(t,h),((b*(2*a-b)).sum(-1)>0.))
        np.testing.assert_allclose(h,b[:,1:].sum(1),atol=1.e-10)
        np.testing.assert_allclose(((h-t)**2).sum(-1),((a[:,1:]-b[:,1:])**2).sum((1,2)))

    def test_grid(self):
        x = np.arange(30.)
        t = T.T.effective(x,"mirror")
        self.assertLess(np.max(abs(x-t)),1.e-5)
        c,k = np.array([132.,512.]),np.array([25.,46.])
        q = T.D.evolution(c[:,None],k[:,None],x[None],2000,True)
        d = T.R.oscillator(c[:,None],k[:,None],x[None])
        v = T.D.table(c,k,x)
        np.testing.assert_allclose(q,d+v,atol=1.e-10)

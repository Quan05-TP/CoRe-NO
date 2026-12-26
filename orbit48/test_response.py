"""CPU checks for H47 and H48 after the two model lists were frozen."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import response as Q,forward as F,audit as A
from aperture47 import modal as M,signals as S,forward as V,audit as P
from interval46 import geometry as G,cases as C
from pathlib import Path


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(480759)
        cls.v=S.source("Cross","cpu",1,8)

    def test_counts(self):
        self.assertEqual(len(list(A.inventory(Path("."),"Stages"))),128)
        self.assertEqual(len(list(P.inventory(Path("."),"Stages"))),458)
        self.assertEqual(set(Q.NAMES)&set(V.ALL),set())
        self.assertEqual(len(set(V.PLAIN)),21)

    def test_isolation(self):
        x=torch.randn(7,75)
        for k in Q.NAMES:
            n=Q.Reader("Cross",k).eval()
            with torch.no_grad():
                a=n(x)
                b=n(torch.cat([x[:1],torch.randn_like(x[1:])*1.e5]))
                torch.testing.assert_close(a[:1],b[:1],atol=1.e-5,rtol=1.e-5)
                torch.testing.assert_close(n(3.*x+.5),a*3.,atol=2.e-5,rtol=.0001)
                if k not in ("NoSign","GroupDeep"):
                    torch.testing.assert_close(n(-x),-a,atol=2.e-5,rtol=.0001)
            l=n.loss(self.v,None)
            l.backward()
            self.assertTrue(all(t.grad is None or torch.isfinite(t.grad).all()for t in n.parameters()))

    def test_geometry(self):
        # The extra site changes position when the chart is rotated.
        # Test the physical index mapping including the extra site.
        a,m,t=Q.chart("Cross")
        x=torch.tensor(G.points("Cross"))*2-19
        y=torch.tensor(G.CORE)*2-19
        extra=x[24]
        side=torch.stack([torch.stack([i,j])for i in (-extra[0],extra[0])
            for j in (-extra[1],extra[1])])
        side=torch.cat([side,side.flip(1)])
        side=torch.tensor(sorted(set(map(tuple,side.tolist()))))
        self.assertEqual(m.sum().item(),8)
        self.assertEqual(len(side),8)
        for j in range(8):
            b=x[a[j]]
            mat=x[:2].double().inverse()@b[:2].double()
            self.assertTrue(torch.equal((mat@mat.T).round().long(),torch.eye(2,dtype=torch.long)))
            u=mat.round().long()
            self.assertTrue(torch.equal(x[:24]@u,b))
            self.assertTrue(torch.equal(y@u,y[t[j]]))
            self.assertTrue(torch.equal(side[m[j].argmax()]@u,extra))

    def test_reorientation(self):
        x=torch.randn(12,3,25)
        q=Q.Reader("Cross","Vector").eval()
        a,m,t=Q.chart("Cross")
        # Preserve the scalar at the 25th site and rotate its presence
        # bit jointly with the 24 values. Construct the action on the
        # 8 possible locations using the group multiplication table.
        with torch.no_grad():
            base=q(x)
            for j in range(8):
                b=x.clone()
                b[:,:,:24]=x.index_select(2,a[j])
                order=torch.stack([(a==a[j][a[k]]).all(1).nonzero()[0,0]for k in range(8)])
                q.mask.copy_(m.index_select(0,order))
                y=q(b)
                torch.testing.assert_close(y,base.index_select(-1,t[j]),atol=1.e-5,rtol=.0001)
            q.mask.copy_(m)
            y=q(x)
            torch.testing.assert_close(y,base)

    def test_action_decomposition(self):
        with torch.no_grad():
            u=self.v[:35,:75]
            for scale in (1.e-6,1.e3):
                z=V.learned(M.Study("Cross",M.PRIMARY).eval(),[u*scale]*3)
                V.check(M.PRIMARY,z,len(u))
            z=F.learned(Q.Reader("Cross",Q.PRIMARY).eval(),[u]*3)
            F.check(Q.PRIMARY,z,len(u))
            b=z["pred"]
            self.assertTrue(np.all(np.abs(b[0])<=2.*np.abs(b[1])+2.e-5))

    def test_delay(self):
        x=np.random.default_rng(8).normal(size=(30,5,len(C.sites()))).astype("f")
        for p in ("Even","Cross"):
            for lag in range(3):
                y=x.copy()
                y[:,5-lag:]=1.e5
                y[:,:2-lag]=-1.e5
                y[:,:,[i for i,k in enumerate(C.sites())if k not in G.points(p)]]=1.e6
                np.testing.assert_array_equal(C.axes(y,p,lag),C.axes(x,p,lag))


if __name__=="__main__":unittest.main()

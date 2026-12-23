import unittest
import math
import torch
import numpy as np
from . import radii as R
from ..h20 import packets as P,stream as S

class TestScore(unittest.TestCase):
    def test_margins(self):
        torch.manual_seed(290)
        y=torch.randn(2048,16,dtype=torch.double)
        y[:5]=0
        r=torch.exp(torch.linspace(-7,4,17,dtype=y.dtype)).view(1,-1,1)
        r=r.expand(len(y),-1,-1)
        u=R.normalize(torch.randn(len(y),17,16,dtype=y.dtype))
        lo,hi=R.interval(y,u,r)
        gain=(R.mag(y[:,None])-R.mag(y[:,None]-r*u))/r
        self.assertLess(float((lo-gain).max()),1.e-11)
        self.assertLess(float((gain-hi).max()),1.e-11)
        for s in (-1.,1.):
            a=s*torch.ones(12,16,dtype=y.dtype)
            u=torch.ones(12,1,16,dtype=y.dtype)
            r=torch.ones(12,1,1,dtype=y.dtype)
            l,h=R.interval(a,u,r)
            torch.testing.assert_close(l if s<0 else h,s*r)
        # Equal and opposite responses have identical Gram matrices.
        a=R.normalize(torch.randn(16,16,dtype=y.dtype))
        r=torch.full((len(a),13,1),.6,dtype=y.dtype)
        l,c=R.labels(a,r)
        h,b=R.labels(-a,r)
        torch.testing.assert_close(l,-h)
        torch.testing.assert_close(c,b)
        pre=R.step((l+h)*.5,c,r)
        after=R.step(l,c,r)
        self.assertTrue((pre[0]==0).all())
        self.assertTrue((after[1]>0).all())
        torch.testing.assert_close(after[0],.6*a)

    def test_masks(self):
        torch.manual_seed(650)
        q=torch.from_numpy(P.masks()[:24])
        x=torch.randn(24,S.N)
        y=torch.randn(24,16)
        t=torch.randn(12,500)
        for name in ("Signed-pace-direct","Joint-pace-coherent","Score-pace-direct",
                     "Shared-pace-coherent","Shuffle-pace-direct","Force-pace-coherent"):
            m=R.Rays(name)
            s=m(x,q)
            a=m(torch.where(q,x,torch.nan),q)
            torch.testing.assert_close(s,a)
            loss=R.training(m,torch.column_stack([x,y]),q,len(t),t)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(v.grad).all()for v in m.parameters()if v.grad is not None))

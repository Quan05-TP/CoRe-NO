"""Regression, quadrature and group-split checks for source-only response fits."""
import unittest
import numpy as np
import torch
from . import candidates as C, geometry
from .matched import Matched
from ..h15.source import norm


class TestRegimes(unittest.TestCase):
    def test_partition(self):
        f=torch.randn(128,4)
        r=C.routes(f)
        self.assertEqual(r.bincount().tolist(),[16]*8)
        idx=torch.randperm(len(f))
        torch.testing.assert_close(C.routes(f[idx]),r[idx])

    def test_conditional(self):
        for plan in geometry.PLANS:
            n=256
            data=dict(fit=[(torch.randn(n,75),torch.randn(n,16))for _ in range(2)])
            q=geometry.PLACES[plan]
            S,R,_=C.sum_rows(data,q,8,"Joint")
            A,_,B,W=C.solve(S)
            torch.testing.assert_close(W,W.mT)
            self.assertGreater(torch.linalg.eigvalsh(W).min(),-1.e-6)
            p=C.restrictions(S,R)
            z=norm(data["fit"][0][0])[0]
            b,y,f,prior=C.identify(z,**p)
            torch.testing.assert_close(y[:,2],(z.double()@R@B[2]).float(),atol=5.e-6,rtol=1.e-5)
            self.assertTrue((prior<=0).all())
            self.assertTrue(torch.isfinite(f).all())

    def test_geometry(self):
        data=dict(fit=[(torch.randn(240,75),torch.randn(240,16))])
        for plan in geometry.PLANS:
            m=Matched(plan,"Joint",data)
            z=norm(data["fit"][0][0][:11])[0]
            y,p,h=m.decode(*m.encode(z),9)
            torch.testing.assert_close(p.mean(1),y)
            torch.testing.assert_close(y[-9:],h[:,m.central])
            h.square().mean().backward()
            self.assertTrue(torch.isfinite(m.evidence[-1].weight.grad).all())

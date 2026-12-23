import unittest
import torch
import numpy as np
from . import bank as B,movement as M
from ..h15.source import norm

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(45141)
    def test_projectors(self):
        for mode in B.MODES:
            plan=B.geometry(mode)[0]
            p=M.projections(plan)
            np.testing.assert_allclose(p.sum(0),np.eye(75)-1./75,atol=2.e-11)
            for i,a in enumerate(p):
                np.testing.assert_allclose(a,a.T,atol=2.e-11)
                for j,b in enumerate(p):
                    np.testing.assert_allclose(a@b,a if i==j else np.zeros_like(a),atol=2.e-11)
            i,j,t=plan.T
            fixed=np.sin(i*3+j)
            np.testing.assert_allclose((p[2:])@fixed,0.,atol=2.e-11)
            np.testing.assert_allclose(p[3]@(fixed*t),0.,atol=2.e-11)
            np.testing.assert_allclose(p[0]@j,j-j.mean(),atol=2.e-11)
    def test_end_to_end(self):
        x=torch.randn(16,75)
        y=torch.randn(16,517)
        y[:,-1]=1.
        fit=[(x,y[:,:16])]
        for mode in B.MODES:
            z,s=norm(x)
            m=M.Movement(mode,fit,"Moving",h=64,k=16,depth=2)
            u=m(z)
            a,t=norm(1.2+3.*x)
            torch.testing.assert_close(m(a)*t,3.*u*s,atol=5.e-6,rtol=1.e-5)
            torch.testing.assert_close(m(z[2:3]),u[2:3],atol=1.e-6,rtol=1.e-5)
            r=M.objective(m,z,y,16)
            r.backward()
            self.assertTrue(torch.isfinite(r))
            self.assertFalse(any(not torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None))
    def test_calm(self):
        x=torch.randn(32,75)
        y=torch.randn(32,16)
        for mode in B.MODES:
            m=M.Movement(mode,[(x,y)],"Moving",h=64,k=16,depth=2)
            u=torch.tensor(B.geometry(mode)[0][:,1],dtype=x.dtype)
            a=m(norm(u[None])[0])
            self.assertTrue(torch.isfinite(a).all())
            self.assertLess(a.abs().max().item(),1.e-4)

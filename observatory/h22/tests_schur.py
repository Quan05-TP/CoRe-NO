import unittest
import torch
from . import schur as S,bank as B,projected as F
from ..h15.source import norm

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6549)
    def test_decomposition(self):
        x=torch.randn(512,75,dtype=torch.float64)
        y=torch.randn(512,16,dtype=torch.float64)
        for shuffle in [False,True]:
            g,c=S.equations(x,y,shuffle=shuffle)
            q,p=S.resolved(g,c,.12)
            torch.testing.assert_close(g.sum(0),x.T@x/512)
            torch.testing.assert_close(c.sum(0),x.T@y/512)
            torch.testing.assert_close(q.sum(0)[:,:75],torch.eye(75)-.12*p)
            torch.testing.assert_close(q.sum(0)[:,75:],p@(x.T@y)/512)
            if not shuffle:
                label=F.components(y,False)[:,[0,2,1,3]]
                for j in range(4):
                    torch.testing.assert_close(c[j],x.T@label[:,j]/512)
                    torch.testing.assert_close(q[j,:,75:],p@(x.T@label[:,j])/512)
        a,b=S.equations(x,y)
        self.assertGreater(float((b-c).abs().mean()),.001)
    def test_single(self):
        x=torch.randn(32,75)
        y=torch.randn(32,517)
        fit=[(x[i:i+8],y[i:i+8,:16])for i in range(0,32,8)]
        for mode in B.MODES:
            for method in ("Resolve","ResolveRate","NoTargets","Chronos","Duo"):
                z,s=norm(x)
                m=S.Resolve(mode,fit,method,h=40,k=8,depth=2)
                a=m(z)
                torch.testing.assert_close(m(z[4:5]),a[4:5],atol=2.e-6,rtol=1.e-5)
                torch.testing.assert_close(m(norm(x*4.-.5)[0]),a,atol=3.e-6,rtol=2.e-5)
                r=S.objective(m,z,y,16)
                r.backward()
                self.assertTrue(torch.isfinite(r))
                self.assertFalse(any(p.grad is None or not torch.isfinite(p.grad).all()for p in m.parameters()))

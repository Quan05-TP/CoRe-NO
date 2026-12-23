import unittest
import numpy as np
import torch
from . import shell as H
from ..h20 import packets,stream as S

class TestShell(unittest.TestCase):
    def test_basis(self):
        u,v,y=H.geometry()
        rng=np.random.default_rng(9266133)
        x=rng.normal(size=(120,100))
        s=x@u.T
        residual=x-s@v
        np.testing.assert_allclose(s.cumsum(1),x@y.T,atol=1.e-12)
        np.testing.assert_allclose(residual@y.T,0.,atol=1.e-12)
        np.testing.assert_allclose(s.sum(1),x.reshape(-1,10,10)[:,3:7,3:7].mean((1,2)),atol=1.e-12)
        np.testing.assert_allclose(u@v.T,np.eye(4),atol=1.e-12)
        for i in range(4):
            q=x.reshape(-1,10,10)[:,i:10-i,i:10-i].mean((1,2))
            np.testing.assert_allclose(q,(x@y.T)[:,i],atol=1.e-12)
        np.testing.assert_allclose((x*x).sum(1),(residual**2).sum(1)+((s@v)**2).sum(1),atol=1.e-10)

    def test_shapes(self):
        torch.manual_seed(1133)
        x=torch.randn(24,S.D)
        t=torch.randn(12,500)
        q=torch.tensor(packets.masks()[:24])
        for rule in ("Move","Free","Even","Static","Uniform","Linear","Level","Shuffle","NoLevel","Flip"):
            m=H.Shell(rule+"-pace-coherent")
            a,f,_=m.pack(x[:,:S.N],q,12)
            b=m(torch.where(q,x[:,:S.N],torch.nan),q)
            torch.testing.assert_close(a,b,rtol=2.e-5,atol=2.e-7)
            torch.testing.assert_close(a[12:],f[:,0,m.center])
            loss=H.learn(m,x,q,12,t)
            loss.backward()
            self.assertTrue(all(torch.isfinite(t.grad).all()for t in m.parameters() if t.grad is not None))
            if rule=="Move":
                self.assertGreater(float(m.map.transfer.drift.grad.norm()),1.e-9)
        for rule in ("Move","Free"):
            m=H.Shell(rule+"-pace-direct")
            self.assertTrue(torch.isfinite(H.learn(m,x,q,12,t)))

    def test_equal_directions(self):
        torch.manual_seed(11)
        a=H.Transport(32,"Move")
        b=H.Transport(32,"Even")
        z=torch.randn(13,5,32)
        f=torch.randn(13,5,500)
        b.load_state_dict(a.state_dict())
        self.assertGreater(float((a(z,f)-b(z,f)).norm()),1.e-4)
        with torch.no_grad():
            a.drift.fill_(0.)
            b.drift.fill_(0.)
        torch.testing.assert_close(a(z,f),b(z,f))

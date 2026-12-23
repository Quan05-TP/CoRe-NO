import unittest
import torch
from . import balance as B
from ..h15.source import rms,norm

class Balance(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8934)
    def test_rms_plane(self):
        y=torch.randn(18,16,dtype=torch.float64)
        a=torch.randn_like(y)
        a[:3]=0.
        a[3]=1.
        a[4]=-1.
        u,r=B.axes(a)
        torch.testing.assert_close(rms(u)[...,0],torch.ones_like(r))
        torch.testing.assert_close((u[:,0]*u[:,1]).mean(-1),torch.zeros_like(r[:,0]))
        torch.testing.assert_close((u*r[...,None]).sum(1),a)
        s=.3+torch.rand(18,1,dtype=y.dtype)
        b,d=B.contact(y,u,s)
        probes=torch.randn(18,87,2,dtype=y.dtype).requires_grad_()
        cost,g=B.potential(b[:,None],d,torch.ones_like(d),probes,True)
        direct=rms(y[:,None]-probes@u*s[:,None])[:,:,0]-rms(y)
        torch.testing.assert_close(direct/s,cost)
        torch.testing.assert_close(torch.autograd.grad(cost.sum(),probes)[0],g)
    def test_no_increase(self):
        for common in [False,True]:
            a=torch.randn(32,8,2)
            d=torch.rand(32,8)+.002
            w=torch.randn_like(d).softmax(1)
            r=torch.rand(32,2)
            v=B.solve(a,d,w,r,common)
            c=B.potential(a,d,w,torch.stack([r,v],1))
            self.assertTrue((c[:,1]<c[:,0]+1.e-5).all())
            x,g=B.evaluate(a,d,w,torch.stack([r*0,r,v],1))
            self.assertTrue((B.potential(a,d,w,x[:,None])<1.e-6).all())
    def test_affinity(self):
        h=torch.randn(19,8,12)
        q=torch.rand(19,4).softmax(1).sqrt()
        v=B.lift(h,q).flatten(1)
        torch.testing.assert_close(v@v.T,(h.flatten(1)@h.flatten(1).T)*(q@q.T),atol=1.e-4,rtol=1.e-5)
    def test_detached(self):
        x=torch.randn(32,75)
        z=norm(x)[0]
        y=torch.randn(32,517)
        for mode in ("Twelve","Thermal1Now"):
            m=B.Receiver(mode,[(x,y[:,:16])],h=48,k=12,depth=2)
            f,u,s,r,a,d,w=m.law(z)
            v=B.loss_surface(m,y,u,s,r,a,d,w)
            v.backward()
            for k,p in m.named_parameters():
                self.assertEqual(p.grad is not None,k.startswith("cert."))
            m.zero_grad(set_to_none=True)
            B.objective(m,z,y,16).backward()
            for k,p in m.named_parameters():
                self.assertIsNotNone(p.grad,k)
                self.assertTrue(torch.isfinite(p.grad).all())
            q=m(z)
            torch.testing.assert_close(q,m.field(z)[:,m.central])
            torch.testing.assert_close(q[:1],m(z[:1]),atol=1.e-5,rtol=1.e-4)
            m.action="raw"
            torch.testing.assert_close(m(z),f[:,m.central])

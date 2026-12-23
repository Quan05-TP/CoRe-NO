import unittest
import torch
from . import shelter as M,geometry
from ..h18 import losses
from ..h15.source import norm


class Hull(unittest.TestCase):
    def test_exact(self):
        v=torch.tensor([[[2.,0.],[0.,1.]],[[2.,0.],[-1.,0.]]],dtype=torch.float64)
        w=torch.tensor([[.9,.1],[.38,.62]],dtype=v.dtype)
        a=torch.ones((2,1),dtype=v.dtype)
        p,t,_=M.fit_hull(v,w,a)
        h=M.S.combine(v,p*t)
        torch.testing.assert_close(h,v.new_tensor([[.4,.8],[0.,0.]]))
        p,t,_=M.fit_hull(v,w,a*0.)
        torch.testing.assert_close(M.S.combine(v,p*t),M.S.combine(v,w))
        p,t,_=M.fit_hull(v,w,a,0)
        self.assertEqual(float(t[1]),0.)

    def test_safety(self):
        torch.manual_seed(23467)
        v=torch.randn(4096,4,16,dtype=torch.float64)
        w=torch.randn(4096,4,dtype=v.dtype).softmax(1)
        rate=torch.rand(4096,1,dtype=v.dtype)
        for steps in (0,1,5):
            p,t,hull=M.fit_hull(v,w,rate,steps)
            a=M.S.combine(v,p*t)
            truth=(2.*hull-a[:,None])*a[:,None]
            low=truth.sum(-1).amin(-1)
            torch.testing.assert_close(low,(a*a).sum(-1),atol=2.e-12,rtol=2.e-10)
            self.assertGreaterEqual(float(low.min()),-1.e-12)
            upper=(M.S.combine(v,p)**2).sum(-1)
            self.assertGreaterEqual(float((upper-low).min()),-1.e-12)

    def test_learn(self):
        torch.manual_seed(4620)
        d=dict(fit=[(torch.randn(100,75),torch.randn(100,16))])
        z,_=norm(torch.randn(20,75))
        for name in geometry.PLANS:
            m=M.Shelter(name,"Joint",d)
            p=m(z)
            q,w=m.observed(z)
            a,paths,weights,t,hull=m.solve(*m.encode(z),True)
            torch.testing.assert_close(q,paths[:,:,m.central])
            torch.testing.assert_close(w,weights)
            torch.testing.assert_close(a.mean(1)[:,m.central],p)
            torch.testing.assert_close(m.support(z),(p*p).mean(-1,keepdim=True))
            loss=losses.learn(m,z,torch.randn(len(z),517),8,0)
            loss.backward()
            for x in m.parameters():self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(float(m.cover.weight.grad.abs().sum()),0.)
            m.action="mean"
            torch.testing.assert_close(m(z),M.S.combine(q,w))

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


    def test_rotating_face_jacobian(self):
        # The nearest point on y = d + x*t is
        # (-d*t, d)/(1+t*t), with derivative (-d,0) at zero tilt.
        for d in (1.,.1,.01,.001):
            x=torch.tensor([-1.64,2.36],dtype=torch.float64)
            w=x.new_tensor([[.68,.32]])
            def path(t,tracked):
                v=torch.stack((x,d+t*x),1)[None]
                p,r,c=M.fit_hull(v,w,x.new_tensor([[.5]]),5,track=tracked)
                return M.S.combine(v,p*r)[0]
            t=x.new_tensor(0.)
            true=x.new_tensor([-d,0.])
            got=torch.autograd.functional.jacobian(lambda a:path(a,True),t)
            approx=torch.autograd.functional.jacobian(lambda a:path(a,False),t)
            torch.testing.assert_close(got,true,atol=1.e-9,rtol=1.e-8)
            self.assertLess(abs(float(approx[0])),1.e-9)
            eps=d*1.e-5
            diff=(path(t+eps,False)-path(t-eps,False))/(2.*eps)
            torch.testing.assert_close(diff,true,atol=3.e-6,rtol=1.e-5)
            torch.testing.assert_close(path(t,True),path(t,False),atol=0.,rtol=0.)

    def test_same_decision(self):
        torch.manual_seed(19317)
        a=torch.randn(250,4,16,requires_grad=True)
        alpha=torch.rand(250,1,requires_grad=True)
        w=torch.randn(250,4,requires_grad=True).softmax(-1)
        ref=M.fit_hull(a,w,alpha)
        actual=M.fit_hull(a,w,alpha,track=True)
        for u,v in zip(ref,actual):torch.testing.assert_close(u,v,rtol=0.,atol=0.)
        y=M.S.combine(a,actual[0]*actual[1])
        g=torch.autograd.grad(y.sum(),(a,w,alpha))
        self.assertTrue(all(torch.isfinite(q).all()for q in g))

import unittest
import torch
from . import passage,geometry,arrival
from ..h15.source import norm


class Travel(unittest.TestCase):
    def test_path(self):
        d=torch.tensor([0.,1.,2.,5.])
        s=torch.tensor([.1,.35,.9])
        true=passage.damping(s,d)
        reset=passage.damping(s,d,True)
        torch.testing.assert_close(true[:,:2],reset[:,:2])
        torch.testing.assert_close(true[:,2],true[:,1]**4)
        torch.testing.assert_close(reset[:,2],true[:,1]**2)
        self.assertTrue((true[:,3]<reset[:,3]).all())
        # Deterministic quadrature against the original Gaussian slopes.
        g=torch.linspace(-8.,8.,601)
        density=(-.5*g*g).softmax(0)
        numerical=(s[:,None,None]*g[None,None,:]*d[None,:,None]).cos()@density
        torch.testing.assert_close(numerical,true)

    def test_hidden(self):
        torch.manual_seed(589713)
        d=dict(fit=[(torch.randn(141,75),torch.randn(141,16))])
        for name in geometry.PLANS:
            m=passage.Passage(name,"Fixed",d)
            z=norm(torch.randn(12,75))[0]
            h,s=m.encode(z)
            y,parts,f=m.decode(h,s,len(h))
            torch.testing.assert_close(y,f[:,m.central])
            torch.testing.assert_close(m(z),y)
            base=arrival.Arrival.propagation(m,h)
            t=m.times
            b=torch.tensor([0.,1.])
            value=m.propagation(h,t,b)
            m.action="separate"
            v=m.propagation(h,t,b)
            torch.testing.assert_close(value[...,0],v[...,0])
            m.action="reset"
            torch.testing.assert_close(value,m.propagation(h,t,b))
            m.action="sharp"
            m.rule="Rigid"
            torch.testing.assert_close(m.propagation(h),base)
            m.rule="Fixed"
            m.action="counter"
            self.assertGreater(float((m(z)-y).abs().mean()),1.e-8)
            y.square().mean().backward()
            self.assertGreater(float(m.walk.grad.abs().sum()),0.)
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()))

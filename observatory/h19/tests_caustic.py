import unittest
import torch
from ..h15.source import norm
from ..h18 import losses
from . import caustic,geometry


class Coherence(unittest.TestCase):
    def test_average(self):
        # Check a moving complex packet independently by real quadrature.
        sig=.26
        k,w=.7,.3
        d=torch.tensor([0.,2.,4.])
        t=torch.tensor([-.5,1.5,2.0])[:,None]
        v=torch.tensor(2.)
        q=torch.linspace(-7.,7.,451)
        p=(-.5*q.square()).softmax(0)
        freq=k+sig*q
        phase=d[:,None]*freq-t[...,None]*(w+sig*q*v)
        target=torch.exp(1j*phase)*p
        env=caustic.envelope(d,t,v,torch.tensor(sig))
        torch.testing.assert_close(env*torch.exp(1j*(k*d-w*t)),target.sum(-1))
        self.assertEqual(float(env[-1,-1]),1.)
        independent=caustic.envelope(d,t,v,torch.tensor(sig),"Independent")
        self.assertLess(float(independent[-1,-1]),.4)
        torch.testing.assert_close(env[:,0],independent[:,0])

    def test_grad(self):
        torch.manual_seed(305)
        d=dict(fit=[(torch.randn(240,75),torch.randn(240,16))])
        z,_=norm(torch.randn(16,75))
        for name in geometry.PLANS:
            m=caustic.Caustic(name,"Joint",d)
            h,s=m.encode(z)
            v,p=m.condition(h)
            u=p.sum((2,3))
            torch.testing.assert_close(u,torch.ones_like(u))
            a,_,y=m.decode(h,s,len(h))
            torch.testing.assert_close(a,y[:,m.central])
            torch.testing.assert_close(m(z),a)
            for act in ("counter","static","independent","shuffled","swap","constant","reverse","sharp"):
                m.action=act
                self.assertGreater(float((m(z)-a).abs().mean()),1.e-7)
            m.action="sharp"
            c=m(z)
            m.rule="Independent"
            torch.testing.assert_close(m(z),c)
            m.action=None
            m.rule="Joint"
            loss=losses.learn(m,z,torch.randn(16,517),8,0)
            loss.backward()
            for x in (m.gates.weight,m.motion,m.step,m.length,m.wave.weight,m.spin):
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(float(x.grad.abs().mean()),0.)

"""A positive-frequency packet and its reverse have tied coefficients."""
import unittest
import torch
from . import geometry,shelf
from ..h15.source import norm


class TestElastic(unittest.TestCase):
    def test_transfer_identity(self):
        m=shelf.Rails(4,"Joint",8)
        x=m.waves().reshape(8,2,4,5,10,10)
        q,a,t,d=m.transform()
        v=t[:,None,:,None]-d[:,:,None,:]
        scale=a[:,:,None,None,:]*q[:,:,None,:,None]*.30/(8**.5)
        torch.testing.assert_close(x[:,:,0]+x[:,:,2],scale*v.cos().unsqueeze(-2))
        torch.testing.assert_close(x[:,:,1]+x[:,:,3],-scale*v.sin().unsqueeze(-2))
        m.action="reverse"
        y=m.waves().reshape_as(x)
        torch.testing.assert_close(y[:,:,:2],x[:,:,:2])
        torch.testing.assert_close(y[:,:,2:],-x[:,:,2:])
        m.action="flat"
        self.assertEqual(float(m.waves().reshape_as(x)[:,:,2:].abs().sum()),0.)
    def test_components(self):
        data=dict(fit=[(torch.randn(180,75),torch.randn(180,16))])
        for plan in geometry.PLANS:
            m=shelf.Shelf(plan,"Joint",data)
            z=norm(torch.randn(7,75))[0]
            y=m(z)
            a,b,field=m.decode(*m.encode(z),len(z))
            torch.testing.assert_close(b.mean(1),y)
            torch.testing.assert_close(field[:,m.central],y)
            m.action="pure"
            yp=m(z)
            m.action="direct"
            torch.testing.assert_close(m(z)+yp,y)
            m.action="reverse"
            yr=m(z)
            m.action="even"
            torch.testing.assert_close(2*m(z),yr+y)
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()))

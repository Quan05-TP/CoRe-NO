import unittest
import torch
from . import section,geometry
from ..h15.source import norm


class TestSection(unittest.TestCase):
    def test_middle(self):
        # Interior translation into the near row. Positive inward change
        # corresponds to an anticorrelation with the normal derivative.
        p=geometry.PLACES['Thermal1Now']
        m,have=section.measures(p,4)
        self.assertTrue((have==1).all())
        for orientation in (1.,-1.):
            z=torch.tensor(p[:,1]-orientation*p[:,2]).float()[None]
            v=section.observed(z,m,4)
            self.assertGreater(float(v[0,0,16])*orientation,.98)
        m,have=section.measures(geometry.PLACES['Twelve'],8)
        self.assertFalse(have.any())
        v=section.observed(torch.randn(7,75),m,8)
        self.assertEqual(float(v[:,:,16:20].abs().max()),0.)

    def test_on_both(self):
        data=dict(fit=[(torch.randn(256,75),torch.randn(256,16))])
        for name in geometry.PLANS:
            m=section.Section(name,"Joint",data)
            z=norm(torch.randn(9,75))[0]
            y=m(z)
            _,_,f=m.decode(*m.encode(z),len(z))
            torch.testing.assert_close(y,f[:,m.central])
            m.action="invert"
            a=m(z)
            if name=="Twelve":torch.testing.assert_close(y,a)
            else:self.assertGreater(float((a-y).abs().max()),1.e-6)
            m.action="reverse"
            b=m(z)
            m.action="even"
            torch.testing.assert_close(.5*(y+b),m(z))
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()))

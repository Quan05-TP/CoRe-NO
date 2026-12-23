import torch
import unittest
from . import geometry,nested
from ..h15.source import norm


class Acquisition(unittest.TestCase):
    def test_blind_pilot(self):
        torch.manual_seed(7283)
        f=[(torch.randn(160,75),torch.randn(160,16))]
        for k in geometry.PLANS:
            m=nested.Nested(k,"Joint",dict(fit=f))
            x=torch.randn(9,75)
            y=x.clone()
            y[:,16:]=3.*torch.randn(9,59)-2.
            m.action="first"
            a,s=norm(x)
            b,t=norm(y)
            torch.testing.assert_close(m(a)*s,m(b)*t,atol=2.e-6,rtol=1.e-5)
            m.action=None
            field,aux=m.learning(a,torch.randn(9,517),4)
            p,parts,full=m.decode(*m.encode(a),4)
            torch.testing.assert_close(p,field[:,m.central])
            torch.testing.assert_close(parts.mean(1),p)
            torch.testing.assert_close(full,field[-4:])
            (p.square().mean()+aux).backward()
            for u in (m.gate[-1],m.coarse[-1],m.wave,m.enc):
                self.assertTrue(torch.isfinite(u.weight.grad).all())
                self.assertGreater(u.weight.grad.norm(),0.)

    def test_value(self):
        q,g=nested.meter()
        a,b,y=torch.randn(3,8,5,100).unbind(0)
        u=nested.compare(a,b,y,q,g)
        self.assertLessEqual(u.abs().max(),1.)
        torch.testing.assert_close(nested.compare(b,a,y,q,g),-u)
        self.assertGreater(nested.compare(a,y,y,q,g).min(),0.)
        torch.testing.assert_close(nested.compare(a,a,y,q,g),u*0.)

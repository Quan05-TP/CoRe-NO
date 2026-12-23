import torch
import unittest
from . import arrival,geometry


class Travel(unittest.TestCase):
    def test_interval(self):
        torch.manual_seed(55251)
        d=dict(fit=[(torch.randn(192,75),torch.randn(192,16))])
        for name in geometry.PLANS:
            m=arrival.Arrival(name,"Joint",d)
            z=d["fit"][0][0][:9]
            h,scale=m.encode(z)
            y,p,f=m.decode(h,scale,7)
            torch.testing.assert_close(y,m(z))
            torch.testing.assert_close(p.mean(1),y)
            torch.testing.assert_close(y[-7:],f[:,m.central])
            f.square().mean().backward()
            self.assertGreater(m.step.grad.abs().sum(),0.)
            self.assertTrue(torch.isfinite(m.speed.weight.grad).all())
            with torch.no_grad():
                # The two angular bases must cancel at the boundary.
                t=torch.tensor([.25,1.,1.5])
                edge=torch.tensor([0.])
                identical=m.field_at(h,t,edge)
                m.action="separate"
                torch.testing.assert_close(m.field_at(h,t,edge),identical,atol=1.e-6,rtol=1.e-5)
                m.action="flat"
                q=m.field_at(h).view(9,m.g,5,10,10)
                torch.testing.assert_close(q[...,:1].expand_as(q),q)
                m.action="reverse"
                v=m(z)
                self.assertGreater((v-y).abs().mean(),1.e-9)

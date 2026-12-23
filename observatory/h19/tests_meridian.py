import unittest
import torch
from . import geometry,meridian as M
from ..h15.source import norm


class ConditionalRisk(unittest.TestCase):
    def test_derivative(self):
        torch.manual_seed(3584)
        y=torch.randn(23,16,dtype=torch.float64)
        a=torch.zeros(16,dtype=y.dtype,requires_grad=True)
        risk=M.metric(y-a).mean()
        risk.backward()
        optimum=M.direction(y).mean(0)
        torch.testing.assert_close(-16*a.grad,optimum)
        # A minimizer for square loss against normalized directions.
        self.assertLess(M.score(optimum,y),M.score(y.mean(0),y))
        v=torch.cat((y,-y))
        self.assertLess(M.direction(v).mean(0).abs().max(),1.e-12)
        self.assertGreater(M.metric(v).mean(),0.)

    def test_model(self):
        d=dict(fit=[(torch.randn(181,75),torch.randn(181,16))])
        z,s=norm(torch.randn(11,75))
        y=torch.randn(11,517)
        for name in geometry.PLANS:
            m=M.Meridian(name,"Fixed",d)
            v,a=m.learning(z,y,8)
            p,b,f=m.decode(*m.encode(z),8)
            torch.testing.assert_close(p,v[:,m.central])
            torch.testing.assert_close(b.mean(1),p)
            torch.testing.assert_close(f,v[-8:])
            self.assertTrue(torch.equal(m.zone[m.central%100],torch.full((16,),3)))
            (a+p.square().mean()).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()))
            m.action="static"
            q=m(z)
            self.assertTrue((q*p>=0.).all())

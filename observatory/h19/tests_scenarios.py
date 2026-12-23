import torch
import unittest
from . import scenarios as S,geometry
from ..h15.source import norm
from ..h18 import losses


class ConditionalLaw(unittest.TestCase):
    def test_proper(self):
        # An exactly unidentifiable two-point law. Each possible
        # future is evaluated with its real mass, at the same query.
        x=torch.tensor([[[-2.,2.],[2.,-2.]]]).double()
        w=torch.tensor([[.20,.80]]).double()
        def loss(p):
            return sum(w[0,j]*S.energy(x,p,x[:,j])for j in range(2))
        for u in (.03,.18,.21,.5,.8,1.):
            p=x.new_tensor([[u,1.-u]])
            torch.testing.assert_close(loss(p)-loss(w),4.*(p[:,0]-w[:,0])**2)
        p=S.median(x,w)
        self.assertGreater(p[0,1],.99)
        self.assertLess((w*(S.combine(x,p)[:,None]-x).abs().mean(-1)).sum(),
                        (w*(S.combine(x,w)[:,None]-x).abs().mean(-1)).sum())
        torch.testing.assert_close(S.median(x,w*0.+.5),w*0.+.5)

    def test_reconstruction(self):
        torch.manual_seed(81978)
        d=dict(fit=[(torch.randn(135,75),torch.randn(135,16))])
        z,_=norm(torch.randn(18,75))
        y=torch.randn(18,517)
        for name in geometry.PLANS:
            for variant in ("Joint","Free","Mean","Point","Attract"):
                m=S.Scenarios(name,variant,d)
                paths,w=m.observed(z)
                p=m(z)
                med=S.median(paths,w)if variant!="Mean"else w
                torch.testing.assert_close(p,S.combine(paths,med))
                field,cost=m.learning(z,y,8)
                torch.testing.assert_close(field[:,m.central],p)
                torch.testing.assert_close(w.sum(-1),torch.ones(len(w)))
                self.assertGreater(w.min().item(),0.)
                self.assertEqual(paths.shape,(len(w),4,16))
                loss=losses.learn(m,z,y,8,0)
                loss.backward()
                for v in m.parameters():
                    self.assertTrue(torch.isfinite(v.grad).all())
                m.action="mean"
                torch.testing.assert_close(m(z),S.combine(paths,w))
                m.action="equal"
                torch.testing.assert_close(m.observed(z)[1],w*0.+.25)

import unittest
import torch
from . import fiber,geometry,diagnose
from ..h15.source import norm
from ..h15 import modalcheck
from ..h18 import losses


class ExactTest(unittest.TestCase):
    def test_joint(self):
        torch.manual_seed(801)
        d=dict(fit=[(torch.randn(169,75),torch.randn(169,16))])
        z,s=norm(torch.randn(11,75))
        for name in geometry.PLANS:
            m=fiber.Fiber(name,"Exact",d)
            a,b,r,T,null,L,_=fiber.factors(name,m.g,m.sign,m.order,m.k)
            self.assertLess((a@r.T).norm().item(),.00001)
            self.assertLess((null@a.T).norm().item(),.00001)
            v=z.double()@L.double()
            alpha=torch.linalg.pinv(a)@v.T
            torch.testing.assert_close((b@alpha).T,v@T.T)
            m.action="only"
            target=(v@T.T)[:,m.central]
            torch.testing.assert_close(m(z).double(),target,atol=.0002,rtol=.0002)
            noise=r[:3].T.sum(-1,keepdim=True)
            torch.testing.assert_close(a@(alpha+noise),v.T)
            self.assertGreater((b@noise).norm().item(),.01)
            m.action=None
            m.rule="Joint"
            x,y,c,u=modalcheck.features(m,z)
            p,b,w=m.components(z)
            torch.testing.assert_close(x,p)
            torch.testing.assert_close(p,(w*b).sum(1))
            self.assertTrue(torch.isfinite(c).all())
            test=torch.randn(11,517)
            q,r=m.learning(z,test,8)
            torch.testing.assert_close(p,q[:,m.central])
            losses.learn(m,z,test,8,0).backward()
            for v in m.parameters():
                self.assertTrue(torch.isfinite(v.grad).all())
            self.assertTrue(diagnose.explore(m,z,test[:,:16])["diversity"]>0.)

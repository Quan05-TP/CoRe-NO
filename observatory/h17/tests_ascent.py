import unittest
import torch
from . import ascent,propagation as P
from ..h15 import reader
from .cohort import PLANS

class Marginal(unittest.TestCase):
    def setUp(self):torch.manual_seed(8422)
    def test_posterior(self):
        h=torch.randn(7,3,32)
        m=ascent.Distribution(32,24,"Joint")
        q,w=m.factors(h)
        torch.testing.assert_close(w.sum(-2),torch.ones(7,3,24))
        v=m.coefficients(h)@m.dictionary()
        G=m.dictionary().reshape(3,4,24,2,500)
        u=torch.einsum("ngbk,ngikq,bikqx->ngx",w,q,G)
        torch.testing.assert_close(v,u,atol=2.e-6,rtol=1.e-5)
    def test_counterfactual(self):
        x=torch.randn(14,75)
        data=dict(fit=[(torch.randn(220,75),torch.randn(220,16))])
        for name in PLANS:
            for kind in ("Joint","Equal","Ballistic","NoDistance","NoStation"):
                m=ascent.build(name,kind,data)
                u,w=m.observed(x)
                self.assertEqual(u.shape,(14,3,16))
                if kind=="Equal":torch.testing.assert_close(m(x),u.mean(1),atol=3.e-6,rtol=1.e-5)
                if kind=="Ballistic":torch.testing.assert_close(m(x),u[:,0],atol=3.e-6,rtol=1.e-5)
                torch.testing.assert_close(w.sum(1),torch.ones(14))
                p,_,a=m.decode(*m.encode(x),4)
                torch.testing.assert_close(p[-4:],a[:,m.central],atol=2.e-6,rtol=2.e-5)
                m.loss(x,torch.randn(14,516),4).backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()for p in m.parameters()))
if __name__=="__main__":unittest.main()

import unittest
import torch
from . import symbol,geometry
from ..h15.source import norm
from ..h18 import losses


class SymbolTest(unittest.TestCase):
    def test_law(self):
        k=torch.tensor([[-.38,.35],[.51,.13]])
        r=k.new_tensor
        w,f=symbol.tensor(k,k*0.,r([.5,0]),r([0.,.6]),r([0.,.2]))
        torch.testing.assert_close(w[0],.5*k.abs(),atol=.000003,rtol=.00005)
        torch.testing.assert_close(w[1],.6*k)
        torch.testing.assert_close(f[1],.2*k.square())
        def E(t):
            return torch.view_as_complex(symbol.advance(r([t]),w,f).contiguous())
        torch.testing.assert_close(E(.88)*E(.37),E(1.25))
        self.assertTrue((E(2.2)[1].abs()<1.).all())
        torch.testing.assert_close(symbol.window(r([0.]),w*0.,f*0.)[...,0],
                                   torch.ones_like(w[...,None]))

    def test_action(self):
        torch.manual_seed(81)
        d=dict(fit=[(torch.randn(128,75),torch.randn(128,16))])
        for name in geometry.PLANS:
            m=symbol.Symbol(name,"Joint",d)
            z,_=norm(torch.randn(16,75))
            h,s=m.encode(z)
            a,_,y=m.decode(h,s,len(z))
            torch.testing.assert_close(a,y[:,m.central])
            b,w=m.condition(h)
            torch.testing.assert_close(w.sum(-1),torch.ones_like(w[...,0]))
            for x in ("wave","drift","dry","misalign","reverse","switch","equal","flat"):
                m.action=x
                self.assertGreater((m(z)-a).abs().mean().item(),1.e-7)
            m.action=None
            loss=losses.learn(m,z,torch.randn(len(z),517),8,0)
            loss.backward()
            for x in (m.laws,m.spin,m.move,m.wave.weight,m.weights[-1].weight):
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(x.grad.abs().mean().item(),0.)

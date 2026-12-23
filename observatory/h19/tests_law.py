"""Mixture laws are fitted before deployment and see no test metadata."""
import unittest
import torch
from . import law,geometry
from ..h15.source import norm


class TestLaw(unittest.TestCase):
    def test_scatter(self):
        torch.manual_seed(232)
        z=torch.randn(300,10)
        a=torch.randn(10,16)
        r=torch.arange(300)%3
        P,L,w,A=law.law(z,z@a,torch.nn.functional.one_hot(r,3))
        self.assertTrue((torch.linalg.eigvalsh(P)>0).all())
        torch.testing.assert_close(w.sum(),torch.tensor(1.).double())
        u=torch.randn(17,10).double()
        e=law.radial_energy(u,P)
        p=law.posterior(L,w,e,10)
        q=law.posterior(L,w,e*torch.linspace(.4,2,17)[:,None].double(),10)
        torch.testing.assert_close(p,q)
        self.assertLess((u@A-u@a.double()).square().mean(),.05)
    def test_geometry(self):
        torch.manual_seed(611)
        data=dict(fit=[(torch.randn(300,75),torch.randn(300,16))])
        for plan in geometry.PLANS:
            model=law.Law(plan,"Joint",data)
            z=norm(torch.randn(19,75))[0]
            y=model(z)
            y1,_,field=model.decode(*model.encode(z),len(z))
            torch.testing.assert_close(y,y1)
            torch.testing.assert_close(y,field[:,model.central])
            torch.testing.assert_close(y[:3],model(z[:3]))
            a=model.components_of_law(z)[0]
            model.action="reverse"
            b=model.components_of_law(z)[0]
            self.assertGreater((a-b).square().mean(),1.e-9)
            model.action=None
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in model.parameters()))

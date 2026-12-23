"""Algebraic regression tests. No experimental data are read."""
import unittest
import torch
import numpy as np
from . import propagation as P,refract
from ..h15 import reader,innovation
from .cohort import PLANS
from ..h15.source import norm
class Operators(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(917)
        self.n=7
        self.data=[(torch.randn(120,75),torch.randn(120,16))]
    def test_group(self):
        for name in PLANS:
            p=reader.geometry(name)
            g=reader.group(name)
            q=refract.witness(p,g)
            m,_,sign=P.coherence.legs(p,g)
            val=(m.abs()@torch.randn(75,2))
            self.assertEqual(len(q),val.shape[1])
            torch.testing.assert_close(m[0].T@q,torch.tensor(p).float()-torch.tensor([4.5,4.,0.]))
            self.assertTrue(torch.equal(m.abs().sum(1),torch.ones(g,75)))
            self.assertTrue(torch.equal(P.mapping(g).sort(1).values,torch.arange(500).expand(g,-1)))
    def test_semigroup_and_energy(self):
        for kind in ("Coupled","Static","Isolated","Flat"):
            m=P.Transfer(64,k=24,kind=kind)
            h=torch.randn(5,2,64)
            d1=m.phase_map(h,1.7,.5)
            d2=m.phase_map(h,3.1,-2.3)
            torch.testing.assert_close(d1@d2,m.phase_map(h,4.8,-1.8),atol=3.e-6,rtol=2.e-5)
            self.assertLessEqual(float(torch.linalg.svdvals(d1).max()),1.000001)
            if kind=="Isolated":self.assertFalse(d1[...,0,1].abs().any())
    def test_physical_readout(self):
        h=torch.randn(9,2,64)
        m=P.Transfer(64,k=24)
        p=(m.coefficients(h)@m.dictionary()).reshape(9,2,5,10,10)
        a,b,_,_=m.chart(h)
        # Match a completely independent direct complex matrix evaluation.
        field=torch.stack([torch.view_as_complex(q.contiguous())for q in (a,b)],-1)
        for j,x,z in [(4,6,6),(1,5,3),(0,0,4)]:
            time,_,depth=P.locations().view(5,10,10,3)[j,x,z]
            w=m.phase_map(h,depth,time)@field.unsqueeze(-1)
            v=(w[...,0].real*m.foot[:,:,100*j+10*x+z]).sum((-1,-2))/(m.k**.5)
            torch.testing.assert_close(v,p[:,:,j,x,z],atol=2.e-6,rtol=1.e-5)
    def test_endpoints(self):
        for name in PLANS:
            for cls,kind in ((P.Path,"Coupled"),(P.Path,"Free"),(refract.Refract,"Full")):
                a=cls(reader.geometry(name),innovation.products(self.data),reader.group(name),kind)
                z=torch.randn(self.n,75)
                h,gain=a.encode(z)
                p,part,dense=a.decode(h,gain,count=3)
                torch.testing.assert_close(dense[:,a.central],p[-3:],atol=2.e-6,rtol=1.e-5)
                y=torch.randn(self.n,516)
                v=a.loss(z,y,3)
                y[:-3,16:]=float("nan")
                torch.testing.assert_close(v,a.loss(z,y,3))
                v.backward()
                self.assertTrue(all(q.grad is None or torch.isfinite(q.grad).all()for q in a.parameters()))
                x=torch.randn(self.n,75)
                a.eval()
                with torch.no_grad():
                    q,s=norm(x)
                    q2,s2=norm(1.93*x-7.7)
                    torch.testing.assert_close(a(q)*s*1.93,a(q2)*s2,atol=2.e-6,rtol=2.e-4)
                    torch.testing.assert_close(a(q)[:2],a(q[:2]),atol=2.e-6,rtol=2.e-4)
    def test_generator_agrees_at_fixed_parameters(self):
        k=24
        plan=reader.geometry(PLANS[0])
        m=P.Transfer(64,k=k)
        b=refract.Lift(plan,8,64,k,"Full")
        b.head.load_state_dict(m.head.state_dict())
        b.speed.weight.data.zero_()
        b.speed.bias.data.zero_()
        b.speed.bias.data[3*k:]=torch.atanh((m.generator()[-1]-.04)/.039)
        h=torch.randn(9,3,64)
        torch.testing.assert_close(b.evaluate((b.coeff(h),*b.law(h)),False),
            m.coefficients(h)@m.dictionary(),atol=1.e-5,rtol=2.e-5)
if __name__=="__main__":unittest.main()

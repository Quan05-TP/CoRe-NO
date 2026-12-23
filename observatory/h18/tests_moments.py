"""Analytic bounds, units and trial decision tests."""
import unittest
import torch
from . import moments as M
from ..h17 import stock

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2601)
        torch.set_num_threads(1)
    def test_bound(self):
        w=torch.rand(120,4,1).softmax(1)
        z=torch.randn(120,4,9,16)
        z[:50]+=2.
        b=z.mean(2)
        nu=M.rms2(z-b[:,:,None]).mean(2)
        v=torch.zeros_like(b[:,0])
        for j in range(6):
            upper=M.cost(v,w,b,nu)
            true=(w*M.rms(z-v[:,None,None]).mean(2)).sum(1)
            self.assertTrue((true<=upper+1.e-6).all())
            q=M.step(v,w,b,nu)
            self.assertTrue((M.cost(q,w,b,nu)<=upper+1.e-6).all())
            v=q
    def test_nonidentical(self):
        b=torch.zeros(1,2,16)
        b[:,0]=1.
        b[:,1]=-1.
        w=torch.full((1,2,1),.5)
        nu=torch.ones_like(w)*.2
        v=M.minimum(w,b,nu)
        self.assertEqual(v.abs().max(),0.)
        w[:,0]=.78;w[:,1]=.22
        self.assertTrue((M.minimum(w,b,nu)>.55).all())
    def test_units(self):
        d=dict(fit=[(torch.randn(1024,75),torch.randn(1024,16))])
        for plan in stock.PLANS:
            m=M.build(plan,"Risk",d)
            x=torch.randn(14,75)
            p=m(M.norm(x)[0])*M.norm(x)[1]
            q=m(M.norm(3*x+12.)[0])*M.norm(3*x+12.)[1]
            torch.testing.assert_close(q,3*p,atol=1.e-5,rtol=.001)
            z=torch.zeros(3,75)
            v=m.objective(z,torch.randn(3,16)*1.e4)
            v.backward()
            self.assertTrue(torch.isfinite(v))
            self.assertTrue(all(torch.isfinite(a.grad).all()for a in m.parameters()))
    def test_edge(self):
        edges=torch.tensor(M.CUTS)
        r=torch.cat((torch.tensor([0.]),edges))
        labels=M.sigmoid_bins(r[:,None],edges)
        torch.testing.assert_close(labels,torch.eye(len(r)))

if __name__=="__main__":unittest.main()

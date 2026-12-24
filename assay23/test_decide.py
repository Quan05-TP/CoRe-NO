"""Verify exact differentiable contact costs and signed decisions."""
import unittest
import torch
from . import decide as D, bench as L, recipe as R
from .test_target import fake
from observatory.h22 import bank
from observatory.h15.source import rms


class Contact(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(761911)

    def test_exact(self):
        t,f,d=torch.randn(3,48,16,dtype=torch.double)
        a,b,s=D.target(t,f,d)
        q=torch.randn(48,14,dtype=torch.double,requires_grad=True)
        scale=rms(d)+.055*rms(f)+1.e-6
        y,g=D.law(a,b,s*q,torch.ones_like(a))
        cost=(rms((t-f)[:,None]-q[...,None]*d[:,None]).squeeze(-1)-rms(t-f))/scale
        torch.testing.assert_close(y,cost)
        torch.testing.assert_close(g*s,torch.autograd.grad(cost.sum(),q)[0])
        optimum=D.minimum(a/s,b/s,torch.ones_like(a))
        expected=((t-f)*d).sum(1,keepdim=True)/(d*d).sum(1,keepdim=True)
        torch.testing.assert_close(optimum,expected.clamp(0.,1.),atol=1./4096,rtol=1.e-6)

    def test_convex(self):
        a,b,w=torch.randn(3,27,9,dtype=torch.double)
        b=b.abs()+.02
        w=w.softmax(-1)
        steps=torch.linspace(0.,1.,400,dtype=a.dtype)[None].expand(27,-1)
        y,g=D.law(a,b,steps,w)
        self.assertTrue((g.diff(dim=1)>=0.).all())
        self.assertTrue((y.abs()<=steps+1.e-12).all())
        opt=D.minimum(a,b,w)
        values,grad=D.law(a,b,opt,w)
        self.assertTrue((values<=y.min(1,keepdim=True).values+1.e-5).all())
        self.assertTrue((opt==0.).any())

    def test_predict(self):
        d=fake()
        for mode in bank.MODES:
            for tag in ("ResolvePath","FixedPath","RejectPath","InvertPath","LostPath"):
                m,records,loss=L.build(tag,mode,d)
                z,y,c=L.bundle(records)
                ii=L.S.draw(c,L.BATCH,torch.Generator().manual_seed(659),6)
                x=z[ii]
                v,_,base,mass,w,action,*_=m.decide(x)
                torch.testing.assert_close(base+(w-base)*action[:,:1],v)
                self.assertTrue(((action[:,:1]>=0.)&(action[:,:1]<=1.)).all())
                if tag=="ResolvePath":
                    self.assertTrue((action[:,2]>=-1.e-5).all())
                    self.assertTrue((action[:,2]>=action[:,3]-1.e-5).all())
                if tag=="FixedPath":self.assertTrue((action[:,0]==.5).all())
                if tag=="RejectPath":torch.testing.assert_close(base,v)
                torch.testing.assert_close(m(x[:1]),v[:1,m.central],rtol=.0003,atol=.00005)
                cost=loss(m,x,y[ii])
                cost.backward()
                self.assertTrue(torch.isfinite(cost))
                self.assertTrue(all(w.grad is None or torch.isfinite(w.grad).all()for w in m.parameters()))
                self.assertTrue(m.convex[-1].weight.grad.abs().sum()>0.)

    def test_roster(self):
        self.assertEqual(len(R.ALL),53)
        self.assertEqual(len(R.JOBS),11)
        self.assertEqual(len(list(R.plan())),662)
        self.assertTrue(set(R.CONTROL).issubset(R.ALL))
        self.assertEqual(R.PRIMARY,"ResolvePath")
        self.assertEqual(R.expected(R.PRIMARY)["decision"],(710,4))


if __name__=="__main__":unittest.main()

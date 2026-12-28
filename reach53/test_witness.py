import unittest
import torch
from .witness import build,NAMES,BASES,INNOVATION,past
from .geometry import PRIMARY,LONG
from .source import INDEX
from .budget import common_loss


def sample():
    torch.manual_seed(7735)
    data=torch.randn(18,125)
    data[:,75]=torch.tensor([INDEX[l,0]for l in PRIMARY+LONG])
    data[:,76]=.25
    return data


class Tests(unittest.TestCase):
    def test_end(self):
        x=sample()[:,:77]
        y=x.clone()
        y[:12,50:75]+=17.
        y[12:,60:75]-=3.
        with torch.no_grad():
            for k in ("Witness","NoLate","Magnitude"):
                m=build(k)
                for a,b in zip(m.prior(x),m.prior(y)):
                    self.assertTrue(torch.equal(a,b))
                p,q=m(x),m(y)
                if k=="NoLate":torch.testing.assert_close(p,q,atol=1.e-6,rtol=1.e-5)
                elif k=="Magnitude":
                    # The latest measurements may scale a forecast but not rotate it.
                    w=(p*q).sum(-1,True)/p.square().sum(-1,True)
                    self.assertTrue((w>0).all())
                    torch.testing.assert_close(w*p,q,atol=3.e-6,rtol=1.e-4)
                else:self.assertFalse(torch.equal(p,q))

    def test_ams(self):
        x=sample()
        for k in NAMES:
            m=build(k)
            loss=common_loss(m,x)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(q.grad).all()for q in m.parameters()if q.grad is not None))

    def test_symmetry(self):
        x=sample()[:,:77]
        y=x.clone()
        y[:,:75]=.7-1.8*x[:,:75]
        mask=torch.ones(len(x),75,dtype=torch.bool)
        mask[:,::5]=False
        with torch.no_grad():
            for k in INNOVATION+("DeepOdd",):
                m=build(k)
                torch.testing.assert_close(m(y,mask),-1.8*m(x,mask),rtol=1.e-4,atol=1.e-5)
                z=x.clone()
                z[:,:75][~mask]=float("nan")
                torch.testing.assert_close(m(x,mask),m(z,mask))

    def test_quiet(self):
        for k in NAMES:
            m=build(k)
            x=sample()
            x[:,:75]=0.
            x[::2,72]=5.
            y=m(x[:,:77])
            self.assertTrue(torch.isfinite(y).all())
            cost=common_loss(m,x)
            self.assertTrue(torch.isfinite(cost))
            if k!="DeepONet":self.assertEqual(float(y[1::2].detach().abs().max()),0.)


if __name__=="__main__":unittest.main()

"""Check response symmetry, loss algebra and unavailable-value immunity."""
import unittest
import torch
from .recoverable import Resolve, TRIALS, partition, path_slope
from .frames import dct
from .source import pack, draw
from .geometry import ACTIVE
from .budget import common_loss, configure


class Resolution(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        configure()
        self.bank=torch.cat([pack(l,*draw(l,4,1,875))for l in ACTIVE])

    def test_disjoint(self):
        x=torch.randn(128,3,16)
        a=partition(x,torch.tensor(dct()))
        torch.testing.assert_close(a.sum(-2),x)
        gram=a@a.transpose(-1,-2)
        torch.testing.assert_close(gram,torch.diag_embed(gram.diagonal(dim1=-2,dim2=-1)),
                                   atol=9.e-6,rtol=1.e-6)
        torch.testing.assert_close(a[...,1:,:].mean(-1),a[...,1:,0]*0.,atol=1.e-6,rtol=0.)

    def test_risk_minimum(self):
        m=Resolve()
        x=torch.randn(41,3,16)
        y=torch.randn_like(x)
        basis=torch.tensor(dct())
        a,b=partition(x,basis),partition(y,basis)
        denom=a.square().sum(-1)+b.square().sum(-1)+1.e-5
        def score(r):
            e=(b-a*r[...,None]).square().sum(-1)
            return e/denom+.02*(r-1.).square()
        # One unit of slope change divided by the interval length.
        ideal=m.retention(path_slope(a,b,m.levels))
        actual=(((a*b).sum(-1)+.02*denom)/(a.square().sum(-1)+.02*denom)).clamp(0.,1.5)
        torch.testing.assert_close(ideal,actual,rtol=1.e-4,atol=2.e-6)
        for j in range(16):
            self.assertTrue((score(ideal)<=score(torch.full_like(ideal,.1*j))+2.e-6).all())

    def test_symmetry_and_control(self):
        for k in TRIALS:
            net=Resolve(k)
            loss=common_loss(net,self.bank)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(w.grad).all()for w in net.parameters()if w.grad is not None))
            x=self.bank[:,:77]
            y=x.clone()
            y[:,:75]*=-1.
            with torch.no_grad():
                torch.testing.assert_close(net(x),-net(y))
                raw,a,s,r,d=net.propose(x)
                if k=="Keep":torch.testing.assert_close(net(x),raw*s)
                if k=="Pooled":
                    w=net.retention(d)
                    torch.testing.assert_close(w,w[...,:1].expand_as(w))
                if k=="NoHistory":
                    y[:,:50]=torch.randn_like(y[:,:50])
                    torch.testing.assert_close(net(x),-net(y))
                if k=="Resolve":
                    q=net.fitted_components(x,self.bank[:,77:].reshape(-1,3,16))
                    self.assertFalse(q[3].requires_grad)
                    torch.testing.assert_close(q[3]*s,net(x))


if __name__=="__main__":unittest.main()

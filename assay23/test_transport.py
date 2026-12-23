"""Numerical checks on generated examples, no deployment data."""
import unittest

import numpy as np
import torch
from observatory.h22 import bank
from . import transport as T


def fake(mode,n=64):
    gen=torch.Generator().manual_seed(749)
    a=[]
    for i in range(16):
        x=torch.randn((n,75),generator=gen)
        x=x*.4+x.mean(1,keepdim=True)+i
        y=torch.randn((n,16),generator=gen)
        a.append((x,y))
    return {"fit":a}


def models(mode,variant):
    torch.manual_seed(1178)
    return T.Receiver(mode,fake(mode),variant,48,12,2).double().eval()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def test_layout(self):
        for mode in bank.MODES:
            pre,post,last=T.split(mode)
            q=bank.geometry(mode)[0]
            np.testing.assert_array_equal(q[post]-q[last],np.tile([0,0,1],(len(post),1)))
            self.assertTrue((q[pre,2]<0).all())
            self.assertEqual(len(pre)+len(post),75)
            m=T.orientation(mode)
            torch.testing.assert_close(m.abs().sum(1),torch.ones(12,len(post)))

    def test_leakage(self):
        for mode in bank.MODES:
            net=models(mode,'Transport')
            x=torch.randn(11,75,dtype=torch.double)
            baseline=net.basis(x)
            v=x.clone()
            v[:,net.post]=float('nan')
            for a,b in zip(baseline,net.basis(v)):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            # No dependence on other rows of the same deployment.
            mixed=x.clone()
            mixed[2:]=torch.randn_like(mixed[2:])*1.e4
            torch.testing.assert_close(net(x)[:2],net(mixed)[:2])
            for a,b in zip(net.basis(x),net.basis(x[:1])):
                torch.testing.assert_close(a[:1],b,atol=1.e-10,rtol=1.e-9)

    def test_affine(self):
        for mode in bank.MODES:
            net=models(mode,"Transport")
            a=torch.randn(13,75,dtype=torch.double)
            b=a.clone()
            b[:,net.post]+=torch.randn_like(b[:,net.post])
            torch.testing.assert_close(net(.3*a+.7*b),.3*net(a)+.7*net(b),atol=1.e-10,rtol=1.e-9)
            torch.testing.assert_close(net(3.1*a-51.),3.1*net(a),atol=1.e-10,rtol=1.e-9)
            base,_,_,mean,_=net.actions(a)
            c=a.clone()
            c[:,net.post]=a[:,net.last]+mean
            torch.testing.assert_close(net.read(c),base,atol=1.e-10,rtol=1.e-9)
            torch.testing.assert_close(net(torch.zeros_like(a)),torch.zeros_like(net(a)),
                                       atol=1.e-10,rtol=0)
            d=net(a)
            v=net.read(a).reshape(-1,5,10,10)[:,-1,3:7,3:7].flatten(1)
            torch.testing.assert_close(d,v)

    def test_degree_and_sign(self):
        mode="Thermal1Now"
        net=models(mode,"Curved")
        a=torch.randn(7,75,dtype=torch.double)
        b=torch.zeros_like(a)
        b[:,net.post]=torch.randn_like(b[:,net.post])
        t=[net(a+c*b)for c in (-1,0,1,2)]
        torch.testing.assert_close(t[3]-3*t[2]+3*t[1]-t[0],torch.zeros_like(t[0]),
                                   atol=1.e-10,rtol=0)
        self.assertGreater(float((t[2]+t[0]-2*t[1]).abs().max().detach()),1.e-7)

    def test_gradient(self):
        for i,v in enumerate(T.RULES):
            net=models(bank.MODES[i%2],v)
            a=torch.randn(16,75,dtype=torch.double,requires_grad=True)
            t=torch.randn(16,517,dtype=torch.double)
            f=T.loss(net,a,t,10)
            f.backward()
            self.assertTrue(torch.isfinite(f))
            self.assertTrue(torch.isfinite(a.grad).all())
            if v=="Predict":
                torch.testing.assert_close(net(a),net(a.detach().index_fill(1,net.post,54.)))
            if v=="Transport":
                self.assertGreater(float(net.vectors.weight.grad.norm()),0.)
                self.assertGreater(float(net.local[-1].weight.grad.norm()),0.)


if __name__=="__main__":unittest.main()
